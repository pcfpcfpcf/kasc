//! Seam 1 + Seam 2: the HTTP front door. Chat requests are routed; a HIT is answered locally
//! in the caller's protocol, MISS and ABSTAIN stream to the upstream untouched and are traced.
//! Every other path is passed straight through, so auxiliary endpoints keep working.
//!
//! It also carries out the lifecycle (lifecycle.rs): shadow answers are compared with the
//! upstream reply once it is traced, a sampled share of requests forms each route's uniform
//! sample (a sampled HIT is replayed upstream as a canary, and its reply traced), `X-Kasc-Outcome`
//! reports are credited, and promotions, archives and replacements swap the registry.

use std::collections::VecDeque;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Map, Value};

use futures_util::StreamExt;
use tokio::sync::{mpsc, Semaphore};

use crate::compiler::{self, Catalog, Compiler, NearTemplate, NearTemplates, RouteModule, WorkerOutcome};
use crate::embed::Embedder;
use crate::home::{Home, PidFile};
use crate::kasc::{Mode, Scope};
use crate::lifecycle::{self, Action, Decision, Lifecycle, Sampler};
use crate::outcome::{self, Answered, Ledger};
use crate::protocol::{self, Protocol};
use crate::router::{self, Module, Outcome, Query, Registry, Routing, Stage};
use crate::trace::{self, BodyFormat, CapturedBody, ReplyHook, TraceObserver, TraceRecord};

const MAX_REQUEST_BYTES: usize = 64 * 1024 * 1024;
const UPSTREAM_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const HIT_LATENCY_WINDOW: usize = 4096;
const META_HEADER: &str = "x-kasc-meta";
/// Canary replays running at once; a HIT sampled while all are busy gets no canary.
const CANARIES_IN_FLIGHT: usize = 8;
/// Upstream reply bytes a canary reads; enough for any label, bounded for any reply.
const CANARY_REPLY_BYTES: usize = 1024 * 1024;
/// Hop-by-hop headers (RFC 9110 7.6.1) belong to one connection and are never forwarded.
const HOP_BY_HOP: [&str; 8] = [
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
];

pub struct ServeConfig {
    pub listen: SocketAddr,
    pub home: Home,
    pub upstream_url: String,
    pub canary_rate: f64,
    /// The background compiler, unless `--no-compile` or its worker could not be found.
    pub compiler: Option<compiler::Settings>,
    /// Started by `kascd start`: write `kascd.pid` once bound, remove it on a clean exit.
    pub daemonized: bool,
}

struct AppState {
    /// Swapped whole on reload, promotion and archive; requests keep the snapshot they started with.
    registry: RwLock<Arc<Registry>>,
    /// Held while a new registry is built and swapped in, so two changes cannot interleave.
    mounting: tokio::sync::Mutex<()>,
    lifecycle: Arc<Lifecycle>,
    ledger: Ledger,
    canaries: Sampler,
    canary_slots: Arc<Semaphore>,
    embedder: Arc<Embedder>,
    modules_dir: PathBuf,
    upstream_url: String,
    compiler: Option<Arc<Compiler>>,
    started: Instant,
    client: reqwest::Client,
    stats: Stats,
    traces: Arc<TraceObserver>,
}

#[derive(Default)]
struct Stats {
    hits: AtomicU64,
    misses: AtomicU64,
    abstains: AtomicU64,
    recent_hit_latency_us: Mutex<VecDeque<u64>>,
    canaries_sent: AtomicU64,
    canaries_skipped: AtomicU64,
}

impl Stats {
    fn count(&self, outcome: &Outcome, latency_us: u64) {
        match outcome {
            Outcome::Hit { .. } => {
                self.hits.fetch_add(1, Ordering::Relaxed);
                let mut recent = self.recent_hit_latency_us.lock().unwrap_or_else(|p| p.into_inner());
                if recent.len() == HIT_LATENCY_WINDOW {
                    recent.pop_front();
                }
                recent.push_back(latency_us);
            }
            Outcome::Miss { .. } => {
                self.misses.fetch_add(1, Ordering::Relaxed);
            }
            Outcome::Abstain { .. } => {
                self.abstains.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn p50_hit_latency_us(&self) -> Option<u64> {
        let mut recent: Vec<u64> =
            self.recent_hit_latency_us.lock().unwrap_or_else(|p| p.into_inner()).iter().copied().collect();
        recent.sort_unstable();
        recent.get(recent.len().saturating_sub(1) / 2).copied()
    }
}

pub fn status_name(outcome: &Outcome) -> &'static str {
    match outcome {
        Outcome::Hit { .. } => "HIT",
        Outcome::Miss { .. } => "MISS",
        Outcome::Abstain { .. } => "ABSTAIN",
    }
}

pub async fn serve(config: ServeConfig, embedder: Arc<Embedder>, modules: Vec<Module>) -> Result<(), String> {
    let (lifecycle, actions) = Lifecycle::new(&config.home.modules_dir(), &config.home.archive_dir());
    let lifecycle = Arc::new(lifecycle);
    let modes = lifecycle.mount(modules.iter().map(|m| m.metadata()));
    let registry = Registry::new(modules, &modes);
    let trace_log = config.home.trace_log();
    let traces = TraceObserver::start(&trace_log, trace::CHANNEL_CAPACITY, shadow_comparison(lifecycle.clone()))
        .await
        .map_err(|e| format!("cannot open trace log {}: {e}", trace_log.display()))?;
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(UPSTREAM_CONNECT_TIMEOUT)
        .build()
        .map_err(|e| format!("cannot build the upstream HTTP client: {e}"))?;
    let state = Arc::new(AppState {
        registry: RwLock::new(Arc::new(registry)),
        mounting: tokio::sync::Mutex::new(()),
        lifecycle,
        ledger: Ledger::new(outcome::LEDGER_CAPACITY),
        canaries: Sampler::seeded_from_clock(config.canary_rate),
        canary_slots: Arc::new(Semaphore::new(CANARIES_IN_FLIGHT)),
        embedder,
        modules_dir: config.home.modules_dir(),
        upstream_url: config.upstream_url.trim_end_matches('/').to_string(),
        compiler: config.compiler.map(|settings| Arc::new(Compiler::new(settings))),
        started: Instant::now(),
        client,
        stats: Stats::default(),
        traces,
    });
    tokio::spawn(carry_out(state.clone(), actions));
    tokio::spawn(persist_evidence(state.lifecycle.clone()));
    let compiling = state.compiler.clone().map(|compiler| tokio::spawn(compile_loop(state.clone(), compiler)));
    let app = Router::new()
        .route("/v1/messages", post(anthropic_messages))
        .route("/v1/chat/completions", post(openai_chat))
        .route("/health", get(health))
        .route("/v1/stats", get(stats))
        .route("/v1/reload", post(reload))
        .route("/v1/modules", get(module_rows))
        .fallback(pass_through)
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BYTES))
        .with_state(state.clone());
    let listener = tokio::net::TcpListener::bind(config.listen)
        .await
        .map_err(|e| format!("cannot listen on {}: {e}", config.listen))?;
    let bound = listener.local_addr().map_err(|e| format!("cannot read the bound address: {e}"))?;
    let pid_path = config.home.pid_path();
    if config.daemonized {
        let pid = PidFile { pid: std::process::id(), listen: bound.to_string(), started_at: trace::now_rfc3339() };
        pid.write(&pid_path)?;
    }
    eprintln!(
        "kascd: listening on {bound} -> upstream {}; modules {}; traces {}",
        state.upstream_url,
        describe_modes(&state.snapshot()),
        state.traces.path().display()
    );
    let served = axum::serve(listener, app).with_graceful_shutdown(shutdown_requested()).await;
    // Dropping the loop kills a running worker (kill_on_drop); its partial files never mount.
    if let Some(compiling) = compiling {
        compiling.abort();
        let _ = compiling.await;
    }
    // In-flight responses have finished, so every trace they produce is already queued.
    state.traces.close().await;
    state.lifecycle.flush();
    if config.daemonized && PidFile::read(&pid_path).ok().flatten().is_some_and(|p| p.pid == std::process::id()) {
        let _ = std::fs::remove_file(&pid_path);
    }
    eprintln!("kascd: stopped; trace log flushed");
    served.map_err(|e| format!("server stopped: {e}"))
}

/// SIGTERM (`kascd stop`) or Ctrl-C.
async fn shutdown_requested() {
    use tokio::signal::unix::{signal, SignalKind};
    let terminate = async {
        match signal(SignalKind::terminate()) {
            Ok(mut stream) => {
                stream.recv().await;
            }
            Err(error) => {
                eprintln!("kascd: cannot listen for SIGTERM ({error}); only Ctrl-C stops this process cleanly");
                std::future::pending::<()>().await;
            }
        }
    };
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {}
        () = terminate => {}
    }
    eprintln!("kascd: shutdown requested; finishing in-flight requests");
}

impl AppState {
    fn snapshot(&self) -> Arc<Registry> {
        self.registry.read().unwrap_or_else(|p| p.into_inner()).clone()
    }

    fn swap(&self, registry: Registry) {
        *self.registry.write().unwrap_or_else(|p| p.into_inner()) = Arc::new(registry);
    }
}

fn describe_modes(registry: &Registry) -> String {
    let names: Vec<String> =
        registry.modules().map(|(module, mode)| format!("{} ({})", module.name, lifecycle::mode_name(mode))).collect();
    format!("[{}]", names.join(", "))
}

/// The trace writer's reply hook: each shadow answer against the upstream's complete 2xx reply.
fn shadow_comparison(lifecycle: Arc<Lifecycle>) -> ReplyHook {
    Box::new(move |record: &TraceRecord| {
        if record.shadow.is_empty()
            || !(200..300).contains(&record.upstream_status)
            || record.upstream_response_truncated
        {
            return;
        }
        let Some(reply) = &record.upstream_response else { return };
        for shadow in &record.shadow {
            lifecycle.observe_shadow(&shadow.module, &shadow.answer, reply);
        }
    })
}

/// Carries out promotions and archives one at a time, each ending in a registry swap.
async fn carry_out(state: Arc<AppState>, mut actions: mpsc::Receiver<Action>) {
    while let Some((name, decision)) = actions.recv().await {
        let _mounting = state.mounting.lock().await;
        // A template module's archive also backs off the prompt route it was compiled from.
        let archived_routes: Vec<(String, String)> = match &decision {
            Decision::Archive(reason) => state
                .snapshot()
                .modules()
                .find(|(module, _)| module.name == name && module.abi.scope == Scope::Route)
                .map(|(module, _)| {
                    let source = module.sections["kasc.receipt"]["source_route_key"].as_str().map(str::to_string);
                    module.route_key().map(str::to_string).into_iter().chain(source).collect::<Vec<_>>()
                })
                .unwrap_or_default()
                .into_iter()
                .map(|route_key| (route_key, reason.clone()))
                .collect(),
            _ => Vec::new(),
        };
        let lifecycle = state.lifecycle.clone();
        let task_name = name.clone();
        let changed = tokio::task::spawn_blocking(move || match decision {
            Decision::Keep => false,
            Decision::Promote(reason) => {
                let promoted = lifecycle.promote(&task_name, &reason);
                if promoted {
                    eprintln!("kascd: {task_name} is active: {reason}");
                }
                promoted
            }
            Decision::Archive(reason) => match lifecycle.archive(&task_name, &reason) {
                Ok(Some(path)) => {
                    eprintln!("kascd: archived {task_name} to {}: {reason}", path.display());
                    true
                }
                Ok(None) => false,
                Err(error) => {
                    // Its evidence is already gone from the store, so it is unmounted anyway.
                    eprintln!("kascd: unmounted {task_name} ({reason}) but could not archive it: {error}");
                    true
                }
            },
        })
        .await
        .unwrap_or(false);
        if changed {
            let registry = state.snapshot().remount(&state.lifecycle.modes());
            state.swap(registry);
            // Every archive backs the route's compiler off, whatever its reason.
            if let Some(compiler) = &state.compiler {
                for (route_key, reason) in archived_routes {
                    compiler.archived(&route_key, &reason);
                }
            }
        }
    }
}

/// The compiler's view of the mounted modules: which template route a prompt belongs to, and,
/// when a synthesis LLM can revise templates, the active template modules and the embedder that
/// nominates a prompt route for one (docs/V2_PROPOSAL.md 8.4).
struct Mounted {
    registry: Arc<Registry>,
    near: Option<NearTemplates>,
    embedder: Arc<Embedder>,
}

impl Catalog for Mounted {
    fn template_route(&self, system: &str, response_format: &str) -> Option<String> {
        self.registry.template_route(system, response_format)
    }

    fn templates(&self, response_format: &str) -> Vec<NearTemplate> {
        self.near.as_ref().map_or_else(Vec::new, |near| near.of_format(response_format))
    }

    fn embed(&self, text: &str) -> Option<Vec<f32>> {
        self.embedder
            .embed(text)
            .map_err(|error| eprintln!("kascd: compiler: cannot embed a system prompt: {error}"))
            .ok()
    }
}

/// Tails the trace log and compiles one due route at a time. A first module mounts in shadow
/// through the same path as `/v1/reload`; a recompile mounts active, and then the module it
/// replaces is archived in one more registry swap.
async fn compile_loop(state: Arc<AppState>, compiler: Arc<Compiler>) {
    let mut ticks = tokio::time::interval(compiler.settings.interval);
    ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        ticks.tick().await;
        let registry = state.snapshot();
        let owned = RouteModule::of_routes(registry.modules(), &state.modules_dir);
        let polling = compiler.clone();
        let near = compiler.revises().then(|| NearTemplates::of(registry.modules(), &state.modules_dir));
        let catalog = Mounted { registry, near, embedder: state.embedder.clone() };
        let Ok(Some((route_key, trigger, job))) =
            tokio::task::spawn_blocking(move || polling.poll(&owned, &catalog)).await
        else {
            continue;
        };
        eprintln!("kascd: compiler: compiling {route_key} ({} path)", trigger.name());
        let WorkerOutcome::Compiled { module, detail } = compiler.compile(&route_key, trigger, job).await else {
            continue;
        };
        let mounted = match remount_dir(&state).await {
            Ok(mounted) if mounted.0.contains(&module) => mounted,
            Ok(mounted) => {
                let reason = format!("{module} was written but did not mount: {:?}", mounted.1);
                compiler.mount_failed(&route_key, trigger, &module, &reason);
                continue;
            }
            Err(error) => {
                let reason = format!("{module} was written but reload failed: {error}");
                compiler.mount_failed(&route_key, trigger, &module, &reason);
                continue;
            }
        };
        let mode = detail["mode"].as_str().unwrap_or("?");
        eprintln!(
            "kascd: compiler: mounted {module} {mode} ({}); {}",
            detail["template"].as_str().unwrap_or("?"),
            mounted.2
        );
        if let Some(replaced) = detail["replaces"].as_str() {
            let reason = detail["replaced_because"].as_str().unwrap_or("replaced by a recompile");
            retire(&state, replaced, reason).await;
        }
        compiler.compiled(&route_key);
    }
}

/// Archives a module a recompile replaced and remounts without it. Unlike a lifecycle archive,
/// the route's compiler keeps its traces and does not back off.
async fn retire(state: &AppState, name: &str, reason: &str) {
    let _mounting = state.mounting.lock().await;
    let (lifecycle, task_name, task_reason) = (state.lifecycle.clone(), name.to_string(), reason.to_string());
    match tokio::task::spawn_blocking(move || lifecycle.archive(&task_name, &task_reason)).await {
        Ok(Ok(Some(path))) => eprintln!("kascd: archived {name} to {}: {reason}", path.display()),
        Ok(Ok(None)) => return,
        Ok(Err(error)) => eprintln!("kascd: unmounted {name} ({reason}) but could not archive it: {error}"),
        Err(error) => {
            eprintln!("kascd: could not retire {name}: {error}");
            return;
        }
    }
    state.swap(state.snapshot().remount(&state.lifecycle.modes()));
}

/// Writes changed evidence to the sidecars every `PERSIST_INTERVAL`.
async fn persist_evidence(lifecycle: Arc<Lifecycle>) {
    loop {
        tokio::time::sleep(lifecycle::PERSIST_INTERVAL).await;
        let lifecycle = lifecycle.clone();
        let _ = tokio::task::spawn_blocking(move || lifecycle.flush()).await;
    }
}

async fn anthropic_messages(State(state): State<Arc<AppState>>, uri: Uri, headers: HeaderMap, body: Bytes) -> Response {
    chat(state, Protocol::Anthropic, uri, headers, body).await
}

async fn openai_chat(State(state): State<Arc<AppState>>, uri: Uri, headers: HeaderMap, body: Bytes) -> Response {
    chat(state, Protocol::OpenAi, uri, headers, body).await
}

async fn chat(state: Arc<AppState>, protocol: Protocol, uri: Uri, headers: HeaderMap, body: Bytes) -> Response {
    let start = Instant::now();
    record_outcome(&state, &headers);
    let (conversation, routing) = route_request(&state, protocol, &headers, &body).await;
    let latency_us = start.elapsed().as_micros() as u64;
    state.stats.count(&routing.outcome, latency_us);
    match &routing.outcome {
        Outcome::Hit { module, .. } => state.lifecycle.count(module, true),
        Outcome::Abstain { module, .. } => state.lifecycle.count(module, false),
        Outcome::Miss { .. } => {}
    }
    log_request(protocol, &routing, latency_us);
    // One coin per request an active module read: the route's uniform sample (docs/KASC_FORMAT.md).
    let read_by_module = routing.stage.is_some();
    let sampled = read_by_module && state.canaries.sample();
    let sample = sample_probability(read_by_module, sampled, state.canaries.rate());

    let mut answer_id = None;
    let mut response = match (&routing.outcome, &conversation) {
        (Outcome::Hit { module, answer, fingerprint, .. }, Some(conversation)) => {
            let rendered = protocol::render(protocol, &conversation.model, answer, conversation.stream);
            state.ledger.remember(&rendered.id, Answered { module: module.clone(), fingerprint: fingerprint.clone() });
            answer_id = Some(rendered.id);
            if sampled {
                let record = TraceRecord {
                    timestamp: trace::now_rfc3339(),
                    protocol,
                    status: "CANARY",
                    reason: format!("replayed HIT of {module}"),
                    route_key: routing.route_key.clone(),
                    prompt_key: routing.prompt_key.clone(),
                    response_format: routing.response_format.clone(),
                    arguments: routing.arguments.clone(),
                    system: conversation.system.clone(),
                    user_text: conversation.user_text.clone(),
                    request_messages: conversation.messages.clone(),
                    upstream_status: 0,
                    upstream_response: None,
                    upstream_body: None,
                    upstream_response_truncated: false,
                    sample,
                    shadow: Vec::new(),
                };
                let canary = Canary { protocol, module: module.clone(), answer: answer.clone(), record };
                tokio::spawn(replay(state.clone(), canary, uri, headers, body));
            }
            ([(header::CONTENT_TYPE, rendered.content_type)], rendered.body).into_response()
        }
        _ => {
            let (system, user_text, request_messages) =
                conversation.map_or((String::new(), None, Value::Null), |c| (c.system, c.user_text, c.messages));
            let record = TraceRecord {
                timestamp: trace::now_rfc3339(),
                protocol,
                status: status_name(&routing.outcome),
                reason: outcome_reason(&routing.outcome).to_string(),
                route_key: routing.route_key.clone(),
                prompt_key: routing.prompt_key.clone(),
                response_format: routing.response_format.clone(),
                arguments: routing.arguments.clone(),
                system,
                user_text,
                request_messages,
                upstream_status: 0,
                upstream_response: None,
                upstream_body: None,
                upstream_response_truncated: false,
                sample,
                shadow: routing.shadow.clone(),
            };
            forward(&state, Method::POST, &uri, &headers, body, Some(record)).await
        }
    };
    set_kasc_headers(response.headers_mut(), &routing, latency_us, answer_id);
    response
}

/// Credits an `X-Kasc-Outcome` report to the module that gave the answer it names.
fn record_outcome(state: &AppState, headers: &HeaderMap) {
    let Some(value) = headers.get(outcome::OUTCOME_HEADER) else { return };
    let parsed = value.to_str().map_err(|_| "X-Kasc-Outcome is not text".to_string()).and_then(outcome::parse);
    match parsed {
        Ok((passed, id)) => match state.ledger.take(&id) {
            Some(answered) => state.lifecycle.observe_outcome(&answered.module, &answered.fingerprint, passed),
            None => eprintln!("kascd: X-Kasc-Outcome for unknown or already reported id {id}; ignored"),
        },
        Err(error) => eprintln!("kascd: {error}; ignored"),
    }
}

/// A trace's `sample`: its probability of being in a uniform sample of its route's traffic.
/// While no active module reads a route, every request on it is traced: 1. After, a request
/// is in the sample when its coin came up (`rate`), and otherwise is not (`None`). The compiler
/// certifies modules on the sample only, so the coin must not depend on what the module did.
fn sample_probability(read_by_module: bool, sampled: bool, rate: f64) -> Option<f64> {
    match (read_by_module, sampled) {
        (false, _) => Some(1.0),
        (true, true) => Some(rate),
        (true, false) => None,
    }
}

/// A HIT to check against the upstream, and the trace its reply completes.
struct Canary {
    protocol: Protocol,
    module: String,
    answer: String,
    record: TraceRecord,
}

/// Sends the HIT's original request upstream, with the client's own headers, records whether
/// the reply equals the module's answer, and traces the reply as a `CANARY` line. Errors and
/// non-2xx replies are neither evidence nor traced. A reply with no text, or one cut at
/// `CANARY_REPLY_BYTES`, is no evidence for the lifecycle but is still traced: the sample must
/// keep the requests the module should not have answered.
async fn replay(state: Arc<AppState>, canary: Canary, uri: Uri, headers: HeaderMap, body: Bytes) {
    let Ok(_slot) = state.canary_slots.clone().try_acquire_owned() else {
        state.stats.canaries_skipped.fetch_add(1, Ordering::Relaxed);
        return;
    };
    state.stats.canaries_sent.fetch_add(1, Ordering::Relaxed);
    let path = uri.path_and_query().map_or("/", |p| p.as_str());
    let mut request = state.client.post(format!("{}{path}", state.upstream_url)).body(body);
    for (name, value) in &headers {
        let skipped = [header::HOST, header::CONTENT_LENGTH, header::ACCEPT_ENCODING];
        if forwardable(name) && !skipped.contains(name) && name != outcome::OUTCOME_HEADER {
            request = request.header(name, value);
        }
    }
    let fetched = async {
        let response = request.header(header::ACCEPT_ENCODING, "identity").send().await.map_err(|e| e.to_string())?;
        if !response.status().is_success() {
            return Err(format!("upstream answered {}", response.status()));
        }
        let event_stream = body_format(response.headers()).event_stream;
        let mut bytes = Vec::new();
        let mut stream = response.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|e| e.to_string())?;
            bytes.extend_from_slice(&chunk[..chunk.len().min(CANARY_REPLY_BYTES - bytes.len())]);
            if bytes.len() == CANARY_REPLY_BYTES {
                return Ok((String::from_utf8_lossy(&bytes).into_owned(), event_stream, true));
            }
        }
        let text = String::from_utf8(bytes).map_err(|_| "reply is not UTF-8".to_string())?;
        Ok((text, event_stream, false))
    }
    .await;
    let (text, event_stream, truncated) = match fetched {
        Ok(fetched) => fetched,
        Err(error) => {
            eprintln!("kascd: canary for {} gave no evidence: {error}", canary.module);
            return;
        }
    };
    let reply = (!truncated).then(|| protocol::reply_text(canary.protocol, &text, event_stream)).flatten();
    match &reply {
        Some(reply) => {
            if !state.lifecycle.observe_canary(&canary.module, &canary.answer, reply) {
                eprintln!(
                    "kascd: canary disagreed: {} answered {:?}, upstream {:?}",
                    canary.module, canary.answer, reply
                );
            }
        }
        None if truncated => eprintln!(
            "kascd: canary for {} gave no evidence: reply longer than {CANARY_REPLY_BYTES} bytes",
            canary.module
        ),
        None => eprintln!("kascd: canary for {} gave no evidence: reply has no text", canary.module),
    }
    state.traces.record(TraceRecord {
        upstream_status: 200,
        upstream_response: reply,
        upstream_body: Some(text),
        upstream_response_truncated: truncated,
        ..canary.record
    });
}

/// Parses and routes off the async workers: embedding blocks for milliseconds.
async fn route_request(
    state: &Arc<AppState>,
    protocol: Protocol,
    headers: &HeaderMap,
    body: &Bytes,
) -> (Option<protocol::Conversation>, Routing) {
    let unrouted = |reason: String| Routing {
        outcome: Outcome::Miss { reason },
        route_key: String::new(),
        prompt_key: String::new(),
        response_format: None,
        arguments: None,
        stage: None,
        embed_us: 0,
        reflex_us: 0,
        shadow: Vec::new(),
    };
    let conversation = match protocol::parse(protocol, body) {
        Ok(conversation) => conversation,
        Err(reason) => return (None, unrouted(reason)),
    };
    let meta = match read_meta(headers) {
        Ok(meta) => meta,
        Err(reason) => return (Some(conversation), unrouted(reason)),
    };
    let registry = state.snapshot();
    let embedder = state.embedder.clone();
    let routed = tokio::task::spawn_blocking(move || {
        let query = Query {
            system: &conversation.system,
            response_format: conversation.response_format.as_ref(),
            user_text: conversation.user_text.as_deref(),
            meta: meta.as_ref(),
        };
        let routing = registry.route(&query, &mut |text| embedder.embed(text));
        (conversation, routing)
    })
    .await;
    match routed {
        Ok((conversation, routing)) => (Some(conversation), routing),
        Err(error) => (None, unrouted(format!("router task failed: {error}"))),
    }
}

fn read_meta(headers: &HeaderMap) -> Result<Option<Map<String, Value>>, String> {
    let Some(raw) = headers.get(META_HEADER) else { return Ok(None) };
    let parsed = raw.to_str().ok().and_then(|text| serde_json::from_str::<Value>(text).ok());
    match parsed {
        Some(Value::Object(meta)) => Ok(Some(meta)),
        _ => Err("X-Kasc-Meta must be a JSON object, e.g. {\"field\": \"value\"}".to_string()),
    }
}

fn outcome_reason(outcome: &Outcome) -> &str {
    match outcome {
        Outcome::Hit { .. } => "",
        Outcome::Miss { reason } | Outcome::Abstain { reason, .. } => reason,
    }
}

fn log_request(protocol: Protocol, routing: &Routing, latency_us: u64) {
    let module = match &routing.outcome {
        Outcome::Hit { module, .. } | Outcome::Abstain { module, .. } => module.as_str(),
        Outcome::Miss { .. } => "-",
    };
    eprintln!(
        "kascd: {} {:?} module={module} latency_us={latency_us} embed_us={} reflex_us={} reason={:?}",
        status_name(&routing.outcome),
        protocol,
        routing.embed_us,
        routing.reflex_us,
        outcome_reason(&routing.outcome)
    );
}

fn set_kasc_headers(headers: &mut HeaderMap, routing: &Routing, latency_us: u64, answer_id: Option<String>) {
    let mut set = |name: &'static str, value: String| {
        if let Ok(value) = HeaderValue::from_str(&value) {
            headers.insert(HeaderName::from_static(name), value);
        }
    };
    set("x-kasc-status", status_name(&routing.outcome).to_string());
    set("x-kasc-latency-us", latency_us.to_string());
    set("x-kasc-embed-us", routing.embed_us.to_string());
    set("x-kasc-reflex-us", routing.reflex_us.to_string());
    match &routing.outcome {
        Outcome::Hit { module, .. } => set("x-kasc-module", module.clone()),
        Outcome::Abstain { module, reason } => {
            set("x-kasc-module", module.clone());
            set("x-kasc-reason", reason.clone());
        }
        Outcome::Miss { reason } => set("x-kasc-reason", reason.clone()),
    }
    if let Some(stage) = routing.stage {
        set("x-kasc-stage", if stage == Stage::FastLane { "0" } else { "1" }.to_string());
    }
    if let Some(id) = answer_id {
        set(outcome::ID_HEADER, id);
    }
}

async fn pass_through(
    State(state): State<Arc<AppState>>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    record_outcome(&state, &headers);
    forward(&state, method, &uri, &headers, body, None).await
}

/// Sends the request upstream with its headers and body untouched and streams the response
/// back as it arrives. With a trace record, the response is also captured into the trace log,
/// and `Accept-Encoding` is narrowed to codings the trace writer can decode.
async fn forward(
    state: &AppState,
    method: Method,
    uri: &Uri,
    headers: &HeaderMap,
    body: Bytes,
    record: Option<TraceRecord>,
) -> Response {
    let path = uri.path_and_query().map_or("/", |p| p.as_str());
    let url = format!("{}{path}", state.upstream_url);
    let mut request = state.client.request(method, &url).body(body);
    for (name, value) in headers {
        if !forwardable(name) || name == header::HOST || name == header::CONTENT_LENGTH {
            continue;
        }
        if name == header::ACCEPT_ENCODING && record.is_some() {
            if let Some(decodable) = decodable_codings(value) {
                request = request.header(name, decodable);
            }
            continue;
        }
        request = request.header(name, value);
    }
    let upstream = match request.send().await {
        Ok(upstream) => upstream,
        Err(error) => {
            let message = format!("kascd could not reach upstream {url}: {error}");
            eprintln!("kascd: {message}");
            if let Some(mut record) = record {
                record.upstream_body = Some(message.clone());
                state.traces.record(record);
            }
            let error = json!({"type": "error", "error": {"type": "upstream_unreachable", "message": message}});
            return (StatusCode::BAD_GATEWAY, Json(error)).into_response();
        }
    };
    let mut response = Response::builder().status(upstream.status());
    for (name, value) in upstream.headers() {
        if forwardable(name) {
            response = response.header(name, value);
        }
    }
    let body = match record {
        Some(mut record) => {
            record.upstream_status = upstream.status().as_u16();
            let format = body_format(upstream.headers());
            Body::from_stream(CapturedBody::new(upstream.bytes_stream(), state.traces.clone(), record, format))
        }
        None => Body::from_stream(upstream.bytes_stream()),
    };
    response.body(body).unwrap_or_else(|e| (StatusCode::BAD_GATEWAY, e.to_string()).into_response())
}

fn forwardable(name: &HeaderName) -> bool {
    !HOP_BY_HOP.contains(&name.as_str())
}

/// The client's `Accept-Encoding` list without codings the trace writer cannot decode (`br`,
/// `zstd`, `*`); unchanged when it only names decodable ones. `None` when nothing is left,
/// which leaves the upstream to send the body unencoded.
fn decodable_codings(accept_encoding: &HeaderValue) -> Option<HeaderValue> {
    let listed = accept_encoding.to_str().ok()?;
    let kept: Vec<&str> = listed
        .split(',')
        .map(str::trim)
        .filter(|entry| {
            let coding = entry.split(';').next().unwrap_or_default().trim().to_ascii_lowercase();
            trace::DECODABLE_ENCODINGS.contains(&coding.as_str())
        })
        .collect();
    if kept.is_empty() {
        return None;
    }
    HeaderValue::from_str(&kept.join(", ")).ok()
}

fn body_format(headers: &HeaderMap) -> BodyFormat {
    let text = |name| headers.get(name).and_then(|v| v.to_str().ok());
    BodyFormat {
        content_encoding: text(header::CONTENT_ENCODING).map(str::to_string),
        event_stream: text(header::CONTENT_TYPE).is_some_and(|t| t.starts_with("text/event-stream")),
    }
}

async fn health(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({"status": "ok", "pid": std::process::id(), "modules": state.snapshot().module_names().len()}))
}

async fn stats(State(state): State<Arc<AppState>>) -> Json<Value> {
    let counts = &state.stats;
    let registry = state.snapshot();
    Json(json!({
        "hit": counts.hits.load(Ordering::Relaxed),
        "miss": counts.misses.load(Ordering::Relaxed),
        "abstain": counts.abstains.load(Ordering::Relaxed),
        "modules": registry.module_names(),
        "p50_hit_latency_us": counts.p50_hit_latency_us(),
        "trace_dropped": state.traces.dropped(),
        "uptime_s": state.started.elapsed().as_secs(),
        "upstream": state.upstream_url,
        "modules_by_mode": {"active": registry.count(Mode::Active), "shadow": registry.count(Mode::Shadow)},
        "canary_rate": state.canaries.rate(),
        "canaries_sent": counts.canaries_sent.load(Ordering::Relaxed),
        "canaries_skipped": counts.canaries_skipped.load(Ordering::Relaxed),
        "compile_enabled": state.compiler.is_some(),
        "compiler": state.compiler.as_ref().map_or(json!({"enabled": false}), |c| c.describe()),
    }))
}

/// One row per mounted module with its lifecycle evidence: what `kascd modules` prints.
async fn module_rows(State(state): State<Arc<AppState>>) -> Json<Value> {
    let registry = state.snapshot();
    let rows: Vec<Value> = registry
        .modules()
        .map(|(module, mode)| {
            let evidence = state.lifecycle.state(&module.name);
            let evidence = evidence.as_ref();
            json!({
                "name": module.name,
                "mode": lifecycle::mode_name(mode),
                "scope": module.abi.scope,
                "route_key": module.route_key(),
                "regime": module.sections["kasc.receipt"]["regime"],
                "template": module.sections["kasc.abi"]["template"],
                "since": evidence.map(|e| &e.since),
                "reason": evidence.map(|e| &e.reason),
                "hits": evidence.map_or(0, |e| e.hits),
                "abstains": evidence.map_or(0, |e| e.abstains),
                "shadow": evidence.map(|e| &e.shadow),
                "canary_agreement": evidence.and_then(|e| e.canary.agreement()),
                "canaries": evidence.map_or(0, |e| e.canary.recent.len()),
                "outcomes": evidence.map(|e| json!({"pass": e.outcomes.pass, "fail": e.outcomes.fail})),
                "artifact_sha256": module.sha256,
                "size_bytes": module.file_bytes,
            })
        })
        .collect();
    Json(json!({"modules": rows}))
}

/// Re-reads `modules/` and swaps the registry in one step: new files mount, deleted files
/// unmount, and requests already in flight finish on the registry they started with. Modules
/// still on disk keep their mode and evidence (lifecycle.rs).
async fn reload(State(state): State<Arc<AppState>>) -> Response {
    match remount_dir(&state).await {
        Ok((modules, failed, _)) => Json(json!({"modules": modules, "failed": failed})).into_response(),
        Err(error) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": error}))).into_response(),
    }
}

/// Mounted names, load failures and a description, after re-reading `modules/` under the
/// mounting lock; on error the current modules stay.
async fn remount_dir(state: &AppState) -> Result<(Vec<String>, Vec<Value>, String), String> {
    let _mounting = state.mounting.lock().await;
    let (dir, dim, lifecycle) = (state.modules_dir.clone(), state.embedder.dim(), state.lifecycle.clone());
    let loaded = tokio::task::spawn_blocking(move || {
        router::load_dir(&dir, dim).map(|(modules, failures)| {
            let modes = lifecycle.mount(modules.iter().map(|m| m.metadata()));
            (Registry::new(modules, &modes), failures)
        })
    })
    .await;
    let (registry, failures) = match loaded {
        Ok(Ok(result)) => result,
        Ok(Err(error)) => {
            return Err(format!(
                "cannot read modules dir {}: {error}; kept the current modules",
                state.modules_dir.display()
            ))
        }
        Err(error) => return Err(error.to_string()),
    };
    let modules = registry.module_names();
    let described = describe_modes(&registry);
    state.swap(registry);
    let failed: Vec<Value> =
        failures.iter().map(|f| json!({"file": f.path.display().to_string(), "error": f.error})).collect();
    eprintln!("kascd: reloaded {described}; {} file(s) failed to mount", failed.len());
    Ok((modules, failed, described))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_request_is_sampled_until_a_module_reads_its_route_then_one_in_rate() {
        assert_eq!(sample_probability(false, false, 0.02), Some(1.0));
        assert_eq!(sample_probability(false, true, 0.02), Some(1.0));
        assert_eq!(sample_probability(true, true, 0.02), Some(0.02));
        assert_eq!(sample_probability(true, false, 0.02), None);
    }

    #[test]
    fn traced_requests_only_accept_codings_the_trace_writer_decodes() {
        let narrowed = |listed: &'static str| decodable_codings(&HeaderValue::from_static(listed));
        assert_eq!(narrowed("gzip").unwrap(), "gzip");
        assert_eq!(narrowed("gzip, deflate, br, zstd").unwrap(), "gzip, deflate");
        assert_eq!(narrowed("br;q=1.0, GZIP;q=0.5, *;q=0.1").unwrap(), "GZIP;q=0.5");
        assert_eq!(narrowed("br, zstd"), None);
    }
}
