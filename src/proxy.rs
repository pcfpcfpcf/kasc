//! Seam 1 + Seam 2: the HTTP front door. Chat requests are routed; a HIT is answered locally
//! in the caller's protocol, MISS and ABSTAIN stream to the upstream untouched and are traced.
//! Every other path is passed straight through, so auxiliary endpoints keep working.

use std::collections::{HashMap, VecDeque};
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

use crate::embed::Embedder;
use crate::home::{Home, PidFile};
use crate::protocol::{self, Protocol};
use crate::router::{Outcome, Query, Registry, Routing, Stage};
use crate::trace::{self, BodyFormat, CapturedBody, TraceObserver, TraceRecord};

const MAX_REQUEST_BYTES: usize = 64 * 1024 * 1024;
const UPSTREAM_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const HIT_LATENCY_WINDOW: usize = 4096;
const META_HEADER: &str = "x-kasc-meta";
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
    pub compile_enabled: bool,
    /// Started by `kascd start`: write `kascd.pid` once bound, remove it on a clean exit.
    pub daemonized: bool,
}

struct AppState {
    /// Swapped whole on reload; requests keep the snapshot they started with.
    registry: RwLock<Arc<Registry>>,
    embedder: Arc<Embedder>,
    modules_dir: PathBuf,
    upstream_url: String,
    canary_rate: f64,
    compile_enabled: bool,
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
    /// Module name -> HITs and ABSTAINs since start; only mounted names are kept.
    per_module: Mutex<HashMap<String, ModuleCounts>>,
}

#[derive(Default, Clone, Copy)]
struct ModuleCounts {
    hits: u64,
    abstains: u64,
}

impl Stats {
    fn count(&self, outcome: &Outcome, latency_us: u64) {
        match outcome {
            Outcome::Hit { module, .. } => {
                self.hits.fetch_add(1, Ordering::Relaxed);
                let mut recent = self.recent_hit_latency_us.lock().unwrap_or_else(|p| p.into_inner());
                if recent.len() == HIT_LATENCY_WINDOW {
                    recent.pop_front();
                }
                recent.push_back(latency_us);
                self.per_module.lock().unwrap_or_else(|p| p.into_inner()).entry(module.clone()).or_default().hits += 1;
            }
            Outcome::Miss { .. } => {
                self.misses.fetch_add(1, Ordering::Relaxed);
            }
            Outcome::Abstain { module, .. } => {
                self.abstains.fetch_add(1, Ordering::Relaxed);
                self.per_module
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .entry(module.clone())
                    .or_default()
                    .abstains += 1;
            }
        }
    }

    fn module_counts(&self, name: &str) -> ModuleCounts {
        self.per_module.lock().unwrap_or_else(|p| p.into_inner()).get(name).copied().unwrap_or_default()
    }

    /// Drops the counts of modules that are no longer mounted, so the map stays bounded.
    fn retain_modules(&self, mounted: &[String]) {
        self.per_module.lock().unwrap_or_else(|p| p.into_inner()).retain(|name, _| mounted.contains(name));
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

pub async fn serve(config: ServeConfig, embedder: Arc<Embedder>, registry: Registry) -> Result<(), String> {
    let trace_log = config.home.trace_log();
    let traces = TraceObserver::start(&trace_log, trace::CHANNEL_CAPACITY)
        .await
        .map_err(|e| format!("cannot open trace log {}: {e}", trace_log.display()))?;
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(UPSTREAM_CONNECT_TIMEOUT)
        .build()
        .map_err(|e| format!("cannot build the upstream HTTP client: {e}"))?;
    let state = Arc::new(AppState {
        registry: RwLock::new(Arc::new(registry)),
        embedder,
        modules_dir: config.home.modules_dir(),
        upstream_url: config.upstream_url.trim_end_matches('/').to_string(),
        canary_rate: config.canary_rate,
        compile_enabled: config.compile_enabled,
        started: Instant::now(),
        client,
        stats: Stats::default(),
        traces,
    });
    let app = Router::new()
        .route("/v1/messages", post(anthropic_messages))
        .route("/v1/chat/completions", post(openai_chat))
        .route("/health", get(health))
        .route("/v1/stats", get(stats))
        .route("/v1/reload", post(reload))
        .route("/v1/modules", get(modules))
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
        "kascd: listening on {bound} -> upstream {}; modules {:?}; traces {}",
        state.upstream_url,
        state.snapshot().module_names(),
        state.traces.path().display()
    );
    let served = axum::serve(listener, app).with_graceful_shutdown(shutdown_requested()).await;
    // In-flight responses have finished, so every trace they produce is already queued.
    state.traces.close().await;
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
}

async fn anthropic_messages(State(state): State<Arc<AppState>>, uri: Uri, headers: HeaderMap, body: Bytes) -> Response {
    chat(state, Protocol::Anthropic, uri, headers, body).await
}

async fn openai_chat(State(state): State<Arc<AppState>>, uri: Uri, headers: HeaderMap, body: Bytes) -> Response {
    chat(state, Protocol::OpenAi, uri, headers, body).await
}

async fn chat(state: Arc<AppState>, protocol: Protocol, uri: Uri, headers: HeaderMap, body: Bytes) -> Response {
    let start = Instant::now();
    let (conversation, routing) = route_request(&state, protocol, &headers, &body).await;
    let latency_us = start.elapsed().as_micros() as u64;
    state.stats.count(&routing.outcome, latency_us);
    log_request(protocol, &routing, latency_us);

    let mut response = match (&routing.outcome, &conversation) {
        (Outcome::Hit { answer, .. }, Some(conversation)) => {
            let rendered = protocol::render(protocol, &conversation.model, answer, conversation.stream);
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
                system,
                user_text,
                request_messages,
                upstream_status: 0,
                upstream_response: None,
                upstream_body: None,
                upstream_response_truncated: false,
            };
            forward(&state, Method::POST, &uri, &headers, body, Some(record)).await
        }
    };
    set_kasc_headers(response.headers_mut(), &routing, latency_us);
    response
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
        stage: None,
        embed_us: 0,
        reflex_us: 0,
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

fn set_kasc_headers(headers: &mut HeaderMap, routing: &Routing, latency_us: u64) {
    let mut set = |name: &'static str, value: String| {
        if let Ok(value) = HeaderValue::from_str(&value) {
            headers.insert(HeaderName::from_static(name), value);
        }
    };
    set("x-kasc-status", status_name(&routing.outcome).to_string());
    set("x-kasc-latency-us", latency_us.to_string());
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
}

async fn pass_through(
    State(state): State<Arc<AppState>>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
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
    Json(json!({
        "hit": counts.hits.load(Ordering::Relaxed),
        "miss": counts.misses.load(Ordering::Relaxed),
        "abstain": counts.abstains.load(Ordering::Relaxed),
        "modules": state.snapshot().module_names(),
        "p50_hit_latency_us": counts.p50_hit_latency_us(),
        "trace_dropped": state.traces.dropped(),
        "uptime_s": state.started.elapsed().as_secs(),
        "upstream": state.upstream_url,
        "modules_by_mode": {"active": state.snapshot().module_names().len(), "shadow": 0},
        "canary_rate": state.canary_rate,
        "compile_enabled": state.compile_enabled,
    }))
}

/// One row per mounted module: what `kascd modules` prints.
async fn modules(State(state): State<Arc<AppState>>) -> Json<Value> {
    let registry = state.snapshot();
    let rows: Vec<Value> = registry
        .modules()
        .map(|module| {
            let counts = state.stats.module_counts(&module.name);
            json!({
                "name": module.name,
                "mode": "active",
                "route_key": module.abi.route_key,
                "regime": module.sections["kasc.receipt"]["regime"],
                "hits": counts.hits,
                "abstains": counts.abstains,
                "canary_agreement": null,
                "size_bytes": module.file_bytes,
            })
        })
        .collect();
    Json(json!({"modules": rows}))
}

/// Re-reads `--modules-dir` and swaps the registry in one step: new files mount, deleted files
/// unmount, and requests already in flight finish on the registry they started with.
async fn reload(State(state): State<Arc<AppState>>) -> Response {
    let (dir, dim) = (state.modules_dir.clone(), state.embedder.dim());
    let loaded = tokio::task::spawn_blocking(move || Registry::load_dir(&dir, dim)).await;
    let (registry, failures) = match loaded {
        Ok(Ok(result)) => result,
        Ok(Err(error)) => {
            let message =
                format!("cannot read modules dir {}: {error}; kept the current modules", state.modules_dir.display());
            return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": message}))).into_response();
        }
        Err(error) => {
            return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": error.to_string()}))).into_response()
        }
    };
    let modules = registry.module_names();
    *state.registry.write().unwrap_or_else(|p| p.into_inner()) = Arc::new(registry);
    state.stats.retain_modules(&modules);
    let failed: Vec<Value> =
        failures.iter().map(|f| json!({"file": f.path.display().to_string(), "error": f.error})).collect();
    eprintln!("kascd: reloaded {modules:?}; {} file(s) failed to mount", failed.len());
    Json(json!({"modules": modules, "failed": failed})).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn traced_requests_only_accept_codings_the_trace_writer_decodes() {
        let narrowed = |listed: &'static str| decodable_codings(&HeaderValue::from_static(listed));
        assert_eq!(narrowed("gzip").unwrap(), "gzip");
        assert_eq!(narrowed("gzip, deflate, br, zstd").unwrap(), "gzip, deflate");
        assert_eq!(narrowed("br;q=1.0, GZIP;q=0.5, *;q=0.1").unwrap(), "GZIP;q=0.5");
        assert_eq!(narrowed("br, zstd"), None);
    }
}
