//! Background compiler: tails `traces.jsonl`, keeps bounded per-route buckets of compilable
//! traces, decides when a route is due, and runs one `scripts/kasc_compile_worker.py` at a time.
//!
//! Each bucket keeps the route's samples (traces with a `sample` probability: a uniform random
//! sample of its traffic) apart from its other traces (requests the active module declined).
//! The worker certifies every module on samples it never trained on (docs/V2_PROPOSAL.md
//! section 8), so a full compile waits for `min_samples` of them.
//!
//! A prompt route whose system prompt is close in meaning to an active template module's source
//! prompt (`Catalog`, the embedder's cosine) is due on the revise path once it has
//! `REVISE_MIN_TRACES` traces: the worker writes a template that covers it, read by the old table
//! and certified on the source deployment's samples (docs/V2_PROPOSAL.md 8.3, 8.4).
//! A route with no mounted module is due on the cold path (the same request, case and
//! whitespace folded, answered alike `COLD_REPEATS` times, and not a JSON object) or the full path (`min_samples`
//! samples, two replies that each recur `MIN_PER_REPLY` times); the worker writes a shadow
//! module. A route whose one active module is an `embed_head` kascd compiled is due for a
//! recompile once its traces grow `RECOMPILE_GROWTH` times past the module's; the worker writes
//! an active module that replaces it. A refusal, a worker error and an archive of the route's
//! module each write a negative receipt (archives write their own) and back the route off until
//! its trace count doubles (less, for a near miss of the certificate the worker reports), at most
//! `MAX_TRIES` times per run.
//!
//! kascd only passes the `[compiler]` table through: it holds no driver for any LLM vendor.

use std::collections::{HashMap, VecDeque};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Mutex;
use std::time::Duration;

use serde::Deserialize;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, BufReader};

use crate::home::{write_atomically, CompilerConfig, Home, SynthesisBackend};
use crate::kasc::{Kasc, Mode, Scope};
use crate::lifecycle::compact_utc;
use crate::trace::now_rfc3339;

pub const DEFAULT_INTERVAL: Duration = Duration::from_secs(2);
pub const WORKER_TIMEOUT: Duration = Duration::from_secs(300);
pub const COLD_REPEATS: usize = 3;
pub const MIN_PER_REPLY: usize = 4;
pub const MAX_TRIES: u32 = 4;
/// A refusal backs a route off until its traces grow this many times, unless the worker reports a
/// near miss of the certificate and the smaller growth at which it would pass (`retry_growth`).
pub const BACKOFF_GROWTH: f64 = 2.0;
/// A prompt route is nominated for the active template module whose source prompt is closest to
/// its own by the embedder's cosine, if at least this close (R7's tau, docs/V2_PROPOSAL.md 8.4).
pub const REVISE_MIN_COSINE: f64 = 0.8456;
/// Traces of a nominated route before it is revised: the LLM sees them, and the module it writes
/// must agree with every one it answers.
pub const REVISE_MIN_TRACES: usize = 8;
/// A recompile is due once the route has this many times the traces its module was compiled at.
pub const RECOMPILE_GROWTH: u64 = 2;
/// Traces kept per route that are not samples (the active module's declines), newest first.
pub const MAX_TRACES_PER_ROUTE: usize = 512;
/// Samples kept per route, newest first; `min_samples` may not exceed it.
pub const MAX_SAMPLES_PER_ROUTE: usize = 4096;
/// The share of samples the worker sets aside to certify (by a hash of each sample); the rest fit.
pub const CERTIFY_SHARE: f64 = 0.4;
/// A full compile waits until the certify share should hold this many times the clean answers a
/// certificate needs, so a module that makes no errors certifies almost surely (at 1.5, the
/// certify samples fall short with probability under 1e-4 at epsilon = delta = 5%).
pub const SAMPLE_MARGIN: f64 = 1.5;
pub const MAX_ROUTES: usize = 256;
/// Text held across every bucket; past it the route with the most declined traces drops its
/// oldest, and samples go only when no route has any.
pub const MAX_BUCKET_BYTES: usize = 64 << 20;
/// Longer requests or replies are cut to this length, not dropped: a sample must keep the
/// requests a module should not answer. The embedder reads 512 tokens, far fewer bytes.
pub const MAX_TEXT_BYTES: usize = 8 << 10;
pub const MAX_REPLY_BYTES: usize = 4 << 10;
const MAX_OOD_TEXTS: usize = 256;
const MAX_PRIOR_FAILURES: usize = MAX_TRIES as usize;
const READ_CHUNK: usize = 16 << 20;
const MAX_WORKER_STDOUT: u64 = 1 << 20;
const COMPILE_DIR: &str = "compile";
const RECOMPILABLE_TEMPLATE: &str = "embed_head";

/// Everything the worker needs that kascd knows; built once at startup.
#[derive(Debug, Clone)]
pub struct Settings {
    pub python: String,
    pub worker: PathBuf,
    pub home: Home,
    pub embedder_dir: PathBuf,
    pub config: CompilerConfig,
    /// kascd's own address, for the worker's loop guard.
    pub listen: String,
    pub interval: Duration,
    /// Samples a route needs before a full compile or a recompile (`min_samples`).
    pub min_samples: usize,
}

/// Samples a route needs before the worker can certify error <= `epsilon` with confidence
/// 1 - `delta`; `Err` when that is more than a route keeps.
pub fn min_samples(epsilon: f64, delta: f64) -> Result<usize, String> {
    // Clean answers for a one-sided Clopper-Pearson bound at epsilon: (1 - epsilon)^n <= delta.
    let clean_answers = (delta.ln() / (-epsilon).ln_1p()).ceil();
    let samples = (SAMPLE_MARGIN * clean_answers / CERTIFY_SHARE).ceil() as usize;
    if samples > MAX_SAMPLES_PER_ROUTE {
        return Err(format!(
            "[compiler] epsilon = {epsilon}, delta = {delta} needs {samples} samples per route to certify, more than \
             the {MAX_SAMPLES_PER_ROUTE} a route keeps; raise epsilon or delta"
        ));
    }
    Ok(samples)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Trigger {
    Cold,
    Full,
    Recompile,
    Revise,
}

impl Trigger {
    pub fn name(self) -> &'static str {
        match self {
            Trigger::Cold => "cold",
            Trigger::Full => "full",
            Trigger::Recompile => "recompile",
            Trigger::Revise => "revise",
        }
    }
}

/// An active template module a prompt route may be revised into or adopted by
/// (docs/V2_PROPOSAL.md 8.3, 8.4).
#[derive(Debug, Clone, PartialEq)]
pub struct NearTemplate {
    pub module: String,
    pub path: PathBuf,
    /// The prompt route the module was compiled from: its samples certify the revision.
    pub source_route_key: String,
    /// The embedder's cosine between the route's system prompt and the source route's; 0 until a
    /// route is nominated.
    pub cosine: f64,
}

/// What the compiler asks about prompts: the template route a system prompt and response format
/// are an instance of, the active template modules of a response format, and a system prompt's
/// embedding. A plain function answers the first, and has no templates and no embedder.
pub trait Catalog {
    fn template_route(&self, system: &str, response_format: &str) -> Option<String>;

    fn templates(&self, _response_format: &str) -> Vec<NearTemplate> {
        Vec::new()
    }

    /// The embedder's unit vector for `text`, or None.
    fn embed(&self, _text: &str) -> Option<Vec<f32>> {
        None
    }
}

impl<F: Fn(&str, &str) -> Option<String>> Catalog for F {
    fn template_route(&self, system: &str, response_format: &str) -> Option<String> {
        self(system, response_format)
    }
}

/// The active template modules, with the response format each was written for.
pub struct NearTemplates(Vec<(String, NearTemplate)>);

impl NearTemplates {
    pub fn of<'a>(modules: impl Iterator<Item = (&'a Kasc, Mode)>, modules_dir: &Path) -> NearTemplates {
        let active = modules.filter(|(module, mode)| *mode == Mode::Active && module.abi.scope == Scope::Route);
        let near = active.filter_map(|(module, _)| {
            let format = module.template.as_ref()?.response_format.clone();
            let source = module.sections.get("kasc.receipt")?["source_route_key"].as_str()?.to_string();
            let path = modules_dir.join(format!("{}.kasc", module.name));
            Some((format, NearTemplate { module: module.name.clone(), path, source_route_key: source, cosine: 0.0 }))
        });
        NearTemplates(near.collect())
    }

    /// The modules whose template keeps `response_format`.
    pub fn of_format(&self, response_format: &str) -> Vec<NearTemplate> {
        self.0.iter().filter(|(format, _)| format == response_format).map(|(_, near)| near.clone()).collect()
    }
}

/// What the compiler may do on a route that has mounted modules.
#[derive(Debug, Clone, PartialEq)]
pub enum RouteModule {
    /// A module is still in shadow: wait for its promotion or archive.
    Pending,
    /// Nothing this compiler recompiles (hand-copied, WSP, several modules): leave it alone.
    Fixed,
    /// One active `embed_head` kascd compiled at round `round`, when the route had
    /// `seen_at_compile` traces.
    Recompilable { name: String, path: PathBuf, round: u32, seen_at_compile: u64 },
}

impl RouteModule {
    /// The compiler's view of every route that has route-scoped modules mounted from `modules_dir`.
    pub fn of_routes<'a>(
        modules: impl Iterator<Item = (&'a Kasc, Mode)>,
        modules_dir: &Path,
    ) -> HashMap<String, RouteModule> {
        let mut routes: HashMap<String, Vec<(&Kasc, Mode)>> = HashMap::new();
        for (module, mode) in modules.filter(|(module, _)| module.abi.scope == Scope::Route) {
            if let Some(key) = module.route_key() {
                routes.entry(key.to_string()).or_default().push((module, mode));
            }
        }
        routes.into_iter().map(|(key, mounted)| (key, RouteModule::of(&mounted, modules_dir))).collect()
    }

    fn of(mounted: &[(&Kasc, Mode)], modules_dir: &Path) -> RouteModule {
        if mounted.iter().any(|(_, mode)| *mode == Mode::Shadow) {
            return RouteModule::Pending;
        }
        let [(module, _)] = mounted else { return RouteModule::Fixed };
        let template = module.sections.get("kasc.abi").and_then(|abi| abi["template"].as_str());
        let receipt = module.sections.get("kasc.receipt");
        let seen = receipt.and_then(|r| r["route_traces_seen"].as_u64());
        match (template, seen) {
            (Some(RECOMPILABLE_TEMPLATE), Some(seen)) => RouteModule::Recompilable {
                name: module.name.clone(),
                path: modules_dir.join(format!("{}.kasc", module.name)),
                round: receipt.and_then(|r| r["round"].as_u64()).unwrap_or(0) as u32,
                seen_at_compile: seen,
            },
            _ => RouteModule::Fixed,
        }
    }
}

struct Example {
    timestamp: String,
    text: String,
    reply: String,
    /// The text is a JSON object: a rule over fields, which the cold path cannot tell apart by
    /// embedding (docs/V2_PROPOSAL.md 8.2).
    json_object: bool,
}

impl Example {
    fn bytes(&self) -> usize {
        self.timestamp.len() + self.text.len() + self.reply.len()
    }

    fn to_json(&self) -> Value {
        json!({"timestamp": self.timestamp, "text": self.text, "reply": self.reply})
    }
}

#[derive(Default)]
struct Bucket {
    system: String,
    /// The route's response format as canonical JSON; a template written for it keeps it.
    response_format: Option<String>,
    /// Traces that are not samples: what the active module declined.
    examples: VecDeque<Example>,
    /// A uniform random sample of the route's traffic (`sample` set).
    samples: VecDeque<Example>,
    /// Compilable traces ever seen for this route in this run.
    seen: u64,
    /// `seen` when this bucket was last found not due; unchanged means nothing to do.
    checked: u64,
    tries: u32,
    retry_at: u64,
    prior_failures: Vec<Value>,
    /// A revision of this route was refused: it takes the other paths from now on.
    revise_refused: bool,
    /// The embedder's vector of `system`, computed once a template module could adopt the route.
    embedding: Option<Vec<f32>>,
    touched: u64,
}

impl Bucket {
    fn format(&self) -> &str {
        self.response_format.as_deref().unwrap_or("")
    }

    fn traces(&self) -> impl Iterator<Item = &Example> {
        self.examples.iter().chain(&self.samples)
    }

    /// Full (or Recompile, the caller's choice): `min_samples` samples and two replies that each
    /// recur `MIN_PER_REPLY` times. Cold: one folded request seen `COLD_REPEATS` times, always
    /// with one reply, and not a JSON object. An empty reply (a tool call, no text) is no answer
    /// a module could give.
    fn trigger(&self, min_samples: usize) -> Option<Trigger> {
        let mut replies: HashMap<&str, usize> = HashMap::new();
        for example in self.traces().filter(|e| !e.reply.trim().is_empty()) {
            *replies.entry(example.reply.trim()).or_default() += 1;
        }
        let recurring = replies.values().filter(|&&n| n >= MIN_PER_REPLY).count();
        if self.samples.len() >= min_samples && recurring >= 2 {
            return Some(Trigger::Full);
        }
        let mut requests: HashMap<String, (usize, &str, bool)> = HashMap::new();
        for example in self.traces().filter(|e| !e.reply.trim().is_empty() && !e.json_object) {
            let entry = requests.entry(fold(&example.text)).or_insert((0, example.reply.as_str(), true));
            entry.0 += 1;
            entry.2 &= entry.1 == example.reply;
        }
        requests.values().any(|&(n, _, consistent)| n >= COLD_REPEATS && consistent).then_some(Trigger::Cold)
    }
}

/// The fields of a trace line the compiler reads; the rest is skipped.
#[derive(Deserialize)]
struct TraceLine {
    #[serde(default)]
    timestamp: String,
    status: String,
    route_key: String,
    #[serde(default)]
    system: String,
    #[serde(default)]
    response_format: Option<String>,
    user_text: Option<String>,
    upstream_status: u16,
    upstream_response: Option<String>,
    #[serde(default)]
    sample: Option<f64>,
}

#[derive(Default)]
pub struct Buckets {
    routes: HashMap<String, Bucket>,
    bytes: usize,
    clock: u64,
    /// What `due` last nominated each candidate prompt route for (`nominate`).
    nominated: HashMap<String, NearTemplate>,
}

impl Buckets {
    /// Adds one trace line if it is compilable: a MISS, ABSTAIN or CANARY on a route, with user
    /// text and a 200 reply. A reply with no text is kept as empty: no module may answer it.
    pub fn observe(&mut self, line: &str) {
        let Ok(trace) = serde_json::from_str::<TraceLine>(line) else { return };
        let Some(text) = trace.user_text.filter(|t| !t.is_empty()) else { return };
        let compilable = matches!(trace.status.as_str(), "MISS" | "ABSTAIN" | "CANARY")
            && trace.upstream_status == 200
            && trace.route_key.starts_with("sha256:");
        if !compilable {
            return;
        }
        if !self.routes.contains_key(&trace.route_key) && self.routes.len() >= MAX_ROUTES {
            self.evict_stalest_route();
        }
        self.clock += 1;
        let bucket = self.routes.entry(trace.route_key).or_default();
        bucket.touched = self.clock;
        bucket.seen += 1;
        if bucket.system.is_empty() {
            bucket.system = trace.system;
            bucket.response_format = trace.response_format;
        }
        let reply = trace.upstream_response.unwrap_or_default();
        let json_object = serde_json::from_str::<Value>(&text).is_ok_and(|v| v.is_object());
        let (text, reply) = (cut(text, MAX_TEXT_BYTES), cut(reply, MAX_REPLY_BYTES));
        let example = Example { timestamp: trace.timestamp, text, reply, json_object };
        self.bytes += example.bytes();
        let (kept, cap) = match trace.sample.is_some_and(|p| p > 0.0) {
            true => (&mut bucket.samples, MAX_SAMPLES_PER_ROUTE),
            false => (&mut bucket.examples, MAX_TRACES_PER_ROUTE),
        };
        kept.push_back(example);
        if kept.len() > cap {
            self.bytes -= kept.pop_front().map_or(0, |e| e.bytes());
        }
        while self.bytes > MAX_BUCKET_BYTES && self.drop_oldest() {}
    }

    /// Drops the oldest declined trace of the route with the most; samples only when no route
    /// has any declined trace left. `false` when every bucket is empty.
    fn drop_oldest(&mut self) -> bool {
        let declined = self.routes.values_mut().max_by_key(|b| b.examples.len()).and_then(|b| b.examples.pop_front());
        let dropped = declined
            .or_else(|| self.routes.values_mut().max_by_key(|b| b.samples.len()).and_then(|b| b.samples.pop_front()));
        dropped.map(|example| self.bytes -= example.bytes()).is_some()
    }

    fn evict_stalest_route(&mut self) {
        let stalest = self.routes.iter().min_by_key(|(_, b)| b.touched).map(|(k, _)| k.clone());
        if let Some(bucket) = stalest.and_then(|key| self.routes.remove(&key)) {
            self.bytes -= bucket.traces().map(Example::bytes).sum::<usize>();
        }
    }

    /// The due route with the most traces, if any. `owned` describes the routes that have
    /// mounted modules; a route not in it has none. `catalog` names the template route a system
    /// prompt and response format belong to: a prompt route that belongs to one is served by its
    /// module and is not compiled on its own. A prompt route nominated for an active template
    /// module is due on the revise path instead of its own (docs/V2_PROPOSAL.md 8.3, 8.4).
    pub fn due(
        &mut self,
        owned: &HashMap<String, RouteModule>,
        catalog: &dyn Catalog,
        min_samples: usize,
    ) -> Option<(String, Trigger)> {
        self.nominated = self.nominate(owned, catalog, min_samples);
        let mut best: Option<(u64, String, Trigger)> = None;
        for (key, bucket) in &mut self.routes {
            if bucket.seen == bucket.checked {
                continue;
            }
            // Not marked checked either: once that template's module goes, this route is due again.
            if !owned.contains_key(key) && catalog.template_route(&bucket.system, bucket.format()).is_some() {
                continue;
            }
            let revisable = self.nominated.contains_key(key);
            // Not marked checked: once the route's module changes, it must be looked at again.
            let recompile = match owned.get(key) {
                None => false,
                Some(RouteModule::Recompilable { seen_at_compile, .. })
                    if bucket.seen >= RECOMPILE_GROWTH * (*seen_at_compile).max(1) =>
                {
                    true
                }
                Some(_) => continue,
            };
            if bucket.tries >= MAX_TRIES || bucket.seen < bucket.retry_at {
                bucket.checked = bucket.seen;
                continue;
            }
            let trigger = match (bucket.trigger(min_samples), recompile) {
                _ if revisable => Trigger::Revise,
                (Some(Trigger::Full), true) => Trigger::Recompile,
                (Some(trigger), false) => trigger,
                _ => {
                    bucket.checked = bucket.seen;
                    continue;
                }
            };
            // A due bucket stays unchecked: if another route goes first, it is next.
            if best.as_ref().is_none_or(|(seen, _, _)| bucket.seen > *seen) {
                best = Some((bucket.seen, key.clone(), trigger));
            }
        }
        best.map(|(_, key, trigger)| (key, trigger))
    }

    /// The worker job for `route_key`, for the worker to read from a file. `replacing` is the
    /// route's module for a recompile; `revising` the template module a revision rewrites, whose
    /// source route's samples it certifies on (the route's own traces are the LLM's examples).
    pub fn job(
        &self,
        route_key: &str,
        trigger: Trigger,
        replacing: Option<&RouteModule>,
        revising: Option<&NearTemplate>,
    ) -> Option<Value> {
        let bucket = self.routes.get(route_key)?;
        let mut ood: Vec<&str> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let mut others: Vec<&Bucket> =
            self.routes.iter().filter(|(k, _)| k.as_str() != route_key).map(|(_, b)| b).collect();
        others.sort_by_key(|b| std::cmp::Reverse(b.touched));
        for example in others.iter().flat_map(|b| b.traces().collect::<Vec<_>>().into_iter().rev()) {
            if ood.len() >= MAX_OOD_TEXTS {
                break;
            }
            if seen.insert(example.text.as_str()) {
                ood.push(&example.text);
            }
        }
        let mut job = json!({
            "route_key": route_key,
            "name": module_name(route_key, 0),
            "round": 0,
            "trigger": trigger.name(),
            "system": bucket.system,
            "response_format": bucket.response_format,
            "examples": bucket.examples.iter().map(Example::to_json).collect::<Vec<_>>(),
            "samples": bucket.samples.iter().map(Example::to_json).collect::<Vec<_>>(),
            "certify_share": CERTIFY_SHARE,
            "seen": bucket.seen,
            "ood_texts": ood,
            "prior_failures": bucket.prior_failures,
        });
        if let (Trigger::Recompile, Some(RouteModule::Recompilable { name, path, round, .. })) = (trigger, replacing) {
            job["name"] = json!(module_name(route_key, round + 1));
            job["round"] = json!(round + 1);
            job["replaces"] = json!({"name": name, "path": path});
        }
        if let (Trigger::Revise, Some(near)) = (trigger, revising) {
            let source = self.routes.get(&near.source_route_key)?;
            job["revises"] = json!({"name": near.module, "path": near.path, "source_route_key": near.source_route_key});
            job["source"] = json!({"system": source.system, "response_format": source.response_format});
            job["examples"] = json!(bucket.traces().map(Example::to_json).collect::<Vec<_>>());
            job["samples"] = json!(source.samples.iter().map(Example::to_json).collect::<Vec<_>>());
        }
        Some(job)
    }

    /// A failed attempt (refusal or worker error): back off until the trace count grows by
    /// `growth` (a near miss the worker reported), else by `BACKOFF_GROWTH`, never more.
    pub fn failed(&mut self, route_key: &str, failure: Value, growth: Option<f64>) -> (u32, u64) {
        let growth = growth.filter(|g| g.is_finite() && *g > 1.0).map_or(BACKOFF_GROWTH, |g| g.min(BACKOFF_GROWTH));
        let bucket = self.routes.entry(route_key.to_string()).or_default();
        bucket.tries += 1;
        bucket.retry_at = ((bucket.seen as f64 * growth).ceil() as u64).max(COLD_REPEATS as u64);
        if bucket.prior_failures.len() == MAX_PRIOR_FAILURES {
            bucket.prior_failures.remove(0);
        }
        bucket.prior_failures.push(failure);
        (bucket.tries, bucket.retry_at)
    }

    /// A revision of this route was refused: it takes the other paths from now on.
    pub fn revision_refused(&mut self, route_key: &str) {
        self.routes.entry(route_key.to_string()).or_default().revise_refused = true;
    }

    /// A module was compiled and mounted: the route starts its next round with every try.
    pub fn compiled(&mut self, route_key: &str) {
        if let Some(bucket) = self.routes.get_mut(route_key) {
            (bucket.tries, bucket.retry_at, bucket.checked) = (0, 0, 0);
            bucket.prior_failures.clear();
        }
    }

    /// The route's module was archived: the traces that taught it are dropped, and the route
    /// backs off like a refusal.
    pub fn archived(&mut self, route_key: &str, reason: &str) -> (u32, u64) {
        let failure = json!({"reason": format!("archived after mounting: {reason}")});
        let backoff = self.failed(route_key, failure, None);
        if let Some(bucket) = self.routes.get_mut(route_key) {
            let dropped: usize = bucket.examples.drain(..).chain(bucket.samples.drain(..)).map(|e| e.bytes()).sum();
            self.bytes -= dropped;
        }
        backoff
    }

    /// Each candidate prompt route's nomination: the active template module whose source prompt
    /// is closest to the route's own by the embedder's cosine, if at least `REVISE_MIN_COSINE`,
    /// with the source route still holding `min_samples` samples to certify on. A candidate has no
    /// module, is no instance of a template, has `REVISE_MIN_TRACES` traces and no refused revision
    /// (docs/V2_PROPOSAL.md 8.4). Ties go to the smaller module name.
    fn nominate(
        &mut self,
        owned: &HashMap<String, RouteModule>,
        catalog: &dyn Catalog,
        min_samples: usize,
    ) -> HashMap<String, NearTemplate> {
        let candidates: Vec<(String, String)> = self
            .routes
            .iter()
            .filter(|(key, bucket)| {
                bucket.seen != bucket.checked
                    && !owned.contains_key(*key)
                    && !bucket.revise_refused
                    && bucket.traces().count() >= REVISE_MIN_TRACES
                    && catalog.template_route(&bucket.system, bucket.format()).is_none()
            })
            .map(|(key, bucket)| (key.clone(), bucket.format().to_string()))
            .collect();
        let mut nominated = HashMap::new();
        for (key, format) in candidates {
            let templates: Vec<NearTemplate> = catalog
                .templates(&format)
                .into_iter()
                .filter(|near| {
                    near.source_route_key != key
                        && self.routes.get(&near.source_route_key).is_some_and(|s| s.samples.len() >= min_samples)
                })
                .collect();
            if templates.is_empty() {
                continue;
            }
            let Some(route) = self.embedding(&key, catalog) else { continue };
            let mut scored = Vec::new();
            for near in templates {
                if let Some(source) = self.embedding(&near.source_route_key, catalog) {
                    scored.push(NearTemplate { cosine: cosine(&route, &source), ..near });
                }
            }
            let best = scored
                .into_iter()
                .filter(|near| near.cosine >= REVISE_MIN_COSINE)
                .max_by(|a, b| a.cosine.total_cmp(&b.cosine).then_with(|| b.module.cmp(&a.module)));
            if let Some(best) = best {
                nominated.insert(key, best);
            }
        }
        nominated
    }

    /// The embedder's vector of `route_key`'s system prompt, computed once.
    fn embedding(&mut self, route_key: &str, catalog: &dyn Catalog) -> Option<Vec<f32>> {
        let bucket = self.routes.get_mut(route_key)?;
        if bucket.embedding.is_none() {
            bucket.embedding = catalog.embed(&bucket.system);
        }
        bucket.embedding.clone()
    }

    /// The template module `due` last nominated `route_key` for.
    fn nomination(&self, route_key: &str) -> Option<NearTemplate> {
        self.nominated.get(route_key).cloned()
    }

    pub fn route_count(&self) -> usize {
        self.routes.len()
    }
}

/// The cosine of two unit vectors.
fn cosine(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum()
}

fn fold(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

/// `text` cut to at most `max` bytes, on a character boundary.
fn cut(mut text: String, max: usize) -> String {
    if text.len() > max {
        let mut end = max;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        text.truncate(end);
    }
    text
}

/// `rk-<first 12 hex digits>.int8`, the name `scripts/kasc_build.py` gives the same route; a
/// recompile of round `k` is `rk-<12 hex>.r<k>.int8`.
pub fn module_name(route_key: &str, round: u32) -> String {
    let hex = route_key.trim_start_matches("sha256:");
    let hex = &hex[..hex.len().min(12)];
    match round {
        0 => format!("rk-{hex}.int8"),
        round => format!("rk-{hex}.r{round}.int8"),
    }
}

/// Reads `traces.jsonl` from a saved offset, whole lines only; a shorter file starts over.
pub struct Tail {
    path: PathBuf,
    offset: u64,
}

impl Tail {
    pub fn new(path: PathBuf) -> Tail {
        Tail { path, offset: 0 }
    }

    pub fn read_into(&mut self, buckets: &mut Buckets) -> std::io::Result<()> {
        let mut file = match std::fs::File::open(&self.path) {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e),
        };
        if file.metadata()?.len() < self.offset {
            self.offset = 0;
        }
        file.seek(SeekFrom::Start(self.offset))?;
        let mut chunk = Vec::new();
        loop {
            chunk.clear();
            let read = (&mut file).take(READ_CHUNK as u64).read_to_end(&mut chunk)?;
            if read == 0 {
                return Ok(());
            }
            let Some(last_newline) = chunk.iter().rposition(|&b| b == b'\n') else {
                if read == READ_CHUNK {
                    self.offset += read as u64; // one line longer than a chunk: no trace of ours
                    continue;
                }
                return Ok(()); // a line still being written
            };
            for line in chunk[..last_newline].split(|&b| b == b'\n') {
                if let Ok(line) = std::str::from_utf8(line) {
                    buckets.observe(line);
                }
            }
            self.offset += last_newline as u64 + 1;
            file.seek(SeekFrom::Start(self.offset))?;
        }
    }
}

#[derive(Debug, Default, Clone, serde::Serialize)]
pub struct CompilerStats {
    pub compiled: u64,
    pub refused: u64,
    pub compiling: Option<String>,
}

/// Shared between the compile loop and the proxy (which reports archives).
pub struct Compiler {
    pub settings: Settings,
    pub buckets: Mutex<Buckets>,
    pub tail: Mutex<Tail>,
    pub stats: Mutex<CompilerStats>,
}

pub enum WorkerOutcome {
    Compiled { module: String, detail: Value },
    Refused { reason: String, detail: Value },
}

impl Compiler {
    pub fn new(settings: Settings) -> Compiler {
        let tail = Tail::new(settings.home.trace_log());
        Compiler { settings, buckets: Mutex::default(), tail: Mutex::new(tail), stats: Mutex::default() }
    }

    /// Reads new trace lines; returns the next due route and its job, if any. `catalog` as in
    /// `Buckets::due`.
    pub fn poll(
        &self,
        owned: &HashMap<String, RouteModule>,
        catalog: &dyn Catalog,
    ) -> Option<(String, Trigger, Value)> {
        let mut buckets = self.buckets.lock().unwrap();
        if let Err(error) = self.tail.lock().unwrap().read_into(&mut buckets) {
            eprintln!("kascd: compiler: cannot read {}: {error}", self.settings.home.trace_log().display());
        }
        let (route_key, trigger) = buckets.due(owned, catalog, self.settings.min_samples)?;
        let revising = match trigger {
            Trigger::Revise => buckets.nomination(&route_key),
            _ => None,
        };
        let job = buckets.job(&route_key, trigger, owned.get(&route_key), revising.as_ref())?;
        Some((route_key, trigger, job))
    }

    /// Runs the worker on one job; never panics, and every failure is a `Refused`.
    pub async fn compile(&self, route_key: &str, trigger: Trigger, mut job: Value) -> WorkerOutcome {
        let name = job["name"].as_str().unwrap_or_default().to_string();
        self.stats.lock().unwrap().compiling = Some(route_key.to_string());
        let settings = &self.settings;
        let fill = json!({
            "modules_dir": settings.home.modules_dir(),
            "archive_dir": settings.home.archive_dir(),
            "embedder_dir": settings.embedder_dir,
            "compiler": settings.config,
            "listen": settings.listen,
        });
        if let (Some(job), Some(fill)) = (job.as_object_mut(), fill.as_object()) {
            job.extend(fill.clone());
        }
        let dir = settings.home.root().join(COMPILE_DIR);
        let job_path = dir.join(format!("{name}.job.json"));
        let written = std::fs::create_dir_all(&dir)
            .map_err(|e| format!("cannot create {}: {e}", dir.display()))
            .and_then(|()| write_atomically(&job_path, job.to_string().as_bytes()));
        let outcome = match written {
            Ok(()) => self.run_worker(&job_path).await,
            Err(error) => WorkerOutcome::Refused { reason: error, detail: Value::Null },
        };
        let _ = std::fs::remove_file(&job_path);
        let mut stats = self.stats.lock().unwrap();
        stats.compiling = None;
        match &outcome {
            WorkerOutcome::Compiled { .. } => stats.compiled += 1,
            WorkerOutcome::Refused { .. } => stats.refused += 1,
        }
        drop(stats);
        if let WorkerOutcome::Refused { reason, detail } = &outcome {
            self.record_refusal(
                route_key,
                trigger,
                &name,
                reason,
                detail,
                ["examples", "samples"].iter().map(|key| job[key].as_array().map_or(0, Vec::len)).sum(),
            );
        }
        outcome
    }

    async fn run_worker(&self, job_path: &Path) -> WorkerOutcome {
        let settings = &self.settings;
        let spawned = tokio::process::Command::new(&settings.python)
            .arg("-E")
            .arg(&settings.worker)
            .arg("--job")
            .arg(job_path)
            .current_dir(settings.home.root())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0)
            .kill_on_drop(true)
            .spawn();
        let mut child = match spawned {
            Ok(child) => child,
            Err(e) => {
                let reason = format!("cannot run {} {}: {e}", settings.python, settings.worker.display());
                return WorkerOutcome::Refused { reason, detail: Value::Null };
            }
        };
        // The worker's own children (the sandbox, an LLM CLI) die with it, also when kascd stops.
        let _group = child.id().map(ProcessGroup);
        let stderr = child.stderr.take().map(|stderr| {
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    eprintln!("kascd: compiler: {line}");
                }
            })
        });
        let mut stdout = child.stdout.take().map(|s| s.take(MAX_WORKER_STDOUT));
        let finished = tokio::time::timeout(WORKER_TIMEOUT, async {
            let mut out = String::new();
            if let Some(stdout) = stdout.as_mut() {
                let _ = stdout.read_to_string(&mut out).await;
            }
            (child.wait().await, out)
        })
        .await;
        let (status, out) = match finished {
            Ok((Ok(status), out)) => (status, out),
            Ok((Err(e), _)) => {
                return WorkerOutcome::Refused { reason: format!("worker wait failed: {e}"), detail: Value::Null }
            }
            Err(_) => {
                let _ = child.kill().await;
                let reason = format!("worker ran past {} s and was killed", WORKER_TIMEOUT.as_secs());
                return WorkerOutcome::Refused { reason, detail: Value::Null };
            }
        };
        if let Some(stderr) = stderr {
            let _ = stderr.await;
        }
        let detail: Value = out.lines().rev().find_map(|l| serde_json::from_str(l).ok()).unwrap_or(Value::Null);
        match (status.code(), detail["module"].as_str()) {
            (Some(0), Some(module)) => WorkerOutcome::Compiled { module: module.to_string(), detail },
            (Some(1), _) => {
                let reason = detail["refused"].as_str().unwrap_or("refused").to_string();
                WorkerOutcome::Refused { reason, detail }
            }
            (code, _) => {
                let why = detail["error"].as_str().map(str::to_string);
                let reason = format!(
                    "worker exited {}: {}",
                    code.map_or("on a signal".into(), |c| c.to_string()),
                    why.unwrap_or_else(|| "see the log".into())
                );
                WorkerOutcome::Refused { reason, detail }
            }
        }
    }

    /// Negative receipt `archive/<name>.refused.<utc>.json`, and backoff.
    fn record_refusal(
        &self,
        route_key: &str,
        trigger: Trigger,
        name: &str,
        reason: &str,
        detail: &Value,
        traces: usize,
    ) {
        let failing: Vec<&Value> =
            detail["gates"].as_array().map(|g| g.iter().filter(|g| g["passed"] == false).collect()).unwrap_or_default();
        let mut failure = json!({"reason": reason, "failed_gates": failing});
        if let Some(template) = detail["attempt"]["template"].as_str() {
            failure["template"] = json!(template);
        }
        let growth = detail["retry_growth"].as_f64();
        let mut buckets = self.buckets.lock().unwrap();
        if trigger == Trigger::Revise {
            buckets.revision_refused(route_key);
        }
        let (tries, retry_at) = buckets.failed(route_key, failure, growth);
        drop(buckets);
        let mut receipt = json!({
            "route_key": route_key,
            "module": name,
            "refused_at": now_rfc3339(),
            "trigger": trigger.name(),
            "try": tries,
            "trace_count": traces,
            "reason": reason,
            "gates": detail["gates"],
            "payload_sha256": detail["payload_sha256"],
            "retry": retry_message(tries, retry_at),
        });
        // What the worker tried, and the evidence of a near miss (docs/KASC_FORMAT.md).
        for key in ["attempt", "evidence", "retry_growth"] {
            if !detail[key].is_null() {
                receipt[key] = detail[key].clone();
            }
        }
        let path = self.settings.home.archive_dir().join(format!("{name}.refused.{}.json", compact_utc()));
        match write_atomically(&path, format!("{receipt:#}\n").as_bytes()) {
            Ok(()) => eprintln!("kascd: compiler: refused {route_key}: {reason}; {}", retry_message(tries, retry_at)),
            Err(error) => eprintln!("kascd: compiler: refused {route_key}: {reason}; cannot write receipt: {error}"),
        }
    }

    /// The worker wrote a module that kascd then could not mount: a failure like a refusal.
    pub fn mount_failed(&self, route_key: &str, trigger: Trigger, module: &str, reason: &str) {
        self.record_refusal(route_key, trigger, module, reason, &Value::Null, 0);
    }

    /// A module of this route was compiled and mounted: its backoff starts over.
    pub fn compiled(&self, route_key: &str) {
        self.buckets.lock().unwrap().compiled(route_key);
    }

    /// A module of this route was archived: drop its traces and back off.
    pub fn archived(&self, route_key: &str, reason: &str) {
        let (tries, retry_at) = self.buckets.lock().unwrap().archived(route_key, reason);
        eprintln!("kascd: compiler: {route_key} archived; {}", retry_message(tries, retry_at));
    }

    /// Whether a synthesis LLM is configured to revise templates (the analytic backend asks none).
    pub fn revises(&self) -> bool {
        self.settings.config.backend != SynthesisBackend::Analytic
    }

    pub fn describe(&self) -> Value {
        let stats = self.stats.lock().unwrap().clone();
        json!({
            "enabled": true,
            "backend": self.settings.config.backend,
            "epsilon": self.settings.config.epsilon,
            "delta": self.settings.config.delta,
            "min_samples": self.settings.min_samples,
            "routes_tracked": self.buckets.lock().unwrap().route_count(),
            "compiled": stats.compiled,
            "refused": stats.refused,
            "compiling": stats.compiling,
        })
    }
}

/// Kills a whole process group when dropped: on timeout, on shutdown (the compile loop is
/// aborted) and harmlessly after a normal exit.
struct ProcessGroup(u32);

impl Drop for ProcessGroup {
    fn drop(&mut self) {
        // SAFETY: kill(2) with a negative pid signals that process group and touches no memory.
        unsafe {
            libc::kill(-(self.0 as libc::pid_t), libc::SIGKILL);
        }
    }
}

fn retry_message(tries: u32, retry_at: u64) -> String {
    if tries >= MAX_TRIES {
        format!("{tries} tries: no more attempts on this route until kascd restarts")
    } else {
        format!("next try once the route has {retry_at} traces")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kasc::load_kasc;
    use crate::kasc::tests::{scratch_dir, write_compiled_tiny_kasc, write_tiny_kasc_with};

    /// Every test route uses this many samples as `min_samples`, small enough to type out.
    const MIN: usize = 20;
    const A: &str = "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const B: &str = "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    const C: &str = "sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";

    /// A MISS on a route no module reads: a sample at probability 1.
    fn line(route: &str, text: &str, reply: &str) -> String {
        traced("MISS", route, text, reply, json!(1.0))
    }

    /// An ABSTAIN outside the sample: a decline the next module learns from.
    fn declined(route: &str, text: &str, reply: &str) -> String {
        traced("ABSTAIN", route, text, reply, Value::Null)
    }

    fn traced(status: &str, route: &str, text: &str, reply: &str, sample: Value) -> String {
        in_system("s", status, route, text, reply, sample)
    }

    fn in_system(system: &str, status: &str, route: &str, text: &str, reply: &str, sample: Value) -> String {
        json!({"timestamp": "2026-12-06T10:00:00.000Z", "status": status, "route_key": route, "system": system,
               "user_text": text, "upstream_status": 200, "upstream_response": reply, "request_messages": [],
               "sample": sample})
        .to_string()
    }

    /// Prompt `S` is an instance of the mounted template `near`, written from route A. Prompt `N`
    /// says the same task in other words (cosine 0.9 with `S`); prompt `F` is far from it (0.5).
    struct Revising {
        near: NearTemplate,
    }

    impl Catalog for Revising {
        fn template_route(&self, system: &str, _: &str) -> Option<String> {
            (system == "S").then(|| "template:t".to_string())
        }

        fn templates(&self, _: &str) -> Vec<NearTemplate> {
            vec![NearTemplate { cosine: 0.0, ..self.near.clone() }]
        }

        fn embed(&self, text: &str) -> Option<Vec<f32>> {
            let along = match text {
                "S" => 1.0f32,
                "N" => 0.9,
                _ => 0.5,
            };
            Some(vec![along, (1.0 - along * along).sqrt()])
        }
    }

    fn near_a() -> NearTemplate {
        NearTemplate {
            module: "rk-aaaaaaaaaaaa.int8".into(),
            path: PathBuf::from("/m/rk-aaaaaaaaaaaa.int8.kasc"),
            source_route_key: A.into(),
            cosine: 0.9,
        }
    }

    fn none() -> HashMap<String, RouteModule> {
        HashMap::new()
    }

    /// No mounted template serves any prompt route.
    fn no_template(_: &str, _: &str) -> Option<String> {
        None
    }

    fn owned(route: &str, module: RouteModule) -> HashMap<String, RouteModule> {
        HashMap::from([(route.to_string(), module)])
    }

    fn recompilable(seen_at_compile: u64) -> RouteModule {
        RouteModule::Recompilable {
            name: "rk-aaaaaaaaaaaa.int8".into(),
            path: PathBuf::from("/m/rk-aaaaaaaaaaaa.int8.kasc"),
            round: 0,
            seen_at_compile,
        }
    }

    #[test]
    fn misses_abstains_and_canaries_with_text_and_a_200_are_kept() {
        let mut buckets = Buckets::default();
        buckets.observe(&line(A, "q", "a"));
        buckets.observe(&traced("CANARY", A, "q", "a", json!(0.02)));
        buckets.observe(&declined(A, "q", "a"));
        for skipped in [
            json!({"status": "HIT", "route_key": A, "user_text": "q", "upstream_status": 200, "upstream_response": "a"}),
            json!({"status": "MISS", "route_key": A, "user_text": "q", "upstream_status": 500, "upstream_response": "a"}),
            json!({"status": "MISS", "route_key": A, "user_text": null, "upstream_status": 200, "upstream_response": "a"}),
            json!({"status": "MISS", "route_key": "", "user_text": "q", "upstream_status": 200, "upstream_response": "a"}),
        ] {
            buckets.observe(&skipped.to_string());
        }
        buckets.observe("not json");
        let bucket = &buckets.routes[A];
        assert_eq!((bucket.seen, bucket.samples.len(), bucket.examples.len()), (3, 2, 1));
    }

    #[test]
    fn long_and_empty_replies_stay_in_the_sample() {
        let mut buckets = Buckets::default();
        buckets.observe(&line(A, &"é".repeat(MAX_TEXT_BYTES), &"r".repeat(MAX_REPLY_BYTES + 5)));
        let tool_call = json!({"timestamp": "t", "status": "MISS", "route_key": A, "user_text": "q",
                               "upstream_status": 200, "upstream_response": null, "sample": 1.0});
        buckets.observe(&tool_call.to_string());
        let samples = &buckets.routes[A].samples;
        assert_eq!((samples[0].text.len(), samples[0].reply.len()), (MAX_TEXT_BYTES, MAX_REPLY_BYTES));
        assert_eq!(samples[1].reply, "", "no module may answer a request the upstream answered without text");
        assert_eq!(buckets.bytes, samples.iter().map(Example::bytes).sum::<usize>());
    }

    #[test]
    fn cold_needs_three_folded_repeats_with_one_reply() {
        let mut buckets = Buckets::default();
        buckets.observe(&line(A, "What is the refund window?", "30 days"));
        buckets.observe(&line(A, "what is  the REFUND window?", "30 days"));
        assert_eq!(buckets.due(&none(), &no_template, MIN), None);
        buckets.observe(&line(A, "What is the refund window?  ", "30 days"));
        assert_eq!(buckets.due(&none(), &no_template, MIN), Some((A.to_string(), Trigger::Cold)));

        buckets.observe(&line(B, "q", "yes"));
        buckets.observe(&line(B, "q", "no"));
        buckets.observe(&line(B, "q", "yes"));
        assert_eq!(buckets.due(&none(), &no_template, MIN).map(|d| d.0), Some(A.to_string()), "B answered q two ways");
        for _ in 0..3 {
            buckets.observe(&line(B, "a tool call", ""));
        }
        assert_eq!(
            buckets.due(&none(), &no_template, MIN).map(|d| d.0),
            Some(A.to_string()),
            "an empty reply is no answer"
        );
    }

    #[test]
    fn full_needs_min_samples_with_two_recurring_replies() {
        let mut buckets = Buckets::default();
        for i in 0..30 {
            buckets.observe(&declined(A, &format!("declined {i}"), if i % 2 == 0 { "P1" } else { "P2" }));
        }
        for i in 0..MIN - 1 {
            buckets.observe(&line(A, &format!("ticket {i}"), if i % 2 == 0 { "P1" } else { "P2" }));
        }
        assert_eq!(buckets.due(&none(), &no_template, MIN), None, "declined traces cannot certify");
        buckets.observe(&line(A, "ticket last", "P1"));
        assert_eq!(buckets.due(&none(), &no_template, MIN), Some((A.to_string(), Trigger::Full)));
    }

    #[test]
    fn pending_and_fixed_routes_are_never_due_and_are_looked_at_again_once_free() {
        let mut buckets = Buckets::default();
        for _ in 0..3 {
            buckets.observe(&line(A, "q", "a"));
        }
        assert_eq!(buckets.due(&owned(A, RouteModule::Pending), &no_template, MIN), None);
        assert_eq!(buckets.due(&owned(A, RouteModule::Fixed), &no_template, MIN), None);
        assert!(buckets.due(&none(), &no_template, MIN).is_some(), "no longer owned (an archive also backs off)");
        buckets.observe(&line(B, "q", "x"));
        assert_eq!(buckets.due(&owned(A, RouteModule::Fixed), &no_template, MIN), None);
        assert_eq!(buckets.routes[B].checked, 1, "B was found not due at 1 trace");
        buckets.observe(&line(B, "q", "x"));
        buckets.observe(&line(B, "q", "x"));
        assert_eq!(buckets.due(&owned(A, RouteModule::Fixed), &no_template, MIN).map(|d| d.0), Some(B.to_string()));
    }

    #[test]
    fn a_prompt_route_a_mounted_template_serves_is_not_compiled_on_its_own() {
        let mut buckets = Buckets::default();
        for _ in 0..3 {
            buckets.observe(&line(A, "q", "a"));
        }
        let formatted = traced("MISS", B, "q", "a", json!(1.0))
            .replace(r#""sample":1.0"#, r#""sample":1.0,"response_format":"{\"type\":\"json_object\"}""#);
        for _ in 0..3 {
            buckets.observe(&formatted);
        }
        // The system prompt "s" without a response format is an instance of a mounted template.
        let templated =
            |system: &str, format: &str| (system == "s" && format.is_empty()).then(|| "template:t".to_string());
        assert_eq!(buckets.due(&none(), &templated, MIN).map(|d| d.0), Some(B.to_string()), "B has its own format");
        assert_eq!(buckets.job(B, Trigger::Cold, None, None).unwrap()["response_format"], r#"{"type":"json_object"}"#);
        assert_eq!(buckets.due(&owned(B, RouteModule::Pending), &templated, MIN), None, "A is the template's");
        assert_eq!(
            buckets.due(&owned(B, RouteModule::Pending), &no_template, MIN).map(|d| d.0),
            Some(A.to_string()),
            "due again without it"
        );
        assert_eq!(buckets.job(A, Trigger::Cold, None, None).unwrap()["response_format"], Value::Null);
    }

    #[test]
    fn an_active_module_is_recompiled_once_the_route_doubles_its_traces() {
        let mut buckets = Buckets::default();
        for i in 0..MIN {
            buckets.observe(&line(A, &format!("ticket {i}"), if i % 2 == 0 { "P1" } else { "P2" }));
        }
        let active = owned(A, recompilable(MIN as u64));
        for i in 0..MIN - 1 {
            buckets.observe(&declined(A, &format!("new {i}"), "P3"));
            assert_eq!(buckets.due(&active, &no_template, MIN), None, "{} traces < {}", MIN + i + 1, 2 * MIN);
        }
        buckets.observe(&declined(A, "new last", "P3"));
        assert_eq!(buckets.due(&active, &no_template, MIN), Some((A.to_string(), Trigger::Recompile)));
        let job = buckets.job(A, Trigger::Recompile, active.get(A), None).unwrap();
        assert_eq!((job["name"].as_str(), job["round"].as_u64()), (Some("rk-aaaaaaaaaaaa.r1.int8"), Some(1)));
        assert_eq!(job["replaces"], json!({"name": "rk-aaaaaaaaaaaa.int8", "path": "/m/rk-aaaaaaaaaaaa.int8.kasc"}));
        assert_eq!((job["samples"].as_array().unwrap().len(), job["examples"].as_array().unwrap().len()), (MIN, MIN));
        assert_eq!(job["samples"][0]["timestamp"], "2026-12-06T10:00:00.000Z", "a sample's role hashes it");
    }

    #[test]
    fn route_modules_are_read_from_the_mounted_modules() {
        let dir = scratch_dir("compiler-route-modules");
        let route = |name: &str, key: &str| json!({"route_key": key, "template": "embed_head", "name": name});
        let compiled = |name: &str, key: &str, mode: &str| {
            let fields =
                route(name, key).as_object().unwrap().clone().into_iter().chain([("mode".into(), json!(mode))]);
            let receipt = json!({"route_traces_seen": 40, "round": 2});
            load_kasc(&write_compiled_tiny_kasc(&dir, name, Value::Object(fields.collect()), receipt)).unwrap()
        };
        let active = compiled("one", A, "active");
        let waiting = compiled("two", B, "shadow");
        let copied = load_kasc(&write_tiny_kasc_with(&dir, "copied", json!({"route_key": "sha256:c"}))).unwrap();
        let mounted = [(&active, Mode::Active), (&waiting, Mode::Shadow), (&copied, Mode::Active)];
        let routes = RouteModule::of_routes(mounted.into_iter(), Path::new("/m"));
        let expected =
            RouteModule::Recompilable { name: "one".into(), path: "/m/one.kasc".into(), round: 2, seen_at_compile: 40 };
        assert_eq!(routes[A], expected);
        assert_eq!(routes[B], RouteModule::Pending);
        assert_eq!(routes["sha256:c"], RouteModule::Fixed, "no receipt from this compiler");
    }

    #[test]
    fn a_due_route_that_lost_to_a_bigger_one_is_next() {
        let mut buckets = Buckets::default();
        for _ in 0..3 {
            buckets.observe(&line(A, "q", "a"));
        }
        for _ in 0..4 {
            buckets.observe(&line(B, "q", "b"));
        }
        assert_eq!(buckets.due(&none(), &no_template, MIN).map(|d| d.0), Some(B.to_string()), "most traces first");
        assert_eq!(buckets.due(&owned(B, RouteModule::Pending), &no_template, MIN).map(|d| d.0), Some(A.to_string()));
    }

    #[test]
    fn a_near_miss_retries_at_the_growth_the_worker_reports_and_never_later_than_doubling() {
        let mut buckets = Buckets::default();
        for i in 0..100 {
            buckets.observe(&line(A, &format!("q{i}"), "a"));
        }
        assert_eq!(buckets.failed(A, json!({"reason": "gate"}), Some(1.5)).1, 150);
        assert_eq!(buckets.failed(A, json!({"reason": "gate"}), Some(9.0)).1, 200, "capped at doubling");
        assert_eq!(buckets.failed(A, json!({"reason": "gate"}), Some(f64::NAN)).1, 200);
        assert_eq!(buckets.failed(A, json!({"reason": "gate"}), Some(0.5)).1, 200, "no growth is no retry rule");
    }

    #[test]
    fn a_repeated_json_message_is_no_cold_trigger() {
        let mut buckets = Buckets::default();
        for _ in 0..COLD_REPEATS {
            buckets.observe(&line(A, r#"{"amount": 120}"#, "REVIEW"));
        }
        assert_eq!(buckets.due(&none(), &no_template, MIN), None);
        for _ in 0..COLD_REPEATS {
            buckets.observe(&line(A, "where is my parcel", "SHIPPING"));
        }
        assert_eq!(buckets.due(&none(), &no_template, MIN).map(|d| d.1), Some(Trigger::Cold));
    }

    #[test]
    fn a_near_miss_is_revised_on_the_source_samples_until_a_revision_is_refused() {
        let catalog = Revising { near: near_a() };
        let mut buckets = Buckets::default();
        for i in 0..MIN {
            buckets.observe(&in_system("S", "MISS", A, &format!("s{i}"), "a", json!(1.0)));
        }
        for i in 1..REVISE_MIN_TRACES {
            buckets.observe(&in_system("N", "MISS", B, &format!("n{i}"), "a", json!(1.0)));
        }
        assert_eq!(buckets.due(&none(), &catalog, MIN), None, "A is the template's; B has too few traces to show");
        buckets.observe(&in_system("N", "MISS", B, "n0", "a", json!(1.0)));
        assert_eq!(buckets.due(&none(), &catalog, MIN), Some((B.to_string(), Trigger::Revise)));
        let job = buckets.job(B, Trigger::Revise, None, Some(&near_a())).unwrap();
        assert_eq!(
            (job["revises"]["name"].as_str(), job["revises"]["source_route_key"].as_str()),
            (Some(near_a().module.as_str()), Some(A))
        );
        assert_eq!((job["system"].as_str(), job["source"]["system"].as_str()), (Some("N"), Some("S")));
        assert_eq!(job["samples"].as_array().unwrap().len(), MIN, "certified on the source deployment's samples");
        assert_eq!(job["examples"].as_array().unwrap().len(), REVISE_MIN_TRACES, "the near miss's own traces, shown");

        // Refused once, the route waits like any refusal and then takes its own paths.
        buckets.revision_refused(B);
        buckets.failed(B, json!({"reason": "a different task"}), None);
        for _ in 0..REVISE_MIN_TRACES {
            buckets.observe(&in_system("N", "MISS", B, "same question", "a", json!(1.0)));
        }
        assert_eq!(buckets.due(&none(), &catalog, MIN), Some((B.to_string(), Trigger::Cold)));

        // Without enough source samples to certify on, there is no revision.
        let mut thin = Buckets::default();
        thin.observe(&in_system("S", "MISS", A, "s", "a", json!(1.0)));
        for i in 0..REVISE_MIN_TRACES {
            thin.observe(&in_system("N", "MISS", B, &format!("n{i}"), "a", json!(1.0)));
        }
        assert_eq!(thin.due(&none(), &catalog, MIN), None);
    }

    #[test]
    fn a_route_is_nominated_by_the_cosine_of_its_prompt_and_only_above_the_floor() {
        let catalog = Revising { near: near_a() };
        let mut buckets = Buckets::default();
        for i in 0..MIN {
            buckets.observe(&in_system("S", "MISS", A, &format!("s{i}"), "a", json!(1.0)));
        }
        for i in 0..REVISE_MIN_TRACES {
            buckets.observe(&in_system("N", "MISS", B, &format!("n{i}"), "a", json!(1.0)));
            buckets.observe(&in_system("F", "MISS", C, &format!("f{i}"), "a", json!(1.0)));
        }
        assert_eq!(buckets.due(&none(), &catalog, MIN), Some((B.to_string(), Trigger::Revise)));
        let nominated = buckets.nomination(B).expect("B says S's task in other words");
        assert!((nominated.cosine - 0.9).abs() < 1e-6 && nominated.cosine >= REVISE_MIN_COSINE);
        assert_eq!(nominated.source_route_key, A);
        assert_eq!(buckets.nomination(C), None, "F is 0.5 from S, below the floor");
        assert_eq!(buckets.nomination(A), None, "A is the template's own route");
        assert!(buckets.routes[C].embedding.is_some() && buckets.routes[A].embedding.is_some(), "each embedded once");

        // With no templates of its response format, nothing is embedded.
        let mut plain = Buckets::default();
        for i in 0..REVISE_MIN_TRACES {
            plain.observe(&in_system("N", "MISS", B, &format!("n{i}"), "a", json!(1.0)));
        }
        assert_eq!(plain.due(&none(), &no_template, MIN), None);
        assert!(plain.routes[B].embedding.is_none());
    }

    #[test]
    fn a_failure_backs_off_until_the_trace_count_doubles_and_stops_after_max_tries() {
        let mut buckets = Buckets::default();
        for _ in 0..3 {
            buckets.observe(&line(A, "q", "a"));
        }
        assert!(buckets.due(&none(), &no_template, MIN).is_some());
        assert_eq!(buckets.failed(A, json!({"reason": "gate"}), None), (1, 6));
        for seen in 4..6 {
            buckets.observe(&line(A, "q", "a"));
            assert_eq!(buckets.due(&none(), &no_template, MIN), None, "seen {seen} < 6");
        }
        buckets.observe(&line(A, "q", "a"));
        assert!(buckets.due(&none(), &no_template, MIN).is_some(), "6 traces: try again");
        for _ in 1..MAX_TRIES {
            buckets.failed(A, json!({"reason": "gate"}), None);
        }
        for _ in 0..100 {
            buckets.observe(&line(A, "q", "a"));
        }
        assert_eq!(buckets.due(&none(), &no_template, MIN), None, "gave up after {MAX_TRIES} tries");
        let job = buckets.job(A, Trigger::Cold, None, None).unwrap();
        assert_eq!(job["prior_failures"].as_array().unwrap().len(), MAX_PRIOR_FAILURES);
        buckets.compiled(A);
        assert!(buckets.due(&none(), &no_template, MIN).is_some(), "a mounted module starts the route's tries over");
    }

    #[test]
    fn an_archive_drops_the_teaching_traces_and_backs_off() {
        let mut buckets = Buckets::default();
        for _ in 0..30 {
            buckets.observe(&line(A, "refund window?", "30 days"));
            buckets.observe(&declined(A, "refund window?", "30 days"));
        }
        assert_eq!(buckets.archived(A, "canary agreement 0/20"), (1, 120));
        assert!(buckets.routes[A].examples.is_empty() && buckets.routes[A].samples.is_empty());
        assert_eq!(buckets.bytes, 0);
        for _ in 0..59 {
            buckets.observe(&line(A, "refund window?", "14 days"));
        }
        assert_eq!(buckets.due(&none(), &no_template, MIN), None);
        buckets.observe(&line(A, "refund window?", "14 days"));
        assert_eq!(buckets.due(&none(), &no_template, MIN), Some((A.to_string(), Trigger::Cold)));
        let job = buckets.job(A, Trigger::Cold, None, None).unwrap();
        assert!(job["samples"].as_array().unwrap().iter().all(|e| e["reply"] == "14 days"));
        assert!(job["prior_failures"][0]["reason"].as_str().unwrap().starts_with("archived after mounting"));
    }

    #[test]
    fn buckets_are_bounded_per_route_and_in_route_count() {
        let mut buckets = Buckets::default();
        for i in 0..MAX_TRACES_PER_ROUTE + 10 {
            buckets.observe(&declined(A, &format!("q{i}"), "a"));
        }
        for i in 0..MAX_SAMPLES_PER_ROUTE + 10 {
            buckets.observe(&line(A, &format!("s{i}"), "a"));
        }
        let bucket = &buckets.routes[A];
        assert_eq!((bucket.examples.len(), bucket.samples.len()), (MAX_TRACES_PER_ROUTE, MAX_SAMPLES_PER_ROUTE));
        assert_eq!(
            (bucket.examples[0].text.as_str(), bucket.samples[0].text.as_str()),
            ("q10", "s10"),
            "oldest dropped"
        );
        assert!(buckets.drop_oldest());
        assert_eq!(buckets.routes[A].examples[0].text, "q11", "a decline goes before any sample");
        for i in 0..MAX_ROUTES {
            buckets.observe(&line(&format!("sha256:{i:064x}"), "q", "a"));
        }
        assert_eq!(buckets.route_count(), MAX_ROUTES);
        assert!(!buckets.routes.contains_key(A), "the stalest route was evicted");
        let total: usize = buckets.routes.values().flat_map(Bucket::traces).map(Example::bytes).sum();
        assert_eq!(buckets.bytes, total);
    }

    #[test]
    fn the_job_carries_other_routes_texts_as_ood_probes() {
        let mut buckets = Buckets::default();
        for _ in 0..3 {
            buckets.observe(&line(A, "q", "a"));
        }
        buckets.observe(&line(B, "write a poem", "roses"));
        let job = buckets.job(A, Trigger::Cold, None, None).unwrap();
        assert_eq!((job["name"].as_str(), job["round"].as_u64()), (Some("rk-aaaaaaaaaaaa.int8"), Some(0)));
        assert_eq!(job["ood_texts"], json!(["write a poem"]));
        assert_eq!((job["samples"].as_array().unwrap().len(), job["certify_share"].as_f64()), (3, Some(CERTIFY_SHARE)));
        assert!(job.get("replaces").is_none());
    }

    #[test]
    fn min_samples_follows_epsilon_and_delta_and_must_fit_a_bucket() {
        // 59 clean answers certify 5% at delta 5%, 149 certify 2%: times 1.5, over the 40% certify share.
        assert_eq!(min_samples(0.05, 0.05), Ok(222));
        assert_eq!(min_samples(0.02, 0.05), Ok(559));
        let error = min_samples(0.001, 0.05).unwrap_err();
        assert!(error.contains("more than the 4096 a route keeps"), "{error}");
    }

    #[test]
    fn the_tail_reads_whole_lines_once_and_restarts_on_truncation() {
        let dir = std::env::temp_dir().join(format!("kasc-tail-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("traces.jsonl");
        let first = line(A, "q", "a");
        std::fs::write(&path, format!("{first}\n{}", &first[..10])).unwrap();
        let (mut tail, mut buckets) = (Tail::new(path.clone()), Buckets::default());
        tail.read_into(&mut buckets).unwrap();
        assert_eq!(buckets.routes[A].seen, 1, "the half-written line waits");
        std::fs::write(&path, format!("{first}\n{first}\n")).unwrap();
        tail.read_into(&mut buckets).unwrap();
        assert_eq!(buckets.routes[A].seen, 2);
        tail.read_into(&mut buckets).unwrap();
        assert_eq!(buckets.routes[A].seen, 2, "nothing new");
        std::fs::write(&path, format!("{first}\n")).unwrap();
        tail.read_into(&mut buckets).unwrap();
        assert_eq!(buckets.routes[A].seen, 3, "a shorter file is read from the start");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
