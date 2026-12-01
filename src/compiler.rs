//! Background compiler: tails `traces.jsonl`, keeps bounded per-route buckets of compilable
//! traces, decides when a route is due, and runs one `scripts/kasc_compile_worker.py` at a time.
//!
//! A route is due when no mounted module owns it, it is outside backoff, and either the same
//! request (case and whitespace folded) was answered alike `COLD_REPEATS` times (cold path), or
//! it has `FULL_MIN_TRACES` traces with two replies that each recur `MIN_PER_REPLY` times (full
//! path). The worker writes a shadow module; kascd then reloads. A refusal, a worker error and
//! an archive of the route's module each write a negative receipt (archives write their own) and
//! back the route off until its trace count doubles, at most `MAX_TRIES` times per run.
//!
//! kascd only passes the `[compiler]` table through: it holds no driver for any LLM vendor.

use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Mutex;
use std::time::Duration;

use serde::Deserialize;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, BufReader};

use crate::home::{write_atomically, CompilerConfig, Home};
use crate::lifecycle::compact_utc;
use crate::trace::now_rfc3339;

pub const DEFAULT_INTERVAL: Duration = Duration::from_secs(2);
pub const WORKER_TIMEOUT: Duration = Duration::from_secs(300);
pub const COLD_REPEATS: usize = 3;
pub const FULL_MIN_TRACES: usize = 20;
pub const MIN_PER_REPLY: usize = 4;
pub const MAX_TRIES: u32 = 4;
pub const MAX_TRACES_PER_ROUTE: usize = 512;
pub const MAX_ROUTES: usize = 256;
/// Text held across every bucket; past it the largest bucket drops its oldest trace.
pub const MAX_BUCKET_BYTES: usize = 64 << 20;
/// Longer requests or replies are not reflex material and are not kept.
pub const MAX_TEXT_BYTES: usize = 8 << 10;
pub const MAX_REPLY_BYTES: usize = 4 << 10;
const MAX_OOD_TEXTS: usize = 256;
const MAX_PRIOR_FAILURES: usize = MAX_TRIES as usize;
const READ_CHUNK: usize = 16 << 20;
const MAX_WORKER_STDOUT: u64 = 1 << 20;
const COMPILE_DIR: &str = "compile";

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
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Trigger {
    Cold,
    Full,
}

impl Trigger {
    pub fn name(self) -> &'static str {
        match self {
            Trigger::Cold => "cold",
            Trigger::Full => "full",
        }
    }
}

struct Example {
    text: String,
    reply: String,
}

impl Example {
    fn bytes(&self) -> usize {
        self.text.len() + self.reply.len()
    }
}

#[derive(Default)]
struct Bucket {
    system: String,
    examples: VecDeque<Example>,
    /// Compilable traces ever seen for this route in this run.
    seen: u64,
    /// `seen` when this bucket was last found not due; unchanged means nothing to do.
    checked: u64,
    tries: u32,
    retry_at: u64,
    prior_failures: Vec<Value>,
    touched: u64,
}

/// The fields of a trace line the compiler reads; the rest is skipped.
#[derive(Deserialize)]
struct TraceLine {
    status: String,
    route_key: String,
    #[serde(default)]
    system: String,
    user_text: Option<String>,
    upstream_status: u16,
    upstream_response: Option<String>,
}

#[derive(Default)]
pub struct Buckets {
    routes: HashMap<String, Bucket>,
    bytes: usize,
    clock: u64,
}

impl Buckets {
    /// Adds one trace line if it is compilable: a MISS or ABSTAIN with a 200 reply text.
    pub fn observe(&mut self, line: &str) {
        let Ok(trace) = serde_json::from_str::<TraceLine>(line) else { return };
        let (Some(text), Some(reply)) = (trace.user_text, trace.upstream_response) else { return };
        let compilable = matches!(trace.status.as_str(), "MISS" | "ABSTAIN")
            && trace.upstream_status == 200
            && trace.route_key.starts_with("sha256:")
            && !text.is_empty()
            && !reply.trim().is_empty()
            && text.len() <= MAX_TEXT_BYTES
            && reply.len() <= MAX_REPLY_BYTES;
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
        }
        let example = Example { text, reply };
        self.bytes += example.bytes();
        bucket.examples.push_back(example);
        if bucket.examples.len() > MAX_TRACES_PER_ROUTE {
            let dropped = bucket.examples.pop_front().map_or(0, |e| e.bytes());
            self.bytes -= dropped;
        }
        while self.bytes > MAX_BUCKET_BYTES {
            let Some(largest) = self.routes.values_mut().max_by_key(|b| b.examples.len()) else { break };
            let Some(dropped) = largest.examples.pop_front() else { break };
            self.bytes -= dropped.bytes();
        }
    }

    fn evict_stalest_route(&mut self) {
        let stalest = self.routes.iter().min_by_key(|(_, b)| b.touched).map(|(k, _)| k.clone());
        if let Some(bucket) = stalest.and_then(|key| self.routes.remove(&key)) {
            self.bytes -= bucket.examples.iter().map(Example::bytes).sum::<usize>();
        }
    }

    /// The due route with the most traces, if any. Routes in `owned` have a mounted module.
    pub fn due(&mut self, owned: &HashSet<String>) -> Option<(String, Trigger)> {
        let mut best: Option<(u64, String, Trigger)> = None;
        for (key, bucket) in &mut self.routes {
            if bucket.seen == bucket.checked || owned.contains(key) {
                continue;
            }
            if bucket.tries >= MAX_TRIES || bucket.seen < bucket.retry_at {
                bucket.checked = bucket.seen;
                continue;
            }
            let Some(trigger) = trigger(&bucket.examples) else {
                bucket.checked = bucket.seen;
                continue;
            };
            // A due bucket stays unchecked: if another route goes first, it is next.
            if best.as_ref().is_none_or(|(seen, _, _)| bucket.seen > *seen) {
                best = Some((bucket.seen, key.clone(), trigger));
            }
        }
        best.map(|(_, key, trigger)| (key, trigger))
    }

    /// The worker job for `route_key`, for the worker to read from a file.
    pub fn job(&self, route_key: &str, trigger: Trigger) -> Option<Value> {
        let bucket = self.routes.get(route_key)?;
        let examples: Vec<Value> = bucket.examples.iter().map(|e| json!({"text": e.text, "reply": e.reply})).collect();
        let mut ood: Vec<&str> = Vec::new();
        let mut seen = HashSet::new();
        let mut others: Vec<&Bucket> =
            self.routes.iter().filter(|(k, _)| k.as_str() != route_key).map(|(_, b)| b).collect();
        others.sort_by_key(|b| std::cmp::Reverse(b.touched));
        for example in others.iter().flat_map(|b| b.examples.iter().rev()) {
            if ood.len() >= MAX_OOD_TEXTS {
                break;
            }
            if seen.insert(example.text.as_str()) {
                ood.push(&example.text);
            }
        }
        Some(json!({
            "route_key": route_key,
            "name": module_name(route_key),
            "trigger": trigger.name(),
            "system": bucket.system,
            "examples": examples,
            "ood_texts": ood,
            "prior_failures": bucket.prior_failures,
        }))
    }

    /// A failed attempt (refusal or worker error): back off until the trace count doubles.
    pub fn failed(&mut self, route_key: &str, failure: Value) -> (u32, u64) {
        let bucket = self.routes.entry(route_key.to_string()).or_default();
        bucket.tries += 1;
        bucket.retry_at = (bucket.seen * 2).max(COLD_REPEATS as u64);
        if bucket.prior_failures.len() == MAX_PRIOR_FAILURES {
            bucket.prior_failures.remove(0);
        }
        bucket.prior_failures.push(failure);
        (bucket.tries, bucket.retry_at)
    }

    /// The route's module was archived: the traces that taught it are dropped, and the route
    /// backs off like a refusal.
    pub fn archived(&mut self, route_key: &str, reason: &str) -> (u32, u64) {
        let failure = json!({"reason": format!("archived after mounting: {reason}")});
        let backoff = self.failed(route_key, failure);
        if let Some(bucket) = self.routes.get_mut(route_key) {
            let dropped: usize = bucket.examples.drain(..).map(|e| e.bytes()).sum();
            self.bytes -= dropped;
        }
        backoff
    }

    pub fn route_count(&self) -> usize {
        self.routes.len()
    }
}

fn fold(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

/// Cold: one folded request seen `COLD_REPEATS` times, always with one reply. Full:
/// `FULL_MIN_TRACES` traces with at least two replies that each recur `MIN_PER_REPLY` times.
fn trigger(examples: &VecDeque<Example>) -> Option<Trigger> {
    let mut replies: HashMap<&str, usize> = HashMap::new();
    for example in examples {
        *replies.entry(example.reply.trim()).or_default() += 1;
    }
    let recurring = replies.values().filter(|&&n| n >= MIN_PER_REPLY).count();
    if examples.len() >= FULL_MIN_TRACES && recurring >= 2 {
        return Some(Trigger::Full);
    }
    let mut requests: HashMap<String, (usize, &str, bool)> = HashMap::new();
    for example in examples {
        let entry = requests.entry(fold(&example.text)).or_insert((0, example.reply.as_str(), true));
        entry.0 += 1;
        entry.2 &= entry.1 == example.reply;
    }
    requests.values().any(|&(n, _, consistent)| n >= COLD_REPEATS && consistent).then_some(Trigger::Cold)
}

/// `rk-<first 12 hex digits>.int8`, the name `scripts/kasc_build.py` gives the same route.
pub fn module_name(route_key: &str) -> String {
    let hex = route_key.trim_start_matches("sha256:");
    format!("rk-{}.int8", &hex[..hex.len().min(12)])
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

    /// Reads new trace lines; returns the next due route and its job, if any.
    pub fn poll(&self, owned: &HashSet<String>) -> Option<(String, Trigger, Value)> {
        let mut buckets = self.buckets.lock().unwrap();
        if let Err(error) = self.tail.lock().unwrap().read_into(&mut buckets) {
            eprintln!("kascd: compiler: cannot read {}: {error}", self.settings.home.trace_log().display());
        }
        let (route_key, trigger) = buckets.due(owned)?;
        let job = buckets.job(&route_key, trigger)?;
        Some((route_key, trigger, job))
    }

    /// Runs the worker on one job; never panics, and every failure is a `Refused`.
    pub async fn compile(&self, route_key: &str, trigger: Trigger, mut job: Value) -> WorkerOutcome {
        let name = module_name(route_key);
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
                job["examples"].as_array().map_or(0, Vec::len),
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
        let failure = json!({"reason": reason, "failed_gates": failing});
        let (tries, retry_at) = self.buckets.lock().unwrap().failed(route_key, failure);
        let receipt = json!({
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

    /// A module of this route was archived: drop its traces and back off.
    pub fn archived(&self, route_key: &str, reason: &str) {
        let (tries, retry_at) = self.buckets.lock().unwrap().archived(route_key, reason);
        eprintln!("kascd: compiler: {route_key} archived; {}", retry_message(tries, retry_at));
    }

    pub fn describe(&self) -> Value {
        let stats = self.stats.lock().unwrap().clone();
        json!({
            "enabled": true,
            "backend": self.settings.config.backend,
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

    fn line(route: &str, text: &str, reply: &str) -> String {
        json!({"status": "MISS", "route_key": route, "system": "s", "user_text": text,
               "upstream_status": 200, "upstream_response": reply, "request_messages": []})
        .to_string()
    }

    const A: &str = "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const B: &str = "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    #[test]
    fn only_successful_misses_and_abstains_with_text_are_kept() {
        let mut buckets = Buckets::default();
        buckets.observe(&line(A, "q", "a"));
        let hit = json!({"status": "HIT", "route_key": A, "user_text": "q", "upstream_status": 200, "upstream_response": "a"});
        buckets.observe(&hit.to_string());
        let failed = json!({"status": "MISS", "route_key": A, "user_text": "q", "upstream_status": 500, "upstream_response": "a"});
        buckets.observe(&failed.to_string());
        let no_text = json!({"status": "MISS", "route_key": A, "user_text": null, "upstream_status": 200, "upstream_response": "a"});
        buckets.observe(&no_text.to_string());
        buckets.observe(&line(A, &"x".repeat(MAX_TEXT_BYTES + 1), "a"));
        buckets.observe("not json");
        assert_eq!(buckets.routes[A].seen, 1);
    }

    #[test]
    fn cold_needs_three_folded_repeats_with_one_reply() {
        let mut buckets = Buckets::default();
        let owned = HashSet::new();
        buckets.observe(&line(A, "What is the refund window?", "30 days"));
        buckets.observe(&line(A, "what is  the REFUND window?", "30 days"));
        assert_eq!(buckets.due(&owned), None);
        buckets.observe(&line(A, "What is the refund window?  ", "30 days"));
        assert_eq!(buckets.due(&owned), Some((A.to_string(), Trigger::Cold)));

        buckets.observe(&line(B, "q", "yes"));
        buckets.observe(&line(B, "q", "no"));
        buckets.observe(&line(B, "q", "yes"));
        assert_eq!(buckets.due(&owned).map(|d| d.0), Some(A.to_string()), "B answered q two ways");
    }

    #[test]
    fn full_needs_two_recurring_replies_over_twenty_traces() {
        let mut buckets = Buckets::default();
        for i in 0..19 {
            buckets.observe(&line(A, &format!("ticket {i}"), if i % 2 == 0 { "P1" } else { "P2" }));
        }
        assert_eq!(buckets.due(&HashSet::new()), None);
        buckets.observe(&line(A, "ticket 19", "P1"));
        assert_eq!(buckets.due(&HashSet::new()), Some((A.to_string(), Trigger::Full)));
    }

    #[test]
    fn owned_routes_are_never_due_and_a_bucket_found_not_due_waits_for_a_new_trace() {
        let mut buckets = Buckets::default();
        for _ in 0..3 {
            buckets.observe(&line(A, "q", "a"));
        }
        assert_eq!(buckets.due(&HashSet::from([A.to_string()])), None);
        assert!(buckets.due(&HashSet::new()).is_some(), "no longer owned (an archive also backs off)");
        buckets.observe(&line(B, "q", "x"));
        assert_eq!(buckets.due(&HashSet::from([A.to_string()])), None);
        assert_eq!(buckets.routes[B].checked, 1, "B was found not due at 1 trace");
        buckets.observe(&line(B, "q", "x"));
        buckets.observe(&line(B, "q", "x"));
        assert_eq!(buckets.due(&HashSet::from([A.to_string()])).map(|d| d.0), Some(B.to_string()));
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
        assert_eq!(buckets.due(&HashSet::new()).map(|d| d.0), Some(B.to_string()), "most traces first");
        assert_eq!(buckets.due(&HashSet::from([B.to_string()])).map(|d| d.0), Some(A.to_string()));
    }

    #[test]
    fn a_failure_backs_off_until_the_trace_count_doubles_and_stops_after_max_tries() {
        let mut buckets = Buckets::default();
        let owned = HashSet::new();
        for _ in 0..3 {
            buckets.observe(&line(A, "q", "a"));
        }
        assert!(buckets.due(&owned).is_some());
        assert_eq!(buckets.failed(A, json!({"reason": "gate"})), (1, 6));
        for seen in 4..6 {
            buckets.observe(&line(A, "q", "a"));
            assert_eq!(buckets.due(&owned), None, "seen {seen} < 6");
        }
        buckets.observe(&line(A, "q", "a"));
        assert!(buckets.due(&owned).is_some(), "6 traces: try again");
        for _ in 1..MAX_TRIES {
            buckets.failed(A, json!({"reason": "gate"}));
        }
        for _ in 0..100 {
            buckets.observe(&line(A, "q", "a"));
        }
        assert_eq!(buckets.due(&owned), None, "gave up after {MAX_TRIES} tries");
        let job = buckets.job(A, Trigger::Cold).unwrap();
        assert_eq!(job["prior_failures"].as_array().unwrap().len(), MAX_PRIOR_FAILURES);
    }

    #[test]
    fn an_archive_drops_the_teaching_traces_and_backs_off() {
        let mut buckets = Buckets::default();
        for _ in 0..30 {
            buckets.observe(&line(A, "refund window?", "30 days"));
        }
        assert_eq!(buckets.archived(A, "canary agreement 0/20"), (1, 60));
        assert!(buckets.routes[A].examples.is_empty());
        assert_eq!(buckets.bytes, 0);
        for _ in 0..29 {
            buckets.observe(&line(A, "refund window?", "14 days"));
        }
        assert_eq!(buckets.due(&HashSet::new()), None);
        buckets.observe(&line(A, "refund window?", "14 days"));
        assert_eq!(buckets.due(&HashSet::new()), Some((A.to_string(), Trigger::Cold)));
        let job = buckets.job(A, Trigger::Cold).unwrap();
        assert!(job["examples"].as_array().unwrap().iter().all(|e| e["reply"] == "14 days"));
        assert!(job["prior_failures"][0]["reason"].as_str().unwrap().starts_with("archived after mounting"));
    }

    #[test]
    fn buckets_are_bounded_per_route_and_in_route_count() {
        let mut buckets = Buckets::default();
        for i in 0..MAX_TRACES_PER_ROUTE + 10 {
            buckets.observe(&line(A, &format!("q{i}"), "a"));
        }
        assert_eq!(buckets.routes[A].examples.len(), MAX_TRACES_PER_ROUTE);
        assert_eq!(buckets.routes[A].examples[0].text, "q10", "oldest dropped");
        for i in 0..MAX_ROUTES {
            buckets.observe(&line(&format!("sha256:{i:064x}"), "q", "a"));
        }
        assert_eq!(buckets.route_count(), MAX_ROUTES);
        assert!(!buckets.routes.contains_key(A), "the stalest route was evicted");
        let total: usize = buckets.routes.values().flat_map(|b| &b.examples).map(Example::bytes).sum();
        assert_eq!(buckets.bytes, total);
    }

    #[test]
    fn the_job_carries_other_routes_texts_as_ood_probes() {
        let mut buckets = Buckets::default();
        for _ in 0..3 {
            buckets.observe(&line(A, "q", "a"));
        }
        buckets.observe(&line(B, "write a poem", "roses"));
        let job = buckets.job(A, Trigger::Cold).unwrap();
        assert_eq!(job["name"], "rk-aaaaaaaaaaaa.int8");
        assert_eq!(job["ood_texts"], json!(["write a poem"]));
        assert_eq!(job["examples"].as_array().unwrap().len(), 3);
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
