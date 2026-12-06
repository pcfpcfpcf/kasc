//! Shared by the end-to-end tests: a mock Anthropic + OpenAI upstream (300 ms think time, real
//! SSE framing), a kascd process guard and small HTTP helpers.
#![allow(dead_code)] // each test binary uses a different subset

use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Child;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderMap, Uri};
use axum::response::Response;
use axum::Router;
use futures_util::StreamExt;
use serde_json::{json, Value};

pub const UPSTREAM_DELAY: Duration = Duration::from_millis(300);
/// Pause between the first SSE event and the rest, to prove kascd streams instead of buffering.
pub const UPSTREAM_STREAM_GAP: Duration = Duration::from_millis(300);
pub const STARTUP_TIMEOUT: Duration = Duration::from_secs(60);
pub const TRACE_TIMEOUT: Duration = Duration::from_secs(5);
pub const MODULE_FILE: &str = "ticket_triage.int8.kasc";
pub const MODULE_NAME: &str = "ticket_triage.int8";

/// Must equal TRIAGE_SYSTEM_PROMPT in research/compile_text_kasc.py (the artifact's route_key).
pub const TRIAGE_SYSTEM_PROMPT: &str =
    "Triage the support ticket under the SLA policy. Reply with exactly one label: P0_PAGE, P1_URGENT, P2_NORMAL or SPAM_CLOSE.";
pub const P1_TICKET: &str =
    "hello, the slack integration stopped posting notifications our ops team is losing hours to this";
pub const P0_TICKET: &str = "every single checkout fails, customers literally cannot pay us we are in incident mode";
pub const OOD_PROMPT: &str = "Write a Python quicksort";

/// research/ticket_triage.int8.kasc, which the e2e tests mount (python3 research/compile_text_kasc.py).
pub fn triage_artifact() -> PathBuf {
    let artifact = Path::new(env!("CARGO_MANIFEST_DIR")).join("research").join(MODULE_FILE);
    assert!(artifact.exists(), "{} missing: run python3 research/compile_text_kasc.py", artifact.display());
    artifact
}

/// A fresh, empty directory for one test's `--home`.
pub fn scratch_home(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("kascd-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Waits until `url` answers at all.
pub async fn wait_until_up(client: &reqwest::Client, url: &str) {
    let deadline = Instant::now() + STARTUP_TIMEOUT;
    while client.get(url).send().await.is_err() {
        assert!(Instant::now() < deadline, "kascd did not answer {url} within {STARTUP_TIMEOUT:?}");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

#[derive(Clone)]
pub struct Call {
    pub path: String,
    pub headers: HeaderMap,
}

pub type Calls = Arc<Mutex<Vec<Call>>>;

pub fn anthropic_events(model: &str) -> Vec<String> {
    let event = |name: &str, data: Value| format!("event: {name}\ndata: {data}\n\n");
    vec![
        event(
            "message_start",
            json!({"type": "message_start", "message": {"id": "msg_mock", "type": "message", "role": "assistant", "content": [], "model": model, "stop_reason": null, "stop_sequence": null, "usage": {"input_tokens": 12, "output_tokens": 1}}}),
        ),
        event(
            "content_block_start",
            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        ),
        event(
            "content_block_delta",
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "def quicksort"}}),
        ),
        event(
            "content_block_delta",
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "(xs): ..."}}),
        ),
        event("content_block_stop", json!({"type": "content_block_stop", "index": 0})),
        event(
            "message_delta",
            json!({"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": null}, "usage": {"output_tokens": 6}}),
        ),
        event("message_stop", json!({"type": "message_stop"})),
    ]
}

pub fn openai_chunks(model: &str) -> Vec<String> {
    let chunk = |delta: Value, finish: Value| {
        let body = json!({"id": "chatcmpl-mock", "object": "chat.completion.chunk", "created": 1, "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
        format!("data: {body}\n\n")
    };
    vec![
        chunk(json!({"role": "assistant", "content": ""}), Value::Null),
        chunk(json!({"content": "def quicksort(xs): ..."}), Value::Null),
        chunk(json!({}), json!("stop")),
        "data: [DONE]\n\n".to_string(),
    ]
}

/// Mock upstream for every path: records the call, waits, then answers in the path's protocol.
pub async fn upstream_handler(State(calls): State<Calls>, uri: Uri, headers: HeaderMap, body: Bytes) -> Response {
    calls.lock().unwrap().push(Call { path: uri.path().to_string(), headers });
    tokio::time::sleep(UPSTREAM_DELAY).await;
    let request: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let model = request["model"].as_str().unwrap_or("mock").to_string();
    let stream = request["stream"].as_bool().unwrap_or(false);
    let (content_type, body) = match (uri.path(), stream) {
        ("/v1/messages/count_tokens", _) => ("application/json", Body::from(json!({"input_tokens": 42}).to_string())),
        ("/v1/messages", true) => ("text/event-stream", paced_stream(anthropic_events(&model))),
        ("/v1/messages", false) => {
            let message = json!({"id": "msg_mock", "type": "message", "role": "assistant", "content": [{"type": "text", "text": "mock upstream"}], "model": model, "stop_reason": "end_turn", "stop_sequence": null, "usage": {"input_tokens": 12, "output_tokens": 2}});
            ("application/json", Body::from(message.to_string()))
        }
        ("/v1/chat/completions", true) => ("text/event-stream", paced_stream(openai_chunks(&model))),
        _ => {
            let completion = json!({"id": "chatcmpl-mock", "object": "chat.completion", "created": 1, "model": model, "choices": [{"index": 0, "message": {"role": "assistant", "content": "mock upstream"}, "finish_reason": "stop"}]});
            ("application/json", Body::from(completion.to_string()))
        }
    };
    Response::builder().header("content-type", content_type).header("x-mock-upstream", "1").body(body).unwrap()
}

/// First event immediately, the rest after `UPSTREAM_STREAM_GAP`.
pub fn paced_stream(events: Vec<String>) -> Body {
    let stream = futures_util::stream::iter(events.into_iter().enumerate()).then(|(index, event)| async move {
        if index == 1 {
            tokio::time::sleep(UPSTREAM_STREAM_GAP).await;
        }
        Ok::<_, std::io::Error>(Bytes::from(event))
    });
    Body::from_stream(stream)
}

pub async fn start_upstream() -> (String, Calls) {
    let calls: Calls = Arc::default();
    let app = Router::new().fallback(upstream_handler).with_state(calls.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (url, calls)
}

/// A kascd child process, killed when dropped.
pub struct Kascd(pub Child);

impl Drop for Kascd {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

pub fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

pub struct Reply {
    pub status: String,
    pub headers: HeaderMap,
    pub body: String,
    pub first_byte: Duration,
    pub total: Duration,
}

pub async fn send(client: &reqwest::Client, url: &str, headers: &[(&str, &str)], body: Value) -> Reply {
    let start = Instant::now();
    let mut request = client.post(url).header("content-type", "application/json").body(body.to_string());
    for (name, value) in headers {
        request = request.header(*name, *value);
    }
    let response = request.send().await.unwrap();
    let headers = response.headers().clone();
    let mut stream = response.bytes_stream();
    let mut bytes = Vec::new();
    let mut first_byte = None;
    while let Some(chunk) = stream.next().await {
        first_byte.get_or_insert(start.elapsed());
        bytes.extend_from_slice(&chunk.unwrap());
    }
    let status = headers.get("x-kasc-status").map(|v| v.to_str().unwrap().to_string()).unwrap_or_default();
    Reply {
        status,
        headers,
        body: String::from_utf8(bytes).unwrap(),
        first_byte: first_byte.unwrap_or_default(),
        total: start.elapsed(),
    }
}

pub fn header<'a>(reply: &'a Reply, name: &str) -> &'a str {
    reply.headers.get(name).map(|v| v.to_str().unwrap()).unwrap_or("")
}

pub fn sse_event_names(body: &str) -> Vec<&str> {
    body.lines().filter_map(|line| line.strip_prefix("event: ")).collect()
}

pub fn calls_to(calls: &Calls, path: &str) -> Vec<Call> {
    calls.lock().unwrap().iter().filter(|c| c.path == path).cloned().collect()
}

pub fn receipt(case: &str, reply: &Reply, detail: &str) {
    println!(
        "{case:<44} status={:<7} module={:<18} latency_us={:<6} embed_us={:<6} reflex_us={:<3} stage={} {detail}",
        reply.status,
        header(reply, "x-kasc-module"),
        header(reply, "x-kasc-latency-us"),
        header(reply, "x-kasc-embed-us"),
        header(reply, "x-kasc-reflex-us"),
        header(reply, "x-kasc-stage"),
    );
}

pub async fn wait_for_trace(path: &Path, lines: usize) -> Vec<Value> {
    let deadline = Instant::now() + TRACE_TIMEOUT;
    loop {
        let text = std::fs::read_to_string(path).unwrap_or_default();
        let records: Vec<Value> =
            text.lines().map(|line| serde_json::from_str(line).expect("trace line is JSON")).collect();
        if records.len() >= lines || Instant::now() > deadline {
            return records;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

pub async fn stats(client: &reqwest::Client, base: &str) -> Value {
    let text = client.get(format!("{base}/v1/stats")).send().await.unwrap().text().await.unwrap();
    serde_json::from_str(&text).unwrap()
}

/// Mock upstream that answers every request at once with `reply` as an Anthropic message.
pub async fn start_replying_upstream(reply: &str) -> (String, Calls) {
    async fn answer(State((calls, reply)): State<(Calls, Arc<String>)>, uri: Uri, headers: HeaderMap) -> Response {
        calls.lock().unwrap().push(Call { path: uri.path().to_string(), headers });
        let message = json!({"id": "msg_mock", "type": "message", "role": "assistant", "content": [{"type": "text", "text": *reply}], "model": "mock", "stop_reason": "end_turn", "stop_sequence": null, "usage": {"input_tokens": 12, "output_tokens": 2}});
        Response::builder().header("content-type", "application/json").body(Body::from(message.to_string())).unwrap()
    }
    let calls: Calls = Arc::default();
    let app = Router::new().fallback(answer).with_state((calls.clone(), Arc::new(reply.to_string())));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (url, calls)
}

/// Starts `kascd serve` on `home` and a free port; returns the guard and its base URL once up.
pub async fn serve_kascd(home: &Path, upstream: &str, extra: &[&str]) -> (Kascd, String) {
    serve_kascd_at(home, upstream, &format!("127.0.0.1:{}", free_port()), extra, &[]).await
}

/// `serve_kascd` on a chosen address with extra environment variables.
pub async fn serve_kascd_at(
    home: &Path,
    upstream: &str,
    listen: &str,
    extra: &[&str],
    envs: &[(&str, &str)],
) -> (Kascd, String) {
    let child = std::process::Command::new(env!("CARGO_BIN_EXE_kascd"))
        .args(["serve", "--listen", listen, "--upstream", upstream, "--home"])
        .arg(home)
        .args(extra)
        .envs(envs.iter().copied())
        .spawn()
        .expect("kascd binary starts");
    let kascd = Kascd(child);
    let base = format!("http://{listen}");
    wait_until_up(&reqwest::Client::new(), &format!("{base}/health")).await;
    (kascd, base)
}

/// SIGTERM, as `kascd stop` sends it, then waits for the process to exit.
pub fn terminate(kascd: &mut Kascd) {
    // SAFETY: kill(2) with a pid this test spawned and has not reaped yet.
    unsafe { libc::kill(kascd.0.id() as libc::pid_t, libc::SIGTERM) };
    let status = kascd.0.wait().unwrap();
    assert!(status.success(), "kascd exited with {status} after SIGTERM");
}

/// A triage ticket on the module's route, with the fields its schema reads.
pub fn triage_request(ticket: &str) -> Value {
    let content =
        json!({"ticket": ticket, "plan": "ENTERPRISE", "open_incidents": 1, "sla_breach_mins": 13}).to_string();
    json!({"model": "claude-haiku-5-5", "max_tokens": 16, "system": TRIAGE_SYSTEM_PROMPT,
           "messages": [{"role": "user", "content": content}]})
}

pub async fn module_rows(client: &reqwest::Client, base: &str) -> Vec<Value> {
    let text = client.get(format!("{base}/v1/modules")).send().await.unwrap().text().await.unwrap();
    serde_json::from_str::<Value>(&text).unwrap()["modules"].as_array().unwrap().clone()
}

/// Polls `/v1/modules` until `done` holds for its rows; panics after `TRACE_TIMEOUT`.
pub async fn wait_for_modules(
    client: &reqwest::Client,
    base: &str,
    what: &str,
    done: impl Fn(&[Value]) -> bool,
) -> Vec<Value> {
    wait_for_modules_within(client, base, what, TRACE_TIMEOUT, done).await
}

pub async fn wait_for_modules_within(
    client: &reqwest::Client,
    base: &str,
    what: &str,
    timeout: Duration,
    done: impl Fn(&[Value]) -> bool,
) -> Vec<Value> {
    let deadline = Instant::now() + timeout;
    loop {
        let rows = module_rows(client, base).await;
        if done(&rows) {
            return rows;
        }
        assert!(Instant::now() < deadline, "timed out waiting for {what}; modules now {rows:?}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// Decides the upstream's reply from the request's system prompt and last user message.
pub type Oracle = Arc<dyn Fn(&str, &str) -> String + Send + Sync>;

/// Mock Anthropic upstream that answers each request at once with `oracle(system, user)`.
pub async fn start_oracle_upstream(oracle: Oracle) -> (String, Calls) {
    async fn answer(
        State((calls, oracle)): State<(Calls, Oracle)>,
        uri: Uri,
        headers: HeaderMap,
        body: Bytes,
    ) -> Response {
        calls.lock().unwrap().push(Call { path: uri.path().to_string(), headers });
        let request: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
        let system = request["system"].as_str().unwrap_or_default();
        let user =
            request["messages"].as_array().and_then(|m| m.last()).map_or("", |m| m["content"].as_str().unwrap_or(""));
        let reply = oracle(system, user);
        let message = json!({"id": "msg_mock", "type": "message", "role": "assistant", "content": [{"type": "text", "text": reply}], "model": "mock", "stop_reason": "end_turn", "stop_sequence": null, "usage": {"input_tokens": 12, "output_tokens": 2}});
        Response::builder().header("content-type", "application/json").body(Body::from(message.to_string())).unwrap()
    }
    let calls: Calls = Arc::default();
    let app = Router::new().fallback(answer).with_state((calls.clone(), oracle));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (url, calls)
}
