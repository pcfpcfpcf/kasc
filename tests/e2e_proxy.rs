//! End-to-end: a live `kascd serve` process between a client and a mock Anthropic + OpenAI
//! upstream (300 ms think time, real SSE framing), with research/ticket_triage.int8.kasc mounted.
//!
//! Needs the compiled artifact (python3 research/compile_text_kasc.py), the bge-base-en-v1.5
//! ONNX export (KASC_EMBEDDER_DIR, default: the Hugging Face cache) and ONNX Runtime
//! (ORT_DYLIB_PATH, set by .cargo/config.toml after scripts/fetch_onnxruntime.sh).
//! The expected labels below are the Python reference decisions for the same inputs.

use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderMap, Uri};
use axum::response::Response;
use axum::Router;
use futures_util::StreamExt;
use serde_json::{json, Value};

const UPSTREAM_DELAY: Duration = Duration::from_millis(300);
/// Pause between the first SSE event and the rest, to prove kascd streams instead of buffering.
const UPSTREAM_STREAM_GAP: Duration = Duration::from_millis(300);
const STARTUP_TIMEOUT: Duration = Duration::from_secs(60);
const TRACE_TIMEOUT: Duration = Duration::from_secs(5);
const MODULE_FILE: &str = "ticket_triage.int8.kasc";
const MODULE_NAME: &str = "ticket_triage.int8";
const EMBEDDER_CACHE: &str = ".cache/huggingface/hub/models--BAAI--bge-base-en-v1.5/snapshots";

/// Must equal TRIAGE_SYSTEM_PROMPT in research/compile_text_kasc.py (the artifact's route_key).
const TRIAGE_SYSTEM_PROMPT: &str =
    "Triage the support ticket under the SLA policy. Reply with exactly one label: P0_PAGE, P1_URGENT, P2_NORMAL or SPAM_CLOSE.";
const P1_TICKET: &str =
    "hello, the slack integration stopped posting notifications our ops team is losing hours to this";
const P0_TICKET: &str = "every single checkout fails, customers literally cannot pay us we are in incident mode";
const OOD_PROMPT: &str = "Write a Python quicksort";

#[derive(Clone)]
struct Call {
    path: String,
    headers: HeaderMap,
}

type Calls = Arc<Mutex<Vec<Call>>>;

fn anthropic_events(model: &str) -> Vec<String> {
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

fn openai_chunks(model: &str) -> Vec<String> {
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
async fn upstream_handler(State(calls): State<Calls>, uri: Uri, headers: HeaderMap, body: Bytes) -> Response {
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
fn paced_stream(events: Vec<String>) -> Body {
    let stream = futures_util::stream::iter(events.into_iter().enumerate()).then(|(index, event)| async move {
        if index == 1 {
            tokio::time::sleep(UPSTREAM_STREAM_GAP).await;
        }
        Ok::<_, std::io::Error>(Bytes::from(event))
    });
    Body::from_stream(stream)
}

async fn start_upstream() -> (String, Calls) {
    let calls: Calls = Arc::default();
    let app = Router::new().fallback(upstream_handler).with_state(calls.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (url, calls)
}

struct Kascd(Child);

impl Drop for Kascd {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn embedder_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("KASC_EMBEDDER_DIR") {
        return PathBuf::from(dir);
    }
    let snapshots = Path::new(&std::env::var("HOME").unwrap_or_default()).join(EMBEDDER_CACHE);
    let snapshot = std::fs::read_dir(&snapshots).ok().and_then(|mut entries| entries.next()).and_then(Result::ok);
    snapshot
        .map(|entry| entry.path())
        .unwrap_or_else(|| panic!("no bge-base-en-v1.5 snapshot under {}; set KASC_EMBEDDER_DIR", snapshots.display()))
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

struct Reply {
    status: String,
    headers: HeaderMap,
    body: String,
    first_byte: Duration,
    total: Duration,
}

async fn send(client: &reqwest::Client, url: &str, headers: &[(&str, &str)], body: Value) -> Reply {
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

fn header<'a>(reply: &'a Reply, name: &str) -> &'a str {
    reply.headers.get(name).map(|v| v.to_str().unwrap()).unwrap_or("")
}

fn sse_event_names(body: &str) -> Vec<&str> {
    body.lines().filter_map(|line| line.strip_prefix("event: ")).collect()
}

fn calls_to(calls: &Calls, path: &str) -> Vec<Call> {
    calls.lock().unwrap().iter().filter(|c| c.path == path).cloned().collect()
}

fn receipt(case: &str, reply: &Reply, detail: &str) {
    println!(
        "{case:<44} status={:<7} module={:<18} latency_us={:<6} reflex_us={:<3} stage={} {detail}",
        reply.status,
        header(reply, "x-kasc-module"),
        header(reply, "x-kasc-latency-us"),
        header(reply, "x-kasc-reflex-us"),
        header(reply, "x-kasc-stage"),
    );
}

async fn wait_for_trace(path: &Path, lines: usize) -> Vec<Value> {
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

async fn stats(client: &reqwest::Client, base: &str) -> Value {
    let text = client.get(format!("{base}/v1/stats")).send().await.unwrap().text().await.unwrap();
    serde_json::from_str(&text).unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn proxy_routes_hits_locally_and_streams_the_rest_upstream() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let artifact = root.join("research").join(MODULE_FILE);
    assert!(artifact.exists(), "{} missing: run python3 research/compile_text_kasc.py", artifact.display());
    let work = std::env::temp_dir().join(format!("kascd-e2e-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    let modules = work.join("modules");
    std::fs::create_dir_all(&modules).unwrap();
    std::fs::copy(&artifact, modules.join(MODULE_FILE)).unwrap();
    let trace_log = work.join("traces.jsonl");

    let (upstream, calls) = start_upstream().await;
    let listen = format!("127.0.0.1:{}", free_port());
    let base = format!("http://{listen}");
    let _kascd = Kascd(
        Command::new(env!("CARGO_BIN_EXE_kascd"))
            .args(["serve", "--listen", &listen, "--upstream-url", &upstream, "--trace-log"])
            .arg(&trace_log)
            .arg("--modules-dir")
            .arg(&modules)
            .arg("--embedder-dir")
            .arg(embedder_dir())
            .spawn()
            .expect("kascd binary starts"),
    );
    let client = reqwest::Client::new();
    let deadline = Instant::now() + STARTUP_TIMEOUT;
    while client.get(format!("{base}/health")).send().await.is_err() {
        assert!(Instant::now() < deadline, "kascd did not answer /health within {STARTUP_TIMEOUT:?}");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let messages_url = format!("{base}/v1/messages");
    let chat_url = format!("{base}/v1/chat/completions");
    println!("--- kascd e2e receipt (upstream delay {UPSTREAM_DELAY:?}) ---");

    // Case A: in-domain ticket on the fast lane (system prompt matches route_key).
    let ticket_json =
        json!({"ticket": P1_TICKET, "plan": "ENTERPRISE", "open_incidents": 1, "sla_breach_mins": 13}).to_string();
    let case_a = json!({"model": "claude-haiku-5-5", "max_tokens": 16, "system": TRIAGE_SYSTEM_PROMPT,
                        "messages": [{"role": "user", "content": ticket_json}]});
    let hit = send(&client, &messages_url, &[], case_a.clone()).await;
    let message: Value = serde_json::from_str(&hit.body).unwrap();
    assert_eq!(hit.status, "HIT", "{}", hit.body);
    assert_eq!(header(&hit, "x-kasc-module"), MODULE_NAME);
    assert_eq!(header(&hit, "x-kasc-stage"), "0");
    assert!(header(&hit, "x-kasc-latency-us").parse::<u64>().unwrap() > 0);
    assert!(!header(&hit, "x-kasc-reflex-us").is_empty());
    assert_eq!(message["type"], "message");
    assert_eq!(message["role"], "assistant");
    assert_eq!(message["model"], "claude-haiku-5-5");
    assert_eq!(message["stop_reason"], "end_turn");
    assert_eq!(message["content"], json!([{"type": "text", "text": "P1_URGENT"}]));
    assert!(message["id"].as_str().unwrap().starts_with("kasc_") && message["usage"].is_object());
    receipt("A  anthropic in-domain, JSON body", &hit, "answer=P1_URGENT");

    let case_a_stream = json!({"model": "claude-haiku-5-5", "max_tokens": 16, "stream": true,
                               "system": [{"type": "text", "text": TRIAGE_SYSTEM_PROMPT}],
                               "messages": [{"role": "user", "content": [{"type": "text", "text": P1_TICKET}]}]});
    let meta = json!({"plan": "ENTERPRISE", "open_incidents": 1, "sla_breach_mins": 13}).to_string();
    let hit_stream = send(&client, &messages_url, &[("x-kasc-meta", &meta)], case_a_stream).await;
    assert_eq!(hit_stream.status, "HIT", "{}", hit_stream.body);
    assert_eq!(header(&hit_stream, "content-type"), "text/event-stream");
    assert_eq!(
        sse_event_names(&hit_stream.body),
        [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop"
        ]
    );
    assert!(hit_stream.body.contains(r#""text":"P1_URGENT","type":"text_delta""#), "{}", hit_stream.body);
    receipt("A  anthropic in-domain, stream + X-Kasc-Meta", &hit_stream, "answer=P1_URGENT (SSE)");
    assert_eq!(calls.lock().unwrap().len(), 0, "a HIT must not call upstream");

    // Case B: out-of-domain prompt, streamed upstream with headers untouched, then traced.
    let case_b = json!({"model": "claude-haiku-5-5", "max_tokens": 256, "stream": true,
                        "messages": [{"role": "user", "content": OOD_PROMPT}]});
    let auth = [
        ("x-api-key", "sk-test-123"),
        ("anthropic-version", "2023-06-01"),
        ("anthropic-beta", "test-beta-1"),
        ("authorization", "Bearer sk-test-123"),
        ("x-kasc-meta", r#"{"plan": "PRO", "open_incidents": 0, "sla_breach_mins": 0}"#),
    ];
    let ood = send(&client, &messages_url, &auth, case_b).await;
    assert_eq!(ood.status, "ABSTAIN", "{}", ood.body);
    assert!(header(&ood, "x-kasc-reason").starts_with("out of domain"));
    assert_eq!(ood.body, anthropic_events("claude-haiku-5-5").concat(), "upstream SSE must arrive byte for byte");
    assert_eq!(header(&ood, "x-mock-upstream"), "1");
    assert!(
        ood.first_byte + UPSTREAM_STREAM_GAP / 2 < ood.total,
        "first byte at {:?} but body done at {:?}: kascd buffered the stream",
        ood.first_byte,
        ood.total
    );
    let forwarded = calls_to(&calls, "/v1/messages");
    assert_eq!(forwarded.len(), 1);
    for (name, value) in &auth {
        assert_eq!(forwarded[0].headers.get(*name).unwrap(), value, "header {name} not forwarded untouched");
    }
    receipt(
        "B  anthropic OOD, stream, auth headers",
        &ood,
        &format!("first_byte={:?} total={:?}", ood.first_byte, ood.total),
    );
    let traces = wait_for_trace(&trace_log, 1).await;
    assert_eq!(traces.len(), 1, "expected one trace line after Case B");
    assert_eq!(traces[0]["status"], "ABSTAIN");
    assert_eq!(traces[0]["protocol"], "anthropic");
    assert_eq!(traces[0]["upstream_status"], 200);
    assert_eq!(traces[0]["request_messages"][0]["content"], OOD_PROMPT);
    assert!(traces[0]["route_key"].as_str().unwrap().starts_with("sha256:"));
    assert_eq!(traces[0]["user_text"], OOD_PROMPT);
    assert_eq!(traces[0]["system"], "");
    assert_eq!(traces[0]["upstream_response"], "def quicksort(xs): ...", "SSE deltas reassembled");
    assert!(traces[0]["upstream_body"].as_str().unwrap().contains("event: message_stop"));
    println!(
        "B  traces.jsonl line: status={} protocol={} upstream_status={} upstream_response={} body_bytes={}",
        traces[0]["status"],
        traces[0]["protocol"],
        traces[0]["upstream_status"],
        traces[0]["upstream_response"],
        traces[0]["upstream_body"].as_str().unwrap().len()
    );

    let count =
        send(&client, &format!("{base}/v1/messages/count_tokens"), &auth[..2], json!({"model": "m", "messages": []}))
            .await;
    assert_eq!(count.body, r#"{"input_tokens":42}"#);
    assert_eq!(count.status, "", "auxiliary endpoints pass through with no kascd headers");
    assert_eq!(calls_to(&calls, "/v1/messages/count_tokens")[0].headers.get("x-api-key").unwrap(), "sk-test-123");
    println!("B  POST /v1/messages/count_tokens passed through: {}", count.body);

    // Case C: OpenAI adapter through the same router (Stage 1: no system prompt).
    let ticket_json =
        json!({"ticket": P0_TICKET, "plan": "ENTERPRISE", "open_incidents": 2, "sla_breach_mins": 0}).to_string();
    let case_c = json!({"model": "gpt-test", "messages": [{"role": "user", "content": ticket_json}]});
    let openai_hit = send(&client, &chat_url, &[], case_c).await;
    let completion: Value = serde_json::from_str(&openai_hit.body).unwrap();
    assert_eq!(openai_hit.status, "HIT", "{}", openai_hit.body);
    assert_eq!(header(&openai_hit, "x-kasc-stage"), "1");
    assert_eq!(completion["object"], "chat.completion");
    assert_eq!(completion["choices"][0]["message"], json!({"role": "assistant", "content": "P0_PAGE"}));
    assert_eq!(completion["choices"][0]["finish_reason"], "stop");
    receipt("C  openai in-domain", &openai_hit, "answer=P0_PAGE");
    let case_c_ood =
        json!({"model": "gpt-test", "stream": true, "messages": [{"role": "user", "content": OOD_PROMPT}]});
    let openai_ood =
        send(&client, &chat_url, &[("x-kasc-meta", auth[4].1), ("authorization", "Bearer sk-test-123")], case_c_ood)
            .await;
    assert_eq!(openai_ood.status, "ABSTAIN", "{}", openai_ood.body);
    assert_eq!(openai_ood.body, openai_chunks("gpt-test").concat());
    assert_eq!(calls_to(&calls, "/v1/chat/completions").len(), 1);
    receipt("C  openai OOD, stream", &openai_ood, "upstream SSE passed through");

    // Case E (before rollback): exact counts and the mounted module.
    let before = stats(&client, &base).await;
    assert_eq!(
        (before["hit"].as_u64(), before["abstain"].as_u64(), before["miss"].as_u64()),
        (Some(3), Some(2), Some(0))
    );
    assert_eq!(before["modules"], json!([MODULE_NAME]));
    assert!(before["p50_hit_latency_us"].as_u64().unwrap() > 0);
    println!("E  /v1/stats before rm: {before}");

    // Case D: rm + reload unmounts the module; Case A now falls back upstream.
    std::fs::remove_file(modules.join(MODULE_FILE)).unwrap();
    let reloaded: Value =
        serde_json::from_str(&client.post(format!("{base}/v1/reload")).send().await.unwrap().text().await.unwrap())
            .unwrap();
    assert_eq!(reloaded["modules"], json!([]));
    let upstream_before = calls_to(&calls, "/v1/messages").len();
    let rolled_back = send(&client, &messages_url, &[], case_a).await;
    assert_eq!(rolled_back.status, "MISS", "{}", rolled_back.body);
    assert_eq!(header(&rolled_back, "x-kasc-reason"), "no modules mounted");
    assert_eq!(serde_json::from_str::<Value>(&rolled_back.body).unwrap()["content"][0]["text"], "mock upstream");
    assert_eq!(calls_to(&calls, "/v1/messages").len(), upstream_before + 1);
    receipt("D  rm + /v1/reload, resend Case A", &rolled_back, &format!("reload={reloaded}"));

    // Case E (after rollback).
    let after = stats(&client, &base).await;
    assert_eq!((after["hit"].as_u64(), after["abstain"].as_u64(), after["miss"].as_u64()), (Some(3), Some(2), Some(1)));
    assert_eq!(after["modules"], json!([]));
    assert_eq!(after["trace_dropped"], 0);
    println!("E  /v1/stats after rm:  {after}");
    assert_eq!(
        wait_for_trace(&trace_log, 3).await.len(),
        3,
        "B, C-ood and D are traced; hits and count_tokens are not"
    );
    let _ = std::fs::remove_dir_all(&work);
}
