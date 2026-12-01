//! End-to-end: a live `kascd serve` process between a client and a mock Anthropic + OpenAI
//! upstream (300 ms think time, real SSE framing), with research/ticket_triage.int8.kasc mounted.
//!
//! Needs the compiled artifact (python3 research/compile_text_kasc.py), the bge-base-en-v1.5
//! ONNX export and ONNX Runtime, both found by kascd's own discovery (scripts/setup.sh).
//! The expected labels below are the Python reference decisions for the same inputs.

mod common;

use std::process::Command;

use serde_json::{json, Value};

use common::*;

#[tokio::test(flavor = "multi_thread")]
async fn proxy_routes_hits_locally_and_streams_the_rest_upstream() {
    let work = scratch_home("e2e-proxy");
    let modules = work.join("modules");
    std::fs::create_dir_all(&modules).unwrap();
    std::fs::copy(triage_artifact(), modules.join(MODULE_FILE)).unwrap();
    let trace_log = work.join("traces.jsonl");

    let (upstream, calls) = start_upstream().await;
    let listen = format!("127.0.0.1:{}", free_port());
    let base = format!("http://{listen}");
    let _kascd = Kascd(
        Command::new(env!("CARGO_BIN_EXE_kascd"))
            // No canaries: this test counts every upstream call.
            .args([
                "serve",
                "--listen",
                &listen,
                "--upstream",
                &upstream,
                "--canary-rate",
                "0",
                "--no-compile",
                "--home",
            ])
            .arg(&work)
            .spawn()
            .expect("kascd binary starts"),
    );
    let client = reqwest::Client::new();
    wait_until_up(&client, &format!("{base}/health")).await;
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
    assert_eq!(header(&hit, "x-kasc-id"), message["id"], "X-Kasc-Id names the answer for X-Kasc-Outcome");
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

    // Case B: out-of-domain prompt on the triage route, streamed upstream with headers
    // untouched, then traced.
    let case_b = json!({"model": "claude-haiku-5-5", "max_tokens": 256, "stream": true, "system": TRIAGE_SYSTEM_PROMPT,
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
    assert_eq!(traces[0]["system"], TRIAGE_SYSTEM_PROMPT);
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

    // Case C: OpenAI adapter through the same router (system message carries the route).
    let ticket_json =
        json!({"ticket": P0_TICKET, "plan": "ENTERPRISE", "open_incidents": 2, "sla_breach_mins": 0}).to_string();
    let system = json!({"role": "system", "content": TRIAGE_SYSTEM_PROMPT});
    let case_c =
        json!({"model": "gpt-test", "messages": [system.clone(), {"role": "user", "content": ticket_json.clone()}]});
    let openai_hit = send(&client, &chat_url, &[], case_c).await;
    let completion: Value = serde_json::from_str(&openai_hit.body).unwrap();
    assert_eq!(openai_hit.status, "HIT", "{}", openai_hit.body);
    assert_eq!(header(&openai_hit, "x-kasc-stage"), "0");
    assert_eq!(completion["object"], "chat.completion");
    assert_eq!(completion["choices"][0]["message"], json!({"role": "assistant", "content": "P0_PAGE"}));
    assert_eq!(completion["choices"][0]["finish_reason"], "stop");
    receipt("C  openai in-domain", &openai_hit, "answer=P0_PAGE");
    let case_c_ood = json!({"model": "gpt-test", "stream": true,
                            "messages": [system, {"role": "user", "content": OOD_PROMPT}]});
    let openai_ood =
        send(&client, &chat_url, &[("x-kasc-meta", auth[4].1), ("authorization", "Bearer sk-test-123")], case_c_ood)
            .await;
    assert_eq!(openai_ood.status, "ABSTAIN", "{}", openai_ood.body);
    assert_eq!(openai_ood.body, openai_chunks("gpt-test").concat());
    assert_eq!(calls_to(&calls, "/v1/chat/completions").len(), 1);
    receipt("C  openai OOD, stream", &openai_ood, "upstream SSE passed through");

    // Case F: cross-route isolation. The same in-domain ticket under another system prompt is
    // not the triage module's route: MISS before any embedding, answered upstream.
    let other_route = json!({"model": "gpt-test", "messages": [{"role": "system", "content": "Summarise the ticket."},
                                                                 {"role": "user", "content": ticket_json}]});
    let isolated = send(&client, &chat_url, &[], other_route).await;
    assert_eq!(isolated.status, "MISS", "{}", isolated.body);
    assert_eq!(header(&isolated, "x-kasc-reason"), "no module for this route");
    assert_eq!(header(&isolated, "x-kasc-stage"), "");
    assert_eq!(calls_to(&calls, "/v1/chat/completions").len(), 2);
    receipt("F  same ticket, another system prompt", &isolated, "route-scoped: never reached the module");

    // Case E (before rollback): exact counts and the mounted module.
    let before = stats(&client, &base).await;
    assert_eq!(
        (before["hit"].as_u64(), before["abstain"].as_u64(), before["miss"].as_u64()),
        (Some(3), Some(2), Some(1))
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
    assert_eq!((after["hit"].as_u64(), after["abstain"].as_u64(), after["miss"].as_u64()), (Some(3), Some(2), Some(2)));
    assert_eq!(after["modules"], json!([]));
    assert_eq!(after["trace_dropped"], 0);
    println!("E  /v1/stats after rm:  {after}");
    assert_eq!(
        wait_for_trace(&trace_log, 4).await.len(),
        4,
        "B, C-ood, F and D are traced; hits and count_tokens are not"
    );
    let _ = std::fs::remove_dir_all(&work);
}
