//! Answers, not reply text, end to end (docs/V2_PROPOSAL.md 8.2). The upstream writes reasoning
//! before its label in 1 reply of 50, as Claude Opus 5.5 did in experiment U1. The compiler LLM
//! (tests/fixtures/mock_compiler_llm.py) declares the route's reply format `label`, so:
//! 1. the table module certifies at its first attempt, at the default epsilon of 2%;
//! 2. a wrapped reply agrees with it in shadow, and it is promoted 25/25;
//! 3. it answers with the bare label, and a canary whose upstream reply is wrapped agrees.

mod common;

use std::time::Duration;

use serde_json::{json, Value};

use common::*;

const SYSTEM: &str = "You check refund amounts. Reply with exactly one label: APPROVE or REVIEW.";
/// `compiler::min_samples(0.02, 0.05)` is 559; a few more.
const SAMPLES_TO_CERTIFY: u64 = 600;
const WRAP_EVERY: u64 = 50;
const REVIEW_ABOVE: u64 = 100;
const COMPILE_TIMEOUT: Duration = Duration::from_secs(240);
const PROMOTION_TRACES: u64 = 25;

fn amount(case: u64) -> u64 {
    (case * 37) % 400 + 1
}

fn label(amount: u64) -> &'static str {
    if amount > REVIEW_ABOVE {
        "REVIEW"
    } else {
        "APPROVE"
    }
}

fn request(case: u64) -> Value {
    json!({"model": "claude-opus-5-5", "max_tokens": 1024, "system": SYSTEM,
           "messages": [{"role": "user", "content": json!({"case": case, "amount": amount(case)}).to_string()}]})
}

/// The rule's label, with reasoning before it for every `WRAP_EVERY`-th case.
fn oracle() -> Oracle {
    std::sync::Arc::new(|_system: &str, user: &str| {
        let message: Value = serde_json::from_str(user).unwrap_or(Value::Null);
        let (case, amount) = (message["case"].as_u64().unwrap_or(1), message["amount"].as_u64().unwrap_or(0));
        let answer = label(amount);
        if case.is_multiple_of(WRAP_EVERY) {
            format!("Amount {amount} checked against the limit.\n\n{answer}")
        } else {
            answer.to_string()
        }
    })
}

/// A `.kasc` file's metadata section, its JSON values decoded.
fn kasc_section(path: &std::path::Path, section: &str) -> Value {
    let bytes = std::fs::read(path).unwrap();
    let length = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + length]).unwrap();
    serde_json::from_str(header["__metadata__"][section].as_str().unwrap()).unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_label_route_certifies_shadows_and_canaries_through_wrapped_replies() {
    let home = scratch_home("e2e-reply");
    let mock_llm = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mock_compiler_llm.py");
    let config = format!(
        "[compiler]\nbackend = \"command\"\nargv = [\"python3\", {:?}, {:?}]\ntimeout_s = 60\n",
        mock_llm.display().to_string(),
        home.join("llm-calls").display().to_string()
    );
    std::fs::write(home.join("config.toml"), config).unwrap();
    let (upstream, _calls) = start_oracle_upstream(oracle()).await;
    let (_kascd, base) = serve_kascd(&home, &upstream, &["--canary-rate", "1", "--compile-interval-ms", "100"]).await;
    let client = reqwest::Client::new();
    let url = format!("{base}/v1/messages");

    // 1. Enough traffic to certify at 2%; 1 reply in 50 is wrapped.
    for case in 1..=SAMPLES_TO_CERTIFY {
        assert_eq!(send(&client, &url, &[], request(case)).await.status, "MISS");
    }
    let rows = wait_for_modules_within(&client, &base, "the table module", COMPILE_TIMEOUT, |rows| {
        rows.iter().any(|r| r["template"] == "table")
    })
    .await;
    let name = rows[0]["name"].as_str().unwrap().to_string();
    let compiler = stats(&client, &base).await["compiler"].clone();
    assert_eq!((compiler["compiled"].as_u64(), compiler["refused"].as_u64()), (Some(1), Some(0)), "{compiler}");
    let artifact = home.join("modules").join(format!("{name}.kasc"));
    assert_eq!(kasc_section(&artifact, "kasc.abi")["reply_format"], "label");
    let receipt = kasc_section(&artifact, "kasc.receipt");
    assert_eq!(receipt["certificate"]["errors"], 0, "wrapped certify replies agree: {}", receipt["certificate"]);
    assert!(receipt["read_from_last_line"].as_u64().unwrap() > 0, "{receipt}");
    println!("certified at the first attempt: {}", receipt["certificate"]);

    // 2. Shadow: the first observation is a wrapped reply, and it agrees. Promotion lands after
    //    the 25th observation is traced, so exactly 25 requests are certain to go upstream.
    const { assert!(1000_u64.is_multiple_of(WRAP_EVERY)) };
    for case in 1000..1000 + PROMOTION_TRACES {
        assert_eq!(send(&client, &url, &[], request(case)).await.status, "MISS");
    }
    let rows = wait_for_modules(&client, &base, "promotion", |rows| rows.iter().all(|r| r["mode"] == "active")).await;
    assert_eq!(
        (rows[0]["shadow"]["n"].as_u64(), rows[0]["shadow"]["agree"].as_u64()),
        (Some(PROMOTION_TRACES), Some(PROMOTION_TRACES)),
        "{}",
        rows[0]
    );

    // 3. Active: the bare label, and a canary whose upstream reply is wrapped agrees.
    const CASE: u64 = 2000;
    const { assert!(CASE.is_multiple_of(WRAP_EVERY)) };
    let case = CASE;
    let hit = send(&client, &url, &[], request(case)).await;
    assert_eq!(hit.status, "HIT", "{}", hit.body);
    let body: Value = serde_json::from_str(&hit.body).unwrap();
    assert_eq!(body["content"][0]["text"], label(amount(case)));
    let rows = wait_for_modules(&client, &base, "the canary", |rows| rows[0]["canaries"] == 1).await;
    assert_eq!(rows[0]["canary_agreement"], 1.0, "{}", rows[0]);
}
