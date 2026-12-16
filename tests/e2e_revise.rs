//! Template revision end to end (docs/V2_PROPOSAL.md 8.3). The compiler LLM
//! (tests/fixtures/mock_compiler_llm.py) writes Acme's template with "refunds desk" left literal, as
//! Claude Opus 5.5 left a team name literal in experiment U2. Globex's "returns desk" prompt is then
//! a near miss:
//! 1. Acme's traffic compiles the template module; it is promoted on Acme's traffic.
//! 2. Eight Globex requests make Globex's prompt route due on the revise path: the embedder puts
//!    its prompt close to Acme's (docs/V2_PROPOSAL.md 8.4). The worker asks for a
//!    template covering both prompts and compiles the old table with it on Acme's samples, in
//!    shadow; nothing is compiled from Globex's own samples.
//! 3. The revision is promoted on Globex's traffic and answers Globex at its own limit, while Acme
//!    keeps its own module (the more specific template), and Initech's "claims desk", never seen,
//!    is answered by the revision at its own limit.

mod common;

use std::time::Duration;

use serde_json::{json, Value};

use common::*;

/// `compiler::min_samples(0.05, 0.05)`, plus a few.
const SAMPLES_TO_CERTIFY: usize = 240;
const COMPILE_TIMEOUT: Duration = Duration::from_secs(240);
const PROMOTION_TRACES: usize = 25;
/// `compiler::REVISE_MIN_TRACES`.
const REVISE_MIN_TRACES: usize = 8;
const AMOUNTS: [u32; 12] = [12, 35, 39, 41, 49, 80, 95, 130, 160, 220, 310, 480];

fn desk_prompt(company: &str, desk: &str, limit: u32) -> String {
    format!("You work for {company}'s {desk} desk. Reply REVIEW for refunds over ${limit}, else reply APPROVE.")
}

fn desk_request(company: &str, desk: &str, limit: u32, case: usize) -> Value {
    let amount = AMOUNTS[case % AMOUNTS.len()];
    json!({"model": "claude-opus-5-5", "max_tokens": 16, "system": desk_prompt(company, desk, limit),
           "messages": [{"role": "user",
                         "content": json!({"ticket": format!("refund case {case}"), "amount": amount}).to_string()}]})
}

fn expected(limit: u32, case: usize) -> &'static str {
    if AMOUNTS[case % AMOUNTS.len()] > limit {
        "REVIEW"
    } else {
        "APPROVE"
    }
}

/// The upstream follows the limit written in each deployment's own prompt.
fn oracle() -> Oracle {
    std::sync::Arc::new(|system: &str, user: &str| {
        let limit =
            system.split("over $").nth(1).and_then(|rest| rest.split(',').next()).and_then(|n| n.parse::<u64>().ok());
        let amount = serde_json::from_str::<Value>(user).ok().and_then(|m| m["amount"].as_u64());
        match (limit, amount) {
            (Some(limit), Some(amount)) => if amount > limit { "REVIEW" } else { "APPROVE" }.to_string(),
            _ => "I cannot tell.".to_string(),
        }
    })
}

/// A `.kasc` file's metadata section, decoded.
fn kasc_section(path: &std::path::Path, section: &str) -> Value {
    let bytes = std::fs::read(path).unwrap();
    let length = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + length]).unwrap();
    serde_json::from_str(header["__metadata__"][section].as_str().unwrap()).unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_near_miss_revises_the_template_and_is_served_from_the_source_samples() {
    let home = scratch_home("e2e-revise");
    let mock_llm = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mock_compiler_llm.py");
    let llm_record = home.join("llm-calls");
    let config = format!(
        "[compiler]\nbackend = \"command\"\nargv = [\"python3\", {:?}, {:?}]\ntimeout_s = 60\nepsilon = 0.05\n",
        mock_llm.display().to_string(),
        llm_record.display().to_string()
    );
    std::fs::write(home.join("config.toml"), config).unwrap();
    let (upstream, _calls) = start_oracle_upstream(oracle()).await;
    let (_kascd, base) = serve_kascd(&home, &upstream, &["--canary-rate", "0", "--compile-interval-ms", "100"]).await;
    let client = reqwest::Client::new();
    let url = format!("{base}/v1/messages");

    // 1. Acme's template module, with "refunds desk" literal, promoted on Acme's traffic.
    for case in 0..SAMPLES_TO_CERTIFY {
        assert_eq!(send(&client, &url, &[], desk_request("Acme", "refunds", 100, case)).await.status, "MISS");
    }
    let rows = wait_for_modules_within(&client, &base, "Acme's module", COMPILE_TIMEOUT, |rows| !rows.is_empty()).await;
    let original = rows[0]["name"].as_str().unwrap().to_string();
    for case in 1000..1000 + PROMOTION_TRACES {
        assert_eq!(send(&client, &url, &[], desk_request("Acme", "refunds", 100, case)).await.status, "MISS");
    }
    wait_for_modules(&client, &base, "Acme's promotion", |rows| rows[0]["mode"] == "active").await;
    let globex = send(&client, &url, &[], desk_request("Globex", "returns", 250, 2000)).await;
    assert_eq!(header(&globex, "x-kasc-reason"), "no module for this route", "a near miss is no instance");

    // 2. Three Globex requests: the revise path, certified on Acme's samples.
    for case in 2001..2000 + REVISE_MIN_TRACES {
        assert_eq!(send(&client, &url, &[], desk_request("Globex", "returns", 250, case)).await.status, "MISS");
    }
    let rows = wait_for_modules_within(&client, &base, "the revision", COMPILE_TIMEOUT, |rows| rows.len() == 2).await;
    let revision = rows.iter().find(|r| r["name"] != original.as_str()).unwrap();
    let revised = revision["name"].as_str().unwrap().to_string();
    assert_eq!((revision["mode"].as_str(), revision["template"].as_str()), (Some("shadow"), Some("table")));
    let receipt = kasc_section(&home.join("modules").join(format!("{revised}.kasc")), "kasc.receipt");
    assert_eq!((receipt["regime"].as_str(), receipt["revises"].as_str()), (Some("revise"), Some(original.as_str())));
    assert_eq!(receipt["covers_arguments"], json!({"company": "Globex", "desk": "returns", "limit": 250.0}));
    assert_eq!(receipt["certificate"]["errors"], 0);
    assert!(receipt["sample_count"].as_u64().unwrap() >= SAMPLES_TO_CERTIFY as u64, "Acme's samples: {receipt}");
    println!("revised {original} into {revised}: {}", receipt["certificate"]);

    // 3. Promoted on Globex's traffic; then each deployment at its own limit.
    for case in 3000..3000 + PROMOTION_TRACES {
        assert_eq!(send(&client, &url, &[], desk_request("Globex", "returns", 250, case)).await.status, "MISS");
    }
    wait_for_modules(&client, &base, "the revision's promotion", |rows| rows.iter().all(|r| r["mode"] == "active"))
        .await;
    for (company, desk, limit, module) in
        [("Globex", "returns", 250, &revised), ("Acme", "refunds", 100, &original), ("Initech", "claims", 40, &revised)]
    {
        for case in 4000..4012 {
            let hit = send(&client, &url, &[], desk_request(company, desk, limit, case)).await;
            assert_eq!(hit.status, "HIT", "{company}: {}", hit.body);
            assert!(hit.body.contains(expected(limit, case)), "{company} {case}: {}", hit.body);
            assert_eq!(header(&hit, "x-kasc-module"), module.as_str(), "{company}");
        }
    }
    tokio::time::sleep(Duration::from_secs(1)).await;
    let compiler = stats(&client, &base).await["compiler"].clone();
    assert_eq!((compiler["compiled"].as_u64(), compiler["refused"].as_u64()), (Some(2), Some(0)), "{compiler}");
    let _ = std::fs::remove_dir_all(&home);
}
