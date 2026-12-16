//! Adoption by meaning end to end (docs/V2_PROPOSAL.md 8.4). Acme's refunds desk is served by a
//! template module. Initech states the same task in its own words, so its prompt is no instance of
//! Acme's template and shares too few of its words for 8.3; kascd's embedder puts it close enough:
//! 1. Acme's traffic compiles the template module; it is promoted on Acme's traffic.
//! 2. Eight Initech requests nominate Initech's prompt route for Acme's module. The compiler LLM
//!    (tests/fixtures/mock_compiler_llm.py) writes a template for Initech's wording alone; the old
//!    table is compiled under it, certified on Acme's samples at Acme's limit, and checked against
//!    Initech's traces, in shadow. Nothing is compiled from Initech's own samples.
//! 3. The adoption is promoted on Initech's traffic and answers Initech at its own limit, while
//!    Acme keeps its own module.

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

/// Acme's wording of the task (tests/fixtures/mock_compiler_llm.py LONG_DESK_TEMPLATE).
fn acme_prompt(limit: u32) -> String {
    format!(
        "You work for Acme's refunds desk. Customers ask for their money back on orders, and each request arrives as \
         a JSON object with the ticket text and the amount in dollars. Reply REVIEW for refunds over ${limit}, so \
         that a person checks them, else reply APPROVE. Reply with the label only."
    )
}

/// Initech's wording of the same task: bge-base cosine 0.855 with Acme's, above 0.8456.
fn initech_prompt(limit: u32) -> String {
    format!(
        "Refund requests reach Initech's refunds desk as JSON, with the customer's ticket and the amount in dollars. \
         If the refund is over ${limit}, a person must check it, so reply REVIEW; otherwise reply APPROVE. Reply \
         with the label alone."
    )
}

fn request(system: String, case: usize) -> Value {
    let amount = AMOUNTS[case % AMOUNTS.len()];
    json!({"model": "claude-opus-5-5", "max_tokens": 16, "system": system,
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

/// The upstream follows the limit written in each deployment's own prompt, after "over $".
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
async fn a_reworded_deployment_is_adopted_by_the_old_table_and_served_at_its_own_limit() {
    let home = scratch_home("e2e-adopt");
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

    // 1. Acme's template module, promoted on Acme's traffic.
    for case in 0..SAMPLES_TO_CERTIFY {
        assert_eq!(send(&client, &url, &[], request(acme_prompt(100), case)).await.status, "MISS");
    }
    let rows = wait_for_modules_within(&client, &base, "Acme's module", COMPILE_TIMEOUT, |rows| !rows.is_empty()).await;
    let original = rows[0]["name"].as_str().unwrap().to_string();
    for case in 1000..1000 + PROMOTION_TRACES {
        assert_eq!(send(&client, &url, &[], request(acme_prompt(100), case)).await.status, "MISS");
    }
    wait_for_modules(&client, &base, "Acme's promotion", |rows| rows[0]["mode"] == "active").await;
    let first = send(&client, &url, &[], request(initech_prompt(180), 2000)).await;
    assert_eq!(header(&first, "x-kasc-reason"), "no module for this route", "a rewording is no instance");

    // 2. Eight Initech requests: nominated by meaning, adopted, certified on Acme's samples.
    for case in 2001..2000 + REVISE_MIN_TRACES {
        assert_eq!(send(&client, &url, &[], request(initech_prompt(180), case)).await.status, "MISS");
    }
    let rows = wait_for_modules_within(&client, &base, "the adoption", COMPILE_TIMEOUT, |rows| rows.len() == 2).await;
    let adoption = rows.iter().find(|r| r["name"] != original.as_str()).unwrap();
    let adopted = adoption["name"].as_str().unwrap().to_string();
    assert_eq!((adoption["mode"].as_str(), adoption["template"].as_str()), (Some("shadow"), Some("table")));
    let module = home.join("modules").join(format!("{adopted}.kasc"));
    let receipt = kasc_section(&module, "kasc.receipt");
    assert_eq!((receipt["regime"].as_str(), receipt["revises"].as_str()), (Some("adopt"), Some(original.as_str())));
    assert_eq!(receipt["covers_arguments"], json!({"company": "Initech", "limit": 180.0}));
    assert_eq!(receipt["source_arguments"]["limit"], json!(100.0), "certified at Acme's own limit");
    assert_eq!(receipt["certificate"]["errors"], 0);
    assert_eq!(receipt["covers_traces"]["disagreeing"], 0);
    assert!(receipt["covers_traces"]["answered"].as_u64().unwrap() >= REVISE_MIN_TRACES as u64, "{receipt}");
    let abi = kasc_section(&module, "kasc.abi");
    assert!(abi["prompt_template"]["template"].as_str().unwrap().starts_with("Refund requests reach {company}"));
    println!("adopted {original} as {adopted}: {}", receipt["certificate"]);

    // 3. Promoted on Initech's traffic; then each deployment at its own limit, by its own module.
    for case in 3000..3000 + PROMOTION_TRACES {
        assert_eq!(send(&client, &url, &[], request(initech_prompt(180), case)).await.status, "MISS");
    }
    wait_for_modules(&client, &base, "the adoption's promotion", |rows| rows.iter().all(|r| r["mode"] == "active"))
        .await;
    for (system, limit, module) in [(initech_prompt(180), 180, &adopted), (acme_prompt(100), 100, &original)] {
        for case in 4000..4012 {
            let hit = send(&client, &url, &[], request(system.clone(), case)).await;
            assert_eq!(hit.status, "HIT", "{}", hit.body);
            assert!(hit.body.contains(expected(limit, case)), "{limit} {case}: {}", hit.body);
            assert_eq!(header(&hit, "x-kasc-module"), module.as_str());
        }
    }
    tokio::time::sleep(Duration::from_secs(1)).await;
    let compiler = stats(&client, &base).await["compiler"].clone();
    assert_eq!((compiler["compiled"].as_u64(), compiler["refused"].as_u64()), (Some(2), Some(0)), "{compiler}");
    let _ = std::fs::remove_dir_all(&home);
}
