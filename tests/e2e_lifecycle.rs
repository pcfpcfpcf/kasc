//! End-to-end lifecycle: a live `kascd serve` with research/ticket_triage.int8.kasc mounted
//! and a mock upstream that answers every request with one fixed label.
//!
//! - Shadow promotion: 25 agreeing shadow observations make the module active; a reload and a
//!   restart keep its mode and counters.
//! - Canary auto-unmount: every HIT is replayed (`--canary-rate 1`); 20 disagreeing replies
//!   archive the module, and the route falls back upstream.
//! - `X-Kasc-Outcome`: two failures reported for the same input archive the module.

mod common;

use std::path::Path;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use common::*;

const LABEL: &str = "P1_URGENT";

/// A home with the triage module in `modules/`; `shadow` adds a sidecar that makes it shadow.
fn home_with_triage(tag: &str, shadow: bool) -> std::path::PathBuf {
    let home = scratch_home(tag);
    let modules = home.join("modules");
    std::fs::create_dir_all(&modules).unwrap();
    std::fs::copy(triage_artifact(), modules.join(MODULE_FILE)).unwrap();
    if shadow {
        let bytes = std::fs::read(modules.join(MODULE_FILE)).unwrap();
        let sha: String = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
        let sidecar = json!({"mode": "shadow", "since": "2026-12-01T00:00:00.000Z",
                             "reason": "test: born shadow", "artifact_sha256": sha});
        std::fs::write(modules.join(format!("{MODULE_NAME}.state.json")), sidecar.to_string()).unwrap();
    }
    home
}

fn triage_row(rows: &[Value]) -> Option<&Value> {
    rows.iter().find(|row| row["name"] == MODULE_NAME)
}

fn sidecar(home: &Path) -> Value {
    let path = home.join("modules").join(format!("{MODULE_NAME}.state.json"));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn shadow_module_is_promoted_and_keeps_its_evidence_across_reload_and_restart() {
    let home = home_with_triage("e2e-shadow", true);
    let (upstream, calls) = start_replying_upstream(LABEL).await;
    let (mut kascd, base) = serve_kascd(&home, &upstream, &["--canary-rate", "0", "--no-compile"]).await;
    let client = reqwest::Client::new();
    let url = format!("{base}/v1/messages");

    let rows = module_rows(&client, &base).await;
    assert_eq!(triage_row(&rows).unwrap()["mode"], "shadow", "the sidecar overrides the born mode");
    assert_eq!(stats(&client, &base).await["modules_by_mode"], json!({"active": 0, "shadow": 1}));

    // In shadow the module never answers: every request goes upstream and is compared.
    for i in 0..25 {
        let reply = send(&client, &url, &[], triage_request(P1_TICKET)).await;
        assert_eq!(reply.status, "MISS", "request {i}: {}", reply.body);
        assert_eq!(header(&reply, "x-kasc-reason"), "no module for this route");
        assert!(reply.body.contains(LABEL));
    }
    assert_eq!(calls.lock().unwrap().len(), 25);
    let rows = wait_for_modules(&client, &base, "promotion", |rows| {
        triage_row(rows).is_some_and(|row| row["mode"] == "active")
    })
    .await;
    let row = triage_row(&rows).unwrap();
    assert_eq!(row["shadow"], json!({"n": 25, "agree": 25, "critical": 0}));
    assert_eq!(row["reason"], "promoted: 25/25 shadow agreement");
    assert_eq!(sidecar(&home)["mode"], "active", "a promotion is written at once");
    println!("promoted after 25 shadow observations: {row}");

    let hit = send(&client, &url, &[], triage_request(P1_TICKET)).await;
    assert_eq!((hit.status.as_str(), header(&hit, "x-kasc-stage")), ("HIT", "0"), "{}", hit.body);
    assert!(header(&hit, "x-kasc-id").starts_with("kasc_"));
    println!("HIT after promotion: {:?} end to end (debug build)", hit.total);
    assert_eq!(calls.lock().unwrap().len(), 25, "an active HIT does not call upstream (canary rate 0)");

    // Reload keeps the mode and the counters of a module whose bytes did not change.
    let reloaded: Value =
        serde_json::from_str(&client.post(format!("{base}/v1/reload")).send().await.unwrap().text().await.unwrap())
            .unwrap();
    assert_eq!(reloaded["modules"], json!([MODULE_NAME]));
    let row = triage_row(&module_rows(&client, &base).await).cloned().unwrap();
    assert_eq!((row["mode"].as_str(), row["hits"].as_u64()), (Some("active"), Some(1)));
    assert_eq!(row["shadow"]["n"], 25);
    assert_eq!(send(&client, &url, &[], triage_request(P1_TICKET)).await.status, "HIT");

    // Restart: SIGTERM flushes the sidecar; a new process resumes from it.
    terminate(&mut kascd);
    let persisted = sidecar(&home);
    assert_eq!((persisted["mode"].as_str(), persisted["hits"].as_u64()), (Some("active"), Some(2)));
    let (_kascd, base) = serve_kascd(&home, &upstream, &["--canary-rate", "0", "--no-compile"]).await;
    let row = triage_row(&module_rows(&client, &base).await).cloned().unwrap();
    assert_eq!((row["mode"].as_str(), row["hits"].as_u64()), (Some("active"), Some(2)));
    assert_eq!(row["reason"], "promoted: 25/25 shadow agreement");
    let hit = send(&client, &format!("{base}/v1/messages"), &[], triage_request(P1_TICKET)).await;
    assert_eq!(hit.status, "HIT", "{}", hit.body);
    println!("after reload and restart: {row}");
    let _ = std::fs::remove_dir_all(&home);
}

#[tokio::test(flavor = "multi_thread")]
async fn disagreeing_canaries_archive_an_active_module() {
    let home = home_with_triage("e2e-canary", false);
    // The upstream disagrees with every answer the module gives.
    let (upstream, calls) = start_replying_upstream("P2_NORMAL").await;
    let (_kascd, base) = serve_kascd(&home, &upstream, &["--canary-rate", "1", "--no-compile"]).await;
    let client = reqwest::Client::new();
    let url = format!("{base}/v1/messages");
    let auth = [("x-api-key", "sk-client-own")];

    let mut hits = 0;
    while hits < 60 {
        let reply = send(&client, &url, &auth, triage_request(P1_TICKET)).await;
        if reply.status != "HIT" {
            break;
        }
        hits += 1;
        assert!(reply.body.contains(LABEL), "the HIT is answered at once, before its canary");
    }
    let rows = wait_for_modules(&client, &base, "archive", |rows| rows.is_empty()).await;
    assert!(rows.is_empty());
    assert!((20..60).contains(&hits), "archived after {hits} HITs");
    let canaries = calls_to(&calls, "/v1/messages");
    assert!(canaries.len() >= 20);
    assert!(canaries.iter().all(|c| c.headers.get("x-api-key").unwrap() == "sk-client-own"), "client credentials");

    let after = send(&client, &url, &[], triage_request(P1_TICKET)).await;
    assert_eq!(after.status, "MISS");
    assert_eq!(header(&after, "x-kasc-reason"), "no modules mounted");
    assert!(after.body.contains("P2_NORMAL"));

    let modules = home.join("modules");
    assert!(!modules.join(MODULE_FILE).exists() && !modules.join(format!("{MODULE_NAME}.state.json")).exists());
    let archived: Vec<String> = std::fs::read_dir(home.join("archive"))
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    let receipt_name = archived.iter().find(|n| n.ends_with(".receipt.json")).expect("a receipt");
    assert!(archived.iter().any(|n| n.starts_with(MODULE_NAME) && n.ends_with(".kasc")), "{archived:?}");
    let receipt: Value =
        serde_json::from_str(&std::fs::read_to_string(home.join("archive").join(receipt_name)).unwrap()).unwrap();
    assert!(receipt["reason"].as_str().unwrap().starts_with("canary agreement 0/20"), "{receipt}");
    // Canaries already in flight may land between the decision and the archive.
    assert!(receipt["evidence"]["canary"]["recent"].as_array().unwrap().len() >= 20);
    println!("archived after {hits} HITs: {}", receipt["reason"]);
    let _ = std::fs::remove_dir_all(&home);
}

#[tokio::test(flavor = "multi_thread")]
async fn two_reported_failures_on_one_input_archive_the_module() {
    let home = home_with_triage("e2e-outcome", false);
    let (upstream, _calls) = start_replying_upstream(LABEL).await;
    let (_kascd, base) = serve_kascd(&home, &upstream, &["--canary-rate", "0", "--no-compile"]).await;
    let client = reqwest::Client::new();
    let url = format!("{base}/v1/messages");

    let first = send(&client, &url, &[], triage_request(P1_TICKET)).await;
    let second = send(&client, &url, &[], triage_request(P1_TICKET)).await;
    let other = send(&client, &url, &[], triage_request(P0_TICKET)).await;
    let ids: Vec<String> = [&first, &second, &other].iter().map(|r| header(r, "x-kasc-id").to_string()).collect();
    assert!(ids.iter().all(|id| id.starts_with("kasc_")) && ids[0] != ids[1]);

    // A pass and a failure on another input do not archive.
    let report = |verdict: &str, id: &str| format!("{verdict}; id={id}");
    let pass = report("pass", &ids[2]);
    let count_tokens = format!("{base}/v1/messages/count_tokens");
    send(&client, &count_tokens, &[("x-kasc-outcome", &pass)], json!({"model": "m", "messages": []})).await;
    let fail_first = report("fail", &ids[0]);
    send(&client, &url, &[("x-kasc-outcome", &fail_first)], triage_request(P0_TICKET)).await;
    // The same id again is not a second failure.
    send(&client, &url, &[("x-kasc-outcome", &fail_first)], triage_request(P0_TICKET)).await;
    let row = triage_row(&module_rows(&client, &base).await).cloned().expect("still mounted");
    assert_eq!(row["outcomes"], json!({"pass": 1, "fail": 1}));

    let fail_second = report("fail", &ids[1]);
    send(&client, &count_tokens, &[("x-kasc-outcome", &fail_second)], json!({"model": "m", "messages": []})).await;
    wait_for_modules(&client, &base, "archive", |rows| rows.is_empty()).await;
    let receipt = std::fs::read_dir(home.join("archive"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.to_string_lossy().ends_with(".receipt.json"))
        .unwrap();
    let receipt: Value = serde_json::from_str(&std::fs::read_to_string(receipt).unwrap()).unwrap();
    assert_eq!(receipt["reason"], "X-Kasc-Outcome: 2 failures reported for the same input");
    assert_eq!(send(&client, &url, &[], triage_request(P1_TICKET)).await.status, "MISS");
    let _ = std::fs::remove_dir_all(&home);
}
