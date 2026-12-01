//! Wave 2 end to end: kascd compiles its own modules from live traffic and earns their promotion.
//!
//! A mock upstream answers three routes from an oracle; the compiler LLM is
//! tests/fixtures/mock_compiler_llm.py behind the vendor-neutral `command` backend.
//! - refunds (full path): a rule over a JSON field. The mock LLM returns an `exact_wsp` spec, the
//!   WSP script runs in the sandbox, the module mounts in shadow, earns 25 agreeing shadow
//!   observations, is promoted and then answers HITs under 30 ms.
//! - policy (cold path): one question asked three times compiles without asking the LLM; after
//!   promotion the oracle changes its answer and the canary archives the module.
//! - coin tosses (full path): the replies do not follow from the text, so the Reality Gate refuses
//!   the candidate; a negative receipt is written and more traffic short of double the traces
//!   does not start another attempt.
//! - poetry: every reply differs, so it never compiles.

mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Value};

use common::*;

const REFUND_SYSTEM: &str = "You approve refund requests. Reply APPROVE or REVIEW.";
const POLICY_SYSTEM: &str = "You answer questions about the store's policies in a few words.";
const COIN_SYSTEM: &str = "Toss a coin. Reply HEADS or TAILS.";
const COIN_TRACES: usize = 40;
const POET_SYSTEM: &str = "You are a poet. Answer every message with a new short poem.";
const WINDOW_QUESTION: &str = "What is the refund window?";
const REVIEW_ABOVE: f64 = 100.0;
const COMPILE_TIMEOUT: Duration = Duration::from_secs(240);
const PROMOTION_TRACES: u64 = 25;
/// The v1.0.0 gate (release build). A debug build tokenizes several times slower and shares the
/// machine with other tests, so it only gets a sanity bound.
const HIT_BUDGET_US: u64 = if cfg!(debug_assertions) { 100_000 } else { 30_000 };

/// 40 refund tickets: 8 openings x 5 endings, amounts cycling on both sides of the threshold.
fn refund_tickets() -> Vec<(String, u32)> {
    let openings = [
        "Please refund my order",
        "I want my money back for the purchase",
        "Requesting a refund for my order",
        "Can I get a refund on what I bought",
        "Refund please, the item arrived broken",
        "I was charged twice, refund the duplicate",
        "The product never arrived, I need a refund",
        "Cancel and refund my subscription",
    ];
    let endings = ["from last week", "number 4411", "placed on Monday", "thanks", "as soon as possible"];
    let amounts = [12, 35, 49, 80, 95, 130, 160, 220, 310, 480];
    let mut tickets = Vec::new();
    for (i, (opening, ending)) in openings.iter().flat_map(|o| endings.iter().map(move |e| (o, e))).enumerate() {
        tickets.push((format!("{opening} {ending}"), amounts[(i * 7) % amounts.len()]));
    }
    tickets
}

fn request(system: &str, user: &str) -> Value {
    json!({"model": "claude-haiku-5-5", "max_tokens": 16, "system": system,
           "messages": [{"role": "user", "content": user}]})
}

fn refund_request(ticket: &str, amount: u32) -> Value {
    request(REFUND_SYSTEM, &json!({"ticket": ticket, "amount": amount}).to_string())
}

fn oracle(flipped: Arc<AtomicBool>) -> Oracle {
    Arc::new(move |system: &str, user: &str| match system {
        REFUND_SYSTEM => {
            let amount = serde_json::from_str::<Value>(user).ok().and_then(|v| v["amount"].as_f64()).unwrap_or(0.0);
            if amount > REVIEW_ABOVE { "REVIEW" } else { "APPROVE" }.to_string()
        }
        COIN_SYSTEM => {
            let toss: usize = user.split_whitespace().nth(2).and_then(|n| n.parse().ok()).unwrap_or(0);
            if (toss * 7919 % 13).is_multiple_of(2) { "HEADS" } else { "TAILS" }.to_string()
        }
        POLICY_SYSTEM if user == WINDOW_QUESTION => {
            if flipped.load(Ordering::SeqCst) { "14 days" } else { "30 days" }.to_string()
        }
        _ => format!("a poem about {} in {} words", user, user.len()),
    })
}

fn find<'a>(rows: &'a [Value], template: &str, regime: &str) -> Option<&'a Value> {
    rows.iter().find(|r| r["template"] == template && r["regime"] == regime)
}

#[tokio::test(flavor = "multi_thread")]
async fn kascd_compiles_shadows_promotes_and_archives_its_own_modules() {
    let home = scratch_home("e2e-compile");
    let llm_record = home.join("llm-calls");
    let mock_llm = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mock_compiler_llm.py");
    let config = format!(
        "[compiler]\nbackend = \"command\"\nargv = [\"python3\", {:?}, {:?}]\ntimeout_s = 60\n",
        mock_llm.display().to_string(),
        llm_record.display().to_string()
    );
    std::fs::write(home.join("config.toml"), config).unwrap();
    let flipped = Arc::new(AtomicBool::new(false));
    let (upstream, calls) = start_oracle_upstream(oracle(flipped.clone())).await;
    let listen = format!("127.0.0.1:{}", free_port());
    // An SDK pointed at kascd itself: the loop guard must keep it from the compiler LLM.
    let own_url = format!("http://{listen}");
    let (_kascd, base) = serve_kascd_at(
        &home,
        &upstream,
        &listen,
        &["--canary-rate", "1", "--compile-interval-ms", "100"],
        &[("ANTHROPIC_BASE_URL", &own_url)],
    )
    .await;
    let client = reqwest::Client::new();
    let url = format!("{base}/v1/messages");
    let tickets = refund_tickets();

    // 1. Traffic on three routes; all of it goes upstream and is traced.
    for _ in 0..3 {
        let reply = send(&client, &url, &[], request(POLICY_SYSTEM, WINDOW_QUESTION)).await;
        assert_eq!(reply.status, "MISS");
    }
    for i in 0..6 {
        send(&client, &url, &[], request(POET_SYSTEM, &format!("the sea at hour {i}"))).await;
    }
    for (ticket, amount) in &tickets {
        let reply = send(&client, &url, &[], refund_request(ticket, *amount)).await;
        assert_eq!(reply.status, "MISS", "{}", reply.body);
    }
    for i in 0..COIN_TRACES {
        send(&client, &url, &[], request(COIN_SYSTEM, &format!("coin toss {i} for the final"))).await;
    }

    // 2. Both compilable routes compile and mount in shadow; poetry does not.
    let rows = wait_for_modules_within(&client, &base, "two compiled shadow modules", COMPILE_TIMEOUT, |rows| {
        find(rows, "exact_wsp", "full").is_some() && find(rows, "embed_head", "cold_prototype").is_some()
    })
    .await;
    assert_eq!(rows.len(), 2, "{rows:?}");
    assert!(rows.iter().all(|r| r["mode"] == "shadow" && r["reason"].as_str().unwrap().starts_with("compiled")));
    let refund = find(&rows, "exact_wsp", "full").unwrap()["name"].as_str().unwrap().to_string();
    let policy = find(&rows, "embed_head", "cold_prototype").unwrap()["name"].as_str().unwrap().to_string();
    let sidecar: Value = serde_json::from_str(
        &std::fs::read_to_string(home.join("modules").join(format!("{refund}.state.json"))).unwrap(),
    )
    .unwrap();
    assert_eq!(sidecar["mode"], "shadow");
    println!("compiled in shadow: {refund} (exact_wsp), {policy} (cold prototype)");

    // The coin route is refused once, with a negative receipt naming the failing gates.
    let deadline = std::time::Instant::now() + COMPILE_TIMEOUT;
    while stats(&client, &base).await["compiler"]["refused"] != 1 {
        assert!(std::time::Instant::now() < deadline, "the coin route was never refused");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let refusals: Vec<std::path::PathBuf> = std::fs::read_dir(home.join("archive"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.to_string_lossy().contains(".refused."))
        .collect();
    assert_eq!(refusals.len(), 1, "{refusals:?}");
    let refusal: Value = serde_json::from_str(&std::fs::read_to_string(&refusals[0]).unwrap()).unwrap();
    assert!(refusal["reason"].as_str().unwrap().starts_with("Reality Gate failed"), "{refusal}");
    assert!(refusal["gates"].as_array().unwrap().iter().any(|g| g["passed"] == false));
    assert_eq!(refusal["try"], 1);
    println!("refused: {} ({})", refusal["reason"], refusal["retry"]);
    // Backoff: fewer than double the traces start no new attempt.
    for i in COIN_TRACES..COIN_TRACES + 10 {
        send(&client, &url, &[], request(COIN_SYSTEM, &format!("coin toss {i} for the final"))).await;
    }
    tokio::time::sleep(Duration::from_secs(1)).await;
    let compiler = stats(&client, &base).await["compiler"].clone();
    assert_eq!((compiler["refused"].as_u64(), compiler["compiling"].is_null()), (Some(1), true), "{compiler}");

    // 3. Shadow: requests still go upstream and every module answer is compared.
    for i in 0..60 {
        let row = module_rows(&client, &base).await.into_iter().find(|r| r["name"] == refund.as_str()).unwrap();
        if row["mode"] == "active" {
            break;
        }
        let (ticket, amount) = &tickets[i % tickets.len()];
        let reply = send(&client, &url, &[], refund_request(ticket, *amount)).await;
        assert_eq!(reply.status, "MISS", "a shadow module never answers");
        send(&client, &url, &[], request(POLICY_SYSTEM, WINDOW_QUESTION)).await;
    }
    let rows =
        wait_for_modules(&client, &base, "both promoted", |rows| rows.iter().all(|r| r["mode"] == "active")).await;
    for row in &rows {
        assert_eq!(row["shadow"]["n"], PROMOTION_TRACES, "{row}");
        assert_eq!(row["shadow"]["agree"], PROMOTION_TRACES, "{row}");
    }

    // 4. Active: HITs, answered locally under budget (canaries replay them upstream and agree).
    let mut latencies = Vec::new();
    for (ticket, amount) in tickets.iter().take(9) {
        let hit = send(&client, &url, &[], refund_request(ticket, *amount)).await;
        assert_eq!(hit.status, "HIT", "{}", hit.body);
        let expected = if f64::from(*amount) > REVIEW_ABOVE { "REVIEW" } else { "APPROVE" };
        assert!(hit.body.contains(expected), "{amount}: {}", hit.body);
        latencies.push(header(&hit, "x-kasc-latency-us").parse::<u64>().unwrap());
    }
    latencies.sort_unstable();
    println!("refund HIT latency (kascd, us): {latencies:?}");
    let median = latencies[latencies.len() / 2];
    assert!(median < HIT_BUDGET_US, "median HIT {median} us, budget {HIT_BUDGET_US} us");
    let window = send(&client, &url, &[], request(POLICY_SYSTEM, WINDOW_QUESTION)).await;
    assert_eq!(window.status, "HIT");
    assert!(window.body.contains("30 days"));

    // 5. The oracle changes its answer: canaries disagree and archive the policy module. The
    //    HIT above has its own canary in flight; it lands (and agrees) before the flip.
    wait_for_modules(&client, &base, "the pre-flip canary", |rows| {
        rows.iter().any(|r| r["name"] == policy.as_str() && r["canaries"] == 1)
    })
    .await;
    flipped.store(true, Ordering::SeqCst);
    for _ in 0..60 {
        if send(&client, &url, &[], request(POLICY_SYSTEM, WINDOW_QUESTION)).await.status != "HIT" {
            break;
        }
    }
    let rows =
        wait_for_modules(&client, &base, "policy archived", |rows| rows.iter().all(|r| r["name"] != policy.as_str()))
            .await;
    assert_eq!(rows.len(), 1);
    let archived: Vec<String> = std::fs::read_dir(home.join("archive"))
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    let receipt = archived.iter().find(|n| n.starts_with(&policy) && n.ends_with(".receipt.json")).expect("receipt");
    let receipt: Value =
        serde_json::from_str(&std::fs::read_to_string(home.join("archive").join(receipt)).unwrap()).unwrap();
    assert!(receipt["reason"].as_str().unwrap().starts_with("canary agreement 1/20"), "{receipt}");
    let after = send(&client, &url, &[], request(POLICY_SYSTEM, WINDOW_QUESTION)).await;
    assert_eq!((after.status.as_str(), after.body.contains("14 days")), ("MISS", true));

    // 6. The compiler LLM was asked for the two full-path routes (the cold path asks nobody),
    //    and never saw kascd's address.
    let stats = stats(&client, &base).await;
    assert_eq!(stats["compiler"]["compiled"], 2, "{stats}");
    let mut prompts = 0;
    for entry in std::fs::read_dir(&llm_record).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        if name.ends_with(".env.json") {
            let env: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
            let leaked: Vec<&String> = env
                .as_object()
                .unwrap()
                .iter()
                .filter(|(_, v)| v.as_str().unwrap().contains(&listen))
                .map(|(k, _)| k)
                .collect();
            assert!(leaked.is_empty(), "the compiler LLM saw kascd's address in {leaked:?}");
        } else {
            let prompt = std::fs::read_to_string(&path).unwrap();
            assert!(prompt.contains(REFUND_SYSTEM) || prompt.contains(COIN_SYSTEM));
            prompts += 1;
        }
    }
    assert_eq!(prompts, 2);
    println!("upstream calls: {}; compiler {}", calls.lock().unwrap().len(), stats["compiler"]);
    let _ = std::fs::remove_dir_all(&home);
}
