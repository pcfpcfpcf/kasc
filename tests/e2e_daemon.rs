//! Daemon lifecycle through the real CLI: `start` with no environment exports (ONNX Runtime and
//! the embedder are discovered), `status`, a refused second `start`, `reload` + `modules`,
//! `logs`, `stop` flushing the trace log, and a stale pid file being reclaimed.

mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::{json, Value};

use common::*;

const KASCD: &str = env!("CARGO_BIN_EXE_kascd");

fn kascd(home: &Path, args: &[&str]) -> Output {
    Command::new(KASCD)
        .args(args)
        .arg("--home")
        .arg(home)
        // Zero-flag onboarding: even with ORT_DYLIB_PATH in the caller's environment, kascd must
        // find vendor/ itself.
        .env_remove("ORT_DYLIB_PATH")
        .env_remove("KASC_HOME")
        .output()
        .expect("kascd runs")
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn pid_file(home: &Path) -> Option<Value> {
    std::fs::read_to_string(home.join("kascd.pid")).ok().map(|text| serde_json::from_str(&text).unwrap())
}

/// `kill(pid, 0)` checks the process exists without signalling it, on Linux and macOS alike.
fn alive(pid: u64) -> bool {
    // SAFETY: signal 0 only performs the permission and existence check.
    unsafe { libc::kill(pid as libc::pid_t, 0) == 0 }
}

/// Stops the daemon if the test fails half way, so no process outlives the test.
struct StopOnDrop(PathBuf);

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        if let Some(pid) = pid_file(&self.0).and_then(|p| p["pid"].as_u64()) {
            let _ = Command::new("kill").arg(pid.to_string()).status();
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn daemon_starts_reports_reloads_and_stops_cleanly() {
    let home = scratch_home("e2e-daemon");
    let _guard = StopOnDrop(home.clone());
    let (upstream, _calls) = start_upstream().await;
    let listen = format!("127.0.0.1:{}", free_port());

    let started = kascd(&home, &["start", "--upstream", &upstream, "--listen", &listen]);
    assert!(started.status.success(), "start failed:\n{}{}", stdout(&started), stderr(&started));
    assert!(stdout(&started).contains(&format!("on {listen} -> {upstream}")), "{}", stdout(&started));
    println!("start:   {}", stdout(&started).trim());
    let config = std::fs::read_to_string(home.join("config.toml")).unwrap();
    assert!(config.contains(&format!("upstream_url = \"{upstream}\"")), "--upstream is saved:\n{config}");
    assert!(home.join("modules").is_dir() && home.join("archive").is_dir());
    let pid = pid_file(&home).expect("the daemon writes kascd.pid");
    assert_eq!(pid["listen"], listen);
    let pid = pid["pid"].as_u64().unwrap();
    assert!(alive(pid));

    let status = kascd(&home, &["status"]);
    assert!(status.status.success());
    let report = stdout(&status);
    assert!(report.contains(&format!("kascd running: pid {pid}")) && report.contains("0 active, 0 shadow"), "{report}");
    println!("status:\n{report}");

    let again = kascd(&home, &["start", "--listen", &listen]);
    assert!(!again.status.success());
    assert!(stderr(&again).contains("already running"), "{}", stderr(&again));

    std::fs::copy(triage_artifact(), home.join("modules").join(MODULE_FILE)).unwrap();
    let reload = kascd(&home, &["reload"]);
    assert!(stdout(&reload).contains(&format!("1 module(s) mounted: {MODULE_NAME}")), "{}", stdout(&reload));
    let table = stdout(&kascd(&home, &["modules"]));
    assert!(table.starts_with("name") && table.contains(MODULE_NAME) && table.contains("active"), "{table}");
    println!("modules:\n{table}");

    // A request that goes upstream, so `stop` has a trace to flush.
    let client = reqwest::Client::new();
    let request = json!({"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": OOD_PROMPT}]});
    let reply = send(&client, &format!("http://{listen}/v1/messages"), &[], request).await;
    assert_ne!(reply.status, "HIT");

    let logs = stdout(&kascd(&home, &["logs", "-n", "3"]));
    assert_eq!(logs.lines().count(), 3, "{logs}");

    let stopped = kascd(&home, &["stop"]);
    assert!(stopped.status.success(), "{}", stderr(&stopped));
    assert!(stdout(&stopped).contains(&format!("kascd stopped (pid {pid})")));
    assert!(!alive(pid), "the daemon exited");
    assert!(pid_file(&home).is_none(), "kascd.pid is removed");
    let traces = std::fs::read_to_string(home.join("traces.jsonl")).unwrap();
    assert_eq!(traces.lines().count(), 1, "the upstream request was traced before exit");
    assert!(std::fs::read_to_string(home.join("kascd.log")).unwrap().contains("trace log flushed"));
    assert!(stdout(&kascd(&home, &["status"])).contains("not running"));
    assert!(stdout(&kascd(&home, &["stop"])).contains("not running"));

    // A pid file left by a crash names a dead pid: status reclaims it.
    let stale = json!({"pid": i32::MAX, "listen": listen, "started_at": "2026-12-01T00:00:00.000Z"});
    std::fs::write(home.join("kascd.pid"), stale.to_string()).unwrap();
    let status = kascd(&home, &["status"]);
    assert!(stdout(&status).contains("not running") && stderr(&status).contains("removed stale pid file"));
    assert!(pid_file(&home).is_none());
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn start_without_an_upstream_says_how_to_set_one() {
    let home = scratch_home("e2e-daemon-no-upstream");
    let output = kascd(&home, &["start"]);
    assert!(!output.status.success());
    assert!(stderr(&output).contains("kascd start --upstream"), "{}", stderr(&output));
    let _ = std::fs::remove_dir_all(&home);
}
