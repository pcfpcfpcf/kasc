//! The CLI's side of the daemon: `start`, `stop`, `status`, `logs`, `reload`, `modules`.
//!
//! Nothing here creates a tokio runtime or loads ONNX Runtime, neither of which survives a
//! fork. `start` spawns `kascd serve --daemonized` with fork+exec (`Command`) in a new session,
//! then talks to it over plain HTTP from std. The daemon writes `kascd.pid` itself once its
//! listener is bound and the embedder is warm, and removes it on a clean exit.

use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::discover;
use crate::home::{self, Config, Home, PidFile};

const STARTUP_TIMEOUT: Duration = Duration::from_secs(120);
const STOP_TIMEOUT: Duration = Duration::from_secs(15);
const POLL_INTERVAL: Duration = Duration::from_millis(100);
const HTTP_TIMEOUT: Duration = Duration::from_secs(60);
const HEALTH_TIMEOUT: Duration = Duration::from_secs(2);
const LOG_TAIL_ON_FAILURE: usize = 20;
pub const DEFAULT_LOG_LINES: usize = 50;
const BYTES_PER_KB: f64 = 1024.0;

/// What `start` was asked for on its command line, beyond the saved config.
pub struct StartRequest {
    /// Saved into `config.toml` before starting.
    pub upstream: Option<String>,
    /// This run only.
    pub listen: Option<String>,
    /// This run only.
    pub no_compile: bool,
}

/// A daemon whose pid file is current: the process exists and answers `/health` with its pid.
struct Running {
    pid: PidFile,
}

/// Reads the pid file and checks it. A pid file whose process is gone, or whose address is
/// answered by some other process, is stale: it is removed and reported as not running.
fn running(home: &Home) -> Result<Option<Running>, String> {
    let Some(pid) = PidFile::read(&home.pid_path())? else { return Ok(None) };
    if home::process_alive(pid.pid) && health_pid(&pid.listen) == Some(pid.pid) {
        return Ok(Some(Running { pid }));
    }
    std::fs::remove_file(home.pid_path())
        .map_err(|e| format!("cannot remove stale {}: {e}", home.pid_path().display()))?;
    eprintln!("kascd: removed stale pid file (pid {} is not a running kascd)", pid.pid);
    Ok(None)
}

fn health_pid(listen: &str) -> Option<u32> {
    let (status, body) = http(listen, "GET", "/health", HEALTH_TIMEOUT).ok()?;
    let health: Value = serde_json::from_str(&body).ok()?;
    (status == 200).then(|| health["pid"].as_u64()).flatten().and_then(|p| u32::try_from(p).ok())
}

pub fn start(home: &Home, request: StartRequest) -> Result<(), String> {
    home.init()?;
    let mut config = Config::load(&home.config_path())?;
    if let Some(upstream) = request.upstream {
        config.upstream_url = upstream;
        config.save(&home.config_path())?;
    }
    if let Some(running) = running(home)? {
        return Err(format!(
            "kascd is already running (pid {} on {}); `kascd stop` first",
            running.pid.pid, running.pid.listen
        ));
    }
    if config.upstream_url.is_empty() {
        return Err(
            "no upstream yet: run `kascd start --upstream https://api.anthropic.com` once; it is saved to config.toml"
                .into(),
        );
    }
    let listen = request.listen.unwrap_or_else(|| config.listen.clone());
    // Resolved here so a missing library or model is reported on this terminal, not in the log.
    let runtime_lib = discover::onnxruntime(home)?;
    let embedder_dir = discover::embedder_dir(&config.embedder_dir)?;

    let log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(home.log_path())
        .map_err(|e| format!("cannot open {}: {e}", home.log_path().display()))?;
    let log_start = log.metadata().map(|m| m.len()).unwrap_or(0);
    let stderr = log.try_clone().map_err(|e| format!("cannot open {}: {e}", home.log_path().display()))?;
    let exe = std::env::current_exe().map_err(|e| format!("cannot find the kascd executable: {e}"))?;
    let home_dir =
        std::path::absolute(home.root()).map_err(|e| format!("cannot resolve {}: {e}", home.root().display()))?;
    let mut command = Command::new(exe);
    command
        .arg("serve")
        .arg("--daemonized")
        .arg("--home")
        .arg(&home_dir)
        .args(["--listen", &listen])
        .arg("--embedder-dir")
        .arg(&embedder_dir)
        .env(discover::RUNTIME_LIB_ENV, &runtime_lib)
        .stdin(Stdio::null())
        .stdout(log)
        .stderr(stderr);
    if request.no_compile {
        command.arg("--no-compile");
    }
    // SAFETY: setsid is async-signal-safe and touches no memory; the child execs right after.
    unsafe {
        command.pre_exec(|| match libc::setsid() {
            -1 => Err(std::io::Error::last_os_error()),
            _ => Ok(()),
        });
    }
    let mut child = command.spawn().map_err(|e| format!("cannot spawn kascd serve: {e}"))?;

    let deadline = Instant::now() + STARTUP_TIMEOUT;
    loop {
        if let Some(status) = child.try_wait().map_err(|e| format!("cannot watch the daemon: {e}"))? {
            return Err(format!(
                "the daemon exited during startup ({status}). Last lines of {}:\n{}",
                home.log_path().display(),
                read_tail(&home.log_path(), log_start, LOG_TAIL_ON_FAILURE)
            ));
        }
        if let Some(running) = running_child(home, child.id()) {
            print_started(&running, &config.upstream_url, &home.log_path());
            return Ok(());
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "the daemon (pid {}) did not become healthy within {} s; see {}",
                child.id(),
                STARTUP_TIMEOUT.as_secs(),
                home.log_path().display()
            ));
        }
        std::thread::sleep(POLL_INTERVAL);
    }
}

/// The child's own pid file, once it answers `/health`.
fn running_child(home: &Home, child_pid: u32) -> Option<Running> {
    let pid = PidFile::read(&home.pid_path()).ok().flatten().filter(|p| p.pid == child_pid)?;
    (health_pid(&pid.listen) == Some(child_pid)).then_some(Running { pid })
}

fn print_started(running: &Running, upstream: &str, log: &Path) {
    let modules = get_json(&running.pid.listen, "/v1/stats").map(|s| s["modules"].as_array().map_or(0, Vec::len));
    println!(
        "kascd started: pid {} on {} -> {upstream}; {} module(s) mounted; log {}",
        running.pid.pid,
        running.pid.listen,
        modules.unwrap_or(0),
        log.display()
    );
}

pub fn stop(home: &Home) -> Result<(), String> {
    let Some(running) = running(home)? else {
        println!("kascd is not running");
        return Ok(());
    };
    let pid = running.pid.pid;
    // SAFETY: plain signal delivery to a pid we just verified answers as kascd.
    if unsafe { libc::kill(pid as libc::pid_t, libc::SIGTERM) } != 0 {
        return Err(format!("cannot signal pid {pid}: {}", std::io::Error::last_os_error()));
    }
    let deadline = Instant::now() + STOP_TIMEOUT;
    while home::process_alive(pid) {
        if Instant::now() >= deadline {
            return Err(format!(
                "pid {pid} is still running {} s after SIGTERM; `kill -9 {pid}` forces it (unflushed traces are lost)",
                STOP_TIMEOUT.as_secs()
            ));
        }
        std::thread::sleep(POLL_INTERVAL);
    }
    match std::fs::remove_file(home.pid_path()) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            return Err(format!("stopped, but cannot remove {}: {e}", home.pid_path().display()))
        }
        _ => {}
    }
    println!("kascd stopped (pid {pid}); traces flushed to {}", home.trace_log().display());
    Ok(())
}

pub fn status(home: &Home) -> Result<(), String> {
    let Some(running) = running(home)? else {
        println!("kascd is not running");
        return Ok(());
    };
    let stats = get_json(&running.pid.listen, "/v1/stats")?;
    let count = |key: &str| stats[key].as_u64().unwrap_or(0);
    let (hits, misses, abstains) = (count("hit"), count("miss"), count("abstain"));
    let total = hits + misses + abstains;
    let hit_rate = match total {
        0 => "-".to_string(),
        _ => format!("{:.1}%", 100.0 * hits as f64 / total as f64),
    };
    let p50 = stats["p50_hit_latency_us"].as_u64().map_or("-".into(), |us| format!("{:.1} ms", us as f64 / 1000.0));
    println!("kascd running: pid {}, up {}", running.pid.pid, human_duration(count("uptime_s")));
    println!("  listen    {}", running.pid.listen);
    println!("  upstream  {}", stats["upstream"].as_str().unwrap_or("-"));
    println!(
        "  modules   {} active, {} shadow",
        stats["modules_by_mode"]["active"].as_u64().unwrap_or(0),
        stats["modules_by_mode"]["shadow"].as_u64().unwrap_or(0)
    );
    println!("  requests  {total} (hit {hits}, miss {misses}, abstain {abstains}); hit rate {hit_rate}; p50 hit {p50}");
    println!("  traces    {} dropped", count("trace_dropped"));
    Ok(())
}

pub fn reload(home: &Home) -> Result<(), String> {
    let running = running(home)?.ok_or("kascd is not running; `kascd start` first")?;
    let (status, body) = http(&running.pid.listen, "POST", "/v1/reload", HTTP_TIMEOUT)?;
    let result: Value =
        serde_json::from_str(&body).map_err(|e| format!("reload answered {status} with non-JSON: {e}"))?;
    if status != 200 {
        return Err(format!("reload failed: {}", result["error"].as_str().unwrap_or(&body)));
    }
    let modules: Vec<&str> = result["modules"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
    println!("reloaded: {} module(s) mounted{}", modules.len(), list_suffix(&modules));
    for failure in result["failed"].as_array().into_iter().flatten() {
        println!(
            "  not mounted {}: {}",
            failure["file"].as_str().unwrap_or("?"),
            failure["error"].as_str().unwrap_or("?")
        );
    }
    Ok(())
}

fn list_suffix(names: &[&str]) -> String {
    match names.is_empty() {
        true => String::new(),
        false => format!(": {}", names.join(", ")),
    }
}

pub fn modules(home: &Home) -> Result<(), String> {
    let running = running(home)?.ok_or("kascd is not running; `kascd start` first")?;
    let listing = get_json(&running.pid.listen, "/v1/modules")?;
    let rows = listing["modules"].as_array().cloned().unwrap_or_default();
    if rows.is_empty() {
        println!("no modules mounted ({})", home.modules_dir().display());
        return Ok(());
    }
    let header = ["name", "mode", "route_key", "regime", "hits", "abstains", "canary_agreement", "size_kb"];
    let text = |row: &Value, key: &str| match &row[key] {
        Value::String(s) => s.clone(),
        Value::Null => "-".into(),
        other => other.to_string(),
    };
    let table: Vec<Vec<String>> = rows
        .iter()
        .map(|row| {
            vec![
                text(row, "name"),
                text(row, "mode"),
                short_route_key(&text(row, "route_key")),
                text(row, "regime"),
                text(row, "hits"),
                text(row, "abstains"),
                row["canary_agreement"].as_f64().map_or("-".into(), |a| format!("{:.1}%", a * 100.0)),
                row["size_bytes"].as_f64().map_or("-".into(), |b| format!("{:.1}", b / BYTES_PER_KB)),
            ]
        })
        .collect();
    print_table(&header, &table);
    Ok(())
}

/// `80ce76b22d81…` for a prompt route, `template:80ce76b22d81…` for a template route: enough to
/// tell routes apart in a table.
fn short_route_key(key: &str) -> String {
    const SHOWN_HEX: usize = 12;
    let (kind, hex) = match key.split_once(':') {
        Some(("sha256", hex)) => ("", hex),
        Some(("template", hex)) => ("template:", hex),
        _ => return key.to_string(),
    };
    match hex.len() > SHOWN_HEX {
        true => format!("{kind}{}…", &hex[..SHOWN_HEX]),
        false => key.to_string(),
    }
}

fn print_table(header: &[&str], rows: &[Vec<String>]) {
    let widths: Vec<usize> = (0..header.len())
        .map(|i| rows.iter().map(|r| r[i].chars().count()).chain([header[i].len()]).max().unwrap_or(0))
        .collect();
    let line = |cells: Vec<&str>| {
        let padded: Vec<String> = cells.iter().zip(&widths).map(|(c, w)| format!("{c:<w$}")).collect();
        println!("{}", padded.join("  ").trim_end());
    };
    line(header.to_vec());
    for row in rows {
        line(row.iter().map(String::as_str).collect());
    }
}

pub fn logs(home: &Home, lines: usize, follow: bool) -> Result<(), String> {
    let path = home.log_path();
    if !path.exists() {
        return Err(format!("no log yet at {}; `kascd start` writes it", path.display()));
    }
    print!("{}", read_tail(&path, 0, lines));
    if !follow {
        return Ok(());
    }
    let mut file = std::fs::File::open(&path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let mut offset = file.seek(SeekFrom::End(0)).map_err(|e| e.to_string())?;
    let mut next_poll = Instant::now();
    loop {
        next_poll += POLL_INTERVAL;
        std::thread::sleep(next_poll.saturating_duration_since(Instant::now()));
        let length = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        if length < offset {
            offset = 0; // truncated or replaced: start over
        }
        file.seek(SeekFrom::Start(offset)).map_err(|e| e.to_string())?;
        let mut fresh = Vec::new();
        offset += file.read_to_end(&mut fresh).map_err(|e| e.to_string())? as u64;
        std::io::stdout().write_all(&fresh).and_then(|()| std::io::stdout().flush()).map_err(|e| e.to_string())?;
    }
}

/// The last `lines` lines of `path` written at or after byte `from`.
fn read_tail(path: &Path, from: u64, lines: usize) -> String {
    let Ok(mut file) = std::fs::File::open(path) else { return String::new() };
    if file.seek(SeekFrom::Start(from)).is_err() {
        return String::new();
    }
    let all: Vec<String> = BufReader::new(file).lines().map_while(Result::ok).collect();
    let kept = &all[all.len().saturating_sub(lines)..];
    kept.iter().map(|line| format!("{line}\n")).collect()
}

fn human_duration(seconds: u64) -> String {
    match seconds {
        s if s < 60 => format!("{s}s"),
        s if s < 3600 => format!("{}m{:02}s", s / 60, s % 60),
        s => format!("{}h{:02}m", s / 3600, s % 3600 / 60),
    }
}

fn get_json(listen: &str, path: &str) -> Result<Value, String> {
    let (status, body) = http(listen, "GET", path, HTTP_TIMEOUT)?;
    if status != 200 {
        return Err(format!("GET {path} answered {status}: {body}"));
    }
    serde_json::from_str(&body).map_err(|e| format!("GET {path} answered non-JSON: {e}"))
}

/// One HTTP/1.1 request with an empty body and `Connection: close`; returns status and body.
/// kascd's control endpoints always answer with a `Content-Length` body, never chunked.
fn http(listen: &str, method: &str, path: &str, timeout: Duration) -> Result<(u16, String), String> {
    let unreachable = |e: &dyn std::fmt::Display| format!("cannot reach kascd at {listen}: {e}");
    let address =
        listen.to_socket_addrs().map_err(|e| unreachable(&e))?.next().ok_or_else(|| unreachable(&"no address"))?;
    let mut stream = TcpStream::connect_timeout(&address, timeout).map_err(|e| unreachable(&e))?;
    stream.set_read_timeout(Some(timeout)).map_err(|e| unreachable(&e))?;
    let request =
        format!("{method} {path} HTTP/1.1\r\nHost: {listen}\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
    stream.write_all(request.as_bytes()).map_err(|e| unreachable(&e))?;
    let mut response = Vec::new();
    stream.read_to_end(&mut response).map_err(|e| unreachable(&e))?;
    let text = String::from_utf8_lossy(&response);
    let (head, body) = text.split_once("\r\n\r\n").ok_or_else(|| unreachable(&"truncated HTTP response"))?;
    let status =
        head.split_whitespace().nth(1).and_then(|s| s.parse().ok()).ok_or_else(|| unreachable(&"no HTTP status"))?;
    Ok((status, body.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kasc::tests::scratch_dir;

    #[test]
    fn tail_reads_only_what_was_written_after_the_offset() {
        let path = scratch_dir("daemon-tail").join("kascd.log");
        std::fs::write(&path, "old 1\nold 2\n").unwrap();
        let from = std::fs::metadata(&path).unwrap().len();
        std::fs::OpenOptions::new().append(true).open(&path).unwrap().write_all(b"new 1\nnew 2\nnew 3\n").unwrap();
        assert_eq!(read_tail(&path, from, 2), "new 2\nnew 3\n");
        assert_eq!(read_tail(&path, 0, 10).lines().count(), 5);
    }

    #[test]
    fn durations_and_keys_are_short() {
        assert_eq!(human_duration(42), "42s");
        assert_eq!(human_duration(192), "3m12s");
        assert_eq!(human_duration(7_500), "2h05m");
        assert_eq!(short_route_key("sha256:80ce76b22d815da2bbaf"), "80ce76b22d81…");
        assert_eq!(short_route_key("template:0123456789abcdef"), "template:0123456789ab…");
        assert_eq!(short_route_key("-"), "-");
    }

    #[test]
    fn a_dead_pid_file_is_reclaimed() {
        let home = Home::resolve(Some(scratch_dir("daemon-stale").to_str().unwrap())).unwrap();
        home.init().unwrap();
        let stale = PidFile { pid: i32::MAX as u32, listen: "127.0.0.1:9".into(), started_at: "t".into() };
        stale.write(&home.pid_path()).unwrap();
        assert!(running(&home).unwrap().is_none());
        assert!(!home.pid_path().exists());
    }
}
