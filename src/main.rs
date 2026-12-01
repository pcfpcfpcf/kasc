//! kascd: serves verified `.kasc` reflexes locally and passes everything else upstream.

mod backend;
mod bench;
mod embed;
mod features;
mod inspect;
mod kasc;
mod protocol;
mod proxy;
mod router;
mod trace;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

const USAGE: &str = "usage:
  kascd serve --modules-dir DIR --upstream-url URL --embedder-dir DIR
              [--listen 127.0.0.1:8080] [--trace-log ./traces.jsonl] [--embedder-sessions 2]
  kascd inspect FILE.kasc
  kascd bench FILE.kasc EVAL_INPUTS.bin";
const DEFAULT_LISTEN: &str = "127.0.0.1:8080";
const DEFAULT_TRACE_LOG: &str = "./traces.jsonl";
const DEFAULT_EMBEDDER_SESSIONS: &str = "2";
const SERVE_FLAGS: [&str; 6] =
    ["--listen", "--modules-dir", "--upstream-url", "--embedder-dir", "--trace-log", "--embedder-sessions"];
/// Exit code for bad usage or unreadable input, distinct from a failed parity check (1).
const EXIT_USAGE: u8 = 2;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("serve") => serve(&args[1..]),
        Some("inspect") if args.len() == 2 => inspect::run(Path::new(&args[1])).map_err(|e| e.to_string()),
        Some("bench") if args.len() == 3 => bench_command(Path::new(&args[1]), Path::new(&args[2])),
        _ => Err(USAGE.to_string()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) if message == PARITY_FAILED => ExitCode::from(1),
        Err(message) => {
            eprintln!("kascd: {message}");
            ExitCode::from(EXIT_USAGE)
        }
    }
}

const PARITY_FAILED: &str = "parity below 100%";

fn bench_command(artifact: &Path, eval: &Path) -> Result<(), String> {
    match bench::run(artifact, eval).map_err(|e| e.to_string())? {
        true => {
            println!("bench: PASS (100% decision parity)");
            Ok(())
        }
        false => {
            println!("bench: FAIL ({PARITY_FAILED})");
            Err(PARITY_FAILED.to_string())
        }
    }
}

fn parse_flags(args: &[String]) -> Result<HashMap<&str, &str>, String> {
    let mut flags = HashMap::new();
    let mut rest = args.iter();
    while let Some(flag) = rest.next() {
        let name =
            SERVE_FLAGS.iter().find(|known| **known == flag).ok_or_else(|| format!("unknown flag {flag}\n{USAGE}"))?;
        let value = rest.next().ok_or_else(|| format!("{flag} needs a value\n{USAGE}"))?;
        flags.insert(*name, value.as_str());
    }
    Ok(flags)
}

fn serve(args: &[String]) -> Result<(), String> {
    let flags = parse_flags(args)?;
    let required = |name: &str| flags.get(name).copied().ok_or_else(|| format!("serve needs {name}\n{USAGE}"));
    let optional = |name: &str, default: &'static str| flags.get(name).copied().unwrap_or(default);
    let listen = optional("--listen", DEFAULT_LISTEN)
        .parse()
        .map_err(|e| format!("--listen: expected HOST:PORT such as {DEFAULT_LISTEN}: {e}"))?;
    let sessions: usize = optional("--embedder-sessions", DEFAULT_EMBEDDER_SESSIONS)
        .parse()
        .ok()
        .filter(|&n| n >= 1)
        .ok_or("--embedder-sessions: expected a whole number of at least 1")?;
    let config = proxy::ServeConfig {
        listen,
        modules_dir: PathBuf::from(required("--modules-dir")?),
        upstream_url: required("--upstream-url")?.to_string(),
        trace_log: PathBuf::from(optional("--trace-log", DEFAULT_TRACE_LOG)),
    };

    let embedder =
        Arc::new(embed::Embedder::load(Path::new(required("--embedder-dir")?), sessions).map_err(|e| e.to_string())?);
    let (registry, failures) = router::Registry::load_dir(&config.modules_dir, embedder.dim())
        .map_err(|e| format!("cannot read --modules-dir {}: {e}", config.modules_dir.display()))?;
    for failure in &failures {
        eprintln!("kascd: not mounted {}: {}", failure.path.display(), failure.error);
    }
    let runtime = tokio::runtime::Runtime::new().map_err(|e| format!("cannot start the async runtime: {e}"))?;
    runtime.block_on(proxy::serve(config, embedder, registry))
}
