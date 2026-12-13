//! kascd: serves verified `.kasc` reflexes locally and passes everything else upstream.

mod backend;
mod bench;
mod compiler;
mod daemon;
mod discover;
mod embed;
mod features;
mod home;
mod inspect;
mod kasc;
mod lifecycle;
mod outcome;
mod protocol;
mod proxy;
mod reply;
mod router;
mod template;
mod trace;

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use home::{Config, Home};

const USAGE: &str = "usage:
  kascd start   [--upstream URL] [--listen ADDR] [--no-compile]   start the background daemon
  kascd stop                                                     stop it and flush traces
  kascd status                                                   pid, uptime, modules, hit rate
  kascd logs    [-f] [-n LINES]                                  show or follow kascd.log
  kascd reload                                                   re-read the modules directory
  kascd modules                                                  table of mounted modules
  kascd serve   [--upstream URL] [--listen ADDR] [--embedder-dir DIR] [--embedder-sessions N]
                [--canary-rate R] [--no-compile] [--compile-interval-ms MS]
                [--daemonized]                                   run in the foreground
  kascd inspect FILE.kasc
  kascd bench   FILE.kasc EVAL_INPUTS.bin

Every command but inspect and bench takes [--home DIR]; the default is $KASC_HOME, else ~/.kasc.
Settings come from flags, then DIR/config.toml, then built-in defaults; `start --upstream` saves
the upstream into config.toml.";
const DEFAULT_EMBEDDER_SESSIONS: usize = 2;
/// Exit code for bad usage or unreadable input, distinct from a failed parity check (1).
const EXIT_USAGE: u8 = 2;
const PARITY_FAILED: &str = "parity below 100%";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let rest = args.get(1..).unwrap_or_default();
    let result = match args.first().map(String::as_str) {
        Some("start") => start(rest),
        Some("stop") => with_home(rest, daemon::stop),
        Some("status") => with_home(rest, daemon::status),
        Some("reload") => with_home(rest, daemon::reload),
        Some("modules") => with_home(rest, daemon::modules),
        Some("logs") => logs(rest),
        Some("serve") => serve(rest),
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

/// Command-line flags: `valued` flags take the next argument, `switches` stand alone.
struct Flags<'a> {
    values: HashMap<&'static str, &'a str>,
    switches: HashSet<&'static str>,
}

impl<'a> Flags<'a> {
    fn parse(args: &'a [String], valued: &[&'static str], switches: &[&'static str]) -> Result<Flags<'a>, String> {
        let mut flags = Flags { values: HashMap::new(), switches: HashSet::new() };
        let mut rest = args.iter();
        while let Some(flag) = rest.next() {
            if let Some(name) = switches.iter().find(|known| **known == flag) {
                flags.switches.insert(name);
            } else if let Some(name) = valued.iter().find(|known| **known == flag) {
                let value = rest.next().ok_or_else(|| format!("{flag} needs a value\n{USAGE}"))?;
                flags.values.insert(name, value.as_str());
            } else {
                return Err(format!("unknown argument {flag}\n{USAGE}"));
            }
        }
        Ok(flags)
    }

    fn value(&self, name: &str) -> Option<&'a str> {
        self.values.get(name).copied()
    }

    fn switch(&self, name: &str) -> bool {
        self.switches.contains(name)
    }

    fn home(&self) -> Result<Home, String> {
        Home::resolve(self.value("--home"))
    }
}

fn with_home(args: &[String], command: fn(&Home) -> Result<(), String>) -> Result<(), String> {
    command(&Flags::parse(args, &["--home"], &[])?.home()?)
}

fn start(args: &[String]) -> Result<(), String> {
    let flags = Flags::parse(args, &["--home", "--upstream", "--listen"], &["--no-compile"])?;
    let request = daemon::StartRequest {
        upstream: flags.value("--upstream").map(str::to_string),
        listen: flags.value("--listen").map(str::to_string),
        no_compile: flags.switch("--no-compile"),
    };
    daemon::start(&flags.home()?, request)
}

fn logs(args: &[String]) -> Result<(), String> {
    let flags = Flags::parse(args, &["--home", "-n"], &["-f"])?;
    let lines = match flags.value("-n") {
        Some(n) => n.parse().map_err(|_| format!("-n: expected a whole number of lines, got {n}"))?,
        None => daemon::DEFAULT_LOG_LINES,
    };
    daemon::logs(&flags.home()?, lines, flags.switch("-f"))
}

fn serve(args: &[String]) -> Result<(), String> {
    let valued = [
        "--home",
        "--upstream",
        "--listen",
        "--embedder-dir",
        "--embedder-sessions",
        "--canary-rate",
        "--compile-interval-ms",
    ];
    let flags = Flags::parse(args, &valued, &["--no-compile", "--daemonized"])?;
    let home = flags.home()?;
    home.init()?;
    let config = with_overrides(Config::load(&home.config_path())?, &flags)?;
    if config.upstream_url.is_empty() {
        return Err(format!(
            "no upstream: pass --upstream URL or set upstream_url in {}",
            home.config_path().display()
        ));
    }
    let listen = config
        .listen
        .parse()
        .map_err(|e| format!("listen: expected HOST:PORT such as {}: {e}", home::DEFAULT_LISTEN))?;
    let sessions = match flags.value("--embedder-sessions") {
        Some(n) => {
            n.parse().ok().filter(|&n| n >= 1).ok_or("--embedder-sessions: expected a whole number of at least 1")?
        }
        None => DEFAULT_EMBEDDER_SESSIONS,
    };
    let runtime_lib = discover::onnxruntime(&home)?;
    let embedder_dir = discover::embedder_dir(&config.embedder_dir)?;
    eprintln!("kascd: ONNX Runtime {}; embedder {}", runtime_lib.display(), embedder_dir.display());

    // The embedder (and ONNX Runtime with it) loads before the async runtime exists, and the
    // listener binds only after both: the first answer from /health means ready.
    let embedder = Arc::new(embed::Embedder::load(&runtime_lib, &embedder_dir, sessions).map_err(|e| e.to_string())?);
    let (modules, failures) = router::load_dir(&home.modules_dir(), embedder.dim())
        .map_err(|e| format!("cannot read {}: {e}", home.modules_dir().display()))?;
    for failure in &failures {
        eprintln!("kascd: not mounted {}: {}", failure.path.display(), failure.error);
    }
    let interval = match flags.value("--compile-interval-ms") {
        Some(ms) => Duration::from_millis(
            ms.parse().ok().filter(|&ms| ms >= 10).ok_or("--compile-interval-ms: expected a whole number >= 10")?,
        ),
        None => compiler::DEFAULT_INTERVAL,
    };
    let compiler = match (config.compile_enabled, discover::compile_worker()) {
        (false, _) => None,
        (true, Ok(worker)) => Some(compiler::Settings {
            python: discover::python(&config.compiler.python),
            worker,
            home: home.clone(),
            embedder_dir: embedder_dir.clone(),
            config: config.compiler.clone(),
            listen: config.listen.clone(),
            interval,
            min_samples: compiler::min_samples(config.compiler.epsilon, config.compiler.delta)?,
        }),
        (true, Err(error)) => {
            eprintln!("kascd: background compiler off: {error}");
            None
        }
    };
    let serve_config = proxy::ServeConfig {
        listen,
        home,
        upstream_url: config.upstream_url,
        canary_rate: config.canary_rate,
        compiler,
        daemonized: flags.switch("--daemonized"),
    };
    let runtime = tokio::runtime::Runtime::new().map_err(|e| format!("cannot start the async runtime: {e}"))?;
    runtime.block_on(proxy::serve(serve_config, embedder, modules))
}

/// Flags over the saved config, for this run only.
fn with_overrides(mut config: Config, flags: &Flags) -> Result<Config, String> {
    if let Some(upstream) = flags.value("--upstream") {
        config.upstream_url = upstream.to_string();
    }
    if let Some(listen) = flags.value("--listen") {
        config.listen = listen.to_string();
    }
    if let Some(dir) = flags.value("--embedder-dir") {
        config.embedder_dir = dir.to_string();
    }
    if let Some(rate) = flags.value("--canary-rate") {
        config.canary_rate =
            rate.parse().map_err(|_| format!("--canary-rate: expected a number from 0 to 1, got {rate}"))?;
    }
    if flags.switch("--no-compile") {
        config.compile_enabled = false;
    }
    config.check()?;
    Ok(config)
}
