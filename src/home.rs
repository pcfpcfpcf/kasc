//! The state directory (`$KASC_HOME`, default `~/.kasc`): where kascd keeps its config, modules,
//! archive, trace log, pid file and log. Everything that names a path under it lives here.

use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

pub const HOME_ENV: &str = "KASC_HOME";
const DEFAULT_HOME_DIR: &str = ".kasc";
const CONFIG_FILE: &str = "config.toml";
const MODULES_DIR: &str = "modules";
const ARCHIVE_DIR: &str = "archive";
const LIB_DIR: &str = "lib";
const TRACE_LOG: &str = "traces.jsonl";
const PID_FILE: &str = "kascd.pid";
const LOG_FILE: &str = "kascd.log";

pub const DEFAULT_LISTEN: &str = "127.0.0.1:8080";
pub const DEFAULT_CANARY_RATE: f64 = 0.02;
const DEFAULT_COMPILER_TIMEOUT_S: u64 = 180;
/// Certification defaults (docs/V2_PROPOSAL.md section 10): error <= 2%, wrong certificates <= 5%.
const DEFAULT_EPSILON: f64 = 0.02;
const DEFAULT_DELTA: f64 = 0.05;

/// Resolved state directory. Holds no open files; every accessor is a path.
#[derive(Debug, Clone)]
pub struct Home {
    root: PathBuf,
}

impl Home {
    /// `--home` if given, else `$KASC_HOME`, else `~/.kasc`.
    pub fn resolve(flag: Option<&str>) -> Result<Home, String> {
        if let Some(dir) = flag.map(str::to_string).or_else(|| std::env::var(HOME_ENV).ok().filter(|d| !d.is_empty())) {
            return Ok(Home { root: PathBuf::from(dir) });
        }
        let user_home = std::env::var("HOME").ok().filter(|h| !h.is_empty());
        let user_home = user_home.ok_or(format!("cannot find the home directory: set {HOME_ENV} or pass --home"))?;
        Ok(Home { root: Path::new(&user_home).join(DEFAULT_HOME_DIR) })
    }

    /// Creates the directory tree and a default `config.toml` when they are missing.
    pub fn init(&self) -> Result<(), String> {
        for dir in [self.root.clone(), self.modules_dir(), self.archive_dir()] {
            std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
        }
        if !self.config_path().exists() {
            Config::default().save(&self.config_path())?;
        }
        Ok(())
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn config_path(&self) -> PathBuf {
        self.root.join(CONFIG_FILE)
    }

    pub fn modules_dir(&self) -> PathBuf {
        self.root.join(MODULES_DIR)
    }

    pub fn archive_dir(&self) -> PathBuf {
        self.root.join(ARCHIVE_DIR)
    }

    pub fn lib_dir(&self) -> PathBuf {
        self.root.join(LIB_DIR)
    }

    pub fn trace_log(&self) -> PathBuf {
        self.root.join(TRACE_LOG)
    }

    pub fn pid_path(&self) -> PathBuf {
        self.root.join(PID_FILE)
    }

    pub fn log_path(&self) -> PathBuf {
        self.root.join(LOG_FILE)
    }
}

/// `config.toml`. Every field has a default, so a partial file is valid; unknown keys are an
/// error so a typo does not silently fall back to a default.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub listen: String,
    /// Empty until the first `kascd start --upstream URL`.
    pub upstream_url: String,
    /// Empty means auto-discover (see `discover::embedder_dir`).
    pub embedder_dir: String,
    pub canary_rate: f64,
    pub compile_enabled: bool,
    pub compiler: CompilerConfig,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            listen: DEFAULT_LISTEN.to_string(),
            upstream_url: String::new(),
            embedder_dir: String::new(),
            canary_rate: DEFAULT_CANARY_RATE,
            compile_enabled: true,
            compiler: CompilerConfig::default(),
        }
    }
}

/// `[compiler]`: which synthesis backend the background compiler worker asks. kascd only
/// passes this table to the worker; it has no driver for any backend itself.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CompilerConfig {
    pub backend: SynthesisBackend,
    /// Interpreter for the worker; it needs the packages in requirements.txt. Empty means
    /// auto-discover (see `discover::python`).
    pub python: String,
    pub url: String,
    pub model: String,
    pub api_key_env: String,
    pub argv: Vec<String>,
    pub timeout_s: u64,
    /// The error rate every compiled module's answers are certified below...
    pub epsilon: f64,
    /// ...with this probability of a wrong certificate (docs/V2_PROPOSAL.md section 8).
    pub delta: f64,
}

impl Default for CompilerConfig {
    fn default() -> CompilerConfig {
        CompilerConfig {
            backend: SynthesisBackend::Analytic,
            python: String::new(),
            url: String::new(),
            model: String::new(),
            api_key_env: String::new(),
            argv: Vec::new(),
            timeout_s: DEFAULT_COMPILER_TIMEOUT_S,
            epsilon: DEFAULT_EPSILON,
            delta: DEFAULT_DELTA,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SynthesisBackend {
    Analytic,
    OpenaiCompat,
    AnthropicApi,
    Command,
}

impl Config {
    /// The file's settings over the defaults; a missing file is all defaults.
    pub fn load(path: &Path) -> Result<Config, String> {
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Config::default()),
            Err(e) => return Err(format!("cannot read {}: {e}", path.display())),
        };
        let config: Config = toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        config.check().map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(config)
    }

    pub fn check(&self) -> Result<(), String> {
        if !(0.0..=1.0).contains(&self.canary_rate) {
            return Err(format!("canary_rate: expected a number from 0 to 1, got {}", self.canary_rate));
        }
        for (name, value) in [("epsilon", self.compiler.epsilon), ("delta", self.compiler.delta)] {
            if !(value > 0.0 && value < 1.0) {
                return Err(format!("[compiler] {name}: expected a number between 0 and 1, e.g. 0.02; got {value}"));
            }
        }
        if self.compiler.backend == SynthesisBackend::Command && self.compiler.argv.is_empty() {
            return Err("[compiler] backend = \"command\" needs argv, e.g. argv = [\"my-llm\", \"--json\"]".into());
        }
        Ok(())
    }

    /// Written beside the target and renamed, so a reader never sees half a file.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let text = toml::to_string(self).map_err(|e| format!("cannot encode config: {e}"))?;
        write_atomically(path, text.as_bytes())
    }
}

/// `kascd.pid`: the running daemon's process id and the address it bound.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PidFile {
    pub pid: u32,
    pub listen: String,
    pub started_at: String,
}

impl PidFile {
    /// `Ok(None)` when there is no pid file.
    pub fn read(path: &Path) -> Result<Option<PidFile>, String> {
        match std::fs::read_to_string(path) {
            Ok(text) => serde_json::from_str(&text).map(Some).map_err(|e| {
                format!("{} is not a kascd pid file ({e}); delete it if no kascd is running", path.display())
            }),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(format!("cannot read {}: {e}", path.display())),
        }
    }

    pub fn write(&self, path: &Path) -> Result<(), String> {
        let text = serde_json::to_string(self).expect("pid file is plain JSON");
        write_atomically(path, text.as_bytes())
    }
}

/// Whether a process with this id exists (`kill(pid, 0)`; EPERM still means it exists).
pub fn process_alive(pid: u32) -> bool {
    let Ok(pid) = libc::pid_t::try_from(pid) else { return false };
    // SAFETY: signal 0 performs only the existence and permission check; nothing is delivered.
    let result = unsafe { libc::kill(pid, 0) };
    result == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

pub fn write_atomically(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let partial = path.with_extension("partial");
    let written = std::fs::File::create(&partial).and_then(|mut file| {
        file.write_all(bytes)?;
        file.sync_all()
    });
    written.and_then(|()| std::fs::rename(&partial, path)).map_err(|e| format!("cannot write {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kasc::tests::scratch_dir;

    #[test]
    fn init_creates_the_layout_and_a_default_config() {
        let home = Home { root: scratch_dir("home-init").join("kasc") };
        home.init().unwrap();
        assert!(home.modules_dir().is_dir() && home.archive_dir().is_dir());
        assert_eq!(Config::load(&home.config_path()).unwrap(), Config::default());
    }

    #[test]
    fn partial_config_keeps_defaults_and_round_trips() {
        let dir = scratch_dir("home-config");
        let path = dir.join(CONFIG_FILE);
        std::fs::write(
            &path,
            "upstream_url = \"https://api.example\"\n[compiler]\nbackend = \"command\"\nargv = [\"llm\", \"-p\"]\n",
        )
        .unwrap();
        let config = Config::load(&path).unwrap();
        assert_eq!(config.upstream_url, "https://api.example");
        assert_eq!(config.listen, DEFAULT_LISTEN);
        assert_eq!(config.compiler.backend, SynthesisBackend::Command);
        assert_eq!(config.compiler.timeout_s, DEFAULT_COMPILER_TIMEOUT_S);
        config.save(&path).unwrap();
        assert_eq!(Config::load(&path).unwrap(), config);
    }

    #[test]
    fn bad_configs_say_what_would_work() {
        let dir = scratch_dir("home-bad-config");
        let path = dir.join(CONFIG_FILE);
        std::fs::write(&path, "canary_rate = 2.0\n").unwrap();
        assert!(Config::load(&path).unwrap_err().contains("expected a number from 0 to 1"));
        std::fs::write(&path, "upstream = \"x\"\n").unwrap();
        assert!(Config::load(&path).unwrap_err().contains("unknown field `upstream`"));
        std::fs::write(&path, "[compiler]\nbackend = \"command\"\n").unwrap();
        assert!(Config::load(&path).unwrap_err().contains("needs argv"));
    }

    #[test]
    fn pid_files_round_trip_and_liveness_is_checked() {
        let dir = scratch_dir("home-pid");
        let path = dir.join(PID_FILE);
        assert_eq!(PidFile::read(&path).unwrap(), None);
        let pid = PidFile { pid: std::process::id(), listen: DEFAULT_LISTEN.into(), started_at: "t".into() };
        pid.write(&path).unwrap();
        assert_eq!(PidFile::read(&path).unwrap(), Some(pid));
        assert!(process_alive(std::process::id()));
        assert!(!process_alive(i32::MAX as u32), "no process has the largest pid");
    }
}
