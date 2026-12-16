//! Module lifecycle: a module is born `shadow` (or `active`, for a hand-copied V0 file), earns
//! promotion beside the upstream, and is archived when the evidence turns against it.
//!
//! Evidence lives here, keyed by module name and outside the registry, so `/v1/reload` swaps
//! the registry without losing it. Each module's evidence is mirrored to
//! `modules/<name>.state.json` (written whole and renamed into place), which overrides the
//! artifact's `abi.mode`, so a restart resumes where the last run stopped. A sidecar recorded
//! for other bytes (`artifact_sha256`) belongs to an older build and is discarded.
//!
//! Decisions are pure functions of a tally, below; the proxy carries them out.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::sync::mpsc;

use crate::home::write_atomically;
use crate::kasc::{Kasc, Mode};
use crate::reply::Reading;
use crate::trace::now_rfc3339;

/// Shadow: promote after this many observations...
pub const PROMOTE_MIN_OBSERVATIONS: u64 = 25;
/// ...if at least this share agreed with the upstream and none was a critical error.
pub const PROMOTE_MIN_AGREEMENT: f64 = 0.99;
/// Shadow: archive after this many observations if agreement is below `SHADOW_ARCHIVE_BELOW`.
pub const SHADOW_ARCHIVE_MIN_OBSERVATIONS: u64 = 15;
pub const SHADOW_ARCHIVE_BELOW: f64 = 0.95;
/// Active: canary results kept per module (the newest).
pub const CANARY_WINDOW: usize = 100;
/// Active: archive once the window holds this many canaries with agreement below `CANARY_ARCHIVE_BELOW`.
pub const CANARY_MIN_OBSERVATIONS: usize = 20;
pub const CANARY_ARCHIVE_BELOW: f64 = 0.97;
/// Active: archive when one input fingerprint is reported failed this many times.
pub const FAILS_TO_ARCHIVE: u32 = 2;
/// Fingerprints with failure reports kept per module (the newest).
pub const FINGERPRINTS_KEPT: usize = 256;
/// How often changed tallies are written to their sidecars; mode changes are written at once.
pub const PERSIST_INTERVAL: Duration = Duration::from_secs(1);
/// Decisions waiting for the proxy; one is enough per module, so a full queue loses nothing
/// that the next observation will not raise again.
const ACTION_QUEUE: usize = 1024;
const SIDECAR_SUFFIX: &str = ".state.json";

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ShadowTally {
    pub n: u64,
    pub agree: u64,
    pub critical: u64,
}

impl ShadowTally {
    pub fn agreement(&self) -> Option<f64> {
        (self.n > 0).then(|| self.agree as f64 / self.n as f64)
    }
}

/// The newest `CANARY_WINDOW` canary results, `true` = agreed.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CanaryWindow {
    pub recent: VecDeque<bool>,
}

impl CanaryWindow {
    pub fn push(&mut self, agreed: bool) {
        if self.recent.len() == CANARY_WINDOW {
            self.recent.pop_front();
        }
        self.recent.push_back(agreed);
    }

    pub fn agreement(&self) -> Option<f64> {
        let n = self.recent.len();
        (n > 0).then(|| self.recent.iter().filter(|&&agreed| agreed).count() as f64 / n as f64)
    }
}

/// `X-Kasc-Outcome` reports on this module's answers.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Outcomes {
    pub pass: u64,
    pub fail: u64,
    /// (input fingerprint, failures), oldest first, at most `FINGERPRINTS_KEPT`.
    pub fails_by_fingerprint: VecDeque<(String, u32)>,
}

impl Outcomes {
    /// Counts a failure on `fingerprint` and returns how many it now has.
    fn fail(&mut self, fingerprint: &str) -> u32 {
        self.fail += 1;
        if let Some(entry) = self.fails_by_fingerprint.iter_mut().find(|(f, _)| f == fingerprint) {
            entry.1 += 1;
            return entry.1;
        }
        if self.fails_by_fingerprint.len() == FINGERPRINTS_KEPT {
            self.fails_by_fingerprint.pop_front();
        }
        self.fails_by_fingerprint.push_back((fingerprint.to_string(), 1));
        1
    }
}

/// Everything kascd knows about one mounted module; the body of `<name>.state.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModuleState {
    pub mode: Mode,
    pub since: String,
    pub reason: String,
    pub artifact_sha256: String,
    #[serde(default)]
    pub hits: u64,
    #[serde(default)]
    pub abstains: u64,
    #[serde(default)]
    pub shadow: ShadowTally,
    #[serde(default)]
    pub canary: CanaryWindow,
    #[serde(default)]
    pub outcomes: Outcomes,
    /// From the artifact's ABI; not part of the sidecar.
    #[serde(skip)]
    pub critical_outputs: Vec<String>,
    /// How upstream replies are compared with this module's answers; from the ABI too.
    #[serde(skip)]
    pub reading: Reading,
}

impl ModuleState {
    fn fresh(module: &Kasc) -> ModuleState {
        ModuleState {
            mode: module.abi.mode,
            since: now_rfc3339(),
            reason: format!("mounted in its born mode ({})", mode_name(module.abi.mode)),
            artifact_sha256: module.sha256.clone(),
            hits: 0,
            abstains: 0,
            shadow: ShadowTally::default(),
            canary: CanaryWindow::default(),
            outcomes: Outcomes::default(),
            critical_outputs: module.abi.critical_outputs.clone(),
            reading: Reading::of(&module.abi),
        }
    }
}

pub fn mode_name(mode: Mode) -> &'static str {
    match mode {
        Mode::Active => "active",
        Mode::Shadow => "shadow",
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Decision {
    Keep,
    Promote(String),
    Archive(String),
}

pub fn decide_shadow(tally: &ShadowTally) -> Decision {
    let agreement = tally.agreement().unwrap_or(0.0);
    if tally.n >= PROMOTE_MIN_OBSERVATIONS && agreement >= PROMOTE_MIN_AGREEMENT && tally.critical == 0 {
        return Decision::Promote(format!("promoted: {}/{} shadow agreement", tally.agree, tally.n));
    }
    if tally.n >= SHADOW_ARCHIVE_MIN_OBSERVATIONS && agreement < SHADOW_ARCHIVE_BELOW {
        return Decision::Archive(format!(
            "shadow agreement {}/{} ({:.1}%) below {:.0}%",
            tally.agree,
            tally.n,
            agreement * 100.0,
            SHADOW_ARCHIVE_BELOW * 100.0
        ));
    }
    Decision::Keep
}

pub fn decide_canary(window: &CanaryWindow) -> Decision {
    let n = window.recent.len();
    let agreement = window.agreement().unwrap_or(1.0);
    if n >= CANARY_MIN_OBSERVATIONS && agreement < CANARY_ARCHIVE_BELOW {
        let agreed = window.recent.iter().filter(|&&a| a).count();
        return Decision::Archive(format!(
            "canary agreement {agreed}/{n} ({:.1}%) below {:.0}%",
            agreement * 100.0,
            CANARY_ARCHIVE_BELOW * 100.0
        ));
    }
    Decision::Keep
}

pub fn decide_fails(fails_on_one_fingerprint: u32) -> Decision {
    if fails_on_one_fingerprint >= FAILS_TO_ARCHIVE {
        return Decision::Archive(format!(
            "X-Kasc-Outcome: {fails_on_one_fingerprint} failures reported for the same input"
        ));
    }
    Decision::Keep
}

/// A decision for the proxy to carry out on a named module.
pub type Action = (String, Decision);

struct Inner {
    states: HashMap<String, ModuleState>,
    /// Names whose state changed since the last flush.
    dirty: HashSet<String>,
}

pub struct Lifecycle {
    modules_dir: PathBuf,
    archive_dir: PathBuf,
    inner: Mutex<Inner>,
    /// Held while sidecars are written or removed, so a flush cannot resurrect an archived one.
    io: Mutex<()>,
    actions: mpsc::Sender<Action>,
}

impl Lifecycle {
    pub fn new(modules_dir: &Path, archive_dir: &Path) -> (Lifecycle, mpsc::Receiver<Action>) {
        let (actions, receiver) = mpsc::channel(ACTION_QUEUE);
        let lifecycle = Lifecycle {
            modules_dir: modules_dir.to_path_buf(),
            archive_dir: archive_dir.to_path_buf(),
            inner: Mutex::new(Inner { states: HashMap::new(), dirty: HashSet::new() }),
            io: Mutex::new(()),
            actions,
        };
        (lifecycle, receiver)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn sidecar_path(&self, name: &str) -> PathBuf {
        self.modules_dir.join(format!("{name}{SIDECAR_SUFFIX}"))
    }

    /// Brings the store in line with the modules now on disk and returns each one's mode.
    /// Modules already known with the same bytes keep their evidence untouched; others resume
    /// from their sidecar if it matches their bytes, or start fresh in their born mode. Names
    /// no longer mounted leave RAM, and sidecars whose `.kasc` is gone are deleted.
    pub fn mount<'a>(&self, modules: impl IntoIterator<Item = &'a Kasc>) -> HashMap<String, Mode> {
        let _io = self.io.lock().unwrap_or_else(|p| p.into_inner());
        let mut inner = self.lock();
        let mut kept = HashMap::new();
        for module in modules {
            let known = inner.states.remove(&module.name).filter(|s| s.artifact_sha256 == module.sha256);
            let state = match known {
                Some(state) => state,
                None => {
                    let state = self.read_sidecar(module).unwrap_or_else(|| ModuleState::fresh(module));
                    inner.dirty.insert(module.name.clone());
                    state
                }
            };
            kept.insert(
                module.name.clone(),
                ModuleState {
                    critical_outputs: module.abi.critical_outputs.clone(),
                    reading: Reading::of(&module.abi),
                    ..state
                },
            );
        }
        inner.states = kept;
        let Inner { states, dirty } = &mut *inner;
        dirty.retain(|name| states.contains_key(name));
        self.remove_orphan_sidecars();
        inner.states.iter().map(|(name, state)| (name.clone(), state.mode)).collect()
    }

    fn read_sidecar(&self, module: &Kasc) -> Option<ModuleState> {
        let path = self.sidecar_path(&module.name);
        let text = std::fs::read_to_string(&path).ok()?;
        match serde_json::from_str::<ModuleState>(&text) {
            Ok(state) if state.artifact_sha256 == module.sha256 => Some(state),
            Ok(_) => {
                eprintln!("kascd: {} records another build of {}; starting fresh", path.display(), module.name);
                None
            }
            Err(error) => {
                eprintln!("kascd: unreadable {} ({error}); starting fresh", path.display());
                None
            }
        }
    }

    fn remove_orphan_sidecars(&self) {
        let Ok(entries) = std::fs::read_dir(&self.modules_dir) else { return };
        for path in entries.filter_map(|e| e.ok().map(|e| e.path())) {
            let Some(name) = path.file_name().and_then(|n| n.to_str()).and_then(|n| n.strip_suffix(SIDECAR_SUFFIX))
            else {
                continue;
            };
            if !self.modules_dir.join(format!("{name}.kasc")).exists() {
                let _ = std::fs::remove_file(&path);
            }
        }
    }

    pub fn modes(&self) -> HashMap<String, Mode> {
        self.lock().states.iter().map(|(name, state)| (name.clone(), state.mode)).collect()
    }

    pub fn state(&self, name: &str) -> Option<ModuleState> {
        self.lock().states.get(name).cloned()
    }

    /// Counts an active module's HIT or ABSTAIN.
    pub fn count(&self, name: &str, hit: bool) {
        self.update(name, |state| {
            match hit {
                true => state.hits += 1,
                false => state.abstains += 1,
            }
            Decision::Keep
        });
    }

    /// A shadow module answered `answer` where the upstream replied `reply`.
    pub fn observe_shadow(&self, name: &str, answer: &str, reply: &str) {
        self.update(name, |state| {
            if state.mode != Mode::Shadow {
                return Decision::Keep;
            }
            state.shadow.n += 1;
            if state.reading.agrees(answer, reply) {
                state.shadow.agree += 1;
            } else if state.critical_outputs.iter().any(|critical| state.reading.agrees(critical, reply)) {
                state.shadow.critical += 1;
            }
            decide_shadow(&state.shadow)
        });
    }

    /// The upstream replied `reply` to a replayed HIT the module answered `answer`; returns
    /// whether they agree under the module's reading (false for a module no longer mounted).
    pub fn observe_canary(&self, name: &str, answer: &str, reply: &str) -> bool {
        let mut agreed = false;
        self.update(name, |state| {
            agreed = state.reading.agrees(answer, reply);
            if state.mode != Mode::Active {
                return Decision::Keep;
            }
            state.canary.push(agreed);
            decide_canary(&state.canary)
        });
        agreed
    }

    /// A client reported the outcome of one of this module's answers.
    pub fn observe_outcome(&self, name: &str, fingerprint: &str, passed: bool) {
        self.update(name, |state| match passed {
            true => {
                state.outcomes.pass += 1;
                Decision::Keep
            }
            false => decide_fails(state.outcomes.fail(fingerprint)),
        });
    }

    fn update(&self, name: &str, change: impl FnOnce(&mut ModuleState) -> Decision) {
        let decision = {
            let mut inner = self.lock();
            let Some(state) = inner.states.get_mut(name) else { return };
            let decision = change(state);
            inner.dirty.insert(name.to_string());
            decision
        };
        if decision != Decision::Keep && self.actions.try_send((name.to_string(), decision)).is_err() {
            eprintln!("kascd: lifecycle queue full; {name} will be decided on its next observation");
        }
    }

    /// Shadow -> active, written to the sidecar before returning. `false` if `name` is not a
    /// mounted shadow module (already promoted or archived).
    pub fn promote(&self, name: &str, reason: &str) -> bool {
        {
            let mut inner = self.lock();
            let Some(state) = inner.states.get_mut(name).filter(|s| s.mode == Mode::Shadow) else { return false };
            state.mode = Mode::Active;
            state.since = now_rfc3339();
            state.reason = reason.to_string();
        }
        self.flush_one(name);
        true
    }

    /// Unmounts `name`: moves its `.kasc` to `archive/<name>.<utc>.kasc`, writes the evidence
    /// beside it as `.receipt.json` and removes the sidecar. `Ok(None)` if it was not mounted.
    pub fn archive(&self, name: &str, reason: &str) -> Result<Option<PathBuf>, String> {
        let _io = self.io.lock().unwrap_or_else(|p| p.into_inner());
        let Some(state) = ({
            let mut inner = self.lock();
            inner.dirty.remove(name);
            inner.states.remove(name)
        }) else {
            return Ok(None);
        };
        let _ = std::fs::remove_file(self.sidecar_path(name));
        let stamp = compact_utc();
        let target = self.archive_dir.join(format!("{name}.{stamp}.kasc"));
        let source = self.modules_dir.join(format!("{name}.kasc"));
        std::fs::create_dir_all(&self.archive_dir)
            .and_then(|()| std::fs::rename(&source, &target))
            .map_err(|e| format!("cannot move {} to {}: {e}", source.display(), target.display()))?;
        let receipt = json!({
            "name": name,
            "archived_at": now_rfc3339(),
            "reason": reason,
            "artifact": target.file_name().and_then(|n| n.to_str()),
            "evidence": state,
        });
        let receipt_path = self.archive_dir.join(format!("{name}.{stamp}.receipt.json"));
        write_atomically(&receipt_path, format!("{receipt:#}\n").as_bytes())?;
        Ok(Some(target))
    }

    /// Writes every sidecar whose state changed since the last flush.
    pub fn flush(&self) {
        let _io = self.io.lock().unwrap_or_else(|p| p.into_inner());
        let changed: Vec<(String, ModuleState)> = {
            let mut inner = self.lock();
            let names: Vec<String> = inner.dirty.drain().collect();
            names.into_iter().filter_map(|name| inner.states.get(&name).cloned().map(|s| (name, s))).collect()
        };
        for (name, state) in changed {
            self.write_sidecar(&name, &state);
        }
    }

    fn flush_one(&self, name: &str) {
        let _io = self.io.lock().unwrap_or_else(|p| p.into_inner());
        let state = {
            let mut inner = self.lock();
            inner.dirty.remove(name);
            inner.states.get(name).cloned()
        };
        if let Some(state) = state {
            self.write_sidecar(name, &state);
        }
    }

    fn write_sidecar(&self, name: &str, state: &ModuleState) {
        let text = serde_json::to_string_pretty(state).expect("module state is plain JSON") + "\n";
        if let Err(error) = write_atomically(&self.sidecar_path(name), text.as_bytes()) {
            eprintln!("kascd: cannot write the sidecar of {name}: {error}");
        }
    }
}

/// `YYYYMMDDTHHMMSS.mmmZ`, for file names.
/// `now_rfc3339` without separators, for file names.
pub fn compact_utc() -> String {
    now_rfc3339().replace(['-', ':'], "")
}

/// Decides which HITs get a canary: splitmix64 over an atomic counter, so sampling is
/// lock-free and a test can fix the seed.
pub struct Sampler {
    state: AtomicU64,
    rate: f64,
}

impl Sampler {
    pub fn new(rate: f64, seed: u64) -> Sampler {
        Sampler { state: AtomicU64::new(seed), rate }
    }

    pub fn seeded_from_clock(rate: f64) -> Sampler {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or_default();
        Sampler::new(rate, nanos ^ u64::from(std::process::id()).rotate_left(32))
    }

    pub fn rate(&self) -> f64 {
        self.rate
    }

    pub fn sample(&self) -> bool {
        if self.rate <= 0.0 {
            return false;
        }
        let mut z = self.state.fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed).wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64 / (1u64 << 53) as f64) < self.rate
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kasc::load_kasc;
    use crate::kasc::tests::{scratch_dir, write_tiny_kasc_with};
    use serde_json::json;

    fn tally(n: u64, agree: u64, critical: u64) -> ShadowTally {
        ShadowTally { n, agree, critical }
    }

    fn window(n: usize, agreed: usize) -> CanaryWindow {
        let mut window = CanaryWindow::default();
        for i in 0..n {
            window.push(i < agreed);
        }
        window
    }

    #[test]
    fn shadow_decisions_at_their_boundaries() {
        assert!(
            matches!(decide_shadow(&tally(25, 25, 0)), Decision::Promote(r) if r == "promoted: 25/25 shadow agreement")
        );
        assert_eq!(decide_shadow(&tally(24, 24, 0)), Decision::Keep, "one observation short");
        assert_eq!(decide_shadow(&tally(25, 24, 0)), Decision::Keep, "96% is not 99%");
        assert!(matches!(decide_shadow(&tally(100, 99, 0)), Decision::Promote(_)), "exactly 99%");
        assert_eq!(decide_shadow(&tally(100, 99, 1)), Decision::Keep, "a critical error blocks promotion");
        assert_eq!(decide_shadow(&tally(14, 0, 0)), Decision::Keep, "archive needs 15 observations");
        assert!(matches!(decide_shadow(&tally(15, 14, 0)), Decision::Archive(_)), "93.3% < 95%");
        assert_eq!(decide_shadow(&tally(20, 19, 0)), Decision::Keep, "exactly 95% stays");
    }

    #[test]
    fn canary_decisions_at_their_boundaries() {
        assert_eq!(decide_canary(&window(19, 0)), Decision::Keep, "needs 20 canaries");
        assert!(
            matches!(decide_canary(&window(20, 19)), Decision::Archive(r) if r.starts_with("canary agreement 19/20"))
        );
        assert_eq!(decide_canary(&window(100, 97)), Decision::Keep, "exactly 97% stays");
        assert!(matches!(decide_canary(&window(100, 96)), Decision::Archive(_)));
        let mut sliding = window(100, 90);
        for _ in 0..CANARY_WINDOW {
            sliding.push(true);
        }
        assert_eq!(sliding.recent.len(), CANARY_WINDOW);
        assert_eq!(decide_canary(&sliding), Decision::Keep, "old disagreements leave the window");
    }

    #[test]
    fn two_failures_on_one_input_archive() {
        let mut outcomes = Outcomes::default();
        assert_eq!(decide_fails(outcomes.fail("a")), Decision::Keep);
        assert_eq!(decide_fails(outcomes.fail("b")), Decision::Keep, "different inputs do not add up");
        assert!(matches!(decide_fails(outcomes.fail("a")), Decision::Archive(_)));
        for i in 0..FINGERPRINTS_KEPT + 10 {
            outcomes.fail(&i.to_string());
        }
        assert_eq!(outcomes.fails_by_fingerprint.len(), FINGERPRINTS_KEPT);
        assert_eq!(outcomes.fail, 3 + FINGERPRINTS_KEPT as u64 + 10);
    }

    #[test]
    fn sampling_follows_the_rate() {
        assert!((0..1000).all(|_| Sampler::new(1.0, 7).sample()));
        assert!((0..1000).all(|_| !Sampler::new(0.0, 7).sample()));
        let sampler = Sampler::new(0.02, 42);
        let drawn = (0..100_000).filter(|_| sampler.sample()).count();
        assert!((1_800..2_200).contains(&drawn), "{drawn} of 100000 at 2%");
    }

    struct Fixture {
        modules: PathBuf,
        archive: PathBuf,
    }

    fn fixture(tag: &str) -> Fixture {
        let root = scratch_dir(&format!("lifecycle-{tag}"));
        let fixture = Fixture { modules: root.join("modules"), archive: root.join("archive") };
        std::fs::create_dir_all(&fixture.modules).unwrap();
        fixture
    }

    fn shadow_module(dir: &Path, name: &str) -> Kasc {
        let abi = json!({"route_key": "sha256:x", "mode": "shadow", "critical_outputs": ["A"]});
        load_kasc(&write_tiny_kasc_with(dir, name, abi)).unwrap()
    }

    #[test]
    fn evidence_survives_reload_and_restart_and_a_promotion_sticks() {
        let f = fixture("persist");
        let module = shadow_module(&f.modules, "m");
        let (lifecycle, mut actions) = Lifecycle::new(&f.modules, &f.archive);
        assert_eq!(lifecycle.mount([&module]), HashMap::from([("m".to_string(), Mode::Shadow)]));
        for _ in 0..PROMOTE_MIN_OBSERVATIONS {
            lifecycle.observe_shadow("m", "B", " B\n");
        }
        let (name, decision) = actions.try_recv().expect("25/25 asks for promotion");
        assert_eq!((name.as_str(), &decision), ("m", &Decision::Promote("promoted: 25/25 shadow agreement".into())));
        assert!(lifecycle.promote("m", "promoted: 25/25 shadow agreement"));
        assert!(!lifecycle.promote("m", "again"), "only a shadow module is promoted");
        lifecycle.count("m", true);

        // Reload: the same bytes keep the in-RAM evidence, including the unflushed hit.
        let reloaded = load_kasc(&f.modules.join("m.kasc")).unwrap();
        assert_eq!(lifecycle.mount([&reloaded])["m"], Mode::Active);
        assert_eq!(lifecycle.state("m").unwrap().hits, 1);
        lifecycle.flush();

        // Restart: a new store reads the sidecar, which overrides the born mode `shadow`.
        let (restarted, _) = Lifecycle::new(&f.modules, &f.archive);
        assert_eq!(restarted.mount([&reloaded])["m"], Mode::Active);
        let state = restarted.state("m").unwrap();
        assert_eq!((state.shadow.n, state.shadow.agree, state.hits), (25, 25, 1));
        assert_eq!(state.reason, "promoted: 25/25 shadow agreement");
        assert_eq!(state.critical_outputs, ["A"], "read from the ABI, not the sidecar");
    }

    #[test]
    fn a_sidecar_for_other_bytes_is_discarded_and_orphans_are_removed() {
        let f = fixture("stale");
        let module = shadow_module(&f.modules, "m");
        let (lifecycle, _actions) = Lifecycle::new(&f.modules, &f.archive);
        lifecycle.mount([&module]);
        lifecycle.promote("m", "promoted");
        // A rebuilt artifact under the same name: different bytes, so it starts in its born mode.
        let rebuilt = load_kasc(&write_tiny_kasc_with(
            &f.modules,
            "m",
            json!({"route_key": "sha256:x", "mode": "shadow", "decide_min": 0.6}),
        ))
        .unwrap();
        let (restarted, _) = Lifecycle::new(&f.modules, &f.archive);
        assert_eq!(restarted.mount([&rebuilt])["m"], Mode::Shadow);
        assert_eq!(restarted.mount([&rebuilt])["m"], Mode::Shadow);

        std::fs::write(f.modules.join("gone.state.json"), "{}").unwrap();
        restarted.mount([&rebuilt]);
        assert!(!f.modules.join("gone.state.json").exists(), "its .kasc is gone");
        restarted.flush();
        let sidecar: ModuleState =
            serde_json::from_str(&std::fs::read_to_string(f.modules.join("m.state.json")).unwrap()).unwrap();
        assert_eq!((sidecar.mode, sidecar.artifact_sha256), (Mode::Shadow, rebuilt.sha256));
    }

    #[test]
    fn a_critical_miss_is_counted_and_never_promoted() {
        let f = fixture("critical");
        let module = shadow_module(&f.modules, "m");
        let (lifecycle, mut actions) = Lifecycle::new(&f.modules, &f.archive);
        lifecycle.mount([&module]);
        lifecycle.observe_shadow("m", "B", "A");
        lifecycle.observe_shadow("m", "B", "C");
        for _ in 0..PROMOTE_MIN_OBSERVATIONS * 4 {
            lifecycle.observe_shadow("m", "B", "B");
        }
        assert_eq!(lifecycle.state("m").unwrap().shadow, tally(102, 100, 1), "\"A\" is critical, \"C\" is not");
        // Two early misses ask for an archive at 15 observations (13/15 < 95%); nothing asks for promotion.
        let mut decisions = Vec::new();
        while let Ok((_, decision)) = actions.try_recv() {
            decisions.push(decision);
        }
        assert!(!decisions.is_empty() && decisions.iter().all(|d| matches!(d, Decision::Archive(_))), "{decisions:?}");
    }

    #[test]
    fn a_label_module_compares_answers_in_shadow_canaries_and_critical_misses() {
        let f = fixture("label");
        let abi =
            json!({"route_key": "sha256:x", "mode": "shadow", "critical_outputs": ["A"], "reply_format": "label"});
        let module = load_kasc(&write_tiny_kasc_with(&f.modules, "m", abi)).unwrap();
        let (lifecycle, _actions) = Lifecycle::new(&f.modules, &f.archive);
        lifecycle.mount([&module]);
        lifecycle.observe_shadow("m", "B", "Checked the amount.\n\nB");
        lifecycle.observe_shadow("m", "B", "Checked the amount.\n\nA");
        lifecycle.observe_shadow("m", "B", "B.");
        assert_eq!(lifecycle.state("m").unwrap().shadow, tally(3, 1, 1), "a wrapped A is critical, \"B.\" no answer");
        assert!(lifecycle.observe_canary("m", "B", "why\n\nB"));
        assert!(!lifecycle.observe_canary("m", "B", ""), "an empty reply agrees with nothing");

        let text = load_kasc(&write_tiny_kasc_with(&f.modules, "t", json!({"route_key": "sha256:y"}))).unwrap();
        lifecycle.mount([&module, &text]);
        assert!(!lifecycle.observe_canary("t", "B", "why\n\nB"), "a text module compares the whole reply");
        assert!(lifecycle.observe_canary("t", "B", " B\n"));
    }

    #[test]
    fn archive_moves_the_artifact_and_writes_a_receipt() {
        let f = fixture("archive");
        let module = shadow_module(&f.modules, "m");
        let (lifecycle, _actions) = Lifecycle::new(&f.modules, &f.archive);
        lifecycle.mount([&module]);
        lifecycle.observe_shadow("m", "B", "C");
        lifecycle.flush();
        assert!(f.modules.join("m.state.json").exists());

        let archived = lifecycle.archive("m", "test reason").unwrap().unwrap();
        assert!(archived.exists() && !f.modules.join("m.kasc").exists());
        assert!(!f.modules.join("m.state.json").exists());
        assert!(lifecycle.modes().is_empty());
        let receipt_path = archived.to_str().unwrap().replace(".kasc", ".receipt.json");
        let receipt: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(receipt_path).unwrap()).unwrap();
        assert_eq!(receipt["reason"], "test reason");
        assert_eq!(receipt["evidence"]["shadow"], json!({"n": 1, "agree": 0, "critical": 0}));
        assert_eq!(receipt["evidence"]["artifact_sha256"], module.sha256);
        assert_eq!(lifecycle.archive("m", "again").unwrap(), None);
        lifecycle.flush();
        assert!(!f.modules.join("m.state.json").exists(), "a flush never resurrects an archived sidecar");
    }
}
