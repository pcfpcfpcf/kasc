//! The 3-stage task router over the mounted modules.
//!
//! A request's candidates are the modules of its route: those whose `route_key` equals the
//! request's, plus every `scope: "global"` module. Nothing else ever sees it, so a module can
//! only answer the prompts it was compiled from.
//!
//! - Stage 0 (fast lane): exactly one route module and no global ones; it alone decides. If
//!   no embedding column can change its decision (a decision table), the request is not
//!   embedded at all.
//! - Stage 1 (semantic recall): otherwise the candidates are ranked by cosine of the request
//!   embedding against each centroid; the top `SEMANTIC_TOP_K` go on.
//! - Stage 2 (entry gate): each candidate's own gate and decision margin, inside `forward`.
//!   The first candidate that answers wins; if none does, the request is ABSTAIN.
//!
//! Active modules answer. Shadow modules run the same way over their own candidate set, only
//! when no active module answered, and their answers ride along with the request so they can
//! be compared with the upstream reply. A request no active module can read is a MISS; MISS
//! and ABSTAIN both go upstream, the difference is whether an active module looked at it.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};
use std::time::Instant;

use regex::Regex;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::backend::{NativeCpu, ReflexBackend};
use crate::embed::EmbedError;
use crate::features::{self, ModuleInput, RequestInput};
use crate::kasc::{self, Mode, Scope, Verdict};

pub const SEMANTIC_TOP_K: usize = 4;
const SUPPORTED_POOLING: &str = "cls";
const KASC_EXTENSION: &str = "kasc";

static ISO_TIMESTAMP: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?").unwrap()
});
static UUID: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}").unwrap()
});

/// Replaces ISO timestamps and UUIDs with placeholders and collapses whitespace, so a prompt
/// that only differs in volatile tokens hashes the same.
pub fn normalize_prompt(text: &str) -> String {
    let without_times = ISO_TIMESTAMP.replace_all(text, "<ts>");
    let without_ids = UUID.replace_all(&without_times, "<uuid>");
    without_ids.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Stage 0 key. Must match `route_key` in research/compile_text_kasc.py byte for byte.
pub fn route_key(system_prompt: &str, response_format: Option<&Value>) -> String {
    let schema = response_format.map(Value::to_string).unwrap_or_default();
    format!("sha256:{}", sha256_hex(format!("{}\n{schema}", normalize_prompt(system_prompt)).as_bytes()))
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// Identifies what a module saw: its input text and field columns. Two requests with the same
/// fingerprint get the same answer from the same module, so outcome reports can be grouped by it.
pub fn fingerprint(input: &ModuleInput) -> String {
    let mut bytes = input.text.as_bytes().to_vec();
    for field in &input.fields {
        bytes.extend_from_slice(&field.to_le_bytes());
    }
    sha256_hex(&bytes)
}

/// One request as the router sees it, already lifted out of its wire protocol.
pub struct Query<'a> {
    pub system: &'a str,
    pub response_format: Option<&'a Value>,
    /// Text of the last message when it is a plain user message; `None` otherwise.
    pub user_text: Option<&'a str>,
    pub meta: Option<&'a Map<String, Value>>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Stage {
    FastLane,
    Semantic,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    Hit { module: String, answer: String, confidence: f32, fingerprint: String },
    Abstain { module: String, reason: String },
    Miss { reason: String },
}

/// What a shadow module would have answered; compared with the upstream reply later.
#[derive(Debug, Clone, PartialEq)]
pub struct ShadowAnswer {
    pub module: String,
    pub answer: String,
}

#[derive(Debug)]
pub struct Routing {
    pub outcome: Outcome,
    pub route_key: String,
    pub stage: Option<Stage>,
    pub embed_us: u64,
    pub reflex_us: u64,
    /// Answers of shadow modules; empty when an active module answered.
    pub shadow: Vec<ShadowAnswer>,
}

/// A module file that could not be mounted, and why.
pub struct LoadFailure {
    pub path: PathBuf,
    pub error: String,
}

pub type Module = Arc<dyn ReflexBackend>;

/// Reads every `*.kasc` in `dir` whose embedder matches `embed_dim`; the rest are reported.
pub fn load_dir(dir: &Path, embed_dim: usize) -> Result<(Vec<Module>, Vec<LoadFailure>), std::io::Error> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| path.extension().is_some_and(|ext| ext == KASC_EXTENSION))
        .collect();
    paths.sort();
    let mut modules: Vec<Module> = Vec::new();
    let mut failures = Vec::new();
    for path in paths {
        match load_compatible(&path, embed_dim) {
            Ok(module) => modules.push(Arc::new(module)),
            Err(error) => failures.push(LoadFailure { path, error }),
        }
    }
    Ok((modules, failures))
}

/// The mounted modules, each with its current mode, plus the candidate index over them.
/// Immutable; reload, promotion and archive build a new one.
pub struct Registry {
    modules: Vec<(Module, Mode)>,
    /// (mode, route_key) -> route-scoped modules.
    routes: HashMap<(Mode, String), Vec<usize>>,
    globals: HashMap<Mode, Vec<usize>>,
}

impl Registry {
    /// Mounts `modules` in the modes given by name; a module with no entry in `modes` is left out.
    pub fn new(modules: Vec<Module>, modes: &HashMap<String, Mode>) -> Registry {
        let modules: Vec<(Module, Mode)> = modules
            .into_iter()
            .filter_map(|module| modes.get(&module.metadata().name).map(|&mode| (module, mode)))
            .collect();
        let mut routes: HashMap<(Mode, String), Vec<usize>> = HashMap::new();
        let mut globals: HashMap<Mode, Vec<usize>> = HashMap::new();
        for (index, (module, mode)) in modules.iter().enumerate() {
            let abi = &module.metadata().abi;
            match (abi.scope, &abi.route_key) {
                (Scope::Global, _) => globals.entry(*mode).or_default().push(index),
                (Scope::Route, Some(key)) => routes.entry((*mode, key.clone())).or_default().push(index),
                // load_compatible refuses these; one built another way can never be a candidate.
                (Scope::Route, None) => {}
            }
        }
        Registry { modules, routes, globals }
    }

    /// The same modules in new modes; those `modes` no longer names are unmounted.
    pub fn remount(&self, modes: &HashMap<String, Mode>) -> Registry {
        Registry::new(self.modules.iter().map(|(module, _)| module.clone()).collect(), modes)
    }

    pub fn module_names(&self) -> Vec<String> {
        self.modules.iter().map(|(m, _)| m.metadata().name.clone()).collect()
    }

    pub fn modules(&self) -> impl Iterator<Item = (&kasc::Kasc, Mode)> {
        self.modules.iter().map(|(m, mode)| (m.metadata(), *mode))
    }

    pub fn count(&self, mode: Mode) -> usize {
        self.modules.iter().filter(|(_, m)| *m == mode).count()
    }

    /// The modules in `mode` that may see a request on `route_key`, and the stage that decides.
    fn candidates(&self, mode: Mode, route_key: &str) -> (Vec<usize>, Stage) {
        let routed = self.routes.get(&(mode, route_key.to_string())).map_or(&[][..], Vec::as_slice);
        let globals = self.globals.get(&mode).map_or(&[][..], Vec::as_slice);
        let stage = if routed.len() == 1 && globals.is_empty() { Stage::FastLane } else { Stage::Semantic };
        (routed.iter().chain(globals).copied().collect(), stage)
    }

    pub fn route(&self, query: &Query, embed: &mut dyn FnMut(&str) -> Result<Vec<f32>, EmbedError>) -> Routing {
        let route_key = route_key(query.system, query.response_format);
        let mut routing =
            Routing { outcome: miss(""), route_key, stage: None, embed_us: 0, reflex_us: 0, shadow: Vec::new() };
        let mut embeddings = Embeddings { embed, cache: HashMap::new(), blank: None, spent_us: 0 };
        routing.outcome = self.select(query, &mut embeddings, &mut routing);
        if !matches!(routing.outcome, Outcome::Hit { .. }) {
            routing.shadow = self.shadow_answers(query, &mut embeddings, &routing.route_key);
        }
        routing.embed_us = embeddings.spent_us;
        routing
    }

    fn select(&self, query: &Query, embeddings: &mut Embeddings, routing: &mut Routing) -> Outcome {
        if self.modules.is_empty() {
            return miss("no modules mounted");
        }
        let (candidates, stage) = self.candidates(Mode::Active, &routing.route_key);
        if candidates.is_empty() {
            return miss("no module for this route");
        }
        let Some(user_text) = query.user_text else {
            return miss("last message is not plain user text");
        };
        routing.stage = Some(stage);
        let request = RequestInput { user_text, meta: query.meta };
        let eligible = match self.eligible(&candidates, stage, &request, embeddings) {
            Ok(eligible) => eligible,
            Err(reason) => return miss(&reason),
        };

        let reflex_start = Instant::now();
        let mut first_abstain = None;
        for (index, input, embedding) in &eligible {
            let module = &self.modules[*index].0;
            let x = features::assemble(embedding, input);
            let name = module.metadata().name.clone();
            match module.forward(&x) {
                Verdict::Answer { column, confidence } => {
                    routing.reflex_us = reflex_start.elapsed().as_micros() as u64;
                    let answer = module.metadata().abi.output_columns[column].clone();
                    return Outcome::Hit { module: name, answer, confidence, fingerprint: fingerprint(input) };
                }
                Verdict::OutOfDomain => {
                    first_abstain.get_or_insert((name, "out of domain: Stage 2 gate closed"));
                }
                Verdict::LowMargin => {
                    first_abstain.get_or_insert((name, "low margin: no decision cleared decide_min"));
                }
            }
        }
        routing.reflex_us = reflex_start.elapsed().as_micros() as u64;
        let (module, reason) = first_abstain.expect("eligible is non-empty");
        Outcome::Abstain { module, reason: reason.to_string() }
    }

    /// Every shadow candidate that answers; a shadow module that abstains has nothing to compare.
    fn shadow_answers(&self, query: &Query, embeddings: &mut Embeddings, route_key: &str) -> Vec<ShadowAnswer> {
        let (candidates, stage) = self.candidates(Mode::Shadow, route_key);
        let Some(user_text) = query.user_text.filter(|_| !candidates.is_empty()) else { return Vec::new() };
        let request = RequestInput { user_text, meta: query.meta };
        let Ok(eligible) = self.eligible(&candidates, stage, &request, embeddings) else { return Vec::new() };
        eligible
            .iter()
            .filter_map(|(index, input, embedding)| {
                let module = &self.modules[*index].0;
                match module.forward(&features::assemble(embedding, input)) {
                    Verdict::Answer { column, .. } => Some(ShadowAnswer {
                        module: module.metadata().name.clone(),
                        answer: module.metadata().abi.output_columns[column].clone(),
                    }),
                    Verdict::OutOfDomain | Verdict::LowMargin => None,
                }
            })
            .collect()
    }

    /// The candidates whose schema the request fits, with their inputs and embeddings, ranked
    /// and cut to `SEMANTIC_TOP_K` on Stage 1. `Err` when none fits or embedding failed. Stage 1
    /// ranks by the embedding, so only the fast lane may skip it.
    fn eligible(
        &self,
        candidates: &[usize],
        stage: Stage,
        request: &RequestInput,
        embeddings: &mut Embeddings,
    ) -> Result<Vec<Eligible>, String> {
        let mut eligible = Vec::new();
        let mut first_unfit = None;
        for &index in candidates {
            let module = self.modules[index].0.metadata();
            match features::extract(&module.abi.input_schema, request) {
                Ok(input) => {
                    let embedding = if stage == Stage::FastLane && !module.reads_embedding() {
                        embeddings.blank(module.abi.embedder.dim)
                    } else {
                        embeddings.get(&input.text)?
                    };
                    eligible.push((index, input, embedding));
                }
                Err(reason) => {
                    first_unfit.get_or_insert(format!("{}: {reason}", module.name));
                }
            }
        }
        if eligible.is_empty() {
            return Err(first_unfit.unwrap_or_default());
        }
        if stage == Stage::Semantic {
            let similarity =
                |(index, _, embedding): &Eligible| cosine(embedding, &self.modules[*index].0.metadata().centroid);
            eligible.sort_by(|a, b| similarity(b).total_cmp(&similarity(a)));
            eligible.truncate(SEMANTIC_TOP_K);
        }
        Ok(eligible)
    }
}

/// A candidate the request fits: its index, its input and the input's embedding.
type Eligible = (usize, ModuleInput, Arc<Vec<f32>>);

/// Embeds each distinct text once per request, shared by the active and shadow passes.
struct Embeddings<'a> {
    embed: &'a mut dyn FnMut(&str) -> Result<Vec<f32>, EmbedError>,
    cache: HashMap<String, Arc<Vec<f32>>>,
    blank: Option<Arc<Vec<f32>>>,
    spent_us: u64,
}

impl Embeddings<'_> {
    fn get(&mut self, text: &str) -> Result<Arc<Vec<f32>>, String> {
        if let Some(vector) = self.cache.get(text) {
            return Ok(vector.clone());
        }
        let start = Instant::now();
        let vector = Arc::new((self.embed)(text).map_err(|e| e.to_string())?);
        self.spent_us += start.elapsed().as_micros() as u64;
        self.cache.insert(text.to_string(), vector.clone());
        Ok(vector)
    }

    /// Zeros in place of an embedding, for a module that reads none of it. Every mounted module
    /// shares kascd's embedder, so one `dim` serves them all.
    fn blank(&mut self, dim: usize) -> Arc<Vec<f32>> {
        self.blank.get_or_insert_with(|| Arc::new(vec![0.0; dim])).clone()
    }
}

fn miss(reason: &str) -> Outcome {
    Outcome::Miss { reason: reason.to_string() }
}

fn load_compatible(path: &Path, embed_dim: usize) -> Result<NativeCpu, String> {
    let module = NativeCpu::load(path).map_err(|e| e.to_string())?;
    let abi = &module.metadata().abi;
    let spec = &abi.embedder;
    if spec.dim != embed_dim || spec.pooling != SUPPORTED_POOLING || !spec.normalize {
        return Err(format!(
            "needs embedder {} (dim {}, {} pooling, normalize {}); kascd serves dim {embed_dim}, {SUPPORTED_POOLING} pooling, normalized",
            spec.name, spec.dim, spec.pooling, spec.normalize
        ));
    }
    if abi.scope == Scope::Route && abi.route_key.is_none() {
        return Err("scope \"route\" needs a route_key; write one, or scope \"global\" for a multi-task module".into());
    }
    Ok(module)
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let norms = kasc::dot(a, a).sqrt() * kasc::dot(b, b).sqrt();
    if norms == 0.0 {
        0.0
    } else {
        kasc::dot(a, b) / norms
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kasc::tests::{scratch_dir, write_fields_only_tiny_kasc, write_tiny_kasc_with};
    use serde_json::json;

    /// Computed by research/compile_text_kasc.py: route_key(TRIAGE_SYSTEM_PROMPT).
    const PYTHON_TRIAGE_KEY: &str = "sha256:80ce76b22d815da2bbaf291809d8ae165831f1e4eaca00c8847deed4546e859a";
    /// Same, with response_format {"type": "json_schema", "schema": {"b": 1, "a": [2, "é"]}}.
    const PYTHON_TRIAGE_SCHEMA_KEY: &str = "sha256:3398fbd807a235bac67856b64bd7d3510a4246175d6293169bd6b1d391b3c3ea";
    const TRIAGE_SYSTEM_PROMPT: &str = "Triage the support ticket under the SLA policy. Reply with exactly one label: \
                                        P0_PAGE, P1_URGENT, P2_NORMAL or SPAM_CLOSE.";

    #[test]
    fn route_key_matches_the_python_compiler() {
        assert_eq!(route_key(TRIAGE_SYSTEM_PROMPT, None), PYTHON_TRIAGE_KEY);
        // Fails if serde_json stops sorting keys (e.g. a dependency enables `preserve_order`).
        let format = json!({"type": "json_schema", "schema": {"b": 1, "a": [2, "é"]}});
        assert_eq!(route_key(TRIAGE_SYSTEM_PROMPT, Some(&format)), PYTHON_TRIAGE_SCHEMA_KEY);
    }

    #[test]
    fn volatile_tokens_do_not_change_the_route_key() {
        let a = "Today is 2026-12-01T09:30:00Z. Session 123e4567-e89b-12d3-a456-426614174000.\n  Classify.";
        let b = "Today is 2027-01-15T23:01:59.123+02:00. Session 00000000-0000-0000-0000-000000000000. Classify.";
        assert_eq!(normalize_prompt(a), "Today is <ts>. Session <uuid>. Classify.");
        assert_eq!(route_key(a, None), route_key(b, None));
        assert_ne!(route_key(a, None), route_key("Today is <ts>. Classify.", None));
        let format = json!({"type": "json_schema", "schema": {"b": 1, "a": 2}});
        assert_ne!(route_key(a, Some(&format)), route_key(a, None));
    }

    /// The route of the tiny modules below: requests with system prompt "tiny".
    fn tiny_route() -> String {
        route_key("tiny", None)
    }

    /// Mounts tiny modules, each given as (name, extra ABI fields, mode).
    fn registry(tag: &str, specs: &[(&str, Value, Mode)]) -> Registry {
        let dir = scratch_dir(&format!("router-{tag}"));
        for (name, abi, _) in specs {
            let mut fields = json!({"route_key": tiny_route()});
            fields.as_object_mut().unwrap().extend(abi.as_object().unwrap().clone());
            write_tiny_kasc_with(&dir, name, fields);
        }
        mount(&dir, &specs.iter().map(|(name, _, mode)| (*name, *mode)).collect::<Vec<_>>())
    }

    /// Mounts the modules in `dir` that `modes` names, in those modes.
    fn mount(dir: &Path, modes: &[(&str, Mode)]) -> Registry {
        let (modules, failures) = load_dir(dir, 1).unwrap();
        assert!(failures.is_empty(), "{:?}", failures.iter().map(|f| &f.error).collect::<Vec<_>>());
        Registry::new(modules, &modes.iter().map(|(name, mode)| (name.to_string(), *mode)).collect())
    }

    /// The tiny module's "embedding" is the number written in the user text.
    fn embed_number(text: &str) -> Result<Vec<f32>, EmbedError> {
        Ok(vec![text.parse().unwrap()])
    }

    fn query<'a>(system: &'a str, text: &'a str, meta: &'a Value) -> Query<'a> {
        Query { system, response_format: None, user_text: Some(text), meta: meta.as_object() }
    }

    #[test]
    fn hit_abstain_and_miss_follow_the_stages() {
        let registry = registry("stages", &[("tiny", json!({}), Mode::Active)]);
        let meta = json!({"n": 0.8});
        let hit = registry.route(&query("tiny", "0.6", &meta), &mut embed_number);
        assert_eq!(hit.stage, Some(Stage::FastLane));
        assert!(matches!(hit.outcome, Outcome::Hit { ref answer, .. } if answer == "B"), "{hit:?}");
        let out_of_domain = registry.route(&query("tiny", "0.4", &meta), &mut embed_number);
        assert!(
            matches!(out_of_domain.outcome, Outcome::Abstain { ref reason, .. } if reason.starts_with("out of domain"))
        );
        let no_meta = registry.route(&query("tiny", "0.6", &Value::Null), &mut embed_number);
        assert!(matches!(no_meta.outcome, Outcome::Miss { ref reason } if reason.contains("missing field \"n\"")));
    }

    #[test]
    fn a_route_module_never_sees_another_route() {
        let registry = registry("isolation", &[("tiny", json!({}), Mode::Active)]);
        let meta = json!({"n": 0.8});
        let mut never_embed = |_: &str| -> Result<Vec<f32>, EmbedError> { panic!("another route was embedded") };
        // Same text and fields that HIT on the "tiny" route, under a different system prompt.
        let other = registry.route(&query("another task", "0.6", &meta), &mut never_embed);
        assert_eq!(other.outcome, Outcome::Miss { reason: "no module for this route".into() });
        assert_eq!(other.stage, None);
        assert!(other.shadow.is_empty());
    }

    #[test]
    fn the_fast_lane_does_not_embed_for_a_module_that_reads_only_fields() {
        let dir = scratch_dir("router-fields-only");
        for name in ["table", "second"] {
            write_fields_only_tiny_kasc(&dir, name, json!({"route_key": tiny_route()}));
        }
        let meta = json!({"n": 0.8});
        let alone = mount(&dir, &[("table", Mode::Active)]);
        let mut never_embed = |_: &str| -> Result<Vec<f32>, EmbedError> { panic!("the request was embedded") };
        let hit = alone.route(&query("tiny", "not a number", &meta), &mut never_embed);
        assert_eq!(hit.stage, Some(Stage::FastLane));
        assert!(matches!(hit.outcome, Outcome::Hit { ref answer, .. } if answer == "B"), "{hit:?}");
        assert_eq!(hit.embed_us, 0);

        // Stage 1 ranks the candidates by the request embedding, so there it is computed.
        let shared = mount(&dir, &[("table", Mode::Active), ("second", Mode::Active)]);
        let mut embedded = 0;
        let routed = shared.route(&query("tiny", "0.6", &meta), &mut |text| {
            embedded += 1;
            embed_number(text)
        });
        assert_eq!(routed.stage, Some(Stage::Semantic));
        assert!(matches!(routed.outcome, Outcome::Hit { .. }), "{routed:?}");
        assert_eq!(embedded, 1, "one text, embedded once for both candidates");
    }

    #[test]
    fn a_global_module_sees_every_route_on_stage_one() {
        let registry = registry("global", &[("tiny", json!({"scope": "global", "route_key": null}), Mode::Active)]);
        let meta = json!({"n": 0.8});
        for system in ["tiny", "another task", ""] {
            let routed = registry.route(&query(system, "0.6", &meta), &mut embed_number);
            assert_eq!(routed.stage, Some(Stage::Semantic));
            assert!(matches!(routed.outcome, Outcome::Hit { .. }), "{system}: {routed:?}");
        }
    }

    #[test]
    fn two_modules_on_one_route_are_ranked_on_stage_one() {
        let registry = registry("shared", &[("one", json!({}), Mode::Active), ("two", json!({}), Mode::Active)]);
        let routed = registry.route(&query("tiny", "0.6", &json!({"n": 0.8})), &mut embed_number);
        assert_eq!(routed.stage, Some(Stage::Semantic));
        assert!(matches!(routed.outcome, Outcome::Hit { .. }));
    }

    #[test]
    fn shadow_modules_answer_only_beside_an_upstream_request() {
        let meta = json!({"n": 0.8});
        let alone = registry("shadow-alone", &[("tiny", json!({}), Mode::Shadow)]);
        let routed = alone.route(&query("tiny", "0.6", &meta), &mut embed_number);
        assert_eq!(routed.outcome, Outcome::Miss { reason: "no module for this route".into() });
        assert_eq!(routed.shadow, [ShadowAnswer { module: "tiny".into(), answer: "B".into() }]);
        // A shadow module that abstains has nothing to compare.
        assert!(alone.route(&query("tiny", "0.4", &meta), &mut embed_number).shadow.is_empty());

        let beside =
            registry("shadow-beside", &[("live", json!({}), Mode::Active), ("candidate", json!({}), Mode::Shadow)]);
        let hit = beside.route(&query("tiny", "0.6", &meta), &mut embed_number);
        assert!(matches!(hit.outcome, Outcome::Hit { ref module, .. } if module == "live"));
        assert_eq!(hit.stage, Some(Stage::FastLane), "a shadow module never pushes the active one off the fast lane");
        assert!(hit.shadow.is_empty(), "an active HIT has no upstream reply to compare with");
        let abstain = beside.route(&query("tiny", "0.4", &meta), &mut embed_number);
        assert!(matches!(abstain.outcome, Outcome::Abstain { .. }));
        assert!(abstain.shadow.is_empty(), "same gate, same abstention");

        let promoted = alone.remount(&HashMap::from([("tiny".to_string(), Mode::Active)]));
        assert!(matches!(promoted.route(&query("tiny", "0.6", &meta), &mut embed_number).outcome, Outcome::Hit { .. }));
        assert_eq!(alone.remount(&HashMap::new()).module_names(), Vec::<String>::new());
    }

    #[test]
    fn the_same_input_has_the_same_fingerprint() {
        let registry = registry("fingerprint", &[("tiny", json!({}), Mode::Active)]);
        let fingerprint_of = |text: &str, n: f64| match registry
            .route(&query("tiny", text, &json!({"n": n})), &mut embed_number)
            .outcome
        {
            Outcome::Hit { fingerprint, .. } => fingerprint,
            other => panic!("{other:?}"),
        };
        assert_eq!(fingerprint_of("0.6", 0.8), fingerprint_of("0.6", 0.8));
        assert_ne!(fingerprint_of("0.6", 0.8), fingerprint_of("0.7", 0.8));
        assert_ne!(fingerprint_of("0.6", 0.8), fingerprint_of("0.6", 0.9));
    }

    #[test]
    fn route_scope_without_a_route_key_is_refused() {
        let dir = scratch_dir("router-no-key");
        write_tiny_kasc_with(&dir, "keyless", json!({"route_key": null}));
        let (modules, failures) = load_dir(&dir, 1).unwrap();
        assert!(modules.is_empty());
        assert!(failures[0].error.contains("needs a route_key"), "{}", failures[0].error);
    }
}
