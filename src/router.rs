//! The 3-stage task router over the mounted modules.
//!
//! - Stage 0 (fast lane): hash of the normalised system prompt and response format, looked up
//!   in the modules' `kasc.abi.route_key`. A unique match skips Stage 1.
//! - Stage 1 (semantic recall): cosine of the request embedding against every eligible
//!   module's centroid; the top `SEMANTIC_TOP_K` go on.
//! - Stage 2 (entry gate): each candidate's own gate and decision margin, inside `forward`.
//!   The first candidate that answers wins; if none does, the request is ABSTAIN.
//!
//! A request no module can even read (no modules, no plain user text, schema fields absent) is
//! a MISS. Both MISS and ABSTAIN go upstream; the difference is whether a module looked at it.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::Instant;

use regex::Regex;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::backend::{NativeCpu, ReflexBackend};
use crate::embed::EmbedError;
use crate::features::{self, ModuleInput, RequestInput};
use crate::kasc::{self, Verdict};

pub const SEMANTIC_TOP_K: usize = 4;
/// A `route_key` value meaning "this module owns no fixed prompt"; it never enters the fast lane.
pub const MULTI_TASK: &str = "MULTI_TASK";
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
    let digest = Sha256::digest(format!("{}\n{schema}", normalize_prompt(system_prompt)).as_bytes());
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    format!("sha256:{hex}")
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
    Hit { module: String, answer: String, confidence: f32 },
    Abstain { module: String, reason: String },
    Miss { reason: String },
}

#[derive(Debug)]
pub struct Routing {
    pub outcome: Outcome,
    pub route_key: String,
    pub stage: Option<Stage>,
    pub embed_us: u64,
    pub reflex_us: u64,
}

enum Lane {
    Module(usize),
    /// Two or more modules claim the key, so it cannot pick one.
    MultiTask,
}

/// A module file that could not be mounted, and why.
pub struct LoadFailure {
    pub path: PathBuf,
    pub error: String,
}

/// The mounted modules plus the Stage 0 index over them. Immutable; reload builds a new one.
pub struct Registry {
    modules: Vec<Box<dyn ReflexBackend>>,
    fast_lane: HashMap<String, Lane>,
}

impl Registry {
    /// Mounts every `*.kasc` in `dir` whose embedder matches `embed_dim`; the rest are reported.
    pub fn load_dir(dir: &Path, embed_dim: usize) -> Result<(Registry, Vec<LoadFailure>), std::io::Error> {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)?
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .filter(|path| path.extension().is_some_and(|ext| ext == KASC_EXTENSION))
            .collect();
        paths.sort();
        let mut modules: Vec<Box<dyn ReflexBackend>> = Vec::new();
        let mut failures = Vec::new();
        for path in paths {
            match load_compatible(&path, embed_dim) {
                Ok(module) => modules.push(Box::new(module)),
                Err(error) => failures.push(LoadFailure { path, error }),
            }
        }
        Ok((Registry::from_modules(modules), failures))
    }

    pub fn from_modules(modules: Vec<Box<dyn ReflexBackend>>) -> Registry {
        let mut fast_lane = HashMap::new();
        for (index, module) in modules.iter().enumerate() {
            let Some(key) = module.metadata().abi.route_key.clone() else { continue };
            if key == MULTI_TASK {
                continue;
            }
            fast_lane.entry(key).and_modify(|lane| *lane = Lane::MultiTask).or_insert(Lane::Module(index));
        }
        Registry { modules, fast_lane }
    }

    pub fn module_names(&self) -> Vec<String> {
        self.modules.iter().map(|m| m.metadata().name.clone()).collect()
    }

    pub fn modules(&self) -> impl Iterator<Item = &kasc::Kasc> {
        self.modules.iter().map(|m| m.metadata())
    }

    pub fn route(&self, query: &Query, embed: &mut dyn FnMut(&str) -> Result<Vec<f32>, EmbedError>) -> Routing {
        let route_key = route_key(query.system, query.response_format);
        let mut routing = Routing { outcome: miss(""), route_key, stage: None, embed_us: 0, reflex_us: 0 };
        routing.outcome = self.select(query, embed, &mut routing);
        routing
    }

    fn select(
        &self,
        query: &Query,
        embed: &mut dyn FnMut(&str) -> Result<Vec<f32>, EmbedError>,
        routing: &mut Routing,
    ) -> Outcome {
        if self.modules.is_empty() {
            return miss("no modules mounted");
        }
        let Some(user_text) = query.user_text else {
            return miss("last message is not plain user text");
        };
        let (candidates, stage) = match self.fast_lane.get(&routing.route_key) {
            Some(Lane::Module(index)) => (vec![*index], Stage::FastLane),
            Some(Lane::MultiTask) | None => ((0..self.modules.len()).collect(), Stage::Semantic),
        };
        routing.stage = Some(stage);

        let request = RequestInput { user_text, meta: query.meta };
        let mut eligible: Vec<(usize, ModuleInput)> = Vec::new();
        let mut first_unfit = None;
        for index in candidates {
            match features::extract(&self.modules[index].metadata().abi.input_schema, &request) {
                Ok(input) => eligible.push((index, input)),
                Err(reason) => {
                    first_unfit.get_or_insert(format!("{}: {reason}", self.modules[index].metadata().name));
                }
            }
        }
        if eligible.is_empty() {
            return miss(&first_unfit.unwrap_or_default());
        }

        let embed_start = Instant::now();
        let mut embeddings: HashMap<String, Vec<f32>> = HashMap::new();
        for (_, input) in &eligible {
            if !embeddings.contains_key(&input.text) {
                match embed(&input.text) {
                    Ok(vector) => embeddings.insert(input.text.clone(), vector),
                    Err(error) => return miss(&error.to_string()),
                };
            }
        }
        routing.embed_us = embed_start.elapsed().as_micros() as u64;

        if stage == Stage::Semantic {
            let similarity = |(index, input): &(usize, ModuleInput)| {
                cosine(&embeddings[&input.text], &self.modules[*index].metadata().centroid)
            };
            eligible.sort_by(|a, b| similarity(b).total_cmp(&similarity(a)));
            eligible.truncate(SEMANTIC_TOP_K);
        }

        let reflex_start = Instant::now();
        let mut first_abstain = None;
        for (index, input) in &eligible {
            let module = &self.modules[*index];
            let x = features::assemble(&embeddings[&input.text], input);
            let verdict = module.forward(&x);
            let name = module.metadata().name.clone();
            match verdict {
                Verdict::Answer { column, confidence } => {
                    routing.reflex_us = reflex_start.elapsed().as_micros() as u64;
                    let answer = module.metadata().abi.output_columns[column].clone();
                    return Outcome::Hit { module: name, answer, confidence };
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
}

fn miss(reason: &str) -> Outcome {
    Outcome::Miss { reason: reason.to_string() }
}

fn load_compatible(path: &Path, embed_dim: usize) -> Result<NativeCpu, String> {
    let module = NativeCpu::load(path).map_err(|e| e.to_string())?;
    let spec = &module.metadata().abi.embedder;
    if spec.dim != embed_dim || spec.pooling != SUPPORTED_POOLING || !spec.normalize {
        return Err(format!(
            "needs embedder {} (dim {}, {} pooling, normalize {}); kascd serves dim {embed_dim}, {SUPPORTED_POOLING} pooling, normalized",
            spec.name, spec.dim, spec.pooling, spec.normalize
        ));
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
    use crate::kasc::tests::{scratch_dir, write_tiny_kasc};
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

    fn tiny_registry(names: &[&str]) -> Registry {
        let dir = scratch_dir(&format!("router-{}", names.join("-")));
        for name in names {
            write_tiny_kasc(&dir, name);
        }
        let (registry, failures) = Registry::load_dir(&dir, 1).unwrap();
        assert!(failures.is_empty());
        registry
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
        let registry = tiny_registry(&["tiny"]);
        let meta = json!({"n": 0.8});
        // The tiny artifact's route_key is the literal "sha256:test", so no prompt reaches the fast lane.
        let hit = registry.route(&query("", "0.6", &meta), &mut embed_number);
        assert_eq!(hit.stage, Some(Stage::Semantic));
        assert!(matches!(hit.outcome, Outcome::Hit { ref answer, .. } if answer == "B"), "{hit:?}");
        let out_of_domain = registry.route(&query("", "0.4", &meta), &mut embed_number);
        assert!(
            matches!(out_of_domain.outcome, Outcome::Abstain { ref reason, .. } if reason.starts_with("out of domain"))
        );
        let no_meta = registry.route(&query("", "0.6", &Value::Null), &mut embed_number);
        assert!(matches!(no_meta.outcome, Outcome::Miss { ref reason } if reason.contains("missing field \"n\"")));
    }

    #[test]
    fn duplicate_route_keys_fall_through_to_stage_one() {
        let mut registry = tiny_registry(&["one"]);
        registry.fast_lane.insert(route_key("", None), Lane::Module(0));
        let meta = json!({"n": 0.8});
        assert_eq!(registry.route(&query("", "0.6", &meta), &mut embed_number).stage, Some(Stage::FastLane));

        let shared = tiny_registry(&["one", "two"]);
        assert!(matches!(shared.fast_lane.get("sha256:test"), Some(Lane::MultiTask)));
    }
}
