//! Template routes (docs/V2_PROPOSAL.md 8.1): a module written from one deployment's system
//! prompt serves every prompt that is an instance of that prompt's template, and reads the
//! instance's number and enum arguments as inputs.
//!
//! A template is `kasc.abi.prompt_template`: the prompt with `{name}` placeholders, typed
//! arguments, and the response format of the route it was written for. A prompt is an instance
//! when, both normalised as for the route key, the template's literal text matches exactly, each
//! number is on its grid within `MAX_STEPS` steps of 0, each enum is one of its values, each text
//! argument is a name (`NAME`), and a repeated argument repeats its value.
//! `scripts/kasc_template.py`, the compile worker's matcher, states the same rules, and both test
//! suites check tests/fixtures/templates.json.
//!
//! [`TemplateIndex`] finds a prompt's template among many in one pass: each template's longest
//! literal span is its anchor, and only the templates whose anchor occurs in the prompt are
//! matched in full.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock};

use aho_corasick::{AhoCorasick, MatchKind};
use regex::Regex;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

/// Route keys of template routes start with this; prompt routes' with `sha256:`.
pub const KEY_PREFIX: &str = "template:";
/// A template needs a literal span this long: it is the anchor, and it names the task.
pub const MIN_ANCHOR_CHARS: usize = 16;
pub const NAME_MAX_CHARS: usize = 48;
const MAX_ARGUMENTS: usize = 32;
/// |value| / step beyond which a compiled comparison is no longer exact in float32
/// (`kasc_table.MAX_STEPS`).
const MAX_STEPS: f64 = (1u64 << 20) as f64;
/// A value within this many steps of a grid point is on the grid (`kasc_table.ON_GRID`).
const ON_GRID: f64 = 1e-6;
const NUMBER: &str = r"[-+]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?";
/// A name: a letter or digit, then letters, digits, spaces, `& ' ’ - , / ( )`, and dots not
/// followed by a space, so no sentence ends inside it.
const NAME: &str = r"[\p{L}\p{N}](?:[\p{L}\p{N}&'’\-,/()]|[ ]|\.+[\p{L}\p{N}&'’\-,/()])*?\.*";

static ISO_TIMESTAMP: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?").unwrap()
});
static UUID: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}").unwrap()
});
static PLACEHOLDER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\{([A-Za-z_][A-Za-z0-9_]*)\}").unwrap());
static ARGUMENT_NAME: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[A-Za-z_][A-Za-z0-9_]*$").unwrap());

/// Replaces ISO timestamps and UUIDs with placeholders and collapses whitespace, so a prompt
/// that only differs in volatile tokens has the same route key and matches the same templates.
pub fn normalize(text: &str) -> String {
    let without_times = ISO_TIMESTAMP.replace_all(text, "<ts>");
    let without_ids = UUID.replace_all(&without_times, "<uuid>");
    without_ids.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// An argument's values: what a prompt may put in its place.
#[derive(Debug, Clone, PartialEq)]
pub enum Kind {
    Number { step: f64 },
    Enum { values: Vec<String> },
    Text,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Argument {
    pub name: String,
    pub kind: Kind,
}

/// The values a matching prompt gives its arguments: numbers as JSON numbers, enums and names as
/// strings. Module inputs read the numbers and enums; traces keep all of them.
pub type Arguments = Map<String, Value>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTemplate {
    template: String,
    #[serde(default)]
    arguments: Vec<RawArgument>,
    /// Canonical JSON of the route's response format, "" for none (`router::route_key`).
    #[serde(default)]
    response_format: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawArgument {
    name: String,
    #[serde(rename = "type")]
    kind: String,
    step: Option<f64>,
    values: Option<Vec<String>>,
}

/// A parsed template, ready to match normalised prompts.
#[derive(Debug)]
pub struct PromptTemplate {
    /// `template:<sha256 hex>` of the canonical template: its route key.
    pub key: String,
    pub arguments: Vec<Argument>,
    pub response_format: String,
    pattern: Regex,
    /// Capture group of each placeholder occurrence, and its argument's index.
    groups: Vec<(String, usize)>,
    anchor: String,
    /// Characters of literal text: the more, the more specific the template.
    literal_chars: usize,
    /// The literal text's words (`words`), each with its count: what a near miss shares.
    literal_words: HashMap<String, usize>,
}

impl PromptTemplate {
    /// Parses `kasc.abi.prompt_template`; the error says what to fix.
    pub fn parse(raw: &Value) -> Result<PromptTemplate, String> {
        let raw: RawTemplate = serde_json::from_value(raw.clone()).map_err(|e| e.to_string())?;
        if raw.arguments.len() > MAX_ARGUMENTS {
            return Err(format!("at most {MAX_ARGUMENTS} arguments"));
        }
        let mut arguments: Vec<Argument> = Vec::new();
        for spec in raw.arguments {
            let argument = parse_argument(spec)?;
            if arguments.iter().any(|a| a.name == argument.name) {
                return Err(format!("argument {} is declared twice", argument.name));
            }
            arguments.push(argument);
        }
        let text = normalize(&raw.template);
        if text.is_empty() {
            return Err("the template is empty".into());
        }
        let mut body = String::from("^(?:");
        let (mut groups, mut literals, mut previous_end) = (Vec::new(), Vec::new(), 0);
        let mut occurrences = vec![0usize; arguments.len()];
        for found in PLACEHOLDER.captures_iter(&text) {
            let whole = found.get(0).unwrap();
            let name = &found[1];
            let index = arguments
                .iter()
                .position(|a| a.name == name)
                .ok_or_else(|| format!("{{{name}}} is not a declared argument"))?;
            if !groups.is_empty() && whole.start() == previous_end {
                return Err(format!("{{{name}}} follows another argument directly; arguments need text between them"));
            }
            literals.push(&text[previous_end..whole.start()]);
            body.push_str(&regex::escape(&text[previous_end..whole.start()]));
            occurrences[index] += 1;
            let group = match occurrences[index] {
                1 => name.to_string(),
                n => format!("{name}__{n}"),
            };
            body.push_str(&format!("(?P<{group}>{})", value_pattern(&arguments[index].kind)));
            groups.push((group, index));
            previous_end = whole.end();
        }
        literals.push(&text[previous_end..]);
        body.push_str(&regex::escape(&text[previous_end..]));
        body.push_str(")$");
        if let Some(unplaced) = arguments.iter().zip(&occurrences).find(|(_, &n)| n == 0) {
            return Err(format!("declared argument {} is not in the template", unplaced.0.name));
        }
        let anchor = literals.iter().max_by_key(|l| l.chars().count()).unwrap().to_string();
        let anchor_chars = anchor.chars().count();
        if anchor_chars < MIN_ANCHOR_CHARS {
            return Err(format!(
                "its longest literal text is {anchor_chars} characters; a template needs one of at least \
                 {MIN_ANCHOR_CHARS} to name its task"
            ));
        }
        let pattern = Regex::new(&body).map_err(|e| format!("cannot build its matcher: {e}"))?;
        let canonical = json!({
            "template": text,
            "arguments": arguments.iter().map(Argument::to_json).collect::<Vec<_>>(),
            "response_format": raw.response_format,
        });
        let key = format!("{KEY_PREFIX}{}", hex_sha256(canonical.to_string().as_bytes()));
        let literal_chars = literals.iter().map(|l| l.chars().count()).sum();
        let mut literal_words: HashMap<String, usize> = HashMap::new();
        for word in literals.iter().flat_map(|l| words(l)) {
            *literal_words.entry(word.to_string()).or_default() += 1;
        }
        Ok(PromptTemplate {
            key,
            arguments,
            response_format: raw.response_format,
            pattern,
            groups,
            anchor,
            literal_chars,
            literal_words,
        })
    }

    /// The share of this template's literal words that a prompt holds, both counted as bags of
    /// `words`: near 1 for a prompt that differs from an instance in a word or two
    /// (docs/V2_PROPOSAL.md 8.3). `prompt_words` comes from `word_counts`.
    pub fn word_share(&self, prompt_words: &HashMap<&str, usize>) -> f64 {
        let total: usize = self.literal_words.values().sum();
        let shared: usize = self
            .literal_words
            .iter()
            .map(|(word, &n)| n.min(prompt_words.get(word.as_str()).copied().unwrap_or(0)))
            .sum();
        shared as f64 / total.max(1) as f64
    }

    /// The arguments of a normalised prompt, or `None` when it is not an instance.
    pub fn matches(&self, normalized: &str) -> Option<Arguments> {
        let found = self.pattern.captures(normalized)?;
        let mut texts: Vec<Option<&str>> = vec![None; self.arguments.len()];
        for (group, index) in &self.groups {
            let text = found.name(group)?.as_str();
            if *texts[*index].get_or_insert(text) != text {
                return None;
            }
        }
        let mut values = Arguments::new();
        for (argument, text) in self.arguments.iter().zip(texts) {
            let text = text?;
            let value = match &argument.kind {
                Kind::Text if text.chars().count() > NAME_MAX_CHARS => return None,
                Kind::Text | Kind::Enum { .. } => Value::from(text),
                Kind::Number { step } => Value::from(on_grid(text, *step)?),
            };
            values.insert(argument.name.clone(), value);
        }
        Some(values)
    }

    pub fn argument(&self, name: &str) -> Option<&Argument> {
        self.arguments.iter().find(|a| a.name == name)
    }
}

impl Argument {
    fn to_json(&self) -> Value {
        match &self.kind {
            Kind::Number { step } => json!({"name": self.name, "type": "number", "step": step}),
            Kind::Enum { values } => json!({"name": self.name, "type": "enum", "values": values}),
            Kind::Text => json!({"name": self.name, "type": "text"}),
        }
    }
}

fn parse_argument(raw: RawArgument) -> Result<Argument, String> {
    if !ARGUMENT_NAME.is_match(&raw.name) {
        return Err(format!("an argument needs a name of letters, digits and underscores, got {:?}", raw.name));
    }
    let kind = match raw.kind.as_str() {
        "number" => match raw.step {
            Some(step) if step > 0.0 && step.is_finite() => Kind::Number { step },
            _ => return Err(format!("argument {}: a number needs a positive step", raw.name)),
        },
        "enum" => {
            let values = raw.values.unwrap_or_default();
            let distinct: HashSet<&String> = values.iter().collect();
            if values.is_empty() || values.iter().any(String::is_empty) || distinct.len() != values.len() {
                return Err(format!("argument {}: an enum needs a list of distinct non-empty strings", raw.name));
            }
            Kind::Enum { values }
        }
        "text" => Kind::Text,
        other => return Err(format!("argument {}: type must be number, enum or text, got {other:?}", raw.name)),
    };
    Ok(Argument { name: raw.name, kind })
}

fn value_pattern(kind: &Kind) -> String {
    match kind {
        Kind::Number { .. } => NUMBER.to_string(),
        Kind::Enum { values } => {
            let mut longest_first: Vec<&String> = values.iter().collect();
            longest_first.sort_by_key(|v| std::cmp::Reverse(v.len()));
            longest_first.iter().map(|v| regex::escape(v)).collect::<Vec<_>>().join("|")
        }
        Kind::Text => NAME.to_string(),
    }
}

/// The number `text` writes, if it lies on `step`'s grid within `MAX_STEPS` steps of 0.
fn on_grid(text: &str, step: f64) -> Option<f64> {
    let value: f64 = text.replace(',', "").parse().ok()?;
    let steps = value / step;
    ((steps - steps.round()).abs() <= ON_GRID && steps.abs() <= MAX_STEPS).then_some(value)
}

/// A text's words: runs of letters and digits. Punctuation joined to a placeholder in a template
/// ("{company}'s", "${limit},") then splits the same way as in the prompt.
pub fn words(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty())
}

/// Each of a text's `words` with its count.
pub fn word_counts(text: &str) -> HashMap<&str, usize> {
    let mut counts = HashMap::new();
    for word in words(text) {
        *counts.entry(word).or_default() += 1;
    }
    counts
}

fn hex_sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// The templates of the mounted modules, one per route key, and the automaton over their
/// anchors. Immutable; the registry builds a new one when its modules change.
pub struct TemplateIndex {
    templates: Vec<Arc<PromptTemplate>>,
    anchors: Option<AhoCorasick>,
}

impl TemplateIndex {
    pub fn new(templates: impl IntoIterator<Item = Arc<PromptTemplate>>) -> TemplateIndex {
        let mut keys = HashSet::new();
        let templates: Vec<Arc<PromptTemplate>> =
            templates.into_iter().filter(|t| keys.insert(t.key.clone())).collect();
        let anchors = (!templates.is_empty()).then(|| {
            AhoCorasick::builder()
                .match_kind(MatchKind::Standard)
                .build(templates.iter().map(|t| t.anchor.as_str()))
                .expect("anchors are plain strings")
        });
        TemplateIndex { templates, anchors }
    }

    /// The most specific template a normalised prompt is an instance of, with the same response
    /// format, and its arguments. Most specific: the most literal text; then the smaller key.
    pub fn resolve(&self, normalized: &str, response_format: &str) -> Option<(&PromptTemplate, Arguments)> {
        self.candidates(normalized)
            .into_iter()
            .map(|index| &*self.templates[index])
            .filter(|t| t.response_format == response_format)
            .filter_map(|t| t.matches(normalized).map(|arguments| (t, arguments)))
            .max_by(|(a, _), (b, _)| a.literal_chars.cmp(&b.literal_chars).then_with(|| b.key.cmp(&a.key)))
    }

    /// The templates whose anchor occurs in the prompt: the only ones worth matching in full.
    fn candidates(&self, normalized: &str) -> Vec<usize> {
        let Some(anchors) = &self.anchors else { return Vec::new() };
        let mut found: Vec<usize> = anchors.find_overlapping_iter(normalized).map(|m| m.pattern().as_usize()).collect();
        found.sort_unstable();
        found.dedup();
        found
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Value {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/templates.json");
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    fn template(raw: &Value) -> PromptTemplate {
        PromptTemplate::parse(raw).unwrap_or_else(|e| panic!("{raw}: {e}"))
    }

    /// The cases scripts/test_kasc_template.py checks against the compile worker's matcher.
    #[test]
    fn the_shared_fixture_matches_as_the_compile_worker_does() {
        let fixture = fixture();
        for case in fixture["matches"].as_array().unwrap() {
            let template = template(&fixture["templates"][case["template"].as_str().unwrap()]);
            let found = template.matches(&normalize(case["prompt"].as_str().unwrap())).map(Value::Object);
            let expected = &case["values"];
            let same = match (&found, expected) {
                (None, Value::Null) => true,
                (Some(Value::Object(got)), Value::Object(want)) => {
                    got.len() == want.len()
                        && want.iter().all(|(k, v)| match (got.get(k), v) {
                            (Some(Value::Number(a)), Value::Number(b)) => a.as_f64() == b.as_f64(),
                            (Some(a), b) => a == b,
                            (None, _) => false,
                        })
                }
                _ => false,
            };
            assert!(same, "{}: got {found:?}, want {expected}", case["why"]);
        }
        for case in fixture["refused"].as_array().unwrap() {
            assert!(PromptTemplate::parse(&case["template"]).is_err(), "{} was accepted", case["why"]);
        }
    }

    #[test]
    fn a_template_route_key_depends_on_text_arguments_and_response_format() {
        let fixture = fixture();
        let raw = &fixture["templates"]["refunds"];
        let base = template(raw);
        assert!(base.key.starts_with(KEY_PREFIX));
        let mut spaced = raw.clone();
        spaced["template"] = json!(format!("  {}\n", raw["template"].as_str().unwrap().replace(". ", ".\n\n")));
        assert_eq!(template(&spaced).key, base.key, "the key is of the normalised text");
        let mut formatted = raw.clone();
        formatted["response_format"] = json!(r#"{"type":"json_object"}"#);
        assert_ne!(template(&formatted).key, base.key);
        let mut finer = raw.clone();
        finer["arguments"][2]["step"] = json!(0.01);
        assert_ne!(template(&finer).key, base.key);
    }

    fn refunds_for(company: &str, task: &str) -> Value {
        json!({"template": format!("You work for {{company}}'s team at {company}. {task} Reply REVIEW above ${{limit}}."),
               "arguments": [{"name": "company", "type": "text"}, {"name": "limit", "type": "number", "step": 1}]})
    }

    #[test]
    fn a_prompt_that_differs_in_one_word_nearly_matches_and_another_task_does_not() {
        let desk = PromptTemplate::parse(&json!({
            "template": "You work for {company}'s refunds desk. Reply REVIEW for refunds over ${limit}, else reply APPROVE.",
            "arguments": [{"name": "company", "type": "text"}, {"name": "limit", "type": "number", "step": 1}],
            "response_format": ""}))
        .unwrap();
        let share = |prompt: &str| desk.word_share(&word_counts(&normalize(prompt)));
        let instance = "You work for Acme's refunds desk. Reply REVIEW for refunds over $100, else reply APPROVE.";
        assert!(desk.matches(&normalize(instance)).is_some());
        assert_eq!(share(instance), 1.0);
        let returns = "You work for Globex's returns desk. Reply REVIEW for refunds over $250, else reply APPROVE.";
        assert!(desk.matches(&normalize(returns)).is_none());
        assert!(share(returns) >= 0.9, "{}", share(returns));
        assert!(share("You set the priority of support tickets. Reply P0, P1 or P2.") < 0.5);
    }

    #[test]
    fn the_index_matches_in_full_only_templates_whose_anchor_occurs() {
        // 1,000 tasks, each with its own literal sentence.
        let templates: Vec<Arc<PromptTemplate>> = (0..1000)
            .map(|i| {
                Arc::new(template(&refunds_for("HQ", &format!("You check refund requests of store number {i:04}."))))
            })
            .collect();
        let index = TemplateIndex::new(templates.clone());
        let prompt = normalize(
            "You work for Acme's team at HQ. You check refund requests of store number 0042. Reply REVIEW above $250.",
        );
        let candidates = index.candidates(&prompt);
        assert!(candidates.len() <= 2, "{} templates tried in full", candidates.len());
        let (found, arguments) = index.resolve(&prompt, "").unwrap();
        assert_eq!(found.key, templates[42].key);
        assert_eq!(arguments, *json!({"company": "Acme", "limit": 250.0}).as_object().unwrap());
        assert!(index.resolve(&prompt, r#"{"type":"json_object"}"#).is_none(), "another response format");
        assert!(index.resolve(&normalize("You check refund requests of store number 0042."), "").is_none());
    }

    /// `cargo test --release --bin kascd -- --ignored --nocapture resolving`: the cost of finding a
    /// prompt's template among 1,000 mounted ones, and of a prompt that matches none.
    #[test]
    #[ignore = "a measurement, not a check"]
    fn resolving_among_a_thousand_templates() {
        const ROUNDS: usize = 20_000;
        let started = std::time::Instant::now();
        let templates: Vec<Arc<PromptTemplate>> = (0..1000)
            .map(|i| {
                Arc::new(template(&refunds_for("HQ", &format!("You check refund requests of store number {i:04}."))))
            })
            .collect();
        let built = started.elapsed();
        let started = std::time::Instant::now();
        let index = TemplateIndex::new(templates);
        let indexed = started.elapsed();
        let hit = normalize("You work for Acme Corp's team at HQ. You check refund requests of store number 0042. Reply REVIEW above $250.");
        let miss =
            normalize(&"You answer questions about the store's opening hours and returns in a few words. ".repeat(12));
        for (what, prompt) in [("matching", &hit), ("matching none", &miss)] {
            let started = std::time::Instant::now();
            for _ in 0..ROUNDS {
                std::hint::black_box(index.resolve(std::hint::black_box(prompt), ""));
            }
            let per = started.elapsed().as_nanos() as f64 / ROUNDS as f64 / 1000.0;
            println!("{what}: {per:.2} us per prompt of {} bytes", prompt.len());
        }
        println!("parsing 1,000 templates: {built:?}; indexing them: {indexed:?}");
    }

    #[test]
    fn the_most_specific_template_wins() {
        let narrow = Arc::new(template(&json!({
            "template": "You work for {company}'s billing team. Reply REVIEW for refunds over ${limit}.",
            "arguments": [{"name": "company", "type": "text"}, {"name": "limit", "type": "number", "step": 1}]})));
        let broad = Arc::new(template(&json!({
            "template": "You work for {company}'s {team} team. Reply REVIEW for refunds over ${limit}.",
            "arguments": [{"name": "company", "type": "text"}, {"name": "team", "type": "text"},
                          {"name": "limit", "type": "number", "step": 1}]})));
        let index = TemplateIndex::new([broad.clone(), narrow.clone()]);
        let billing = normalize("You work for Acme's billing team. Reply REVIEW for refunds over $100.");
        assert_eq!(index.resolve(&billing, "").unwrap().0.key, narrow.key);
        let care = normalize("You work for Acme's care team. Reply REVIEW for refunds over $100.");
        assert_eq!(index.resolve(&care, "").unwrap().0.key, broad.key);
        assert!(TemplateIndex::new([]).resolve(&care, "").is_none());
    }
}
