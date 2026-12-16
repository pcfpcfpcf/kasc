//! The `.kasc` artifact: a SafeTensors file whose `__metadata__` carries `kasc.abi`,
//! `kasc.router` and `kasc.receipt`, and whose tensors hold a clipped-ReLU dense stack plus the
//! router's centroid and, unless the module has none, its Stage 2 gate. See docs/KASC_FORMAT.md
//! for the contract.
//!
//! Loading dequantises every weight to f32 once; a decision is then the Stage 2 gate (if any)
//! followed by the generic `h = clip(h W_i + b_i, 0, 1)` loop. Nothing here knows what a module
//! is for; whether it reads the request embedding at all is read off its weights.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use half::f16;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::reply::ReplyFormat;
use crate::template::{Kind, PromptTemplate};

pub const FORMAT_VERSION: &str = "kasc/0";
const SUPPORTED_RUNNER: &str = "clipped_relu_mlp";
const METADATA_SECTIONS: [&str; 3] = ["kasc.abi", "kasc.router", "kasc.receipt"];
const INPUT_SCALE: &str = "input_scale";
const INPUT_SHIFT: &str = "input_shift";

#[derive(Debug)]
pub enum KascError {
    Io(PathBuf, std::io::Error),
    Format(String),
}

impl std::fmt::Display for KascError {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            KascError::Io(path, e) => write!(f, "cannot read {}: {e}", path.display()),
            KascError::Format(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for KascError {}

fn format_error(msg: impl Into<String>) -> KascError {
    KascError::Format(msg.into())
}

/// `kasc.abi`: what the module consumes and produces. Unknown keys are kept in `Kasc::sections`.
#[derive(Debug, Clone, Deserialize)]
pub struct Abi {
    pub format: String,
    pub runner: String,
    pub num_layers: usize,
    pub embedder: EmbedderSpec,
    pub output_columns: Vec<String>,
    pub decision_columns: usize,
    pub abstain_index: usize,
    pub decide_min: f32,
    pub storage: String,
    /// Stage 0 key (see `router::route_key`); absent when the module owns no fixed prompt or is
    /// a template module, whose key comes from its template.
    pub route_key: Option<String>,
    /// The template of the prompts this module serves (docs/V2_PROPOSAL.md 8.1); parsed at load.
    #[serde(default)]
    pub prompt_template: Option<Value>,
    #[serde(default)]
    pub input_schema: InputSchema,
    /// Which requests may reach the module; v0.1.0 files have none and are `route`.
    #[serde(default)]
    pub scope: Scope,
    /// The mode the module is born in; `state.json` beside the file overrides it once kascd
    /// has evidence. v0.1.0 files have none and are `active`.
    #[serde(default)]
    pub mode: Mode,
    /// Upstream replies whose miss counts as a critical error (e.g. a missed `P0_PAGE`).
    #[serde(default)]
    pub critical_outputs: Vec<String>,
    /// How an upstream reply's answer is read to compare with this module (`src/reply.rs`).
    #[serde(default)]
    pub reply_format: ReplyFormat,
}

/// `route`: only requests whose `route_key` equals the module's. `global`: any request, for
/// modules written as multi-task routers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Scope {
    #[default]
    Route,
    Global,
}

/// `active` answers requests; `shadow` only runs beside the upstream to earn promotion.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    #[default]
    Active,
    Shadow,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EmbedderSpec {
    pub name: String,
    pub dim: usize,
    pub pooling: String,
    pub normalize: bool,
}

/// Request fields, then prompt arguments, that fill `x` after the embedding columns, in column order.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct InputSchema {
    /// Key holding the text when the user message is a JSON object; otherwise the whole message is the text.
    pub text_field: Option<String>,
    #[serde(default)]
    pub fields: Vec<FieldSpec>,
    /// Number and enum arguments of the module's prompt template, read from the matched prompt.
    #[serde(default)]
    pub arguments: Vec<FieldSpec>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FieldSpec {
    pub name: String,
    #[serde(flatten)]
    pub encoding: Encoding,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "encoding", rename_all = "snake_case")]
pub enum Encoding {
    /// A string that must be one of `values`; fills `values.len()` columns.
    OneHot { values: Vec<String> },
    /// A JSON number; fills one column, unscaled (scaling lives in `input_scale`).
    Number,
}

impl Encoding {
    pub fn width(&self) -> usize {
        match self {
            Encoding::OneHot { values } => values.len(),
            Encoding::Number => 1,
        }
    }
}

/// Dense layer, row-major (rows = inputs, cols = outputs), dequantised to f32.
pub struct Layer {
    pub rows: usize,
    pub cols: usize,
    weights: Vec<f32>,
    bias: Vec<f32>,
}

/// One tensor as stored on disk, for `kascd inspect`.
pub struct TensorSummary {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
}

/// A loaded module: parsed ABI plus everything the hot path needs, already in f32.
pub struct Kasc {
    pub name: String,
    pub file_bytes: usize,
    /// Hex sha256 of the whole file: ties `state.json` evidence and archive receipts to these bytes.
    pub sha256: String,
    pub abi: Abi,
    /// Raw `kasc.abi`, `kasc.router`, `kasc.receipt` JSON.
    pub sections: BTreeMap<String, Value>,
    pub tensors: Vec<TensorSummary>,
    /// Stage 1 centroid over the embedding columns only.
    pub centroid: Vec<f32>,
    /// The prompt template a template module serves; `None` for a prompt-route or global module.
    pub template: Option<Arc<PromptTemplate>>,
    input_scale: Vec<f32>,
    input_shift: Vec<f32>,
    layers: Vec<Layer>,
    gate: Option<Gate>,
    reads_embedding: bool,
}

/// Stage 2: the module answers only where `u.x - tau > 0`. A recompiled module has none; its
/// ABSTAIN column turns away what it must not answer.
struct Gate {
    u: Vec<f32>,
    tau: f32,
}

/// Outcome of one forward pass. `confidence` is the winning decision column, in [0, 1].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Verdict {
    Answer {
        column: usize,
        confidence: f32,
    },
    /// Stage 2 gate closed: the input is outside the module's domain.
    OutOfDomain,
    /// Gate open (or none), but no decision column reached `decide_min` or the module chose ABSTAIN.
    LowMargin,
}

fn to_f32(st: &SafeTensors, name: &str) -> Result<(Vec<usize>, Vec<f32>), KascError> {
    let view = st.tensor(name).map_err(|e| format_error(format!("tensor {name}: {e}")))?;
    let bytes = view.data();
    let values = match view.dtype() {
        Dtype::F32 => bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
        Dtype::F16 => bytes.as_chunks::<2>().0.iter().map(|c| f16::from_le_bytes(*c).to_f32()).collect(),
        Dtype::I8 => bytes.iter().map(|&b| b as i8 as f32).collect(),
        other => return Err(format_error(format!("tensor {name}: expected F32, F16 or I8, got {other:?}"))),
    };
    Ok((view.shape().to_vec(), values))
}

/// Weight `w{i}` as f32; INT8 weights are multiplied by their per-output-column `w{i}.scale`.
fn load_layer(st: &SafeTensors, index: usize) -> Result<Layer, KascError> {
    let name = format!("w{index}");
    let (shape, mut weights) = to_f32(st, &name)?;
    let [rows, cols] = shape[..] else {
        return Err(format_error(format!("{name}: expected a 2-D weight, got shape {shape:?}")));
    };
    let quantised = st.tensor(&name).map(|v| v.dtype() == Dtype::I8).unwrap_or(false);
    if quantised {
        let (_, scale) = to_f32(st, &format!("{name}.scale"))?;
        if scale.len() != cols {
            return Err(format_error(format!("{name}.scale: expected {cols} column scales, got {}", scale.len())));
        }
        for (i, value) in weights.iter_mut().enumerate() {
            *value *= scale[i % cols];
        }
    }
    let (_, bias) = to_f32(st, &format!("b{index}"))?;
    if bias.len() != cols {
        return Err(format_error(format!("b{index}: expected {cols} values, got {}", bias.len())));
    }
    Ok(Layer { rows, cols, weights, bias })
}

fn read_sections(bytes: &[u8]) -> Result<BTreeMap<String, Value>, KascError> {
    let (_, metadata) = SafeTensors::read_metadata(bytes).map_err(|e| format_error(format!("header: {e}")))?;
    let raw = metadata.metadata().as_ref().ok_or_else(|| format_error("no __metadata__; expected kasc.abi"))?;
    let mut sections = BTreeMap::new();
    for key in METADATA_SECTIONS {
        let text = raw.get(key).ok_or_else(|| format_error(format!("__metadata__ has no {key}")))?;
        let json = serde_json::from_str(text).map_err(|e| format_error(format!("{key}: {e}")))?;
        sections.insert(key.to_string(), json);
    }
    Ok(sections)
}

fn router_tensor_name<'a>(router: &'a Value, stage: &str, key: &str) -> Result<&'a str, KascError> {
    router[stage][key].as_str().ok_or_else(|| format_error(format!("kasc.router: missing {stage}.{key}")))
}

fn check_abi(abi: &Abi) -> Result<(), KascError> {
    if abi.format != FORMAT_VERSION {
        return Err(format_error(format!("kasc.abi.format: expected {FORMAT_VERSION}, got {}", abi.format)));
    }
    if abi.runner != SUPPORTED_RUNNER {
        return Err(format_error(format!("kasc.abi.runner: expected {SUPPORTED_RUNNER}, got {}", abi.runner)));
    }
    if abi.decision_columns > abi.output_columns.len() || abi.abstain_index >= abi.decision_columns {
        return Err(format_error(format!(
            "kasc.abi: need abstain_index < decision_columns <= {} output columns",
            abi.output_columns.len()
        )));
    }
    Ok(())
}

/// Reads and validates one `.kasc` file. The module name is the file name without `.kasc`.
pub fn load_kasc(path: &Path) -> Result<Kasc, KascError> {
    let bytes = std::fs::read(path).map_err(|e| KascError::Io(path.into(), e))?;
    let sections = read_sections(&bytes)?;
    let abi: Abi =
        serde_json::from_value(sections["kasc.abi"].clone()).map_err(|e| format_error(format!("kasc.abi: {e}")))?;
    check_abi(&abi)?;
    let st = SafeTensors::deserialize(&bytes).map_err(|e| format_error(format!("{}: {e}", path.display())))?;

    let layers = (0..abi.num_layers).map(|i| load_layer(&st, i)).collect::<Result<Vec<_>, _>>()?;
    let router = &sections["kasc.router"];
    let gate = match router.get("stage2") {
        None | Some(Value::Null) => None,
        Some(_) => {
            let (_, u) = to_f32(&st, router_tensor_name(router, "stage2", "u")?)?;
            let (_, tau) = to_f32(&st, router_tensor_name(router, "stage2", "tau")?)?;
            let [tau] = tau[..] else { return Err(format_error("router tau must be one value")) };
            Some(Gate { u, tau })
        }
    };
    let (_, centroid) = to_f32(&st, router_tensor_name(router, "stage1", "centroid")?)?;
    let (_, input_scale) = to_f32(&st, INPUT_SCALE)?;
    let (_, input_shift) = to_f32(&st, INPUT_SHIFT)?;

    let template = check_template(&abi)?;
    let width = input_scale.len();
    let schema = &abi.input_schema;
    let schema_width =
        abi.embedder.dim + schema.fields.iter().chain(&schema.arguments).map(|f| f.encoding.width()).sum::<usize>();
    if schema_width != width {
        return Err(format_error(format!(
            "input width {width} != embedder dim {} + input_schema columns {}",
            abi.embedder.dim,
            schema_width - abi.embedder.dim
        )));
    }
    let gate_width = gate.as_ref().map_or(width, |g| g.u.len());
    let widths_agree = [gate_width, input_shift.len(), centroid.len(), layers.first().map_or(0, |l| l.rows)]
        .iter()
        .all(|&w| w == width);
    if !widths_agree {
        return Err(format_error("router u, centroid, input_scale/shift and w0 must share the input width"));
    }
    if layers.windows(2).any(|pair| pair[0].cols != pair[1].rows) {
        return Err(format_error("consecutive layers disagree on their shared width"));
    }
    if layers.last().map_or(0, |l| l.cols) != abi.output_columns.len() {
        return Err(format_error("last layer width != kasc.abi.output_columns"));
    }

    let reads_embedding = embedding_is_read(abi.embedder.dim, gate.as_ref(), &layers[0]);
    let mut tensors: Vec<TensorSummary> = st
        .tensors()
        .into_iter()
        .map(|(name, view)| TensorSummary { name, dtype: format!("{:?}", view.dtype()), shape: view.shape().to_vec() })
        .collect();
    tensors.sort_by(|a, b| a.name.cmp(&b.name));
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default().trim_end_matches(".kasc").to_string();
    Ok(Kasc {
        name,
        file_bytes: bytes.len(),
        sha256: Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect(),
        centroid: centroid[..abi.embedder.dim].to_vec(),
        template,
        abi,
        sections,
        tensors,
        input_scale,
        input_shift,
        layers,
        gate,
        reads_embedding,
    })
}

/// A template module's parsed template. Its route key comes from the template, and every argument
/// column must be a number or enum argument of it, of the same type; only a template module
/// reads arguments.
fn check_template(abi: &Abi) -> Result<Option<Arc<PromptTemplate>>, KascError> {
    let template = match &abi.prompt_template {
        None => None,
        Some(raw) => Some(Arc::new(
            PromptTemplate::parse(raw).map_err(|e| format_error(format!("kasc.abi.prompt_template: {e}")))?,
        )),
    };
    if template.is_some() && abi.route_key.is_some() {
        return Err(format_error(
            "kasc.abi: a template module's route key comes from its prompt_template; drop route_key",
        ));
    }
    for column in &abi.input_schema.arguments {
        let argument = template.as_ref().and_then(|t| t.argument(&column.name)).ok_or_else(|| {
            format_error(format!(
                "input_schema argument {:?} is not an argument of the module's prompt_template",
                column.name
            ))
        })?;
        let fits = match (&column.encoding, &argument.kind) {
            (Encoding::Number, Kind::Number { .. }) => true,
            (Encoding::OneHot { values }, Kind::Enum { values: declared }) => values == declared,
            _ => false,
        };
        if !fits {
            return Err(format_error(format!(
                "input_schema argument {:?} must be a number read as `number` or an enum read `one_hot` over its values",
                column.name
            )));
        }
    }
    Ok(template)
}

/// Whether an embedding column can change a decision: through a non-zero gate weight or a
/// non-zero row of the first layer. A decision table's are all zero, so it decides from its
/// fields alone.
fn embedding_is_read(dim: usize, gate: Option<&Gate>, first: &Layer) -> bool {
    let nonzero = |values: &[f32]| values.iter().any(|&v| v != 0.0);
    gate.is_some_and(|gate| nonzero(&gate.u[..dim])) || nonzero(&first.weights[..dim * first.cols])
}

impl Kasc {
    /// The route this module serves: its template's key, else `kasc.abi.route_key`.
    pub fn route_key(&self) -> Option<&str> {
        self.template.as_ref().map(|t| t.key.as_str()).or(self.abi.route_key.as_deref())
    }

    pub fn input_width(&self) -> usize {
        self.input_scale.len()
    }

    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    /// False when no embedding column can change a decision; the router then passes zeros.
    pub fn reads_embedding(&self) -> bool {
        self.reads_embedding
    }

    /// Stage 2: `u.x - tau > 0`, or always for a module without a gate.
    pub fn gate_open(&self, x: &[f32]) -> bool {
        self.gate.as_ref().is_none_or(|gate| dot(&gate.u, x) - gate.tau > 0.0)
    }

    /// Stage 2 gate, then the generic dense loop over the decision columns.
    pub fn decide(&self, x: &[f32]) -> Verdict {
        if !self.gate_open(x) {
            return Verdict::OutOfDomain;
        }
        let out = self.run_kasc(x);
        let (column, confidence) = out[..self.abi.decision_columns]
            .iter()
            .enumerate()
            .fold((0, f32::MIN), |best, (i, &v)| if v > best.1 { (i, v) } else { best });
        if confidence < self.abi.decide_min || column == self.abi.abstain_index {
            return Verdict::LowMargin;
        }
        Verdict::Answer { column, confidence }
    }

    /// `h = clip(h W_i + b_i, 0, 1)` over every layer; returns all output columns.
    fn run_kasc(&self, x: &[f32]) -> Vec<f32> {
        let mut h: Vec<f32> =
            x.iter().zip(&self.input_scale).zip(&self.input_shift).map(|((v, s), b)| v * s + b).collect();
        for layer in &self.layers {
            let mut next = layer.bias.clone();
            for (row, &hv) in h.iter().enumerate() {
                if hv == 0.0 {
                    continue;
                }
                let weights = &layer.weights[row * layer.cols..(row + 1) * layer.cols];
                for (acc, &wv) in next.iter_mut().zip(weights) {
                    *acc += hv * wv;
                }
            }
            for v in next.iter_mut() {
                *v = v.clamp(0.0, 1.0);
            }
            h = next;
        }
        h
    }
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use safetensors::tensor::TensorView;
    use serde_json::json;

    /// A 2-input module: embedding dim 1 plus one `number` field. One INT8 layer computes
    /// [A, B, ABSTAIN] = [x0 - 0.3, x1, 0]; the gate opens when the embedding x0 exceeds 0.5.
    /// `EMBEDDING_ROW` is w0's row for x0, in INT8.
    pub fn write_tiny_kasc(dir: &Path, name: &str) -> PathBuf {
        write_tiny_kasc_with(dir, name, json!({}))
    }

    /// The tiny module with `abi_fields` set over its default ABI (`null` removes a field).
    pub fn write_tiny_kasc_with(dir: &Path, name: &str, abi_fields: Value) -> PathBuf {
        write_kasc(dir, name, 1, abi_fields)
    }

    fn write_kasc_with_embed_dim(dir: &Path, name: &str, embed_dim: usize) -> PathBuf {
        write_kasc(dir, name, embed_dim, json!({}))
    }

    /// The tiny module without a Stage 2 gate, as the compiler writes a recompiled module.
    pub fn write_gateless_tiny_kasc(dir: &Path, name: &str) -> PathBuf {
        write_kasc_routed(dir, name, 1, json!({}), gateless_router(), json!({}), EMBEDDING_ROW)
    }

    /// The gateless tiny module with w0's embedding row zeroed, as a decision table is written:
    /// [A, B, ABSTAIN] = [-0.3, x1, 0], whatever the embedding.
    pub fn write_fields_only_tiny_kasc(dir: &Path, name: &str, abi_fields: Value) -> PathBuf {
        write_kasc_routed(dir, name, 1, abi_fields, gateless_router(), json!({}), [0; 3])
    }

    /// The tiny module with `abi_fields` and the receipt the compiler writes, e.g.
    /// `{"route_traces_seen": 40, "round": 1}`.
    pub fn write_compiled_tiny_kasc(dir: &Path, name: &str, abi_fields: Value, receipt: Value) -> PathBuf {
        write_kasc_routed(dir, name, 1, abi_fields, gated_router(), receipt, EMBEDDING_ROW)
    }

    const EMBEDDING_ROW: [i8; 3] = [2, 0, 0];

    fn gated_router() -> Value {
        json!({"stage1": {"centroid": "c"}, "stage2": {"u": "u", "tau": "tau"}})
    }

    fn gateless_router() -> Value {
        json!({"stage1": {"centroid": "c"}})
    }

    fn write_kasc(dir: &Path, name: &str, embed_dim: usize, abi_fields: Value) -> PathBuf {
        write_kasc_routed(dir, name, embed_dim, abi_fields, gated_router(), json!({}), EMBEDDING_ROW)
    }

    fn write_kasc_routed(
        dir: &Path,
        name: &str,
        embed_dim: usize,
        abi_fields: Value,
        router: Value,
        receipt: Value,
        embedding_row: [i8; 3],
    ) -> PathBuf {
        let abi = json!({"embedder": {"name": "test", "dim": embed_dim, "pooling": "cls", "normalize": true}});
        // w0 = [embedding_row, [0, 2, 0]] in INT8 with column scales [0.5, 0.5, 1].
        let w0: Vec<[i8; 3]> = vec![embedding_row, [0, 2, 0]];
        write_module(
            dir,
            name,
            with_fields(with_fields(base_abi(), abi), abi_fields),
            router,
            receipt,
            &w0,
            [-0.3, 0.0, 0.0],
        )
    }

    /// The prompt template of `write_template_tiny_kasc`: a company name and the limit on `n`.
    pub fn tiny_template() -> Value {
        json!({"template": "You work for {company}'s team. Reply B when n is over {limit} units, else reply A.",
               "arguments": [{"name": "company", "type": "text"}, {"name": "limit", "type": "number", "step": 0.1}]})
    }

    /// The instance of `tiny_template` for one deployment.
    pub fn tiny_prompt(company: &str, limit: &str) -> String {
        format!("You work for {company}'s team. Reply B when n is over {limit} units, else reply A.")
    }

    /// A template module over `tiny_template`, as the compiler writes one from a decision table:
    /// no gate, no embedding read, the field `n` and the prompt argument `limit` as inputs.
    /// [A, B, ABSTAIN] = [0.6 - n + limit, n - limit, 0], so B wins once `n` passes the
    /// deployment's own limit. `abi_fields` are set over its ABI as in `write_tiny_kasc_with`.
    pub fn write_template_tiny_kasc(dir: &Path, name: &str, abi_fields: Value) -> PathBuf {
        let abi = json!({"route_key": null, "prompt_template": tiny_template(),
                         "input_schema": {"fields": [{"name": "n", "encoding": "number"}],
                                          "arguments": [{"name": "limit", "encoding": "number"}]}});
        let w0: Vec<[i8; 3]> = vec![[0, 0, 0], [-2, 2, 0], [2, -2, 0]];
        write_module(
            dir,
            name,
            with_fields(with_fields(base_abi(), abi), abi_fields),
            gateless_router(),
            json!({}),
            &w0,
            [0.6, 0.0, 0.0],
        )
    }

    fn base_abi() -> Value {
        json!({
            "format": FORMAT_VERSION, "runner": SUPPORTED_RUNNER, "num_layers": 1,
            "embedder": {"name": "test", "dim": 1, "pooling": "cls", "normalize": true},
            "output_columns": ["A", "B", "ABSTAIN"], "decision_columns": 3, "abstain_index": 2,
            "decide_min": 0.5, "storage": "int8", "route_key": "sha256:test",
            "input_schema": {"fields": [{"name": "n", "encoding": "number"}]},
        })
    }

    /// `abi` with `fields` set over it; a `null` value removes the key.
    fn with_fields(mut abi: Value, fields: Value) -> Value {
        for (key, value) in fields.as_object().unwrap() {
            match value {
                Value::Null => abi.as_object_mut().unwrap().remove(key),
                _ => abi.as_object_mut().unwrap().insert(key.clone(), value.clone()),
            };
        }
        abi
    }

    /// One INT8 layer `w0` (one row per input, column scales [0.5, 0.5, 1]) and bias `b0` over
    /// [A, B, ABSTAIN]; the gate (when `router` has one) opens where the embedding x0 exceeds 0.5.
    fn write_module(
        dir: &Path,
        name: &str,
        abi: Value,
        router: Value,
        receipt: Value,
        w0: &[[i8; 3]],
        b0: [f32; 3],
    ) -> PathBuf {
        let width = w0.len();
        let f32s = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let unit = |first: f32| f32s(&(0..width).map(|i| if i == 0 { first } else { 0.0 }).collect::<Vec<_>>());
        let tensors = [
            ("w0", Dtype::I8, vec![width, 3], w0.iter().flatten().map(|&v| v as u8).collect()),
            ("w0.scale", Dtype::F32, vec![3], f32s(&[0.5, 0.5, 1.0])),
            ("b0", Dtype::F32, vec![3], f32s(&b0)),
            ("input_scale", Dtype::F32, vec![width], f32s(&vec![1.0; width])),
            ("input_shift", Dtype::F32, vec![width], f32s(&vec![0.0; width])),
            ("c", Dtype::F32, vec![1, width], unit(1.0)),
            ("u", Dtype::F32, vec![1, width], unit(1.0)),
            ("tau", Dtype::F32, vec![1], f32s(&[0.5])),
        ];
        let gated = router.get("stage2").is_some();
        let views: Vec<(&str, TensorView)> = tensors
            .iter()
            .filter(|(n, ..)| gated || !["u", "tau"].contains(n))
            .map(|(n, d, s, b)| (*n, TensorView::new(*d, s.clone(), b).unwrap()))
            .collect();
        let metadata = std::collections::HashMap::from([
            ("kasc.abi".to_string(), abi.to_string()),
            ("kasc.router".to_string(), router.to_string()),
            ("kasc.receipt".to_string(), receipt.to_string()),
        ]);
        let path = dir.join(format!("{name}.kasc"));
        safetensors::serialize_to_file(views, Some(metadata), &path).unwrap();
        path
    }

    pub fn scratch_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("kascd-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn int8_weights_are_dequantised_and_gate_and_margin_apply() {
        let dir = scratch_dir("kasc");
        let module = load_kasc(&write_tiny_kasc(&dir, "tiny")).unwrap();
        assert_eq!(module.name, "tiny");
        assert_eq!(module.input_width(), 2);
        let answer = |x: &[f32]| match module.decide(x) {
            Verdict::Answer { column, confidence } => Some((column, (confidence * 100.0).round() / 100.0)),
            _ => None,
        };
        assert_eq!(answer(&[0.9, 0.2]), Some((0, 0.6)));
        assert_eq!(answer(&[0.6, 0.8]), Some((1, 0.8)));
        assert_eq!(module.decide(&[0.6, 0.1]), Verdict::LowMargin);
        assert_eq!(module.decide(&[0.4, 0.9]), Verdict::OutOfDomain);
    }

    #[test]
    fn a_module_without_a_gate_answers_where_the_gate_would_close() {
        let dir = scratch_dir("kasc-gateless");
        let gated = load_kasc(&write_tiny_kasc(&dir, "gated")).unwrap();
        let gateless = load_kasc(&write_gateless_tiny_kasc(&dir, "gateless")).unwrap();
        // x0 = 0.4 closes the tiny module's gate; column B = x1 = 0.9 clears decide_min.
        assert_eq!(gated.decide(&[0.4, 0.9]), Verdict::OutOfDomain);
        assert!(matches!(gateless.decide(&[0.4, 0.9]), Verdict::Answer { column: 1, .. }));
        assert_eq!(gateless.decide(&[0.4, 0.1]), Verdict::LowMargin);
        assert!(!gateless.tensors.iter().any(|t| t.name == "u"), "no gate tensors are needed");
    }

    #[test]
    fn a_module_reads_the_embedding_through_its_gate_or_its_first_layer() {
        let dir = scratch_dir("kasc-reads");
        assert!(load_kasc(&write_tiny_kasc(&dir, "both")).unwrap().reads_embedding());
        assert!(load_kasc(&write_gateless_tiny_kasc(&dir, "layer")).unwrap().reads_embedding());
        let gate_only = write_kasc_routed(&dir, "gate", 1, json!({}), gated_router(), json!({}), [0; 3]);
        assert!(load_kasc(&gate_only).unwrap().reads_embedding());
        let fields_only = load_kasc(&write_fields_only_tiny_kasc(&dir, "fields", json!({}))).unwrap();
        assert!(!fields_only.reads_embedding());
        // Its answer is the same whatever the embedding holds.
        assert_eq!(fields_only.decide(&[0.0, 0.8]), fields_only.decide(&[0.9, 0.8]));
        assert!(matches!(fields_only.decide(&[0.0, 0.8]), Verdict::Answer { column: 1, .. }));
    }

    #[test]
    fn v0_files_are_route_scoped_and_active() {
        let dir = scratch_dir("kasc-v0");
        let path = write_tiny_kasc(&dir, "v0");
        let module = load_kasc(&path).unwrap();
        assert_eq!((module.abi.scope, module.abi.mode), (Scope::Route, Mode::Active));
        assert!(module.abi.critical_outputs.is_empty());
        let digest: String = Sha256::digest(std::fs::read(&path).unwrap()).iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(module.sha256, digest);

        let v1 = json!({"scope": "global", "mode": "shadow", "critical_outputs": ["A"]});
        let module = load_kasc(&write_tiny_kasc_with(&dir, "v1", v1)).unwrap();
        assert_eq!((module.abi.scope, module.abi.mode), (Scope::Global, Mode::Shadow));
        assert_eq!(module.abi.critical_outputs, ["A"]);
        let unknown = load_kasc(&write_tiny_kasc_with(&dir, "bad", json!({"scope": "everywhere"})));
        assert!(unknown.is_err());
    }

    #[test]
    fn a_template_module_takes_its_route_key_from_its_template_and_reads_its_arguments() {
        let dir = scratch_dir("kasc-template");
        let module = load_kasc(&write_template_tiny_kasc(&dir, "tasks", json!({}))).unwrap();
        let key = module.route_key().unwrap();
        assert!(key.starts_with(crate::template::KEY_PREFIX), "{key}");
        assert_eq!(key, module.template.as_ref().unwrap().key);
        assert!(!module.reads_embedding());
        assert_eq!(module.input_width(), 3);
        // x = [embedding, n, limit]: the same n answers A or B by the deployment's limit.
        assert!(matches!(module.decide(&[0.0, 0.8, 0.2]), Verdict::Answer { column: 1, .. }));
        assert!(matches!(module.decide(&[0.0, 0.8, 0.9]), Verdict::Answer { column: 0, .. }));
        let prompt_route = load_kasc(&write_tiny_kasc(&dir, "prompt")).unwrap();
        assert_eq!(prompt_route.route_key(), Some("sha256:test"));
        assert!(prompt_route.template.is_none());
    }

    #[test]
    fn argument_columns_must_be_number_or_enum_arguments_of_the_template() {
        let dir = scratch_dir("kasc-template-refused");
        let refused = |name: &str, abi: Value, fragment: &str| {
            let error = load_kasc(&write_template_tiny_kasc(&dir, name, abi)).err().expect(name).to_string();
            assert!(error.contains(fragment), "{name}: {error}");
        };
        refused("keyed", json!({"route_key": "sha256:test"}), "route key comes from its prompt_template");
        let read = |column: Value| json!({"input_schema": {"fields": [{"name": "n", "encoding": "number"}], "arguments": [column]}});
        refused("unknown", read(json!({"name": "cap", "encoding": "number"})), "not an argument");
        refused("text", read(json!({"name": "company", "encoding": "number"})), "must be a number");
        refused("untemplated", json!({"prompt_template": null, "route_key": "sha256:test"}), "not an argument");
        let mut broken = tiny_template();
        broken["template"] = json!("Reply B over {limit}, else {company}.");
        refused("short", json!({"prompt_template": broken}), "at least 16");
    }

    #[test]
    fn mismatched_schema_width_is_rejected() {
        let dir = scratch_dir("kasc-width");
        let path = write_kasc_with_embed_dim(&dir, "wide", 2);
        let error = load_kasc(&path).err().expect("width mismatch must fail");
        assert!(error.to_string().contains("input width 2 != embedder dim 2"), "{error}");
    }
}
