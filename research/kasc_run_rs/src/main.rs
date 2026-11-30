//! Gate 6: run a .kasc artifact with zero Python and check decision parity with Python.
//!
//! Loads the SafeTensors artifact, reads `kasc.abi` and `kasc.router` from `__metadata__`,
//! dequantises per-channel INT8 weights with their FP16 column scales, then for every input:
//! Stage 2 gate (`u.x - tau > 0`, else ABSTAIN) followed by the generic `run_kasc` loop
//! `h = clip(h W_i + b_i, 0, 1)`. Decisions must match the Python reloaded-INT8 decisions
//! stored in the eval file exactly; then single-request latency is benchmarked.
//!
//! Usage: kasc_run <artifact.kasc> <eval_inputs.bin>

use std::time::Instant;

use half::f16;
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;

const EVAL_MAGIC: &[u8; 8] = b"KASCEVAL";
const BENCH_RUNS: usize = 10_000;
const WARMUP_RUNS: usize = 1_000;

#[derive(Debug)]
enum KascError {
    Io(String, std::io::Error),
    Format(String),
}

impl std::fmt::Display for KascError {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            KascError::Io(path, e) => write!(f, "cannot read {path}: {e}"),
            KascError::Format(msg) => write!(f, "{msg}"),
        }
    }
}

fn format_error(msg: impl Into<String>) -> KascError {
    KascError::Format(msg.into())
}

/// Dense layer stored row-major as (rows = inputs, cols = outputs), dequantised to f32.
struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

struct Module {
    input_scale: Vec<f32>,
    input_shift: Vec<f32>,
    layers: Vec<(Matrix, Vec<f32>)>,
    router_u: Vec<f32>,
    router_tau: f32,
    decision_columns: usize,
    abstain_index: usize,
    decide_min: f32,
}

fn to_f32(st: &SafeTensors, name: &str) -> Result<(Vec<usize>, Vec<f32>), KascError> {
    let view = st.tensor(name).map_err(|e| format_error(format!("tensor {name}: {e}")))?;
    let bytes = view.data();
    let values: Vec<f32> = match view.dtype() {
        Dtype::F32 => bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        Dtype::F16 => bytes.chunks_exact(2).map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        Dtype::I8 => bytes.iter().map(|&b| b as i8 as f32).collect(),
        other => return Err(format_error(format!("tensor {name}: expected F32, F16 or I8, got {other:?}"))),
    };
    Ok((view.shape().to_vec(), values))
}

/// Weight `w{i}` as f32; INT8 weights are multiplied by their per-output-column `w{i}.scale`.
fn load_weight(st: &SafeTensors, name: &str) -> Result<Matrix, KascError> {
    let (shape, mut data) = to_f32(st, name)?;
    if shape.len() != 2 {
        return Err(format_error(format!("{name}: expected a 2-D weight, got shape {shape:?}")));
    }
    let (rows, cols) = (shape[0], shape[1]);
    let quantised = st.tensor(name).map(|v| v.dtype() == Dtype::I8).unwrap_or(false);
    if quantised {
        let (_, scale) = to_f32(st, &format!("{name}.scale"))?;
        if scale.len() != cols {
            return Err(format_error(format!("{name}.scale: expected {cols} column scales, got {}", scale.len())));
        }
        for (i, value) in data.iter_mut().enumerate() {
            *value *= scale[i % cols];
        }
    }
    Ok(Matrix { rows, cols, data })
}

fn metadata_json(st_bytes: &[u8], key: &str) -> Result<Value, KascError> {
    let (_, metadata) = SafeTensors::read_metadata(st_bytes).map_err(|e| format_error(format!("header: {e}")))?;
    let raw = metadata
        .metadata()
        .as_ref()
        .and_then(|m| m.get(key))
        .ok_or_else(|| format_error(format!("__metadata__ has no {key}")))?;
    serde_json::from_str(raw).map_err(|e| format_error(format!("{key}: {e}")))
}

fn field_usize(json: &Value, key: &str) -> Result<usize, KascError> {
    json[key].as_u64().map(|v| v as usize).ok_or_else(|| format_error(format!("kasc.abi: missing integer {key}")))
}

fn load_module(path: &str) -> Result<Module, KascError> {
    let bytes = std::fs::read(path).map_err(|e| KascError::Io(path.into(), e))?;
    let abi = metadata_json(&bytes, "kasc.abi")?;
    let router = metadata_json(&bytes, "kasc.router")?;
    let st = SafeTensors::deserialize(&bytes).map_err(|e| format_error(format!("{path}: {e}")))?;

    let num_layers = field_usize(&abi, "num_layers")?;
    let mut layers = Vec::with_capacity(num_layers);
    for i in 0..num_layers {
        let weight = load_weight(&st, &format!("w{i}"))?;
        let (_, bias) = to_f32(&st, &format!("b{i}"))?;
        if bias.len() != weight.cols {
            return Err(format_error(format!("b{i}: expected {} values, got {}", weight.cols, bias.len())));
        }
        layers.push((weight, bias));
    }
    let u_name = router["stage2"]["u"].as_str().ok_or_else(|| format_error("kasc.router: missing stage2.u"))?;
    let tau_name = router["stage2"]["tau"].as_str().ok_or_else(|| format_error("kasc.router: missing stage2.tau"))?;
    let (_, router_u) = to_f32(&st, u_name)?;
    let (_, tau) = to_f32(&st, tau_name)?;
    let (_, input_scale) = to_f32(&st, "input_scale")?;
    let (_, input_shift) = to_f32(&st, "input_shift")?;
    if router_u.len() != input_scale.len() || layers[0].0.rows != input_scale.len() {
        return Err(format_error("router_u, input_scale and w0 disagree on the input width"));
    }
    Ok(Module {
        input_scale,
        input_shift,
        layers,
        router_u,
        router_tau: tau[0],
        decision_columns: field_usize(&abi, "decision_columns")?,
        abstain_index: field_usize(&abi, "abstain_index")?,
        decide_min: abi["decide_min"].as_f64().ok_or_else(|| format_error("kasc.abi: missing decide_min"))? as f32,
    })
}

/// Stage 2 gate g(x) = max(0, u.x - tau): the module only answers when g(x) > 0.
fn gate_open(module: &Module, x: &[f32]) -> bool {
    module.router_u.iter().zip(x).map(|(u, v)| u * v).sum::<f32>() - module.router_tau > 0.0
}

/// Stage 2 gate, then the generic dense loop; returns the decision index.
fn decide(module: &Module, x: &[f32], h: &mut Vec<f32>, next: &mut Vec<f32>) -> usize {
    if !gate_open(module, x) {
        return module.abstain_index;
    }
    h.clear();
    h.extend(x.iter().zip(&module.input_scale).zip(&module.input_shift).map(|((v, s), b)| v * s + b));
    for (w, b) in &module.layers {
        next.clear();
        next.extend_from_slice(b);
        for (row, &hv) in h.iter().enumerate() {
            if hv == 0.0 {
                continue;
            }
            let weights = &w.data[row * w.cols..(row + 1) * w.cols];
            for (acc, &wv) in next.iter_mut().zip(weights) {
                *acc += hv * wv;
            }
        }
        for v in next.iter_mut() {
            *v = v.clamp(0.0, 1.0);
        }
        std::mem::swap(h, next);
    }
    let (best, value) = h[..module.decision_columns]
        .iter()
        .enumerate()
        .fold((0, f32::MIN), |acc, (i, &v)| if v > acc.1 { (i, v) } else { acc });
    if value < module.decide_min { module.abstain_index } else { best }
}

struct EvalSet {
    dim: usize,
    inputs: Vec<f32>,
    expected: Vec<u8>,
}

fn load_eval(path: &str) -> Result<EvalSet, KascError> {
    let bytes = std::fs::read(path).map_err(|e| KascError::Io(path.into(), e))?;
    if bytes.len() < 16 || &bytes[..8] != EVAL_MAGIC {
        return Err(format_error(format!("{path}: expected KASCEVAL header")));
    }
    let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let dim = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let floats_end = 16 + 4 * count * dim;
    if bytes.len() != floats_end + count {
        return Err(format_error(format!("{path}: expected {} bytes for {count}x{dim}, got {}", floats_end + count, bytes.len())));
    }
    let inputs = bytes[16..floats_end].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    Ok(EvalSet { dim, inputs, expected: bytes[floats_end..].to_vec() })
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

fn run(artifact: &str, eval_path: &str) -> Result<bool, KascError> {
    let load_start = Instant::now();
    let module = load_module(artifact)?;
    let load_us = load_start.elapsed().as_secs_f64() * 1e6;
    let eval = load_eval(eval_path)?;
    if eval.dim != module.input_scale.len() {
        return Err(format_error(format!("eval dim {} != artifact input width {}", eval.dim, module.input_scale.len())));
    }
    let (mut h, mut next) = (Vec::new(), Vec::new());
    let rows: Vec<&[f32]> = eval.inputs.chunks_exact(eval.dim).collect();

    let decisions: Vec<usize> = rows.iter().map(|x| decide(&module, x, &mut h, &mut next)).collect();
    let matches = decisions.iter().zip(&eval.expected).filter(|(a, b)| **a == **b as usize).count();
    let abstains = decisions.iter().filter(|&&d| d == module.abstain_index).count();

    for i in 0..WARMUP_RUNS {
        std::hint::black_box(decide(&module, rows[i % rows.len()], &mut h, &mut next));
    }
    // Benchmark only inputs that pass the gate, so every timed request runs the full dense loop.
    let gated: Vec<&[f32]> = rows.iter().copied().filter(|x| gate_open(&module, x)).collect();
    let mut times = Vec::with_capacity(BENCH_RUNS);
    for i in 0..BENCH_RUNS {
        let x = gated[i % gated.len()];
        let start = Instant::now();
        std::hint::black_box(decide(&module, std::hint::black_box(x), &mut h, &mut next));
        times.push(start.elapsed().as_secs_f64() * 1e6);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let widths: Vec<String> = module.layers.iter().map(|(w, _)| format!("{}x{}", w.rows, w.cols)).collect();
    println!("rust: loaded {artifact} in {load_us:.0} us  layers [{}]", widths.join(", "));
    println!("rust: parity {matches}/{} ({:.2}%) vs Python reloaded INT8  abstain {abstains}", rows.len(),
             100.0 * matches as f64 / rows.len() as f64);
    println!("rust: single-request latency (gate + {}-layer loop, {} gate-passing inputs cycled) over {BENCH_RUNS} runs:", module.layers.len(), gated.len());
    println!("      p50 {:.2} us  p99 {:.2} us  max {:.2} us",
             percentile(&times, 0.50), percentile(&times, 0.99), times[times.len() - 1]);
    Ok(matches == rows.len())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: kasc_run <artifact.kasc> <eval_inputs.bin>");
        std::process::exit(2);
    }
    match run(&args[1], &args[2]) {
        Ok(true) => println!("Gate 6: PASS (100% decision parity)"),
        Ok(false) => {
            println!("Gate 6: FAIL (decision parity below 100%)");
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!("kasc_run: {e}");
            std::process::exit(2);
        }
    }
}
