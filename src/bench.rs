//! `kascd bench`: decision parity against a reference eval file, then single-request latency.
//!
//! The eval file (`KASCEVAL`, written by research/compile_text_kasc.py) holds N input rows and
//! the reference decision index for each; every decision must match exactly.

use std::path::Path;
use std::time::Instant;

use crate::backend::{NativeCpu, ReflexBackend};
use crate::kasc::{KascError, Verdict};

const EVAL_MAGIC: &[u8; 8] = b"KASCEVAL";
const EVAL_HEADER_BYTES: usize = 16;
const BENCH_RUNS: usize = 10_000;
const WARMUP_RUNS: usize = 1_000;

struct EvalSet {
    dim: usize,
    inputs: Vec<f32>,
    expected: Vec<u8>,
}

fn load_eval(path: &Path) -> Result<EvalSet, KascError> {
    let bytes = std::fs::read(path).map_err(|e| KascError::Io(path.into(), e))?;
    let bad = |msg: String| KascError::Format(format!("{}: {msg}", path.display()));
    if bytes.len() < EVAL_HEADER_BYTES || &bytes[..8] != EVAL_MAGIC {
        return Err(bad("expected a KASCEVAL header".into()));
    }
    let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let dim = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let floats_end = EVAL_HEADER_BYTES + 4 * count * dim;
    if bytes.len() != floats_end + count {
        return Err(bad(format!("expected {} bytes for {count}x{dim}, got {}", floats_end + count, bytes.len())));
    }
    let inputs =
        bytes[EVAL_HEADER_BYTES..floats_end].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
    Ok(EvalSet { dim, inputs, expected: bytes[floats_end..].to_vec() })
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

/// Prints the receipt; returns whether parity is 100%.
pub fn run(artifact: &Path, eval_path: &Path) -> Result<bool, KascError> {
    let load_start = Instant::now();
    let backend = NativeCpu::load(artifact)?;
    let load_us = load_start.elapsed().as_secs_f64() * 1e6;
    let module = backend.metadata();
    let eval = load_eval(eval_path)?;
    if eval.dim != module.input_width() {
        return Err(KascError::Format(format!(
            "eval dim {} != artifact input width {}",
            eval.dim,
            module.input_width()
        )));
    }
    let abstain = module.abi.abstain_index;
    let decision = |x: &[f32]| match backend.forward(x) {
        Verdict::Answer { column, .. } => column,
        Verdict::OutOfDomain | Verdict::LowMargin => abstain,
    };
    let rows: Vec<&[f32]> = eval.inputs.chunks_exact(eval.dim).collect();
    let decisions: Vec<usize> = rows.iter().map(|x| decision(x)).collect();
    let matches = decisions.iter().zip(&eval.expected).filter(|(a, b)| **a == **b as usize).count();
    let abstains = decisions.iter().filter(|&&d| d == abstain).count();

    for i in 0..WARMUP_RUNS {
        std::hint::black_box(decision(rows[i % rows.len()]));
    }
    // Time only gate-passing inputs, so every timed request runs the full dense loop.
    let gated: Vec<&[f32]> = rows.iter().copied().filter(|x| module.gate_margin(x) > 0.0).collect();
    if gated.is_empty() {
        return Err(KascError::Format("no eval input passes the Stage 2 gate; nothing to time".into()));
    }
    let mut times = Vec::with_capacity(BENCH_RUNS);
    for i in 0..BENCH_RUNS {
        let x = gated[i % gated.len()];
        let start = Instant::now();
        std::hint::black_box(decision(std::hint::black_box(x)));
        times.push(start.elapsed().as_secs_f64() * 1e6);
    }
    times.sort_by(f64::total_cmp);

    let widths: Vec<String> = module.layers().iter().map(|l| format!("{}x{}", l.rows, l.cols)).collect();
    println!("bench: loaded {} in {load_us:.0} us  layers [{}]", artifact.display(), widths.join(", "));
    println!(
        "bench: parity {matches}/{} ({:.1}%) vs reference decisions  abstain {abstains}",
        rows.len(),
        100.0 * matches as f64 / rows.len() as f64
    );
    println!(
        "bench: single-request latency (gate + {}-layer loop, {} gate-passing inputs cycled) over {BENCH_RUNS} runs:",
        module.layers().len(),
        gated.len()
    );
    println!(
        "       p50 {:.2} us  p99 {:.2} us  max {:.2} us",
        percentile(&times, 0.50),
        percentile(&times, 0.99),
        times[times.len() - 1]
    );
    Ok(matches == rows.len())
}
