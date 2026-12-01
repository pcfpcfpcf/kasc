//! Ingress embedder: a BERT-style ONNX encoder (CLS pooling, L2-normalised) run by ONNX
//! Runtime, matching the compiler's `load_embedder` in research/compile_text_kasc.py.
//!
//! Sessions are created once at startup and reused; a request borrows one from the pool and
//! blocks until one is free, so concurrent requests never reload or share a session.

use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex};

use ort::session::{Session, SessionInputValue};
use ort::value::Tensor;
use tokenizers::{Tokenizer, TruncationParams};

pub const MODEL_FILE: &str = "onnx/model.onnx";
const TOKENIZER_FILE: &str = "tokenizer.json";
const MAX_TOKENS: usize = 512;
const INTRA_OP_THREADS: usize = 4;
const WARMUP_TEXT: &str = "warm up";
/// Where ONNX Runtime is loaded from; unset means the system loader's `libonnxruntime.so`.
pub const RUNTIME_LIB_ENV: &str = "ORT_DYLIB_PATH";
const DEFAULT_RUNTIME_LIB: &str = "libonnxruntime.so";

#[derive(Debug)]
pub enum EmbedError {
    Runtime(String, String),
    Load(PathBuf, String),
    Run(String),
}

impl std::fmt::Display for EmbedError {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            EmbedError::Runtime(lib, e) => write!(
                f,
                "cannot load ONNX Runtime from {lib}: {e} (set {RUNTIME_LIB_ENV} to libonnxruntime.so >= 1.23; scripts/fetch_onnxruntime.sh fetches one)"
            ),
            EmbedError::Load(path, e) => write!(
                f,
                "cannot load embedder from {}: {e} (expected {TOKENIZER_FILE} and {MODEL_FILE} in --embedder-dir)",
                path.display()
            ),
            EmbedError::Run(e) => write!(f, "embedder failed: {e}"),
        }
    }
}

impl std::error::Error for EmbedError {}

pub struct Embedder {
    tokenizer: Tokenizer,
    idle: Mutex<Vec<Session>>,
    returned: Condvar,
    takes_token_types: bool,
    dim: usize,
}

impl Embedder {
    pub fn load(dir: &Path, sessions: usize) -> Result<Embedder, EmbedError> {
        let load_error = |e: &dyn std::fmt::Display| EmbedError::Load(dir.into(), e.to_string());
        let mut tokenizer = Tokenizer::from_file(dir.join(TOKENIZER_FILE)).map_err(|e| load_error(&e))?;
        tokenizer
            .with_truncation(Some(TruncationParams { max_length: MAX_TOKENS, ..Default::default() }))
            .map_err(|e| load_error(&e))?;
        tokenizer.with_padding(None);

        let runtime_lib = std::env::var(RUNTIME_LIB_ENV).unwrap_or_else(|_| DEFAULT_RUNTIME_LIB.to_string());
        let runtime =
            ort::init_from(&runtime_lib).map_err(|e| EmbedError::Runtime(runtime_lib.clone(), e.to_string()))?;
        let environment = runtime.with_name("kascd").build().map_err(|e| load_error(&e))?;
        let mut pool = Vec::with_capacity(sessions);
        for _ in 0..sessions.max(1) {
            let session = Session::builder(&environment)
                .and_then(|b| Ok(b.with_intra_threads(INTRA_OP_THREADS)?))
                .and_then(|mut b| b.commit_from_file(dir.join(MODEL_FILE)))
                .map_err(|e| load_error(&e))?;
            pool.push(session);
        }
        let takes_token_types = pool[0].inputs().iter().any(|input| input.name() == "token_type_ids");
        let mut embedder =
            Embedder { tokenizer, idle: Mutex::new(pool), returned: Condvar::new(), takes_token_types, dim: 0 };
        embedder.dim = embedder.embed(WARMUP_TEXT).map_err(|e| load_error(&e))?.len();
        Ok(embedder)
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// CLS vector of `text`, L2-normalised. Blocks the calling thread for the forward pass.
    pub fn embed(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
        let encoding = self.tokenizer.encode(text, true).map_err(|e| EmbedError::Run(e.to_string()))?;
        let as_i64 = |values: &[u32]| values.iter().map(|&v| v as i64).collect::<Vec<i64>>();
        let tokens = encoding.get_ids().len();
        let tensor = |values: Vec<i64>| -> Result<SessionInputValue<'static>, EmbedError> {
            Ok(Tensor::from_array(([1, tokens], values)).map_err(|e| EmbedError::Run(e.to_string()))?.into())
        };
        let mut inputs: Vec<(Cow<str>, SessionInputValue)> = vec![
            ("input_ids".into(), tensor(as_i64(encoding.get_ids()))?),
            ("attention_mask".into(), tensor(as_i64(encoding.get_attention_mask()))?),
        ];
        if self.takes_token_types {
            inputs.push(("token_type_ids".into(), tensor(vec![0; tokens])?));
        }

        let mut session = self.borrow_session();
        let result = run_cls(&mut session, inputs);
        self.idle.lock().unwrap_or_else(|p| p.into_inner()).push(session);
        self.returned.notify_one();
        let mut cls = result?;
        let norm = cls.iter().map(|v| v * v).sum::<f32>().sqrt();
        cls.iter_mut().for_each(|v| *v /= norm);
        Ok(cls)
    }

    fn borrow_session(&self) -> Session {
        let mut idle = self.idle.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if let Some(session) = idle.pop() {
                return session;
            }
            idle = self.returned.wait(idle).unwrap_or_else(|p| p.into_inner());
        }
    }
}

/// Runs the encoder and returns the first token's hidden state (output shape [1, tokens, dim]).
fn run_cls(session: &mut Session, inputs: Vec<(Cow<str>, SessionInputValue)>) -> Result<Vec<f32>, EmbedError> {
    let outputs = session.run(inputs).map_err(|e| EmbedError::Run(e.to_string()))?;
    let (shape, values) = outputs[0].try_extract_tensor::<f32>().map_err(|e| EmbedError::Run(e.to_string()))?;
    if shape.len() != 3 {
        return Err(EmbedError::Run(format!("expected hidden states [1, tokens, dim], got shape {shape:?}")));
    }
    Ok(values[..shape[2] as usize].to_vec())
}
