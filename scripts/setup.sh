#!/usr/bin/env sh
# One-shot setup from a fresh clone: ONNX Runtime, the bge embedder, the release binary and the
# research modules the quickstart mounts. Safe to re-run: finished steps are skipped.
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

EMBEDDER_REPO=BAAI/bge-base-en-v1.5
ORT_LIB=vendor/onnxruntime/libonnxruntime.so
RESEARCH_MODULE=research/ticket_triage.int8.kasc
RESEARCH_EVAL_INPUTS=research/eval_inputs.bin
PYTHON_PACKAGES="numpy safetensors onnxruntime tokenizers huggingface_hub"

step() { printf '\n==> %s\n' "$*"; }
need() { command -v "$1" >/dev/null 2>&1 || { echo "setup: '$1' not found. $2" >&2; exit 1; }; }

step "Checking tools"
need cargo "Install Rust: https://rustup.rs"
need python3 "Install Python 3."
need curl "Install curl."
need unzip "Install unzip."

step "Python packages"
if python3 -c "import $(echo "$PYTHON_PACKAGES" | tr ' ' ',')" 2>/dev/null; then
    echo "present: $PYTHON_PACKAGES"
else
    python3 -m pip --version >/dev/null 2>&1 || { echo "setup: pip not found. Install python3-pip." >&2; exit 1; }
    python3 -m pip install $PYTHON_PACKAGES
fi

step "ONNX Runtime"
if [ -e "$ORT_LIB" ]; then echo "present: $ORT_LIB"; else scripts/fetch_onnxruntime.sh; fi

step "Embedder ($EMBEDDER_REPO)"
BGE="$(python3 -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$EMBEDDER_REPO', allow_patterns=['tokenizer.json', 'onnx/model.onnx']))
")"
echo "$BGE"

step "Release build"
cargo build --release

step "Research modules"
if [ -e "$RESEARCH_MODULE" ] && [ -e "$RESEARCH_EVAL_INPUTS" ]; then
    echo "present: $RESEARCH_MODULE, $RESEARCH_EVAL_INPUTS"
else
    python3 research/compile_text_kasc.py
fi

cat <<EOF

Setup done. To serve:
  export ORT_DYLIB_PATH=$ROOT/$ORT_LIB
  BGE=$BGE
  mkdir -p modules && cp $RESEARCH_MODULE modules/
  target/release/kascd serve --modules-dir ./modules --embedder-dir \$BGE --upstream-url https://api.anthropic.com
EOF
