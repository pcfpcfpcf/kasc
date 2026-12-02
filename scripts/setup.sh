#!/usr/bin/env sh
# One-shot setup from a fresh clone, on Linux or macOS: the pinned Python environment (.venv),
# ONNX Runtime, the bge embedder, the release binary and the research modules the quickstart
# mounts. Safe to re-run: finished steps are skipped.
#
#   scripts/setup.sh                      # makes .venv from the first Python 3.10-3.13 found
#   PYTHON=python3.12 scripts/setup.sh    # makes .venv from this interpreter
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

EMBEDDER_REPO=BAAI/bge-base-en-v1.5
VENV=.venv
VENV_PYTHON=$VENV/bin/python3
RESEARCH_MODULE=research/ticket_triage.int8.kasc
RESEARCH_EVAL_INPUTS=research/eval_inputs.bin
# onnxruntime 1.23.2 (requirements.txt) publishes wheels for these Python versions.
PYTHON_CANDIDATES="python3.13 python3.12 python3.11 python3.10 python3"
case "$(uname -s)" in
Darwin) ORT_LIB=vendor/onnxruntime/libonnxruntime.dylib ;;
*) ORT_LIB=vendor/onnxruntime/libonnxruntime.so ;;
esac

step() { printf '\n==> %s\n' "$*"; }
need() { command -v "$1" >/dev/null 2>&1 || { echo "setup: '$1' not found. $2" >&2; exit 1; }; }

# The first candidate whose version has onnxruntime wheels; PYTHON overrides the search.
base_python() {
    for candidate in ${PYTHON:-$PYTHON_CANDIDATES}; do
        command -v "$candidate" >/dev/null 2>&1 || continue
        if "$candidate" -c 'import sys; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 13))'; then
            echo "$candidate"
            return 0
        fi
    done
    echo "setup: no Python 3.10-3.13 found (tried ${PYTHON:-$PYTHON_CANDIDATES}); onnxruntime 1.23.2 needs one." \
        "Install one, or set PYTHON=/path/to/python3.12" >&2
    return 1
}

step "Checking tools"
need cargo "Install Rust: https://rustup.rs"
need curl "Install curl."
need unzip "Install unzip."

step "Python environment ($VENV)"
if [ -x "$VENV_PYTHON" ]; then
    echo "present: $VENV_PYTHON ($("$VENV_PYTHON" --version))"
else
    BASE=$(base_python)
    echo "creating $VENV from $BASE ($("$BASE" --version))"
    "$BASE" -m venv "$VENV"
fi
"$VENV_PYTHON" -m pip install --quiet --disable-pip-version-check -r requirements.txt

step "ONNX Runtime"
if [ -e "$ORT_LIB" ]; then echo "present: $ORT_LIB"; else scripts/fetch_onnxruntime.sh; fi

step "Embedder ($EMBEDDER_REPO)"
"$VENV_PYTHON" -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$EMBEDDER_REPO', allow_patterns=['tokenizer.json', 'onnx/model.onnx']))
"

step "Release build"
cargo build --release

step "Research modules"
if [ -e "$RESEARCH_MODULE" ] && [ -e "$RESEARCH_EVAL_INPUTS" ]; then
    echo "present: $RESEARCH_MODULE, $RESEARCH_EVAL_INPUTS"
else
    "$VENV_PYTHON" research/compile_text_kasc.py
fi

cat <<EOF

Setup done. kascd finds ONNX Runtime, the embedder and $VENV_PYTHON on its own. To run it:
  target/release/kascd start --upstream https://api.anthropic.com
  cp $RESEARCH_MODULE ~/.kasc/modules/ && target/release/kascd reload
Run the Python tools with $VENV_PYTHON, e.g. $VENV_PYTHON scripts/verify_v0_e2e.py
EOF
