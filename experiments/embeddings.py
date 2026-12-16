"""Embeddings of experiment texts, made by the compiler's own embedder (`kasc_build.load_embedder`:
bge-base-en-v1.5, CLS token, L2-normalised, 512 tokens) and cached on disk, so every arm sees
the vectors kascd would compute and no text is embedded twice.
"""

import hashlib
import os
from pathlib import Path

import numpy as np

from experiments.paths import CACHE, compiler_module

EMBEDDINGS_DIR = CACHE / "embeddings"
EMBEDDER_DIR_ENV = "KASC_EMBEDDER_DIR"
SNAPSHOTS = Path("hub") / "models--BAAI--bge-base-en-v1.5" / "snapshots"
REQUIRED_FILES = ("tokenizer.json", "onnx/model.onnx")


def embedder_dir():
    """`$KASC_EMBEDDER_DIR`, else the newest complete snapshot in the Hugging Face cache: the
    same search as kascd's `discover::embedder_dir`."""
    explicit = os.environ.get(EMBEDDER_DIR_ENV)
    if explicit:
        return Path(explicit)
    cache = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    snapshots = [d for d in (cache / SNAPSHOTS).glob("*") if all((d / f).is_file() for f in REQUIRED_FILES)]
    if not snapshots:
        raise FileNotFoundError(f"no bge-base-en-v1.5 snapshot under {cache / SNAPSHOTS}; run scripts/setup.sh "
                                f"or set {EMBEDDER_DIR_ENV}")
    return max(snapshots, key=lambda d: d.stat().st_mtime)


def cache_key(model_dir, texts):
    """Changes when the model snapshot or any text (or their order) changes."""
    digest = hashlib.sha256(f"{model_dir.name}\n{len(texts)}\n".encode())
    for text in texts:
        encoded = text.encode()
        digest.update(len(encoded).to_bytes(8, "little") + encoded)
    return digest.hexdigest()


class Embedder:
    """Loads the embedder on first use; `embed` returns float32 unit vectors, one row per text."""

    def __init__(self, model_dir=None, cache_dir=EMBEDDINGS_DIR):
        self.model_dir = Path(model_dir) if model_dir else embedder_dir()
        self.cache_dir = cache_dir
        self._embed = None

    def embed(self, texts):
        texts = list(texts)
        path = self.cache_dir / f"{cache_key(self.model_dir, texts)}.npy"
        if path.exists():
            return np.load(path)
        if self._embed is None:
            self._embed = compiler_module("kasc_build").load_embedder(self.model_dir)
        # Similar lengths share a batch, so a batch pads little; the rows go back in input order.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vectors = np.empty((len(texts), compiler_module("kasc_build").EMBEDDER["dim"]), dtype=np.float32)
        if texts:
            vectors[order] = self._embed([texts[i] for i in order]).astype(np.float32)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial.npy")
        np.save(partial, vectors)
        partial.replace(path)
        return vectors
