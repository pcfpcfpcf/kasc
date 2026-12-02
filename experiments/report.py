"""Run records: what was run, on what code, data and machine, and the numbers, one JSON per run."""

import json
import os
import platform
import subprocess
import time
from importlib import metadata

import numpy as np

from experiments.paths import REPO, RESULTS

PACKAGES = ("numpy", "onnxruntime", "tokenizers", "safetensors")
# Two-sided 95% Student t quantiles by degrees of freedom; above 30 the normal 1.96 is used.
T_95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
        21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042}
NORMAL_95 = 1.96


def git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def environment(embedder_snapshot):
    """Everything a reader needs to reproduce or distrust a number."""
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpus": os.cpu_count(),
        "python": platform.python_version(),
        "packages": {name: metadata.version(name) for name in PACKAGES},
        "embedder_snapshot": embedder_snapshot,
    }


def mean_interval(values):
    """(mean, half-width of its 95% t interval); the half-width is None for fewer than 2 values."""
    values = np.asarray([v for v in values if v is not None], dtype=float)
    if len(values) == 0:
        return None, None
    if len(values) == 1:
        return float(values[0]), None
    half = T_95.get(len(values) - 1, NORMAL_95) * values.std(ddof=1) / np.sqrt(len(values))
    return float(values.mean()), float(half)


def write(name, record):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.json"
    partial = path.with_name(path.name + ".partial")
    # Compact: a result is read by tools (`--markdown`, jq), and a one-line file keeps diffs small.
    partial.write_text(json.dumps(record, separators=(",", ":")) + "\n", encoding="utf-8")
    partial.replace(path)
    return path
