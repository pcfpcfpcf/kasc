"""Where the experiments read and write, and how they reach the compiler's own code."""

import importlib
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = REPO / "scripts"
RESEARCH = REPO / "research"
# Downloads and embeddings: reproducible from pinned sources, so git-ignored.
CACHE = REPO / "experiments" / ".cache"
# One JSON per run: the evidence behind research/RESEARCH_LOG.md, so committed.
RESULTS = REPO / "experiments" / "results"


def compiler_module(name):
    """Imports `scripts/<name>.py`, the code kascd's compiler runs, so every arm builds the same
    tensors kascd would serve. The scripts import each other by bare name, hence the path entry."""
    return import_from(SCRIPTS, name)


def research_module(name):
    """Imports `research/<name>.py` (the research generators and policies, which import each
    other by bare name)."""
    return import_from(RESEARCH, name)


def import_from(directory, name):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    return importlib.import_module(name)
