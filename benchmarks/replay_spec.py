"""Replays a recorded synthesis spec as the compiler LLM's answer (the `command` backend).

    argv = ["python3", "benchmarks/replay_spec.py", "benchmarks/specs/<name>.json"]

Reads the worker's prompt on stdin and prints the spec file, so a benchmark run is reproducible
and needs no LLM. The spec is what a compiler LLM is asked to write; `run_all.py
--compiler-argv '["claude", "-p", "--tools", ""]'` asks a real one instead.
"""

import json
import sys
from pathlib import Path

sys.stdin.read()
path = Path(sys.argv[1])
spec = json.loads(path.read_text(encoding="utf-8"))
script = spec.pop("wsp_script_file", None)
if script:  # kept beside the spec as a .py file so it reads as code
    spec["wsp_script"] = (path.parent / script).read_text(encoding="utf-8")
print(json.dumps(spec))
