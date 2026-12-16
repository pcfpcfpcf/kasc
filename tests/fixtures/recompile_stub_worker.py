"""A compile worker for tests: scripts/kasc_compile_worker.py on the cold and full paths. On a
recompile it writes the module it would replace back as the next round, active, so a test can
watch kascd swap one module for the other without depending on what a real recompile learns
(scripts/test_kasc_compile_worker.py tests that).

    KASC_COMPILE_WORKER=tests/fixtures/recompile_stub_worker.py kascd serve ...
"""

import json
import sys
from pathlib import Path

from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import kasc_build as kb  # noqa: E402
import kasc_compile_worker as worker  # noqa: E402


def recompile(job):
    replaced = Path(job["replaces"]["path"])
    with safe_open(str(replaced), "numpy") as artifact:
        router = json.loads(artifact.metadata()["kasc.router"])
    abi = worker.read_abi(replaced) | {"mode": "active"}
    receipt = {"template": "embed_head", "regime": "recompile", "round": job["round"], "route_traces_seen": job["seen"]}
    worker.install(Path(job["modules_dir"]), job["name"], kb.read_kasc(replaced), abi, router, receipt,
                   "recompiled by the test stub")
    print(json.dumps({"module": job["name"], "template": "embed_head", "regime": "recompile", "mode": "active",
                      "replaces": job["replaces"]["name"],
                      "replaced_because": f"replaced by {job['name']}: the test stub's recompile"}))
    return 0


def main():
    job = json.loads(Path(sys.argv[sys.argv.index("--job") + 1]).read_text(encoding="utf-8"))
    return recompile(job) if job["trigger"] == "recompile" else worker.main()


if __name__ == "__main__":
    sys.exit(main())
