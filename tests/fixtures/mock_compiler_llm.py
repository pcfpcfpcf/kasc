"""A stand-in compiler LLM for the `command` synthesis backend (tests only).

    argv = ["python3", "tests/fixtures/mock_compiler_llm.py", RECORD_DIR]

Reads the prompt on stdin and answers like a chatty model: prose, then the spec in a code fence.
For the refund route it returns an `exact_wsp` spec (REVIEW above 100, else APPROVE); for anything
else plain `embed_head`. Each call writes the prompt and the environment it saw to RECORD_DIR, so a
test can check the loop guard stripped kascd's address.
"""

import json
import os
import sys
import time
from pathlib import Path

REFUND_SCRIPT = """
import kasc_wsp as wsp
job = wsp.read_payload()
f = wsp.index(job)
hidden = wsp.Layer(len(job["features"]))
big = hidden.above(f["amount"], wsp.norm(job, "amount", 100.0))
out = wsp.Layer(hidden.width)
columns = {"APPROVE": lambda: out.none_of([big]), "REVIEW": lambda: out.copy(big)}
for name in job["classes"]:
    columns[name]()
wsp.emit([hidden, out])
"""

prompt = sys.stdin.read()
record = Path(sys.argv[1])
record.mkdir(parents=True, exist_ok=True)
stamp = f"{time.time_ns()}"
(record / f"{stamp}.prompt.txt").write_text(prompt)
(record / f"{stamp}.env.json").write_text(json.dumps(dict(os.environ)))

if "refund requests" in prompt:
    spec = {"template": "exact_wsp", "critical_outputs": ["REVIEW"],
            "input_schema": {"text_field": "ticket", "fields": [{"name": "amount", "encoding": "number"}]},
            "wsp_script": REFUND_SCRIPT}
else:
    spec = {"template": "embed_head"}
print("Looking at the traces, here is the spec:\n```json\n" + json.dumps(spec, indent=2) + "\n```\nDone.")
