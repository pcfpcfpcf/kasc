"""U1's offline re-score (docs/V2_PROPOSAL.md 8.2, stage 4): would `support_priority`'s first
compile have certified had the route declared `reply_format: label`? Nothing is billed.

    python -m experiments.u1_rescore --extract   # the first attempt's samples, from the run's trace log
    python -m experiments.u1_rescore             # re-certifies them; writes experiments/results/u1_rescore.json

The samples are the 561 kascd held when it first compiled the route in U1 (14:37:39Z): the route's
sampled traces after its cold module was archived at 14:31:41.750Z, which dropped the earlier ones.
`--extract` reads them from the run's git-ignored trace log into the committed
`experiments/results/u1_first_attempt.json`. The spec is the table and prompt template Claude Opus
5.5 wrote for the route's second compile, which certified; the first attempt's spec was not
recorded, the gap 8.2 closes. The receipt keeps the table in kasc_table's canonical form, which is
written back in the spec's form and checked to parse to the same table. Its `label_map` is left
out, so the two arms differ only in the reply format. The compile worker certifies the spec as
`text`, as U1 did, and as `label`.
"""

import argparse
import json
import tempfile
from pathlib import Path
from unittest import mock

from experiments import report
from experiments.embeddings import embedder_dir
from experiments.generators import app
from experiments.paths import CACHE, RESULTS, compiler_module

worker = compiler_module("kasc_compile_worker")
kb = compiler_module("kasc_build")
synth = compiler_module("kasc_synth")
kt = compiler_module("kasc_table")

ROUTE = "support_priority"
MODULE = "modules/rk-fc059ac667c8.int8.kasc"
COLD_ARCHIVED_UTC = "2026-12-13T14:31:41.750Z"
FIRST_ATTEMPT_SAMPLES = 561
RUN_TRACES = CACHE / "u1" / "run-20261213T142754Z" / "home" / "traces.jsonl"
SAMPLES = RESULTS / "u1_first_attempt.json"
EPSILON, DELTA, CERTIFY_SHARE = 0.02, 0.05, 0.4


def extract():
    system = next(r.system for r in app.make() if r.route == ROUTE)
    samples = []
    with open(RUN_TRACES, encoding="utf-8") as traces:
        for line in traces:
            try:
                trace = json.loads(line)
            except ValueError:
                continue
            if trace.get("system") == system and trace.get("sample") and trace["timestamp"] > COLD_ARCHIVED_UTC:
                samples.append({"timestamp": trace["timestamp"], "text": trace["user_text"],
                                "reply": trace.get("upstream_response") or ""})
    samples = samples[:FIRST_ATTEMPT_SAMPLES]
    SAMPLES.write_text(json.dumps({"route": ROUTE, "system": system, "samples": samples}, indent=0) + "\n")
    print(f"wrote {len(samples)} samples, the last at {samples[-1]['timestamp']}, to {SAMPLES}")


def spec_form(table):
    """A canonical table (kasc_table.validate's output) written as the synthesis LLM writes one."""
    argument_names = {a["name"] for a in table.get("arguments", [])}

    def condition(cond):
        subject = "argument" if cond["field"] in argument_names else "field"
        if "other" in cond:
            return {"field": cond["field"], "op": cond["op"], "argument": cond["other"]}
        if cond["op"] in kt.ENUM_OPS:
            return {subject: cond["field"], cond["op"]: cond["value"]}
        return {subject: cond["field"], "op": cond["op"], "value": cond["value"]}

    written = {"fields": table["fields"], "otherwise": table["otherwise"],
               "rules": [{"if": [condition(c) for c in rule["if"]], "then": rule["then"]} for rule in table["rules"]]}
    if "arguments" in table:
        written["arguments"] = table["arguments"]
    classes = {r["then"] for r in table["rules"]} | {table["otherwise"]}
    if kt.validate(written, classes) != table:
        raise SystemExit("the receipt's table does not round-trip through kasc_table.validate")
    return written


def second_spec():
    module = json.loads((RESULTS / "u1_kascd.json").read_text())["files"][MODULE]
    abi, receipt = module["kasc.abi"], module["kasc.receipt"]
    template = abi["prompt_template"]
    return {"template": "table", "table": spec_form(receipt["table"]), "critical_outputs": abi["critical_outputs"],
            "prompt_template": {"template": template["template"], "arguments": template["arguments"]}}


def certify(job_input, spec, reply_format, embed):
    """The worker's full path on the first attempt's samples, its LLM answering `spec`."""
    with tempfile.TemporaryDirectory() as home:
        home = Path(home)
        for sub in ("modules", "archive", "compile"):
            (home / sub).mkdir()
        job = {"route_key": "sha256:u1-support-priority", "name": "rk-u1rescore.int8", "trigger": "full",
               "examples": [], "samples": job_input["samples"], "certify_share": CERTIFY_SHARE,
               "seen": len(job_input["samples"]), "round": 0, "system": job_input["system"], "response_format": None,
               "compiler": {"backend": "command", "epsilon": EPSILON, "delta": DELTA}, "listen": "",
               "modules_dir": str(home / "modules"), "archive_dir": str(home / "archive"),
               "job_path": str(home / "compile" / "job.json"), "embedder_dir": "", "ood_texts": []}
        answer = spec | {"reply_format": reply_format}
        with mock.patch.object(worker.kasc_synth, "synthesize", side_effect=lambda p, c, *_: synth.validate(answer, c)):
            try:
                result = worker.run(job, embed)
            except worker.Refused as refusal:
                return {"outcome": "refused", "reason": str(refusal), "template": refusal.facts["attempt"]["template"]} | \
                    {k: v for k, v in refusal.facts.items() if k in ("evidence", "retry_growth")}
        receipt = module_receipt(home / "modules" / f"{result['module']}.kasc")
        return {"outcome": "certified", "template": receipt["template"], "certificate": receipt["certificate"],
                "reply_format": receipt["reply_format"]} | \
            {k: receipt[k] for k in ("bare_label_share", "read_from_last_line") if k in receipt}


def module_receipt(path):
    from safetensors import safe_open

    with safe_open(str(path), "numpy") as artifact:
        return json.loads(artifact.metadata()["kasc.receipt"])


def rescore():
    job_input = json.loads(SAMPLES.read_text())
    embed = kb.load_embedder(embedder_dir())
    spec = second_spec()
    arms = {fmt: certify(job_input, spec, fmt, embed) for fmt in ("text", "label")}
    if any(arm.get("template") != "table" for arm in arms.values()):
        raise SystemExit(f"the table was not compiled in every arm, so nothing here is its certificate: {arms}")
    certify_set = [s for s in job_input["samples"] if worker.is_certify_sample(s, CERTIFY_SHARE)]
    record = {"environment": report.environment(str(embedder_dir())), "route": ROUTE,
              "samples": len(job_input["samples"]), "certify_samples": len(certify_set),
              "wrapped_in_certify": sum("\n" in s["reply"].strip() for s in certify_set),
              "spec": "the second compile's table and template, without its label_map", "arms": arms}
    path = report.write("u1_rescore", record)
    print(json.dumps(arms, indent=1))
    print(f"wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--extract", action="store_true")
    if parser.parse_args().extract:
        extract()
    else:
        rescore()


if __name__ == "__main__":
    main()
