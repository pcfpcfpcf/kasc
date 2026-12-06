"""The compile worker certifies every module's answer threshold on samples it never trained on,
compiles a synthesis LLM's decision table into an exact module, recompiles a route on what its
module declined, and refuses what it cannot vouch for.

A stand-in embedder puts each intent on its own direction (plus a little noise per text) and
each prose request on a direction of its own, so the tests run in a second without bge-base.

Run: .venv/bin/python3 scripts/test_kasc_compile_worker.py   (also run by `cargo test`, tests/python.rs)
"""

import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import kasc_build as kb  # noqa: E402
import kasc_compile_worker as worker  # noqa: E402
import kasc_synth  # noqa: E402
import kasc_table as kt  # noqa: E402

DIM = 32
NOISE = 0.25
EPSILON, DELTA = 0.05, 0.05
ROUTE = "sha256:" + "ab" * 32
OPEN_QUESTION = "tell me something new about topic"


def direction(seed_text):
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(seed_text.encode()).digest()[:8], "big"))
    vector = rng.normal(size=DIM)
    return vector / np.linalg.norm(vector)


def fake_embed(texts):
    """`<intent> request <n>` lies near the intent's direction. Open questions share a looser
    direction of their own, as prose shares a register; anything else is its own direction."""
    rows = []
    for text in texts:
        if " request " in text:
            vector = direction(text.split(" request ")[0]) + NOISE * direction(text)
        elif text.startswith(OPEN_QUESTION):
            vector = direction(OPEN_QUESTION) + 2 * NOISE * direction(text)
        else:
            vector = direction(text)
        rows.append(vector / np.linalg.norm(vector))
    return np.array(rows)


def traffic(intents, count, start=0, prose_every=0):
    """`count` traces cycling over `intents` (the reply is the intent's label); every
    `prose_every`-th one is an open question answered in prose instead."""
    traces = []
    for i in range(start, start + count):
        if prose_every and i % prose_every == 0:
            traces.append({"text": f"{OPEN_QUESTION} {i}", "reply": f"Here is a long answer {i}."})
        else:
            intent = intents[i % len(intents)]
            traces.append({"text": f"{intent} request {i}", "reply": intent.upper()})
    return traces


def field_traffic(count):
    """JSON messages whose reply is a rule over two fields: REVIEW above 100 on the FREE plan and
    above 1,000 on any plan, else APPROVE. Amounts land on both sides of each threshold."""
    traces = []
    for i in range(count):
        amount, plan = (i * 37) % 2000 + 1, ("FREE", "PRO")[i % 2]
        reply = "REVIEW" if amount > (100 if plan == "FREE" else 1000) else "APPROVE"
        traces.append({"text": json.dumps({"amount": amount, "plan": plan}), "reply": reply})
    return traces


REVIEW_TABLE = {"fields": [{"name": "amount", "type": "number", "step": 1},
                           {"name": "plan", "type": "enum", "values": ["FREE", "PRO"]}],
                "rules": [{"if": [{"field": "plan", "in": ["FREE"]}, {"field": "amount", "op": ">", "value": 100}],
                           "then": "REVIEW"},
                          {"if": [{"field": "amount", "op": ">", "value": 1000}], "then": "REVIEW"}],
                "otherwise": "APPROVE"}


def as_samples(traces):
    return [t | {"timestamp": f"2026-12-06T10:{i // 60 % 60:02d}:{i % 60:02d}.{i:06d}Z"} for i, t in enumerate(traces)]


class Home:
    def __init__(self):
        self.root = Path(tempfile.mkdtemp(prefix="kasc-worker-test-"))
        for sub in ("modules", "archive", "compile"):
            (self.root / sub).mkdir()

    def job(self, trigger, samples, examples=(), **extra):
        return {"route_key": ROUTE, "name": extra.pop("name", "rk-abab.int8"), "trigger": trigger,
                "examples": list(examples), "samples": samples, "certify_share": 0.4, "seen": len(samples),
                "round": extra.pop("round", 0), "compiler": {"backend": "analytic", "epsilon": EPSILON, "delta": DELTA},
                "modules_dir": str(self.root / "modules"), "archive_dir": str(self.root / "archive"),
                "job_path": str(self.root / "compile" / "job.json"), "ood_texts": []} | extra

    def module(self, name):
        path = self.root / "modules" / f"{name}.kasc"
        return path, worker.read_abi(path), kb.read_kasc(path)

    def receipt(self, name):
        from safetensors import safe_open

        with safe_open(str(self.root / "modules" / f"{name}.kasc"), "numpy") as artifact:
            return json.loads(artifact.metadata()["kasc.receipt"])

    def close(self):
        shutil.rmtree(self.root, ignore_errors=True)


def certify_set(samples):
    return [s for s in samples if worker.is_certify_sample(s, 0.4)]


class CertifySampleTest(unittest.TestCase):
    def test_a_sample_keeps_its_role_and_certify_samples_never_fit(self):
        samples = as_samples(traffic(["refund", "invoice"], 500))
        job = {"samples": samples, "examples": traffic(["refund"], 5), "certify_share": 0.4}
        fit, certify = worker.split_roles(job)
        self.assertEqual(len(fit) + len(certify), 505)
        self.assertTrue(0.33 < len(certify) / 500 < 0.47, len(certify))
        keys = {(s["timestamp"], s["text"]) for s in certify}
        self.assertFalse(any((s.get("timestamp"), s["text"]) in keys for s in fit))
        self.assertEqual(certify, worker.split_roles(job)[1], "roles depend on nothing but the sample")


class ClassesTest(unittest.TestCase):
    def test_an_empty_reply_is_never_an_answer(self):
        replies = ["REFUND"] * 10 + ["INVOICE"] * 10 + [""] * 10
        self.assertEqual(worker.recurring_classes(replies), {"REFUND", "INVOICE"})
        tool_calls = [{"text": "call the refund tool", "reply": ""}] * 5
        self.assertEqual(worker.cold_examples(tool_calls), ([], []))


class FirstCompileTest(unittest.TestCase):
    def setUp(self):
        self.home = Home()

    def tearDown(self):
        self.home.close()

    def test_the_threshold_kascd_serves_is_the_certified_one(self):
        samples = as_samples(traffic(["refund", "invoice", "login"], 420))
        result = worker.run(self.home.job("full", samples), fake_embed)
        self.assertEqual(result["mode"], "shadow")
        _, abi, tensors = self.home.module(result["module"])
        certificate = self.home.receipt(result["module"])["certificate"]
        self.assertEqual(abi["decide_min"], certificate["threshold"])
        self.assertLessEqual(certificate["bound"], EPSILON)
        self.assertEqual(certificate["grid"], "leave_one_out")
        # What kascd will answer on the certify samples (in float32, as kascd computes) is exactly
        # what was certified.
        held_out = certify_set(samples)
        x = fake_embed([s["text"] for s in held_out]).astype(np.float32)
        decisions = kb.decide(x, tensors, abi["decide_min"])
        answered = decisions != abi["abstain_index"]
        self.assertEqual(int(answered.sum()), certificate["answered"])
        wrong = [abi["output_columns"][d] != s["reply"] for d, s, a in zip(decisions, held_out, answered) if a]
        self.assertEqual(sum(wrong), certificate["errors"])

    def test_replies_the_text_does_not_predict_certify_nothing(self):
        rng = np.random.default_rng(3)
        samples = as_samples([t | {"reply": rng.choice(["HEADS", "TAILS"])} for t in traffic(["toss"], 420)])
        with self.assertRaises(worker.Refused) as refused:
            worker.run(self.home.job("full", samples), fake_embed)
        self.assertIn("no answer threshold certifies error <= 5.0%", str(refused.exception))
        self.assertEqual(refused.exception.gates[0]["name"], "certified_error_bound")
        self.assertEqual(list((self.home.root / "modules").iterdir()), [])



class TableCompileTest(unittest.TestCase):
    """The synthesis LLM (a stand-in here) answers with a decision table."""

    def setUp(self):
        self.home = Home()
        self.prompts = []

    def tearDown(self):
        self.home.close()

    def run_with_spec(self, samples, spec):
        def synthesize(prompt, classes, config, listen):
            self.prompts.append(prompt)
            return kasc_synth.validate(spec, classes)

        job = self.home.job("full", samples)
        job["compiler"] = job["compiler"] | {"backend": "command"}
        with mock.patch.object(worker.kasc_synth, "synthesize", side_effect=synthesize):
            return worker.run(job, fake_embed)

    def test_a_table_compiles_into_an_exact_module_with_a_certificate(self):
        samples = as_samples(field_traffic(420))
        result = self.run_with_spec(samples, {"template": "table", "critical_outputs": ["REVIEW"],
                                              "table": REVIEW_TABLE})
        self.assertEqual((result["template"], result["mode"]), ("table", "shadow"))
        self.assertIn(kt.FORMAT, self.prompts[0])
        self.assertIn('\n{"amount": ', self.prompts[0], "JSON messages are shown as JSON")
        self.assertNotIn('\\"amount\\"', self.prompts[0])
        self.assertNotIn("wsp", self.prompts[0].lower())
        _, abi, tensors = self.home.module(result["module"])
        self.assertEqual(abi["storage"], worker.EXACT_STORAGE)
        self.assertEqual([f["name"] for f in abi["input_schema"]["fields"]], ["amount", "plan"])
        self.assertNotIn("router_u", tensors, "a table module has no Stage 2 gate")
        self.assertFalse(tensors["w0"][:DIM].any(), "the layers ignore the embedding")
        receipt = self.home.receipt(result["module"])
        self.assertEqual(receipt["table_check"]["mismatches"], 0)
        self.assertEqual(receipt["certificate"]["grid"], "in_sample")
        self.assertEqual(receipt["certificate"]["errors"], 0)
        # kascd answers every certify sample, each exactly as the rule does.
        held_out = certify_set(samples)
        x, rows = worker.module_inputs([s["text"] for s in held_out], abi["input_schema"], fake_embed)
        self.assertEqual(len(rows), len(held_out))
        given = [abi["output_columns"][d] for d in kb.decide(x, tensors, abi["decide_min"])]
        self.assertEqual(given, [s["reply"] for s in held_out])

    def test_a_table_that_cannot_be_compiled_degrades_to_embed_head(self):
        # A table for another route: its answers are not this route's replies.
        result = self.run_with_spec(as_samples(traffic(["refund", "invoice", "login"], 420)),
                                    {"template": "table", "table": REVIEW_TABLE})
        self.assertEqual(result["template"], "embed_head")
        refused = self.home.receipt(result["module"])["table_refused"]
        self.assertIn("answer 'REVIEW' is not one of the route's replies", refused)


class RecompileTest(unittest.TestCase):
    """Round 0 knows refunds and invoices; later traffic adds logins and prose it never saw."""

    def setUp(self):
        self.home = Home()
        self.first = as_samples(traffic(["refund", "invoice"], 300))
        self.active = worker.run(self.home.job("full", self.first), fake_embed)["module"]

    def tearDown(self):
        self.home.close()

    def recompile(self, samples, examples):
        path = self.home.root / "modules" / f"{self.active}.kasc"
        job = self.home.job("recompile", samples, examples, name="rk-abab.r1.int8", round=1,
                            replaces={"name": self.active, "path": str(path)})
        return worker.run(job, fake_embed)

    def test_a_recompile_learns_what_was_declined_and_replaces_the_active_module(self):
        later = traffic(["refund", "invoice", "login"], 900, start=300, prose_every=7)
        samples = self.first + as_samples(later[::3])
        declined = [t for t in later if not t["reply"] in ("REFUND", "INVOICE")]
        result = self.recompile(samples, declined)
        self.assertEqual((result["mode"], result["replaces"]), ("active", self.active))
        self.assertTrue(result["replaced_because"].startswith("replaced by rk-abab.r1.int8"), result)
        path, abi, tensors = self.home.module(result["module"])
        self.assertIn("LOGIN", abi["output_columns"])
        self.assertEqual(abi["mode"], "active")
        self.assertNotIn("router_u", tensors, "a recompiled module has no Stage 2 gate")
        from safetensors import safe_open

        with safe_open(str(path), "numpy") as artifact:
            self.assertNotIn("stage2", json.loads(artifact.metadata()["kasc.router"]))
            receipt = json.loads(artifact.metadata()["kasc.receipt"])
        self.assertGreater(receipt["abstain_examples"], 0, "prose replies train the ABSTAIN column")
        self.assertLessEqual(receipt["certificate"]["bound"], EPSILON)
        self.assertGreater(receipt["certificate"]["coverage"], receipt["replaces"]["coverage"])
        self.assertEqual((receipt["round"], receipt["regime"]), (1, "recompile"))
        # Prose stays upstream: the ABSTAIN column outscores every answer on open questions.
        prose = fake_embed([f"{OPEN_QUESTION} {i}" for i in range(5000, 5100)])
        self.assertLess(np.mean(kb.decide(prose, tensors, abi["decide_min"]) != abi["abstain_index"]), 0.1)

    def test_a_recompile_that_answers_no_more_than_a_sound_active_module_is_refused(self):
        same = as_samples(traffic(["refund", "invoice"], 300, start=300))
        everything = (1.0, 0.01, {"name": self.active, "coverage": 1.0})
        with mock.patch.object(worker, "replaced_module", return_value=everything), \
                self.assertRaises(worker.Refused) as refused:
            self.recompile(self.first + same, [])
        failing = [g["name"] for g in refused.exception.gates if not g["passed"]]
        self.assertEqual(failing, ["beats_active_module"])
        self.assertFalse((self.home.root / "modules" / "rk-abab.r1.int8.kasc").exists())


class NonFiniteTensorTest(unittest.TestCase):
    def test_a_candidate_with_a_non_finite_tensor_is_refused(self):
        tensors = {"w0": np.array([[1.0, np.nan]]), "b0": np.zeros(2), "router_tau": np.array([np.inf])}
        passing = [{"name": "certified_error_bound", "value": 0.01, "threshold": "<= 0.05", "passed": True}]
        candidate = (tensors, {}, {}, {}, passing, "payload")
        job = {"route_key": ROUTE, "trigger": "full", "examples": [], "samples": [], "seen": 0, "round": 0}
        with mock.patch.dict(worker.COMPILE_PATHS, {"full": mock.Mock(return_value=candidate)}), \
                mock.patch.object(worker, "install") as install:
            with self.assertRaises(worker.Refused) as refused:
                worker.run(job, embed=None)
        self.assertIn("non-finite tensors router_tau, w0", str(refused.exception))
        install.assert_not_called()


if __name__ == "__main__":
    if sys.platform == "darwin":
        np.seterr(divide="ignore", over="ignore", invalid="ignore")  # as the worker's main() does
    unittest.main(verbosity=2)
