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
import kasc_reply as kr  # noqa: E402
import kasc_synth  # noqa: E402
import kasc_table as kt  # noqa: E402
import kasc_template as ktp  # noqa: E402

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


def desk_prompt(company, limit):
    return f"You work for {company}'s refunds desk. Reply REVIEW for refunds over ${limit}, else reply APPROVE."


def desk_traffic(count, limit):
    """JSON messages with an amount; the reply is REVIEW above the deployment's limit."""
    return [{"text": json.dumps({"amount": (i * 37) % 400 + 1}), "reply": "REVIEW" if (i * 37) % 400 + 1 > limit
             else "APPROVE"} for i in range(count)]


DESK_TABLE = {"fields": [{"name": "amount", "type": "number", "step": 1}],
              "rules": [{"if": [{"field": "amount", "op": ">", "argument": "limit"}], "then": "REVIEW"}],
              "otherwise": "APPROVE"}
DESK_TEMPLATE = {"template": desk_prompt("{company}", "{limit}"),
                 "arguments": [{"name": "company", "type": "text"}, {"name": "limit", "type": "number", "step": 1}]}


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



class SpecTest(unittest.TestCase):
    """Runs the full path with the synthesis LLM (a stand-in) answering a given spec."""

    def setUp(self):
        self.home = Home()
        self.prompts = []

    def tearDown(self):
        self.home.close()

    def run_with_spec(self, samples, spec, **job):
        def synthesize(prompt, classes, config, listen):
            self.prompts.append(prompt)
            return kasc_synth.validate(spec, classes)

        job = self.home.job("full", samples, **job)
        job["compiler"] = job["compiler"] | {"backend": "command"}
        with mock.patch.object(worker.kasc_synth, "synthesize", side_effect=synthesize):
            return worker.run(job, fake_embed)


class TableCompileTest(SpecTest):
    """The synthesis LLM answers with a decision table."""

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


def wrapped(traces, every):
    """Every `every`-th reply carries reasoning on a line before its label, as Claude wrote 0.46%
    of one route's replies in U1 (docs/V2_PROPOSAL.md 8.2)."""
    return [t | {"reply": f"Request {i} checked against the limit.\n\n{t['reply']}"} if i % every == 0 else t
            for i, t in enumerate(traces)]


class ReplyFormatTest(SpecTest):
    """A route whose upstream wraps 1 reply in 110 in prose, at epsilon 2%: 4 of its 406 certify
    samples are wrapped, a near miss when replies are compared as text."""

    STRICT = {"backend": "analytic", "epsilon": 0.02, "delta": DELTA}

    def setUp(self):
        super().setUp()
        self.samples = as_samples(wrapped(field_traffic(1000), 110))
        self.wrapped_certify = sum("\n" in s["reply"] for s in certify_set(self.samples))

    def test_a_label_route_reads_the_label_on_the_last_line(self):
        result = self.run_with_spec(self.samples, {"template": "table", "table": REVIEW_TABLE, "reply_format": "label"},
                                    compiler=self.STRICT)
        _, abi, _ = self.home.module(result["module"])
        receipt = self.home.receipt(result["module"])
        self.assertEqual((abi["reply_format"], receipt["reply_format"]), ("label", "label"))
        self.assertEqual(receipt["certificate"]["errors"], 0)
        wrapped_fit = sum("\n" in s["reply"] for s in self.samples) - self.wrapped_certify
        self.assertEqual(receipt["read_from_last_line"], wrapped_fit)
        self.assertGreaterEqual(receipt["bare_label_share"], kr.MIN_BARE_LABEL_SHARE)
        self.assertEqual(receipt["synthesis_spec"]["reply_format"], "label")

    def test_compared_as_text_the_same_route_is_a_near_miss_that_says_what_it_tried(self):
        with self.assertRaises(worker.Refused) as refused:
            self.run_with_spec(self.samples, {"template": "table", "table": REVIEW_TABLE}, compiler=self.STRICT)
        facts = refused.exception.facts
        self.assertEqual(facts["evidence"], {"answered": 406, "errors": self.wrapped_certify})
        self.assertEqual((self.wrapped_certify, facts["retry_growth"]), (4, 1.5))
        self.assertEqual((facts["attempt"]["template"], facts["attempt"]["synthesis_spec"]["reply_format"]),
                         ("table", "text"))
        self.assertNotIn("table_refused", facts["attempt"])
        self.assertIn("4 of 406 answered wrong", str(refused.exception))

    def test_a_refusal_names_the_module_built_not_only_the_one_asked_for(self):
        unknown_field = {**REVIEW_TABLE, "fields": [{"name": "total", "type": "number", "step": 1}]}
        with self.assertRaises(worker.Refused) as refused:
            self.run_with_spec(self.samples, {"template": "table", "table": unknown_field}, compiler=self.STRICT)
        attempt = refused.exception.facts["attempt"]
        self.assertEqual((attempt["template"], attempt["synthesis_spec"]["template"]), ("embed_head", "table"))
        self.assertIn("a condition names one of the fields", attempt["table_refused"])

    def test_a_label_declaration_the_replies_do_not_bear_out_is_dropped(self):
        classes = {"REVIEW", "APPROVE", "why\n\nREVIEW"}  # a wrapped reply that recurs is still no label
        replies = ["REVIEW"] * 8 + ["why\n\nREVIEW"] * 2
        reading, facts = worker.reply_reading({"reply_format": "label"}, replies, classes)
        self.assertEqual(reading, kr.Reading())
        self.assertIn("80.0% of fit replies are a bare label", facts["reply_format_refused"])
        reading, facts = worker.reply_reading({"reply_format": "label"}, ["REVIEW"] * 9 + replies[-1:], classes)
        self.assertEqual((reading.format, reading.labels, facts["read_from_last_line"]),
                         ("label", {"REVIEW", "APPROVE"}, 1))

    def test_an_unknown_reply_format_is_no_spec(self):
        with self.assertRaises(kasc_synth.Unavailable):
            kasc_synth.validate({"template": "embed_head", "reply_format": "html"}, {"A", "B"})
        self.assertEqual(kasc_synth.validate({"template": "embed_head"}, {"A", "B"})["reply_format"], "text")


class ColdPathTest(unittest.TestCase):
    def test_a_repeated_json_message_is_no_cold_prototype(self):
        repeated_json = [{"text": json.dumps({"amount": 120}), "reply": "REVIEW"}] * 3
        repeated_text = [{"text": "where is my parcel", "reply": "SHIPPING"}] * 3
        self.assertEqual(worker.cold_examples(repeated_json + repeated_text), (["where is my parcel"], ["SHIPPING"]))


class TemplateCompileTest(SpecTest):
    """The table comes with the route's system prompt as a template (template routes)."""

    def test_a_template_module_reads_each_deployments_limit_from_its_prompt(self):
        samples = as_samples(desk_traffic(420, 100))
        spec = {"template": "table", "table": DESK_TABLE, "prompt_template": DESK_TEMPLATE}
        result = self.run_with_spec(samples, spec, system=desk_prompt("Acme", 100), response_format=None)
        self.assertEqual((result["template"], result["mode"]), ("table", "shadow"))
        self.assertIn(ktp.FORMAT, self.prompts[0])
        _, abi, tensors = self.home.module(result["module"])
        self.assertIsNone(abi["route_key"], "kascd derives a template module's route")
        self.assertEqual(abi["prompt_template"], {"template": DESK_TEMPLATE["template"], "response_format": "",
                                                  "arguments": ktp.parse(DESK_TEMPLATE).to_json()["arguments"]})
        self.assertEqual(abi["input_schema"]["arguments"], [{"name": "limit", "encoding": "number"}])
        receipt = self.home.receipt(result["module"])
        self.assertEqual((receipt["source_route_key"], receipt["source_arguments"]),
                         (ROUTE, {"company": "Acme", "limit": 100.0}))
        self.assertEqual((receipt["certificate"]["deployments"], receipt["certificate"]["errors"]), (1, 0))
        # Another deployment's limit, read from its own prompt, moves every answer with it.
        texts = [s["text"] for s in samples]
        for limit in (40, 100, 250):
            x, rows = worker.module_inputs(texts, abi["input_schema"], fake_embed, {"limit": float(limit)})
            given = [abi["output_columns"][d] for d in kb.decide(x, tensors, abi["decide_min"])]
            self.assertEqual(given, [t["reply"] for t in desk_traffic(420, limit)], limit)

    def test_a_template_that_does_not_fit_the_route_prompt_leaves_a_prompt_route(self):
        unfit = {**DESK_TEMPLATE, "template": DESK_TEMPLATE["template"].replace("refunds desk", "returns desk")}
        job = {"system": desk_prompt("Acme", 100)}
        template, why = worker.route_template(job, {"template": "table", "prompt_template": unfit})
        self.assertIsNone(template)
        self.assertIn("does not match", why)
        self.assertEqual(worker.route_template(job, {"template": "embed_head", "prompt_template": DESK_TEMPLATE}),
                         (None, None), "only a table spec carries a template")
        # A table that reads an argument has nothing to read it from without its template.
        texts = [t["text"] for t in desk_traffic(40, 100)]
        with self.assertRaises(kt.BadTable) as caught:
            worker.table_candidate(DESK_TABLE, texts, np.zeros(40, dtype=int), ["APPROVE", "REVIEW"], fake_embed,
                                   None, None)
        self.assertIn("limit", str(caught.exception))
        # One that reads none serves the route's own prompt, as before.
        fixed = {**DESK_TABLE, "rules": [{"if": [{"field": "amount", "op": ">", "value": 100}], "then": "REVIEW"}]}
        result = self.run_with_spec(as_samples(desk_traffic(420, 100)),
                                    {"template": "table", "table": fixed, "prompt_template": unfit}, **job)
        _, abi, _ = self.home.module(result["module"])
        self.assertEqual((result["template"], abi["route_key"]), ("table", ROUTE))
        self.assertNotIn("prompt_template", abi)
        self.assertIn("does not match", self.home.receipt(result["module"])["template_refused"])


def desk_variant(company, desk, limit):
    return f"You work for {company}'s {desk} desk. Reply REVIEW for refunds over ${limit}, else reply APPROVE."


REWORDED_TEMPLATE = {"template": "Refund requests at {company}: anything above ${limit} needs REVIEW; reply APPROVE "
                                 "otherwise.",
                     "arguments": [{"name": "company", "type": "text"}, {"name": "limit", "type": "number", "step": 1}]}
REWORDED_GLOBEX = REWORDED_TEMPLATE["template"].replace("{company}", "Globex").replace("{limit}", "250")
REVISED_TEMPLATE = {"template": desk_variant("{company}", "{desk}", "{limit}"),
                    "arguments": [{"name": "company", "type": "text"}, {"name": "desk", "type": "text"},
                                  {"name": "limit", "type": "number", "step": 1}]}


class ReviseTest(SpecTest):
    """Acme's refunds desk is served by a template that kept "refunds desk" literal; Globex's
    returns desk is a near miss (docs/V2_PROPOSAL.md 8.3)."""

    def setUp(self):
        super().setUp()
        self.source = as_samples(desk_traffic(420, 100))
        spec = {"template": "table", "table": DESK_TABLE, "prompt_template": DESK_TEMPLATE}
        self.old = self.run_with_spec(self.source, spec, system=desk_prompt("Acme", 100), response_format=None)["module"]
        self.globex = desk_variant("Globex", "returns", 250)

    def revise(self, answer, system=None, traffic=None):
        job = self.home.job("revise", self.source, traffic or desk_traffic(5, 250), name="rk-cdcd.int8",
                            system=system or self.globex,
                            revises={"name": self.old, "path": str(self.home.module(self.old)[0]),
                                     "source_route_key": ROUTE},
                            source={"system": desk_prompt("Acme", 100), "response_format": None})
        job["compiler"] = job["compiler"] | {"backend": "command"}
        with mock.patch.object(worker.kasc_synth, "ask", side_effect=lambda prompt, *_: self.prompts.append(prompt)
                               or json.dumps(answer)):
            return worker.run(job, fake_embed)

    def test_a_revision_covers_both_prompts_with_the_old_table_on_the_source_samples(self):
        result = self.revise({"same_task": True, "prompt_template": REVISED_TEMPLATE})
        self.assertEqual((result["module"], result["mode"], result["regime"]), ("rk-cdcd.int8", "shadow", "revise"))
        self.assertIn(self.globex, self.prompts[-1])
        self.assertIn(desk_prompt("Acme", 100), self.prompts[-1])
        _, abi, tensors = self.home.module("rk-cdcd.int8")
        revised = ktp.parse(abi["prompt_template"])
        self.assertEqual(ktp.match(revised, self.globex), {"company": "Globex", "desk": "returns", "limit": 250.0})
        self.assertEqual(ktp.match(revised, desk_prompt("Acme", 100))["desk"], "refunds")
        receipt = self.home.receipt("rk-cdcd.int8")
        self.assertEqual((receipt["revises"], receipt["covers_route_key"]), (self.old, ROUTE))
        self.assertEqual((receipt["source_route_key"], receipt["certificate"]["errors"]), (ROUTE, 0))
        self.assertEqual(receipt["table"], self.home.receipt(self.old)["table"], "the old table, unchanged")
        # Globex's requests, read at Globex's own limit.
        traffic = desk_traffic(200, 250)
        x, _ = worker.module_inputs([t["text"] for t in traffic], abi["input_schema"], fake_embed, {"limit": 250.0})
        given = [abi["output_columns"][d] for d in kb.decide(x, tensors, abi["decide_min"])]
        self.assertEqual(given, [t["reply"] for t in traffic])

    def test_a_different_task_or_a_template_that_misses_the_new_prompt_is_refused(self):
        with self.assertRaises(worker.Refused) as refused:
            self.revise({"same_task": False})
        self.assertIn("different task", str(refused.exception))
        with self.assertRaises(worker.Refused) as refused:
            self.revise({"same_task": True, "prompt_template": DESK_TEMPLATE})
        self.assertIn("does not match the new deployment's prompt", str(refused.exception))
        dropped_limit = {**REVISED_TEMPLATE, "template": desk_variant("{company}", "{desk}", "250"),
                         "arguments": REVISED_TEMPLATE["arguments"][:2]}
        with self.assertRaises(worker.Refused) as refused:
            self.revise({"same_task": True, "prompt_template": dropped_limit})
        self.assertIn("does not declare the table's argument limit", str(refused.exception), "250 is literal")

    def test_a_reworded_prompt_is_adopted_certified_at_the_source_values_and_served_at_its_own(self):
        result = self.revise({"same_task": True, "prompt_template": REWORDED_TEMPLATE}, system=REWORDED_GLOBEX)
        self.assertEqual((result["module"], result["mode"], result["regime"]), ("rk-cdcd.int8", "shadow", "adopt"))
        self.assertIn('The decision table reads these arguments: ["limit"]', self.prompts[-1])
        _, abi, tensors = self.home.module("rk-cdcd.int8")
        adopted = ktp.parse(abi["prompt_template"])
        self.assertEqual(ktp.match(adopted, REWORDED_GLOBEX), {"company": "Globex", "limit": 250.0})
        self.assertIsNone(ktp.match(adopted, desk_prompt("Acme", 100)), "an adoption serves the new wording only")
        receipt = self.home.receipt("rk-cdcd.int8")
        self.assertEqual((receipt["regime"], receipt["revises"], receipt["covers_traces"]),
                         ("adopt", self.old, {"answered": 5, "disagreeing": 0}))
        self.assertEqual((receipt["source_arguments"]["limit"], receipt["certificate"]["errors"]), (100.0, 0),
                         "certified on Acme's samples at Acme's own limit")
        self.assertEqual(receipt["table"], self.home.receipt(self.old)["table"], "the old table, unchanged")
        traffic = desk_traffic(200, 250)
        x, _ = worker.module_inputs([t["text"] for t in traffic], abi["input_schema"], fake_embed, {"limit": 250.0})
        given = [abi["output_columns"][d] for d in kb.decide(x, tensors, abi["decide_min"])]
        self.assertEqual(given, [t["reply"] for t in traffic])

    def test_a_template_whose_module_disagrees_with_the_new_deployments_traces_is_refused(self):
        swap = {"REVIEW": "APPROVE", "APPROVE": "REVIEW"}
        swapped = {**REWORDED_TEMPLATE, "template": REWORDED_TEMPLATE["template"].replace("REVIEW", "§").replace(
            "APPROVE", "REVIEW").replace("§", "APPROVE")}
        system = swapped["template"].replace("{company}", "Globex").replace("{limit}", "250")
        traffic = [t | {"reply": swap[t["reply"]]} for t in desk_traffic(5, 250)]
        with self.assertRaises(worker.Refused) as refused:
            self.revise({"same_task": True, "prompt_template": swapped}, system=system, traffic=traffic)
        self.assertIn("disagrees with 5 of the 5 traces of the new deployment", str(refused.exception))

    def test_a_new_template_must_declare_the_arguments_the_table_reads_as_they_were(self):
        reworded = "Refund requests at {company}: anything above ${limit} needs REVIEW; reply APPROVE otherwise."
        limit = {"name": "limit", "type": "number", "step": 1}
        kept = ktp.parse({"template": reworded, "arguments": [{"name": "company", "type": "text"}, limit]})
        worker.table_arguments_kept(kept, DESK_TEMPLATE, ["limit"])  # the text argument is not read
        for changed in ({**limit, "step": 5}, {**limit, "name": "cap"}, {"name": "limit", "type": "text"}):
            template = {"template": reworded.replace("{limit}", "{" + changed["name"] + "}"),
                        "arguments": [{"name": "company", "type": "text"}, changed]}
            with self.assertRaises(worker.Refused, msg=changed):
                worker.table_arguments_kept(ktp.parse(template), DESK_TEMPLATE, ["limit"])
            worker.table_arguments_kept(ktp.parse(template), DESK_TEMPLATE, [])  # declared, never read
        self.assertEqual(worker.table_reads(self.home.receipt(self.old)["table"]), ["limit"])
        prompt = worker.revision_prompt({"examples": [], "source": {"system": desk_prompt("Acme", 100)},
                                         "system": reworded}, DESK_TEMPLATE, ["limit"])
        self.assertIn("whatever its wording", prompt)
        self.assertIn('The decision table reads these arguments: ["limit"]', prompt)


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
