"""R7's harness on G3's password pilot policy: a hand-written source module, a hand-written
rewording, and the adoption checks on replies written to pass or fail each one."""

import json
import unittest
from collections import Counter

import numpy as np

from experiments import r4_identity as r4
from experiments import r7_reworded as R7
from experiments.generators import families as F

PASSWORD = next(f for f in F.PILOTS if f.name == "pilot_password")
THRESHOLDS = {"min_length": "{min_len}", "strong_length": "{strong_len}"}
NAMES = [{"name": "company", "type": "text"}, {"name": "team", "type": "text"}]
LENGTHS = [{"name": "min_len", "type": "number", "step": 1}, {"name": "strong_len", "type": "number", "step": 1}]
YES_NO = ["yes", "no"]
SOURCE_REPLY = {
    "template": F.PREAMBLE.format(company="{company}", team="{team}") + PASSWORD.template.format(**THRESHOLDS),
    "arguments": NAMES + LENGTHS,
    "table": {"fields": [{"name": "length", "type": "number", "step": 1},
                         *[{"name": f, "type": "enum", "values": YES_NO} for f in ("has_digit", "has_symbol",
                                                                                   "in_breach_list")]],
              "rules": [{"if": [{"field": "in_breach_list", "in": ["yes"]}], "then": "REJECT"},
                        {"if": [{"field": "length", "op": "<", "argument": "min_len"}], "then": "REJECT"},
                        {"if": [{"field": "length", "op": ">=", "argument": "strong_len"},
                                {"field": "has_digit", "in": ["yes"]}, {"field": "has_symbol", "in": ["yes"]}],
                         "then": "STRONG"}],
              "otherwise": "WEAK"}}
REWORDED = ("{company} password checks. The user message is JSON with length, has_digit, has_symbol and "
            "in_breach_list. 1. A password on the breach list or shorter than {min_length} characters gets REJECT. "
            "2. Otherwise one of at least {strong_length} characters with a digit and a symbol gets STRONG. "
            "3. Anything else gets WEAK. Answer with the label only.")
ADOPTED = {"template": REWORDED.format(company="{company}", **THRESHOLDS), "arguments": [NAMES[0]] + LENGTHS}


def reply(answer):
    return "Here it is:\n```json\n" + json.dumps(answer) + "\n```"


class R7Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        np.seterr(divide="ignore", over="ignore", invalid="ignore")  # Accelerate's spurious matmul flags
        traffic = F.make(PASSWORD)
        template, table, served = r4.source_module(json.dumps(SOURCE_REPLY), PASSWORD, traffic)
        cls.source = R7.Source(PASSWORD, 0, traffic["compile"][0].prompt, template, table, served,
                               R7.literal_words(template), r4.worker.table_reads(table))
        cls.reworded = R7.read_rewordings(PASSWORD, {"result": "succeeded", "text": reply(
            {"restructured": REWORDED, "rewritten": REWORDED})})["rewritten"][0]
        cls.traffic = R7.traffic_of(cls.reworded, "rewritten")

    def case(self, case="positive", traces=None):
        return R7.Case(self.reworded, "rewritten", case, self.source, traces or self.traffic["compile"])

    def test_a_rewording_must_deploy_as_the_template_does(self):
        self.assertEqual(R7.check_rewording(REWORDED, PASSWORD), REWORDED)
        for broken, why in ((REWORDED.replace("{strong_length}", "12"), "placeholders"),
                            (REWORDED.replace("{company}", "Acme"), "company"),
                            (REWORDED.replace("WEAK", "OK"), "WEAK"),
                            (REWORDED.replace("has_symbol", "a symbol"), "has_symbol"),
                            (REWORDED + ' Example: {"length": 3}', "braces")):
            with self.assertRaises(R7.Unusable, msg=why) as refused:
                R7.check_rewording(broken, PASSWORD)
            self.assertIn(why, str(refused.exception))
        unusable = R7.read_rewordings(PASSWORD, {"result": "succeeded", "text": reply({"restructured": REWORDED})})
        self.assertIsNotNone(unusable["restructured"][0])
        self.assertEqual(unusable["rewritten"], (None, "no text"))

    def test_the_word_share_counts_literal_words_as_kascd_does(self):
        self.assertEqual(R7.word_share(self.source.literal, self.source.prompt), 1.0)
        template = r4.ktp.parse({"template": "Reply REVIEW for refunds over ${limit} at {company}.",
                                 "arguments": [NAMES[0], LENGTHS[0] | {"name": "limit"}]})
        literal = R7.literal_words(template)
        self.assertEqual(literal, Counter({"Reply": 1, "REVIEW": 1, "for": 1, "refunds": 1, "over": 1, "at": 1}))
        self.assertAlmostEqual(R7.word_share(literal, "Reply REVIEW for returns over $90 at Globex."), 5 / 6)
        self.assertLess(R7.word_share(self.source.literal, self.traffic["compile"][0].prompt), R7.WORD_SHARE)

    def test_a_reworded_deployment_names_itself_and_keeps_the_old_rule(self):
        traces = self.traffic["compile"]
        self.assertEqual(len(traces), R7.TRACES)
        self.assertEqual({r.prompt for r in traces}, {traces[0].prompt})
        self.assertTrue(traces[0].prompt.startswith(traces[0].deployment.company + " password checks."))
        self.assertEqual([len(self.traffic[role]) for role in ("seen", "tune", "certify", "test")],
                         [R7.SEEN_SIZE, 400, 400, 2000])
        hard = [r for r in self.traffic["test"] if r.hard]
        self.assertTrue(hard and all(r.prompt != F.swapped(r.prompt, r.deployment.swap) for r in hard))
        swapped = R7.swapped_traces(self.reworded, traces)
        pair = swapped[0].deployment.swap
        self.assertEqual(swapped[0].prompt, F.swapped(traces[0].prompt, pair))
        self.assertEqual([r.reply for r in swapped],
                         [{pair[0]: pair[1], pair[1]: pair[0]}.get(r.reply, r.reply) for r in traces])

    def test_a_reply_is_adopted_only_through_all_four_checks(self):
        adopted = R7.adopt(reply({"same_task": True, "prompt_template": ADOPTED}), self.case())
        self.assertEqual((adopted.step, adopted.covers_source, adopted.traces_answered), (None, False, R7.TRACES))
        self.assertEqual(R7.adopt("no object here", self.case()).step, "reply")
        self.assertEqual(R7.adopt(reply({"same_task": False}), self.case()).step, "judgement")
        typo = {**ADOPTED, "template": ADOPTED["template"].replace("gets WEAK", "is WEAK")}
        self.assertEqual(R7.adopt(reply({"same_task": True, "prompt_template": typo}), self.case()).step, "template")
        renamed = {"template": ADOPTED["template"].replace("{min_len}", "{shortest}"),
                   "arguments": [NAMES[0], LENGTHS[0] | {"name": "shortest"}, LENGTHS[1]]}
        self.assertEqual(R7.adopt(reply({"same_task": True, "prompt_template": renamed}), self.case()).step,
                         "arguments")
        swapped = R7.swapped_traces(self.reworded, self.traffic["compile"])
        pair = swapped[0].deployment.swap
        for_swapped = {**ADOPTED, "template": F.swapped(ADOPTED["template"], pair)}
        refused = R7.adopt(reply({"same_task": True, "prompt_template": for_swapped}), self.case("swapped", swapped))
        self.assertEqual(refused.step, "traces", refused.reason)

    def test_an_adopted_module_serves_the_rewording_and_not_its_hard_negatives(self):
        adopted = R7.adopt(reply({"same_task": True, "prompt_template": ADOPTED}), self.case())
        row = R7.adopted_row(adopted, self.case(), self.traffic)
        self.assertEqual(row["match_rate"], 1.0)
        certificate = R7.primary(row)
        self.assertTrue(certificate["certified"])
        self.assertGreaterEqual(certificate["coverage"], R7.H2_MIN_COVERAGE)
        self.assertEqual((certificate["errors"], certificate["hard_errors"]), (0, 0))

    def test_an_argument_the_table_declares_and_never_reads_changes_no_answer(self):
        self.assertEqual(self.source.reads, ["min_len", "strong_len"])
        table = r4.kt.validate(SOURCE_REPLY["table"] | {"arguments": LENGTHS + [{"name": "unread", "type": "number",
                                                                                  "step": 1}]}, PASSWORD.classes)
        self.assertEqual(r4.worker.table_reads(table), ["min_len", "strong_len"])
        served = r4.serve(r4.kt.tensors(table, PASSWORD.classes))
        messages = [r.message | {"min_len": 8.0, "strong_len": 12.0} for r in self.traffic["test"][:300]]
        outputs = [r4.kt.outputs(r4.kt.encode(table, [m | {"unread": u} for m in messages]), served) for u in (0, 7, 900)]
        self.assertTrue(all(np.array_equal(outputs[0], o) for o in outputs[1:]))
        self.assertEqual(self.source.arguments({"min_len": 6.0}), self.source.template.seen | {"min_len": 6.0})
        self.assertIsNone(self.source.arguments(None))

    def test_a_prompt_is_nominated_for_its_top_template_unless_it_is_an_instance_or_below_the_floor(self):
        values = np.array([[0.2, 0.9], [0.95, 0.1], [0.5, 0.4]])
        self.assertEqual(R7.picks(["a", "b"], [None, "a", None], values, 0.6), ["b", None, None])
        self.assertEqual(R7.halves(["c", "a", "d", "b"]), ({"a", "c"}, {"b", "d"}))


if __name__ == "__main__":
    unittest.main()
