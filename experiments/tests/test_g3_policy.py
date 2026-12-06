"""G3's pipeline on hand-written replies, before any model is asked: a correct table and a correct
v1 script certify the whole route, a table one comparison off is not exact, and the budget never
lets a batch's worst case exceed what is left."""

import json
import unittest

import numpy as np

from experiments import g3_policy as g3
from experiments.generators import policies as P

PARKING_TABLE = {
    "fields": [{"name": "hours", "type": "number", "step": 0.25},
               {"name": "vehicle", "type": "enum", "values": ["car", "motorcycle", "truck"]},
               {"name": "resident", "type": "enum", "values": ["yes", "no"]},
               {"name": "day", "type": "enum", "values": ["weekday", "weekend"]}],
    "rules": [{"if": [{"field": "hours", "op": "<=", "value": 0.5}], "then": "FREE"},
              {"if": [{"field": "resident", "in": ["yes"]}, {"field": "vehicle", "not_in": ["truck"]}], "then": "FLAT"},
              {"if": [{"field": "hours", "op": ">", "value": 12}], "then": "DAILY_MAX"},
              {"if": [{"field": "day", "in": ["weekend"]}, {"field": "hours", "op": "<=", "value": 3}], "then": "FLAT"}],
    "otherwise": "HOURLY",
}

PASSWORD_SCRIPT = """
import kasc_wsp as wsp
job = wsp.read_payload()
f = wsp.index(job)
h = wsp.Layer(len(job["features"]))
short = h.below(f["length"], wsp.norm(job, "length", 7.5))
long_ = h.above(f["length"], wsp.norm(job, "length", 11.5))
breach, digit, symbol = h.copy(f["in_breach_list=yes"]), h.copy(f["has_digit=yes"]), h.copy(f["has_symbol=yes"])
h2 = wsp.Layer(h.width)
reject = h2.any_of([short, breach])
strong = h2.all_of([long_, digit, symbol])
out = wsp.Layer(h2.width)
out.copy(reject)
out.unit({strong: 1.0, reject: -1.0})
out.unit({reject: -1.0, strong: -1.0}, 1.0)
wsp.emit([h, h2, out])
"""
PASSWORD_SPEC = {"template": "exact_wsp", "output_columns": ["REJECT", "STRONG", "WEAK"],
                 "input_schema": {"text_field": None, "fields": [
                     {"name": "length", "encoding": "number"},
                     {"name": "has_digit", "encoding": "one_hot", "values": ["yes", "no"]},
                     {"name": "has_symbol", "encoding": "one_hot", "values": ["yes", "no"]},
                     {"name": "in_breach_list", "encoding": "one_hot", "values": ["yes", "no"]}]},
                 "wsp_script": PASSWORD_SCRIPT}


def primary(row):
    return next(c for c in row["certificates"] if c["epsilon"] == g3.PRIMARY_EPSILON)


class G3PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        np.seterr(divide="ignore", over="ignore", invalid="ignore")
        cls.parking, cls.password = P.PILOTS
        cls.parking_traffic, cls.password_traffic = P.make(cls.parking), P.make(cls.password)

    def test_a_correct_table_is_exact_and_certifies_every_request(self):
        row = g3.evaluate(g3.table_module(PARKING_TABLE, self.parking.classes, self.parking_traffic),
                          self.parking_traffic)
        self.assertTrue(row["exact"], row)
        self.assertTrue(primary(row)["certified"])
        self.assertEqual(primary(row)["coverage"], 1.0)
        self.assertEqual(primary(row)["errors"], 0)

    def test_a_table_one_comparison_off_is_not_exact(self):
        wrong = json.loads(json.dumps(PARKING_TABLE))
        wrong["rules"][0]["if"][0]["op"] = "<"  # FREE only below 0.5 hours: 0.5 itself is now billed
        row = g3.evaluate(g3.table_module(wrong, self.parking.classes, self.parking_traffic), self.parking_traffic)
        self.assertFalse(row["exact"])
        self.assertLess(row["agreement"], 1.0)
        self.assertLessEqual(primary(row)["risk"], 0.02 + 1e-9 if primary(row)["certified"] else 1.0)

    def test_a_correct_v1_script_is_exact(self):
        text = "Here is the spec:\n" + json.dumps(PASSWORD_SPEC)
        row = g3.evaluate(g3.script_module(text, self.password.classes, self.password_traffic), self.password_traffic)
        self.assertTrue(row["built"], row)
        self.assertTrue(row["exact"], row)
        self.assertEqual(primary(row)["coverage"], 1.0)

    def test_a_reply_without_json_builds_nothing(self):
        built = g3.script_module("I cannot do that.", self.password.classes, self.password_traffic)
        self.assertIsNotNone(built.error)
        self.assertFalse(g3.evaluate(built, self.password_traffic)["built"])

    def test_the_tree_baseline_builds_a_checked_table(self):
        row = g3.evaluate(g3.tree_module(self.parking.classes, self.parking_traffic, 512), self.parking_traffic)
        self.assertTrue(row["built"], row)
        self.assertGreater(row["agreement"], 0.9)

    def test_the_prompt_shows_the_route_and_64_examples_and_no_rule_code(self):
        prompt = g3.prompt_for("table", self.parking, self.parking_traffic)
        self.assertIn(self.parking.system, prompt)
        self.assertEqual(prompt.count(" -> \""), g3.PROMPT_EXAMPLES)
        self.assertNotIn("def parking", prompt)
        self.assertIn("exact_wsp", g3.prompt_for("script", self.parking, self.parking_traffic))


class BudgetTest(unittest.TestCase):
    def test_a_batch_never_exceeds_the_room_left(self):
        self.assertEqual(g3.affordable([0.17] * 100, 9.3), 40)  # CHUNK caps it
        self.assertEqual(g3.affordable([0.17] * 100, 1.0), 5)
        self.assertEqual(g3.affordable([0.17] * 3, 0.1), 0)

    def test_cost_is_the_batch_price_of_the_tokens(self):
        usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000, "cache_read_input_tokens": None}
        self.assertAlmostEqual(g3.cost(usage), (g3.PRICE_IN + g3.PRICE_OUT) * g3.BATCH_DISCOUNT)


if __name__ == "__main__":
    unittest.main()
