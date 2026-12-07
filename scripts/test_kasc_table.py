"""A decision table compiles to an INT8 network that answers exactly as the table does, on both
sides of every threshold, and a table that cannot be compiled as written is refused with a reason.

Run: .venv/bin/python3 scripts/test_kasc_table.py   (also run by `cargo test`, tests/python.rs)
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import kasc_build as kb  # noqa: E402
import kasc_table as kt  # noqa: E402

CLASSES = ["APPROVE", "REVIEW", "DECLINE"]
LOAN = {
    "fields": [{"name": "amount", "type": "number", "step": 0.01},
               {"name": "score", "type": "number", "step": 1},
               {"name": "plan", "type": "enum", "values": ["FREE", "PRO", "ENTERPRISE"]},
               {"name": "verified", "type": "enum", "values": ["yes", "no"]}],
    "rules": [{"if": [{"field": "verified", "in": ["no"]}, {"field": "amount", "op": ">", "value": 2500.5}],
               "then": "DECLINE"},
              {"if": [{"field": "score", "op": "<", "value": 580}], "then": "DECLINE"},
              {"if": [{"field": "amount", "op": ">=", "value": 9999.99}], "then": None},
              {"if": [{"field": "plan", "not_in": ["ENTERPRISE"]}, {"field": "score", "op": "<=", "value": 700},
                      {"field": "amount", "op": ">", "value": 1000}], "then": "REVIEW"}],
    "otherwise": "APPROVE",
}


def served(table, classes, exact=True):
    """The table's tensors as kascd loads them: written as a .kasc and read back."""
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "table.kasc"
        kb.write_kasc(path, kt.tensors(table, classes), {"format": "kasc/0"}, {}, {}, exact=exact)
        return kb.read_kasc(path)


class CompiledTable(unittest.TestCase):
    def setUp(self):
        self.table = kt.validate(LOAN, CLASSES)

    def test_the_served_network_answers_as_the_table_on_every_probe(self):
        probes = kt.probes(self.table)
        self.assertGreater(len(probes), 400)
        self.assertEqual(kt.mismatches(self.table, served(self.table, CLASSES), CLASSES, probes), [])

    def test_strict_and_inclusive_comparisons_differ_at_the_value(self):
        net = served(self.table, CLASSES)
        base = {"amount": 500.0, "score": 650, "plan": "ENTERPRISE", "verified": "yes"}
        cases = [({"amount": 2500.5, "verified": "no"}, "APPROVE"),      # > 2500.5 is false at 2500.5
                 ({"amount": 2500.51, "verified": "no"}, "DECLINE"),
                 ({"score": 580}, "APPROVE"), ({"score": 579}, "DECLINE"),  # < 580
                 ({"amount": 9999.99}, None), ({"amount": 9999.98, "score": 701}, "APPROVE"),  # >= 9999.99
                 ({"amount": 1000.01, "score": 700, "plan": "PRO"}, "REVIEW"),  # <= 700
                 ({"amount": 1000.01, "score": 701, "plan": "PRO"}, "APPROVE"),
                 ({"amount": 1000.0, "score": 700, "plan": "PRO"}, "APPROVE")]  # > 1000
        for change, want in cases:
            message = base | change
            self.assertEqual(kt.answer(self.table, message), want, message)
            self.assertEqual(kt.mismatches(self.table, net, CLASSES, [message]), [], message)

    def test_the_first_rule_that_holds_wins(self):
        message = {"amount": 9999.99, "score": 500, "plan": "FREE", "verified": "yes"}
        self.assertEqual(kt.answer(self.table, message), "DECLINE")  # rule 1 (score) before rule 2 (null)
        self.assertEqual(kt.mismatches(self.table, served(self.table, CLASSES), CLASSES, [message]), [])

    def test_float16_storage_would_move_the_thresholds(self):
        probes = kt.probes(self.table)
        self.assertGreater(len(kt.mismatches(self.table, served(self.table, CLASSES, exact=False), CLASSES, probes)),
                           0)

    def test_a_table_with_only_otherwise_answers_everything_alike(self):
        table = kt.validate({"fields": [{"name": "n", "type": "number", "step": 1}], "otherwise": "REVIEW"}, CLASSES)
        self.assertEqual(kt.mismatches(table, served(table, CLASSES), CLASSES, [{"n": -3}, {"n": 0}, {"n": 7}]), [])

    def test_a_threshold_between_grid_values_separates_its_neighbours(self):
        raw = {"fields": [{"name": "n", "type": "number", "step": 1}],
               "rules": [{"if": [{"field": "n", "op": ">", "value": 100.5}], "then": "REVIEW"},
                         {"if": [{"field": "n", "op": "<", "value": 7.5}], "then": "DECLINE"}],
               "otherwise": "APPROVE"}
        table = kt.validate(raw, CLASSES)
        probes = kt.probes(table)
        self.assertLessEqual({100.0, 101.0, 7.0, 8.0}, {m["n"] for m in probes})
        self.assertEqual(kt.mismatches(table, served(table, CLASSES), CLASSES, probes), [])

    def test_a_step_too_fine_for_float32_gives_way_to_the_traces_step(self):
        rules = [{"if": [{"field": "amount", "op": ">", "value": 25_000.5}], "then": "REVIEW"}]
        observed = [{"amount": a} for a in (12, 25_000, 99_999)]
        table = kt.validate({**LOAN, "rules": rules}, CLASSES, observed)
        amount = table["fields"][0]
        self.assertEqual((amount["step"], amount["declared_step"]), (1.0, 0.01))
        messages = [{"amount": a, "score": 700, "plan": "PRO", "verified": "yes"} for a in (25_000, 25_001)]
        self.assertEqual([kt.answer(table, m) for m in messages], ["APPROVE", "REVIEW"])
        self.assertEqual(kt.mismatches(table, served(table, CLASSES), CLASSES, kt.probes(table, observed)), [])

    def test_the_observed_step_is_the_finest_grid_the_values_show(self):
        self.assertEqual(kt.observed_step([1, 2.5, 3.25]), 0.01)
        self.assertEqual(kt.observed_step([100.0, 1e16, 7]), 1.0)

    def test_the_input_schema_lists_the_fields_as_kascd_fills_them(self):
        schema = kt.input_schema(self.table)
        self.assertEqual([f["encoding"] for f in schema["fields"]], ["number", "number", "one_hot", "one_hot"])
        self.assertEqual(schema["fields"][2]["values"], ["FREE", "PRO", "ENTERPRISE"])
        self.assertEqual(kt.encode(self.table, [{"amount": 3.5, "score": 1, "plan": "PRO", "verified": "no"}]).tolist(),
                         [[3.5, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0]])


# The refund rule with its limits read from the system prompt: REVIEW above the deployment's
# limit, or for members of the tier the prompt names past their own (whole-dollar) limit.
TENANT = {
    "fields": [{"name": "amount", "type": "number", "step": 0.01},
               {"name": "tier", "type": "enum", "values": ["basic", "gold"]}],
    "arguments": [{"name": "limit", "type": "number", "step": 1},
                  {"name": "gold_limit", "type": "number", "step": 1},
                  {"name": "region", "type": "enum", "values": ["eu", "us"]}],
    "rules": [{"if": [{"field": "tier", "in": ["gold"]}, {"field": "amount", "op": ">", "argument": "gold_limit"}],
               "then": "REVIEW"},
              {"if": [{"field": "tier", "in": ["basic"]}, {"field": "amount", "op": ">=", "argument": "limit"}],
               "then": "REVIEW"},
              {"if": [{"argument": "region", "in": ["eu"]}, {"argument": "limit", "op": "<", "value": 10}],
               "then": "DECLINE"}],
    "otherwise": "APPROVE",
}


class TableWithArguments(unittest.TestCase):
    def setUp(self):
        self.table = kt.validate(TENANT, CLASSES)
        self.net = served(self.table, CLASSES)

    def test_the_network_answers_as_the_table_for_every_argument_value_probed(self):
        seen = [{"amount": 12.5, "tier": "gold", "limit": 100, "gold_limit": 500, "region": "us"}]
        probes = kt.probes(self.table, seen)
        self.assertLessEqual({50.0, 100.0, 200.0}, {p["limit"] for p in probes})
        self.assertEqual(kt.mismatches(self.table, self.net, CLASSES, probes), [])

    def test_a_limit_never_seen_is_applied_at_its_own_value(self):
        for limit in (7, 100, 250, 4321):
            for amount, want in ((limit - 0.01, "APPROVE"), (limit, "REVIEW"), (limit + 0.01, "REVIEW")):
                values = {"amount": amount, "tier": "basic", "limit": limit, "gold_limit": 10_000, "region": "us"}
                self.assertEqual(kt.answer(self.table, values), want, values)
                self.assertEqual(kt.mismatches(self.table, self.net, CLASSES, [values]), [], values)
            gold = {"amount": limit, "tier": "gold", "limit": 1, "gold_limit": limit, "region": "us"}
            self.assertEqual(kt.answer(self.table, gold), "APPROVE")  # > is false at the limit
            self.assertEqual(kt.answer(self.table, gold | {"amount": limit + 0.01}), "REVIEW")
            self.assertEqual(kt.mismatches(self.table, self.net, CLASSES, [gold, gold | {"amount": limit + 0.01}]), [])

    def test_a_condition_on_an_argument_alone(self):
        values = {"amount": 1.0, "tier": "gold", "limit": 9, "gold_limit": 50}
        self.assertEqual(kt.answer(self.table, values | {"region": "eu"}), "DECLINE")
        self.assertEqual(kt.answer(self.table, values | {"region": "us"}), "APPROVE")
        self.assertEqual(kt.mismatches(self.table, self.net, CLASSES, [values | {"region": r} for r in ("eu", "us")]), [])

    def test_the_check_finds_a_comparison_one_step_off(self):
        rules = [dict(rule) for rule in TENANT["rules"]]
        rules[1]["if"] = [rules[1]["if"][0], {"field": "amount", "op": ">", "argument": "limit"}]  # was >=
        wrong = served(kt.validate({**TENANT, "rules": rules}, CLASSES), CLASSES)
        found = kt.mismatches(self.table, wrong, CLASSES, kt.probes(self.table, [{"limit": 100}]))
        self.assertTrue(found)
        self.assertTrue(all(m["message"]["amount"] == m["message"]["limit"] for m in found), found[:3])

    def test_arguments_are_inputs_after_the_fields(self):
        x = kt.encode(self.table, [{"amount": 3.5, "tier": "gold", "limit": 7, "gold_limit": 9, "region": "eu"}])
        self.assertEqual(x.tolist(), [[3.5, 0.0, 1.0, 7.0, 9.0, 1.0, 0.0]])

    def test_kascd_fills_the_arguments_after_the_fields(self):
        schema = kt.input_schema(self.table)
        self.assertEqual([f["name"] for f in schema["fields"]], ["amount", "tier"])
        self.assertEqual(schema["arguments"], [{"name": "limit", "encoding": "number"},
                                               {"name": "gold_limit", "encoding": "number"},
                                               {"name": "region", "encoding": "one_hot", "values": ["eu", "us"]}])


class RefusedTables(unittest.TestCase):
    def refused(self, change, fragment):
        raw = {**LOAN, **change}
        with self.assertRaises(kt.BadTable) as caught:
            kt.validate(raw, CLASSES)
        self.assertIn(fragment, str(caught.exception))

    def test_an_answer_outside_the_routes_replies(self):
        self.refused({"otherwise": "MAYBE"}, "not one of the route's replies")

    def test_a_condition_on_an_unknown_field(self):
        self.refused({"rules": [{"if": [{"field": "income", "op": ">", "value": 1}], "then": "REVIEW"}]},
                     "names one of the fields")

    def test_an_enum_value_the_field_does_not_have(self):
        self.refused({"rules": [{"if": [{"field": "plan", "in": ["GOLD"]}], "then": "REVIEW"}]}, "has no value 'GOLD'")

    def test_a_number_field_without_a_positive_step(self):
        self.refused({"fields": [{"name": "amount", "type": "number", "step": 0}]}, "positive step")

    def test_a_threshold_finer_than_float32_resolves_with_no_traces_to_coarsen_it(self):
        self.refused({"rules": [{"if": [{"field": "amount", "op": ">", "value": 25_000.5}], "then": "REVIEW"}]},
                     "more than float32 resolves")

    def test_an_argument_named_as_a_field_and_a_field_as_an_argument(self):
        argument_as_field = {"rules": [{"if": [{"field": "limit", "op": ">", "value": 1}], "then": "REVIEW"}],
                             "arguments": [{"name": "limit", "type": "number", "step": 1}]}
        self.refused(argument_as_field, "names one of the fields")
        self.refused({"rules": [{"if": [{"argument": "score", "op": ">", "value": 1}], "then": "REVIEW"}]},
                     "names one of the arguments")

    def test_a_comparison_with_something_other_than_a_number_argument(self):
        self.refused({"rules": [{"if": [{"field": "amount", "op": ">", "argument": "score"}], "then": "REVIEW"}]},
                     "compared with a number argument")
        enum = {"arguments": [{"name": "tier", "type": "enum", "values": ["a"]}],
                "rules": [{"if": [{"field": "amount", "op": ">", "argument": "tier"}], "then": "REVIEW"}]}
        self.refused(enum, "compared with a number argument")

    def test_steps_that_do_not_divide_one_another(self):
        quarter = {"fields": [{"name": "hours", "type": "number", "step": 0.25}],
                   "arguments": [{"name": "free", "type": "number", "step": 0.1}],
                   "rules": [{"if": [{"field": "hours", "op": "<=", "argument": "free"}], "then": "APPROVE"}]}
        self.refused(quarter, "must divide one another")

    def test_a_missing_otherwise(self):
        raw = {k: v for k, v in LOAN.items() if k != "otherwise"}
        with self.assertRaises(kt.BadTable):
            kt.validate(raw, CLASSES)


if __name__ == "__main__":
    np.seterr(divide="ignore", over="ignore", invalid="ignore")  # macOS Accelerate's spurious matmul flags
    unittest.main()
