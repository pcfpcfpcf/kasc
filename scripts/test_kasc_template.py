"""A template matches the deployments of its task, with each one's argument values, and nothing
else; a template that cannot be used as written is refused with a reason.

Run: .venv/bin/python3 scripts/test_kasc_template.py   (also run by `cargo test`, tests/python.rs)
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import kasc_template as ktp  # noqa: E402

PROMPT = ("You work for Acme Corp's billing team. Reply REVIEW for refunds over $1,000 or older than "
          "30 days, and for gold customers over $2,500. Otherwise reply APPROVE.")
RAW = {"template": "You work for {company}'s {team} team. Reply REVIEW for refunds over ${limit} or older than "
                   "{days} days, and for {tier} customers over ${tier_limit}. Otherwise reply APPROVE.",
       "arguments": [{"name": "company", "type": "text"}, {"name": "team", "type": "text"},
                     {"name": "limit", "type": "number", "step": 1}, {"name": "days", "type": "number", "step": 1},
                     {"name": "tier", "type": "enum", "values": ["gold", "silver"]},
                     {"name": "tier_limit", "type": "number", "step": 0.01}]}


class Matching(unittest.TestCase):
    def setUp(self):
        self.template = ktp.compile_template(RAW, PROMPT)

    def test_the_prompt_it_was_written_from_is_an_instance(self):
        self.assertEqual(self.template.seen, {"company": "Acme Corp", "team": "billing", "limit": 1000.0,
                                              "days": 30.0, "tier": "gold", "tier_limit": 2500.0})

    def test_another_deployment_matches_with_its_own_values(self):
        other = PROMPT.replace("Acme Corp", "Blue River Ltd").replace("billing", "customer care") \
            .replace("$1,000", "$12,500.00").replace("30 days", "45 days").replace("gold", "silver")
        values = ktp.match(self.template, other)
        self.assertEqual(values, {"company": "Blue River Ltd", "team": "customer care", "limit": 12500.0,
                                  "days": 45.0, "tier": "silver", "tier_limit": 2500.0})

    def test_a_changed_word_outside_the_arguments_is_another_task(self):
        swapped = PROMPT.replace("REVIEW", "X").replace("APPROVE", "REVIEW").replace("X", "APPROVE")
        self.assertIsNone(ktp.match(self.template, swapped))
        self.assertIsNone(ktp.match(self.template, PROMPT.replace("older than", "younger than")))

    def test_values_off_the_grid_or_out_of_range_do_not_match(self):
        self.assertIsNone(ktp.match(self.template, PROMPT.replace("$1,000", "$1,000.50")))  # step 1
        self.assertIsNone(ktp.match(self.template, PROMPT.replace("$1,000", "$5,000,000")))  # past 2^20 steps
        self.assertIsNone(ktp.match(self.template, PROMPT.replace("gold", "bronze")))  # not an enum value
        self.assertIsNotNone(ktp.match(self.template, PROMPT.replace("$2,500", "$2,500.25")))  # step 0.01

    def test_whitespace_runs_compare_as_one_space(self):
        self.assertIsNotNone(ktp.match(self.template, "  " + PROMPT.replace(" team. ", " team.\n\n  ") + "\n"))

    def test_an_argument_named_twice_takes_the_same_text_both_times(self):
        raw = {"template": "D from {d}, and F below {d}.", "arguments": [{"name": "d", "type": "number", "step": 1}]}
        template = ktp.compile_template(raw, "D from 60, and F below 60.")
        self.assertEqual(ktp.match(template, "D from 55, and F below 55."), {"d": 55.0})
        self.assertIsNone(ktp.match(template, "D from 55, and F below 60."))

    def test_module_arguments_are_the_number_and_enum_ones(self):
        self.assertEqual([a["name"] for a in self.template.module_arguments], ["limit", "days", "tier", "tier_limit"])


class RefusedTemplates(unittest.TestCase):
    def refused(self, raw, fragment, prompt=PROMPT):
        with self.assertRaises(ktp.BadTemplate) as caught:
            ktp.compile_template(raw, prompt)
        self.assertIn(fragment, str(caught.exception))

    def test_a_placeholder_nobody_declared(self):
        self.refused({**RAW, "arguments": RAW["arguments"][1:]}, "{company} is not a declared argument")

    def test_a_declared_argument_the_template_never_places(self):
        extra = {"name": "region", "type": "text"}
        self.refused({**RAW, "arguments": RAW["arguments"] + [extra]}, "not in the template: ['region']")

    def test_two_arguments_with_no_text_between_them(self):
        raw = {"template": "Limit {a}{b}.", "arguments": [{"name": "a", "type": "number", "step": 1},
                                                          {"name": "b", "type": "text"}]}
        self.refused(raw, "arguments need text between them", "Limit 5x.")

    def test_a_template_that_does_not_match_its_own_prompt(self):
        self.refused({**RAW, "template": RAW["template"].replace("REVIEW", "ESCALATE")}, "does not match")

    def test_an_argument_without_a_usable_type(self):
        self.refused({**RAW, "arguments": [{"name": "company", "type": "string"}] + RAW["arguments"][1:]},
                     "type must be one of")
        bad_step = [{"name": "limit", "type": "number", "step": 0} if a["name"] == "limit" else a
                    for a in RAW["arguments"]]
        self.refused({**RAW, "arguments": bad_step}, "positive step")


if __name__ == "__main__":
    unittest.main()
