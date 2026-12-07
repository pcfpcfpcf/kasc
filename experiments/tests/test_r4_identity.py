"""R4's pipeline on hand-written replies, before any model is asked: a correct template and table
serve every tenant of the pilot family and no hard negative, freezing the arguments or leaving a
name unmarked loses the tenants, and a reply that builds nothing says why."""

import json
import unittest

import numpy as np

from experiments import r4_identity as r4
from experiments.generators import families as F

PASSWORD = F.PILOTS[1]
TEMPLATE = F.PREAMBLE.format(company="{company}", team="{team}") + PASSWORD.template
ARGUMENTS = [{"name": "company", "type": "text"}, {"name": "team", "type": "text"},
             {"name": "min_length", "type": "number", "step": 1}, {"name": "strong_length", "type": "number", "step": 1}]
TABLE = {
    "fields": [{"name": "length", "type": "number", "step": 1},
               {"name": "has_digit", "type": "enum", "values": ["yes", "no"]},
               {"name": "has_symbol", "type": "enum", "values": ["yes", "no"]},
               {"name": "in_breach_list", "type": "enum", "values": ["yes", "no"]}],
    "rules": [{"if": [{"field": "in_breach_list", "in": ["yes"]}], "then": "REJECT"},
              {"if": [{"field": "length", "op": "<", "argument": "min_length"}], "then": "REJECT"},
              {"if": [{"field": "length", "op": ">=", "argument": "strong_length"},
                      {"field": "has_digit", "in": ["yes"]}, {"field": "has_symbol", "in": ["yes"]}], "then": "STRONG"}],
    "otherwise": "WEAK",
}


def reply(template=TEMPLATE, arguments=ARGUMENTS, table=TABLE):
    return "Here is the module:\n```json\n" + json.dumps({"template": template, "arguments": arguments,
                                                          "table": table}) + "\n```"


def primary(row):
    return next(c for c in row["certificates"] if c["epsilon"] == r4.PRIMARY_EPSILON)


class TemplateArm(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        np.seterr(divide="ignore", over="ignore", invalid="ignore")  # macOS Accelerate's spurious matmul flags
        cls.traffic = F.make(PASSWORD)
        scorers, cls.detail, cls.template = r4.template_modules(reply(), PASSWORD, cls.traffic)
        cls.rows = {arm: r4.evaluate(scorers[arm], cls.traffic) for arm in r4.LLM_ARMS}

    def test_a_correct_template_serves_every_tenant_and_no_hard_negative(self):
        row = primary(self.rows["template"])
        self.assertEqual(self.detail["match_rate"], 1.0)
        self.assertEqual(self.detail["reads_arguments"], ["min_length", "strong_length"])
        self.assertEqual(row["coverage"], 1.0)
        self.assertEqual((row["errors"], row["hard_errors"]), (0, 0))
        self.assertEqual(row["seen_coverage"], 1.0)

    def test_frozen_arguments_answer_tenants_with_s_thresholds(self):
        frozen = primary(self.rows["template_frozen"])
        self.assertLess(frozen["coverage"], primary(self.rows["template"])["coverage"])
        self.assertLessEqual(frozen["risk"], r4.PRIMARY_EPSILON)  # whatever it answers, it answers within its certificate

    def test_a_name_left_unmarked_matches_only_its_own_company(self):
        company = self.traffic["compile"][0].deployment.company
        scorers, detail, _ = r4.template_modules(reply(template=TEMPLATE.replace("{company}", company),
                                                       arguments=ARGUMENTS[1:]), PASSWORD, self.traffic)
        self.assertLess(detail["match_rate"], 0.2)
        self.assertLess(primary(r4.evaluate(scorers["template"], self.traffic))["coverage"], 0.2)

    def test_a_reply_that_builds_nothing_says_why(self):
        cases = [("no JSON here", "no JSON object"),
                 (reply(template=TEMPLATE.replace("REJECT", "DENY")), "template refused"),
                 (reply(table={**TABLE, "otherwise": "MAYBE"}), "table refused"),
                 (reply(table=None), "no table")]
        for text, fragment in cases:
            with self.assertRaises(r4.Refused) as caught:
                r4.template_modules(text, PASSWORD, self.traffic)
            self.assertIn(fragment, str(caught.exception))

    def test_hash_answers_no_new_tenant(self):
        seen = self.traffic["compile"][0].prompt
        score = r4.reference_scorer(PASSWORD, self.traffic, lambda r: 1.0 if r.prompt == seen else r4.REFUSED)
        row = primary(r4.evaluate(score, self.traffic))
        self.assertEqual(row["coverage"], 0.0)

    def test_the_prompt_shows_s_and_64_examples_and_no_rule_code(self):
        prompt = r4.prompt_for(PASSWORD, self.traffic)
        self.assertIn(self.traffic["compile"][0].prompt, prompt)
        self.assertEqual(prompt.count(' -> "'), r4.PROMPT_EXAMPLES)
        self.assertNotIn("def password", prompt)
        self.assertIn('"argument": "<number argument>"', prompt)


if __name__ == "__main__":
    unittest.main()
