"""R4's families are G3's policies with their thresholds as arguments: at G3's values they are G3's
prompts and rules, and their tenants vary only what R4 says they vary."""

import unittest

import numpy as np

from experiments.generators import families as F
from experiments.generators import policies as P


class AtG3sValues(unittest.TestCase):
    def test_the_template_is_g3s_system_prompt(self):
        for family in F.FAMILIES + F.PILOTS:
            self.assertEqual(F.Deployment("", "", F.original(family)).prompt(family, preamble=False),
                             family.policy.system, family.name)

    def test_the_rule_is_g3s_rule_on_g3s_traffic(self):
        for family in F.FAMILIES:
            traffic = P.make(family.policy)
            for role, rows in traffic.items():
                for message, _, reply in rows:
                    self.assertEqual(family.rule(message, F.original(family)), reply, (family.name, message))

    def test_the_linear_policies_are_not_families(self):
        names = {f.name for f in F.FAMILIES}
        self.assertEqual(len(names), 18)
        self.assertFalse({"inventory_reorder", "debt_to_income"} & names)


class Tenants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.traffic = {f.name: F.make(f) for f in F.FAMILIES}

    def test_arguments_are_on_their_grid_in_range_and_in_order(self):
        for family in F.FAMILIES:
            for request in self.traffic[family.name]["test"][:300]:
                values = request.deployment.values
                self.assertTrue(F.ordered(family, values), (family.name, values))
                for arg in family.args:
                    step, number = family.step(arg), family.number(arg)
                    self.assertLess(abs(values[arg.name] / step - round(values[arg.name] / step)), 1e-9)
                    self.assertGreaterEqual(values[arg.name], max(number.low, arg.value * F.LOW) - 1e-9)
                    self.assertLessEqual(values[arg.name], min(number.high, arg.value * F.HIGH) + 1e-9)

    def test_every_request_comes_from_a_new_deployment(self):
        for family in F.FAMILIES:
            traffic = self.traffic[family.name]
            seen = traffic["compile"][0].prompt
            self.assertEqual({r.prompt for r in traffic["compile"] + traffic["seen"]}, {seen})
            for role in F.ROLE_SIZES:
                self.assertNotIn(seen, {r.prompt for r in traffic[role]}, (family.name, role))

    def test_about_a_tenth_are_hard_negatives(self):
        shares = [np.mean([r.hard for r in self.traffic[f.name]["test"]]) for f in F.FAMILIES]
        self.assertAlmostEqual(float(np.mean(shares)), F.HARD_SHARE, delta=0.02)

    def test_a_hard_negative_swaps_two_labels_in_its_prompt_and_its_replies(self):
        for family in F.FAMILIES:
            for label in family.policy.labels:  # so a swap always changes the prompt
                self.assertRegex(family.template, rf"\b{label}\b", family.name)
            hard = next(r for r in self.traffic[family.name]["test"] if r.hard)
            a, b = hard.deployment.swap
            plain = F.Deployment(hard.deployment.company, hard.deployment.team, hard.deployment.values)
            self.assertNotEqual(hard.prompt, plain.prompt(family))
            self.assertEqual(F.swapped(plain.prompt(family), (a, b)), hard.prompt)
            want = family.rule(hard.message, hard.deployment.values)
            self.assertEqual(hard.reply, {a: b, b: a}.get(want, want))

    def test_the_same_family_draws_the_same_traffic(self):
        family = F.FAMILIES[3]
        again = F.make(family)
        for role, rows in self.traffic[family.name].items():
            self.assertEqual([(r.prompt, r.text, r.reply) for r in rows], [(r.prompt, r.text, r.reply) for r in again[role]])


if __name__ == "__main__":
    unittest.main()
