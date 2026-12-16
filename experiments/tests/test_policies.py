"""G3's routes: the same traffic in every process, every reply one of the policy's labels, every
label in the compile pool, and numbers on their grid with draws on both sides of each threshold."""

import json
import unittest

from experiments.generators import policies as P


class PoliciesTest(unittest.TestCase):
    def test_twenty_policies_two_of_them_linear_and_two_pilots(self):
        names = [p.name for p in P.POLICIES + P.PILOTS]
        self.assertEqual(len(P.POLICIES), 20)
        self.assertEqual(len(P.PILOTS), 2)
        self.assertEqual(len(set(names)), len(names))
        self.assertEqual([p.name for p in P.POLICIES if p.linear], ["inventory_reorder", "debt_to_income"])

    def test_the_traffic_is_the_same_on_every_call(self):
        for policy in P.POLICIES[:3] + P.PILOTS:
            self.assertEqual(P.make(policy), P.make(policy))

    def test_every_reply_is_a_label_and_every_label_is_in_the_compile_pool(self):
        for policy in P.POLICIES + P.PILOTS:
            traffic = P.make(policy)
            for role, rows in traffic.items():
                self.assertTrue({reply for _, _, reply in rows} <= set(policy.labels), (policy.name, role))
            self.assertEqual({reply for _, _, reply in traffic["compile"]}, set(policy.labels), policy.name)

    def test_messages_are_the_json_of_their_fields_on_the_grid(self):
        for policy in P.POLICIES + P.PILOTS:
            for message, text, _ in P.make(policy)["test"][:200]:
                self.assertEqual(json.loads(text), message)
                self.assertEqual(list(message), [f.name for f in policy.fields])
                for f in policy.fields:
                    value = message[f.name]
                    if isinstance(f, P.Number):
                        self.assertTrue(f.low <= value <= f.high, (policy.name, f.name, value))
                        cells = (value - f.low) / f.step
                        self.assertAlmostEqual(cells, round(cells), places=6, msg=(policy.name, f.name, value))
                    else:
                        self.assertIn(value, f.values)

    def test_draws_land_on_both_sides_of_each_threshold(self):
        for policy in P.POLICIES:
            compile_pool = [m for m, _, _ in P.make(policy)["compile"]]
            for f in policy.fields:
                if not isinstance(f, P.Number):
                    continue
                for value in f.near:
                    below = sum(value - P.NEAR_STEPS * f.step <= m[f.name] < value for m in compile_pool)
                    above = sum(value < m[f.name] <= value + P.NEAR_STEPS * f.step for m in compile_pool)
                    self.assertGreater(below, 0, (policy.name, f.name, value))
                    self.assertGreater(above, 0, (policy.name, f.name, value))


if __name__ == "__main__":
    unittest.main()
