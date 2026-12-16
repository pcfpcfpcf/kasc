"""The spending cap: a batch never holds more worst-case cost than the budget has left."""

import unittest

from experiments import batches


class BudgetTest(unittest.TestCase):
    def test_a_batch_never_exceeds_the_room_left(self):
        self.assertEqual(batches.affordable([0.17] * 100, 9.3), 40)  # CHUNK caps it
        self.assertEqual(batches.affordable([0.17] * 100, 1.0), 5)
        self.assertEqual(batches.affordable([0.17] * 3, 0.1), 0)

    def test_cost_is_the_batch_price_of_the_tokens(self):
        usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000, "cache_read_input_tokens": None}
        self.assertAlmostEqual(batches.cost(usage), (batches.PRICE_IN + batches.PRICE_OUT) * batches.BATCH_DISCOUNT)


if __name__ == "__main__":
    unittest.main()
