"""The reply-reading rule against the fixture kascd's Rust tests also read (tests/fixtures/replies.json)."""

import json
import unittest
from pathlib import Path

import kasc_reply as kr

FIXTURE = json.loads((Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "replies.json").read_text())


class FixtureTest(unittest.TestCase):
    def test_every_case_reads_as_the_fixture_says(self):
        labels = frozenset(FIXTURE["labels"])
        for case in FIXTURE["cases"]:
            for reply_format in kr.FORMATS:
                with self.subTest(reply=case["reply"], reply_format=reply_format):
                    self.assertEqual(kr.answer(case["reply"], reply_format, labels), case[reply_format])

    def test_a_module_that_answered_nothing_agrees_with_no_reply(self):
        reading = kr.Reading("label", frozenset(FIXTURE["labels"]))
        self.assertTrue(reading.agrees("P0", "Full outage.\n\nP0"))
        self.assertFalse(reading.agrees("P1", "Full outage.\n\nP0"))
        self.assertFalse(reading.agrees(None, "P0"))
        self.assertFalse(kr.Reading().agrees("P0", "Full outage.\n\nP0"), "text compares the whole reply")

    def test_bare_share_counts_labels_alone(self):
        self.assertEqual(kr.bare_share(["P0", " P1 ", "x\nP0", ""], {"P0", "P1"}), 0.5)


if __name__ == "__main__":
    unittest.main()
