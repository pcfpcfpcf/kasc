"""A template matches the deployments of its task, with each one's argument values, and nothing
else; a template that cannot be used as written is refused with a reason. The cases in
tests/fixtures/templates.json are checked here and by kascd's own matcher (src/template.rs).

Run: .venv/bin/python3 scripts/test_kasc_template.py   (also run by `cargo test`, tests/python.rs)
"""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import kasc_template as ktp  # noqa: E402

FIXTURE = json.loads((Path(__file__).parent.parent / "tests" / "fixtures" / "templates.json").read_text())
TEMPLATES = FIXTURE["templates"]
SOURCE = FIXTURE["matches"][0]["prompt"]


class SharedCases(unittest.TestCase):
    """The cases kascd's matcher checks too."""

    def test_every_prompt_matches_as_the_fixture_says(self):
        for case in FIXTURE["matches"]:
            with self.subTest(case["why"]):
                self.assertEqual(ktp.match(ktp.parse(TEMPLATES[case["template"]]), case["prompt"]), case["values"])

    def test_every_refused_template_is_refused(self):
        for case in FIXTURE["refused"]:
            with self.subTest(case["why"]):
                with self.assertRaises(ktp.BadTemplate):
                    ktp.parse(case["template"])


class Compiling(unittest.TestCase):
    def setUp(self):
        self.template = ktp.compile_template(TEMPLATES["refunds"], SOURCE)

    def test_the_prompt_it_was_written_from_gives_the_seen_values(self):
        self.assertEqual(self.template.seen, FIXTURE["matches"][0]["values"])

    def test_a_template_that_does_not_match_its_own_prompt_is_refused(self):
        raw = {**TEMPLATES["refunds"], "template": TEMPLATES["refunds"]["template"].replace("REVIEW", "ESCALATE")}
        with self.assertRaises(ktp.BadTemplate) as caught:
            ktp.compile_template(raw, SOURCE)
        self.assertIn("does not match", str(caught.exception))

    def test_module_arguments_are_the_number_and_enum_ones(self):
        self.assertEqual([a["name"] for a in self.template.module_arguments], ["limit", "days", "tier", "tier_limit"])

    def test_the_anchor_is_the_longest_literal_text(self):
        self.assertEqual(self.template.anchor, " team. Reply REVIEW for refunds over $")
        self.assertEqual(ktp.parse(TEMPLATES["grades"]).anchor, " points, and F for anything below ")

    def test_the_stored_form_is_normalised(self):
        dated = ktp.parse({**TEMPLATES["dated"], "template": "  " + TEMPLATES["dated"]["template"] + "\n"})
        self.assertTrue(dated.to_json()["template"].startswith("Today is <ts> and you route"))
        self.assertEqual(ktp.parse(dated.to_json()).text, dated.text)

    def test_refusals_say_what_to_fix(self):
        reasons = {case["why"]: case["template"] for case in FIXTURE["refused"]}
        for why, fragment in [("a placeholder nobody declared", "{company} is not a declared argument"),
                              ("two arguments with no text between them", "arguments need text between them"),
                              ("no literal span of 16 characters to name the task", "at least 16"),
                              ("a number argument without a positive step", "positive step")]:
            with self.subTest(why):
                with self.assertRaises(ktp.BadTemplate) as caught:
                    ktp.parse(reasons[why])
                self.assertIn(fragment, str(caught.exception))


if __name__ == "__main__":
    unittest.main()
