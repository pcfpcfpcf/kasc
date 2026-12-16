"""G7's pipeline on a synthetic route and hand-written replies, before any model is asked: phrase
features match whole words in order, a correct phrase table and correct examples certify, a
module that answers wrongly does not, and the draw keeps kascd's roles apart."""

import unittest
import zlib

import numpy as np

from experiments import g7_written as g7
from experiments import written
from experiments.paths import compiler_module

kt = compiler_module("kasc_table")

CLASSES = ("alarm", "music", "weather")
TOPICS = {"alarm": ["wake me up at {}", "set an alarm for {}", "alarm at {} please"],
          "music": ["play some jazz from {}", "put on the {} playlist", "play my song number {}"],
          "weather": ["will it rain on day {}", "weather forecast for {}", "how hot is it at {}"]}
DIM = 16


def synthetic_route(size=1500, seed=0):
    rng = np.random.default_rng(seed)
    labels = rng.choice(len(CLASSES), size=size, p=[0.3, 0.3, 0.4])
    texts = [TOPICS[CLASSES[c]][rng.integers(3)].format(k) for k, c in enumerate(labels)]
    return g7.Route("synthetic", "Reply with one skill.", texts, np.array([CLASSES[c] for c in labels], dtype=object))


def fake_embed(texts):
    """A unit vector per text: its class's direction (from its words) plus small noise."""
    out = []
    for text in texts:
        c = next(i for i, name in enumerate(CLASSES) if any(w in text for w in PHRASES[name]))
        rng = np.random.default_rng(zlib.crc32(text.encode()))
        v = np.eye(DIM)[c] + 0.05 * rng.standard_normal(DIM)
        out.append(v / np.linalg.norm(v))
    return np.array(out)


PHRASES = {"alarm": ["wake me", "alarm"], "music": ["play", "playlist", "put on"],
           "weather": ["rain", "weather", "hot"]}
PHRASES_REPLY = {"features": [{"name": c, "phrases": PHRASES[c]} for c in CLASSES],
                 "rules": [{"if": [{"field": c, "in": ["yes"]}], "then": c} for c in CLASSES],
                 "otherwise": None}


class Phrases(unittest.TestCase):
    def test_a_phrase_is_whole_words_in_order_case_and_punctuation_ignored(self):
        features = {"alarm": [("set", "an", "alarm")]}
        self.assertEqual(written.phrase_values(features, "Please SET an alarm, now")["alarm"], "yes")
        self.assertEqual(written.phrase_values(features, "reset an alarm")["alarm"], "no")
        self.assertEqual(written.phrase_values(features, "an alarm set")["alarm"], "no")

    def test_the_table_reads_one_yes_no_field_per_feature(self):
        table, features = written.read_phrases(PHRASES_REPLY, CLASSES)
        self.assertEqual([f["name"] for f in table["fields"]], list(CLASSES))
        self.assertEqual(features["alarm"], [("alarm",), ("wake", "me")])
        self.assertIsNone(table["otherwise"])

    def test_refusals_say_what_is_wrong(self):
        with self.assertRaises(kt.BadTable):
            written.read_phrases({**PHRASES_REPLY, "rules": [{"if": [], "then": "snow"}]}, CLASSES)
        with self.assertRaises(kt.BadTable):
            written.read_phrases({k: v for k, v in PHRASES_REPLY.items() if k != "otherwise"}, CLASSES)
        with self.assertRaisesRegex(written.Unwritten, "1 to 8 words"):
            written.read_phrases({**PHRASES_REPLY, "features": [{"name": "f", "phrases": ["a b c d e f g h i"]}]},
                                 CLASSES)
        with self.assertRaisesRegex(written.Unwritten, "unknown classes"):
            written.read_examples({"examples": {"snow": ["x"]}}, CLASSES)


class Draws(unittest.TestCase):
    def test_roles_are_kascds_and_disjoint(self):
        route = synthetic_route()
        d = g7.draw(route, 0)
        fit, certify, unshown = d.fit(559, route.replies), d.certify_samples(559), d.unshown(559)
        self.assertEqual(d.classes, CLASSES)
        self.assertEqual(len(d.shown), g7.PROMPT_EXAMPLES)
        self.assertTrue(set(d.shown) <= set(fit))
        self.assertFalse(set(fit) & set(certify))
        self.assertFalse(set(unshown) & set(d.shown))
        self.assertEqual(len(unshown), 559 - g7.PROMPT_EXAMPLES)
        self.assertFalse(set(d.seen(559)) & set(d.test(559)))
        self.assertTrue(set(d.seen(559)) <= set(d.seen(1118)))
        self.assertTrue(set(certify) <= set(d.certify_samples(1118)))
        self.assertAlmostEqual(len(certify) / 559, g7.CERTIFY_SHARE, delta=0.06)
        self.assertEqual(g7.roles(d, 559, "system", "phrases")[0].tolist(), unshown.tolist())
        self.assertEqual(g7.roles(d, 559, "equal", "phrases")[0].tolist(), certify.tolist())
        self.assertEqual(g7.roles(d, 559, "system", "fit")[0].tolist(), certify.tolist())

    def test_the_prompt_shows_what_ask_for_spec_shows(self):
        route = synthetic_route()
        d = g7.draw(route, 0)
        prompt = g7.prompt_for("phrases", route, d)
        self.assertIn("wrong on at most 2%", prompt)
        self.assertIn(written.PHRASES_FORMAT, prompt)
        shown = [line for line in prompt.splitlines() if line.startswith('"') and " -> " in line]
        self.assertEqual(len(shown), g7.PROMPT_EXAMPLES)
        self.assertIn(route.system, prompt)


class Modules(unittest.TestCase):
    def setUp(self):
        np.seterr(divide="ignore", over="ignore", invalid="ignore")  # macOS Accelerate's spurious matmul flags
        self.route = synthetic_route()
        self.d = g7.draw(self.route, 0)
        self.x = fake_embed(self.route.texts)
        self.background = np.full(DIM, 1 / np.sqrt(DIM))

    def certified_coverage(self, module, mode="system"):
        certify_rows, test_rows = g7.roles(self.d, 559, mode, "phrases")
        row = g7.evaluate(module, certify_rows, test_rows, self.route.replies)
        return g7.certificate_of(row, 0.02), row

    def test_a_correct_phrase_table_is_exact_and_certifies(self):
        module = g7.phrases_module(self.route, self.d, PHRASES_REPLY)
        self.assertIsNone(module.error)
        scores, answers = module.score(np.arange(len(self.route.texts)))
        table, features = written.read_phrases(PHRASES_REPLY, CLASSES)
        expected = [kt.answer(table, written.phrase_values(features, t)) for t in self.route.texts]
        self.assertEqual(list(answers), expected)
        certificate, row = self.certified_coverage(module)
        self.assertTrue(certificate["certified"])
        self.assertGreater(certificate["coverage"], 0.95)
        self.assertEqual(row["agreement"], 1.0)

    def test_a_table_that_answers_wrongly_does_not_certify(self):
        swapped = {**PHRASES_REPLY, "rules": [{"if": [{"field": "weather", "in": ["yes"]}],
                                               "then": "music"}]}
        module = g7.phrases_module(self.route, self.d, swapped)
        certificate, _ = self.certified_coverage(module)
        self.assertFalse(certificate["certified"])
        self.assertEqual(certificate["coverage"], 0.0)

    def test_written_examples_compile_into_a_head_that_certifies(self):
        raw = {"examples": {c: [t.format(k) for t in TOPICS[c] for k in range(6)] for c in CLASSES}}
        module = g7.examples_module(self.route, self.x, self.d, raw, fake_embed, self.background)
        self.assertIsNone(module.error)
        self.assertEqual(module.facts["written"], {c: 18 for c in CLASSES})
        certificate, row = self.certified_coverage(module)
        self.assertTrue(certificate["certified"])
        self.assertGreater(row["agreement"], 0.95)

    def test_examples_own_drops_the_messages_that_copy_a_shown_trace(self):
        copies = {c: [self.route.texts[i] for i in self.d.shown if self.route.replies[i] == c] for c in CLASSES}
        own = {c: [t.format(k) for t in TOPICS[c] for k in range(1000, 1004)] for c in CLASSES}
        raw = {"examples": {c: copies[c] + own[c] for c in CLASSES}}
        full = g7.examples_module(self.route, self.x, self.d, raw, fake_embed, self.background)
        mine = g7.examples_module(self.route, self.x, self.d, raw, fake_embed, self.background, own=True)
        self.assertEqual(full.facts["copied_from_shown"], g7.PROMPT_EXAMPLES)
        self.assertEqual(mine.facts["written"], {c: 12 for c in CLASSES})
        only_copies = g7.examples_module(self.route, self.x, self.d, {"examples": copies}, fake_embed,
                                         self.background, own=True)
        self.assertIn("copies a shown trace", only_copies.error)

    def test_examples_for_the_wrong_classes_do_not_certify(self):
        shifted = {c: [t.format(k) for t in TOPICS[CLASSES[(i + 1) % 3]] for k in range(6)]
                   for i, c in enumerate(CLASSES)}
        module = g7.examples_module(self.route, self.x, self.d, {"examples": shifted}, fake_embed, self.background)
        certificate, _ = self.certified_coverage(module)
        self.assertFalse(certificate["certified"])

    def test_the_fitted_arms_build_from_the_fit_traces_alone(self):
        fit_rows = self.d.fit(559, self.route.replies)
        for module in (g7.fit_module(self.route, self.x, fit_rows, self.background),
                       g7.fit_centroid_module(self.route, self.x, fit_rows, self.d.classes, self.background)):
            self.assertEqual(module.facts["fit_rows"], len(fit_rows))
            self.assertEqual(len(module.grid[0]), len(fit_rows))
            certificate, _ = self.certified_coverage(module, mode="equal")
            self.assertTrue(certificate["certified"])

    def test_the_centroid_head_points_each_class_from_the_centre(self):
        x = np.repeat(np.eye(3, DIM), 4, axis=0)
        tensors, _ = written.centroid_head(x, np.repeat(np.arange(3), 4), 3, self.background)
        outputs = compiler_module("kasc_build").run_head(np.eye(3, DIM), tensors)
        self.assertEqual(outputs[:, :3].argmax(axis=1).tolist(), [0, 1, 2])
        self.assertTrue(np.all(outputs[:, 3] == 0))


if __name__ == "__main__":
    unittest.main()
