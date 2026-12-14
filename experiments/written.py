"""Modules a model writes for a free-text route (G7, docs/V2_PROPOSAL.md 7.4): every weight comes
from what the model wrote, and no trace sets one.

    examples = read_examples(raw, classes)            # {class: [message, ...]}; raises Unwritten
    tensors, facts = centroid_head(x, labels, count, background_mean)   # the examples' head
    table, features = read_phrases(raw, classes)      # a kasc_table table over phrase features
    values = phrase_values(features, text)            # {feature: "yes" | "no"}: the table's input

`centroid_head` also compiles traces (G7's fit_centroid control), so who supplies the examples
and how they are compiled can be told apart. EXAMPLES_FORMAT and PHRASES_FORMAT are what the
writing model is told. If G7 adopts a form, it moves into the compiler (scripts/).
"""

import re

import numpy as np

from experiments.paths import compiler_module

kb, kt = compiler_module("kasc_build"), compiler_module("kasc_table")

YES, NO = "yes", "no"
MAX_FEATURES = kt.MAX_FIELDS
MAX_PHRASES = 64  # per feature
MAX_PHRASE_WORDS = 8
WORD = re.compile(r"[^\W_]+")  # a run of letters and digits, as kascd reads a prompt's words

EXAMPLES_FORMAT = """\
Reply with ONE JSON object and nothing else:
{"examples": {"<class>": ["<a user message>", ...], ...}}
For every class, write 16 to 48 user messages that the upstream model would answer with exactly
that class. kascd embeds them (bge-base-en-v1.5) and answers a new request with the class whose
messages it is closest to, measured from the centre of all the classes' messages. Cover each
class's variety (phrasings, lengths, topics) and the cases that sit near another class, and write
them as this route's users write them (see the examples below)."""

PHRASES_FORMAT = f"""\
Reply with ONE JSON object and nothing else:
{{"features": [{{"name": "<letters, digits and underscores>", "phrases": ["<a word or words>", ...]}}, ...],
 "rules": [{{"if": [<conditions, all of which must hold>], "then": "<one of the classes>" or null}}, ...],
 "otherwise": "<one of the classes>" or null}}
A feature is "yes" when one of its phrases occurs in the user message as whole words in that
order, ignoring case and punctuation ("set an alarm" occurs in "Please SET an alarm, now"), and
"no" otherwise. Words are runs of letters and digits. At most {MAX_FEATURES} features, {MAX_PHRASES}
phrases a feature and {MAX_PHRASE_WORDS} words a phrase.
A condition is {{"field": "<feature>", "in": ["yes"]}} or {{"field": "<feature>", "in": ["no"]}}.
The first rule whose conditions all hold gives the reply; when none holds, "otherwise" does. A
reply of null leaves the request to the upstream model: use it wherever the phrases do not make
the class nearly certain. At most {kt.MAX_RULES} rules."""


class Unwritten(ValueError):
    """The model's reply cannot be compiled as written; the message says why."""


def words(text):
    return WORD.findall(text.lower())


# --- examples ----------------------------------------------------------------------------------


def read_examples(raw, classes):
    """The written messages per class. Every class needs at least one; no other class may appear."""
    examples = raw.get("examples") if isinstance(raw, dict) else None
    if not isinstance(examples, dict):
        raise Unwritten('examples: an object {"<class>": ["<a user message>", ...]}')
    unknown = sorted(set(examples) - set(classes))
    if unknown:
        raise Unwritten(f"examples: unknown classes {unknown}")
    out = {}
    for c in classes:
        messages = examples.get(c)
        if not isinstance(messages, list) or not all(isinstance(m, str) for m in messages):
            raise Unwritten(f"examples: class {c!r} needs a list of messages")
        out[c] = [m.strip() for m in messages if m.strip()]
        if not out[c]:
            raise Unwritten(f"examples: class {c!r} has no message")
    return out


def centroid_head(x, labels, class_count, background_mean):
    """One clipped-ReLU layer over the embedding: class c's column is the unit vector from the
    centre (the mean of the class means) to class c's mean, its bias puts the centre at 0. Then
    kascd's ABSTAIN column of zeros and Stage 2 gate (`kasc_build.background_gate`), both from `x`
    alone. Closed form, nothing tuned."""
    means = np.stack([x[labels == c].mean(axis=0) for c in range(class_count)])
    centre = means.mean(axis=0)
    weights = np.stack([kb.unit(m - centre) for m in means], axis=1)
    u, tau, gate = kb.background_gate(x, background_mean)
    return kb.head(weights, -centre @ weights, kb.unit(x.mean(axis=0)), u, tau), gate


# --- phrases -----------------------------------------------------------------------------------


def read_phrases(raw, classes):
    """(table, features): the decision table as `kasc_table.validate` reads it, with one enum field
    (yes/no) per feature; and each feature's phrases as word tuples. Raises Unwritten, or
    kasc_table.BadTable for the rules."""
    if not isinstance(raw, dict) or not isinstance(raw.get("features"), list) or not raw["features"]:
        raise Unwritten("features: a non-empty list")
    if len(raw["features"]) > MAX_FEATURES:
        raise Unwritten(f"features: at most {MAX_FEATURES}")
    features = {}
    for feature in raw["features"]:
        name = feature.get("name") if isinstance(feature, dict) else None
        phrases = feature.get("phrases") if isinstance(feature, dict) else None
        if not isinstance(name, str) or not name or name in features:
            raise Unwritten(f"features: every feature needs a distinct name, got {feature!r}")
        if not isinstance(phrases, list) or not phrases or len(phrases) > MAX_PHRASES:
            raise Unwritten(f"feature {name}: 1 to {MAX_PHRASES} phrases")
        tuples = [tuple(words(p)) if isinstance(p, str) else () for p in phrases]
        bad = [p for p, t in zip(phrases, tuples) if not 1 <= len(t) <= MAX_PHRASE_WORDS]
        if bad:
            raise Unwritten(f"feature {name}: a phrase is 1 to {MAX_PHRASE_WORDS} words, got {bad[0]!r}")
        features[name] = sorted(set(tuples))
    spec = {"fields": [{"name": n, "type": "enum", "values": [YES, NO]} for n in features],
            "rules": raw.get("rules", [])}
    if "otherwise" in raw:  # kasc_table refuses a table without one
        spec["otherwise"] = raw["otherwise"]
    return kt.validate(spec, classes), features


def phrase_values(features, text):
    """Each feature's value on one message: yes when one of its phrases occurs as whole words."""
    tokens = words(text)
    longest = max((len(p) for phrases in features.values() for p in phrases), default=0)
    grams = {tuple(tokens[i:i + k]) for k in range(1, longest + 1) for i in range(len(tokens) - k + 1)}
    return {name: YES if any(p in grams for p in phrases) else NO for name, phrases in features.items()}
