"""kasc-reply: the answer an upstream reply gives, under the route's reply format
(docs/V2_PROPOSAL.md 8.2). A module is compared with the upstream on answers, in certification
(the compile worker) and in shadow and canaries (kascd, src/reply.rs, the same rule);
tests/fixtures/replies.json is checked by both.

- `text` (the default): the answer is the reply, trimmed.
- `label`: the answer is one of the module's answers (its labels, each one line): the trimmed
  reply, or its last non-empty line, trimmed, when that is one of them. Any other reply gives no
  answer (None), which disagrees with every answer.

    reading = Reading("label", labels)
    reading.answer(reply); reading.agrees(given, reply)
"""

from dataclasses import dataclass

FORMATS = ("text", "label")
# A `label` declaration stands only if this share of the route's replies is already a bare label:
# the module serves the bare label, so the upstream must answer that way nine times in ten.
MIN_BARE_LABEL_SHARE = 0.9

PROMPT = """\
reply_format (optional, default "text"): "label" when the system prompt asks for one label alone and
the replies are that label, sometimes with reasoning on lines before it; a module's answer is then
compared with the reply's last line. "text" otherwise: replies are compared character for character."""


def answer(reply, reply_format, labels):
    """The answer `reply` gives, or None."""
    text = reply.strip()
    if reply_format == "text" or text in labels:
        return text
    lines = [line.strip() for line in text.split("\n") if line.strip()]  # as Rust's str::lines
    return lines[-1] if lines and lines[-1] in labels else None


def one_line(replies):
    """The replies that can be labels: one line once trimmed. A reply that recurs with reasoning
    before its label is not a label of its own."""
    return frozenset(r.strip() for r in replies if r.strip() and "\n" not in r.strip())


def bare_share(replies, labels):
    """The share of `replies` that are a label and nothing else."""
    return sum(r.strip() in labels for r in replies) / len(replies) if replies else 0.0


@dataclass(frozen=True)
class Reading:
    """How one module's answers are compared with upstream replies."""

    format: str = "text"
    labels: frozenset = frozenset()

    def answer(self, reply):
        return answer(reply, self.format, self.labels)

    def agrees(self, given, reply):
        """Whether the module's answer `given` (None: it answered nothing) is the reply's answer."""
        return given is not None and self.answer(reply) == given.strip()
