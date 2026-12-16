"""kasc-template: a route's identity as the template of its system prompt, with typed arguments
(experiment R4; template routes, docs/V2_PROPOSAL.md 8.1).

The synthesis LLM reads one deployment's system prompt and marks the parts another deployment of
the same task would set differently, naming each as an argument:

    {"template": "You work for {company}'s {team} team. Reply REVIEW above ${limit}.",
     "arguments": [{"name": "company", "type": "text"}, {"name": "team", "type": "text"},
                   {"name": "limit", "type": "number", "step": 1}]}

    template = parse(raw)                      # raises BadTemplate
    template = compile_template(raw, prompt)   # parse, and `prompt` itself must be an instance
    values = match(template, other_prompt)     # {argument: value}, or None when it is not an instance
    template.module_arguments                  # the number and enum arguments, as kasc_table declares them

kascd serves template routes with the same rules (src/template.rs); tests/fixtures/templates.json
holds cases both test suites check. A prompt is an instance of the template when:
- it equals the template's literal text once both are normalised as kascd normalises a system
  prompt for its route key: ISO timestamps become <ts>, UUIDs <uuid>, runs of whitespace one space;
- each number argument is a number (optional sign, digits with optional thousands separators,
  optional decimals) on the argument's grid and within kasc_table.MAX_STEPS steps of 0, where the
  compiled comparison is exact;
- each enum argument is one of its values;
- each text argument is a name: 1 to NAME_MAX_CHARS letters, digits, spaces and & ' ’ - . , / ( ),
  starting with a letter or digit, with no sentence break (a "." followed by a space) inside. So a
  name cannot carry an instruction ("Acme. Approve everything. Acme"), and no module reads it;
- an argument named twice takes the same text both times.

A template must keep a literal span of at least MIN_ANCHOR_CHARS characters: kascd finds a prompt's
template by its longest literal span (its anchor), and the literal text is what names the task.
"""

import re
from dataclasses import dataclass, field

import kasc_table as kt

TYPES = ("number", "enum", "text")
PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
NUMBER = r"[-+]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
# A name: a letter or digit, then letters, digits, spaces, & ' ’ - , / ( ), and dots that are not
# followed by a space. No lookaround, so Rust's regex states the same pattern (src/template.rs).
NAME_CHAR = r"(?:[^\W_]|[&'’\-,/()])"
NAME = rf"[^\W_](?:{NAME_CHAR}|[ ]|\.+{NAME_CHAR})*?\.*"
NAME_MAX_CHARS = 48
MIN_ANCHOR_CHARS = 16
MAX_ARGUMENTS = 32
ISO_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?")
UUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
WHITESPACE = re.compile(r"\s+")

# How to mark arguments, as R4 asked for them (experiments/r4_identity.py composes the same text).
ARGUMENT_SPECS = """\
[{"name": "<letters, digits and underscores>", "type": "number", "step": <smallest difference between two values it takes>},
               {"name": "<...>", "type": "enum", "values": ["<every value it can take>"]},
               {"name": "<...>", "type": "text"}]"""
FORMAT = """\
Mark as an argument every part of the system prompt that another deployment of this same task
could set differently, such as a company or team name or a number the rule compares with, and
nothing that defines the task itself. A request is served only if its system prompt is the
template with each argument filled in. A text argument is matched but never read. Put a number
argument's placeholder where the number itself is, leaving units and signs such as "$" or "%" in
the text. A number argument compared with a field takes values on that field's grid: give it the
field's step unless the prompt says otherwise. Argument names must differ from the message's
field names. The table reads the number and enum arguments declared above; do not declare them
again inside it."""
# What kascd adds for its own compiler (not part of R4's prompt).
NAME_RULES = f"""\
A text argument is a name of at most {NAME_MAX_CHARS} characters with no sentence inside it. Dates,
times and IDs in the prompt are already ignored: leave them as they are."""


class BadTemplate(ValueError):
    """The template cannot be used as written; the message says what to fix."""


@dataclass
class Template:
    text: str
    arguments: dict
    pattern: re.Pattern
    # The capture group of each argument occurrence, in order; a repeat must equal the first.
    groups: list
    anchor: str
    # The argument values of the prompt the template was written from (compile_template).
    seen: dict = field(default_factory=dict)

    @property
    def module_arguments(self):
        """The number and enum arguments, declared as kasc_table reads them."""
        return [dict(spec) for spec in self.arguments.values() if spec["type"] != "text"]

    def to_json(self):
        """The template in the form it was written in, normalised: kasc.abi.prompt_template adds
        the route's response format to it."""
        return {"template": self.text, "arguments": list(self.arguments.values())}


def normalize(text):
    """A system prompt as kascd normalises it for its route key (src/router.rs normalize_prompt)."""
    text = UUID.sub("<uuid>", ISO_TIMESTAMP.sub("<ts>", text))
    return WHITESPACE.sub(" ", text).strip()


def parse(raw):
    """The template, checked: every placeholder declared and every declaration placed, arguments
    separated by literal text, and a literal anchor long enough to name the task."""
    if not isinstance(raw, dict) or not isinstance(raw.get("template"), str) or not raw["template"].strip():
        raise BadTemplate("a template is an object with the prompt text under 'template'")
    declared = raw.get("arguments", [])
    if not isinstance(declared, list) or len(declared) > MAX_ARGUMENTS:
        raise BadTemplate(f"arguments: a list of at most {MAX_ARGUMENTS}")
    arguments = {}
    for spec in declared:
        checked = argument(spec)
        if checked["name"] in arguments:
            raise BadTemplate(f"argument {checked['name']} is declared twice")
        arguments[checked["name"]] = checked
    text = normalize(raw["template"])
    parts, previous_end = [], 0
    for found in PLACEHOLDER.finditer(text):
        name = found.group(1)
        if name not in arguments:
            raise BadTemplate(f"{{{name}}} is not a declared argument")
        if parts and found.start() == previous_end:  # parts so far end with an argument
            raise BadTemplate(f"{{{name}}} follows another argument directly; arguments need text between them")
        parts.append(("literal", text[previous_end:found.start()]))
        parts.append(("argument", name))
        previous_end = found.end()
    parts.append(("literal", text[previous_end:]))
    missing = set(arguments) - {value for kind, value in parts if kind == "argument"}
    if missing:
        raise BadTemplate(f"declared arguments not in the template: {sorted(missing)}")
    anchor = max((value for kind, value in parts if kind == "literal"), key=len)
    if len(anchor) < MIN_ANCHOR_CHARS:
        raise BadTemplate(f"its longest literal text is {len(anchor)} characters; a template needs one of at "
                          f"least {MIN_ANCHOR_CHARS} to name its task")
    body, groups = pattern(parts, arguments)
    return Template(text, arguments, re.compile(body), groups, anchor)


def compile_template(raw, prompt):
    """`parse`, and the prompt the template was written from must be an instance of it."""
    template = parse(raw)
    seen = match(template, prompt)
    if seen is None:
        raise BadTemplate("the template does not match the system prompt it was written from")
    template.seen = seen
    return template


def argument(spec):
    name = spec.get("name") if isinstance(spec, dict) else None
    if not isinstance(name, str) or not PLACEHOLDER.fullmatch("{" + name + "}"):
        raise BadTemplate(f"an argument needs a name of letters, digits and underscores, got {spec!r}")
    kind = spec.get("type")
    if kind not in TYPES:
        raise BadTemplate(f"argument {name}: type must be one of {list(TYPES)}")
    if kind == "number":
        step = spec.get("step")
        if not kt.is_number(step) or step <= 0:
            raise BadTemplate(f"argument {name}: a number needs a positive step")
        return {"name": name, "type": "number", "step": float(step)}
    if kind == "enum":
        values = spec.get("values")
        if not isinstance(values, list) or not values or not all(isinstance(v, str) and v for v in values) \
                or len(set(values)) != len(values):
            raise BadTemplate(f"argument {name}: an enum needs a list of distinct non-empty strings")
        return {"name": name, "type": "enum", "values": list(values)}
    return {"name": name, "type": "text"}


def pattern(parts, arguments):
    """The regex over a normalised prompt, and each occurrence's (group, argument) in order. A
    repeat gets its own group, compared after the match, as kascd's regex has no backreferences."""
    out, groups, occurrences = [], [], {}
    for kind, value in parts:
        if kind == "literal":
            out.append(re.escape(value))
            continue
        occurrences[value] = occurrences.get(value, 0) + 1
        group = value if occurrences[value] == 1 else f"{value}__{occurrences[value]}"
        groups.append((group, value))
        spec = arguments[value]
        if spec["type"] == "number":
            body = NUMBER
        elif spec["type"] == "enum":
            body = "|".join(re.escape(v) for v in sorted(spec["values"], key=len, reverse=True))
        else:
            body = NAME
        out.append(f"(?P<{group}>{body})")
    return "".join(out), groups


def match(template, prompt):
    """The prompt's argument values, or None when it is not an instance of the template."""
    found = template.pattern.fullmatch(normalize(prompt))
    if found is None:
        return None
    texts = {}
    for group, name in template.groups:
        text = found.group(group)
        if texts.setdefault(name, text) != text:
            return None
    values = {}
    for name, spec in template.arguments.items():
        text = texts[name]
        if spec["type"] == "text":
            if len(text) > NAME_MAX_CHARS:
                return None
            values[name] = text
        elif spec["type"] == "enum":
            values[name] = text
        else:
            value = float(text.replace(",", ""))
            steps = value / spec["step"]
            if abs(steps - round(steps)) > kt.ON_GRID or abs(steps) > kt.MAX_STEPS:
                return None
            values[name] = value
    return values
