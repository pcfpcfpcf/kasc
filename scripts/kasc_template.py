"""kasc-template: a route's identity as the template of its system prompt, with typed arguments
(experiment R4, docs/V2_PROPOSAL.md 7.4).

The synthesis LLM reads one deployment's system prompt and marks the parts another deployment of
the same task would set differently, naming each as an argument:

    {"template": "You work for {company}'s {team} team. Reply REVIEW above ${limit}.",
     "arguments": [{"name": "company", "type": "text"}, {"name": "team", "type": "text"},
                   {"name": "limit", "type": "number", "step": 1}]}

    template = compile_template(raw, prompt)   # raises BadTemplate; must match `prompt` itself
    values = match(template, other_prompt)     # {argument: value}, or None when it is not an instance
    template.module_arguments                  # the number and enum arguments, as kasc_table declares them

A text argument is any non-empty span, and no module reads it. Number and enum arguments are
module inputs (kasc_table's `arguments`). A prompt is an instance of the template when:
- it equals the template's literal text, with runs of whitespace compared as one space;
- each number argument is a number (optional sign, digits with optional thousands separators,
  optional decimals) on the argument's grid and within kasc_table.MAX_STEPS steps of 0, where the
  compiled comparison is exact;
- each enum argument is one of its values;
- an argument named twice takes the same text both times.
"""

import re
from dataclasses import dataclass, field

import kasc_table as kt

TYPES = ("number", "enum", "text")
PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
NUMBER = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
WHITESPACE = re.compile(r"\s+")
MAX_ARGUMENTS = 32


class BadTemplate(ValueError):
    """The template cannot be used as written; the message says what to fix."""


@dataclass
class Template:
    text: str
    arguments: dict
    pattern: re.Pattern
    # The argument values of the prompt the template was written from.
    seen: dict = field(default_factory=dict)

    @property
    def module_arguments(self):
        """The number and enum arguments, declared as kasc_table reads them."""
        return [dict(spec) for spec in self.arguments.values() if spec["type"] != "text"]


def normalize(text):
    """Runs of whitespace as one space, as kascd normalises a system prompt."""
    return WHITESPACE.sub(" ", text).strip()


def compile_template(raw, prompt):
    """The template, checked: every placeholder declared and every declaration placed, arguments
    separated by literal text, and the prompt it was written from an instance of it."""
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
    parts, placed, previous_end = [], set(), 0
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
    template = Template(text, arguments, re.compile(pattern(parts, arguments)))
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
    out, named = [], set()
    for kind, value in parts:
        if kind == "literal":
            out.append(re.escape(value))
        elif value in named:
            out.append(f"(?P={value})")
        else:
            named.add(value)
            spec = arguments[value]
            if spec["type"] == "number":
                body = NUMBER
            elif spec["type"] == "enum":
                body = "|".join(re.escape(v) for v in sorted(spec["values"], key=len, reverse=True))
            else:
                body = ".+?"
            out.append(f"(?P<{value}>{body})")
    return "".join(out)


def match(template, prompt):
    """The prompt's argument values, or None when it is not an instance of the template."""
    found = template.pattern.fullmatch(normalize(prompt))
    if found is None:
        return None
    values = {}
    for name, spec in template.arguments.items():
        text = found.group(name)
        if spec["type"] != "number":
            values[name] = text
            continue
        value = float(text.replace(",", ""))
        steps = value / spec["step"]
        if abs(steps - round(steps)) > kt.ON_GRID or abs(steps) > kt.MAX_STEPS:
            return None
        values[name] = value
    return values
