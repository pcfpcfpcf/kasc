"""kasc-table: a decision table, the program an LLM writes for a rule over a request's fields; the
deterministic compiler that turns it into clipped-ReLU layers; and the check that the served INT8
network answers exactly as the table does (docs/V2_PROPOSAL.md 6.2).

    table = validate(raw, classes, observed)    # raises BadTable
    schema = input_schema(table)                # kasc.abi input_schema: one column per number, one per enum value
    layers = compile_layers(table, classes)     # [(w, b), ...], float64, before INT8
    module = tensors(table, classes, lead)      # input scaling and layers, after `lead` ignored columns
    answer(table, message)                      # the table's own reply to a message dict, or None
    rows = probes(table, observed)              # field values on both sides of every threshold
    mismatches(table, served, classes, rows)    # where the served network disagrees with the table

FORMAT is the table's description for the LLM that writes it (kascd's compile worker and G3);
ARGUMENTS_FORMAT adds prompt arguments (experiment R4).

A table:

    {"fields": [{"name": "amount", "type": "number", "step": 1},
                {"name": "plan", "type": "enum", "values": ["FREE", "PRO", "ENTERPRISE"]}],
     "rules": [{"if": [{"field": "plan", "in": ["FREE"]}, {"field": "amount", "op": ">", "value": 500}],
                "then": "REVIEW"},
               {"if": [{"field": "amount", "op": ">=", "value": 10000}], "then": null}],
     "otherwise": "APPROVE"}

A table may also read `arguments`: number or enum values the system prompt supplies (experiment
R4, scripts/kasc_template.py), declared like fields. A condition may test an argument alone, or
compare a number field with a number argument, `{"field": "amount", "op": ">", "argument": "limit"}`.
Inputs are the fields, then the arguments; a message's values and the prompt's arguments arrive
together as one dict wherever this module reads values.

The first rule whose conditions all hold gives the answer; none holding gives `otherwise`. An
answer of null leaves the request to the upstream LLM (the ABSTAIN column). A number condition
compares with `>`, `>=`, `<` or `<=`; an enum condition lists values `in` or `not_in`. A number
field's `step` is the smallest difference between two values it takes (1 for whole numbers, 0.01
for cents); a field's values are multiples of it. Each threshold sits halfway between the two grid
values its condition separates, half a step from each, so the module is exact on the grid.
Where the declared step puts a threshold beyond what float32 resolves, the field takes the coarser
step its observed values show, and keeps the declared one as `declared_step`.

The network, every unit `clip(w.h + b, 0, 1)`, every unit exactly 0 or 1 on grid inputs:
1. one unit per distinct condition: a threshold of slope GAIN_STEPS per step on a number column,
   on the difference of two number columns (cut half a step of the finer grid from the boundary;
   the two steps must divide one another, so the difference lies on the finer grid), or an enum's
   one-hot columns summed (`in`) or subtracted from 1 (`not_in`);
2. one unit per rule: its conditions all hold (their sum minus the count less one);
3. one unit per rule, plus one for `otherwise`: this one holds and no earlier one does;
4. one column per class, then ABSTAIN: the sum of the units of 3 that answer it.
Layers 2-4 compute 2 * (their integer-valued sum) - 0.5 before clipping, so a value off by
rounding still clips to exactly 0 or 1. Stored with `kasc_build.write_kasc(..., exact=True)`:
FP16 would move a threshold by up to 1 part in 2,000 of its value.
"""

import itertools
import math
from decimal import Decimal

import numpy as np

NUMBER_OPS = (">", ">=", "<", "<=")
ENUM_OPS = ("in", "not_in")
# Slope of a threshold unit, in units per step: a grid value half a step away lands 2 units past
# the ramp's centre, so it clips to 0 or 1 with 1.5 to spare for float32 rounding.
GAIN_STEPS = 4.0
# |value| / step at a threshold beyond which float32 (24-bit mantissa) no longer keeps neighbouring
# grid values apart inside g.x + b: 2^20 leaves the rounding of g.x + b at most 0.5 unit.
MAX_STEPS = 2 ** 20
# A threshold within this many steps of a grid value is on the grid (float division noise).
ON_GRID = 1e-6
MAX_FIELDS = 32
MAX_RULES = 100
MAX_PROBES = 50_000
PROBE_SEED = 0


FORMAT = """\
{"fields": [{"name": "<JSON key>", "type": "number", "step": <smallest difference between two values the field takes: 1 for whole numbers, 0.01 for cents>},
            {"name": "<JSON key>", "type": "enum", "values": ["<every value the field takes>"]}],
 "rules": [{"if": [<conditions, all of which must hold>], "then": "<one of the classes>"}],
 "otherwise": "<one of the classes>"}
A condition is {"field": "<number field>", "op": ">" | ">=" | "<" | "<=", "value": <number>},
{"field": "<enum field>", "in": ["<value>"]} or {"field": "<enum field>", "not_in": ["<value>"]}.
The first rule whose conditions all hold gives the reply; when none holds, "otherwise" does. A reply
of null leaves the request to the upstream model: use it only where the rule cannot be written this
way. List every field the rule reads. A message without one of them, or with an enum value the
table does not list, is left to the upstream model."""


ARGUMENTS_FORMAT = """\
The table may also read the arguments of the system prompt. List the number and enum arguments it
reads under "arguments", declared like fields: {"name": "<argument>", "type": "number", "step": ...}
or {"name": "<argument>", "type": "enum", "values": [...]}. A condition may then test an argument
like a field, {"argument": "<argument>", "op": ">", "value": <number>} or {"argument": "<argument>",
"in": ["<value>"]}, or compare a number field with a number argument:
{"field": "<number field>", "op": ">" | ">=" | "<" | "<=", "argument": "<number argument>"}.
The steps of a field and an argument compared this way must divide one another."""


class BadTable(ValueError):
    """The table cannot be compiled as written; the message says what to fix."""


# --- The table -----------------------------------------------------------------------------------


def validate(raw, classes, observed=()):
    """The table, checked against the route's classes, with conditions in a canonical form.
    `observed`: traced messages (dicts), whose values set a number field's step where the declared
    one is too fine for float32 (module docstring)."""
    if not isinstance(raw, dict):
        raise BadTable("a table is a JSON object with fields, rules and otherwise")
    fields = raw.get("fields")
    if not isinstance(fields, list) or not fields:
        raise BadTable("fields: a non-empty list")
    arguments = raw.get("arguments", [])
    if not isinstance(arguments, list):
        raise BadTable("arguments: a list")
    if len(fields) + len(arguments) > MAX_FIELDS:
        raise BadTable(f"fields and arguments: at most {MAX_FIELDS} together")
    by_name = {}
    for kind, declared in (("field", fields), ("argument", arguments)):
        for raw_input in declared:
            name = raw_input.get("name") if isinstance(raw_input, dict) else None
            if not isinstance(name, str) or not name or name in by_name:
                raise BadTable(f"{kind}s: every field and argument needs a distinct name, got {raw_input!r}")
            by_name[name] = declared_input(raw_input, f"{kind} {name}")
    prompt = {a["name"] for a in arguments}
    rules = raw.get("rules", [])
    if not isinstance(rules, list) or len(rules) > MAX_RULES:
        raise BadTable(f"rules: a list of at most {MAX_RULES}")
    coarsen_steps(by_name, rules, observed)
    checked = []
    for i, rule in enumerate(rules):
        if not isinstance(rule, dict) or not isinstance(rule.get("if", []), list):
            raise BadTable(f"rule {i}: needs a list of conditions under 'if'")
        conditions = [condition(c, by_name, prompt, f"rule {i}") for c in rule.get("if", [])]
        checked.append({"if": conditions, "then": reply(rule.get("then"), classes, f"rule {i}")})
    if "otherwise" not in raw:
        raise BadTable("otherwise: the answer when no rule holds (null leaves it to the LLM)")
    table = {"fields": [by_name[f["name"]] for f in fields], "rules": checked,
             "otherwise": reply(raw["otherwise"], classes, "otherwise")}
    if arguments:
        table["arguments"] = [by_name[a["name"]] for a in arguments]
    return table


def written(table):
    """A canonical table (`validate`'s output, as receipts keep it) written as a spec writes one;
    `validate` reads it back to the same table."""
    argument_names = {a["name"] for a in table.get("arguments", [])}

    def condition(cond):
        subject = "argument" if cond["field"] in argument_names else "field"
        if "other" in cond:
            return {"field": cond["field"], "op": cond["op"], "argument": cond["other"]}
        if cond["op"] in ENUM_OPS:
            return {subject: cond["field"], cond["op"]: cond["value"]}
        return {subject: cond["field"], "op": cond["op"], "value": cond["value"]}

    spec = {"fields": table["fields"], "otherwise": table["otherwise"],
            "rules": [{"if": [condition(c) for c in rule["if"]], "then": rule["then"]} for rule in table["rules"]]}
    if "arguments" in table:
        spec["arguments"] = table["arguments"]
    return spec


def declared_input(raw, where):
    """A field or argument declaration: a number with a positive step, or an enum."""
    kind = raw.get("type")
    if kind == "number":
        step = raw.get("step")
        if not is_number(step) or step <= 0:
            raise BadTable(f"{where}: a number needs a positive step")
        return {"name": raw["name"], "type": "number", "step": float(step)}
    if kind == "enum":
        values = raw.get("values")
        if not isinstance(values, list) or not values or not all(isinstance(v, str) for v in values) \
                or len(set(values)) != len(values):
            raise BadTable(f"{where}: an enum needs a list of distinct strings")
        return {"name": raw["name"], "type": "enum", "values": list(values)}
    raise BadTable(f"{where}: type must be number or enum")


def inputs(table):
    """The table's inputs in column order: the message fields, then the prompt arguments."""
    return table["fields"] + table.get("arguments", [])


def coarsen_steps(fields, rules, observed):
    """Gives each number field whose declared step puts one of its thresholds past MAX_STEPS the
    step its observed values show, when that one is coarser: a table may declare cents for amounts
    traffic only ever gives in whole dollars. A field nobody observed keeps its step, and
    `condition` refuses the threshold."""
    for name, field in fields.items():
        if field["type"] != "number":
            continue
        values = [c.get("value") for rule in rules if isinstance(rule, dict) and isinstance(rule.get("if"), list)
                  for c in rule["if"] if isinstance(c, dict) and c.get("field") == name]
        largest = max((abs(v) for v in values if is_number(v)), default=0.0)
        seen = [m[name] for m in observed if is_number(m.get(name))]
        if largest / field["step"] <= MAX_STEPS or not seen:
            continue
        step = observed_step(seen)
        if step > field["step"]:
            field["declared_step"], field["step"] = field["step"], step


def observed_step(values):
    """The grid `values` lie on, from the most decimals any of them shows: 1 for whole numbers,
    0.01 for cents."""
    places = max(-min(Decimal(repr(float(v))).normalize().as_tuple().exponent, 0) for v in values)
    return 10.0 ** -places


def condition(raw, fields, prompt, where):
    """A condition in canonical form: {"field": input, "op", "value"}, or {"field", "op", "other":
    argument} for a number field compared with a number argument. `prompt`: the argument names."""
    if not isinstance(raw, dict):
        raise BadTable(f"{where}: a condition is an object, got {raw!r}")
    on_field = "field" in raw
    subject = raw["field"] if on_field else raw.get("argument")
    if not isinstance(subject, str) or subject not in fields or (subject in prompt) == on_field:
        kind = "fields" if on_field else "arguments"
        raise BadTable(f"{where}: a condition names one of the {kind}, got {raw!r}")
    field = fields[subject]
    if on_field and "argument" in raw:
        return comparison(raw, field, fields, prompt, where)
    if field["type"] == "number":
        op, value = raw.get("op"), raw.get("value")
        if op not in NUMBER_OPS or not is_number(value):
            raise BadTable(f"{where}: number field {field['name']} needs op in {list(NUMBER_OPS)} and a number value")
        if abs(value) / field["step"] > MAX_STEPS:
            raise BadTable(f"{where}: {field['name']} {op} {value} is {abs(value) / field['step']:.0f} steps from 0, "
                           f"more than float32 resolves ({MAX_STEPS})")
        return {"field": field["name"], "op": op, "value": float(value)}
    ops = [op for op in ENUM_OPS if op in raw]
    if len(ops) != 1 or not isinstance(raw[ops[0]], list) or not raw[ops[0]]:
        raise BadTable(f"{where}: enum field {field['name']} needs one non-empty list under 'in' or 'not_in'")
    unknown = [v for v in raw[ops[0]] if v not in field["values"]]
    if unknown:
        raise BadTable(f"{where}: {field['name']} has no value {unknown[0]!r}")
    return {"field": field["name"], "op": ops[0], "value": sorted(set(raw[ops[0]]), key=field["values"].index)}


def comparison(raw, field, fields, prompt, where):
    """A number field compared with a number argument: a threshold on their difference. It is
    exact while both values stay within MAX_STEPS steps of 0, which no static check can see: the
    template matcher refuses larger arguments, and a runtime serving such a table must refuse
    larger fields too."""
    name = raw["argument"]
    if field["type"] != "number" or not isinstance(name, str) or name not in prompt \
            or fields[name]["type"] != "number":
        raise BadTable(f"{where}: a number field can be compared with a number argument, got {raw!r}")
    other = fields[name]
    if raw.get("op") not in NUMBER_OPS:
        raise BadTable(f"{where}: {field['name']} needs op in {list(NUMBER_OPS)}")
    coarse, fine = max(field["step"], other["step"]), min(field["step"], other["step"])
    if abs(coarse / fine - round(coarse / fine)) > ON_GRID:
        raise BadTable(f"{where}: the steps of {field['name']} ({field['step']:g}) and {other['name']} "
                       f"({other['step']:g}) must divide one another")
    return {"field": field["name"], "op": raw["op"], "other": other["name"]}


def reply(value, classes, where):
    if value is not None and value not in classes:
        raise BadTable(f"{where}: answer {value!r} is not one of the route's replies {sorted(classes)}")
    return value


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value)


def input_schema(table):
    """The kasc.abi input_schema kascd fills: the table's fields, in order, from the JSON user
    message, then its arguments, in order, from the system prompt its template matched."""
    def column(spec):
        if spec["type"] == "number":
            return {"name": spec["name"], "encoding": "number"}
        return {"name": spec["name"], "encoding": "one_hot", "values": spec["values"]}

    schema = {"text_field": None, "fields": [column(f) for f in table["fields"]]}
    if table.get("arguments"):
        schema["arguments"] = [column(a) for a in table["arguments"]]
    return schema


def holds(cond, values):
    """Whether the condition holds for `values`, a dict of every input the table reads."""
    value = values[cond["field"]]
    op, target = cond["op"], values[cond["other"]] if "other" in cond else cond["value"]
    if op == ">":
        return value > target
    if op == ">=":
        return value >= target
    if op == "<":
        return value < target
    if op == "<=":
        return value <= target
    return (value in target) == (op == "in")


def boundary(op, value, step):
    """The grid index m such that the condition separates grid values m*step and (m+1)*step."""
    q = value / step
    q = round(q) if abs(q - round(q)) < ON_GRID else q
    return math.floor(q) if op in (">", "<=") else math.ceil(q) - 1


def grid_value(index, step):
    """index * step as the float a JSON number on that grid parses to (2500.5, not 2500.5000000000005)."""
    return float(Decimal(index) * Decimal(repr(step)))


def answer(table, values):
    """The table's reply to one message (a dict of field values, and of argument values if it reads
    any): a class, or None for the upstream."""
    for rule in table["rules"]:
        if all(holds(c, values) for c in rule["if"]):
            return rule["then"]
    return table["otherwise"]


# --- The compiler --------------------------------------------------------------------------------


def columns(table):
    """Input column of each number field and of each (enum field, value)."""
    index, at = {}, 0
    for field in inputs(table):
        if field["type"] == "number":
            index[field["name"]] = at
            at += 1
        else:
            for value in field["values"]:
                index[(field["name"], value)] = at
                at += 1
    return index, at


def encode(table, messages):
    """x as kascd fills it from the table's input schema (raw numbers, one-hot enums), one row
    per dict of input values."""
    index, width = columns(table)
    x = np.zeros((len(messages), width))
    for row, message in enumerate(messages):
        for field in inputs(table):
            value = message[field["name"]]
            if field["type"] == "number":
                x[row, index[field["name"]]] = value
            else:
                x[row, index[(field["name"], value)]] = 1.0
    return x


def compile_layers(table, classes):
    """The four layers described in the module docstring, as (w, b) float64 pairs. The last layer
    has one column per class (in `classes` order) and then ABSTAIN."""
    index, width = columns(table)
    steps = {f["name"]: f["step"] for f in inputs(table) if f["type"] == "number"}
    atoms = []
    for rule in table["rules"]:
        for cond in rule["if"]:
            if atom(cond) not in atoms:
                atoms.append(atom(cond))
    w1, b1 = np.zeros((width, max(len(atoms), 1))), np.zeros(max(len(atoms), 1))
    for unit, (name, op, value) in enumerate(atoms):
        if op in NUMBER_OPS:
            other = value[1] if isinstance(value, tuple) else None
            # x op v, or x - other op 0 on the finer of the two grids.
            step = min(steps[name], steps[other]) if other else steps[name]
            cut = (boundary(op, 0.0 if other else value, step) + 0.5) * step
            gain = GAIN_STEPS / step
            sign = 1.0 if op in (">", ">=") else -1.0
            w1[index[name], unit] = sign * gain
            if other:
                w1[index[other], unit] = -sign * gain
            b1[unit] = 0.5 - sign * gain * cut
        else:
            for v in value:
                w1[index[(name, v)], unit] = 2.0 if op == "in" else -2.0
            b1[unit] = -0.5 if op == "in" else 1.5
    rules = table["rules"]
    w2, b2 = np.zeros((w1.shape[1], max(len(rules), 1))), np.zeros(max(len(rules), 1))
    for r, rule in enumerate(rules):
        keys = {atom(c) for c in rule["if"]}
        for key in keys:
            w2[atoms.index(key), r] = 2.0
        b2[r] = 2.0 * (1 - len(keys)) - 0.5
    # Layer 3: rule r fires when it holds and no earlier rule does; the last unit is `otherwise`.
    w3, b3 = np.zeros((w2.shape[1], len(rules) + 1)), np.zeros(len(rules) + 1)
    for r in range(len(rules)):
        w3[r, r] = 2.0
        w3[:r, r] = -2.0
        b3[r] = -0.5
    w3[:len(rules), len(rules)] = -2.0
    b3[len(rules)] = 1.5
    answers = [rule["then"] for rule in rules] + [table["otherwise"]]
    outputs = list(classes) + [None]
    w4, b4 = np.zeros((len(answers), len(outputs))), np.full(len(outputs), -0.5)
    for unit, value in enumerate(answers):
        w4[unit, outputs.index(value)] = 2.0
    return [(w1, b1), (w2, b2), (w3, b3), (w4, b4)]


def atom(cond):
    """A condition as a hashable key; conditions with the same key share a unit."""
    if "other" in cond:
        return cond["field"], cond["op"], ("other", cond["other"])
    value = cond["value"]
    return cond["field"], cond["op"], tuple(value) if isinstance(value, list) else value


def tensors(table, classes, lead=0):
    """The module's tensors as kasc_build writes them: identity input scaling (numbers stay raw)
    and the four layers. `lead` input columns come first and are ignored (zero rows in w0):
    kascd puts the request's embedding there."""
    _, width = columns(table)
    out = {"input_scale": np.ones(lead + width), "input_shift": np.zeros(lead + width)}
    for i, (w, b) in enumerate(compile_layers(table, classes)):
        out[f"w{i}"], out[f"b{i}"] = (np.concatenate([np.zeros((lead, w.shape[1])), w]) if i == 0 else w), b
    return out


# --- The check -----------------------------------------------------------------------------------


def probes(table, observed=()):
    """Value dicts that put every input on both sides of each of its thresholds: for a number, the
    two grid values each threshold separates and one more beyond each, and the observed values'
    extremes (for an argument also half and twice them); for an enum, each value. Every
    combination when there are at most MAX_PROBES, else that many drawn at random. A field
    compared with an argument also gets, for every value of the argument, the four grid values
    of the field around it, each probed with that value of the argument."""
    values, ties = {}, []
    arguments = {a["name"] for a in table.get("arguments", [])}
    for field in inputs(table):
        name = field["name"]
        if field["type"] == "enum":
            values[name] = list(field["values"])
            continue
        step = field["step"]
        candidates = {0.0}
        for rule in table["rules"]:
            for cond in rule["if"]:
                if cond["field"] == name and "other" in cond:
                    ties.append(cond)
                elif cond["field"] == name:
                    m = boundary(cond["op"], cond["value"], step)
                    candidates |= {grid_value(m + k, step) for k in (-1, 0, 1, 2)}
        seen = [m[name] for m in observed if is_number(m.get(name))]
        if seen:
            candidates |= {float(min(seen)), float(max(seen))}
        if name in arguments:
            candidates |= {grid_value(round(v * f / step), step) for v in seen for f in (0.5, 2.0)}
        values[name] = sorted(candidates)
    names = [f["name"] for f in inputs(table)]
    total = int(np.prod([len(values[n]) for n in names], dtype=float))
    if total <= MAX_PROBES:
        found = [dict(zip(names, combo)) for combo in itertools.product(*(values[n] for n in names))]
    else:
        rng = np.random.default_rng(PROBE_SEED)
        found = [{n: values[n][rng.integers(len(values[n]))] for n in names} for _ in range(MAX_PROBES)]
    steps = {f["name"]: f["step"] for f in inputs(table) if f["type"] == "number"}
    for i, cond in enumerate(ties):
        name, other = cond["field"], cond["other"]
        step = min(steps[name], steps[other])
        m = boundary(cond["op"], 0.0, step)
        for j, base in enumerate(values[other]):
            for k in (-1, 0, 1, 2):
                # The other inputs take an existing probe's values, a different one each time.
                probe = dict(found[(i * 31 + j * 7 + k) % len(found)])
                probe[other], probe[name] = base, grid_value(round(base / step) + m + k, step)
                found.append(probe)
    return found


def outputs(x, served):
    """Every output column of the served network, computed in float32 as kascd computes it."""
    h = np.asarray(x, dtype=np.float32) * served["input_scale"].astype(np.float32) \
        + served["input_shift"].astype(np.float32)
    layer = 0
    while f"w{layer}" in served:
        h = np.clip(h @ served[f"w{layer}"].astype(np.float32) + served[f"b{layer}"].astype(np.float32), 0, 1)
        layer += 1
    return h


def decisions(x, served, abstain):
    """The served network's decision per row (kascd's argmax, answer columns winning ties), with
    `abstain` where the ABSTAIN column wins or no column reaches 1/2."""
    h = outputs(x, served)
    choice = h.argmax(axis=1)
    return np.where(h.max(axis=1) >= 0.5, choice, abstain)


def mismatches(table, served, classes, messages):
    """Messages on which the served tensors (as kasc_build.read_kasc returns them) decide other
    than the table, with both answers. Columns before the fields (`tensors`' `lead`) are zero."""
    if not messages:
        return []
    outputs = list(classes) + [None]
    x = encode(table, messages)
    lead = len(served["input_scale"]) - x.shape[1]
    got = decisions(np.concatenate([np.zeros((len(x), lead)), x], axis=1), served, len(classes))
    found = []
    for message, column in zip(messages, got):
        want = answer(table, message)
        if outputs[column] != want:
            found.append({"message": message, "table": want, "network": outputs[column]})
    return found
