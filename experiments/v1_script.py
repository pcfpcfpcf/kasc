"""v1's synthesis path, kept as G3's comparison arm (docs/V2_PROPOSAL.md 6.2): the spec schema
and template contracts v1's compile worker sent its synthesis LLM, its spec validation, the
min-max field scaling its scripts read, and the check on the layers a script emits. kascd now asks
for a decision table instead (scripts/kasc_table.py); nothing here runs in kascd.

    prompt = format_instructions()                            # what G3's script arm asks for
    spec = validate(synth.extract_object(reply), classes)     # raises synth.Unavailable
    x, scale, shift, features = encode_fields(values, spec["input_schema"]["fields"])
    layers = wsp_layers(spec["wsp_script"], features, columns, x * scale + shift, labels)

Frozen as G3 ran it (commit cc56f1d): the prompt text must not change, or G3's replies no longer
answer it.
"""

import json

import numpy as np

from experiments import kasc_sandbox as sandbox
from experiments.paths import compiler_module

synth = compiler_module("kasc_synth")

TEMPLATES = ("embed_head", "exact_wsp", "hybrid")
ENCODINGS = ("number", "one_hot")
MAX_FIELDS = 32
MAX_SCRIPT_BYTES = 64 << 10
WSP_MAX_LAYERS = 8
WSP_MAX_WIDTH = 256

SPEC_SCHEMA = {
    "template": f"one of {list(TEMPLATES)}",
    "output_columns": "optional: the classes in the order the last layer emits them (a permutation of `classes`)",
    "label_map": "optional: {reply text: canonical reply text} for replies that mean the same",
    "critical_outputs": "optional: classes whose wrong answers are critical errors",
    "input_schema": {"text_field": "optional: JSON key of the user message holding the text to embed",
                     "fields": [{"name": "JSON key of the user message", "encoding": "number | one_hot",
                                 "values": "one_hot only: the allowed strings"}]},
    "wsp_script": "exact_wsp and hybrid only: Python source using kasc_wsp (see the contracts)",
}

TEMPLATE_CONTRACTS = """\
embed_head: one clipped-ReLU layer from the request embedding (bge-base-en-v1.5) to one column per
  class, fitted by ridge regression on the traces. No script. Use it when the reply depends on the
  meaning of free text only.
exact_wsp: the reply is a rule over structured fields of the user message (a JSON object). Give
  input_schema.fields and a wsp_script that builds the rule from threshold/AND/OR units.
hybrid: the reply depends on both: ridge text scores (features named "text:<class>", in [0, 1])
  come first, then the schema fields; the wsp_script combines them.
wsp_script contract: plain Python run with no network, no files outside its temp dir and only the
  standard library plus kasc_wsp:
""" + sandbox.HELPER.read_text(encoding="utf-8").split('"""')[1]


def format_instructions():
    """v1's synthesis instructions (its worker's `ask_for_spec`), with the template fixed to
    exact_wsp."""
    return "\n".join(["Reply with ONE JSON object matching this schema and nothing else:",
                      json.dumps(SPEC_SCHEMA, indent=1), "", "Templates:", TEMPLATE_CONTRACTS,
                      "Use the exact_wsp template."])


def validate(spec, classes):
    def fail(why):
        raise synth.Unavailable(f"spec rejected: {why}")

    template = spec.get("template")
    if template not in TEMPLATES:
        fail(f"template must be one of {', '.join(TEMPLATES)}")
    label_map = spec.get("label_map") or {}
    if not isinstance(label_map, dict) or not all(isinstance(k, str) and isinstance(v, str)
                                                  for k, v in label_map.items()):
        fail("label_map must map reply text to reply text")
    if any(v not in classes for v in label_map.values()):
        fail("label_map may only merge into replies the upstream gave")
    merged = sorted({label_map.get(c, c) for c in classes})
    columns = spec.get("output_columns")
    if columns is not None and (not isinstance(columns, list) or sorted(columns) != merged):
        fail(f"output_columns must be a permutation of {merged}")
    critical = spec.get("critical_outputs") or []
    if not isinstance(critical, list) or any(c not in merged for c in critical):
        fail("critical_outputs must be classes")
    schema = spec.get("input_schema") or {}
    text_field = schema.get("text_field")
    if text_field is not None and not isinstance(text_field, str):
        fail("input_schema.text_field must be a string or null")
    fields = schema.get("fields") or []
    if not isinstance(fields, list) or len(fields) > MAX_FIELDS:
        fail(f"input_schema.fields must be a list of at most {MAX_FIELDS}")
    for field in fields:
        if not isinstance(field, dict) or not isinstance(field.get("name"), str):
            fail("each field needs a name")
        if field.get("encoding") not in ENCODINGS:
            fail(f"field {field.get('name')}: encoding must be number or one_hot")
        if field["encoding"] == "one_hot" and not (isinstance(field.get("values"), list) and field["values"]
                                                   and all(isinstance(v, str) for v in field["values"])):
            fail(f"field {field['name']}: one_hot needs a list of string values")
    script = spec.get("wsp_script")
    if template != "embed_head":
        if not isinstance(script, str) or not script.strip() or len(script) > MAX_SCRIPT_BYTES:
            fail(f"{template} needs a wsp_script under {MAX_SCRIPT_BYTES} bytes")
        if template == "exact_wsp" and not fields:
            fail("exact_wsp needs input_schema.fields")
    return {"template": template, "label_map": label_map, "output_columns": columns or None,
            "critical_outputs": critical,
            "input_schema": {"text_field": text_field,
                             "fields": [{k: f[k] for k in ("name", "encoding", "values") if k in f} for f in fields]},
            "wsp_script": script if template != "embed_head" else None}


def encode_fields(rows, fields):
    """Raw x columns (as kascd builds them) plus the input_scale/input_shift that map them to
    [0, 1] for the layers, and per-feature descriptions for the WSP payload."""
    columns, scale, shift, features = [], [], [], []
    for index, field in enumerate(fields):
        values = [row[index] for row in rows]
        if field["encoding"] == "number":
            low, high = float(min(values)), float(max(values))
            span = high - low
            columns.append(np.array(values, dtype=np.float64)[:, None])
            scale.append(1.0 / span if span else 0.0)
            shift.append(-low / span if span else 0.0)
            features.append({"name": field["name"], "kind": "number", "raw_min": low, "raw_max": high})
        else:
            onehot = np.array([[1.0 if v == allowed else 0.0 for allowed in field["values"]] for v in values])
            columns.append(onehot)
            scale += [1.0] * len(field["values"])
            shift += [0.0] * len(field["values"])
            features += [{"name": f"{field['name']}={allowed}", "kind": "one_hot"} for allowed in field["values"]]
    matrix = np.concatenate(columns, axis=1) if columns else np.zeros((len(rows), 0))
    return matrix, np.array(scale), np.array(shift), features


def wsp_layers(script, features, classes, train_rows, train_labels):
    """Runs the script in the sandbox and checks what it returns; raises sandbox.SandboxRefused."""
    payload = {"features": features, "classes": classes,
               "examples": [{"x": [round(float(v), 6) for v in row], "label": classes[label]}
                            for row, label in zip(train_rows, train_labels)]}
    result = sandbox.run(script, payload)
    layers = result.get("layers")
    if not isinstance(layers, list) or not 1 <= len(layers) <= WSP_MAX_LAYERS:
        raise sandbox.SandboxRefused(f"WSP script must emit 1..{WSP_MAX_LAYERS} layers")
    arrays, width = [], len(features)
    for i, layer in enumerate(layers):
        try:
            w, b = np.array(layer["w"], dtype=np.float64), np.array(layer["b"], dtype=np.float64)
        except (KeyError, TypeError, ValueError):
            raise sandbox.SandboxRefused(f"layer {i}: needs numeric w and b") from None
        if w.ndim != 2 or w.shape != (width, len(b)) or len(b) > WSP_MAX_WIDTH or not np.isfinite(w).all() \
                or not np.isfinite(b).all():
            raise sandbox.SandboxRefused(f"layer {i}: w must be {width} x n and b n finite numbers, "
                                         f"n <= {WSP_MAX_WIDTH}")
        arrays.append((w, b))
        width = len(b)
    if width != len(classes):
        raise sandbox.SandboxRefused(f"the last layer has {width} units for {len(classes)} classes")
    return arrays
