"""kasc-compile-worker: kascd's background compiler for one route. kascd runs it, one at a time:

    python3 -E scripts/kasc_compile_worker.py --job $KASC_HOME/compile/<name>.job.json

The job (written by src/compiler.rs) holds the route's traces in two lists. `samples` is a
uniform random sample of the route's traffic: every request while no module is active, then one
coin per request at `canary_rate`. `examples` are the active module's other declined requests.
The job also holds user texts of other routes (OOD probes), earlier failures, the `[compiler]`
table (with `epsilon` and `delta`), kascd's listen address and the embedder snapshot.

A sample's role is fixed by a hash of its timestamp and text: `certify_share` of them certify,
the rest fit. No module of the route ever trains on a certify sample, so each one can certify the
next. The worker:

1. `cold` (the same request answered the same way >= 3 times): one prototype column per request,
   uncertified, as in v1;
2. `full`, the route's first module: asks the compiler LLM for a synthesis spec
   (scripts/kasc_synth.py; a backend that cannot answer degrades to `embed_head`) and builds it on
   the fit traces: `embed_head` (ridge, lambda by exact leave-one-out), `exact_wsp` or `hybrid`
   (WSP layers run in scripts/kasc_sandbox.py; a refused sandbox falls back to `embed_head`). It
   keeps the Stage 2 gate (experiment G2);
3. `recompile`, a route whose active `embed_head` module has seen the route's traces double: an
   analytic `embed_head` on the fit samples plus the declined requests. Replies outside its
   classes train its ABSTAIN column, and it has no Stage 2 gate (G2b);
4. certifies the INT8 candidate's answer threshold on the certify samples (Learn-then-Test,
   scripts/kasc_certify.py) and writes it as `decide_min`. It refuses when no threshold certifies
   error <= epsilon or the rest of the Reality Gate fails, and refuses a recompile that does not
   beat the module it would replace on the same certify samples;
5. refuses a candidate whose tensor payload matches an archived module or an earlier refusal;
6. writes `modules/<name>.state.json` and then `modules/<name>.kasc`, each atomically: a first
   module in shadow, a recompile active (kascd then archives the module it replaces). kascd
   reloads when the worker exits 0.

Prints one JSON object on stdout. Exit 0 compiled, 1 refused (the object holds the reason, the
failing gates and the payload hash for kascd's negative receipt), 2 bad job.
"""

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

import kasc_build as kb
import kasc_certify as kc
import kasc_sandbox
import kasc_synth

COLD_REPEATS = 3
COLD_MIN_COSINE = 0.96
COLD_MAX_PROTOTYPES = 15
FULL_MIN_TRACES = kb.RIDGE_MIN_TRACES
MIN_PER_REPLY = kb.MIN_TRACES_PER_REPLY
PROMPT_EXAMPLES = 64
SCHEMA_MIN_FIT = 0.8  # share of traces a spec's input_schema must parse
WSP_MAX_LAYERS = 8
WSP_MAX_WIDTH = 256
OOD_FIELD_SEED = 1
# The score of a request the module will not answer (gate closed, or ABSTAIN wins): below every
# output, so no certified threshold can admit it.
REFUSED = -1.0

# The Reality Gate (docs/V1_DESIGN.md section 6) beside the certificate, which replaced its
# held-out agreement check (docs/V2_PROPOSAL.md section 8).
MIN_HELDOUT_COVERAGE = kb.MIN_HELDOUT_COVERAGE
MIN_OOD_ABSTAIN = kb.MIN_OOD_ABSTAIN
MIN_INT8_PARITY = kb.MIN_INT8_PARITY
MAX_DELTA_NLL = kb.MAX_DELTA_NLL
MAX_CRITICAL_ERROR = 0.005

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
""" + kasc_sandbox.HELPER.read_text(encoding="utf-8").split('"""')[1]


class Refused(Exception):
    def __init__(self, reason, gates=None, payload=None):
        super().__init__(reason)
        self.gates, self.payload = gates or [], payload


def log(message):
    print(f"kasc-compile: {message}", file=sys.stderr, flush=True)


def fold(text):
    return " ".join(text.lower().split())


# --- Examples ----------------------------------------------------------------------------------


def is_certify_sample(sample, share):
    """A sample's role, fixed by its timestamp and text, so it never changes between compiles."""
    digest = hashlib.sha256(f"{sample['timestamp']}\n{sample['text']}".encode()).digest()
    return int.from_bytes(digest[:8], "big") < share * 2 ** 64


def split_roles(job):
    """(fit, certify): the declined requests plus the fit samples, and the certify samples."""
    samples = job["samples"]
    certify = [s for s in samples if is_certify_sample(s, job["certify_share"])]
    fit = job["examples"] + [s for s in samples if not is_certify_sample(s, job["certify_share"])]
    return fit, certify


def cold_examples(examples):
    """Texts asked >= COLD_REPEATS times (case and whitespace folded), always answered alike with
    text (an empty reply, e.g. a tool call, is no answer a module could give)."""
    replies, counts, raw = {}, Counter(), {}
    for example in (e for e in examples if e["reply"].strip()):
        key = fold(example["text"])
        replies.setdefault(key, set()).add(example["reply"])
        counts[key] += 1
        raw.setdefault(key, example["text"])
    chosen = [k for k, n in counts.most_common() if n >= COLD_REPEATS and len(replies[k]) == 1]
    chosen = chosen[:COLD_MAX_PROTOTYPES]
    return [raw[k] for k in chosen], [next(iter(replies[k])) for k in chosen]


def recurring_classes(replies):
    """Replies that recur often enough to be a module's answers; an empty reply never is."""
    counts = Counter(replies)
    recurring = {r for r, n in counts.items() if n >= MIN_PER_REPLY and r.strip()}
    if len(recurring) < 2 or sum(counts[r] for r in recurring) < FULL_MIN_TRACES:
        return None
    return recurring


def consistent(examples):
    """kb.consistent_examples over job examples: one reply per distinct text, conflicts dropped."""
    return kb.consistent_examples([{"user_text": e["text"], "upstream_response": e["reply"]} for e in examples])


def parse_inputs(texts, schema):
    """(embed text, raw field values) per user text under `schema`, or None where it does not fit.
    Mirrors src/features.rs: with a text_field the user message must be a JSON object."""
    fields = schema.get("fields") or []
    text_field = schema.get("text_field")
    parsed = []
    for text in texts:
        try:
            message = json.loads(text)
        except ValueError:
            message = None
        message = message if isinstance(message, dict) else None
        embed_text = text
        if message is not None and text_field is not None:
            embed_text = message.get(text_field)
            if not isinstance(embed_text, str):
                parsed.append(None)
                continue
        values = []
        for field in fields:
            value = (message or {}).get(field["name"])
            if field["encoding"] == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
                values.append(float(value))
            elif field["encoding"] == "one_hot" and value in field["values"]:
                values.append(value)
            else:
                values = None
                break
        parsed.append(None if values is None else (embed_text, values))
    return parsed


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


def module_inputs(texts, schema, embed):
    """x as kascd builds it for each text that fits `schema` (embedding, then raw field columns),
    and the indices of those texts; texts that do not fit are requests the module never sees."""
    parsed = parse_inputs(texts, schema)
    rows = [i for i, p in enumerate(parsed) if p is not None]
    if not rows:
        return np.zeros((0, 0)), rows
    x_text = embed([parsed[i][0] for i in rows])
    x_fields, _, _, _ = encode_fields([parsed[i][1] for i in rows], schema.get("fields") or [])
    return np.concatenate([x_text, x_fields], axis=1), rows


# --- Templates ---------------------------------------------------------------------------------


def router_tensors(embeddings, background_mean, field_width):
    u, tau, fit = kb.background_gate(embeddings, background_mean)
    pad = np.zeros(field_width)
    centroid = np.concatenate([kb.unit(embeddings.mean(axis=0)), pad])
    return {"router_centroid": centroid[None, :], "router_u": np.concatenate([u, pad])[None, :],
            "router_tau": np.array([tau])}, fit


def with_abstain(weights, bias):
    return np.concatenate([weights, np.zeros((weights.shape[0], 1))], axis=1), np.append(bias, 0.0)


def wsp_layers(script, features, classes, train_rows, train_labels):
    """Runs the script in the sandbox and checks what it returns; raises SandboxRefused."""
    payload = {"features": features, "classes": classes,
               "examples": [{"x": [round(float(v), 6) for v in row], "label": classes[label]}
                            for row, label in zip(train_rows, train_labels)]}
    result = kasc_sandbox.run(script, payload)
    layers = result.get("layers")
    if not isinstance(layers, list) or not 1 <= len(layers) <= WSP_MAX_LAYERS:
        raise kasc_sandbox.SandboxRefused(f"WSP script must emit 1..{WSP_MAX_LAYERS} layers")
    arrays, width = [], len(features)
    for i, layer in enumerate(layers):
        try:
            w, b = np.array(layer["w"], dtype=np.float64), np.array(layer["b"], dtype=np.float64)
        except (KeyError, TypeError, ValueError):
            raise kasc_sandbox.SandboxRefused(f"layer {i}: needs numeric w and b") from None
        if w.ndim != 2 or w.shape != (width, len(b)) or len(b) > WSP_MAX_WIDTH or not np.isfinite(w).all() \
                or not np.isfinite(b).all():
            raise kasc_sandbox.SandboxRefused(f"layer {i}: w must be {width} x n and b n finite numbers, "
                                              f"n <= {WSP_MAX_WIDTH}")
        arrays.append((w, b))
        width = len(b)
    if width != len(classes):
        raise kasc_sandbox.SandboxRefused(f"the last layer has {width} units for {len(classes)} classes")
    return arrays


def build_full(spec, x_text, x_fields, field_scale, field_shift, features, labels, classes, background_mean):
    """Tensors and fit facts for `spec['template']`, trained on every row given, plus each row's
    leave-one-out outputs when the template is a plain ridge (`embed_head`), else None."""
    dim, field_width = x_text.shape[1], x_fields.shape[1]
    router, fit = router_tensors(x_text, background_mean, field_width)
    scale = np.concatenate([np.ones(dim), field_scale])
    shift = np.concatenate([np.zeros(dim), field_shift])
    tensors = {"input_scale": scale, "input_shift": shift} | router
    template = spec["template"]
    if template == "embed_head":
        weights, bias, ridge_fit, loo = kb.ridge_readout(x_text, labels, len(classes))
        w0, b0 = with_abstain(np.concatenate([weights, np.zeros((field_width, len(classes)))]), bias)
        loo_outputs = np.concatenate([np.clip(loo, 0, 1), np.zeros((len(loo), 1))], axis=1)
        return tensors | {"w0": w0, "b0": b0}, fit | ridge_fit, loo_outputs
    if template == "exact_wsp":
        wsp_in = x_fields * field_scale + field_shift
        layers = wsp_layers(spec["wsp_script"], features, classes, wsp_in, labels)
        layers[0] = (np.concatenate([np.zeros((dim, layers[0][0].shape[1])), layers[0][0]]), layers[0][1])
    else:  # hybrid: layer 0 = [ridge text scores | fields passed through], then the script's layers
        weights, bias, ridge_fit, _ = kb.ridge_readout(x_text, labels, len(classes))
        fit |= ridge_fit
        perceive = np.zeros((dim + field_width, len(classes) + field_width))
        perceive[:dim, :len(classes)] = weights
        perceive[dim:, len(classes):] = np.eye(field_width)
        first = (perceive, np.append(bias, np.zeros(field_width)))
        text_scores = np.clip(x_text @ weights + bias, 0, 1)
        wsp_in = np.concatenate([text_scores, np.clip(x_fields * field_scale + field_shift, 0, 1)], axis=1)
        named = [{"name": f"text:{c}", "kind": "score"} for c in classes] + features
        layers = [first] + wsp_layers(spec["wsp_script"], named, classes, wsp_in, labels)
    layers[-1] = with_abstain(*layers[-1])
    for i, (w, b) in enumerate(layers):
        tensors[f"w{i}"], tensors[f"b{i}"] = w, b
    return tensors, fit, None


# --- Certification -----------------------------------------------------------------------------


def answer_scores(x, tensors, outputs=None):
    """What kascd thresholds (src/kasc.rs): per row, the best column's output where the gate is
    open and an answer column wins (answer columns win ties), else REFUSED; and that column.
    `outputs` replaces the served ones, e.g. with leave-one-out outputs on training rows."""
    outputs = kb.run_head(x, tensors) if outputs is None else outputs
    choice = outputs.argmax(axis=1)
    answerable = kb.gate_open(x, tensors) & (choice != outputs.shape[1] - 1)
    return np.where(answerable, outputs.max(axis=1), REFUSED), choice


def certify_samples(texts, replies, schema, embed, int8, columns):
    """Scores and losses of the served module on the certify samples, every one counted: a sample
    that does not fit the schema is one the module never answers. Also returns the inputs and
    replies of those that fit, for the rest of the Reality Gate."""
    x, rows = module_inputs(texts, schema, embed)
    scores, losses = np.full(len(texts), REFUSED), np.zeros(len(texts), dtype=bool)
    if rows:
        fitted, choice = answer_scores(x, int8)
        given = [columns[c] if c < len(columns) else None for c in choice]
        scores[rows] = fitted
        losses[rows] = [g is None or g.strip() != replies[i].strip() for g, i in zip(given, rows)]
    return scores, losses, x, [replies[i] for i in rows]


def certify(tune_scores, tune_losses, scores, losses, epsilon, delta):
    """Learn-then-Test along a grid fixed from the fit rows alone. The grid comes from the rows
    the module would answer: a threshold at REFUSED would count refused requests as answered."""
    answerable = tune_scores > REFUSED
    grid = kc.threshold_grid(tune_scores[answerable], tune_losses[answerable], len(scores), epsilon, delta)
    return kc.learn_then_test(scores, losses, grid, epsilon, delta)


def certificate_record(certificate, samples, grid):
    return {"epsilon": certificate.epsilon, "delta": certificate.delta, "threshold": certificate.threshold,
            "certify_samples": samples, "answered": certificate.answered, "errors": certificate.errors,
            "bound": round(certificate.bound, 6),
            "coverage": round(certificate.answered / samples, 6) if samples else 0.0, "grid": grid}


def check_certified(certificate, samples, payload):
    gate = kb.gate("certified_error_bound", certificate.bound, f"<= {certificate.epsilon} (delta {certificate.delta})",
                   certificate.threshold is not None)
    if certificate.threshold is None:
        raise Refused(f"no answer threshold certifies error <= {certificate.epsilon:.1%} (delta "
                      f"{certificate.delta:.0%}) on {samples} certify samples", [gate], payload)
    return gate


# --- Reality Gate ------------------------------------------------------------------------------


def reality_gates(certified, samples, x, truth, columns, x_others, x_ood, fp32, int8, decide_min, critical):
    """The checks beside the certificate, on the certify samples that fit the schema (`x`,
    `truth`); `samples` counts every certify sample. Agreement is with the upstream's own reply
    text, so a label_map merge must be right. `x_ood` is None for a module without a gate."""
    abstain = len(columns)
    decisions = kb.decide(x, int8, decide_min) if len(x) else np.zeros(0, dtype=int)
    given = [columns[d] if d != abstain else None for d in decisions]
    critical_errors = sum(g is not None and g.strip() != t.strip() and (g in critical or t in critical)
                          for g, t in zip(given, truth))
    critical_rate = critical_errors / samples
    coverage = sum(g is not None for g in given) / samples
    every = np.concatenate([part for part in (x_others, x, x_ood) if part is not None and len(part)])
    parity = float(np.mean(kb.decide(every, fp32, decide_min) == kb.decide(every, int8, decide_min)))
    labels = np.array([columns.index(t) if t in columns else -1 for t in truth], dtype=int)
    known = labels >= 0
    delta = (kb.mean_nll(x[known], int8, labels[known]) - kb.mean_nll(x[known], fp32, labels[known])
             if known.any() else 0.0)
    gate = kb.gate
    gates = [
        certified,
        gate("heldout_coverage", coverage, f">= {MIN_HELDOUT_COVERAGE}", coverage >= MIN_HELDOUT_COVERAGE),
        gate("int8_parity", parity, f">= {MIN_INT8_PARITY}", parity >= MIN_INT8_PARITY),
        gate("delta_nll", abs(delta), f"|x| <= {MAX_DELTA_NLL}", abs(delta) <= MAX_DELTA_NLL),
        gate("critical_error_rate", critical_rate, f"< {MAX_CRITICAL_ERROR}", critical_rate < MAX_CRITICAL_ERROR),
    ]
    if x_ood is not None:
        ood_abstain = float(np.mean(kb.decide(x_ood, int8, decide_min) == abstain))
        gates.append(gate("ood_abstain_recall", ood_abstain, f">= {MIN_OOD_ABSTAIN}", ood_abstain >= MIN_OOD_ABSTAIN))
    return gates


# --- Archive: hypotheses that already failed ---------------------------------------------------


def failed_payloads(archive_dir):
    """Payload hashes of archived modules and of earlier refusals, by file."""
    from safetensors import safe_open

    known = {}
    for path in sorted(archive_dir.glob("*.kasc")):
        try:
            with safe_open(str(path), "numpy") as artifact:
                receipt = json.loads(artifact.metadata().get("kasc.receipt", "{}"))
        except Exception:  # an unreadable archive entry cannot vouch for anything
            continue
        if receipt.get("payload_sha256"):
            known[receipt["payload_sha256"]] = path.name
    for path in sorted(archive_dir.glob("*.refused.*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8")).get("payload_sha256")
        except (OSError, ValueError):
            continue
        if payload:
            known[payload] = path.name
    return known


def check_not_archived(payload, archive_dir, gates):
    earlier = failed_payloads(archive_dir).get(payload)
    if earlier:
        raise Refused(f"identical to a hypothesis that already failed ({earlier})", gates, payload)


# --- Writing the module ------------------------------------------------------------------------


def now_utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def install(modules_dir, name, tensors, abi, router, receipt, reason):
    """Sidecar first, then the module, each renamed into place, both in `abi['mode']`; kascd only
    mounts `*.kasc`, so no reload ever sees the module without its sidecar's mode."""
    partial = modules_dir / f"{name}.kasc.partial"
    payload = kb.write_kasc(partial, tensors, abi, router, receipt)
    artifact = hashlib.sha256(partial.read_bytes()).hexdigest()
    sidecar = {"mode": abi["mode"], "since": time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime()),
               "reason": reason, "artifact_sha256": artifact}
    state_partial = modules_dir / f"{name}.state.json.partial"
    state_partial.write_text(json.dumps(sidecar), encoding="utf-8")
    state_partial.replace(modules_dir / f"{name}.state.json")
    partial.replace(modules_dir / f"{name}.kasc")
    return payload, artifact


def served(scratch_dir, name, tensors):
    """The candidate's tensors as kascd will load them (INT8), and their payload hash."""
    scratch = scratch_dir / f".{name}.candidate"
    payload = kb.write_kasc(scratch, tensors, {"format": "kasc/0"}, {}, {})
    try:
        return payload, kb.read_kasc(scratch)
    finally:
        scratch.unlink()


def read_abi(path):
    from safetensors import safe_open

    with safe_open(str(path), "numpy") as artifact:
        return json.loads(artifact.metadata()["kasc.abi"])


def abi_for(route_key, template, num_layers, width, schema, classes, decide_min, critical, mode):
    return {
        "format": "kasc/0", "template": template, "runner": "clipped_relu_mlp", "num_layers": num_layers,
        "compute_dtype": "float32", "input_shape": [None, width], "input_schema": schema,
        "route_key": route_key, "embedder": kb.EMBEDDER, "scope": "route", "mode": mode,
        "critical_outputs": critical, "output_columns": [*classes, kb.ABSTAIN],
        "decision_columns": len(classes) + 1, "abstain_index": len(classes), "decide_min": decide_min,
        "storage": "int8",
    }


STAGE1_META = {"centroid": "router_centroid", "similarity": "dot"}
ROUTER_META = {"stage1": STAGE1_META,
               "stage2": {"u": "router_u", "tau": "router_tau", "gate": "abstain unless u.x - tau > 0"}}
# A recompiled module has no Stage 2 gate: its ABSTAIN column turns prose away (G2b).
GATELESS_ROUTER_META = {"stage1": STAGE1_META}


# --- The three paths ---------------------------------------------------------------------------


def compile_cold(job, embed, ood_texts, base_receipt):
    texts, replies = cold_examples(job["examples"] + job["samples"])
    if not texts:
        raise Refused(f"no request was asked {COLD_REPEATS} times with one consistent reply")
    x, x_ood = embed(texts), embed(ood_texts)
    tensors, decide_min = kb.build_cold(x, COLD_MIN_COSINE)
    abi = abi_for(job["route_key"], "embed_head", 1, x.shape[1], {"text_field": None, "fields": []}, replies,
                  decide_min, [], "shadow")
    receipt = base_receipt | {"regime": "cold_prototype", "template": "embed_head", "prototypes": len(texts),
                              "min_cosine": COLD_MIN_COSINE}
    payload, int8 = served(job_dir(job), job["name"], tensors)
    fp32 = {k: v.astype(np.float32) for k, v in tensors.items()}
    gates = kb.cold_gates(x, np.arange(len(texts)), x_ood, fp32, int8, decide_min)
    return tensors, abi, ROUTER_META, receipt, gates, payload


def ask_for_spec(job, texts, replies, classes):
    config = job["compiler"]
    backend = config.get("backend", "analytic")
    analytic = {"template": "embed_head", "label_map": {}, "output_columns": None, "critical_outputs": [],
                "input_schema": {"text_field": None, "fields": []}, "wsp_script": None}
    if backend == "analytic":
        return analytic, "analytic"
    rng = np.random.default_rng(kb.SPLIT_SEED)
    shown = rng.permutation(len(texts))[:PROMPT_EXAMPLES]
    prompt = "\n".join([
        "You are kascd's compiler. Traced requests to one LLM route are listed below with the upstream",
        "model's replies. Choose how to compile a small exact module that reproduces those replies.",
        "Reply with ONE JSON object matching this schema and nothing else:",
        json.dumps(kasc_synth.SPEC_SCHEMA, indent=1),
        "", "Templates:", TEMPLATE_CONTRACTS,
        "", f"System prompt of the route:\n{job.get('system') or '(none)'}",
        "", f"Classes (reply texts that recur): {json.dumps(sorted(classes))}",
        f"Reply histogram: {json.dumps(Counter(replies).most_common())}",
        "", "Examples (user message -> reply):",
        *[f"{json.dumps(texts[i])} -> {json.dumps(replies[i])}" for i in shown],
        "", "Earlier attempts on this route that the Reality Gate refused:",
        json.dumps(job.get("prior_failures") or []),
    ])
    try:
        return kasc_synth.synthesize(prompt, sorted(classes), config, job.get("listen", "")), backend
    except kasc_synth.Unavailable as reason:
        log(f"degraded: {backend}: {reason}; analytic synthesis only")
        return analytic, f"analytic (degraded from {backend})"


def compile_full(job, embed, ood_texts, base_receipt):
    """The route's first module, from the fit traces; certified on the certify samples."""
    fit, certify_set = split_roles(job)
    texts, replies, conflicting = consistent(fit)
    classes = recurring_classes(replies)
    if classes is None:
        raise Refused(f"{len(texts)} distinct requests but no 2 replies recur >= {MIN_PER_REPLY} times "
                      f"over >= {FULL_MIN_TRACES} requests")
    keep = [i for i, r in enumerate(replies) if r in classes]
    texts, replies = [texts[i] for i in keep], [replies[i] for i in keep]
    spec, synthesis = ask_for_spec(job, texts, replies, classes)

    schema = spec["input_schema"] if spec["template"] != "embed_head" else \
        {"text_field": spec["input_schema"]["text_field"], "fields": []}
    parsed = parse_inputs(texts, schema)
    fits = sum(p is not None for p in parsed)
    if fits < SCHEMA_MIN_FIT * len(parsed):
        log(f"degraded: spec input_schema fits {fits}/{len(parsed)} traces; analytic synthesis only")
        spec, synthesis = ask_for_spec({**job, "compiler": {"backend": "analytic"}}, texts, replies, classes)
        schema, parsed = spec["input_schema"], parse_inputs(texts, spec["input_schema"])
    rows = [i for i, p in enumerate(parsed) if p is not None]
    texts, replies = [texts[i] for i in rows], [replies[i] for i in rows]
    label_map = spec["label_map"]
    canonical = [label_map.get(r, r) for r in replies]
    counts = Counter(canonical)
    columns = spec["output_columns"] or sorted(counts, key=lambda c: (-counts[c], c))
    labels = np.array([columns.index(c) for c in canonical])

    x_text = embed([parsed[i][0] for i in rows])
    x_fields, field_scale, field_shift, features = encode_fields([parsed[i][1] for i in rows], schema["fields"])
    background_mean = embed(list(kb.BACKGROUND_TEXTS)).mean(axis=0)
    wsp_refused = None
    attempts = [spec] if spec["template"] == "embed_head" else [spec, {**spec, "template": "embed_head"}]
    for attempt in attempts:
        if attempt["template"] == "embed_head":
            # embed_head reads no fields, so it must not require them at request time either.
            schema = {"text_field": schema["text_field"], "fields": []}
            x_fields, field_scale, field_shift, features = x_fields[:, :0], field_scale[:0], field_shift[:0], []
        try:
            tensors, fit_facts, loo_outputs = build_full(attempt, x_text, x_fields, field_scale, field_shift,
                                                         features, labels, columns, background_mean)
            spec = attempt
            break
        except kasc_sandbox.SandboxRefused as error:
            log(f"WSP refused ({error}); trying embed_head")
            wsp_refused = str(error)
    x = np.concatenate([x_text, x_fields], axis=1)
    rng = np.random.default_rng(OOD_FIELD_SEED)
    x_ood = np.concatenate([embed(ood_texts), x_fields[rng.integers(0, len(x_fields), len(ood_texts))]], axis=1)

    payload, int8 = served(job_dir(job), job["name"], tensors)
    fp32 = {k: v.astype(np.float32) for k, v in tensors.items()}
    tune_scores, tune_choice = answer_scores(x, int8, loo_outputs)
    scores, losses, x_certify, truth = certify_samples([s["text"] for s in certify_set],
                                                       [s["reply"] for s in certify_set], schema, embed, int8, columns)
    epsilon, delta = job["compiler"]["epsilon"], job["compiler"]["delta"]
    certificate = certify(tune_scores, tune_choice != labels, scores, losses, epsilon, delta)
    certified = check_certified(certificate, len(certify_set), payload)
    critical = set(spec["critical_outputs"])
    gates = reality_gates(certified, len(certify_set), x_certify, truth, columns, x, x_ood, fp32, int8,
                          certificate.threshold, critical)

    num_layers = sum(1 for k in tensors if kb.LAYER_WEIGHT.fullmatch(k))
    abi = abi_for(job["route_key"], spec["template"], num_layers, x.shape[1], schema, columns,
                  certificate.threshold, spec["critical_outputs"], "shadow")
    receipt = base_receipt | fit_facts | {
        "regime": "full", "template": spec["template"], "synthesis": synthesis, "label_map": label_map,
        "train_count": len(texts), "dropped_inconsistent": conflicting, "reply_counts": dict(Counter(replies)),
        "certificate": certificate_record(certificate, len(certify_set),
                                          "leave_one_out" if loo_outputs is not None else "in_sample"),
    }
    if wsp_refused:
        receipt["wsp_refused"] = wsp_refused
    if spec.get("wsp_script"):
        receipt["wsp_script_sha256"] = hashlib.sha256(spec["wsp_script"].encode()).hexdigest()
    return tensors, abi, ROUTER_META, receipt, gates, payload


def replaced_module(job, x, truth, samples, delta):
    """How the active module does on the same certify samples: (coverage, bound, record)."""
    path = Path(job["replaces"]["path"])
    abi, tensors = read_abi(path), kb.read_kasc(path)
    decisions = kb.decide(x, tensors, abi["decide_min"]) if len(x) else np.zeros(0, dtype=int)
    given = [(abi["output_columns"][d], t) for d, t in zip(decisions, truth) if d != abi["abstain_index"]]
    answered, errors = len(given), sum(g.strip() != t.strip() for g, t in given)
    bound = kc.upper_bound(errors, answered, delta)
    record = {"name": job["replaces"]["name"], "answered": answered, "errors": errors, "bound": round(bound, 6),
              "coverage": round(answered / samples, 6) if samples else 0.0}
    return record["coverage"], bound, record


def compile_recompile(job, embed, ood_texts, base_receipt):
    """A new module for a route that has an active one: analytic `embed_head` on the fit samples
    plus the active module's declined requests, ABSTAIN learned from replies outside its classes,
    no Stage 2 gate. Mounted only if it beats the active module on the same certify samples."""
    fit, certify_set = split_roles(job)
    active = read_abi(Path(job["replaces"]["path"]))
    schema = {"text_field": (active.get("input_schema") or {}).get("text_field"), "fields": []}
    texts, replies, conflicting = consistent(fit)
    parsed = parse_inputs(texts, schema)
    rows = [i for i, p in enumerate(parsed) if p is not None]
    texts, replies = [parsed[i][0] for i in rows], [replies[i] for i in rows]
    classes = recurring_classes(replies)
    if classes is None:
        raise Refused(f"{len(texts)} distinct requests but no 2 replies recur >= {MIN_PER_REPLY} times "
                      f"over >= {FULL_MIN_TRACES} requests")
    counts = Counter(r for r in replies if r in classes)
    columns = sorted(counts, key=lambda c: (-counts[c], c))
    abstain = len(columns)
    labels = np.array([columns.index(r) if r in classes else abstain for r in replies])

    x = embed(texts)
    weights, bias, fit_facts, loo = kb.ridge_readout(x, labels, abstain + 1)
    answering = labels != abstain
    tensors = {"input_scale": np.ones(x.shape[1]), "input_shift": np.zeros(x.shape[1]), "w0": weights, "b0": bias,
               "router_centroid": kb.unit(x[answering].mean(axis=0))[None, :]}
    payload, int8 = served(job_dir(job), job["name"], tensors)
    fp32 = {k: v.astype(np.float32) for k, v in tensors.items()}
    tune_scores, tune_choice = answer_scores(x, int8, np.clip(loo, 0, 1))
    scores, losses, x_certify, truth = certify_samples([s["text"] for s in certify_set],
                                                       [s["reply"] for s in certify_set], schema, embed, int8, columns)
    epsilon, delta = job["compiler"]["epsilon"], job["compiler"]["delta"]
    certificate = certify(tune_scores, tune_choice != labels, scores, losses, epsilon, delta)
    certified = check_certified(certificate, len(certify_set), payload)
    # Other routes' texts never reach a route-scoped module, and its own route's prose is in the
    # certify samples, so a gateless module skips the OOD probe check.
    gates = reality_gates(certified, len(certify_set), x_certify, truth, columns, x, None, fp32, int8,
                          certificate.threshold, set(active.get("critical_outputs") or []))
    old_coverage, old_bound, old_record = replaced_module(job, x_certify, truth, len(certify_set), delta)
    coverage = certificate.answered / len(certify_set)
    beats = coverage > old_coverage or old_bound > epsilon
    gates.append(kb.gate("beats_active_module", coverage, f"> {old_coverage:.4f} unless its bound "
                         f"{old_bound:.4f} > {epsilon}", beats))

    abi = abi_for(job["route_key"], "embed_head", 1, x.shape[1], schema, columns, certificate.threshold,
                  active.get("critical_outputs") or [], "active")
    receipt = base_receipt | fit_facts | {
        "regime": "recompile", "template": "embed_head", "synthesis": "analytic", "train_count": len(texts),
        "declined_count": len(job["examples"]), "abstain_examples": int((~answering).sum()),
        "dropped_inconsistent": conflicting, "reply_counts": dict(counts), "replaces": old_record,
        "certificate": certificate_record(certificate, len(certify_set), "leave_one_out"),
    }
    if coverage > old_coverage:
        receipt["replaced_because"] = (f"replaced by {job['name']}: it certifies {coverage:.1%} of the certify samples "
                                       f"against {old_coverage:.1%}")
    else:
        receipt["replaced_because"] = (f"replaced by {job['name']}: its error bound on the certify samples is "
                                       f"{old_bound:.1%}, above {epsilon:.1%}")
    return tensors, abi, GATELESS_ROUTER_META, receipt, gates, payload


def job_dir(job):
    return Path(job["job_path"]).parent


COMPILE_PATHS = {"cold": compile_cold, "full": compile_full, "recompile": compile_recompile}


def run(job, embed):
    route_key = job["route_key"]
    own = {e["text"] for e in job["examples"] + job["samples"]}
    ood_texts = list(kb.GENERIC_OOD_PROBES) + sorted(set(job.get("ood_texts") or []) - own)
    base = {"builder": "scripts/kasc_compile_worker.py", "built_utc": now_utc(), "trigger": job["trigger"],
            "trace_count": len(job["examples"]) + len(job["samples"]), "sample_count": len(job["samples"]),
            "route_traces_seen": job["seen"], "round": job["round"], "ood_probe_count": len(ood_texts)}
    log(f"route {route_key}: {len(job['samples'])} sample(s), {len(job['examples'])} other trace(s), "
        f"trigger {job['trigger']}")
    tensors, abi, router, receipt, gates, payload = COMPILE_PATHS[job["trigger"]](job, embed, ood_texts, base)
    non_finite = sorted(name for name, tensor in tensors.items() if not np.isfinite(tensor).all())
    if non_finite:
        raise Refused(f"non-finite tensors {', '.join(non_finite)}; nothing written", gates, payload)
    for g in gates:
        log(f"  {'PASS' if g['passed'] else 'FAIL'}  {g['name']:<21} {g['value']}  (needs {g['threshold']})")
    failed = [g for g in gates if not g["passed"]]
    if failed:
        raise Refused(f"Reality Gate failed: {', '.join(g['name'] for g in failed)}", gates, payload)
    check_not_archived(payload, Path(job["archive_dir"]), gates)
    receipt["reality_gate"] = gates
    reason = receipt.pop("replaced_because", None)
    born = f"recompiled (round {job['round']}), certified" if abi["mode"] == "active" else \
        f"compiled ({receipt['template']}); waiting for shadow evidence"
    payload, artifact = install(Path(job["modules_dir"]), job["name"], tensors, abi, router, receipt, born)
    result = {"module": job["name"], "template": receipt["template"], "regime": receipt["regime"],
              "mode": abi["mode"], "payload_sha256": payload, "artifact_sha256": artifact, "gates": gates}
    if reason:
        result |= {"replaces": job["replaces"]["name"], "replaced_because": reason}
    return result


REQUIRED_JOB_KEYS = ("route_key", "name", "trigger", "examples", "samples", "certify_share", "seen", "round",
                     "compiler", "modules_dir", "archive_dir", "embedder_dir")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args()
    if sys.platform == "darwin":
        # numpy's BLAS on macOS (Accelerate) raises divide/overflow flags inside matrix products of
        # finite data, which would fill kascd.log; run() refuses any non-finite tensor instead.
        np.seterr(divide="ignore", over="ignore", invalid="ignore")
    try:
        job = json.loads(args.job.read_text(encoding="utf-8"))
        job["job_path"] = str(args.job)
        for key in REQUIRED_JOB_KEYS:
            if key not in job:
                raise KeyError(key)
        if job["trigger"] not in COMPILE_PATHS:
            raise ValueError(f"trigger {job['trigger']!r}; expected one of {sorted(COMPILE_PATHS)}")
        embed = kb.load_embedder(Path(job["embedder_dir"]))
    except (OSError, ValueError, KeyError, kb.BadInput) as error:
        print(json.dumps({"error": f"bad job {args.job}: {error!r}"}))
        return 2
    try:
        result = run(job, embed)
    except Refused as refusal:
        log(f"refused: {refusal}")
        print(json.dumps({"refused": str(refusal), "gates": refusal.gates, "payload_sha256": refusal.payload}))
        return 1
    log(f"compiled {result['module']} ({result['template']}, {result['regime']}); mounting {result['mode']}")
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
