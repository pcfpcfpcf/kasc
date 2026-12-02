"""kasc-compile-worker: kascd's background compiler for one route. kascd runs it, one at a time:

    python3 -E scripts/kasc_compile_worker.py --job $KASC_HOME/compile/<name>.job.json

The job (written by src/compiler.rs) holds the route's compilable traces, user texts of other
routes (OOD probes), earlier failures, the `[compiler]` table, kascd's listen address and the
embedder snapshot. The worker:

1. picks `cold` (the same request answered the same way >= 3 times) or `full` (>= 2 replies that
   each recur >= 4 times over >= 16 requests);
2. `full` only: requests answered in prose (a reply seen once) are kept as examples of what the
   module must leave upstream: `embed_head` learns its ABSTAIN column from them, and the Reality
   Gate's OOD probes include the held-out part. Then asks the compiler LLM for a synthesis spec (scripts/kasc_synth.py); a backend
   that cannot answer degrades to analytic synthesis (template `embed_head`);
3. builds the template: `embed_head` (ridge, lambda by leave-one-cluster-out), `exact_wsp` (layers
   from the spec's WSP script, run in scripts/kasc_sandbox.py, over the schema fields) or `hybrid`
   (ridge text scores plus the fields, then WSP layers); a refused sandbox falls back to
   `embed_head`;
4. writes an INT8 candidate, reads it back and runs the Reality Gate on it;
5. refuses a candidate whose tensor payload matches an archived module or an earlier refusal;
6. on a pass writes `modules/<name>.state.json` (mode shadow) and then `modules/<name>.kasc`
   (also `abi.mode = "shadow"`), each atomically. kascd reloads when the worker exits 0.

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
import kasc_sandbox
import kasc_synth

COLD_REPEATS = 3
COLD_MIN_COSINE = 0.96
COLD_MAX_PROTOTYPES = 15
FULL_MIN_TRACES = kb.RIDGE_MIN_TRACES
MIN_PER_REPLY = kb.MIN_TRACES_PER_REPLY
PROMPT_EXAMPLES = 64
SCHEMA_MIN_FIT = 0.8  # share of traces a spec's input_schema must parse
LOCO_MAX_CLUSTERS = 10
LOCO_TRACES_PER_CLUSTER = 4
KMEANS_ITERATIONS = 50
WSP_MAX_LAYERS = 8
WSP_MAX_WIDTH = 256
WSP_DECIDE_MIN = 0.5
OOD_FIELD_SEED = 1

# The Reality Gate (docs/V1_DESIGN.md section 6).
MIN_HELDOUT_AGREEMENT = 0.93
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
  come first, then the schema fields; the wsp_script combines them. If the text decides a latent
  class rather than the reply itself (a severity that a policy over the fields escalates), name the
  latent classes in text_classes: the script then reads text:<latent class>, its examples are empty,
  and the worker learns the text scores from the traces the script's policy explains.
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


def cold_examples(examples):
    """Texts asked >= COLD_REPEATS times (case and whitespace folded), always answered alike."""
    replies, counts, raw = {}, Counter(), {}
    for example in examples:
        key = fold(example["text"])
        replies.setdefault(key, set()).add(example["reply"])
        counts[key] += 1
        raw.setdefault(key, example["text"])
    chosen = [k for k, n in counts.most_common() if n >= COLD_REPEATS and len(replies[k]) == 1]
    chosen = chosen[:COLD_MAX_PROTOTYPES]
    return [raw[k] for k in chosen], [next(iter(replies[k])) for k in chosen]


def recurring_classes(replies):
    counts = Counter(replies)
    recurring = {r for r, n in counts.items() if n >= MIN_PER_REPLY}
    if len(recurring) < 2 or sum(counts[r] for r in recurring) < FULL_MIN_TRACES:
        return None
    return recurring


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


# --- Perception: ridge with lambda by leave-one-cluster-out -----------------------------------


def spherical_kmeans(embeddings, count, seed=0):
    rng = np.random.default_rng(seed)
    centroids = embeddings[rng.choice(len(embeddings), count, replace=False)].copy()
    for _ in range(KMEANS_ITERATIONS):
        groups = np.argmax(embeddings @ centroids.T, axis=1)
        for g in range(count):
            if np.any(groups == g):
                centroids[g] = kb.unit(embeddings[groups == g].mean(axis=0))
    return np.argmax(embeddings @ centroids.T, axis=1)


def loco_penalty(embeddings, targets, labels):
    """Plain LOO is optimistic when traces repeat one request in many wordings: the left-out
    trace's siblings stay in the fit. Whole spherical k-means clusters are left out instead."""
    count = int(np.clip(len(embeddings) // LOCO_TRACES_PER_CLUSTER, 2, LOCO_MAX_CLUSTERS))
    groups = spherical_kmeans(embeddings, count)
    best = None
    for penalty in kb.RIDGE_LAMBDAS:
        scores = np.zeros_like(targets)
        for g in np.unique(groups):
            fold_ = groups == g
            if fold_.all():
                continue
            weights, bias, _ = kb.solve_ridge(embeddings[~fold_], targets[~fold_], penalty)
            scores[fold_] = embeddings[fold_] @ weights + bias
        error = float(np.mean((scores - targets) ** 2))
        if best is None or error < best[1]:
            best = (penalty, error, float(np.mean(scores.argmax(axis=1) == labels)))
    penalty, mse, accuracy = best
    return penalty, {"ridge_lambda": float(penalty), "loco_clusters": count, "loco_mse": mse,
                     "loco_accuracy": accuracy}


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


def build_full(spec, x_text, x_fields, field_scale, field_shift, features, labels, train, classes, background_mean,
               x_open):
    """Tensors and fit facts for `spec['template']`, trained on the `train` rows only. `x_open` holds
    the training part of the route's open-ended requests: `embed_head` fits its ABSTAIN column to them."""
    dim, field_width = x_text.shape[1], x_fields.shape[1]
    router, fit = router_tensors(x_text[train], background_mean, field_width)
    scale = np.concatenate([np.ones(dim), field_scale])
    shift = np.concatenate([np.zeros(dim), field_shift])
    tensors = {"input_scale": scale, "input_shift": shift} | router
    template = spec["template"]
    if template == "embed_head":
        if len(x_open):
            columns = len(classes) + 1  # the last is ABSTAIN, fitted like any other class
            weights, bias, ridge_fit = kb.ridge_readout(
                np.concatenate([x_text[train], x_open]),
                np.concatenate([labels[train], np.full(len(x_open), len(classes))]), columns, loco_penalty)
            w0, b0 = np.concatenate([weights, np.zeros((field_width, columns))]), bias
        else:
            weights, bias, ridge_fit = kb.ridge_readout(x_text[train], labels[train], len(classes), loco_penalty)
            w0, b0 = with_abstain(np.concatenate([weights, np.zeros((field_width, len(classes)))]), bias)
        return tensors | {"w0": w0, "b0": b0}, fit | ridge_fit, kb.RIDGE_DECIDE_MIN
    if template == "exact_wsp":
        wsp_in = x_fields * field_scale + field_shift
        layers = wsp_layers(spec["wsp_script"], features, classes, wsp_in[train], labels[train])
        layers[0] = (np.concatenate([np.zeros((dim, layers[0][0].shape[1])), layers[0][0]]), layers[0][1])
    else:  # hybrid: layer 0 = [ridge text scores | fields passed through], then the script's layers
        fields01 = np.clip(x_fields * field_scale + field_shift, 0, 1)
        latent = spec.get("text_classes")
        if latent:
            named = [{"name": f"text:{c}", "kind": "score"} for c in latent] + features
            policy = wsp_layers(spec["wsp_script"], named, classes, np.zeros((0, len(named))), [])
            targets, latent_fit = latent_targets(policy, fields01[train], labels[train], len(latent))
            explained = targets.sum(axis=1) > 0
            weights, bias, ridge_fit = soft_ridge(x_text[train][explained], targets[explained])
            fit |= ridge_fit | latent_fit
            after = policy
        else:
            latent = classes
            weights, bias, ridge_fit = kb.ridge_readout(x_text[train], labels[train], len(classes), loco_penalty)
            fit |= ridge_fit
            wsp_in = np.concatenate([np.clip(x_text @ weights + bias, 0, 1), fields01], axis=1)
            named = [{"name": f"text:{c}", "kind": "score"} for c in classes] + features
            after = wsp_layers(spec["wsp_script"], named, classes, wsp_in[train], labels[train])
        perceive = np.zeros((dim + field_width, len(latent) + field_width))
        perceive[:dim, :len(latent)] = weights
        perceive[dim:, len(latent):] = np.eye(field_width)
        layers = [(perceive, np.append(bias, np.zeros(field_width)))] + after
    layers[-1] = with_abstain(*layers[-1])
    for i, (w, b) in enumerate(layers):
        tensors[f"w{i}"], tensors[f"b{i}"] = w, b
    return tensors, fit, WSP_DECIDE_MIN


def run_layers(layers, x):
    for w, b in layers:
        x = np.clip(x @ w + b, 0, 1)
    return x


def latent_targets(policy, fields01, labels, latent_count):
    """Each trace's latent text class, recovered by running the policy backwards: latent class z
    explains a trace if the policy, given a certain z and the trace's fields, answers its reply.
    Targets spread evenly over every class that explains the trace; a trace none explains is left out."""
    n = len(labels)
    explains = np.zeros((n, latent_count), dtype=bool)
    for z in range(latent_count):
        onehot = np.zeros((n, latent_count))
        onehot[:, z] = 1.0
        out = run_layers(policy, np.concatenate([onehot, fields01], axis=1))
        decided = np.where(out.max(axis=1) >= WSP_DECIDE_MIN, out.argmax(axis=1), -1)
        explains[:, z] = decided == labels
    counts = explains.sum(axis=1, keepdims=True)
    targets = np.divide(explains, counts, out=np.zeros(explains.shape), where=counts > 0)
    return targets, {"latent_explained": int((counts > 0).sum()), "latent_unique": int((counts == 1).sum()),
                     "latent_unexplained": int((counts == 0).sum())}


def soft_ridge(x, targets):
    """Ridge to (possibly soft) targets, lambda by leave-one-cluster-out."""
    penalty, fit = loco_penalty(x, targets, targets.argmax(axis=1))
    weights, bias, _ = kb.solve_ridge(x, targets, penalty)
    return weights, bias, fit


# --- Reality Gate ------------------------------------------------------------------------------


def full_gates(x, replies, answer_of, heldout, x_ood, fp32, int8, decide_min, critical, train):
    """Agreement is with the upstream's own reply text, so a label_map merge must be right."""
    abstain = len(answer_of)
    decisions = kb.decide(x[heldout], int8, decide_min)
    answered = decisions != abstain
    truth = [r for r, h in zip(replies, heldout) if h]
    given = [answer_of[d] if d != abstain else None for d in decisions]
    agree = [g == t for g, t in zip(given, truth)]
    coverage = float(np.mean(answered))
    agreement = float(np.mean([a for a, ans in zip(agree, answered) if ans])) if answered.any() else 0.0
    # A critical error is a false negative: the upstream replied a critical answer and the module
    # answered something else (the lifecycle's definition). Abstaining is never one.
    critical_errors = [ans and not a and t in critical for t, a, ans in zip(truth, agree, answered)]
    critical_rate = float(np.mean(critical_errors))
    ood_abstain = float(np.mean(kb.decide(x_ood, int8, decide_min) == abstain))
    every = np.concatenate([x[train], x[heldout], x_ood])
    parity = float(np.mean(kb.decide(every, fp32, decide_min) == kb.decide(every, int8, decide_min)))
    labels = np.array([answer_of.index(t) if t in answer_of else -1 for t in truth])
    known = labels >= 0
    delta = (kb.mean_nll(x[heldout][known], int8, labels[known]) - kb.mean_nll(x[heldout][known], fp32, labels[known])
             if known.any() else 0.0)
    gate = kb.gate
    return [
        gate("heldout_agreement", agreement, f">= {MIN_HELDOUT_AGREEMENT}", agreement >= MIN_HELDOUT_AGREEMENT),
        gate("heldout_coverage", coverage, f">= {MIN_HELDOUT_COVERAGE}", coverage >= MIN_HELDOUT_COVERAGE),
        gate("ood_abstain_recall", ood_abstain, f">= {MIN_OOD_ABSTAIN}", ood_abstain >= MIN_OOD_ABSTAIN),
        gate("int8_parity", parity, f">= {MIN_INT8_PARITY}", parity >= MIN_INT8_PARITY),
        gate("delta_nll", abs(delta), f"|x| <= {MAX_DELTA_NLL}", abs(delta) <= MAX_DELTA_NLL),
        gate("critical_error_rate", critical_rate, f"< {MAX_CRITICAL_ERROR}", critical_rate < MAX_CRITICAL_ERROR),
    ]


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


def install(modules_dir, name, tensors, abi, router, receipt):
    """Sidecar first (mode shadow), then the module, each renamed into place; kascd only mounts
    `*.kasc`, and `abi.mode` is shadow too, so no reload can ever see it active."""
    partial = modules_dir / f"{name}.kasc.partial"
    payload = kb.write_kasc(partial, tensors, abi, router, receipt)
    artifact = hashlib.sha256(partial.read_bytes()).hexdigest()
    sidecar = {"mode": "shadow", "since": time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime()),
               "reason": f"compiled ({receipt['template']}); waiting for shadow evidence",
               "artifact_sha256": artifact}
    state_partial = modules_dir / f"{name}.state.json.partial"
    state_partial.write_text(json.dumps(sidecar), encoding="utf-8")
    state_partial.replace(modules_dir / f"{name}.state.json")
    partial.replace(modules_dir / f"{name}.kasc")
    return payload, artifact


def gated_candidate(scratch_dir, name, tensors, abi, router, receipt):
    scratch = scratch_dir / f".{name}.candidate"
    payload = kb.write_kasc(scratch, tensors, abi, router, receipt)
    try:
        return payload, kb.read_kasc(scratch)
    finally:
        scratch.unlink()


def abi_for(route_key, template, num_layers, width, schema, classes, decide_min, critical):
    return {
        "format": "kasc/0", "template": template, "runner": "clipped_relu_mlp", "num_layers": num_layers,
        "compute_dtype": "float32", "input_shape": [None, width], "input_schema": schema,
        "route_key": route_key, "embedder": kb.EMBEDDER, "scope": "route", "mode": "shadow",
        "critical_outputs": critical, "output_columns": [*classes, kb.ABSTAIN],
        "decision_columns": len(classes) + 1, "abstain_index": len(classes), "decide_min": decide_min,
        "storage": "int8",
    }


ROUTER_META = {"stage1": {"centroid": "router_centroid", "similarity": "dot"},
               "stage2": {"u": "router_u", "tau": "router_tau", "gate": "abstain unless u.x - tau > 0"}}


# --- The two paths -----------------------------------------------------------------------------


def compile_cold(job, embed, ood_texts, base_receipt):
    texts, replies = cold_examples(job["examples"])
    if not texts:
        raise Refused(f"no request was asked {COLD_REPEATS} times with one consistent reply")
    x, x_ood = embed(texts), embed(ood_texts)
    tensors, decide_min = kb.build_cold(x, COLD_MIN_COSINE)
    abi = abi_for(job["route_key"], "embed_head", 1, x.shape[1], {"text_field": None, "fields": []}, replies,
                  decide_min, [])
    receipt = base_receipt | {"regime": "cold_prototype", "template": "embed_head", "prototypes": len(texts),
                              "min_cosine": COLD_MIN_COSINE}
    payload, int8 = gated_candidate(job_dir(job), job["name"], tensors, abi, ROUTER_META, receipt)
    fp32 = {k: v.astype(np.float32) for k, v in tensors.items()}
    gates = kb.cold_gates(x, np.arange(len(texts)), x_ood, fp32, int8, decide_min)
    return tensors, abi, receipt, gates, payload


def ask_for_spec(job, texts, replies, classes, train):
    config = job["compiler"]
    backend = config.get("backend", "analytic")
    analytic = {"template": "embed_head", "label_map": {}, "output_columns": None, "critical_outputs": [],
                "input_schema": {"text_field": None, "fields": []}, "wsp_script": None, "text_classes": None}
    if backend == "analytic":
        return analytic, "analytic"
    rng = np.random.default_rng(kb.SPLIT_SEED)
    shown = rng.permutation(np.flatnonzero(train))[:PROMPT_EXAMPLES]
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
    texts, replies, conflicting = kb.consistent_examples(
        [{"user_text": e["text"], "upstream_response": e["reply"]} for e in job["examples"]])
    classes = recurring_classes(replies)
    if classes is None:
        raise Refused(f"{len(texts)} distinct requests but no 2 replies recur >= {MIN_PER_REPLY} times "
                      f"over >= {FULL_MIN_TRACES} requests")
    counts = Counter(replies)
    open_ended = [t for t, r in zip(texts, replies) if counts[r] == 1]
    open_ended = open_ended if len(open_ended) >= MIN_PER_REPLY else []
    open_train = np.random.default_rng(kb.SPLIT_SEED).random(len(open_ended)) >= kb.HELDOUT_FRACTION
    keep = [i for i, r in enumerate(replies) if r in classes]
    texts, replies = [texts[i] for i in keep], [replies[i] for i in keep]
    by_reply = sorted(classes)
    train, heldout = kb.stratified_split(np.array([by_reply.index(r) for r in replies]), len(by_reply))
    spec, synthesis = ask_for_spec(job, texts, replies, classes, train)

    schema = spec["input_schema"] if spec["template"] != "embed_head" else \
        {"text_field": spec["input_schema"]["text_field"], "fields": []}
    parsed = parse_inputs(texts, schema)
    fits = sum(p is not None for p in parsed)
    if fits < SCHEMA_MIN_FIT * len(parsed):
        log(f"degraded: spec input_schema fits {fits}/{len(parsed)} traces; analytic synthesis only")
        spec, synthesis = ask_for_spec({**job, "compiler": {"backend": "analytic"}}, texts, replies, classes, train)
        schema, parsed = spec["input_schema"], parse_inputs(texts, spec["input_schema"])
    rows = [i for i, p in enumerate(parsed) if p is not None]
    texts, replies, train, heldout = ([texts[i] for i in rows], [replies[i] for i in rows], train[rows], heldout[rows])
    label_map = spec["label_map"]
    canonical = [label_map.get(r, r) for r in replies]
    counts = Counter(canonical)
    columns = spec["output_columns"] or sorted(counts, key=lambda c: (-counts[c], c))
    labels = np.array([columns.index(c) for c in canonical])

    embed_texts = [parsed[i][0] for i in rows]
    x_text = embed(embed_texts)
    open_parsed = parse_inputs(open_ended, {"text_field": schema["text_field"], "fields": []})
    open_rows = [i for i, p in enumerate(open_parsed) if p is not None]
    x_open_all = embed([open_parsed[i][0] for i in open_rows]) if open_rows else np.zeros((0, x_text.shape[1]))
    open_train = open_train[open_rows]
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
            tensors, fit, decide_min = build_full(attempt, x_text, x_fields, field_scale, field_shift, features,
                                                  labels, train, columns, background_mean, x_open_all[open_train])
            spec = attempt
            break
        except kasc_sandbox.SandboxRefused as error:
            log(f"WSP refused ({error}); trying embed_head")
            wsp_refused = str(error)
    x = np.concatenate([x_text, x_fields], axis=1)
    rng = np.random.default_rng(OOD_FIELD_SEED)
    x_ood_text = np.concatenate([embed(ood_texts), x_open_all[~open_train]])
    x_ood = np.concatenate([x_ood_text, x_fields[rng.integers(0, len(x_fields), len(x_ood_text))]], axis=1)

    num_layers = sum(1 for k in tensors if kb.LAYER_WEIGHT.fullmatch(k))
    abi = abi_for(job["route_key"], spec["template"], num_layers, x.shape[1], schema, columns, decide_min,
                  spec["critical_outputs"])
    receipt = base_receipt | fit | {
        "regime": "full", "template": spec["template"], "synthesis": synthesis, "label_map": label_map,
        "train_count": int(train.sum()), "heldout_count": int(heldout.sum()),
        "dropped_inconsistent": conflicting, "reply_counts": dict(Counter(replies)),
        "open_ended": {"train": int(open_train.sum()), "heldout_as_ood": int((~open_train).sum())},
    }
    if wsp_refused:
        receipt["wsp_refused"] = wsp_refused
    if spec.get("wsp_script"):
        receipt["wsp_script_sha256"] = hashlib.sha256(spec["wsp_script"].encode()).hexdigest()
    payload, int8 = gated_candidate(job_dir(job), job["name"], tensors, abi, ROUTER_META, receipt)
    fp32 = {k: v.astype(np.float32) for k, v in tensors.items()}
    gates = full_gates(x, replies, columns, heldout, x_ood, fp32, int8, decide_min, set(spec["critical_outputs"]),
                       train)
    return tensors, abi, receipt, gates, payload


def job_dir(job):
    return Path(job["job_path"]).parent


def run(job, embed):
    route_key = job["route_key"]
    own = {e["text"] for e in job["examples"]}
    ood_texts = list(kb.GENERIC_OOD_PROBES) + sorted(set(job.get("ood_texts") or []) - own)
    base = {"builder": "scripts/kasc_compile_worker.py", "built_utc": now_utc(), "trigger": job["trigger"],
            "trace_count": len(job["examples"]), "ood_probe_count": len(ood_texts)}
    log(f"route {route_key}: {len(job['examples'])} trace(s), trigger {job['trigger']}")
    compile_path = compile_cold if job["trigger"] == "cold" else compile_full
    tensors, abi, receipt, gates, payload = compile_path(job, embed, ood_texts, base)
    for g in gates:
        log(f"  {'PASS' if g['passed'] else 'FAIL'}  {g['name']:<20} {g['value']}  (needs {g['threshold']})")
    failed = [g for g in gates if not g["passed"]]
    if failed:
        raise Refused(f"Reality Gate failed: {', '.join(g['name'] for g in failed)}", gates, payload)
    check_not_archived(payload, Path(job["archive_dir"]), gates)
    receipt["reality_gate"] = gates
    payload, artifact = install(Path(job["modules_dir"]), job["name"], tensors, abi, ROUTER_META, receipt)
    return {"module": job["name"], "template": receipt["template"], "regime": receipt["regime"],
            "payload_sha256": payload, "artifact_sha256": artifact, "gates": gates}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args()
    try:
        job = json.loads(args.job.read_text(encoding="utf-8"))
        job["job_path"] = str(args.job)
        for key in ("route_key", "name", "trigger", "examples", "modules_dir", "archive_dir", "embedder_dir"):
            if key not in job:
                raise KeyError(key)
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
    log(f"compiled {result['module']} ({result['template']}, {result['regime']}); mounting in shadow")
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
