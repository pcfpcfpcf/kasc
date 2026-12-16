#!/usr/bin/env python3
"""kasc-build: compile one .kasc reflex from kascd's trace log, without backprop.

Reads traces.jsonl (docs/KASC_FORMAT.md, "Trace log"), keeps the MISS/ABSTAIN rows of one
route_key that have plain user text and a 200 reply, and writes one INT8 .kasc for that key. The
module reads only the user text (pure-text input_schema), so plain /v1/messages and
/v1/chat/completions requests need no X-Kasc-Meta.

  ridge           >= RIDGE_MIN_TRACES traces over >= 2 replies that each recur >= MIN_TRACES_PER_REPLY
                  times: closed-form ridge readout on the embedding (lambda by leave-one-out on the
                  training split), Stage 2 gate along the training mean minus a fixed background
                  mean (BACKGROUND_TEXTS). Gated on a held-out split.
  cold_prototype  otherwise, up to COLD_MAX_PROTOTYPES distinct requests: one column per traced
                  request, answering that request's reply only when a new request's embedding is
                  within COLD_MIN_COSINE of it. Precise by construction, and labelled as such.

Nothing is written unless the artifact, read back from disk, passes its Reality Gate.

This file is also the shared library of scripts/kasc_compile_worker.py (kascd's background
compiler): embedding, the two embed_head builders, the INT8 writer and reader, and the reference
runner that mirrors src/kasc.rs. Its own command line keeps the V0 gates below.

Usage:
  python3 scripts/kasc_build.py --traces ./traces.jsonl --route-key auto --out-dir ./modules \\
      --embedder-dir <bge-base-en-v1.5 snapshot> [--reload-url http://127.0.0.1:8080/v1/reload]
Exit: 0 built (and mounted, with --reload-url); 1 refused by a gate or reload failed; 2 bad input.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

EMBEDDER = {"name": "BAAI/bge-base-en-v1.5", "file": "onnx/model.onnx", "dim": 768, "pooling": "cls",
            "normalize": True}
TOKENIZER_FILE = "tokenizer.json"
MAX_TOKENS = 512
EMBED_BATCH = 32

TRACEABLE_STATUSES = ("MISS", "ABSTAIN")
UPSTREAM_OK = 200
AUTO = "auto"
ABSTAIN = "ABSTAIN"
INT8_LEVELS = 127

# Regime selection
RIDGE_MIN_TRACES = 16
MIN_TRACES_PER_REPLY = 4
COLD_MAX_PROTOTYPES = RIDGE_MIN_TRACES - 1

# cold_prototype: a paraphrase scores ~0.90 on bge-base but so does the same question with one word
# flipped ("opened" vs "unopened": 0.93), so only near-verbatim repeats (>= 0.95) may answer.
COLD_MIN_COSINE = 0.95

# ridge
RIDGE_LAMBDAS = np.logspace(-3, 2, 21)
HELDOUT_FRACTION = 0.25
SPLIT_SEED = 0
RIDGE_DECIDE_MIN = 0.5
GATE_QUANTILE_PCT = 2.0  # percent of training traces the Stage 2 gate may reject
NLL_FLOOR = 1e-3

# Reality Gate
MIN_REPLAY_AGREEMENT = 1.0
MIN_HELDOUT_AGREEMENT = 0.90
MIN_HELDOUT_COVERAGE = 0.50
MIN_OOD_ABSTAIN = 0.95
MIN_INT8_PARITY = 0.99
MAX_DELTA_NLL = 0.02

# Out-of-domain probes besides the other route_keys' traffic. Generic on purpose: a module whose
# domain is "anything" fails the OOD gate and stays on the upstream, which is the right outcome.
GENERIC_OOD_PROBES = (
    "Write a Python function that reverses a string.",
    "What is the capital of Australia?",
    "Summarize the plot of Romeo and Juliet in two sentences.",
    "Translate 'good morning' into Spanish.",
    "How many grams of protein are in an egg?",
    "Explain how a binary search tree works.",
    "Draft a polite email declining a meeting invitation.",
    "What causes the seasons on Earth?",
    "Give me a recipe for banana bread.",
    "Who won the 1998 FIFA World Cup?",
    "Convert 72 degrees Fahrenheit to Celsius.",
    "Write a haiku about autumn leaves.",
    "What is the difference between TCP and UDP?",
    "Recommend three science fiction novels.",
    "How do I center a div in CSS?",
    "What are the symptoms of dehydration?",
    "Solve for x: 3x + 7 = 22.",
    "Explain how castling works in chess.",
    "Write a SQL query that counts orders per customer.",
    "Why does water boil at a lower temperature at high altitude?",
    "Tell me a joke about programmers.",
    "How does compound interest work?",
    "List the planets in order from the sun.",
    "Suggest a stretching routine for after a run.",
)

# Calibration text for the ridge Stage 2 gate, disjoint from the probes above (which only test).
# bge-base gives any two English prompts a cosine of ~0.5, so raw similarity to a route's centroid
# overlaps OOD traffic (live run: in-domain 0.62-0.86, OOD up to 0.68). The gate instead scores
# along unit(mean(route) - mean(BACKGROUND_TEXTS)): how much more like this route than like
# generic text a request is.
BACKGROUND_TEXTS = (
    "Can you help me write a birthday message for my sister?",
    "What's a good name for a golden retriever puppy?",
    "Explain the difference between a virus and a bacterium.",
    "How do I make my resume stand out?",
    "Write a short story about a lighthouse keeper.",
    "What is the tallest mountain in Africa?",
    "Fix the bug in this JavaScript loop.",
    "How long should I boil an egg for a soft yolk?",
    "Summarize this article about climate policy.",
    "What does the stock market index measure?",
    "Give me tips for a job interview.",
    "Describe the water cycle for a ten-year-old.",
    "Which programming language should I learn first?",
    "Plan a three-day trip to Lisbon.",
    "What year did the Berlin Wall fall?",
    "Rewrite this paragraph to sound more formal.",
    "How do vaccines train the immune system?",
    "What are some good habits for better sleep?",
    "Calculate the area of a circle with radius 4.",
    "Write a limerick about a cat.",
    "How do I change a car tire?",
    "Explain what a REST API is.",
    "What should I pack for a camping trip?",
    "Compare renting and buying a home.",
)


class Refused(Exception):
    """The traces cannot yield a trustworthy module; the route stays on the upstream (exit 1)."""


class BadInput(Exception):
    """The command line or the files it names are unusable (exit 2)."""


# --- Traces -----------------------------------------------------------------------------------


def read_traces(path):
    if not path.is_file():
        raise BadInput(f"no trace log at {path}; point --traces at kascd's trace log ($KASC_HOME/traces.jsonl)")
    traces, malformed = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            traces.append(json.loads(line))
        except json.JSONDecodeError:
            malformed += 1
    if malformed:
        print(f"kasc-build: skipped {malformed} malformed trace line(s)")
    return traces


def compilable(trace):
    """A traced request a pure-text module could have answered, with the upstream's verified reply."""
    return (trace.get("status") in TRACEABLE_STATUSES and trace.get("upstream_status") == UPSTREAM_OK
            and isinstance(trace.get("user_text"), str) and isinstance(trace.get("upstream_response"), str)
            and str(trace.get("route_key", "")).startswith("sha256:"))


def compiled_route_keys(out_dir):
    keys = set()
    for path in out_dir.glob("*.kasc"):
        with safe_open(str(path), "numpy") as artifact:
            keys.add(json.loads(artifact.metadata()["kasc.abi"]).get("route_key"))
    return keys


def pick_route_key(rows, requested, compiled):
    if requested != AUTO:
        if not any(r["route_key"] == requested for r in rows):
            raise BadInput(f"no compilable traces for route_key {requested}")
        return requested
    for row in reversed(rows):
        if row["route_key"] not in compiled:
            return row["route_key"]
    raise BadInput("every route_key with compilable traces already has a module in --out-dir")


def consistent_examples(rows):
    """One (text, reply) per distinct user text, newest reply kept; texts the upstream answered
    differently are dropped, since no single reply is verified for them."""
    replies = {}
    for row in rows:
        replies.setdefault(row["user_text"], set()).add(row["upstream_response"])
    kept = [(text, next(iter(answers))) for text, answers in replies.items() if len(answers) == 1]
    conflicting = len(replies) - len(kept)
    return [text for text, _ in kept], [reply for _, reply in kept], conflicting


# --- Embedding (must match kascd's src/embed.rs: CLS token, L2-normalised, 512 tokens) --------


def load_embedder(directory):
    import onnxruntime
    from tokenizers import Tokenizer

    model, tokenizer_file = directory / EMBEDDER["file"], directory / TOKENIZER_FILE
    for required in (model, tokenizer_file):
        if not required.is_file():
            raise BadInput(f"--embedder-dir has no {required.relative_to(directory)}; expected a "
                           f"{EMBEDDER['name']} snapshot with {TOKENIZER_FILE} and {EMBEDDER['file']}")
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    tokenizer.enable_truncation(MAX_TOKENS)
    tokenizer.enable_padding()
    session = onnxruntime.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    input_names = {i.name for i in session.get_inputs()}

    def embed(texts):
        vectors = []
        for start in range(0, len(texts), EMBED_BATCH):
            encodings = tokenizer.encode_batch(texts[start:start + EMBED_BATCH])
            ids = np.array([e.ids for e in encodings], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
                    "token_type_ids": np.zeros_like(ids)}
            cls = session.run(None, {k: v for k, v in feed.items() if k in input_names})[0][:, 0]
            vectors.append(cls / np.linalg.norm(cls, axis=1, keepdims=True))
        return np.concatenate(vectors).astype(np.float64)

    return embed


# --- Templates: both are one clipped-ReLU layer on the embedding ------------------------------


def unit(vector):
    return vector / np.linalg.norm(vector)


def head(weights, bias, centroid, u, tau):
    """Tensors for `h = clip(x W + b, 0, 1)` with an ABSTAIN column of zeros appended."""
    dim = weights.shape[0]
    return {
        "input_scale": np.ones(dim), "input_shift": np.zeros(dim),
        "w0": np.concatenate([weights, np.zeros((dim, 1))], axis=1),
        "b0": np.append(bias, 0.0),
        "router_centroid": centroid[None, :], "router_u": u[None, :], "router_tau": np.array([tau]),
    }


def build_cold(embeddings, min_cosine=COLD_MIN_COSINE):
    """Column p = cosine to traced request p; the gate passes anything near some prototype. The
    columns' `min_cosine` is the real guard here, so the gate stays a plain centroid."""
    centroid = unit(embeddings.mean(axis=0))
    tau = float((embeddings @ centroid).min()) - (1.0 - min_cosine)
    return head(embeddings.T, np.zeros(len(embeddings)), centroid, centroid, tau), min_cosine


def solve_ridge(x, targets, penalty):
    """W* = (X^T X + lambda I)^-1 X^T Y on centred data in its n x n dual form, intercept restored.
    Also returns leave-one-out predictions, exact for ridge: (y_hat - h_ii y) / (1 - h_ii)."""
    mean_x, mean_y = x.mean(axis=0), targets.mean(axis=0)
    xc = x - mean_x
    gram = xc @ xc.T
    dual = np.linalg.solve(gram + penalty * np.eye(len(x)), np.column_stack([targets - mean_y, gram]))
    coefficients, smoother = dual[:, :targets.shape[1]], dual[:, targets.shape[1]:]
    weights = xc.T @ coefficients
    hat = smoother + 1.0 / len(x)  # (G + lambda I)^-1 G, plus the unpenalised intercept
    fitted = hat @ targets
    leverage = np.diag(hat)[:, None]
    return weights, mean_y - mean_x @ weights, (fitted - leverage * targets) / (1.0 - leverage)


def loo_penalty(embeddings, targets, labels):
    """Lambda by exact leave-one-out: V0's rule, and the background compiler's since experiment
    G1a (research/RESEARCH_LOG.md)."""
    best = None
    for penalty in RIDGE_LAMBDAS:
        _, _, loo = solve_ridge(embeddings, targets, penalty)
        error = float(np.mean((loo - targets) ** 2))
        if best is None or error < best[1]:
            best = (penalty, error, float(np.mean(loo.argmax(axis=1) == labels)))
    penalty, loo_mse, loo_accuracy = best
    return penalty, {"ridge_lambda": float(penalty), "loo_mse": loo_mse, "loo_accuracy": loo_accuracy}


def ridge_readout(embeddings, labels, class_count, select_penalty=loo_penalty):
    """Closed-form ridge from embeddings to one-hot labels; `select_penalty` picks lambda. Also
    returns each training row's leave-one-out outputs at that lambda (unclipped)."""
    targets = np.eye(class_count)[labels]
    penalty, fit = select_penalty(embeddings, targets, labels)
    weights, bias, loo = solve_ridge(embeddings, targets, penalty)
    return weights, bias, fit, loo


def background_gate(embeddings, background_mean):
    """Stage 2 along the route-minus-background direction; tau from each training trace's score
    against a direction fitted without it (leave-one-out), so no trace grades itself."""
    n = len(embeddings)
    loo_directions = (embeddings.sum(axis=0) - embeddings) / (n - 1) - background_mean
    loo_scores = np.einsum("ij,ij->i", embeddings, loo_directions / np.linalg.norm(loo_directions, axis=1, keepdims=True))
    tau = float(np.percentile(loo_scores, GATE_QUANTILE_PCT))
    u = unit(embeddings.mean(axis=0) - background_mean)
    return u, tau, {"gate_tau": tau, "gate_loo_score_min": float(loo_scores.min())}


def build_ridge(embeddings, labels, class_count, background_mean, select_penalty=loo_penalty):
    weights, bias, fit, _ = ridge_readout(embeddings, labels, class_count, select_penalty)

    u, tau, gate_fit = background_gate(embeddings, background_mean)
    return head(weights, bias, unit(embeddings.mean(axis=0)), u, tau), fit | gate_fit


def stratified_split(labels, class_count):
    rng = np.random.default_rng(SPLIT_SEED)
    heldout = np.zeros(len(labels), dtype=bool)
    for label in range(class_count):
        members = rng.permutation(np.flatnonzero(labels == label))
        heldout[members[:max(1, round(HELDOUT_FRACTION * len(members)))]] = True
    return ~heldout, heldout


# --- Artifact I/O and the reference runner (mirrors src/kasc.rs) ------------------------------


LAYER_WEIGHT = re.compile(r"w\d+")


def quantize_int8(tensors, exact=False):
    """Symmetric per-output-column INT8 for every w{i} with FP16 scales; everything else FP16.

    `exact` stores the scales and every other tensor as FP32 instead (kascd reads either). A
    programmed module needs that: its thresholds sit half a step from a field's value, and FP16
    resolves about 1 part in 2,000 (scripts/kasc_table.py)."""
    storage = np.float32 if exact else np.float16
    stored = {}
    for name, tensor in tensors.items():
        if LAYER_WEIGHT.fullmatch(name):
            peak = np.abs(tensor).max(axis=0)
            scale = np.where(peak > 0, peak / INT8_LEVELS, 1.0).astype(storage)
            stored[name] = np.clip(np.round(tensor / scale.astype(np.float64)), -INT8_LEVELS, INT8_LEVELS).astype(np.int8)
            stored[f"{name}.scale"] = scale
        else:
            stored[name] = tensor.astype(storage)
    return stored


def payload_sha256(stored):
    """Hash of the stored tensors (names, dtypes, shapes, bytes) and nothing else: two builds of
    the same hypothesis share it even though their receipts differ."""
    digest = hashlib.sha256()
    for name in sorted(stored):
        tensor = np.ascontiguousarray(stored[name])
        digest.update(f"{name}|{tensor.dtype.str}|{tensor.shape}|".encode())
        digest.update(tensor.tobytes())
    return digest.hexdigest()


def write_kasc(path, tensors, abi, router, receipt, exact=False):
    """Written beside the target and renamed, so a concurrent reload never sees half a file.
    Returns the payload hash, which is also recorded in the receipt. `exact`: as in
    `quantize_int8`."""
    partial = path.with_name(path.name + ".partial")
    stored = quantize_int8(tensors, exact)
    payload = payload_sha256(stored)
    receipt = receipt | {"payload_sha256": payload}
    metadata = {"kasc.abi": json.dumps(abi), "kasc.router": json.dumps(router), "kasc.receipt": json.dumps(receipt)}
    save_file(stored, str(partial), metadata=metadata)
    os.replace(partial, path)
    return payload


def read_kasc(path):
    """Tensors as kascd sees them: INT8 times its column scale, everything else widened to f32."""
    with safe_open(str(path), "numpy") as artifact:
        raw = {name: artifact.get_tensor(name) for name in artifact.keys()}
    tensors = {name: t.astype(np.float32) for name, t in raw.items() if not name.endswith(".scale")}
    for name in tensors:
        if LAYER_WEIGHT.fullmatch(name) and f"{name}.scale" in raw:
            tensors[name] = tensors[name] * raw[f"{name}.scale"].astype(np.float32)
    return tensors


def run_head(x, tensors):
    """Every clipped-ReLU layer in order: h = clip(h W_i + b_i, 0, 1)."""
    h = x * tensors["input_scale"] + tensors["input_shift"]
    layer = 0
    while f"w{layer}" in tensors:
        h = np.clip(h @ tensors[f"w{layer}"] + tensors[f"b{layer}"], 0, 1)
        layer += 1
    return h


def gate_open(x, tensors):
    """kascd's Stage 2 gate, u.x - tau > 0, per row; open everywhere for a module without one."""
    if "router_u" not in tensors:
        return np.ones(len(x), dtype=bool)
    return x @ tensors["router_u"][0] - tensors["router_tau"][0] > 0


def decide(x, tensors, decide_min):
    """kascd's Stage 2 gate then argmax (answer columns win ties); returns the chosen column, or
    the ABSTAIN index."""
    outputs = run_head(x, tensors)
    abstain = outputs.shape[1] - 1
    choice = outputs.argmax(axis=1)
    answered = gate_open(x, tensors) & (outputs.max(axis=1) >= decide_min) & (choice != abstain)
    return np.where(answered, choice, abstain)


def mean_nll(x, tensors, labels):
    scores = run_head(x, tensors)[:, :-1] + NLL_FLOOR
    probabilities = scores / scores.sum(axis=1, keepdims=True)
    return float(-np.mean(np.log(probabilities[np.arange(len(labels)), labels])))


# --- Reality Gate -----------------------------------------------------------------------------


def gate(name, value, threshold, passed):
    return {"name": name, "value": round(value, 4) if isinstance(value, float) else value,
            "threshold": threshold, "passed": bool(passed)}


def cold_gates(x, labels, x_ood, fp32, int8, decide_min):
    abstain = x.shape[0]
    replay = float(np.mean(decide(x, int8, decide_min) == labels))
    ood_abstain = float(np.mean(decide(x_ood, int8, decide_min) == abstain))
    every = np.concatenate([x, x_ood])
    parity = float(np.mean(decide(every, fp32, decide_min) == decide(every, int8, decide_min)))
    return [
        gate("replay_agreement", replay, f">= {MIN_REPLAY_AGREEMENT}", replay >= MIN_REPLAY_AGREEMENT),
        gate("ood_abstain_recall", ood_abstain, f">= {MIN_OOD_ABSTAIN}", ood_abstain >= MIN_OOD_ABSTAIN),
        gate("int8_parity", parity, f">= {MIN_INT8_PARITY}", parity >= MIN_INT8_PARITY),
        gate("delta_nll", "n/a: no held-out traces in this regime", f"<= {MAX_DELTA_NLL}", True),
    ]


def ridge_gates(x_heldout, labels_heldout, x_train, x_ood, fp32, int8, class_count):
    decisions = decide(x_heldout, int8, RIDGE_DECIDE_MIN)
    answered = decisions != class_count
    coverage = float(np.mean(answered))
    agreement = float(np.mean(decisions[answered] == labels_heldout[answered])) if answered.any() else 0.0
    ood_abstain = float(np.mean(decide(x_ood, int8, RIDGE_DECIDE_MIN) == class_count))
    every = np.concatenate([x_train, x_heldout, x_ood])
    parity = float(np.mean(decide(every, fp32, RIDGE_DECIDE_MIN) == decide(every, int8, RIDGE_DECIDE_MIN)))
    delta_nll = mean_nll(x_heldout, int8, labels_heldout) - mean_nll(x_heldout, fp32, labels_heldout)
    return [
        gate("heldout_agreement", agreement, f">= {MIN_HELDOUT_AGREEMENT}", agreement >= MIN_HELDOUT_AGREEMENT),
        gate("heldout_coverage", coverage, f">= {MIN_HELDOUT_COVERAGE}", coverage >= MIN_HELDOUT_COVERAGE),
        gate("ood_abstain_recall", ood_abstain, f">= {MIN_OOD_ABSTAIN}", ood_abstain >= MIN_OOD_ABSTAIN),
        gate("int8_parity", parity, f">= {MIN_INT8_PARITY}", parity >= MIN_INT8_PARITY),
        gate("delta_nll", delta_nll, f"<= {MAX_DELTA_NLL}", delta_nll <= MAX_DELTA_NLL),
    ]


# --- Build ------------------------------------------------------------------------------------


def choose_regime(replies):
    counts = Counter(replies)
    recurring = {reply for reply, count in counts.items() if count >= MIN_TRACES_PER_REPLY}
    if len(recurring) >= 2 and sum(counts[r] for r in recurring) >= RIDGE_MIN_TRACES:
        return "ridge", recurring
    if len(replies) <= COLD_MAX_PROTOTYPES:
        return "cold_prototype", set(replies)
    raise Refused(f"{len(replies)} distinct requests but no 2 replies recur >= {MIN_TRACES_PER_REPLY} times "
                  f"({len(counts)} distinct replies): neither a classifier nor a small prototype set")


def build(rows, route_key, embed, ood_texts, out_dir):
    texts, replies, conflicting = consistent_examples(rows)
    regime, classes = choose_regime(replies)
    keep = [i for i, reply in enumerate(replies) if reply in classes]
    texts, replies = [texts[i] for i in keep], [replies[i] for i in keep]
    if regime == "ridge":
        output_columns = sorted(set(replies), key=lambda r: (-replies.count(r), r))
        labels = np.array([output_columns.index(r) for r in replies])
    else:  # one column per prototype, even when two prototypes share a reply
        output_columns, labels = replies, np.arange(len(replies))
    print(f"kasc-build: route_key {route_key}: {len(rows)} trace(s), {len(texts)} distinct request(s), "
          f"{len(set(replies))} distinct reply text(s) -> {regime}"
          + (f"; dropped {conflicting} request(s) the upstream answered inconsistently" if conflicting else ""))

    x, x_ood = embed(texts), embed(ood_texts)
    receipt = {"regime": regime, "trace_count": len(rows), "distinct_requests": len(texts),
               "reply_counts": dict(Counter(replies)), "ood_probe_count": len(ood_texts),
               "builder": "scripts/kasc_build.py", "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if regime == "cold_prototype":
        tensors, decide_min = build_cold(x)
        receipt["min_cosine"] = COLD_MIN_COSINE
        x_train = x
    else:
        train, heldout = stratified_split(labels, len(output_columns))
        background_mean = embed(list(BACKGROUND_TEXTS)).mean(axis=0)
        tensors, fit = build_ridge(x[train], labels[train], len(output_columns), background_mean)
        decide_min = RIDGE_DECIDE_MIN
        receipt |= fit | {"train_count": int(train.sum()), "heldout_count": int(heldout.sum())}
        x_train = x[train]

    name = f"rk-{route_key.removeprefix('sha256:')[:12]}.int8"
    abi = {
        "format": "kasc/0", "template": "embed_head", "runner": "clipped_relu_mlp", "num_layers": 1,
        "compute_dtype": "float32", "input_shape": [None, EMBEDDER["dim"]],
        "input_schema": {"text_field": None, "fields": []}, "route_key": route_key, "embedder": EMBEDDER,
        "output_columns": [*output_columns, ABSTAIN], "decision_columns": len(output_columns) + 1,
        "abstain_index": len(output_columns), "decide_min": decide_min, "storage": "int8",
    }
    router = {"stage1": {"centroid": "router_centroid", "similarity": "dot"},
              "stage2": {"u": "router_u", "tau": "router_tau", "gate": "abstain unless u.x - tau > 0"}}
    if regime == "ridge":
        router["stage2"] |= {"direction": "unit(mean(train) - mean(background))",
                             "background_count": len(BACKGROUND_TEXTS), "tau_quantile_pct": GATE_QUANTILE_PCT}

    # Gate the artifact as kascd will load it: write to a scratch name, read back, then promote.
    scratch = out_dir / f".{name}.candidate"
    write_kasc(scratch, tensors, abi, router, receipt)
    try:
        int8 = read_kasc(scratch)
    finally:
        scratch.unlink()
    fp32 = {k: v.astype(np.float32) for k, v in tensors.items()}
    if regime == "cold_prototype":
        gates = cold_gates(x, labels, x_ood, fp32, int8, decide_min)
    else:
        gates = ridge_gates(x[heldout], labels[heldout], x_train, x_ood, fp32, int8, len(output_columns))
    for g in gates:
        print(f"  {'PASS' if g['passed'] else 'FAIL'}  {g['name']:<20} {g['value']}  (needs {g['threshold']})")
    failed = [g["name"] for g in gates if not g["passed"]]
    if failed:
        raise Refused(f"Reality Gate failed: {', '.join(failed)}; nothing written, the route stays upstream")
    receipt["reality_gate"] = gates
    path = out_dir / f"{name}.kasc"
    write_kasc(path, tensors, abi, router, receipt)
    print(f"kasc-build: wrote {path} ({path.stat().st_size} bytes, {regime}, {len(output_columns)} answer column(s))")
    return path, name


def reload(url, module_name):
    request = urllib.request.Request(url, data=b"", method="POST")
    with urllib.request.urlopen(request, timeout=60) as response:
        result = json.loads(response.read())
    if module_name not in result.get("modules", []):
        raise Refused(f"kascd reloaded but did not mount {module_name}: {result}")
    print(f"kasc-build: kascd reloaded, modules {result['modules']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--route-key", required=True, help=f"sha256:... or '{AUTO}' (newest route without a module)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--embedder-dir", type=Path, required=True)
    parser.add_argument("--reload-url")
    args = parser.parse_args()
    try:
        if not args.out_dir.is_dir():
            raise BadInput(f"--out-dir {args.out_dir} is not a directory")
        rows = [t for t in read_traces(args.traces) if compilable(t)]
        route_key = pick_route_key(rows, args.route_key, compiled_route_keys(args.out_dir))
        mine = [r for r in rows if r["route_key"] == route_key]
        own_texts = {r["user_text"] for r in mine}
        ood_texts = list(GENERIC_OOD_PROBES) + sorted({r["user_text"] for r in rows} - own_texts)
        _, name = build(mine, route_key, load_embedder(args.embedder_dir), ood_texts, args.out_dir)
        if args.reload_url:
            reload(args.reload_url, name)
    except BadInput as error:
        print(f"kasc-build: {error}", file=sys.stderr)
        return 2
    except Refused as error:
        print(f"kasc-build: refused: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
