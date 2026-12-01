"""Proof Gate 1: compile logged support-ticket traces into a .kasc artifact and Reality-Gate it.

Pipeline (no gradient descent anywhere):
  1. Embed the 1,000 logged (text, meta, final_label) traces with a frozen pretrained encoder.
  2. Recover base severity analytically: keep traces whose (meta, label) pair admits exactly one
     severity under the formal SLA policy. The generator's severity label is never read.
  3. Closed-form Ridge (lambda selected by leave-one-cluster-out) maps embedding -> 4 severity scores.
  4. Hand-written WSP layers turn the scores plus meta into the final label. A severity is
     "plausible" when its score is within a margin of the best; the module answers only when
     every plausible severity maps to the same final label under the policy, else ABSTAIN.
     Ambiguity that the policy makes irrelevant (e.g. 7+ open incidents pages either way)
     therefore costs no coverage.
  5. Stage 2 router: one normalised in-domain centroid u and threshold tau, stored as tensors.
     The runner abstains unless u.x - tau > 0, before the dense loop runs.
  6. Export FP32 / FP16 / per-channel INT8 SafeTensors, reload from disk, run the 6-gate Reality
     Gate, write the receipt into every artifact, export eval inputs for the Rust runner.

Run: python3 research/compile_text_kasc.py   (exits non-zero if any gate fails)
"""

import hashlib
import json
import re
import struct
import sys
import time
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

import sla_policy as policy
from sla_policy import (ENTERPRISE, OPEN_INCIDENTS, P0_PAGE, P1_URGENT, P2_NORMAL, PRO, SEV_CRIT,
                        SEV_HIGH, SEV_LOW, SLA_BREACH_MINS, SPAM, SPAM_CLOSE)
from ticket_dataset import make_dataset
from wsp_hybrid_kasc import quantize_int8, run_kasc

# --- Ingress embedder: ONNX Runtime + tokenizers, CLS pooling, L2-normalised -------------------
EMBEDDER_NAME = "BAAI/bge-base-en-v1.5"
EMBEDDER_ONNX_FILE = "onnx/model.onnx"
EMBEDDER_THREADS = 4
EMBED_BATCH = 64
MAX_TOKENS = 512
MAX_EMBED_LATENCY_MS = 70.0  # single-query p50 budget for the ingress encoder
LATENCY_QUERIES = 200

# --- Input layout: x = [embedding (D), FREE, PRO, ENTERPRISE, open_incidents, sla_breach_mins]
META_COUNT = len(policy.META_FIELDS)
INCIDENT_SCALE = 1 / 16
BREACH_SCALE = 1 / 128

# --- Request contract: how kascd turns an API request into x (see docs/KASC_FORMAT.md) ------
TRIAGE_SYSTEM_PROMPT = ("Triage the support ticket under the SLA policy. Reply with exactly one label: "
                        "P0_PAGE, P1_URGENT, P2_NORMAL or SPAM_CLOSE.")
TICKET_TEXT_FIELD = "ticket"
PLAN_FIELD = "plan"
ISO_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?")
UUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")

# --- Outputs: five decision columns, then four severity-score readout columns -------------
ABSTAIN = len(policy.LABELS)
DECISIONS = policy.LABELS + ("ABSTAIN",)
DECISION_COUNT = len(DECISIONS)
SEVERITY_COUNT = len(policy.SEVERITIES)
DECIDE_MIN = 0.5  # a decision column must reach this, else ABSTAIN

# --- WSP gains -----------------------------------------------------------------------------
STEP_GAIN = 200.0  # score-step ramp half-width 0.5/200 = 0.0025 score units
STEP_CENTER = 0.5
SCORE_READOUT_GAIN = 0.25  # readout column = 0.25 * score + 0.5, stays inside [0, 1]
INCIDENT_STEP_GAIN = 32.0  # one incident = 2 units after scaling: steps saturate on integers
BREACH_STEP_GAIN = 256.0
LAYER_COUNT = 5

# --- Compile-time selection, on compile traces only ----------------------------------------
RIDGE_LAMBDAS = np.logspace(-3, 2, 21)
MARGIN_GRID = np.round(np.arange(0.0, 0.41, 0.01), 2)
CRIT_EXTRA_MARGINS = (0.0, 0.05, 0.1, 0.15)
# Cluster CV over-estimated held-out accuracy by ~3-4 points on this data, so the target sits
# 4 points above Gate 1's 93%.
TARGET_CV_ACCURACY = 0.97  # leave-one-cluster-out, on compile traces
MAX_CV_CRITICAL = 0.0025
CV_CLUSTERS = 20
CV_SEED = 0
KMEANS_ITERATIONS = 50
TEMPERATURES = np.logspace(-0.5, 2, 60)
GATE_QUANTILE = 2.0  # percent of compile traces the router may reject
ECE_BINS = 10

# --- Reality Gate thresholds ---------------------------------------------------------------
MIN_ACCURACY = 0.93
MAX_ABSTAIN = 0.15
MAX_CRITICAL = 0.005
MIN_OOD_ABSTAIN = 0.95
MIN_PARITY = 0.99
MAX_DELTA_NLL = 0.02
DATASET_SEED, ABLATION_SEED = 0, 1

ARTIFACT_DIR = Path(__file__).resolve().parent
FP32_PATH = ARTIFACT_DIR / "ticket_triage.kasc"
FP16_PATH = ARTIFACT_DIR / "ticket_triage.fp16.kasc"
INT8_PATH = ARTIFACT_DIR / "ticket_triage.int8.kasc"
EVAL_INPUTS_PATH = ARTIFACT_DIR / "eval_inputs.bin"
EVAL_MAGIC = b"KASCEVAL"
RECEIPT_REWRITES = 4
ARTIFACTS = (("FP32", FP32_PATH, "float32"), ("FP16", FP16_PATH, "float16"), ("INT8", INT8_PATH, "int8"))


# --- Embedding ----------------------------------------------------------------------------


def load_embedder():
    """Frozen pretrained encoder as a plain function: texts -> (N, D) float32 unit vectors."""
    import onnxruntime
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(hf_hub_download(EMBEDDER_NAME, "tokenizer.json"))
    tokenizer.enable_truncation(MAX_TOKENS)
    tokenizer.enable_padding()
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = EMBEDDER_THREADS
    session = onnxruntime.InferenceSession(hf_hub_download(EMBEDDER_NAME, EMBEDDER_ONNX_FILE), options,
                                           providers=["CPUExecutionProvider"])
    input_names = {i.name for i in session.get_inputs()}

    def embed_batch(texts):
        encodings = tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in encodings], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
                "token_type_ids": np.zeros_like(ids)}
        cls = session.run(None, {k: v for k, v in feed.items() if k in input_names})[0][:, 0]
        return cls / np.linalg.norm(cls, axis=1, keepdims=True)

    def embed(texts):
        texts = list(texts)
        batches = [embed_batch(texts[i:i + EMBED_BATCH]) for i in range(0, len(texts), EMBED_BATCH)]
        return np.concatenate(batches).astype(np.float32)

    return embed


def measure_embed_latency_ms(embed, texts):
    embed(texts[:4])  # warm-up
    times = []
    for text in texts[:LATENCY_QUERIES]:
        start = time.perf_counter()
        embed([text])
        times.append(time.perf_counter() - start)
    return 1e3 * float(np.median(times)), 1e3 * float(np.percentile(times, 99))


def route_key(system_prompt, response_format=None):
    """Stage 0 key; must match kascd's src/router.rs (a Rust test pins this artifact's key)."""
    normalized = " ".join(UUID.sub("<uuid>", ISO_TIMESTAMP.sub("<ts>", system_prompt)).split())
    schema = "" if response_format is None else json.dumps(response_format, sort_keys=True,
                                                            separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(f"{normalized}\n{schema}".encode()).hexdigest()


def input_schema():
    """Request fields that fill x after the embedding, in column order."""
    plan_values = list(policy.META_FIELDS[:OPEN_INCIDENTS])
    return {
        "text_field": TICKET_TEXT_FIELD,
        "fields": [
            {"name": PLAN_FIELD, "encoding": "one_hot", "values": plan_values},
            {"name": policy.META_FIELDS[OPEN_INCIDENTS], "encoding": "number"},
            {"name": policy.META_FIELDS[SLA_BREACH_MINS], "encoding": "number"},
        ],
    }


def build_inputs(embeddings, metas):
    return np.concatenate([embeddings, np.asarray(metas, dtype=np.float32)], axis=1)


# --- Perception: severity recovery + Ridge -------------------------------------------------


def recover_severity(traces):
    """Severity index where (meta, final_label) admits exactly one severity, else -1."""
    recovered = []
    for trace in traces:
        candidates = policy.consistent_severities(trace["meta"], trace["final_label"])
        recovered.append(candidates[0] if len(candidates) == 1 else -1)
    return np.array(recovered)


def cluster_traces(embeddings, count, seed):
    """Spherical k-means groups, so near-duplicate traces of one incident share a fold."""
    rng = np.random.default_rng(seed)
    centroids = embeddings[rng.choice(len(embeddings), count, replace=False)]
    for _ in range(KMEANS_ITERATIONS):
        groups = np.argmax(embeddings @ centroids.T, axis=1)
        for g in range(count):
            if np.any(groups == g):
                centroids[g] = embeddings[groups == g].mean(axis=0)
        centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    return np.argmax(embeddings @ centroids.T, axis=1)


def solve_ridge(features, targets, penalty):
    """W* = (X^T X + lambda I)^-1 X^T Y on centred data, intercept restored."""
    mean_x, mean_y = features.mean(axis=0), targets.mean(axis=0)
    xc = features - mean_x
    readout = np.linalg.solve(xc.T @ xc + penalty * np.eye(xc.shape[1]), xc.T @ (targets - mean_y))
    return readout, mean_y - mean_x @ readout


def fit_perception(embeddings, severity):
    """Ridge with lambda chosen by leave-one-cluster-out; returns the fit and out-of-cluster scores.

    Plain per-trace LOO is optimistic here: a log repeats each incident many times, so the left-out
    trace's siblings stay in the fit (it reported 99% accuracy where held-out reached 80%).
    """
    clean = severity >= 0
    targets = np.eye(SEVERITY_COUNT)[severity[clean]]
    groups = cluster_traces(embeddings, CV_CLUSTERS, CV_SEED)
    best = None
    for penalty in RIDGE_LAMBDAS:
        scores = np.zeros((len(embeddings), SEVERITY_COUNT))
        for g in range(CV_CLUSTERS):
            fold = groups == g
            readout, intercept = solve_ridge(embeddings[clean & ~fold], np.eye(SEVERITY_COUNT)[severity[clean & ~fold]], penalty)
            scores[fold] = embeddings[fold] @ readout + intercept
        error = float(np.mean((scores[clean] - targets) ** 2))
        if best is None or error < best["cv_mse"]:
            best = {"penalty": float(penalty), "cv_mse": error, "cv_scores": scores}
    best["readout"], best["intercept"] = solve_ridge(embeddings[clean], targets, best["penalty"])
    return best


# --- Reference decision rule (float64, used for compile-time selection only) ---------------


def plausible_severities(scores, margins):
    best = scores.max()
    return [s for s in range(SEVERITY_COUNT) if scores[s] > best - margins[s]]


def reference_decide(scores, metas, margins, escalation=True):
    decisions = []
    for row, meta in zip(scores, metas):
        labels = {apply(s, meta, escalation) for s in plausible_severities(row, margins)}
        decisions.append(labels.pop() if len(labels) == 1 else ABSTAIN)
    return np.array(decisions)


BASE_LABEL = {SEV_CRIT: P0_PAGE, SEV_HIGH: P1_URGENT, SEV_LOW: P2_NORMAL, SPAM: SPAM_CLOSE}


def apply(severity, meta, escalation):
    return policy.apply_policy(severity, meta) if escalation else BASE_LABEL[severity]


def select_margins(cv_scores, metas, labels):
    """Smallest abstention for which compile cross-validated accuracy and critical rate meet target."""
    best = None
    for crit_extra in CRIT_EXTRA_MARGINS:
        for margin in MARGIN_GRID:
            margins = [margin] * SEVERITY_COUNT
            margins[SEV_CRIT] += crit_extra
            decisions = reference_decide(cv_scores, metas, margins)
            accuracy, abstain, critical = gate1_metrics(decisions, labels)
            if accuracy >= TARGET_CV_ACCURACY and critical <= MAX_CV_CRITICAL:
                if best is None or abstain < best["abstain"]:
                    best = {"margins": margins, "accuracy": accuracy, "abstain": abstain, "critical": critical}
                break
    if best is None:
        raise SystemExit("compile: no margin reaches the cross-validated accuracy target; perception too weak")
    return best


def label_probabilities(scores, metas, temperature):
    """P(final_label) = sum of softmax severity probabilities the policy maps to that label."""
    logits = temperature * scores
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    out = np.zeros((len(scores), len(policy.LABELS)))
    for i, meta in enumerate(metas):
        for s in range(SEVERITY_COUNT):
            out[i, policy.apply_policy(s, meta)] += probs[i, s]
    return out


def nll_and_ece(probabilities, labels):
    picked = np.clip(probabilities[np.arange(len(labels)), labels], 1e-12, 1)
    nll = float(-np.mean(np.log(picked)))
    confidence, predicted = probabilities.max(axis=1), probabilities.argmax(axis=1)
    bins = np.minimum((confidence * ECE_BINS).astype(int), ECE_BINS - 1)
    ece = sum(
        abs(np.mean(predicted[bins == b] == labels[bins == b]) - confidence[bins == b].mean()) * np.mean(bins == b)
        for b in range(ECE_BINS) if np.any(bins == b)
    )
    return nll, float(ece)


def select_temperature(cv_scores, metas, labels):
    losses = [nll_and_ece(label_probabilities(cv_scores, metas, t), labels)[0] for t in TEMPERATURES]
    return float(TEMPERATURES[int(np.argmin(losses))])


# --- WSP circuit ------------------------------------------------------------------------------

# Layer-0 units.
PAIRS = [(a, b) for a in range(SEVERITY_COUNT) for b in range(SEVERITY_COUNT) if a != b]
L0_PAIR = {pair: i for i, pair in enumerate(PAIRS)}
L0_ENT, L0_PRO, L0_INC3, L0_INC7, L0_B30, L0_B45, L0_B60 = range(len(PAIRS), len(PAIRS) + 7)
L0_META_END = L0_B60 + 1
# Layer-1 units: plausible severities, then meta conjunctions.
L1_PLAUS = list(range(SEVERITY_COUNT))
L1_INC7, L1_EB30, L1_PB60, L1_EB45, L1_EI3 = range(SEVERITY_COUNT, SEVERITY_COUNT + 5)
L1_META_END = L1_EI3 + 1
# Layer-2 rule terms, grouped by the final label they vote for.
TERMS = {
    P0_PAGE: ("crit", "high_escalated", "low_paged"),
    P1_URGENT: ("high", "low_pro_breach", "low_ent_breach"),
    P2_NORMAL: ("low", "spam_kept"),
    SPAM_CLOSE: ("spam_closed",),
}
TERM_NAMES = [name for names in TERMS.values() for name in names]
L2_TERM = {name: i for i, name in enumerate(TERM_NAMES)}


def build_circuit(ridge, margins, escalation=True):
    """Every weight below is written by hand except the Ridge readout in layer 0."""
    readout, intercept = ridge["readout"], ridge["intercept"]
    dim = readout.shape[0]
    input_dim = dim + META_COUNT
    meta = {name: dim + i for i, name in enumerate(policy.META_FIELDS)}
    k = STEP_GAIN

    def dense(rows, cols):
        return np.zeros((rows, cols)), np.zeros(cols)

    # Layer 0: pairwise plausibility steps, meta threshold facts, score readout pass-through.
    width0 = L0_META_END + SEVERITY_COUNT
    w0, b0 = dense(input_dim, width0)
    for (a, b), unit in L0_PAIR.items():  # 1 when score_a > score_b - margin_a
        w0[:dim, unit] = k * (readout[:, a] - readout[:, b])
        b0[unit] = k * (intercept[a] - intercept[b] + margins[a]) + STEP_CENTER
    w0[meta["ENTERPRISE"], L0_ENT] = 1
    w0[meta["PRO"], L0_PRO] = 1
    for unit, field, gain, scale, threshold in (
        (L0_INC3, "open_incidents", INCIDENT_STEP_GAIN, INCIDENT_SCALE, policy.SPAM_KEEP_INCIDENTS - 0.5),
        (L0_INC7, "open_incidents", INCIDENT_STEP_GAIN, INCIDENT_SCALE, policy.PAGE_INCIDENTS - 0.5),
        (L0_B30, "sla_breach_mins", BREACH_STEP_GAIN, BREACH_SCALE, policy.ENTERPRISE_HIGH_BREACH + 0.5),
        (L0_B45, "sla_breach_mins", BREACH_STEP_GAIN, BREACH_SCALE, policy.ENTERPRISE_LOW_BREACH + 0.5),
        (L0_B60, "sla_breach_mins", BREACH_STEP_GAIN, BREACH_SCALE, policy.PRO_LOW_BREACH + 0.5),
    ):
        w0[meta[field], unit] = gain
        b0[unit] = -gain * scale * threshold + STEP_CENTER
    for s in range(SEVERITY_COUNT):
        w0[:dim, L0_META_END + s] = SCORE_READOUT_GAIN * readout[:, s]
        b0[L0_META_END + s] = SCORE_READOUT_GAIN * intercept[s] + STEP_CENTER

    # Layer 1: plausible_s = AND over the 3 rivals; meta conjunctions; readout pass-through.
    width1 = L1_META_END + SEVERITY_COUNT
    w1, b1 = dense(width0, width1)
    for (a, _), unit in L0_PAIR.items():
        w1[unit, L1_PLAUS[a]] = 1
    b1[L1_PLAUS] = -(SEVERITY_COUNT - 2)
    w1[L0_INC7, L1_INC7] = 1
    for out, (x, y) in ((L1_EB30, (L0_ENT, L0_B30)), (L1_PB60, (L0_PRO, L0_B60)),
                        (L1_EB45, (L0_ENT, L0_B45)), (L1_EI3, (L0_ENT, L0_INC3))):
        w1[[x, y], out], b1[out] = 1, -1
    pass_through(w1, L0_META_END, L1_META_END)

    # Layer 2: one unit per policy rule, each an AND / AND-NOT of layer-1 facts.
    crit, high, low, spam = L1_PLAUS
    width2 = len(TERM_NAMES) + SEVERITY_COUNT
    w2, b2 = dense(width1, width2)

    def term(name, weights, bias):
        for unit, weight in weights.items():
            w2[unit, L2_TERM[name]] = weight
        b2[L2_TERM[name]] = bias

    if escalation:
        term("crit", {crit: 1}, 0)
        term("high_escalated", {high: 2, L1_EB30: 1, L1_INC7: 1}, -2)  # high AND (EB30 OR INC7)
        term("low_paged", {low: 1, L1_INC7: 1}, -1)
        term("high", {high: 1, L1_EB30: -1, L1_INC7: -1}, 0)
        term("low_pro_breach", {low: 1, L1_PB60: 1, L1_INC7: -1}, -1)
        term("low_ent_breach", {low: 1, L1_EB45: 1, L1_INC7: -1}, -1)
        term("low", {low: 1, L1_INC7: -1, L1_PB60: -1, L1_EB45: -1}, 0)
        term("spam_kept", {spam: 1, L1_EI3: 1}, -1)
        term("spam_closed", {spam: 1, L1_EI3: -1}, 0)
    else:  # ablation: severity maps straight to its base label, SLA policy bypassed
        term("crit", {crit: 1}, 0)
        term("high", {high: 1}, 0)
        term("low", {low: 1}, 0)
        term("spam_closed", {spam: 1}, 0)
    pass_through(w2, L1_META_END, len(TERM_NAMES))

    # Layer 3: label L is possible if any plausible severity maps to it.
    width3 = len(policy.LABELS) + SEVERITY_COUNT
    w3, b3 = dense(width2, width3)
    for label, names in TERMS.items():
        w3[[L2_TERM[n] for n in names], label] = 1
    pass_through(w3, len(TERM_NAMES), len(policy.LABELS))

    # Layer 4: answer a label only when it is the single possible one; ABSTAIN when 2+.
    width4 = DECISION_COUNT + SEVERITY_COUNT
    w4, b4 = dense(width3, width4)
    for label in range(len(policy.LABELS)):
        w4[: len(policy.LABELS), label] = -1
        w4[label, label] = 1
    w4[: len(policy.LABELS), ABSTAIN], b4[ABSTAIN] = 1, -1
    pass_through(w4, len(policy.LABELS), DECISION_COUNT)

    input_scale = np.ones(input_dim)
    input_scale[meta["open_incidents"]] = INCIDENT_SCALE
    input_scale[meta["sla_breach_mins"]] = BREACH_SCALE
    tensors = {"input_scale": input_scale, "input_shift": np.zeros(input_dim)}
    for i, (w, b) in enumerate(((w0, b0), (w1, b1), (w2, b2), (w3, b3), (w4, b4))):
        tensors[f"w{i}"], tensors[f"b{i}"] = w, b
    return {name: t.astype(np.float32) for name, t in tensors.items()}


def pass_through(weights, source_start, target_start):
    """Copy the SEVERITY_COUNT readout columns unchanged into the next layer."""
    for s in range(SEVERITY_COUNT):
        weights[source_start + s, target_start + s] = 1


def build_router(embeddings, input_dim):
    """Stage 1 centroid + Stage 2 gate g(x) = max(0, u.x - tau), zero-padded over meta inputs."""
    centroid = embeddings.astype(np.float64).mean(axis=0)
    centroid /= np.linalg.norm(centroid)
    n = len(embeddings)
    loo_centroids = (embeddings.sum(axis=0) - embeddings) / (n - 1)  # unbiased in-domain scores
    loo_similarity = np.einsum("ij,ij->i", embeddings, loo_centroids / np.linalg.norm(loo_centroids, axis=1, keepdims=True))
    tau = float(np.percentile(loo_similarity, GATE_QUANTILE))
    padded = np.zeros((1, input_dim))
    padded[0, : len(centroid)] = centroid
    return {
        "router_centroid": padded.astype(np.float32),
        "router_u": padded.astype(np.float32),
        "router_tau": np.array([tau], dtype=np.float32),
    }


# --- Artifact I/O --------------------------------------------------------------------------


def save_kasc(path, tensors, storage, abi, router, receipt):
    stored = quantize_int8(tensors) if storage == "int8" else {n: t.astype(storage) for n, t in tensors.items()}
    metadata = {
        "kasc.abi": json.dumps({**abi, "storage": storage}),
        "kasc.router": json.dumps(router),
        "kasc.receipt": json.dumps(receipt),
    }
    save_file(stored, str(path), metadata=metadata)


def load_kasc(path):
    """Tensors dequantised to float32 compute, plus the parsed metadata sections."""
    with safe_open(str(path), framework="np") as artifact:
        metadata = {key: json.loads(value) for key, value in artifact.metadata().items()}
        stored = {name: artifact.get_tensor(name) for name in artifact.keys()}
    tensors = {}
    for name, tensor in stored.items():
        if name.endswith(".scale"):
            continue
        if tensor.dtype == np.int8:
            tensor = tensor.astype(np.float32) * stored[f"{name}.scale"].astype(np.float32)
        tensors[name] = tensor.astype(np.float32)
    return tensors, metadata


def payload_sha256(path):
    """Hash of the tensor bytes only, so rewriting the receipt cannot hide a weight change."""
    raw = path.read_bytes()
    header_len = struct.unpack("<Q", raw[:8])[0]
    return hashlib.sha256(raw[8 + header_len:]).hexdigest()


# --- Runtime (mirrors the Rust runner) -------------------------------------------------------


def gate_open(x, tensors):
    return (x @ tensors["router_u"].T)[:, 0] - tensors["router_tau"][0] > 0


def forward(x, tensors):
    return run_kasc(x, tensors, LAYER_COUNT)


def decide(x, tensors):
    out = forward(x, tensors)[:, :DECISION_COUNT]
    decisions = np.argmax(out, axis=1)
    decisions[out.max(axis=1) < DECIDE_MIN] = ABSTAIN
    decisions[~gate_open(x, tensors)] = ABSTAIN
    return decisions


def readout_scores(x, tensors):
    return (forward(x, tensors)[:, DECISION_COUNT:] - STEP_CENTER) / SCORE_READOUT_GAIN


# --- Reality Gate metrics -------------------------------------------------------------------


def gate1_metrics(decisions, labels):
    """(non-abstained accuracy, abstain rate, critical rate on non-abstained)."""
    answered = decisions != ABSTAIN
    if not answered.any():
        return 0.0, 1.0, 0.0
    critical = (labels == P0_PAGE) & ((decisions == P2_NORMAL) | (decisions == SPAM_CLOSE))
    return (float(np.mean(decisions[answered] == labels[answered])), float(np.mean(~answered)),
            float(np.mean(critical[answered])))


def gate1_failures(tag, decisions, labels):
    accuracy, abstain, critical = gate1_metrics(decisions, labels)
    failures = []
    if accuracy < MIN_ACCURACY:
        failures.append(f"{tag}: accuracy {pct(accuracy)} < {pct(MIN_ACCURACY)}")
    if abstain > MAX_ABSTAIN:
        failures.append(f"{tag}: abstain {pct(abstain)} > {pct(MAX_ABSTAIN)}")
    if critical >= MAX_CRITICAL:
        failures.append(f"{tag}: critical {pct(critical)} >= {pct(MAX_CRITICAL)}")
    return failures


def pct(value):
    return f"{100 * value:.2f}%"


def export_eval_inputs(x, expected):
    with open(EVAL_INPUTS_PATH, "wb") as f:
        f.write(EVAL_MAGIC + struct.pack("<II", *x.shape))
        f.write(np.ascontiguousarray(x, dtype="<f4").tobytes())
        f.write(np.asarray(expected, dtype=np.uint8).tobytes())


def verifier_hash(eval_set):
    digest = hashlib.sha256(Path(policy.__file__).read_bytes())
    digest.update(json.dumps(eval_set, sort_keys=True).encode())
    return digest.hexdigest()


# --- Main -------------------------------------------------------------------------------------


def main():
    data = make_dataset(DATASET_SEED)
    traces, held_out, ood = data["compile"], data["eval"], data["ood"]
    embed = load_embedder()

    # Compile: only (text, meta, final_label) of the 1,000 traces and the policy are used here.
    compile_embeddings = embed(t["text"] for t in traces).astype(np.float64)
    compile_metas = [t["meta"] for t in traces]
    compile_labels = np.array([t["final_label"] for t in traces])
    severity = recover_severity(traces)
    clean = severity >= 0
    ridge = fit_perception(compile_embeddings, severity)
    cv_scores = ridge["cv_scores"]
    selection = select_margins(cv_scores, compile_metas, compile_labels)
    temperature = select_temperature(cv_scores, compile_metas, compile_labels)
    tensors = build_circuit(ridge, selection["margins"])
    input_dim = tensors["input_scale"].shape[0]
    tensors.update(build_router(compile_embeddings.astype(np.float32), input_dim))

    abi = {
        "format": "kasc/0", "template": "embed_head", "runner": "clipped_relu_mlp",
        "num_layers": LAYER_COUNT, "compute_dtype": "float32",
        "input_shape": [None, input_dim],
        "input_fields": [f"embedding[{input_dim - META_COUNT}]", *policy.META_FIELDS],
        "input_schema": input_schema(),
        "route_key": route_key(TRIAGE_SYSTEM_PROMPT),
        "embedder": {"name": EMBEDDER_NAME, "file": EMBEDDER_ONNX_FILE, "dim": input_dim - META_COUNT,
                     "pooling": "cls", "normalize": True},
        "output_columns": [*DECISIONS, *(f"score.{s}" for s in policy.SEVERITIES)],
        "decision_columns": DECISION_COUNT, "abstain_index": ABSTAIN, "decide_min": DECIDE_MIN,
        "calibration": {"score_center": STEP_CENTER, "score_gain": SCORE_READOUT_GAIN,
                        "temperature": temperature, "marginalise": "sla_policy.apply_policy"},
    }
    router = {
        "stage1": {"centroid": "router_centroid", "similarity": "dot"},
        "stage2": {"u": "router_u", "tau": "router_tau", "gate": "abstain unless u.x - tau > 0",
                   "tau_quantile_pct": GATE_QUANTILE},
        "logit_margin": {"plausibility_margins": dict(zip(policy.SEVERITIES, selection["margins"])),
                         "rule": "answer only if every plausible severity maps to one label"},
    }
    build_receipt = {
        "compile_traces": len(traces), "recovered_severity_traces": int(clean.sum()),
        "ridge_lambda": ridge["penalty"], "cv_accuracy": selection["accuracy"],
        "cv_abstain": selection["abstain"], "cv_critical": selection["critical"],
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    for _, path, storage in ARTIFACTS:
        save_kasc(path, tensors, storage, abi, router, build_receipt)

    # Reality Gate: everything below reads artifacts back from disk.
    eval_embeddings = embed(t["text"] for t in held_out)
    ood_embeddings = embed(t["text"] for t in ood)
    embed_p50, embed_p99 = measure_embed_latency_ms(embed, [t["text"] for t in held_out])
    eval_metas = [t["meta"] for t in held_out]
    labels = np.array([t["final_label"] for t in held_out])
    x_eval = build_inputs(eval_embeddings, eval_metas)
    x_ood = build_inputs(ood_embeddings, [[0] * META_COUNT] * len(ood))
    x_all = np.concatenate([x_eval, x_ood])
    n_eval = len(x_eval)

    loaded = {tag: load_kasc(path)[0] for tag, path, _ in ARTIFACTS}
    decisions = {tag: decide(x_all, t) for tag, t in loaded.items()}
    failures, receipt = [], dict(build_receipt)
    print(f"embedder: {EMBEDDER_NAME}  D={input_dim - META_COUNT}  single-query CPU p50 {embed_p50:.2f} ms "
          f"p99 {embed_p99:.2f} ms ({EMBEDDER_THREADS} threads, onnxruntime)")
    if embed_p50 > MAX_EMBED_LATENCY_MS:
        failures.append(f"embedder: p50 {embed_p50:.1f} ms > {MAX_EMBED_LATENCY_MS} ms budget")
    margins = [round(float(m), 2) for m in selection["margins"]]
    print(f"compile: {clean.sum()}/{len(traces)} traces with analytically recovered severity  "
          f"ridge lambda {ridge['penalty']:.3g}  margins {margins}  T {temperature:.2f}")
    print(f"compile leave-one-cluster-out: accuracy {pct(selection['accuracy'])} abstain {pct(selection['abstain'])} "
          f"critical {pct(selection['critical'])}")

    # Gate 1
    accuracy, abstain, critical = gate1_metrics(decisions["FP32"][:n_eval], labels)
    escalated = np.array([escalation_eligible(t["meta"]) for t in held_out])
    print(f"Gate 1  FP32 reloaded: accuracy {pct(accuracy)}  abstain {pct(abstain)}  critical {pct(critical)}  "
          f"({n_eval} held-out, {escalated.sum()} with an escalation-triggering meta)")
    failures += gate1_failures("Gate 1", decisions["FP32"][:n_eval], labels)
    for source in ("handcrafted", "composed"):
        subset = np.array([t["source"] == source for t in held_out])
        sub_acc, sub_abstain, sub_crit = gate1_metrics(decisions["FP32"][:n_eval][subset], labels[subset])
        print(f"        {source:11s} ({subset.sum()}): accuracy {pct(sub_acc)}  abstain {pct(sub_abstain)}  "
              f"critical {pct(sub_crit)}")
        receipt[f"heldout_accuracy_{source}"] = sub_acc
    receipt.update(heldout_accuracy=accuracy, heldout_abstain=abstain, critical_error=critical)

    # Gate 2
    ood_abstain = float(np.mean(decisions["FP32"][n_eval:] == ABSTAIN))
    print(f"Gate 2  OOD abstain: {pct(ood_abstain)} of {len(ood)} (router tau {loaded['FP32']['router_tau'][0]:.4f})")
    if ood_abstain < MIN_OOD_ABSTAIN:
        failures.append(f"Gate 2: OOD abstain {pct(ood_abstain)} < {pct(MIN_OOD_ABSTAIN)}")
    receipt["ood_abstain_recall"] = ood_abstain

    # Gate 3
    for tag in ("FP16", "INT8"):
        agreement = float(np.mean(decisions[tag] == decisions["FP32"]))
        tag_critical = gate1_metrics(decisions[tag][:n_eval], labels)[2]
        print(f"Gate 3  {tag} vs FP32: agreement {pct(agreement)} ({int(np.sum(decisions[tag] == decisions['FP32']))}"
              f"/{len(x_all)})  critical {pct(tag_critical)}")
        if agreement < MIN_PARITY:
            failures.append(f"Gate 3 {tag}: agreement {pct(agreement)}")
        if tag_critical >= MAX_CRITICAL:
            failures.append(f"Gate 3 {tag}: critical {pct(tag_critical)}")
        receipt[f"{tag.lower()}_agreement"] = agreement

    # Gate 4
    calibration = {}
    for tag, t in loaded.items():
        probabilities = label_probabilities(readout_scores(x_eval, t).astype(np.float64), eval_metas, temperature)
        calibration[tag] = nll_and_ece(probabilities, labels)
    for tag in ("FP32", "FP16", "INT8"):
        nll, ece = calibration[tag]
        delta = nll - calibration["FP32"][0]
        print(f"Gate 4  {tag}: NLL {nll:.4f}  ECE {ece:.4f}  dNLL vs FP32 {delta:+.5f}")
        if abs(delta) > MAX_DELTA_NLL:
            failures.append(f"Gate 4 {tag}: |dNLL| {abs(delta):.4f} > {MAX_DELTA_NLL}")
    receipt.update(nll=calibration["FP32"][0], ece=calibration["FP32"][1],
                   delta_nll_fp16=calibration["FP16"][0] - calibration["FP32"][0],
                   delta_nll_int8=calibration["INT8"][0] - calibration["FP32"][0])

    # Gate 5
    fp32 = loaded["FP32"]
    no_policy = {**fp32, **{k: v for k, v in build_circuit(ridge, selection["margins"], escalation=False).items()
                            if k.startswith(("w", "b"))}}
    shuffled = x_eval.copy()
    shuffled[:, :-META_COUNT] = x_eval[np.random.default_rng(ABLATION_SEED).permutation(n_eval), :-META_COUNT]
    no_gate = {**fp32, "router_tau": np.array([-np.inf], dtype=np.float32)}
    ablations = (
        ("(a) WSP escalation bypassed, escalation-eligible tickets", decide(x_eval[escalated], no_policy), labels[escalated], 1),
        ("(b) text embeddings shuffled", decide(shuffled, fp32), labels, 1),
        ("(c) Stage 2 gate disabled", decide(x_ood, no_gate), None, 2),
    )
    for name, ablated, ablation_labels, gate in ablations:
        if gate == 1:
            caught = gate1_failures("ablation", ablated, ablation_labels)
            accuracy_a, abstain_a, critical_a = gate1_metrics(ablated, ablation_labels)
            detail = f"accuracy {pct(accuracy_a)} abstain {pct(abstain_a)} critical {pct(critical_a)}"
        else:
            rate = float(np.mean(ablated == ABSTAIN))
            caught = rate < MIN_OOD_ABSTAIN
            detail = f"OOD abstain {pct(rate)}"
        print(f"Gate 5  {name}: {detail} -> {'Gate ' + str(gate) + ' FAILS as required' if caught else 'PASSES (vacuous!)'}")
        if not caught:
            failures.append(f"Gate 5 {name}: ablation still passes Gate {gate}")

    # Gate 6 inputs: Python reloaded-INT8 decisions are the parity reference for the Rust runner.
    export_eval_inputs(x_all, decisions["INT8"])
    print(f"Gate 6  exported {len(x_all)} inputs + Python INT8 decisions to {EVAL_INPUTS_PATH.name}")

    receipt.update(
        verifier_hash=verifier_hash(held_out), eval_inputs=len(x_all), embed_p50_ms=embed_p50,
        python_gates_1_to_5_passed=not failures, gate6="pending: kascd bench",
    )
    write_receipts(tensors, abi, router, receipt)
    sizes = "  ".join(f"{p.name} {p.stat().st_size} B" for _, p, _ in ARTIFACTS)
    print(f"artifacts: {sizes}")

    if failures:
        print("FAILED:\n  " + "\n  ".join(failures))
        sys.exit(1)
    print("Reality Gate (Python side): gates 1-5 passed; gate 6 is kascd bench")


def write_receipts(tensors, abi, router, receipt):
    """Rewrite every artifact with the final receipt; tensor bytes must not change.

    The receipt records every artifact's size, and writing it changes those sizes, so rewrite
    until the recorded sizes match the files on disk.
    """
    payloads = {path: payload_sha256(path) for _, path, _ in ARTIFACTS}
    for _ in range(RECEIPT_REWRITES):
        sizes = {tag: path.stat().st_size for tag, path, _ in ARTIFACTS}
        for _, path, storage in ARTIFACTS:
            save_kasc(path, tensors, storage, abi, router, {**receipt, "artifact_bytes": sizes})
            if payload_sha256(path) != payloads[path]:
                raise SystemExit(f"{path.name}: tensor payload changed while writing the receipt")
        if sizes == {tag: path.stat().st_size for tag, path, _ in ARTIFACTS}:
            return
    raise SystemExit(f"receipt sizes did not settle after {RECEIPT_REWRITES} rewrites")


def escalation_eligible(meta):
    """Meta alone triggers an SLA/tier override rule for at least one severity."""
    return any(policy.apply_policy(s, meta) != BASE_LABEL[s] for s in range(SEVERITY_COUNT))


if __name__ == "__main__":
    main()
