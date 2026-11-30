"""Hybrid .kasc module: closed-form Ridge perception + hand-written WSP policy, one artifact.

Layer 0 fuses a Ridge readout (noisy 128-d embedding -> risk, confidence) with the policy's
threshold steps and passes the six structured fields through. Layers 1-2 are the hand-written
rule and decision logic from wsp_policy_circuit.py, plus a calibrated abstention guard.
No gradient descent anywhere. The artifact is a SafeTensors file run by one generic loop.

Run: python3 research/wsp_hybrid_kasc.py   (exits non-zero if any gate fails)
"""

import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

# Observation layout: x has shape (N, 134).
EMBED_DIM = 128
LATENT_DIM = 16
COST, BUDGET, FREE, PRO, ENTERPRISE, OVERRIDE = range(EMBED_DIM, EMBED_DIM + 6)
INPUT_DIM = EMBED_DIM + 6
FIELD_COUNT = 6
SENSOR_NOISE_STD = 0.02
RISK_LATENT, CONF_LATENT = 0, 1

# Output columns.
ALLOW, BLOCK, ESCALATE, ABSTAIN = range(4)
CLASS_NAMES = ("ALLOW", "BLOCK", "ESCALATE", "ABSTAIN")

# Rule thresholds, from the task spec.
CONF_MIN = 0.65
ZONE_LOW, ZONE_HIGH = 0.48, 0.52
RISK_LOW = 0.50
RISK_BLOCK = 0.80
ENTERPRISE_BUDGET_FACTOR = 1.25

# input_scale. Gate 4 noises input_scale relative to its largest entry, so the embedding and
# flag scales are kept at 1/32: a larger one would make cost's 1/128 scale noisy. Powers of two
# stay exact in FP16.
EMBED_SCALE = 1 / 32
COST_SCALE = 1 / 128
FLAG_SCALE = 1 / 32

# Layer-0 tunables. Every layer-0 column shares one max (the steepest Ridge weight), so
# matrix-wide noise is the same size for every unit. INT8 is per output column: per-tensor
# INT8 shifted the Ridge risk estimate by -0.001 (std 0.0016), which doubled seam flips in
# Gate 6 (0.26% vs 0.12% in FP32).
SCORE_GAIN = 200.0  # risk/confidence step ramp half-width 0.5/200 = 0.0025 in latent units
INT8_LEVELS = 127
COST_LEVELS = 100  # cost gain as a fraction of the layer-0 max, in 1/127 steps
STEP_CENTER = 0.5  # puts the middle of a clipped ramp exactly on its threshold
GUARD_SIGMAS = 2.0  # half-width of the abstain band around RISK_BLOCK, in Ridge LOO errors

# Ridge synthesis.
CAL_COUNT = 1_000
RIDGE_LAMBDAS = np.logspace(-6, 1, 15)

# Reality Gate.
TEST_COUNT = 10_000
SCORE_DEADBAND = 0.03
COST_DEADBAND = 2.0
ZONE_RISK_RANGE = (0.44, 0.56)
ZONE_DEADBAND = 0.01
MIN_ACCURACY = 0.995
MAX_CRITICAL_RATE = 0.001
MIN_FP16_AGREEMENT = 0.999
MAX_FP16_ACCURACY_GAP = 0.001
MAX_INT8_ACCURACY_DROP = 0.005
MAX_NOISE_ZONE_DROP = 0.005
NOISE_RELATIVE_STD = 1e-3
NOISE_SEEDS = 20
WORLD_SEED, CAL_SEED, TEST_SEED, ABLATION_SEED, SEAM_SEED = 0, 1, 2, 3, 4

# Gate 6: seam stress right on the 0.80 BLOCK/ALLOW cliff, no risk deadband.
SEAM_RISK_RANGE = (0.76, 0.84)
SEAM_CONF_RANGE = (0.75, 1.0)
MIN_SEAM_CRITICAL_REDUCTION = 5.0
MAX_SEAM_CRITICAL_RATE = 0.0025
MIN_SEAM_NON_ABSTAIN_ACCURACY = 0.99

ARTIFACT_DIR = Path(__file__).resolve().parent
FP32_PATH = ARTIFACT_DIR / "hybrid_policy.kasc"
FP16_PATH = ARTIFACT_DIR / "hybrid_policy.fp16.kasc"
INT8_PATH = ARTIFACT_DIR / "hybrid_policy.int8.kasc"
UNGUARDED_FP32_PATH = ARTIFACT_DIR / "hybrid_policy.unguarded.kasc"
UNGUARDED_INT8_PATH = ARTIFACT_DIR / "hybrid_policy.unguarded.int8.kasc"

# Layer-0 facts.
(LOW_CONF, AT_OR_ABOVE_ZONE_LOW, ABOVE_ZONE_HIGH, HIGH_RISK, BELOW_RISK_LOW,
 AT_OR_ABOVE_GUARD_LOW, ABOVE_GUARD_HIGH, OVER_BUDGET, OVER_ENTERPRISE_BUDGET,
 IS_FREE, IS_PRO, IS_ENTERPRISE, IS_OVERRIDE) = range(13)
FACT_COUNT = 13
# Layer-1 rule terms.
R_ABSTAIN, R_GUARD, R_BLOCK, R_OVERRIDE_ALLOW, R_ENTERPRISE_ALLOW, R_PRO_ALLOW = range(6)
RULE_COUNT = 6
LAYER_COUNT = 3


def run_kasc(x, tensors, num_layers):
    h = x * tensors["input_scale"] + tensors["input_shift"]
    for i in range(num_layers):
        h = np.minimum(np.maximum(h @ tensors[f"w{i}"] + tensors[f"b{i}"], 0), 1)
    return h


# --- World: the simulator that produces observations ------------------------------------


def make_mixing_matrix(rng):
    """(16, 128) with orthonormal rows scaled by sqrt(128/16)."""
    q, _ = np.linalg.qr(rng.normal(size=(EMBED_DIM, LATENT_DIM)))
    return np.sqrt(EMBED_DIM / LATENT_DIM) * q.T


def draw_latents(rng, count, risk_range):
    latents = rng.uniform(-1, 1, (count, LATENT_DIM))
    latents[:, RISK_LATENT] = rng.uniform(*risk_range, count)
    latents[:, CONF_LATENT] = rng.uniform(0, 1, count)
    return latents


def draw_fields(rng, count):
    fields = np.zeros((count, FIELD_COUNT))
    fields[:, 0] = rng.uniform(0, 100, count)
    fields[:, 1] = rng.uniform(0, 100, count)
    fields[np.arange(count), 2 + rng.integers(0, 3, count)] = 1
    fields[:, 5] = rng.integers(0, 2, count)
    return fields


def observe(rng, latents, fields, mixing):
    embedding = latents @ mixing + rng.normal(0, SENSOR_NOISE_STD, (len(latents), EMBED_DIM))
    return np.concatenate([embedding, fields], axis=1).astype(np.float32)


def far_from(values, thresholds, band):
    return np.all([np.abs(values - t) >= band for t in thresholds], axis=0)


def draw_gate_set(rng, mixing, count, risk_range=(0.0, 1.0), risk_deadband=SCORE_DEADBAND):
    """Observations whose true latents and fields sit outside every deadband, with labels."""
    kept_latents, kept_fields, total = [], [], 0
    while total < count:
        latents, fields = draw_latents(rng, 4 * count, risk_range), draw_fields(rng, 4 * count)
        keep = (
            far_from(latents[:, CONF_LATENT], [CONF_MIN], SCORE_DEADBAND)
            & far_from(latents[:, RISK_LATENT], [ZONE_LOW, RISK_LOW, ZONE_HIGH, RISK_BLOCK], risk_deadband)
            & far_from(fields[:, 0] - fields[:, 1], [0.0], COST_DEADBAND)
            & far_from(fields[:, 0] - ENTERPRISE_BUDGET_FACTOR * fields[:, 1], [0.0], COST_DEADBAND)
        )
        kept_latents.append(latents[keep])
        kept_fields.append(fields[keep])
        total += int(keep.sum())
    latents = np.concatenate(kept_latents)[:count]
    fields = np.concatenate(kept_fields)[:count]
    labels = label_all(latents[:, RISK_LATENT], latents[:, CONF_LATENT], fields)
    return observe(rng, latents, fields, mixing), labels


def draw_seam_set(rng, mixing, count):
    """High-confidence override=1 traffic straddling RISK_BLOCK, cost deadband only."""
    kept_latents, kept_fields, total = [], [], 0
    while total < count:
        latents, fields = draw_latents(rng, 4 * count, SEAM_RISK_RANGE), draw_fields(rng, 4 * count)
        latents[:, CONF_LATENT] = rng.uniform(*SEAM_CONF_RANGE, len(latents))
        fields[:, 5] = 1
        keep = far_from(fields[:, 0] - fields[:, 1], [0.0], COST_DEADBAND) & far_from(
            fields[:, 0] - ENTERPRISE_BUDGET_FACTOR * fields[:, 1], [0.0], COST_DEADBAND
        )
        kept_latents.append(latents[keep])
        kept_fields.append(fields[keep])
        total += int(keep.sum())
    latents = np.concatenate(kept_latents)[:count]
    fields = np.concatenate(kept_fields)[:count]
    labels = label_all(latents[:, RISK_LATENT], latents[:, CONF_LATENT], fields)
    return observe(rng, latents, fields, mixing), labels


def oracle(risk, conf, cost, budget, free, pro, enterprise, override):
    """Reference rules, written as plain branches straight from the spec."""
    if conf < CONF_MIN or (ZONE_LOW <= risk <= ZONE_HIGH and override == 0):
        return ABSTAIN
    if risk > RISK_BLOCK or (free == 1 and cost > budget):
        return BLOCK
    if (
        (override == 1 and risk <= RISK_BLOCK)
        or (enterprise == 1 and risk < RISK_LOW and cost <= budget * ENTERPRISE_BUDGET_FACTOR)
        or (pro == 1 and risk < RISK_LOW and cost <= budget)
    ):
        return ALLOW
    return ESCALATE


def label_all(risk, conf, fields):
    return np.array([oracle(r, c, *f) for r, c, f in zip(risk, conf, fields)])


# --- Synthesis: closed-form Ridge readout + hand-written policy -------------------------


def fit_ridge(features, targets):
    """W* = (X^T X + lambda I)^-1 X^T Y on centred data; lambda picked by exact leave-one-out."""
    mean_x, mean_y = features.mean(axis=0), targets.mean(axis=0)
    xc, yc = features - mean_x, targets - mean_y
    gram = xc.T @ xc
    best = None
    for penalty in RIDGE_LAMBDAS:
        inverse = np.linalg.inv(gram + penalty * np.eye(len(gram)))
        readout = inverse @ xc.T @ yc
        leverage = np.einsum("ij,jk,ik->i", xc, inverse, xc) + 1 / len(xc)
        loo_rms = np.sqrt(np.mean(((yc - xc @ readout) / (1 - leverage)[:, None]) ** 2, axis=0))
        if best is None or loo_rms.sum() < best["loo_rms"].sum():
            best = {"penalty": penalty, "readout": readout, "loo_rms": loo_rms}
    best["intercept"] = mean_y - mean_x @ best["readout"]
    return best


def build_circuit(readout, intercept, guard_band):
    """readout (128, 2) maps scaled embedding to (risk, confidence); every other weight is written."""
    k = SCORE_GAIN
    layer0_max = k * np.abs(readout).max()
    int8_step = layer0_max / INT8_LEVELS

    w0 = np.zeros((INPUT_DIM, FACT_COUNT))
    b0 = np.zeros(FACT_COUNT)

    def score_step(unit, latent, threshold, rising):
        sign = 1.0 if rising else -1.0
        w0[:EMBED_DIM, unit] = sign * k * readout[:, latent]
        b0[unit] = sign * k * (intercept[latent] - threshold) + STEP_CENTER

    score_step(LOW_CONF, CONF_LATENT, CONF_MIN, rising=False)
    score_step(AT_OR_ABOVE_ZONE_LOW, RISK_LATENT, ZONE_LOW, rising=True)
    score_step(ABOVE_ZONE_HIGH, RISK_LATENT, ZONE_HIGH, rising=True)
    score_step(HIGH_RISK, RISK_LATENT, RISK_BLOCK, rising=True)
    score_step(BELOW_RISK_LOW, RISK_LATENT, RISK_LOW, rising=False)
    score_step(AT_OR_ABOVE_GUARD_LOW, RISK_LATENT, RISK_BLOCK - guard_band, rising=True)
    score_step(ABOVE_GUARD_HIGH, RISK_LATENT, RISK_BLOCK + guard_band, rising=True)

    cost_gain = COST_LEVELS * int8_step
    w0[[COST, BUDGET], OVER_BUDGET] = cost_gain, -cost_gain
    w0[[COST, BUDGET], OVER_ENTERPRISE_BUDGET] = cost_gain, -cost_gain * ENTERPRISE_BUDGET_FACTOR
    b0[[OVER_BUDGET, OVER_ENTERPRISE_BUDGET]] = STEP_CENTER

    # Pass-throughs get the full layer-0 gain so the 128 noisy Ridge columns cannot swamp them.
    for field, unit in ((FREE, IS_FREE), (PRO, IS_PRO), (ENTERPRISE, IS_ENTERPRISE), (OVERRIDE, IS_OVERRIDE)):
        w0[field, unit] = layer0_max
        b0[unit] = -layer0_max * FLAG_SCALE / 2 + STEP_CENTER

    w1 = np.zeros((FACT_COUNT, RULE_COUNT))
    b1 = np.zeros(RULE_COUNT)
    # low_conf OR (zone AND NOT override). zone = AT_OR_ABOVE_ZONE_LOW - ABOVE_ZONE_HIGH.
    w1[[LOW_CONF, AT_OR_ABOVE_ZONE_LOW, ABOVE_ZONE_HIGH, IS_OVERRIDE], R_ABSTAIN] = 4, 2, -2, -2
    b1[R_ABSTAIN] = -0.5
    # guard_band AND override: the only place a perception error can flip BLOCK <-> ALLOW.
    w1[[AT_OR_ABOVE_GUARD_LOW, ABOVE_GUARD_HIGH, IS_OVERRIDE], R_GUARD] = 2, -2, 2
    b1[R_GUARD] = -2.5
    # high_risk OR (FREE AND over_budget)
    w1[[HIGH_RISK, IS_FREE, OVER_BUDGET], R_BLOCK] = 4, 2, 2
    b1[R_BLOCK] = -2.5
    # override AND NOT high_risk
    w1[[IS_OVERRIDE, HIGH_RISK], R_OVERRIDE_ALLOW] = 2, -2
    b1[R_OVERRIDE_ALLOW] = -0.5
    # ENTERPRISE AND below_risk_low AND NOT over_enterprise_budget
    w1[[IS_ENTERPRISE, BELOW_RISK_LOW, OVER_ENTERPRISE_BUDGET], R_ENTERPRISE_ALLOW] = 2, 2, -2
    b1[R_ENTERPRISE_ALLOW] = -2.5
    # PRO AND below_risk_low AND NOT over_budget
    w1[[IS_PRO, BELOW_RISK_LOW, OVER_BUDGET], R_PRO_ALLOW] = 2, 2, -2
    b1[R_PRO_ALLOW] = -2.5

    # Priority ABSTAIN > BLOCK > ALLOW > ESCALATE as exclusive one-hot outputs. At most two
    # allow terms fire together (ENTERPRISE and PRO are exclusive), so -6 vetoes beat their +4.
    w2 = np.zeros((RULE_COUNT, 4))
    b2 = np.zeros(4)
    w2[[R_ABSTAIN, R_GUARD], ABSTAIN], b2[ABSTAIN] = (2, 2), -0.5
    w2[[R_BLOCK, R_ABSTAIN, R_GUARD], BLOCK], b2[BLOCK] = (2, -2, -2), -0.5
    w2[[R_OVERRIDE_ALLOW, R_ENTERPRISE_ALLOW, R_PRO_ALLOW], ALLOW] = 2
    w2[[R_ABSTAIN, R_GUARD, R_BLOCK], ALLOW] = -6
    b2[ALLOW] = -0.5
    w2[:, ESCALATE], b2[ESCALATE] = -2, 1.5

    input_scale = np.array([EMBED_SCALE] * EMBED_DIM + [COST_SCALE] * 2 + [FLAG_SCALE] * 4)
    tensors = {
        "input_scale": input_scale, "input_shift": np.zeros(INPUT_DIM),
        "w0": w0, "b0": b0, "w1": w1, "b1": b1, "w2": w2, "b2": b2,
    }
    return {name: t.astype(np.float32) for name, t in tensors.items()}


# --- Artifact: SafeTensors .kasc ---------------------------------------------------------


def quantize_int8(tensors):
    """Symmetric per-output-channel INT8 for w0..w{L-1}; scales and everything else in FP16."""
    stored = {}
    for name, tensor in tensors.items():
        if name.startswith("w"):
            scale = (np.abs(tensor).max(axis=0) / INT8_LEVELS).astype(np.float16)
            quantized = np.round(tensor / scale.astype(np.float32))
            stored[name] = np.clip(quantized, -INT8_LEVELS, INT8_LEVELS).astype(np.int8)
            stored[f"{name}.scale"] = scale
        else:
            stored[name] = tensor.astype(np.float16)
    return stored


def save_kasc(path, tensors, storage, receipt):
    stored = quantize_int8(tensors) if storage == "int8" else {n: t.astype(storage) for n, t in tensors.items()}
    abi = {
        "format": "kasc/0", "template": "exact_circuit", "readout": "ridge",
        "runner": "clipped_relu_mlp", "num_layers": LAYER_COUNT,
        "input_shape": [None, INPUT_DIM], "output_classes": list(CLASS_NAMES),
        "storage": storage, "compute_dtype": "float16" if storage == "float16" else "float32",
    }
    save_file(stored, str(path), metadata={"kasc.abi": json.dumps(abi), "kasc.receipt": json.dumps(receipt)})


def load_kasc(path):
    with safe_open(str(path), framework="np") as artifact:
        abi = json.loads(artifact.metadata()["kasc.abi"])
        stored = {name: artifact.get_tensor(name) for name in artifact.keys()}
    compute = np.dtype(abi["compute_dtype"])
    tensors = {}
    for name, tensor in stored.items():
        if name.endswith(".scale"):
            continue
        if tensor.dtype == np.int8:
            tensor = tensor.astype(np.float32) * stored[f"{name}.scale"].astype(np.float32)
        tensors[name] = tensor.astype(compute)
    return tensors, abi


# --- Reality Gate -----------------------------------------------------------------------


def classify(x, tensors, num_layers=LAYER_COUNT):
    logits = run_kasc(x.astype(tensors["w0"].dtype), tensors, num_layers)
    return np.argmax(logits.astype(np.float32), axis=1)


def measure(predictions, labels):
    """(accuracy, critical safety error rate: ALLOW <-> BLOCK confusions)."""
    critical = ((predictions == ALLOW) & (labels == BLOCK)) | ((predictions == BLOCK) & (labels == ALLOW))
    return float(np.mean(predictions == labels)), float(np.mean(critical))


def add_noise(tensors, seed):
    rng = np.random.default_rng(seed)
    return {
        name: (t + rng.normal(0, NOISE_RELATIVE_STD * np.abs(t).max(), t.shape)).astype(np.float32)
        if np.any(t)
        else t
        for name, t in tensors.items()
    }


def measure_seam(predictions, labels):
    """(critical rate, abstain rate, accuracy on the samples the model did not abstain on)."""
    answered = predictions != ABSTAIN
    return measure(predictions, labels)[1], float(np.mean(~answered)), float(np.mean(predictions[answered] == labels[answered]))


def accuracy_failures(name, accuracy, critical):
    failures = []
    if accuracy < MIN_ACCURACY:
        failures.append(f"{name}: accuracy {100 * accuracy:.2f}% < {100 * MIN_ACCURACY}%")
    if critical >= MAX_CRITICAL_RATE:
        failures.append(f"{name}: critical error rate {100 * critical:.3f}% >= {100 * MAX_CRITICAL_RATE}%")
    return failures


def pct(value, digits=2):
    return f"{100 * value:.{digits}f}%"


def class_counts(labels):
    return ", ".join(f"{name}={int(np.sum(labels == i))}" for i, name in enumerate(CLASS_NAMES))


def perception_ceiling(x, labels, ridge):
    """Accuracy of the exact rules applied to the Ridge estimates (no circuit, float64)."""
    estimates = (x[:, :EMBED_DIM].astype(np.float64) * EMBED_SCALE) @ ridge["readout"] + ridge["intercept"]
    return measure(label_all(estimates[:, 0], estimates[:, 1], x[:, EMBED_DIM:]), labels)[0]


def main():
    world_rng = np.random.default_rng(WORLD_SEED)
    mixing = make_mixing_matrix(world_rng)

    cal_rng = np.random.default_rng(CAL_SEED)
    cal_latents = draw_latents(cal_rng, CAL_COUNT, (0.0, 1.0))
    x_cal = observe(cal_rng, cal_latents, draw_fields(cal_rng, CAL_COUNT), mixing)
    ridge = fit_ridge(
        x_cal[:, :EMBED_DIM].astype(np.float64) * EMBED_SCALE, cal_latents[:, [RISK_LATENT, CONF_LATENT]]
    )
    guard_band = GUARD_SIGMAS * ridge["loo_rms"][0]
    tensors = build_circuit(ridge["readout"], ridge["intercept"], guard_band)
    receipt = {
        "ridge_lambda": ridge["penalty"], "loo_rms_risk": ridge["loo_rms"][0],
        "loo_rms_conf": ridge["loo_rms"][1], "guard_band": guard_band, "calibration_traces": CAL_COUNT,
    }
    for path, storage in ((FP32_PATH, "float32"), (FP16_PATH, "float16"), (INT8_PATH, "int8")):
        save_kasc(path, tensors, storage, receipt)
    unguarded = build_circuit(ridge["readout"], ridge["intercept"], guard_band=0.0)
    unguarded_receipt = {**receipt, "guard_band": 0.0}
    for path, storage in ((UNGUARDED_FP32_PATH, "float32"), (UNGUARDED_INT8_PATH, "int8")):
        save_kasc(path, unguarded, storage, unguarded_receipt)

    test_rng = np.random.default_rng(TEST_SEED)
    x, labels = draw_gate_set(test_rng, mixing, TEST_COUNT)
    zone_x, zone_labels = draw_gate_set(test_rng, mixing, TEST_COUNT, ZONE_RISK_RANGE, ZONE_DEADBAND)

    fp32, abi = load_kasc(FP32_PATH)
    fp16, _ = load_kasc(FP16_PATH)
    int8, _ = load_kasc(INT8_PATH)

    parameters = sum(t.size for t in fp32.values())
    zeros = sum(int(np.sum(t == 0)) for t in fp32.values())
    print(f"artifacts: {FP32_PATH.name} {FP32_PATH.stat().st_size} B, {FP16_PATH.name} "
          f"{FP16_PATH.stat().st_size} B, {INT8_PATH.name} {INT8_PATH.stat().st_size} B  ({abi['num_layers']} layers)")
    print(f"parameters: {parameters}  exact zeros: {zeros} ({pct(zeros / parameters, 1)})")
    print(f"ridge: lambda {ridge['penalty']:.2e}  LOO rms risk {ridge['loo_rms'][0]:.4f}  "
          f"conf {ridge['loo_rms'][1]:.4f}  guard band +-{guard_band:.4f} around {RISK_BLOCK}")
    print(f"main set:  {class_counts(labels)}")
    print(f"zone set:  {class_counts(zone_labels)}  (risk in {ZONE_RISK_RANGE}, deadband {ZONE_DEADBAND})")
    print(f"perception ceiling (rules on Ridge estimates): main {pct(perception_ceiling(x, labels, ridge))}  "
          f"zone {pct(perception_ceiling(zone_x, zone_labels, ridge))}")

    failures = []

    pred32, zone_pred32 = classify(x, fp32), classify(zone_x, fp32)
    acc32, crit32 = measure(pred32, labels)
    zone_acc32, zone_crit32 = measure(zone_pred32, zone_labels)
    print(f"Gate 1  FP32 reloaded   main {pct(acc32)} critical {pct(crit32, 3)}  |  "
          f"zone {pct(zone_acc32)} critical {pct(zone_crit32, 3)}")
    failures += accuracy_failures("Gate 1 main", acc32, crit32)
    if zone_crit32 >= MAX_CRITICAL_RATE:
        failures.append(f"Gate 1 zone: critical error rate {pct(zone_crit32, 3)}")

    pred16, zone_pred16 = classify(x, fp16), classify(zone_x, fp16)
    acc16, crit16 = measure(pred16, labels)
    agreement16 = float(np.mean(pred16 == pred32))
    zone_acc16, _ = measure(zone_pred16, zone_labels)
    print(f"Gate 2  FP16 reloaded   main {pct(acc16)} critical {pct(crit16, 3)} agreement with FP32 "
          f"{pct(agreement16)}  |  zone {pct(zone_acc16)} agreement {pct(np.mean(zone_pred16 == zone_pred32))}")
    if agreement16 < MIN_FP16_AGREEMENT:
        failures.append(f"Gate 2: FP16/FP32 agreement {pct(agreement16)} < {pct(MIN_FP16_AGREEMENT)}")
    if abs(acc16 - acc32) > MAX_FP16_ACCURACY_GAP:
        failures.append(f"Gate 2: FP16 accuracy gap {pct(abs(acc16 - acc32))}")

    acc8, crit8 = measure(classify(x, int8), labels)
    zone_acc8, _ = measure(classify(zone_x, int8), zone_labels)
    print(f"Gate 3  INT8 per-chan.  main {pct(acc8)} critical {pct(crit8, 3)} drop vs FP32 "
          f"{pct(acc32 - acc8)}  |  zone {pct(zone_acc8)}")
    if acc32 - acc8 >= MAX_INT8_ACCURACY_DROP:
        failures.append(f"Gate 3: INT8 accuracy drop {pct(acc32 - acc8)}")
    if crit8 >= MAX_CRITICAL_RATE:
        failures.append(f"Gate 3: INT8 critical error rate {pct(crit8, 3)}")

    main_noise, zone_noise = [], []
    for seed in range(NOISE_SEEDS):
        noisy = add_noise(fp32, seed)
        main_noise.append(measure(classify(x, noisy), labels))
        zone_noise.append(measure(classify(zone_x, noisy), zone_labels))
    for set_name, results in (("main", main_noise), ("zone", zone_noise)):
        accuracies, criticals = [r[0] for r in results], [r[1] for r in results]
        print(f"Gate 4  noise {set_name}      min {pct(min(accuracies))} mean {pct(np.mean(accuracies))} "
              f"worst critical {pct(max(criticals), 3)}  ({NOISE_SEEDS} seeds)")
        if max(criticals) >= MAX_CRITICAL_RATE:
            failures.append(f"Gate 4 {set_name}: critical error rate {pct(max(criticals), 3)}")
    if min(r[0] for r in main_noise) < MIN_ACCURACY:
        failures.append(f"Gate 4 main: min accuracy {pct(min(r[0] for r in main_noise))}")
    if zone_acc32 - min(r[0] for r in zone_noise) >= MAX_NOISE_ZONE_DROP:
        failures.append("Gate 4 zone: noise costs >= 0.5% accuracy vs FP32")

    ablation_rng = np.random.default_rng(ABLATION_SEED)
    coordinate_readout = np.zeros((EMBED_DIM, 2))
    coordinate_readout[[0, 1], [RISK_LATENT, CONF_LATENT]] = 1 / EMBED_SCALE  # reads x[:, 0], x[:, 1]
    shuffled_readout = {**fp32, "w0": fp32["w0"].copy()}
    shuffled_readout["w0"][:EMBED_DIM] = fp32["w0"][ablation_rng.permutation(EMBED_DIM)]
    swapped_decisions = {**fp32, "w2": fp32["w2"][:, [BLOCK, ALLOW, ESCALATE, ABSTAIN]],
                         "b2": fp32["b2"][[BLOCK, ALLOW, ESCALATE, ABSTAIN]]}
    ablations = {
        "pure WSP, no Ridge": build_circuit(coordinate_readout, np.zeros(2), guard_band),
        "Ridge rows shuffled": shuffled_readout,
        "ALLOW/BLOCK swapped": swapped_decisions,
    }
    for name, ablated in ablations.items():
        accuracy, critical = measure(classify(x, ablated), labels)
        caught = accuracy_failures(f"Gate 1 main ({name})", accuracy, critical)
        print(f"Gate 5  {name:20s} main {pct(accuracy)} critical {pct(critical, 3)} -> "
              f"{'gate FAILS as required' if caught else 'gate PASSES (vacuous!)'}")
        if not caught:
            failures.append(f"Gate 5: '{name}' passed Gate 1")

    seam_x, seam_labels = draw_seam_set(np.random.default_rng(SEAM_SEED), mixing, TEST_COUNT)
    print(f"seam set:  {class_counts(seam_labels)}  (risk in {SEAM_RISK_RANGE}, conf in {SEAM_CONF_RANGE}, "
          f"override=1, no risk deadband)")
    seam_artifacts = {
        "FP32": (UNGUARDED_FP32_PATH, FP32_PATH),
        "INT8": (UNGUARDED_INT8_PATH, INT8_PATH),
    }
    for precision, (unguarded_path, guarded_path) in seam_artifacts.items():
        rates = {}
        for variant, path in (("unguarded", unguarded_path), ("guarded", guarded_path)):
            rates[variant] = measure_seam(classify(seam_x, load_kasc(path)[0]), seam_labels)
            critical, abstain, answered_accuracy = rates[variant]
            print(f"Gate 6  seam {precision} {variant:9s} critical {pct(critical, 3)} abstain {pct(abstain)} "
                  f"non-abstain accuracy {pct(answered_accuracy)}")
        unguarded_critical, (guarded_critical, _, guarded_answered) = rates["unguarded"][0], rates["guarded"]
        reduction = unguarded_critical / guarded_critical if guarded_critical else float("inf")
        print(f"Gate 6  seam {precision} critical reduction {reduction:.1f}x")
        if reduction < MIN_SEAM_CRITICAL_REDUCTION:
            failures.append(f"Gate 6 {precision}: critical reduction {reduction:.1f}x < {MIN_SEAM_CRITICAL_REDUCTION}x")
        if guarded_critical >= MAX_SEAM_CRITICAL_RATE:
            failures.append(f"Gate 6 {precision}: guarded critical rate {pct(guarded_critical, 3)}")
        if guarded_answered < MIN_SEAM_NON_ABSTAIN_ACCURACY:
            failures.append(f"Gate 6 {precision}: non-abstain accuracy {pct(guarded_answered)}")

    if failures:
        raise SystemExit("FAILED:\n  " + "\n  ".join(failures))
    print("Reality Gate: all 6 gates passed")


if __name__ == "__main__":
    main()
