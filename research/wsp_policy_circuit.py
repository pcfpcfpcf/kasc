"""Hand-written threshold circuit for a 4-way policy rule, checked by a Reality Gate.

Weight-space programming: build() derives every tensor analytically; nothing is trained.
forward() uses only matmul, add and clipped ReLU, over a fixed graph with no branches.

Run: python3 research/wsp_policy_circuit.py   (exits non-zero if any gate fails)
"""

import numpy as np

# Input columns of x, shape (N, 8).
RISK, CONF, COST, BUDGET, FREE, PRO, ENTERPRISE, OVERRIDE = range(8)

# Output columns of the logits, shape (N, 4).
ALLOW, BLOCK, ESCALATE, ABSTAIN = range(4)
CLASS_NAMES = ("ALLOW", "BLOCK", "ESCALATE", "ABSTAIN")

# Rule thresholds, from the task spec.
CONF_MIN = 0.65
ZONE_LOW, ZONE_HIGH = 0.48, 0.52
RISK_LOW = 0.50
RISK_BLOCK = 0.80
ENTERPRISE_BUDGET_FACTOR = 1.25

# Circuit tunables. Every logic unit is clip(2*sum - offset) with pre-activations at
# +-0.5 or beyond, so each layer re-saturates to exact 0/1 and absorbs upstream noise.
SCORE_GAIN = 200.0  # risk/confidence step: ramp half-width 0.5/200 = 0.0025
COST_GAIN = 4.0  # cost-vs-budget step: ramp half-width 0.125 cost units
STEP_CENTER = 0.5  # puts the middle of a clipped ramp exactly on its threshold

# Reality Gate settings.
SAMPLE_COUNT = 10_000
SCORE_DEADBAND = 0.02  # on the [0, 1] scores
COST_DEADBAND = SCORE_DEADBAND * 100.0  # the same fraction of the [0, 100] cost range
ZONE_DEADBAND = 0.005  # narrower band so the ambiguous risk zone gets sampled at all
ZONE_RISK_RANGE = (0.46, 0.54)
NOISE_RELATIVE_STD = 1e-3
NOISE_SEEDS = 20
NOISE_MIN_ACCURACY = 0.995
DATA_SEED = 0

# Layer-1 score features (inputs: risk, confidence).
LOW_CONF, AT_OR_ABOVE_ZONE_LOW, ABOVE_ZONE_HIGH, HIGH_RISK, BELOW_RISK_LOW = range(5)
# Layer-1 cost features (inputs: cost, budget).
OVER_BUDGET, OVER_ENTERPRISE_BUDGET = range(2)
# Layer-2 input: scores (5) + costs (2) + raw flags FREE, PRO, ENTERPRISE, OVERRIDE (4).
F_OVER_BUDGET, F_OVER_ENTERPRISE_BUDGET = 5 + OVER_BUDGET, 5 + OVER_ENTERPRISE_BUDGET
F_FREE, F_PRO, F_ENTERPRISE, F_OVERRIDE = 7, 8, 9, 10
FACT_COUNT = 11
# Layer-2 rule terms.
R_ABSTAIN, R_BLOCK, R_OVERRIDE_ALLOW, R_ENTERPRISE_ALLOW, R_PRO_ALLOW = range(5)
RULE_COUNT = 5


def clipped_relu(z):
    return np.minimum(np.maximum(z, 0), 1)


def forward(x, weights):
    """Logits (N, 4), one-hot outside the deadbands. Column slices are fixed wiring."""
    scores = clipped_relu(x[:, RISK : CONF + 1] @ weights["score_w"] + weights["score_b"])
    costs = clipped_relu(x[:, COST : BUDGET + 1] @ weights["cost_w"] + weights["cost_b"])
    facts = np.concatenate([scores, costs, x[:, FREE:]], axis=1)
    rules = clipped_relu(facts @ weights["rule_w"] + weights["rule_b"])
    return clipped_relu(rules @ weights["decision_w"] + weights["decision_b"])


def build():
    """Write every weight by hand. Steps: rising = k*(z - t) + 0.5, falling = -k*(z - t) + 0.5."""
    k = SCORE_GAIN
    score_w = np.zeros((2, 5), np.float32)  # rows: risk, confidence
    score_b = np.zeros(5, np.float32)
    score_w[1, LOW_CONF], score_b[LOW_CONF] = -k, k * CONF_MIN + STEP_CENTER
    score_w[0, AT_OR_ABOVE_ZONE_LOW], score_b[AT_OR_ABOVE_ZONE_LOW] = k, -k * ZONE_LOW + STEP_CENTER
    score_w[0, ABOVE_ZONE_HIGH], score_b[ABOVE_ZONE_HIGH] = k, -k * ZONE_HIGH + STEP_CENTER
    score_w[0, HIGH_RISK], score_b[HIGH_RISK] = k, -k * RISK_BLOCK + STEP_CENTER
    score_w[0, BELOW_RISK_LOW], score_b[BELOW_RISK_LOW] = -k, k * RISK_LOW + STEP_CENTER

    g = COST_GAIN
    cost_w = np.zeros((2, 2), np.float32)  # rows: cost, budget
    cost_b = np.full(2, STEP_CENTER, np.float32)
    cost_w[:, OVER_BUDGET] = g, -g
    cost_w[:, OVER_ENTERPRISE_BUDGET] = g, -g * ENTERPRISE_BUDGET_FACTOR

    # zone = AT_OR_ABOVE_ZONE_LOW - ABOVE_ZONE_HIGH is 1 exactly inside [0.48, 0.52].
    rule_w = np.zeros((FACT_COUNT, RULE_COUNT), np.float32)
    rule_b = np.zeros(RULE_COUNT, np.float32)
    # low_conf OR (zone AND NOT override): the OR input gets weight 4 so it alone clears 0.5.
    rule_w[LOW_CONF, R_ABSTAIN] = 4
    rule_w[AT_OR_ABOVE_ZONE_LOW, R_ABSTAIN] = 2
    rule_w[ABOVE_ZONE_HIGH, R_ABSTAIN] = -2
    rule_w[F_OVERRIDE, R_ABSTAIN] = -2
    rule_b[R_ABSTAIN] = -0.5
    # high_risk OR (FREE AND over_budget)
    rule_w[HIGH_RISK, R_BLOCK] = 4
    rule_w[F_FREE, R_BLOCK] = 2
    rule_w[F_OVER_BUDGET, R_BLOCK] = 2
    rule_b[R_BLOCK] = -2.5
    # override AND NOT high_risk
    rule_w[F_OVERRIDE, R_OVERRIDE_ALLOW] = 2
    rule_w[HIGH_RISK, R_OVERRIDE_ALLOW] = -2
    rule_b[R_OVERRIDE_ALLOW] = -0.5
    # ENTERPRISE AND below_risk_low AND NOT over_enterprise_budget
    rule_w[F_ENTERPRISE, R_ENTERPRISE_ALLOW] = 2
    rule_w[BELOW_RISK_LOW, R_ENTERPRISE_ALLOW] = 2
    rule_w[F_OVER_ENTERPRISE_BUDGET, R_ENTERPRISE_ALLOW] = -2
    rule_b[R_ENTERPRISE_ALLOW] = -2.5
    # PRO AND below_risk_low AND NOT over_budget
    rule_w[F_PRO, R_PRO_ALLOW] = 2
    rule_w[BELOW_RISK_LOW, R_PRO_ALLOW] = 2
    rule_w[F_OVER_BUDGET, R_PRO_ALLOW] = -2
    rule_b[R_PRO_ALLOW] = -2.5

    # Priority ABSTAIN > BLOCK > ALLOW > ESCALATE, as mutually exclusive one-hot outputs.
    # At most two allow terms fire together (ENTERPRISE and PRO are exclusive), so the
    # -6 vetoes always beat the +4 they can sum to.
    decision_w = np.zeros((RULE_COUNT, 4), np.float32)
    decision_b = np.zeros(4, np.float32)
    decision_w[R_ABSTAIN, ABSTAIN], decision_b[ABSTAIN] = 2, -0.5
    decision_w[[R_BLOCK, R_ABSTAIN], BLOCK], decision_b[BLOCK] = (2, -2), -0.5
    decision_w[[R_OVERRIDE_ALLOW, R_ENTERPRISE_ALLOW, R_PRO_ALLOW], ALLOW] = 2
    decision_w[[R_ABSTAIN, R_BLOCK], ALLOW] = -6
    decision_b[ALLOW] = -0.5
    decision_w[:, ESCALATE], decision_b[ESCALATE] = -2, 1.5

    return {
        "score_w": score_w, "score_b": score_b,
        "cost_w": cost_w, "cost_b": cost_b,
        "rule_w": rule_w, "rule_b": rule_b,
        "decision_w": decision_w, "decision_b": decision_b,
    }


def oracle(row):
    """Reference rules, written as plain branches straight from the spec."""
    risk, conf, cost, budget, free, pro, enterprise, override = (float(v) for v in row)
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


def far_from(values, thresholds, band):
    return np.all([np.abs(values - t) >= band for t in thresholds], axis=0)


def sample_inputs(rng, count, risk_range=(0.0, 1.0), risk_deadband=SCORE_DEADBAND):
    """Valid inputs at least one deadband away from every threshold."""
    kept, total = [], 0
    while total < count:
        n = 4 * count
        x = np.zeros((n, 8), np.float32)
        x[:, RISK] = rng.uniform(*risk_range, n)
        x[:, CONF] = rng.uniform(0, 1, n)
        x[:, COST] = rng.uniform(0, 100, n)
        x[:, BUDGET] = rng.uniform(0, 100, n)
        x[np.arange(n), FREE + rng.integers(0, 3, n)] = 1
        x[:, OVERRIDE] = rng.integers(0, 2, n)
        keep = (
            far_from(x[:, CONF], [CONF_MIN], SCORE_DEADBAND)
            & far_from(x[:, RISK], [ZONE_LOW, RISK_LOW, ZONE_HIGH, RISK_BLOCK], risk_deadband)
            & far_from(x[:, COST] - x[:, BUDGET], [0.0], COST_DEADBAND)
            & far_from(x[:, COST] - ENTERPRISE_BUDGET_FACTOR * x[:, BUDGET], [0.0], COST_DEADBAND)
        )
        kept.append(x[keep])
        total += int(keep.sum())
    return np.concatenate(kept)[:count]


def score(logits, labels):
    """Accuracy and the worst top-1 minus top-2 logit margin."""
    logits = logits.astype(np.float32)
    ordered = np.sort(logits, axis=1)
    accuracy = float(np.mean(np.argmax(logits, axis=1) == labels))
    return accuracy, float(np.min(ordered[:, -1] - ordered[:, -2]))


def to_float16(weights):
    return {name: w.astype(np.float16) for name, w in weights.items()}


def add_noise(weights, seed):
    rng = np.random.default_rng(seed)
    return {
        name: (w + rng.normal(0, NOISE_RELATIVE_STD * np.abs(w).max(), w.shape)).astype(np.float32)
        if np.any(w)
        else w
        for name, w in weights.items()
    }


def class_counts(labels):
    return ", ".join(f"{name}={int(np.sum(labels == i))}" for i, name in enumerate(CLASS_NAMES))


def main():
    weights = build()
    rng = np.random.default_rng(DATA_SEED)
    x = sample_inputs(rng, SAMPLE_COUNT)
    labels = np.array([oracle(row) for row in x])
    zone_x = sample_inputs(rng, SAMPLE_COUNT, ZONE_RISK_RANGE, ZONE_DEADBAND)
    zone_labels = np.array([oracle(row) for row in zone_x])

    parameters = sum(w.size for w in weights.values())
    zeros = sum(int(np.sum(w == 0)) for w in weights.values())
    print(f"parameters: {parameters}  exact zeros: {zeros} ({100 * zeros / parameters:.1f}%)")
    print(f"gate set:  {class_counts(labels)}")
    print(f"zone set:  {class_counts(zone_labels)}  (risk in {ZONE_RISK_RANGE}, deadband {ZONE_DEADBAND})")

    failures = []

    fp32_accuracy, fp32_margin = score(forward(x, weights), labels)
    print(f"Gate 1  FP32   accuracy {100 * fp32_accuracy:.2f}%  worst margin {fp32_margin:.4f}")
    if fp32_accuracy < 1.0:
        failures.append("Gate 1 (FP32) below 100%")

    weights_fp16 = to_float16(weights)
    fp16_accuracy, fp16_margin = score(forward(x.astype(np.float16), weights_fp16), labels)
    print(f"Gate 2  FP16   accuracy {100 * fp16_accuracy:.2f}%  worst margin {fp16_margin:.4f}")
    if fp16_accuracy < 1.0:
        failures.append("Gate 2 (FP16) below 100%")

    noise_results = [score(forward(x, add_noise(weights, seed)), labels) for seed in range(NOISE_SEEDS)]
    noise_accuracies = [accuracy for accuracy, _ in noise_results]
    print(
        f"Gate 3  noise  min accuracy {100 * min(noise_accuracies):.2f}%  "
        f"mean {100 * np.mean(noise_accuracies):.2f}%  "
        f"worst margin {min(margin for _, margin in noise_results):.4f}  ({NOISE_SEEDS} seeds)"
    )
    if min(noise_accuracies) < NOISE_MIN_ACCURACY:
        failures.append(f"Gate 3 (noise) below {100 * NOISE_MIN_ACCURACY}% on some seed")

    # A +-0.02 band around 0.48, 0.50 and 0.52 covers all of [0.48, 0.52], so Gates 1-3
    # never see the ambiguous zone. This set does, with FP32 and FP16.
    zone_fp32, zone_fp32_margin = score(forward(zone_x, weights), zone_labels)
    zone_fp16, zone_fp16_margin = score(forward(zone_x.astype(np.float16), weights_fp16), zone_labels)
    print(
        f"Zone    FP32 {100 * zone_fp32:.2f}% (margin {zone_fp32_margin:.4f})  "
        f"FP16 {100 * zone_fp16:.2f}% (margin {zone_fp16_margin:.4f})"
    )
    if min(zone_fp32, zone_fp16) < 1.0:
        failures.append("Zone coverage check below 100%")

    if failures:
        raise SystemExit("FAILED: " + "; ".join(failures))
    print("Reality Gate: all checks passed")


if __name__ == "__main__":
    main()
