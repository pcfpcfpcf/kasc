"""G2b: can a module be recompiled on the traffic it sees in service? (docs/V2_PROPOSAL.md 7.4,
pre-registered before any run.)

Round 0 is the module v2 ships after G2: compiled on the compile split, no ABSTAIN column,
answering where its Stage 2 gate is open and its top score reaches the threshold Learn-then-Test
would likely certify at epsilon 5%, predicted from the tune split (`certify.predicted_threshold`;
amendment 1), and deployed only if there is one. The tune split
is the traffic it serves; the upstream's reply is seen for every request (full) or only for those
round 0 declined plus a CANARY_RATE sample of those it answered (selective). Each arm recompiles
on the compile split plus the labelled tune traffic and is certified by Learn-then-Test:

  full              ABSTAIN column fitted on the prose replies (G2's abstain_refit)
  full_plain        no ABSTAIN column; prose replies dropped
  selective         as full, on selective labels
  selective_plain   as full_plain, on selective labels
  selective_gated   selective, answering only where its own Stage 2 gate is open
  round0            round 0 itself, certified
  certified         the compile split's module, top score, no gate (G2's certified)

Data: coding-agent turns, MASSIVE, CLINC150 (prose replies) and BANKING77 (none). Compile sizes
10, 30 and all per intent; seeds 15-19. Hypotheses H1-H3 are judged at 10 per intent, epsilon 5%.

    .venv/bin/python -m experiments.g2b_recompile
    .venv/bin/python -m experiments.g2b_recompile --markdown   # tables and verdict, from the result file
"""

import argparse
import json
import sys
import time

import numpy as np

from experiments import certify, datasets, report
from experiments.g2_abstention import REFUSED, answer_score
from experiments.modules import compile_rows, outputs_on
from experiments.paths import RESULTS
from experiments.protocol import (DELTA, EPSILONS, ROLE_FRACTIONS, Proposal, answers_of, draw, evaluate, paired,
                                  percent, prepare, print_coverage_tables, print_paired_table, print_validity,
                                  shots_columns, summarise, summary_entry, validity)

CONDITIONS = ("agent_turns", "massive", "clinc150", "banking77")
PROSE_DATASETS = ("agent_turns", "massive", "clinc150")
SEEDS = range(15, 20)
SHOTS = (10, 30, None)
RECOMPILED = ("full", "full_plain", "selective", "selective_plain", "selective_gated")
ARMS = ("certified", "round0") + RECOMPILED
COMPARISONS = (("selective", "full"), ("selective", "round0"), ("selective", "selective_plain"),
               ("selective_gated", "selective"), ("full", "full_plain"), ("full", "round0"))
CANARY_RATE = 0.02  # v1's default canary_rate
ROUND0_EPSILON = 0.05
# The pre-registered judgement.
DECISION_EPSILON = 0.05
DECISION_SHOTS = 10
MAX_GAP_TO_FULL = 0.03     # H1
MIN_NEAR_FULL = 3          # H1
MIN_GAIN = 0.03            # H1 over round0; H2
MIN_OVER_ROUND0 = 2        # H1
MIN_PROSE_DATASETS = 2     # H2
MAX_LOSS = 0.03            # H2
MAX_GATE_GAIN = 0.01       # H3


def log(message):
    print(f"g2b: {message}", file=sys.stderr, flush=True)


def gate_open(module, x):
    return module.confidence(x)[:, 2] > 0


def round0_admits(module, x, labels, split):
    """Which tune requests round 0 answered while serving, and its deployed threshold (None when
    the tune split predicts no certificate at ROUND0_EPSILON, so it declined everything)."""
    tune = split["tune"]
    score = np.where(gate_open(module, x[tune]), module.top_score(x[tune]), REFUSED)
    losses = answers_of(module, x[tune]) != labels[tune]
    threshold = certify.predicted_threshold(score, losses, len(split["certify"]), ROUND0_EPSILON, DELTA)
    if threshold is None:
        return np.zeros(len(tune), dtype=bool), None
    return (score >= threshold) & (score > REFUSED), threshold


def recompile(x, labels, is_open, compile_idx, open_idx, tune_rows, background_mean, abstain):
    """The module recompiled on the compile split plus the labelled `tune_rows`, and its rows in
    training order; prose replies fit the ABSTAIN column when `abstain`, else are dropped."""
    rows = np.concatenate([compile_idx, tune_rows[~is_open[tune_rows]]])
    prose = np.concatenate([open_idx, tune_rows[is_open[tune_rows]]]) if abstain else np.array([], dtype=int)
    module = compile_rows("flat", x, labels, rows, prose, background_mean, training_outputs=True)
    return module, np.concatenate([rows, prose])


def recompiled_proposal(module, fit_rows, x, split, gated):
    """A recompiled module's proposal on every role; tune rows it was fitted on are scored by
    leave-one-out."""
    proposal = {}
    for role, idx in split.items():
        outputs = outputs_on(module, x, idx, fit_rows)
        answer = np.array(module.classes, dtype=object)[outputs[:, :module.abstain].argmax(axis=1)]
        score = answer_score(outputs, module.abstain)
        if gated:
            score = np.where(gate_open(module, x[idx]), score, REFUSED)
        proposal[role] = Proposal(answer, score)
    return proposal


def run_draw(x, labels, is_open, compile_idx, open_idx, split, background_mean, canary_rng):
    """Every arm's proposal for one draw, and what round 0 did."""
    plain = compile_rows("flat", x, labels, compile_idx, [], background_mean)
    admitted, threshold = round0_admits(plain, x, labels, split)
    tune = split["tune"]
    labelled = {"full": tune, "selective": tune[~admitted | (canary_rng.random(len(tune)) < CANARY_RATE)]}
    arms = {"certified": {}, "round0": {}}
    for role, idx in split.items():
        answer, top = answers_of(plain, x[idx]), plain.top_score(x[idx])
        arms["certified"][role] = Proposal(answer, top)
        arms["round0"][role] = Proposal(answer, np.where(gate_open(plain, x[idx]), top, REFUSED))
    lambdas = {"round0": plain.fit["ridge_lambda"]}
    for labels_seen, rows in labelled.items():
        for abstain in (True, False):
            name = labels_seen + ("" if abstain else "_plain")
            module, fit_rows = recompile(x, labels, is_open, compile_idx, open_idx, rows, background_mean, abstain)
            lambdas[name] = module.fit["ridge_lambda"]
            arms[name] = recompiled_proposal(module, fit_rows, x, split, gated=False)
            if name == "selective":
                arms["selective_gated"] = recompiled_proposal(module, fit_rows, x, split, gated=True)
    service = {"round0_deployed": threshold is not None, "round0_threshold": threshold,
               "round0_answered_share": float(admitted.mean()), "selective_labelled": len(labelled["selective"]),
               "tune_requests": len(tune)}
    return arms, lambdas, service


def run_condition(name, embedder, background_mean, seeds):
    dataset = datasets.load(name)
    x = embedder.embed(dataset.texts).astype(np.float64)
    labels, splits = dataset.column("label"), dataset.column("split")
    is_open = labels == datasets.OPEN
    rows = []
    for shots in SHOTS:
        for seed in seeds:
            started = time.perf_counter()
            compile_idx, open_idx, split = draw(labels, splits, is_open, datasets.CODES[name], seed, shots)
            canary_rng = np.random.default_rng([datasets.CODES[name], seed, 2, shots or 0])
            arms, lambdas, service = run_draw(x, labels, is_open, compile_idx, open_idx, split, background_mean,
                                              canary_rng)
            context = {"dataset": name, "shots": shots, "seed": seed, "compile_examples": len(compile_idx),
                       "open_examples": len(open_idx), "roles": {r: len(i) for r, i in split.items()},
                       "lambdas": lambdas, "service": service}
            for arm in ARMS:
                rows += [context | row for row in evaluate(arm, arms[arm], labels, is_open, split)]
            log(f"{name} shots={shots} seed={seed}: {len(compile_idx)} compile + {len(open_idx)} prose; round 0 "
                f"{'answered ' + format(service['round0_answered_share'], '.0%') if service['round0_deployed'] else 'not deployed'}"
                f", {service['selective_labelled']}/{len(split['tune'])} tune replies seen, "
                f"{time.perf_counter() - started:.1f} s")
    return dataset, rows


def refused_admitting(rows):
    """Certificates whose threshold would answer requests a rule refused: must be none."""
    return sum(1 for r in rows if r["epsilon"] and r["certified"] and r["certificate"]["threshold"] <= REFUSED)


def verdict(record):
    """The pre-registered judgement of H1-H3 at the decision point (docs/V2_PROPOSAL.md 7.4)."""
    names = record["protocol"]["conditions"]
    gain = {(p["arm"], p["baseline"], p["dataset"]): p["coverage_difference"]["mean"] for p in record["paired"]
            if p["shots"] == DECISION_SHOTS}

    def gains(arm, baseline):
        return {name: gain[(arm, baseline, name)] for name in names}

    to_full, over_round0 = gains("selective", "full"), gains("selective", "round0")
    near_full = sorted(n for n in names if to_full[n] >= -MAX_GAP_TO_FULL)
    beat_round0 = sorted(n for n in names if over_round0[n] >= MIN_GAIN)
    h1 = {"selective_minus_full": to_full, "selective_minus_round0": over_round0, "near_full": near_full,
          "over_round0": beat_round0,
          "holds": len(near_full) >= MIN_NEAR_FULL and len(beat_round0) >= MIN_OVER_ROUND0}
    abstain_gains = gains("selective", "selective_plain")
    abstain_winners = sorted(n for n in names if n in PROSE_DATASETS and abstain_gains[n] >= MIN_GAIN)
    h2 = {"gains": abstain_gains, "datasets_gaining": abstain_winners,
          "holds": len(abstain_winners) >= MIN_PROSE_DATASETS and min(abstain_gains.values()) >= -MAX_LOSS}
    gate_gains = gains("selective_gated", "selective")
    h3 = {"gains": gate_gains, "holds": max(gate_gains.values()) < MAX_GATE_GAIN}
    violations = sum(entry[2] for entry in validity(record["rows"]).values())
    return {"H1": h1, "H2": h2, "H3": h3, "significant_violations": violations,
            "certificates_admitting_refused": refused_admitting(record["rows"])}


def print_markdown(record):
    """The research log's tables and verdict, generated from a result file."""
    environment = record["environment"]
    print(f"Commit `{environment['git_commit'][:7]}`{' (dirty tree)' if environment['git_dirty'] else ''}, "
          f"{environment['platform']}, seeds {record['protocol']['seeds']}, delta {record['protocol']['delta']}.")
    print_validity(record["rows"])
    summary, rows, names = record["summary"], record["rows"], record["protocol"]["conditions"]
    shots_levels, header = shots_columns(summary)

    print("\n**Round 0 in service** (mean over seeds: seeds deployed, share of the tune traffic it answered, share "
          "whose reply the selective arms saw)\n")
    print(f"| dataset | {header} |")
    print("|---|" + "---|" * len(shots_levels))
    for name in names:
        cells = []
        for shots in shots_levels:
            services = [r["service"] for r in rows if r["dataset"] == name and (r["shots"] or 0) == shots
                        and r["arm"] == "certified" and r["epsilon"] == DECISION_EPSILON]
            deployed = sum(s["round0_deployed"] for s in services)
            answered = np.mean([s["round0_answered_share"] for s in services])
            seen = np.mean([s["selective_labelled"] / s["tune_requests"] for s in services])
            cells.append(f"{deployed}/{len(services)}, {100 * answered:.0f}% answered, {100 * seen:.0f}% seen")
        print(f"| {name} | " + " | ".join(cells) + " |")
    print_coverage_tables(record, ARMS, (DECISION_EPSILON, 0.02))
    print(f"\n**Prose answered locally %** (open acceptance at epsilon {DECISION_EPSILON:.0%}, "
          f"{DECISION_SHOTS} per intent)\n")
    print("| dataset | " + " | ".join(ARMS) + " |")
    print("|---|" + "---|" * len(ARMS))
    for name in names:
        cells = [percent(summary_entry(summary, name, DECISION_SHOTS, arm, DECISION_EPSILON)["open_acceptance"]).strip()
                 for arm in ARMS]
        print(f"| {name} | " + " | ".join(cells) + " |")
    print_paired_table(record, COMPARISONS, DECISION_EPSILON)
    print_verdict(record["verdict"])


def print_verdict(result):
    def points(gains):
        return ", ".join(f"{name} {100 * gain:+.1f}" for name, gain in gains.items())

    def holds(h):
        return "**holds**" if h["holds"] else "**does not hold**"

    h1, h2, h3 = (result[k] for k in ("H1", "H2", "H3"))
    print(f"\n**Verdict** ({DECISION_SHOTS} per intent, epsilon {DECISION_EPSILON:.0%}; "
          f"{result['significant_violations']} significant violations; "
          f"{result['certificates_admitting_refused']} certificates admitting refused requests)\n")
    print(f"- H1 {holds(h1)}: selective − full {points(h1['selective_minus_full'])} (within "
          f"{MAX_GAP_TO_FULL:.0%} on {len(h1['near_full'])}); selective − round0 "
          f"{points(h1['selective_minus_round0'])} (≥ {MIN_GAIN:.0%} on {len(h1['over_round0'])}).")
    print(f"- H2 {holds(h2)}: selective − selective_plain {points(h2['gains'])}; ≥ {MIN_GAIN:.0%} on "
          f"{len(h2['datasets_gaining'])} prose datasets ({', '.join(h2['datasets_gaining']) or 'none'}).")
    print(f"- H3 {holds(h3)}: selective_gated − selective {points(h3['gains'])}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--conditions", default=",".join(CONDITIONS))
    parser.add_argument("--seeds", default=f"{SEEDS.start}-{SEEDS.stop - 1}", help="an inclusive range, e.g. 15-19")
    parser.add_argument("--out", default="g2b_recompile", help="result file name under experiments/results/")
    parser.add_argument("--markdown", action="store_true", help="print the tables of an existing result file")
    args = parser.parse_args()
    if args.markdown:
        print_markdown(json.loads((RESULTS / f"{args.out}.json").read_text(encoding="utf-8")))
        return
    names = args.conditions.split(",")
    first, last = (int(s) for s in args.seeds.split("-"))
    seeds = list(range(first, last + 1))
    embedder, background_mean = prepare()
    record = {"experiment": "g2b_recompile", "environment": report.environment(embedder.model_dir.name),
              "protocol": {"conditions": names, "shots": list(SHOTS), "seeds": seeds, "epsilons": list(EPSILONS),
                           "delta": DELTA, "roles": ROLE_FRACTIONS, "arms": list(ARMS), "canary_rate": CANARY_RATE,
                           "round0_epsilon": ROUND0_EPSILON,
                           "decision": {"epsilon": DECISION_EPSILON, "shots": DECISION_SHOTS,
                                        "max_gap_to_full": MAX_GAP_TO_FULL, "min_near_full": MIN_NEAR_FULL,
                                        "min_gain": MIN_GAIN, "min_over_round0": MIN_OVER_ROUND0,
                                        "min_prose_datasets": MIN_PROSE_DATASETS, "max_loss": MAX_LOSS,
                                        "max_gate_gain": MAX_GATE_GAIN}},
              "datasets": {}, "rows": []}
    for name in names:
        dataset, rows = run_condition(name, embedder, background_mean, seeds)
        record["datasets"][name] = datasets.describe(dataset)
        record["rows"] += rows
    record["summary"] = summarise(record["rows"])
    record["paired"] = paired(record["rows"], COMPARISONS, DECISION_EPSILON)
    record["verdict"] = verdict(record)
    path = report.write(args.out, record)
    print_markdown(record)
    log(f"wrote {path}")


if __name__ == "__main__":
    main()
