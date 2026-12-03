"""R1b: does the confidence-aware router beat the certified top score on data R1 did not see?
(docs/V2_PROPOSAL.md 7.4, pre-registered before any run.)

Two arms over one flat `embed_head` per route (lambda by exact leave-one-out, the compiler's rule
since G1a), exactly R1's code paths:

  certified     Learn-then-Test threshold on the module's top score
  router_joint  the correctness router reading the embedding and the module's confidence (top
                score, margin, gate margin), fitted on the tune split; Learn-then-Test threshold
                on its score

Data: BANKING77, D1 tickets and D3 coding-agent turns (generated, experiments/generators/), and
CLINC150 and MASSIVE; every dataset with seeds 5-9, which R1 did not use. Compile sizes 10, 30
and all per intent; the hypothesis is judged at all per intent, epsilon 5%:

  router_joint certifies >= 3 points more coverage than certified on at least 4 of the 5
  datasets, with no significant violation.

    .venv/bin/python -m experiments.r1b_confirm
    .venv/bin/python -m experiments.r1b_confirm --markdown   # tables and verdict, from the result file
"""

import argparse
import json
import sys
import time

import numpy as np

from experiments import datasets, report
from experiments.modules import compile_embed_head
from experiments.paths import RESULTS
from experiments.protocol import (DELTA, EPSILONS, ROLE_FRACTIONS, Proposal, answers_of, draw, evaluate, paired,
                                  percent, prepare, print_validity, summarise, validity)
from experiments.routers import CorrectnessRouter, joint_features

CONDITIONS = ("banking77", "tickets", "agent_turns", "clinc150", "massive")
# R1's codes for its datasets (fresh seeds keep these draws apart from R1's).
DATASET_CODES = {"clinc150": 1, "massive": 2, "banking77": 3, "tickets": 4, "agent_turns": 5}
SEEDS = range(5, 10)
SHOTS = (10, 30, None)
ARMS = ("certified", "router_joint")
# The pre-registered judgement.
DECISION_EPSILON = 0.05
DECISION_SHOTS = None
MIN_GAIN = 0.03
MIN_DATASETS = 4


def log(message):
    print(f"r1b: {message}", file=sys.stderr, flush=True)


def proposals(module, router, x, split):
    """Both arms' proposals on every role; the router's tune-role scores are leave-one-out."""
    arms = {arm: {} for arm in ARMS}
    for role, idx in split.items():
        answer = answers_of(module, x[idx])
        arms["certified"][role] = Proposal(answer, module.top_score(x[idx]))
        scores = router.training_scores if role == "tune" else router.scores(joint_features([module], x[idx]))
        arms["router_joint"][role] = Proposal(answer, scores[:, 0])
    return arms


def run_condition(name, embedder, background_mean):
    dataset = datasets.load(name)
    x = embedder.embed(dataset.texts).astype(np.float64)
    labels, splits = dataset.column("label"), dataset.column("split")
    is_open = labels == datasets.OPEN
    rows = []
    for shots in SHOTS:
        for seed in SEEDS:
            started = time.perf_counter()
            compile_idx, _, split = draw(labels, splits, is_open, DATASET_CODES[name], seed, shots)
            classes = sorted(set(labels[compile_idx]))
            index = {c: i for i, c in enumerate(classes)}
            module = compile_embed_head("flat", x[compile_idx], np.array([index[c] for c in labels[compile_idx]]),
                                        classes, background_mean)
            x_tune = x[split["tune"]]
            correct = (answers_of(module, x_tune) == labels[split["tune"]])[:, None]
            router = CorrectnessRouter.train(joint_features([module], x_tune), correct)
            context = {"dataset": name, "shots": shots, "seed": seed, "compile_examples": len(compile_idx),
                       "roles": {r: len(i) for r, i in split.items()}, "module_lambda": module.fit["ridge_lambda"],
                       "router_lambda": router.fit["ridge_lambda"]}
            for arm, proposal in proposals(module, router, x, split).items():
                rows += [context | row for row in evaluate(arm, proposal, labels, is_open, split)]
            log(f"{name} shots={shots} seed={seed}: {len(compile_idx)} compile, {time.perf_counter() - started:.1f} s")
    return dataset, rows


def verdict(record):
    """The pre-registered judgement: per dataset, the paired gain at the decision point, and
    whether at least MIN_DATASETS gain >= MIN_GAIN with no significant violation."""
    gains = {p["dataset"]: p["coverage_difference"]["mean"] for p in record["paired"]
             if p["shots"] == DECISION_SHOTS and p["epsilon"] == DECISION_EPSILON}
    violations = sum(entry[2] for entry in validity(record["rows"]).values())
    winners = sorted(name for name, gain in gains.items() if gain is not None and gain >= MIN_GAIN)
    return {"gains": gains, "datasets_gaining": winners, "significant_violations": violations,
            "holds": len(winners) >= MIN_DATASETS and violations == 0}


def print_markdown(record):
    """The research log's tables and verdict, generated from a result file."""
    environment = record["environment"]
    print(f"Commit `{environment['git_commit'][:7]}`{' (dirty tree)' if environment['git_dirty'] else ''}, "
          f"{environment['platform']}, seeds {record['protocol']['seeds']}, delta {record['protocol']['delta']}.")
    print_validity(record["rows"])
    summary = record["summary"]
    shots_levels = sorted({e["shots"] or 0 for e in summary})
    header = " | ".join(f"{s or 'all'} per intent" for s in shots_levels)
    for epsilon in (DECISION_EPSILON, 0.02):
        print(f"\n**Certified coverage % at epsilon {epsilon:.0%}** (mean ± 95% interval over seeds; in brackets the "
              f"test-label oracle, then seeds certified)\n")
        print(f"| dataset | arm | {header} |")
        print("|---|---|" + "---|" * len(shots_levels))
        for name in record["protocol"]["conditions"]:
            for arm in ARMS:
                cells = []
                for shots in shots_levels:
                    e = next(e for e in summary if (e["dataset"], e["shots"] or 0, e["arm"], e["epsilon"])
                             == (name, shots, arm, epsilon))
                    cells.append(f"{percent(e['coverage']).strip()} [{100 * e['oracle_coverage']['mean']:.1f}, "
                                 f"{e['certified_seeds']}/{e['seeds']}]")
                print(f"| {name} | {arm} | " + " | ".join(cells) + " |")
    print(f"\n**router_joint − certified, paired, at epsilon {DECISION_EPSILON:.0%}** (points)\n")
    print(f"| dataset | {header} |")
    print("|---|" + "---|" * len(shots_levels))
    for name in record["protocol"]["conditions"]:
        cells = [percent(next(p for p in record["paired"] if (p["dataset"], p["shots"] or 0) == (name, shots))
                         ["coverage_difference"]).strip() for shots in shots_levels]
        print(f"| {name} | " + " | ".join(cells) + " |")
    result = record["verdict"]
    print(f"\n**Verdict:** gain >= {MIN_GAIN:.0%} at all per intent on {len(result['datasets_gaining'])} of "
          f"{len(result['gains'])} datasets ({', '.join(result['datasets_gaining']) or 'none'}); "
          f"{result['significant_violations']} significant violations; the hypothesis "
          f"{'holds' if result['holds'] else 'does not hold'}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--conditions", default=",".join(CONDITIONS))
    parser.add_argument("--out", default="r1b_confirm", help="result file name under experiments/results/")
    parser.add_argument("--markdown", action="store_true", help="print the tables of an existing result file")
    args = parser.parse_args()
    if args.markdown:
        print_markdown(json.loads((RESULTS / f"{args.out}.json").read_text(encoding="utf-8")))
        return
    names = args.conditions.split(",")
    embedder, background_mean = prepare()
    record = {"experiment": "r1b_confirm", "environment": report.environment(embedder.model_dir.name),
              "protocol": {"conditions": names, "shots": list(SHOTS), "seeds": list(SEEDS), "epsilons": list(EPSILONS),
                           "delta": DELTA, "roles": ROLE_FRACTIONS, "arms": list(ARMS),
                           "decision": {"epsilon": DECISION_EPSILON, "shots": DECISION_SHOTS, "min_gain": MIN_GAIN,
                                        "min_datasets": MIN_DATASETS}},
              "datasets": {}, "rows": []}
    for name in names:
        dataset, rows = run_condition(name, embedder, background_mean)
        record["datasets"][name] = datasets.describe(dataset)
        record["rows"] += rows
    record["summary"] = summarise(record["rows"])
    record["paired"] = paired(record["rows"], [("router_joint", "certified")], DECISION_EPSILON)
    record["verdict"] = verdict(record)
    path = report.write(args.out, record)
    print_markdown(record)
    log(f"wrote {path}")


if __name__ == "__main__":
    main()
