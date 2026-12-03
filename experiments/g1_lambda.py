"""G1a: which lambda rule should the compiler use for its ridge heads? (docs/V2_PROPOSAL.md 7.4)

Arms are lambda rules for one flat `embed_head` per route, scored by its certified top score:

  loco     v1.0.0's leave-one-cluster-out (the worker's rule until G1a; `ridge.loco_penalty`)
  loo      exact leave-one-out (v0, `kasc_build.loo_penalty`)
  grouped  5-fold cross-validation over near-duplicate groups formed inside each class
           (`ridge.grouped_penalty`)

Conditions: CLINC150, MASSIVE and BANKING77 as they are, and CLINC150 + duplicates, where every
compile example comes with 2 noisy copies (`perturb.noisy_copy`) as a log repeats requests;
certify and test stay clean. Compile sizes 3, 10, 30 and all per intent, 5 seeds, R1's draws
(so loo on CLINC150 and MASSIVE reproduces R1's flat/certified rows), epsilon 1/2/5% with 5%
primary, delta 5%. Data roles: section 7.3.

    .venv/bin/python -m experiments.g1_lambda [--conditions clinc150,massive,banking77,clinc150+dup]
    .venv/bin/python -m experiments.g1_lambda --markdown   # tables for the research log, from the result file

Writes experiments/results/g1_lambda.json.
"""

import argparse
import json
import sys
import time

import numpy as np

from experiments import datasets, report, ridge
from experiments.modules import compile_embed_head
from experiments.paths import RESULTS
from experiments.perturb import noisy_copy
from experiments.protocol import (DELTA, EPSILONS, METRICS, ROLE_FRACTIONS, SEEDS, Proposal, answers_of, draw,
                                  evaluate, paired, percent, prepare, print_validity, summarise)

# Condition -> (dataset, noisy copies per compile example).
CONDITIONS = {"clinc150": ("clinc150", 0), "massive": ("massive", 0), "banking77": ("banking77", 0),
              "clinc150+dup": ("clinc150", 2)}
# R1's codes for its datasets, so these draws are R1's.
DATASET_CODES = {"clinc150": 1, "massive": 2, "banking77": 3}
SHOTS = (3, 10, 30, None)
RULES = {"loco": ridge.loco_penalty, "loo": ridge.loo_penalty, "grouped": ridge.grouped_penalty}
PRIMARY_EPSILON = 0.05
COMPARISONS = (("grouped", "loo"), ("grouped", "loco"), ("loo", "loco"))


def log(message):
    print(f"g1: {message}", file=sys.stderr, flush=True)


def copy_embeddings(embedder, texts, rows, copies):
    """Embeddings of `copies` noisy copies of each of `rows`, shaped (len(texts), copies, dim);
    only the given rows are filled."""
    copy_texts = [noisy_copy(texts[i], k) for i in rows for k in range(copies)]
    vectors = embedder.embed(copy_texts).astype(np.float64)
    out = np.zeros((len(texts), copies, vectors.shape[1]))
    out[rows] = vectors.reshape(len(rows), copies, -1)
    return out


def run_condition(name, embedder, background_mean, seeds):
    dataset_name, copies = CONDITIONS[name]
    dataset = datasets.load(dataset_name)
    x = embedder.embed(dataset.texts).astype(np.float64)
    labels, splits = dataset.column("label"), dataset.column("split")
    is_open = labels == datasets.OPEN
    in_scope_train = np.flatnonzero((splits == "train") & ~is_open)
    x_copies = copy_embeddings(embedder, dataset.texts, in_scope_train, copies) if copies else None
    rows = []
    for shots in SHOTS:
        for seed in range(seeds):
            started = time.perf_counter()
            compile_idx, _, split = draw(labels, splits, is_open, DATASET_CODES[dataset_name], seed, shots)
            fit_x, fit_labels = x[compile_idx], labels[compile_idx]
            if copies:
                fit_x = np.concatenate([fit_x] + [x_copies[compile_idx, k] for k in range(copies)])
                fit_labels = np.concatenate([fit_labels] * (copies + 1))
            classes = sorted(set(fit_labels))
            index = {c: i for i, c in enumerate(classes)}
            test, test_in_scope = split["test"], split["test"][~is_open[split["test"]]]
            context = {"dataset": name, "shots": shots, "seed": seed, "compile_examples": len(compile_idx),
                       "copies": copies, "roles": {r: len(i) for r, i in split.items()}}
            for rule, select_penalty in RULES.items():
                module = compile_embed_head("flat", fit_x, np.array([index[c] for c in fit_labels]), classes,
                                            background_mean, None, select_penalty)
                proposal = {role: Proposal(answers_of(module, x[idx]), module.top_score(x[idx]))
                            for role, idx in split.items()}
                accuracy = float(np.mean(answers_of(module, x[test_in_scope]) == labels[test_in_scope]))
                extra = {"accuracy": accuracy, "lambda": module.fit["ridge_lambda"]}
                rows += [context | row | extra for row in evaluate(rule, proposal, labels, is_open, split)]
            log(f"{name} shots={shots} seed={seed}: {len(fit_x)} compile rows, {time.perf_counter() - started:.1f} s")
    return dataset, rows


def print_markdown(record, epsilons):
    """The research log's tables, generated from a result file so no number is copied by hand."""
    environment = record["environment"]
    print(f"Commit `{environment['git_commit'][:7]}`{' (dirty tree)' if environment['git_dirty'] else ''}, "
          f"{environment['platform']}, {record['protocol']['seeds']} seeds, delta {record['protocol']['delta']}.")
    print_validity(record["rows"])
    summary, rows = record["summary"], record["rows"]
    for condition in record["protocol"]["conditions"]:
        shots_levels = sorted({e["shots"] or 0 for e in summary if e["dataset"] == condition})
        header = "| rule | " + " | ".join(f"{s or 'all'} per intent" for s in shots_levels) + " |"
        for epsilon in epsilons:
            print(f"\n**{condition}: certified coverage % at epsilon {epsilon:.0%}** (mean ± 95% interval over "
                  f"seeds; in brackets the test-label oracle, then seeds certified)\n")
            print(header)
            print("|---|" + "---|" * len(shots_levels))
            for rule in record["protocol"]["rules"]:
                cells = []
                for shots in shots_levels:
                    e = next(e for e in summary if (e["dataset"], e["shots"] or 0, e["arm"], e["epsilon"])
                             == (condition, shots, rule, epsilon))
                    cells.append(f"{percent(e['coverage']).strip()} [{100 * e['oracle_coverage']['mean']:.1f}, "
                                 f"{e['certified_seeds']}/{record['protocol']['seeds']}]")
                print(f"| {rule} | " + " | ".join(cells) + " |")
        print(f"\n**{condition}: test accuracy % of the forced answer; median lambda**\n")
        print(header)
        print("|---|" + "---|" * len(shots_levels))
        for rule in record["protocol"]["rules"]:
            cells = []
            for shots in shots_levels:
                e = next(e for e in summary if (e["dataset"], e["shots"] or 0, e["arm"], e["epsilon"])
                         == (condition, shots, rule, PRIMARY_EPSILON))
                lambdas = [r["lambda"] for r in rows if (r["dataset"], r["shots"] or 0, r["arm"], r["epsilon"])
                           == (condition, shots, rule, PRIMARY_EPSILON)]
                cells.append(f"{percent(e['accuracy']).strip()}; λ {np.median(lambdas):.3g}")
            print(f"| {rule} | " + " | ".join(cells) + " |")
        print(f"\n**{condition}: paired certified-coverage differences at epsilon {PRIMARY_EPSILON:.0%}** (points)\n")
        print(header.replace("| rule |", "| comparison |"))
        print("|---|" + "---|" * len(shots_levels))
        for better, baseline in COMPARISONS:
            cells = []
            for shots in shots_levels:
                p = next(p for p in record["paired"] if (p["dataset"], p["shots"] or 0, p["arm"], p["baseline"])
                         == (condition, shots, better, baseline))
                cells.append(percent(p["coverage_difference"]).strip())
            print(f"| {better} − {baseline} | " + " | ".join(cells) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--conditions", default=",".join(CONDITIONS))
    parser.add_argument("--seeds", type=int, default=SEEDS)
    parser.add_argument("--out", default="g1_lambda", help="result file name under experiments/results/")
    parser.add_argument("--markdown", action="store_true", help="print the tables of an existing result file")
    parser.add_argument("--epsilons", default=f"{PRIMARY_EPSILON},0.02", help="certified tables to print")
    args = parser.parse_args()
    if args.markdown:
        record = json.loads((RESULTS / f"{args.out}.json").read_text(encoding="utf-8"))
        print_markdown(record, [float(e) for e in args.epsilons.split(",")])
        return
    names = args.conditions.split(",")
    embedder, background_mean = prepare()
    record = {"experiment": "g1_lambda", "environment": report.environment(embedder.model_dir.name),
              "protocol": {"conditions": names, "shots": list(SHOTS), "seeds": args.seeds, "epsilons": list(EPSILONS),
                           "primary_epsilon": PRIMARY_EPSILON, "delta": DELTA, "roles": ROLE_FRACTIONS,
                           "rules": list(RULES), "selector": "certified top score of one flat embed_head"},
              "datasets": {}, "rows": []}
    for name in names:
        dataset, rows = run_condition(name, embedder, background_mean, args.seeds)
        record["datasets"][name] = datasets.describe(dataset) | {"noisy_copies": CONDITIONS[name][1]}
        record["rows"] += rows
    record["summary"] = summarise(record["rows"], METRICS + ("accuracy",))
    record["paired"] = paired(record["rows"], COMPARISONS, PRIMARY_EPSILON)
    path = report.write(args.out, record)
    print_markdown(record, [PRIMARY_EPSILON])
    log(f"wrote {path}")


if __name__ == "__main__":
    main()
