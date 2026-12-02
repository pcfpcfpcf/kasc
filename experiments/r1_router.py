"""R1: a generated correctness router against v1's routing, with one flat module and with a
library of modules on one route (docs/V2_PROPOSAL.md section 7.4).

Factorial design; every arm is built from and scored on the same draws:

  structure  flat         one embed_head over every intent of the route (what v1 compiles)
             library      one embed_head per domain (the dataset's domains as the partition)
  decision   v1_shipped   v1 exactly as shipped: lambda by the worker's leave-one-cluster-out,
                          then the v1 rule below. That lambda collapses on routes with many
                          intents (research/RESEARCH_LOG.md), so every other arm picks lambda
                          by exact leave-one-out (v0's rule)
             v1           each module's own Stage 2 gate and decide_min; for a library, cosine
                          top 4 and the first module that answers (src/router.rs)
             v1_abstain   v1 with the ABSTAIN column fitted on prose traffic (benchmark branch)
             certified    Learn-then-Test threshold on the best module's top score
             router       one-vs-all correctness router (experiments/routers.py) fitted on the
                          tune split; Learn-then-Test threshold on the chosen module's score
             router_joint the same router reading each module's confidence (top score,
                          margin, gate margin) beside the embedding. Exploratory: added after
                          the one-seed smoke run showed the embedding-only router could not
                          rank errors (AUC 0.79 against 0.92 for the module's top score), and
                          before the full run

Datasets CLINC150 and MASSIVE; compile sizes 3, 10, 30 and every training example per intent;
5 seeds; epsilon 1%, 2% (primary) and 5%; delta 5%. Data roles: section 7.3.

    .venv/bin/python -m experiments.r1_router [--datasets clinc150,massive] [--seeds 5]
    .venv/bin/python -m experiments.r1_router --markdown   # tables for the research log, from the result file

Writes experiments/results/r1_router.json and prints the summary at the primary epsilon.
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass

import numpy as np

from experiments import certify, datasets, report
from experiments.embeddings import Embedder
from experiments import ridge
from experiments.modules import compile_embed_head, v1_route
from experiments.paths import RESULTS, compiler_module
from experiments.routers import CorrectnessRouter
from experiments.splits import per_label, roles

DATASETS = ("clinc150", "massive")
DATASET_CODES = {"clinc150": 1, "massive": 2}
SHOTS = (3, 10, 30, None)  # compile examples per intent; None: the whole training split
SEEDS = 5
EPSILONS = (0.01, 0.02, 0.05)
PRIMARY_EPSILON = 0.02
DELTA = 0.05
ROLE_FRACTIONS = {"tune": 0.2, "certify": 0.4, "test": 0.4}
# Prose examples in the compile set: this many per compile example per intent, at most all.
OPEN_PER_SHOT = 10
STRUCTURES = ("flat", "library")
DECISIONS = ("v1_shipped", "v1", "v1_abstain", "certified", "router", "router_joint")
SCORED = ("certified", "router", "router_joint")
EXPLORATORY = ("router_joint",)
COMPARISONS = (("flat/router", "flat/certified"), ("library/router", "library/certified"),
               ("library/router", "flat/router"), ("library/certified", "flat/certified"),
               ("flat/router_joint", "flat/certified"), ("library/router_joint", "library/certified"),
               ("library/router_joint", "flat/router_joint"), ("library/router_joint", "flat/certified"))


@dataclass
class Proposal:
    """What an arm would answer on every example of a role, and (for scored arms) how sure it is.
    `answer` is None where a fixed-threshold arm defers."""

    answer: np.ndarray
    score: np.ndarray | None


def log(message):
    print(f"r1: {message}", file=sys.stderr, flush=True)


def draw(labels, splits, is_open, dataset_code, seed, shots):
    """Compile indices, prose compile indices and the tune/certify/test roles of one draw. The
    roles depend only on the seed, so every compile size is scored on the same test set."""
    compile_rng = np.random.default_rng([dataset_code, seed, 1, shots or 0])
    train = np.flatnonzero((splits == "train") & ~is_open)
    open_train = np.flatnonzero((splits == "train") & is_open)
    compile_idx = per_label(labels, train, shots, compile_rng)
    open_count = len(open_train) if shots is None else min(len(open_train), OPEN_PER_SHOT * shots)
    open_idx = np.sort(compile_rng.permutation(open_train)[:open_count])
    pool = np.flatnonzero(splits != "train")
    split = roles(labels, pool, ROLE_FRACTIONS, np.random.default_rng([dataset_code, seed, 0]))
    return compile_idx, open_idx, split


def build_modules(x, labels, domains, compile_idx, open_idx, background_mean):
    """The flat module and the domain library: as shipped (leave-one-cluster-out lambda), and
    with lambda by exact leave-one-out both plain and with a learned ABSTAIN column."""
    def build(name, members, x_open, select_penalty):
        classes = sorted(set(labels[members]))
        index = {c: i for i, c in enumerate(classes)}
        return compile_embed_head(name, x[members], np.array([index[c] for c in labels[members]]), classes,
                                  background_mean, x_open, select_penalty)

    variants = (("_shipped", None, ridge.loco_penalty), ("", None, ridge.loo_penalty),
                ("_abstain", x[open_idx], ridge.loo_penalty))
    built = {}
    for suffix, x_open, select_penalty in variants:
        built["flat" + suffix] = build("flat", compile_idx, x_open, select_penalty)
        built["library" + suffix] = [build(domain, compile_idx[domains[compile_idx] == domain], x_open, select_penalty)
                                     for domain in sorted(set(domains[compile_idx]))]
    return built


def answers_of(module, x):
    return np.array(module.classes, dtype=object)[module.predict(x)]


def fixed(module_or_library, x):
    """v1's own decision: the answer, or None where it defers."""
    if isinstance(module_or_library, list):
        chosen, column = v1_route(module_or_library, x)
        return np.array([module_or_library[k].classes[c] if k >= 0 else None for k, c in zip(chosen, column)],
                        dtype=object)
    decided = module_or_library.decide(x)
    classes = np.array(module_or_library.classes + (None,), dtype=object)
    return classes[decided]


def library_answers(library, x):
    """Every module's forced answer and top score, as (n, K) arrays."""
    return (np.stack([answers_of(m, x) for m in library], axis=1), np.stack([m.top_score(x) for m in library], axis=1))


def joint_features(modules, x):
    """The embedding beside every module's confidence (`Module.confidence`)."""
    return np.concatenate([x] + [m.confidence(x) for m in modules], axis=1)


def proposals(built, x, truth, split):
    """Every arm's proposal on every role. Routers are fitted on the tune role only, so their
    tune-role scores are leave-one-out scores: each tune row scored by a router that never saw it."""
    arms = {}
    flat, library = built["flat"], built["library"]
    x_tune, truth_tune = x[split["tune"]], truth[split["tune"]]
    flat_correct = (answers_of(flat, x_tune) == truth_tune)[:, None]
    library_correct = library_answers(library, x_tune)[0] == truth_tune[:, None]
    routers = {"flat_router": CorrectnessRouter.train(x_tune, flat_correct),
               "flat_router_joint": CorrectnessRouter.train(joint_features([flat], x_tune), flat_correct),
               "library_router": CorrectnessRouter.train(x_tune, library_correct),
               "library_router_joint": CorrectnessRouter.train(joint_features(library, x_tune), library_correct)}
    for role, idx in split.items():
        xr = x[idx]
        seen = role == "tune"

        def flat_score(name, features):
            return routers[name].training_scores[:, 0] if seen else routers[name].scores(features)[:, 0]

        def choice(name, features):
            return routers[name].choose(None if seen else features)

        arms.setdefault("flat/v1_shipped", {})[role] = Proposal(fixed(built["flat_shipped"], xr), None)
        arms.setdefault("flat/v1", {})[role] = Proposal(fixed(flat, xr), None)
        arms.setdefault("flat/v1_abstain", {})[role] = Proposal(fixed(built["flat_abstain"], xr), None)
        flat_answer = answers_of(flat, xr)
        arms.setdefault("flat/certified", {})[role] = Proposal(flat_answer, flat.top_score(xr))
        arms.setdefault("flat/router", {})[role] = Proposal(flat_answer, flat_score("flat_router", xr))
        flat_joint = flat_score("flat_router_joint", joint_features([flat], xr))
        arms.setdefault("flat/router_joint", {})[role] = Proposal(flat_answer, flat_joint)
        arms.setdefault("library/v1_shipped", {})[role] = Proposal(fixed(built["library_shipped"], xr), None)
        arms.setdefault("library/v1", {})[role] = Proposal(fixed(library, xr), None)
        arms.setdefault("library/v1_abstain", {})[role] = Proposal(fixed(built["library_abstain"], xr), None)
        answers, top = library_answers(library, xr)
        rows = np.arange(len(xr))
        best = top.argmax(axis=1)
        arms.setdefault("library/certified", {})[role] = Proposal(answers[rows, best], top[rows, best])
        chosen, score = choice("library_router", xr)
        arms.setdefault("library/router", {})[role] = Proposal(answers[rows, chosen], score)
        chosen, score = choice("library_router_joint", joint_features(library, xr))
        arms.setdefault("library/router_joint", {})[role] = Proposal(answers[rows, chosen], score)
    return arms, {name: router.fit for name, router in routers.items()}


def outcome(answered, wrong, is_open):
    coverage, risk, n, errors = certify.selective_risk(answered, wrong)
    return {"coverage": coverage, "risk": risk, "answered": n, "errors": errors,
            "risk_upper_95": certify.upper_bound(errors, n, DELTA),
            "open_acceptance": float(answered[is_open].mean()) if is_open.any() else None,
            "in_scope_coverage": float(answered[~is_open].mean())}


def oracle_coverage(score, wrong, epsilon):
    """The largest coverage whose test risk is <= epsilon, choosing the threshold with the test
    labels: an upper reference for what a certificate could reach, never a result."""
    coverage, risk = certify.risk_coverage(score, wrong)
    ok = risk <= epsilon
    return float(coverage[ok].max()) if ok.any() else 0.0


def evaluate(arm, proposal, truth, is_open, split):
    """One row per epsilon for scored arms (each with its certificate), one row for v1 arms."""
    test, test_truth, test_open = proposal["test"], truth[split["test"]], is_open[split["test"]]
    if test.score is None:
        answered = np.array([a is not None for a in test.answer])
        return [{"arm": arm, "epsilon": None, **outcome(answered, answered & (test.answer != test_truth), test_open)}]
    certify_truth = truth[split["certify"]]
    rows = []
    for epsilon in EPSILONS:
        tune = proposal["tune"]
        grid = certify.threshold_grid(tune.score, tune.answer != truth[split["tune"]], len(split["certify"]),
                                      epsilon, DELTA)
        certificate = certify.learn_then_test(proposal["certify"].score,
                                              proposal["certify"].answer != certify_truth, grid, epsilon, DELTA)
        answered = certificate.answers(test.score)
        wrong_if_answered = test.answer != test_truth
        row = {"arm": arm, "epsilon": epsilon, **outcome(answered, answered & wrong_if_answered, test_open)}
        row |= {"certified": certificate.threshold is not None,
                "valid": row["risk"] <= epsilon if certificate.threshold is not None else None,
                "certificate": {"threshold": certificate.threshold, "answered": certificate.answered,
                                "errors": certificate.errors, "bound": certificate.bound},
                "aurc": certify.aurc(test.score, wrong_if_answered),
                "oracle_coverage": oracle_coverage(test.score, wrong_if_answered, epsilon)}
        rows.append(row)
    return rows


def run_dataset(name, embedder, background_mean, seeds, shots_levels):
    dataset = datasets.load(name)
    x = embedder.embed(dataset.texts).astype(np.float64)
    labels, domains, splits = (dataset.column(f) for f in ("label", "domain", "split"))
    is_open = labels == datasets.OPEN
    rows = []
    for shots in shots_levels:
        for seed in range(seeds):
            started = time.perf_counter()
            compile_idx, open_idx, split = draw(labels, splits, is_open, DATASET_CODES[name], seed, shots)
            built = build_modules(x, labels, domains, compile_idx, open_idx, background_mean)
            arms, router_fits = proposals(built, x, labels, split)
            context = {"dataset": name, "shots": shots, "seed": seed, "compile_examples": len(compile_idx),
                       "open_examples": len(open_idx), "roles": {r: len(i) for r, i in split.items()},
                       "flat_lambda": built["flat"].fit["ridge_lambda"],
                       "flat_lambda_shipped": built["flat_shipped"].fit["ridge_lambda"],
                       "router_lambdas": {k: f["ridge_lambda"] for k, f in router_fits.items()}}
            for arm, proposal in arms.items():
                rows += [context | row for row in evaluate(arm, proposal, labels, is_open, split)]
            log(f"{name} shots={shots} seed={seed}: {len(compile_idx)} compile + {len(open_idx)} prose, "
                f"{len(built['library'])} library modules, {time.perf_counter() - started:.1f} s")
    return dataset, rows


def summarise(rows):
    """Per (dataset, shots, arm, epsilon): means with 95% intervals over seeds, certificate
    validity; plus paired coverage differences at the primary epsilon."""
    keys = sorted({(r["dataset"], r["shots"] or 0, r["arm"], r["epsilon"] or 0) for r in rows})
    summary = []
    for dataset, shots, arm, epsilon in keys:
        group = [r for r in rows if (r["dataset"], r["shots"] or 0, r["arm"], r["epsilon"] or 0)
                 == (dataset, shots, arm, epsilon)]
        entry = {"dataset": dataset, "shots": shots or None, "arm": arm, "epsilon": epsilon or None,
                 "seeds": len(group)}
        for metric in ("coverage", "risk", "open_acceptance", "in_scope_coverage", "aurc", "oracle_coverage"):
            mean, half = report.mean_interval([r.get(metric) for r in group])
            entry[metric] = {"mean": mean, "ci95": half}
        if epsilon:
            certified = [r for r in group if r["certified"]]
            entry["certified_seeds"] = len(certified)
            entry["valid_seeds"] = sum(bool(r["valid"]) for r in certified)
        summary.append(entry)
    paired = []
    for dataset, shots in sorted({(r["dataset"], r["shots"] or 0) for r in rows}):
        for better, baseline in COMPARISONS:
            def coverage(arm):
                return {r["seed"]: r["coverage"] for r in rows if r["dataset"] == dataset
                        and (r["shots"] or 0) == shots and r["arm"] == arm and r["epsilon"] == PRIMARY_EPSILON}
            a, b = coverage(better), coverage(baseline)
            mean, half = report.mean_interval([a[s] - b[s] for s in sorted(a) if s in b])
            paired.append({"dataset": dataset, "shots": shots or None, "arm": better, "baseline": baseline,
                           "epsilon": PRIMARY_EPSILON, "coverage_difference": {"mean": mean, "ci95": half}})
    return summary, paired


def percent(stat):
    if stat["mean"] is None:
        return "-"
    return f"{100 * stat['mean']:5.1f}" + (f" ±{100 * stat['ci95']:4.1f}" if stat["ci95"] is not None else "")


def print_table(summary):
    print(f"{'dataset':9} {'shots':>5} {'arm':20} {'eps':>4} {'coverage %':>12} {'risk %':>12} "
          f"{'prose ans %':>12} {'valid':>6} {'oracle %':>9}")
    for e in summary:
        if e["epsilon"] not in (None, PRIMARY_EPSILON):
            continue
        valid = f"{e['valid_seeds']}/{e['certified_seeds']}" if e["epsilon"] else "-"
        print(f"{e['dataset']:9} {str(e['shots'] or 'all'):>5} {e['arm']:20} "
              f"{'-' if e['epsilon'] is None else format(e['epsilon'], '.0%'):>4} {percent(e['coverage']):>12} "
              f"{percent(e['risk']):>12} {percent(e['open_acceptance']):>12} {valid:>6} "
              f"{percent(e['oracle_coverage']):>9}")


def validity(rows):
    """Per decision and epsilon: certificates issued, those whose test risk stayed <= epsilon, and
    significant violations (the test risk's one-sided 95% lower bound above epsilon). Test risk
    is itself a sample, so a sound certificate near epsilon exceeds it often, but rarely
    significantly."""
    table = {}
    for row in rows:
        if row["epsilon"] is None or not row["certified"]:
            continue
        lower = 1.0 - certify.upper_bound(row["answered"] - row["errors"], row["answered"], DELTA)
        entry = table.setdefault((row["arm"].split("/")[1], row["epsilon"]), [0, 0, 0])
        entry[0] += 1
        entry[1] += row["risk"] <= row["epsilon"]
        entry[2] += lower > row["epsilon"]
    return table


def print_markdown(record, epsilons):
    """The research log's tables, generated from a result file so no number is copied by hand."""
    environment = record["environment"]
    print(f"Commit `{environment['git_commit'][:7]}`{' (dirty tree)' if environment['git_dirty'] else ''}, "
          f"{environment['platform']}, {record['protocol']['seeds']} seeds, delta {record['protocol']['delta']}.")
    print("\n**Certificate validity** (all datasets and compile sizes)\n")
    print("| decision | epsilon | certificates | test risk <= epsilon | significant violations |")
    print("|---|---|---|---|---|")
    for (decision, epsilon), (issued, held, violated) in sorted(validity(record["rows"]).items()):
        print(f"| {decision} | {epsilon:.0%} | {issued} | {held} | {violated} |")
    for dataset in record["protocol"]["datasets"]:
        shots_levels = sorted({e["shots"] or 0 for e in record["summary"] if e["dataset"] == dataset})
        for epsilon in epsilons:
            print(f"\n**{dataset}: certified coverage % at epsilon {epsilon:.0%}** (mean ± 95% interval over "
                  f"seeds; in brackets the test-label oracle, then seeds certified)\n")
            print("| arm | " + " | ".join(str(s or "all") + " per intent" for s in shots_levels) + " |")
            print("|---|" + "---|" * len(shots_levels))
            for arm in [f"{st}/{d}" for st in STRUCTURES for d in DECISIONS if d in SCORED]:
                cells = []
                for shots in shots_levels:
                    e = next(e for e in record["summary"] if (e["dataset"], e["shots"] or 0, e["arm"], e["epsilon"])
                             == (dataset, shots, arm, epsilon))
                    cells.append(f"{percent(e['coverage']).strip()} [{100 * e['oracle_coverage']['mean']:.1f}, "
                                 f"{e['certified_seeds']}/{record['protocol']['seeds']}]")
                label = arm + (" (exploratory)" if arm.split("/")[1] in EXPLORATORY else "")
                print(f"| {label} | " + " | ".join(cells) + " |")
        print(f"\n**{dataset}: v1 decision rules** (coverage % / test risk % / prose answered %)\n")
        print("| arm | " + " | ".join(str(s or "all") + " per intent" for s in shots_levels) + " |")
        print("|---|" + "---|" * len(shots_levels))
        for arm in [f"{st}/{d}" for st in STRUCTURES for d in DECISIONS if d not in SCORED]:
            cells = []
            for shots in shots_levels:
                e = next(e for e in record["summary"] if (e["dataset"], e["shots"] or 0, e["arm"], e["epsilon"])
                         == (dataset, shots, arm, None))
                cells.append(" / ".join(percent(e[m]).strip() for m in ("coverage", "risk", "open_acceptance")))
            print(f"| {arm} | " + " | ".join(cells) + " |")
        print(f"\n**{dataset}: paired coverage differences at epsilon {PRIMARY_EPSILON:.0%}** (points)\n")
        print("| comparison | " + " | ".join(str(s or "all") + " per intent" for s in shots_levels) + " |")
        print("|---|" + "---|" * len(shots_levels))
        for better, baseline in COMPARISONS:
            cells = []
            for shots in shots_levels:
                p = next(p for p in record["paired"] if (p["dataset"], p["shots"] or 0, p["arm"], p["baseline"])
                         == (dataset, shots, better, baseline))
                cells.append(percent(p["coverage_difference"]).strip())
            print(f"| {better} − {baseline} | " + " | ".join(cells) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--seeds", type=int, default=SEEDS)
    parser.add_argument("--out", default="r1_router", help="result file name under experiments/results/")
    parser.add_argument("--markdown", action="store_true", help="print the tables of an existing result file")
    parser.add_argument("--epsilons", default=f"{PRIMARY_EPSILON},0.05", help="certified tables to print")
    args = parser.parse_args()
    if args.markdown:
        record = json.loads((RESULTS / f"{args.out}.json").read_text(encoding="utf-8"))
        print_markdown(record, [float(e) for e in args.epsilons.split(",")])
        return
    names = args.datasets.split(",")
    # numpy's Accelerate BLAS on macOS raises divide/overflow flags inside matmul on finite data;
    # products were checked against plain summation (max error 2e-15), and Module guards every
    # output with an explicit finiteness check, so the flags carry no information.
    np.seterr(divide="ignore", over="ignore", invalid="ignore")
    embedder = Embedder()
    kb = compiler_module("kasc_build")
    background_mean = embedder.embed(list(kb.BACKGROUND_TEXTS)).astype(np.float64).mean(axis=0)
    record = {"experiment": "r1_router", "environment": report.environment(embedder.model_dir.name),
              "protocol": {"datasets": names, "shots": list(SHOTS), "seeds": args.seeds, "epsilons": list(EPSILONS),
                           "primary_epsilon": PRIMARY_EPSILON, "delta": DELTA, "roles": ROLE_FRACTIONS,
                           "open_per_shot": OPEN_PER_SHOT, "structures": list(STRUCTURES),
                           "module_lambda": "exact leave-one-out; v1_shipped arms: leave-one-cluster-out",
                           "exploratory_decisions": list(EXPLORATORY),
                           "decisions": list(DECISIONS)},
              "datasets": {}, "rows": []}
    for name in names:
        dataset, rows = run_dataset(name, embedder, background_mean, args.seeds, SHOTS)
        record["datasets"][name] = {"examples": len(dataset.examples), "domains": dataset.domains(),
                                    "sources": {k: {"url": s.url, "sha256": s.sha256, "license": s.license}
                                                for k, s in datasets.SOURCES[name].items()}}
        record["rows"] += rows
    record["summary"], record["paired"] = summarise(record["rows"])
    path = report.write(args.out, record)
    print_table(record["summary"])
    log(f"wrote {path}")


if __name__ == "__main__":
    main()
