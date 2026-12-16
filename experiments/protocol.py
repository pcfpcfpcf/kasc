"""The experiment protocol of docs/V2_PROPOSAL.md section 7.3, shared by every experiment: which
examples the compiler sees, the tune / certify / test roles, how an arm's answers are scored
(fixed rule or Learn-then-Test certificate), and how runs are summarised across seeds.
"""

from dataclasses import dataclass

import numpy as np

from experiments import certify, report
from experiments.embeddings import Embedder
from experiments.paths import compiler_module
from experiments.splits import per_label, roles

SEEDS = 5
EPSILONS = (0.01, 0.02, 0.05)
PRIMARY_EPSILON = 0.02
DELTA = 0.05
ROLE_FRACTIONS = {"tune": 0.2, "certify": 0.4, "test": 0.4}
# Prose examples in the compile set: this many per compile example per intent, at most all.
OPEN_PER_SHOT = 10
METRICS = ("coverage", "risk", "open_acceptance", "in_scope_coverage", "aurc", "oracle_coverage")


def prepare():
    """The embedder and the compiler's background mean (the Stage 2 gate's reference), for an
    experiment's entry point.

    numpy's Accelerate BLAS on macOS raises divide/overflow flags inside matmul on finite data;
    products were checked against plain summation (max error 2e-15), and `Module` guards every
    output with an explicit finiteness check, so those flags are silenced here."""
    np.seterr(divide="ignore", over="ignore", invalid="ignore")
    embedder = Embedder()
    texts = list(compiler_module("kasc_build").BACKGROUND_TEXTS)
    return embedder, embedder.embed(texts).astype(np.float64).mean(axis=0)


@dataclass
class Proposal:
    """What an arm would answer on every example of a role, and (for scored arms) how sure it is.
    `answer` is None where a fixed-threshold arm defers."""

    answer: np.ndarray
    score: np.ndarray | None


def draw(labels, splits, is_open, dataset_code, seed, shots):
    """Compile indices, prose compile indices and the tune/certify/test roles of one draw. The
    roles depend only on the dataset and seed, so every compile size and every arm is scored on
    the same test set."""
    compile_rng = np.random.default_rng([dataset_code, seed, 1, shots or 0])
    train = np.flatnonzero((splits == "train") & ~is_open)
    open_train = np.flatnonzero((splits == "train") & is_open)
    compile_idx = per_label(labels, train, shots, compile_rng)
    open_count = len(open_train) if shots is None else min(len(open_train), OPEN_PER_SHOT * shots)
    open_idx = np.sort(compile_rng.permutation(open_train)[:open_count])
    pool = np.flatnonzero(splits != "train")
    split = roles(labels, pool, ROLE_FRACTIONS, np.random.default_rng([dataset_code, seed, 0]))
    return compile_idx, open_idx, split


def answers_of(module, x):
    """The module's forced answer (its best answer column) as label strings."""
    return np.array(module.classes, dtype=object)[module.predict(x)]


def decided_answers(module, x):
    """kascd's own decision (`Module.decide`) as label strings: the answer, or None where the
    module defers."""
    return np.array(module.classes + (None,), dtype=object)[module.decide(x)]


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


def evaluate(arm, proposal, truth, is_open, split, epsilons=EPSILONS):
    """Rows for one arm. A fixed-rule arm (no scores) gets one row; a scored arm gets one row
    per epsilon, each with the Learn-then-Test certificate its certify-role scores earn."""
    test, test_truth, test_open = proposal["test"], truth[split["test"]], is_open[split["test"]]
    if test.score is None:
        answered = np.array([a is not None for a in test.answer])
        return [{"arm": arm, "epsilon": None, **outcome(answered, answered & (test.answer != test_truth), test_open)}]
    certify_truth = truth[split["certify"]]
    rows = []
    for epsilon in epsilons:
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


def group_key(row):
    """(dataset, shots, arm, epsilon) with None as 0, so keys sort: 'all' (None) shots first."""
    return row["dataset"], row["shots"] or 0, row["arm"], row["epsilon"] or 0


def summarise(rows, metrics=METRICS):
    """Per (dataset, shots, arm, epsilon): every metric's mean with its 95% interval over seeds,
    and for certified rows how many seeds were certified and stayed valid on test."""
    summary = []
    for dataset, shots, arm, epsilon in sorted({group_key(r) for r in rows}):
        group = [r for r in rows if group_key(r) == (dataset, shots, arm, epsilon)]
        entry = {"dataset": dataset, "shots": shots or None, "arm": arm, "epsilon": epsilon or None,
                 "seeds": len(group)}
        for metric in metrics:
            mean, half = report.mean_interval([r.get(metric) for r in group])
            entry[metric] = {"mean": mean, "ci95": half}
        if epsilon:
            certified = [r for r in group if r["certified"]]
            entry["certified_seeds"] = len(certified)
            entry["valid_seeds"] = sum(bool(r["valid"]) for r in certified)
        summary.append(entry)
    return summary


def paired(rows, comparisons, epsilon=PRIMARY_EPSILON):
    """Per (dataset, shots) and (arm, baseline): the coverage difference seed by seed (same
    draws), as a mean with its 95% interval."""
    differences = []
    for dataset, shots in sorted({(r["dataset"], r["shots"] or 0) for r in rows}):
        def coverage(arm):
            return {r["seed"]: r["coverage"] for r in rows if r["dataset"] == dataset
                    and (r["shots"] or 0) == shots and r["arm"] == arm and r["epsilon"] == epsilon}
        for better, baseline in comparisons:
            a, b = coverage(better), coverage(baseline)
            mean, half = report.mean_interval([a[s] - b[s] for s in sorted(a) if s in b])
            differences.append({"dataset": dataset, "shots": shots or None, "arm": better, "baseline": baseline,
                                "epsilon": epsilon, "coverage_difference": {"mean": mean, "ci95": half}})
    return differences


def validity(rows):
    """Per (decision, epsilon): certificates issued, those whose test risk stayed <= epsilon, and
    significant violations (the test risk's one-sided 95% lower bound above epsilon). Test risk
    is itself a sample, so a sound certificate near epsilon exceeds it often, but rarely
    significantly. The decision is the part of the arm after its last '/'."""
    table = {}
    for row in rows:
        if row["epsilon"] is None or not row["certified"]:
            continue
        lower = 1.0 - certify.upper_bound(row["answered"] - row["errors"], row["answered"], DELTA)
        entry = table.setdefault((row["arm"].split("/")[-1], row["epsilon"]), [0, 0, 0])
        entry[0] += 1
        entry[1] += row["risk"] <= row["epsilon"]
        entry[2] += lower > row["epsilon"]
    return table


def percent(stat):
    """A summary statistic as 'mean ±half' in percent; '-' when there is none."""
    if stat["mean"] is None:
        return "-"
    return f"{100 * stat['mean']:5.1f}" + (f" ±{100 * stat['ci95']:4.1f}" if stat["ci95"] is not None else "")


def shots_columns(summary):
    """The compile sizes in a summary, 'all' (stored as None, sorted as 0) first, and their
    markdown header cells."""
    levels = sorted({e["shots"] or 0 for e in summary})
    return levels, " | ".join(f"{s or 'all'} per intent" for s in levels)


def summary_entry(summary, dataset, shots, arm, epsilon):
    """One (dataset, shots, arm, epsilon) entry of `summarise`; shots 0 means 'all'."""
    return next(e for e in summary if (e["dataset"], e["shots"] or 0, e["arm"], e["epsilon"])
                == (dataset, shots, arm, epsilon))


def print_coverage_tables(record, arms, epsilons):
    """Certified coverage per dataset, arm and compile size as markdown, one table per epsilon."""
    summary = record["summary"]
    levels, header = shots_columns(summary)
    for epsilon in epsilons:
        print(f"\n**Certified coverage % at epsilon {epsilon:.0%}** (mean ± 95% interval over seeds; in brackets the "
              f"test-label oracle, then seeds certified)\n")
        print(f"| dataset | arm | {header} |")
        print("|---|---|" + "---|" * len(levels))
        for name in record["protocol"]["conditions"]:
            for arm in arms:
                cells = [f"{percent(e['coverage']).strip()} [{100 * e['oracle_coverage']['mean']:.1f}, "
                         f"{e['certified_seeds']}/{e['seeds']}]"
                         for e in (summary_entry(summary, name, shots, arm, epsilon) for shots in levels)]
                print(f"| {name} | {arm} | " + " | ".join(cells) + " |")


def print_paired_table(record, comparisons, epsilon):
    """`paired` coverage differences per comparison, dataset and compile size, as markdown."""
    levels, header = shots_columns(record["summary"])
    print(f"\n**Paired coverage differences at epsilon {epsilon:.0%}** (points)\n")
    print(f"| comparison | dataset | {header} |")
    print("|---|---|" + "---|" * len(levels))
    for arm, baseline in comparisons:
        for name in record["protocol"]["conditions"]:
            cells = [percent(next(p for p in record["paired"] if (p["dataset"], p["shots"] or 0, p["arm"],
                                                                   p["baseline"]) == (name, shots, arm, baseline))
                             ["coverage_difference"]).strip() for shots in levels]
            print(f"| {arm} − {baseline} | {name} | " + " | ".join(cells) + " |")


def print_validity(rows):
    """The certificate validity table (`validity`) as markdown."""
    print("\n**Certificate validity** (all datasets and compile sizes)\n")
    print("| decision | epsilon | certificates | test risk <= epsilon | significant violations |")
    print("|---|---|---|---|---|")
    for (decision, epsilon), (issued, held, violated) in sorted(validity(rows).items()):
        print(f"| {decision} | {epsilon:.0%} | {issued} | {held} | {violated} |")
