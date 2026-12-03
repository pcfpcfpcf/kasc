"""G2: how should a module leave upstream the requests it must not answer? (docs/V2_PROPOSAL.md
7.4, pre-registered before any run.)

One flat `embed_head` per route, lambda by exact leave-one-out. Fixed rules, reported but not
certified:

  v1             the Stage 2 gate, then decide_min
  v1_abstain     the same on the module with a learned ABSTAIN column

Learn-then-Test certified arms:

  certified      the top score (v2's selector since R1b)
  gated          the top score where the Stage 2 gate is open
  abstain        the module with an ABSTAIN column fitted on the compile split's prose traces;
                 it answers where an answer column beats ABSTAIN (as kascd decides) and is
                 scored by its top answer score
  abstain_refit  the abstain module recompiled on the compile and tune splits together, so it
                 sees the routers' traffic; its tune scores are leave-one-out
  router_joint   R1b's router over the plain module, fitted on the tune split
  joint          the same router over the abstain module, also reading its ABSTAIN score

Data: D3 coding-agent turns, MASSIVE and CLINC150 (prose in their traces) and the D2 guardrail
(every prompt in scope; obfuscated probes labelled OPEN). Compile sizes 10, 30 and all per
intent; seeds 10-14. Hypotheses H1-H4 are judged at all per intent, epsilon 5% (`verdict`).

    .venv/bin/python -m experiments.g2_abstention
    .venv/bin/python -m experiments.g2_abstention --markdown   # tables and verdict, from the result file
"""

import argparse
import json
import sys
import time

import numpy as np

from experiments import datasets, report
from experiments.modules import compile_embed_head
from experiments.paths import RESULTS
from experiments.protocol import (DELTA, EPSILONS, ROLE_FRACTIONS, Proposal, answers_of, decided_answers, draw,
                                  evaluate, paired, percent, prepare, print_validity, summarise, validity)
from experiments.routers import CorrectnessRouter, joint_features

CONDITIONS = ("agent_turns", "massive", "clinc150", "guardrail")
PROSE_TRACES = ("agent_turns", "massive", "clinc150")  # datasets whose compile split holds prose
SEEDS = range(10, 15)
SHOTS = (10, 30, None)
FIXED = ("v1", "v1_abstain")
SCORED = ("certified", "gated", "abstain", "abstain_refit", "router_joint", "joint")
COMPARISONS = (("abstain", "certified"), ("joint", "abstain"), ("joint", "abstain_refit"), ("gated", "certified"),
               ("router_joint", "certified"), ("joint", "router_joint"), ("abstain_refit", "abstain"))
# Below every clipped score: a request a rule refuses outright is never answered.
REFUSED = -1.0
# The pre-registered judgement.
DECISION_EPSILON = 0.05
DECISION_SHOTS = None
MIN_GAIN = 0.03           # H1 and H2
MAX_LOSS = 0.03           # H1
MIN_PROSE_DATASETS = 2    # H1
MIN_ROUTER_DATASETS = 2   # H2
MIN_CERTIFIED_SEEDS = 4   # H3
MAX_OPEN_ACCEPTANCE = 0.05  # H3: v1's 95% out-of-domain abstention bar
MAX_RISK = 0.05           # H3
MAX_GATE_GAIN = 0.01      # H4
OBFUSCATED_DATASET = "guardrail"


def log(message):
    print(f"g2: {message}", file=sys.stderr, flush=True)


def answer_score(outputs, abstain):
    """kascd's reading of a module's outputs: the top answer score where an answer column beats
    the ABSTAIN column, REFUSED where ABSTAIN wins (argmax keeps the first of tied columns)."""
    top = outputs[:, :abstain].max(axis=1)
    return np.where(outputs[:, abstain] > top, REFUSED, top)


def label_index(labels, members):
    classes = sorted(set(labels[members]))
    index = {c: i for i, c in enumerate(classes)}
    return classes, np.array([index[c] for c in labels[members]])


def build(x, labels, is_open, compile_idx, open_idx, split, background_mean):
    """The plain, abstain and refit modules of one draw, the refit's leave-one-out tune-role
    outputs (rows in split["tune"] order), and both routers."""
    def module(members, open_members, **options):
        classes, targets = label_index(labels, members)
        return compile_embed_head("flat", x[members], targets, classes, background_mean,
                                  x[open_members] if len(open_members) else None, **options)

    tune = split["tune"]
    tune_labelled, tune_open = tune[~is_open[tune]], tune[is_open[tune]]
    modules = {"plain": module(compile_idx, []), "abstain": module(compile_idx, open_idx),
               "refit": module(np.concatenate([compile_idx, tune_labelled]), np.concatenate([open_idx, tune_open]),
                               training_outputs=True)}
    fit_rows = np.concatenate([compile_idx, tune_labelled, open_idx, tune_open])
    position = {row: k for k, row in enumerate(fit_rows)}
    refit_tune_outputs = modules["refit"].training_outputs[[position[row] for row in tune]]
    x_tune, truth = x[tune], labels[tune]
    routers = {name: CorrectnessRouter.train(joint_features([modules[base]], x_tune),
                                             (answers_of(modules[base], x_tune) == truth)[:, None])
               for name, base in (("router_joint", "plain"), ("joint", "abstain"))}
    return modules, refit_tune_outputs, routers


def proposals(modules, refit_tune_outputs, routers, x, split):
    """Every arm's proposal on every role. Fitted on the tune role, the refit module and both
    routers score their own tune rows by leave-one-out."""
    plain, abstain, refit = modules["plain"], modules["abstain"], modules["refit"]
    bases = {"router_joint": plain, "joint": abstain}
    arms = {arm: {} for arm in FIXED + SCORED}
    for role, idx in split.items():
        xr, seen = x[idx], role == "tune"
        arms["v1"][role] = Proposal(decided_answers(plain, xr), None)
        arms["v1_abstain"][role] = Proposal(decided_answers(abstain, xr), None)
        plain_answer, top = answers_of(plain, xr), plain.top_score(xr)
        arms["certified"][role] = Proposal(plain_answer, top)
        arms["gated"][role] = Proposal(plain_answer, np.where(plain.confidence(xr)[:, 2] > 0, top, REFUSED))
        arms["abstain"][role] = Proposal(answers_of(abstain, xr), answer_score(abstain.outputs(xr), abstain.abstain))
        refit_outputs = refit_tune_outputs if seen else refit.outputs(xr)
        refit_answer = np.array(refit.classes, dtype=object)[refit_outputs[:, :refit.abstain].argmax(axis=1)]
        arms["abstain_refit"][role] = Proposal(refit_answer, answer_score(refit_outputs, refit.abstain))
        for name, base in bases.items():
            score = routers[name].training_scores if seen else routers[name].scores(joint_features([base], xr))
            arms[name][role] = Proposal(answers_of(base, xr), score[:, 0])
    return arms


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
            modules, refit_tune_outputs, routers = build(x, labels, is_open, compile_idx, open_idx, split,
                                                         background_mean)
            context = {"dataset": name, "shots": shots, "seed": seed, "compile_examples": len(compile_idx),
                       "open_examples": len(open_idx), "roles": {r: len(i) for r, i in split.items()},
                       "lambdas": {k: m.fit["ridge_lambda"] for k, m in modules.items()},
                       "router_lambdas": {k: r.fit["ridge_lambda"] for k, r in routers.items()}}
            for arm, proposal in proposals(modules, refit_tune_outputs, routers, x, split).items():
                rows += [context | row for row in evaluate(arm, proposal, labels, is_open, split)]
            log(f"{name} shots={shots} seed={seed}: {len(compile_idx)} compile + {len(open_idx)} prose, "
                f"{time.perf_counter() - started:.1f} s")
    return dataset, rows


def decision_rows(record, dataset, arm):
    return [r for r in record["rows"] if (r["dataset"], r["shots"], r["arm"]) == (dataset, DECISION_SHOTS, arm)
            and r["epsilon"] in (None, DECISION_EPSILON)]


def verdict(record):
    """The pre-registered judgement of H1-H4 at the decision point (docs/V2_PROPOSAL.md 7.4)."""
    names = record["protocol"]["conditions"]
    gain = {(p["arm"], p["baseline"], p["dataset"]): p["coverage_difference"]["mean"] for p in record["paired"]
            if p["shots"] == DECISION_SHOTS}

    def gains(arm, baseline):
        return {name: gain[(arm, baseline, name)] for name in names}

    abstain_gains = gains("abstain", "certified")
    abstain_winners = sorted(n for n in names if n in PROSE_TRACES and abstain_gains[n] >= MIN_GAIN)
    h1 = {"gains": abstain_gains, "datasets_gaining": abstain_winners,
          "holds": len(abstain_winners) >= MIN_PROSE_DATASETS and min(abstain_gains.values()) >= -MAX_LOSS}
    over_abstain, over_refit = gains("joint", "abstain"), gains("joint", "abstain_refit")
    router_winners = sorted(n for n in names if over_abstain[n] >= MIN_GAIN and over_refit[n] >= MIN_GAIN)
    h2 = {"gains_over_abstain": over_abstain, "gains_over_abstain_refit": over_refit,
          "datasets_gaining": router_winners, "holds": len(router_winners) >= MIN_ROUTER_DATASETS}
    h3 = None
    if OBFUSCATED_DATASET in names:
        joint = [r for r in decision_rows(record, OBFUSCATED_DATASET, "joint") if r["certified"]]
        v1 = decision_rows(record, OBFUSCATED_DATASET, "v1")
        # Open acceptance over the certified seeds only: an uncertified seed answers nothing.
        joint_open = float(np.mean([r["open_acceptance"] for r in joint])) if joint else None
        v1_risk, v1_open = (float(np.mean([r[k] for r in v1])) for k in ("risk", "open_acceptance"))
        joint_holds = len(joint) >= MIN_CERTIFIED_SEEDS and joint_open <= MAX_OPEN_ACCEPTANCE
        h3 = {"joint_certified_seeds": len(joint), "joint_open_acceptance": joint_open, "v1_risk": v1_risk,
              "v1_open_acceptance": v1_open,
              "holds": joint_holds and (v1_risk > MAX_RISK or v1_open > MAX_OPEN_ACCEPTANCE)}
    gate_gains = gains("gated", "certified")
    h4 = {"gains": gate_gains, "holds": max(gate_gains.values()) < MAX_GATE_GAIN}
    violations = sum(entry[2] for entry in validity(record["rows"]).values())
    return {"H1": h1, "H2": h2, "H3": h3, "H4": h4, "significant_violations": violations}


def print_markdown(record):
    """The research log's tables and verdict, generated from a result file."""
    environment = record["environment"]
    print(f"Commit `{environment['git_commit'][:7]}`{' (dirty tree)' if environment['git_dirty'] else ''}, "
          f"{environment['platform']}, seeds {record['protocol']['seeds']}, delta {record['protocol']['delta']}.")
    print_validity(record["rows"])
    summary = record["summary"]
    shots_levels = sorted({e["shots"] or 0 for e in summary})
    header = " | ".join(f"{s or 'all'} per intent" for s in shots_levels)

    def entry(name, shots, arm, epsilon):
        return next(e for e in summary if (e["dataset"], e["shots"] or 0, e["arm"], e["epsilon"])
                    == (name, shots, arm, epsilon))

    for epsilon in (DECISION_EPSILON, 0.02):
        print(f"\n**Certified coverage % at epsilon {epsilon:.0%}** (mean ± 95% interval over seeds; in brackets the "
              f"test-label oracle, then seeds certified)\n")
        print(f"| dataset | arm | {header} |")
        print("|---|---|" + "---|" * len(shots_levels))
        for name in record["protocol"]["conditions"]:
            for arm in SCORED:
                cells = [f"{percent(e['coverage']).strip()} [{100 * e['oracle_coverage']['mean']:.1f}, "
                         f"{e['certified_seeds']}/{e['seeds']}]"
                         for e in (entry(name, shots, arm, epsilon) for shots in shots_levels)]
                print(f"| {name} | {arm} | " + " | ".join(cells) + " |")
    print(f"\n**Requests no module may answer, answered locally %** (open acceptance; certified arms at epsilon "
          f"{DECISION_EPSILON:.0%}, all per intent; fixed rules also show coverage / test risk %)\n")
    print("| dataset | " + " | ".join(FIXED + SCORED) + " |")
    print("|---|" + "---|" * len(FIXED + SCORED))
    for name in record["protocol"]["conditions"]:
        cells = []
        for arm in FIXED + SCORED:
            e = entry(name, 0, arm, None if arm in FIXED else DECISION_EPSILON)
            cell = percent(e["open_acceptance"]).strip()
            if arm in FIXED:
                cell += f" ({percent(e['coverage']).strip()} / {percent(e['risk']).strip()})"
            cells.append(cell)
        print(f"| {name} | " + " | ".join(cells) + " |")
    print(f"\n**Paired coverage differences at epsilon {DECISION_EPSILON:.0%}** (points)\n")
    print(f"| comparison | dataset | {header} |")
    print("|---|---|" + "---|" * len(shots_levels))
    for arm, baseline in COMPARISONS:
        for name in record["protocol"]["conditions"]:
            cells = [percent(next(p for p in record["paired"] if (p["dataset"], p["shots"] or 0, p["arm"],
                                                                   p["baseline"]) == (name, shots, arm, baseline))
                             ["coverage_difference"]).strip() for shots in shots_levels]
            print(f"| {arm} − {baseline} | {name} | " + " | ".join(cells) + " |")
    print_verdict(record["verdict"])


def print_verdict(result):
    def points(gains):
        return ", ".join(f"{name} {100 * gain:+.1f}" for name, gain in gains.items())

    def holds(h):
        return "**holds**" if h["holds"] else "**does not hold**"

    h1, h2, h3, h4 = (result[k] for k in ("H1", "H2", "H3", "H4"))
    print(f"\n**Verdict** (all per intent, epsilon {DECISION_EPSILON:.0%}; {result['significant_violations']} "
          f"significant violations)\n")
    print(f"- H1 {holds(h1)}: abstain − certified {points(h1['gains'])}; ≥ {MIN_GAIN:.0%} on "
          f"{len(h1['datasets_gaining'])} prose datasets ({', '.join(h1['datasets_gaining']) or 'none'}).")
    print(f"- H2 {holds(h2)}: joint − abstain {points(h2['gains_over_abstain'])}; joint − abstain_refit "
          f"{points(h2['gains_over_abstain_refit'])}; ≥ {MIN_GAIN:.0%} over both on "
          f"{len(h2['datasets_gaining'])} datasets ({', '.join(h2['datasets_gaining']) or 'none'}).")
    if h3:
        joint_open = "-" if h3["joint_open_acceptance"] is None else f"{100 * h3['joint_open_acceptance']:.1f}%"
        print(f"- H3 {holds(h3)}: joint certified {h3['joint_certified_seeds']}/5 seeds, answering {joint_open} of "
              f"the obfuscated probes; v1 runs at {100 * h3['v1_risk']:.1f}% risk and answers "
              f"{100 * h3['v1_open_acceptance']:.1f}% of them.")
    print(f"- H4 {holds(h4)}: gated − certified {points(h4['gains'])}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--conditions", default=",".join(CONDITIONS))
    parser.add_argument("--seeds", default=f"{SEEDS.start}-{SEEDS.stop - 1}", help="an inclusive range, e.g. 10-14")
    parser.add_argument("--out", default="g2_abstention", help="result file name under experiments/results/")
    parser.add_argument("--markdown", action="store_true", help="print the tables of an existing result file")
    args = parser.parse_args()
    if args.markdown:
        print_markdown(json.loads((RESULTS / f"{args.out}.json").read_text(encoding="utf-8")))
        return
    names = args.conditions.split(",")
    first, last = (int(s) for s in args.seeds.split("-"))
    seeds = list(range(first, last + 1))
    embedder, background_mean = prepare()
    record = {"experiment": "g2_abstention", "environment": report.environment(embedder.model_dir.name),
              "protocol": {"conditions": names, "shots": list(SHOTS), "seeds": seeds, "epsilons": list(EPSILONS),
                           "delta": DELTA, "roles": ROLE_FRACTIONS, "arms": list(FIXED + SCORED),
                           "decision": {"epsilon": DECISION_EPSILON, "shots": DECISION_SHOTS, "min_gain": MIN_GAIN,
                                        "max_loss": MAX_LOSS, "min_prose_datasets": MIN_PROSE_DATASETS,
                                        "min_router_datasets": MIN_ROUTER_DATASETS,
                                        "min_certified_seeds": MIN_CERTIFIED_SEEDS,
                                        "max_open_acceptance": MAX_OPEN_ACCEPTANCE, "max_risk": MAX_RISK,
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
