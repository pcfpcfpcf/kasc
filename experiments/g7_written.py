"""G7: can a frontier model write the module of a free-text route? (docs/V2_PROPOSAL.md 7.4,
pre-registered before any synthesis.)

U1's two free-text routes, `voice_router` (MASSIVE, 18 skills) and `injection_guard` (INJECTION or
SAFE), with the replies Claude Opus 5.5 gave in U1 standing as the upstream's. Per seed, a
permutation of a route's requests: the first n are what kascd has seen when it compiles (n = 559,
its min_samples at epsilon 2%; and 1,118), 40% of each request's draws make it a certify sample,
and the rest of the route is the test role. Claude Opus 5.5 is shown what `ask_for_spec` shows
(64 fit traces) and writes the module in one of two forms (experiments/written.py):

  examples      16-48 user messages per class; the centred means of their embeddings are the head
  phrases       phrase features and a decision table over them, compiled into exact layers

and, added before the main synthesis (amendment), examples_own: the examples reply without the
messages that copy a shown trace. They are compared against what kascd fits today, and a control:

  fit           embed_head: ridge on the fit traces' embeddings, lambda by leave-one-out, Stage 2 gate
  fit_centroid  the examples arm's compiler on the fit traces

System mode certifies each arm on what it would have in kascd (fitted arms: the certify samples;
written arms: every seen trace not shown to the model); equal mode certifies every arm on the
certify samples. Every module is stored and read back as kascd stores it.

    .venv/bin/python -m experiments.g7_written --synthesize --pilot   # one request per route and arm
    .venv/bin/python -m experiments.g7_written --pilot                # the pilot's modules built; no scores
    .venv/bin/python -m experiments.g7_written --synthesize           # asks Opus 5.5 (Message Batches); spends
    .venv/bin/python -m experiments.g7_written                        # builds, certifies, scores; free
    .venv/bin/python -m experiments.g7_written --markdown             # tables and verdict, from the result file

Synthesis is capped: a batch is sent only if what was spent (pilot included) plus its worst case
stays within BUDGET_USD. Replies are kept in experiments/results/g7_replies.json.
"""

import argparse
import json
import sys
import tempfile
import time
import zlib
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from experiments import report, written
from experiments.batches import EFFORT, MAX_TOKENS, MODEL, cost, load_replies, send, spent_in
from experiments.embeddings import embedder_dir
from experiments.generators import app
from experiments.modules import compile_rows
from experiments.paths import CACHE, RESULTS, compiler_module
from experiments.protocol import prepare

kc, kt = compiler_module("kasc_certify"), compiler_module("kasc_table")
worker, synth = compiler_module("kasc_compile_worker"), compiler_module("kasc_synth")

ROUTES = ("voice_router", "injection_guard")
SEEDS = (0, 1, 2, 3, 4)
PILOT_SEED = 99  # outside SEEDS: its replies check the format and the cost, and are never scored
# kascd's min_samples at epsilon 2%, delta 5% (src/compiler.rs), where U1 first compiled; and twice it.
SEEN = (559, 1118)
PRIMARY_SEEN = 559
CERTIFY_SHARE = 0.4  # src/compiler.rs
PROMPT_EXAMPLES = worker.PROMPT_EXAMPLES
FITTED_ARMS = ("fit", "fit_centroid")
WRITTEN_ARMS = ("examples", "phrases")
# Added before the main synthesis (amendment, docs/V2_PROPOSAL.md 7.4): the examples reply without
# the messages that copy a shown trace. Reported without a hypothesis.
EXPLORATORY_ARMS = ("examples_own",)
MODEL_ARMS = WRITTEN_ARMS + EXPLORATORY_ARMS
ARMS = FITTED_ARMS + MODEL_ARMS
MODES = ("system", "equal")
PRIMARY_MODE = "system"
EPSILONS = (0.01, 0.02, 0.05)
PRIMARY_EPSILON = 0.02
DELTA = 0.05
REFUSED = worker.REFUSED
BUDGET_USD = 4.00
H1_MIN_SEEDS = 4
H2_MIN_GAIN = 0.10

U1_REQUESTS = RESULTS / "u1_requests.jsonl"
REPLIES = RESULTS / "g7_replies.json"
PILOT_REPLIES = CACHE / "g7" / "pilot_replies.json"
RESULT_NAME = "g7_written"

HEADER = """\
You are kascd's compiler. Traced requests to one LLM route are listed below with the upstream
model's replies. Write a small module that reproduces them. kascd answers a request with the
module only above a threshold certified on later traffic to be wrong on at most 2% of the
requests it answers; every other request goes to the upstream model."""
FORMATS = {"examples": written.EXAMPLES_FORMAT, "phrases": written.PHRASES_FORMAT}


def log(message):
    print(f"g7: {message}", file=sys.stderr, flush=True)


# --- Routes and draws --------------------------------------------------------------------------


@dataclass(frozen=True)
class Route:
    name: str
    system: str
    texts: list
    replies: np.ndarray  # Claude's U1 reply to each request, "" for none


def load_routes():
    """Each route's requests in id order, with the reply Claude gave in U1."""
    with U1_REQUESTS.open() as lines:
        recorded = {r["id"]: r["reply"] for r in map(json.loads, lines)}
    requests = app.make(set(ROUTES))
    routes = []
    for name in ROUTES:
        mine = sorted((r for r in requests if r.route == name), key=lambda r: r.id)
        routes.append(Route(name, mine[0].system, [r.user for r in mine],
                            np.array([recorded[r.id] for r in mine], dtype=object)))
    return routes


@dataclass(frozen=True)
class Draw:
    """One seed's view of a route. The first n of `order` are what kascd has seen at n; `certify`
    marks kascd's certify samples, a role that does not change with n. `classes` and `shown` are
    fixed at PRIMARY_SEEN: the replies that recur among its fit traces, and the fit traces with a
    class reply shown to the writer."""

    order: np.ndarray
    certify: np.ndarray
    classes: tuple
    shown: np.ndarray

    def seen(self, n):
        return self.order[:n]

    def test(self, n):
        return self.order[n:]

    def certify_samples(self, n):
        seen = self.seen(n)
        return seen[self.certify[seen]]

    def fit(self, n, replies):
        """The fit traces with a class reply: what the fitted arms are compiled from."""
        seen = self.seen(n)
        return seen[~self.certify[seen] & np.isin(replies[seen], list(self.classes))]

    def unshown(self, n):
        seen = self.seen(n)
        return seen[~np.isin(seen, self.shown)]


def draw(route, seed):
    rng = np.random.default_rng(zlib.crc32(f"g7:{route.name}:{seed}".encode()))
    order = rng.permutation(len(route.texts))
    certify = rng.random(len(route.texts)) < CERTIFY_SHARE
    seen = order[:PRIMARY_SEEN]
    fit = seen[~certify[seen]]
    classes = tuple(sorted(worker.recurring_classes(list(route.replies[fit]))))
    candidates = fit[np.isin(route.replies[fit], list(classes))]
    return Draw(order, certify, classes, rng.permutation(candidates)[:PROMPT_EXAMPLES])


def roles(d, n, mode, arm):
    """(certify rows, test rows) of an arm: what it would certify on in kascd (system mode), or
    the certify samples for every arm (equal mode)."""
    if arm in MODEL_ARMS and mode == "system":
        return d.unshown(n), d.test(n)
    return d.certify_samples(n), d.test(n)


# --- Prompts and synthesis ---------------------------------------------------------------------


def route_section(route, d):
    """What `ask_for_spec` shows for the route, with the draw's fit traces at PRIMARY_SEEN."""
    fit = d.fit(PRIMARY_SEEN, route.replies)
    return "\n".join([
        f"System prompt of the route:\n{route.system}",
        "", f"Classes (reply texts that recur): {json.dumps(list(d.classes))}",
        f"Reply histogram: {json.dumps(Counter(route.replies[fit]).most_common())}",
        "", "Examples (user message -> reply):",
        *[f"{worker.example_text(route.texts[i])} -> {json.dumps(route.replies[i])}" for i in d.shown],
        "", "Earlier attempts on this route that the Reality Gate refused:", "[]",
    ])


def prompt_for(arm, route, d):
    return "\n\n".join([HEADER, FORMATS[arm], route_section(route, d)])


def key(route, arm, seed):
    return f"{route}__{arm}__{seed}"


def spent():
    """Everything synthesis has cost so far, pilot included."""
    return spent_in((PILOT_REPLIES, REPLIES))


def synthesize(routes, seeds, path):
    prompts = {key(r.name, arm, s): prompt_for(arm, r, draw(r, s))
               for r in routes for s in seeds for arm in WRITTEN_ARMS}
    return send(prompts, path, BUDGET_USD, spent, log)


# --- Modules -----------------------------------------------------------------------------------


@dataclass
class Module:
    """An arm's module on one route, or why there is none. `score(rows)`: per request, kascd's
    answer score (REFUSED where it would not answer) and its answer (None there). `grid`: the
    scores and losses its threshold grid is drawn from."""

    error: str | None
    score: Callable | None = None
    grid: tuple | None = None
    facts: dict = field(default_factory=dict)


def serve(tensors, exact):
    """The tensors as kascd loads them: written as a .kasc and read back."""
    with tempfile.TemporaryDirectory() as scratch:
        return worker.served(Path(scratch), "module", tensors, exact)[1]


def scorer(x, served, columns, outputs=None):
    """`Module.score` over the rows of `x`, as the worker scores a module (`answer_scores`)."""
    def score(rows):
        scores, choice = worker.answer_scores(x[rows], served, None if outputs is None else outputs[rows])
        return scores, np.array([columns[c] if s > REFUSED else None for c, s in zip(choice, scores)], dtype=object)
    return score


def graded(score, rows, replies):
    scores, answers = score(rows)
    return scores, answers != replies[rows]


def fit_module(route, x, rows, background_mean):
    """kascd's embed_head on the fit rows; its grid from leave-one-out outputs, as the worker's."""
    module = compile_rows("fit", x, route.replies, rows, np.array([], dtype=int), background_mean,
                          training_outputs=True)
    columns = list(module.classes)
    loo = scorer(x[rows], module.tensors, columns, module.training_outputs)
    return Module(None, scorer(x, module.tensors, columns), graded(loo, np.arange(len(rows)), route.replies[rows]),
                  {"ridge_lambda": module.fit["ridge_lambda"], "fit_rows": len(rows)})


def centroid_module(route, x, x_train, labels, classes, background_mean, grid_rows):
    tensors, facts = written.centroid_head(x_train, labels, len(classes), background_mean)
    score = scorer(x, serve(tensors, False), list(classes))
    return Module(None, score, graded(score, grid_rows, route.replies), facts)


def fit_centroid_module(route, x, rows, classes, background_mean):
    """The examples arm's compiler on the fit rows; its grid in-sample."""
    labels = np.array([classes.index(r) for r in route.replies[rows]])
    module = centroid_module(route, x, x[rows], labels, classes, background_mean, rows)
    module.facts["fit_rows"] = len(rows)
    return module


def examples_module(route, x, d, raw, embed, background_mean, own=False):
    """The written messages' centroid head; its grid from the shown traces. `own`: only the
    messages that copy no shown trace (case and whitespace folded)."""
    try:
        examples = written.read_examples(raw, d.classes)
    except written.Unwritten as reason:
        return Module(f"examples refused: {reason}")
    shown = {worker.fold(route.texts[i]) for i in d.shown}
    copied = sum(worker.fold(m) in shown for c in d.classes for m in examples[c])
    if own:
        examples = {c: [m for m in examples[c] if worker.fold(m) not in shown] for c in d.classes}
        empty = [c for c in d.classes if not examples[c]]
        if empty:
            return Module(f"examples_own: every message of {empty} copies a shown trace")
    texts = [m for c in d.classes for m in examples[c]]
    labels = np.array([i for i, c in enumerate(d.classes) for _ in examples[c]])
    module = centroid_module(route, x, np.asarray(embed(texts), dtype=np.float64), labels, d.classes,
                             background_mean, d.shown)
    module.facts |= {"written": {c: len(examples[c]) for c in d.classes}, "copied_from_shown": copied}
    return module


def phrases_module(route, d, raw):
    """The table over phrase features, compiled into exact layers and checked against the table on
    every combination of feature values (or MAX_PROBES of them)."""
    try:
        table, features = written.read_phrases(raw, d.classes)
    except (written.Unwritten, kt.BadTable) as reason:
        return Module(f"phrases refused: {reason}")
    columns = list(d.classes)
    served = serve(kt.tensors(table, columns), True)
    values = [written.phrase_values(features, text) for text in route.texts]
    wrong = kt.mismatches(table, served, columns, kt.probes(table, [values[i] for i in d.shown]))
    if wrong:
        return Module(f"check: the network disagrees with the table on {len(wrong)} probes",
                      facts={"mismatches": wrong[:5]})
    x = kt.encode(table, values)
    score = scorer(x, served, columns, kt.outputs(x, served))
    return Module(None, score, graded(score, d.shown, route.replies),
                  {"features": len(features), "phrases": sum(map(len, features.values())),
                   "rules": len(table["rules"]), "otherwise": table["otherwise"]})


def written_module(arm, route, x, d, record, embed, background_mean):
    """`arm`'s module from the model's reply; examples_own reads the examples arm's reply."""
    if record is None or record.get("result") != "succeeded":
        return Module("no reply" if record is None else f"request {record.get('result')}")
    try:
        raw = synth.extract_object(record["text"])
    except synth.Unavailable as reason:
        return Module(f"reply refused: {reason}")
    if arm in ("examples", "examples_own"):
        return examples_module(route, x, d, raw, embed, background_mean, own=arm == "examples_own")
    return phrases_module(route, d, raw)


# --- Certification and scores ------------------------------------------------------------------


def evaluate(module, certify_rows, test_rows, replies):
    """The arm's row: certified coverage and test risk per epsilon, and agreement with Claude."""
    if module.error:
        return {"built": False, "error": module.error}
    cert_scores, cert_losses = graded(module.score, certify_rows, replies)
    test_scores, test_answers = module.score(test_rows)
    truth = replies[test_rows]
    answers_at_all = test_scores > REFUSED
    row = {"built": True, "error": None, "certify_samples": len(certify_rows), "test_samples": len(test_rows),
           "answers_at_all": float(answers_at_all.mean()),
           "agreement": float((answers_at_all & (test_answers == truth)).mean()), "certificates": []}
    for epsilon in EPSILONS:
        certificate = worker.certify(*module.grid, cert_scores, cert_losses, epsilon, DELTA)
        answered = certificate.answers(test_scores)
        n = int(answered.sum())
        errors = int((answered & (test_answers != truth)).sum())
        risk = errors / n if n else 0.0
        row["certificates"].append({
            "epsilon": epsilon, "certified": certificate.threshold is not None,
            "threshold": certificate.threshold, "certify_answered": certificate.answered,
            "certify_errors": certificate.errors, "bound": certificate.bound,
            "coverage": n / len(test_rows), "answered": n, "errors": errors, "risk": risk,
            "valid": (risk <= epsilon) if certificate.threshold is not None else None,
            "significant_violation": (1.0 - kc.upper_bound(n - errors, n, DELTA) > epsilon) if n else False})
    return row


def usage_facts(record):
    if not record or not record.get("usage"):
        return {}
    return {"usage": record["usage"], "cost_usd": cost(record["usage"]), "stop_reason": record.get("stop_reason")}


def build_written(route, x, d, store, seed, embedder, background_mean):
    out = {}
    for arm in MODEL_ARMS:
        record = store["replies"].get(key(route.name, "examples" if arm == "examples_own" else arm, seed))
        module = written_module(arm, route, x, d, record, embedder.embed, background_mean)
        out[arm] = (module, usage_facts(record) if arm in WRITTEN_ARMS else {})  # examples_own costs nothing more
    return out


def run(routes, store):
    embedder, background_mean = prepare()
    rows = []
    for route in routes:
        x = embedder.embed(route.texts).astype(np.float64)
        for seed in SEEDS:
            d = draw(route, seed)
            built = build_written(route, x, d, store, seed, embedder, background_mean)
            for n in SEEN:
                fit_rows = d.fit(n, route.replies)
                modules = {"fit": (fit_module(route, x, fit_rows, background_mean), {}),
                           "fit_centroid": (fit_centroid_module(route, x, fit_rows, d.classes, background_mean), {})}
                modules |= built
                for mode in MODES:
                    for arm in ARMS:
                        module, usage = modules[arm]
                        certify_rows, test_rows = roles(d, n, mode, arm)
                        row = {"route": route.name, "seed": seed, "n": n, "mode": mode, "arm": arm}
                        row |= evaluate(module, certify_rows, test_rows, route.replies)
                        row |= {"facts": module.facts} | usage
                        rows.append(row)
                        log(f"{route.name} seed {seed} n {n} {mode} {arm}: {summary_line(row)}")
    return rows


def pilot(routes, store):
    """The pilot's modules built, and what they cost; nothing is certified or scored."""
    embedder, background_mean = prepare()
    for route in routes:
        x = embedder.embed(route.texts).astype(np.float64)
        d = draw(route, PILOT_SEED)
        for arm, (module, usage) in build_written(route, x, d, store, PILOT_SEED, embedder, background_mean).items():
            status = module.error or f"built {json.dumps(module.facts)}"
            log(f"pilot {route.name} {arm}: {status}; ${usage.get('cost_usd', 0):.3f}, "
                f"{usage.get('usage', {}).get('output_tokens')} output tokens, stop {usage.get('stop_reason')}")
    log(f"spent ${spent():.2f}")


def summary_line(row):
    if not row["built"]:
        return f"no module ({row['error']})"
    primary = next(c for c in row["certificates"] if c["epsilon"] == PRIMARY_EPSILON)
    return (f"agreement {row['agreement']:.1%}, certified coverage at {PRIMARY_EPSILON:.0%}: "
            f"{primary['coverage']:.1%} (test risk {primary['risk']:.2%})")


# --- Summary and verdict ------------------------------------------------------------------------


def certificate_of(row, epsilon):
    return next(c for c in row["certificates"] if c["epsilon"] == epsilon) if row["built"] else None


def coverage_of(row, epsilon=PRIMARY_EPSILON):
    certificate = certificate_of(row, epsilon)
    return certificate["coverage"] if certificate else 0.0


def cell(rows, route, arm, n=PRIMARY_SEEN, mode=PRIMARY_MODE):
    """The arm's rows on the route, one per seed, in seed order."""
    return sorted((r for r in rows if (r["route"], r["arm"], r["n"], r["mode"]) == (route, arm, n, mode)),
                  key=lambda r: r["seed"])


def distinct_certificates(rows):
    """The built rows, each certificate once: a fitted arm certifies on the same samples in both
    modes, so its equal-mode rows repeat its system-mode ones."""
    return [r for r in rows if r["built"] and not (r["arm"] in FITTED_ARMS and r["mode"] != PRIMARY_MODE)]


def judge(rows):
    verdict = {}
    for route in ROUTES:
        fit = {r["seed"]: coverage_of(r) for r in cell(rows, route, "fit")}
        for arm in WRITTEN_ARMS:
            mine = cell(rows, route, arm)
            certified = sum(bool((certificate_of(r, PRIMARY_EPSILON) or {}).get("certified")) for r in mine)
            gain, half = report.mean_interval([coverage_of(r) - fit[r["seed"]] for r in mine])
            verdict[f"{route}/{arm}"] = {
                "H1": {"seeds_certified": certified, "needed": H1_MIN_SEEDS, "holds": certified >= H1_MIN_SEEDS},
                "H2": {"mean_gain": gain, "ci95": half, "needed": H2_MIN_GAIN, "holds": gain >= H2_MIN_GAIN}}
    violations = {arm: sum(c["significant_violation"] for r in distinct_certificates(rows) if r["arm"] == arm
                           for c in r["certificates"] if c["certified"]) for arm in ARMS}
    verdict["H3"] = {"significant_violations": violations, "holds": not any(violations.values())}
    return verdict


def summarise(rows):
    out = []
    for route in ROUTES:
        for n in SEEN:
            for mode in MODES:
                for arm in ARMS:
                    mine = cell(rows, route, arm, n, mode)
                    for epsilon in EPSILONS:
                        mean, half = report.mean_interval([coverage_of(r, epsilon) for r in mine])
                        certs = [certificate_of(r, epsilon) for r in mine if r["built"]]
                        out.append({"route": route, "n": n, "mode": mode, "arm": arm, "epsilon": epsilon,
                                    "coverage": {"mean": mean, "ci95": half},
                                    "certified": sum(c["certified"] for c in certs),
                                    "valid": sum(bool(c["valid"]) for c in certs if c["certified"]),
                                    "built": len(certs), "seeds": len(mine),
                                    "agreement": report.mean_interval([r["agreement"] for r in mine if r["built"]])[0]})
    return out


def percent(mean, half):
    if mean is None:
        return "-"
    return f"{100 * mean:.1f}%" + (f" ± {100 * half:.1f}" if half is not None else "")


def markdown(record):
    rows, summary = record["rows"], record["summary"]
    env = record["environment"]
    print(f"Commit `{env['git_commit'][:7]}`{' (dirty tree)' if env['git_dirty'] else ''}; model "
          f"{record['config']['model']}, effort {record['config']['effort']}; synthesis cost ${record['spend_usd']:.2f}.\n")
    for route in ROUTES:
        print(f"**{route}**, certified coverage at ε = {PRIMARY_EPSILON:.0%} (mean over {len(SEEDS)} seeds, 95% CI; "
              "seeds certified; agreement: the share of test requests answered at any score with Claude's reply)\n")
        print("| arm | n | mode | certified coverage | certified | agreement |")
        print("|---|---|---|---|---|---|")
        for s in summary:
            if s["route"] == route and s["epsilon"] == PRIMARY_EPSILON and (s["mode"] == PRIMARY_MODE or s["arm"] in MODEL_ARMS):
                print(f"| {s['arm']} | {s['n']} | {s['mode'] if s['arm'] in MODEL_ARMS else '-'} | "
                      f"{percent(s['coverage']['mean'], s['coverage']['ci95'])} | {s['certified']}/{s['seeds']} | "
                      f"{percent(s['agreement'], None)} |")
        print()
    print(f"Certified coverage at ε = 1% and 5% (n = {PRIMARY_SEEN}, {PRIMARY_MODE} mode):\n")
    print("| route | arm | ε = 1% | ε = 5% |")
    print("|---|---|---|---|")
    for route in ROUTES:
        for arm in ARMS:
            by_eps = {s["epsilon"]: s for s in summary if (s["route"], s["arm"], s["n"], s["mode"]) ==
                      (route, arm, PRIMARY_SEEN, PRIMARY_MODE)}
            print(f"| {route} | {arm} | " + " | ".join(
                percent(by_eps[e]["coverage"]["mean"], by_eps[e]["coverage"]["ci95"]) for e in (0.01, 0.05)) + " |")
    print(f"\nPer seed, n = {PRIMARY_SEEN}, {PRIMARY_MODE} mode, ε = {PRIMARY_EPSILON:.0%} (coverage; certify answered/errors):\n")
    print("| route | arm | " + " | ".join(f"seed {s}" for s in SEEDS) + " |")
    print("|---|---|" + "---|" * len(SEEDS))
    for route in ROUTES:
        for arm in ARMS:
            cells = []
            for r in cell(rows, route, arm):
                c = certificate_of(r, PRIMARY_EPSILON)
                cells.append("not built" if c is None else
                             f"{100 * c['coverage']:.0f}% ({c['certify_answered']}/{c['certify_errors']})")
            print(f"| {route} | {arm} | " + " | ".join(cells) + " |")
    print("\nWritten modules (per seed):\n")
    for r in rows:
        if r["arm"] in MODEL_ARMS and r["n"] == PRIMARY_SEEN and r["mode"] == PRIMARY_MODE:
            what = r["error"] if not r["built"] else json.dumps(r["facts"], sort_keys=True)
            print(f"- {r['route']} {r['arm']} seed {r['seed']}: {what}; ${r.get('cost_usd', 0):.3f}")
    v = record["verdict"]
    print()
    for name, result in v.items():
        if name == "H3":
            continue
        h1, h2 = result["H1"], result["H2"]
        print(f"**{name}:** H1 {h1['seeds_certified']}/{len(SEEDS)} seeds certified (≥ {h1['needed']}), "
              f"{'holds' if h1['holds'] else 'fails'}; H2 gain over fit {percent(h2['mean_gain'], h2['ci95'])} "
              f"(≥ {100 * h2['needed']:.0f} points), {'holds' if h2['holds'] else 'fails'}.")
    print(f"**H3:** significant violations {v['H3']['significant_violations']}, "
          f"{'holds' if v['H3']['holds'] else 'fails'}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--synthesize", action="store_true", help="ask the model (spends; capped)")
    parser.add_argument("--pilot", action="store_true", help="the pilot draw only: one request per route and arm")
    parser.add_argument("--markdown", action="store_true", help="print the tables and verdict from the result file")
    args = parser.parse_args()
    if args.markdown:
        markdown(json.loads((RESULTS / f"{RESULT_NAME}.json").read_text()))
        return 0
    routes = load_routes()
    path = PILOT_REPLIES if args.pilot else REPLIES
    if args.synthesize:
        return 0 if synthesize(routes, (PILOT_SEED,) if args.pilot else SEEDS, path) else 1
    if args.pilot:
        pilot(routes, load_replies(path))
        return 0
    environment = report.environment(embedder_dir().name)
    started = time.time()
    rows = run(routes, load_replies(REPLIES))
    record = {
        "experiment": "G7", "environment": environment,
        "config": {"model": MODEL, "effort": EFFORT, "max_tokens": MAX_TOKENS, "routes": ROUTES, "seeds": SEEDS,
                   "seen": SEEN, "certify_share": CERTIFY_SHARE, "prompt_examples": PROMPT_EXAMPLES,
                   "epsilons": EPSILONS, "delta": DELTA, "budget_usd": BUDGET_USD,
                   "classes": {r.name: list(draw(r, SEEDS[0]).classes) for r in routes}},
        "spend_usd": spent(), "rows": rows, "summary": summarise(rows), "verdict": judge(rows),
        "seconds": round(time.time() - started, 1),
    }
    log(f"wrote {report.write(RESULT_NAME, record)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
