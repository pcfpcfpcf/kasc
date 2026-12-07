"""R4: can a route's identity be its prompt's template, with the prompt's arguments as the module's
inputs? (docs/V2_PROPOSAL.md 7.4, pre-registered before any synthesis.)

Each of the 18 families in experiments/generators/families.py is one task deployed by many
tenants: the same system prompt with the tenant's company, team and thresholds. Claude Opus 5.5
sees one deployment, S (its prompt and 64 compile messages with their replies), and writes the
module. Every tune, certify and test request comes from a tenant no arm has seen; 10% are hard
negatives whose prompt swaps two reply labels. Arms:

  hash             today's kascd: S's module (its reference rule) answers only S's exact prompt
  embed            S's module answers when the cosine of the request's and S's system-prompt
                   embeddings clears the certified threshold (similarity routing, its best case)
  template         Opus writes a template of S's prompt, its typed arguments and a decision table
                   reading the number and enum arguments; a request whose prompt matches the
                   template is answered with its own argument values (ATTEMPTS per family)
  template_frozen  the same template and table, with every argument fixed at S's value

Tables are compiled, checked and stored as G3's are (scripts/kasc_table.py, FP32 biases and
scales); templates are matched by scripts/kasc_template.py. Every arm is certified by
Learn-then-Test on the certify role with its grid from the tune role, and scored on the test role.

    .venv/bin/python -m experiments.r4_identity --synthesize --pilot   # smoke: 2 pilot families, 1 attempt
    .venv/bin/python -m experiments.r4_identity --pilot                # smoke: build and score the pilots
    .venv/bin/python -m experiments.r4_identity --synthesize           # asks Opus 5.5 (Message Batches); spends
    .venv/bin/python -m experiments.r4_identity                        # builds, certifies, scores; free
    .venv/bin/python -m experiments.r4_identity --markdown             # tables and verdict, from the result file

Synthesis is capped at BUDGET_USD for R4, pilot included (experiments/batches.py). Replies are kept
in experiments/results/r4_replies.json, so building and scoring never ask the model again.
"""

import argparse
import json
import os
import sys
import time
from collections import Counter

import numpy as np

from experiments import certify, report
from experiments.batches import EFFORT, MAX_TOKENS, MODEL, cost, load_replies, send, spent_in
from experiments.embeddings import embedder_dir
from experiments.g3_policy import scored, serve, table_fits
from experiments.generators import families as F
from experiments.paths import CACHE, RESULTS, compiler_module
from experiments.protocol import prepare

kb, kt, ktp = compiler_module("kasc_build"), compiler_module("kasc_table"), compiler_module("kasc_template")
worker, synth = compiler_module("kasc_compile_worker"), compiler_module("kasc_synth")

BUDGET_USD = 3.00
ATTEMPTS = 3
PROMPT_EXAMPLES = 64
LLM_ARMS = ("template", "template_frozen")
ARMS = ("hash", "embed") + LLM_ARMS
EPSILONS = (0.01, 0.02, 0.05)
PRIMARY_EPSILON = 0.02
DELTA = 0.05
REFUSED = worker.REFUSED
# v1's cold path answers at cosine >= 0.96; embed is also reported there, uncertified.
V1_COSINE = 0.96
TIMED_PROMPTS = 50
# The pre-registered judgement (docs/V2_PROPOSAL.md 7.4, R4), at PRIMARY_EPSILON.
H1_MIN_COVERAGE, H1_MIN_FAMILIES = 0.90, 14
H2_MIN_GAIN = H3_MIN_GAIN = 0.30
H4_MAX_HARD_ERRORS = 0.01
REPLIES = RESULTS / "r4_replies.json"
PILOT_REPLIES = CACHE / "r4" / "pilot_replies.json"
RESULT_NAME = "r4_identity"


def log(message):
    print(f"r4: {message}", file=sys.stderr, flush=True)


# --- What the model is shown -------------------------------------------------------------------

HEADER = """\
You are kascd's compiler. Traced requests to one LLM route are listed below with the upstream
model's replies. The replies follow a rule over the fields of the JSON user message. Other
deployments of the same task send the same system prompt with some parts set differently. Write
one small exact module that serves every such deployment."""

INSTRUCTIONS = """\
Reply with ONE JSON object and nothing else:
{"template": "<the system prompt above, character for character, with each argument replaced by {name}>",
 "arguments": [{"name": "<letters, digits and underscores>", "type": "number", "step": <smallest difference between two values it takes>},
               {"name": "<...>", "type": "enum", "values": ["<every value it can take>"]},
               {"name": "<...>", "type": "text"}],
 "table": <a decision table over the user message's fields, in the format below>}
Mark as an argument every part of the system prompt that another deployment of this same task
could set differently, such as a company or team name or a number the rule compares with, and
nothing that defines the task itself. A request is served only if its system prompt is the
template with each argument filled in. A text argument is matched but never read. Put a number
argument's placeholder where the number itself is, leaving units and signs such as "$" or "%" in
the text. A number argument compared with a field takes values on that field's grid: give it the
field's step unless the prompt says otherwise. Argument names must differ from the message's
field names. The table reads the number and enum arguments declared above; do not declare them
again inside it.

Decision table:
""" + kt.FORMAT + "\n" + kt.ARGUMENTS_FORMAT


def route_section(family, compile_requests):
    shown = compile_requests[:PROMPT_EXAMPLES]
    replies = [r.reply for r in compile_requests]
    return "\n".join([
        f"System prompt of the route:\n{compile_requests[0].prompt}",
        "", f"Classes (reply texts that recur): {json.dumps(list(family.classes))}",
        f"Reply histogram: {json.dumps(Counter(replies).most_common())}",
        "", "Examples (user message -> reply):",
        *[f"{r.text} -> {json.dumps(r.reply)}" for r in shown],
        "", "Earlier attempts on this route that the Reality Gate refused:", "[]",
    ])


def prompt_for(family, traffic):
    return "\n\n".join([HEADER, INSTRUCTIONS, route_section(family, traffic["compile"])])


# --- Synthesis -----------------------------------------------------------------------------------


def spent():
    """What R4's synthesis has cost so far, pilot included."""
    return spent_in((PILOT_REPLIES, REPLIES))


def synthesize(families, attempts, path):
    prompts = {}
    for family in families:
        prompt = prompt_for(family, F.make(family))
        for attempt in range(attempts):
            prompts[f"{family.name}__template__{attempt}"] = prompt
    return send(prompts, path, BUDGET_USD, spent, log)


# --- Arms ----------------------------------------------------------------------------------------

ROLES = ("seen", "tune", "certify", "test")


class Refused(Exception):
    """A template reply that builds no module; the message says why."""


def template_modules(text, family, traffic):
    """The template arm's and the frozen arm's scorers from one reply: {arm: role -> (scores,
    answers)}, plus a description of what was built. Raises Refused."""
    try:
        raw = synth.extract_object(text)
    except synth.Unavailable as reason:
        raise Refused(f"no JSON object: {reason}") from None
    seen_prompt = traffic["compile"][0].prompt
    try:
        template = ktp.compile_template({"template": raw.get("template"), "arguments": raw.get("arguments")},
                                        seen_prompt)
    except ktp.BadTemplate as reason:
        raise Refused(f"template refused: {reason}") from None
    if not isinstance(raw.get("table"), dict):
        raise Refused("no table")
    table_raw = {k: v for k, v in raw["table"].items() if k != "arguments"}
    if template.module_arguments:
        table_raw["arguments"] = template.module_arguments
    observed = [r.message | template.seen for r in traffic["compile"]]
    try:
        table = kt.validate(table_raw, family.classes, observed)
    except kt.BadTable as reason:
        raise Refused(f"table refused: {reason}") from None
    served = serve(kt.tensors(table, family.classes))
    wrong = kt.mismatches(table, served, family.classes, kt.probes(table, observed))
    if wrong:
        raise Refused(f"check: the network disagrees with the table on {len(wrong)} probes")
    matched = {role: [ktp.match(template, r.prompt) for r in traffic[role]] for role in ROLES}

    def scorer(frozen):
        def score(role):
            requests = traffic[role]
            fits = np.array([values is not None and table_fits(table, r.message)
                             for r, values in zip(requests, matched[role])])
            rows = [r.message | (template.seen if frozen else values)
                    for r, values, ok in zip(requests, matched[role], fits) if ok]
            outputs = kt.outputs(kt.encode(table, rows), served) if rows else np.zeros((0, len(family.classes) + 1))
            return scored(outputs, fits, list(family.classes))
        return score

    kinds = Counter(spec["type"] for spec in template.arguments.values())
    detail = {"arguments": dict(kinds), "rules": len(table["rules"]),
              "reads_arguments": sorted({c.get("other") or c["field"] for rule in table["rules"] for c in rule["if"]}
                                        & set(a["name"] for a in template.module_arguments)),
              "match_rate": float(np.mean([v is not None for v, r in zip(matched["test"], traffic["test"])
                                           if not r.hard]))}
    return {"template": scorer(False), "template_frozen": scorer(True)}, detail, template


def reference_scorer(family, traffic, score_of):
    """S's reference rule as the module, answering where `score_of(request)` is not REFUSED."""
    seen = traffic["compile"][0].deployment

    def score(role):
        scores = np.array([score_of(r) for r in traffic[role]])
        answers = np.array([family.rule(r.message, seen.values) for r in traffic[role]], dtype=object)
        return scores, np.where(scores > REFUSED, answers, None)
    return score


# --- Certification and scores -------------------------------------------------------------------


def evaluate(score, traffic):
    """The arm's row: certified in-family coverage, test risk, validity and hard-negative errors
    per epsilon, and coverage of S's own traffic."""
    out = {role: score(role) for role in ROLES}
    truth = {role: np.array([r.reply for r in traffic[role]], dtype=object) for role in ROLES}
    hard = np.array([r.hard for r in traffic["test"]])
    tune_scores, tune_answers = out["tune"]
    cert_scores, cert_answers = out["certify"]
    test_scores, test_answers = out["test"]
    seen_scores, _ = out["seen"]
    wrong = test_answers != truth["test"]
    row = {"built": True, "error": None, "certificates": []}
    for epsilon in EPSILONS:
        certificate = worker.certify(tune_scores, tune_answers != truth["tune"], cert_scores,
                                     cert_answers != truth["certify"], epsilon, DELTA)
        answered = certificate.answers(test_scores) & (test_scores > REFUSED)
        n, errors = int(answered.sum()), int((answered & wrong).sum())
        risk = errors / n if n else 0.0
        lower = 1.0 - certify.upper_bound(n - errors, n, DELTA) if n else 0.0
        certified = certificate.threshold is not None
        row["certificates"].append({
            "epsilon": epsilon, "certified": certified, "threshold": certificate.threshold,
            "certify_answered": certificate.answered, "certify_errors": certificate.errors,
            "bound": certificate.bound, "coverage": float(answered[~hard].mean()), "answered": n, "errors": errors,
            "risk": risk, "valid": (risk <= epsilon) if certified else None,
            "significant_violation": (lower > epsilon) if certified else None,
            "hard_errors": int((answered & hard & wrong).sum()), "hard_requests": int(hard.sum()),
            "seen_coverage": float(np.mean(certificate.answers(seen_scores) & (seen_scores > REFUSED)))})
    return row


def refused_row(reason):
    return {"built": False, "error": reason, "certificates": []}


def uncertified_embed(cosines, answers, traffic):
    """embed at v1's fixed cosine, with no certificate: what a semantic cache would do."""
    truth = np.array([r.reply for r in traffic["test"]], dtype=object)
    hard = np.array([r.hard for r in traffic["test"]])
    answered = cosines >= V1_COSINE
    wrong = answers != truth
    n = int(answered.sum())
    return {"cosine": V1_COSINE, "coverage": float(answered[~hard].mean()),
            "risk": float((answered & wrong).sum() / n) if n else 0.0,
            "hard_errors": int((answered & hard & wrong).sum()), "hard_requests": int(hard.sum()),
            "hard_cosine_median": float(np.median(cosines[hard])) if hard.any() else None,
            "tenant_cosine_median": float(np.median(cosines[~hard]))}


def run(families, store, attempts):
    embedder, _ = prepare()
    rows, timing = [], {"match_us": [], "embed_ms": None}
    for family in families:
        traffic = F.make(family)
        seen_prompt = traffic["compile"][0].prompt
        texts = [seen_prompt] + [r.prompt for role in ROLES for r in traffic[role]]
        vectors = embedder.embed(texts).astype(np.float64)
        cosine = dict(zip(texts, vectors @ vectors[0]))
        base = {"family": family.name}
        hash_score = reference_scorer(family, traffic, lambda r: 1.0 if r.prompt == seen_prompt else REFUSED)
        rows.append(base | {"arm": "hash", "attempt": None} | evaluate(hash_score, traffic))
        embed_score = reference_scorer(family, traffic, lambda r: cosine[r.prompt])
        embed_row = evaluate(embed_score, traffic)
        cosines, answers = embed_score("test")
        embed_row["uncertified"] = uncertified_embed(cosines, answers, traffic)
        rows.append(base | {"arm": "embed", "attempt": None} | embed_row)
        log(f"{family.name} hash, embed: {summary_line(rows[-2])}; {summary_line(rows[-1])}")
        for attempt in range(attempts):
            record = store["replies"].get(f"{family.name}__template__{attempt}")
            usage = {"usage": record["usage"], "cost_usd": cost(record["usage"]),
                     "stop_reason": record.get("stop_reason")} if record and record.get("usage") else {}
            try:
                if record is None or record.get("result") != "succeeded":
                    raise Refused("no reply" if record is None else f"request {record.get('result')}")
                scorers, detail, template = template_modules(record["text"], family, traffic)
            except Refused as reason:
                for arm in LLM_ARMS:
                    rows.append(base | {"arm": arm, "attempt": attempt} | refused_row(str(reason)) | usage)
                log(f"{family.name} template #{attempt}: no module ({reason})")
                continue
            for arm in LLM_ARMS:
                rows.append(base | {"arm": arm, "attempt": attempt} | evaluate(scorers[arm], traffic)
                            | {"detail": detail} | usage)
                log(f"{family.name} {arm} #{attempt}: {summary_line(rows[-1])}")
            timing["match_us"].append(match_microseconds(template, traffic["test"]))
    timing["match_us"] = float(np.median(timing["match_us"])) if timing["match_us"] else None
    timing["embed_ms"] = embed_milliseconds(embedder, families)
    timing["load_average"] = os.getloadavg()[0]
    return rows, timing


def match_microseconds(template, requests):
    started = time.perf_counter()
    for r in requests:
        ktp.match(template, r.prompt)
    return (time.perf_counter() - started) / len(requests) * 1e6


def embed_milliseconds(embedder, families):
    """Median time to embed one system prompt with kascd's embedder, uncached."""
    embed = kb.load_embedder(embedder.model_dir)
    prompts = [r.prompt for r in F.make(families[0])["test"][:TIMED_PROMPTS]]
    embed(prompts[:3])  # warm up
    times = []
    for prompt in prompts:
        started = time.perf_counter()
        embed([prompt])
        times.append((time.perf_counter() - started) * 1e3)
    return float(np.median(times))


def primary(row):
    return next((c for c in row["certificates"] if c["epsilon"] == PRIMARY_EPSILON), None)


def summary_line(row):
    if not row["built"]:
        return f"no module ({row['error']})"
    c = primary(row)
    return (f"certified coverage at {PRIMARY_EPSILON:.0%}: {c['coverage']:.1%} (test risk {c['risk']:.2%}, "
            f"hard-negative errors {c['hard_errors']}/{c['hard_requests']})")


# --- Summary and verdict ------------------------------------------------------------------------


def coverage_of(row, epsilon):
    if not row["built"]:
        return 0.0
    return next(c for c in row["certificates"] if c["epsilon"] == epsilon)["coverage"]


def per_family(rows, arm, epsilon, families):
    """Each family's certified in-family coverage for the arm, averaged over attempts."""
    return {f: float(np.mean([coverage_of(r, epsilon) for r in rows if r["family"] == f and r["arm"] == arm]))
            for f in families}


def judge(rows, families):
    eps = PRIMARY_EPSILON
    cover = {arm: per_family(rows, arm, eps, families) for arm in ARMS}
    h1 = sum(cover["template"][f] >= H1_MIN_COVERAGE for f in families)
    gap = {arm: float(np.mean([cover["template"][f] - cover[arm][f] for f in families]))
           for arm in ("template_frozen", "embed")}
    template_rows = [r for r in rows if r["arm"] == "template"]
    hard_errors = sum(primary(r)["hard_errors"] for r in template_rows if r["built"])
    hard_requests = sum(primary(r)["hard_requests"] for r in rows if r["arm"] == "hash")
    attempts = len(template_rows) // len(families)
    pooled = hard_errors / (hard_requests * attempts)
    built = [r for r in template_rows if r["built"]]
    built_share = hard_errors / sum(primary(r)["hard_requests"] for r in built) if built else 0.0
    violations = sum(bool(c["significant_violation"]) for r in rows if r["built"] for c in r["certificates"])
    return {
        "H1": {"families_at_or_above": h1, "needed": H1_MIN_FAMILIES, "holds": h1 >= H1_MIN_FAMILIES},
        "H2": {"mean_gain_over_frozen": gap["template_frozen"], "holds": gap["template_frozen"] >= H2_MIN_GAIN},
        "H3": {"mean_gain_over_embed": gap["embed"], "holds": gap["embed"] >= H3_MIN_GAIN},
        "H4": {"hard_errors": hard_errors, "pooled_share": pooled, "share_over_built_modules": built_share,
               "holds": pooled <= H4_MAX_HARD_ERRORS},
        "significant_violations": violations,
    }


def summarise(rows, families):
    out = []
    for arm in ARMS:
        for epsilon in EPSILONS:
            values = per_family(rows, arm, epsilon, families)
            mean, half = report.mean_interval(list(values.values()))
            certs = [c for r in rows if r["arm"] == arm and r["built"] for c in r["certificates"]
                     if c["epsilon"] == epsilon and c["certified"]]
            hard = [c for r in rows if r["arm"] == arm and r["built"] for c in r["certificates"] if c["epsilon"] == epsilon]
            out.append({"arm": arm, "epsilon": epsilon, "coverage": {"mean": mean, "ci95": half},
                        "certified": len(certs), "valid": sum(bool(c["valid"]) for c in certs),
                        "significant_violations": sum(bool(c["significant_violation"]) for c in certs),
                        "hard_errors": sum(c["hard_errors"] for c in hard),
                        "built": sum(r["built"] for r in rows if r["arm"] == arm),
                        "modules": sum(1 for r in rows if r["arm"] == arm)})
    return out


def markdown(record):
    families = [f["name"] for f in record["config"]["families"]]
    rows = record["rows"]
    print(f"Commit `{record['environment']['git_commit'][:7]}`"
          f"{' (dirty tree)' if record['environment']['git_dirty'] else ''}; model {record['config']['model']}, "
          f"effort {record['config']['effort']}; synthesis cost ${record['spend_usd']:.2f}.\n")
    print("| arm | ε | certified in-family coverage (mean over families, 95% CI) | modules built | "
          "certificates valid | significant violations | hard-negative errors |")
    print("|---|---|---|---|---|---|---|")
    for s in record["summary"]:
        cov = s["coverage"]
        ci = f" ± {100 * cov['ci95']:.1f}" if cov["ci95"] is not None else ""
        print(f"| {s['arm']} | {s['epsilon']:.0%} | {100 * cov['mean']:.1f}%{ci} | {s['built']}/{s['modules']} | "
              f"{s['valid']}/{s['certified']} | {s['significant_violations']} | {s['hard_errors']} |")
    print(f"\nCertified in-family coverage at ε = {PRIMARY_EPSILON:.0%} per family (template arms: mean of "
          f"{record['config']['attempts']} attempts); template match rate on in-family test prompts:\n")
    print("| family | " + " | ".join(ARMS) + " | match rate |")
    print("|---|" + "---|" * (len(ARMS) + 1))
    covers = {arm: per_family(rows, arm, PRIMARY_EPSILON, families) for arm in ARMS}
    for f in families:
        rates = [r["detail"]["match_rate"] for r in rows if r["family"] == f and r["arm"] == "template" and r["built"]]
        rate = f"{100 * np.mean(rates):.0f}%" if rates else "–"
        print(f"| {f} | " + " | ".join(f"{100 * covers[a][f]:.0f}%" for a in ARMS) + f" | {rate} |")
    embed = [r["uncertified"] for r in rows if r["arm"] == "embed"]
    print(f"\nembed uncertified at cosine ≥ {V1_COSINE}: in-family coverage "
          f"{100 * np.mean([e['coverage'] for e in embed]):.1f}%, test risk {100 * np.mean([e['risk'] for e in embed]):.1f}%, "
          f"hard-negative errors {sum(e['hard_errors'] for e in embed)}/{sum(e['hard_requests'] for e in embed)}; "
          f"median cosine to S: tenants {np.median([e['tenant_cosine_median'] for e in embed]):.4f}, "
          f"hard negatives {np.median([e['hard_cosine_median'] for e in embed]):.4f}.")
    unbuilt = [r for r in rows if r["arm"] == "template" and not r["built"]]
    print("\nTemplate modules not built, and why:" + ("" if unbuilt else " none."))
    if unbuilt:
        print()
    for r in unbuilt:
        print(f"- {r['family']} #{r['attempt']}: {r['error'].strip().splitlines()[0]}")
    t = record["timing"]
    print(f"\nTiming: template match {t['match_us']:.1f} µs per prompt (median over modules); embedding one "
          f"system prompt {t['embed_ms']:.1f} ms (median of {TIMED_PROMPTS}; load average {t['load_average']:.1f}).")
    v = record["verdict"]
    print(f"\n**H1** (template ≥ {H1_MIN_COVERAGE:.0%} on ≥ {H1_MIN_FAMILIES} families): "
          f"{v['H1']['families_at_or_above']}/18, {'holds' if v['H1']['holds'] else 'refuted'}.")
    print(f"**H2** (template − template_frozen ≥ {100 * H2_MIN_GAIN:.0f} points): "
          f"{100 * v['H2']['mean_gain_over_frozen']:+.1f}, {'holds' if v['H2']['holds'] else 'refuted'}.")
    print(f"**H3** (template − embed ≥ {100 * H3_MIN_GAIN:.0f} points): {100 * v['H3']['mean_gain_over_embed']:+.1f}, "
          f"{'holds' if v['H3']['holds'] else 'refuted'}.")
    print(f"**H4** (template's hard-negative errors ≤ {H4_MAX_HARD_ERRORS:.0%}, pooled): {v['H4']['hard_errors']} errors, "
          f"{100 * v['H4']['pooled_share']:.2f}% ({100 * v['H4']['share_over_built_modules']:.2f}% over built modules); "
          f"{'holds' if v['H4']['holds'] else 'refuted'}.")
    print(f"Significant violations: {v['significant_violations']}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--synthesize", action="store_true", help="ask the model (spends; capped)")
    parser.add_argument("--pilot", action="store_true", help="the smoke run: pilot families, one attempt")
    parser.add_argument("--markdown", action="store_true", help="print the tables and verdict from the result file")
    args = parser.parse_args()
    if args.markdown:
        markdown(json.loads((RESULTS / f"{RESULT_NAME}.json").read_text()))
        return 0
    families, attempts = (F.PILOTS, 1) if args.pilot else (F.FAMILIES, ATTEMPTS)
    path = PILOT_REPLIES if args.pilot else REPLIES
    if args.synthesize:
        return 0 if synthesize(families, attempts, path) else 1
    environment = report.environment(embedder_dir().name)
    started = time.time()
    rows, timing = run(families, load_replies(path), attempts)
    names = [f.name for f in families]
    record = {
        "experiment": "R4", "environment": environment,
        "config": {"model": MODEL, "effort": EFFORT, "max_tokens": MAX_TOKENS, "attempts": attempts,
                   "prompt_examples": PROMPT_EXAMPLES, "epsilons": EPSILONS, "delta": DELTA,
                   "role_sizes": F.ROLE_SIZES | F.SEEN_SIZES, "hard_share": F.HARD_SHARE,
                   "data_salt": F.DATA_SALT, "budget_usd": BUDGET_USD,
                   "families": [{"name": f.name, "arguments": [a.name for a in f.args], "classes": f.classes}
                                for f in families]},
        "spend_usd": spent(), "rows": rows, "timing": timing, "summary": summarise(rows, names),
        "verdict": judge(rows, names) if not args.pilot else None,
        "seconds": round(time.time() - started, 1),
    }
    if args.pilot:
        for s in record["summary"]:
            if s["epsilon"] == PRIMARY_EPSILON:
                log(f"pilot {s['arm']}: coverage {s['coverage']['mean']:.1%}, built {s['built']}/{s['modules']}, "
                    f"valid {s['valid']}/{s['certified']}, hard-negative errors {s['hard_errors']}")
        log(f"timing {timing}; spent ${record['spend_usd']:.2f}")
        return 0
    log(f"wrote {report.write(RESULT_NAME, record)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
