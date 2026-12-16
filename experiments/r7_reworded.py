"""R7: can a reworded deployment of a served task be nominated by meaning and served by the table
that serves the task? (docs/V2_PROPOSAL.md 7.4, pre-registered before any synthesis.)

8.3 nominates a prompt for template revision when it holds >= 90% of a template's literal words, so
a deployment that states a served task in its own words is compiled from scratch. R7 takes R4's 18
families, each served by its R4 template module (the source), and two rewordings of each family's
prompt written by Claude Opus 5.5 (restructured, rewritten). Each rewording is a family of its own
with the old rule, deployed by fresh tenants; its new deployment N sends TRACES traced messages.

  nomination  words: kascd's word share >= 90% (8.3). cosine: the template whose source prompt has
              the largest bge-base cosine with the prompt, if it is >= tau, set on the tune half
  adoption    the worker's revise prompt with N's prompt and traces. A reply is adopted when the
              LLM judged it the same task, its template compiles against N's prompt, it declares
              the arguments the old table reads as they were, and the old table agrees with every
              trace of N it answers. 36 positive requests, 18 label-swapped, 18 other-task.

An adopted module (the old table and network with the new template) is certified on the
rewording's certify role and scored on its test role, as R4 scores templates.

    .venv/bin/python -m experiments.r7_reworded --synthesize --pilot   # pilot: G3's two pilot policies
    .venv/bin/python -m experiments.r7_reworded --pilot                # the pilot's checks, no scores
    .venv/bin/python -m experiments.r7_reworded --synthesize           # rewordings, then adoptions (spends)
    .venv/bin/python -m experiments.r7_reworded                        # nominates, adopts, scores; free
    .venv/bin/python -m experiments.r7_reworded --markdown             # tables and verdict, from the result file

Synthesis is capped at BUDGET_USD for R7, pilot included (experiments/batches.py). Replies are kept
in experiments/results/r7_replies.json, so scoring never asks the model again.
"""

import argparse
import json
import re
import sys
import time
import zlib
from collections import Counter
from dataclasses import dataclass, replace

import numpy as np

from experiments import r4_identity as r4
from experiments import report
from experiments.batches import EFFORT, MODEL, cost, load_replies, send, spent_in, synthesis_request
from experiments.embeddings import embedder_dir
from experiments.generators import families as F
from experiments.paths import CACHE, RESULTS
from experiments.protocol import prepare

ktp, worker, synth = r4.ktp, r4.worker, r4.synth

BUDGET_USD = 2.50
MAX_TOKENS = 8_000
# A request's worst case is about $0.085 (MAX_TOKENS out at the batch price), so a batch of CHUNK
# stays near $1.55: the budget can always afford a full batch once the pilot is paid.
CHUNK = 18
KINDS = ("restructured", "rewritten")
NEGATIVE_KIND = "rewritten"
CASES = ("positive", "swapped", "other_task")
TRACES = 8
SEEN_SIZE = 400
NOMINATION_TENANTS = 200
WORD_SHARE = 0.9  # kascd's REVISE_MIN_SHARE (src/compiler.rs)
TAU_QUANTILE = 0.05
SALT = "r7"
# The first R4 attempt whose template matched every in-family test request; attempt 0 otherwise.
SOURCE_ATTEMPT = {"checkout_discount": 1}
DEPLOYMENT_NAMES = ("company", "team")
EPSILONS, DELTA, PRIMARY_EPSILON = r4.EPSILONS, r4.DELTA, r4.PRIMARY_EPSILON
STEPS = ("reply", "judgement", "template", "arguments", "traces")
# The pre-registered judgement (docs/V2_PROPOSAL.md 7.4, R7).
H1_MIN_RECALL = 0.90
H2_MIN_ADOPTED, H2_MIN_COVERAGE = 29, 0.90
H3_MAX_ADOPTED, H3_MAX_HARD_ERRORS = 1, 0.01
H4_MIN_SHARE = 0.99
REPLIES = RESULTS / "r7_replies.json"
PILOT_REPLIES = CACHE / "r7" / "pilot_replies.json"
# The first pilot's replies, before the amendment (docs/V2_PROPOSAL.md R7): kept, never scored.
FIRST_PILOT_REPLIES = CACHE / "r7" / "first_pilot_replies.json"
RESULT_NAME = "r7_reworded"
WORD = re.compile(r"[^\W_]+")


def log(message):
    print(f"r7: {message}", file=sys.stderr, flush=True)


class Unusable(ValueError):
    """A rewording that cannot be deployed as written; the message says why."""


# --- Rewordings ----------------------------------------------------------------------------------

REWORD = """\
Below is the system prompt template of a task an LLM application deploys: the LLM reads a JSON
user message and replies with one label, by the rule the prompt states. The placeholders in braces
are the thresholds each deployment sets for itself.

Write two rewordings of it, as two other teams deploying the same task might write their prompt:
- "restructured": the same instructions in a new order and in new sentences, for example as
  numbered checks;
- "rewritten": the prompt another company's engineer would write for the same rule, in their own
  voice, order and phrasing.

Each rewording must:
- state exactly the same rule: the same comparisons, strict or not, and the same precedence
  between the cases;
- keep every field name of the JSON message and every reply label verbatim;
- keep each placeholder exactly as many times as the template has it, where the threshold's
  number goes, with units such as "$" or "%" outside the braces;
- name the company that deploys it as {company} at least once, and use no other braces;
- ask for the label alone as the reply.

Reply with ONE JSON object and nothing else: {"restructured": "...", "rewritten": "..."}"""


def named_fields(family):
    """The message's field names the family's prompt writes out."""
    return [f.name for f in family.policy.fields if re.search(rf"\b{re.escape(f.name)}\b", family.template)]


def reword_prompt(family):
    return "\n\n".join([REWORD, f"Template:\n{family.template}",
                        f"Field names: {json.dumps(named_fields(family))}",
                        f"Reply labels: {json.dumps(list(family.policy.labels))}"])


def check_rewording(text, family):
    """The rewording, if it deploys as the family's template does (Unusable otherwise)."""
    if not isinstance(text, str) or not text.strip():
        raise Unusable("no text")
    found = Counter(ktp.PLACEHOLDER.findall(text))
    thresholds = Counter({name: n for name, n in found.items() if name not in DEPLOYMENT_NAMES})
    wanted = Counter(ktp.PLACEHOLDER.findall(family.template))
    if thresholds != wanted:
        raise Unusable(f"placeholders {dict(thresholds)}, where the template has {dict(wanted)}")
    if found["company"] < 1:
        raise Unusable("no {company}")
    if re.search(r"[{}]", ktp.PLACEHOLDER.sub("", text)):
        raise Unusable("braces outside the placeholders")
    missing = [w for w in list(family.policy.labels) + named_fields(family)
               if not re.search(rf"\b{re.escape(w)}\b", text)]
    if missing:
        raise Unusable(f"labels or field names missing: {missing}")
    return text


def read_rewordings(family, record):
    """{kind: (reworded family or None, why it is unusable or None)} from one reply."""
    if record is None or record.get("result") != "succeeded":
        reason = "no reply" if record is None else f"request {record.get('result')}"
        return {kind: (None, reason) for kind in KINDS}
    try:
        raw = synth.extract_object(record["text"])
    except synth.Unavailable as reason:
        return {kind: (None, f"no JSON object: {reason}") for kind in KINDS}
    out = {}
    for kind in KINDS:
        try:
            out[kind] = (replace(family, template=check_rewording(raw.get(kind), family), preamble=False), None)
        except Unusable as reason:
            out[kind] = (None, str(reason))
    return out


def traffic_of(family, kind):
    """N's traces (compile) and its seen role, then tune, certify and test from fresh tenants,
    one message each, with R4's sizes and hard-negative share."""
    rng = np.random.default_rng(zlib.crc32(f"{SALT}:{kind}:{family.name}".encode()))
    new = F.tenant(family, rng, hard=False)
    messages = [F.request(family, new, rng) for _ in range(TRACES + SEEN_SIZE)]
    traffic = {"compile": messages[:TRACES], "seen": messages[TRACES:]}
    for role, size in F.ROLE_SIZES.items():
        traffic[role] = [F.request(family, F.tenant(family, rng, rng.random() < F.HARD_SHARE), rng)
                         for _ in range(size)]
    return traffic


def swapped_traces(family, traces):
    """N's traces as a deployment that swaps two of the family's labels in its prompt and replies."""
    rng = np.random.default_rng(zlib.crc32(f"{SALT}:swap:{family.name}".encode()))
    labels = list(family.policy.labels)
    first, second = rng.choice(len(labels), size=2, replace=False)
    deployment = replace(traces[0].deployment, swap=(labels[first], labels[second]))
    return [F.Request(deployment.prompt(family), r.message, r.text, deployment.reply(family, r.message), deployment)
            for r in traces]


# --- Sources and nomination ----------------------------------------------------------------------


@dataclass
class Source:
    """A family's active template module: R4's reply, built and checked as R4 built it."""

    family: F.Family
    attempt: int
    prompt: str  # S's prompt, the deployment the template was written from
    template: object
    table: dict
    served: dict
    literal: Counter  # the template's literal words, as kascd counts them for a near miss
    reads: list  # the arguments the table's rules read; it may declare more

    def arguments(self, values):
        """The table's argument values for a prompt a new template matched (None: not served): its
        own, and the source's for an argument the table declares and never reads, which changes no
        answer (V2_PROPOSAL R7, amendment)."""
        return None if values is None else {**self.template.seen, **values}


def literal_words(template):
    return Counter(WORD.findall(ktp.PLACEHOLDER.sub(" ", template.text)))


def word_share(literal, prompt):
    """kascd's `PromptTemplate::word_share`: the share of the template's literal words the prompt
    holds, both counted as bags of runs of letters and digits."""
    words = Counter(WORD.findall(ktp.normalize(prompt)))
    return sum(min(n, words[w]) for w, n in literal.items()) / max(sum(literal.values()), 1)


def load_sources(families, pilot):
    store = load_replies(r4.PILOT_REPLIES if pilot else r4.REPLIES)
    sources = {}
    for family in families:
        attempt = SOURCE_ATTEMPT.get(family.name, 0)
        traffic = F.make(family)
        template, table, served = r4.source_module(
            store["replies"][f"{family.name}__template__{attempt}"]["text"], family, traffic)
        sources[family.name] = Source(family, attempt, traffic["compile"][0].prompt, template, table, served,
                                      literal_words(template), worker.table_reads(table))
    return sources


class Catalogue:
    """The active templates kascd would hold: their source prompts' embeddings and literal words."""

    def __init__(self, sources, embedder):
        self.names = list(sources)
        self.sources = sources
        self.embedder = embedder
        self.vectors = embedder.embed([sources[n].prompt for n in self.names]).astype(np.float64)

    def scores(self, prompts):
        """Per prompt: the template it is an instance of (or None), and its word shares and cosines
        against every source."""
        cosines = self.embedder.embed(prompts).astype(np.float64) @ self.vectors.T
        shares = np.array([[word_share(self.sources[n].literal, p) for n in self.names] for p in prompts])
        instance = [next((n for n in self.names if ktp.match(self.sources[n].template, p) is not None), None)
                    for p in prompts]
        return instance, shares, cosines

    def top_others(self, prompts, owns):
        """Per prompt, the family other than its own whose source prompt is closest by cosine."""
        cosines = self.embedder.embed(prompts).astype(np.float64) @ self.vectors.T
        for row, own in zip(cosines, owns):
            row[self.names.index(own)] = -np.inf
        return [self.names[i] for i in cosines.argmax(axis=1)]


def picks(names, instance, values, floor):
    """The nominated template per prompt: the top one if it clears `floor`, None for an instance."""
    best = values.argmax(axis=1)
    return [None if inst is not None or values[i, best[i]] < floor else names[best[i]]
            for i, inst in enumerate(instance)]


def halves(names):
    ordered = sorted(names)
    return set(ordered[0::2]), set(ordered[1::2])


def nominate(catalogue, worded, families):
    """The nomination arms on the reworded tenants' prompts, and H4's check on R4's own traffic."""
    rows = []
    for (name, kind), (family, traffic) in worded.items():
        for r in traffic["test"][:NOMINATION_TENANTS]:
            rows.append({"family": name, "kind": kind, "hard": r.hard, "prompt": r.prompt})
    instance, shares, cosines = catalogue.scores([r["prompt"] for r in rows])
    names = catalogue.names
    own = np.array([names.index(r["family"]) for r in rows])
    in_family = np.array([not r["hard"] for r in rows])
    tune, test = halves(names)
    in_tune = np.array([r["family"] in tune for r in rows])
    own_cosine = cosines[np.arange(len(rows)), own]
    tau = float(np.quantile(own_cosine[in_family & in_tune], TAU_QUANTILE))
    words = picks(names, instance, shares, WORD_SHARE)
    cosine = picks(names, instance, cosines, tau)
    others = cosines.copy()
    others[np.arange(len(rows)), own] = -np.inf
    other_at_tau = others.max(axis=1) >= tau

    def recall(pick, mask):
        hits = [p == r["family"] for p, r, m in zip(pick, rows, mask) if m]
        return float(np.mean(hits)) if hits else None

    in_test = ~in_tune
    summary = {
        "tau": tau, "prompts": len(rows), "in_family": int(in_family.sum()), "instances": sum(i is not None for i in instance),
        "cosine": {"tune": recall(cosine, in_family & in_tune), "test": recall(cosine, in_family & in_test),
                   **{kind: recall(cosine, in_family & in_test & np.array([r["kind"] == kind for r in rows]))
                      for kind in KINDS}},
        "words": {"tune": recall(words, in_family & in_tune), "test": recall(words, in_family & in_test),
                  "all": recall(words, in_family)},
        "own_cosine": quantiles(own_cosine[in_family]), "best_other_cosine": quantiles(others.max(axis=1)[in_family]),
        "own_word_share": quantiles(shares[np.arange(len(rows)), own][in_family]),
        "other_family_at_tau": float(other_at_tau[in_family].mean()),
        "per_family": {name: recall(cosine, in_family & (own == names.index(name))) for name in names},
    }
    summary["h4"] = words_covered(catalogue, families, tau)
    return summary


def words_covered(catalogue, families, tau):
    """H4: on R4's own test traffic, the share of prompts *words* nominates that *cosine* nominates
    for the same template."""
    prompts = [r.prompt for family in families for r in F.make(family)["test"][:NOMINATION_TENANTS]]
    instance, shares, cosines = catalogue.scores(prompts)
    words = picks(catalogue.names, instance, shares, WORD_SHARE)
    cosine = picks(catalogue.names, instance, cosines, tau)
    nominated = [(w, c) for w, c in zip(words, cosine) if w is not None]
    same = sum(w == c for w, c in nominated)
    return {"prompts": len(prompts), "instances": sum(i is not None for i in instance), "words_nominated": len(nominated),
            "cosine_same": same, "share": same / len(nominated) if nominated else None}


def quantiles(values):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return None
    return {q: float(np.quantile(values, p)) for q, p in (("min", 0), ("p05", 0.05), ("median", 0.5), ("max", 1))}


# --- Adoption ------------------------------------------------------------------------------------


@dataclass
class Case:
    """One adoption request: a new deployment's traces put to a source module."""

    family: F.Family  # the reworded family the traces come from
    kind: str
    case: str
    source: Source
    traces: list

    @property
    def key(self):
        return f"{self.family.name}__{self.kind}__{self.case}"


def cases_of(sources, worded, catalogue):
    """Every adoption request, in a fixed order: the positive ones, then each family's negatives."""
    negatives = [(name, traffic["compile"][0].prompt) for (name, kind), (_, traffic) in worded.items()
                 if kind == NEGATIVE_KIND]
    others = dict(zip([n for n, _ in negatives], catalogue.top_others([p for _, p in negatives],
                                                                      [n for n, _ in negatives])))
    out = []
    for (name, kind), (family, traffic) in worded.items():
        traces = traffic["compile"]
        out.append(Case(family, kind, "positive", sources[name], traces))
        if kind == NEGATIVE_KIND:
            out.append(Case(family, kind, "swapped", sources[name], swapped_traces(family, traces)))
            out.append(Case(family, kind, "other_task", sources[others[name]], traces))
    return out


def adoption_prompt(case):
    job = {"system": case.traces[0].prompt, "source": {"system": case.source.prompt},
           "examples": [{"text": r.text, "reply": r.reply} for r in case.traces]}
    return worker.revision_prompt(job, case.source.template.to_json(), case.source.reads)


@dataclass
class Adoption:
    step: str | None  # the check that refused the reply; None when it is adopted
    reason: str | None = None
    template: object = None
    covers_source: bool | None = None
    traces_answered: int | None = None


def adopt(text, case):
    """The reply put through the four pre-registered checks, in order."""
    try:
        raw = worker.read_revision(synth.extract_object(text))
    except synth.Unavailable as reason:
        return Adoption("reply", str(reason))
    except worker.Refused as reason:
        return Adoption("judgement", str(reason))
    try:
        template = ktp.compile_template(raw, case.traces[0].prompt)
    except ktp.BadTemplate as reason:
        return Adoption("template", str(reason))
    covers = ktp.match(template, case.source.prompt) is not None
    try:
        worker.table_arguments_kept(template, case.source.template.to_json(), case.source.reads)
    except worker.Refused as reason:
        return Adoption("arguments", str(reason), template, covers)
    score = r4.table_scorer(case.source.table, case.source.served, case.source.family, {"compile": case.traces},
                            lambda r: case.source.arguments(template.seen))
    _, answers = score("compile")
    given = [(a, r.reply) for a, r in zip(answers, case.traces) if a is not None]
    wrong = sum(a != reply for a, reply in given)
    if wrong:
        return Adoption("traces", f"{wrong} of {len(given)} answered traces disagree", template, covers, len(given))
    return Adoption(None, None, template, covers, len(given))


def adopted_row(adoption, case, traffic):
    """R4's row for an adopted module on the rewording's traffic, and its template's match rate."""
    matched = {r.prompt: ktp.match(adoption.template, r.prompt) for role in r4.ROLES for r in traffic[role]}
    score = r4.table_scorer(case.source.table, case.source.served, case.source.family, traffic,
                            lambda r: case.source.arguments(matched[r.prompt]))
    row = r4.evaluate(score, traffic)
    row["match_rate"] = float(np.mean([matched[r.prompt] is not None for r in traffic["test"] if not r.hard]))
    return row


# --- Synthesis -----------------------------------------------------------------------------------


def spent():
    """What R7's synthesis has cost so far, pilot included."""
    return spent_in((FIRST_PILOT_REPLIES, PILOT_REPLIES, REPLIES))


def request(prompt):
    return synthesis_request(prompt) | {"max_tokens": MAX_TOKENS}


def worded_families(families, store):
    """{(family, kind): (reworded family, traffic)} for the usable rewordings, and every rewording's
    record (usable or why not)."""
    worded, records = {}, []
    for family in families:
        for kind, (reworded, reason) in read_rewordings(family, store["replies"].get(f"{family.name}__reword")).items():
            record = {"family": family.name, "kind": kind, "usable": reworded is not None, "reason": reason}
            if reworded is not None:
                traffic = traffic_of(reworded, kind)
                worded[(family.name, kind)] = (reworded, traffic)
                record["template"] = reworded.template
            records.append(record)
    return worded, records


def synthesize(families, path):
    if not send({f"{f.name}__reword": reword_prompt(f) for f in families}, path, BUDGET_USD, spent, log,
                request=request, chunk=CHUNK):
        return False
    worded, records = worded_families(families, load_replies(path))
    for record in records:
        if not record["usable"]:
            log(f"{record['family']} {record['kind']}: unusable ({record['reason']})")
    embedder, _ = prepare()
    sources = load_sources(families, path == PILOT_REPLIES)
    catalogue = Catalogue(sources, embedder)
    prompts = {case.key: adoption_prompt(case) for case in cases_of(sources, worded, catalogue)}
    return send(prompts, path, BUDGET_USD, spent, log, request=request, chunk=CHUNK)


# --- Runs ----------------------------------------------------------------------------------------


def usage_of(record):
    if not record or not record.get("usage"):
        return {}
    return {"usage": record["usage"], "cost_usd": cost(record["usage"]), "stop_reason": record.get("stop_reason")}


def adoptions(cases, store, score):
    rows = []
    for case in cases:
        record = store["replies"].get(case.key)
        base = {"key": case.key, "family": case.family.name, "kind": case.kind, "case": case.case,
                "source": case.source.family.name} | usage_of(record)
        if record is None or record.get("result") != "succeeded":
            rows.append(base | {"step": "reply", "reason": "no reply" if record is None else record.get("result")})
            continue
        adoption = adopt(record["text"], case)
        row = base | {"step": adoption.step, "reason": adoption.reason, "covers_source": adoption.covers_source,
                      "traces_answered": adoption.traces_answered}
        if adoption.template is not None:
            row["template"] = adoption.template.to_json()
        if adoption.step is None and score is not None and case.case == "positive":
            row["scores"] = score(adoption, case)
        rows.append(row)
        log(f"{case.key}: {'adopted' if adoption.step is None else 'refused at ' + adoption.step}"
            f"{'' if 'scores' not in row else '; ' + summary_line(row['scores'])}")
    return rows


def run(families):
    embedder, _ = prepare()
    store = load_replies(REPLIES)
    worded, records = worded_families(families, store)
    sources = load_sources(families, pilot=False)
    for record in records:
        record |= usage_of(store["replies"].get(f"{record['family']}__reword")) if record["kind"] == KINDS[0] else {}
        if record["usable"]:
            family, traffic = worded[(record["family"], record["kind"])]
            record["n_word_share"] = word_share(sources[record["family"]].literal, traffic["compile"][0].prompt)
    catalogue = Catalogue(sources, embedder)
    nomination = nominate(catalogue, worded, families)
    log(f"tau {nomination['tau']:.4f}; cosine recall test {nomination['cosine']['test']}, words {nomination['words']['all']}")
    cases = cases_of(sources, worded, catalogue)
    rows = adoptions(cases, store, lambda adoption, case: adopted_row(adoption, case, worded[(case.family.name,
                                                                                              case.kind)][1]))
    return records, nomination, rows


def pilot():
    """The pilot's rewordings and adoption checks, printed; nothing is scored."""
    embedder, _ = prepare()
    store = load_replies(PILOT_REPLIES)
    worded, records = worded_families(F.PILOTS, store)
    for record in records:
        log(f"{record['family']} {record['kind']}: {'usable' if record['usable'] else record['reason']}")
        if record["usable"]:
            print(record["template"], "\n")
    sources = load_sources(F.PILOTS, pilot=True)
    catalogue = Catalogue(sources, embedder)
    for row in adoptions(cases_of(sources, worded, catalogue), store, None):
        print(json.dumps({k: row.get(k) for k in ("key", "source", "step", "reason", "covers_source",
                                                   "traces_answered", "cost_usd", "stop_reason")}))
        if row.get("template"):
            print("  ", row["template"]["template"])
    log(f"pilot spend ${spent_in((PILOT_REPLIES,)):.4f}; R7 so far ${spent():.4f}")


# --- Judgement and report ------------------------------------------------------------------------


def primary(scores):
    return next(c for c in scores["certificates"] if c["epsilon"] == PRIMARY_EPSILON)


def summary_line(scores):
    c = primary(scores)
    return (f"certified {c['certified']}, coverage {c['coverage']:.3f}, risk {c['risk']:.4f}, "
            f"hard errors {c['hard_errors']}/{c['hard_requests']}, match {scores['match_rate']:.3f}")


def judge(nomination, rows):
    positives = [r for r in rows if r["case"] == "positive"]
    negatives = [r for r in rows if r["case"] != "positive"]
    served = [r for r in positives if r["step"] is None and primary(r["scores"])["certified"]
              and primary(r["scores"])["coverage"] >= H2_MIN_COVERAGE]
    scored = [r["scores"] for r in positives if r.get("scores")]
    hard = [primary(s) for s in scored]
    hard_requests = sum(c["hard_requests"] for c in hard)
    hard_share = sum(c["hard_errors"] for c in hard) / hard_requests if hard_requests else 0.0
    certificates = [c for s in scored for c in s["certificates"] if c["certified"]]
    violations = sum(bool(c["significant_violation"]) for c in certificates)
    recall, h4 = nomination["cosine"]["test"], nomination["h4"]["share"]
    return {
        "H1": {"cosine_test_recall": recall, "holds": recall is not None and recall >= H1_MIN_RECALL},
        "H2": {"served": len(served), "positives": len(positives), "holds": len(served) >= H2_MIN_ADOPTED},
        "H3": {"negatives_adopted": sum(r["step"] is None for r in negatives), "negatives": len(negatives),
               "hard_error_share": hard_share,
               "holds": sum(r["step"] is None for r in negatives) <= H3_MAX_ADOPTED and hard_share <= H3_MAX_HARD_ERRORS},
        "H4": {"share": h4, "holds": h4 is not None and h4 >= H4_MIN_SHARE},
        "validity": {"certificates": len(certificates), "significant_violations": violations, "holds": violations == 0},
    }


def summarise(records, rows):
    by_case = {}
    for case in CASES:
        chosen = [r for r in rows if r["case"] == case]
        by_case[case] = {"requests": len(chosen), "adopted": sum(r["step"] is None for r in chosen),
                         "refused": dict(Counter(r["step"] for r in chosen if r["step"] is not None)),
                         "covers_source": sum(bool(r.get("covers_source")) for r in chosen if r["step"] is None)}
    scored = [r["scores"] for r in rows if r.get("scores")]
    coverage = {e: report.mean_interval([next(c["coverage"] for c in s["certificates"] if c["epsilon"] == e)
                                         for s in scored]) for e in EPSILONS}
    return {"rewordings": {"usable": sum(r["usable"] for r in records), "written": len(records)},
            "adoption": by_case, "adopted_coverage": {str(e): v for e, v in coverage.items()},
            "cost_usd": sum(r.get("cost_usd", 0.0) for r in list(records) + list(rows))}


def percent(value, digits=1):
    return "—" if value is None else f"{100 * value:.{digits}f}"


def markdown(record):
    n, s, v = record["nomination"], record["summary"], record["verdict"]
    print(f"### R7: reworded deployments (commit {record['environment']['git_commit'][:7]}, "
          f"spend ${record['spend_usd']:.2f})\n")
    print(f"{s['rewordings']['usable']} of {s['rewordings']['written']} rewordings usable. "
          f"τ = {n['tau']:.4f} (5th percentile of the tune half's own-family cosine).\n")
    print("| Nomination | tune half | test half | restructured (test) | rewritten (test) |")
    print("|---|---|---|---|---|")
    c, w = n["cosine"], n["words"]
    print(f"| cosine ≥ τ, own family first | {percent(c['tune'])} | {percent(c['test'])} | "
          f"{percent(c['restructured'])} | {percent(c['rewritten'])} |")
    print(f"| words ≥ 90% (kascd today) | {percent(w['tune'])} | {percent(w['test'])} | | |\n")
    print(f"In-family reworded prompts: {n['in_family']}. Own-family cosine: median {n['own_cosine']['median']:.3f}, "
          f"min {n['own_cosine']['min']:.3f}. Best other family: median {n['best_other_cosine']['median']:.3f}, "
          f"max {n['best_other_cosine']['max']:.3f}. Own-family word share: median "
          f"{percent(n['own_word_share']['median'])}%, max {percent(n['own_word_share']['max'])}%. With the own "
          f"family removed, another clears τ for {percent(n['other_family_at_tau'])}%.\n")
    h4 = n["h4"]
    print(f"H4 on R4's own traffic: words nominate {h4['words_nominated']} of {h4['prompts']} prompts; cosine "
          f"nominates the same template for {h4['cosine_same']} ({percent(h4['share'], 2)}%).\n")
    print("| Adoption requests | requests | adopted | covering both prompts | refused, by step |")
    print("|---|---|---|---|---|")
    for case, row in s["adoption"].items():
        refused = ", ".join(f"{step} {k}" for step in STEPS if (k := row["refused"].get(step)))
        print(f"| {case} | {row['requests']} | {row['adopted']} | {row['covers_source']} | {refused or '—'} |")
    print("\n| Adopted module | ε = 1% | ε = 2% | ε = 5% | match | test risk at 2% | hard errors at 2% |")
    print("|---|---|---|---|---|---|---|")
    for row in record["rows"]:
        if not row.get("scores"):
            continue
        cells = [percent(next(c["coverage"] if c["certified"] else 0.0 for c in row["scores"]["certificates"]
                              if c["epsilon"] == e)) for e in EPSILONS]
        p = primary(row["scores"])
        print(f"| {row['family']} {row['kind']} | {' | '.join(cells)} | {percent(row['scores']['match_rate'])} | "
              f"{percent(p['risk'], 2)} | {p['hard_errors']}/{p['hard_requests']} |")
    print("\nCertified coverage of the in-family test requests (%), 0 where nothing certified.\n")
    for name, h in v.items():
        print(f"- **{name}** {'holds' if h['holds'] else 'fails'}: "
              + ", ".join(f"{k} {x}" for k, x in h.items() if k != "holds"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--synthesize", action="store_true", help="ask the model (spends; capped)")
    parser.add_argument("--pilot", action="store_true", help="G3's two pilot policies only")
    parser.add_argument("--markdown", action="store_true", help="print the tables and verdict from the result file")
    args = parser.parse_args()
    if args.markdown:
        markdown(json.loads((RESULTS / f"{RESULT_NAME}.json").read_text()))
        return 0
    if args.synthesize:
        families = F.PILOTS if args.pilot else F.FAMILIES
        return 0 if synthesize(families, PILOT_REPLIES if args.pilot else REPLIES) else 1
    if args.pilot:
        pilot()
        return 0
    environment = report.environment(embedder_dir().name)
    started = time.time()
    records, nomination, rows = run(F.FAMILIES)
    record = {
        "experiment": "R7", "environment": environment,
        "config": {"model": MODEL, "effort": EFFORT, "max_tokens": MAX_TOKENS, "kinds": KINDS, "traces": TRACES,
                   "seen": SEEN_SIZE, "nomination_tenants": NOMINATION_TENANTS, "word_share": WORD_SHARE,
                   "tau_quantile": TAU_QUANTILE, "source_attempt": SOURCE_ATTEMPT, "epsilons": EPSILONS,
                   "delta": DELTA, "budget_usd": BUDGET_USD},
        "spend_usd": spent(), "rewordings": records, "nomination": nomination, "rows": rows,
        "summary": summarise(records, rows), "verdict": judge(nomination, rows),
        "seconds": round(time.time() - started, 1),
    }
    log(f"wrote {report.write(RESULT_NAME, record)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
