"""G3: can a frontier model program a route's module from its system prompt? (docs/V2_PROPOSAL.md
7.4, pre-registered before any synthesis.)

For each of the 20 policies in experiments/generators/policies.py (a business rule over a JSON
message's fields), Claude Opus 5.5 is shown what kascd's compiler shows its synthesis backend:
the route's system prompt, its classes and 64 traced messages with their replies. It writes the
module in one of two forms, ATTEMPTS times each:

  table     a decision table; scripts/kasc_table.py compiles it into four clipped-ReLU layers and
            checks the INT8 network against it on both sides of every threshold
  script    v1's exact_wsp spec: a kasc_wsp script that emits the layers, run in the sandbox

Fitted baselines see the same traffic and nothing else (no system prompt):

  tree_64, tree_512     a decision tree (experiments/tree.py) on the first 64 / all 512 compile
                        messages, compiled and checked like a table
  embed_64, embed_512   what kascd's analytic compiler builds today: an embed_head (ridge, lambda
                        by leave-one-out, Stage 2 gate) on the message text's embedding

Every module is stored as kascd stores it (INT8 weights; tables, trees and scripts with FP32
biases and scales, `kasc_build.write_kasc(exact=True)`), certified by Learn-then-Test on the
certify role (400 messages; the compile worker's own `certify`) and scored on the test role
(2,000). The reference rule stands in for the upstream's replies.

    .venv/bin/python -m experiments.g3_policy --synthesize --pilot   # smoke: 2 pilot policies, 1 attempt
    .venv/bin/python -m experiments.g3_policy --pilot                # smoke: build and score the pilots
    .venv/bin/python -m experiments.g3_policy --synthesize           # asks Opus 5.5 (Message Batches); spends
    .venv/bin/python -m experiments.g3_policy                        # builds, certifies, scores; free
    .venv/bin/python -m experiments.g3_policy --markdown             # tables and verdict, from the result file

Synthesis spends money and is capped: a batch is sent only if what was spent (pilot included)
plus its worst case (every request using MAX_TOKENS) stays within BUDGET_USD. Replies are kept in
experiments/results/g3_replies.json, so building and scoring never ask the model again.
"""

import argparse
import json
import os
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from experiments import report, tree
from experiments.embeddings import embedder_dir
from experiments.generators import policies as P
from experiments.modules import compile_rows
from experiments.paths import CACHE, REPO, RESULTS, compiler_module
from experiments.protocol import prepare

kb, kt = compiler_module("kasc_build"), compiler_module("kasc_table")
worker, synth, sandbox = (compiler_module("kasc_compile_worker"), compiler_module("kasc_synth"),
                          compiler_module("kasc_sandbox"))

MODEL = "claude-opus-5-5"
EFFORT = "medium"
MAX_TOKENS = 16_000
# USD per million tokens, list prices for claude-opus-5-5 (2026-11), and the Message Batches discount.
PRICE_IN, PRICE_OUT, BATCH_DISCOUNT = 4.00, 20.00, 0.5
BUDGET_USD = 9.50
ATTEMPTS = 3
CHUNK = 40
POLL_SECONDS = 30
PROMPT_EXAMPLES = 64
LLM_ARMS = ("table", "script")
FITTED_ARMS = ("tree_64", "tree_512", "embed_64", "embed_512")
ARMS = LLM_ARMS + FITTED_ARMS
EPSILONS = (0.01, 0.02, 0.05)
PRIMARY_EPSILON = 0.02
DELTA = 0.05
REFUSED = worker.REFUSED
# The pre-registered judgement (docs/V2_PROPOSAL.md 7.4, G3), at PRIMARY_EPSILON.
H1_MIN_COVERAGE, H1_MIN_POLICIES = 0.90, 16
H2_MAX_COVERAGE_LOSS = 0.02
H3_MIN_GAIN = 0.20
REPLIES = RESULTS / "g3_replies.json"
PILOT_REPLIES = CACHE / "g3" / "pilot_replies.json"
RESULT_NAME = "g3_policy"


def log(message):
    print(f"g3: {message}", file=sys.stderr, flush=True)


# --- What the model is shown -------------------------------------------------------------------

HEADER = """\
You are kascd's compiler. Traced requests to one LLM route are listed below with the upstream
model's replies. The replies follow a rule over the fields of the JSON user message. Write a small
exact module that reproduces them."""

TABLE_FORMAT = """\
Reply with ONE JSON object, a decision table, and nothing else:
{"fields": [{"name": "<JSON key>", "type": "number", "step": <smallest difference between two values the field takes: 1 for whole numbers, 0.01 for cents>},
            {"name": "<JSON key>", "type": "enum", "values": ["<every value the field takes>"]}],
 "rules": [{"if": [<conditions, all of which must hold>], "then": "<one of the classes>"}],
 "otherwise": "<one of the classes>"}
A condition is {"field": "<number field>", "op": ">" | ">=" | "<" | "<=", "value": <number>},
{"field": "<enum field>", "in": ["<value>"]} or {"field": "<enum field>", "not_in": ["<value>"]}.
The first rule whose conditions all hold gives the reply; when none holds, "otherwise" does. A reply
of null leaves the request to the upstream model: use it only where the rule cannot be written this
way. List every field the rule reads. A message without one of them, or with an enum value the
table does not list, is left to the upstream model."""


def script_format():
    """v1's synthesis instructions (scripts/kasc_compile_worker.py `ask_for_spec`), with the
    template fixed to exact_wsp."""
    return "\n".join(["Reply with ONE JSON object matching this schema and nothing else:",
                      json.dumps(synth.SPEC_SCHEMA, indent=1), "", "Templates:", worker.TEMPLATE_CONTRACTS,
                      "Use the exact_wsp template."])


def route_section(policy, compile_rows_):
    shown = compile_rows_[:PROMPT_EXAMPLES]
    replies = [reply for _, _, reply in compile_rows_]
    return "\n".join([
        f"System prompt of the route:\n{policy.system}",
        "", f"Classes (reply texts that recur): {json.dumps(list(policy.classes))}",
        f"Reply histogram: {json.dumps(Counter(replies).most_common())}",
        "", "Examples (user message -> reply):",
        *[f"{text} -> {json.dumps(reply)}" for _, text, reply in shown],
        "", "Earlier attempts on this route that the Reality Gate refused:", "[]",
    ])


def prompt_for(arm, policy, traffic):
    instructions = TABLE_FORMAT if arm == "table" else script_format()
    return "\n\n".join([HEADER, instructions, route_section(policy, traffic["compile"])])


# --- Synthesis: Message Batches, under a budget ------------------------------------------------


def api_client():
    """An Anthropic client with ANTHROPIC_API_KEY from the environment or the repository's .env
    (git-ignored); the key is never printed."""
    import anthropic

    if not os.environ.get("ANTHROPIC_API_KEY"):
        env = REPO / ".env"
        for line in env.read_text().splitlines() if env.exists() else []:
            key, _, value = line.partition("=")
            if key.strip() == "ANTHROPIC_API_KEY":
                os.environ["ANTHROPIC_API_KEY"] = value.strip().strip("'\"")
    return anthropic.Anthropic()


def cost(usage):
    """USD of one batched request from its usage record."""
    tokens_in = usage["input_tokens"] + (usage.get("cache_creation_input_tokens") or 0) \
        + (usage.get("cache_read_input_tokens") or 0)
    return (tokens_in * PRICE_IN + usage["output_tokens"] * PRICE_OUT) * BATCH_DISCOUNT / 1e6


def affordable(worst, room, chunk=CHUNK):
    """How many of the pending requests (their worst-case costs, in order) the next batch may hold."""
    take, total = 0, 0.0
    while take < min(chunk, len(worst)) and total + worst[take] <= room:
        total += worst[take]
        take += 1
    return take


def load_replies(path):
    return json.loads(path.read_text()) if path.exists() else {"replies": {}, "batches": []}


def save_replies(path, store):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(store, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    partial.replace(path)


def spent():
    """Everything synthesis has cost so far, pilot included."""
    return sum(cost(r["usage"]) for path in (PILOT_REPLIES, REPLIES)
               for r in load_replies(path)["replies"].values() if r.get("usage"))


def collect(client, store, batch_id, path):
    """Waits for a batch, files its results, and returns the requests to send once more (errored or
    expired for the first time)."""
    while (status := client.messages.batches.retrieve(batch_id)).processing_status != "ended":
        log(f"  {batch_id} {status.processing_status}: {status.request_counts.processing} processing")
        time.sleep(POLL_SECONDS)
    retry = []
    for entry in client.messages.batches.results(batch_id):
        record = {"result": entry.result.type, "batch": batch_id}
        if entry.result.type == "succeeded":
            message = entry.result.message
            record |= {"text": "".join(b.text for b in message.content if b.type == "text"),
                       "stop_reason": message.stop_reason, "model": message.model,
                       "usage": message.usage.model_dump(include={"input_tokens", "output_tokens",
                                                                   "cache_creation_input_tokens",
                                                                   "cache_read_input_tokens"})}
        elif store["replies"].get(entry.custom_id, {}).get("result") is None:
            retry.append(entry.custom_id)
        store["replies"][entry.custom_id] = record
    for batch in store["batches"]:
        if batch["id"] == batch_id:
            batch["collected"] = True
    save_replies(path, store)
    log(f"  {batch_id} ended; spent ${spent():.2f}")
    return retry


def synthesize(policies, attempts, path):
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    client = api_client()
    store = load_replies(path)
    for batch in store["batches"]:  # a run stopped while waiting: collect before sending anything
        if not batch.get("collected"):
            collect(client, store, batch["id"], path)
    prompts, tokens = {}, {}
    for policy in policies:
        traffic = P.make(policy)
        for arm in LLM_ARMS:
            prompt = prompt_for(arm, policy, traffic)
            count = client.messages.count_tokens(model=MODEL, messages=[{"role": "user", "content": prompt}])
            for attempt in range(attempts):
                custom_id = f"{policy.name}__{arm}__{attempt}"
                prompts[custom_id], tokens[custom_id] = prompt, count.input_tokens
    pending = [c for c in prompts if store["replies"].get(c, {}).get("result") != "succeeded"]
    log(f"{len(prompts)} requests, {len(pending)} pending; spent so far ${spent():.2f} of ${BUDGET_USD:.2f}")
    while pending:
        worst = [(tokens[c] * PRICE_IN + MAX_TOKENS * PRICE_OUT) * BATCH_DISCOUNT / 1e6 for c in pending]
        room = BUDGET_USD - spent()
        take = affordable(worst, room)
        if take == 0:
            log(f"stopping: ${room:.2f} left, under the worst case of one more request (${worst[0]:.2f})")
            return False
        chunk, pending = pending[:take], pending[take:]
        params = {c: MessageCreateParamsNonStreaming(
            model=MODEL, max_tokens=MAX_TOKENS, output_config={"effort": EFFORT},
            messages=[{"role": "user", "content": prompts[c]}]) for c in chunk}
        batch = client.messages.batches.create(requests=[Request(custom_id=c, params=params[c]) for c in chunk])
        store["batches"].append({"id": batch.id, "requests": chunk, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                                                time.gmtime())})
        save_replies(path, store)
        log(f"batch {batch.id}: {len(chunk)} requests (worst case ${sum(worst[:take]):.2f})")
        pending += collect(client, store, batch.id, path)
    return True


# --- Modules -----------------------------------------------------------------------------------


@dataclass
class Built:
    """One arm's module on one policy, or why there is none. `score(role)` gives, per message of
    the role, kascd's answer score (REFUSED where the message does not fit the module's schema or
    ABSTAIN wins) and the answer it would give."""

    error: str | None
    score: object = None
    detail: dict | None = None


def serve(tensors):
    """The tensors as kascd loads them: written as a .kasc (exact storage) and read back."""
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "module.kasc"
        kb.write_kasc(path, tensors, {"format": "kasc/0"}, {}, {}, exact=True)
        return kb.read_kasc(path)


def scored(outputs, fits, columns):
    """(scores, answers) from output rows of the messages that fit (columns then ABSTAIN)."""
    scores = np.full(len(fits), REFUSED)
    answers = np.full(len(fits), None, dtype=object)
    if len(outputs):
        choice = outputs.argmax(axis=1)
        answerable = (choice < len(columns)) & (outputs.max(axis=1) > 0)
        rows = np.flatnonzero(fits)
        scores[rows] = np.where(answerable, outputs[:, :len(columns)].max(axis=1), REFUSED)
        answers[rows] = [columns[c] if ok else None for c, ok in zip(choice, answerable)]
    return scores, answers


def table_fits(table, message):
    for field in table["fields"]:
        value = message.get(field["name"])
        if field["type"] == "number":
            if not kt.is_number(value):
                return False
        elif value not in field["values"]:
            return False
    return True


def table_module(raw, classes, traffic):
    try:
        table = kt.validate(raw, classes)
    except kt.BadTable as reason:
        return Built(f"table refused: {reason}")
    served = serve(kt.tensors(table, classes))
    wrong = kt.mismatches(table, served, classes, kt.probes(table, [m for m, _, _ in traffic["compile"]]))
    if wrong:
        return Built(f"check: the network disagrees with the table on {len(wrong)} probes", detail={"mismatches": wrong[:5]})

    def score(role):
        messages = [m for m, _, _ in traffic[role]]
        fits = np.array([table_fits(table, m) for m in messages])
        fitted = [m for m, ok in zip(messages, fits) if ok]
        outputs = kt.outputs(kt.encode(table, fitted), served) if fitted else np.zeros((0, len(classes) + 1))
        return scored(outputs, fits, list(classes))

    return Built(None, score, {"rules": len(table["rules"]), "fields": [f["name"] for f in table["fields"]]})


def raw_columns(values, fields):
    """kascd's raw field columns (as `encode_fields` lays them out) without refitting the scaling."""
    rows = []
    for row in values:
        out = []
        for value, field in zip(row, fields):
            if field["encoding"] == "number":
                out.append(float(value))
            else:
                out += [1.0 if value == v else 0.0 for v in field["values"]]
        rows.append(out)
    return np.array(rows, dtype=np.float64)


def script_module(text, classes, traffic):
    try:
        spec = synth.validate(synth.extract_object(text), list(classes))
    except synth.Unavailable as reason:
        return Built(f"spec refused: {reason}")
    if spec["template"] != "exact_wsp":
        return Built(f"template {spec['template']}, not exact_wsp")
    columns = spec["output_columns"] or sorted(classes)
    schema, fields = spec["input_schema"], spec["input_schema"]["fields"]
    shown = traffic["compile"][:PROMPT_EXAMPLES]
    parsed = worker.parse_inputs([text for _, text, _ in shown], schema)
    rows = [i for i, p in enumerate(parsed) if p is not None]
    if not rows:
        return Built("no traced message fits the spec's input_schema")
    x_raw, scale, shift, features = worker.encode_fields([parsed[i][1] for i in rows], fields)
    labels = [columns.index(shown[i][2]) if shown[i][2] in columns else 0 for i in rows]
    try:
        layers = worker.wsp_layers(spec["wsp_script"], features, columns, x_raw * scale + shift, labels)
    except sandbox.SandboxRefused as reason:
        return Built(f"sandbox refused the script: {reason}")
    layers[-1] = worker.with_abstain(*layers[-1])
    tensors = {"input_scale": scale, "input_shift": shift}
    for i, (w, b) in enumerate(layers):
        tensors[f"w{i}"], tensors[f"b{i}"] = w, b
    served = serve(tensors)

    def score(role):
        parsed_role = worker.parse_inputs([text for _, text, _ in traffic[role]], schema)
        fits = np.array([p is not None for p in parsed_role])
        values = [p[1] for p in parsed_role if p is not None]
        outputs = kt.outputs(raw_columns(values, fields), served) if values else np.zeros((0, len(columns) + 1))
        return scored(outputs, fits, columns)

    return Built(None, score, {"layers": len(layers), "fields": [f["name"] for f in fields]})


def tree_module(classes, traffic, count):
    shown = traffic["compile"][:count]
    messages, replies = [m for m, _, _ in shown], [r for _, _, r in shown]
    raw = tree.tree_table(messages, replies, tree.infer_fields(messages))
    return table_module(raw, classes, traffic)


def embed_module(classes, traffic, count, x, background_mean):
    """kascd's analytic embed_head on the first `count` compile messages, scored as the worker
    scores it: top answer score where the Stage 2 gate is open."""
    labels = np.array([r for role in ("compile", "certify", "test") for _, _, r in traffic[role]], dtype=object)
    offsets = {"compile": 0, "certify": len(traffic["compile"]),
               "test": len(traffic["compile"]) + len(traffic["certify"])}
    rows = np.arange(count)
    module = compile_rows("embed", x, labels, rows, np.array([], dtype=int), background_mean, training_outputs=True)
    columns = list(module.classes)

    def score(role):
        start = offsets[role]
        xs = x[start:start + len(traffic[role])]
        outputs = module.outputs(xs)
        gate = xs @ module.tensors["router_u"][0] - module.tensors["router_tau"][0] > 0
        scores = np.where(gate, outputs[:, :len(columns)].max(axis=1), REFUSED)
        answers = np.array([columns[c] for c in outputs[:, :len(columns)].argmax(axis=1)], dtype=object)
        return scores, np.where(scores > REFUSED, answers, None)

    def tune():
        """Leave-one-out outputs on the fit rows, gated: the worker's threshold grid."""
        loo = module.training_outputs[:, :len(columns)]
        gate = x[rows] @ module.tensors["router_u"][0] - module.tensors["router_tau"][0] > 0
        scores = np.where(gate, loo.max(axis=1), REFUSED)
        return scores, np.array([columns[c] for c in loo.argmax(axis=1)], dtype=object) != labels[rows]

    return Built(None, score, {"tune": tune, "classes": len(columns)})


# --- Certification and scores -------------------------------------------------------------------


def evaluate(built, traffic):
    """The arm's row: certified coverage and test risk per epsilon, and agreement with the rule."""
    if built.error:
        return {"built": False, "error": built.error, "detail": built.detail}
    truth = {role: np.array([r for _, _, r in traffic[role]], dtype=object) for role in traffic}
    scores = {role: built.score(role) for role in ("compile", "certify", "test")}
    if "tune" in (built.detail or {}):
        tune_scores, tune_losses = built.detail["tune"]()
    else:
        tune_scores, tune_losses = scores["compile"][0], scores["compile"][1] != truth["compile"]
    test_scores, test_answers = scores["test"]
    answered_at_all = test_scores > REFUSED
    row = {"built": True, "error": None,
           "detail": {k: v for k, v in (built.detail or {}).items() if k != "tune"},
           "fits": float(np.mean(test_scores > REFUSED)),
           "agreement": float(np.mean(answered_at_all & (test_answers == truth["test"]))),
           "certificates": []}
    row["exact"] = row["agreement"] == 1.0
    cert_scores, cert_answers = scores["certify"]
    for epsilon in EPSILONS:
        certificate = worker.certify(tune_scores, tune_losses, cert_scores, cert_answers != truth["certify"],
                                     epsilon, DELTA)
        answered = certificate.answers(test_scores)
        errors = int((answered & (test_answers != truth["test"])).sum())
        n = int(answered.sum())
        risk = errors / n if n else 0.0
        row["certificates"].append({
            "epsilon": epsilon, "certified": certificate.threshold is not None,
            "threshold": certificate.threshold, "certify_answered": certificate.answered,
            "certify_errors": certificate.errors, "bound": certificate.bound,
            "coverage": n / len(test_scores), "answered": n, "errors": errors, "risk": risk,
            "valid": (risk <= epsilon) if certificate.threshold is not None else None})
    return row


def run(policies, store, attempts):
    embedder, background_mean = prepare()
    rows = []
    for policy in policies:
        traffic = P.make(policy)
        classes = policy.classes
        texts = [text for role in ("compile", "certify", "test") for _, text, _ in traffic[role]]
        x = embedder.embed(texts).astype(np.float64)
        for arm in LLM_ARMS:
            for attempt in range(attempts):
                record = store["replies"].get(f"{policy.name}__{arm}__{attempt}")
                if record is None or record.get("result") != "succeeded":
                    built = Built("no reply" if record is None else f"request {record.get('result')}")
                elif arm == "table":
                    try:
                        built = table_module(synth.extract_object(record["text"]), classes, traffic)
                    except synth.Unavailable as reason:
                        built = Built(f"table refused: {reason}")
                else:
                    built = script_module(record["text"], classes, traffic)
                row = {"policy": policy.name, "linear": policy.linear, "arm": arm, "attempt": attempt}
                row |= evaluate(built, traffic)
                if record and record.get("usage"):
                    row |= {"usage": record["usage"], "cost_usd": cost(record["usage"]),
                            "stop_reason": record.get("stop_reason")}
                rows.append(row)
                log(f"{policy.name} {arm} #{attempt}: {summary_line(row)}")
        for arm in FITTED_ARMS:
            count = int(arm.split("_")[1])
            built = tree_module(classes, traffic, count) if arm.startswith("tree") else \
                embed_module(classes, traffic, count, x, background_mean)
            row = {"policy": policy.name, "linear": policy.linear, "arm": arm, "attempt": None}
            row |= evaluate(built, traffic)
            rows.append(row)
            log(f"{policy.name} {arm}: {summary_line(row)}")
    return rows


def summary_line(row):
    if not row["built"]:
        return f"no module ({row['error']})"
    primary = next(c for c in row["certificates"] if c["epsilon"] == PRIMARY_EPSILON)
    return (f"agreement {row['agreement']:.1%}, certified coverage at {PRIMARY_EPSILON:.0%}: "
            f"{primary['coverage']:.1%} (test risk {primary['risk']:.2%})")


# --- Summary and verdict ------------------------------------------------------------------------


def coverage_of(row, epsilon):
    if not row["built"]:
        return 0.0
    return next(c for c in row["certificates"] if c["epsilon"] == epsilon)["coverage"]


def per_policy(rows, arm, epsilon, policies):
    """Each policy's certified coverage for the arm, averaged over attempts."""
    return {p: float(np.mean([coverage_of(r, epsilon) for r in rows if r["policy"] == p and r["arm"] == arm]))
            for p in policies}


def judge(rows, policies):
    eps = PRIMARY_EPSILON
    table, script = per_policy(rows, "table", eps, policies), per_policy(rows, "script", eps, policies)
    built = {arm: float(np.mean([r["built"] and (r["error"] is None) for r in rows if r["arm"] == arm]))
             for arm in LLM_ARMS}
    h1_count = sum(table[p] >= H1_MIN_COVERAGE for p in policies)
    gap = float(np.mean([table[p] - script[p] for p in policies]))
    gains = {arm: float(np.mean([table[p] - c for p, c in per_policy(rows, arm, eps, policies).items()]))
             for arm in ("tree_64", "embed_64")}
    return {
        "H1": {"policies_at_or_above": h1_count, "needed": H1_MIN_POLICIES, "holds": h1_count >= H1_MIN_POLICIES},
        "H2": {"build_rate": built, "mean_coverage_gap_table_minus_script": gap,
               "holds": built["table"] >= built["script"] and gap >= -H2_MAX_COVERAGE_LOSS},
        "H3": {"mean_gain": gains, "holds": all(g >= H3_MIN_GAIN for g in gains.values())},
    }


def summarise(rows, policies):
    out = []
    for arm in ARMS:
        for epsilon in EPSILONS:
            values = per_policy(rows, arm, epsilon, policies)
            mean, half = report.mean_interval(list(values.values()))
            certs = [c for r in rows if r["arm"] == arm and r["built"] for c in r["certificates"]
                     if c["epsilon"] == epsilon and c["certified"]]
            out.append({"arm": arm, "epsilon": epsilon, "coverage": {"mean": mean, "ci95": half},
                        "certified": len(certs), "valid": sum(bool(c["valid"]) for c in certs),
                        "built": sum(r["built"] for r in rows if r["arm"] == arm),
                        "modules": sum(1 for r in rows if r["arm"] == arm),
                        "exact": sum(bool(r.get("exact")) for r in rows if r["arm"] == arm)})
    return out


def markdown(record):
    policies = [p["name"] for p in record["config"]["policies"]]
    rows = record["rows"]
    print(f"Commit `{record['environment']['git_commit'][:7]}`"
          f"{' (dirty tree)' if record['environment']['git_dirty'] else ''}; model {record['config']['model']}, "
          f"effort {record['config']['effort']}; synthesis cost ${record['spend_usd']:.2f}.\n")
    print("| arm | ε | certified coverage (mean over policies, 95% CI) | modules built | exact on test | "
          "certificates valid |")
    print("|---|---|---|---|---|---|")
    for s in record["summary"]:
        cov = s["coverage"]
        ci = f" ± {100 * cov['ci95']:.1f}" if cov["ci95"] is not None else ""
        print(f"| {s['arm']} | {s['epsilon']:.0%} | {100 * cov['mean']:.1f}%{ci} | {s['built']}/{s['modules']} | "
              f"{s['exact']}/{s['modules']} | {s['valid']}/{s['certified']} |")
    print(f"\nCertified coverage at ε = {PRIMARY_EPSILON:.0%} per policy (LLM arms: mean of {record['config']['attempts']} "
          "attempts):\n")
    print("| policy | " + " | ".join(ARMS) + " |")
    print("|---|" + "---|" * len(ARMS))
    covers = {arm: per_policy(rows, arm, PRIMARY_EPSILON, policies) for arm in ARMS}
    for p in policies:
        mark = " (linear)" if any(r["linear"] for r in rows if r["policy"] == p) else ""
        print(f"| {p}{mark} | " + " | ".join(f"{100 * covers[a][p]:.0f}%" for a in ARMS) + " |")
    print("\nLLM modules not built, and why:\n")
    for r in rows:
        if r["arm"] in LLM_ARMS and not r["built"]:
            reason = r["error"].strip().splitlines()
            # A sandbox traceback ends with the exception; the reason's first line names the stage.
            why = reason[0] if len(reason) == 1 else f"{reason[0].split(':')[0]}: {reason[-1].strip()}"
            print(f"- {r['policy']} {r['arm']} #{r['attempt']}: {why}")
    v = record["verdict"]
    print(f"\n**H1** (table ≥ {H1_MIN_COVERAGE:.0%} on ≥ {H1_MIN_POLICIES} policies): "
          f"{v['H1']['policies_at_or_above']}/20, {'holds' if v['H1']['holds'] else 'refuted'}.")
    print(f"**H2** (table matches or beats script): build rate table {v['H2']['build_rate']['table']:.0%}, "
          f"script {v['H2']['build_rate']['script']:.0%}; coverage gap {100 * v['H2']['mean_coverage_gap_table_minus_script']:+.1f} "
          f"points; {'holds' if v['H2']['holds'] else 'refuted'}.")
    gains = ", ".join(f"{a} {100 * g:+.1f}" for a, g in v["H3"]["mean_gain"].items())
    print(f"**H3** (table beats the fitted arms at 64 traces by ≥ {100 * H3_MIN_GAIN:.0f} points): {gains}; "
          f"{'holds' if v['H3']['holds'] else 'refuted'}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--synthesize", action="store_true", help="ask the model (spends; capped)")
    parser.add_argument("--pilot", action="store_true", help="the smoke run: pilot policies, one attempt")
    parser.add_argument("--markdown", action="store_true", help="print the tables and verdict from the result file")
    args = parser.parse_args()
    if args.markdown:
        markdown(json.loads((RESULTS / f"{RESULT_NAME}.json").read_text()))
        return 0
    policies, attempts = (P.PILOTS, 1) if args.pilot else (P.POLICIES, ATTEMPTS)
    path = PILOT_REPLIES if args.pilot else REPLIES
    if args.synthesize:
        return 0 if synthesize(policies, attempts, path) else 1
    environment = report.environment(embedder_dir().name)
    started = time.time()
    rows = run(policies, load_replies(path), attempts)
    names = [p.name for p in policies]
    record = {
        "experiment": "G3", "environment": environment,
        "config": {"model": MODEL, "effort": EFFORT, "max_tokens": MAX_TOKENS, "attempts": attempts,
                   "prompt_examples": PROMPT_EXAMPLES, "epsilons": EPSILONS, "delta": DELTA,
                   "role_sizes": P.ROLE_SIZES, "data_salt": P.DATA_SALT, "budget_usd": BUDGET_USD,
                   "policies": [{"name": p.name, "linear": p.linear, "classes": p.classes} for p in policies]},
        "spend_usd": spent(), "rows": rows, "summary": summarise(rows, names),
        "verdict": judge(rows, names) if not args.pilot else None,
        "seconds": round(time.time() - started, 1),
    }
    if args.pilot:
        for s in record["summary"]:
            if s["epsilon"] == PRIMARY_EPSILON:
                log(f"pilot {s['arm']}: coverage {s['coverage']['mean']:.1%}, built {s['built']}/{s['modules']}, "
                    f"valid {s['valid']}/{s['certified']}")
        log(f"spent ${record['spend_usd']:.2f}")
        return 0
    log(f"wrote {report.write(RESULT_NAME, record)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
