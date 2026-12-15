"""kasc-compile-worker: kascd's background compiler for one route. kascd runs it, one at a time:

    python3 -E scripts/kasc_compile_worker.py --job $KASC_HOME/compile/<name>.job.json

The job (written by src/compiler.rs) holds the route's traces in two lists. `samples` is a
uniform random sample of the route's traffic: every request while no module is active, then one
coin per request at `canary_rate`. `examples` are the active module's other declined requests.
The job also holds user texts of other routes (OOD probes), earlier failures, the `[compiler]`
table (with `epsilon` and `delta`), kascd's listen address and the embedder snapshot.

A sample's role is fixed by a hash of its timestamp and text: `certify_share` of them certify,
the rest fit. No module of the route ever trains on a certify sample, so each one can certify the
next. The worker:

1. `cold` (the same request answered the same way >= 3 times): one prototype column per request,
   uncertified, as in v1;
2. `full`, the route's first module: asks the compiler LLM for a synthesis spec
   (scripts/kasc_synth.py; a backend that cannot answer degrades to `embed_head`) and builds it on
   the fit traces. `embed_head`: ridge on the request embedding, lambda by exact leave-one-out,
   with the Stage 2 gate (experiment G2). `table`: the LLM's decision table over the JSON
   message's fields, compiled into exact layers by scripts/kasc_table.py and checked against the
   table on both sides of every threshold (G3); no Stage 2 gate, and FP32 scales and biases. A
   table that cannot be compiled exactly degrades to `embed_head`. With a table, the LLM may also
   write the route's system prompt as a template (scripts/kasc_template.py): the module then
   serves every instance of it, reading the prompt's number and enum arguments as inputs, and is
   certified here on the route's own samples at the route's own argument values (template routes,
   docs/V2_PROPOSAL.md 8.1). A template that does not fit the route's prompt is dropped, and so is
   a table that reads arguments without one. No LLM-written code runs;
3. `recompile`, a route whose active `embed_head` module has seen the route's traces double: an
   analytic `embed_head` on the fit samples plus the declined requests. Replies outside its
   classes train its ABSTAIN column, and it has no Stage 2 gate (G2b);
   `revise`, a prompt that nearly matches an active template module's template: the LLM rewrites
   the template to cover both prompts, and the old table is compiled with it on the source
   deployment's samples, certified as the original was and born in shadow (docs/V2_PROPOSAL.md 8.3);
4. certifies the INT8 candidate's answer threshold on the certify samples (Learn-then-Test,
   scripts/kasc_certify.py) and writes it as `decide_min`. It refuses when no threshold certifies
   error <= epsilon or the rest of the Reality Gate fails, and refuses a recompile that does not
   beat the module it would replace on the same certify samples;
5. refuses a candidate whose tensor payload matches an archived module or an earlier refusal;
6. writes `modules/<name>.state.json` and then `modules/<name>.kasc`, each atomically: a first
   module in shadow, a recompile active (kascd then archives the module it replaces). kascd
   reloads when the worker exits 0.

Prints one JSON object on stdout. Exit 0 compiled, 1 refused (the object holds the reason, the
failing gates and the payload hash for kascd's negative receipt), 2 bad job.
"""

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import kasc_build as kb
import kasc_certify as kc
import kasc_reply as kr
import kasc_synth
import kasc_table as kt
import kasc_template as ktp

COLD_REPEATS = 3
COLD_MIN_COSINE = 0.96
COLD_MAX_PROTOTYPES = 15
FULL_MIN_TRACES = kb.RIDGE_MIN_TRACES
MIN_PER_REPLY = kb.MIN_TRACES_PER_REPLY
PROMPT_EXAMPLES = 64
SCHEMA_MIN_FIT = 0.8  # share of traces a spec's text_field or table fields must fit
# kasc.abi storage: INT8 weights, with FP16 (STORAGE) or FP32 (EXACT_STORAGE) for everything else.
STORAGE, EXACT_STORAGE = "int8", "int8_fp32"
# The score of a request the module will not answer (gate closed, or ABSTAIN wins): below every
# output, so no certified threshold can admit it.
REFUSED = -1.0

# The Reality Gate (docs/V1_DESIGN.md section 6) beside the certificate, which replaced its
# held-out agreement check (docs/V2_PROPOSAL.md section 8).
MIN_HELDOUT_COVERAGE = kb.MIN_HELDOUT_COVERAGE
MIN_OOD_ABSTAIN = kb.MIN_OOD_ABSTAIN
MIN_INT8_PARITY = kb.MIN_INT8_PARITY
MAX_DELTA_NLL = kb.MAX_DELTA_NLL
MAX_CRITICAL_ERROR = 0.005

TEMPLATE_CONTRACTS = """\
embed_head: one clipped-ReLU layer from the request embedding (bge-base-en-v1.5) to one column per
  class, fitted by ridge regression on the traces. Use it when the reply depends on the meaning of
  free text.
table: the reply is a rule over fields of the user message (a JSON object). Write the rule as a
  decision table under "table"; kascd compiles it into exact weights and checks them against it.
  The decision table:
""" + kt.FORMAT

PROMPT_TEMPLATE_CONTRACT = """\
prompt_template (table only, optional): other deployments of this task may send the route's system
prompt with some parts set differently. To serve them with the same module, write that prompt as a
template:
{"template": "<the system prompt, character for character, with each argument replaced by {name}>",
 "arguments": """ + ktp.ARGUMENT_SPECS + """}
""" + ktp.FORMAT + "\n" + ktp.NAME_RULES + "\n" + kt.ARGUMENTS_FORMAT


class Refused(Exception):
    """`facts` go into kascd's negative receipt: `attempt` (what was tried), `evidence` and
    `retry_growth` (a near miss of the certificate, kasc_certify.retry_growth)."""

    def __init__(self, reason, gates=None, payload=None, facts=None):
        super().__init__(reason)
        self.gates, self.payload, self.facts = gates or [], payload, facts or {}


def log(message):
    print(f"kasc-compile: {message}", file=sys.stderr, flush=True)


def fold(text):
    return " ".join(text.lower().split())


# --- Examples ----------------------------------------------------------------------------------


def is_certify_sample(sample, share):
    """A sample's role, fixed by its timestamp and text, so it never changes between compiles."""
    digest = hashlib.sha256(f"{sample['timestamp']}\n{sample['text']}".encode()).digest()
    return int.from_bytes(digest[:8], "big") < share * 2 ** 64


def split_roles(job):
    """(fit, certify): the declined requests plus the fit samples, and the certify samples."""
    samples = job["samples"]
    certify = [s for s in samples if is_certify_sample(s, job["certify_share"])]
    fit = job["examples"] + [s for s in samples if not is_certify_sample(s, job["certify_share"])]
    return fit, certify


def cold_examples(examples):
    """Texts asked >= COLD_REPEATS times (case and whitespace folded), always answered alike with
    text (an empty reply, e.g. a tool call, is no answer a module could give). A JSON object is
    never one: near-verbatim embeddings do not tell its numbers apart (docs/V2_PROPOSAL.md 8.2)."""
    replies, counts, raw = {}, Counter(), {}
    for example in (e for e in examples if e["reply"].strip() and json_object(e["text"]) is None):
        key = fold(example["text"])
        replies.setdefault(key, set()).add(example["reply"])
        counts[key] += 1
        raw.setdefault(key, example["text"])
    chosen = [k for k, n in counts.most_common() if n >= COLD_REPEATS and len(replies[k]) == 1]
    chosen = chosen[:COLD_MAX_PROTOTYPES]
    return [raw[k] for k in chosen], [next(iter(replies[k])) for k in chosen]


def recurring_classes(replies):
    """Replies that recur often enough to be a module's answers; an empty reply never is."""
    counts = Counter(replies)
    recurring = {r for r, n in counts.items() if n >= MIN_PER_REPLY and r.strip()}
    if len(recurring) < 2 or sum(counts[r] for r in recurring) < FULL_MIN_TRACES:
        return None
    return recurring


def consistent(examples):
    """kb.consistent_examples over job examples: one reply per distinct text, conflicts dropped."""
    return kb.consistent_examples([{"user_text": e["text"], "upstream_response": e["reply"]} for e in examples])


def json_object(text):
    """The user message as a JSON object, or None when it is not one."""
    try:
        message = json.loads(text)
    except ValueError:
        return None
    return message if isinstance(message, dict) else None


def input_columns(schema):
    """The schema's field columns, then its prompt-argument columns, as kascd orders them."""
    return (schema.get("fields") or []) + (schema.get("arguments") or [])


def column_value(column, value):
    """A field or argument value as kascd reads it under the column's encoding, or None."""
    if column["encoding"] == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if column["encoding"] == "one_hot" and value in column["values"]:
        return value
    return None


def parse_inputs(texts, schema, arguments=None):
    """(embed text, raw input values) per user text under `schema`, or None where it does not fit.
    Mirrors src/features.rs: with a text_field the user message must be a JSON object; fields come
    from the message, and arguments from `arguments`, the system prompt's values."""
    fields = schema.get("fields") or []
    argument_columns = schema.get("arguments") or []
    text_field = schema.get("text_field")
    parsed = []
    for text in texts:
        message = json_object(text)
        embed_text = text
        if message is not None and text_field is not None:
            embed_text = message.get(text_field)
            if not isinstance(embed_text, str):
                parsed.append(None)
                continue
        values = [column_value(c, (message or {}).get(c["name"])) for c in fields] + \
            [column_value(c, (arguments or {}).get(c["name"])) for c in argument_columns]
        parsed.append(None if any(v is None for v in values) else (embed_text, values))
    return parsed


def field_columns(rows, fields):
    """The schema fields' x columns, as kascd builds them (src/features.rs): a number as itself,
    an enum one-hot over its values."""
    columns = [np.zeros((len(rows), 0))]
    for index, field in enumerate(fields):
        values = [row[index] for row in rows]
        if field["encoding"] == "number":
            columns.append(np.array(values, dtype=np.float64).reshape(len(rows), 1))
        else:
            onehot = [[1.0 if v == allowed else 0.0 for allowed in field["values"]] for v in values]
            columns.append(np.array(onehot, dtype=np.float64).reshape(len(rows), len(field["values"])))
    return np.concatenate(columns, axis=1)


def module_inputs(texts, schema, embed, arguments=None):
    """x as kascd builds it for each text that fits `schema` (embedding, then field and argument
    columns, in float32 as kascd computes), and the indices of those texts; texts that do not fit
    are requests the module never sees. `arguments`: the system prompt's values, for a template
    module."""
    parsed = parse_inputs(texts, schema, arguments)
    rows = [i for i, p in enumerate(parsed) if p is not None]
    if not rows:
        return np.zeros((0, 0), dtype=np.float32), rows
    x_text = embed([parsed[i][0] for i in rows])
    x_fields = field_columns([parsed[i][1] for i in rows], input_columns(schema))
    return np.concatenate([x_text, x_fields], axis=1).astype(np.float32), rows


# --- Templates ---------------------------------------------------------------------------------


@dataclass
class Candidate:
    """A route's first module before certification: what kascd would serve, and what certifying
    it needs."""

    template: str
    schema: dict  # kasc.abi input_schema
    tensors: dict
    router: dict  # kasc.router
    exact: bool  # FP32 scales and biases (kasc_build.write_kasc)
    payload: str  # sha256 of the stored tensors
    served: dict  # the tensors as kascd loads them
    x: np.ndarray  # the fit rows, as kascd builds them
    labels: np.ndarray  # each fit row's column
    tune_outputs: np.ndarray | None  # leave-one-out outputs on the fit rows; None: the served ones
    x_ood: np.ndarray | None  # OOD probes as inputs; None for a module without a Stage 2 gate
    facts: dict  # for the receipt
    # A template module's prompt template; its traces carry the route's own argument values.
    prompt_template: ktp.Template | None = None

    @property
    def arguments(self):
        return self.prompt_template.seen if self.prompt_template else None


def with_abstain(weights, bias):
    return np.concatenate([weights, np.zeros((weights.shape[0], 1))], axis=1), np.append(bias, 0.0)


def embed_head_candidate(text_field, texts, labels, columns, embed, ood_texts, serve):
    """Ridge from the request embedding (of `text_field`, else the whole message) to one column
    per class, lambda by exact leave-one-out, plus an ABSTAIN column of zeros and the Stage 2 gate."""
    schema = {"text_field": text_field, "fields": []}
    parsed = parse_inputs(texts, schema)
    facts = {}
    if text_field is not None and sum(p is not None for p in parsed) < SCHEMA_MIN_FIT * len(texts):
        log(f"degraded: text_field {text_field!r} fits {sum(p is not None for p in parsed)}/{len(texts)} traces; "
            "embedding the whole message")
        facts["text_field_refused"] = text_field
        schema = {"text_field": None, "fields": []}
        parsed = parse_inputs(texts, schema)
    rows = [i for i, p in enumerate(parsed) if p is not None]
    x_text, labels = embed([parsed[i][0] for i in rows]), labels[rows]
    u, tau, gate_facts = kb.background_gate(x_text, embed(list(kb.BACKGROUND_TEXTS)).mean(axis=0))
    weights, bias, ridge_facts, loo = kb.ridge_readout(x_text, labels, len(columns))
    w0, b0 = with_abstain(weights, bias)
    dim = x_text.shape[1]
    tensors = {"input_scale": np.ones(dim), "input_shift": np.zeros(dim), "w0": w0, "b0": b0,
               "router_centroid": kb.unit(x_text.mean(axis=0))[None, :], "router_u": u[None, :],
               "router_tau": np.array([tau])}
    payload, served = serve(tensors, False)
    return Candidate("embed_head", schema, tensors, ROUTER_META, False, payload, served, x_text.astype(np.float32),
                     labels, np.concatenate([np.clip(loo, 0, 1), np.zeros((len(loo), 1))], axis=1),
                     embed(ood_texts).astype(np.float32), facts | gate_facts | ridge_facts | {"train_count": len(rows)})


def table_candidate(raw, texts, labels, columns, embed, serve, template=None):
    """The LLM's decision table compiled into exact layers after the request embedding (which they
    ignore), stored with FP32 scales and biases, and checked: the served network must answer as the
    table does on both sides of every threshold. No Stage 2 gate: a message that fits the table's
    fields is in its domain. With a prompt `template`, the table reads the template's number and
    enum arguments, at the route's own values on every trace (as kascd fills them from the prompt),
    and the check probes other values of them too. Raises kt.BadTable when the table cannot be
    served exactly, or reads arguments without a template."""
    seen = template.seen if template else {}
    observed = [m | seen for m in map(json_object, texts) if m is not None]
    raw = {k: v for k, v in raw.items() if k != "arguments"} if isinstance(raw, dict) else raw
    if template is not None and template.module_arguments:
        raw["arguments"] = template.module_arguments
    table = kt.validate(raw, columns, observed)
    schema = kt.input_schema(table)
    x, rows = module_inputs(texts, schema, embed, seen)
    if len(rows) < SCHEMA_MIN_FIT * len(texts):
        raise kt.BadTable(f"its fields fit {len(rows)} of {len(texts)} traced requests")
    dim = x.shape[1] - kt.columns(table)[1]
    centroid = np.concatenate([kb.unit(x[:, :dim].astype(np.float64).mean(axis=0)), np.zeros(x.shape[1] - dim)])
    tensors = kt.tensors(table, columns, lead=dim) | {"router_centroid": centroid[None, :]}
    payload, served = serve(tensors, True)
    probes = kt.probes(table, observed)
    wrong = kt.mismatches(table, served, columns, probes)
    if wrong:
        raise kt.BadTable(f"the compiled network disagrees with the table on {len(wrong)} of {len(probes)} probes, "
                          f"e.g. {wrong[0]}")
    facts = {"table": table, "table_check": {"probes": len(probes), "mismatches": 0}, "train_count": len(rows)}
    return Candidate("table", schema, tensors, GATELESS_ROUTER_META, True, payload, served, x, labels[rows], None,
                     None, facts, template)


# --- Certification -----------------------------------------------------------------------------


def answer_scores(x, tensors, outputs=None):
    """What kascd thresholds (src/kasc.rs): per row, the best column's output where the gate is
    open and an answer column wins (answer columns win ties), else REFUSED; and that column.
    `outputs` replaces the served ones, e.g. with leave-one-out outputs on training rows."""
    outputs = kb.run_head(x, tensors) if outputs is None else outputs
    choice = outputs.argmax(axis=1)
    answerable = kb.gate_open(x, tensors) & (choice != outputs.shape[1] - 1)
    return np.where(answerable, outputs.max(axis=1), REFUSED), choice


def certify_samples(texts, replies, schema, embed, int8, columns, reading, arguments=None):
    """Scores and losses of the served module on the certify samples, every one counted: a sample
    that does not fit the schema is one the module never answers. A loss is an answer that is not
    the reply's under `reading` (kasc_reply). Also returns the inputs and replies of those that
    fit, for the rest of the Reality Gate. `arguments` as in module_inputs."""
    x, rows = module_inputs(texts, schema, embed, arguments)
    scores, losses = np.full(len(texts), REFUSED), np.zeros(len(texts), dtype=bool)
    if rows:
        fitted, choice = answer_scores(x, int8)
        given = [columns[c] if c < len(columns) else None for c in choice]
        scores[rows] = fitted
        losses[rows] = [not reading.agrees(g, replies[i]) for g, i in zip(given, rows)]
    return scores, losses, x, [replies[i] for i in rows]


def certify(tune_scores, tune_losses, scores, losses, epsilon, delta):
    """Learn-then-Test along a grid fixed from the fit rows alone. The grid comes from the rows
    the module would answer: a threshold at REFUSED would count refused requests as answered."""
    return certify_with_evidence(tune_scores, tune_losses, scores, losses, epsilon, delta)[0]


def certify_with_evidence(tune_scores, tune_losses, scores, losses, epsilon, delta):
    """`certify`, and the evidence of its first test, (answered, errors)."""
    answerable = tune_scores > REFUSED
    grid = kc.threshold_grid(tune_scores[answerable], tune_losses[answerable], len(scores), epsilon, delta)
    return kc.learn_then_test(scores, losses, grid, epsilon, delta), kc.first_test(scores, losses, grid)


def certificate_record(certificate, samples, grid):
    return {"epsilon": certificate.epsilon, "delta": certificate.delta, "threshold": certificate.threshold,
            "certify_samples": samples, "answered": certificate.answered, "errors": certificate.errors,
            "bound": round(certificate.bound, 6),
            "coverage": round(certificate.answered / samples, 6) if samples else 0.0, "grid": grid}


def check_certified(certificate, samples, payload, evidence):
    """The certificate's gate; a refusal reports its first test (`evidence`, (answered, errors))
    and the growth of the certify split at which that error rate would certify."""
    gate = kb.gate("certified_error_bound", certificate.bound, f"<= {certificate.epsilon} (delta {certificate.delta})",
                   certificate.threshold is not None)
    if certificate.threshold is None:
        answered, errors = evidence
        facts = {"evidence": {"answered": answered, "errors": errors}}
        growth = kc.retry_growth(errors, answered, certificate.epsilon, certificate.delta)
        if growth is not None:
            facts["retry_growth"] = growth
        raise Refused(f"no answer threshold certifies error <= {certificate.epsilon:.1%} (delta "
                      f"{certificate.delta:.0%}) on {samples} certify samples ({errors} of {answered} answered "
                      f"wrong at the first threshold)", [gate], payload, facts)
    return gate


# --- Reality Gate ------------------------------------------------------------------------------


def reality_gates(certified, samples, x, truth, columns, x_others, x_ood, fp32, int8, decide_min, critical,
                  reading):
    """The checks beside the certificate, on the certify samples that fit the schema (`x`,
    `truth`, the replies); `samples` counts every certify sample. Agreement is with the answer
    each reply gives under `reading` (kasc_reply), so a label_map merge must be right. `x_ood` is
    None for a module without a gate."""
    abstain = len(columns)
    decisions = kb.decide(x, int8, decide_min) if len(x) else np.zeros(0, dtype=int)
    given = [columns[d] if d != abstain else None for d in decisions]
    truth = [reading.answer(t) for t in truth]
    critical_errors = sum(g is not None and g != t and (g in critical or t in critical)
                          for g, t in zip(given, truth))
    critical_rate = critical_errors / samples
    coverage = sum(g is not None for g in given) / samples
    every = np.concatenate([part for part in (x_others, x, x_ood) if part is not None and len(part)])
    parity = float(np.mean(kb.decide(every, fp32, decide_min) == kb.decide(every, int8, decide_min)))
    labels = np.array([columns.index(t) if t in columns else -1 for t in truth], dtype=int)
    known = labels >= 0
    delta = (kb.mean_nll(x[known], int8, labels[known]) - kb.mean_nll(x[known], fp32, labels[known])
             if known.any() else 0.0)
    gate = kb.gate
    gates = [
        certified,
        gate("heldout_coverage", coverage, f">= {MIN_HELDOUT_COVERAGE}", coverage >= MIN_HELDOUT_COVERAGE),
        gate("int8_parity", parity, f">= {MIN_INT8_PARITY}", parity >= MIN_INT8_PARITY),
        gate("delta_nll", abs(delta), f"|x| <= {MAX_DELTA_NLL}", abs(delta) <= MAX_DELTA_NLL),
        gate("critical_error_rate", critical_rate, f"< {MAX_CRITICAL_ERROR}", critical_rate < MAX_CRITICAL_ERROR),
    ]
    if x_ood is not None:
        ood_abstain = float(np.mean(kb.decide(x_ood, int8, decide_min) == abstain))
        gates.append(gate("ood_abstain_recall", ood_abstain, f">= {MIN_OOD_ABSTAIN}", ood_abstain >= MIN_OOD_ABSTAIN))
    return gates


# --- Archive: hypotheses that already failed ---------------------------------------------------


def failed_payloads(archive_dir):
    """Payload hashes of archived modules and of earlier refusals, by file."""
    from safetensors import safe_open

    known = {}
    for path in sorted(archive_dir.glob("*.kasc")):
        try:
            with safe_open(str(path), "numpy") as artifact:
                receipt = json.loads(artifact.metadata().get("kasc.receipt", "{}"))
        except Exception:  # an unreadable archive entry cannot vouch for anything
            continue
        if receipt.get("payload_sha256"):
            known[receipt["payload_sha256"]] = path.name
    for path in sorted(archive_dir.glob("*.refused.*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8")).get("payload_sha256")
        except (OSError, ValueError):
            continue
        if payload:
            known[payload] = path.name
    return known


def check_not_archived(payload, archive_dir, gates):
    earlier = failed_payloads(archive_dir).get(payload)
    if earlier:
        raise Refused(f"identical to a hypothesis that already failed ({earlier})", gates, payload)


# --- Writing the module ------------------------------------------------------------------------


def now_utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def install(modules_dir, name, tensors, abi, router, receipt, reason):
    """Sidecar first, then the module, each renamed into place, both in `abi['mode']`; kascd only
    mounts `*.kasc`, so no reload ever sees the module without its sidecar's mode."""
    partial = modules_dir / f"{name}.kasc.partial"
    payload = kb.write_kasc(partial, tensors, abi, router, receipt, exact=abi["storage"] == EXACT_STORAGE)
    artifact = hashlib.sha256(partial.read_bytes()).hexdigest()
    sidecar = {"mode": abi["mode"], "since": time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime()),
               "reason": reason, "artifact_sha256": artifact}
    state_partial = modules_dir / f"{name}.state.json.partial"
    state_partial.write_text(json.dumps(sidecar), encoding="utf-8")
    state_partial.replace(modules_dir / f"{name}.state.json")
    partial.replace(modules_dir / f"{name}.kasc")
    return payload, artifact


def served(scratch_dir, name, tensors, exact=False):
    """The candidate's tensors as kascd will load them (INT8; `exact`: FP32 scales and biases),
    and their payload hash."""
    scratch = scratch_dir / f".{name}.candidate"
    payload = kb.write_kasc(scratch, tensors, {"format": "kasc/0"}, {}, {}, exact=exact)
    try:
        return payload, kb.read_kasc(scratch)
    finally:
        scratch.unlink()


def read_abi(path):
    return read_section(path, "kasc.abi")


def read_section(path, section):
    from safetensors import safe_open

    with safe_open(str(path), "numpy") as artifact:
        return json.loads(artifact.metadata()[section])


def abi_for(route_key, template, num_layers, width, schema, classes, decide_min, critical, mode, exact=False,
            prompt_template=None, reply_format="text"):
    """kasc.abi. A template module (`prompt_template`) has no route_key: kascd derives its route
    from the template. `reply_format`: how kascd reads an upstream reply's answer (kasc_reply)."""
    abi = {
        "format": "kasc/0", "template": template, "runner": "clipped_relu_mlp", "num_layers": num_layers,
        "compute_dtype": "float32", "input_shape": [None, width], "input_schema": schema,
        "route_key": route_key, "embedder": kb.EMBEDDER, "scope": "route", "mode": mode,
        "critical_outputs": critical, "output_columns": [*classes, kb.ABSTAIN],
        "decision_columns": len(classes) + 1, "abstain_index": len(classes), "decide_min": decide_min,
        "storage": EXACT_STORAGE if exact else STORAGE, "reply_format": reply_format,
    }
    if prompt_template is not None:
        abi["route_key"], abi["prompt_template"] = None, prompt_template
    return abi


STAGE1_META = {"centroid": "router_centroid", "similarity": "dot"}
ROUTER_META = {"stage1": STAGE1_META,
               "stage2": {"u": "router_u", "tau": "router_tau", "gate": "abstain unless u.x - tau > 0"}}
# A recompiled module has no Stage 2 gate: its ABSTAIN column turns prose away (G2b).
GATELESS_ROUTER_META = {"stage1": STAGE1_META}


# --- The three paths ---------------------------------------------------------------------------


def compile_cold(job, embed, ood_texts, base_receipt):
    texts, replies = cold_examples(job["examples"] + job["samples"])
    if not texts:
        raise Refused(f"no request was asked {COLD_REPEATS} times with one consistent reply")
    x, x_ood = embed(texts), embed(ood_texts)
    tensors, decide_min = kb.build_cold(x, COLD_MIN_COSINE)
    abi = abi_for(job["route_key"], "embed_head", 1, x.shape[1], {"text_field": None, "fields": []}, replies,
                  decide_min, [], "shadow")
    receipt = base_receipt | {"regime": "cold_prototype", "template": "embed_head", "prototypes": len(texts),
                              "min_cosine": COLD_MIN_COSINE}
    payload, int8 = served(job_dir(job), job["name"], tensors)
    fp32 = {k: v.astype(np.float32) for k, v in tensors.items()}
    gates = kb.cold_gates(x, np.arange(len(texts)), x_ood, fp32, int8, decide_min)
    return tensors, abi, ROUTER_META, receipt, gates, payload


def example_text(text):
    """A traced user message for the prompt, on one line: a JSON object as JSON (as G3 showed it),
    anything else as a JSON string."""
    message = json_object(text)
    return json.dumps(message if message is not None else text)


def ask_for_spec(job, texts, replies, classes):
    config = job["compiler"]
    backend = config.get("backend", "analytic")
    analytic = {"template": "embed_head", "label_map": {}, "critical_outputs": [], "text_field": None, "table": None,
                "reply_format": "text"}
    if backend == "analytic":
        return analytic, "analytic"
    rng = np.random.default_rng(kb.SPLIT_SEED)
    shown = rng.permutation(len(texts))[:PROMPT_EXAMPLES]
    prompt = "\n".join([
        "You are kascd's compiler. Traced requests to one LLM route are listed below with the upstream",
        "model's replies. Choose how to compile a small exact module that reproduces those replies.",
        "Reply with ONE JSON object matching this schema and nothing else:",
        json.dumps(kasc_synth.SPEC_SCHEMA, indent=1),
        "", "Templates:", TEMPLATE_CONTRACTS, "", PROMPT_TEMPLATE_CONTRACT, "", kr.PROMPT,
        "", f"System prompt of the route:\n{job.get('system') or '(none)'}",
        "", f"Classes (reply texts that recur): {json.dumps(sorted(classes))}",
        f"Reply histogram: {json.dumps(Counter(replies).most_common())}",
        "", "Examples (user message -> reply):",
        *[f"{example_text(texts[i])} -> {json.dumps(replies[i])}" for i in shown],
        "", "Earlier attempts on this route that the Reality Gate refused:",
        json.dumps(job.get("prior_failures") or []),
    ])
    try:
        return kasc_synth.synthesize(prompt, sorted(classes), config, job.get("listen", "")), backend
    except kasc_synth.Unavailable as reason:
        log(f"degraded: {backend}: {reason}; analytic synthesis only")
        return analytic, f"analytic (degraded from {backend})"


def compile_full(job, embed, ood_texts, base_receipt):
    """The route's first module, from the fit traces; certified on the certify samples. A refusal
    carries what was tried (`attempt`) into kascd's negative receipt."""
    fit, certify_set = split_roles(job)
    texts, replies, conflicting = consistent(fit)
    classes = recurring_classes(replies)
    if classes is None:
        raise Refused(f"{len(texts)} distinct requests but no 2 replies recur >= {MIN_PER_REPLY} times "
                      f"over >= {FULL_MIN_TRACES} requests")
    keep = [i for i, r in enumerate(replies) if r in classes]
    spec, synthesis = ask_for_spec(job, [texts[i] for i in keep], [replies[i] for i in keep], classes)
    attempt = {"template": spec["template"], "synthesis": synthesis, "synthesis_spec": spec}
    try:
        return build_full(job, spec, synthesis, fit, certify_set, classes, embed, ood_texts, base_receipt)
    except Refused as refusal:
        refusal.facts.setdefault("attempt", attempt)
        raise


def reply_reading(spec, replies, classes):
    """The route's reading of replies (kasc_reply) and the receipt's facts on it. Under `label` the
    labels are the one-line classes, and the spec's `label` stands only if MIN_BARE_LABEL_SHARE of
    the fit replies already are a bare label."""
    if spec["reply_format"] != "label":
        return kr.Reading(), {}
    labels = kr.one_line(classes)
    share = kr.bare_share(replies, labels)
    facts = {"bare_label_share": round(share, 6)}
    if share < kr.MIN_BARE_LABEL_SHARE:
        why = f"{share:.1%} of fit replies are a bare label, under {kr.MIN_BARE_LABEL_SHARE:.0%}"
        log(f"degraded: reply_format label refused ({why}); replies are compared as text")
        return kr.Reading(), facts | {"reply_format_refused": why}
    read = [kr.answer(r, "label", labels) for r in replies]
    facts["read_from_last_line"] = sum(a is not None and r.strip() != a for r, a in zip(replies, read))
    return kr.Reading("label", frozenset(labels)), facts


def build_full(job, spec, synthesis, fit, certify_set, classes, embed, ood_texts, base_receipt, template=None):
    """The spec's module, certified on `certify_set`. `template`: a prompt template the caller has
    already checked (a revision or an adoption), whose `seen` values are the arguments of every
    fit and certify sample; else the spec's own, checked against the route's prompt."""
    template_refused = None
    if template is None:
        template, template_refused = route_template(job, spec)
    reading, reply_facts = reply_reading(spec, [e["reply"] for e in fit], classes)
    if reading.format == "label":  # fit on answers: a wrapped reply teaches its label
        fit = [e | {"reply": reading.answer(e["reply"])} for e in fit if reading.answer(e["reply"]) is not None]
    texts, replies, conflicting = consistent(fit)
    keep = [i for i, r in enumerate(replies) if r in classes]
    texts, replies = [texts[i] for i in keep], [replies[i] for i in keep]
    canonical = [spec["label_map"].get(r, r) for r in replies]
    counts = Counter(canonical)
    columns = sorted(counts, key=lambda c: (-counts[c], c))
    labels = np.array([columns.index(c) for c in canonical])
    reading = kr.Reading(reading.format, frozenset(columns))

    def serve(tensors, exact):
        return served(job_dir(job), job["name"], tensors, exact)

    candidate, refused_table = None, None
    if spec["template"] == "table":
        try:
            candidate = table_candidate(spec["table"], texts, labels, columns, embed, serve, template)
        except kt.BadTable as reason:
            log(f"degraded: table refused ({reason}); embed_head")
            refused_table = str(reason)
    if candidate is None:
        candidate = embed_head_candidate(spec["text_field"], texts, labels, columns, embed, ood_texts, serve)

    c = candidate
    fp32 = {k: v.astype(np.float32) for k, v in c.tensors.items()}
    tune_scores, tune_choice = answer_scores(c.x, c.served, c.tune_outputs)
    scores, losses, x_certify, truth = certify_samples([s["text"] for s in certify_set],
                                                       [s["reply"] for s in certify_set], c.schema, embed, c.served,
                                                       columns, reading, c.arguments)
    epsilon, delta = job["compiler"]["epsilon"], job["compiler"]["delta"]
    certificate, evidence = certify_with_evidence(tune_scores, tune_choice != c.labels, scores, losses, epsilon, delta)
    try:
        certified = check_certified(certificate, len(certify_set), c.payload, evidence)
    except Refused as refusal:  # what was built, which a refused table makes differ from the spec
        refusal.facts["attempt"] = {"template": c.template, "synthesis": synthesis, "synthesis_spec": spec} | \
            ({"table_refused": refused_table} if refused_table else {})
        raise
    gates = reality_gates(certified, len(certify_set), x_certify, truth, columns, c.x, c.x_ood, fp32, c.served,
                          certificate.threshold, set(spec["critical_outputs"]), reading)

    num_layers = sum(1 for k in c.tensors if kb.LAYER_WEIGHT.fullmatch(k))
    prompt_template = None
    if c.prompt_template is not None:
        prompt_template = c.prompt_template.to_json() | {"response_format": job.get("response_format") or ""}
    abi = abi_for(job["route_key"], c.template, num_layers, c.x.shape[1], c.schema, columns, certificate.threshold,
                  spec["critical_outputs"], "shadow", c.exact, prompt_template, reading.format)
    receipt = base_receipt | c.facts | reply_facts | {
        "regime": "full", "template": c.template, "synthesis": synthesis, "synthesis_spec": spec,
        "label_map": spec["label_map"], "reply_format": reading.format,
        "dropped_inconsistent": conflicting, "reply_counts": dict(Counter(replies)),
        "certificate": certificate_record(certificate, len(certify_set),
                                          "leave_one_out" if c.tune_outputs is not None else "in_sample"),
    }
    if c.prompt_template is not None:
        # Every certify sample is the source route's: one deployment, at its own argument values.
        receipt["certificate"]["deployments"] = 1
        receipt |= {"source_route_key": job["route_key"], "source_arguments": c.prompt_template.seen}
    elif template is not None:
        receipt["template_refused"] = "the table was refused, and an embed_head module serves its prompt only"
    if template_refused:
        receipt["template_refused"] = template_refused
    if refused_table:
        receipt["table_refused"] = refused_table
    return c.tensors, abi, c.router, receipt, gates, c.payload


def route_template(job, spec):
    """The spec's prompt template, checked against the route's own system prompt: (template,
    None), or (None, why it was dropped). Only a table spec may carry one."""
    raw = spec.get("prompt_template")
    if spec["template"] != "table" or raw is None:
        return None, None
    try:
        return ktp.compile_template(raw, job.get("system") or ""), None
    except ktp.BadTemplate as reason:
        log(f"degraded: prompt template refused ({reason}); the module serves this route's prompt only")
        return None, str(reason)


def answer_labels(abi):
    """A module's answers: its decision columns other than ABSTAIN."""
    return frozenset(c for i, c in enumerate(abi["output_columns"][:abi["decision_columns"]]) if i != abi["abstain_index"])


def replaced_module(job, x, truth, samples, delta):
    """How the active module does on the same certify samples, its replies read as it reads them:
    (coverage, bound, record)."""
    path = Path(job["replaces"]["path"])
    abi, tensors = read_abi(path), kb.read_kasc(path)
    reading = kr.Reading(abi.get("reply_format") or "text", answer_labels(abi))
    decisions = kb.decide(x, tensors, abi["decide_min"]) if len(x) else np.zeros(0, dtype=int)
    given = [(abi["output_columns"][d], t) for d, t in zip(decisions, truth) if d != abi["abstain_index"]]
    answered, errors = len(given), sum(not reading.agrees(g, t) for g, t in given)
    bound = kc.upper_bound(errors, answered, delta)
    record = {"name": job["replaces"]["name"], "answered": answered, "errors": errors, "bound": round(bound, 6),
              "coverage": round(answered / samples, 6) if samples else 0.0}
    return record["coverage"], bound, record


def compile_recompile(job, embed, ood_texts, base_receipt):
    """A new module for a route that has an active one: analytic `embed_head` on the fit samples
    plus the active module's declined requests, ABSTAIN learned from replies outside its classes,
    no Stage 2 gate. Mounted only if it beats the active module on the same certify samples."""
    fit, certify_set = split_roles(job)
    active = read_abi(Path(job["replaces"]["path"]))
    schema = {"text_field": (active.get("input_schema") or {}).get("text_field"), "fields": []}
    reply_format = active.get("reply_format") or "text"
    if reply_format == "label":  # as the active module reads them; a reply with no answer trains ABSTAIN
        known = kr.Reading("label", answer_labels(active))
        fit = [e | {"reply": known.answer(e["reply"]) or e["reply"]} for e in fit]
    texts, replies, conflicting = consistent(fit)
    parsed = parse_inputs(texts, schema)
    rows = [i for i, p in enumerate(parsed) if p is not None]
    texts, replies = [parsed[i][0] for i in rows], [replies[i] for i in rows]
    classes = recurring_classes(replies)
    if classes is None:
        raise Refused(f"{len(texts)} distinct requests but no 2 replies recur >= {MIN_PER_REPLY} times "
                      f"over >= {FULL_MIN_TRACES} requests")
    counts = Counter(r for r in replies if r in classes)
    columns = sorted(counts, key=lambda c: (-counts[c], c))
    abstain = len(columns)
    labels = np.array([columns.index(r) if r in classes else abstain for r in replies])

    x = embed(texts)
    weights, bias, fit_facts, loo = kb.ridge_readout(x, labels, abstain + 1)
    answering = labels != abstain
    tensors = {"input_scale": np.ones(x.shape[1]), "input_shift": np.zeros(x.shape[1]), "w0": weights, "b0": bias,
               "router_centroid": kb.unit(x[answering].mean(axis=0))[None, :]}
    payload, int8 = served(job_dir(job), job["name"], tensors)
    fp32 = {k: v.astype(np.float32) for k, v in tensors.items()}
    tune_scores, tune_choice = answer_scores(x, int8, np.clip(loo, 0, 1))
    reading = kr.Reading(reply_format, frozenset(columns))
    scores, losses, x_certify, truth = certify_samples([s["text"] for s in certify_set],
                                                       [s["reply"] for s in certify_set], schema, embed, int8, columns,
                                                       reading)
    epsilon, delta = job["compiler"]["epsilon"], job["compiler"]["delta"]
    certificate, evidence = certify_with_evidence(tune_scores, tune_choice != labels, scores, losses, epsilon, delta)
    certified = check_certified(certificate, len(certify_set), payload, evidence)
    # Other routes' texts never reach a route-scoped module, and its own route's prose is in the
    # certify samples, so a gateless module skips the OOD probe check.
    gates = reality_gates(certified, len(certify_set), x_certify, truth, columns, x, None, fp32, int8,
                          certificate.threshold, set(active.get("critical_outputs") or []), reading)
    old_coverage, old_bound, old_record = replaced_module(job, x_certify, truth, len(certify_set), delta)
    coverage = certificate.answered / len(certify_set)
    beats = coverage > old_coverage or old_bound > epsilon
    gates.append(kb.gate("beats_active_module", coverage, f"> {old_coverage:.4f} unless its bound "
                         f"{old_bound:.4f} > {epsilon}", beats))

    abi = abi_for(job["route_key"], "embed_head", 1, x.shape[1], schema, columns, certificate.threshold,
                  active.get("critical_outputs") or [], "active", reply_format=reply_format)
    receipt = base_receipt | fit_facts | {
        "regime": "recompile", "template": "embed_head", "synthesis": "analytic", "reply_format": reply_format,
        "train_count": len(texts),
        "declined_count": len(job["examples"]), "abstain_examples": int((~answering).sum()),
        "dropped_inconsistent": conflicting, "reply_counts": dict(counts), "replaces": old_record,
        "certificate": certificate_record(certificate, len(certify_set), "leave_one_out"),
    }
    if coverage > old_coverage:
        receipt["replaced_because"] = (f"replaced by {job['name']}: it certifies {coverage:.1%} of the certify samples "
                                       f"against {old_coverage:.1%}")
    else:
        receipt["replaced_because"] = (f"replaced by {job['name']}: its error bound on the certify samples is "
                                       f"{old_bound:.1%}, above {epsilon:.1%}")
    return tensors, abi, GATELESS_ROUTER_META, receipt, gates, payload


REVISION_CONTRACT = """\
A module serves one task for several deployments: each deployment's system prompt is an instance of
the template below, with its own argument values. A new deployment sent a system prompt that is not
an instance of it. Decide whether the new prompt is the same task, whatever its wording and order:
the same rule over the same message fields, with the same reply labels, and only deployment-specific
parts set differently (a name, a team, a threshold). Another rule, other labels, or labels that mean
something else make it a different task.
- Same task: write a template that the new prompt is an instance of; if one template can have both
  prompts as instances, write that one. Keep each argument the module's decision table reads (listed
  below) with its name and type, because the table reads them by name, and make each other part a
  deployment sets for itself an argument. Declare only the arguments your template places: the
  current template's other arguments, such as names, need not stay. Reply with ONE JSON object:
  {"same_task": true, "prompt_template": {"template": "...", "arguments": [...]}}
- Different task: reply with {"same_task": false}.
"""


def table_reads(table):
    """The arguments a validated decision table's rules read, sorted: a table may declare more."""
    declared = {a["name"] for a in table.get("arguments") or []}
    return sorted({c.get("other") or c["field"] for rule in table["rules"] for c in rule["if"]} & declared)


def revision_prompt(job, current, reads):
    """What the synthesis LLM is asked about a near-miss route: the current template and the
    arguments its table `reads`, the deployment it was written from, and the new deployment's
    prompt and traces (`job["examples"]`)."""
    shown = job["examples"][:PROMPT_EXAMPLES]  # the new deployment's traces; `samples` are the source's
    return "\n".join([
        "You are kascd's compiler.", REVISION_CONTRACT, "Template format:", ktp.FORMAT, ktp.NAME_RULES,
        "", f"Current template:\n{json.dumps({k: current[k] for k in ('template', 'arguments')}, indent=1)}",
        f"The decision table reads these arguments: {json.dumps(reads)}",
        "", f"A deployment it serves (the template was written from it):\n{job['source']['system']}",
        "", f"The new deployment's system prompt:\n{job['system']}",
        "", "Requests the new deployment sent (user message -> reply):",
        *[f"{example_text(e['text'])} -> {json.dumps(e['reply'])}" for e in shown],
    ])


def read_revision(answer):
    """The raw template of the LLM's answer to `revision_prompt`; Refused when it judged the new
    prompt a different task or wrote no template."""
    if answer.get("same_task") is not True:
        raise Refused("the synthesis LLM judged the new prompt a different task")
    if not isinstance(answer.get("prompt_template"), dict):
        raise Refused("the revision has no prompt_template object")
    return answer["prompt_template"]


def table_arguments_kept(template, current, reads):
    """Refused unless `template` (parsed) declares each argument the table `reads` as the current
    template declares it: the same type, and the same step or values."""
    for spec in ktp.parse(current).module_arguments:
        if spec["name"] in reads and template.arguments.get(spec["name"]) != spec:
            raise Refused(f"the new template does not declare the table's argument {spec['name']} as {spec}")


def ask_for_revision(job, current, reads):
    """The LLM's template covering the near-miss prompt, as raw JSON."""
    try:
        answer = kasc_synth.extract_object(kasc_synth.ask(revision_prompt(job, current, reads), job["compiler"],
                                                          job.get("listen", "")))
    except kasc_synth.Unavailable as reason:
        raise Refused(f"no revision: {reason}") from None
    return read_revision(answer)


def traces_disagreeing(abi, tensors, examples, arguments, embed):
    """(answered, disagreeing): the module on a deployment's traces, at its prompt's argument
    values and its certified threshold, each answer read against the reply as certification reads
    it (kasc_reply)."""
    texts, replies = [e["text"] for e in examples], [e["reply"] for e in examples]
    x, rows = module_inputs(texts, abi["input_schema"], embed, arguments)
    if not rows:
        return 0, 0
    decisions = kb.decide(x, tensors, abi["decide_min"])
    reading = kr.Reading(abi.get("reply_format") or "text", answer_labels(abi))
    given = [(abi["output_columns"][d], replies[i]) for d, i in zip(decisions, rows) if d != abi["abstain_index"]]
    return len(given), sum(not reading.agrees(answer, reply) for answer, reply in given)


def compile_revise(job, embed, ood_texts, base_receipt):
    """The old template module's table under a template the LLM wrote for a near-miss prompt
    (docs/V2_PROPOSAL.md 8.3, 8.4): a revision when the template also matches the source prompt,
    an adoption when it matches the new prompt alone. Either is compiled and certified on the
    source deployment's samples, at the source prompt's argument values, and must agree with every
    trace of the new deployment that it answers."""
    old_path = Path(job["revises"]["path"])
    old_abi, old_receipt = read_abi(old_path), read_section(old_path, "kasc.receipt")
    if old_abi.get("prompt_template") is None or "table" not in old_receipt:
        raise Refused(f"{job['revises']['name']} is no template table module; nothing to revise")
    current, source_system = old_abi["prompt_template"], job["source"]["system"]
    source_values = ktp.match(ktp.parse(current), source_system)
    if source_values is None:
        raise Refused("the current template no longer matches the source deployment's prompt")
    reads = table_reads(old_receipt["table"])
    raw = ask_for_revision(job, current, reads)
    try:
        new = ktp.compile_template(raw, job["system"])
    except ktp.BadTemplate as reason:
        raise Refused(f"the new template does not match the new deployment's prompt: {reason}") from None
    table_arguments_kept(new, current, reads)
    if ktp.match(new, source_system) is not None:  # one template for both prompts, each at its own values
        regime, bridge = "revise", ktp.compile_template(raw, source_system)
    else:  # the new prompt alone: the source samples read the source's values of the arguments both declare
        regime, bridge = "adopt", ktp.parse(raw)
        bridge.seen = new.seen | {name: value for name, value in source_values.items() if name in bridge.arguments}
    synthesis = f"revision ({job['compiler'].get('backend')})"
    spec = {"template": "table", "table": kt.written(old_receipt["table"]), "prompt_template": raw,
            "critical_outputs": old_abi.get("critical_outputs") or [], "label_map": old_receipt.get("label_map") or {},
            "reply_format": old_abi.get("reply_format") or "text", "text_field": None}
    source = job | {"route_key": job["revises"]["source_route_key"], "system": source_system,
                    "response_format": job["source"]["response_format"], "examples": []}
    fit, certify_set = split_roles(source)
    texts, replies, _ = consistent(fit)
    classes = recurring_classes(replies)
    if classes is None:
        raise Refused("the source deployment's samples no longer hold two recurring replies")
    built = build_full(source, spec, synthesis, fit, certify_set, classes, embed, ood_texts, base_receipt, bridge)
    tensors, abi, router, receipt, gates, payload = built
    if receipt["template"] != "table" or abi.get("prompt_template") is None:
        why = receipt.get("table_refused") or receipt.get("template_refused") or "it did not compile as a template table"
        raise Refused(f"the {'revision' if regime == 'revise' else 'adoption'} cannot be served: {why}", gates, payload)
    answered, disagreeing = traces_disagreeing(abi, tensors, job["examples"], new.seen, embed)
    if disagreeing:
        raise Refused(f"the module disagrees with {disagreeing} of the {answered} traces of the new deployment it "
                      f"answers", gates, payload)
    receipt |= {"regime": regime, "revises": job["revises"]["name"], "covers_route_key": job["route_key"],
                "covers_arguments": new.seen, "covers_traces": {"answered": answered, "disagreeing": 0}}
    return tensors, abi, router, receipt, gates, payload


def job_dir(job):
    return Path(job["job_path"]).parent


COMPILE_PATHS = {"cold": compile_cold, "full": compile_full, "recompile": compile_recompile, "revise": compile_revise}


def run(job, embed):
    route_key = job["route_key"]
    own = {e["text"] for e in job["examples"] + job["samples"]}
    ood_texts = list(kb.GENERIC_OOD_PROBES) + sorted(set(job.get("ood_texts") or []) - own)
    base = {"builder": "scripts/kasc_compile_worker.py", "built_utc": now_utc(), "trigger": job["trigger"],
            "trace_count": len(job["examples"]) + len(job["samples"]), "sample_count": len(job["samples"]),
            "route_traces_seen": job["seen"], "round": job["round"], "ood_probe_count": len(ood_texts)}
    log(f"route {route_key}: {len(job['samples'])} sample(s), {len(job['examples'])} other trace(s), "
        f"trigger {job['trigger']}")
    tensors, abi, router, receipt, gates, payload = COMPILE_PATHS[job["trigger"]](job, embed, ood_texts, base)
    non_finite = sorted(name for name, tensor in tensors.items() if not np.isfinite(tensor).all())
    if non_finite:
        raise Refused(f"non-finite tensors {', '.join(non_finite)}; nothing written", gates, payload)
    for g in gates:
        log(f"  {'PASS' if g['passed'] else 'FAIL'}  {g['name']:<21} {g['value']}  (needs {g['threshold']})")
    failed = [g for g in gates if not g["passed"]]
    if failed:
        attempt = {k: receipt[k] for k in ("template", "synthesis", "synthesis_spec", "table_refused") if k in receipt}
        raise Refused(f"Reality Gate failed: {', '.join(g['name'] for g in failed)}", gates, payload,
                      {"attempt": attempt})
    check_not_archived(payload, Path(job["archive_dir"]), gates)
    receipt["reality_gate"] = gates
    reason = receipt.pop("replaced_because", None)
    born = f"recompiled (round {job['round']}), certified" if abi["mode"] == "active" else \
        f"compiled ({receipt['template']}); waiting for shadow evidence"
    payload, artifact = install(Path(job["modules_dir"]), job["name"], tensors, abi, router, receipt, born)
    result = {"module": job["name"], "template": receipt["template"], "regime": receipt["regime"],
              "mode": abi["mode"], "payload_sha256": payload, "artifact_sha256": artifact, "gates": gates}
    if reason:
        result |= {"replaces": job["replaces"]["name"], "replaced_because": reason}
    return result


REVISE_JOB_KEYS = ("revises", "source")
REQUIRED_JOB_KEYS = ("route_key", "name", "trigger", "examples", "samples", "certify_share", "seen", "round",
                     "compiler", "modules_dir", "archive_dir", "embedder_dir")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args()
    if sys.platform == "darwin":
        # numpy's BLAS on macOS (Accelerate) raises divide/overflow flags inside matrix products of
        # finite data, which would fill kascd.log; run() refuses any non-finite tensor instead.
        np.seterr(divide="ignore", over="ignore", invalid="ignore")
    try:
        job = json.loads(args.job.read_text(encoding="utf-8"))
        job["job_path"] = str(args.job)
        for key in REQUIRED_JOB_KEYS:
            if key not in job:
                raise KeyError(key)
        if job["trigger"] not in COMPILE_PATHS:
            raise ValueError(f"trigger {job['trigger']!r}; expected one of {sorted(COMPILE_PATHS)}")
        for key in REVISE_JOB_KEYS if job["trigger"] == "revise" else ():
            if key not in job:
                raise KeyError(key)
        embed = kb.load_embedder(Path(job["embedder_dir"]))
    except (OSError, ValueError, KeyError, kb.BadInput) as error:
        print(json.dumps({"error": f"bad job {args.job}: {error!r}"}))
        return 2
    try:
        result = run(job, embed)
    except Refused as refusal:
        log(f"refused: {refusal}")
        print(json.dumps(refusal.facts | {"refused": str(refusal), "gates": refusal.gates,
                                           "payload_sha256": refusal.payload}))
        return 1
    log(f"compiled {result['module']} ({result['template']}, {result['regime']}); mounting {result['mode']}")
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
