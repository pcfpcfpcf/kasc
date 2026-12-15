# `.kasc` format `kasc/0`

What kascd reads from a `.kasc` file, how it turns a request into the module's input, the evidence it keeps beside each module, and the trace log a compiler builds modules from. Covers format `kasc/0`, runner `clipped_relu_mlp`. Producers: kascd's background compiler `scripts/kasc_compile_worker.py`, the manual compiler `scripts/kasc_build.py` (both from traces) and `research/compile_text_kasc.py` (research). Consumer: `src/kasc.rs`.

## File

A SafeTensors file. `__metadata__` holds three JSON strings: `kasc.abi`, `kasc.router`, `kasc.receipt`. The module's name is the file name without `.kasc`.

## Tensors

| Name | Shape | Meaning |
|---|---|---|
| `input_scale`, `input_shift` | `[W]` | `h0 = x * scale + shift` |
| `w{i}`, `b{i}` for `i < num_layers` | `[rows, cols]`, `[cols]` | `h = clip(h W + b, 0, 1)` |
| `w{i}.scale` | `[cols]` | present when `w{i}` is I8: per-output-column dequantisation scale |
| tensors named by `kasc.router` | | Stage 1 centroid `[1, W]`; Stage 2 `u` `[1, W]` and `tau` `[1]` when the module has a gate |

Dtypes: F32, F16, or I8 (+ scale). Everything is dequantised to f32 at load.

## `kasc.abi` fields kascd uses

| Field | Meaning |
|---|---|
| `format`, `runner` | must be `kasc/0`, `clipped_relu_mlp` |
| `num_layers` | number of `w{i}`/`b{i}` pairs |
| `embedder` | `{name, dim, pooling, normalize}`; kascd mounts the module only if its embedder has this `dim` and the spec is `cls` + normalised |
| `output_columns` | names of the last layer's columns; a HIT returns the winning name as the answer text |
| `decision_columns`, `abstain_index`, `decide_min` | argmax over the first `decision_columns` (the first column wins a tie); ABSTAIN if that column is `abstain_index` or below `decide_min`. The background compiler writes its certified threshold here (below) |
| `route_key` | a prompt route's key (below); a `route` module needs it or a `prompt_template`, never both |
| `prompt_template` | optional: the template of the prompts the module serves, `{"template", "arguments", "response_format"}` (template routes, below). kascd derives the module's route key from it |
| `scope` | optional: `route` (default, and every v0.1.0 file) or `global`. A `route` module only sees requests on its own route; a `global` module sees every request, on Stage 1 |
| `mode` | optional: the mode the module is born in, `shadow` or `active` (default, and every v0.1.0 file). `<name>.state.json` overrides it (below) |
| `critical_outputs` | optional list of answers whose miss is a critical error (e.g. `["P0_PAGE"]`): a shadow module that answers something else where the upstream replied one of these is never promoted |
| `reply_format` | optional, `text` (default) or `label`: how an upstream reply's answer is read when kascd compares it with the module, in shadow, in critical misses and in canaries (below) |
| `input_schema` | optional; how request fields, then prompt arguments, fill the columns after the embedding (below) |

Other keys (`template`, `calibration`, `input_fields`, ...) are carried for tools and shown by `kascd inspect`; `/v1/modules` shows `template`.

## Templates the compilers write

All are the same `clipped_relu_mlp` runner; `template` records how the weights were made.

| `template` | Layers | Weights from |
|---|---|---|
| `embed_head` | 1: embedding -> one column per answer (+ ABSTAIN) | ridge regression on the traces (or one column per prototype on the cold path, cosine >= 0.96). Reads no schema fields |
| `table` | 4: threshold and enum tests, rules, first match, answers (+ ABSTAIN); layer 0 has zero rows for the embedding columns | a decision table written by the compiler LLM over the schema fields (and, for a template module, the prompt's arguments), compiled by `scripts/kasc_table.py`. Numbers are read raw (`input_scale` 1, `input_shift` 0). No Stage 2 gate; `storage` is `int8_fp32` |
| `exact_wsp`, `hybrid` | v1 only: a WSP script's layers (after ridge text scores, for `hybrid`) | a weight-space-programming script written by the compiler LLM. kascd still loads these files; it no longer writes them |

A route's first `embed_head` module gates on Stage 2 along the route's mean embedding minus a background mean and appends an ABSTAIN column of zeros. The Stage 1 `centroid` is zero on field columns. A recompile (`regime: "recompile"`) has no Stage 2 gate; its ABSTAIN column is fitted, on the requests whose replies fall outside its classes. INT8 storage quantises every `w{i}` per output column, with FP16 column scales and FP16 for every other tensor (`storage: "int8"`). A `table` module stores its scales and every other tensor as FP32 (`storage: "int8_fp32"`), since FP16 moves a threshold by up to 1 part in 2,000; kascd reads either.

A template module's receipt adds `source_route_key` (the prompt route it was compiled from) and `source_arguments` (that prompt's argument values, at which every certify sample was scored); its `certificate` adds `deployments: 1`. A template the worker dropped is explained in `template_refused`.

`kasc.receipt` from the compilers holds `payload_sha256`: the sha256 of the stored tensors (names, dtypes, shapes, bytes) and nothing else. Two builds of the same hypothesis share it even though their receipts differ; the background compiler refuses a candidate whose payload hash matches an archived module or an earlier refusal. It also records `regime` (`cold_prototype` | `full` | `recompile` | `revise` | `adopt` | `ridge`), `template`, `synthesis` (which backend chose the spec) and the Reality Gate results. A `table` module's receipt holds the `table` it implements, in canonical form (a number field whose declared step was too fine for float32 shows the step used, and the declared one as `declared_step`), and `table_check` (`probes`, `mismatches`, always 0). A module built after the backend's table was refused records why in `table_refused`. A revision (`regime: revise`, docs/V2_PROPOSAL.md 8.3) or an adoption (`regime: adopt`, 8.4) records the module it `revises`, the nominated prompt route it `covers_route_key`, that prompt's `covers_arguments`, and `covers_traces`: how many of that route's traces it answered, with 0 `disagreeing`. Like the module it revises, it keeps `source_route_key` and is certified on that route's samples, at the `source_arguments` they were read at. A revision's template matches both prompts; an adoption's matches the new prompt alone, and its table declares only the arguments that template places.

The background compiler's receipts add:

| Field | Meaning |
|---|---|
| `certificate` | `full` and `recompile` modules: `epsilon`, `delta`, `threshold` (= `decide_min`), `certify_samples`, `answered`, `errors`, `bound` (one-sided Clopper–Pearson upper bound on the error rate among answered certify samples), `coverage`, and `grid` (`leave_one_out` or `in_sample`: where the candidate thresholds came from) |
| `round` | 0 for a route's first module, k for its k-th recompile |
| `route_traces_seen` | the route's compilable traces when this module was compiled; a recompile is due at twice this |
| `sample_count`, `trace_count` | samples, and all traces, in the job |
| `replaces` | `recompile` only: the replaced module's `name`, and its `answered`, `errors`, `bound` and `coverage` on the same certify samples |
| `abstain_examples`, `declined_count` | `recompile` only: requests that trained ABSTAIN, and declined requests in the job |

## Input vector

`x = [embedding (embedder.dim), field columns, argument columns]`, each in `input_schema` order, width `W`. Load fails unless `embedder.dim + sum(field and argument widths) == W`.

```json
"input_schema": {
  "text_field": "ticket",
  "fields": [
    {"name": "plan", "encoding": "one_hot", "values": ["FREE", "PRO", "ENTERPRISE"]},
    {"name": "open_incidents", "encoding": "number"}
  ]
}
```

- Text: if the last user message is a JSON object, the text is its `text_field` string; otherwise the whole message is the text.
- Fields: looked up in that JSON object first, then in the `X-Kasc-Meta` request header (a JSON object).
- Arguments (`input_schema.arguments`, template modules only): the values the request's system prompt gives its template's number and enum arguments. Each must be an argument of the module's `prompt_template`: a number argument read as `number`, an enum argument read `one_hot` over exactly its values. Load fails otherwise.
- `one_hot`: a string from `values`, `values.len()` columns. `number`: a JSON number, one column, unscaled.
- Any field or argument missing or ill-typed: the module does not apply (MISS if no module applies).

## Routes

A request takes one route, and only that route's modules (plus the `global` ones) see it:
1. its **prompt route**, when some module, active or shadow, is mounted under its prompt key (below);
2. else the **template route** of the most specific mounted template its system prompt is an instance of, with the same response format: the template with the most literal characters, then the smaller key;
3. else its prompt route, where no module is mounted: MISS `no module for this route`, before any embedding.

### Prompt routes: `route_key` (Stage 0)

```
normalized = system prompt with ISO-8601 dates/timestamps -> "<ts>", UUIDs -> "<uuid>", whitespace runs -> one space, trimmed
schema     = canonical JSON of the response format (sorted keys, no spaces, UTF-8), or "" if none
route_key  = "sha256:" + hex(sha256(normalized + "\n" + schema))
```

The response format is OpenAI `response_format`, or Anthropic `output_config.format` (else `output_format`, the beta field). The Anthropic `system` (string or text blocks joined by `\n`) and OpenAI `system`/`developer` messages (joined by `\n`) are the system prompt. Python (`route_key` in the compiler) and Rust (`router::route_key`) must agree; `router::tests::route_key_matches_the_python_compiler` pins one value.

A request's candidates are the modules of its mode on its route, plus the `global` ones. None: MISS `no module for this route`, before any embedding. Exactly one route module and no global: Stage 0, that module alone decides. Otherwise Stage 1 ranks the candidates by centroid cosine.

### Template routes: `prompt_template`

A template module serves every system prompt that is an instance of its template, and reads the instance's number and enum arguments as input columns (docs/V2_PROPOSAL.md 8.1).

```json
"prompt_template": {
  "template": "You work for {company}'s refunds desk. Reply REVIEW for refunds over ${limit}, else reply APPROVE.",
  "arguments": [{"name": "company", "type": "text"},
                {"name": "limit", "type": "number", "step": 1}],
  "response_format": ""
}
```

- `arguments`: each placeholder `{name}` is declared once. `number` needs a positive `step`; `enum` lists distinct `values`; `text` is never an input.
- `response_format`: the canonical JSON a request's response format must equal (as in the prompt key), `""` for none.
- Route key: `template:` + hex(sha256) of the canonical template (its normalised text, its arguments, its response format), computed by kascd at load. The file carries no `route_key`.
- Load refuses:
  - an undeclared or unplaced argument;
  - two placeholders with no text between them;
  - a template whose longest literal span (its *anchor*) is under 16 characters.

A prompt is an instance when, with both normalised as for the prompt key:
- the literal text is equal;
- each number argument is digits with an optional sign, thousands separators and decimals, on its `step` grid, within 2^20 steps of 0;
- each enum argument is one of its `values`;
- each text argument is a *name*: 1 to 48 letters, digits, spaces and `& ' ’ - . , / ( )`, starting with a letter or digit, with no `.` followed by a space;
- an argument named twice takes the same text both times.

`scripts/kasc_template.py` (the compile worker) and `src/template.rs` (kascd) implement these rules, and both test suites check `tests/fixtures/templates.json`.

kascd finds a prompt's template with one Aho–Corasick pass over every mounted template's anchor, then matches in full only the templates whose anchor occurs.

## `kasc.router`

`stage1.centroid` and `stage2.u` / `stage2.tau` name the tensors above. Stage 1 compares the request embedding with the centroid's embedding columns by cosine. Stage 2 answers only if `u.x - tau > 0`; a module without `stage2` has no gate. `u` need not equal the centroid: `scripts/kasc_build.py`'s ridge modules gate along the route's mean minus a background mean, and other keys in `stage2` describe how `u` and `tau` were fitted.

## Lifecycle sidecar (`modules/<name>.state.json`)

kascd keeps each mounted module's mode and evidence beside it, written whole and renamed into place: at once on a promotion, otherwise at most once a second, and on shutdown. The `.kasc` bytes never change. A sidecar whose `artifact_sha256` differs from the file's sha256 belongs to another build and is discarded; one whose `.kasc` is gone is deleted on the next reload.

```json
{"mode": "active", "since": "2026-12-01T10:00:00.000Z", "reason": "promoted: 25/25 shadow agreement",
 "artifact_sha256": "…", "hits": 412, "abstains": 9,
 "shadow": {"n": 25, "agree": 25, "critical": 0},
 "canary": {"recent": [true, true, false]},
 "outcomes": {"pass": 3, "fail": 1, "fails_by_fingerprint": [["<sha256 of input>", 1]]}}
```

| Evidence | Decision (constants in `src/lifecycle.rs`) |
|---|---|
| `shadow`: a shadow module's answer vs the upstream reply (equal after trimming whitespace); abstentions are not counted | `n >= 25`, agreement `>= 99%`, `critical == 0`: promote to `active`. `n >= 15`, agreement `< 95%`: archive |
| `canary.recent`: the newest 100 replays of an active module's HITs (`canary_rate` of them) against the upstream | at least 20, agreement `< 97%`: archive |
| a recompile of the module's route that certified more coverage (written by the compiler) | archive as "replaced by" it; the route keeps its traces |
| `outcomes`: `X-Kasc-Outcome` reports; `fails_by_fingerprint` keeps the newest 256 inputs | 2 failures on one input: archive |

The background compiler writes a route's first module in shadow: first `<name>.state.json` with `"mode": "shadow"`, then `<name>.kasc` with `abi.mode = "shadow"`, each renamed into place, then kascd reloads. The born mode in the file means a reload between the two renames still mounts it in shadow. A recompile, `rk-<12 hex>.r<k>.int8`, is written the same way in `active`; once it mounts, kascd archives the module it replaces.

The background compiler compiles prompt routes only. A full compile whose synthesis spec writes a table may also write the route's system prompt as a template; the module is then a template module, named after its source prompt route. While it is mounted, a prompt route whose system prompt is an instance of its template is served by it and not compiled on its own, and archiving it backs off both its template route and its source prompt route.

Archive moves `modules/<name>.kasc` to `archive/<name>.<utc>.kasc` and writes `archive/<name>.<utc>.receipt.json` (`name`, `archived_at`, `reason`, `artifact`, `evidence` = the sidecar body), removes the sidecar and unmounts the module in one registry swap.

A candidate the background compiler did not mount leaves a negative receipt `archive/<name>.refused.<utc>.json`. It holds:
- always: `route_key`, `module`, `refused_at`, `trigger` (`cold` | `full` | `recompile` | `revise`), `try`, `trace_count`, `reason`, `payload_sha256`, and `retry` (when the route is next tried);
- `gates`: every Reality Gate result, when the worker got that far;
- `attempt` (`template`, `synthesis`, `synthesis_spec`): what the worker tried, for a full or recompile path that reached a candidate;
- when no answer threshold certified: `evidence` (`answered`, `errors` at the first threshold tested), and `retry_growth` when that error rate would certify on a certify split 1.25, 1.5 or 1.75 times larger.

A refused route is next tried once its traces grow by `retry_growth`, or else double.

## Reading a reply

A module is compared with the upstream on the answer a reply gives, read under `kasc.abi.reply_format` (docs/V2_PROPOSAL.md 8.2). `src/reply.rs` and `scripts/kasc_reply.py` apply the same rule, and both test suites read `tests/fixtures/replies.json`.
- `text`: the answer is the reply, trimmed.
- `label`: the answer is one of the module's answers (its decision columns other than ABSTAIN). It is the trimmed reply, or the reply's last non-empty line, trimmed, when that is one of them. Any other reply, including an empty one, gives no answer and disagrees with every answer.
- The compile worker writes `label` only when the synthesis spec declares it and 90% of the route's fit replies are already a bare label. The receipt then records `bare_label_share` and `read_from_last_line`. A dropped declaration is recorded as `reply_format_refused`.
- Traces keep the raw reply, and a HIT returns the module's answer.

## Response headers

| Header | On | Meaning |
|---|---|---|
| `X-Kasc-Status` | chat requests | `HIT`, `MISS` or `ABSTAIN` |
| `X-Kasc-Module` | HIT, ABSTAIN | the module that answered or declined |
| `X-Kasc-Reason` | MISS, ABSTAIN | why it went upstream |
| `X-Kasc-Stage` | when an active module was a candidate | `0` (fast lane) or `1` (semantic) |
| `X-Kasc-Latency-Us`, `X-Kasc-Embed-Us`, `X-Kasc-Reflex-Us` | chat requests | routing time; its share spent embedding the request (0 when no candidate reads the embedding); the modules' own share |
| `X-Kasc-Id` | HIT | the response id in the body; name it in `X-Kasc-Outcome` |

A client reports how an answer worked out by sending `X-Kasc-Outcome: fail; id=<X-Kasc-Id>` (or `pass; id=…`) on any later request. kascd remembers the newest 65,536 ids, and each id counts once.

## Trace log (`traces.jsonl`)

kascd appends one JSON line per request it sent upstream (MISS or ABSTAIN) and per canary reply (CANARY: a HIT replayed upstream); other HITs and pass-through paths are not traced. Fields are only ever added, never renamed.

| Field | Meaning |
|---|---|
| `timestamp` | RFC 3339 UTC, milliseconds |
| `protocol` | `anthropic` or `openai` |
| `status`, `reason` | `MISS`, `ABSTAIN` or `CANARY`, and why (same text as `X-Kasc-Reason`; for a canary, the module whose HIT was replayed) |
| `route_key` | the route the request took (above), whether or not a module owns it: a template route's key when its system prompt matched a mounted template, else its prompt key |
| `prompt_key` | the request's prompt key, whichever route it took |
| `response_format` | the request's response format as canonical JSON, `null` when it has none |
| `arguments` | on a template route, the values the system prompt gives every argument of the template; `null` otherwise |
| `system` | system prompt as received (before normalisation) |
| `user_text` | last message if it is plain user text (what a module embeds), else `null` |
| `request_messages` | the request's `messages` array, verbatim |
| `upstream_status` | upstream HTTP status; `0` if it was unreachable |
| `upstream_response` | the assistant's reply text: Anthropic text blocks joined by `\n`, or OpenAI's first choice; reassembled from SSE deltas when streamed. `null` if the reply had no text (error, tool call only) |
| `upstream_body` | the response body after `Content-Encoding` is undone (raw SSE when streamed), or the connection error; `null` if not UTF-8 |
| `upstream_response_truncated` | the capture hit its cap (256 KiB received, 1 MiB decoded; 1 MiB for a canary) or the body ended mid-stream |
| `sample` | the request's probability of being in a uniform sample of its route's traffic: `1` while no active module reads the route (every request is traced), `canary_rate` for a request whose coin came up once one does (decided before the module answers; a sampled HIT is a `CANARY` line), `null` otherwise. The compiler certifies modules on samples only |

kascd decodes `gzip` and `deflate`. On traced requests it removes other codings (`br`, `zstd`, `*`) from the client's `Accept-Encoding`, so the upstream never sends a body the trace cannot read; every other header is forwarded untouched.
