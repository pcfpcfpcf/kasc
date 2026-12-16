# Changelog

Newest first. Versions follow the `version` in Cargo.toml.

## Unreleased (branch `v2`)

### Added
- Template revision (docs/V2_PROPOSAL.md 8.3). A prompt that nearly matches an active template module's template is due on the `revise` path once it has 3 traces: its words must hold 90% of the template's literal words, and it must not be an instance. The synthesis LLM judges whether it is the same task and rewrites the template to cover both prompts. The worker compiles the old table with the new template on the source deployment's samples, born in shadow, and the two modules coexist. `tests/e2e_revise.rs` drives it end to end.
- `kasc_table.written`, a receipt's canonical table written back as a spec, and `kasc_synth.ask`, the transport without spec validation.
- Reply formats (docs/V2_PROPOSAL.md 8.2). `kasc.abi.reply_format` is `text` (the default, exact as before) or `label`. Under `label` a reply's answer is the reply, or its last line, when that is one of the module's answers. Shadow, critical misses, canaries and certification all compare answers (`src/reply.rs`, `scripts/kasc_reply.py`, one shared fixture).
  - The synthesis LLM declares `label` in the spec, and the worker keeps it only if 90% of fit replies are already a bare label.
  - `tests/e2e_reply.rs` drives it end to end.
- Negative receipts record `attempt` (the template and spec tried), plus `evidence` and `retry_growth` when no threshold certified. A near-miss refusal retries once the route's traces grow by `retry_growth` instead of doubling.
- Template routes (docs/V2_PROPOSAL.md 8.1): a module with `kasc.abi.prompt_template` serves every system prompt that is an instance of its template, under the route key `template:<hex>` kascd derives from it, and reads the prompt's number and enum arguments as input columns after the fields (`input_schema.arguments`). A request takes its prompt route when a module is mounted under it, else the most specific matching template route; one Aho–Corasick pass over the templates' anchors finds the candidates (`aho-corasick`, already built as a `regex` dependency). The compile worker asks the synthesis LLM for a template along with a decision table, checks it against the route's own prompt and certifies the module at that prompt's argument values. `tests/e2e_template.rs` drives it end to end.
- `traces.jsonl`: `prompt_key`, `response_format` and `arguments`; `route_key` is the route the request took.
- `kasc.receipt` of a template module: `source_route_key`, `source_arguments` and `certificate.deployments`; `template_refused` when the worker dropped a template.
- `X-Kasc-Embed-Us` response header: the part of `X-Kasc-Latency-Us` spent embedding the request (0 when no candidate read it).
- macOS: ONNX Runtime fetched per platform (Linux x86_64 and aarch64, macOS arm64 and x86_64), `libonnxruntime.dylib` discovery, and a `sandbox-exec` backend for the WSP sandbox with the same fail-closed tests (the sandbox now lives in `experiments/`, below).
- `requirements.txt`, pinned for Python 3.10–3.13. `scripts/setup.sh` creates `.venv` and installs it.
- `experiments/`: the offline v2 bench (pinned public datasets, an embedding cache, closed-form ridge pinned to the compiler's, Clopper–Pearson and Learn-then-Test certification) experiments R1 (router and structure), G1a (the lambda rule for the compiler's ridge heads), R1b (confirming the confidence-aware router on unseen data) G2 (abstention: gate, learned ABSTAIN column, router) and G2b (recompiling on the traffic a module sees in service), with the D2 guardrail dataset (docs/V2_PROPOSAL.md section 7). G3's bench: twenty policy routes over JSON fields, a decision-tree baseline, and the runner that asks Claude Opus 5.5 to write each module through the Message Batches API under a spending cap (`anthropic` in `requirements.txt`; the key comes from the environment or a git-ignored `.env`).
- Recompiling (docs/V2_PROPOSAL.md section 8): once a route's traces double, a route whose one active module is an `embed_head` kascd compiled gets a new round, `rk-<12 hex>.r<k>.int8`. It is fitted on the route's fit samples plus the requests the module declined; replies outside its classes train its ABSTAIN column, and it has no Stage 2 gate (experiment G2b). It is born active if it certifies more coverage than the module it replaces on the same samples, and that module is archived as "replaced by" it, without backoff.
- `traces.jsonl`: `sample`, each request's probability of being in a uniform sample of its route's traffic, and `CANARY` lines with each canary's upstream reply.
- `[compiler] epsilon` (default 0.02) and `delta` (default 0.05); `/v1/stats` shows them under `compiler` with `min_samples`.
- `kasc.receipt`: `certificate`, `round`, `route_traces_seen`, `sample_count`; recompiles add `replaces`, `abstain_examples` and `declined_count`.
- `scripts/kasc_certify.py`: the certification code, shared by the compile worker and the experiments.
- `scripts/kasc_table.py`: a decision table (the rule over a request's fields an LLM writes), compiled deterministically into four clipped-ReLU layers that are exact on each number field's grid, and the check that the served INT8 network answers as the table does on both sides of every threshold (docs/V2_PROPOSAL.md 6.2). A number field whose declared step is too fine for float32 at a threshold takes the step its traced values show.
- `scripts/kasc_table.py` reads prompt arguments, numbers on a grid or enums declared beside the fields, including a number field compared with a number argument, compiled to one threshold unit over both columns; `input_schema` lists them under `arguments`.
- `scripts/kasc_template.py`: a prompt template (the system prompt with typed `{argument}` placeholders) turned into a matcher that returns the arguments a deployment's prompt sets, under the rules kascd serves with (`src/template.rs`; `tests/fixtures/templates.json` is checked by both): prompts normalised as for the route key, a text argument only a name (1–48 characters, no sentence inside), and a literal anchor of at least 16 characters. Experiment R4 tested it as a route's identity (docs/V2_PROPOSAL.md 7.4).
- `experiments/`: R4's bench (G3's policies as families deployed by tenants with their own names and thresholds; `r4_identity.py`), and `batches.py`, the Message Batches runner G3 and R4 share.
- `experiments/`: U1's harness (docs/V2_PROPOSAL.md 7.4, U1). It drives kascd live between a six-route application (`generators/app.py`) and Claude Opus 5.5 through the official SDK. A spending meter (`meter.py`) sits in front of the API, and `fake_upstream.py` serves a dry run. Claude's reference replies come through `batches.py`, which now takes any request shape and bounds input by bytes.
- `kasc_build.write_kasc(..., exact=True)` stores biases and scales as FP32 (kascd already reads FP32): FP16 moves a programmed threshold by up to 1 part in 2,000.

### Changed
- kascd reads an Anthropic request's response format from `output_config.format`, the API's current field, and still from `output_format`.
- A user message that is a JSON object never takes the cold path. Near-verbatim embeddings do not tell its numbers apart (U1: a cold module on a rule route was archived at 3/15 shadow agreement).
- A module whose Stage 2 gate and first layer read no embedding column (a decision table) answers on the fast lane without the request being embedded; it gets zeros in their place. kascd reads this off the weights at load time, so no format change. Refund HITs in `tests/e2e_compile.rs` went from 15–16 ms to 20–21 µs (medians; docs/LOG.md). Stage 1 still embeds every request, because it ranks candidates by the embedding.
- The background compiler's synthesis LLM writes a decision table instead of a WSP script (experiment G3). The spec is `{"template": "embed_head" | "table", "label_map", "critical_outputs", "text_field", "table"}`; `output_columns`, `input_schema` and `wsp_script` are gone. A `table` module is compiled by `scripts/kasc_table.py`, checked against the table on both sides of every threshold, and stored with FP32 scales and biases (`kasc.abi.storage` `int8_fp32`); it has no Stage 2 gate, and its receipt holds the table. A table that cannot be served exactly falls back to `embed_head`. kascd no longer writes `exact_wsp` or `hybrid` modules, and still loads them.
- The compile worker scores candidates in float32, as kascd computes.
- The WSP sandbox and helper (`kasc_sandbox.py`, `kasc_wsp.py`) and the sandbox tests move from `scripts/` to `experiments/`: kascd runs no generated code, and only experiment G3's script arm uses them. `cargo test` no longer runs the sandbox suite; the experiments' tests do.
- The background compiler certifies every `full` module (docs/V2_PROPOSAL.md section 8). Its answer threshold is the most lenient one whose error among answered requests is bounded by epsilon with probability 1 - delta, on samples it never trained on (Learn-then-Test). It is written as `decide_min`, and nothing is written when no threshold certifies. This certificate replaces the Reality Gate's held-out agreement check; the other checks run on the certify samples.
- A full compile waits for enough samples to certify (559 at the defaults, 222 at epsilon 5%) instead of 20 traces, and the coin of a sampled request is flipped before the module answers, so the canary rate also sets how fast a route gathers new samples.
- Long requests and replies, and replies with no text, stay in the compiler's buckets (cut to 8 and 4 KiB) instead of being dropped: a sample must keep the requests a module should not answer.
- `kasc.router.stage2` is optional; a module without it has no Stage 2 gate.
- `[compiler] python` defaults to empty: the repository's `.venv/bin/python3`, else `python3` (was `python3`).
- `.cargo/config.toml` is removed; `cargo run` and `cargo test` find ONNX Runtime by discovery.
- On macOS the WSP sandbox has no memory limit (macOS enforces no `RLIMIT_AS`); the CPU and wall-clock limits apply on every platform.
- The background compiler picks its ridge heads' λ by exact leave-one-out instead of leave-one-cluster-out, which shrank every output on routes with many intents (experiment G1a). Receipts carry `loo_mse` and `loo_accuracy` instead of `loco_clusters`, `loco_mse` and `loco_accuracy`.

## v1.0.0 (2026-12-02)

Daemon, route isolation, shadow/canary module lifecycle and the background compiler (docs/V1_DESIGN.md, Waves 1A, 1B and 2). The Wave 3 benchmark suite (design section 7) is not in this release.

### Added
- Daemon CLI: `kascd start`, `stop`, `status`, `logs`, `reload`, `modules`.
- State directory `$KASC_HOME` (default `~/.kasc`) with `config.toml`, `modules/`, `archive/`, `traces.jsonl`, `kascd.pid`, `kascd.log`.
- Automatic discovery of `libonnxruntime` and the cached `BAAI/bge-base-en-v1.5` snapshot; no `ORT_DYLIB_PATH` or `--embedder-dir` needed.
- `GET /v1/modules`; `/health` reports `pid`; `/v1/stats` adds `uptime_s`, `upstream`, `modules_by_mode`, `canary_rate`, `compile_enabled`.
- SIGTERM shuts down gracefully and flushes the trace queue.
- Module lifecycle: `kasc.abi` gains optional `scope` (`route` | `global`), `mode` (`shadow` | `active`) and `critical_outputs`; v0.1.0 files load as route-scoped and active. Mode and evidence persist in `modules/<name>.state.json` across reloads and restarts.
- Shadow modules are compared with the upstream and promoted at 25 observations with >= 99% agreement and no critical miss, or archived at 15+ below 95%.
- Canaries: `canary_rate` of active HITs (default 2%) are replayed upstream; 20+ in the last 100 below 97% agreement archive the module.
- `X-Kasc-Id` on every HIT; `X-Kasc-Outcome: fail|pass; id=...` reports; 2 failures on one input archive the module.
- Archive: `archive/<name>.<utc>.kasc` plus `.receipt.json`, unmounted in one registry swap.
- `/v1/modules` rows add `scope`, `since`, `reason`, `shadow`, `canaries`, `outcomes`, `artifact_sha256`; `/v1/stats` adds `canaries_sent`, `canaries_skipped`.
- Background compiler (`src/compiler.rs`, on unless `--no-compile`): tails `traces.jsonl`, compiles due routes one at a time with `scripts/kasc_compile_worker.py`, mounts each new module in shadow, writes `archive/<name>.refused.<utc>.json` for refused candidates and backs a route off until its traces double (4 tries per run). `/v1/stats` adds `compiler`; `/v1/modules` rows add `template`.
- Synthesis backends in `[compiler]`: `analytic` (default), `command` (any CLI, e.g. a subscription `claude -p`), `openai_compat`, `anthropic_api`; `[compiler] python` picks the worker's interpreter. `serve --compile-interval-ms` sets the tail interval.
- Templates `exact_wsp` and `hybrid`: multi-layer modules from LLM-written WSP scripts run in `scripts/kasc_sandbox.py` (no network, Landlock, rlimits, empty environment; fails closed).
- Compiled receipts carry `payload_sha256`; a candidate matching an archived or refused one is refused.
- `scripts/kasc_build.py` reads and writes multi-layer INT8 modules (every `w{i}` quantised per column).

### Changed (breaking)
- Routing is route-scoped: a module only sees requests whose `route_key` equals its own (or every request with `scope: "global"`). A request on a route with no active module is now `MISS` (`no module for this route`) instead of being tried against every module on Stage 1. The `route_key: "MULTI_TASK"` sentinel is removed; use `scope: "global"`.
- `kascd serve` takes `--home DIR` and `--upstream URL` instead of `--modules-dir`, `--trace-log` and `--upstream-url`; module and trace paths come from the state directory.

## v0.1.0 (2026-12-01)

V0 runtime: proxy with 3-stage router, pooled ONNX embedder, trace observer, `inspect`, `bench`, and the analytical trace compiler `scripts/kasc_build.py`.
