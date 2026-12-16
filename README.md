<div align="center">

# `kascd`

**Knowledge as Compilation — a deterministic JIT runtime for neural weights.**

*Never pay twice for verified work.*

![release](https://img.shields.io/badge/release-v1.0.0-111111)
![runtime](https://img.shields.io/badge/runtime-Rust-b7410e)
![ingress](https://img.shields.io/badge/ingress-ONNX_Runtime_1.23.2-blue)
![format](https://img.shields.io/badge/format-SafeTensors-222222)
![license](https://img.shields.io/badge/license-Apache--2.0-555555)

</div>

`kascd` is a local daemon that sits between your LLM clients and the provider (Anthropic `/v1/messages`, OpenAI `/v1/chat/completions`). Recurring requests that it has already learned are answered **locally, in microseconds of compute, with zero upstream calls**. Everything else streams through to the provider unchanged.

Learning is automatic. kascd logs the traffic it passes through, compiles routes that keep repeating into small `.kasc` weight files (50 KB–5 MB, SafeTensors), and lets each new module earn traffic in stages:

1. **Gated offline.** A candidate must pass the Reality Gate on held-out traces, or it is never written.
2. **Shadowed live.** It answers nothing. Every request it would have answered still goes upstream, and kascd compares the two answers. After 25 agreements at ≥ 99% it is promoted.
3. **Canaried while active.** It answers clients. A 2% sample of its answers is replayed upstream in the background and checked.
4. **Archived in O(1).** It is unmounted as soon as the evidence turns against it: failed canaries, or failure reports from your app.

No step needs a person. kascd is one Rust binary with no Python on the request path.

| Outcome     | Behavior                                                         | Upstream call |
|-------------|------------------------------------------------------------------|:-------------:|
| **HIT**     | An active module on the request's route answered within calibrated confidence | No |
| **MISS**    | No active module on the request's route, or none can read it      | Yes (traced)  |
| **ABSTAIN** | A module evaluated the request and declined (out of domain or low margin) | Yes (traced) |

<p align="center">
  <img src="docs/SYSTEM_DIAGRAM.png" alt="kascd architecture: 3-stage router, reflex backend, async compiler, and upstream LLM" width="100%">
</p>

## Results

A HIT bills zero tokens (`usage: 0`), so savings on a route equal its local hit rate, less the canary share. By default the compiler is purely analytical and calls no LLM.

| Measurement | Local coverage | Agreement | Latency |
|---|:-:|:-:|---|
| Support-ticket triage, 500 held-out tickets ¹ | **85.0%** (15% abstain) | 93.4% | Reflex p50 **8.6 µs** · p99 26.8 µs · embedder p50 ~24 ms |
| Self-compiled decision table, live daemon ² | auto-compiled, shadowed, promoted | 25/25 shadow | HIT medians **20–21 µs** in kascd (15.4–16.3 ms while it still embedded the request) |
| Acceptance suite (`verify_v0_e2e.py`) ³ | 6 / 6 held-out | 100% | HIT ~20 ms vs upstream MISS 407 ms |
| Template routes, offline (R4: 18 tasks, every request from a deployment never seen) ⁴ | **90.7%** certified at ε = 2% | 0 errors in 88,307 answers; 0 of 10,683 look-alike prompts answered | match ~12 µs per prompt (Python) |
| Template route, live daemon ⁵ | one deployment compiled; a second promoted it; a third, never seen, served at its own threshold | 25/25 shadow on the second | HIT 16–30 µs in kascd |
| Live in front of Claude Opus 5.5, every default (U1: 10,700 requests, 6 routes) ⁶ | rule routes **100%** of their final third once certified; text routes 0% (not certified at ε = 2%) | 2,503 / 2,503 HITs gave the rule's answer; every difference from Claude was Claude's prose around the same label | HIT **1.5 ms** at the client vs ~1 s upstream; 37,787 HITs/s |
| Same, after comparing answers and revising templates (U2: U1's 6,400 rule-route requests; U3: the 1,200 U2 left unserved) ⁷ | every rule route and tenant **100%** of its final third once its module is live | 3,826 / 3,826 HITs gave the rule's answer | HIT 1.1–1.4 ms at the client; final-third spend 1% of no kascd on U3 |

On a recurring classification, routing or triage workload with ~85% coverage, kascd removes about 85% of that route's upstream spend (× 0.98 with canaries on). Open-ended generation and novel questions never HIT and cost what they did before. A module that reads text spends nearly all its HIT latency in the CPU embedder (bge-base); the module itself runs in microseconds. A decision table reads no embedding, so kascd computes none for it.

<sub>¹ [`research/RESEARCH_LOG.md`](research/RESEARCH_LOG.md), seed 0. ² `tests/e2e_compile.rs`, release build, three runs alternated with the previous build on a shared host (load average 3.5–8.1); the latency is `X-Kasc-Latency-Us`, without the local HTTP round trip; [`docs/LOG.md`](docs/LOG.md). ³ Mock upstream with 200 ms simulated latency; small held-out set, so read it as a wiring test. ⁴ Pre-registered; Claude Opus 5.5 wrote each task's template and table from one deployment; [`research/RESEARCH_LOG.md`](research/RESEARCH_LOG.md). ⁵ `tests/e2e_template.rs`, release build. ⁶ Pre-registered; $15.64 of real API spend, the compiler's 9 Opus calls $0.32 of it; [`research/RESEARCH_LOG.md`](research/RESEARCH_LOG.md). ⁷ Pre-registered; U2 $7.26 and U3 $1.29 of real API spend. U2's template draw left two tenants unserved, which U3's revision fixed; [`research/RESEARCH_LOG.md`](research/RESEARCH_LOG.md). All figures come from reproducible benchmarks and tests, not production billing.</sub>

**Documentation:** [Architecture & Direction](docs/GENERAL_DIRECTION.md) · [v1 Design](docs/V1_DESIGN.md) · [`.kasc` Format](docs/KASC_FORMAT.md) · [Engineering Log](docs/LOG.md) · [Research](research/RESEARCH_LOG.md) · [Changelog](CHANGELOG.md)

## Setup

Linux (x86_64, aarch64) or macOS (arm64, x86_64), with `cargo`, a Python 3.10–3.13, `curl` and `unzip`.

```sh
scripts/setup.sh                      # or: PYTHON=python3.12 scripts/setup.sh
```

The script is idempotent. It:

1. Checks the system dependencies.
2. Creates `.venv` from the first Python 3.10–3.13 it finds (onnxruntime 1.23.2 publishes wheels for those) and installs the pinned `requirements.txt` into it.
3. Fetches the pinned ONNX Runtime `1.23.2` shared library for this platform into `vendor/onnxruntime/` (SHA-256 checked).
4. Caches the embedder `BAAI/bge-base-en-v1.5` (`tokenizer.json`, `onnx/model.onnx`) in the Hugging Face cache.
5. Builds `kascd` in release mode.
6. Builds the reference research module (`research/*.kasc`, `eval_inputs.bin`; ~70 s on first run).

kascd finds ONNX Runtime, the embedder and `.venv/bin/python3` by itself (see *State directory*), so no environment variables are needed. Run the Python tools with `.venv/bin/python3`.

## Quickstart

**1. Start the daemon** and point Claude Code (or any Anthropic or OpenAI SDK) at it. `--upstream` is saved, so later starts need no flags:

```sh
target/release/kascd start --upstream https://api.anthropic.com
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 claude
```

**2. Use it.** There is nothing else to run. kascd traces every request it passes upstream, compiles routes that repeat, and mounts each new module in shadow. `kascd modules` shows each module's mode and evidence as it builds up.

**3. See a HIT now** with the reference triage module (`X-Kasc-Status: HIT`, `X-Kasc-Stage: 0`, no upstream call):

```sh
cp research/ticket_triage.int8.kasc ~/.kasc/modules/ && target/release/kascd reload
curl -si http://127.0.0.1:8080/v1/messages -H 'content-type: application/json' \
    -H 'x-kasc-meta: {"plan":"ENTERPRISE","open_incidents":1,"sla_breach_mins":13}' \
    -d '{"model":"any","max_tokens":16,"system":"Triage the support ticket under the SLA policy. Reply with exactly one label: P0_PAGE, P1_URGENT, P2_NORMAL or SPAM_CLOSE.","messages":[{"role":"user","content":"hello, the slack integration stopped posting notifications our ops team is losing hours to this"}]}'
```

A module copied in by hand has no `mode` in its ABI, so it mounts **active** at once. Modules that kascd compiles itself start in shadow.

**4. Inspect, observe, stop:**

```sh
target/release/kascd status          # pid, uptime, upstream, modules by mode, hit rate, p50 hit latency
target/release/kascd modules         # one row per mounted module: mode, route, template, hits, canary agreement
target/release/kascd logs -f         # follow ~/.kasc/kascd.log
target/release/kascd inspect ~/.kasc/modules/rk-<key>.int8.kasc
target/release/kascd stop            # finishes in-flight requests, flushes traces, exits
```

**Rollback** by hand is one file deletion: `rm ~/.kasc/modules/<name>.kasc && kascd reload`. kascd also does this itself when a module's evidence turns bad (see *Module lifecycle*).

## How kascd learns a route

### Routes and isolation

A route is one of two things:
- **A prompt route** is everything that shares one system prompt and response format. Its `route_key` is the SHA-256 of the normalised system prompt (timestamps, UUIDs and whitespace runs folded) plus the canonical response-format schema.
- **A template route** is everything whose system prompt is an instance of one template: the prompt with its deployment-specific parts (a company name, a threshold) as typed arguments. The synthesis LLM writes the template along with a decision table, and the table reads the prompt's number and enum arguments as inputs. A deployment kascd never saw is then served by its task's module, at its own thresholds. A text argument must be a short name with no sentence inside it, so it cannot carry an instruction.

A request takes its prompt route when a module is mounted under it. Otherwise it takes the most specific matching template route: one pass over the prompt finds the candidate templates by their longest literal text, which costs about 1 µs among 1,000 templates. A module only sees requests on its own route; one with `scope: "global"` sees every route. A request on a route with no active module is a MISS before any embedding is computed. A module therefore cannot answer another task's traffic, and adding one never changes how another behaves. Format: [`docs/KASC_FORMAT.md`](docs/KASC_FORMAT.md#routes).

Within a route, the router runs three stages:

* **Stage 0, fast lane:** exactly one module owns the route, so it alone decides.
* **Stage 1, recall:** several candidates (globals included) are ranked by centroid cosine on the request embedding; the top 4 are tried.
* **Stage 2, verify or abstain:** a module answers only if its gate `u·x − τ > 0` passes (a recompiled module has no gate) and its best answer clears its threshold, which the compiler certified for that route. Otherwise it is an ABSTAIN, and the request goes upstream.

### Background compiler

Unless kascd runs with `--no-compile`, it tails `traces.jsonl` every 2 s, for up to 256 routes and 64 MiB of text in all. Each route keeps two sets of traces:
- **Samples** (newest 4,096): a uniform random sample of the route's traffic. Every request is a sample while no module is active on the route. After that, one request in `canary_rate`, decided by a coin before the module answers, is a sample; a sampled HIT is replayed upstream (a canary) and its reply traced.
- **Declines** (newest 512): the other requests the active module sent upstream.

A sample's role is fixed by a hash: 40% **certify**, the rest **fit**. No module of a route ever trains on a certify sample, so each can be certified on them. A route becomes **due** on one of three paths:

| Path | Trigger | What it builds |
|---|---|---|
| cold | no module; one request (case and whitespace folded, not a JSON object) answered the same way 3 times | prototype columns that fire only on near-verbatim repeats (cosine ≥ 0.96). No LLM is asked |
| full | no module; enough samples to certify (559 at the default ε = 2%, δ = 5%) with 2+ distinct replies that each recur 4+ times | a module from one of two templates, chosen by the synthesis backend (below), built from the fit samples |
| recompile | one active `embed_head` module kascd compiled, and the route's traces have doubled since | an `embed_head` fitted on the fit samples plus the declines. Replies outside its classes train its ABSTAIN column, and it has no Stage 2 gate |
| revise | no module; no instance of a template; the embedder puts the prompt within cosine 0.8456 of an active template module's source prompt; 8 traces | a template the synthesis LLM writes for the new prompt, covering both prompts when one template can (a revision) or the new prompt alone (an adoption), read by the old table, certified on the source deployment's samples and checked against the new prompt's traces ([docs/V2_PROPOSAL.md](docs/V2_PROPOSAL.md) 8.3, 8.4). Never with the analytic backend |

| Template | What it is |
|---|---|
| `embed_head` | closed-form ridge readout on the request embedding (λ by exact leave-one-out) |
| `table` | a rule over JSON fields of the user message: a decision table the synthesis LLM writes, compiled into exact weights (below) |

One worker runs at a time (`scripts/kasc_compile_worker.py`). It has a 300 s limit, and it and its children are killed on timeout or shutdown. Each candidate is quantised to per-channel INT8 and read back from disk the way kascd reads it. Its answer threshold is then **certified** on the certify samples (Learn-then-Test with an exact binomial bound): the threshold kascd serves is the most lenient one whose error rate among answered requests is shown ≤ ε (`[compiler] epsilon`, default 2%) with probability 1 − δ (`delta`, default 5%). If no threshold qualifies, nothing is written. The rest of the **Reality Gate** runs on the same samples:

| Gate | Threshold |
|---|---|
| certified error among answered requests | ≤ ε |
| coverage on the certify samples | ≥ 50% |
| out-of-domain abstention (modules with a gate) | ≥ 95% |
| FP32/INT8 parity | ≥ 99% |
| calibration drift \|ΔnLL\| | ≤ 0.02 |
| critical errors | < 0.5% |
| a recompile answers more than the module it replaces, unless that one's own bound is above ε | |

A module is compared with the upstream on the answer a reply gives, read under the route's reply format. `text` (the default) compares the whole reply. `label`, which the synthesis LLM may declare when the prompt asks for one label alone, also reads the label on a reply's last line, so an upstream that sometimes writes reasoning before its label does not refuse a correct module (experiment U1; [`docs/KASC_FORMAT.md`](docs/KASC_FORMAT.md#reading-a-reply)). A first module that passes is written in shadow and mounted. A recompile that passes is written active, and the module it replaces is archived as "replaced by" it, in the next registry swap; the route keeps its traces. A refused candidate leaves `archive/<name>.refused.<utc>.json` with the failing gates. The route then waits until its trace count doubles, or less after a near miss of the certificate, by the factor at which the same error rate would certify (1.25, 1.5 or 1.75). It gets at most 4 tries per daemon run, and the next attempt sees the earlier failures and the template each one tried. A candidate whose tensor payload is identical to one that already failed is refused outright. `/v1/stats` reports the compiler under `compiler`.

### Synthesis backends

The `[compiler]` table in `config.toml` chooses who writes the synthesis spec: the template, the label merges, the critical outputs, and either the field holding the text to embed (`embed_head`) or a decision table (`table`). kascd has no driver for any vendor. It hands the table to the worker.

| `backend` | Talks to | Settings |
|---|---|---|
| `analytic` (default) | nobody: always `embed_head` (ridge) | none |
| `command` | any CLI, prompt on stdin, reply on stdout | `argv`, e.g. `["claude", "-p", "--tools", ""]` for a Claude subscription |
| `openai_compat` | `POST {url}/v1/chat/completions` (Ollama, llama.cpp, vLLM, ...) | `url`, `model`, optional key in the variable named by `api_key_env` |
| `anthropic_api` | `POST {url}/v1/messages` | `model`, key in `$KASC_COMPILER_API_KEY` |

If the backend cannot answer (missing key, timeout, no valid JSON spec), that attempt falls back to `analytic` and logs `degraded: ...`. The worker removes every environment variable that names kascd's own address before running a backend, so a CLI configured to use kascd as its base URL never compiles through kascd.

**Decision tables.** For a route whose reply is a rule over the fields of a JSON user message, the LLM writes the rule as a decision table: number and enum fields, rules tried in order (the first whose conditions all hold answers), and an `otherwise`. An answer of `null` leaves those requests to the upstream. `scripts/kasc_table.py` compiles the table deterministically into four clipped-ReLU layers that are exact on each number field's grid. The worker then runs the stored INT8 module against the table on both sides of every threshold, and any disagreement refuses the table. A refused table (an unknown field or reply, a step float32 cannot resolve, fields that fit under 80% of the traces) falls back to `embed_head` and is recorded in the receipt. A table module has no Stage 2 gate, since a message that fits its fields is in its domain, and stores its scales and biases as FP32. No LLM-written code runs: the table is data, and a `.kasc` file holds only tensors. In experiment G3, Claude Opus 5.5 wrote tables from 64 traces that certified 90% of traffic on average, against 69% for v1's weight-writing scripts (research/RESEARCH_LOG.md).

### Module lifecycle

Each module's mode and evidence live beside it in `modules/<name>.state.json`. The `.kasc` bytes never change. Reloads and restarts keep every module's mode and counters. Sidecar format: [`docs/KASC_FORMAT.md`](docs/KASC_FORMAT.md#lifecycle-sidecar-modulesnamestatejson).

| Mode | Answers clients | Evidence it collects | Leaves the mode when |
|---|:-:|---|---|
| `shadow` | No: every request goes upstream | its answer vs the upstream reply, on each request it would have answered | 25+ observations at ≥ 99% agreement with no critical miss: **promoted** to `active`. 15+ at < 95%: **archived** |
| `active` | Yes | a `canary_rate` share of HITs (default 2%) replayed upstream after the answer is sent, with the client's own headers; failure reports via `X-Kasc-Outcome` | 20+ canaries at < 97% agreement in the last 100, or 2 failure reports on one input: **archived**. A certified recompile that beats it: **replaced** |

Archiving moves the file to `~/.kasc/archive/` with a receipt of its evidence, and unmounts it in one registry swap. In-flight requests finish on the registry they started with. The route's traces are dropped, because they taught the failed hypothesis, and the route backs off before it is compiled again.

A canary costs what one normal request costs. `canary_rate` is also how fast a route with an active module gathers new samples, so it sets how soon a recompile can be certified on recent traffic. Set `canary_rate = 0` in `config.toml` (or pass `serve --canary-rate 0`) to turn canaries off; recompiles then certify only on the samples gathered before the route's first module.

Your application can report results too: send `X-Kasc-Outcome: fail; id=<X-Kasc-Id>` (or `pass`) on any later request.

### Manual compiler

`scripts/kasc_build.py` compiles one route on demand, with no backpropagation and no LLM calls. Its module mounts **active** at once, skipping shadow:

```sh
.venv/bin/python3 scripts/kasc_build.py --traces ~/.kasc/traces.jsonl --route-key auto --out-dir ~/.kasc/modules \
    --embedder-dir <bge-snapshot-dir> --reload-url http://127.0.0.1:8080/v1/reload
```

`--route-key auto` picks the most recent uncompiled route. Under 16 traces it builds a `cold_prototype` that answers near-verbatim repeats only (cosine ≥ 0.95). From 16 traces with 2+ replies that each recur 4+ times, it builds a `ridge` head with exact leave-one-out λ. It keeps v1's Reality Gate (held-out agreement ≥ 90%, `decide_min` 0.5) rather than certifying, and a refused artifact is never written. Exit codes: `0` compiled · `1` refused by the Reality Gate · `2` invalid input. The background worker uses the same functions.

## CLI

| Command | Does |
|---|---|
| `kascd start [--upstream URL] [--listen ADDR] [--no-compile]` | Creates the state directory if needed and starts the daemon detached (`setsid`, output to `kascd.log`). Waits until `/health` answers, then prints where it runs. `--upstream` is saved to `config.toml`. |
| `kascd stop` | Sends SIGTERM to the verified pid. The daemon drains in-flight requests, stops the compiler worker, flushes the trace queue and exits. |
| `kascd status` | Pid, uptime, upstream, active/shadow module counts, hit rate, p50 hit latency. |
| `kascd logs [-f] [-n LINES]` | Shows or follows `kascd.log`. |
| `kascd reload` | Re-reads `modules/` (`POST /v1/reload`). |
| `kascd modules` | Table: name, mode, route_key, regime, hits, abstains, canary agreement, size. |
| `kascd serve [...]` | Runs in the foreground: what `start` runs, and the form for containers and tests. Extra flags: `--embedder-dir`, `--embedder-sessions`, `--canary-rate`, `--compile-interval-ms`. |
| `kascd inspect FILE.kasc` | Artifact metadata and tensors. |
| `kascd bench FILE.kasc EVAL.bin` | Parity and µs latency against the Python reference outputs. |

Every daemon command takes `--home DIR`. Settings come from flags first, then `config.toml`, then built-in defaults. `start` and `status` remove a stale pid file: one whose process is gone, or whose address answers as another process.

## State directory

Everything lives under `$KASC_HOME` (default `~/.kasc`), created on first use:

| Path | Contents |
|---|---|
| `config.toml` | Settings (below). Unknown keys are an error, so a typo never silently falls back to a default. |
| `modules/` | Mounted `.kasc` artifacts and their `.state.json` sidecars |
| `archive/` | Unmounted artifacts with their evidence receipts; receipts of refused candidates |
| `compile/` | The background worker's job file while it runs |
| `traces.jsonl` | Append-only trace log |
| `kascd.pid` | `{"pid", "listen", "started_at"}` of the running daemon |
| `kascd.log` | Daemon output |

```toml
listen = "127.0.0.1:8080"
upstream_url = "https://api.anthropic.com"   # set by `kascd start --upstream`
embedder_dir = ""                            # empty: auto-discover
canary_rate = 0.02
compile_enabled = true

[compiler]
backend = "analytic"                         # analytic | command | openai_compat | anthropic_api
python = ""                                  # worker interpreter (needs requirements.txt); empty: .venv, else python3
url = ""
model = ""
api_key_env = ""
argv = []                                    # e.g. ["claude", "-p", "--tools", ""]
timeout_s = 180
```

**Discovery.** kascd looks for ONNX Runtime in `$ORT_DYLIB_PATH`, `./vendor/onnxruntime/`, `vendor/onnxruntime/` above the executable, `$KASC_HOME/lib/`, `$LD_LIBRARY_PATH`, then the system library directories. It looks for the embedder in `embedder_dir` (or `--embedder-dir`), then `$KASC_EMBEDDER_DIR`, then the newest complete `BAAI/bge-base-en-v1.5` snapshot in the Hugging Face cache. If either is missing, the error lists every place searched.

## Trace capture

Every MISS and ABSTAIN is appended to `traces.jsonl` off the hot path, after the upstream response completes. A record holds the `route_key`, system prompt, user text, message history, upstream HTTP status and the reassembled reply text. kascd decompresses `gzip`/`deflate` bodies and rebuilds streamed replies from their SSE deltas. On traced requests it narrows `Accept-Encoding` to the encodings it can decode (`gzip, deflate`). All other headers and payloads pass through unmodified. Schema: [`docs/KASC_FORMAT.md`](docs/KASC_FORMAT.md#trace-log-tracesjsonl).

## HTTP surface

| Endpoint | Behavior |
|---|---|
| `POST /v1/messages`, `/v1/chat/completions` | Routed inference, JSON or SSE. Responses carry `X-Kasc-*` headers. |
| `GET /health` | Liveness, with pid. |
| `GET /v1/stats` | Counters: outcomes, latency, traces, canaries, modules by mode, compiler state. |
| `GET /v1/modules` | One row per mounted module with its mode, template and evidence. |
| `POST /v1/reload` | Atomic hot reload of `modules/`. Copy a file in to mount it; `rm` it to unmount. |
| Any other path | Proxied upstream unmodified. |

* **Response headers:** `X-Kasc-Status` (`HIT|MISS|ABSTAIN`) · `X-Kasc-Module` · `X-Kasc-Stage` (`0|1`) · `X-Kasc-Latency-Us` · `X-Kasc-Embed-Us` · `X-Kasc-Reflex-Us` · `X-Kasc-Reason` (on MISS and ABSTAIN) · `X-Kasc-Id` (on HIT).
* **Request headers:** `X-Kasc-Meta: {"field": value}` supplies structured fields a module declares in `kasc.abi.input_schema`. `X-Kasc-Outcome: fail; id=<X-Kasc-Id>` (or `pass`) reports how an earlier local answer worked out.

## Limits of v1.0

* Linux and macOS. Single node.
* One reflex backend: native CPU. The embedder is bge-base on CPU, so a HIT takes ~20 ms end to end, though the module itself takes µs.
* Modules answer with one label from a fixed set: classification, routing, triage, rule checks. Free-form generation always goes upstream.
* Agreement means the exact reply text, after trimming whitespace. A route whose upstream rewords the same answer each time does not compile.
* A failed tool call that follows a local answer (`tool_result`) is not read as a failure signal yet, because no template emits tool calls.
* `archive/` is never pruned. It grows by at most 4 refusal receipts per route per run, plus one per archived module.
* The benchmark suite planned in [docs/V1_DESIGN.md](docs/V1_DESIGN.md#7-benchmarks-wave-3) is not in this release.

## Build & test

```sh
cargo build --release
cargo test                         # unit tests; live-daemon E2E for the proxy, CLI, lifecycle and background compiler; the Python suites (compile worker, decision tables)
.venv/bin/python3 scripts/verify_v0_e2e.py   # 8-scenario acceptance run against a live release kascd (non-zero exit on any failure)
```

## Repository layout

| Path | Responsibility |
|---|---|
| `src/main.rs` | CLI entrypoint: flags, config overrides, `serve` wiring |
| `src/daemon.rs` | `start`, `stop`, `status`, `logs`, `reload`, `modules` (std only, no async runtime) |
| `src/home.rs` | State directory layout, `config.toml`, pid file |
| `src/discover.rs` | Finds `libonnxruntime`, the bge-base-en-v1.5 snapshot, the compile worker and its Python |
| `src/proxy.rs` | `axum` HTTP server, upstream streaming, stats, reload, canaries, promote/archive swaps |
| `src/protocol.rs` | Anthropic/OpenAI parsing and JSON/SSE rendering |
| `src/router.rs` | Route-scoped candidates, Stages 0–2, shadow pass |
| `src/lifecycle.rs` | Mode and evidence per module, sidecars, promote/archive decisions, canary sampler |
| `src/outcome.rs` | `X-Kasc-Id` ledger and `X-Kasc-Outcome` parsing |
| `src/compiler.rs` | Background compiler: trace tailer, bounded route buckets, triggers, worker runs, backoff |
| `src/trace.rs` | Non-blocking JSONL trace writer |
| `src/embed.rs` | Pooled ONNX Runtime embedder (CLS, L2-normalised) |
| `src/features.rs` | Request-to-tensor projection per `kasc.abi.input_schema` |
| `src/kasc.rs` | `.kasc` loader, per-channel INT8 dequantisation, Stage 2 gate, dense loop |
| `src/backend.rs` | `ReflexBackend` trait and its `NativeCpu` implementation |
| `src/bench.rs`, `src/inspect.rs` | `kascd bench` and `kascd inspect` |
| `scripts/kasc_compile_worker.py` | Background worker: synthesis spec, templates, certificate, Reality Gate, shadow install |
| `scripts/kasc_table.py` | Decision tables: validation, the compiler to exact layers, and the check against the table |
| `scripts/kasc_synth.py` | The four synthesis backends behind one `synthesize()` call |
| `scripts/kasc_build.py` | Manual analytical compiler; shared library of the worker |
| `scripts/setup.sh`, `scripts/fetch_onnxruntime.sh`, `requirements.txt` | One-shot setup; pinned ONNX Runtime fetch per platform; pinned Python packages |
| `scripts/verify_v0_e2e.py` | Acceptance run (mock upstream + live release kascd) |
| `tests/` | Live-daemon E2E tests and the runner for the Python suites under `scripts/`; `tests/fixtures/mock_compiler_llm.py` stands in for the compiler LLM |
| `experiments/` | The offline v2 bench, its pre-registered experiments and their result files ([experiments/README.md](experiments/README.md)) |
| `research/` | Proof Gate 1: the hand-written triage module, and the research log of every experiment |

## License

Apache-2.0.
