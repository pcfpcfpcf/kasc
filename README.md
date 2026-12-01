<div align="center">

# `kascd`

**Knowledge as Compilation — a deterministic JIT runtime for neural weights.**

*Never pay twice for verified work.*

![release](https://img.shields.io/badge/release-v0.1.0-111111)
![runtime](https://img.shields.io/badge/runtime-Rust-b7410e)
![ingress](https://img.shields.io/badge/ingress-ONNX_Runtime_1.23.2-blue)
![format](https://img.shields.io/badge/format-SafeTensors-222222)

</div>

`kascd` is a local inference proxy for LLM traffic (Anthropic `/v1/messages`, OpenAI `/v1/chat/completions`).
Requests that match a mounted `.kasc` binary with sufficient confidence are resolved **locally in microseconds** with zero upstream calls.
All other traffic streams transparently to the upstream provider and is logged off the hot path, enabling recurring workloads to be compiled into new local modules.

| Outcome     | Behavior                                                         | Upstream call |
|-------------|------------------------------------------------------------------|:-------------:|
| **HIT**     | Mounted module resolved the request within calibrated confidence | No            |
| **MISS**    | No active module on the request's route, or none can read it      | Yes (traced)  |
| **ABSTAIN** | Module evaluated the request and declined (OOD or low margin)    | Yes (traced)  |

## Economics & Benchmarks

A `HIT` eliminates the upstream round-trip entirely: zero tokens billed (`usage: 0`) and single-digit microsecond reflex execution. Cost reduction on any given route scales directly with its local hit rate. The default compiler backend is purely analytical and consumes zero API tokens; an LLM can be plugged in to write policy layers (see *Background Compiler*).

| Benchmark                                      | Local Coverage        | Agreement / Accuracy | Latency                                       |
|------------------------------------------------|:---------------------:|:--------------------:|-----------------------------------------------|
| Support ticket triage (500 held-out tickets)   | **85.0%** (15% abstain) | 93.4%              | Reflex p50: **8.6 µs** · Embedder p50: ~24 ms |
| E2E acceptance suite ¹                         | 6 / 6 held-out        | 100.0%               | Local HIT: **~20 ms** vs. Upstream MISS: 407 ms |

On recurring classification, routing, or triage workloads at ~85% coverage, `kascd` removes roughly **85% of upstream API spend** for that route. Open-ended generation and novel queries never hit and pass through at baseline cost. All figures are measured from reproducible research and acceptance benchmarks, not production billing.

*Sources: [`research/RESEARCH_LOG.md`](research/RESEARCH_LOG.md) · [`docs/LOG.md`](docs/LOG.md)*

<sub>¹ Measured against a local mock upstream with 200 ms simulated latency; the E2E ridge validation set contains 6 held-out requests (see the 500-ticket benchmark above for primary statistical coverage).</sub>

<p align="center">
  <img src="docs/SYSTEM_DIAGRAM.png" alt="kascd architecture: 3-stage router, reflex backend, async compiler, and upstream LLM" width="100%">
</p>

**Documentation:** [Architecture & Direction](docs/GENERAL_DIRECTION.md) · [`.kasc` Format Specification](docs/KASC_FORMAT.md) · [Engineering Log](docs/LOG.md) · [Research Benchmarks](research/RESEARCH_LOG.md)

## Setup

```sh
scripts/setup.sh
```

`scripts/setup.sh` is idempotent and executes the following steps:

1. Verifies system dependencies (`cargo`, `python3`, `curl`, `unzip`).
2. Installs required Python packages (`numpy`, `safetensors`, `onnxruntime`, `tokenizers`, `huggingface_hub`) if absent. Use a virtual environment to isolate from system Python.
3. Fetches the pinned ONNX Runtime `1.23.2` shared library into `vendor/onnxruntime/` (SHA-256 verified).
4. Caches `BAAI/bge-base-en-v1.5` (`tokenizer.json`, `onnx/model.onnx`) in the local Hugging Face cache.
5. Compiles `kascd` in release mode (`cargo build --release`).
6. Generates reference artifacts (`research/*.kasc`, `eval_inputs.bin`; ~70 s on first run).

Upon completion, the script prints the two commands that start the daemon and mount the research module.

## Build & Verification

```sh
cargo build --release
cargo test                         # unit tests, live-kascd E2E (proxy, daemon CLI, lifecycle, background compiler) and the sandbox's fail-closed tests
python3 scripts/verify_v0_e2e.py   # 8-scenario E2E acceptance suite (non-zero exit on any failure)
```

kascd finds ONNX Runtime and the embedder by itself (see *State directory* below), so no environment exports are needed.

## Quickstart

**1. Start the daemon** and point Claude Code (or any Anthropic/OpenAI SDK) at it. `--upstream` is saved, so later starts need no flags:

```sh
target/release/kascd start --upstream https://api.anthropic.com
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 claude
```

**2. Mount a module and verify a local HIT** (`X-Kasc-Status: HIT`, `X-Kasc-Stage: 0`, zero upstream calls):

```sh
cp research/ticket_triage.int8.kasc ~/.kasc/modules/ && target/release/kascd reload
curl -si http://127.0.0.1:8080/v1/messages -H 'content-type: application/json' \
    -H 'x-kasc-meta: {"plan":"ENTERPRISE","open_incidents":1,"sla_breach_mins":13}' \
    -d '{"model":"any","max_tokens":16,"system":"Triage the support ticket under the SLA policy. Reply with exactly one label: P0_PAGE, P1_URGENT, P2_NORMAL or SPAM_CLOSE.","messages":[{"role":"user","content":"hello, the slack integration stopped posting notifications our ops team is losing hours to this"}]}'
```

**3. Let it compile.** Nothing to run: the background compiler watches the trace log, compiles routes that repeat, and mounts each new module in shadow until the upstream has confirmed it 25 times (`kascd modules` shows the mode). To compile one route by hand instead (the module mounts active at once):

```sh
python3 scripts/kasc_build.py --traces ~/.kasc/traces.jsonl --route-key auto --out-dir ~/.kasc/modules \
    --embedder-dir <bge-snapshot-dir> --reload-url http://127.0.0.1:8080/v1/reload
```

**4. Inspect, observe, stop:**

```sh
target/release/kascd status          # pid, uptime, upstream, modules, hit rate, p50 hit latency
target/release/kascd modules         # one row per mounted module
target/release/kascd logs -f         # follow ~/.kasc/kascd.log
target/release/kascd inspect ~/.kasc/modules/rk-<key>.int8.kasc
target/release/kascd stop            # finishes in-flight requests, flushes traces, exits
```

**Rollback** is atomic and $O(1)$: `rm ~/.kasc/modules/rk-<key>.int8.kasc && kascd reload`. kascd also does it by itself when the evidence turns against a module (below).

## Module Lifecycle

A module only ever sees requests on its own route: those whose system prompt and response format hash to its `route_key` (`scope: "global"` modules see every route). It lives in one of two modes, kept in `modules/<name>.state.json` beside it:

| Mode | Answers clients | Evidence it collects | Leaves the mode when |
|---|:-:|---|---|
| `shadow` | No: every request goes upstream | its answer vs the upstream reply, on each request it would have answered | 25+ observations at $\geq$ 99% agreement with no critical miss: **promoted** to `active`. 15+ at < 95%: **archived** |
| `active` | Yes | a `canary_rate` share of HITs (default 2%) is replayed upstream after the answer is sent, with the client's own headers; `X-Kasc-Outcome` reports | 20+ canaries at < 97% agreement in the last 100, or 2 failure reports on one input: **archived** |

Archiving moves the file to `~/.kasc/archive/` with a receipt of its evidence, and unmounts it in one registry swap. Reloads and restarts keep each module's mode and counters. A canary costs what one normal request costs; `canary_rate = 0` in `config.toml` (or `serve --canary-rate 0`) turns canaries off. Thresholds and file layout: [`docs/KASC_FORMAT.md`](docs/KASC_FORMAT.md#lifecycle-sidecar-modulesnamestatejson).

## CLI

| Command | Does |
|---|---|
| `kascd start [--upstream URL] [--listen ADDR] [--no-compile]` | Creates the state directory if needed, starts the daemon detached (`setsid`, output to `kascd.log`), waits until `/health` answers, prints where it runs. `--upstream` is saved to `config.toml`. |
| `kascd stop` | SIGTERM to the verified pid; the daemon drains in-flight requests and the trace queue, then exits. |
| `kascd status` | Pid, uptime, upstream, active/shadow module counts, hit rate, p50 hit latency. |
| `kascd logs [-f] [-n LINES]` | Shows or follows `kascd.log`. |
| `kascd reload` | `POST /v1/reload` on the running daemon. |
| `kascd modules` | Table: name, mode, route_key, regime, hits, abstains, canary agreement, size. `/v1/modules` rows also carry `template`. |
| `kascd serve [...]` | Foreground server (what `start` runs; also for containers and tests). |
| `kascd inspect FILE.kasc` / `kascd bench FILE.kasc EVAL.bin` | Artifact metadata; parity and µs latency. |

Every daemon command takes `--home DIR`. A pid file whose process is gone, or whose address answers as another process, is stale and is removed by `start` and `status`.

## State directory

Everything lives under `$KASC_HOME` (default `~/.kasc`), created on first use:

| Path | Contents |
|---|---|
| `config.toml` | `listen`, `upstream_url`, `embedder_dir`, `canary_rate`, `compile_enabled`, `[compiler]` (`backend`, `python`, `url`, `model`, `api_key_env`, `argv`, `timeout_s`). Flags override it for one run. |
| `modules/` | Mounted `.kasc` artifacts |
| `archive/` | Unmounted artifacts and their failure receipts; refused candidates' receipts |
| `compile/` | The background worker's job file while it runs |
| `traces.jsonl` | Append-only trace log |
| `kascd.pid` | `{"pid", "listen", "started_at"}` of the running daemon |
| `kascd.log` | Daemon output |

**Discovery.** ONNX Runtime: `$ORT_DYLIB_PATH`, `./vendor/onnxruntime/`, `vendor/onnxruntime/` above the executable, `$KASC_HOME/lib/`, `$LD_LIBRARY_PATH`, system library directories. Embedder: `embedder_dir` in `config.toml` or `--embedder-dir`, `$KASC_EMBEDDER_DIR`, then the newest complete `BAAI/bge-base-en-v1.5` snapshot in the Hugging Face cache. A miss lists every place searched.

## Trace Capture

Every `MISS` and `ABSTAIN` is appended to `traces.jsonl` asynchronously after the upstream response completes. Each JSONL record captures `route_key`, system prompt, user text, message history, upstream HTTP status, and reassembled reply text (with `gzip`/`deflate` decompressed and SSE deltas reconstructed off the hot path). On traced requests, `kascd` narrows `Accept-Encoding` to decodable encodings (`gzip, deflate`); all other headers and payloads pass through unmodified. Schema reference: [`docs/KASC_FORMAT.md`](docs/KASC_FORMAT.md#trace-log).

## Background Compiler

Unless started with `--no-compile`, kascd tails `traces.jsonl` (every 2 s) and keeps the newest 512 compilable traces of up to 256 routes (64 MiB of text in all). A route with no mounted module is **due** when:

| Path | Trigger | What it builds |
|---|---|---|
| cold | one request (case and whitespace folded) answered the same way 3 times | prototype columns that fire only on near-verbatim repeats (cosine $\geq$ 0.96); asks no LLM |
| full | 20+ traces with 2+ replies that each recur 4+ times | a module whose template the synthesis backend picks: `embed_head` (ridge on the embedding), `exact_wsp` (a rule over JSON fields of the user message) or `hybrid` (both) |

One worker runs at a time (`scripts/kasc_compile_worker.py`, 300 s limit, killed with its children on shutdown). The candidate passes the Reality Gate on held-out traces or is refused: held-out agreement $\geq$ 93% with the upstream's own replies, coverage $\geq$ 50%, OOD abstention $\geq$ 95%, INT8 parity $\geq$ 99%, $|\Delta\text{nLL}| \leq 0.02$, critical errors < 0.5%. A passing module is written **in shadow** and mounted; the lifecycle above decides the rest. A refused candidate leaves `archive/<name>.refused.<utc>.json`, and the route waits until its trace count doubles (4 tries per run). An archived module counts the same way, and its traces are dropped. A candidate identical to one that already failed is refused. `/v1/stats` reports the compiler under `compiler`.

**Synthesis backends** (`[compiler]` in `config.toml`). kascd has no vendor driver; it hands this table to the worker:

| `backend` | Talks to | Settings |
|---|---|---|
| `analytic` (default) | nobody: always `embed_head` (ridge) | none |
| `command` | any CLI, prompt on stdin, reply on stdout | `argv`, e.g. `["claude", "-p", "--tools", ""]` for a Claude subscription |
| `openai_compat` | `POST {url}/v1/chat/completions` (Ollama, llama.cpp, vLLM, ...) | `url`, `model`, optional key in the variable named by `api_key_env` |
| `anthropic_api` | `POST {url}/v1/messages` | `model`, key in `$KASC_COMPILER_API_KEY` |

If the backend cannot answer (missing key, timeout, no valid JSON spec), that attempt falls back to `analytic` and logs `degraded: ...`. The worker strips every environment variable naming kascd's own address before running a backend, so a CLI configured to use kascd as its base URL never compiles through kascd. `python = "..."` picks the worker's interpreter (it needs `numpy`, `safetensors`, `onnxruntime`, `tokenizers`).

**WSP sandbox.** An `exact_wsp` or `hybrid` spec carries a weight-space-programming script that the LLM wrote with the `scripts/kasc_wsp.py` helper (threshold, AND, OR units). `scripts/kasc_sandbox.py` runs it with no network (`unshare --net`), Landlock read-only access to the Python installation and nothing else, write access only to its temp dir, 30 s CPU, 1 GiB memory, 16 MiB files and an empty environment. If any of that cannot be set up, or the script fails or prints anything but valid layers, it is rejected and the worker falls back to `embed_head`.

### Manual compiler (`scripts/kasc_build.py`)

`scripts/kasc_build.py` is the `v0.1.0` analytical trace compiler (**zero backpropagation, zero LLM calls**). For a target `route_key` (`auto` selects the most recent uncompiled route), it selects a compilation regime:

| Regime           | Trigger Condition                                      | Synthesis Method                                                                                                  |
|------------------|--------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------|
| `cold_prototype` | `< 16` traces                                          | Single-prototype projection; fires only on near-verbatim matches (cosine $\ge 0.95$). Paraphrases remain upstream. |
| `ridge`          | $\ge 16$ traces, $\ge 2$ replies recurring $\ge 4$ times | Closed-form Ridge readout ($\lambda$ via exact LOO); Stage 2 OOD gate calibrated along route-minus-background axis. |

Every candidate per-channel INT8 `.kasc` binary is reloaded from disk and verified against the **Reality Gate** (held-out agreement and coverage, OOD abstention recall, FP32/INT8 parity, and calibration $\Delta\text{nLL}$). Artifacts failing any gate are rejected and never written.

Exit codes: `0` compiled · `1` rejected by Reality Gate · `2` invalid input. Its functions are also the background worker's library.

## HTTP Surface

| Endpoint                                       | Behavior                                                        |
|------------------------------------------------|-----------------------------------------------------------------|
| `POST /v1/messages`, `/v1/chat/completions`    | Routed inference endpoints. Responses include `X-Kasc-*` headers. |
| `GET /health`, `GET /v1/stats`                 | Liveness probe (with pid) and runtime telemetry counters, including the compiler's. |
| `GET /v1/modules`                              | One row per mounted module with its mode and evidence (what `kascd modules` prints). |
| `POST /v1/reload`                              | Atomic hot-reload of `modules/` (add to mount, `rm` to unmount). |
| All other paths                                | Proxied to the upstream unmodified.                             |

* **Response headers:** `X-Kasc-Status` (`HIT|MISS|ABSTAIN`) · `X-Kasc-Module` · `X-Kasc-Stage` (`0|1`) · `X-Kasc-Latency-Us` · `X-Kasc-Reflex-Us` · `X-Kasc-Reason` (on `MISS`/`ABSTAIN`) · `X-Kasc-Id` (on `HIT`).
* **Request headers:** `X-Kasc-Meta: {"field": value}` supplies structured metadata declared by a module's `kasc.abi.input_schema`. `X-Kasc-Outcome: fail; id=<X-Kasc-Id>` (or `pass`) reports how an earlier local answer worked out.

## Repository Layout

| Path                       | Responsibility                                                 |
|----------------------------|----------------------------------------------------------------|
| `src/main.rs`              | CLI entrypoint: flags, config overrides, `serve` wiring        |
| `src/daemon.rs`            | `start`, `stop`, `status`, `logs`, `reload`, `modules` (std only, no async runtime) |
| `src/home.rs`              | State directory layout, `config.toml`, pid file               |
| `src/discover.rs`          | Finds `libonnxruntime` and the bge-base-en-v1.5 snapshot       |
| `src/kasc.rs`              | `.kasc` loader, per-channel INT8 dequantization, Stage 2 gate, dense loop |
| `src/backend.rs`           | Seam 3: `ReflexBackend` trait and `NativeCpu` implementation   |
| `src/embed.rs`             | Pooled ONNX Runtime ingress embedder (CLS, L2-normalized)      |
| `src/features.rs`          | Request-to-tensor projection per `kasc.abi.input_schema`       |
| `src/router.rs`            | Route-scoped candidates, Stage 0 fast lane, Stage 1 centroid recall, Stage 2 verdicts, shadow pass |
| `src/lifecycle.rs`         | Mode and evidence per module, `state.json` sidecars, promote/archive decisions, canary sampler |
| `src/outcome.rs`           | `X-Kasc-Id` ledger and `X-Kasc-Outcome` parsing                |
| `src/protocol.rs`          | Anthropic/OpenAI protocol parsing and JSON/SSE serialization   |
| `src/proxy.rs`             | Seams 1 & 2: `axum` HTTP server, upstream streaming, stats, reload, canaries, promote/archive swaps |
| `src/trace.rs`             | Non-blocking JSONL trace observer                              |
| `src/compiler.rs`          | Background compiler: trace tailer, bounded route buckets, triggers, worker runs, backoff, negative receipts |
| `src/bench.rs`             | Parity and microsecond latency benchmark (`KASCEVAL`)          |
| `src/inspect.rs`           | Artifact metadata and tensor inspection                        |
| `scripts/kasc_build.py`    | Analytical trace compiler (`traces.jsonl` $\rightarrow$ gated INT8 `.kasc`); library of the worker |
| `scripts/kasc_compile_worker.py` | Background worker: synthesis spec, templates, Reality Gate, shadow install |
| `scripts/kasc_synth.py`    | The four synthesis backends behind one `synthesize()` call     |
| `scripts/kasc_sandbox.py`, `scripts/kasc_wsp.py` | WSP sandbox and the helper WSP scripts build layers with |
| `scripts/verify_v0_e2e.py` | 8-scenario E2E acceptance suite (mock upstream + live release `kascd`) |
| `scripts/test_kasc_sandbox.py` | Sandbox fail-closed tests (run by `cargo test` via `tests/sandbox.rs`) |
| `tests/`                   | Live-kascd E2E: proxy, daemon CLI, lifecycle, background compiler (`tests/fixtures/mock_compiler_llm.py` is its stand-in LLM) |