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
| **MISS**    | No mounted module matches the request schema or route            | Yes (traced)  |
| **ABSTAIN** | Module evaluated the request and declined (OOD or low margin)    | Yes (traced)  |

## Economics & Benchmarks

A `HIT` eliminates the upstream round-trip entirely: zero tokens billed (`usage: 0`) and single-digit microsecond reflex execution. Cost reduction on any given route scales directly with its local hit rate. Compilation in `v0.1.0` is purely analytical and consumes zero API tokens.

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

Upon completion, the script prints the exact environment exports and `kascd serve` invocation for your host, including the resolved `$BGE` snapshot path.

## Build & Verification

```sh
cargo build --release
cargo test                         # Unit tests + tests/e2e_proxy.rs (live kascd against mock upstream)
python3 scripts/verify_v0_e2e.py   # 8-scenario E2E acceptance suite (non-zero exit on any failure)
```

The integration suite resolves the embedder from `~/.cache/huggingface` or `$KASC_EMBEDDER_DIR`.
`cargo run` and `cargo test` inherit `ORT_DYLIB_PATH` from `.cargo/config.toml`; export it explicitly when invoking the compiled binary directly.

## Quickstart

```sh
export ORT_DYLIB_PATH=$PWD/vendor/onnxruntime/libonnxruntime.so
BGE=<bge-snapshot-dir>
mkdir -p modules && cp research/ticket_triage.int8.kasc modules/
```

**1. Start the proxy** and point Claude Code (or any Anthropic/OpenAI SDK) at `127.0.0.1:8080`:

```sh
target/release/kascd serve --listen 127.0.0.1:8080 --modules-dir ./modules \
    --upstream-url [https://api.anthropic.com](https://api.anthropic.com) --embedder-dir $BGE --trace-log ./traces.jsonl

ANTHROPIC_BASE_URL=[http://127.0.0.1:8080](http://127.0.0.1:8080) claude
```

**2. Verify a local HIT** (`X-Kasc-Status: HIT`, `X-Kasc-Stage: 0`, zero upstream calls):

```sh
curl -si [http://127.0.0.1:8080/v1/messages](http://127.0.0.1:8080/v1/messages) -H 'content-type: application/json' \
    -H 'x-kasc-meta: {"plan":"ENTERPRISE","open_incidents":1,"sla_breach_mins":13}' \
    -d '{"model":"any","max_tokens":16,"system":"Triage the support ticket under the SLA policy. Reply with exactly one label: P0_PAGE, P1_URGENT, P2_NORMAL or SPAM_CLOSE.","messages":[{"role":"user","content":"hello, the slack integration stopped posting notifications our ops team is losing hours to this"}]}'
```

**3. Compile logged traces** into a gated `.kasc` artifact and hot-mount it:

```sh
python3 scripts/kasc_build.py --traces ./traces.jsonl --route-key auto --out-dir ./modules \
    --embedder-dir $BGE --reload-url [http://127.0.0.1:8080/v1/reload](http://127.0.0.1:8080/v1/reload)
```

**4. Inspect artifacts and verify parity/latency:**

```sh
target/release/kascd inspect modules/rk-<key>.int8.kasc
target/release/kascd bench research/ticket_triage.int8.kasc research/eval_inputs.bin
```

**Rollback** is atomic and $O(1)$: `rm modules/rk-<key>.int8.kasc && curl -X POST http://127.0.0.1:8080/v1/reload`.

## Trace Capture

Every `MISS` and `ABSTAIN` is appended to `--trace-log` asynchronously after the upstream response completes. Each JSONL record captures `route_key`, system prompt, user text, message history, upstream HTTP status, and reassembled reply text (with `gzip`/`deflate` decompressed and SSE deltas reconstructed off the hot path). On traced requests, `kascd` narrows `Accept-Encoding` to decodable encodings (`gzip, deflate`); all other headers and payloads pass through unmodified. Schema reference: [`docs/KASC_FORMAT.md`](docs/KASC_FORMAT.md#trace-log).

## Trace Compiler (`v0.1.0`)

`scripts/kasc_build.py` implements the `v0.1.0` analytical trace compiler (**zero backpropagation, zero LLM calls**). For a target `route_key` (`auto` selects the most recent uncompiled route), it selects a compilation regime:

| Regime           | Trigger Condition                                      | Synthesis Method                                                                                                  |
|------------------|--------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------|
| `cold_prototype` | `< 16` traces                                          | Single-prototype projection; fires only on near-verbatim matches (cosine $\ge 0.95$). Paraphrases remain upstream. |
| `ridge`          | $\ge 16$ traces, $\ge 2$ replies recurring $\ge 4$ times | Closed-form Ridge readout ($\lambda$ via exact LOO); Stage 2 OOD gate calibrated along route-minus-background axis. |

Every candidate per-channel INT8 `.kasc` binary is reloaded from disk and verified against the **Reality Gate** (held-out agreement and coverage, OOD abstention recall, FP32/INT8 parity, and calibration $\Delta\text{nLL}$). Artifacts failing any gate are rejected and never written.

Exit codes: `0` compiled · `1` rejected by Reality Gate · `2` invalid input.

**Roadmap:** Next releases introduce **LLM-driven Weight Space Programming (WSP)**—pairing closed-form perception readouts with LLM-synthesized policy layers verified by the same Reality Gate—and an **async background daemon** that executes the observe-compile-gate-mount loop automatically off the hot path.

## HTTP Surface

| Endpoint                                       | Behavior                                                        |
|------------------------------------------------|-----------------------------------------------------------------|
| `POST /v1/messages`, `/v1/chat/completions`    | Routed inference endpoints. Responses include `X-Kasc-*` headers. |
| `GET /health`, `GET /v1/stats`                 | Liveness probe and runtime telemetry counters.                  |
| `POST /v1/reload`                              | Atomic hot-reload of `--modules-dir` (add to mount, `rm` to unmount). |
| All other paths                                | Proxied to `--upstream-url` unmodified.                         |

* **Response headers:** `X-Kasc-Status` (`HIT|MISS|ABSTAIN`) · `X-Kasc-Module` · `X-Kasc-Stage` (`0|1`) · `X-Kasc-Latency-Us` · `X-Kasc-Reflex-Us` · `X-Kasc-Reason` (on `MISS`/`ABSTAIN`).
* **Request headers:** `X-Kasc-Meta: {"field": value}` supplies structured metadata declared by a module's `kasc.abi.input_schema`.

## Repository Layout

| Path                       | Responsibility                                                 |
|----------------------------|----------------------------------------------------------------|
| `src/main.rs`              | CLI entrypoint (`serve`, `inspect`, `bench`)                   |
| `src/kasc.rs`              | `.kasc` loader, per-channel INT8 dequantization, Stage 2 gate, dense loop |
| `src/backend.rs`           | Seam 3: `ReflexBackend` trait and `NativeCpu` implementation   |
| `src/embed.rs`             | Pooled ONNX Runtime ingress embedder (CLS, L2-normalized)      |
| `src/features.rs`          | Request-to-tensor projection per `kasc.abi.input_schema`       |
| `src/router.rs`            | Stage 0 fast lane, Stage 1 centroid recall, Stage 2 verdicts   |
| `src/protocol.rs`          | Anthropic/OpenAI protocol parsing and JSON/SSE serialization   |
| `src/proxy.rs`             | Seams 1 & 2: `axum` HTTP server, upstream streaming, stats, reload |
| `src/trace.rs`             | Non-blocking JSONL trace observer                              |
| `src/bench.rs`             | Parity and microsecond latency benchmark (`KASCEVAL`)          |
| `src/inspect.rs`           | Artifact metadata and tensor inspection                        |
| `scripts/kasc_build.py`    | Analytical trace compiler (`traces.jsonl` $\rightarrow$ gated INT8 `.kasc`) |
| `scripts/verify_v0_e2e.py` | 8-scenario E2E acceptance suite (mock upstream + live release `kascd`) |