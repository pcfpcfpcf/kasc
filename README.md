<div align="center">

# `kascd`

**Knowledge as Compilation — a JIT compiler for weights.**

*Never pay twice for verified work.*

![status](https://img.shields.io/badge/status-V0-orange)
![lang](https://img.shields.io/badge/runtime-Rust-b7410e)
![backend](https://img.shields.io/badge/backend-ONNX_Runtime_1.23.2-blue)

</div>

`kascd` is a proxy that sits in front of an LLM endpoint (Anthropic `/v1/messages`, OpenAI `/v1/chat/completions`).
Requests a mounted `.kasc` module can answer with confidence are answered **locally in microseconds**.
Everything else streams to the upstream untouched and is traced, so recurring traffic can be compiled into new modules.

| Outcome     | Meaning                                  | Upstream call |
|-------------|------------------------------------------|:-------------:|
| **HIT**     | A module answered with confidence        | no            |
| **MISS**    | No module applies                        | yes, traced   |
| **ABSTAIN** | A module looked and declined             | yes, traced   |

### What it saves

A HIT makes **no upstream call**: zero tokens billed, and the reply usage reports 0. So the saving on a route is its **HIT rate × its upstream spend**. Compiling a module costs no API tokens either, because the V0 compiler uses no LLM.

| Measured on                                   | Answered locally | Accuracy / agreement | Latency                     |
|-----------------------------------------------|:----------------:|:--------------------:|-----------------------------|
| Ticket triage, 500 held-out tickets           | **85%** (15% abstain) | 93.4%           | reflex p50 8.6 µs, embedder p50 ~24 ms |
| V0 acceptance run ¹                           | 6 / 6 ridge held-out | 100%             | cold-start route: HIT ~20 ms vs MISS 407 ms |

On a recurring classification or triage route at that coverage, roughly **85% of the route's API spend** goes away. Open-ended traffic never HITs and costs exactly what it did before. These are research and acceptance-test numbers, not a production bill. Sources: [`research/RESEARCH_LOG.md`](research/RESEARCH_LOG.md), [`docs/LOG.md`](docs/LOG.md).

<sub>¹ Mock upstream with 200 ms think time; the ridge held-out set is 6 requests, so treat it as thin evidence.</sub>

<p align="center">
  <img src="docs/SYSTEM_DIAGRAM.png" alt="kascd system diagram: router, reflex backend, async compiler and upstream LLM" width="100%">
</p>

**More:** [why](docs/GENERAL_DIRECTION.md) · [artifact contract](docs/KASC_FORMAT.md) · [decisions](docs/LOG.md) · [research](research/RESEARCH_LOG.md)

## Setup

```sh
scripts/setup.sh
```

`scripts/setup.sh` is idempotent and does, in order:

1. checks `cargo`, `python3`, `curl` and `unzip`;
2. pip-installs `numpy safetensors onnxruntime tokenizers huggingface_hub` if any is missing;
3. fetches the pinned ONNX Runtime 1.23.2 into `vendor/onnxruntime/`;
4. downloads the `BAAI/bge-base-en-v1.5` embedder (`tokenizer.json`, `onnx/model.onnx`) into the Hugging Face cache;
5. runs `cargo build --release`;
6. compiles `research/*.kasc` and `eval_inputs.bin` (~70 s, first run only).

Use a virtualenv if you don't want the packages installed system-wide.

It ends by printing the exports and `serve` command for your machine, including the `$BGE` snapshot path.

## Build & test

```sh
cargo build --release
cargo test                         # unit tests + tests/e2e_proxy.rs (live kascd, mock upstream)
python3 scripts/verify_v0_e2e.py   # 8-scenario V0 acceptance run; exits 1 on any failure
```

The e2e test finds the embedder in `~/.cache/huggingface` or `$KASC_EMBEDDER_DIR`.
`cargo run/test` read `ORT_DYLIB_PATH` from `.cargo/config.toml`; set it yourself for the bare binary.

## Quickstart

```sh
export ORT_DYLIB_PATH=$PWD/vendor/onnxruntime/libonnxruntime.so
BGE=<bge snapshot dir>
mkdir -p modules && cp research/ticket_triage.int8.kasc modules/
```

**1 · Serve**, then point Claude Code (or any SDK's `base_url`) at it:

```sh
target/release/kascd serve --listen 127.0.0.1:8080 --modules-dir ./modules \
    --upstream-url https://api.anthropic.com --embedder-dir $BGE --trace-log ./traces.jsonl
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 claude
```

**2 · See a HIT** (`X-Kasc-Status: HIT`, `X-Kasc-Stage: 0`, no upstream call):

```sh
curl -si http://127.0.0.1:8080/v1/messages -H 'content-type: application/json' \
    -H 'x-kasc-meta: {"plan":"ENTERPRISE","open_incidents":1,"sla_breach_mins":13}' \
    -d '{"model":"any","max_tokens":16,"system":"Triage the support ticket under the SLA policy. Reply with exactly one label: P0_PAGE, P1_URGENT, P2_NORMAL or SPAM_CLOSE.","messages":[{"role":"user","content":"hello, the slack integration stopped posting notifications our ops team is losing hours to this"}]}'
```

**3 · Compile** traced MISS/ABSTAIN traffic into a module and hot-mount it:

```sh
python3 scripts/kasc_build.py --traces ./traces.jsonl --route-key auto --out-dir ./modules \
    --embedder-dir $BGE --reload-url http://127.0.0.1:8080/v1/reload
```

**4 · Inspect** what was built and check parity and latency:

```sh
target/release/kascd inspect modules/rk-<key>.int8.kasc
target/release/kascd bench research/ticket_triage.int8.kasc research/eval_inputs.bin
```

**Roll back** with `rm modules/rk-<key>.int8.kasc && curl -X POST http://127.0.0.1:8080/v1/reload`.

## Trace log

Every MISS/ABSTAIN is appended to `--trace-log` *after* the reply has streamed. Each record holds the `route_key`, system prompt, user text, messages, upstream status and reply text (gzip/deflate undone, SSE deltas reassembled). On traced requests `kascd` drops codings it cannot decode (`br`, `zstd`) from `Accept-Encoding`; nothing else changes. Fields: [`docs/KASC_FORMAT.md`](docs/KASC_FORMAT.md#trace-log).

## Compiler

`scripts/kasc_build.py` is the V0 analytical trace compiler: **no backprop, no LLM.** For one `route_key` (`auto` = newest without a module) it picks a regime:

| Regime           | When                                                        | How                                                                                                         |
|------------------|-------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------|
| `cold_prototype` | < 16 traces                                                 | One column per traced request; answers only near-verbatim repeats (cosine ≥ 0.95). A paraphrase (~0.90) stays upstream. |
| `ridge`          | ≥ 16 traces, ≥ 2 replies that each recur ≥ 4 times         | Closed-form ridge readout (λ by exact leave-one-out); Stage 2 gate along the route-minus-background direction. |

The INT8 artifact is read back from disk and must pass its **Reality Gate** (held-out agreement and coverage, OOD abstain recall, FP32 vs INT8 parity, Δ nLL) or nothing is written.
Exit codes: `0` built · `1` refused · `2` bad input.
Today it runs by hand, with no LLM.

**Next stage: LLM-driven Weight Space Programming (WSP) synthesis.** Weight Space Programming writes a module's weights directly instead of training them. Perception stays closed-form ridge; the LLM synthesizes the policy layers, which the Reality Gate then checks. An async background worker will run this compile-and-gate loop off the hot path, so modules appear from live traffic without a manual build.

## HTTP surface

| Endpoint                                   | Behavior                                                         |
|--------------------------------------------|------------------------------------------------------------------|
| `POST /v1/messages`, `/v1/chat/completions` | Routed. Replies carry the `X-Kasc-*` headers below.              |
| `GET /health`, `GET /v1/stats`             | Liveness and counters.                                           |
| `POST /v1/reload`                          | Re-read `--modules-dir`: add a file to mount, `rm` to unmount.   |
| any other path                             | Passed through to `--upstream-url` unchanged.                    |

Response headers: `X-Kasc-Status` (HIT\|MISS\|ABSTAIN) · `X-Kasc-Module` · `X-Kasc-Stage` (0\|1) · `X-Kasc-Latency-Us` · `X-Kasc-Reflex-Us` · `X-Kasc-Reason` (MISS/ABSTAIN).
Request header `X-Kasc-Meta: {"field": value}` supplies structured inputs a module's `input_schema` declares.

## Layout

| Path                         | Role                                                         |
|------------------------------|--------------------------------------------------------------|
| `src/main.rs`                | CLI: `serve`, `inspect`, `bench`                             |
| `src/kasc.rs`                | `.kasc` loader, dequantisation, Stage 2 gate, dense loop     |
| `src/backend.rs`             | Seam 3: `ReflexBackend` trait + `NativeCpu`                  |
| `src/embed.rs`               | Pooled ONNX Runtime embedder (CLS, L2-normalised)            |
| `src/features.rs`            | Request → module input vector, per `kasc.abi.input_schema`   |
| `src/router.rs`              | Stage 0 fast lane, Stage 1 centroid recall, Stage 2 verdicts |
| `src/protocol.rs`            | Anthropic / OpenAI parsing and JSON / SSE rendering          |
| `src/proxy.rs`               | Seams 1 + 2: axum server, upstream streaming, stats, reload  |
| `src/trace.rs`               | Non-blocking JSONL trace observer                            |
| `src/bench.rs`               | Parity + latency check against a `KASCEVAL` file             |
| `src/inspect.rs`             | Human-readable dump of one artifact                          |
| `scripts/kasc_build.py`      | `traces.jsonl` → one gated INT8 `.kasc` per `route_key`      |
| `scripts/verify_v0_e2e.py`   | V0 acceptance run: mock upstream + live release `kascd`      |
