# Changelog

Newest first. Versions follow the `version` in Cargo.toml.

## Unreleased (branch `v2`)

### Added
- macOS: ONNX Runtime fetched per platform (Linux x86_64 and aarch64, macOS arm64 and x86_64), `libonnxruntime.dylib` discovery, and a `sandbox-exec` backend for the WSP sandbox with the same fail-closed tests.
- `requirements.txt`, pinned for Python 3.10–3.13. `scripts/setup.sh` creates `.venv` and installs it.
- `experiments/`: the offline v2 bench (pinned public datasets, an embedding cache, closed-form ridge pinned to the compiler's, Clopper–Pearson and Learn-then-Test certification) experiments R1 (router and structure), G1a (the lambda rule for the compiler's ridge heads), R1b (confirming the confidence-aware router on unseen data) G2 (abstention: gate, learned ABSTAIN column, router) and G2b (recompiling on the traffic a module sees in service), with the D2 guardrail dataset (docs/V2_PROPOSAL.md section 7).

### Changed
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
