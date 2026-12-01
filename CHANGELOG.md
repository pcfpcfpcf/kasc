# Changelog

Newest first. Versions follow the `version` in Cargo.toml.

## Unreleased (v1.0.0 in progress, see docs/V1_DESIGN.md)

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

### Changed (breaking)
- Routing is route-scoped: a module only sees requests whose `route_key` equals its own (or every request with `scope: "global"`). A request on a route with no active module is now `MISS` (`no module for this route`) instead of being tried against every module on Stage 1. The `route_key: "MULTI_TASK"` sentinel is removed; use `scope: "global"`.
- `kascd serve` takes `--home DIR` and `--upstream URL` instead of `--modules-dir`, `--trace-log` and `--upstream-url`; module and trace paths come from the state directory.

## v0.1.0 (2026-12-01)

V0 runtime: proxy with 3-stage router, pooled ONNX embedder, trace observer, `inspect`, `bench`, and the analytical trace compiler `scripts/kasc_build.py`.
