# Changelog

Newest first. Versions follow the `version` in Cargo.toml.

## Unreleased (v1.0.0 in progress, see docs/V1_DESIGN.md)

### Added
- Daemon CLI: `kascd start`, `stop`, `status`, `logs`, `reload`, `modules`.
- State directory `$KASC_HOME` (default `~/.kasc`) with `config.toml`, `modules/`, `archive/`, `traces.jsonl`, `kascd.pid`, `kascd.log`.
- Automatic discovery of `libonnxruntime` and the cached `BAAI/bge-base-en-v1.5` snapshot; no `ORT_DYLIB_PATH` or `--embedder-dir` needed.
- `GET /v1/modules`; `/health` reports `pid`; `/v1/stats` adds `uptime_s`, `upstream`, `modules_by_mode`, `canary_rate`, `compile_enabled`.
- SIGTERM shuts down gracefully and flushes the trace queue.

### Changed (breaking)
- `kascd serve` takes `--home DIR` and `--upstream URL` instead of `--modules-dir`, `--trace-log` and `--upstream-url`; module and trace paths come from the state directory.

## v0.1.0 (2026-12-01)

V0 runtime: proxy with 3-stage router, pooled ONNX embedder, trace observer, `inspect`, `bench`, and the analytical trace compiler `scripts/kasc_build.py`.
