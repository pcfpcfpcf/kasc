# kascd log

Decisions for the root `kascd` crate, newest first. Research decisions live in research/RESEARCH_LOG.md.

## 2026-12-01: v1 Wave 1B, route isolation and module lifecycle

docs/V1_DESIGN.md sections 4 and 5: route-scoped Stage 1, shadow/active modes, promotion and archive from evidence, canaries, `X-Kasc-Id`/`X-Kasc-Outcome`. Approved with one condition, met: `/v1/reload` keeps each module's `state.json` counters and promotions.

**Verified**
- `tests/e2e_lifecycle.rs`, live kascd and the research triage module:
  - *Shadow promotion*: a sidecar makes the module shadow. 25 requests go upstream as MISS and agree, then it is promoted (`25/25`, sidecar written at once). The next request is a HIT at stage 0 with 0 upstream calls. After `/v1/reload` it is still active with `hits` 1 and `shadow.n` 25. After SIGTERM and a fresh `serve` on the same home it is still active with `hits` 2.
  - *Canary auto-unmount*: canary rate 1 against an upstream that always disagrees. It is archived after 20-odd HITs with receipt reason `canary agreement 0/20`, every canary carried the client's `x-api-key`, and the route is MISS afterwards.
  - *Outcome*: one `pass`, one `fail`, and the same id sent again (counted once) leave the module mounted. A second `fail` on the same input archives it.
- `tests/e2e_proxy.rs` gains Case F, the same in-domain ticket under another system prompt: MISS `no module for this route`, 0 µs embedding, upstream answered.
- `verify_v0_e2e.py` 8/8. Scenario 1 now checks the isolation MISS, and scenario 4's 30 training requests are all MISS (they were ABSTAIN in V0 because another route's module looked at them).
- 49 unit tests, covering every decision boundary (25 vs 24 observations, exactly 99%, exactly 95%, exactly 97%, a window sliding past old failures), sidecar round trip, stale-sha discard, orphan cleanup and archive receipts. Plus 6 integration tests. fmt and clippy `-D warnings` are clean.

**Decisions**
- *The registry holds modules and modes, and lifecycle.rs holds the evidence.*
  - Modules are now `Arc`. Promotion and archive build a new registry from the current one with `remount(modes)`: pointer copies, no disk reads. Reload still reads the directory.
  - A tokio mutex serialises reload, promote and archive, so two swaps never interleave.
- *Shadow answers ride on the trace record* (`#[serde(skip)]`, so the trace format is unchanged). A hook in the trace writer compares them once the reply is reassembled, still off the hot path.
  - Only a complete, untruncated 2xx reply counts.
  - A record dropped from a full trace queue loses its observation. That is the same bound the trace log already has.
- *Sidecar writes are batched*: changed tallies are written at most once a second, a promotion is written before it takes effect, and shutdown writes everything. The design said "after each change", but a write per HIT would put disk I/O on every answer for counters that tolerate a second of loss on a crash.
- *`hits` and `abstains` move into the sidecar*. They were RAM-only in 1A, and keeping counters was the condition on this wave.
- *A canary sends `Accept-Encoding: identity`* and reads at most 1 MiB, so it never needs a decoder. Every other header is the client's.
  - At most 8 canaries run at once. A HIT sampled while all 8 are busy gets none, and `canaries_skipped` counts it.
  - Canaries are not traced: they are kascd's own requests, not client traffic.
- *`X-Kasc-Outcome` is read on every request*, chat or pass-through, so a client can report on any later call, including `count_tokens`.
- *Orphan sidecars are deleted on reload*, which keeps `modules/` bounded. Removing a module and copying the same bytes back therefore starts it fresh.
- *With a mounted module but none active on the route*, the MISS reason is `no module for this route`, the same text as an empty route, because the client sees the same behaviour. A shadow module on that route still observes.

**Consequences worth knowing**
- *Early misses archive a shadow module fast.* The spec's `n >= 15 && < 95%` means one disagreement in the first 19 observations archives it (14/15 = 93%). Two misses archive it up to n = 39.
- *A critical miss is permanent for a shadow module*: `critical == 0` is over all observations since mount, so that module can only be archived or replaced.

**Not done**
- The `tool_result` failure signal (design section 5): no template emits tool calls yet.
- Nothing produces shadow modules yet. `kasc_build.py` writes no `mode`, so its output mounts active. The Wave 2 compiler writes `"mode": "shadow"`.

## 2026-12-01: v1 Wave 1A, daemon and state directory

Design: docs/V1_DESIGN.md (approved with conditions: spawn before any tokio/ort init; `scope` defaults to `route`; reload keeps `state.json` evidence). This entry covers Wave 1A only: `kascd start/stop/status/logs/reload/modules`, `$KASC_HOME`, `config.toml`, discovery of ONNX Runtime and the embedder.

**Verified**
- `tests/e2e_daemon.rs`: `start` with `ORT_DYLIB_PATH` removed finds `vendor/onnxruntime` above the executable and the bge snapshot in the HF cache; saves `--upstream`; `status`; second `start` refused; `reload` + `modules` table; `logs -n 3`; `stop` exits the process, removes the pid file and leaves the upstream request's trace on disk; a dead pid in `kascd.pid` is reclaimed by `status`.
- Release binary started from another directory with no exports: same result.
- `verify_v0_e2e.py` 8/8 on `--home`; fmt, clippy `-D warnings`, 32 unit + 3 integration tests pass.

**Decisions**
- *The daemon writes its own pid file* after binding, not `start` as the spec words it. Only the child knows the address it really bound, and a pid file written by the process it names cannot go stale between spawn and write. `start` waits until the pid file names its child *and* `/health` answers with that pid.
- *A pid is verified, not just alive*: `kill(pid, 0)` plus `/health` returning the same pid. A recycled pid owned by another program is treated as stale and never signalled.
- *The CLI never starts an async runtime.* `start` spawns `serve --daemonized` (fork+exec via `Command`, `setsid` in `pre_exec`) and polls with a small std HTTP client; `stop`, `status`, `reload` and `modules` use the same client. ONNX Runtime loads only inside `serve`, before its tokio runtime, and the listener binds after the embedder is warm, so the first `/health` answer means ready.
- *Discovery resolves in `start`*, so a missing library or model is reported on the terminal, then passes absolute paths to the child (`ORT_DYLIB_PATH`, `--embedder-dir`); the child also works when started by hand.
- *`toml` crate for config.toml* (a hand parser would get string escapes wrong); `libc` for `setsid` and `kill` (already in the lock file). Unknown config keys are errors, so a typo never falls back to a default silently.
- *`serve` flags changed* (`--home`, `--upstream`); v0.1.0's `--modules-dir`, `--trace-log`, `--upstream-url` are removed rather than aliased (STYLE: delete rather than deprecate). Recorded in CHANGELOG.md.
- *Shutdown drain*: the trace writer gets a stop signal, closes its channel and writes everything already queued; records offered after that count as dropped.

**Not done in 1A**
- `modules_by_mode.shadow` is always 0 and `canary_agreement` is null until Wave 1B adds modes; `canary_rate` and `compile_enabled` are stored and reported, but nothing acts on them yet.
- Per-module hit/abstain counts are in RAM and reset on restart (1B moves evidence into `state.json`).

## 2026-12-01: V0 trace compiler and acceptance run

`scripts/kasc_build.py` is the V0 analytical trace compiler: traces.jsonl in, one gated INT8 `.kasc` per `route_key` out, no backprop and no LLM. LLM-driven WSP synthesis and the async background compiler worker go on top of it next; today it runs by hand (`--reload-url` mounts the result). `scripts/verify_v0_e2e.py` drives the whole loop against a live release kascd.

**Verified** (`verify_v0_e2e.py`, mock upstream with 200 ms think): 8/8.
- Cold start: MISS 407 ms -> build (1 trace, `cold_prototype`, 9954 B) -> reload -> HIT at stage 0, ~20 ms, 0 upstream calls, the exact upstream text.
- Ridge: 30 traces, 3 replies -> 11706 B. 6/6 held-out HITs. Reality Gate: held-out agreement and coverage 1.0, OOD abstain 1.0 (28 probes), INT8 parity 1.0, delta nLL 0.0002.
- `rm` + reload gives MISS. `/v1/stats` matches the client's tally, with `trace_dropped` 0. `bench` 700/700. fmt, clippy `-D warnings`, test and release build all clean.

**Decisions**
- *Two regimes, picked from the traces*:
  - *ridge* needs >= 16 traces over >= 2 replies that each recur >= 4 times. Otherwise *cold_prototype*, up to 15 distinct requests. Otherwise the build refuses.
  - Cold answers only at cosine >= 0.95 to a traced request. On bge-base a real paraphrase scores ~0.90, but the same question with one word flipped ("opened" vs "unopened", a different answer) scores 0.93, so no threshold separates paraphrases from near misses. Cold therefore answers near-verbatim repeats only: the lowercased, unpunctuated repeat (0.98) HITs; a true paraphrase goes upstream, and ridge generalises once enough traces exist. This is narrower than "a paraphrase also HITs" in the V0 brief; the verify script labels the line as what it is.
- *Ship what was gated*. Ridge trains on a stratified 75% split (seed 0) and ships that model, not a refit on all traces, so the held-out numbers describe the artifact. The candidate is written, read back as kascd reads it, gated, then promoted by rename; a refusal writes nothing and the route stays upstream.
- *Stage 2 gate along route minus background*.
  - The first acceptance run refused its own ridge module: OOD abstain 0.9286 (2 of 28 probes answered) against >= 0.95.
  - Cause: bge-base puts any two English prompts at cosine ~0.5, so raw cosine to a centroid of three intents overlapped OOD. In-domain training scored 0.62-0.86, OOD up to 0.68, and tau (2nd LOO percentile) was 0.60.
  - The gate now scores along `unit(mean(train) - mean(BACKGROUND_TEXTS))`, with 24 fixed generic prompts disjoint from the OOD probes. tau is still the 2nd percentile of leave-one-out training scores; the probes play no part in fitting it.
  - Same traces: in-domain min 0.26 (held-out 0.32), OOD max 0.21, tau 0.215, 0/28 through. The 0.95 threshold was not touched.
  - Thin spot: "Convert 72 degrees Fahrenheit to Celsius" scores 0.207 against a thermostat route, 0.008 under tau.
  - Cold keeps the plain centroid gate, because its 0.95 columns are the real guard. kascd needs no change; `u` was always its own tensor.
- *OOD probes* are 24 generic prompts plus the user texts of every other `route_key` in the log.

**Not done / risks**
- Stage 1 considers every mounted module regardless of `route_key`. In the acceptance run the ridge traces came back ABSTAIN, not MISS, because the scenario-3 module looked at them and declined. A module could equally *answer* another system prompt's request through Stage 1 if its gate and margin pass. Not fixed in V0.
- Small numbers: the ridge held-out set is 6 requests, and lambda landed on the grid floor (1e-3) with 24 training points. The gates passed, but they are thin evidence.
- The spec names `README.md`; the file stays `README`.

## 2026-12-01: Readable traces from live traffic

Live Claude Code traffic produced `upstream_response: null` on every trace: the client asks for gzip, and kascd captured the compressed bytes.

**Decisions**
- *Decode in the trace writer, narrow `Accept-Encoding` only as far as needed.* The writer task undoes `gzip`/`deflate` (`flate2`, pure-Rust backend) after the response has streamed, so the client still gets the compressed bytes untouched. Stripping `Accept-Encoding` entirely would have changed what the client receives and hidden compression problems; adding `brotli` and `zstd` decoders would cost two dependencies (one of them C) for codings the APIs only use on request. So on traced requests only, kascd drops codings it cannot decode from the list (`gzip, deflate, br` -> `gzip, deflate`).
- *`upstream_response` is now the reply text*, reassembled from JSON or SSE deltas off the hot path; the decoded body moves to the new `upstream_body`. A compiler needs the answer, not SSE framing. Changing the meaning of a field breaks STYLE's "never rename" in spirit; accepted because V0 is untagged and no consumer of the old shape exists. `system` and `user_text` are added so a compiler does not re-parse each protocol.
- *Caps*: 256 KiB captured as received, 1 MiB after decoding (a small gzip capture can expand ~1000x).

## 2026-12-01: V0 runtime (Rung 1)

Promoted the Proof Gate 1 runner (`research/kasc_run_rs/`, now deleted) into the `kascd` binary: proxy, 3-stage router, pooled embedder, trace observer, `inspect` and `bench`. No background compiler and no second backend yet; `ReflexBackend` (Seam 3) and `Registry::from_modules` are where they plug in.

**Verified**
- `kascd bench research/ticket_triage.int8.kasc research/eval_inputs.bin`: 700/700 parity with Python INT8, reflex p50 ~8 us, p99 ~27 us.
- `tests/e2e_proxy.rs`: live kascd, mock upstream (300 ms think, paced SSE). Anthropic HIT (JSON and SSE) with 0 upstream calls; OOD ABSTAIN streamed byte for byte with auth headers untouched and traced; OpenAI HIT + ABSTAIN; `rm` + reload gives MISS; exact `/v1/stats`.
- End-to-end HIT latency is ~15-27 ms, almost all embedder time (bge-base on CPU); the reflex is ~13 us.

**Decisions**
- *ONNX Runtime loaded dynamically* (`ort` `load-dynamic`, API 23). `ort`'s prebuilt static library needs glibc 2.38; this host has 2.35. The library comes from the pinned PyPI wheel (`scripts/fetch_onnxruntime.sh`, sha256-checked); version 1.23.2 is what the compiler embeds with, so embeddings match. GitHub release tarballs were not reachable.
- *Route contract lives in the ABI*: the compiler now writes `route_key` and `input_schema`. Normalisation is implemented twice (Python compiler, Rust router) and pinned by a cross-language test value, rather than having one side shell out to the other.
- *MISS vs ABSTAIN*: MISS when no module can read the request (no modules, last message not plain user text, schema fields absent, unparsable body); ABSTAIN when a module evaluated it and its gate or margin declined. Both go upstream and are traced.
- *Stage order*: Stage 0 picks one module only for a unique key; otherwise every module whose schema fits is ranked by centroid cosine (top 4), and the first to answer wins.
- *Trace queue drops the newest record* when full and counts it (`trace_dropped` in `/v1/stats`), as the V0 spec asked; STYLE.md prefers dropping the oldest. tokio's mpsc cannot evict, so dropping the oldest would need a different queue.
- *Headers on MISS/ABSTAIN are forwarded untouched*, including `accept-encoding`; a compressed upstream body is passed through and traced as `upstream_response: null`. (Superseded above: traces are now decoded.)
- *Hot reload* swaps an `Arc<Registry>` under a `RwLock`; in-flight requests finish on the snapshot they started with.
- *HIT usage reports zero tokens*: no upstream tokens were spent.

**Not done / next**
- One `--upstream-url` serves both protocols.
- Rollback is manual (`rm` + `POST /v1/reload`); no outcome-driven unmount yet.
- Receipts still say `gate6: pending: kascd bench`; bench does not write results back.
