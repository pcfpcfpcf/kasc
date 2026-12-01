# kascd log

Decisions for the root `kascd` crate, newest first. Research decisions live in research/RESEARCH_LOG.md.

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
