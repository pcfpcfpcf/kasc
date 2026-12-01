# kascd log

Decisions for the root `kascd` crate, newest first. Research decisions live in research/RESEARCH_LOG.md.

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
