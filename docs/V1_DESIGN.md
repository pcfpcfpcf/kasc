# kascd v1.0.0 design

Status: **approved 2026-12-01** with three conditions (below, folded in). Implements the v1.0.0 production spec (daemon, isolation, shadow and canary, background compiler, benchmarks) on top of the V0 runtime described in README.md and docs/LOG.md.

**Principle:** a module earns traffic in stages (gated offline, shadowed live, canaried while active) and loses it in O(1) the moment live evidence turns against it.

## 1. Data flow

```
client ──► proxy ──► router (active set) ──► HIT ──► reply locally, X-Kasc-Id
                │                     │           └─► 2% canary: replay upstream in background, compare
                │                     └─► MISS/ABSTAIN ──► upstream (streamed) ──► trace writer
                │                                        └─► shadow verdict (computed in the same
                │                                            router pass) compared with the upstream
                │                                            reply in the trace writer
                └─► X-Kasc-Outcome on any request ──► outcome ledger
lifecycle task ◄── shadow / canary / outcome events ──► promote (sidecar) or archive (rename) + reload
compiler task ◄── tails traces.jsonl ──► python worker (sandboxed LLM spec + ridge/WSP) ──► modules/ (shadow) ──► reload
```

Everything right of the proxy's reply runs on background tasks. The hot path gains one `Option` (the shadow verdict), one RNG draw (canary) and one bounded-map insert (X-Kasc-Id).

## 2. Components

| Rust module | Job | Wave |
|---|---|---|
| `home.rs` (new) | `$KASC_HOME` layout, `config.toml` load/save, pid file, discovery of `libonnxruntime` and the bge snapshot | 1A |
| `daemon.rs` (new) | CLI client side: `start` (spawn + wait for `/health`), `stop`, `status`, `logs`, `reload`, `modules` | 1A |
| `lifecycle.rs` (new) | Per-module mode and evidence (shadow tallies, canary window, outcome fails); pure decision functions `judge_shadow`, `judge_canary`, `judge_outcomes`; promote / archive actions | 1B |
| `outcome.rs` (new) | Bounded ledger X-Kasc-Id → (module, input fingerprint); `X-Kasc-Outcome` parsing | 1B |
| `router.rs` | Route-scoped candidates; separate active and shadow sets | 1B |
| `proxy.rs` | Shadow path, canary sampling, outcome header, `/v1/modules`, SIGTERM shutdown with trace drain | 1A/1B |
| `trace.rs` | Carries the shadow verdict to the comparison point; `close()` drains the queue | 1B |
| `compiler.rs` (new) | Trace tailer (byte offset), per-route buckets, triggers, worker subprocess, backoff | 2 |

Python: `scripts/kasc_build.py` becomes the shared library (embedding, ridge, quantise, Reality Gate, writer) so its logic exists once; `scripts/kasc_compile_worker.py` (new) is the daemon's entry point; `scripts/kasc_sandbox.py` (new) runs LLM-written WSP scripts; `benchmarks/` (new) for Wave 3.

## 3. State directory and config

`$KASC_HOME` (default `~/.kasc`) is created on first use: `config.toml`, `modules/`, `archive/`, `traces.jsonl`, `kascd.pid`, `kascd.log` (and `compile/`, which holds the worker's job file while it runs).

`config.toml` (flat, `toml` crate; precedence: CLI flag > config.toml > built-in default):

```toml
listen = "127.0.0.1:8080"
upstream_url = "https://api.anthropic.com"
embedder_dir = ""            # empty: auto-discover
canary_rate = 0.02
compile_enabled = true

[compiler]
backend = "analytic"         # analytic | openai_compat | anthropic_api | command
python = "python3"           # the worker's interpreter (needs numpy, safetensors, onnxruntime, tokenizers)
url = ""                     # openai_compat, anthropic_api
model = ""                   # openai_compat, anthropic_api
api_key_env = ""             # openai_compat (anthropic_api always reads KASC_COMPILER_API_KEY)
argv = []                    # command, e.g. ["claude", "-p", "--tools", ""]
timeout_s = 180
```

`kascd.pid` is JSON: `{"pid": 4242, "listen": "127.0.0.1:8080", "started_at": "<rfc3339>"}`. A pid whose `kill(pid, 0)` fails is stale and is reclaimed by `start` and `status`.

**Discovery** (resolved by `start` before spawning, so errors land on the terminal):
- ONNX Runtime: `$ORT_DYLIB_PATH`, `./vendor/onnxruntime/`, `<exe>/../../vendor/onnxruntime/` (a `target/release` build), `$KASC_HOME/lib/`, then the system loader. The error lists every path tried.
- Embedder: `config.embedder_dir`, `$KASC_EMBEDDER_DIR`, then `$HF_HOME/hub` or `~/.cache/huggingface/hub/models--BAAI--bge-base-en-v1.5/snapshots/*` holding `tokenizer.json` and `onnx/model.onnx` (newest first).

**Daemonising:** `start` never creates a tokio runtime or loads ONNX Runtime before it spawns: it resolves paths with plain std code, then runs `current_exe() serve --daemonized` through `Command` with `setsid` in `pre_exec` (via `libc`, already in the lock file) and stdio to `kascd.log`. Only after the child is spawned does `start` build a current-thread runtime to poll `/health`. No fork without exec, and no fork after either runtime exists. `serve` binds its listener only after the embedder pool is warm, so the first `200` from `/health` means ready. `start` polls it (and `try_wait`s the child, printing the log tail if it died), then writes `kascd.pid`.

**Shutdown:** SIGTERM or Ctrl-C → axum graceful shutdown → compiler task kills its worker child → trace queue closed and drained to disk → exit. `stop` sends SIGTERM, waits up to 10 s for exit, removes `kascd.pid`.

**Breaking CLI change:** `serve --upstream-url --modules-dir --trace-log` become `serve [--home DIR] [--upstream URL] ...`; paths derive from the home. `verify_v0_e2e.py` and `tests/e2e_proxy.rs` move to a temp `--home`. Noted in a new CHANGELOG.md.

## 4. Routing, modes and isolation

**`kasc.abi` additions** (format stays `kasc/0`; both optional, so V0 files still load):
- `scope`: `"route"` or `"global"`; absent (every v0.1.0 file) means `"route"`. Replaces the V0 `route_key: "MULTI_TASK"` sentinel, which is deleted.
- `mode`: the mode the artifact is *born* in. The compiler writes `"shadow"`; a hand-copied V0 file without it is `active`.

**Mode and evidence live beside the artifact:** `modules/<name>.state.json` = `{"mode": "active", "since": "...", "reason": "promoted: 25/25 shadow agreement", "artifact_sha256": "...", "shadow": {...}, "canary": {...}, "outcomes": {...}}` overrides `abi.mode`. The `.kasc` bytes and the hash in its receipt never change. (STYLE: metadata wraps the object, never lives inside it.)

**Reload and restart keep evidence.** The lifecycle store is keyed by module name and lives outside the registry, so `/v1/reload` swaps the registry without touching it: modules still present keep their mode and tallies, new ones load their sidecar (or start fresh), removed ones are dropped from RAM. The background lifecycle task rewrites the sidecar (write + rename) after each change, so a restart resumes where it stopped. A sidecar whose `artifact_sha256` differs from the file on disk belongs to an older build and is discarded.

**Candidate set for a request:** active modules with `route_key == request.route_key` plus active modules with `scope == "global"`. None → `MISS ("no module for this route")` before any embedding. Exactly one route match and no globals → Stage 0 (fast lane). Otherwise Stage 1 ranks the candidates by centroid cosine, top 4, as today.

**Shadow set:** the same rule over shadow modules, evaluated in the same router pass only when the active set did not HIT (an active HIT has no upstream reply to compare with). Cost: the reflex (µs); the embedding is shared.

## 5. Evidence and decisions

All thresholds are named constants in `lifecycle.rs`; decisions are pure functions of a tally, unit-tested at each boundary.

**Agreement** = the reflex's answer equals the upstream reply text after trimming whitespace. A reflex that abstains in shadow is not an observation (it would have passed upstream anyway). **Critical error** = a disagreement where the upstream reply is in the module's `abi.critical_outputs` (new optional list, e.g. `["P0_PAGE"]`; empty means none are critical).

| Evidence | Window | Decision |
|---|---|---|
| Shadow observations | all since mount | `n >= 25 && agree >= 0.99 && critical == 0` → promote; `n >= 15 && agree < 0.95` → archive |
| Canary (active HITs × `canary_rate`) | last 100 | `n >= 20 && agree < 0.97` → archive |
| `X-Kasc-Outcome: fail` | per input fingerprint | 2 fails on the same fingerprint → archive |

**Canary:** the HIT is returned at once; a background task replays the original body and headers upstream (the client's own credentials, so on a Claude subscription a canary spends the same usage as one normal request; `canary_rate = 0` turns canaries off) and reads the reply with the existing `protocol::reply_text`. Sampling uses a splitmix64 generator seeded from the clock, injectable for tests (`--canary-rate 1.0` in tests).

**Outcome header:** every HIT carries `X-Kasc-Id` (the response id already generated in `protocol::render`). A later request carrying `X-Kasc-Outcome: fail; id=<X-Kasc-Id>` (or `pass`) is recorded; the ledger holds the last 65,536 ids (oldest dropped). Fingerprint = sha256 of the module's input text and field columns.

**`tool_result` signal:** deferred. No template emits tool calls, so a reflex answer is never followed by a `tool_result`; the detector ships with the first tool-calling template. Logged as not done.

**Archive** = rename `modules/<name>.kasc` to `archive/<name>.<utc>.kasc`, write `archive/<name>.<utc>.receipt.json` (`reason`, tallies, `route_key`, artifact sha256), remove the sidecar, reload. Rename + registry swap is the O(1) unmount; in-flight requests finish on their snapshot.

## 6. Background compiler (Wave 2)

**Rust (`compiler.rs`):** a scheduler on a monotonic interval (2 s; shrunk in tests) reads new bytes of `traces.jsonl` from its saved offset and keeps per-route buckets of compilable traces (MISS/ABSTAIN, upstream 200, user text and reply present), capped at 512 per route and 256 routes, oldest dropped. A route is due when no mounted or compiling module owns it, it is outside backoff, and:
- *cold fast path:* one user text (case and whitespace folded) seen ≥ 3 times, always with the same reply; or
- *full path:* ≥ 20 traces with ≥ 2 replies that each recur ≥ 4 times (the worker's ridge minimum).

One worker runs at a time (`python3 -E scripts/kasc_compile_worker.py --job $KASC_HOME/compile/<name>.job.json`, 300 s timeout, its whole process group killed on timeout or shutdown). As built, `-E` replaces `-I`: `-I` also hides user-site packages, where numpy and onnxruntime usually live; the untrusted WSP script itself runs `-I -S`. Every archive of the route's module, whatever its reason, also drops the bucket's traces (they taught the archived hypothesis). Exit 0 → reload (the module mounts in shadow). Exit 1 → negative receipt in `archive/<route>.refused.<utc>.json` and backoff: the route must double its trace count before the next try, at most 4 tries per daemon run. A shadow or canary archive counts the same way. The worker also refuses a candidate whose tensor-payload sha256 matches an archived receipt, so the identical broken hypothesis is never remounted.

**Python worker:**
1. Read the route's traces; pick `cold` or `full` from the same rules. The cold path builds prototypes from the repeated requests and asks no LLM.
2. Ask the compiler LLM for a **synthesis spec** (JSON): `template` (`embed_head` | `exact_wsp` | `hybrid`), `output_columns`, `label_map` (merge replies the LLM judges equivalent), `critical_outputs`, `input_schema` fields, and for `exact_wsp`/`hybrid` a WSP script. Input: system prompt, up to 64 sampled (input, reply) pairs, the reply histogram, the three template contracts, and prior Reality Gate failures for this route. With `backend = "analytic"` no LLM is asked (see backends below).

   **Synthesis backends.** The worker talks to the LLM through one interface, `synthesize(prompt, spec_schema) -> spec | Unavailable(reason)`, in `scripts/kasc_synth.py`. All backends return the model's reply text; one shared step extracts the first top-level JSON object from it and validates it against the spec schema, so no backend parses vendor envelopes. Four backends, chosen by `[compiler].backend`:

   | Backend | Transport | Config |
   |---|---|---|
   | `analytic` (default) | none: the V0 rule picks `embed_head` (cold_prototype or ridge), then the Reality Gate | none |
   | `openai_compat` | `POST {url}/v1/chat/completions` (Ollama, llama.cpp, vLLM, any OpenAI-compatible API) | `url`, `model`, optional key from `api_key_env` |
   | `anthropic_api` | `POST {url}/v1/messages` | `url` (default `https://api.anthropic.com`), `model`, key from `KASC_COMPILER_API_KEY` |
   | `command` | any Unix command: prompt on stdin, reply text on stdout | `argv`, e.g. `["claude", "-p", "--tools", ""]` |

   kascd itself contains no driver for any vendor; it only passes the `[compiler]` table to the worker. Every non-analytic backend has `timeout_s` (default 180). Any `Unavailable` (missing key, command not found, non-zero exit, timeout, unparsable or schema-invalid reply) falls back to `analytic` for that attempt and logs `degraded: <backend>: <reason>; analytic synthesis only`, never a failed route. Loop guard: the worker removes from its children's environment every variable whose value contains kascd's own listen address, so a CLI or SDK configured to use kascd as its base URL never compiles through kascd. Tests use a `command` backend pointing at a mock script.
3. Perception: closed-form ridge, λ by leave-one-cluster-out (spherical k-means, as in research/), replacing V0's plain LOO.
4. Policy: the WSP script runs in `kasc_sandbox.py`: `unshare --net --map-root-user`, Landlock read-only except a temp dir, `RLIMIT_CPU` 30 s, `RLIMIT_AS` 1 GiB, empty environment, JSON over stdin/stdout. It receives the perception outputs and field columns and returns `w{i}`/`b{i}` arrays for clipped-ReLU layers, built with a small provided helper (threshold, AND, OR, select). If the sandbox cannot be established the WSP path is refused (fail closed) and `embed_head` is tried instead.
5. Quantise (per-channel INT8, FP16 scales), write a candidate, read it back, run all five gates: `heldout_agreement >= 0.93`, `ood_abstain_recall >= 0.95`, `int8_parity >= 0.99`, `|delta_nll| <= 0.02`, `critical_error_rate < 0.005`, plus V0's `heldout_coverage >= 0.50` so a module that abstains on everything cannot pass. Agreement is measured against the upstream's own reply text, so a wrong `label_map` merge fails it. Cold path keeps `replay_agreement` in place of held-out agreement (it has no held-out split) and gates columns at cosine 0.96.
6. Pass → `modules/rk-<key12>.int8.state.json` (mode shadow) then `modules/rk-<key12>.int8.kasc` with `abi.mode = "shadow"`. Fail → exit 1 with the failing gates as JSON on stdout for the next attempt's feedback.

**Wave 2 E2E** (built as `tests/e2e_compile.rs`; `tests/sandbox.rs` runs the sandbox's fail-closed tests): mock upstream (oracle replies) + mock compiler LLM (canned spec), 3 routes of traffic, then waits for: auto compile → shadow mount → 25 shadowed requests → promotion → HIT under 30 ms. A second route whose oracle flips mid-stream must be archived by the canary.

## 7. Benchmarks (Wave 3)

`benchmarks/run_all.py` runs four benchmarks, each: dataset → traces → `kasc_compile_worker.py` → live kascd against an oracle mock upstream → JSON receipt in `benchmarks/receipts/` + terminal table (size, coverage, held-out accuracy, critical error, OOD abstention, reflex p50/p99, E2E p50, spend saved = coverage × (1 − canary_rate)). Each split has ≥ 300 in-domain and ≥ 150 OOD probes, with phrase pools split so held-out wording is unseen (the `research/ticket_dataset.py` method). Data source: question 1.

## 8. Out of scope

Multi-node anything; a second reflex backend; `mlp` template; Windows and macOS daemonising (Linux only, `setsid` + `kill`); a web dashboard.

## 9. Decisions on the open questions

1. **Benchmark data:** generators with oracles and disjoint held-out phrase pools for all four, plus public HF prompt-injection sets in the guardrail benchmark.
2. **Compiler LLM:** one pluggable synthesis interface with four backends, `analytic` (default), `openai_compat`, `anthropic_api` and `command` (section 6). A Claude subscription user plugs in `argv = ["claude", "-p", "--tools", ""]`; nothing in kascd is vendor-specific.
3. **`tool_result`:** deferred until a template emits tool calls (section 5).
4. **Commits:** one commit per stage (1A, 1B, 2, 3), each passing fmt, clippy and tests. No tag or push without asking.
