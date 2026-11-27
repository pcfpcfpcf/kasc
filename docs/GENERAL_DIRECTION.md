# `kascd` — General Direction & Architecture

**Organization:** People Can Fly (PCF)
**Scope:** Engine-Agnostic Cognitive JIT Runtime & Portable `.kasc` Artifact Standard

## 1. Thesis

Current AI infrastructure treats Large Language Models as permanent, metered runtime engines. Every recurring classification, routing, triage, compliance, or structured extraction request pays full frontier token-rent and a 1–2 second latency tax repeatedly—even when the exact underlying task has been solved and verified thousands of times before.

Meanwhile, traditional fine-tuning (SFT / LoRA) introduces a different operational trap:

* Teams end up hosting dedicated 7B–9B GPUs that sit underutilized.
* Sequential updates into shared dense weights inflict catastrophic forgetting across unrelated tasks.
* There is no surgical, instant rollback when a business rule or schema changes.

**`kascd` brings the Just-In-Time (JIT) compiler paradigm—analogous to V8 or the JVM—to AI inference.**

The core principle is simple: **never pay twice for verified work.** Cold, novel, or open-ended requests pass straight through to your existing upstream LLM. Recurring, structured, verifiable workloads are compiled asynchronously off the hot path into isolated, sub-megabyte `.kasc` weight binaries and executed locally in ~1–2 ms at `$0.00` marginal upstream cost—with calibrated abstention guaranteeing zero silent failures.

## 2. What `kascd` Is (and Is Not)

To keep the surface area small and the architecture sharp, `kascd` draws hard boundaries:

* **Not an Agent Harness:** `kascd` does not compete with Claude Code, Cursor, Codex, LangGraph, or custom orchestrators. It sits transparently *underneath* all of them at the model endpoint layer (`base_url`).
* **Not a Prompt Skill (`SKILL.md`):** Users never manually author markdown prompts, babysit modules, or run manual compile pipelines. Compilation happens silently off the hot path from verified production traffic.
* **Not a Monolithic Fine-Tuner:** Every compiled capability is an isolated weight binary. Adding a skill never mutates existing weights (`0.0%` catastrophic forgetting), and revoking a skill is an $O(1)$ file deletion (`rm rule.kasc`).
* **Engine-Agnostic:** `kascd` runs as a single compiled binary with zero Python on the hot path, executing portable `.kasc` binaries on lightweight local runtimes (`ort`, `tract`, `candle`, or any backend implementing the reflex trait).

## 3. High-Level Architecture & The Three Seams

`kascd` sits directly in front of your existing LLM endpoints (~11–50 $\mu\text{s}$ proxy overhead on pass-through). It is intentionally decoupled across three narrow seams so nothing locks you into a single model provider or execution runtime:

```text
  [Any Agent / App / Harness]   (Claude Code, Cursor, SDKs, custom services)
               |
               v  Seam 1: Standard OpenAI / Anthropic HTTP API (base_url)
  +-----------------------------------------------------------------------+
  |  kascd -- Engine-Agnostic Cognitive JIT Runtime                       |
  |   * Ingress Router (Fast Lane + Semantic Recall + Abstain Gate)       |
  |   * Trace & Outcome Observer (off hot path)                           |
  |   * Async Compiler & Reality Gate (background worker)                 |
  +-------------------+-------------------------------+-------------------+
                      | Confident Match (p >= tau)    | Cold Miss / NONE
                      v                               v
  +-----------------------------------+   +-------------------------------+
  | Seam 3: Pluggable Reflex Backend  |   | Seam 2: Any Upstream LLM      |
  | * ort (ONNX Runtime)              |   | * Cloud (Anthropic, OpenAI)   |
  | * tract / candle (Rust native)    |   | * Local (vLLM, llama.cpp)     |
  | * Custom backend trait            |   |                               |
  +-----------------------------------+   +-------------------------------+
```

1. **Seam 1 (Above — Standard HTTP Endpoint):** Drop-in OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) API compatibility with full SSE streaming pass-through on misses. Adoption is a one-line `BASE_URL` change.
2. **Seam 2 (Upstream — Any Slow Interpreter):** Works with any cloud frontier model or local inference server. `kascd` uses the upstream model as both the Day 1 fallback and the slow interpreter for novel or uncertain requests.
3. **Seam 3 (Below — Minimal Reflex Backend):** Executing a 50 KB–5 MB `.kasc` binary requires only a tiny interface: `load(header, weights)` and `forward(input) -> (output, confidence)`. Out of the box, `kascd` embeds portable, Python-free runners (`ort`, `tract`, `candle`) that run natively on commodity CPUs and GPUs.

## 4. Request Lifecycle & The 3-Stage Task Router

Routing must scale cleanly as modules accumulate without retraining a central classifier (*grow by adding, forget by detaching*) and without waking an LLM to pick a module. `kascd` uses a 3-stage cascade:

* **Stage 0 — Deterministic Fast Lane (~0.01 ms, Zero Embedder):**
  Matches structured API calls deterministically via an $O(1)$ hash lookup on ABI metadata—normalized system-prompt hash (with volatile tokens like timestamps and UUIDs stripped), `response_format` JSON schema hash, tool signature hash, or an explicit route hint (`X-KasC-Route`). Incompatible modules are eliminated immediately without invoking any neural router.
* **Stage 1 — Semantic Ingress & Signature Recall (~0.5–2 ms, $O(1)$ Updates):**
  For open-ended natural-language prompts or multi-purpose system prompts, a tiny resident local encoder (e.g., Model2Vec or quantized MiniLM pinned in RAM) embeds the input once and queries RAM-pinned module centroid headers via fast dot-product/ANN lookup to retrieve only the Top-$K$ candidates ($K = 4\text{--}8$). Adding a module appends one row; deleting a file removes one row—zero router retraining.
* **Stage 2 — Calibrated Verify-or-Abstain Gate:**
  Each candidate evaluates a shifted threshold gate:

  $$
  g_i(x) = \max(0, u_i^T x - \tau_i)
  $$

  If the winning candidate clears its calibrated confidence threshold ($p \ge \tau$), it executes locally. If uncertainty is high or no candidate clears threshold, the router explicitly outputs `NONE` and streams the request cleanly upstream.

### The Four Runtime Paths

1. **Hot Reflex Hit ($p \ge \tau$):** The local reflex backend executes the 50 KB–5 MB `.kasc` binary and returns a standard OpenAI/Anthropic JSON response in ~1–2 ms at `$0.00` upstream cost.
2. **Cold Miss (`NONE`):** The request streams transparently to the upstream LLM. The Trace Observer logs the `(input, output)` pair asynchronously off the hot path.
3. **Async JIT Compilation:** Once a recurring pattern accumulates sufficient verified traces, a background worker compiles a candidate `.kasc` artifact, validates it against the Reality Gate, verifies agreement in shadow mode, and hot-registers its header in RAM.
4. **Self-Healing Rollback ($O(1)$):** If a mounted reflex produces a downstream tool failure, a negative outcome receipt, or canary divergence, `kascd` unmounts its header from RAM in $O(1)$ time, routes traffic back to the upstream LLM, and queues a fresh recompilation.

## 5. The Portable `.kasc` Artifact Format

Rather than brittle directories of Python pickles or engine-locked checkpoints, every compiled skill is a **single, self-contained, zero-copy SafeTensors file**.

| Section | Typical Size | Residency | Contents |
| :--- | :--- | :--- | :--- |
| **`kasc.abi`** | ~1 KB | RAM (boot) | Template ID (`mlp`, `exact_circuit`, `embed_head`), input/output shapes, dtypes, route keys, JSON schema hash |
| **`kasc.router`** | ~4 KB | Pinned in RAM | Input prototype centroids (Stage 1) and calibrated gate parameters $u_i, \tau_i$ (Stage 2) |
| **`kasc.receipt`** | ~1 KB | Disk / Audit | Verifier hash, held-out pass rate, calibration delta ($\Delta\text{nLL}$), upstream baseline ID, build timestamp |
| **Tensor Payload** | 50 KB – 5 MB | `mmap` (zero-copy) | Pure FP16/INT8/FP32 weight matrices for the selected module template |

**Sandboxed by Math:** A `.kasc` file contains pure tensor math and zero executable scripts, shell hooks, or network calls. This eliminates the prompt-injection and supply-chain malware attack surfaces common to script-based agent skills.

## 6. Verification, Synthesis & The Reality Gate

### Passive Verification Without Becoming a Harness

A pure model endpoint must verify correctness without forcing custom SDKs onto users. `kascd` captures ground truth through four lightweight channels:

1. **Passive Multi-Turn Tool Observation:** Agent harnesses already return tool outcomes (`role: "tool"`, exit codes, test passes, HTTP status codes) in subsequent `/v1/messages` or `/v1/chat/completions` turns.
2. **Structural & Schema Contracts:** Strict `response_format` JSON schemas, enum constraints, and tool-call signatures are validated deterministically on every call.
3. **Optional HTTP Header (`X-KasC-Outcome`):** Like `Cache-Control`, application backends can attach a 1-line pass/fail header referencing a prior response ID—zero SDK lock-in.
4. **Shadow-Mode Verification & Canary Sampling:** Before answering live requests, a newly compiled `.kasc` binary executes silently alongside the upstream LLM until empirical agreement exceeds threshold (e.g., $\ge 99.0\%$), followed by continuous low-percentage canary checks.

### Three Fixed Module Templates (No NAS Overhead)

To avoid open-ended Neural Architecture Search (NAS), `kascd` restricts compilation to three fast, hardware-friendly templates:

1. **Template A — Fuzzy Reflex (`mlp`):** Compact MLP or 1D-CNN (64–256 wide) for tabular/telemetry classification, anomaly scoring, triage, and noisy routing.
2. **Template B — Exact Logic (`exact_circuit`):** Threshold FFN and deterministic logic circuits for crisp rules, state machines, and compliance checks.
3. **Template C — Embed-Head (`embed_head`):** Lightweight linear/MLP head operating directly on the already-computed Stage 1 ingress embedding (`< 0.1 ms` forward pass), supporting both fixed-enum classification and span/entity extraction.

### Multi-Backend Synthesis & The Two-Gate Acceptance Law

Because every `.kasc` module is 100% isolated from all other weights, the build-time compiler (`kasc-build`, disposable and never on the hot path) populates the selected template using whichever backend clears verification fastest—with **0.0% catastrophic forgetting**:

* **Weight-Space Programming (WSP):** Programmatic weight synthesis and activation debugging in an isolated sandbox.
* **Closed-Form Analytical Solves:** Ridge regression,

  $$
  W^* = (X^T X + \lambda I)^{-1} X^T Y,
  $$

  for linear readouts and classification heads.
* **Isolated Micro-SGD:** Sub-second local gradient fit strictly inside the standalone 50 KB–5 MB module for noisy perceptual tasks.

No `.kasc` binary is committed unless it simultaneously passes **The Reality Gate (Two-Gate Acceptance Law)**:

1. **Behavioral Invariance:** Held-out pass rate matches or exceeds the upstream baseline within tolerance ($\text{pass}_{\text{new}} \ge \text{pass}_{\text{baseline}} - \delta$).
2. **Calibration Integrity:** Probability calibration drift remains strictly bounded ($\Delta\text{nLL} \le \epsilon$) so abstention thresholds remain trustworthy.

Unverifiable, high-noise, or low-frequency workloads fail the gate (or amortization check) and remain permanently on the upstream LLM.

## 7. Scope, Boundaries & Non-Goals

* **The 80/20 Compilation Boundary:** `kascd` is built to absorb the ~80% of recurring, structured, verifiable workloads (routing, classification, triage, span/structured extraction, guardrails, compliance, telemetry). Open-ended creative writing, ambiguous multi-turn reasoning, and one-off novel tasks intentionally remain on the upstream LLM.
* **No Arbitrary NAS:** `kascd` strictly targets fixed, fast-to-verify templates. We prioritize deterministic sub-millisecond latency and provable calibration over speculative architecture search.
* **Minimal Core Surface Area:** The proxy is intentionally lean and focused on local execution, calibrated routing, and the `.kasc` binary standard—not on becoming an all-in-one observability dashboard or prompt-management suite.

## 8. Open Standard & Zero-Hostage Guarantee

`kascd` and the `.kasc` SafeTensors format are built around a **Zero-Hostage Guarantee**:

* The `.kasc` binary specification (`kasc.abi`, `kasc.router`, `kasc.receipt`, and SafeTensors payload) and the single-node `kascd` runtime are open source under **Apache 2.0**.
* Every `.kasc` file compiled from your traffic belongs to you, is inspectable with standard SafeTensors tooling, and runs locally with zero cloud dependency or vendor lock-in.