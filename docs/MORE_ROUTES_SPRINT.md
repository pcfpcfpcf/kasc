# More Routes Sprint

Status: proposal. No code until the design below is approved (see `docs/STYLE.md`).

## Goal

Make kascd compile many more kinds of routes. Today it compiles one kind: a route whose whole reply is one word from a fixed list. The limit is not the size of the network. It is what goes in and what comes out.

## Why the current templates are limiting

All three templates (`embed_head`, `exact_wsp`, `hybrid`) use one runner, `clipped_relu_mlp` (`docs/KASC_FORMAT.md`).

- **Input:** one pooled sentence embedding (CLS, normalised) plus optional numeric fields. Token positions are lost.
- **Output:** one column per answer. A HIT returns the winning column name as the reply text.
- **Compiler:** skips traces whose reply has no text (`upstream_response` is null), so tool-call replies never compile.

So these routes cannot compile: JSON replies with several fields, extraction of a value from the input, and tool selection with arguments. `docs/GENERAL_DIRECTION.md` names span extraction as in scope, but nothing builds it.

Measured weak point: on the 283 handcrafted triage tickets (novel phrasing) the module gets 91.3% accuracy with 19.1% abstain, which fails its own gate (`research/RESEARCH_LOG.md`).

## Non-goals

- No architecture search. The op set stays closed and small.
- No executable code in a `.kasc` file. Weights, tables and data only.
- No change to the lifecycle: Reality Gate, shadow, canary, archive stay as they are.
- No new upstream calls on the analytic compile path.

## Work items

Ordered by how many more routes each unlocks. Each item lists what done looks like and how it is verified.

### 0. Route benchmark (first, blocks the rest)

Build 8–10 synthetic but realistic route types, each with compile traces, held-out inputs and out-of-domain prompts, in the style of `research/ticket_dataset.py`.

| Route type | Example reply |
|---|---|
| Single label | `P1_URGENT` |
| Multi-field JSON, enums only | `{"category":"billing","priority":"high"}` |
| JSON with booleans and buckets | `{"needs_human":true,"sentiment":"NEG"}` |
| Entity extraction | `{"order_id":"A-1042"}` |
| Date or amount extraction | `{"due":"2026-03-01","amount":120.5}` |
| Tool selection, no arguments | tool call `route_to_queue` |
| Tool selection with arguments | tool call `create_ticket(title, team)` |
| Pure policy rules on fields | `ALLOW` / `DENY` |
| Policy rules over text and fields | the triage route |
| Guardrail | `SAFE` / `BLOCK` |

Also add a **script baseline**: an LLM writes a classifier script from the compile traces. Score it on the same held-out and out-of-domain sets, to see how much kascd's abstention matters.

Done when: `kascd` (or a script) reports, per route type, local coverage, agreement with upstream, and wrong-answer rate on out-of-domain prompts. Today's numbers are the baseline column.

### 1. Structured outputs (multi-head)

One module, several heads, one per field of the route's `response_format`. Each head is an enum, a boolean or a bucketed number. The reply is assembled from the schema. The module abstains if any head is unsure.

- Runner change: still one forward pass, several argmaxes.
- ABI change: `output_columns` becomes a list of heads, each with its own `decision_columns` and `abstain` rule.
- Compiler change: parse the upstream reply as JSON against the schema, fit one head per field.

Done when: a multi-field JSON route from item 0 reaches a HIT that is byte-valid against its schema, and a wrong field in any head causes ABSTAIN in the gate tests.

### 2. Token-level extraction

A linear span tagger per field over the per-token hidden states bge already computes. An extracted value is a substring of the input, so the Reality Gate can check it exactly against the upstream reply.

- Embedder change: expose token states from the same ONNX pass. No extra embedder time.
- ABI change: a head type `span` with a field name.

Done when: the entity and date extraction routes pass the gate, and embedder p50 stays within the existing 70 ms budget.

### 3. Tool-call routes

Compile traces whose reply is a tool call. The tool name is an enum head (item 1). Arguments are span or enum heads (item 2). Needs both.

- Compiler change: stop skipping tool-call-only replies; record the call as the target.
- Proxy change: a HIT returns a well-formed tool-use response in the client's protocol (Anthropic and OpenAI shapes).

Done when: the tool-selection routes HIT end to end through `/v1/messages` and `/v1/chat/completions`, including the streaming reply form.

### 4. Better perception, still closed form

Raise accuracy on novel phrasing without gradient descent, in order of cost:

1. Random-feature layer: a ReLU layer with fixed random projections and a ridge readout. It fits the existing runner.
2. Several pooled views (CLS plus mean, or chunked embeddings).
3. Isolated micro-SGD backend, only for routes where closed form plateaus. Named in `GENERAL_DIRECTION.md`, not built.

Done when: the 283 handcrafted triage tickets pass the gate (≥ 93% accuracy, ≤ 15% abstain) without raising the compile-time CV target.

### 5. Interpretable exact logic

Replace hand-written clipped-ReLU circuits for rule routes with data a human can read.

- Decision tables or trees stored as tensors, verifiable rule by rule.
- Literal text features computed in Rust (regex via the `regex` crate, keyword sets, lengths, date differences). These are data, not code.

Done when: a pure policy route from item 0 compiles to a table that `kascd inspect` prints as rules, and it matches the current `exact_wsp` result.

### 6. Conformal abstention

Replace the tuned `decide_min` margin with conformal prediction. The module predicts a set of answers and answers only when the set has one member. This gives a target error rate with a statistical guarantee, and generalises the "every plausible severity maps to one label" rule in the triage module.

Done when: on the benchmark, the measured wrong-answer rate on answered held-out inputs is at or under the configured target for every route type.

## Format change: `kasc/1`

Items 1, 2, 3 and 5 need more than one MLP. Rather than add templates one at a time, define `kasc/1` as a small graph of fixed ops:

- **Inputs:** pooled embedding, token embeddings, literal features.
- **Ops:** linear, clipped ReLU, lookup table, compare.
- **Heads:** enum, boolean, span, number.

Current templates become particular graphs. `kasc/0` files keep loading. The design needs approval before any of items 1, 2, 3 or 5 starts.

## Order

1. Item 0, the benchmark and script baseline.
2. `kasc/1` design doc (a separate file in `docs/`, for approval).
3. Item 1, then item 2, then item 3.
4. Items 4, 5 and 6 can run in parallel with 1–3 once the benchmark exists.

## Open questions

- Is the script baseline's result enough to change the plan? If a script matches the module on rule routes, item 5 may replace `exact_wsp` instead of extending it.
- Does token-level extraction fit the 70 ms embedder budget on CPU when token states are copied out of ONNX Runtime?
- Which tool-call shapes matter first: Anthropic `tool_use` blocks, OpenAI `tool_calls`, or both?
