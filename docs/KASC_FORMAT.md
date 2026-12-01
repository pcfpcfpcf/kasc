# `.kasc` format `kasc/0`

What kascd reads from a `.kasc` file, how it turns a request into the module's input, and the trace log a compiler builds modules from. Covers format `kasc/0`, runner `clipped_relu_mlp`. Producers: `scripts/kasc_build.py` (from traces) and `research/compile_text_kasc.py` (research). Consumer: `src/kasc.rs`.

## File

A SafeTensors file. `__metadata__` holds three JSON strings: `kasc.abi`, `kasc.router`, `kasc.receipt`. The module's name is the file name without `.kasc`.

## Tensors

| Name | Shape | Meaning |
|---|---|---|
| `input_scale`, `input_shift` | `[W]` | `h0 = x * scale + shift` |
| `w{i}`, `b{i}` for `i < num_layers` | `[rows, cols]`, `[cols]` | `h = clip(h W + b, 0, 1)` |
| `w{i}.scale` | `[cols]` | present when `w{i}` is I8: per-output-column dequantisation scale |
| tensors named by `kasc.router` | | Stage 1 centroid `[1, W]`, Stage 2 `u` `[1, W]` and `tau` `[1]` |

Dtypes: F32, F16, or I8 (+ scale). Everything is dequantised to f32 at load.

## `kasc.abi` fields kascd uses

| Field | Meaning |
|---|---|
| `format`, `runner` | must be `kasc/0`, `clipped_relu_mlp` |
| `num_layers` | number of `w{i}`/`b{i}` pairs |
| `embedder` | `{name, dim, pooling, normalize}`; kascd mounts the module only if its embedder has this `dim` and the spec is `cls` + normalised |
| `output_columns` | names of the last layer's columns; a HIT returns the winning name as the answer text |
| `decision_columns`, `abstain_index`, `decide_min` | argmax over the first `decision_columns`; ABSTAIN if that column is `abstain_index` or below `decide_min` |
| `route_key` | optional Stage 0 key (below); `"MULTI_TASK"` opts out of the fast lane |
| `input_schema` | optional; how request fields fill the columns after the embedding (below) |

Other keys (`template`, `calibration`, `input_fields`, ...) are carried for tools and shown by `kascd inspect`.

## Input vector

`x = [embedding (embedder.dim), field columns in input_schema order]`, width `W`. Load fails unless `embedder.dim + sum(field widths) == W`.

```json
"input_schema": {
  "text_field": "ticket",
  "fields": [
    {"name": "plan", "encoding": "one_hot", "values": ["FREE", "PRO", "ENTERPRISE"]},
    {"name": "open_incidents", "encoding": "number"}
  ]
}
```

- Text: if the last user message is a JSON object, the text is its `text_field` string; otherwise the whole message is the text.
- Fields: looked up in that JSON object first, then in the `X-Kasc-Meta` request header (a JSON object).
- `one_hot`: a string from `values`, `values.len()` columns. `number`: a JSON number, one column, unscaled.
- Any field missing or ill-typed: the module does not apply (MISS if no module applies).

## `route_key` (Stage 0)

```
normalized = system prompt with ISO-8601 dates/timestamps -> "<ts>", UUIDs -> "<uuid>", whitespace runs -> one space, trimmed
schema     = canonical JSON of the response format (sorted keys, no spaces, UTF-8), or "" if none
route_key  = "sha256:" + hex(sha256(normalized + "\n" + schema))
```

The response format is OpenAI `response_format` or Anthropic `output_format`. The Anthropic `system` (string or text blocks joined by `\n`) and OpenAI `system`/`developer` messages (joined by `\n`) are the system prompt. Python (`route_key` in the compiler) and Rust (`router::route_key`) must agree; `router::tests::route_key_matches_the_python_compiler` pins one value. A key claimed by two modules falls through to Stage 1.

## `kasc.router`

`stage1.centroid` and `stage2.u` / `stage2.tau` name the tensors above. Stage 1 compares the request embedding with the centroid's embedding columns by cosine. Stage 2 answers only if `u.x - tau > 0`. `u` need not equal the centroid: `scripts/kasc_build.py`'s ridge modules gate along the route's mean minus a background mean, and other keys in `stage2` describe how `u` and `tau` were fitted.

## Trace log (`traces.jsonl`)

kascd appends one JSON line per request it sent upstream (MISS or ABSTAIN); HITs and pass-through paths are not traced. Fields are only ever added, never renamed.

| Field | Meaning |
|---|---|
| `timestamp` | RFC 3339 UTC, milliseconds |
| `protocol` | `anthropic` or `openai` |
| `status`, `reason` | `MISS` or `ABSTAIN`, and why (same text as `X-Kasc-Reason`) |
| `route_key` | the request's Stage 0 key (above), whether or not a module owns it |
| `system` | system prompt as received (before normalisation) |
| `user_text` | last message if it is plain user text (what a module embeds), else `null` |
| `request_messages` | the request's `messages` array, verbatim |
| `upstream_status` | upstream HTTP status; `0` if it was unreachable |
| `upstream_response` | the assistant's reply text: Anthropic text blocks joined by `\n`, or OpenAI's first choice; reassembled from SSE deltas when streamed. `null` if the reply had no text (error, tool call only) |
| `upstream_body` | the response body after `Content-Encoding` is undone (raw SSE when streamed), or the connection error; `null` if not UTF-8 |
| `upstream_response_truncated` | the capture hit its cap (256 KiB received, 1 MiB decoded) or the body ended mid-stream |

kascd decodes `gzip` and `deflate`. On traced requests it removes other codings (`br`, `zstd`, `*`) from the client's `Accept-Encoding`, so the upstream never sends a body the trace cannot read; every other header is forwarded untouched.
