#!/usr/bin/env python3
"""V0 end-to-end verification: the whole MISS -> trace -> kasc-build -> reload -> HIT -> ABSTAIN ->
rm rollback loop against a live release kascd and a mock upstream, plus the CLI and build gates.

The mock upstream speaks Anthropic /v1/messages (JSON, gzip JSON, multi-chunk SSE, gzip SSE),
/v1/messages/count_tokens and OpenAI /v1/chat/completions (JSON, SSE). It waits UPSTREAM_DELAY
before answering, counts calls, and answers from ORACLE: the reply a real model would give.

Needs: research/ticket_triage.int8.kasc + research/eval_inputs.bin (python3 research/compile_text_kasc.py),
vendor/onnxruntime (scripts/fetch_onnxruntime.sh), and the bge-base-en-v1.5 snapshot
($KASC_EMBEDDER_DIR, default: the Hugging Face cache).

Run: python3 scripts/verify_v0_e2e.py      Exit: 0 all 8 scenarios passed, 1 otherwise.
"""

import gzip
import hashlib
import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
KASCD = REPO / "target" / "release" / "kascd"
TRIAGE_MODULE = REPO / "research" / "ticket_triage.int8.kasc"
EVAL_INPUTS = REPO / "research" / "eval_inputs.bin"
ORT_LIBRARY = REPO / "vendor" / "onnxruntime" / ("libonnxruntime.dylib" if sys.platform == "darwin"
                                                else "libonnxruntime.so")
EMBEDDER_CACHE = Path.home() / ".cache/huggingface/hub/models--BAAI--bge-base-en-v1.5/snapshots"
CARGO = Path.home() / ".cargo" / "bin"

UPSTREAM_DELAY = 0.2  # seconds before the mock upstream answers
UPSTREAM_STREAM_GAP = 0.2  # pause after the first SSE event, to tell streaming from buffering
STARTUP_TIMEOUT = 60
TRACE_TIMEOUT = 5
REQUEST_TIMEOUT = 60

# --- Workloads ---------------------------------------------------------------------------------

# Must equal TRIAGE_SYSTEM_PROMPT in research/compile_text_kasc.py (the triage module's route_key).
TRIAGE_SYSTEM = ("Triage the support ticket under the SLA policy. Reply with exactly one label: "
                 "P0_PAGE, P1_URGENT, P2_NORMAL or SPAM_CLOSE.")
P1_TICKET = "hello, the slack integration stopped posting notifications our ops team is losing hours to this"
P1_META = {"plan": "ENTERPRISE", "open_incidents": 1, "sla_breach_mins": 13}
P0_TICKET = "every single checkout fails, customers literally cannot pay us we are in incident mode"
P0_META = {"plan": "ENTERPRISE", "open_incidents": 2, "sla_breach_mins": 0}
TRIAGE_OOD = "Write a Python quicksort"

STORE_SYSTEM = "You answer questions about the Northwind store's policies in one sentence."
STORE_QUESTION = "What is your return policy for unopened items?"
STORE_REPLY = "Unopened items can be returned within 30 days of delivery for a full refund to the original payment method."
STORE_REPEAT = "what is the return policy for unopened items"
STORE_NEAR_MISS = "What is your return policy for opened items?"  # cosine 0.93: same words, other answer
STORE_OOD = "Can you write me a limerick about a cat?"

HOME_SYSTEM = ("You route smart-home voice commands. Reply with exactly one word: lights, thermostat or music.")
HOME_TRAIN = {
    "lights": ["Turn on the kitchen lights.", "Switch off the bedroom lamp.", "Dim the living room lights to 30 percent.",
               "Make the hallway lights brighter.", "Turn off all the lights downstairs.",
               "Set the porch light to warm white.", "Can you switch the office lights on?",
               "Lights off in the bathroom please.", "Turn the dining room lights blue.",
               "Brighten the lamp next to the couch."],
    "thermostat": ["Set the thermostat to 21 degrees.", "Make it warmer in the house.", "Turn the heating down a bit.",
                   "What temperature is the thermostat set to?", "Cool the bedroom to 68 degrees.",
                   "Turn on the air conditioning.", "Raise the temperature by two degrees.",
                   "Switch the heat off for the night.", "It's too cold in here, turn up the heat.",
                   "Put the thermostat in eco mode."],
    "music": ["Play some jazz in the kitchen.", "Skip this song.", "Turn the music volume up.", "Pause the music.",
              "Play my morning playlist.", "Put on some relaxing piano music.", "What song is playing right now?",
              "Shuffle my favorite songs.", "Stop the music in the living room.", "Play the new album from my library."],
}
HOME_HELDOUT = {"Please turn the garage lights on.": "lights", "Dim the bedroom lights.": "lights",
                "Bump the heat up to 22 degrees.": "thermostat", "Lower the temperature in the office.": "thermostat",
                "Play some rock music upstairs.": "music", "Put on my workout playlist.": "music"}
HOME_OOD = ["What's the capital of Canada?", "Write a cover letter for a barista job.",
            "How do I fix a flat bicycle tire?"]

DEFAULT_REPLY = "This is the upstream model's answer."
ORACLE = {STORE_QUESTION: STORE_REPLY, STORE_NEAR_MISS: "Opened items can be exchanged within 14 days.",
          **{text: label for label, texts in HOME_TRAIN.items() for text in texts}, **HOME_HELDOUT}


# --- Mock upstream -----------------------------------------------------------------------------


class Upstream:
    """Records every call; `sent` keeps the exact bytes each response put on the wire."""

    def __init__(self):
        self.calls, self.lock = [], threading.Lock()

    def count(self, path=None):
        with self.lock:
            return sum(1 for c in self.calls if path is None or c["path"] == path)

    def last(self):
        with self.lock:
            return self.calls[-1]


def anthropic_sse(model, reply):
    pieces = [reply[i:i + max(1, len(reply) // 3)] for i in range(0, len(reply), max(1, len(reply) // 3))]
    events = [("message_start", {"type": "message_start", "message": {"id": "msg_mock", "type": "message",
               "role": "assistant", "content": [], "model": model, "usage": {"input_tokens": 9, "output_tokens": 1}}}),
              ("content_block_start", {"type": "content_block_start", "index": 0,
                                       "content_block": {"type": "text", "text": ""}}),
              ("ping", {"type": "ping"})]
    events += [("content_block_delta", {"type": "content_block_delta", "index": 0,
                                        "delta": {"type": "text_delta", "text": p}}) for p in pieces]
    events += [("content_block_stop", {"type": "content_block_stop", "index": 0}),
               ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                                  "usage": {"output_tokens": 7}}),
               ("message_stop", {"type": "message_stop"})]
    return [f"event: {name}\ndata: {json.dumps(data)}\n\n".encode() for name, data in events]


def openai_sse(model, reply):
    def chunk(delta, finish=None):
        body = {"id": "chatcmpl-mock", "object": "chat.completion.chunk", "created": 1, "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
        return f"data: {json.dumps(body)}\n\n".encode()
    half = len(reply) // 2
    return [chunk({"role": "assistant", "content": ""}), chunk({"content": reply[:half]}),
            chunk({"content": reply[half:]}), chunk({}, "stop"), b"data: [DONE]\n\n"]


def make_handler(upstream):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"null")
            call = {"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body}
            with upstream.lock:
                upstream.calls.append(call)
            time.sleep(UPSTREAM_DELAY)
            model, stream = body.get("model", "mock"), bool(body.get("stream"))
            if self.path == "/v1/messages/count_tokens":
                return self.respond(call, "application/json", [json.dumps({"input_tokens": 42}).encode()])
            reply = ORACLE.get(last_user_text(body), DEFAULT_REPLY)
            if self.path == "/v1/messages":
                if stream:
                    return self.respond(call, "text/event-stream", anthropic_sse(model, reply))
                message = {"id": "msg_mock", "type": "message", "role": "assistant", "model": model,
                           "content": [{"type": "text", "text": reply}], "stop_reason": "end_turn"}
                return self.respond(call, "application/json", [json.dumps(message).encode()])
            if stream:
                return self.respond(call, "text/event-stream", openai_sse(model, reply))
            completion = {"id": "chatcmpl-mock", "object": "chat.completion", "model": model,
                          "choices": [{"index": 0, "message": {"role": "assistant", "content": reply},
                                       "finish_reason": "stop"}]}
            return self.respond(call, "application/json", [json.dumps(completion).encode()])

        def respond(self, call, content_type, parts):
            """Gzips when the request accepts it, flushing per part so SSE still streams."""
            gzipped = "gzip" in call["headers"].get("accept-encoding", "")
            self.send_response(200)
            self.send_header("content-type", content_type)
            self.send_header("x-mock-upstream", "1")
            if gzipped:
                self.send_header("content-encoding", "gzip")
            self.end_headers()
            compressor = zlib.compressobj(wbits=31) if gzipped else None
            sent = b""
            for index, part in enumerate(parts):
                data = compressor.compress(part) + compressor.flush(zlib.Z_SYNC_FLUSH) if gzipped else part
                if index == len(parts) - 1 and gzipped:
                    data += compressor.flush()
                self.wfile.write(data)
                self.wfile.flush()
                sent += data
                if index == 0 and len(parts) > 1:
                    time.sleep(UPSTREAM_STREAM_GAP)
            call["sent"], call["plain"] = sent, b"".join(parts)

    return Handler


def last_user_text(body):
    content = (body.get("messages") or [{}])[-1].get("content")
    if isinstance(content, list):
        return "\n".join(block.get("text", "") for block in content)
    return content


# --- Client ------------------------------------------------------------------------------------


class Reply:
    def __init__(self, status, headers, raw, first_byte_s, total_s):
        self.status, self.headers, self.raw = status, headers, raw
        self.first_byte_s, self.total_s = first_byte_s, total_s

    @property
    def kasc(self):
        return self.headers.get("x-kasc-status")

    def body(self):
        return gzip.decompress(self.raw) if self.headers.get("content-encoding") == "gzip" else self.raw

    def text(self, protocol):
        """The assistant reply, read the way an SDK would."""
        body = self.body().decode()
        if not self.headers.get("content-type", "").startswith("text/event-stream"):
            parsed = json.loads(body)
            if protocol == "anthropic":
                return "\n".join(b["text"] for b in parsed["content"] if b["type"] == "text")
            return parsed["choices"][0]["message"]["content"]
        events = [json.loads(line[5:]) for line in body.splitlines() if line.startswith("data:") and "[DONE]" not in line]
        if protocol == "anthropic":
            return "".join(e["delta"]["text"] for e in events if e["type"] == "content_block_delta")
        return "".join(e["choices"][0]["delta"].get("content") or "" for e in events if e.get("choices"))


class Client:
    def __init__(self, port):
        self.port, self.statuses = port, []

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=REQUEST_TIMEOUT)
        start = time.perf_counter()
        payload = None if body is None else json.dumps(body).encode()
        connection.request(method, path, body=payload, headers={"content-type": "application/json", **(headers or {})})
        response = connection.getresponse()
        raw, first_byte = b"", None
        while chunk := response.read1(65536):
            first_byte = first_byte or time.perf_counter() - start
            raw += chunk
        reply = Reply(response.status, {k.lower(): v for k, v in response.getheaders()}, raw, first_byte,
                      time.perf_counter() - start)
        connection.close()
        if reply.kasc:
            self.statuses.append(reply.kasc)
        return reply

    def anthropic(self, system, user, stream=False, headers=None):
        body = {"model": "claude-haiku-5-5", "max_tokens": 64, "stream": stream,
                "messages": [{"role": "user", "content": user}]}
        if system:
            body["system"] = system
        return self.request("POST", "/v1/messages", body, headers)

    def openai(self, system, user, stream=False, headers=None):
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        body = {"model": "gpt-test", "stream": stream, "messages": messages}
        return self.request("POST", "/v1/chat/completions", body, headers)

    def get_json(self, method, path):
        return json.loads(self.request(method, path).body())


# --- Harness -----------------------------------------------------------------------------------


class Failed(Exception):
    pass


def check(condition, message):
    if not condition:
        raise Failed(message)


def say(line=""):
    print(line, flush=True)


def route_key(system_prompt):
    """Independent re-derivation of kascd's Stage 0 key (no timestamps/UUIDs in these prompts)."""
    normalized = " ".join(system_prompt.split())
    return "sha256:" + hashlib.sha256(f"{normalized}\n".encode()).hexdigest()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def embedder_dir():
    configured = os.environ.get("KASC_EMBEDDER_DIR")
    if configured:
        return Path(configured)
    snapshots = sorted(EMBEDDER_CACHE.glob("*/")) if EMBEDDER_CACHE.is_dir() else []
    check(snapshots, f"no bge-base-en-v1.5 snapshot under {EMBEDDER_CACHE}; set KASC_EMBEDDER_DIR")
    return snapshots[0]


def run(command, **kwargs):
    env = {**os.environ, "PATH": f"{CARGO}:{os.environ['PATH']}", "ORT_DYLIB_PATH": str(ORT_LIBRARY)}
    return subprocess.run(command, cwd=REPO, env=env, capture_output=True, text=True, **kwargs)


def read_traces(path, at_least):
    deadline = time.monotonic() + TRACE_TIMEOUT
    while True:
        lines = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        if len(lines) >= at_least or time.monotonic() > deadline:
            return lines
        time.sleep(0.05)


def hit_line(label, reply, answer):
    return (f"{label:<46} {reply.kasc:<7} stage={reply.headers.get('x-kasc-stage', '-')} "
            f"answer={answer!r} latency_us={reply.headers.get('x-kasc-latency-us')} "
            f"reflex_us={reply.headers.get('x-kasc-reflex-us')} wall_ms={1e3 * reply.total_s:.1f}")


def build_module(env, label):
    result = run([sys.executable, "scripts/kasc_build.py", "--traces", str(env["traces"]), "--route-key", "auto",
                  "--out-dir", str(env["modules"]), "--embedder-dir", str(env["embedder"]),
                  "--reload-url", f"http://127.0.0.1:{env['port']}/v1/reload"])
    for line in (result.stdout + result.stderr).splitlines():
        if not line.startswith(("Warn", "  warnings.warn")):
            say(f"   | {line}")
    check(result.returncode == 0, f"{label}: kasc_build.py exited {result.returncode}")
    built = [p for p in env["modules"].glob("rk-*.kasc")]
    return max(built, key=lambda p: p.stat().st_mtime)


# --- Scenarios ---------------------------------------------------------------------------------


def scenario_1_hybrid_hits(client, upstream):
    say("1. Hybrid HIT (ticket_triage.int8: embedding + structured fields)")
    before = upstream.count()
    body = json.dumps({"ticket": P1_TICKET, **P1_META})
    cases = [
        ("anthropic JSON, fields in the user JSON", client.anthropic(TRIAGE_SYSTEM, body), "anthropic", "P1_URGENT", "0"),
        ("anthropic SSE, fields in X-Kasc-Meta",
         client.anthropic(TRIAGE_SYSTEM, P1_TICKET, stream=True, headers={"x-kasc-meta": json.dumps(P1_META)}),
         "anthropic", "P1_URGENT", "0"),
        ("openai JSON, system message, X-Kasc-Meta",
         client.openai(TRIAGE_SYSTEM, P0_TICKET, headers={"x-kasc-meta": json.dumps(P0_META)}), "openai", "P0_PAGE", "0"),
    ]
    for label, reply, protocol, expected, stage in cases:
        answer = reply.text(protocol)
        say("   " + hit_line(label, reply, answer))
        check(reply.kasc == "HIT" and answer == expected and reply.headers.get("x-kasc-stage") == stage,
              f"{label}: expected HIT {expected} at stage {stage}")
        check(int(reply.headers["x-kasc-reflex-us"]) < 1000, f"{label}: reflex took >= 1 ms")
    check(upstream.count() == before, "a HIT must not call the upstream")
    say(f"   upstream calls during scenario 1: {upstream.count() - before}")
    # Route isolation: the same ticket under no system prompt is another route, so the module
    # never sees it and the upstream answers.
    isolated = client.openai(None, P0_TICKET, headers={"x-kasc-meta": json.dumps(P0_META)})
    check(isolated.kasc == "MISS" and isolated.headers.get("x-kasc-reason") == "no module for this route",
          f"another route must not reach the module: {isolated.kasc} {isolated.headers.get('x-kasc-reason')!r}")
    say(f"   same ticket, no system prompt: {isolated.kasc} reason={isolated.headers.get('x-kasc-reason')!r} "
        f"(route-scoped)")


def scenario_2_pass_through(client, upstream, env):
    say("2. Anthropic pass-through fidelity (OOD, stream, gzip, auth headers)")
    sent_headers = {"accept-encoding": "gzip", "x-api-key": "sk-ant-test-123", "anthropic-version": "2023-06-01",
                    "anthropic-beta": "interleaved-thinking-2025-05-14", "x-kasc-meta": json.dumps(P1_META)}
    reply = client.anthropic(TRIAGE_SYSTEM, TRIAGE_OOD, stream=True, headers=sent_headers)
    call = upstream.last()
    streamed_gap = reply.total_s - reply.first_byte_s
    say(f"   status={reply.kasc} reason={reply.headers.get('x-kasc-reason')!r} content-encoding="
        f"{reply.headers.get('content-encoding')} first_byte_ms={1e3 * reply.first_byte_s:.0f} "
        f"total_ms={1e3 * reply.total_s:.0f}")
    check(reply.kasc == "ABSTAIN", "expected ABSTAIN for an out-of-domain prompt with complete fields")
    check(streamed_gap >= 0.8 * UPSTREAM_STREAM_GAP, f"response looks buffered: only {streamed_gap:.3f}s after first byte")
    check(reply.raw == call["sent"], "client bytes differ from what the upstream sent")
    check(reply.headers.get("x-mock-upstream") == "1", "upstream response header not passed back")
    for name in ("accept-encoding", "x-api-key", "anthropic-version", "anthropic-beta"):
        check(call["headers"].get(name) == sent_headers[name], f"header {name} changed on the way upstream")
    say(f"   upstream saw unchanged: accept-encoding, x-api-key, anthropic-version, anthropic-beta; "
        f"client got {len(reply.raw)} gzip bytes identical to upstream's, reply {reply.text('anthropic')!r}")

    tokens = client.request("POST", "/v1/messages/count_tokens", {"model": "m", "messages": []},
                            {"x-api-key": "sk-ant-test-123"})
    check(json.loads(tokens.body()) == {"input_tokens": 42} and tokens.kasc is None, "count_tokens not passed through")
    check(upstream.last()["path"] == "/v1/messages/count_tokens", "count_tokens did not reach the upstream")
    say(f"   POST /v1/messages/count_tokens passed through: {tokens.body().decode()}")

    trace = [t for t in read_traces(env["traces"], 1) if t["user_text"] == TRIAGE_OOD][-1]
    check(trace["status"] == "ABSTAIN" and trace["upstream_response"] == DEFAULT_REPLY,
          f"trace missing the reassembled reply: {trace['upstream_response']!r}")
    say(f"   traces.jsonl: status={trace['status']} upstream_status={trace['upstream_status']} "
        f"upstream_response={trace['upstream_response']!r} (gzip SSE decoded off the hot path)")


def scenario_3_cold_start(client, upstream, env):
    say("3. One-MISS cold-start loop (MISS -> kasc_build -> reload -> HIT -> OOD ABSTAIN)")
    before = upstream.count()
    claude_code_encoding = {"accept-encoding": "gzip, deflate, br, zstd"}
    miss = client.anthropic(STORE_SYSTEM, STORE_QUESTION, stream=True, headers=claude_code_encoding)
    check(miss.kasc == "MISS", f"expected MISS before any module exists, got {miss.kasc}")
    check(upstream.count() == before + 1, "the MISS did not reach the upstream exactly once")
    check(upstream.last()["headers"]["accept-encoding"] == "gzip, deflate",
          "traced request should drop codings the trace writer cannot decode")
    say(f"   before: {miss.kasc} reason={miss.headers.get('x-kasc-reason')!r} wall_ms={1e3 * miss.total_s:.1f}; "
        f"upstream accept-encoding narrowed 'gzip, deflate, br, zstd' -> 'gzip, deflate'")
    trace = [t for t in read_traces(env["traces"], 2) if t["user_text"] == STORE_QUESTION][-1]
    check(trace["route_key"] == route_key(STORE_SYSTEM), "trace route_key differs from the Stage 0 key")
    check(trace["upstream_response"] == STORE_REPLY, f"trace reply {trace['upstream_response']!r}")
    say(f"   traced route_key={trace['route_key'][:19]}... upstream_response={trace['upstream_response'][:40]!r}...")

    path = build_module(env, "cold start")
    calls = upstream.count()
    for label, text, stream in (("replay, same request (SSE)", STORE_QUESTION, True),
                                ("replay, same request (JSON)", STORE_QUESTION, False),
                                ("lowercased, unpunctuated repeat (cos 0.98)", STORE_REPEAT, False)):
        hit = client.anthropic(STORE_SYSTEM, text, stream=stream)
        answer = hit.text("anthropic")
        say("   " + hit_line(f"after: {label}", hit, answer[:28] + "..."))
        check(hit.kasc == "HIT" and hit.headers.get("x-kasc-stage") == "0" and answer == STORE_REPLY,
              f"{label}: expected HIT at stage 0 with the exact upstream reply")
    check(upstream.count() == calls, "HITs called the upstream")
    say(f"   0 upstream calls for 3 HITs; before MISS {1e3 * miss.total_s:.1f} ms -> after HIT "
        f"{1e3 * hit.total_s:.1f} ms")
    for label, text in (("near miss (cos 0.93, different answer)", STORE_NEAR_MISS), ("unrelated OOD", STORE_OOD)):
        reply = client.anthropic(STORE_SYSTEM, text)
        check(reply.kasc == "ABSTAIN" and reply.text("anthropic") == ORACLE.get(text, DEFAULT_REPLY),
              f"{label}: expected ABSTAIN answered by the upstream, got {reply.kasc}")
        say(f"   {label:<40} {reply.kasc} reason={reply.headers.get('x-kasc-reason')!r} -> upstream answered")
    check(upstream.count() == calls + 2, "ABSTAINs must reach the upstream")
    return path


def scenario_4_ridge(client, upstream, env):
    say("4. Multi-trace ridge loop (30 labelled MISS traces, 3 replies, mixed protocols)")
    before, statuses = upstream.count(), []
    for index, (text, label) in enumerate((t, l) for l, texts in HOME_TRAIN.items() for t in texts):
        send = client.anthropic if index % 2 == 0 else client.openai
        reply = send(HOME_SYSTEM, text, stream=index % 3 == 0, headers={"accept-encoding": "gzip"})
        statuses.append(reply.kasc)
        check(reply.kasc == "MISS" and reply.text("anthropic" if index % 2 == 0 else "openai") == label,
              f"training request {text!r} should go upstream and come back {label!r}")
    check(upstream.count() == before + 30, "every training request must reach the upstream once")
    say(f"   30 requests upstream: {statuses.count('MISS')} MISS (no module on this route; the "
        f"scenario-1 and scenario-3 modules never see it)")
    read_traces(env["traces"], client.statuses.count("MISS") + client.statuses.count("ABSTAIN"))

    path = build_module(env, "ridge")
    calls, correct = upstream.count(), 0
    for text, label in HOME_HELDOUT.items():
        reply = client.openai(HOME_SYSTEM, text)
        answer = reply.text("openai")
        correct += reply.kasc == "HIT" and answer == label
        say("   " + hit_line(f"held-out: {text}", reply, answer))
    check(correct == len(HOME_HELDOUT), f"held-out paraphrases: {correct}/{len(HOME_HELDOUT)} correct HITs")
    check(upstream.count() == calls, "held-out HITs called the upstream")
    for text in HOME_OOD:
        reply = client.anthropic(HOME_SYSTEM, text)
        say(f"   OOD: {text:<42} {reply.kasc} reason={reply.headers.get('x-kasc-reason')!r}")
        check(reply.kasc == "ABSTAIN" and reply.text("anthropic") == DEFAULT_REPLY, f"OOD {text!r} must ABSTAIN")
    check(upstream.count() == calls + len(HOME_OOD), "OOD ABSTAINs must reach the upstream")
    return path


def scenario_5_rollback(client, upstream, env, built):
    say("5. Zero-downtime rm rollback")
    for path in built:
        path.unlink()
    reloaded = client.get_json("POST", "/v1/reload")
    say(f"   rm {', '.join(p.name for p in built)}; POST /v1/reload -> {reloaded}")
    check(reloaded == {"failed": [], "modules": ["ticket_triage.int8"]}, "reload should leave only ticket_triage.int8")
    before = upstream.count()
    reply = client.anthropic(STORE_SYSTEM, STORE_QUESTION)
    say(f"   replay scenario 3: {reply.kasc} reason={reply.headers.get('x-kasc-reason')!r} "
        f"answer from upstream={reply.text('anthropic')[:40]!r}... wall_ms={1e3 * reply.total_s:.1f}")
    check(reply.kasc == "MISS" and reply.text("anthropic") == STORE_REPLY and upstream.count() == before + 1,
          "after rollback the request must MISS and be answered by the upstream")


def scenario_6_observability(client, env):
    say("6. Observability (/health, /v1/stats)")
    health, stats = client.get_json("GET", "/health"), client.get_json("GET", "/v1/stats")
    say(f"   /health   {health}")
    say(f"   /v1/stats {stats}")
    expected = {name: client.statuses.count(name.upper()) for name in ("hit", "miss", "abstain")}
    check({k: stats[k] for k in expected} == expected, f"stats {stats} != client tally {expected}")
    check(stats["trace_dropped"] == 0 and stats["modules"] == ["ticket_triage.int8"], "trace drops or wrong modules")
    check(health["status"] == "ok" and health["modules"] == 1, f"health mismatch: {health}")
    traces = read_traces(env["traces"], expected["miss"] + expected["abstain"])
    check(len(traces) == expected["miss"] + expected["abstain"], f"{len(traces)} trace lines != MISS + ABSTAIN")
    nulls = sum(t["upstream_response"] is None for t in traces)
    check(nulls == 0, f"{nulls} trace lines have upstream_response null")
    say(f"   client tally {expected} matches; {len(traces)} trace lines = MISS + ABSTAIN, 0 with null reply")


def scenario_7_cli(built_copies):
    say("7. CLI and parity gates")
    for path in [TRIAGE_MODULE, *built_copies]:
        result = run([str(KASCD), "inspect", str(path)])
        check(result.returncode == 0, f"kascd inspect {path.name} failed: {result.stderr}")
        lines = result.stdout.splitlines()
        receipt = result.stdout.split("== kasc.receipt ==")[1].split("== tensors")[0]
        regime = json.loads(receipt).get("regime", "research compiler")
        say(f"   kascd inspect {path.name}: {lines[0].split('(')[1].rstrip(')')}; {lines[1]}; regime {regime}")
    result = run([str(KASCD), "bench", str(TRIAGE_MODULE), str(EVAL_INPUTS)])
    for line in result.stdout.splitlines():
        say(f"   | {line}")
    check(result.returncode == 0 and "parity 700/700" in result.stdout, "kascd bench must pass 700/700")


def scenario_8_rust_quality():
    say("8. Rust build quality")
    for command in (["cargo", "fmt", "--check"], ["cargo", "clippy", "--all-targets", "--", "-D", "warnings"],
                    ["cargo", "test"], ["cargo", "build", "--release"]):
        result = run(command, timeout=900)
        output = result.stdout + result.stderr
        warnings = sum(1 for line in output.splitlines() if line.startswith("warning"))
        summary = [line for line in output.splitlines() if line.startswith("test result")]
        say(f"   {' '.join(command):<48} exit={result.returncode} warnings={warnings} {' | '.join(summary)}")
        check(result.returncode == 0 and warnings == 0, f"{' '.join(command)} failed or warned:\n{output[-3000:]}")


# --- Main --------------------------------------------------------------------------------------


def start_kascd(env):
    log = open(env["work"] / "kascd.log", "w")
    process = subprocess.Popen(
        [str(KASCD), "serve", "--home", str(env["work"]), "--listen", f"127.0.0.1:{env['port']}",
         "--upstream", env["upstream_url"], "--embedder-dir", str(env["embedder"]),
         "--canary-rate", "0",  # no canaries: the scenarios count upstream calls
         "--no-compile"],  # kasc_build.py is the compiler under test here
        env={**os.environ, "ORT_DYLIB_PATH": str(ORT_LIBRARY)}, stdout=log, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + STARTUP_TIMEOUT
    while time.monotonic() < deadline:
        check(process.poll() is None, f"kascd exited at startup; see {env['work'] / 'kascd.log'}")
        try:
            with socket.create_connection(("127.0.0.1", env["port"]), timeout=1):
                return process
        except OSError:
            time.sleep(0.1)
    raise Failed("kascd did not start listening")


def main():
    for required in (TRIAGE_MODULE, EVAL_INPUTS, ORT_LIBRARY):
        if not required.exists():
            print(f"verify: missing {required.relative_to(REPO)}; see README Setup", file=sys.stderr)
            return 1
    say("0. cargo build --release")
    build = run(["cargo", "build", "--release"], timeout=900)
    if build.returncode != 0:
        print(build.stderr, file=sys.stderr)
        return 1

    work = Path(tempfile.mkdtemp(prefix="kasc-v0-"))
    (work / "modules").mkdir()
    shutil.copy(TRIAGE_MODULE, work / "modules")
    upstream = Upstream()
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(upstream))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    env = {"work": work, "modules": work / "modules", "traces": work / "traces.jsonl", "port": free_port(),
           "upstream_url": f"http://127.0.0.1:{server.server_port}", "embedder": embedder_dir()}
    kascd, passed = None, 0
    try:
        kascd = start_kascd(env)
        client = Client(env["port"])
        say(f"   kascd (release) on :{env['port']} -> mock upstream :{server.server_port} "
            f"(delay {1e3 * UPSTREAM_DELAY:.0f} ms); work dir {work}")
        scenario_1_hybrid_hits(client, upstream)
        passed += 1
        scenario_2_pass_through(client, upstream, env)
        passed += 1
        cold = scenario_3_cold_start(client, upstream, env)
        passed += 1
        ridge = scenario_4_ridge(client, upstream, env)
        passed += 1
        copies = []
        for path in (cold, ridge):
            copies.append(work / path.name)
            shutil.copy(path, copies[-1])
            say(f"   built {path.name}: {path.stat().st_size} bytes")
        scenario_5_rollback(client, upstream, env, [cold, ridge])
        passed += 1
        scenario_6_observability(client, env)
        passed += 1
        kascd.terminate()
        kascd.wait(timeout=10)
        scenario_7_cli(copies)
        passed += 1
        scenario_8_rust_quality()
        passed += 1
    except Failed as failure:
        say(f"FAIL: {failure}")
        say(f"   kascd log: {work / 'kascd.log'}")
        return 1
    finally:
        if kascd and kascd.poll() is None:
            kascd.terminate()
            kascd.wait(timeout=10)
        server.shutdown()
    say(f"PASS: {passed}/8 scenarios")
    shutil.rmtree(work)
    return 0


if __name__ == "__main__":
    sys.exit(main())
