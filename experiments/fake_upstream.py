"""A stand-in for the Anthropic Messages API, for U1's dry run and tests: bills nothing.

    server, port = serve(answers, delay_s)   # answers: {(system, user text): reply}

An application request (one with a system prompt) is answered with `answers[(system, user)]`, or
"?" when unknown. A request without one is the compile worker's synthesis prompt, answered with an
`embed_head` spec. Replies stream when asked to. Usage counts a token per 4 bytes in and 5 out, so
a meter in front of it has something to add up. Each reply waits `delay_s`, as an LLM would, so a
compiler behind a proxy has time to act while traffic flows.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler

from experiments.meter import Listener

SYNTHESIS_REPLY = 'Here is the spec:\n```json\n{"template": "embed_head"}\n```'
OUTPUT_TOKENS = 5


def message(text, input_tokens):
    return {"id": "msg_fake", "type": "message", "role": "assistant", "model": "fake",
            "content": [{"type": "text", "text": text}], "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": input_tokens, "output_tokens": OUTPUT_TOKENS}}


def events(text, input_tokens):
    start = message("", input_tokens) | {"content": [], "stop_reason": None}
    start["usage"]["output_tokens"] = 1
    sequence = [("message_start", {"type": "message_start", "message": start}),
                ("content_block_start", {"type": "content_block_start", "index": 0,
                                         "content_block": {"type": "text", "text": ""}}),
                ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                         "delta": {"type": "text_delta", "text": text}}),
                ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                                   "usage": {"output_tokens": OUTPUT_TOKENS}}),
                ("message_stop", {"type": "message_stop"})]
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in sequence)


def text_of(content):
    return content if isinstance(content, str) else "\n".join(b.get("text", "") for b in content)


def serve(answers, delay_s=0.0):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("content-length") or 0))
            request = json.loads(body)
            system = text_of(request.get("system") or "")
            user = text_of(request["messages"][-1]["content"])
            text = answers.get((system, user), "?") if system else SYNTHESIS_REPLY
            tokens = len(body) // 4
            time.sleep(delay_s)
            if request.get("stream"):
                payload, content_type = events(text, tokens).encode(), "text/event-stream"
            else:
                payload, content_type = json.dumps(message(text, tokens)).encode(), "application/json"
            self.send_response(200)
            self.send_header("content-type", content_type)
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = Listener(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]
