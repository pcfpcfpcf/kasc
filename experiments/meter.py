"""A spending meter: a local pass-through to the Anthropic API that records what every call costs
and refuses a call that could take the spend past a cap (experiment U1).

    meter = Meter(cap_usd, log_path, upstream="https://api.anthropic.com")
    ports = meter.start({"upstream": 0, "compiler": 0})   # {tag: bound port}, one listener per tag
    meter.spent(); meter.refused; meter.stop()

Each listener forwards `POST <path>` to the upstream with the caller's headers, so the caller's own
key is used, and streams the reply back as it arrives, chunked on a keep-alive connection. A call is let through only if the spend so
far, plus the worst case of every call in flight, plus this call's worst case stays within the cap.
A call's worst case bounds its input by the request's bytes and its output by its `max_tokens`.
A refused call gets HTTP 402 with an Anthropic-shaped error.

One JSON line per call goes to `log_path`: the listener's tag, the caller's `x-u1-id` header (not
forwarded), start and end times, status, usage and cost. Usage is read from the JSON reply or from
the `message_start` and `message_delta` events of a streamed one.
"""

import http.client
import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

# USD per million tokens, list prices for claude-opus-5-5 (experiments/batches.py), and the cache
# write (5-minute) and read multipliers of the input price.
from experiments.batches import PRICE_IN, PRICE_OUT

CACHE_WRITE, CACHE_READ = 1.25, 0.05
ID_HEADER = "x-u1-id"
# Not forwarded: hop-by-hop headers, the ones the forwarder sets itself, and the caller's id. The
# reply is asked for unencoded so its usage can be read.
DROPPED_REQUEST_HEADERS = {"host", "content-length", "connection", "keep-alive", "transfer-encoding",
                           "accept-encoding", "proxy-authorization", ID_HEADER}
DROPPED_REPLY_HEADERS = {"content-length", "connection", "keep-alive", "transfer-encoding", "content-encoding"}
FRAMING_TOKENS = 64
# Pending connections a listener queues: more than the callers open at once (the standard
# library's 5 refuses a burst).
LISTEN_BACKLOG = 128
# What a keep-alive connection the upstream has closed while idle raises on its next use.
STALE = (http.client.RemoteDisconnected, ConnectionResetError, BrokenPipeError)
UPSTREAM_TIMEOUT_S = 300
CHUNK_BYTES = 1 << 14


def call_cost(usage):
    """USD of one call at list prices."""
    tokens = (usage.get("input_tokens") or 0) * PRICE_IN \
        + (usage.get("cache_creation_input_tokens") or 0) * PRICE_IN * CACHE_WRITE \
        + (usage.get("cache_read_input_tokens") or 0) * PRICE_IN * CACHE_READ \
        + (usage.get("output_tokens") or 0) * PRICE_OUT
    return tokens / 1e6


def worst_case(body):
    """At least what the call can cost: every byte an input token, every allowed output token used."""
    try:
        max_tokens = int(json.loads(body).get("max_tokens") or 0)
    except (ValueError, AttributeError):
        max_tokens = 0
    return ((len(body) + FRAMING_TOKENS) * PRICE_IN + max_tokens * PRICE_OUT) / 1e6


def usage_of(body, event_stream):
    """The usage of a reply: the JSON body's, or the sum of a stream's message_start and
    message_delta usage (the delta's output_tokens is the running total)."""
    if not event_stream:
        try:
            return json.loads(body).get("usage") or {}
        except (ValueError, AttributeError):
            return {}
    usage = {}
    for line in body.decode("utf-8", "replace").splitlines():
        if not line.startswith("data:"):
            continue
        try:
            event = json.loads(line[5:])
        except ValueError:
            continue
        if event.get("type") == "message_start":
            usage.update(event.get("message", {}).get("usage") or {})
        elif event.get("type") == "message_delta":
            usage.update({k: v for k, v in (event.get("usage") or {}).items() if v is not None})
    return usage


class Connections:
    """Idle keep-alive connections to the upstream, reused so that a call does not pay a new TLS
    handshake; a connection whose reply was not read to the end is dropped."""

    def __init__(self, upstream):
        parts = urlsplit(upstream)
        self.secure, self.host, self.port = parts.scheme == "https", parts.hostname, parts.port
        self.idle = queue.LifoQueue()

    def take(self):
        """(a connection, whether it was used before)."""
        try:
            return self.idle.get_nowait(), True
        except queue.Empty:
            return self.new(), False

    def new(self):
        kind = http.client.HTTPSConnection if self.secure else http.client.HTTPConnection
        return kind(self.host, self.port, timeout=UPSTREAM_TIMEOUT_S)

    def give_back(self, connection):
        self.idle.put(connection)

    def close(self):
        while not self.idle.empty():
            self.idle.get_nowait().close()


class Listener(ThreadingHTTPServer):
    request_queue_size = LISTEN_BACKLOG
    daemon_threads = True


class Meter:
    def __init__(self, cap_usd, log_path, upstream="https://api.anthropic.com"):
        self.cap = cap_usd
        self.upstream = upstream.rstrip("/")
        self.log_path = log_path
        self.refused = 0
        self._spent = 0.0
        self._in_flight = 0.0
        self._lock = threading.Lock()
        self._log = open(log_path, "a", encoding="utf-8")
        self._connections = Connections(self.upstream)
        self._prefix = urlsplit(self.upstream).path
        self._servers = []

    def spent(self):
        with self._lock:
            return self._spent

    def start(self, ports):
        """One listener per tag on 127.0.0.1 (port 0: any free port); returns {tag: port}."""
        bound = {}
        for tag, port in ports.items():
            server = Listener(("127.0.0.1", port), self._handler(tag))
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self._servers.append(server)
            bound[tag] = server.server_address[1]
        return bound

    def stop(self):
        for server in self._servers:
            server.shutdown()
            server.server_close()
        self._connections.close()
        self._log.close()

    def _reserve(self, worst):
        with self._lock:
            if self._spent + self._in_flight + worst > self.cap:
                self.refused += 1
                return False
            self._in_flight += worst
            return True

    def _settle(self, worst, usd, record):
        with self._lock:
            self._in_flight -= worst
            self._spent += usd
            record["spent_usd"] = round(self._spent, 6)
            self._log.write(json.dumps(record) + "\n")
            self._log.flush()

    def _handler(self, tag):
        meter = self

        class Forward(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("content-length") or 0))
                record = {"tag": tag, "id": self.headers.get(ID_HEADER), "path": self.path, "t0": time.time()}
                worst = worst_case(body)
                if not meter._reserve(worst):
                    self._send_error(402, "budget_exhausted", f"the meter's cap of ${meter.cap:.2f} is reached")
                    with meter._lock:
                        meter._log.write(json.dumps(record | {"status": 402, "refused": True}) + "\n")
                        meter._log.flush()
                    return
                usd = 0.0
                try:
                    usd = self._forward(body, record)
                except (http.client.HTTPException, OSError) as error:
                    replied = "status" in record  # the reply's head went out: the caller sees a cut reply
                    record |= {"status": record.get("status", 0), "error": f"{type(error).__name__}: {error}"}
                    self.close_connection = True
                    if not replied:
                        try:
                            self._send_error(502, "meter_upstream_error", str(error))
                        except OSError:
                            pass
                finally:
                    record["t1"] = time.time()
                    meter._settle(worst, usd, record)

            def _forward(self, body, record):
                headers = {k: v for k, v in self.headers.items() if k.lower() not in DROPPED_REQUEST_HEADERS}
                connection, reused = meter._connections.take()
                try:
                    connection.request("POST", meter._prefix + self.path, body=body, headers=headers)
                    reply = connection.getresponse()
                except STALE:
                    if not reused:
                        raise
                    connection.close()  # the upstream closed an idle connection: one more try on a new one
                    connection = meter._connections.new()
                    connection.request("POST", meter._prefix + self.path, body=body, headers=headers)
                    reply = connection.getresponse()
                self.send_response(reply.status)
                for name, value in reply.getheaders():
                    if name.lower() not in DROPPED_REPLY_HEADERS:
                        self.send_header(name, value)
                self.send_header("transfer-encoding", "chunked")
                self.end_headers()
                record["status"] = reply.status
                received, caller_gone = bytearray(), False
                while True:
                    chunk = reply.read1(CHUNK_BYTES)
                    received += chunk
                    if caller_gone:
                        if not chunk:
                            break
                        continue  # read on: the call is billed in full, so its usage is needed
                    try:
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))  # the empty chunk ends the reply
                        self.wfile.flush()
                    except OSError:
                        caller_gone = record["caller_gone"] = True
                        self.close_connection = True
                    if not chunk:
                        break
                if reply.isclosed() and not reply.will_close:
                    meter._connections.give_back(connection)
                else:
                    connection.close()
                event_stream = "text/event-stream" in (reply.getheader("content-type") or "")
                usage = usage_of(bytes(received), event_stream)
                record["usage"] = usage
                if reply.status >= 400:
                    record["error"] = bytes(received[:300]).decode("utf-8", "replace")
                usd = call_cost(usage)
                record["usd"] = usd
                return usd

            def _send_error(self, status, kind, message):
                payload = json.dumps({"type": "error", "error": {"type": kind, "message": message}}).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        return Forward
