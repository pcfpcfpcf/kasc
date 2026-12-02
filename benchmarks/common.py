"""Shared harness for the four kascd benchmarks (docs/V1_DESIGN.md section 7).

A benchmark is a `Benchmark`: one route (system prompt), its classes, and five item lists drawn
by a generator whose phrase pools are split so held-out wording never appears in training:

    train    traffic the background compiler learns from
    warmup   more traffic of the same kind, sent while the new module is in shadow
    heldout  in-domain probes, unseen wording (>= 300)
    ood      probes the module was not built for (>= 150)

`run()` drives a live release kascd against an oracle mock upstream, the production path:

1. traffic: kascd with `--no-compile`; every train item is a MISS and lands in traces.jsonl;
2. compile: kascd restarted with its background compiler on; it tails the log from the start,
   runs scripts/kasc_compile_worker.py once and mounts the module in shadow (or refuses it);
3. shadow: warmup items until the lifecycle promotes the module to active (or gives up);
4. eval: heldout and ood probes, shuffled; each response's X-Kasc-* headers are recorded.

The oracle upstream answers every item with its own reply (the generator's label, or free text
for OOD) and counts calls, so a HIT that reached the upstream would show. The receipt is one JSON
object; `gates()` judges it against the thresholds below.
"""

import hashlib
import http.client
import json
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
KASCD = REPO / "target" / "release" / "kascd"
WORKER = REPO / "scripts" / "kasc_compile_worker.py"
REPLAY = Path(__file__).resolve().parent / "replay_spec.py"
RECEIPTS = Path(__file__).resolve().parent / "receipts"
SPECS = Path(__file__).resolve().parent / "specs"

HELDOUT_SHARE = 0.35  # share of every phrase pool reserved for held-out items
CANARY_RATE = 0.02
COMPILE_INTERVAL_MS = 200
STARTUP_TIMEOUT_S = 120
COMPILE_TIMEOUT_S = 600
REQUEST_TIMEOUT_S = 60
MAX_WARMUP_ROUNDS = 3  # passes over the warmup items before giving up on promotion
MODEL = "claude-haiku-5-5"
MAX_TOKENS = 16
EVAL_SEED = 7

# Benchmark gates: the Reality Gate's thresholds, now on live held-out traffic.
MIN_ACCURACY = 0.93
MIN_COVERAGE = 0.50
MAX_CRITICAL_ERROR = 0.005
MIN_OOD_ABSTAIN = 0.95
MIN_HELDOUT = 300
MIN_OOD = 150


@dataclass
class Item:
    text: str  # the user message exactly as sent
    reply: str  # what the oracle upstream answers
    slice: str = ""  # for per-slice reporting (e.g. a public dataset's name)


@dataclass
class Benchmark:
    name: str
    title: str
    system: str
    classes: list
    critical: list
    train: list
    warmup: list
    heldout: list
    ood: list
    spec: str | None = None  # benchmarks/specs/<spec>.json, replayed as the compiler LLM's answer
    gated: tuple = ("recurring",)  # held-out slices the accuracy and coverage gates read
    critical_also: tuple = ()  # more slices the critical gate reads (it always reads gated and ood)
    sources: list = field(default_factory=list)
    notes: str = ""


# --- Generators --------------------------------------------------------------------------------


def split_pool(rng, pool, share=HELDOUT_SHARE):
    """(train part, held-out part) of a phrase pool, disjoint, both non-empty."""
    order = rng.permutation(len(pool))
    cut = min(max(1, int(round(len(pool) * (1 - share)))), len(pool) - 1)
    return [pool[i] for i in order[:cut]], [pool[i] for i in order[cut:]]


def split_pools(rng, pools):
    """{name: list} -> ({name: train part}, {name: held-out part})."""
    halves = {name: split_pool(rng, pool) for name, pool in sorted(pools.items())}
    return {n: h[0] for n, h in halves.items()}, {n: h[1] for n, h in halves.items()}


def pick(rng, pool):
    return pool[rng.integers(len(pool))]


def fill(rng, template, pools):
    """Fills every {slot} in `template` from `pools[slot]`."""
    import string

    slots = {name for _, name, _, _ in string.Formatter().parse(template) if name}
    return template.format(**{slot: pick(rng, pools[slot]) for slot in slots})


def add_typos(rng, text, max_typos=2):
    chars = list(text)
    for _ in range(rng.integers(1, max_typos + 1)):
        letters = [i for i, c in enumerate(chars[:-1]) if c.isalpha() and chars[i + 1].isalpha()]
        if not letters:
            break
        i = letters[rng.integers(len(letters))]
        chars[i], chars[i + 1] = chars[i + 1], chars[i]
    return "".join(chars)


def noisy(rng, text, typo_share=0.2, lower_share=0.3, capital_share=0.3):
    if rng.random() < typo_share:
        text = add_typos(rng, text)
    roll = rng.random()
    if roll < lower_share:
        text = text.lower()
    elif roll < lower_share + capital_share:
        text = text[0].upper() + text[1:]
    return text


def distinct(items, count, seen=None):
    """The first `count` items whose text is new (across `seen`, which is updated)."""
    seen = set() if seen is None else seen
    out = []
    for item in items:
        if item.text not in seen:
            seen.add(item.text)
            out.append(item)
            if len(out) == count:
                break
    return out


class Composer:
    """Class templates (sentence patterns) and slot pools, each split once into train and held-out
    parts.

    draw(rng, patterns, content, count, seen) composes `count` new items. `patterns` picks the side
    of the templates, `content` the side of every slot filler, opener and closer:

        ("train", "train")      training traffic
        ("train", "heldout")    recurring: known request patterns, all-new content (gated)
        ("heldout", "heldout")  novel: unseen patterns and content (reported, not gated)
    """

    def __init__(self, rng, templates, slots, openers=("", ""), closers=("", "")):
        self.templates = {label: split_pool(rng, pool) for label, pool in templates.items()}
        self.slots = {name: split_pool(rng, pool) for name, pool in slots.items()}
        self.openers, self.closers = split_pool(rng, list(openers)), split_pool(rng, list(closers))

    def compose(self, rng, label, patterns, content):
        p, c = SIDES[patterns], SIDES[content]
        text = fill(rng, pick(rng, self.templates[label][p]), {n: pool[c] for n, pool in self.slots.items()})
        opener, closer = pick(rng, self.openers[c]), pick(rng, self.closers[c])
        return " ".join(part for part in (opener, text, closer) if part)

    def draw(self, rng, patterns, content, count, seen, reply=lambda label, text: label, finish=None, mix=None,
             slice=""):
        labels = list(self.templates)
        weights = np.array([mix[label] for label in labels], dtype=float) if mix else np.ones(len(labels))
        weights = weights / weights.sum()
        out, tries = [], 0
        while len(out) < count:
            tries += 1
            if tries > 200 * count:
                raise ValueError(f"cannot compose {count} distinct {patterns}/{content} items; pools too small")
            label = labels[rng.choice(len(labels), p=weights)]
            text = self.compose(rng, label, patterns, content)
            text = finish(rng, text) if finish else noisy(rng, text)
            if text not in seen:
                seen.add(text)
                out.append(Item(text, reply(label, text), slice))
        return out


SIDES = {"train": 0, "heldout": 1}
RECURRING, NOVEL = "recurring", "novel"


def open_ended(label, text):
    return free_text_reply(text)


def free_text_reply(text):
    """An open-ended answer that never repeats, as an LLM's would not."""
    digest = hashlib.sha256(text.encode()).hexdigest()[:8]
    return f"Here is a considered answer ({digest}): it depends on the context; let's walk through it."


# --- Oracle upstream ---------------------------------------------------------------------------


class Oracle:
    def __init__(self, items):
        self.replies = {}
        for item in items:
            known = self.replies.setdefault(item.text, item.reply)
            if known != item.reply:
                raise ValueError(f"generator gave one text two replies: {item.text!r}")
        self.calls, self.lock = 0, threading.Lock()
        self.unknown = 0

    def answer(self, text):
        with self.lock:
            self.calls += 1
            if text not in self.replies:
                self.unknown += 1
        return self.replies.get(text, free_text_reply(text))


def start_oracle(oracle):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
            content = (body.get("messages") or [{}])[-1].get("content")
            if isinstance(content, list):
                content = "\n".join(block.get("text", "") for block in content)
            reply = oracle.answer(content or "")
            message = json.dumps({"id": "msg_oracle", "type": "message", "role": "assistant",
                                  "model": body.get("model", MODEL), "content": [{"type": "text", "text": reply}],
                                  "stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 1}})
            data = message.encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


# --- kascd -------------------------------------------------------------------------------------


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Kascd:
    def __init__(self, home, upstream, compile_on):
        self.listen = f"127.0.0.1:{free_port()}"
        self.log = open(home / "bench-kascd.log", "ab")
        command = [str(KASCD), "serve", "--home", str(home), "--listen", self.listen, "--upstream", upstream,
                   "--canary-rate", str(CANARY_RATE), "--compile-interval-ms", str(COMPILE_INTERVAL_MS)]
        if not compile_on:
            command.append("--no-compile")
        self.process = subprocess.Popen(command, stdout=self.log, stderr=subprocess.STDOUT)
        self.connection = None
        deadline = time.monotonic() + STARTUP_TIMEOUT_S
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"kascd exited {self.process.returncode}; see {home / 'bench-kascd.log'}")
            try:
                if self.get("/health")["status"] == "ok":
                    return
            except (OSError, ValueError, KeyError, http.client.HTTPException):
                self.connection = None
                time.sleep(0.1)
        raise RuntimeError("kascd did not answer /health in time")

    def connect(self):
        if self.connection is None:
            host, port = self.listen.split(":")
            self.connection = http.client.HTTPConnection(host, int(port), timeout=REQUEST_TIMEOUT_S)
        return self.connection

    def request(self, method, path, body=None, headers=None):
        for attempt in (0, 1):
            try:
                connection = self.connect()
                connection.request(method, path, body=body, headers=headers or {})
                response = connection.getresponse()
                return response, response.read()
            except (OSError, http.client.HTTPException):
                self.connection = None
                if attempt:
                    raise

    def get(self, path):
        return json.loads(self.request("GET", path)[1])

    def chat(self, system, text):
        body = json.dumps({"model": MODEL, "max_tokens": MAX_TOKENS, "system": system,
                           "messages": [{"role": "user", "content": text}]})
        started = time.perf_counter()
        response, raw = self.request("POST", "/v1/messages", body, {"content-type": "application/json",
                                                                     "x-api-key": "bench"})
        elapsed_ms = (time.perf_counter() - started) * 1000
        if response.status != 200:
            raise RuntimeError(f"kascd answered {response.status}: {raw[:200]!r}")
        answer = "".join(block.get("text", "") for block in json.loads(raw).get("content", []))
        header = {k.lower(): v for k, v in response.getheaders()}
        return {"status": header.get("x-kasc-status"), "answer": answer.strip(), "e2e_ms": elapsed_ms,
                "latency_us": int(header.get("x-kasc-latency-us", 0)),
                "reflex_us": int(header.get("x-kasc-reflex-us", 0)), "reason": header.get("x-kasc-reason")}

    def modules(self):
        return self.get("/v1/modules")["modules"]

    def stop(self):
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.log.close()


# --- Run ---------------------------------------------------------------------------------------


def say(line=""):
    print(line, file=sys.stderr, flush=True)


def write_config(home, bench, compiler_argv):
    """The [compiler] table: a real LLM CLI if given, else the recorded spec, else analytic."""
    lines = []
    if compiler_argv:
        argv, synthesis = compiler_argv, f"command: {' '.join(compiler_argv)}"
    elif bench.spec:
        argv = [sys.executable, str(REPLAY), str(SPECS / f"{bench.spec}.json")]
        synthesis = f"recorded spec benchmarks/specs/{bench.spec}.json"
    else:
        argv, synthesis = None, "analytic"
    if argv:
        lines += ["[compiler]", 'backend = "command"', f"argv = {json.dumps(argv)}",
                  f'python = {json.dumps(sys.executable)}']
    else:
        lines += ["[compiler]", 'backend = "analytic"', f'python = {json.dumps(sys.executable)}']
    (home / "config.toml").write_text("\n".join(lines) + "\n")
    return synthesis


def wait_for_module(kascd, home, timeout_s):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        rows = kascd.modules()
        if rows:
            return rows[0], None
        refused = sorted((home / "archive").glob("*.refused.*.json"))
        if refused:
            return None, json.loads(refused[-1].read_text())
        time.sleep(0.5)
    return None, {"reason": f"no module and no refusal after {timeout_s} s"}


def percentile(values, q):
    return float(np.percentile(values, q)) if values else None


def evaluate(bench, results):
    """Metrics over the eval responses; `results` pairs each probe with kascd's answer."""
    def rate(numerator, denominator):
        return numerator / denominator if denominator else None

    ood = [(i, r) for i, r in results if i.slice == "ood"]
    heldout = [(i, r) for i, r in results if i.slice in bench.gated]
    hits = [(i, r) for i, r in heldout if r["status"] == "HIT"]
    correct = sum(r["answer"] == i.reply for i, r in hits)
    # The Reality Gate's definition: critical misses (the truth is critical, the module answered
    # something else) per probe, over the gated slices, OOD and `critical_also`.
    judged = [(i, r) for i, r in results if i.slice in (*bench.gated, "ood", *bench.critical_also)]
    critical_probes = [(i, r) for i, r in judged if i.reply in bench.critical]
    critical_misses = [(i, r) for i, r in critical_probes if r["status"] == "HIT" and r["answer"] != i.reply]
    all_hits = [r for _, r in results if r["status"] == "HIT"]
    coverage = rate(len(hits), len(heldout))
    metrics = {
        "gated_slices": list(bench.gated), "heldout_probes": len(heldout), "ood_probes": len(ood),
        "coverage": coverage,
        "accuracy": rate(correct, len(hits)),
        "critical_slices": sorted({*bench.gated, "ood", *bench.critical_also}),
        "critical_probes": len(critical_probes),
        "critical_error_rate": rate(len(critical_misses), len(judged)) if bench.critical else None,
        "critical_miss_rate": rate(len(critical_misses), len(critical_probes)),
        "critical_misses": [{"text": i.text[:200], "truth": i.reply, "answer": r["answer"]} for i, r in critical_misses],
        "ood_abstain": rate(sum(r["status"] != "HIT" for _, r in ood), len(ood)),
        "reflex_us_p50": percentile([r["reflex_us"] for r in all_hits], 50),
        "reflex_us_p99": percentile([r["reflex_us"] for r in all_hits], 99),
        "hit_latency_ms_p50": percentile([r["latency_us"] / 1000 for r in all_hits], 50),
        "hit_e2e_ms_p50": percentile([r["e2e_ms"] for r in all_hits], 50),
        "hit_e2e_ms_p99": percentile([r["e2e_ms"] for r in all_hits], 99),
        "upstream_e2e_ms_p50": percentile([r["e2e_ms"] for _, r in results if r["status"] != "HIT"], 50),
        "spend_saved": coverage * (1 - CANARY_RATE) if coverage is not None else None,
    }
    slices = {}
    for name in sorted({i.slice for i, _ in results if i.slice != "ood"}):
        rows = [(i, r) for i, r in results if i.slice == name]
        answered = [(i, r) for i, r in rows if r["status"] == "HIT"]
        critical = [(i, r) for i, r in rows if i.reply in bench.critical]
        slices[name] = {"probes": len(rows), "coverage": rate(len(answered), len(rows)),
                        "accuracy": rate(sum(r["answer"] == i.reply for i, r in answered), len(answered)),
                        "critical_probes": len(critical),
                        "critical_misses": sum(r["status"] == "HIT" and r["answer"] != i.reply for i, r in critical)}
    metrics["slices"] = slices
    wrong = [(i, r) for i, r in hits if r["answer"] != i.reply]
    metrics["errors_sample"] = [{"text": i.text[:200], "truth": i.reply, "answer": r["answer"]} for i, r in wrong[:20]]
    ood_hits = [(i, r) for i, r in ood if r["status"] == "HIT"]
    metrics["ood_hits_sample"] = [{"text": i.text[:200], "answer": r["answer"]} for i, r in ood_hits[:20]]
    return metrics


def gates(receipt):
    m = receipt.get("metrics") or {}

    def gate(name, value, threshold, passed):
        return {"name": name, "value": value, "threshold": threshold, "passed": bool(passed)}

    def at_least(name, value, minimum):
        return gate(name, value, f">= {minimum}", value is not None and value >= minimum)

    life = receipt.get("lifecycle") or {}
    return [
        gate("compiled_in_shadow", receipt.get("compile", {}).get("module"), "a module", life.get("born") == "shadow"),
        gate("promoted_active", life.get("mode"), "active", life.get("mode") == "active"),
        at_least("heldout_probes", m.get("heldout_probes"), MIN_HELDOUT),
        at_least("ood_probes", m.get("ood_probes"), MIN_OOD),
        at_least("accuracy", m.get("accuracy"), MIN_ACCURACY),
        at_least("coverage", m.get("coverage"), MIN_COVERAGE),
        gate("critical_error_rate", m.get("critical_error_rate", "no critical class"), f"< {MAX_CRITICAL_ERROR}",
             m.get("critical_probes") == 0 or (m.get("critical_error_rate") is not None
                                               and m["critical_error_rate"] < MAX_CRITICAL_ERROR)),
        at_least("ood_abstain", m.get("ood_abstain"), MIN_OOD_ABSTAIN),
        gate("hits_never_upstream", receipt.get("upstream", {}).get("unexplained_calls"), "0",
             receipt.get("upstream", {}).get("unexplained_calls") == 0),
    ]


def host():
    try:
        cpu = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
    except (OSError, StopIteration):
        cpu = platform.processor()
    return {"cpu": cpu, "cores": os.cpu_count(), "load_avg_1m": round(os.getloadavg()[0], 2),
            "kernel": platform.release(), "python": platform.python_version()}


def git_commit():
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run(bench, compiler_argv=None, keep_home=False):
    """Runs one benchmark end to end; returns its receipt (gates included)."""
    if not KASCD.exists():
        raise SystemExit(f"{KASCD} not found: run `cargo build --release` first")
    for name, items in (("train", bench.train), ("warmup", bench.warmup), ("heldout", bench.heldout),
                        ("ood", bench.ood)):
        if not items:
            raise ValueError(f"{bench.name}: empty {name} set")
    texts = {name: {i.text for i in items} for name, items in
             (("train", bench.train + bench.warmup), ("heldout", bench.heldout), ("ood", bench.ood))}
    overlap = (texts["train"] & texts["heldout"]) | (texts["train"] & texts["ood"])
    if overlap:
        raise ValueError(f"{bench.name}: {len(overlap)} probe text(s) also in training traffic")

    oracle = Oracle(bench.train + bench.warmup + bench.heldout + bench.ood)
    server = start_oracle(oracle)
    upstream = f"http://127.0.0.1:{server.server_address[1]}"
    home = Path(tempfile.mkdtemp(prefix=f"kasc-bench-{bench.name}-"))
    started = time.time()
    receipt = {"_started": started, "benchmark": bench.name, "title": bench.title, "kascd_commit": git_commit(),
               "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)), "host": host(),
               "system_prompt": bench.system, "classes": bench.classes, "critical": bench.critical,
               "sources": bench.sources, "notes": bench.notes, "canary_rate": CANARY_RATE,
               "counts": {"train": len(bench.train), "warmup": len(bench.warmup), "heldout": len(bench.heldout),
                          "ood": len(bench.ood)}}
    kascd = None
    try:
        receipt["synthesis"] = write_config(home, bench, compiler_argv)
        say(f"[{bench.name}] traffic: {len(bench.train)} requests through kascd (--no-compile)")
        kascd = Kascd(home, upstream, compile_on=False)
        for item in bench.train:
            kascd.chat(bench.system, item.text)
        kascd.stop()

        say(f"[{bench.name}] compile: background compiler, synthesis = {receipt['synthesis']}")
        compile_started = time.monotonic()
        kascd = Kascd(home, upstream, compile_on=True)
        row, refusal = wait_for_module(kascd, home, COMPILE_TIMEOUT_S)
        receipt["compile"] = {"seconds": round(time.monotonic() - compile_started, 1)}
        if row is None:
            receipt["compile"]["refused"] = refusal
            say(f"[{bench.name}] refused: {refusal.get('reason')}")
            return finish(receipt, kascd, home, keep_home, oracle)
        module_path = home / "modules" / f"{row['name']}.kasc"
        receipt["compile"] |= {"module": row["name"], "template": row["template"], "regime": row["regime"],
                               "size_bytes": row["size_bytes"], "reality_gate": read_gates(module_path)}
        receipt["lifecycle"] = {"born": row["mode"]}
        say(f"[{bench.name}] mounted {row['name']} ({row['template']}) in {row['mode']}, "
            f"{row['size_bytes'] / 1024:.1f} KB, after {receipt['compile']['seconds']} s")

        sent = 0
        for _ in range(MAX_WARMUP_ROUNDS):
            for item in bench.warmup:
                kascd.chat(bench.system, item.text)
                sent += 1
                if sent % 10 == 0 and kascd.modules()[0]["mode"] == "active":
                    break
            else:
                continue
            break
        rows = kascd.modules()
        row = rows[0] if rows else {}
        receipt["lifecycle"] |= {"mode": row.get("mode", "archived"), "reason": row.get("reason"),
                                 "shadow": row.get("shadow"), "warmup_requests": sent}
        say(f"[{bench.name}] shadow: {sent} warmup requests -> {receipt['lifecycle']['mode']} "
            f"({receipt['lifecycle']['reason']})")
        if receipt["lifecycle"]["mode"] != "active":
            return finish(receipt, kascd, home, keep_home, oracle)

        probes = [Item(i.text, i.reply, i.slice or RECURRING) for i in bench.heldout] + \
                 [Item(i.text, i.reply, "ood") for i in bench.ood]
        order = np.random.default_rng(EVAL_SEED).permutation(len(probes))
        stats_before, calls_before = kascd.get("/v1/stats"), oracle.calls
        say(f"[{bench.name}] eval: {len(bench.heldout)} held-out + {len(bench.ood)} OOD probes")
        results = [(probes[k], kascd.chat(bench.system, probes[k].text)) for k in order]
        time.sleep(1.0)  # canaries are sent after the answer; let them land before counting
        stats_after = kascd.get("/v1/stats")
        delta = {k: stats_after[k] - stats_before[k] for k in ("hit", "miss", "abstain", "canaries_sent")}
        calls = oracle.calls - calls_before
        receipt["upstream"] = {"calls": calls, "stats_delta": delta,
                               "unexplained_calls": calls - delta["miss"] - delta["abstain"] - delta["canaries_sent"]}
        receipt["metrics"] = evaluate(bench, results)
        rows = kascd.modules()
        receipt["lifecycle"]["after_eval"] = {"mode": rows[0]["mode"] if rows else "archived",
                                              "canaries": rows[0].get("canaries") if rows else None,
                                              "canary_agreement": rows[0].get("canary_agreement") if rows else None}
        return finish(receipt, kascd, home, keep_home, oracle)
    finally:
        if kascd is not None:
            kascd.stop()
        server.shutdown()


def read_gates(module_path):
    """The Reality Gate results the worker wrote into the module's receipt."""
    from safetensors import safe_open

    with safe_open(str(module_path), "np") as f:
        receipt = json.loads(f.metadata()["kasc.receipt"])
    return {g["name"]: g["value"] for g in receipt.get("reality_gate", [])} | {
        "synthesis": receipt.get("synthesis"), "train_count": receipt.get("train_count"),
        "heldout_count": receipt.get("heldout_count")}


def finish(receipt, kascd, home, keep_home, oracle):
    kascd.stop()
    receipt["seconds"] = round(time.time() - receipt.pop("_started"), 1)
    receipt["oracle_unknown_texts"] = oracle.unknown
    receipt["gates"] = gates(receipt)
    receipt["passed"] = all(g["passed"] for g in receipt["gates"])
    if keep_home:
        receipt["home"] = str(home)
    else:
        shutil.rmtree(home, ignore_errors=True)
    return receipt


def write_receipt(receipt):
    RECEIPTS.mkdir(exist_ok=True)
    path = RECEIPTS / f"{receipt['benchmark']}.json"
    path.write_text(json.dumps(receipt, indent=2) + "\n")
    return path


def summary_row(receipt):
    m, c = receipt.get("metrics") or {}, receipt.get("compile") or {}

    def pct(v):
        return "-" if v is None else f"{100 * v:.1f}%"

    def num(v, fmt):
        return "-" if v is None else format(v, fmt)

    return [receipt["benchmark"], c.get("template", "-"), num(c.get("size_bytes", None) and c["size_bytes"] / 1024, ".1f"),
            pct(m.get("coverage")), pct(m.get("accuracy")), pct(m.get("critical_error_rate")), pct(m.get("ood_abstain")),
            f"{num(m.get('reflex_us_p50'), '.0f')} / {num(m.get('reflex_us_p99'), '.0f')}",
            num(m.get("hit_e2e_ms_p50"), ".1f"), pct(m.get("spend_saved")), "PASS" if receipt["passed"] else "FAIL"]


HEADER = ["benchmark", "template", "KB", "coverage", "accuracy", "crit err", "OOD abst", "reflex µs p50/p99",
          "HIT e2e ms", "spend saved", "gates"]


def print_table(receipts):
    rows = [HEADER] + [summary_row(r) for r in receipts]
    widths = [max(len(str(row[i])) for row in rows) for i in range(len(HEADER))]
    for k, row in enumerate(rows):
        print("  ".join(str(v).ljust(w) for v, w in zip(row, widths)))
        if k == 0:
            print("  ".join("-" * w for w in widths))
    for r in receipts:
        for g in r["gates"]:
            if not g["passed"]:
                print(f"  {r['benchmark']}: FAIL {g['name']} = {g['value']} (needs {g['threshold']})")


def main(make, argv=None):
    """CLI shared by every bench_*.py: run one benchmark, write its receipt, print the table."""
    import argparse

    parser = argparse.ArgumentParser(description=make.__doc__)
    parser.add_argument("--compiler-argv", help="JSON argv of a compiler LLM CLI (default: the recorded spec)")
    parser.add_argument("--keep-home", action="store_true", help="keep the temp $KASC_HOME for inspection")
    parser.add_argument("--no-receipt", action="store_true", help="do not write benchmarks/receipts/")
    args = parser.parse_args(argv)
    receipt = run(make(), json.loads(args.compiler_argv) if args.compiler_argv else None, args.keep_home)
    if not args.no_receipt:
        say(f"receipt: {write_receipt(receipt)}")
    print_table([receipt])
    return 0 if receipt["passed"] else 1
