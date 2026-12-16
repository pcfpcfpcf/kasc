"""U1, U2 and U3: kascd at its defaults, live in front of Claude Opus 5.5 (docs/V2_PROPOSAL.md
7.4). U1 sends the whole application; U2 sends U1's rule routes again, after 8.2; U3 resumes from
U2's end state and sends the two refund tenants U2 left unserved, after 8.3.

    python -m experiments.u1_live [--experiment u2] --run   # the live run; spends, capped by the meter
    python -m experiments.u1_live [--experiment u2] --reference   # Claude's references (Message Batches, capped)
    python -m experiments.u1_live --throughput              # U1: HIT throughput with ApacheBench; bills nothing
    python -m experiments.u1_live [--experiment u2]         # scores; writes experiments/results/<name>_live.json
    python -m experiments.u1_live [--experiment u2] --markdown   # the research log's tables, from that file
    python -m experiments.u1_live [--experiment u2] --run --dry  # against experiments/fake_upstream.py; bills nothing

The run starts the meter (experiments/meter.py) and a fresh kascd (release build, its own state
directory under experiments/.cache/<name>/), sends the application's requests (generators/app.py)
through the official SDK, then stops both. The evidence goes to experiments/results/: one line per
request (<name>_requests.jsonl), one per upstream call (<name>_meter.jsonl) and kascd's end state
(<name>_kascd.json). A dry run keeps its files in its own directory and writes nothing to results/.

On macOS the run holds an idle-sleep assertion (`caffeinate -i`) for as long as it lives: a sleeping
host stops the run's clock and the upstream's, but not the wall clock. Each request records both
its monotonic and its wall time, so a sleep shows as a request whose wall time is longer.

The client retries a failed request itself (CLIENT_RETRIES times, on rate limits, overload, 5xx
and lost connections) so that every failed attempt is recorded; the SDK's own retries are off.
"""

import argparse
import collections
import hashlib
import itertools
import json
import os
import random
import re
import shutil
import signal
import socket
import struct
import subprocess
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from experiments import batches, fake_upstream, report
from experiments.certify import upper_bound
from experiments.generators import app
from experiments.meter import ID_HEADER, Meter, call_cost
from experiments.paths import CACHE, REPO, RESULTS

MODEL = "claude-opus-5-5"
MAX_TOKENS = 1024
WORKERS = 8
CLIENT_RETRIES = 4
CLIENT_TIMEOUT_S = 120
RETRY_STATUSES = {408, 409, 429, 500, 502, 503, 504, 529}
BACKOFF_S = 2.0
SELF_SAMPLE = 200
REFERENCE_CHUNK = 2000
PROGRESS_EVERY = 250
HEALTH_TIMEOUT_S = 180
STOP_TIMEOUT_S = 60

RULE_ROUTES = ("support_priority", "card_fraud", "refund_request")
TEXT_ROUTES = ("voice_router", "injection_guard")
LABEL_ROUTES = RULE_ROUTES + TEXT_ROUTES
OPEN_ROUTE = "rewrite"
FINAL_SHARE = 1 / 3
EPSILON = 0.02
MIN_HITS_H1 = 100
SERVED_H2 = 0.80
SPEND_RATIO_H5 = 0.50
HIT_MS_H6 = {"rule": 5.0, "text": 60.0}
# U2's thresholds (docs/V2_PROPOSAL.md 7.4, U2).
FIRST_HIT_BEFORE_U2 = 1000
SPEND_RATIO_U2 = 0.10
CERTIFICATE_REFUSAL = "no answer threshold certifies"
THROUGHPUT_REQUESTS = 10_000
THROUGHPUT_CONCURRENCY = (1, 16, 64)
CLOSED_UPSTREAM = "http://127.0.0.1:9"
# The dry run's upstream answers after this long, so its compiler builds modules while traffic flows.
DRY_DELAY_S = 0.3
USAGE_FIELDS = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")

SLEPT_MS = 1000
# kascd's one log line per request ("kascd: MISS Anthropic module=- ..."), left out of the end state.
REQUEST_LINE = re.compile(r"kascd: (HIT|MISS|ABSTAIN) ")

KASCD = REPO / "target" / "release" / "kascd"


@dataclass(frozen=True)
class Experiment:
    """A live experiment on this harness: the application's routes it sends, its caps, and how many
    HITs per route Claude answers again (None: every one)."""

    name: str
    routes: tuple
    live_cap_usd: float
    reference_cap_usd: float
    checked_hits_per_route: int | None
    # Only these refund tenants' requests (None: all), and the state directory kascd resumes from
    # (its modules, archive and trace log, relative to the repository; None: a fresh one).
    tenants: tuple | None = None
    seed: str | None = None

    def file(self, kind):
        return RESULTS / f"{self.name}_{kind}.{'jsonl' if kind in ('requests', 'meter') else 'json'}"

    @property
    def runs(self):
        return CACHE / self.name

    @property
    def label_routes(self):
        return tuple(r for r in self.routes if r in LABEL_ROUTES)

    def requests(self):
        """The experiment's requests, in the application's order."""
        return [r for r in app.make(self.routes) if self.tenants is None or r.tenant in self.tenants]


EXPERIMENTS = {
    "u1": Experiment("u1", tuple(app.SIZES), live_cap_usd=19.0, reference_cap_usd=6.0, checked_hits_per_route=None),
    "u2": Experiment("u2", RULE_ROUTES, live_cap_usd=6.0, reference_cap_usd=3.0, checked_hits_per_route=600),
    "u3": Experiment("u3", ("refund_request",), live_cap_usd=3.0, reference_cap_usd=1.5, checked_hits_per_route=600,
                     tenants=("Fabrikam", "Willow Street"), seed="experiments/.cache/u2/run-20261213T210112Z/home"),
}
SEEDED = ("modules", "archive", "traces.jsonl")


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


# --- The run -------------------------------------------------------------------------------------


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def cargo_build():
    env = os.environ | {"PATH": f"{os.path.expanduser('~/.cargo/bin')}:{os.environ.get('PATH', '')}"}
    subprocess.run(["cargo", "build", "--release", "--quiet"], cwd=REPO, env=env, check=True)


def get_json(url):
    with urllib.request.urlopen(url, timeout=10) as response:
        return json.loads(response.read())


def start_kascd(home, upstream, listen, env, out_path, extra=()):
    home.mkdir(parents=True, exist_ok=True)
    out = open(out_path, "a", encoding="utf-8")
    process = subprocess.Popen([str(KASCD), "serve", "--home", str(home), "--upstream", upstream, "--listen", listen,
                                *extra], env=env, stdout=out, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + HEALTH_TIMEOUT_S
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise SystemExit(f"kascd exited with {process.returncode}; see {out_path}")
        try:
            get_json(f"http://{listen}/health")
            return process
        except OSError:
            time.sleep(0.5)
    process.kill()
    raise SystemExit(f"kascd did not answer /health within {HEALTH_TIMEOUT_S} s; see {out_path}")


def stop_kascd(process):
    process.send_signal(signal.SIGTERM)
    try:
        process.wait(STOP_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
    return process.returncode


def read_stream(stream):
    text, usage, stop_reason = [], {}, None
    for event in stream:
        if event.type == "message_start":
            usage = event.message.usage.model_dump(include=set(USAGE_FIELDS))
        elif event.type == "content_block_delta" and event.delta.type == "text_delta":
            text.append(event.delta.text)
        elif event.type == "message_delta":
            usage["output_tokens"] = event.usage.output_tokens
            stop_reason = event.delta.stop_reason
    return "".join(text), usage, stop_reason


def kasc_headers(headers):
    number = lambda name: int(headers[name]) if headers.get(name, "").isdigit() else None
    return {"status": headers.get("x-kasc-status"), "module": headers.get("x-kasc-module"),
            "reason": headers.get("x-kasc-reason"), "stage": headers.get("x-kasc-stage"),
            "kasc_us": number("x-kasc-latency-us"), "embed_us": number("x-kasc-embed-us"),
            "reflex_us": number("x-kasc-reflex-us")}


def attempt(client, request):
    """One try: the reply, or raises the SDK's error."""
    raw = client.messages.with_raw_response.create(
        model=MODEL, max_tokens=MAX_TOKENS, system=request.system,
        messages=[{"role": "user", "content": request.user}], stream=request.stream,
        extra_headers={ID_HEADER: request.id})
    if request.stream:
        text, usage, stop_reason = read_stream(raw.parse())
    else:
        message = raw.parse()
        text = "".join(b.text for b in message.content if b.type == "text")
        usage, stop_reason = message.usage.model_dump(include=set(USAGE_FIELDS)), message.stop_reason
    return kasc_headers(raw.headers) | {"reply": text, "stop_reason": stop_reason, "usage": usage}


def send(client, request, position):
    """Sends one request, retrying what the API may answer on a second try; every failed attempt is
    kept in `failures`."""
    import anthropic

    record = {"id": request.id, "route": request.route, "tenant": request.tenant, "pos": position,
              "stream": request.stream, "t0": time.time(), "failures": []}
    start = time.perf_counter()
    for k in range(CLIENT_RETRIES + 1):
        try:
            record |= attempt(client, request)
            record.pop("error", None)
            break
        except anthropic.APIStatusError as error:
            status = error.status_code
            record["error"] = f"HTTP {status}: {str(error.message)[:200]}"
            record["status"] = error.response.headers.get("x-kasc-status")
            retry = status in RETRY_STATUSES
        except anthropic.APIConnectionError as error:
            record["error"], retry = f"{type(error).__name__}: {str(error)[:200]}", True
        except Exception as error:  # the SDK could not read kascd's reply: H4 counts these
            record["error"], retry = f"client {type(error).__name__}: {str(error)[:200]}", False
        record["failures"].append(record["error"])
        if not retry or k == CLIENT_RETRIES:
            break
        time.sleep(BACKOFF_S * 2 ** k)
    record["client_ms"] = (time.perf_counter() - start) * 1000
    record["wall_ms"] = (time.time() - record["t0"]) * 1000
    return record


def drive(requests, base_url, key, meter, progress):
    """Sends every request from WORKERS threads in sequence order; stops early once the meter has
    refused a call (the budget is spent)."""
    import anthropic

    client = anthropic.Anthropic(api_key=key, base_url=base_url, max_retries=0, timeout=CLIENT_TIMEOUT_S)
    records, positions, lock, stopped = [None] * len(requests), itertools.count(), threading.Lock(), threading.Event()
    done = itertools.count(1)

    def worker():
        while not stopped.is_set():
            with lock:
                i = next(positions)
            if i >= len(requests):
                return
            records[i] = send(client, requests[i], i)
            if meter.refused:
                stopped.set()
            n = next(done)
            if n % PROGRESS_EVERY == 0:
                progress(n, [r for r in records if r])

    threads = [threading.Thread(target=worker) for _ in range(WORKERS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return [r for r in records if r is not None]


def kasc_metadata(path):
    """The `__metadata__` of a .kasc (SafeTensors) file, its JSON values decoded."""
    with open(path, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        metadata = json.loads(f.read(length)).get("__metadata__", {})
    decoded = {}
    for name, value in metadata.items():
        try:
            decoded[name] = json.loads(value)
        except ValueError:
            decoded[name] = value
    return decoded


def end_state(home, listen, out_path):
    """kascd's stats, modules, every module's and archived module's metadata, and its log lines
    other than one per request."""
    state = {"stats": get_json(f"http://{listen}/v1/stats"), "modules": get_json(f"http://{listen}/v1/modules")}
    files = {}
    for directory in ("modules", "archive"):
        for path in sorted((home / directory).glob("*")):
            if path.suffix == ".kasc":
                meta = kasc_metadata(path)
                files[f"{directory}/{path.name}"] = {k: meta.get(k) for k in ("kasc.abi", "kasc.receipt")}
            elif path.suffix == ".json":
                files[f"{directory}/{path.name}"] = json.loads(path.read_text())
    state["files"] = files
    lines = out_path.read_text(errors="replace").splitlines()
    state["log"] = [line for line in lines if not REQUEST_LINE.match(line)]
    return state


def run(experiment, dry):
    environment = report.environment(None)
    if environment["git_dirty"] and not dry:
        raise SystemExit("the tree has uncommitted changes; a run records its commit, so commit first")
    cargo_build()
    run_dir = experiment.runs / f"{'dry' if dry else 'run'}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    home = run_dir / "home"
    home.mkdir(parents=True)
    for part in SEEDED if experiment.seed else ():
        source = REPO / experiment.seed / part
        (shutil.copytree if source.is_dir() else shutil.copyfile)(source, home / part)
    requests = experiment.requests()
    fake = None
    if dry:
        answers = {(r.system, r.user): r.truth or f"Could you please {r.user}?" for r in requests}
        fake, fake_port = fake_upstream.serve(answers, DRY_DELAY_S)
        upstream, key = f"http://127.0.0.1:{fake_port}", "dry-run"
    else:
        upstream, key = "https://api.anthropic.com", batches.api_key()
    awake = hold_awake()
    meter = Meter(experiment.live_cap_usd, run_dir / "meter.jsonl", upstream)
    ports = meter.start({"upstream": 0, "compiler": 0})
    listen = f"127.0.0.1:{free_port()}"
    (home / "config.toml").write_text(
        f'[compiler]\nbackend = "anthropic_api"\nurl = "http://127.0.0.1:{ports["compiler"]}"\nmodel = "{MODEL}"\n')
    env = os.environ | {"KASC_COMPILER_API_KEY": key}
    loads = []

    def progress(n, records):
        loads.append([round(time.time()), *os.getloadavg()])
        counts = collections.Counter(r.get("status") or "ERROR" for r in records if not r.get("error"))
        errors = sum(1 for r in records if r.get("error"))
        log(f"{n}/{len(requests)} sent: {dict(counts)}, {errors} failed; meter ${meter.spent():.2f}")

    log(f"{experiment.name} {run_dir.name}: {len(requests)} requests; kascd on {listen}, "
        f"meter cap ${experiment.live_cap_usd:.2f}")
    kascd = start_kascd(home, f"http://127.0.0.1:{ports['upstream']}", listen, env, run_dir / "kascd.out")
    started = time.time()
    try:
        records = drive(requests, f"http://{listen}", key, meter, progress)
    finally:
        try:
            state = end_state(home, listen, run_dir / "kascd.out")
        finally:
            exit_code = stop_kascd(kascd)
            meter.stop()
            if fake:
                fake.shutdown()
            if awake:
                awake.terminate()
    state |= {"exit_code": exit_code, "run_dir": str(run_dir.relative_to(REPO)), "environment": environment,
              "started": started, "finished": time.time(), "load": loads, "meter_refused": meter.refused,
              "meter_spent_usd": meter.spent(),
              "config": {"experiment": experiment.name, "routes": list(experiment.routes), "seed": experiment.seed,
                         "tenants": experiment.tenants, "model": MODEL,
                         "max_tokens": MAX_TOKENS, "workers": WORKERS, "live_cap_usd": experiment.live_cap_usd}}
    write_jsonl(run_dir / "requests.jsonl", records)
    (run_dir / "kascd.json").write_text(json.dumps(state) + "\n")
    if not dry:
        write_jsonl(experiment.file("requests"), records)
        shutil.copyfile(run_dir / "meter.jsonl", experiment.file("meter"))
        experiment.file("kascd").write_text(json.dumps(state) + "\n")
    log(f"done: {len(records)} requests in {(time.time() - started) / 60:.1f} min; meter ${meter.spent():.2f}; "
        f"kascd exited {exit_code}; files in {run_dir}")
    return run_dir


def hold_awake():
    """On macOS, an idle-sleep assertion that lasts as long as this process; None elsewhere."""
    caffeinate = shutil.which("caffeinate")
    return subprocess.Popen([caffeinate, "-i", "-w", str(os.getpid())]) if caffeinate else None


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


# --- References ----------------------------------------------------------------------------------


def reference_ids(records, experiment):
    """The HITs to check (every one, or a uniform random `checked_hits_per_route` per route), and
    SELF_SAMPLE random MISS requests per label route that got a reply."""
    rng = random.Random(f"{app.SALT}:reference")
    hits = [r["id"] for r in records if r.get("status") == "HIT" and not r.get("error")]
    if experiment.checked_hits_per_route is not None:
        chosen = []
        for route in experiment.routes:
            route_hits = sorted(i for i in hits if i.startswith(f"{route}-"))
            chosen += rng.sample(route_hits, min(experiment.checked_hits_per_route, len(route_hits)))
        hits = chosen
    sample = []
    for route in experiment.label_routes:
        misses = sorted(r["id"] for r in records
                        if r["route"] == route and r.get("status") == "MISS" and not r.get("error"))
        sample += rng.sample(misses, min(SELF_SAMPLE, len(misses)))
    return hits, sample


def live_request(pair):
    """The application's request without its stream flag: what Claude is asked again."""
    system, user = pair
    return {"max_tokens": MAX_TOKENS, "system": system, "messages": [{"role": "user", "content": user}]}


def references(experiment):
    records = read_jsonl(experiment.file("requests"))
    by_id = {r.id: r for r in app.make()}
    hits, sample = reference_ids(records, experiment)
    prompts = {i: (by_id[i].system, by_id[i].user) for i in hits + sample}
    log(f"references: {len(hits)} HITs and {len(sample)} MISS samples")
    path = experiment.file("references")
    return batches.send(prompts, path, experiment.reference_cap_usd, lambda: batches.spent_in([path]), log,
                        request=live_request, chunk=REFERENCE_CHUNK)


# --- Scores --------------------------------------------------------------------------------------


def rate(k, n):
    """k of n, with its two-sided 95% Clopper–Pearson interval."""
    if not n:
        return {"k": k, "n": n, "rate": None, "ci": None}
    low = 0.0 if k == 0 else 1.0 - upper_bound(n - k, n, 0.025)
    return {"k": k, "n": n, "rate": k / n, "ci": [low, upper_bound(k, n, 0.025)]}


def percentiles(values):
    if not values:
        return None
    p50, p95, p99 = np.percentile(values, [50, 95, 99])
    return {"n": len(values), "p50": float(p50), "p95": float(p95), "p99": float(p99)}


def same(a, b):
    return (a or "").strip() == (b or "").strip()


def final_part(rows):
    rows = sorted(rows, key=lambda r: r["pos"])
    return rows[len(rows) - int(np.ceil(len(rows) * FINAL_SHARE)):] if rows else []


def slice_scores(rows, truth, refs):
    ok = [r for r in rows if not r.get("error")]
    hits = [r for r in ok if r["status"] == "HIT"]
    misses = [r for r in ok if r["status"] == "MISS"]
    hit_refs = [r for r in hits if refs.get(r["id"], {}).get("result") == "succeeded"]
    self_refs = [r for r in misses if refs.get(r["id"], {}).get("result") == "succeeded"]
    hit_dis = rate(sum(not same(r["reply"], refs[r["id"]]["text"]) for r in hit_refs), len(hit_refs))
    self_dis = rate(sum(not same(r["reply"], refs[r["id"]]["text"]) for r in self_refs), len(self_refs))
    ordered = sorted(rows, key=lambda r: r["pos"])
    first_hit = next((k + 1 for k, r in enumerate(ordered) if r.get("status") == "HIT"), None)
    final = final_part(rows)
    scores = {
        "requests": len(rows), "statuses": dict(collections.Counter(r.get("status") or "none" for r in ok)),
        "failed": len(rows) - len(ok), "first_hit": first_hit,
        "served": rate(len(hits), len(rows)),
        "served_final": rate(sum(r.get("status") == "HIT" and not r.get("error") for r in final), len(final)),
        "hit_disagreement": hit_dis, "self_disagreement": self_dis,
        "excess": (hit_dis["rate"] - self_dis["rate"]) if hit_dis["rate"] is not None and self_dis["rate"] is not None
        else None,
        "latency_ms": {status: percentiles([r["client_ms"] for r in ok if r["status"] == status])
                       for status in ("HIT", "MISS", "ABSTAIN")},
        "kasc_hit_us": percentiles([r["kasc_us"] for r in hits if r.get("kasc_us") is not None]),
    }
    if truth:
        scores["accuracy"] = {
            "claude_live": rate(sum(same(r["reply"], truth[r["id"]]) for r in misses), len(misses)),
            "kascd_hits": rate(sum(same(r["reply"], truth[r["id"]]) for r in hits), len(hits)),
            "claude_on_hits": rate(sum(same(refs[r["id"]]["text"], truth[r["id"]]) for r in hit_refs), len(hit_refs)),
        }
    return scores


def classify_calls(calls, records):
    """Each upstream call as the application's request, a canary (its request was a HIT) or the
    compiler's."""
    hit = {r["id"] for r in records if r.get("status") == "HIT"}
    for call in calls:
        call["kind"] = "compiler" if call["tag"] == "compiler" else "canary" if call.get("id") in hit else "app"
    return calls


def spend(records, calls, refs, window=None):
    """Live spend with kascd against the counterfactual without it, for the requests in `window`
    (ids; None: all) and, for the compiler, the calls made while they were being sent."""
    chosen = [r for r in records if window is None or r["id"] in window]
    ids = {r["id"] for r in chosen}
    t0, t1 = min(r["t0"] for r in chosen), max(r["t0"] + r["client_ms"] / 1000 for r in chosen)
    with_kascd = collections.Counter()
    for call in calls:
        if call["kind"] == "compiler":
            if window is None or t0 <= call["t0"] <= t1:
                with_kascd["compiler"] += call.get("usd", 0.0)
        elif call.get("id") in ids:
            with_kascd[call["kind"]] += call.get("usd", 0.0)
    route_cost = collections.defaultdict(list)  # over the whole run: a window may hold no MISS of a route
    for r in records:
        if r.get("status") != "HIT" and r.get("usage"):
            route_cost[r["route"]].append(call_cost(r["usage"]))
    counterfactual, estimated = 0.0, 0
    for r in chosen:
        if r.get("status") == "HIT":
            ref = refs.get(r["id"], {})
            if ref.get("usage"):
                counterfactual += call_cost(ref["usage"])
            else:
                counterfactual += float(np.mean(route_cost[r["route"]] or [0.0]))
                estimated += 1
        elif r.get("usage"):
            counterfactual += call_cost(r["usage"])
    total = sum(with_kascd.values())
    return {"with_kascd": dict(with_kascd), "with_kascd_total": total, "counterfactual": counterfactual,
            "ratio": total / counterfactual if counterfactual else None, "hits_priced_by_route_mean": estimated}


def failures(records, calls):
    """H4: every failed attempt, retried or not, should have a failed upstream call for its request
    in the meter's log (or a refusal by the budget); the rest are kascd's."""
    failed_calls = collections.Counter(c["id"] for c in calls
                                       if c.get("refused") or c.get("status", 200) >= 400 or c.get("status") == 0)
    unexplained = []
    for r in records:
        excess = len(r.get("failures", [])) - failed_calls.get(r["id"], 0)
        if excess > 0:
            unexplained.append({"id": r["id"], "attempts": excess, "errors": r["failures"][-excess:]})
    attempts = collections.Counter(f.split(":")[0] for r in records for f in r.get("failures", []))
    return {"failed_requests": sum(1 for r in records if r.get("error")), "unexplained": unexplained,
            "failed_attempts_by_kind": dict(attempts),
            "streamed": dict(collections.Counter((r.get("status") or "none") for r in records
                                                 if r["stream"] and not r.get("error")))}


def score(experiment):
    records, calls = read_jsonl(experiment.file("requests")), read_jsonl(experiment.file("meter"))
    state = json.loads(experiment.file("kascd").read_text())
    reference_file = experiment.file("references")
    refs = batches.load_replies(reference_file)["replies"] if reference_file.exists() else {}
    requests = {r.id: r for r in experiment.requests()}
    truth = {i: r.truth for i, r in requests.items()}
    calls = classify_calls(calls, records)
    routes = {}
    for route in experiment.routes:
        rows = [r for r in records if r["route"] == route]
        routes[route] = slice_scores(rows, truth if route != OPEN_ROUTE else None, refs)
        if route == "refund_request":
            routes[route]["tenants"] = {t: slice_scores([r for r in rows if r["tenant"] == t], truth, refs)
                                        for t in dict.fromkeys(r.tenant for r in requests.values() if r.route == route)}
    final_ids = {r["id"] for r in final_part(records)}
    result = {
        "environment": state["environment"], "config": state["config"], "routes": routes,
        # Every prompt of the application: a module's source route may be a tenant this run did not send.
        "compiles": compiles(state, app.make()),
        "spend": {"run": spend(records, calls, refs), "final": spend(records, calls, refs, final_ids),
                  "by_kind": {k: sum(c.get("usd", 0.0) for c in calls if c["kind"] == k)
                              for k in ("app", "canary", "compiler")},
                  "references_usd": batches.spent_in([reference_file]) if reference_file.exists() else 0.0},
        "failures": failures(records, calls),
        "kascd": {"stats": state["stats"], "modules": state["modules"], "exit_code": state["exit_code"],
                  "files": sorted(state["files"]), "log": state["log"][-200:]},
        "run": {"minutes": (state["finished"] - state["started"]) / 60, "sent": len(records),
                "slept": sum(1 for r in records if r["wall_ms"] - r["client_ms"] > SLEPT_MS),
                "planned": len(requests), "meter_refused": state["meter_refused"],
                "load": [row[1] for row in state["load"]]},
    }
    result["hypotheses"] = HYPOTHESES[experiment.name](result)
    if experiment.file("throughput").exists():
        result["throughput"] = json.loads(experiment.file("throughput").read_text())
    path = report.write(f"{experiment.name}_live", result)
    log(f"wrote {path}")


def prompt_key(system):
    """kascd's route key of a prompt without a response format and without timestamps or UUIDs
    (pinned by `router::tests::route_key_matches_the_python_compiler`)."""
    return "sha256:" + hashlib.sha256(f"{' '.join(system.split())}\n".encode()).hexdigest()


def compiles(state, requests):
    """Every compile kascd recorded, by application route: modules mounted, archived and refused,
    with what their receipts say about the reply format and the certificate."""
    route_of = {prompt_key(r.system): r.route for r in requests}
    modes = {row["name"]: row["mode"] for row in state["modules"].get("modules", [])}
    by_route = collections.defaultdict(list)
    for name, content in sorted(state["files"].items()):
        if name.endswith(".kasc"):
            abi, receipt = content["kasc.abi"] or {}, content["kasc.receipt"] or {}
            key = receipt.get("source_route_key") or abi.get("route_key")
            certificate = receipt.get("certificate") or {}
            event = {"file": name, "outcome": "mounted" if name.startswith("modules/") else "archived",
                     "mode": modes.get(Path(name).stem),
                     "regime": receipt.get("regime"), "template": receipt.get("template"),
                     "route_traces_seen": receipt.get("route_traces_seen"), "reply_format": abi.get("reply_format"),
                     "bare_label_share": receipt.get("bare_label_share"),
                     "read_from_last_line": receipt.get("read_from_last_line"),
                     "reply_format_refused": receipt.get("reply_format_refused"),
                     "certificate": {k: certificate.get(k) for k in ("answered", "errors", "bound", "coverage")}}
        elif ".refused." in name:
            key = content.get("route_key")
            event = {"file": name, "outcome": "refused", "trigger": content.get("trigger"),
                     "trace_count": content.get("trace_count"), "reason": content.get("reason"),
                     "attempt_template": (content.get("attempt") or {}).get("template"),
                     "evidence": content.get("evidence"), "retry_growth": content.get("retry_growth")}
        else:
            continue
        by_route[route_of.get(key, key)].append(event)
    return dict(by_route)


def hypotheses_u1(result):
    routes = result["routes"]
    tested = {r: s for r, s in routes.items() if r in LABEL_ROUTES and s["hit_disagreement"]["n"] >= MIN_HITS_H1}
    served = {r: routes[r]["served_final"]["rate"] for r in ("support_priority", "card_fraud")}
    served |= {f"refund_request/{t}": s["served_final"]["rate"] for t, s in routes["refund_request"]["tenants"].items()}
    medians = {r: (routes[r]["latency_ms"]["HIT"] or {}).get("p50") for r in LABEL_ROUTES}
    failure = result["failures"]
    return {
        "H1": {"holds": all(s["excess"] is not None and s["excess"] <= EPSILON for s in tested.values()) if tested else None,
               "routes": {r: s["excess"] for r, s in tested.items()}},
        "H2": {"holds": all(v is not None and v >= SERVED_H2 for v in served.values()), "served_final": served},
        "H3": {"holds": routes[OPEN_ROUTE]["statuses"].get("HIT", 0) == 0,
               "hits": routes[OPEN_ROUTE]["statuses"].get("HIT", 0)},
        "H4": {"holds": not failure["unexplained"], "unexplained": len(failure["unexplained"])},
        "H5": {"holds": result["spend"]["final"]["ratio"] is not None and result["spend"]["final"]["ratio"] <= SPEND_RATIO_H5,
               "ratio": result["spend"]["final"]["ratio"]},
        "H6": {"holds": all(m is not None and m <= HIT_MS_H6["rule" if r in RULE_ROUTES else "text"]
                            for r, m in medians.items() if r in RULE_ROUTES or m is not None),
               "hit_p50_ms": medians},
    }


def hypotheses_u2(result):
    routes, compiled = result["routes"], result["compiles"]
    tested = {r: s for r, s in routes.items() if s["hit_disagreement"]["n"] >= MIN_HITS_H1}
    served = {r: routes[r]["served_final"]["rate"] for r in ("support_priority", "card_fraud")}
    served |= {f"refund_request/{t}": s["served_final"]["rate"] for t, s in routes["refund_request"]["tenants"].items()}
    first_hits = {r: routes[r]["first_hit"] for r in RULE_ROUTES}
    certificate_refusals = {r: sum(e["outcome"] == "refused" and (e["reason"] or "").startswith(CERTIFICATE_REFUSAL)
                                   for e in compiled.get(r, [])) for r in RULE_ROUTES}
    formats = {r: [e["reply_format"] for e in compiled.get(r, []) if e["outcome"] == "mounted"] for r in RULE_ROUTES}
    ratio = result["spend"]["final"]["ratio"]
    return {
        "H1": {"holds": all(s["excess"] is not None and s["excess"] <= EPSILON for s in tested.values()) if tested else None,
               "routes": {r: s["excess"] for r, s in tested.items()}},
        "H2": {"holds": all(f is not None and f < FIRST_HIT_BEFORE_U2 for f in first_hits.values())
               and not any(certificate_refusals.values()),
               "first_hit": first_hits, "certificate_refusals": certificate_refusals},
        "H3": {"holds": all(v is not None and v >= SERVED_H2 for v in served.values()), "served_final": served},
        "H4": {"holds": not result["failures"]["unexplained"], "unexplained": len(result["failures"]["unexplained"])},
        "H5": {"holds": all(fs == ["label"] for fs in formats.values()), "mounted_reply_formats": formats},
        "H6": {"holds": ratio is not None and ratio <= SPEND_RATIO_U2, "ratio": ratio},
    }


def hypotheses_u3(result):
    route = result["routes"]["refund_request"]
    tenants = route["tenants"]
    events = result["compiles"].get("refund_request", [])
    revisions = [e for e in events if e.get("regime") == "revise"]
    own_compiles = [e for e in events if e["outcome"] != "refused" and e.get("regime") == "full"
                    and e["file"] not in SEEDED_MODULES_U3] + [e for e in events if e["outcome"] == "refused"]
    served = {t: s["served_final"]["rate"] for t, s in tenants.items()}
    tested = route["hit_disagreement"]["n"] >= MIN_HITS_H1
    return {
        "H1": {"holds": (route["excess"] is not None and route["excess"] <= EPSILON) if tested else None,
               "excess": route["excess"]},
        "H2": {"holds": any(e["outcome"] == "mounted" and e["mode"] == "active" for e in revisions) and not own_compiles
               and all(s["first_hit"] is not None for s in tenants.values()),
               "revisions": revisions, "own_compiles": own_compiles},
        "H3": {"holds": all(v is not None and v >= SERVED_H2 for v in served.values()), "served_final": served},
        "H4": {"holds": not result["failures"]["unexplained"], "unexplained": len(result["failures"]["unexplained"])},
    }


# U2's modules, which U3 starts with.
SEEDED_MODULES_U3 = {"modules/rk-05b2c1747c44.int8.kasc", "modules/rk-88bb5b6b24a4.int8.kasc",
                     "modules/rk-fc059ac667c8.int8.kasc"}
HYPOTHESES = {"u1": hypotheses_u1, "u2": hypotheses_u2, "u3": hypotheses_u3}


# --- Throughput ----------------------------------------------------------------------------------


def ab(url, body_path, concurrency):
    out = subprocess.run(["ab", "-q", "-k", "-n", str(THROUGHPUT_REQUESTS), "-c", str(concurrency), "-p", str(body_path),
                          "-T", "application/json", "-H", "anthropic-version: 2023-06-01", "-H", "x-api-key: unused",
                          url], capture_output=True, text=True, check=True).stdout
    field = lambda pattern: float(re.search(pattern, out).group(1)) if re.search(pattern, out) else None
    return {"concurrency": concurrency, "rps": field(r"Requests per second:\s+([\d.]+)"),
            "failed": field(r"Failed requests:\s+(\d+)"), "non_2xx": field(r"Non-2xx responses:\s+(\d+)") or 0,
            "p50_ms": field(r"\n\s+50%\s+(\d+)"), "p99_ms": field(r"\n\s+99%\s+(\d+)")}


def throughput(experiment):
    state = json.loads(experiment.file("kascd").read_text())
    records = read_jsonl(experiment.file("requests"))
    requests = {r.id: r for r in app.make()}
    work = experiment.runs / f"throughput-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    shutil.copytree(REPO / state["run_dir"] / "home", work / "home",
                    ignore=shutil.ignore_patterns("traces.jsonl*", "kascd.log*"))
    listen = f"127.0.0.1:{free_port()}"
    kascd = start_kascd(work / "home", CLOSED_UPSTREAM, listen, dict(os.environ), work / "kascd.out",
                        ("--canary-rate", "0", "--no-compile"))
    result = {"environment": report.environment(None), "requests": THROUGHPUT_REQUESTS, "routes": {}}
    try:
        for route in ("support_priority", "voice_router", "injection_guard"):
            hit = next((r for r in records if r["route"] == route and r.get("status") == "HIT"), None)
            if hit is None:
                continue
            request = requests[hit["id"]]
            body = {"model": MODEL, "max_tokens": MAX_TOKENS, "system": request.system,
                    "messages": [{"role": "user", "content": request.user}]}
            body_path = work / f"{route}.json"
            body_path.write_text(json.dumps(body))
            check = urllib.request.Request(f"http://{listen}/v1/messages", data=body_path.read_bytes(),
                                           headers={"content-type": "application/json"})
            with urllib.request.urlopen(check, timeout=30) as response:
                if response.headers.get("x-kasc-status") != "HIT":
                    continue
            runs = [ab(f"http://{listen}/v1/messages", body_path, c) for c in THROUGHPUT_CONCURRENCY]
            result["routes"][route] = {"id": hit["id"], "runs": runs}
            log(f"{route}: " + ", ".join(f"c={r['concurrency']}: {r['rps']:.0f} rps" for r in runs))
        result["stats"] = get_json(f"http://{listen}/v1/stats")
        result["load"] = os.getloadavg()
    finally:
        stop_kascd(kascd)
    experiment.file("throughput").write_text(json.dumps(result) + "\n")
    log(f"wrote {experiment.file('throughput')}")


# --- Markdown ------------------------------------------------------------------------------------


def pct(value, digits=1):
    return "–" if value is None else f"{100 * value:.{digits}f}%"


def ci(r):
    if r is None or r["rate"] is None:
        return "–"
    return f"{pct(r['rate'])} [{pct(r['ci'][0])}, {pct(r['ci'][1])}] ({r['k']}/{r['n']})"


def markdown(experiment):
    result = json.loads((RESULTS / f"{experiment.name}_live.json").read_text())
    env = result["environment"]
    print(f"Commit `{env['git_commit'][:7]}`{' (dirty)' if env['git_dirty'] else ''}; {result['run']['sent']} of "
          f"{result['run']['planned']} requests in {result['run']['minutes']:.0f} min; load average "
          f"{min(result['run']['load'] or [0]):.1f}–{max(result['run']['load'] or [0]):.1f}; "
          f"{result['run']['slept']} requests spanned a host sleep.\n")
    print("| Route | Requests | Served (run) | Served (final third) | First HIT | HIT disagreement | Claude self-disagreement |")
    print("|---|---:|---:|---:|---:|---|---|")
    rows = [(r, s) for r, s in result["routes"].items()]
    rows += [(f"refund_request / {t}", s) for t, s in result["routes"]["refund_request"]["tenants"].items()]
    for name, s in rows:
        print(f"| {name} | {s['requests']} | {pct(s['served']['rate'])} | {pct(s['served_final']['rate'])} | "
              f"{s['first_hit'] or '–'} | {ci(s['hit_disagreement'])} | {ci(s['self_disagreement'])} |")
    print("\n| Route | Claude live accuracy | kascd HIT accuracy | Claude on the same HITs |")
    print("|---|---|---|---|")
    for name, s in rows:
        if "accuracy" in s:
            a = s["accuracy"]
            print(f"| {name} | {ci(a['claude_live'])} | {ci(a['kascd_hits'])} | {ci(a['claude_on_hits'])} |")
    print("\n| Route | HIT p50 / p99 ms | MISS p50 / p99 ms | kascd HIT p50 µs |")
    print("|---|---|---|---:|")
    for name, s in result["routes"].items():
        lat = s["latency_ms"]
        cell = lambda p: "–" if p is None else f"{p['p50']:.1f} / {p['p99']:.1f}"
        kasc = s["kasc_hit_us"]["p50"] if s["kasc_hit_us"] else None
        print(f"| {name} | {cell(lat['HIT'])} | {cell(lat['MISS'])} | {'–' if kasc is None else f'{kasc:.0f}'} |")
    sp = result["spend"]
    print("\n| Spend | With kascd | Without (counterfactual) | Ratio |")
    print("|---|---:|---:|---:|")
    for part in ("run", "final"):
        s = sp[part]
        print(f"| {part} | ${s['with_kascd_total']:.2f} ({', '.join(f'{k} ${v:.2f}' for k, v in s['with_kascd'].items())}) "
              f"| ${s['counterfactual']:.2f} | {pct(s['ratio'], 0)} |")
    print(f"\nReferences cost ${sp['references_usd']:.2f}.\n")
    print("| Route | Compile | Outcome | Traces | Reply format | Certificate or reason |")
    print("|---|---|---|---:|---|---|")
    for route, events in result.get("compiles", {}).items():
        for e in events:
            if e["outcome"] == "refused":
                detail = f"{e['reason']}" + (f"; retry ×{e['retry_growth']}" if e.get("retry_growth") else "")
                print(f"| {route} | {e['trigger']} ({e.get('attempt_template') or '–'}) | refused | {e['trace_count']} "
                      f"| – | {detail} |")
            else:
                c = e["certificate"]
                cert = "–" if c.get("answered") is None else f"{c['errors']} of {c['answered']}, bound {pct(c['bound'], 2)}"
                fmt = e["reply_format"] or "text"
                if e.get("read_from_last_line"):
                    fmt += f" ({e['read_from_last_line']} read from the last line)"
                print(f"| {route} | {e['regime']} ({e['template']}) | {e['outcome']} | {e['route_traces_seen']} "
                      f"| {fmt} | {cert} |")
    print("\n| Hypothesis | Holds | Detail |")
    print("|---|---|---|")
    for name, h in result["hypotheses"].items():
        detail = {k: v for k, v in h.items() if k != "holds"}
        verdict = "untested" if h["holds"] is None else "yes" if h["holds"] else "**no**"
        print(f"| {name} | {verdict} | `{json.dumps(detail)}` |")
    if "throughput" in result:
        print("\n| Route | Concurrency | Requests/s | p50 ms | p99 ms | Failed |")
        print("|---|---:|---:|---:|---:|---:|")
        for route, t in result["throughput"]["routes"].items():
            for r in t["runs"]:
                print(f"| {route} | {r['concurrency']} | {r['rps']:.0f} | {r['p50_ms']:.0f} | {r['p99_ms']:.0f} | "
                      f"{int(r['failed'] + r['non_2xx'])} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--run", action="store_true")
    group.add_argument("--reference", action="store_true")
    group.add_argument("--throughput", action="store_true")
    group.add_argument("--markdown", action="store_true")
    parser.add_argument("--dry", action="store_true", help="with --run: against a fake upstream, billing nothing")
    parser.add_argument("--experiment", choices=sorted(EXPERIMENTS), default="u1")
    args = parser.parse_args()
    experiment = EXPERIMENTS[args.experiment]
    if args.dry and not args.run:
        parser.error("--dry goes with --run")
    if args.run:
        run(experiment, args.dry)
    elif args.reference:
        raise SystemExit(0 if references(experiment) else 1)
    elif args.throughput:
        throughput(experiment)
    elif args.markdown:
        markdown(experiment)
    else:
        score(experiment)


if __name__ == "__main__":
    main()
