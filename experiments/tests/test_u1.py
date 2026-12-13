"""U1's harness: the meter's accounting and cap, the application's traffic, and the spend arithmetic."""

import json
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from experiments import fake_upstream, u1_live
from experiments.generators import app
from experiments.meter import ID_HEADER, Meter, call_cost, usage_of, worst_case


def post(port, body, **headers):
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/messages", data=json.dumps(body).encode(),
                                     headers={"content-type": "application/json", **headers})
    with urllib.request.urlopen(request, timeout=10) as response:
        return response.status, response.headers.get("content-type"), response.read()


class MeterTest(unittest.TestCase):
    def setUp(self):
        self.server, port = fake_upstream.serve({("Classify.", "hi"): "GREETING"})
        self.dir = tempfile.TemporaryDirectory()
        self.log = Path(self.dir.name) / "meter.jsonl"
        self.body = {"model": "m", "max_tokens": 10, "system": "Classify.", "messages": [{"role": "user", "content": "hi"}]}
        self.meter = Meter(1.0, self.log, f"http://127.0.0.1:{port}")

    def tearDown(self):
        self.meter.stop()
        self.server.shutdown()
        self.server.server_close()
        self.dir.cleanup()

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_replies_pass_through_and_their_usage_is_billed(self):
        port = self.meter.start({"upstream": 0})["upstream"]
        status, kind, payload = post(port, self.body, **{ID_HEADER: "r-1"})
        self.assertEqual((status, kind), (200, "application/json"))
        self.assertEqual(json.loads(payload)["content"][0]["text"], "GREETING")
        status, kind, payload = post(port, self.body | {"stream": True}, **{ID_HEADER: "r-2"})
        self.assertEqual(kind, "text/event-stream")
        self.assertIn(b'"text": "GREETING"', payload)
        first, second = self.calls()
        self.assertEqual((first["id"], first["tag"], second["id"]), ("r-1", "upstream", "r-2"))
        self.assertEqual(first["usage"]["output_tokens"], fake_upstream.OUTPUT_TOKENS)
        self.assertEqual(second["usage"]["output_tokens"], fake_upstream.OUTPUT_TOKENS)
        self.assertAlmostEqual(self.meter.spent(), first["usd"] + second["usd"])
        self.assertGreater(first["usd"], 0)

    def test_a_call_whose_worst_case_passes_the_cap_is_refused(self):
        self.meter.cap = worst_case(json.dumps(self.body).encode()) * 0.5
        port = self.meter.start({"upstream": 0})["upstream"]
        with self.assertRaises(urllib.error.HTTPError) as refused:
            post(port, self.body)
        self.assertEqual(refused.exception.code, 402)
        self.assertEqual((self.meter.refused, self.meter.spent()), (1, 0.0))

    def test_stream_usage_takes_the_last_delta(self):
        body = fake_upstream.events("X", 40).encode()
        self.assertEqual(usage_of(body, True)["input_tokens"], 40)
        self.assertEqual(usage_of(body, True)["output_tokens"], fake_upstream.OUTPUT_TOKENS)
        self.assertAlmostEqual(call_cost({"input_tokens": 1_000_000}), 4.0)


class ApplicationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.requests = app.make()

    def test_the_sequence_is_the_same_in_every_call_and_has_the_planned_sizes(self):
        self.assertEqual(app.make(), self.requests)
        counts = {route: sum(r.route == route for r in self.requests) for route in app.SIZES}
        self.assertEqual(counts, app.SIZES)
        self.assertEqual(len({r.id for r in self.requests}), len(self.requests))
        tenants = sorted(sum(r.tenant == t for r in self.requests) for t in {r.tenant for r in self.requests} if t)
        self.assertEqual(tenants, sorted(app.TENANT_SIZES))

    def test_the_router_and_the_rewrite_route_share_no_utterance(self):
        router = {r.user for r in self.requests if r.route == "voice_router"}
        rewrite = {r.user for r in self.requests if r.route == "rewrite"}
        self.assertFalse(router & rewrite)


class SpendTest(unittest.TestCase):
    def test_a_hit_costs_its_reference_and_kascd_pays_for_canaries_and_the_compiler(self):
        usage = {"input_tokens": 1000, "output_tokens": 10}
        records = [{"id": "a", "route": "r", "status": "MISS", "usage": usage, "t0": 0.0, "client_ms": 1000, "pos": 0},
                   {"id": "b", "route": "r", "status": "HIT", "usage": {}, "t0": 2.0, "client_ms": 1, "pos": 1}]
        calls = [{"tag": "upstream", "id": "a", "usd": call_cost(usage)},
                 {"tag": "upstream", "id": "b", "usd": call_cost(usage)},
                 {"tag": "compiler", "id": None, "usd": 0.5, "t0": 1.0}]
        calls = u1_live.classify_calls(calls, records)
        self.assertEqual([c["kind"] for c in calls], ["app", "canary", "compiler"])
        spent = u1_live.spend(records, calls, {"b": {"usage": usage}})
        self.assertAlmostEqual(spent["counterfactual"], 2 * call_cost(usage))
        self.assertAlmostEqual(spent["with_kascd_total"], 2 * call_cost(usage) + 0.5)

    def test_the_final_part_is_the_last_third_by_position(self):
        rows = [{"pos": p} for p in (5, 1, 9, 3, 7, 2)]
        self.assertEqual([r["pos"] for r in u1_live.final_part(rows)], [7, 9])


if __name__ == "__main__":
    unittest.main()
