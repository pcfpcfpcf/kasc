"""D1: support tickets triaged to P0_PAGE, P1_URGENT, P2_NORMAL or SPAM_CLOSE under the SLA policy
of research/sla_policy.py, sent as JSON messages with the ticket text and the customer's fields.

Ported from the benchmark branch (benchmarks/bench_ticket_triage.py, commit cbcf509): same seed,
same pools (research/ticket_dataset.py, split 65/35), same message format. The label depends on
the fields as well as the text, so a text-only module (what kascd's analytic compiler builds)
cannot answer every ticket; certification decides which it may.
"""

import json

import numpy as np

from experiments.datasets import OPEN, Dataset, Example
from experiments.paths import research_module

SEED = 3
COUNTS = {"train": 500, "warmup": 150, "recurring": 400, "novel": 300, "ood": 200}
PLANS = ("FREE", "PRO", "ENTERPRISE")
DRAW_SURPLUS = 3  # tickets drawn per ticket kept, since drawn texts can repeat


def message(text, meta):
    return json.dumps({"ticket": text, "plan": PLANS[meta[:3].index(1)], "open_incidents": meta[3],
                       "sla_breach_mins": meta[4]})


def distinct(tickets, seen, count, policy):
    out = []
    for ticket in tickets:
        text = message(ticket["text"], ticket["meta"])
        if text not in seen:
            seen.add(text)
            out.append((text, policy.LABELS[ticket["final_label"]]))
        if len(out) == count:
            return out
    raise ValueError("not enough distinct tickets")


def make():
    """The benchmark's traffic as a Dataset: training traffic is the train split; warmup,
    recurring, novel and off-topic probes are the test split the protocol divides."""
    td, policy = research_module("ticket_dataset"), research_module("sla_policy")
    rng = np.random.default_rng(SEED)
    scenario_sets = {policy.SEV_CRIT: td.CRIT_SCENARIOS, policy.SEV_HIGH: td.HIGH_SCENARIOS,
                     policy.SEV_LOW: td.LOW_SCENARIOS, policy.SPAM: td.SPAM_SCENARIOS}
    mode_sets = {policy.SEV_CRIT: td.CRIT_MODES, policy.SEV_HIGH: td.HIGH_MODES, policy.SEV_LOW: td.LOW_MODES}
    openers, closers = td.split_pool(rng, td.OPENERS), td.split_pool(rng, td.CLOSERS)
    train_pools, recurring_pools, novel_pools = {}, {}, {}
    for severity, scenarios in scenario_sets.items():
        scenario_split, scope_split = td.split_pool(rng, scenarios), td.split_pool(rng, td.SCOPE_CLAUSES[severity])
        composed = td.compose_incidents(rng, mode_sets[severity]) if severity in mode_sets else (None, None)
        train_pools[severity] = (scenario_split[0], composed[0], scope_split[0], openers[0], closers[0])
        # Recurring: incidents described in training, every other part of the ticket held out.
        recurring_pools[severity] = (scenario_split[0], composed[0], scope_split[1], openers[1], closers[1])
        novel_pools[severity] = (scenario_split[1], composed[1], scope_split[1], openers[1], closers[1])
    seen = set()
    traffic_count = COUNTS["train"] + COUNTS["warmup"]
    traffic = distinct(td.draw_tickets(rng, DRAW_SURPLUS * traffic_count, train_pools, False), seen, traffic_count,
                       policy)
    probes = (distinct(td.draw_tickets(rng, DRAW_SURPLUS * COUNTS["recurring"], recurring_pools, False), seen,
                       COUNTS["recurring"], policy)
              + distinct(td.draw_tickets(rng, DRAW_SURPLUS * COUNTS["novel"], novel_pools, False), seen,
                         COUNTS["novel"], policy))
    off_topic = [(message(prompt["text"], td.draw_meta(rng)), OPEN) for prompt in td.draw_ood(rng, COUNTS["ood"])]
    train, rest = traffic[:COUNTS["train"]], traffic[COUNTS["train"]:] + probes + off_topic
    examples = [Example(text, label, "" if label == OPEN else "tickets", "train") for text, label in train]
    examples += [Example(text, label, "" if label == OPEN else "tickets", "test") for text, label in rest]
    return Dataset("tickets", tuple(examples))
