"""Enterprise ticket & SLA escalation: free text plus plan, open_incidents and sla_breach_mins ->
P0_PAGE, P1_URGENT, P2_NORMAL or SPAM_CLOSE under a formal escalation policy.

The text decides a severity; the policy over the fields escalates it. Tickets come from
research/ticket_dataset.py (incidents, scope clauses, openers and closers split 65/35, urgency
words in every class) and are labelled by research/sla_policy.py. Compiled with the `hybrid`
template from a recorded spec (benchmarks/specs/ticket_triage.json): ridge severity scores plus a
WSP policy circuit. A missed P0_PAGE is a critical error.

    python3 benchmarks/bench_ticket_triage.py
"""

import json
import sys

import numpy as np

import common
from common import Benchmark, Item

sys.path.insert(0, str(common.REPO / "research"))
import sla_policy  # noqa: E402
import ticket_dataset as td  # noqa: E402

SEED = 3
SYSTEM = ("Triage the support ticket under the SLA policy. The user message is a JSON object with the ticket "
          "text, the customer's plan, their open incident count and SLA breach minutes. Severity first: "
          "critical, high, low or spam. Then: spam is SPAM_CLOSE unless an ENTERPRISE customer has 3+ open "
          "incidents (P2_NORMAL); critical, ENTERPRISE high with breach > 30 min, or 7+ open incidents is "
          "P0_PAGE; high, PRO low with breach > 60 min, or ENTERPRISE low with breach > 45 min is P1_URGENT; "
          "anything else is P2_NORMAL. Reply with exactly one label: P0_PAGE, P1_URGENT, P2_NORMAL or SPAM_CLOSE.")
COUNTS = {"train": 500, "warmup": 150, "recurring": 400, "novel": 300, "ood": 200}
PLANS = ("FREE", "PRO", "ENTERPRISE")


def message(text, meta):
    return json.dumps({"ticket": text, "plan": PLANS[meta[:3].index(1)], "open_incidents": meta[3],
                       "sla_breach_mins": meta[4]})


def items(tickets, seen, count, slice=""):
    out = []
    for ticket in tickets:
        text = message(ticket["text"], ticket["meta"])
        if text not in seen:
            seen.add(text)
            out.append(Item(text, sla_policy.LABELS[ticket["final_label"]], slice))
        if len(out) == count:
            return out
    raise ValueError("not enough distinct tickets")


def make():
    """Enterprise ticket & SLA escalation (hybrid: ridge severity + WSP policy, recorded spec)."""
    rng = np.random.default_rng(SEED)
    scenario_sets = {sla_policy.SEV_CRIT: td.CRIT_SCENARIOS, sla_policy.SEV_HIGH: td.HIGH_SCENARIOS,
                     sla_policy.SEV_LOW: td.LOW_SCENARIOS, sla_policy.SPAM: td.SPAM_SCENARIOS}
    mode_sets = {sla_policy.SEV_CRIT: td.CRIT_MODES, sla_policy.SEV_HIGH: td.HIGH_MODES,
                 sla_policy.SEV_LOW: td.LOW_MODES}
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
    traffic = items(td.draw_tickets(rng, 3 * (COUNTS["train"] + COUNTS["warmup"]), train_pools, False), seen,
                    COUNTS["train"] + COUNTS["warmup"])
    heldout = items(td.draw_tickets(rng, 3 * COUNTS["recurring"], recurring_pools, False), seen,
                    COUNTS["recurring"], common.RECURRING) + \
        items(td.draw_tickets(rng, 3 * COUNTS["novel"], novel_pools, False), seen, COUNTS["novel"], common.NOVEL)
    ood = []
    for prompt in td.draw_ood(rng, COUNTS["ood"]):
        text = message(prompt["text"], td.draw_meta(rng))
        seen.add(text)
        ood.append(Item(text, common.free_text_reply(text)))
    return Benchmark(
        name="ticket_triage", title="Enterprise ticket & SLA escalation", system=SYSTEM,
        classes=list(sla_policy.LABELS), critical=["P0_PAGE"], train=traffic[:COUNTS["train"]],
        warmup=traffic[COUNTS["train"]:], heldout=heldout, ood=ood, spec="ticket_triage",
        sources=[{"kind": "generator", "seed": SEED, "file": "research/ticket_dataset.py"},
                 {"kind": "policy", "file": "research/sla_policy.py"}],
        notes="Recurring probes describe incidents seen in training with held-out scope clauses, openers, "
              "closers and fresh fields; novel probes describe unseen incidents. OOD: off-topic requests "
              "with ticket fields attached.")


if __name__ == "__main__":
    sys.exit(common.main(make))
