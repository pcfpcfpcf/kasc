# WSP policy for ticket triage: the SLA escalation rules over a latent text severity.
# Reads text:SEV_CRIT|SEV_HIGH|SEV_LOW|SPAM (ridge scores in [0, 1]) and the ticket's fields.
# A severity counts only when its score beats every other by MARGIN; otherwise no column fires
# and kascd abstains.
import kasc_wsp as wsp

MARGIN = 0.25
SEVERITIES = ["SEV_CRIT", "SEV_HIGH", "SEV_LOW", "SPAM"]

job = wsp.read_payload()
f = wsp.index(job)


def score(s):
    return f["text:" + s]


# Layer 1: pairwise severity margins and field thresholds.
l1 = wsp.Layer(len(job["features"]))
beats = {}
for s in SEVERITIES:
    for o in SEVERITIES:
        if s != o:
            beats[s, o] = l1.unit({score(s): wsp.GAIN, score(o): -wsp.GAIN}, 0.5 - wsp.GAIN * MARGIN)
ent, pro = l1.copy(f["plan=ENTERPRISE"]), l1.copy(f["plan=PRO"])
inc3 = l1.above(f["open_incidents"], wsp.norm(job, "open_incidents", 2.5))
inc7 = l1.above(f["open_incidents"], wsp.norm(job, "open_incidents", 6.5))
b30 = l1.above(f["sla_breach_mins"], wsp.norm(job, "sla_breach_mins", 30.5))
b45 = l1.above(f["sla_breach_mins"], wsp.norm(job, "sla_breach_mins", 45.5))
b60 = l1.above(f["sla_breach_mins"], wsp.norm(job, "sla_breach_mins", 60.5))

# Layer 2: the clear severity, and the field conjunctions the policy uses.
l2 = wsp.Layer(l1.width)
clear = {s: l2.all_of([beats[s, o] for o in SEVERITIES if o != s]) for s in SEVERITIES}
ent_b30, ent_b45 = l2.all_of([ent, b30]), l2.all_of([ent, b45])
pro_b60, ent_inc3 = l2.all_of([pro, b60]), l2.all_of([ent, inc3])
many = l2.copy(inc7)

# Layer 3: one unit per policy clause (rules in priority order, see the system prompt).
l3 = wsp.Layer(l2.width)
clauses = {
    "P0_PAGE": [l3.copy(clear["SEV_CRIT"]), l3.all_of([clear["SEV_HIGH"], ent_b30]),
                l3.all_of([clear["SEV_HIGH"], many]), l3.all_of([clear["SEV_LOW"], many])],
    "P1_URGENT": [l3.unit({clear["SEV_HIGH"]: 1, ent_b30: -1, many: -1}),
                  l3.unit({clear["SEV_LOW"]: 1, pro_b60: 1, many: -1}, -1),
                  l3.unit({clear["SEV_LOW"]: 1, ent_b45: 1, many: -1, pro_b60: -1}, -1)],
    "P2_NORMAL": [l3.unit({clear["SEV_LOW"]: 1, many: -1, pro_b60: -1, ent_b45: -1}),
                  l3.all_of([clear["SPAM"], ent_inc3])],
    "SPAM_CLOSE": [l3.unit({clear["SPAM"]: 1, ent_inc3: -1})],
}

# Layer 4: one column per class, in the order the worker asks for.
out = wsp.Layer(l3.width)
for name in job["classes"]:
    out.any_of(clauses[name])
wsp.emit([l1, l2, l3, out])
