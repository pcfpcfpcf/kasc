"""Formal SLA/tier escalation policy for support-ticket triage.

Shared by the dataset generator (to label traces) and the compiler (to recover base severity
analytically and to marginalise severity probabilities into label probabilities). It holds no
data and no learned state.
"""

SEVERITIES = ("SEV_CRIT", "SEV_HIGH", "SEV_LOW", "SPAM")
SEV_CRIT, SEV_HIGH, SEV_LOW, SPAM = range(4)

LABELS = ("P0_PAGE", "P1_URGENT", "P2_NORMAL", "SPAM_CLOSE")
P0_PAGE, P1_URGENT, P2_NORMAL, SPAM_CLOSE = range(4)

# meta layout: [FREE, PRO, ENTERPRISE, open_incidents (0..10), sla_breach_mins (0..120)]
META_FIELDS = ("FREE", "PRO", "ENTERPRISE", "open_incidents", "sla_breach_mins")
FREE, PRO, ENTERPRISE, OPEN_INCIDENTS, SLA_BREACH_MINS = range(5)

SPAM_KEEP_INCIDENTS = 3
PAGE_INCIDENTS = 7
ENTERPRISE_HIGH_BREACH = 30
PRO_LOW_BREACH = 60
ENTERPRISE_LOW_BREACH = 45


def apply_policy(severity, meta):
    """Final label for one ticket, rules in priority order."""
    enterprise, pro = meta[ENTERPRISE] == 1, meta[PRO] == 1
    incidents, breach = meta[OPEN_INCIDENTS], meta[SLA_BREACH_MINS]
    if severity == SPAM:
        return P2_NORMAL if enterprise and incidents >= SPAM_KEEP_INCIDENTS else SPAM_CLOSE
    if (
        severity == SEV_CRIT
        or (enterprise and severity == SEV_HIGH and breach > ENTERPRISE_HIGH_BREACH)
        or incidents >= PAGE_INCIDENTS
    ):
        return P0_PAGE
    if (
        severity == SEV_HIGH
        or (pro and severity == SEV_LOW and breach > PRO_LOW_BREACH)
        or (enterprise and severity == SEV_LOW and breach > ENTERPRISE_LOW_BREACH)
    ):
        return P1_URGENT
    return P2_NORMAL


def consistent_severities(meta, label):
    """Every severity the policy maps to `label` under `meta`."""
    return [s for s in range(len(SEVERITIES)) if apply_policy(s, meta) == label]
