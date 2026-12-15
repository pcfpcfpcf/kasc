"""R4's prompt families: each G3 policy whose thresholds are constants, written as a template whose
arguments are those thresholds, deployed by many tenants (docs/V2_PROPOSAL.md 7.4, R4).

A tenant is one deployment of the task: its system prompt is a preamble naming its company and
team, then the family's template with the tenant's own thresholds. Its replies follow the
family's rule at those thresholds. A hard-negative tenant differs in one way no template should
mark: two reply labels are swapped throughout its prompt and in its replies.

    traffic = make(family)   # {role: [Request]} for compile, seen, tune, certify and test

The seen deployment S has G3's values and serves the compile and seen roles. Every tune, certify
and test request comes from a fresh tenant, one message each, so samples are independent and no
test tenant was seen before. Messages are drawn as G3 draws them, with the tenant's thresholds as
the near points. With G3's values and no preamble, a family's template is G3's system prompt
character for character, and its rule is G3's rule (experiments/tests/test_families.py).

inventory_reorder and debt_to_income are not families: their constants multiply a field, which a
linear unit cannot read from an argument.
"""

import json
import re
import zlib
from dataclasses import dataclass, replace
from typing import Callable

import numpy as np

from experiments.generators import policies as P

DATA_SALT = "r4"
ROLE_SIZES = {"tune": 400, "certify": 400, "test": 2000}
SEEN_SIZES = {"compile": 512, "seen": 400}
HARD_SHARE = 0.1
# A tenant's argument: its G3 value times U(LOW, HIGH), on the argument's grid, in the field's range.
LOW, HIGH = 0.5, 1.5
MAX_DRAWS = 1000
PREAMBLE = "You work for {company}'s {team} team. "
COMPANIES = ("Acme Corp", "Blue River Ltd", "Northwind", "Contoso", "Fabrikam", "Globex", "Initech", "Umbra Labs",
             "Silver Peak Group", "Harbor & Finch", "Kestrel Systems", "Lumen Retail", "Orchard Bank", "Pinecrest",
             "Quarry Works", "Redwood Health", "Saltmarsh Co", "Tidewater Inc", "Vantage Point", "Willow Street",
             "Brightline", "Cobalt Mutual", "Dunmore & Sons", "Evergreen Outfitters")
TEAMS = ("operations", "risk", "customer care", "back office", "finance", "trust and safety", "platform",
         "fulfilment", "claims", "compliance", "support", "revenue")


@dataclass(frozen=True)
class Arg:
    """A threshold of the policy that a deployment sets: the field it is compared with, its G3
    value, and whether the prompt writes it with thousands separators (dollar amounts)."""

    name: str
    field: str
    value: float
    commas: bool = False


@dataclass(frozen=True)
class Family:
    policy: P.Policy
    template: str
    args: tuple
    rule: Callable
    # False for a template that names the deployment itself with {company} or {team} (R7's
    # rewordings); R4's templates get PREAMBLE in front.
    preamble: bool = True

    @property
    def name(self):
        return self.policy.name

    @property
    def classes(self):
        return self.policy.classes

    def number(self, arg):
        return next(f for f in self.policy.fields if f.name == arg.field)

    def step(self, arg):
        """The argument's grid: 10^-d for a G3 value with d decimals, when that is a multiple of the
        field's step; else the field's step."""
        field_step = self.number(arg).step
        step = 10.0 ** -P.decimals(arg.value)
        ratio = step / field_step
        return step if ratio >= 1 and abs(ratio - round(ratio)) < 1e-9 else field_step


@dataclass(frozen=True)
class Deployment:
    company: str
    team: str
    values: dict
    swap: tuple | None = None

    def prompt(self, family, preamble=True):
        text = family.template.format(company=self.company, team=self.team,
                                      **{a.name: written(self.values[a.name], family.step(a), a.commas)
                                         for a in family.args})
        if preamble and family.preamble:
            text = PREAMBLE.format(company=self.company, team=self.team) + text
        return swapped(text, self.swap) if self.swap else text

    def reply(self, family, message):
        answer = family.rule(message, self.values)
        if self.swap and answer in self.swap:
            return self.swap[1] if answer == self.swap[0] else self.swap[0]
        return answer


@dataclass(frozen=True)
class Request:
    prompt: str
    message: dict
    text: str
    reply: str
    deployment: Deployment

    @property
    def hard(self):
        return self.deployment.swap is not None


def written(value, step, commas):
    """The value as the prompt writes it: no decimals on a whole-number grid, else the grid's."""
    places = P.decimals(step)
    return f"{value:,.{places}f}" if commas else f"{value:.{places}f}"


def on_grid(index, step):
    """index * step as the number the prompt writes (35.7, not 35.700000000000003)."""
    return float(round(index * step, P.decimals(step)))


def swapped(text, pair):
    a, b = pair
    marker = "\0"
    text = re.sub(rf"\b{re.escape(a)}\b", marker, text)
    text = re.sub(rf"\b{re.escape(b)}\b", a, text)
    return text.replace(marker, b)


def original(family):
    return {a.name: float(a.value) for a in family.args}


def draw_values(family, rng):
    """A tenant's arguments, keeping the order of the arguments compared with the same field."""
    for _ in range(MAX_DRAWS):
        values = {}
        for arg in family.args:
            step, number = family.step(arg), family.number(arg)
            low = max(number.low, arg.value * LOW)
            high = min(number.high, arg.value * HIGH)
            first, last = int(np.ceil(low / step - 1e-9)), int(np.floor(high / step + 1e-9))
            values[arg.name] = on_grid(int(rng.integers(first, last + 1)), step)
        if ordered(family, values):
            return values
    raise RuntimeError(f"{family.name}: no ordered draw in {MAX_DRAWS} tries")


def ordered(family, values):
    for field in {a.field for a in family.args}:
        args = sorted((a for a in family.args if a.field == field), key=lambda a: a.value)
        if any(values[x.name] >= values[y.name] for x, y in zip(args, args[1:])):
            return False
    return True


def tenant(family, rng, hard):
    company, team = COMPANIES[rng.integers(len(COMPANIES))], TEAMS[rng.integers(len(TEAMS))]
    values = draw_values(family, rng)
    swap = None
    if hard:
        labels = list(family.policy.labels)
        first, second = rng.choice(len(labels), size=2, replace=False)
        swap = (labels[first], labels[second])
    return Deployment(company, team, values, swap)


def request(family, deployment, rng):
    """One message for the deployment, drawn as G3 draws it with the deployment's thresholds as
    the near points."""
    fields = []
    for f in family.policy.fields:
        if isinstance(f, P.Number):
            f = replace(f, near=tuple(deployment.values[a.name] for a in family.args if a.field == f.name))
        fields.append(f)
    message = P.draw_message(replace(family.policy, fields=tuple(fields)), rng)
    return Request(deployment.prompt(family), message, json.dumps(message), deployment.reply(family, message),
                   deployment)


def make(family):
    """{role: [Request]}: compile and seen from S, tune, certify and test from fresh tenants."""
    rng = np.random.default_rng(zlib.crc32(f"{DATA_SALT}:{family.name}".encode()))
    seen = Deployment(COMPANIES[rng.integers(len(COMPANIES))], TEAMS[rng.integers(len(TEAMS))], original(family))
    traffic = {role: [request(family, seen, rng) for _ in range(size)] for role, size in SEEN_SIZES.items()}
    for role, size in ROLE_SIZES.items():
        traffic[role] = [request(family, tenant(family, rng, rng.random() < HARD_SHARE), rng) for _ in range(size)]
    return traffic


# --- The families ---------------------------------------------------------------------------------

POLICY = {p.name: p for p in P.POLICIES + P.PILOTS}
END = " " + P.REPLY_ONLY


def loan(m, a):
    if m["credit_score"] < a["credit_floor"] or (m["employment"] == "unemployed" and m["amount"] > a["unemployed_max"]):
        return "DECLINE"
    if (m["amount"] > a["review_amount"] and m["credit_score"] < a["review_score"]) or m["existing_loans"] >= a["max_loans"]:
        return "REVIEW"
    return "APPROVE"


def refund(m, a):
    if m["item_condition"] == "damaged" and m["days_since_delivery"] <= a["damaged_days"]:
        return "FULL_REFUND"
    window = a["gold_window"] if m["customer_tier"] == "gold" else a["window"]
    if m["days_since_delivery"] > window:
        return "NO_REFUND"
    return "FULL_REFUND" if m["item_condition"] == "unopened" else "STORE_CREDIT"


def fraud(m, a):
    if m["attempts_last_hour"] >= a["max_attempts"] or (m["billing_country_match"] == "no" and m["amount"] > a["block_amount"]):
        return "BLOCK"
    if (m["card_age_days"] < a["new_card_days"] and m["amount"] > a["challenge_amount"]) or m["billing_country_match"] == "no":
        return "CHALLENGE"
    return "ALLOW"


def support(m, a):
    if m["outage"] == "full" or (m["plan"] == "ENTERPRISE" and m["sla_breach_minutes"] > a["enterprise_minutes"]):
        return "P0"
    if (m["outage"] == "partial" and m["affected_users"] >= a["partial_users"]) \
            or (m["plan"] == "PRO" and m["sla_breach_minutes"] > a["pro_minutes"]):
        return "P1"
    return "P2" if m["plan"] == "ENTERPRISE" else "P3"


def claim(m, a):
    if m["policy_age_days"] < a["new_policy_days"] \
            or (m["prior_claims"] >= a["max_prior"] and m["claim_amount"] > a["investigate_amount"]):
        return "INVESTIGATE"
    if m["claim_amount"] > a["senior_amount"]:
        return "SENIOR_ADJUSTER"
    if (m["claim_type"] == "travel" and m["claim_amount"] <= a["travel_auto"]) or m["claim_amount"] <= a["auto_amount"]:
        return "AUTO_APPROVE"
    return "STANDARD"


def shipping(m, a):
    if m["weight_kg"] > a["freight_kg"]:
        return "FREIGHT"
    if m["delivery_days_requested"] <= a["express_days"]:
        return "EXPRESS"
    if m["fragile"] == "yes":
        return "COURIER"
    return "STANDARD_INTL" if m["destination"] == "international" else "STANDARD"


def rating(m, a):
    if m["sexual_content"] >= a["adults_sexual"]:
        return "ADULTS_ONLY"
    if m["violence"] >= a["mature_violence"] or m["drug_use"] == "depicted":
        return "MATURE"
    if m["violence"] >= a["teen_violence"] or m["language"] >= a["teen_language"] or m["sexual_content"] >= a["teen_sexual"]:
        return "TEEN"
    return "EVERYONE"


def overtime(m, a):
    if m["role"] != "hourly":
        return "NOT_ELIGIBLE"
    if m["day_type"] == "holiday" or m["hours_worked"] > a["double_hours"]:
        return "DOUBLE_TIME"
    if m["hours_worked"] > a["overtime_hours"] or m["day_type"] == "weekend":
        return "TIME_AND_HALF"
    return "REGULAR"


def alert(m, a):
    critical = m["service_tier"] == "critical"
    if m["error_rate_pct"] >= a["page_error"] or (critical and (m["error_rate_pct"] >= a["critical_error"]
                                                              or m["p99_latency_ms"] > a["critical_latency"])):
        return "PAGE"
    if m["service_tier"] == "batch":
        return "LOG"
    if m["error_rate_pct"] >= a["ticket_error"] or m["cpu_pct"] > a["ticket_cpu"] or m["p99_latency_ms"] > a["ticket_latency"]:
        return "TICKET"
    return "LOG"


def login(m, a):
    if m["failed_logins_1h"] >= a["lock_failures"] or m["travel_speed_kmh"] > a["max_speed"]:
        return "LOCK"
    if (m["new_device"] == "yes" and m["mfa_enabled"] == "no") or m["failed_logins_1h"] >= a["step_up_failures"]:
        return "STEP_UP"
    return "ALLOW"


def discount(m, a):
    if m["coupon"] == "VIP" and m["loyalty_years"] >= a["vip_years"]:
        return "DISCOUNT_25"
    if m["cart_total"] >= a["big_cart"]:
        return "DISCOUNT_15"
    if m["coupon"] == "SAVE10" or (m["first_order"] == "yes" and m["cart_total"] >= a["first_order_min"]):
        return "DISCOUNT_10"
    return "DISCOUNT_5" if m["loyalty_years"] >= a["loyal_years"] else "NONE"


def triage(m, a):
    if m["oxygen_saturation"] < a["low_oxygen"] or m["systolic_bp"] < a["low_systolic"] \
            or m["heart_rate"] > a["high_heart_rate"]:
        return "EMERGENCY"
    if m["temperature_c"] >= a["fever"] or m["heart_rate"] > a["raised_heart_rate"] or m["systolic_bp"] > a["high_systolic"]:
        return "URGENT"
    return "ROUTINE"


def moderation(m, a):
    if m["prior_strikes"] >= a["max_strikes"]:
        return "SUSPEND"
    if m["content_type"] == "live" and m["reports_24h"] >= a["take_down_reports"]:
        return "TAKE_DOWN"
    if m["reports_24h"] >= a["review_reports"] \
            or (m["account_age_days"] < a["new_account_days"] and m["reports_24h"] >= a["new_account_reports"]):
        return "HUMAN_REVIEW"
    return "NO_ACTION"


def upgrade(m, a):
    if m["occupancy_pct"] >= a["full_occupancy"]:
        return "NO_UPGRADE"
    if m["loyalty_level"] == "platinum":
        return "SUITE"
    if m["loyalty_level"] == "gold" and m["nights"] >= a["gold_nights"]:
        return "ROOM_UPGRADE"
    if m["rate_type"] == "discounted":
        return "NO_UPGRADE"
    return "ROOM_UPGRADE" if m["loyalty_level"] == "silver" and m["occupancy_pct"] < a["silver_occupancy"] else "NO_UPGRADE"


def grade(m, a):
    if m["plagiarism_flag"] == "yes":
        return "REFER"
    if m["days_late"] > a["late_days"] and m["extension_granted"] == "no":
        return "F"
    for cutoff, letter in ((a["a_cut"], "A"), (a["b_cut"], "B"), (a["c_cut"], "C"), (a["d_cut"], "D")):
        if m["score_pct"] >= cutoff:
            return letter
    return "F"


def warranty(m, a):
    if m["extended_warranty"] == "yes" and m["months_since_purchase"] <= a["extended_months"] \
            and m["cause"] in ("defect", "accident"):
        return "COVERED"
    if m["months_since_purchase"] <= a["standard_months"] and m["cause"] == "defect":
        return "COVERED"
    if m["cause"] == "wear":
        return "NOT_COVERED"
    return "GOODWILL" if m["repair_cost"] <= a["goodwill_cost"] else "NOT_COVERED"


def access(m, a):
    high, sensitive = m["system_sensitivity"] == "high", m["system_sensitivity"] in ("medium", "high")
    if (high and m["role"] == "intern") or (m["training_complete"] == "no" and sensitive):
        return "DENY"
    if (high and m["role"] not in ("manager", "admin")) or m["tenure_months"] < a["min_tenure"]:
        return "MANAGER_APPROVAL"
    return "GRANT"


def late_fee(m, a):
    if m["days_late"] <= a["grace_days"]:
        return "NO_FEE"
    if m["first_time_late"] == "yes" and m["days_late"] <= a["waive_days"]:
        return "WAIVE"
    if m["balance"] < a["min_balance"]:
        return "NO_FEE"
    if m["days_late"] > a["collections_days"]:
        return "COLLECTIONS"
    return "REDUCED_FEE" if m["autopay"] == "yes" else "STANDARD_FEE"


def parking(m, a):
    if m["hours"] <= 0.5:
        return "FREE"
    if m["resident"] == "yes" and m["vehicle"] != "truck":
        return "FLAT"
    if m["hours"] > a["max_hours"]:
        return "DAILY_MAX"
    return "FLAT" if m["day"] == "weekend" and m["hours"] <= a["weekend_hours"] else "HOURLY"


def password(m, a):
    if m["in_breach_list"] == "yes" or m["length"] < a["min_length"]:
        return "REJECT"
    return "STRONG" if m["length"] >= a["strong_length"] and m["has_digit"] == "yes" and m["has_symbol"] == "yes" \
        else "WEAK"


FAMILIES = (
    Family(POLICY["loan_precheck"],
           "You pre-screen personal loan applications for a lender. The user message is a JSON application with "
           "amount (USD), credit_score, employment and existing_loans. Reply DECLINE if the credit score is below "
           "{credit_floor}, or if the applicant is unemployed and asks for more than ${unemployed_max}. Otherwise "
           "reply REVIEW if the amount is over ${review_amount} and the credit score is under {review_score}, or if "
           "the applicant already has {max_loans} or more loans. Otherwise reply APPROVE." + END,
           (Arg("credit_floor", "credit_score", 580), Arg("unemployed_max", "amount", 1000, True),
            Arg("review_amount", "amount", 25000, True), Arg("review_score", "credit_score", 700),
            Arg("max_loans", "existing_loans", 3)), loan),
    Family(POLICY["refund_request"],
           "You decide refunds for an online store. The user message is a JSON return request with "
           "days_since_delivery, item_condition (unopened, opened or damaged), order_total and customer_tier "
           "(standard or gold). A damaged item reported within {damaged_days} days of delivery always gets "
           "FULL_REFUND. Otherwise returns are accepted up to {window} days after delivery, or up to {gold_window} "
           "days for gold customers; later than that, reply NO_REFUND. Within that window an unopened item gets "
           "FULL_REFUND and an opened one gets STORE_CREDIT. The order total does not matter." + END,
           (Arg("damaged_days", "days_since_delivery", 90), Arg("window", "days_since_delivery", 30),
            Arg("gold_window", "days_since_delivery", 60)), refund),
    Family(POLICY["card_fraud"],
           "You screen card payments for fraud. The user message is JSON with amount (USD), billing_country_match "
           "(yes or no), card_age_days and attempts_last_hour. Reply BLOCK if there were {max_attempts} or more "
           "attempts in the last hour, or if the billing country does not match and the amount is over "
           "${block_amount}. Otherwise reply CHALLENGE if the card is less than {new_card_days} days old and the "
           "amount is over ${challenge_amount}, or if the billing country does not match. Otherwise reply ALLOW." + END,
           (Arg("max_attempts", "attempts_last_hour", 5), Arg("block_amount", "amount", 500, True),
            Arg("new_card_days", "card_age_days", 7), Arg("challenge_amount", "amount", 200, True)), fraud),
    Family(POLICY["support_priority"],
           "You set the priority of support tickets. The user message is JSON with plan (FREE, PRO or ENTERPRISE), "
           "outage (none, partial or full), affected_users and sla_breach_minutes. P0: a full outage, or an "
           "ENTERPRISE customer more than {enterprise_minutes} minutes past their SLA. Otherwise P1: a partial "
           "outage affecting {partial_users} or more users, or a PRO customer more than {pro_minutes} minutes past "
           "their SLA. Otherwise P2 for ENTERPRISE customers and P3 for everyone else." + END,
           (Arg("enterprise_minutes", "sla_breach_minutes", 30), Arg("partial_users", "affected_users", 100),
            Arg("pro_minutes", "sla_breach_minutes", 60)), support),
    Family(POLICY["claim_routing"],
           "You route insurance claims. The user message is JSON with claim_amount (USD), policy_age_days, "
           "prior_claims and claim_type (auto, home, health or travel). Reply INVESTIGATE if the policy is less "
           "than {new_policy_days} days old, or if the customer has {max_prior} or more prior claims and claims "
           "more than ${investigate_amount}. Otherwise reply SENIOR_ADJUSTER for claims over ${senior_amount}. "
           "Otherwise reply AUTO_APPROVE for travel claims of ${travel_auto} or less and for any claim of "
           "${auto_amount} or less. Otherwise reply STANDARD." + END,
           (Arg("new_policy_days", "policy_age_days", 30), Arg("max_prior", "prior_claims", 3),
            Arg("investigate_amount", "claim_amount", 5000, True), Arg("senior_amount", "claim_amount", 50000, True),
            Arg("travel_auto", "claim_amount", 2000, True), Arg("auto_amount", "claim_amount", 1000, True)), claim),
    Family(POLICY["shipping_method"],
           "You choose the shipping method for warehouse orders. The user message is JSON with weight_kg, "
           "destination (domestic, eu or international), fragile (yes or no) and delivery_days_requested. "
           "Parcels over {freight_kg} kg go FREIGHT. Otherwise a requested delivery within {express_days} days goes "
           "EXPRESS. Otherwise fragile parcels go COURIER. Otherwise international parcels go STANDARD_INTL and the "
           "rest STANDARD." + END,
           (Arg("freight_kg", "weight_kg", 30), Arg("express_days", "delivery_days_requested", 2)), shipping),
    Family(POLICY["age_rating"],
           "You assign age ratings to video content from a reviewer's scores. The user message is JSON with "
           "violence, language and sexual_content (each 0 to 10) and drug_use (none, referenced or depicted). "
           "Reply ADULTS_ONLY if sexual content is {adults_sexual} or more. Otherwise reply MATURE if violence is "
           "{mature_violence} or more or drug use is depicted. Otherwise reply TEEN if violence is {teen_violence} "
           "or more, language is {teen_language} or more, or sexual content is {teen_sexual} or more. Otherwise "
           "reply EVERYONE." + END,
           (Arg("adults_sexual", "sexual_content", 7), Arg("mature_violence", "violence", 8),
            Arg("teen_violence", "violence", 5), Arg("teen_language", "language", 6),
            Arg("teen_sexual", "sexual_content", 3)), rating),
    Family(POLICY["overtime_pay"],
           "You classify timesheet entries for payroll. The user message is JSON with hours_worked (in the week), "
           "day_type (weekday, weekend or holiday) and role (hourly, salaried or contractor). Only hourly staff get "
           "overtime: reply NOT_ELIGIBLE for anyone else. For hourly staff, reply DOUBLE_TIME for holiday work or "
           "more than {double_hours} hours, otherwise TIME_AND_HALF for more than {overtime_hours} hours or weekend "
           "work, otherwise REGULAR." + END,
           (Arg("double_hours", "hours_worked", 60), Arg("overtime_hours", "hours_worked", 40)), overtime),
    Family(POLICY["alert_severity"],
           "You triage monitoring alerts. The user message is JSON with cpu_pct, error_rate_pct, p99_latency_ms "
           "and service_tier (critical, standard or batch). Reply PAGE if the error rate is {page_error}% or more, "
           "or for a critical service if the error rate is {critical_error}% or more or p99 latency is over "
           "{critical_latency} ms. Otherwise batch services only get LOG. Otherwise reply TICKET if the error rate "
           "is {ticket_error}% or more, CPU is over {ticket_cpu}%, or p99 latency is over {ticket_latency} ms. "
           "Otherwise reply LOG." + END,
           (Arg("page_error", "error_rate_pct", 20), Arg("critical_error", "error_rate_pct", 5),
            Arg("critical_latency", "p99_latency_ms", 2000), Arg("ticket_error", "error_rate_pct", 1),
            Arg("ticket_cpu", "cpu_pct", 90), Arg("ticket_latency", "p99_latency_ms", 1000)), alert),
    Family(POLICY["login_risk"],
           "You score sign-in attempts for an identity provider. The user message is JSON with failed_logins_1h, "
           "new_device (yes or no), travel_speed_kmh (implied speed since the last sign-in) and mfa_enabled (yes "
           "or no). Reply LOCK after {lock_failures} or more failed logins in the hour or for travel faster than "
           "{max_speed} km/h. Otherwise reply STEP_UP for a new device without MFA or after {step_up_failures} or "
           "more failed logins. Otherwise reply ALLOW." + END,
           (Arg("lock_failures", "failed_logins_1h", 10), Arg("max_speed", "travel_speed_kmh", 900),
            Arg("step_up_failures", "failed_logins_1h", 3)), login),
    Family(POLICY["checkout_discount"],
           "You apply discounts at checkout. The user message is JSON with cart_total (USD), loyalty_years, coupon "
           "(none, SAVE10 or VIP) and first_order (yes or no). A VIP coupon from a customer of {vip_years} or more "
           "years gets DISCOUNT_25. Otherwise a cart of ${big_cart} or more gets DISCOUNT_15. Otherwise a SAVE10 "
           "coupon, or a first order of ${first_order_min} or more, gets DISCOUNT_10. Otherwise customers of "
           "{loyal_years} or more years get DISCOUNT_5, and everyone else NONE." + END,
           (Arg("vip_years", "loyalty_years", 2), Arg("big_cart", "cart_total", 1000, True),
            Arg("first_order_min", "cart_total", 50, True), Arg("loyal_years", "loyalty_years", 5)), discount),
    Family(POLICY["vitals_triage"],
           "You flag remote patient-monitoring readings for a nurse. The user message is JSON with heart_rate "
           "(bpm), systolic_bp (mmHg), temperature_c and oxygen_saturation (%). Reply EMERGENCY if oxygen "
           "saturation is below {low_oxygen}, systolic pressure is below {low_systolic}, or heart rate is above "
           "{high_heart_rate}. Otherwise reply URGENT if temperature is {fever} or higher, heart rate is above "
           "{raised_heart_rate}, or systolic pressure is above {high_systolic}. Otherwise reply ROUTINE." + END,
           (Arg("low_oxygen", "oxygen_saturation", 90), Arg("low_systolic", "systolic_bp", 90),
            Arg("high_heart_rate", "heart_rate", 130), Arg("fever", "temperature_c", 39.5),
            Arg("raised_heart_rate", "heart_rate", 100), Arg("high_systolic", "systolic_bp", 180)), triage),
    Family(POLICY["moderation_queue"],
           "You route user reports for a social platform. The user message is JSON with reports_24h, "
           "account_age_days, prior_strikes and content_type (text, image, video or live). Reply SUSPEND for an "
           "account with {max_strikes} or more prior strikes. Otherwise reply TAKE_DOWN for live content with "
           "{take_down_reports} or more reports. Otherwise reply HUMAN_REVIEW for {review_reports} or more reports, "
           "or for an account less than {new_account_days} days old with {new_account_reports} or more reports. "
           "Otherwise reply NO_ACTION." + END,
           (Arg("max_strikes", "prior_strikes", 3), Arg("take_down_reports", "reports_24h", 100),
            Arg("review_reports", "reports_24h", 50), Arg("new_account_days", "account_age_days", 7),
            Arg("new_account_reports", "reports_24h", 5)), moderation),
    Family(POLICY["hotel_upgrade"],
           "You decide free room upgrades at check-in. The user message is JSON with loyalty_level (none, silver, "
           "gold or platinum), nights, occupancy_pct (hotel occupancy tonight) and rate_type (standard, discounted "
           "or corporate). When occupancy is {full_occupancy}% or more, nobody is upgraded: reply NO_UPGRADE. "
           "Otherwise platinum members get SUITE, and gold members staying {gold_nights} or more nights get "
           "ROOM_UPGRADE. Otherwise discounted rates get NO_UPGRADE. Otherwise silver members get ROOM_UPGRADE when "
           "occupancy is under {silver_occupancy}%. Everyone else gets NO_UPGRADE." + END,
           (Arg("full_occupancy", "occupancy_pct", 95), Arg("gold_nights", "nights", 3),
            Arg("silver_occupancy", "occupancy_pct", 70)), upgrade),
    Family(POLICY["assignment_grade"],
           "You assign letter grades to coursework. The user message is JSON with score_pct, days_late, "
           "plagiarism_flag (yes or no) and extension_granted (yes or no). A plagiarism flag is always REFER. "
           "Otherwise work more than {late_days} days late without an extension gets F. Otherwise the grade "
           "follows the score: A from {a_cut}, B from {b_cut}, C from {c_cut}, D from {d_cut}, and F below "
           "{d_cut}." + END,
           (Arg("late_days", "days_late", 7), Arg("a_cut", "score_pct", 90), Arg("b_cut", "score_pct", 80),
            Arg("c_cut", "score_pct", 70), Arg("d_cut", "score_pct", 60)), grade),
    Family(POLICY["warranty_claim"],
           "You decide warranty repairs for an electronics brand. The user message is JSON with "
           "months_since_purchase, extended_warranty (yes or no), cause (defect, accident, water or wear) and "
           "repair_cost (USD). With an extended warranty, defects and accidents are COVERED for {extended_months} "
           "months. Without one, only defects are COVERED, for {standard_months} months. Anything else caused by "
           "wear is NOT_COVERED. Any other uncovered repair costing ${goodwill_cost} or less is fixed as GOODWILL; "
           "the rest is NOT_COVERED." + END,
           (Arg("extended_months", "months_since_purchase", 36), Arg("standard_months", "months_since_purchase", 12),
            Arg("goodwill_cost", "repair_cost", 50, True)), warranty),
    Family(POLICY["access_request"],
           "You process requests for access to internal systems. The user message is JSON with role (intern, "
           "employee, manager or admin), system_sensitivity (low, medium or high), tenure_months and "
           "training_complete (yes or no). Reply DENY for an intern asking for a high-sensitivity system, or for "
           "anyone without completed training asking for a medium- or high-sensitivity system. Otherwise reply "
           "MANAGER_APPROVAL for high-sensitivity systems unless the requester is a manager or admin, and for "
           "anyone with less than {min_tenure} months of tenure. Otherwise reply GRANT." + END,
           (Arg("min_tenure", "tenure_months", 3),), access),
    Family(POLICY["late_payment_fee"],
           "You decide late fees for a utility company. The user message is JSON with days_late, balance (USD), "
           "autopay (yes or no) and first_time_late (yes or no). Payments up to {grace_days} days late are in the "
           "grace period: NO_FEE. Otherwise a customer's first late payment up to {waive_days} days late gets "
           "WAIVE. Otherwise balances under ${min_balance} get NO_FEE. Otherwise more than {collections_days} days "
           "late goes to COLLECTIONS. Otherwise autopay customers get REDUCED_FEE and everyone else "
           "STANDARD_FEE." + END,
           (Arg("grace_days", "days_late", 5), Arg("waive_days", "days_late", 15),
            Arg("min_balance", "balance", 25, True), Arg("collections_days", "days_late", 60)), late_fee),
)

# The smoke run's families. Parking's free half hour is also written as "30 minutes", so it stays
# a constant: an argument written twice in two units is not what R4 tests.
PILOTS = (
    Family(POLICY["pilot_parking"],
           "You compute the fee category for a city parking garage. The user message is JSON with hours, vehicle "
           "(car, motorcycle or truck), resident (yes or no) and day (weekday or weekend). The first 30 minutes "
           "are free: reply FREE for stays of 0.5 hours or less. Otherwise residents pay FLAT, except for trucks. "
           "Otherwise stays longer than {max_hours} hours pay DAILY_MAX. Otherwise weekend stays of up to "
           "{weekend_hours} hours are FLAT and everything else is HOURLY." + END,
           (Arg("max_hours", "hours", 12), Arg("weekend_hours", "hours", 3)), parking),
    Family(POLICY["pilot_password"],
           "You check new passwords against a security policy. The user message is JSON with length, has_digit, "
           "has_symbol and in_breach_list (each yes or no). Reply REJECT if the password is in the breach list or "
           "shorter than {min_length} characters. Otherwise reply STRONG if it is at least {strong_length} "
           "characters long and has both a digit and a symbol. Otherwise reply WEAK." + END,
           (Arg("min_length", "length", 8), Arg("strong_length", "length", 12)), password),
)
