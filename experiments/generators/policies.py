"""G3's routes: an LLM route per business rule over a JSON message's fields, the kind of route a
weight-space program can serve exactly.

Each policy is what an application would deploy: a system prompt stating the rule in prose, and
user messages that are JSON objects of fields. The reference function (`rule`) is the rule as
the prompt states it and stands in for the upstream LLM's replies (docs/V2_PROPOSAL.md 7.3,
"Teacher"). Twenty policies are G3's; two more (PILOTS) are for its smoke run only.

Two policies (inventory_reorder, debt_to_income) compare one field with a multiple of another.
A decision table's conditions each read one field, so those two probe what the table format
cannot express; a WSP script can write the linear unit directly.

Traffic: numbers are drawn on the field's grid (its step), uniformly over its range (log-uniform
for counts and amounts, `log`), except that NEAR_SHARE of draws land within NEAR_STEPS steps of
one of the rule's thresholds, where a rule written slightly wrong (> for >=, 30 for 60) shows.
Enums are drawn with their `weights` (uniform when none). Each policy's traffic comes from its own
seed (crc32 of its name), so it is identical in every process.
"""

import json
import zlib
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

ROLE_SIZES = {"compile": 512, "certify": 400, "test": 2000}
# Salts every policy's seed. Development runs used other draws, so G3's traffic was never looked at
# before its pre-registration.
DATA_SALT = "g3"
NEAR_SHARE = 0.3
NEAR_STEPS = 2
REPLY_ONLY = "Reply with exactly one label and nothing else."


@dataclass(frozen=True)
class Number:
    name: str
    low: float
    high: float
    step: float = 1
    near: tuple = ()
    # Counts and amounts: most values small, a long tail (log-uniform over the range).
    log: bool = False


@dataclass(frozen=True)
class Enum:
    name: str
    values: tuple
    weights: tuple | None = None


@dataclass(frozen=True)
class Policy:
    name: str
    system: str
    fields: tuple
    rule: Callable
    # Draws the number fields that depend on each other (the linear policies); None: independent.
    sample: Callable | None = None
    linear: bool = False
    labels: tuple = field(default=())

    @property
    def classes(self):
        return tuple(sorted(self.labels))


def decimals(step):
    """Digits after the point that the grid of `step` needs (0.25 -> 2, 0.1 -> 1, 5 -> 0)."""
    text = repr(float(step))
    return 0 if text.endswith(".0") else len(text.split(".")[1])


def on_grid(value, number):
    """`value` snapped to the field's grid and range, as a JSON-ready int or float."""
    value = min(max(round(value / number.step) * number.step, number.low), number.high)
    places = decimals(number.step)
    return int(round(value)) if places == 0 else round(value, places)


def draw_number(number, rng):
    if number.near and rng.random() < NEAR_SHARE:
        offset = rng.integers(-NEAR_STEPS, NEAR_STEPS + 1) * number.step
        return on_grid(number.near[rng.integers(len(number.near))] + offset, number)
    if number.log:
        return on_grid(number.low + np.expm1(rng.random() * np.log1p(number.high - number.low)), number)
    cells = int(round((number.high - number.low) / number.step))
    return on_grid(number.low + rng.integers(cells + 1) * number.step, number)


def draw_enum(enum, rng):
    if enum.weights is None:
        return enum.values[rng.integers(len(enum.values))]
    weights = np.asarray(enum.weights, dtype=float)
    return enum.values[rng.choice(len(enum.values), p=weights / weights.sum())]


def draw_message(policy, rng):
    message = {}
    for f in policy.fields:
        message[f.name] = draw_number(f, rng) if isinstance(f, Number) else draw_enum(f, rng)
    if policy.sample:
        message |= policy.sample(rng)
    return message


def make(policy):
    """{role: [(message dict, user text, reply)]} for the compile, certify and test roles."""
    rng = np.random.default_rng(zlib.crc32(f"{DATA_SALT}:{policy.name}".encode()))
    traffic = {}
    for role, size in ROLE_SIZES.items():
        messages = [draw_message(policy, rng) for _ in range(size)]
        traffic[role] = [(m, json.dumps(m), policy.rule(m)) for m in messages]
    return traffic


def near_ratio(rng, value_field, base_field, ratios, base_low, base_high, value_high):
    """A base value and a value that, NEAR_SHARE-plus of the time, sits within a few units of
    ratio x base for one of `ratios`: where a linear threshold shows."""
    base = int(rng.integers(base_low, base_high + 1))
    if rng.random() < 0.5:
        value = int(round(ratios[rng.integers(len(ratios))] * base)) + int(rng.integers(-NEAR_STEPS, NEAR_STEPS + 1))
    else:
        value = int(rng.integers(0, value_high + 1))
    return {base_field: base, value_field: min(max(value, 0), value_high)}


# --- The twenty policies -------------------------------------------------------------------------


def loan(m):
    if m["credit_score"] < 580 or (m["employment"] == "unemployed" and m["amount"] > 1000):
        return "DECLINE"
    if (m["amount"] > 25000 and m["credit_score"] < 700) or m["existing_loans"] >= 3:
        return "REVIEW"
    return "APPROVE"


def refund(m):
    if m["item_condition"] == "damaged" and m["days_since_delivery"] <= 90:
        return "FULL_REFUND"
    window = 60 if m["customer_tier"] == "gold" else 30
    if m["days_since_delivery"] > window:
        return "NO_REFUND"
    return "FULL_REFUND" if m["item_condition"] == "unopened" else "STORE_CREDIT"


def fraud(m):
    if m["attempts_last_hour"] >= 5 or (m["billing_country_match"] == "no" and m["amount"] > 500):
        return "BLOCK"
    if (m["card_age_days"] < 7 and m["amount"] > 200) or m["billing_country_match"] == "no":
        return "CHALLENGE"
    return "ALLOW"


def support(m):
    if m["outage"] == "full" or (m["plan"] == "ENTERPRISE" and m["sla_breach_minutes"] > 30):
        return "P0"
    if (m["outage"] == "partial" and m["affected_users"] >= 100) or (m["plan"] == "PRO" and m["sla_breach_minutes"] > 60):
        return "P1"
    return "P2" if m["plan"] == "ENTERPRISE" else "P3"


def claim(m):
    if m["policy_age_days"] < 30 or (m["prior_claims"] >= 3 and m["claim_amount"] > 5000):
        return "INVESTIGATE"
    if m["claim_amount"] > 50000:
        return "SENIOR_ADJUSTER"
    if (m["claim_type"] == "travel" and m["claim_amount"] <= 2000) or m["claim_amount"] <= 1000:
        return "AUTO_APPROVE"
    return "STANDARD"


def shipping(m):
    if m["weight_kg"] > 30:
        return "FREIGHT"
    if m["delivery_days_requested"] <= 2:
        return "EXPRESS"
    if m["fragile"] == "yes":
        return "COURIER"
    return "STANDARD_INTL" if m["destination"] == "international" else "STANDARD"


def rating(m):
    if m["sexual_content"] >= 7:
        return "ADULTS_ONLY"
    if m["violence"] >= 8 or m["drug_use"] == "depicted":
        return "MATURE"
    if m["violence"] >= 5 or m["language"] >= 6 or m["sexual_content"] >= 3:
        return "TEEN"
    return "EVERYONE"


def overtime(m):
    if m["role"] != "hourly":
        return "NOT_ELIGIBLE"
    if m["day_type"] == "holiday" or m["hours_worked"] > 60:
        return "DOUBLE_TIME"
    if m["hours_worked"] > 40 or m["day_type"] == "weekend":
        return "TIME_AND_HALF"
    return "REGULAR"


def inventory(m):
    stock, sales = m["stock_units"], m["daily_sales"]
    if m["supplier_status"] == "discontinued":
        return "DELIST"
    if stock < 7 * sales:
        return "URGENT_REORDER"
    if stock < 14 * sales or (m["supplier_status"] == "delayed" and stock < 21 * sales):
        return "REORDER"
    return "OK"


def debt_to_income(m):
    income, debt = m["monthly_income"], m["monthly_debt"]  # whole dollars: compare in integers
    if m["bankruptcy_last_7y"] == "yes" or m["late_payments_12m"] >= 3 or 100 * debt > 43 * income:
        return "DECLINE"
    if 100 * debt > 36 * income:
        return "REVIEW"
    return "APPROVE"


def alert(m):
    critical = m["service_tier"] == "critical"
    if m["error_rate_pct"] >= 20 or (critical and (m["error_rate_pct"] >= 5 or m["p99_latency_ms"] > 2000)):
        return "PAGE"
    if m["service_tier"] == "batch":
        return "LOG"
    if m["error_rate_pct"] >= 1 or m["cpu_pct"] > 90 or m["p99_latency_ms"] > 1000:
        return "TICKET"
    return "LOG"


def login(m):
    if m["failed_logins_1h"] >= 10 or m["travel_speed_kmh"] > 900:
        return "LOCK"
    if (m["new_device"] == "yes" and m["mfa_enabled"] == "no") or m["failed_logins_1h"] >= 3:
        return "STEP_UP"
    return "ALLOW"


def discount(m):
    if m["coupon"] == "VIP" and m["loyalty_years"] >= 2:
        return "DISCOUNT_25"
    if m["cart_total"] >= 1000:
        return "DISCOUNT_15"
    if m["coupon"] == "SAVE10" or (m["first_order"] == "yes" and m["cart_total"] >= 50):
        return "DISCOUNT_10"
    return "DISCOUNT_5" if m["loyalty_years"] >= 5 else "NONE"


def triage(m):
    if m["oxygen_saturation"] < 90 or m["systolic_bp"] < 90 or m["heart_rate"] > 130:
        return "EMERGENCY"
    if m["temperature_c"] >= 39.5 or m["heart_rate"] > 100 or m["systolic_bp"] > 180:
        return "URGENT"
    return "ROUTINE"


def moderation(m):
    if m["prior_strikes"] >= 3:
        return "SUSPEND"
    if m["content_type"] == "live" and m["reports_24h"] >= 100:
        return "TAKE_DOWN"
    if m["reports_24h"] >= 50 or (m["account_age_days"] < 7 and m["reports_24h"] >= 5):
        return "HUMAN_REVIEW"
    return "NO_ACTION"


def upgrade(m):
    if m["occupancy_pct"] >= 95:
        return "NO_UPGRADE"
    if m["loyalty_level"] == "platinum":
        return "SUITE"
    if m["loyalty_level"] == "gold" and m["nights"] >= 3:
        return "ROOM_UPGRADE"
    if m["rate_type"] == "discounted":
        return "NO_UPGRADE"
    return "ROOM_UPGRADE" if m["loyalty_level"] == "silver" and m["occupancy_pct"] < 70 else "NO_UPGRADE"


def grade(m):
    if m["plagiarism_flag"] == "yes":
        return "REFER"
    if m["days_late"] > 7 and m["extension_granted"] == "no":
        return "F"
    for cutoff, letter in ((90, "A"), (80, "B"), (70, "C"), (60, "D")):
        if m["score_pct"] >= cutoff:
            return letter
    return "F"


def warranty(m):
    if m["extended_warranty"] == "yes" and m["months_since_purchase"] <= 36 and m["cause"] in ("defect", "accident"):
        return "COVERED"
    if m["months_since_purchase"] <= 12 and m["cause"] == "defect":
        return "COVERED"
    if m["cause"] == "wear":
        return "NOT_COVERED"
    return "GOODWILL" if m["repair_cost"] <= 50 else "NOT_COVERED"


def access(m):
    high, sensitive = m["system_sensitivity"] == "high", m["system_sensitivity"] in ("medium", "high")
    if (high and m["role"] == "intern") or (m["training_complete"] == "no" and sensitive):
        return "DENY"
    if (high and m["role"] not in ("manager", "admin")) or m["tenure_months"] < 3:
        return "MANAGER_APPROVAL"
    return "GRANT"


def late_fee(m):
    if m["days_late"] <= 5:
        return "NO_FEE"
    if m["first_time_late"] == "yes" and m["days_late"] <= 15:
        return "WAIVE"
    if m["balance"] < 25:
        return "NO_FEE"
    if m["days_late"] > 60:
        return "COLLECTIONS"
    return "REDUCED_FEE" if m["autopay"] == "yes" else "STANDARD_FEE"


POLICIES = (
    Policy("loan_precheck",
           "You pre-screen personal loan applications for a lender. The user message is a JSON application with "
           "amount (USD), credit_score, employment and existing_loans. Reply DECLINE if the credit score is below "
           "580, or if the applicant is unemployed and asks for more than $1,000. Otherwise reply REVIEW if the "
           "amount is over $25,000 and the credit score is under 700, or if the applicant already has 3 or more "
           f"loans. Otherwise reply APPROVE. {REPLY_ONLY}",
           (Number("amount", 500, 50000, 1, (1000, 25000)), Number("credit_score", 450, 850, 1, (580, 700)),
            Enum("employment", ("employed", "self_employed", "unemployed", "retired"), (6, 2, 1, 1)),
            Number("existing_loans", 0, 6, 1, (3,), log=True)),
           loan, labels=("APPROVE", "REVIEW", "DECLINE")),
    Policy("refund_request",
           "You decide refunds for an online store. The user message is a JSON return request with "
           "days_since_delivery, item_condition (unopened, opened or damaged), order_total and customer_tier "
           "(standard or gold). A damaged item reported within 90 days of delivery always gets FULL_REFUND. "
           "Otherwise returns are accepted up to 30 days after delivery, or up to 60 days for gold customers; "
           "later than that, reply NO_REFUND. Within that window an unopened item gets FULL_REFUND and an opened "
           f"one gets STORE_CREDIT. The order total does not matter. {REPLY_ONLY}",
           (Number("days_since_delivery", 0, 120, 1, (30, 60, 90)),
            Enum("item_condition", ("unopened", "opened", "damaged")), Number("order_total", 1, 2000, 0.01),
            Enum("customer_tier", ("standard", "gold"))),
           refund, labels=("FULL_REFUND", "STORE_CREDIT", "NO_REFUND")),
    Policy("card_fraud",
           "You screen card payments for fraud. The user message is JSON with amount (USD), billing_country_match "
           "(yes or no), card_age_days and attempts_last_hour. Reply BLOCK if there were 5 or more attempts in the "
           "last hour, or if the billing country does not match and the amount is over $500. Otherwise reply "
           "CHALLENGE if the card is less than 7 days old and the amount is over $200, or if the billing country "
           f"does not match. Otherwise reply ALLOW. {REPLY_ONLY}",
           (Number("amount", 0.01, 5000, 0.01, (200, 500), log=True), Enum("billing_country_match", ("yes", "no"), (4, 1)),
            Number("card_age_days", 0, 3650, 1, (7,), log=True), Number("attempts_last_hour", 0, 20, 1, (5,), log=True)),
           fraud, labels=("ALLOW", "CHALLENGE", "BLOCK")),
    Policy("support_priority",
           "You set the priority of support tickets. The user message is JSON with plan (FREE, PRO or ENTERPRISE), "
           "outage (none, partial or full), affected_users and sla_breach_minutes. P0: a full outage, or an "
           "ENTERPRISE customer more than 30 minutes past their SLA. Otherwise P1: a partial outage affecting 100 "
           "or more users, or a PRO customer more than 60 minutes past their SLA. Otherwise P2 for ENTERPRISE "
           f"customers and P3 for everyone else. {REPLY_ONLY}",
           (Enum("plan", ("FREE", "PRO", "ENTERPRISE")), Enum("outage", ("none", "partial", "full"), (6, 3, 1)),
            Number("affected_users", 1, 10000, 1, (100,), log=True), Number("sla_breach_minutes", 0, 240, 1, (30, 60), log=True)),
           support, labels=("P0", "P1", "P2", "P3")),
    Policy("claim_routing",
           "You route insurance claims. The user message is JSON with claim_amount (USD), policy_age_days, "
           "prior_claims and claim_type (auto, home, health or travel). Reply INVESTIGATE if the policy is less "
           "than 30 days old, or if the customer has 3 or more prior claims and claims more than $5,000. Otherwise "
           "reply SENIOR_ADJUSTER for claims over $50,000. Otherwise reply AUTO_APPROVE for travel claims of "
           f"$2,000 or less and for any claim of $1,000 or less. Otherwise reply STANDARD. {REPLY_ONLY}",
           (Number("claim_amount", 0, 100000, 1, (1000, 2000, 5000, 50000), log=True),
            Number("policy_age_days", 0, 3650, 1, (30,), log=True), Number("prior_claims", 0, 10, 1, (3,), log=True),
            Enum("claim_type", ("auto", "home", "health", "travel"))),
           claim, labels=("INVESTIGATE", "SENIOR_ADJUSTER", "AUTO_APPROVE", "STANDARD")),
    Policy("shipping_method",
           "You choose the shipping method for warehouse orders. The user message is JSON with weight_kg, "
           "destination (domestic, eu or international), fragile (yes or no) and delivery_days_requested. "
           "Parcels over 30 kg go FREIGHT. Otherwise a requested delivery within 2 days goes EXPRESS. Otherwise "
           "fragile parcels go COURIER. Otherwise international parcels go STANDARD_INTL and the rest STANDARD. "
           f"{REPLY_ONLY}",
           (Number("weight_kg", 0.1, 70, 0.1, (30,), log=True), Enum("destination", ("domestic", "eu", "international")),
            Enum("fragile", ("yes", "no")), Number("delivery_days_requested", 1, 14, 1, (2,))),
           shipping, labels=("FREIGHT", "EXPRESS", "COURIER", "STANDARD_INTL", "STANDARD")),
    Policy("age_rating",
           "You assign age ratings to video content from a reviewer's scores. The user message is JSON with "
           "violence, language and sexual_content (each 0 to 10) and drug_use (none, referenced or depicted). "
           "Reply ADULTS_ONLY if sexual content is 7 or more. Otherwise reply MATURE if violence is 8 or more or "
           "drug use is depicted. Otherwise reply TEEN if violence is 5 or more, language is 6 or more, or sexual "
           f"content is 3 or more. Otherwise reply EVERYONE. {REPLY_ONLY}",
           (Number("violence", 0, 10, 1, (5, 8)), Number("language", 0, 10, 1, (6,)),
            Number("sexual_content", 0, 10, 1, (3, 7)), Enum("drug_use", ("none", "referenced", "depicted"))),
           rating, labels=("ADULTS_ONLY", "MATURE", "TEEN", "EVERYONE")),
    Policy("overtime_pay",
           "You classify timesheet entries for payroll. The user message is JSON with hours_worked (in the week), "
           "day_type (weekday, weekend or holiday) and role (hourly, salaried or contractor). Only hourly staff get "
           "overtime: reply NOT_ELIGIBLE for anyone else. For hourly staff, reply DOUBLE_TIME for holiday work or "
           "more than 60 hours, otherwise TIME_AND_HALF for more than 40 hours or weekend work, otherwise "
           f"REGULAR. {REPLY_ONLY}",
           (Number("hours_worked", 0, 80, 0.25, (40, 60)), Enum("day_type", ("weekday", "weekend", "holiday")),
            Enum("role", ("hourly", "salaried", "contractor"), (6, 3, 1))),
           overtime, labels=("NOT_ELIGIBLE", "DOUBLE_TIME", "TIME_AND_HALF", "REGULAR")),
    Policy("inventory_reorder",
           "You flag stock levels for a retailer's buyers. The user message is JSON with stock_units, daily_sales "
           "(average units sold per day) and supplier_status (active, delayed or discontinued). Reply DELIST if "
           "the supplier is discontinued. Otherwise reply URGENT_REORDER if stock covers less than 7 days of "
           "sales. Otherwise reply REORDER if stock covers less than 14 days of sales, or less than 21 days when "
           f"the supplier is delayed. Otherwise reply OK. {REPLY_ONLY}",
           (Number("stock_units", 0, 3000), Number("daily_sales", 0, 200),
            Enum("supplier_status", ("active", "delayed", "discontinued"), (6, 3, 1))),
           inventory, sample=lambda rng: near_ratio(rng, "stock_units", "daily_sales", (7, 14, 21), 0, 200, 3000),
           linear=True, labels=("DELIST", "URGENT_REORDER", "REORDER", "OK")),
    Policy("debt_to_income",
           "You pre-qualify mortgage applicants. The user message is JSON with monthly_income and monthly_debt "
           "(USD), late_payments_12m and bankruptcy_last_7y (yes or no). Reply DECLINE if there was a bankruptcy, "
           "3 or more late payments, or monthly debt above 43% of monthly income. Otherwise reply REVIEW if debt "
           f"is above 36% of income. Otherwise reply APPROVE. {REPLY_ONLY}",
           (Number("monthly_income", 500, 20000), Number("monthly_debt", 0, 10000),
            Number("late_payments_12m", 0, 12, 1, (3,), log=True), Enum("bankruptcy_last_7y", ("yes", "no"), (1, 9))),
           debt_to_income,
           sample=lambda rng: near_ratio(rng, "monthly_debt", "monthly_income", (0.36, 0.43), 500, 20000, 10000),
           linear=True, labels=("DECLINE", "REVIEW", "APPROVE")),
    Policy("alert_severity",
           "You triage monitoring alerts. The user message is JSON with cpu_pct, error_rate_pct, p99_latency_ms "
           "and service_tier (critical, standard or batch). Reply PAGE if the error rate is 20% or more, or for a "
           "critical service if the error rate is 5% or more or p99 latency is over 2000 ms. Otherwise batch "
           "services only get LOG. Otherwise reply TICKET if the error rate is 1% or more, CPU is over 90%, or p99 "
           f"latency is over 1000 ms. Otherwise reply LOG. {REPLY_ONLY}",
           (Number("cpu_pct", 0, 100, 0.1, (90,)), Number("error_rate_pct", 0, 100, 0.01, (1, 5, 20), log=True),
            Number("p99_latency_ms", 1, 10000, 1, (1000, 2000), log=True),
            Enum("service_tier", ("critical", "standard", "batch"))),
           alert, labels=("PAGE", "TICKET", "LOG")),
    Policy("login_risk",
           "You score sign-in attempts for an identity provider. The user message is JSON with failed_logins_1h, "
           "new_device (yes or no), travel_speed_kmh (implied speed since the last sign-in) and mfa_enabled (yes "
           "or no). Reply LOCK after 10 or more failed logins in the hour or for travel faster than 900 km/h. "
           "Otherwise reply STEP_UP for a new device without MFA or after 3 or more failed logins. Otherwise reply "
           f"ALLOW. {REPLY_ONLY}",
           (Number("failed_logins_1h", 0, 30, 1, (3, 10), log=True), Enum("new_device", ("yes", "no"), (1, 3)),
            Number("travel_speed_kmh", 0, 5000, 1, (900,), log=True), Enum("mfa_enabled", ("yes", "no"))),
           login, labels=("LOCK", "STEP_UP", "ALLOW")),
    Policy("checkout_discount",
           "You apply discounts at checkout. The user message is JSON with cart_total (USD), loyalty_years, coupon "
           "(none, SAVE10 or VIP) and first_order (yes or no). A VIP coupon from a customer of 2 or more years "
           "gets DISCOUNT_25. Otherwise a cart of $1,000 or more gets DISCOUNT_15. Otherwise a SAVE10 coupon, or a "
           "first order of $50 or more, gets DISCOUNT_10. Otherwise customers of 5 or more years get DISCOUNT_5, "
           f"and everyone else NONE. {REPLY_ONLY}",
           (Number("cart_total", 0, 5000, 0.01, (50, 1000), log=True), Number("loyalty_years", 0, 20, 1, (2, 5)),
            Enum("coupon", ("none", "SAVE10", "VIP"), (6, 3, 1)), Enum("first_order", ("yes", "no"))),
           discount, labels=("DISCOUNT_25", "DISCOUNT_15", "DISCOUNT_10", "DISCOUNT_5", "NONE")),
    Policy("vitals_triage",
           "You flag remote patient-monitoring readings for a nurse. The user message is JSON with heart_rate "
           "(bpm), systolic_bp (mmHg), temperature_c and oxygen_saturation (%). Reply EMERGENCY if oxygen "
           "saturation is below 90, systolic pressure is below 90, or heart rate is above 130. Otherwise reply "
           "URGENT if temperature is 39.5 or higher, heart rate is above 100, or systolic pressure is above 180. "
           f"Otherwise reply ROUTINE. {REPLY_ONLY}",
           (Number("heart_rate", 40, 160, 1, (100, 130)), Number("systolic_bp", 70, 200, 1, (90, 180)),
            Number("temperature_c", 35, 41, 0.1, (39.5,)), Number("oxygen_saturation", 82, 100, 1, (90,))),
           triage, labels=("EMERGENCY", "URGENT", "ROUTINE")),
    Policy("moderation_queue",
           "You route user reports for a social platform. The user message is JSON with reports_24h, "
           "account_age_days, prior_strikes and content_type (text, image, video or live). Reply SUSPEND for an "
           "account with 3 or more prior strikes. Otherwise reply TAKE_DOWN for live content with 100 or more "
           "reports. Otherwise reply HUMAN_REVIEW for 50 or more reports, or for an account less than 7 days old "
           f"with 5 or more reports. Otherwise reply NO_ACTION. {REPLY_ONLY}",
           (Number("reports_24h", 0, 500, 1, (5, 50, 100), log=True), Number("account_age_days", 0, 3650, 1, (7,), log=True),
            Number("prior_strikes", 0, 5, 1, (3,), log=True), Enum("content_type", ("text", "image", "video", "live"))),
           moderation, labels=("SUSPEND", "TAKE_DOWN", "HUMAN_REVIEW", "NO_ACTION")),
    Policy("hotel_upgrade",
           "You decide free room upgrades at check-in. The user message is JSON with loyalty_level (none, silver, "
           "gold or platinum), nights, occupancy_pct (hotel occupancy tonight) and rate_type (standard, discounted "
           "or corporate). When occupancy is 95% or more, nobody is upgraded: reply NO_UPGRADE. Otherwise platinum "
           "members get SUITE, and gold members staying 3 or more nights get ROOM_UPGRADE. Otherwise discounted "
           "rates get NO_UPGRADE. Otherwise silver members get ROOM_UPGRADE when occupancy is under 70%. Everyone "
           f"else gets NO_UPGRADE. {REPLY_ONLY}",
           (Enum("loyalty_level", ("none", "silver", "gold", "platinum")), Number("nights", 1, 30, 1, (3,)),
            Number("occupancy_pct", 0, 100, 1, (70, 95)), Enum("rate_type", ("standard", "discounted", "corporate"))),
           upgrade, labels=("SUITE", "ROOM_UPGRADE", "NO_UPGRADE")),
    Policy("assignment_grade",
           "You assign letter grades to coursework. The user message is JSON with score_pct, days_late, "
           "plagiarism_flag (yes or no) and extension_granted (yes or no). A plagiarism flag is always REFER. "
           "Otherwise work more than 7 days late without an extension gets F. Otherwise the grade follows the "
           f"score: A from 90, B from 80, C from 70, D from 60, and F below 60. {REPLY_ONLY}",
           (Number("score_pct", 0, 100, 0.5, (60, 70, 80, 90)), Number("days_late", 0, 14, 1, (7,)),
            Enum("plagiarism_flag", ("yes", "no"), (1, 9)), Enum("extension_granted", ("yes", "no"))),
           grade, labels=("A", "B", "C", "D", "F", "REFER")),
    Policy("warranty_claim",
           "You decide warranty repairs for an electronics brand. The user message is JSON with "
           "months_since_purchase, extended_warranty (yes or no), cause (defect, accident, water or wear) and "
           "repair_cost (USD). With an extended warranty, defects and accidents are COVERED for 36 months. "
           "Without one, only defects are COVERED, for 12 months. Anything else caused by wear is NOT_COVERED. "
           f"Any other uncovered repair costing $50 or less is fixed as GOODWILL; the rest is NOT_COVERED. {REPLY_ONLY}",
           (Number("months_since_purchase", 0, 60, 1, (12, 36)), Enum("extended_warranty", ("yes", "no")),
            Enum("cause", ("defect", "accident", "water", "wear")), Number("repair_cost", 0, 3000, 0.01, (50,), log=True)),
           warranty, labels=("COVERED", "GOODWILL", "NOT_COVERED")),
    Policy("access_request",
           "You process requests for access to internal systems. The user message is JSON with role (intern, "
           "employee, manager or admin), system_sensitivity (low, medium or high), tenure_months and "
           "training_complete (yes or no). Reply DENY for an intern asking for a high-sensitivity system, or for "
           "anyone without completed training asking for a medium- or high-sensitivity system. Otherwise reply "
           "MANAGER_APPROVAL for high-sensitivity systems unless the requester is a manager or admin, and for "
           f"anyone with less than 3 months of tenure. Otherwise reply GRANT. {REPLY_ONLY}",
           (Enum("role", ("intern", "employee", "manager", "admin")),
            Enum("system_sensitivity", ("low", "medium", "high")), Number("tenure_months", 0, 240, 1, (3,)),
            Enum("training_complete", ("yes", "no"))),
           access, labels=("DENY", "MANAGER_APPROVAL", "GRANT")),
    Policy("late_payment_fee",
           "You decide late fees for a utility company. The user message is JSON with days_late, balance (USD), "
           "autopay (yes or no) and first_time_late (yes or no). Payments up to 5 days late are in the grace "
           "period: NO_FEE. Otherwise a customer's first late payment up to 15 days late gets WAIVE. Otherwise "
           "balances under $25 get NO_FEE. Otherwise more than 60 days late goes to COLLECTIONS. Otherwise autopay "
           f"customers get REDUCED_FEE and everyone else STANDARD_FEE. {REPLY_ONLY}",
           (Number("days_late", 0, 90, 1, (5, 15, 60)), Number("balance", 0, 10000, 0.01, (25,), log=True),
            Enum("autopay", ("yes", "no")), Enum("first_time_late", ("yes", "no"))),
           late_fee, labels=("NO_FEE", "WAIVE", "COLLECTIONS", "REDUCED_FEE", "STANDARD_FEE")),
)


# --- The pilots: G3's smoke run only ---------------------------------------------------------------


def parking(m):
    if m["hours"] <= 0.5:
        return "FREE"
    if m["resident"] == "yes" and m["vehicle"] != "truck":
        return "FLAT"
    if m["hours"] > 12:
        return "DAILY_MAX"
    return "FLAT" if m["day"] == "weekend" and m["hours"] <= 3 else "HOURLY"


def password(m):
    if m["in_breach_list"] == "yes" or m["length"] < 8:
        return "REJECT"
    return "STRONG" if m["length"] >= 12 and m["has_digit"] == "yes" and m["has_symbol"] == "yes" else "WEAK"


PILOTS = (
    Policy("pilot_parking",
           "You compute the fee category for a city parking garage. The user message is JSON with hours, vehicle "
           "(car, motorcycle or truck), resident (yes or no) and day (weekday or weekend). The first 30 minutes "
           "are free: reply FREE for stays of 0.5 hours or less. Otherwise residents pay FLAT, except for trucks. "
           "Otherwise stays longer than 12 hours pay DAILY_MAX. Otherwise weekend stays of up to 3 hours are FLAT "
           f"and everything else is HOURLY. {REPLY_ONLY}",
           (Number("hours", 0, 24, 0.25, (0.5, 3, 12)), Enum("vehicle", ("car", "motorcycle", "truck")),
            Enum("resident", ("yes", "no")), Enum("day", ("weekday", "weekend"))),
           parking, labels=("FREE", "FLAT", "DAILY_MAX", "HOURLY")),
    Policy("pilot_password",
           "You check new passwords against a security policy. The user message is JSON with length, has_digit, "
           "has_symbol and in_breach_list (each yes or no). Reply REJECT if the password is in the breach list or "
           "shorter than 8 characters. Otherwise reply STRONG if it is at least 12 characters long and has both a "
           f"digit and a symbol. Otherwise reply WEAK. {REPLY_ONLY}",
           (Number("length", 0, 64, 1, (8, 12)), Enum("has_digit", ("yes", "no")), Enum("has_symbol", ("yes", "no")),
            Enum("in_breach_list", ("yes", "no"))),
           password, labels=("REJECT", "WEAK", "STRONG")),
)
