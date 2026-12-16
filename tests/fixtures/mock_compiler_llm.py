"""A stand-in compiler LLM for the `command` synthesis backend (tests only).

    argv = ["python3", "tests/fixtures/mock_compiler_llm.py", RECORD_DIR]

Reads the prompt on stdin and answers like a chatty model: prose, then the spec in a code fence.
For the refund route it returns a `table` spec, a decision table over the JSON message's `amount`
(REVIEW above 100, else APPROVE). For the refunds desk (tests/e2e_template.rs) it also writes the
system prompt as a template whose `limit` the table compares the amount with. For the refund
amounts route (tests/e2e_reply.rs), whose upstream sometimes writes reasoning before its label, it
declares the reply format `label`. Asked to revise a template (tests/e2e_revise.rs), it makes the
desk an argument too; asked about Initech's reworded desk prompt (tests/e2e_adopt.rs), it writes a
template for that wording alone, which the old table adopts. For anything else plain `embed_head`. Each call writes the prompt and the environment it saw to RECORD_DIR, so a test
can check the loop guard stripped kascd's address.
"""

import json
import os
import sys
import time
from pathlib import Path

REFUND_TABLE = {"fields": [{"name": "amount", "type": "number", "step": 1}],
                "rules": [{"if": [{"field": "amount", "op": ">", "value": 100}], "then": "REVIEW"}],
                "otherwise": "APPROVE"}

DESK_TEMPLATE = {"template": "You work for {company}'s refunds desk. Reply REVIEW for refunds over ${limit}, "
                             "else reply APPROVE.",
                 "arguments": [{"name": "company", "type": "text"}, {"name": "limit", "type": "number", "step": 1}]}
DESK_TABLE = {"fields": [{"name": "amount", "type": "number", "step": 1}],
              "rules": [{"if": [{"field": "amount", "op": ">", "argument": "limit"}], "then": "REVIEW"}],
              "otherwise": "APPROVE"}

LONG_DESK_TEMPLATE = {
    "template": "You work for {company}'s refunds desk. Customers ask for their money back on orders, and each request "
                "arrives as a JSON object with the ticket text and the amount in dollars. Reply REVIEW for refunds over "
                "${limit}, so that a person checks them, else reply APPROVE. Reply with the label only.",
    "arguments": [{"name": "company", "type": "text"}, {"name": "limit", "type": "number", "step": 1}]}
REWORDED_DESK_TEMPLATE = {
    "template": "Refund requests reach {company}'s refunds desk as JSON, with the customer's ticket and the amount in "
                "dollars. If the refund is over ${limit}, a person must check it, so reply REVIEW; otherwise reply "
                "APPROVE. Reply with the label alone.",
    "arguments": [{"name": "company", "type": "text"}, {"name": "limit", "type": "number", "step": 1}]}

REVISED_DESK_TEMPLATE = {
    "template": "You work for {company}'s {desk} desk. Reply REVIEW for refunds over ${limit}, else reply APPROVE.",
    "arguments": [{"name": "company", "type": "text"}, {"name": "desk", "type": "text"},
                  {"name": "limit", "type": "number", "step": 1}]}
AMOUNT_TABLE = {"fields": [{"name": "amount", "type": "number", "step": 1}],
                "rules": [{"if": [{"field": "amount", "op": ">", "value": 100}], "then": "REVIEW"}],
                "otherwise": "APPROVE"}

prompt = sys.stdin.read()
record = Path(sys.argv[1])
record.mkdir(parents=True, exist_ok=True)
stamp = f"{time.time_ns()}"
(record / f"{stamp}.prompt.txt").write_text(prompt)
(record / f"{stamp}.env.json").write_text(json.dumps(dict(os.environ)))

if "Decide whether the new prompt is the same task" in prompt:
    reworded = "The new deployment's system prompt:\nRefund requests reach" in prompt
    spec = {"same_task": True, "prompt_template": REWORDED_DESK_TEMPLATE if reworded else REVISED_DESK_TEMPLATE}
elif "Customers ask for their money back" in prompt:
    spec = {"template": "table", "table": DESK_TABLE, "prompt_template": LONG_DESK_TEMPLATE}
elif "refund amounts" in prompt:
    spec = {"template": "table", "table": AMOUNT_TABLE, "reply_format": "label"}
elif "refunds desk" in prompt:
    spec = {"template": "table", "table": DESK_TABLE, "prompt_template": DESK_TEMPLATE}
elif "refund requests" in prompt:
    spec = {"template": "table", "critical_outputs": ["REVIEW"], "table": REFUND_TABLE}
else:
    spec = {"template": "embed_head"}
print("Looking at the traces, here is the spec:\n```json\n" + json.dumps(spec, indent=2) + "\n```\nDone.")
