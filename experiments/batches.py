"""Asking Claude through the Message Batches API under a spending cap (G3, R4).

    ok = send(prompts, path, budget, spent, log)   # {custom_id: prompt}; False when the budget stopped it

Every reply is kept in a JSON store at `path`, so building and scoring never ask again, and a run
stopped while waiting collects its batches before sending anything. A batch is sent only if
`spent()` plus the batch's worst case (every request using MAX_TOKENS) stays within the budget;
a request the API failed is sent once more.
"""

import json
import os
import time

from experiments.paths import REPO

MODEL = "claude-opus-5-5"
EFFORT = "medium"
MAX_TOKENS = 16_000
# USD per million tokens, list prices for claude-opus-5-5 (2026-11), and the Message Batches discount.
PRICE_IN, PRICE_OUT, BATCH_DISCOUNT = 4.00, 20.00, 0.5
CHUNK = 40
POLL_SECONDS = 30


def api_client():
    """An Anthropic client with ANTHROPIC_API_KEY from the environment or the repository's .env
    (git-ignored); the key is never printed."""
    import anthropic

    if not os.environ.get("ANTHROPIC_API_KEY"):
        env = REPO / ".env"
        for line in env.read_text().splitlines() if env.exists() else []:
            key, _, value = line.partition("=")
            if key.strip() == "ANTHROPIC_API_KEY":
                os.environ["ANTHROPIC_API_KEY"] = value.strip().strip("'\"")
    return anthropic.Anthropic()


def cost(usage):
    """USD of one batched request from its usage record."""
    tokens_in = usage["input_tokens"] + (usage.get("cache_creation_input_tokens") or 0) \
        + (usage.get("cache_read_input_tokens") or 0)
    return (tokens_in * PRICE_IN + usage["output_tokens"] * PRICE_OUT) * BATCH_DISCOUNT / 1e6


def affordable(worst, room, chunk=CHUNK):
    """How many of the pending requests (their worst-case costs, in order) the next batch may hold."""
    take, total = 0, 0.0
    while take < min(chunk, len(worst)) and total + worst[take] <= room:
        total += worst[take]
        take += 1
    return take


def load_replies(path):
    return json.loads(path.read_text()) if path.exists() else {"replies": {}, "batches": []}


def save_replies(path, store):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(store, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    partial.replace(path)


def spent_in(paths):
    """What the replies stored at `paths` cost."""
    return sum(cost(r["usage"]) for path in paths for r in load_replies(path)["replies"].values() if r.get("usage"))


def collect(client, store, batch_id, path, spent, log):
    """Waits for a batch, files its results, and returns the requests to send once more (errored or
    expired for the first time)."""
    while (status := client.messages.batches.retrieve(batch_id)).processing_status != "ended":
        log(f"  {batch_id} {status.processing_status}: {status.request_counts.processing} processing")
        time.sleep(POLL_SECONDS)
    retry = []
    for entry in client.messages.batches.results(batch_id):
        record = {"result": entry.result.type, "batch": batch_id}
        if entry.result.type == "succeeded":
            message = entry.result.message
            record |= {"text": "".join(b.text for b in message.content if b.type == "text"),
                       "stop_reason": message.stop_reason, "model": message.model,
                       "usage": message.usage.model_dump(include={"input_tokens", "output_tokens",
                                                                   "cache_creation_input_tokens",
                                                                   "cache_read_input_tokens"})}
        elif store["replies"].get(entry.custom_id, {}).get("result") is None:
            retry.append(entry.custom_id)
        store["replies"][entry.custom_id] = record
    for batch in store["batches"]:
        if batch["id"] == batch_id:
            batch["collected"] = True
    save_replies(path, store)
    log(f"  {batch_id} ended; spent ${spent():.2f}")
    return retry


def send(prompts, path, budget, spent, log):
    """Asks for every prompt without a successful reply in the store at `path`, in batches the
    budget allows. True when every prompt has a reply; False when the budget stopped it."""
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    client = api_client()
    store = load_replies(path)
    for batch in store["batches"]:  # a run stopped while waiting: collect before sending anything
        if not batch.get("collected"):
            collect(client, store, batch["id"], path, spent, log)
    counted = {}  # attempts share a prompt; count each prompt once
    for prompt in set(prompts.values()):
        counted[prompt] = client.messages.count_tokens(model=MODEL, messages=[{"role": "user", "content": prompt}])
    tokens = {custom_id: counted[prompt].input_tokens for custom_id, prompt in prompts.items()}
    pending = [c for c in prompts if store["replies"].get(c, {}).get("result") != "succeeded"]
    log(f"{len(prompts)} requests, {len(pending)} pending; spent so far ${spent():.2f} of ${budget:.2f}")
    while pending:
        worst = [(tokens[c] * PRICE_IN + MAX_TOKENS * PRICE_OUT) * BATCH_DISCOUNT / 1e6 for c in pending]
        room = budget - spent()
        take = affordable(worst, room)
        if take == 0:
            log(f"stopping: ${room:.2f} left, under the worst case of one more request (${worst[0]:.2f})")
            return False
        chunk, pending = pending[:take], pending[take:]
        params = {c: MessageCreateParamsNonStreaming(
            model=MODEL, max_tokens=MAX_TOKENS, output_config={"effort": EFFORT},
            messages=[{"role": "user", "content": prompts[c]}]) for c in chunk}
        batch = client.messages.batches.create(requests=[Request(custom_id=c, params=params[c]) for c in chunk])
        store["batches"].append({"id": batch.id, "requests": chunk,
                                 "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        save_replies(path, store)
        log(f"batch {batch.id}: {len(chunk)} requests (worst case ${sum(worst[:take]):.2f})")
        pending += collect(client, store, batch.id, path, spent, log)
    return True
