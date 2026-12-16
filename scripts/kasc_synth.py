"""kasc-synth: asks the compiler LLM for a synthesis spec through one vendor-neutral interface.

    synthesize(prompt, classes, config, listen) -> spec dict | Unavailable
    ask(prompt, config, listen) -> reply text | Unavailable   # the transport alone

`config` is kascd's `[compiler]` table. Backends:
- `analytic`: asks nobody; the caller builds its own analytic spec.
- `openai_compat`: POST {url}/v1/chat/completions (Ollama, llama.cpp, vLLM, ...), optional
  bearer key from the variable named by `api_key_env`.
- `anthropic_api`: POST {url}/v1/messages with the key from `KASC_COMPILER_API_KEY` (or the
  variable named by `api_key_env`).
- `command`: runs `argv` with the prompt on stdin and reads the reply text from stdout, e.g.
  `["claude", "-p", "--tools", ""]` for a subscription CLI.

Every backend returns plain reply text; `extract_object` takes the first top-level JSON object
from it and `validate` checks it against the spec schema. A `table` spec's decision table is
checked by scripts/kasc_table.py in the worker, against the traces, and its prompt template, if
any, by scripts/kasc_template.py, against the route's system prompt. Any failure is `Unavailable`,
which the worker turns into analytic synthesis and a `degraded: ...` log line, never a failed
route.

Loop guard: an LLM client configured to use kascd itself as its base URL would compile through
kascd. Children get an environment without any variable whose value names kascd's listen
address, and an HTTP backend whose `url` names it is refused.
"""

import json
import os
import subprocess
import urllib.error
import urllib.request

import kasc_reply

DEFAULT_URLS = {"anthropic_api": "https://api.anthropic.com", "openai_compat": "http://127.0.0.1:11434"}
ANTHROPIC_KEY_ENV = "KASC_COMPILER_API_KEY"
ANTHROPIC_VERSION = "2023-06-01"
MAX_REPLY_TOKENS = 4096
MAX_REPLY_BYTES = 1 << 20
TEMPLATES = ("embed_head", "table")

SPEC_SCHEMA = {
    "template": f"one of {list(TEMPLATES)}",
    "label_map": "optional: {reply text: canonical reply text} for replies that mean the same",
    "critical_outputs": "optional: classes whose wrong answers are critical errors",
    "text_field": "embed_head only, optional: JSON key of the user message holding the text to embed",
    "table": "table only: the decision table (format below)",
    "prompt_template": "table only, optional: the system prompt as a template with typed arguments (below)",
    "reply_format": f"optional, one of {list(kasc_reply.FORMATS)} (below)",
}


class Unavailable(Exception):
    """No usable spec from this backend this time; the worker falls back to analytic synthesis."""


def synthesize(prompt, classes, config, listen):
    return validate(extract_object(ask(prompt, config, listen)), classes)


def ask(prompt, config, listen):
    """The backend's reply text to `prompt`."""
    backend = config.get("backend", "analytic")
    if backend == "analytic":
        raise Unavailable("analytic backend asks no LLM")
    timeout = float(config.get("timeout_s") or 180)
    if backend == "command":
        return run_command(config.get("argv") or [], prompt, timeout, listen)
    if backend in ("openai_compat", "anthropic_api"):
        return post_chat(backend, config, prompt, timeout, listen)
    raise Unavailable(f"unknown backend {backend!r}")


# --- Transports --------------------------------------------------------------------------------


def names_kascd(value, listen):
    host, _, port = listen.rpartition(":")
    aliases = {listen}
    if host in ("127.0.0.1", "0.0.0.0", "localhost", "[::1]", "[::]"):
        aliases |= {f"{alias}:{port}" for alias in ("127.0.0.1", "localhost", "[::1]")}
    return any(alias in value for alias in aliases)


def child_environment(listen):
    return {name: value for name, value in os.environ.items() if not names_kascd(value, listen)}


def run_command(argv, prompt, timeout, listen):
    if not argv:
        raise Unavailable("command backend has no argv")
    try:
        done = subprocess.run(argv, input=prompt.encode(), capture_output=True, timeout=timeout,
                              env=child_environment(listen), stdin=None)
    except FileNotFoundError:
        raise Unavailable(f"command not found: {argv[0]}") from None
    except subprocess.TimeoutExpired:
        raise Unavailable(f"command ran past {timeout:g} s") from None
    if done.returncode != 0:
        tail = done.stderr[-300:].decode("utf-8", "replace").strip()
        raise Unavailable(f"command exited {done.returncode}: {tail or 'no stderr'}")
    return done.stdout[:MAX_REPLY_BYTES].decode("utf-8", "replace")


def post_chat(backend, config, prompt, timeout, listen):
    url = (config.get("url") or DEFAULT_URLS[backend]).rstrip("/")
    if names_kascd(url, listen):
        raise Unavailable(f"url {url} is kascd itself")
    model = config.get("model")
    if not model:
        raise Unavailable("no model configured")
    key_env = config.get("api_key_env") or (ANTHROPIC_KEY_ENV if backend == "anthropic_api" else "")
    key = os.environ.get(key_env, "") if key_env else ""
    messages = [{"role": "user", "content": prompt}]
    if backend == "anthropic_api":
        if not key:
            raise Unavailable(f"${key_env} is not set")
        endpoint, headers = f"{url}/v1/messages", {"x-api-key": key, "anthropic-version": ANTHROPIC_VERSION}
        body = {"model": model, "max_tokens": MAX_REPLY_TOKENS, "messages": messages}
    else:
        endpoint, headers = f"{url}/v1/chat/completions", ({"authorization": f"Bearer {key}"} if key else {})
        body = {"model": model, "messages": messages, "temperature": 0}
    request = urllib.request.Request(endpoint, data=json.dumps(body).encode(), method="POST",
                                     headers={"content-type": "application/json", **headers})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            envelope = json.loads(response.read(MAX_REPLY_BYTES))
    except urllib.error.HTTPError as error:
        raise Unavailable(f"{endpoint} answered HTTP {error.code}") from None
    except (urllib.error.URLError, OSError, ValueError) as error:
        raise Unavailable(f"{endpoint}: {error}") from None
    try:
        if backend == "anthropic_api":
            return "".join(block.get("text", "") for block in envelope["content"] if block.get("type") == "text")
        return envelope["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError, AttributeError):
        raise Unavailable(f"{endpoint}: reply has no message text") from None


# --- Reply -> spec -----------------------------------------------------------------------------


def extract_object(text):
    """The first top-level JSON object in `text` (models wrap JSON in prose and code fences)."""
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            value, _ = decoder.raw_decode(text, start)
            if isinstance(value, dict):
                return value
        except ValueError:
            pass
        start = text.find("{", start + 1)
    raise Unavailable("reply has no JSON object")


def validate(spec, classes):
    def fail(why):
        raise Unavailable(f"spec rejected: {why}")

    template = spec.get("template")
    if template not in TEMPLATES:
        fail(f"template must be one of {', '.join(TEMPLATES)}")
    label_map = spec.get("label_map") or {}
    if not isinstance(label_map, dict) or not all(isinstance(k, str) and isinstance(v, str)
                                                  for k, v in label_map.items()):
        fail("label_map must map reply text to reply text")
    if any(v not in classes for v in label_map.values()):
        fail("label_map may only merge into replies the upstream gave")
    merged = {label_map.get(c, c) for c in classes}
    critical = spec.get("critical_outputs") or []
    if not isinstance(critical, list) or any(c not in merged for c in critical):
        fail("critical_outputs must be classes")
    text_field = spec.get("text_field") if template == "embed_head" else None
    if text_field is not None and not isinstance(text_field, str):
        fail("text_field must be a string or null")
    table = spec.get("table") if template == "table" else None
    if template == "table" and not isinstance(table, dict):
        fail("a table spec needs the decision table under 'table'")
    prompt_template = spec.get("prompt_template") if template == "table" else None
    if prompt_template is not None and not isinstance(prompt_template, dict):
        fail("prompt_template must be an object or null")
    reply_format = spec.get("reply_format") or "text"
    if reply_format not in kasc_reply.FORMATS:
        fail(f"reply_format must be one of {', '.join(kasc_reply.FORMATS)}")
    return {"template": template, "label_map": label_map, "critical_outputs": critical, "text_field": text_field,
            "table": table, "prompt_template": prompt_template, "reply_format": reply_format}
