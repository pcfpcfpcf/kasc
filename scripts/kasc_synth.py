"""kasc-synth: asks the compiler LLM for a synthesis spec through one vendor-neutral interface.

    synthesize(prompt, classes, config, listen) -> spec dict | Unavailable

`config` is kascd's `[compiler]` table. Backends:
- `analytic`: asks nobody; the caller builds its own analytic spec.
- `openai_compat`: POST {url}/v1/chat/completions (Ollama, llama.cpp, vLLM, ...), optional
  bearer key from the variable named by `api_key_env`.
- `anthropic_api`: POST {url}/v1/messages with the key from `KASC_COMPILER_API_KEY` (or the
  variable named by `api_key_env`).
- `command`: runs `argv` with the prompt on stdin and reads the reply text from stdout, e.g.
  `["claude", "-p", "--tools", ""]` for a subscription CLI.

Every backend returns plain reply text; `extract_object` takes the first top-level JSON object
from it and `validate` checks it against the spec schema. Any failure is `Unavailable`, which the
worker turns into analytic synthesis and a `degraded: ...` log line, never a failed route.

Loop guard: an LLM client configured to use kascd itself as its base URL would compile through
kascd. Children get an environment without any variable whose value names kascd's listen
address, and an HTTP backend whose `url` names it is refused.
"""

import json
import os
import subprocess
import urllib.error
import urllib.request

DEFAULT_URLS = {"anthropic_api": "https://api.anthropic.com", "openai_compat": "http://127.0.0.1:11434"}
ANTHROPIC_KEY_ENV = "KASC_COMPILER_API_KEY"
ANTHROPIC_VERSION = "2023-06-01"
MAX_REPLY_TOKENS = 4096
MAX_REPLY_BYTES = 1 << 20
TEMPLATES = ("embed_head", "exact_wsp", "hybrid")
ENCODINGS = ("number", "one_hot")
MAX_FIELDS = 32
MAX_SCRIPT_BYTES = 64 << 10
MAX_TEXT_CLASSES = 16

SPEC_SCHEMA = {
    "template": f"one of {list(TEMPLATES)}",
    "output_columns": "optional: the classes in the order the last layer emits them (a permutation of `classes`)",
    "label_map": "optional: {reply text: canonical reply text} for replies that mean the same",
    "critical_outputs": "optional: classes whose wrong answers are critical errors",
    "input_schema": {"text_field": "optional: JSON key of the user message holding the text to embed",
                     "fields": [{"name": "JSON key of the user message", "encoding": "number | one_hot",
                                 "values": "one_hot only: the allowed strings"}]},
    "wsp_script": "exact_wsp and hybrid only: Python source using kasc_wsp (see the contracts)",
    "text_classes": "hybrid only, optional: latent classes to score the text on when the reply also depends on "
                    "the fields (e.g. a severity that a policy over the fields escalates); the script reads them "
                    "as text:<latent class>",
}


class Unavailable(Exception):
    """No usable spec from this backend this time; the worker falls back to analytic synthesis."""


def synthesize(prompt, classes, config, listen):
    backend = config.get("backend", "analytic")
    if backend == "analytic":
        raise Unavailable("analytic backend asks no LLM")
    timeout = float(config.get("timeout_s") or 180)
    if backend == "command":
        reply = run_command(config.get("argv") or [], prompt, timeout, listen)
    elif backend in ("openai_compat", "anthropic_api"):
        reply = post_chat(backend, config, prompt, timeout, listen)
    else:
        raise Unavailable(f"unknown backend {backend!r}")
    return validate(extract_object(reply), classes)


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
    merged = sorted({label_map.get(c, c) for c in classes})
    columns = spec.get("output_columns")
    if columns is not None and (not isinstance(columns, list) or sorted(columns) != merged):
        fail(f"output_columns must be a permutation of {merged}")
    critical = spec.get("critical_outputs") or []
    if not isinstance(critical, list) or any(c not in merged for c in critical):
        fail("critical_outputs must be classes")
    schema = spec.get("input_schema") or {}
    text_field = schema.get("text_field")
    if text_field is not None and not isinstance(text_field, str):
        fail("input_schema.text_field must be a string or null")
    fields = schema.get("fields") or []
    if not isinstance(fields, list) or len(fields) > MAX_FIELDS:
        fail(f"input_schema.fields must be a list of at most {MAX_FIELDS}")
    for field in fields:
        if not isinstance(field, dict) or not isinstance(field.get("name"), str):
            fail("each field needs a name")
        if field.get("encoding") not in ENCODINGS:
            fail(f"field {field.get('name')}: encoding must be number or one_hot")
        if field["encoding"] == "one_hot" and not (isinstance(field.get("values"), list) and field["values"]
                                                   and all(isinstance(v, str) for v in field["values"])):
            fail(f"field {field['name']}: one_hot needs a list of string values")
    script = spec.get("wsp_script")
    if template != "embed_head":
        if not isinstance(script, str) or not script.strip() or len(script) > MAX_SCRIPT_BYTES:
            fail(f"{template} needs a wsp_script under {MAX_SCRIPT_BYTES} bytes")
        if template == "exact_wsp" and not fields:
            fail("exact_wsp needs input_schema.fields")
    text_classes = spec.get("text_classes")
    if text_classes is not None and (
            template != "hybrid" or not isinstance(text_classes, list)
            or not 2 <= len(text_classes) <= MAX_TEXT_CLASSES or len(set(text_classes)) != len(text_classes)
            or not all(isinstance(c, str) and c for c in text_classes)):
        fail(f"text_classes is for hybrid only: 2..{MAX_TEXT_CLASSES} distinct names")
    return {"template": template, "label_map": label_map, "output_columns": columns or None,
            "critical_outputs": critical,
            "input_schema": {"text_field": text_field,
                             "fields": [{k: f[k] for k in ("name", "encoding", "values") if k in f} for f in fields]},
            "wsp_script": script if template != "embed_head" else None, "text_classes": text_classes}
