"""THOR Day 1 - provider: the one file that knows model wire formats.

Model names containing "/" (vendor/name) go to NVIDIA's OpenAI-compatible API;
all others go to Gemini.

Concept: an agent harness needs exactly one thing from a model provider, a
function that takes a conversation and returns text, tool calls and token usage.
`complete()` is that function. Everything else in THOR speaks a small neutral
message format and never sees Gemini's wire format.

Design rules:
- Standard library only (urllib + json); no SDK hides what goes over the wire.
- Translation is isolated in `_to_wire` (out) and `_parse` (in).
- Gemini 3 thought signatures are opaque: echo them back byte-for-byte.
- Retry transient network/server failures here; never retry tool executions.
- Credentials travel only in a header and never appear in errors or logs.
"""
import json
import os
import time
import urllib.error
import urllib.request

API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models"
NVIDIA_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
NVIDIA_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
_KEY = os.environ.get("THOR_API_KEY") or os.environ.get("GEMINI_API_KEY") or ""
DEFAULT_MODEL = os.environ.get("THOR_MODEL") or (
    NVIDIA_MODEL if _KEY.startswith("nvapi-") else "gemini-3.1-pro-preview")
RETRYABLE = {429, 500, 502, 503}


def api_key() -> str:
    """Return the API key from THOR_API_KEY, falling back to GEMINI_API_KEY."""
    key = os.environ.get("THOR_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("No API key: set THOR_API_KEY or GEMINI_API_KEY.")
    return key


def _to_wire(messages: list[dict]) -> list[dict]:
    """Translate THOR's neutral messages into Gemini `contents` entries."""
    wire = []
    for m in messages:
        if m["role"] == "user":
            wire.append({"role": "user", "parts": [{"text": m["text"]}]})
        elif m["role"] == "assistant":
            parts = [{"text": m["text"]}] if m.get("text") else []
            for call in m.get("tool_calls") or []:
                part = {"functionCall": {"name": call["name"], "args": call["args"]}}
                # Thought-signature echo: Gemini 3 rejects a follow-up turn whose
                # function calls lost their signature, so return it untouched.
                if call.get("signature") is not None:
                    part["thoughtSignature"] = call["signature"]
                parts.append(part)
            wire.append({"role": "model", "parts": parts})
        elif m["role"] == "tool":
            response = {"name": m["name"], "response": {"result": m["text"]}}
            wire.append({"role": "user", "parts": [{"functionResponse": response}]})
        else:
            raise ValueError(f"unknown message role: {m['role']!r}")
    return wire


def _parse(data: dict) -> dict:
    """Turn a Gemini response into {"text", "tool_calls", "usage"} or raise."""
    candidates = data.get("candidates") if isinstance(data, dict) else None
    if not candidates or not isinstance(candidates, list):
        raise RuntimeError(f"Malformed Gemini response (no candidates): {str(data)[:400]}")
    content = candidates[0].get("content")
    if not isinstance(content, dict) or not isinstance(content.get("parts"), list):
        reason = candidates[0].get("finishReason", "unknown")
        raise RuntimeError(f"Gemini returned no content (finishReason={reason}).")
    text, calls = [], []
    for part in content["parts"]:
        if "functionCall" in part:
            fc = part["functionCall"]
            calls.append({"name": fc["name"], "args": fc.get("args") or {},
                          "signature": part.get("thoughtSignature")})
        elif "text" in part and not part.get("thought"):  # skip thought summaries
            text.append(part["text"])
    usage = data.get("usageMetadata") or {}
    return {"text": "".join(text), "tool_calls": calls,
            "usage": {"input": usage.get("promptTokenCount", 0),
                      # Thinking tokens are billed as output but reported separately.
                      "output": usage.get("candidatesTokenCount", 0)
                      + usage.get("thoughtsTokenCount", 0)}}


def _lower_types(schema):
    """Tool specs use Gemini's uppercase types; JSON Schema wants lowercase."""
    if isinstance(schema, dict):
        return {k: v.lower() if k == "type" and isinstance(v, str) else _lower_types(v)
                for k, v in schema.items()}
    return schema


def _to_openai(system: str, messages: list[dict]) -> list[dict]:
    """Translate neutral messages to the OpenAI chat format.

    Neutral messages carry no call ids, so ids are numbered here; tool results
    follow their calls in the same order.
    """
    wire = [{"role": "system", "content": system}]
    made, pending = 0, []
    for m in messages:
        if m["role"] == "user":
            wire.append({"role": "user", "content": m["text"]})
        elif m["role"] == "assistant":
            entry = {"role": "assistant", "content": m.get("text") or ""}
            calls, pending = [], []
            for call in m.get("tool_calls") or []:
                pending.append(f"call_{made}")
                made += 1
                calls.append({"id": pending[-1], "type": "function", "function": {
                    "name": call["name"], "arguments": json.dumps(call["args"])}})
            if calls:
                entry["tool_calls"] = calls
            wire.append(entry)
        elif m["role"] == "tool":
            wire.append({"role": "tool", "tool_call_id": pending.pop(0), "content": m["text"]})
        else:
            raise ValueError(f"unknown message role: {m['role']!r}")
    return wire


def _parse_openai(data: dict) -> dict:
    """Turn an OpenAI-style response into {"text", "tool_calls", "usage"} or raise."""
    try:
        message = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        raise RuntimeError(f"Malformed response (no choices): {str(data)[:400]}") from None
    calls = []
    for call in message.get("tool_calls") or []:
        raw = call["function"].get("arguments") or "{}"
        try:
            args = json.loads(raw)
        except json.JSONDecodeError:
            args = raw  # the loop reports non-object arguments back to the model
        calls.append({"name": call["function"]["name"], "args": args, "signature": None})
    usage = data.get("usage") or {}
    return {"text": message.get("content") or "", "tool_calls": calls,
            "usage": {"input": usage.get("prompt_tokens", 0),
                      "output": usage.get("completion_tokens", 0)}}


def _post(url: str, body: dict, retries: int = 5, headers: dict = None) -> dict:
    """POST JSON with the key header (Gemini's unless `headers` is given); retry transient failures `retries` times."""
    data = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json",
               **(headers or {"x-goog-api-key": api_key()})}
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:  # must precede URLError: it is a subclass
            detail = e.read().decode("utf-8", "replace")[:400]
            if e.code not in RETRYABLE or attempt == retries:
                raise RuntimeError(f"API HTTP {e.code}: {detail}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == retries:
                raise RuntimeError(f"API unreachable after {retries + 1} attempts: {e}") from None
        time.sleep(2 ** attempt * 2)
    raise AssertionError("unreachable")


def complete(model: str, system: str, messages: list[dict], tools: list[dict]) -> dict:
    """Send one conversation turn to `model`; return text, tool calls and usage."""
    if "/" in model:
        body = {"model": model, "messages": _to_openai(system, messages),
                "temperature": 0.4, "max_tokens": 4096}
        if tools:
            body["tools"] = [{"type": "function", "function": _lower_types(t["schema"])}
                             for t in tools]
        return _parse_openai(_post(NVIDIA_URL, body,
                                   headers={"Authorization": f"Bearer {api_key()}"}))
    body = {"systemInstruction": {"parts": [{"text": system}]},
            "contents": _to_wire(messages),
            "generationConfig": {"temperature": 0.4, "maxOutputTokens": 65536}}
    if tools:  # Gemini rejects an empty functionDeclarations list; omit instead
        body["tools"] = [{"functionDeclarations": [t["schema"] for t in tools]}]
    return _parse(_post(f"{API_ROOT}/{model}:generateContent", body))
