"""THOR Day 1 - loop: the agent loop, a model call inside a `while`.

Concept: an agent is a model that may ask for tools. Each turn we call the
model; if it requests no tools, its text is the answer. Otherwise we run each
requested tool, append the results to the conversation and go round again.

Design rules:
- The loop knows nothing about Gemini; it speaks THOR's neutral messages.
- A tool can never crash the loop: every failure becomes a result string.
- `before_tool` is the authorization boundary and it fails closed.
- Bounded: after `max_turns` the model must answer without tools.
"""
from typing import Callable, Optional

from THOR import provider

WRAP_UP = ("Turn limit reached. Do not call any more tools. Reply in plain text with a "
           "short status: what you finished, the results so far, and what is left.")


def _run_tool(tools: dict, call: dict, before_tool: Callable) -> str:
    """Authorize and execute one tool call; always return a string result."""
    tool = tools.get(call["name"])
    if tool is None:
        return f"ERROR: unknown tool {call['name']}"
    try:
        reason = before_tool(call)
    except Exception as e:  # authorization that errors must deny, never allow
        reason = f"authorization check failed ({type(e).__name__}: {e})"
    if reason is not None:
        return f"BLOCKED: {reason}"
    args = call.get("args")
    if not isinstance(args, dict) or not all(isinstance(k, str) for k in args):
        return f"ERROR: TypeError: arguments must be an object, got {args!r}"
    try:
        return str(tool.run(**args))
    except Exception as e:  # Exception, not BaseException: Ctrl-C still stops THOR
        return f"ERROR: {type(e).__name__}: {e}"


def run_loop(model: str, system: str, messages: list[dict], tools: dict,
             on_event: Callable[[str, object], None],
             before_tool: Callable[[dict], Optional[str]],
             max_turns: int = 80,
             before_turn: Optional[Callable[[list], list]] = None,
             wrap_up: bool = True) -> str:
    """Run the agent until it answers without tools; return its final text.

    `messages` is mutated in place so the caller keeps the full transcript.
    """
    specs = [t.spec for t in tools.values()]
    for _ in range(max_turns):
        if before_turn:
            messages[:] = before_turn(messages)  # in place: caller's list stays live
        reply = provider.complete(model, system, messages, specs)
        messages.append({"role": "assistant", "text": reply["text"],
                         "tool_calls": reply["tool_calls"]})
        on_event("assistant", reply)
        if not reply["tool_calls"]:
            return reply["text"]
        for call in reply["tool_calls"]:  # in order; one failure never skips the rest
            on_event("tool_start", call)
            result = _run_tool(tools, call, before_tool)
            on_event("tool_end", {"call": call, "result": result})
            messages.append({"role": "tool", "name": call["name"], "text": str(result)})
    if not wrap_up:  # hard stop: the caller gets no status, only silence
        return ""
    messages.append({"role": "user", "text": WRAP_UP})
    if before_turn:
        messages[:] = before_turn(messages)
    reply = provider.complete(model, system, messages, [])
    # Any tool calls in this no-tools reply are dropped, never executed or stored.
    messages.append({"role": "assistant", "text": reply["text"], "tool_calls": []})
    on_event("assistant", reply)
    return reply["text"]
