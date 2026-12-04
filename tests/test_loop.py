"""THOR Day 1 - tests for THOR/loop.py.

Concept: the loop is tested against a scripted fake provider, so every turn's
reply is fixed in advance and we can assert exactly what the loop did with it.

Design rules: `provider.complete` is always mocked; no network, no credentials.
"""
import unittest
from unittest import mock

from THOR import loop


class FakeTool:
    """Minimal Tool: exposes `.spec` and `.run`, records every call."""

    def __init__(self, name: str, fn):
        self.spec = {"schema": {"name": name, "description": name}}
        self.fn, self.calls = fn, []

    def run(self, **kwargs):
        self.calls.append(kwargs)
        return self.fn(**kwargs)


def reply(text="", *calls):
    """Build a provider reply with the given tool calls."""
    return {"text": text, "usage": {"input": 1, "output": 1},
            "tool_calls": [{"name": n, "args": a, "signature": None} for n, a in calls]}


def allow(call):
    return None


class LoopTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch("THOR.loop.provider.complete")
        self.complete = patcher.start()
        self.addCleanup(patcher.stop)
        self.events = []

    def on_event(self, kind, payload):
        self.events.append((kind, payload))

    def run_loop(self, tools, before_tool=allow, **kw):
        self.messages = [{"role": "user", "text": "go"}]
        return loop.run_loop("m", "sys", self.messages, tools, self.on_event, before_tool, **kw)

    def tool_texts(self):
        return [m["text"] for m in self.messages if m["role"] == "tool"]

    def test_plain_text_response(self):
        self.complete.side_effect = [reply("done")]
        self.assertEqual(self.run_loop({}), "done")
        self.assertEqual(self.messages[-1], {"role": "assistant", "text": "done", "tool_calls": []})
        self.assertEqual(self.complete.call_args.args, ("m", "sys", self.messages, []))

    def test_successful_tool(self):
        add = FakeTool("add", lambda a, b: a + b)
        self.complete.side_effect = [reply("", ("add", {"a": 2, "b": 3})), reply("5")]
        self.assertEqual(self.run_loop({"add": add}), "5")
        self.assertEqual(self.messages[2], {"role": "tool", "name": "add", "text": "5"})
        self.assertEqual(self.complete.call_args_list[0].args[3], [add.spec])

    def test_multiple_calls_in_order_and_failure_does_not_stop_rest(self):
        order = []
        t = FakeTool("t", lambda i: order.append(i) or i)
        boom = FakeTool("boom", lambda: 1 / 0)
        self.complete.side_effect = [
            reply("", ("t", {"i": 1}), ("boom", {}), ("t", {"i": 2})), reply("ok")]
        self.run_loop({"t": t, "boom": boom})
        self.assertEqual(order, [1, 2])
        self.assertEqual(self.tool_texts(), ["1", "ERROR: ZeroDivisionError: division by zero", "2"])

    def test_unknown_tool(self):
        self.complete.side_effect = [reply("", ("nope", {})), reply("ok")]
        self.run_loop({})
        self.assertEqual(self.tool_texts(), ["ERROR: unknown tool nope"])

    def test_invalid_args_rejected_before_expansion(self):
        t = FakeTool("t", lambda **k: "ran")
        self.complete.side_effect = [reply("", ("t", ["bad"])), reply("ok")]
        self.run_loop({"t": t})
        self.assertTrue(self.tool_texts()[0].startswith("ERROR: TypeError"))
        self.assertEqual(t.calls, [])

    def test_blocked_tool(self):
        t = FakeTool("t", lambda: "ran")
        self.complete.side_effect = [reply("", ("t", {})), reply("ok")]
        self.run_loop({"t": t}, before_tool=lambda call: "not today")
        self.assertEqual(self.tool_texts(), ["BLOCKED: not today"])
        self.assertEqual(t.calls, [])

    def test_authorization_failure_fails_closed(self):
        t = FakeTool("t", lambda: "ran")
        self.complete.side_effect = [reply("", ("t", {})), reply("ok")]
        self.run_loop({"t": t}, before_tool=mock.Mock(side_effect=ValueError("bad policy")))
        self.assertTrue(self.tool_texts()[0].startswith("BLOCKED:"))
        self.assertIn("bad policy", self.tool_texts()[0])
        self.assertEqual(t.calls, [])

    def test_event_order(self):
        t = FakeTool("t", lambda: "r")
        first, last = reply("thinking", ("t", {})), reply("fin")
        self.complete.side_effect = [first, last]
        self.run_loop({"t": t})
        call = first["tool_calls"][0]
        self.assertEqual(self.events, [
            ("assistant", first), ("tool_start", call),
            ("tool_end", {"call": call, "result": "r"}), ("assistant", last)])

    def test_max_turns_then_final_call_without_tools(self):
        t = FakeTool("t", lambda: "again")
        self.complete.side_effect = [reply("", ("t", {})), reply("", ("t", {})),
                                     reply("wrapped", ("t", {}))]
        self.assertEqual(self.run_loop({"t": t}, max_turns=2), "wrapped")
        self.assertEqual(self.complete.call_count, 3)
        self.assertEqual(self.complete.call_args_list[-1].args[3], [])  # final call: no tools
        self.assertEqual(len(t.calls), 2)  # the final reply's tool call never ran
        self.assertEqual(self.messages[-2], {"role": "user", "text": loop.WRAP_UP})
        self.assertEqual(self.messages[-1], {"role": "assistant", "text": "wrapped", "tool_calls": []})

    def test_before_turn_replaces_messages_in_place(self):
        seen = []

        def compact(msgs):
            seen.append(len(msgs))
            return [{"role": "user", "text": "compacted"}]

        self.complete.side_effect = [reply("done")]
        self.run_loop({}, before_turn=compact)
        self.assertEqual(seen, [1])
        self.assertEqual(self.messages[0], {"role": "user", "text": "compacted"})
        self.assertIs(self.complete.call_args.args[2], self.messages)


if __name__ == "__main__":
    unittest.main()
