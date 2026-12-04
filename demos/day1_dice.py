"""THOR Day 1 - demo: a model rolls dice through a hand-written tool.

Concept: a tool is just an object with `.spec` (the JSON schema the model sees)
and `.run` (the Python that executes). The model decides *whether* and *how*
to call it; the harness does the calling and reports the result back.

Design rules:
- The tool validates its own arguments: models send surprising inputs.
- Schema types use Gemini's uppercase spelling (OBJECT, INTEGER).
- The demo prints every event so the full transcript is visible.

Run from the repository root:  python demos/day1_dice.py
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # find THOR/ from demos/

from THOR.loop import run_loop  # noqa: E402
from THOR.provider import DEFAULT_MODEL  # noqa: E402

MAX_DICE = 100
TASK = "Roll 3 dice and tell me whether the total beats 10"


class RollDice:
    """The `roll_dice` tool: rolls `count` six-sided dice."""

    spec = {"schema": {
        "name": "roll_dice",
        "description": "Roll count six-sided dice",
        "parameters": {
            "type": "OBJECT",
            "properties": {"count": {"type": "INTEGER",
                                     "description": "Number of six-sided dice to roll"}},
            "required": ["count"]}}}

    def run(self, count: int) -> str:
        """Roll the dice and return the rolls and total as JSON text."""
        if isinstance(count, float) and count.is_integer():
            count = int(count)  # JSON numbers may arrive as 3.0
        if isinstance(count, bool) or not isinstance(count, int):
            raise ValueError(f"count must be an integer, got {count!r}")
        if not 1 <= count <= MAX_DICE:
            raise ValueError(f"count must be between 1 and {MAX_DICE}, got {count}")
        rolls = [random.randint(1, 6) for _ in range(count)]
        return json.dumps({"rolls": rolls, "total": sum(rolls)})


def on_event(kind: str, payload: object) -> None:
    """Print each loop event as one transcript line."""
    if kind == "assistant":
        if payload["text"]:
            print(f"assistant: {payload['text']}")
        for call in payload["tool_calls"]:
            sig = "yes" if call["signature"] else "no"
            print(f"assistant -> tool call {call['name']}({call['args']}) [thought signature: {sig}]")
    elif kind == "tool_start":
        print(f"tool: running {payload['name']}...")
    elif kind == "tool_end":
        print(f"tool result: {payload['result']}")


def allow_all(call: dict) -> None:
    """Authorize every tool call (Day 2 replaces this with real policy)."""
    return None


def main() -> None:
    """Run the dice task end to end against the live model."""
    messages = [{"role": "user", "text": TASK}]
    print(f"user: {TASK}")
    run_loop(DEFAULT_MODEL, "You are a helpful assistant. Use tools when useful.",
             messages, {"roll_dice": RollDice()}, on_event, allow_all)


if __name__ == "__main__":
    main()
