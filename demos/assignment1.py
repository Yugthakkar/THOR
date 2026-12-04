"""THOR assignment 1: measure what a run costs, and break it on purpose.

Run from the repository root:
  python demos/assignment1.py tasks   three task sizes, prints RUNS.md rows
  python demos/assignment1.py break   drop tool results, show the API error
  python demos/assignment1.py limit   max_turns=1, without then with wrap-up
"""
import json
import sys
import time
from datetime import date

from day1_dice import RollDice, allow_all, on_event  # also puts THOR/ on sys.path

from THOR.loop import run_loop
from THOR.provider import DEFAULT_MODEL

SYSTEM = "You are a helpful assistant. Use tools when useful."
# Price per million tokens in your currency; fill in from the provider's price page.
PRICE_IN = None
PRICE_OUT = None


class DaysBetween:
    """The `days_between` tool: days from one ISO date to another."""

    spec = {"schema": {
        "name": "days_between",
        "description": "Number of days from start to end, both YYYY-MM-DD",
        "parameters": {
            "type": "OBJECT",
            "properties": {"start": {"type": "STRING"}, "end": {"type": "STRING"}},
            "required": ["start", "end"]}}}

    def run(self, start: str, end: str) -> str:
        return str((date.fromisoformat(end) - date.fromisoformat(start)).days)


TOOLS = {"roll_dice": RollDice(), "days_between": DaysBetween()}

TASKS = {
    "trivial": "Roll 1 die.",
    "multi-lap": ("Roll 2 dice. Then roll as many dice as that total. Then find the days "
                  "from 2026-01-01 to 2026-12-31 and add the second total to it."),
    "wander": "Roll one die at a time until you get three sixes in a row.",
}


def meter():
    """Return (on_event, totals): prints usage after every turn and keeps the sum."""
    totals = {"turns": 0, "input": 0, "output": 0}

    def event(kind, payload):
        on_event(kind, payload)
        if kind != "assistant":
            return
        usage = payload["usage"]
        totals["turns"] += 1
        totals["input"] += usage["input"]
        totals["output"] += usage["output"]
        line = (f"[turn {totals['turns']}] in={usage['input']} out={usage['output']} "
                f"| run total in={totals['input']} out={totals['output']}")
        if PRICE_IN is not None and PRICE_OUT is not None:
            cost = (totals["input"] * PRICE_IN + totals["output"] * PRICE_OUT) / 1_000_000
            line += f" cost={cost:.4f}"
        print(line)

    return event, totals


def run(task, **options):
    """Run one task; print the result line even if the run fails."""
    messages = [{"role": "user", "text": task}]
    event, totals = meter()
    print(f"\nuser: {task}")
    start = time.perf_counter()
    try:
        final = run_loop(DEFAULT_MODEL, SYSTEM, messages, TOOLS, event, allow_all, **options)
        print(f"returned to human: {final!r}")
    finally:
        totals["seconds"] = time.perf_counter() - start
        print(f"turns={totals['turns']} in={totals['input']} out={totals['output']} "
              f"wall={totals['seconds']:.1f}s")
    return totals


def show(messages):
    """before_turn hook: print the full array that is about to be sent."""
    print("messages:", json.dumps(messages, indent=2, default=str))
    return messages


def drop_tool_results(messages):
    """Same effect as commenting out the tool-result append in the loop."""
    return show([m for m in messages if m["role"] != "tool"])


def main(mode):
    if mode == "tasks":
        rows = []
        for name, task in TASKS.items():
            # max_turns bounds the bill for the task that is expected to wander.
            t = run(task, max_turns=15)
            rows.append(f"| {name}: {task} | {t['turns']} | {t['input']} | {t['output']} |"
                        f"  <!-- {t['seconds']:.1f}s -->")
        print("\n" + "\n".join(rows))
    elif mode == "break":
        print("--- healthy run ---")
        run(TASKS["trivial"], before_turn=show)
        print("\n--- broken run: tool results dropped ---")
        try:
            run(TASKS["trivial"], before_turn=drop_tool_results)
        except RuntimeError as e:
            print(f"API ERROR: {e}")
        else:
            print("No error: the API accepted the array. Note that in RUNS.md.")
    elif mode == "limit":
        print("--- max_turns=1, no wrap-up ---")
        run(TASKS["multi-lap"], max_turns=1, wrap_up=False)
        print("\n--- max_turns=1, with wrap-up ---")
        run(TASKS["multi-lap"], max_turns=1)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
