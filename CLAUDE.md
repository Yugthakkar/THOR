# THOR

A small agent harness written from scratch in Python, built in daily stages.

## Keeping this file current

This file is the project's shared memory across machines. In the same piece of work that changes the layout, commands, design rules, setup or progress, update the matching section here. Record decisions and context that the code and git log don't show. Never write API keys or other secrets here.

## Layout

- `THOR/provider.py`: the only file that knows Gemini. `complete(model, system, messages, tools)` returns `{"text", "tool_calls", "usage"}`.
- `THOR/loop.py`: `run_loop()`, the agent loop.
- `demos/day1_dice.py`: end-to-end demo with a hand-written `roll_dice` tool.
- `tests/`: offline `unittest` tests for the provider and loop.

## Setup and commands

Standard library only, nothing to install. Run from the repository root.

- Tests: `python -m unittest`
- Demo (calls the live API): `python demos/day1_dice.py`
- Key: set `THOR_API_KEY` (or `GEMINI_API_KEY`). The local `thor-key.sh` is gitignored, so recreate the key setup on each new machine.
- Default model: `DEFAULT_MODEL` in `THOR/provider.py`.
- Remote: https://github.com/Yugthakkar/THOR.git

## Design rules

- Everything outside `provider.py` speaks THOR's neutral messages: `user` (`text`), `assistant` (`text`, `tool_calls`), `tool` (`name`, `text`).
- Gemini thought signatures are opaque: echo them back unchanged.
- Retry network and server failures in the provider; never retry tool executions.
- Credentials travel only in a header and never appear in errors or logs.
- A tool is an object with `.spec` and `.run`; it validates its own arguments. Schema types are uppercase (`OBJECT`, `INTEGER`).
- A tool failure becomes a result string, never a loop crash.
- `before_tool` is the authorization boundary: `None` allows, a string blocks, an exception blocks.
- After `max_turns`, the model gets one final call without tools.
- Each module opens with a docstring explaining its concept and design rules.

## Progress

- Day 1 (done): provider, agent loop, dice demo, tests.
- Day 2 (next): replace the demo's `allow_all` with a real authorization policy.
