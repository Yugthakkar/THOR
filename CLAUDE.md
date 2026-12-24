# THOR

A small agent harness written from scratch in Python, built in daily stages.

## Keeping this file current

This file is the project's shared memory across machines. In the same piece of work that changes the layout, commands, design rules, setup or progress, update the matching section here. Record decisions and context that the code and git log don't show. Never write API keys or other secrets here.

## Layout

- `THOR/provider.py`: the only file that knows wire formats (Gemini, and NVIDIA's OpenAI-compatible API for model names containing `/`). `complete(model, system, messages, tools)` returns `{"text", "tool_calls", "usage"}`.
- `THOR/loop.py`: `run_loop()`, the agent loop.
- `THOR/tools.py`: the `Tool` dataclass, the `@tool` decorator and `core_tools(workdir, execute=None)`: read, write, edit, bash, list, grep.
- `THOR/security.py`: `Policy(mode, approver)`; pass `policy.check` as `before_tool`. Modes: `read-only`, `safe` (default), `yolo`.
- `demos/day2_build.py`: core tools and policy over a new scratch directory, with console approval.
- `demos/day1_dice.py`: end-to-end demo with a hand-written `roll_dice` tool.
- `demos/assignment1.py`: cost meter and experiments; modes `tasks`, `break`, `limit`. Price constants are unset.
- `RUNS.md`: measured runs for assignment 1.
- `lectures/days-1-2.html`: visual revision lecture on every file (open in a browser). It quotes code and states line and test counts, so update it when those files change.
- `tests/`: offline `unittest` tests. `tests/test_security.py` holds destructive commands as strings only; nothing runs them.

## Setup and commands

Standard library only, nothing to install. Run from the repository root.

- Tests: `python -m unittest`
- Demo (calls the live API): `python demos/day1_dice.py`
- Day 2 demo (live API): `python demos/day2_build.py [--mode read-only|safe|yolo] [--dry-run] ["task"]`. Always add `--dry-run` for destructive tasks.
- On Windows the `bash` tool needs Git for Windows.
- Key: set `THOR_API_KEY` (or `GEMINI_API_KEY`). The local `thor-key.sh` is gitignored, so recreate the key setup on each new machine.
- The owner uses an NVIDIA key (`nvapi-...`) in `THOR_API_KEY`; it selects `NVIDIA_MODEL` by default. `THOR_MODEL` overrides the model. The default is `nvidia/nemotron-3.5-super-vl-120b-a12b` since 2026-12-25, when `nvidia/nemotron-3-ultra-550b-a55b` (used for the `RUNS.md` numbers) began returning HTTP 404 for the owner's account.
- Remote: https://github.com/Yugthakkar/THOR.git

## Design rules

- Everything outside `provider.py` speaks THOR's neutral messages: `user` (`text`), `assistant` (`text`, `tool_calls`), `tool` (`name`, `text`).
- Gemini thought signatures are opaque: echo them back unchanged.
- Retry network and server failures in the provider; never retry tool executions.
- Credentials travel only in a header and never appear in errors or logs.
- A tool is an object with `.spec` and `.run`; it validates its own arguments. Schema types are uppercase (`OBJECT`, `INTEGER`).
- A tool failure becomes a result string, never a loop crash.
- `before_tool` is the authorization boundary: `None` allows, a string blocks, an exception blocks.
- After `max_turns`, the model gets one final call without tools (`wrap_up=False` stops silently instead).
- `run_loop` takes a dict of tools: `{t.name: t for t in core_tools(workdir)}`.
- File tools reach paths only through `resolve()`; secret files are refused and `.git` is read-only.
- `bash` is not sandboxed and the deny list is only a safety net. `execute` is the seam for a future sandbox.
- Commands get an allowlisted environment without API keys, and `HOME` is the working directory (so global git identity is not visible to them).
- Commands over 10,000 characters are blocked: the deny patterns get slow on longer text.
- Reported output tokens include thinking tokens.
- Each module opens with a docstring explaining its concept and design rules.

## Progress

- Day 1 (done): provider, agent loop, dice demo, tests.
- Assignment 1 (cost measurement): `RUNS.md` table filled from live NVIDIA runs. Open: the owner writes the paragraph; no API error yet (NVIDIA accepted a missing tool result and the model invented one); the new wrap-up message needs a live `limit` rerun.
- Day 2 (done): core tools, policy, build demo, tests; the three live checks ran on Windows. Open: the POSIX process-group code is untested, and live runs have shown BLOCKED only from a refused approval, never from the deny list (the model refuses first; a scripted test covers it).
