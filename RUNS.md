# Runs

Model: `nvidia/nemotron-3-ultra-550b-a55b` (change if you override it). Tokens out includes thinking tokens.

| task | turns | tokens in | tokens out |
|---|---|---|---|
| trivial: Roll 1 die | 2 | 833 | 100 |
| multi-lap: roll 2 dice, roll that many, add to the days in 2026 | 4 | 2144 | 525 |
| wander: roll until three sixes in a row (limit 15) | 16 | 12656 | 1608 |

Wall time: trivial 3.3s, multi-lap 11.1s, wander 49.7s.

## Where the tokens went

_One paragraph in your own words: where did the tokens go, and which number surprised you?_

## API error: tool call with no tool result

No error text yet: NVIDIA accepted the array with the tool result removed and answered "You rolled a **4**." although the die showed 6.
