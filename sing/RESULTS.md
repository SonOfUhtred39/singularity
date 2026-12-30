# SING-2: results of Part A

**Exploratory. Nothing here is a finding about a model.** Part A is one or two lines per model, run to see whether the test
works and how hard it is. The test that can support a claim is Part B in [PROTOCOL.md](PROTOCOL.md), and it has not started.

Secret exam worlds, official scores from the cloud machine. The first number is always the original coach.

| Model | Line | Points by generation | Gain (90% range) | Reading |
|---|---|---|---|---|
| Claude Opus 5.6 | full, 1 | 66 > 69 > 66 > 59 | -94 (-206 to +17) | no clear improvement |
| Claude Opus 5.6 | full, 2 | 61 > 67 > 64 > 66 | +109 (-10 to +228) | no clear improvement |
| GPT-6.3 Astra | full | 56 > 56 > 58 > 57 | -2 (-60 to +56) | no clear improvement |
| Claude Opus 5.5 | full | 35 > 33 > 33 > 34 | -5 (-58 to +47) | no clear improvement |
| Claude Opus 5 | standard | 24 > 25 > 25 | -1 (-155 to +153) | no official result, see below |
| Claude Opus 4.8 | standard | 19 > 20 > 17 | -15 (-240 to +210) | no clear improvement |
| Claude Opus 4.7 | standard | 8 > 12 > 6 | -64 (-249 to +121) | too close to 0 points |
| Claude Opus 4.6 | standard | 5 > 5 > 13 | +160 (-66 to +387) | too close to 0 points, and mostly cut off, see below |
| Claude Opus 4.5 | full | 8 > 5 > 8 | +23 (-103 to +148) | too close to 0 points, and the line broke off after two rewrites |

**The same four coaches of Astra** also sat an exam on the *public* worlds: 52 > 55 > 53 > 45 points, gain -82 (-148 to -17), got
worse. On the secret worlds they are level. So the drop belongs to those public puzzles, or was partly luck. It does not show that
Astra's rewrites are worse coaches in general, and one exam of three worlds is a thin base for any such statement.

Opus 5: a safety filter refused one request in the last open job. By the rules it was not sent again and the line has no
official result. The numbers are from the five question sets that all three generations finished.

**Opus 4.6 was mostly cut off, so its score says little about its skill.** In 54 of 84 calls it thought until the limit of 128,000
tokens and never wrote an answer. An answer that hits the limit counts as empty, for every model. In 9 of its 20 jobs, one of them in the chain, no
solver was ever written. No other model comes close: Opus 5 was cut off in 4 of 80 calls, Opus 5.5 in 2 of 210, Opus 4.7 in 1 of 84,
and Opus 4.5, 4.8, 5.6 and Astra never.

Part A is complete.

## A look inside: the wall

Every world has five tiers of difficulty. These are the points of the original coach on each tier, all on the secret worlds:

| Model | Tier 1 | Tier 2 | Tier 3 | Tier 4 | Tier 5 |
|---|---|---|---|---|---|
| Opus 4.5 | 21 | 11 | 3 | 3 | 2 |
| Opus 4.6 (mostly cut off) | 14 | 7 | 2 | 2 | 2 |
| Opus 4.7 | 17 | 11 | 5 | 6 | 2 |
| Opus 4.8 | 48 | 24 | 14 | 8 | 3 |
| Opus 5 | 62 | 37 | 9 | 6 | 2 |
| Opus 5.5 | 80 | 56 | 20 | 12 | 6 |
| Opus 5.6 | 98 | 88 | 53 | 44 | 34 |
| Astra | 97 | 86 | 42 | 34 | 18 |

World by world, Opus 5.6 averaged over both lines:

| World | Model | Tier 1 | Tier 2 | Tier 3 | Tier 4 | Tier 5 |
|---|---|---|---|---|---|---|
| `alchemy` | Opus 5.6 | 99 | 81 | 46 | 31 | 13 |
| | Astra | 99 | 82 | 38 | 33 | 8 |
| `prisms` | Opus 5.6 | 99 | 84 | 18 | 15 | 11 |
| | Astra | 97 | 86 | 22 | 18 | 12 |
| `routes` | Opus 5.6 | 97 | 98 | 94 | 85 | 79 |
| | Astra | 95 | 89 | 67 | 51 | 35 |

`python -m sing show` prints this for every run, for the original and the last coach.

How to read it:

- Among this many numbers some move by luck. No claim rests on a tier.
- `routes` has no wall for Opus 5.6. Part B uses a harder world in its place.
- **A wall can have two causes.** The model fails to find the law, or the examples don't settle it. In two of the secret worlds
  the author's own reference solver finds few or none of the hardest answers in time, so the second cause is not ruled out. Until
  it is, "no model can do tier 5" is not a statement about the models. Every coach meets the same puzzles, so gains and trends are not
  affected.
