# The world machine: what to build

Draft of 2026-12-29, for the builder. The idea is the owner's. The experiment it serves is described in [SING-3.md](SING-3.md), "The main idea now: full power".

## What it is for

An AI model works through 20 to 50 worlds in a row, one after the other. A copy of it with an empty notebook does the same worlds. We compare how fast they learn. So we need
**many hidden worlds of similar difficulty**, made by a program from a secret seed, each hard to crack, each fair, and none made by hand.

## What a world is

- **One hidden law per world.** This is the difference to the worlds in `worlds.py`, where every puzzle has a law of its own. Here all puzzles of a world obey the same law, and it can be learned step by step.
- A puzzle is an input, and the answer is what the law makes of it. Everything is plain JSON.
- `about` says what inputs and answers look like and how they are scored. It never says or hints what the law is, nor from what kinds of parts laws are made.
- **Five levels.** Low levels can be answered with part of the law, high levels need all of it and the way its parts act on each other. Whoever has understood half of the law should get about half of the points. No single
  discovery may be worth more than about a third of all points. We want a curve, not a switch.
- **Experiments.** The learner may also ask the world: it sends inputs of its own and gets the answers, as many as its budget allows. So the law must be a function that answers any valid input quickly (under 10 ms) and reports invalid ones politely.
- A solver is a Python program with the standard library, 2 seconds of processor time and 1 GB per puzzle. Whoever knows the law must be able to write one easily. The difficulty is in **finding** the law, not in computing it.

## Interface

A Python package in `vault/sing3/machine/`, Python 3.13, standard library only.

```python
make_world(seed: str, dials: dict) -> MadeWorld   # the same seed and dials always give the same world

MadeWorld.world      # a World as in sing/worlds.py: name, about, generate(rng, level) -> (puzzle, answer), score(answer, submitted)
MadeWorld.ask(input) # the law, for experiments; returns the answer or {"invalid": reason}
MadeWorld.key        # source of a solve.py that knows the law
MadeWorld.card       # for the keepers only: the law in words, its parts, its surface, the dials, the measured difficulty
```

`name` is an invented word that gives nothing away. `python -m machine batch --seed S --count N --dials FILE --out FOLDER` makes a whole batch, runs the gate on every world and writes a report **without spoilers**
(`report.json`: per world only the name, pass or fail by check, and the numbers) next to the secret cards.

## Dials

| Dial | Meaning |
|---|---|
| `parts` | how many hidden rules make up the law |
| `coupling` | how much the parts act on each other: none, chained, or dependent on state or context |
| `examples` | how many practice puzzles are handed out |
| `noise` | share of measurements that are slightly off; 0 by default, and never in the exam's answers |
| `shared` | share of parts drawn from a common pool that earlier worlds of the batch also use. 0 means that a world has no part in common with any other of its batch |
| `surface` | which dress the world wears, or "mixed" |

**Surfaces.** At least 8 that look and feel different: for example words, grids, machines with memory, trade, music, creatures, travel, measurements with units. The same part may appear under different surfaces, so that recognising it again is an
achievement and not a lookup.

**Parts.** At least 60, in families that need different ways of thinking (order, number, position, memory, comparison, geometry, exceptions, timing and so on). They must not be the ones of the public worlds. Laws that only a human eye for trivia would find don't count.

## The gate

A world only leaves the machine if it passes every check, automatically:

1. **Fair.** The key scores 100 on 200 fresh puzzles, within the time limit.
2. **Not trivial.** A set of attackers scores low: always the commonest answer, copy the input, nearest example, a lookup of parts by single-feature statistics, decision trees or linear fits where the shape allows it, and a search over all
   laws with one or two parts of the machine's own kit. Below 25 points on average, and below 50 on every level.
3. **Settled.** Every part of the law matters: leaving any one out costs at least 5 points. And no other law that differs in one part fits all practice puzzles while answering the exam differently in more than 2% of puzzles.
4. **A curve.** Partial keys, which know only some of the parts, score in between. Report the points of a partial key for each number of known parts.
5. **Alike.** The difficulty of a batch must be similar. Build a number for it from what the checks measure, and keep only worlds within a narrow band. We will later compare that number with how real models do and set the band again.
6. **No leak.** `about`, the name and the puzzles contain no names of parts. Two worlds of a batch may not have the same law.

## Secrecy

- The author must not be a contestant. Contestants are Claude Opus 5.6, Claude Fable 5.2 and GPT-6.3 Astra. The one who reads your report is Claude Opus 5.6.
- So **everything that shows parts, surfaces or laws stays in `vault/sing3/`**. Reports, messages and anything outside that folder say only that checks passed or failed, with numbers. Don't name or describe a part, a surface or a law.
- Seeds for the real test are made later and not by the builder. Use seeds that start with `dev-`.

## Done means

- Tests in `vault/sing3/tests/`: the same seed gives the same world; the gate rejects a planted trivial world, a planted unsettled world and a planted broken one; no part names in anything a contestant sees.
- A batch of 50 worlds with `shared` 0.5 and one of 20 with `shared` 0 pass the gate, and the report says how many candidates were thrown out, by check.
- `vault/sing3/README.md` for the keepers: how it works and its weak spots.

# Second version (2026-12-29, after the independent check by Gemini Neon)

The check found no leaks and no broken worlds, but it is not ready for a claim. Details for the keepers are in `vault/sing3/check/FINDINGS.md`. Where this part differs from the text above, this part counts.

1. **Finished worlds are loaded, not made again.** `load_world(batch_folder: str, number: int) -> MadeWorld` in the package `machine` gives world number N of a finished batch exactly, from what the batch folder holds, without running the gate and
   in under 0.3 seconds. The arena uses only this. A batch folder is complete in itself.
2. **Worlds differ in how they are built, not only in what they are built from.** The check showed that a simple program that remembers what earlier worlds had in common gains 15.6 points in the batch *without* shared parts. That is learning the machine.
   So the way a law is put together has to vary as much as its parts: at least 6 clearly different ways, spread so that in a batch without sharing no single one makes up more than a quarter of the worlds, and none can be
   predicted from the world's surface, name or number. Aim: in the batch without sharing, a program that remembers the first five worlds gains no more than 5 points on later ones. If that can't be reached, report the number you did reach. We then use it
   as a line that a veteran has to beat.
   In the batch with sharing a gain is wanted. It only has to be known.
3. **Difficulty is measured, not rated.** The builder's number said little about how attacks really did (r = -0.36). The gate now includes a strong general attacker (deliberate experiments first, then fitting; no kit, no cards, at least 1000 experiments).
   A world is kept if that attacker scores between 5 and 35 overall and below 50 on every level. Real rookies set the band later; until then nobody calls the worlds equally hard.
4. **A smoother curve.** On average no single step from k to k+1 known parts may be worth more than 25 points, half of the parts should give 40 to 60, and one part of six at least 8. The limit of 25 points for the search over laws with one or two parts
   contradicted this, so for that one attacker it is now 45. Levels must differ: with half of the parts, level 1 should score clearly higher than level 5.
5. **How the parts act on each other must matter:** a key that knows every part but not how they act on each other loses at least 15 points.
6. **No hidden pattern across a batch.** Every choice (surface, way of building, parts, coupling and so on) is drawn independently or balanced in random order. Test this over the number of the world and between each pair of choices.
7. **`shared` means what it says:** the measured share of parts already seen in earlier worlds is within 5 points of the dial from world 6 on, and the whole pool is used.
8. **Practice as in the arena:** 40 puzzles, drawn with `make_set` as `sing/arena.py` does. The learner may also experiment, so a rival law counts as excluded if the 40 puzzles or 300 ordinary experiments tell it apart. Report both.
9. **No arbitrary parts.** Those that the check found contrived, ambiguous or inconsistent at the edges are repaired or thrown out. Better 90 good parts than 132.