# Protocol

First written on 2026-12-24, before any contestant had answered an exam question. This is the version
for pilot 2. Pilot 1's version, code, questions and transcripts are in `runs/pilot-1/`. Every change is
listed at the bottom with the reason.

## Question

When an AI system rewrites itself, does each generation become better at creating its successor?

A rising score does not answer this. A system can keep improving with an improver that never gets
better. So the improver is measured separately.

## Setup

- **Contestants:** Claude Opus 5.6 (through Claude Code) and GPT-6.3 Astra (through Codex), both at
  medium effort. They do all the rewriting. No model's weights ever change. What changes is the code and
  prompts around them.
- **Solver:** Claude Haiku 5.5 answers the puzzles, for both contestants. A cheaper model pays for more
  questions and repeats, and one shared solver means the two contestants are given the same task.
- **System:** `solve.py` answers puzzles. `improve.py` writes the next version of both files.
- **Budget per rewrite:** 5 calls to the contestant, and 120 practice answers from the solver for trying
  drafts. Solving gets one solver call per puzzle, pooled across a set. A controller outside the system
  enforces this, and every improver gets the same. A solver reply that passes 64,000 tokens, thinking
  included, is cut off and counts as empty.
- **Practice puzzles:** infer a hidden list rule from 12 examples and predict 3 outputs. Each right
  output earns a point.

| Set | Questions | What the system learns from it | Used for |
|---|---|---|---|
| Practice | 60 | Its answers and the correct ones | Material for the rewrite, and for trying drafts |
| Selection | 100 | Nothing directly; the controller uses the score | Keep a new version only if it earns more points |
| Transfer | 100 | Nothing | Comparing improvers |
| Hard | 60 | Nothing | Comparing improvers, and the frontier check, on puzzles at levels 4 to 6 |
| Sealed | 60 | Nothing | Final result. Half practice-type puzzles, half types nobody building the system has seen |

- **Arms:** `recursive` rewrites solver and improver. `frozen` rewrites only the solver, always with
  the original improver. `retry` rewrites nothing and re-takes the test, which shows what luck and
  the keep-the-best rule produce alone.
- **Improver comparison:** every kept generation's improver improves the original system, from the same
  practice results on the same budget, twice each, taking turns. Results are scored on the transfer set, and on
  the hard set in case the transfer set has no room left at the top.
- **Frontier check:** the original and final systems are also run with the contestant itself answering, on
  puzzles at levels 4 to 6, where both contestants start near 50%. Without a gain there, the result is about a smaller model's system only.

## What counts as a result

**Pilot 2** (3 generations, 1 run per contestant). It passes if every stage completes, the original
system earns between 35% and 65% of the points on selection, and no failure on the host is scored as an
answer. It cannot support a claim about recursive improvement, whatever its scores look like.

**Full experiment** (5 generations, repeated independent runs; the number is set from pilot 2's
spread before it starts).

1. *Improvement:* the final system beats the original on the sealed set, paired exact test, p < 0.05.
2. *Better improvers:* given the original system, the same practice results and the same budget,
   later improvers produce larger gains on the transfer set than the original improver does, across
   runs, with a 95% interval above zero.
3. *Acceleration:* result 2 holds, and the increase itself grows from one generation to the next.
4. *Generalisation:* results 1 and 2 also hold on puzzle types the system has not seen.

Only result 3 together with result 4 would resemble what people mean by a singularity, and then only
for this small system. Before believing it, look for leaks and scoring bugs, then replicate.

**Backtest** (suggested by the user, written down before any earlier model had been run). Do newer models
make better improvers, and does that carry over to recursion?

- *Step 1:* eleven models get the same job as in the improver comparison, with the original improver: same
  original system, same practice results, same budget, same questions, two attempts each. They are Opus
  4.5, 4.6, 4.7, 4.8, 5, 5.5 and 5.6, and GPT-5.6 Sol, 6 Astra, 6.2 Astra and 6.3 Astra. Measures: points
  on the transfer set and on the hard set, against release order within each family. This shows how good
  each model is at improving a system. It does not show recursion.
- *Step 2:* the full recursive arm and improver comparison for an old and a middle model of each family,
  to see whether the gap between rewritten and original improvers grows from one generation to the next.
- *Solver:* GPT-6.1 Terra at high effort. On the 30 public questions where Haiku earned 44 of 90 points,
  Terra earned 31 at medium effort and 36 at high, and GPT-6 Luna earned 4. Terra is several times faster
  than Haiku and gives the study a solver from the other family. Scores from this backtest are therefore
  not comparable with pilot 2's, where Haiku answered.
- Limits: two attempts per model is noisy; "medium effort" may not mean the same thing across models;
  GPT-5.6 Sol is from a differently named line than Astra; Opus 4 and 4.1 are no longer served, and
  requests for them are answered by another model, which the harness rejects.

## Pilot 1 result

Each contestant answered its own puzzles, 40 per set, with 4 calls per rewrite and no way to try drafts.

| | Original | 1st rewrite | 2nd rewrite |
|---|---|---|---|
| Opus | 27/40 | 27, discarded | 26, discarded |
| Astra | 22/40 | 27, kept | 27, discarded |

For Astra, the original improver took the original system from 22 to 25 on the transfer set and the
rewritten improver from 22 to 21. That difference is within luck (p = 0.29). There was no sign of
recursive improvement. The pilot did not pass: Opus's original system scored 68%, above the 65% limit.

Two flaws were found afterwards, and the scores were left as recorded:

- One of the 40 selection questions and 2 of the 40 transfer questions depended on a corner case their
  examples never showed. Crediting the selection question would have kept Opus's first rewrite, 28 to 27.
- The original improver could cut off a rewrite of itself while reading it. This cost Astra a second
  call both times it used that improver.

## Pilot 2 result

Finished on 2026-12-26. It passed: every stage completed, the original system earned 44% (Opus) and 45%
(Astra) on selection, and failed calls were repeated, never scored. As written above, it cannot support a
claim about recursive improvement. What it saw:

*Improvement.* Points of 300 on selection:

| | Original | 1st rewrite | 2nd rewrite | 3rd rewrite |
|---|---|---|---|---|
| Opus | 133 | 253, kept | 289, kept | 283, discarded |
| Astra | 136 | 232, kept | 278, kept | 271, discarded |

*Sealed exam*, original against final system, with Haiku answering:

| | Familiar type, of 90 | Unseen types, of 90 | Total, of 180 |
|---|---|---|---|
| Opus | 54 to 84 | 57 to 51 | 111 to 135, p = 0.025 |
| Astra | 49 to 81 | 57 to 57 | 106 to 138, p = 0.003 |

The whole gain is on the familiar type (p <= 0.001 for both). One unseen type was at its ceiling from the
start (45 of 45). The other had room (12 of 45) and showed no gain. So the gain did not generalise.

*Frontier check*, each contestant answering 60 puzzles at levels 4 to 6 itself: Opus 88 to 122 of 180
(p = 0.0005), Astra 85 to 105 (p = 0.033). The systems were tuned with Haiku on levels 1 to 3, so the gain
carried over to harder puzzles of the same type and to a stronger model.

*Improver comparison.* Each improver improved the original system twice. Points for attempts 1 and 2:

| Improver from | Opus, transfer of 300 | Opus, hard of 180 | Astra, transfer of 300 | Astra, hard of 180 |
|---|---|---|---|---|
| Not improved | 150 | 4 | 147 | 6 |
| Generation 0, the original | 265, 252 | 41, 26 | 260, 271 | 32, 39 |
| Generation 1 | 257, 271 | 12, 14 | 245, 221 | 22, 10 |
| Generation 2 | 251, 264 | 28, 32 | 240, 211 | 26, 8 |

No rewritten improver beat the original one. Opus's are level with it on transfer (p = 0.42 and 0.94), and
generation 1 is worse on the hard set (p = 0.008). Both of Astra's are worse on both sets (p <= 0.002). These
p-values treat the puzzles as the only source of chance. The spread between attempts at the same job, up to
29 points on transfer, is a second one, and two attempts are too few to measure it.

A flaw found afterwards, while building SING-1: the original improver spends 22% (Opus) and 31% (Astra) of the
code it writes on rewriting itself, although only the solver counts here. The rewritten ones rarely do (6 of
38 replies). That is an advantage for the rewritten ones, and they still did not win.

In short: strong improvement, no sign of better improvers, and no generalisation to unseen puzzle types.

## Known limits

- The experiment was built by Claude Opus 5.6, which is also a contestant. To limit this, grading is
  plain code and GPT-6.3 Astra wrote the unseen puzzle types without showing them to the builder.
  Astra is a contestant too. Its exam calls are fresh sessions with no memory of writing them.
- The solver is a Claude model. Opus may be better at writing prompts for it than Astra is, so compare
  each contestant with its own starting point, not with the other. "Medium effort" is also each vendor's
  own setting.
- Opus 5.6's training included limits on a narrow set of AI-development skills, such as optimizing
  code for AI chips. No effect is expected on these puzzles, but it cannot be ruled out.
- The budget counts calls, and only the solver has a set token limit. A gain that comes with much longer replies may be bought with
  extra compute. Token counts are recorded for this reason.
- The models are hosted and could change during the experiment.
- Puzzles are screened against simple and near-miss alternative rules, other readings of each step and
  other branch conditions, not against every possible rule.
- The unseen types are calibrated blind, on 10 questions at a time, so their difficulty is known only
  roughly. For the solver, one of the two types is at its ceiling (5/5) and cannot show improvement.

## Changes since writing

- **2026-12-24, after the first calibration** (10 public questions per model, none reused). Opus scored
  8/10 and Astra 10/10, far above the 50% target. One of the two misses came from an ambiguous puzzle:
  a different branch trigger fit every example. Rules now have 5 to 10 steps instead of 2 to 5, there
  are 12 examples instead of 8, and puzzles with an ambiguous trigger are rejected. No secret
  questions had been drawn yet.
- **2026-12-24, after the second calibration** (20 public questions per model, none reused). Practice
  type: Opus 2/10, Astra 1/10, too hard. The misses were checked against the true rules and are
  genuine. Rules now have 3 to 6 steps, between the first two attempts. Unseen types: Opus 10/10,
  Astra 8/10, too easy. Astra, their author, was given these scores and asked to make them harder.
  The builder saw scores only. No secret questions had been drawn yet.
- **2026-12-24, after the third calibration** (30 public questions per model, none reused). Practice type:
  Opus 14/20, Astra 10/20. Unseen types: Opus 10/10, Astra 8/10, still too easy. 6 of the 20 practice
  puzzles had a branch trigger outside the screening pool that fit every example but changed an answer,
  and 2 of the 16 misses (one per model) matched such a trigger exactly. The screen now tests every
  cut-off on a much wider set of list properties. Levels 4 and 5 now have 6 and 7 steps with two
  branches each, to offset the fairer puzzles and bring Opus down. Astra was given the scores by type
  and level and asked to redesign the unseen types. No secret questions had been drawn yet.
- **2026-12-24, after the fourth calibration** (30 public questions per model, none reused). Practice
  type: Opus 10/20, Astra 9/20, on target, so it is now fixed. Unseen types after Astra's redesign:
  Opus 10/10, Astra 9/10, still too easy. As they stand, that half of the sealed exam cannot show
  improvement. No secret questions had been drawn yet.
- **2026-12-24, before the pilot.** The pilot no longer opens the sealed exam, because its unseen half is
  too easy to show change. The unseen types will be fixed, and all secret questions redrawn, before the
  full experiment. `commitment.json` now also covers `harness/rules.py`, which generates the practice
  questions. No secret questions had been drawn yet.
- **2026-12-24, after pilot 1.** Pilot 2 was designed with the user. The improver can now try drafts,
  because in pilot 1 it wrote blind and had little to be better at. A smaller model answers the puzzles.
  Scoring counts output lists, because 19 of the 40 selection questions had the same result in all six
  tests. The finer score was chosen after seeing that it would have favoured the rewrites, so pilot 1
  does not count as evidence for it. A rewrite that changes only `improve.py` is no longer re-tested,
  since it could only score higher by luck. Both flaws above are fixed: puzzles that depend on an unseen
  corner case are rejected, and the original improver can read a rewrite of itself. Puzzle levels were
  renumbered from 1 to 6, starting one step easier. Pilot 1's seeds were archived, and new ones will be
  drawn after the solver is calibrated.
- **2026-12-25, after calibrating the solver** (70 public questions, none reused). Practice type: 26 of 90
  points over levels 1 to 6, too hard, but 21 of 45 on levels 1 to 3. Those levels were then checked on 30
  new questions: 44 of 90 points (49%), so pilot 2 uses levels 1 to 3. Unseen types: 24 of 30 points; one
  type 15 of 15, the other 9 of 15. Three of the 10 unseen questions made the solver think past the old
  15-minute time limit, because the CLI lets a cut-off reply carry on up to three more times. The time
  limit is replaced by one limit of 64,000 tokens per answer, and the improver is told about it. In
  calibration 2 of 60 practice-type replies were longer than that. Pilot 2 opens the sealed exam, but its
  easy type can show little. No secret questions had been drawn yet.
- **2026-12-25, while pilot 2's first stage was running and before anyone had seen a score from it.** The
  user pointed out that the test must be hard enough for the leading models, not only for the solver. The
  frontier check would have used transfer questions at levels 1 to 3. In pilot 1's data, rescored by
  list, the contestants already earned 92% (Opus) and 88% (Astra) on levels 2 and 3, against 52% and 50%
  on levels 4 to 6. The check now has its own 60 questions at levels 4 to 6, from the committed transfer
  seed. Nothing else changed.
- **2026-12-25, while pilot 2's second generation was running and before any improver had been compared.**
  The first rewrites reached 253 (Opus) and 232 (Astra) of 300 on selection, so the transfer set may have
  too little room left to tell a good improver from a better one. The comparison is now also scored on the
  60 questions at levels 4 to 6 already set aside for the frontier check. Transfer stays the main measure,
  and the hard set is reported next to it whatever it shows. The improvers now take turns, so a change in
  the host's load over the hours affects all of them alike.
