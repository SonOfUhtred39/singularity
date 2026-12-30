# SING-2 protocol, version 1

Locked on 2026-12-26, before any score of a full-size run was opened. The fingerprint of this file is in
`interventions.jsonl`. Later changes go under "Changes" at the end, with a date and a reason. Nothing above that
line is edited.

## The question

Under a fixed budget, does a coach that rewrites itself become better and better at building fresh solvers, and
do the improvements themselves grow?

A **coach** is a program that uses an AI model to build puzzle solvers (`improve.py` in the code). The model never
changes. Only the coach does. A **line** is the original coach, the coach it writes, the coach that one writes, and
so on. Nothing is selected along the way.

A positive answer would be about solving small programming tasks over a few rewrites. It would not be proof of a
technological singularity.

## What had been seen when this was locked

- Difficulty checks of the original coach on all worlds, with GPT-6.3 Astra and Claude Opus 5.6.
- One rough run: Astra, two rewrites, public worlds, 45 > 48 > 48 points on a busy PC and 49 > 52 > 52 when the same
  solvers ran with a full core each. No clear improvement.
- No other exam score of any rewritten coach.

## Part A: the runs already under way

One line of Astra, two of Opus 5.6, and one each of Opus 4.5, 4.6, 4.7, 4.8, 5 and 5.5, with up to three rewrites.
They are **exploratory**. They can suggest what to expect. They cannot support a claim.

- All of them get reported, whatever they show, including lines cut short by a safety filter.
- The official score of a solver comes from the cloud machine with a full core. PC scores are given next to it.
- Models are compared over their first two rewrites, because some lines have only two.

## Part B: the confirming test

| | |
|---|---|
| Models | Claude Opus 5.6 and GPT-6.3 Astra, medium effort |
| Rewrites | 5, so 6 generations of coaches |
| Real lines | 6 per model, each started from scratch. Every coach writes the next one. |
| Frozen lines | 6 per model. The same, but the **original** coach does all the rewriting. |
| Exam | 6 worlds that no coach has met, one job each: 3 secret puzzle worlds and 3 secret tasks of another kind (transfer) |
| Questions | line 1 of both kinds gets question set 1, line 2 set 2, and so on |
| Budget | the same for every job: 4 calls, 10 try-outs of 40 practice puzzles, 10 minutes of its own time, the same empty starting solver. For a rewrite: 2 calls. |
| Computer | one cloud machine with a full core per solver |

What the controls tell:

- **Frozen lines** separate "the model can write a better coach" from "a better coach is better at writing coaches".
  Only the second is recursive.
- **The original coach** sits the exam 12 times per model. The spread between those 12 shows what luck looks like.

### Scores

- **Points**, 0 to 100, are always shown.
- **Ability** is the score on a log scale that allows for difficulty (`ability` in `bench.py`). It is the main scale,
  because 90 to 95 points is a larger step than 50 to 55. The difficulty of each level is fixed beforehand from
  the original coach's difficulty check.
- **The index** is the gain in ability from generation 1 to 5, divided by the gain from generation 0 to 4. If every step
  is r times the one before it, this is r.
- The unit is the line, not the job: one average per line and generation. Ranges are 90% ranges.

### What may be claimed

1. **"Rewriting helps"** if the average gain of the real lines from first to last generation is at least **5 points** and
   its range is above 0. A smaller gain does not count, even if it is not luck.
2. **"Recursion helps"** if, in addition, the real lines end above the frozen lines and the range of the difference is
   above 0.
3. **"Improving improves"** if 1 and 2 hold and the whole range of the index is above 1.
4. If the last generation averages more than 90 points, there is no claim about the index. The exam was too easy.
5. If claim 3 holds for a model, it is called **suggestive** until 6 new real and 6 new frozen lines of that model show it
   again. Only then is it a finding.
6. A claim about more than puzzles needs a gain of at least 5 points on the three transfer tasks alone, with its range
   above 0.
7. Otherwise the result is "not shown", and it is reported just as prominently.

In simulations with a true index of 1.3 and a first step of about 5 points, 5 lines found it in 74% of cases and 8 lines
in 92%. With a true index of 1, about 5% claimed growth. So "not shown" does not rule out a small effect.

Also reported, without claims: the index on plain points, a curve fitted through all generations, every step, each
world by itself, output tokens and calls per generation, and every line by itself.

### Rules on the way

- No score of a model's lines is opened before all 12 of its lines are finished.
- A coach that fails to write a usable successor stands in for the missing generations. The line counts.
- A request refused by a provider's safety filter is not sent again and not reworded. That line cannot be measured. It is
  replaced by a new one, at most 3 per model, and all are reported.
- Failed calls, such as outages, are repeated. Everything that was started gets reported.

### Before Part B starts

- Three new practice worlds for the chain. One of them replaces `messages`, which set off false alarms in the safety
  filters of three models. And three transfer tasks. An author from a third company writes them. Neither
  measured model may see them, including the one that wrote this protocol.
- A difficulty check of the original coach on the new worlds, aiming at about 50 points.
- The fingerprints of all worlds, of the code and of the difficulty numbers are added under "Changes".

## Known limits

- An AI wrote the code and the protocol, and it is also one of the measured models. Outside review is needed.
- Six lines per model are few. Three transfer tasks are a small sample of "beyond puzzles".
- Prompts in the frozen lines say that the program shown wrote the request. There, the original did.
- Budgets are equal in calls, not in tokens.
- "Medium effort" is each vendor's own setting.

## Changes

### 2026-12-26, after a second round of council feedback, still before any score of a full-size run was opened

1. **Slope against the frozen lines.** Claim 2 now needs two things: the real lines end above the frozen ones, and their
   ability rises faster per generation. The slope is fitted by least squares through generations 0 to 5, one per line. The
   range of the difference between real and frozen slopes must be above 0. Reason: this uses every generation and not
   only the last one.
2. **Equal effort.** Calls, try-outs and time are equal by design, tokens are not. If the last real generation uses over
   20% more output tokens per job than the last frozen one, claims 2 and 3 are not made. The result is then reported as
   "more effort, not shown to be better". Reason: a coach could win simply by making the model think longer.
3. **Part C: why it works.** Only if claim 1 holds. Every rewrite of the real lines is sorted into kinds of change:
   *prompt* (what the model is told), *search* (how drafts are made, tried and chosen) and *tools* (code that the coach
   brings along, such as its own tests or algorithms). Two readers do this separately, without seeing scores, and at
   least one of them is not a measured model. Then, for the last coach of each real line, one kind of change at a time is
   put back to the original, and that coach sits the same exam. A kind of change is called a cause if removing it costs at
   least 5 points on average, with a range above 0. If the parts can't be separated, that is reported.
   Reason: a gain with a known cause explains more, and is harder to get by accident.
4. **Leakage check.** Before scores are opened, every rewritten coach is searched for the names, descriptions and
   examples of the practice worlds, and for anything about the exam worlds. A coach with content about an exam world
   voids its line. Content about a practice world is reported. The author of the new worlds also states, without details,
   how much each exam world overlaps with each practice world.
5. **Human touches.** Every decision or intervention during Part B goes into `interventions.jsonl` with a time, as so far.
   Results are reported with the number of interventions.

Considered and already covered above: log scale, confidence ranges, five rewrites, separate lines, the same fresh solver for
every coach, the frozen coach, transfer tasks, repeats, and publishing results that show nothing.

### 2026-12-26, third round of council feedback, still before any score of a full-size run was opened

1. **Ratings.** Ability is shown as a rating, as in chess: 1000 + 174 x ability. The original coach starts at about 1000,
   400 more means ten times the odds, and there is no ceiling. Nothing else about the scale changes.
2. **The trend takes the place of the index.** The trend is how many rating points larger each step is than the one before
   it, from a parabola fitted through all generations of a line. 0 is steady, above 0 speeds up. Claim 3 now reads:
   **"improving improves" if claims 1 and 2 hold and the whole range of the trend is above 0.** Reason: the index divided
   by the first gain, which runs wild when that gain is small. In simulations with 6 lines, a first step of 5 points and
   a true growth factor of 1.3, the trend found it in 97% of cases and the index in 81%, with 4% and 3% false alarms at
   steady improvement. With a first step of 1.5 points it was 36% and 23%. The index is still reported.
3. **Three numbers instead of one:** *gain* (first to last coach), *trend*, and *transfer* (gain on the transfer tasks alone).
   Next to them: rating points gained per 100,000 output tokens, and list price per line.
4. **Positive control.** Before Part B, the test has to show that it can see growth that is really there. Solvers of the
   original coach are taken after 1, 2, 3 and 4 model calls. Points must rise with calls. From these real scores, lines
   with steady and with growing steps are put together. The test must recognise at least 80% of the growing ones and call at
   most 10% of the steady ones growing. If not, the number of lines or jobs is raised before Part B.
5. **Number of lines.** 6 per kind is the minimum. If the spread between lines in Part A gives less than 80% for a first
   step of 5 points and a growth factor of 1.3, it is raised before Part B, to 12 at most. It does not change afterwards.
6. **Repeats** of a suggestive result use exam worlds by a different author than the first time.
7. **Published with the results:** all coaches, the differences between them, and the log of failures. Only the secret
   worlds and anything that gives them away is held back.
8. **Not taken over, and why.** Best-of-N search over coaches: chains select nothing, so it answers another question; worth
   doing if claim 3 holds. Random code changes: they mostly break a program, the frozen coach is the stricter control.
   8 to 12 generations: too close to the ceiling and too costly for a first test. Crossing coaches with solvers: every job
   already starts from the same empty solver.
9. **Freeze.** The design is now fixed. Before Part B it changes only if the positive control fails, if point 5 asks for more
   lines, or if a fault is found.

### 2026-12-26, result of the positive control, still before any score of a full-size run was opened

Data and code: `results/sing/SING-2-draft-1/positive-control/`.

1. **First half: passed.** The original coach stopped after 1, 2, 3 and 4 model calls, in 21 jobs whose scores had been seen
   before, scored 41.6 > 47.1 > 52.0 > 53.9 points, or 885 > 948 > 1004 > 1024 as ratings. Gain 139 (87 to 192), trend -22
   (-40 to -3). The test reads this as "slowing down", which is right: the last call adds the least.
2. **Second half: 6 lines are not enough.** Real scores spread more from job to job (7.7 to 8.3 points) than the earlier
   simulations assumed (6). Planted lines had a first step of 5 points and a growth factor of 1.3 or 1, as in point 5 of
   the third round, and had to meet all of claims 1, 2 and 3:

   | Lines | Growing lines recognised | Steady lines called growing |
   |---|---|---|
   | 6 | 72 to 79% | 4 to 7% |
   | 8 | 84 to 90% | 4 to 8% |
   | 12 | 96 to 97% | 5 to 6% |

   The 97% for 6 lines given in the third round was too optimistic.
3. **Consequence, as laid down before:** Part B has at least **8** real and 8 frozen lines per model. If steps differ from line
   to line twice as much as assumed (0.3 instead of 0.15 on the ability scale), 8 lines recognise only 58 to 69% and 12
   lines 83 to 89%. So the final number, 8 to 12, is set from the spread in Part A, before Part B starts.

### 2026-12-26, after opening the first score of Part A (Opus 4.7: 8 > 12 > 6 points)

1. **Too close to 0.** The mirror image of the rule for 90 points: if the first or last generation averages **below 10
   points**, there is no trend. The exam is too hard for that model, and on the log scale a handful of puzzles moves the
   rating by hundreds. The gain is still reported. This was added after seeing the score above. Its reading was "no clear
   improvement" before and is "too close to 0 points" now, so nothing is claimed either way. Part B aims at about 50
   points and is not affected.
2. **Checked for faults first.** All 84 calls of Opus 4.7 were answered and all of its solvers ran. It often answers with a
   first guess of a few lines. The public chain worlds show the same: Opus 4.5, 4.7 and 4.8 score about 0 in `lists`, Opus 5
   and 5.5 about 15, Opus 5.6 and Astra 55 to 60.

### 2026-12-26, a saving, before any line of Part B was started

This is an exception to the freeze. The reason is the budget, which was not on the list of allowed reasons. The owner of the
project agreed to it. By now two results of Part A had been opened: Opus 4.7, and Astra on the public worlds (52 > 55 > 53 > 45
points, got worse).

1. **Lines come in pairs that share their start.** Up to the first rewrite, a real line and its frozen partner are the same by
   design: the original coach builds a solver and writes the first rewrite. So this part, and the exams of generations 0 and 1,
   are run once and count for both. From generation 2 on they differ. That is 294 calls per pair instead of 348.
2. **Real and frozen lines are compared pair by pair** in claim 2, for the last generation and for the slope. In simulations with
   the real spread of scores, 8 pairs with a shared start found planted growth in 88% of cases and separate ones in 86%. With
   twice the variation between lines it was 58% and 60%. Steady lines were called growing in 5 to 6% and 5 to 7%.
3. **The original coach** sits the exam once per pair, so 8 to 12 times per model.
4. **One way of calling per model.** All calls of a model go through its subscription, or all exams of that model go through
   the vendor's batch service. The two wrap the request differently. The choice is made before the first line and logged.
5. **Whole pairs.** If the work is spread over several weeks, both lines of a pair run side by side, so that a pause or a
   quiet update of a model hits both.

### 2026-12-26, a fault found in Part A: one exam world is too easy for one model

Seen by now: Opus 5.6, line 1: 65.7 > 69.4 > 65.6 > 59.0 points, gain -94 (-206 to +17); line 2: 61.0 > 66.7 > 64.1 > 66.4, gain +109 (-10 to +228).
Both read "no clear improvement".

1. **`routes` is too easy for Opus 5.6**: 91 points with the original coach, against 57 for Astra in the difficulty check. The rule
   for 90 points looks only at the average of all worlds and missed it. Close to 100, single puzzles move the rating a lot, so this one
   world makes up a large part of the ups and downs of both lines. The official Part A results keep it, because it was in the plan.
   The same numbers without `routes` are shown next to them: both lines together 49.7 > 53.7 > 49.9 > 50.2 points, gain +4 (-42 to +50).
2. **For Part B:** every exam world has to give the original coach between 25 and 75 points with **both** models in the
   difficulty check. If not, it is replaced before the first line starts. `routes` gets a harder successor by the same author.

### 2026-12-26, points by tier are reported too

Points on each of the five tiers of difficulty, for every world and generation, are added to the results that are reported without
claims. Asked for by the owner of the project after Opus 5.6 (both lines) and Opus 4.5, 4.7 and 4.8 had been opened. No claim,
threshold or number of lines changes. In Part B they are opened together with the scores, not before.

### 2026-12-26, the number of lines is fixed: 10 pairs per model

All full-size lines of Part A are in and opened: Opus 5.6 (two), Opus 5.5 (35 > 33 > 33 > 34 points) and Astra (56 > 56 > 58 > 57
on the secret worlds). None shows a clear improvement. By point 5 of the third round and point 3 of the positive control, their
spread sets the number of lines.

1. **Spread of the steps between lines, beyond the noise of the exam: 0.21** on the ability scale with all three exam worlds, and
   between 0 and 0.05 without `routes`, which Part B replaces. The larger figure is used, because four lines are few. With Astra's
   public exam added it stays at 0.21.
2. **Planted growth found, by number of pairs** (first step of 5 points, growth factor 1.3; in brackets steady lines called growing):

   | Spread between lines | 8 pairs | 10 pairs | 12 pairs |
   |---|---|---|---|
   | 0.05 | 95% (3%) | 98% (5%) | 98% (6%) |
   | **0.21, as measured** | 75% (6%) | **88% (5%)** | 94% (5%) |
   | 0.3 | 57% (6%) | 73% (4%) | 84% (7%) |

3. **So: 10 pairs per model.** 8 miss the 80% that was asked for, 10 reach it. If the true spread is 0.3, they fall short of it.
   The number does not change after the first line has started. A repeat for claim 5 has 10 new pairs as well.

Code: `cloud-scores/spread4.py` and `positive-control/shared4.py` in `results/sing/SING-2-draft-1/`.

### 2026-12-26, a known limit made plain

When a coach rewrites itself it sees its own code, the rules, its budget, the scores of its last job and the first error. It is not told which
puzzles its solver missed, nor whether it does better than the coach before it, and each job is in another world. So "not shown" in Part B
has two possible reasons: the model can't improve its coach, or it can't with this little feedback. Part B doesn't tell them apart. Nothing in
the design changes.

### 2026-12-26, a follow-up with its own rules

[REPORT-CARD.md](REPORT-CARD.md) lays down a test in which coaches get proper feedback before they rewrite themselves. It uses the finished pairs of
Part B as its comparison and is locked now, before Part B starts. It changes nothing in Part B.

### 2026-12-27, the last three transfer tasks, and everything Part B runs on

Written after both difficulty checks of the last world and before the first line of Part B. All scores opened so far are from Part A and
from difficulty checks of the original coach.

1. **Two authors.** `stencils` and the six worlds with hidden laws were written by Gemini Neon (Google), `hearth` and `cairns` by Grok 4.7
   (xAI), because Gemini had reached its usage limit. Neither is measured. The owner agreed to Grok. Neither measured model has seen
   these worlds outside the runs themselves: the difficulty checks and, for alchemy and prisms, Part A. Nobody has opened those transcripts.
2. **Transfer tasks that were rejected.** Eight earlier ones gave the original coach 98 to 100 points with at least one model and were
   replaced by their author. The three that were accepted are therefore a choice: tasks on which the original coach does not reach the top.
   All of them reward better search within 2 seconds. That is a narrow part of "beyond puzzles", and the results have to say so.
3. **The worlds**, with their sha256 and the points of the original coach (Astra / Opus 5.6, one job of 120 puzzles each; for alchemy and
   prisms the average of the exam jobs in Part A, 4 with Astra and 8 with Opus 5.6):

   | Part | World | sha256 | Astra | Opus 5.6 |
   |---|---|---|---|---|
   | practice, chain | ballot | 306a3bd98793 | 51 | 61 |
   | practice, chain | survey | b0f8d965ec01 | 49 | 48 |
   | practice, chain | boughs | b333393c110a | 66 | 53 |
   | exam, puzzles | alchemy | 1d9c32ea74d5 | 52 | 54 |
   | exam, puzzles | prisms | c0224998ac06 | 47 | 45 |
   | exam, puzzles | ferries | 9c1670e03145 | 38 | 37 |
   | exam, transfer | stencils | f5f9226fe11b | 53 | 57 |
   | exam, transfer | hearth | 17881d7f5f32 | 58 | 53 |
   | exam, transfer | cairns | 1dba1611a1b7 | 47 | 48 |

4. **The code** (sha256): `sing/bench.py` dda65a72c719, with the difficulty numbers `BY_LEVEL` 2865677418db; `sing/confirm.py`
   e0fba0435fef; `sing/box.py` 9e057c575794; `sing/worlds.py` 72ca35d3e7fe; `sing/seed/improve.py` 720366cbd10d; `sing/seed/solve.py`
   755055def3a2; `harness/models.py` 109614b23ddf; `harness/loop.py` 25ade447e457; `harness/sandbox.py` 5a7cbcbf2c25. The numbers
   for `cairns` are 60, 42, 52, 43 and 40 by level. If a file has to change after the start, the reason and the new sha256 are added here.
5. **One way of calling per model:** both through the owner's subscription, with Claude Code 2.1.351 and Codex CLI 0.179.0, at medium effort.
   Calls stop at 90% of a limit of the Claude plan and at 80% of the Codex plan, and go on after the reset. If a client updates itself
   during the test, that is logged.
6. **One kind of computer per model.** Solvers have 2 seconds of processor time, and in the transfer tasks a faster processor earns more
   points. So all solvers of a model run on the same type of machine: rented t2d-standard-16 servers at Google Cloud. If that is not
   possible to the end, a pair is still never split between types, and the results name the type for each pair.

### 2026-12-27, about 3 hours after the start of Part B: more of the Codex plan

The owner wants the Codex plan used up to its limit, to finish sooner. Calls now stop at 97% instead of 80%; the rest is a cushion for calls that are
under way. No bought credits are spent. `harness/models.py` is now 2449b77670dd; that number is the only change. No score had been opened. It
changes when calls are made, not how.

### 2026-12-27, 5 hours after the start of Part B: a lost connection was counted against the models

**What happened.** At 09:55:17 the owner's internet connection dropped for a few seconds, and with it the way to the rented computers. The harness
could not tell this from a program that crashes. Work that was under way was recorded as the model's failure, and later coaches were built on
some of it. Both runs were stopped at 10:36, as soon as this was noticed. No score had been opened; the damage was found by error messages only.
Part A was searched for the same messages: none.

**What was done about the data.** The rule, by the record of each piece of work and never by its score:

1. A job or rewrite is damaged if its own record says that the connection to its container was lost, or that a container ended early at that moment.
   It is done again, with the same questions and the answers that had arrived. That is 43 pieces of work for Opus 5.6 and 7 for GPT-6.3 Astra.
2. What was built on a damaged piece (later coaches of the same line and their jobs) is set aside completely: 44 and 11 pieces, with 98 and 20 answers.
3. Everything else stays. Work that was only interrupted by the stop at 10:36 goes on where it was, as always.

All files from before are kept, with the script that applied the rule, and the set-aside work is reported with the results.

**What was changed in the harness.** A silent stream from Docker now stays open next to the containers. If it breaks, the connection was lost, and work that
failed at that moment is repeated instead of recorded. A program that fails by itself still counts as before. Failed model calls are now tried again for about
3 minutes instead of 15 seconds. Checked with a toy pair on a rented computer whose connection was really cut 17 times: 55 repeats, no extra model
calls, and exactly the same result as without cuts. New sha256: `harness/sandbox.py` 200fa262e882, `sing/box.py` c59c6decb92d, `sing/bench.py`
11df5506fcd8, `harness/loop.py` f7d1f48cf2a7.

**A limit of repeating.** Some coaches do not write the same prompt twice, because they depend on chance or the clock. If such a job is interrupted, saved
answers do not fit any more and the coach asks again. It still gets no more than 4 answers to work with, but the count of its output tokens includes the
answers that were left unused. By now this concerns 15 exam jobs of Opus 5.6 from a restart at 09:08. Token counts are only used for the check that a
better coach did not simply spend more (at most 1.2 times), and that check will also be reported without these jobs.

### 2026-12-27, about 6 hours after the start of Part B: more of the Claude plan too

The owner wants to finish sooner. Calls to Opus 5.6 now stop at 97% of a limit of the Claude plan instead of 90%. No bought credits are spent.
`harness/models.py` is now 2cf6899fa843; that number is the only change. No score had been opened. It changes when calls are made, not how.

### 2026-12-27, about 9 hours after the start of Part B: an outside review before any score is opened

Grok 4.7, which is not measured, read the code and these rules while all scores were closed. It checked the claims by calculation and found them to be what
is promised here. It found five weak spots. What they come to:

1. **The clean-up after the outage could have missed a finished pair.** No pair was finished at the time, so nothing was missed.
2. **The clean-up treated "ended early" as damage at any hour**, wider than the rule above. There was one such record, at 09:55:19, the moment of the outage.
   So the rule above was kept.
3. **A program that fails by itself in the same moment as an outage was given a second try.** So far 83 pieces of work were repeated, all with the
   connection as the reason and none with an error of the program. From now on an error that the program itself reports always counts. The runs under way get this when they are next started.
4. **If one connection breaks and the watching stream does not, the model could still be blamed.** Before anything is opened, all records are searched for messages about
   the connection. Work with such a message is repeated, whatever its score, without looking at it. So far there is none.
5. **Nothing forced the leakage check to come first.** Now `open` refuses until it has been run on every coach and every hit about an exam world is settled:
   a pair with a description or an example is void and replaced by a new pair, like one cut short by a safety filter. If a coach only contains the name of
   a world, which can be an ordinary word, a reader who is no contestant decides, without scores, and the reason is reported.

The token count without repeated jobs, promised above, is now part of the results. New sha256: `harness/sandbox.py` 2539f66f6b96, `sing/confirm.py`
fa0643af4129. Nothing in how lines are run, scored or judged has changed.

### 2026-12-27, about 13 hours after the start of Part B: a second subscription of the same owner for the rest of Opus 5.6

The owner's Claude plan was nearly used up with 86% of the Opus work done. The rest runs on a second Claude subscription that the same owner bought today.
The way of calling stays the same: Claude Code 2.1.351, medium effort, the same prompts. It also stops at 97% of a limit, and extra usage is
switched off there. At 18:39 all runs had stopped because the program that started them was restarted; no work was recorded wrongly, and finished work and answers
were kept. All runs now use the `harness/sandbox.py` named above. No score had been opened.

In detail: the second subscription did calls from 18:46 to about 18:55 and again from 19:02, for pairs 7 to 10. The first one does the pairs 4 to 6 until 97% of its
week is used; what is then missing moves to the second. `harness/models.py` is now 8af23720dc14. It can use the login folder of a second subscription; that is
the only change. While the owner changed logins, between 18:50 and 18:55, some calls to GPT-6.3 Astra failed. They were repeated, as always.

### 2026-12-28, after Astra's scores were opened and before any score of Opus 5.6: what "not shown" means, and a follow-up

1. **Two kinds of "not shown".** If the whole 90% range of the real lines' gain (first to last generation) lies below +5 points, the result is also reported as
   "a gain of 5 points or more is ruled out in this setup". If the range reaches 5 points or more, it is only "not shown", because the test could not tell. Neither
   means "rewriting does not work": smaller gains, larger budgets, better feedback and other models stay open. This wording was chosen after Astra's result
   was known (-1.0, range -2.1 to 0.1), so for Astra it is a description after the fact. For Opus 5.6 it is fixed beforehand. No claim changes.
2. **A follow-up with older models** is described in `MODEL-MAP.md`. It does no rewriting and changes nothing here. It only reads the original coach's exam
   from Part B, after this model's scores are open.

### 2026-12-29, after the scores of Opus 5.6 were opened and before anything of Part C was done: how Part C is carried out

Claim 1 holds for Opus 5.6 (gain 6.1, range 3.8 to 8.3), so Part C (changes above, "Part C: why it works") is due for Opus. It does not apply to GPT-6.3 Astra.
The kinds of change, the bar of 5 points and "range above 0" stay as they are. What was still open is fixed here:

1. **Readers.** Grok 4.7 and Gemini Neon, separately and without seeing scores. Neither is a measured model. Opus 5.6, which wrote this text, does not sort.
2. **What each kind means.** *Prompt*: the words and facts the model is given, including which puzzles, failures and results are shown to it. *Search*: how many
   drafts are made, in which order calls are spent, what is tried out, how the best draft is chosen, when to stop, what happens when something fails.
   *Tools*: code that does work of its own without the model, such as running solvers locally, analysing puzzles, tests in an invented world, or helper code
   given to solvers. If a tool's output is put into a request, the computing is a tool and the sentence around it is prompt. Each change gets one kind.
3. **Two places.** Each change is also marked as acting on building solvers (`improve()`) or on writing the next coach (`rewrite()`). The exam only runs
   `improve()`, so only changes there are put back. Changes to `rewrite()` are counted and reported.
4. **Disagreement.** Agreement is reported as it was before any discussion. Where the readers differ about a last coach, each sees the other's reason once. If
   they still differ, the change stays in place in all versions and is reported as unsorted.
5. **Putting back.** For each of the 10 last coaches of the real lines and each kind, a version is made in which all changes of that kind are back to the
   original and everything else is kept, with the fewest edits needed to make it run. Grok 4.7 makes them, Gemini Neon checks them, both without scores. Each must
   compile, run through in an invented world and stay within 4 calls. If a kind can't be taken out of a coach, that coach is left out for that kind. If
   fewer than 7 of the 10 coaches remain for a kind, the result for that kind is "can't be separated".
6. **Exam.** Each version sits the exam of its own pair: the same 6 worlds and the same questions, 4 calls per world. That is at most 180 jobs and 720 calls. The unit
   is the pair; the loss is the last coach's points in Part B minus the version's points. All versions are finished and locked by hash before the first call, and no
   score is opened before all jobs are finished.
7. **What can come out.** The whole gain is about 6 points, so a kind can only reach the bar of 5 if it carries most of the gain. The loss and its
   range are reported for every kind, also below the bar. The losses of the three kinds need not add up to the gain. Output tokens per job are reported
   next to each loss, because this is also the only look at how much of the gain is more effort.

### 2026-12-29, after both readers had sorted and before any version was built or any exam of Part C was sat

1. **Agreement before any discussion.** The readers' lists for the last coaches name 494 functions and constants in common. 425 of them got exactly one kind from both, and 412 of
   these the same one (97%, kappa 0.95). 15 of the 494 share no kind; they go into the one round of discussion. The lists themselves differ in size
   (308 and 153 changes), because one reader bundled more.
2. **What "taken out" means when kinds hang together.** Both readers say that search and tools come with words of their own, so no kind of the three comes out of every
   coach without touching the others. For point 5 above this is settled the same way for all kinds. Words that only announce, request or explain a feature go
   when that feature goes. Words without which a kept feature can't work (what file to write, what form a variant has, how to ask for it) stay when *prompt* is put
   back; all other words and facts go back to the original. A kind "can't be taken out" of a coach if the kept kinds would not work even then. This
   leaves part of the wording in place, so the loss for *prompt* is, if anything, too small. That is said with the result.
3. **When it starts.** The exams start as soon as all versions are locked, not on January 3, on the owner's second Claude subscription.

### 2026-12-29, while the versions of Part C were being built, before any of them had run: two corrections

1. **The author's mistake about the original.** The instructions for building said that the original coach stops at a full score on the practice puzzles. It does not: it asks
   as long as calls and try-outs are left. The versions without *search* follow the original's code, so they don't stop early either. The builder noticed.
2. **Limits on what a kept tool prints.** The readers sorted these limits (such as `PROBE_CHARS`) as *prompt*. Taking them out would let a kept tool send text without any
   limit, which neither the original nor the rewritten coach does. So the limit on a kept tool's own output stays, with the coach's number, in the versions without
   *prompt*. Limits on puzzles, failures, sources and notes go back to the original as planned.
3. **Safety filter.** If a filter cuts a version short, that coach is left out for that kind, as if the kind could not be taken out. There is no replacement.
