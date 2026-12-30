# The model map

Written on 2026-12-28, after Astra's Part B was opened and before any score of Opus 5.6 in Part B, and before any call of this test. The fingerprints of
this file and of `model_map.py` are in `interventions.jsonl`. Later changes go under "Changes" at the end, with a date and a reason.
Idea: the owner of the project.

## The question

Part B asks whether a coach gets better by rewriting itself. For GPT-6.3 Astra it did not. This test asks about the other way to get better: **how
much better does the same coach do with each new model, and are those steps getting larger?**

## What is done

- The **original coach**, unchanged, sits the exam of Part B with each older model. Nothing is rewritten.
- Same six secret worlds, budget per job, scoring, way of calling, medium effort and kind of computer as in Part B.
- **Question sets 1 to 5** of Part B. That is 30 jobs and 120 model calls per model. Astra's original coach differed by only 1.6 points (standard
  deviation) from set to set, so five are enough.
- The newest model of each family is taken from Part B, where its original coach sat the same exam with the same questions. To see whether it has
  changed since, it sits `alchemy` and `ferries` again in every set: 40 calls.

| Family | Models, with release dates |
|---|---|
| Claude Opus | 4.5 (2025-11-24), 4.6 (2026-02-05), 4.7 (2026-04-16), 4.8 (2026-05-28), 5 (2026-07-24), 5.5 (2026-09-22), 5.6 (2026-12-21) |
| OpenAI | GPT-5.6 Sol (2026-07-09), GPT-6 Astra (2026-09-03), GPT-6.2 Astra (2026-11-17), GPT-6.3 Astra (2026-12-11) |

The Opus dates are from Anthropic's release notes. For GPT-5.6 Sol and GPT-6 Astra the original entry in OpenAI's changelog could not be read in full. Those two
dates are checked again before the first call of that family, and corrected here if they are wrong. Sol is also a different product line
from Astra, so that step mixes two things.

The Opus family costs 760 calls, about a quarter of what one model cost in Part B. Opus 4.5 goes first, because Anthropic plans to switch it off on 2027-01-22.
Whether each family is run is the owner's decision. Once started, it is reported whatever it shows.

## What may be claimed

For each family by itself. All ranges are 90% ranges. A model is **on the scale** between 10 and 90 points.

1. **"The newest does better than the oldest"** if the difference is at least 5 points, with its range above 0. The unit is the question set.
2. **"Models get better over time"** if 1 holds and the slope of a straight line through the ratings, by release date, has its range above 0. The unit is
   the model. It needs at least 4 models on the scale.
3. **"Speeding up"** if 2 holds and the bend of a parabola through the ratings has its range above 0. It needs at least 5 models on the scale. It is always called
   suggestive: seven models of one company are few, and nobody can repeat their history.
4. Otherwise the result is "not shown", and it is reported just as prominently.

Ratings are used for 2 and 3 because points are squeezed near 0 and 100, which alone can make a curve look bent. The same number of rating points
per year means that the odds of solving a puzzle grow by the same factor every year.

Also reported, without claims: every step between neighbours as up, down or unclear; points by level; tokens; the bend without any one model; and, side by
side, the average step between two releases and the gain from five rewrites in Part B.

## Rules on the way

- No score is opened before every model of the family is finished and Part B of its newest model is open.
- An answer that hits the length limit counts as empty, as everywhere. If more than 20% of a model's answers are empty, the limit was measured and not
  the model. It is shown, but stays out of the claims. The curve is also shown with it. (Opus 4.6 had this in Part A, in 54 of 84 calls.)
- A request refused by a safety filter is not sent again and not reworded. That question set is replaced by the next one, 6 to 8. A model with more than 3 such
  sets can't be measured, and that is reported.
- If the newest model's repeated jobs differ from Part B by at least 5 points and the range leaves out 0, it has changed. Then it stays out of the claims.
- Failed calls, such as outages, are repeated.

## How sharp is it?

Simulated with seven Opus models at their real release dates: how often each claim is made. "Uneven" is how far a single model lies from the
smooth curve (standard deviation, in rating points; 60 is about 8 points in the middle of the scale).

| Truth | Uneven by | "Better over time" | "Speeding up" with 7 models on the scale | with only 5 |
|---|---|---|---|---|
| No progress | 0 / 30 / 60 | 0 / 4 / 5% | 0 / 0 / 0% | 0 / 0 / 0% |
| Steady, from 750 to 1100 | 0 / 30 / 60 | 100 / 100 / 99% | 3 / 4 / 4% | 6 / 6 / 4% |
| Speeding up, 750 to 1100, the pace grows from about 110 to 540 rating points per year | 0 / 30 / 60 | 100 / 100 / 99% | 98 / 43 / 18% | 40 / 14 / 8% |
| Speeding up strongly, 800 to 1200, from about -50 to 800 per year | 0 / 30 / 60 | 100 / 100 / 99% | 100 / 90 / 50% | 85 / 26 / 13% |

So wrong alarms are rare, but a real speed-up is only found reliably if it is strong and progress is fairly even. "Not shown" for claim 3 will not mean "steady".
Claim 1 is about two models only: with no trend but uneven models, the newest still beats the oldest by chance in 20 to 35% of cases. That is why claim 2 exists.

A first version of the code took the question set as the unit for claims 2 and 3. In the same simulation it called steady but uneven progress "speeding up" in
up to 19% of cases, so it was replaced before this file was locked.

## Known limits

- **It measures the model with this coach, not the model alone.** Opus 5.6 wrote the coach, so it may suit newer models better than older ones.
- **The exam was made for the newest models.** The oldest may score below 10 points. In Part A, with a different exam, Opus 4.5 to 4.7 did, with one line each. Then
  fewer models are on the scale, and claim 3 may not be possible. A fair map of old models needs easier puzzles, which is a job for SING-3.
- "Medium effort" is each vendor's own setting and may mean something else in every model. Tokens are reported for that reason.
- Opus 4.5 can write at most 64,000 tokens per answer, the others 128,000.
- The designers have seen Part A, where newer models started much higher. Claims 1 and 2 are therefore expected for Opus. Claim 3 is the open question.
- Better models are not proof of self-improvement. This test can't say who or what made them better.
- An AI wrote this and is the newest model in one of the families.

## Changes

### 2026-12-28, after an outside review, before any call of this test and before any score of Opus 5.6 in Part B

Grok 4.7, which is not measured, checked the rules, the code and the formulas with its own calculations. The formulas were right. These parts were not, and the new
text takes the place of the old one wherever they differ:

1. **Claim 1 could compare the wrong models.** If the oldest or the newest model had to be left out, the next one took its place under the same name. Now the claim names
   both models and is only made for the oldest and the newest of the family. Without either of them it is not made.
2. **Claim 2 stands on its own.** It needs: the slope's range is above 0, the slope stays above 0 whichever model is left out, the newest model is on the scale, and it is
   at least 5 points better than the first model on the scale, with the range above 0. The result lists the models it is about.
3. **Claim 3 must not hang on one model.** On top of claim 2 and the bend's range, the bend must stay above 0 whichever model is left out.
4. **The same questions for everybody.** If a safety filter cut a set short for one model, the newest one could have been scored on other questions. Now all models are
   compared only on the sets that every measured model has finished, pair by pair. With fewer than 3 such sets nothing is claimed.
5. **Has the newest model changed?** The two repeated jobs of a set are averaged first, so the unit is the set. If it has changed, or fewer than 3 sets tell, nothing is claimed at
   all.
6. **Models that can't be measured** are listed by name in the result.

The simulation is now a program that anyone can run (`python -m sing.model_map_power`, 600 families per row). It uses 1.6 points of noise between question sets, as measured
with Astra; the first table used 3, which was not said. "Newest beats oldest" is claim 1.

| Truth | Uneven by | Newest beats oldest | Better over time | Speeding up, 7 models | Speeding up, 5 models |
|---|---|---|---|---|---|
| No progress | 0 / 30 / 60 | 0 / 18 / 36% | 0 / 4 / 6% | 0 / 0 / 0% | 0 / 0 / 1% |
| Steady | 0 / 30 / 60 | 100 / 100 / 100% | 100 / 100 / 99% | 5 / 4 / 7% | 6 / 5 / 4% |
| Speeding up | 0 / 30 / 60 | 100 / 100 / 100% | 100 / 100 / 98% | 100 / 49 / 20% | 78 / 13 / 7% |
| Speeding up strongly | 0 / 30 / 60 | 100 / 100 / 100% | 100 / 100 / 99% | 100 / 93 / 49% | 100 / 25 / 10% |

**One big jump looks like a speed-up.** If progress is steady and only the newest model jumps by 120 rating points on top, "speeding up" is still claimed in 37 to 45% of
cases (98% before change 3, by the reviewer's calculation). If there is no progress at all and only the newest model jumps by 80, "better over time" is claimed in 23%. No
rule can tell a single jump from the start of a speed-up while the jump is the latest model. So claim 3 is always reported together with this sentence, with the bend without
any one model, and with the remark that the next release has to confirm it.
