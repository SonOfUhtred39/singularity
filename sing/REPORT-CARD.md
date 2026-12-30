# The report-card test

Locked on 2026-12-26, before the first line of Part B was started, so before any of its scores existed. The fingerprints of this file and of
`report_card.py` are in `interventions.jsonl`. Later changes go under "Changes" at the end, with a date and a reason. Idea: the owner of the
project.

## The question

In Part A no line of coaches clearly improved. A coach that rewrites itself there sees very little: its code, the scores of its last job
and the first error. **Do coaches improve if they get proper feedback?**

## What is different from Part B

Only the record that a coach gets when it rewrites itself. On top of the blind record it holds a report card:

| On the card | Details |
|---|---|
| The world's description | the practice world of its last job |
| Points on each of the five levels | on the 120 new puzzles of that job |
| Missed puzzles | up to 2 per level, the first ones missed: the puzzle, what its solver said, and the score. **The right answers are left out.** |
| The coach before it | the coach that wrote it does the same job, in the same world with the same puzzles. Its scores and drafts are on the card. |
| Earlier generations | the same numbers for every coach before it in the line |
| A note | explains the entries, that differences below 10 points are often luck, and that scores from different worlds don't compare |

Never on the card: the exam worlds, exam scores, or that an exam of this kind exists beyond "worlds that nobody has seen".

The original coach is the same as in Part B and passes the card on to the model as it is. Later coaches use it as they like.

## Setup

- **One report-card line for every pair of Part B**, so 10 per model, with 5 rewrites. It shares with its pair the original coach, its first
  job, its exam, and all question sets.
- Same model, effort, way of calling, budget per job, exam worlds and kind of computer as in Part B.
- 170 model calls per line: 10 for rewriting, 32 for jobs in the practice worlds, 120 for the exam of generations 1 to 5, and 8 for the check below.
- **Has the model changed since Part B?** The original coach sits two exam jobs again in every line (`alchemy` and `ferries`). If the
  average differs from Part B by at least 5 points and the 90% range leaves out 0, claim 1 is not made.
- It starts after Part B of that model is finished. Whether it is run at all is the owner's decision, and may be made after Part B is opened. The rules
  stay the same either way. Once started, it is reported whatever it shows.

## What may be claimed

The unit is the pair. All ranges are 90% ranges.

1. **"Feedback helps"** if the last report-card coach beats the last blind coach of its pair by at least **5 points** on average, with
   the range above 0. If it uses over 20% more output tokens per job, it is called "more effort, not shown to be better" instead.
2. **"Rewriting helps, with a report card"** if the lines gain at least 5 points from the first to the last coach, with the range above 0.
3. **"Speeding up, with a report card"** if claim 2 holds and the range of the trend is above 0. That is suggestive only, with the cause left open:
   there are no frozen lines with report cards. They would be the next step. No trend is read above 90 or below 10 points.
4. Otherwise the result is "not shown", and it is reported just as prominently.

Three claims for two models are six chances to be lucky. So a single one that holds is called suggestive until it has been repeated.

Also reported, without claims: how often a coach beats the one before it in practice, points by tier, tokens, and every line by itself.

## Rules on the way

- No score is opened before all lines of the model are finished.
- A coach that fails to write a usable successor stands in for the missing generations.
- A request refused by a safety filter is not sent again and not reworded. That line ends and is not replaced, because it belongs to its pair.
  With fewer than 8 finished lines nothing is claimed.
- Coaches are searched for content of the worlds before scores are opened. Content of an exam world voids the line. Content of a practice world is
  reported. It is more likely here, because the card shows puzzles, and it can't help in the exam.

## How sharp is it?

Simulated as for Part B, with the real spread of scores and 10 pairs: how often claim 1 holds, by the true difference between the last coaches.

| True difference | Spread between lines 0.05 | 0.21, as measured | 0.3 |
|---|---|---|---|
| 0 points | 0% | 6% | 5% |
| 3 points | 17% | 13% | 10% |
| 5 points | 52% | 23% | 15% |
| 8 points | 93% | 41% | 27% |
| 10 points | 99% | 57% | 39% |
| 15 points | 100% | 89% | 65% |

So the test is made for a large effect: about 15 points are found reliably, 10 in roughly half the cases, 5 mostly not. "Not shown" does not
rule out a smaller one.

## Known limits

- The card brings several things at once. If claim 1 holds, it is open which of them did it.
- The coach that builds solvers always saw missed practice puzzles, with the right answers. New is only what it sees when it rewrites itself.
- One job per world is a noisy judge of whether a rewrite helped.
- The designers have seen Part A, where lines stayed level. That is why this test exists.
- Exam worlds are the same as in Part B. No coach ever sees them, but a repeat needs new ones.
