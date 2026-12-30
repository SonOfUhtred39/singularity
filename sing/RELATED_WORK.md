# Related work

First search on 2026-12-26, not complete. Papers were read by an AI in the web version. Points marked (check) come from a
summary of a section and must be read in the original before anything here is published.

## Closest

**STOP, Self-Taught Optimizer** (Zelikman, Lorch, Mackey, Kalai, 2023, [arXiv 2310.02304](https://arxiv.org/abs/2310.02304)).
The direct ancestor of SING-2. A program that improves programs is applied to itself for several rounds, with an unchanged
language model. Each improver is scored by how well it improves other programs, also on five tasks it was not made for. With
GPT-4 it got better on average over five runs. The authors note that single runs do not always rise. They did not test whether
the gains grow, and compared with the first improver only.

**Flex-RSI** (Flex-RSI Team, November 2026, [arXiv 2611.08946](https://arxiv.org/abs/2611.08946)). 18 models rewrite their own
harness, improver included, while working on one of 24 tasks. Letting the improver change the harness beat a frozen harness in
six of seven pairs. Most of the gain comes early (check). One run per model and task (check). It scores the final solution of
that task, not how good each generation is at building something new.

**Audit the Scaffold, Not the Checkpoint** (Bobadilla-Suarez, Suh, Fortin, September 2026,
[arXiv 2609.34924](https://arxiv.org/abs/2609.34924)). Agents revise their own patches for four rounds, and the gains shrink
towards zero. The improver itself is not changed. The authors propose the decisive experiment, a fixed model with a growing
scaffold and the gain measured per round, but do not run it.

**RSI-Env** (November 2026, [arXiv 2611.01736](https://arxiv.org/abs/2611.01736)). A small open model and its harness update
themselves, compared with fixed outside improvers. Public benchmarks, no test of the trend.

## Same words, another question

- **RSI-Exam 1.0** (December 2026, [arXiv 2612.12838](https://arxiv.org/abs/2612.12838)): 80 research tasks, 45 of them
  private. The agent improves an artifact for 12 hours. The improver stays the same.
- **AI4AI-Bench** (August 2026, [arXiv 2608.20318](https://arxiv.org/abs/2608.20318)): agents change training algorithms. One round.
- **Darwin Gödel Machine** (2025, [arXiv 2505.22954](https://arxiv.org/abs/2505.22954)): coding agents change their own code
  and the better ones are kept, from 20% to 50% on SWE-bench. A search with selection, so it answers another question than a chain
  without selection.
- Found but not read: RSI4S-Bench (2612.10785), RecurSciBench (2611.32508), ParetoRSI-Gym (2610.34386), SCAFFOLD (2609.05511),
  Scaling Trajectories through Recursive Self-Rewrite (2610.02826), a survey (2607.13104), and a report that agents stop
  improving after one pass (aiweekly.co, page not readable, original study unknown).

## What SING-2 adds

Each part has been done somewhere. We have found no study that has all of these together:

1. The measured thing is the ability to **build from scratch**: every generation starts from the same empty solver.
2. The question is the **trend**: do the steps themselves grow? With a rule fixed beforehand for what counts.
3. A **frozen coach** that does all the rewriting, so that a better coach and a better writer of coaches can be told apart.
4. The **line** is the unit, with several independent lines per model and ranges from the spread between them.
5. **Secret worlds** by an author from another company, and transfer tasks of another kind.
6. A **positive control**: planted growth has to be found before a "no" counts.

## What may not be said

- Not "the first test of recursive self-improvement", nor "the first where a program improves its improver". That is STOP.
- Not "nobody has a frozen control". Flex-RSI has a frozen harness.
- That gains come early and then level off is not new either. Several of the papers above report it.

## Added on 2026-12-29, after Part B, while writing the paper

- **Waiting for Goedel: Do Self-Improving Agents Improve at Improving?** (Surina, Foster, Kirsch, Hughes, 3 December 2026,
  [arXiv 2612.06167](https://arxiv.org/abs/2612.06167)). Asks nearly the same question, with evolved and original editors on the same targets. Not found in the first search.
- **Hyperagents** (Zhang et al., March 2026, [arXiv 2603.19461](https://arxiv.org/abs/2603.19461)) and the **Darwin Goedel Machine** both have a baseline with a
  fixed improver, and report that self-improvement does better. That is the opposite of Part B.
- **RI is not RSI** (Daice Labs, 17 November 2026, [article](https://huggingface.co/blog/daicelabs/ri-is-not-rsi)). Argues that a baseline is needed; own pilot inconclusive.
- Flex-RSI, checked: in its frozen condition the improver does not run at all.
