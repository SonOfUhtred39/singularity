# Better coaches, not better coach-makers

*What happened when two leading AI models rewrote their own improvement tool, five times in a row*

*By Alder Technologies*

*December 30, 2026*

There is an old idea about AI: once a system can improve itself, each version builds a better next version, and progress
runs away. We wanted to see whether today's best models show any sign of that loop. So we set up an experiment, and AIs did
most of the work.

**The short answer:** Claude Opus 5.6 did improve its tool. But the improved tools were not shown to be any better at making the next
one. GPT-6.3 Astra showed no gain at all.

## The setup

Think of a coach and a player.

- The **player** is a small program that solves puzzles from an invented world with its own hidden rules.
- The **coach** is a program that uses an AI model to build players. It gets solved example puzzles and four calls to the model.
- The coach can also **rewrite itself**. The new coach writes the one after it, and so on, five times.

The AI model never changes. Only the coach does.

Every coach then builds players for six secret worlds, and those players sit an exam. The models being tested did not write those worlds, and
the coaches never see their exam scores.

The important part is the comparison. Next to each line of coaches that rewrite themselves runs a second line, where the **original**
coach does all the rewriting. If self-improvement feeds itself, the first line should pull ahead.

We ran 10 such pairs for each model. The claim rules were locked before the confirming test began, with later clarifications and follow-up details dated in the protocol.

## The results

![Better Coaches, Not Better Coach-Makers](../docs/figure1.png)

Average exam score, out of 100:

| Coach | Claude, rewriting itself | Claude, original does the rewriting | GPT, rewriting itself | GPT, original does the rewriting |
|---|---|---|---|---|
| Original | 47.9 | 47.9 | 50.0 | 50.0 |
| 1st rewrite | 52.3 | 52.3 | 50.0 | 50.0 |
| 2nd | 54.1 | 53.6 | 49.3 | 48.9 |
| 3rd | 53.1 | 54.3 | 49.0 | 49.3 |
| 4th | 53.4 | 54.0 | 44.0 | 50.9 |
| 5th | 54.0 | 54.1 | 49.0 | 50.5 |

The first rewrite is shared by both lines of a pair, so those numbers are the same.

**Does rewriting help?** For Claude, yes: 6.1 points (90% range 3.8 to 8.3). For GPT, no: -1.0 (-2.1 to 0.1).

**Do improved coaches make better coaches?** Not shown. Claude's self-rewriting lines ended 0.2 points *below* their frozen twins (-1.7 to 1.4). An advantage of about 2.5 points
would have been found roughly 80% of the time, so a smaller one could still be hiding. GPT's self-rewriting lines ended 1.5 points *below* their twins (-2.5 to -0.6).

**Does it speed up?** No. Most of Claude's gain came from the first rewrite, and the steps got smaller after that.

**Does it carry over to other kinds of tasks?** Not clearly. Three of the six worlds held a different kind of task instead of puzzles. On those alone, Claude
gained 1.9 points (-0.1 to 4.0).

## Why did Claude's coaches improve?

The rules required a follow-up test whenever a model gained 5+ points: take Claude's 10 final coaches and undo one kind of change at a time — **prompts** (what the model is told), **tools** (helper code and local analysis scripts), or **search** (how drafts are tried and picked) — then sit the exact same exam again. Two models that were not tested (Grok 4.7 and Gemini Neon) sorted the changes blind without seeing scores (97% agreement before discussion), built and checked the 30 stripped-down versions, and locked them before running.

| What was undone | Points lost | 90% range | Still above original | Output tokens (full coach = 1.00) |
|---|---|---|---|---|
| **Prompt changes** | **3.5** | 1.0 to 6.0 | +2.5 (0.5 to 4.6) | **0.67** |
| **Added tools** | **3.4** | 1.5 to 5.4 | +2.6 (0.7 to 4.6) | **1.00** |
| **Search changes** | **1.9** | -0.3 to 4.1 | +4.2 (2.5 to 5.8) | **0.96** |

No single kind crossed the 5-point bar to count as "a cause" on its own. Removing **prompt** changes cost 3.5 points (1.0 to 6.0), removing **tools** cost 3.4 points (1.5 to 5.4), and removing **search** cost 1.9 points (-0.3 to 4.1). Because these three pieces overlap (their individual losses add up to 8.8 points against a 6.1-point gain, and minimal wording for kept tools/search had to stay in the no-prompt versions), we can't neatly slice the gain into additive shares.

The token numbers still give a useful clue. On clean jobs, Claude's final coaches wrote **46% more output tokens** than the original (1.46x; 1.61x with repeated jobs). Undoing **prompt** changes brought output tokens back down to the original coach's level (0.67x of the final coach, 1.00x of the original). Undoing **tools** kept output tokens unchanged relative to the final coach (1.00x — still 1.46x of the original) while still losing 3.4 points. So the gain wasn't purely prompt-driven extra tokens, even though prompt and tool changes overlapped heavily on the single world (*ferries*) that drove most of the points.

## What to keep in mind

- **About half of Claude's gain came from one of the six worlds.** Without it, the gain is 3.4 points (1.5 to 5.3), below our 5-point bar. That same world also drove most of the puzzle losses when prompts, tools, or search were undone.
- **Claude's rewritten coaches spent more tokens.** On clean jobs they used 46% more output tokens than the original (1.46x; 1.61x including repeated jobs). Undoing prompts returned tokens to the original level, while undoing tools kept final-coach token spend unchanged and still lost 3.4 points.
- **The three transfer tasks are a narrow slice of "beyond puzzles."** Eight earlier transfer tasks were rejected as too easy; the three accepted ones all reward better search within 2 seconds.
- **This is one test, at one scale.** Five rewrites, four model calls per player, one kind of coach, medium effort. It says nothing about
  what happens with far more computing power, or when a model's own training is changed.
- **"Not shown" is not "impossible".**
- **AIs were deeply involved.** Claude Opus 5.6 wrote the original coach, the test code, the rules and the initial draft, and it is also one of the two models
  tested. That is a conflict of interest. Gemini and Grok, which were not tested, wrote the secret worlds and built/checked the ablation versions. Grok independently recalculated both the main results and the ablation results from the raw files and ran a harsh review of the draft; Gemini opened the ablation results and updated this draft after Claude's safeguards began refusing further coordinator messages.
- **It didn't run untouched.** The log records every intervention, from raised usage limits to restarts. The worst was a dropped internet
  connection that was first counted against the models. The damaged work was redone, and what had been built on it was set aside (44 pieces for
  Claude, 11 for GPT). That was decided from error messages, before any score was opened.

## What comes next

Next comes the other way AI gets better: the same original coach, with older models in its seat, plus a new benchmark (SING-3) built to test whether models can learn to learn across dozens of fresh hidden worlds.

The code, the locked rules, the log, all coaches and all scores are here: https://github.com/SonOfUhtred39/singularity. The secret worlds stay private for now, because the next test needs them.
