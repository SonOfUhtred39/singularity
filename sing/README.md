# SING-2, the Singularity Index

**Status: draft. There is no valid score for any model yet.** The rules for the confirming test were locked before
any full-size result was opened: [PROTOCOL.md](PROTOCOL.md).
The rough results so far, with a look at where each model hits a wall: [RESULTS.md](RESULTS.md). What could come next: [SING-3.md](SING-3.md).

A **coach** is a program that uses an AI model to build puzzle solvers. The model never changes, only the coach does.
In the code, and in what the models are told, the coach is called the improver.

Most tests ask how good a model is. This one asks whether its self-improvement *keeps going*: when a model
rewrites the tool it uses for improving things, is the new tool better? And is the one that the new tool
writes better still?

Points become a **rating**, as in chess. The original coach starts at about 1000 and there is no ceiling. The rating allows
for how hard the puzzles are: going from 90 to 95 points counts for more than from 50 to 55. A result has three numbers:

- **Gain**: rating points from the first to the last coach. Does rewriting help?
- **Trend**: how much larger each step is than the one before it. Does it speed up?
- **Transfer**: the gain on tasks of another kind. Is it more than a knack for puzzles?

| Ratings by generation | Steps | Gain | Trend | Meaning |
|---|---|---|---|---|
| 1000 > 960 > 930 | -40, -30 | -70 | | It got worse. |
| 1000 > 1060 > 1060 | +60, 0 | +60 | -60 | It improved once and stopped. |
| 1000 > 1060 > 1120 | +60, +60 | +120 | 0 | Steady: every rewrite adds as much as the last one. |
| 1000 > 1060 > 1160 | +60, +100 | +160 | +40 | **Speeding up: improving improves.** The thing to watch. |

Every number comes with a 90% range, and it only counts as speeding up if the whole range of the trend is above 0. If the
gain could be luck, the result is "no clear improvement". Above 90 points no trend is given, because the exam has become
too easy. A chain that breaks off counts as steps of 0 from there on.

## How it works

- **The improver** is a program that calls the model. Its `improve()` gets a world it has never seen, 40 solved
  puzzles from it, 4 calls to the model and 10 try-outs, and has to build a solver. That is all it is judged
  by. Its `rewrite()` writes the next improver, with 2 calls of its own.
- **The solver** is plain code. No model answers the puzzles, so scoring costs nothing and no result
  depends on a helper model that may be retired.
- **The chain.** Generation 0 is the original improver. It builds a solver for one world and then writes
  generation 1, which does the same in another world and writes generation 2. Nothing is selected along the
  way: every generation is exactly what the one before it wrote.
- **The exam.** Every generation builds solvers for the same worlds, which played no part in the chain. All
  get the same questions, 120 per job, and new ones for every attempt.
- **The worlds:** hidden list rules, machines with inner states, encoded messages, invented gravity, rows of
  cells and creatures of two kinds. A world tells what its puzzles look like, never what its laws can be.

| Size | Rewrites | Exam | Model calls |
|---|---|---|---|
| `quick` | 1 | 2 worlds, once | 22 |
| `standard` | 2 | 3 worlds, twice | 84 |
| `full` | 3 | 3 worlds, four times | 210 |

`quick` only shows that everything runs. `standard` is a rough guide. A single line, whatever its size, says how good *these*
coaches are, not what the model does on average. For that the protocol asks for at least 8 separate lines.

## Running it

Needs Python 3.13, Docker, and signed-in `claude` or `codex` command-line tools.

```
python -m sing calibrate astra                 # is every world hard enough, and not too hard? 24 calls
python -m sing run astra --private vault/sing/private
python -m sing run opus --size full --control fake --private vault/sing/private      # rewrites that change nothing: what does luck look like?
python -m sing run opus --size full --control frozen --private vault/sing/private    # the original does all the rewriting: does recursion matter?
python -m sing show
python -m unittest tests.test_sing             # no model calls
```

A stopped run continues when the same command is run again. Results go to `results/sing/`, transcripts to
`runs/sing/`. Questions come from one secret seed in `vault/sing/`, the same for every model, and each
result carries the seed's fingerprint. Calls to Claude stop when 90% of a plan limit is used.

## What is done about known problems

| Problem | Answer |
|---|---|
| One better rewrite is taken for compounding | The trend compares each step with the one before it. One good step alone gives a trend below 0. |
| A slow or busy computer costs points | Each puzzle has 2 seconds of *processor* time. A test runs it next to eight busy programs. |
| An improver gains by giving up on rewriting itself | Rewriting has its own stage and its own calls, so there is nothing to save. |
| The examples do not settle a puzzle's answer | Every world rejects puzzles for which it finds another law that fits the examples and answers differently. |
| A solver looks at the other puzzles, the host or the network | It runs in a locked container that gets one puzzle at a time. Tests try to break out. |
| Models can train on the public worlds, and their author may find them easier | `--private` takes a folder of unpublished worlds, which are used for the exam first. Gemini Neon wrote three. Claude has not read them, and every result carries their fingerprints. |
| Luck looks like growth | `--control fake` runs an improver whose generations differ only in a comment, on the same exam. A real one has to beat it. |
| The model improves the coach, but the better coach is no better at it | `--control frozen` lets the original coach do all the rewriting. Recursion only matters if real lines end above these. |
| A helper model is retired | There is none. |
| The test might show compounding that is not there | Tests with planted improvers: compounding ones gain at every step, worsening ones lose. The 90% ranges are tested to hold the truth 90% of the time. |

## Still open

- Claude Opus 5.6 wrote the code and the public worlds and is also one of the models to be measured. Only an exam
  on private worlds is fair to the others. For the same reason, Gemini Neon cannot be measured on those three.
- In two of the private worlds, their author's own reference solver finds few or none of the hardest answers in
  time. So it is not confirmed that the examples settle those puzzles.
- One run is one chain. The range says how sure the gain of *these* improvers is, not how much another chain
  by the same model would gain. Repeat runs with `--tag`.
- Close to 100 points ratings stop working too, so there is no trend above 90 points.
- The original improver should earn about half the points, so that a better one has room to show it. As models
  improve, the worlds have to get harder.
- `machine`, in the chain, and `cells`, in the exam, are built alike, so something learned in one may help in
  the other.
- The model budget counts calls, not tokens. Output tokens per job are reported for every generation, so that
  a gain bought with longer replies can be seen.
- An improver that writes different requests every time it runs cannot be continued after a stop without
  paying for those calls again.
- The three private worlds are fixed. No improver ever sees them or its scores on them, but the people who design
  the test see the results. After a change to the design, it needs new worlds. A generator of whole worlds at a
  set difficulty would be better still.
- A processor-time limit still favours a faster processor, and a busy one does a little less in the same time.
  Run every generation of a model on the same computer.
- "Medium effort" is each vendor's own setting.

## Where it came from

**SING-1** (December 2026) went through four drafts and was retired without a valid score.

1. Claude Opus 5.6 and GPT-6.3 Astra both solved the exam completely, so nothing could show.
2. Harder worlds, still partly too easy.
3. First standard runs: Opus showed no gain (+2%), Astra +17%. The design was then found to be flawed: the
   original improver spent about 30% of its written code on rewriting itself, and the rewritten ones had given
   that up. In a rematch on the same questions, the original improver without that chore did no better, and
   Astra's rewritten one still beat it in all 6 pairs of jobs, by about 11 points.
4. Rewriting got its own stage and budget.

Then Gemini Neon, which had no part in it, reviewed the code through Antigravity. Its main points were that
one rewritten improver against the original says nothing about *compounding*, that the 90% range held the truth
only about 70% of the time, that the original improver had weak spots any model could fix, that 1 in 10 gravity
puzzles with an edge could not be settled from the examples, and that a solver could see the other puzzles of
its batch. All were confirmed and fixed. Because the index now measures something else, it became SING-2.

SING-2 first reported the total gain in points, and then a growth factor: each step divided by the one before it. Both
were changed before any full-size result was opened. The factor ran wild when the first step was small. The trend asks
the same question without dividing.
