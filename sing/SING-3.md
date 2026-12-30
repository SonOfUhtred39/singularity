# SING-3: the wall (idea, not started)

SING-2 asks whether self-improvement keeps going. SING-3 would ask something simpler: **where is the wall, and which model gets past
it first?** It starts after Part B of SING-2, and nothing here changes SING-2.

- **Harder tiers.** Tiers 6, 7 and 8 on top of today's five, made so that every current model scores about zero there. A new model
  gets one try at the whole ladder. A tier that lights up for the first time is the news.
- **Hard to discover, not locked.** Good encryption gives no clues, so it only tests who has the key. Here the examples
  must hold enough clues to settle the law. What gets harder is finding it: more hidden parts that act on each other, and fewer
  examples to spare.
- **A dial borrowed from encryption.** Learning With Errors (Regev, 2005) hides a rule behind many examples with a little noise in
  each. The examples settle the rule, yet nobody knows a fast way to find it, and the size of the rule and the noise set the
  difficulty step by step. Small sizes could give tiers of known fairness. The catch: they may reward search and known methods
  more than insight, so they can only be part of the ladder.
- **The diagram check.** Every puzzle is run twice, once with the law written out and once without.

  | | With the law | Without it |
  |---|---|---|
  | Fair and very hard | near 100 | near 0 |
  | Broken | low | near 0 |

  A tier only counts if models score near 100 with the law, and if no other law of the same kind fits the examples and answers
  differently. This also has to be done for today's tier 5, where it is still open.
- **Quests.** Besides tables of examples, a world to experiment in: a few test throws, then land the probe. A smarter
  model needs fewer throws, so the number of throws is a scale of its own.
- **Sealed in public.** Publish the puzzles encrypted and release the key later, so that anyone can check that nothing was changed.
- **Author.** Not a measured model, as for the secret worlds of SING-2.

What a new tier would *not* show: superintelligence, or self-improvement. Only that a model finds laws no earlier one could.

Open: how to build tiers beyond what any model can do and still be sure they are fair; who writes them; what a full try costs.

## Another idea: the report card (rules locked, not started)

**The rules are in [REPORT-CARD.md](REPORT-CARD.md).** What follows is the first sketch.

The same test as Part B, but the coach gets proper feedback before it rewrites itself. The question: do the lines stay level because the
models can't do better, or because they work nearly blind?

- **Which puzzles were missed**, and what its solver said. The right answers could be shown too without spoiling anything, because
  the exam is in other worlds. Leaving them out is the stricter version, and the owner's first idea.
- **How the coach before it did in the same world.** Now it can see whether its last rewrite helped. This costs one more job per rewrite.
- **Its history:** the scores of all earlier generations.

Never shown, as now: anything about the exam worlds or the exam scores.

The blind lines of Part B are the comparison, so only the report-card lines are new: about 170 calls each instead of 294 for a pair. The
comparison is only clean if the design is written down before any score of Part B is opened. A gain here would say that feedback matters, and
only a trend above 0 that improving improves.

## The main idea now: full power (2026-12-29, the owner's idea; draft, nothing locked or started)

**How fast does a model learn hidden worlds when little holds it back, and does it get faster from world to world?**

- **A real workspace.** The model writes and runs code, tests ideas against the world and keeps trying. No limit of four calls. The total budget is the same
  for everyone, and the model decides how to spend it.
- **Full feedback while it learns** (the owner's decision): after every try it sees its score, which puzzles it missed, what it said and the right answers.
- **A silent exam.** At fixed points of the budget its current solver is scored on new puzzles from the same world. It is not told during that world, because
  the curve has to show what it understood and not what it memorised. When the world is over, it gets the whole exam result back, with its mistakes, before it updates its notebook.
- **Veteran and rookie.** The veteran takes its notebook and its own tools into the next world. The rookie starts every world blank. Both get the same worlds, puzzles and budget.
- **Two speeds.** Within a world: exam points against budget spent. Across worlds: how far the veteran is ahead of the rookie, and whether that lead grows.
- **Order.** The order of the worlds differs between runs, so that an easy world at the end does not look like learning.
- **Fences that stay.** No internet, no way to the answers or the exam, everything logged.
- **Contestants.** Claude Opus 5.6 first, then Claude Fable 5.2 and GPT-6.3 Astra.
- **Pilot.** One veteran and one rookie on the nine worlds of SING-2, to learn the cost and whether full power reaches the top. If it does, the harder tiers above are needed.
  The pilot supports no claim.

The weights never change. What is learned lives in the notebook and the tools. ### The world machine (2026-12-29, the owner's idea)

Worlds are not written one by one. A program makes them: from a secret seed it draws a hidden law out of building blocks, and writes the description, the practice puzzles and the exam.

- **Dials:** how many hidden rules, how much they act on each other, how few examples, how much noise, and how many building blocks a world shares with earlier ones.
- **The gate, without a human.** A world only counts if (1) a solver that is given the law scores near 100, so it is fair; (2) simple guesses and standard methods score low, so it is not trivial;
  (3) no simpler law from the same blocks fits the examples and answers differently, so the clues settle it; (4) a rookie on a small budget lands in the wanted range, so there is room to grow.
- **Sharing is a dial, and also a test.** With shared blocks, experience can help. With none, a lead has to come from better ways of working. The difference between the two says what kind of learning it is.
- **Difficulty follows the models.** When a rookie gets near the top, the dials go up. The exam does not wear out.
- **Risk.** The veteran could learn the machine instead of learning how to learn: "all worlds are made of these ten blocks". So a few worlds by hand, from another author and with other blocks, come at the end as the real test.
- **The simple notebook as a line to beat** (from the check of 2026-12-29). A small program that only remembers what earlier worlds had in common already gained 15.6 points in the batch without shared parts. So a veteran's lead
  counts as better learning only as far as it goes beyond that program's gain on the same worlds, and the handmade worlds at the end decide.
- **Author.** Not a contestant. The code and the seeds stay hidden from every contestant; hashes are published before the run, and the seeds afterwards.
- **To check before claiming anything:** others also generate puzzles by program.
### Compared with others (read by an AI on 2026-12-29, partly from summaries; check the originals before publishing)

| | Different invented, hidden worlds in a row | Keeps its own notes from one to the next | Blank twin | Does the lead grow? |
|---|---|---|---|---|
| EdgeBench (2607.05155) | no, 12 hours on one real task | within one task | restarts, within one task | not across tasks |
| Learn2Play Bench (2610.08215) | invented games, each by itself | within one game | within one game | not across games |
| CL-Bench (2606.05661) | partly invented | within one task | yes, per question | not measured |
| Continual Learning Exam (2610.33956) | no, office work | **yes** | described, not run | not measured |
| Are Self-Evolving Agents Continual Learners? (2610.25858) | no, known benchmarks | **yes** | the starting harness | no growth reported |
| Connect the Dots (2606.20002) | invented, one at a time | within one world | not found; weights are trained | within one world only |
| **SING-3** | **yes** | **yes** | **yes** | **the main question** |

Taken over from them: silent exams in a separate container (EdgeBench); the notebook keeps raw evidence next to each rule, because plain histories beat neat summaries in two of these
studies; a check whether old notes *hurt* (CL-Bench found that they often do); the same tools around the model for veteran and rookie; and worlds that share something worth learning, or there is nothing to carry over.
