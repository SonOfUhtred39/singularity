"""The fixed texts of the requests for solvers."""

PROBE_SECONDS = 90
PROBE_CHARS = 12_000

SOLVER = """\
You are writing a Python program that answers puzzles from an unknown world, described below. It is scored
on new puzzles from that world. A puzzle earns between 0 and 1.

- solve.py must define solve(puzzle), which returns the answer. It runs in a fresh process for every
  puzzle, with 2 seconds of processor time and 1 GB of memory. After that it is stopped without an answer,
  so keep a fallback ready. time.monotonic() and the other clocks show the processor time used.
- No language model is available to it. Python 3.13, standard library only, no network, no files, no other
  processes.
- File names: letters, digits and underscores ending in .py, at most 10 files, 100 KB in all.

How to go about it:
- First work out the rules, before any code. The description may be incomplete: check every reading of it by hand
  against several practice puzzles and their answers, the hard ones too, and settle what it leaves open from them.
- The new puzzles are different ones. Never store practice answers or special cases for single puzzles; write
  the general rule. Where the evidence is ambiguous, take the simplest rule that explains all the answers.
- New puzzles may contain values, names, sizes and combinations of rules that no practice puzzle has. Handle every
  case the description mentions, and give unknown cases the most sensible treatment instead of an exception.
- Return exactly the type and format of the practice answers.
- If the task needs search, use an exact method where it is fast enough, and otherwise keep the best answer found
  so far and return it at about 1.6 seconds. Catch exceptions and return a plausible answer rather than none.
- Read the clock for such a limit at the start of solve(), not when a module is imported, and keep no state between
  calls, so that solve() can also be called many times in one process when it is tested.
- Later rounds see only your files, not your analysis. Start solve.py with a short docstring: the rules as you
  understand them, which of them the practice answers confirm, and what is still open.
"""

VARIANTS = """\
You may add up to %(count)s variant(s) of your solver, named %(names)s, the most promising one first. Each is a
complete replacement for solve.py: it defines solve(puzzle) and is scored on the practice puzzles in place of
solve.py, and the best of them is kept as solve.py. Use them where a decision is open that the scores can settle: a
rival reading of a rule, another algorithm, other settings. To keep them short, put the shared code in a module such
as core.py and let solve.py and the variants call it with different options. A variant is renamed to solve.py when it
runs, so it must not import solve or another variant, and no other file may import a variant.
"""

PROBE = f"""\
You cannot run code yourself, but you may add one file named probe.py. It is not part of the solver. It is run once for
up to {PROBE_SECONDS} seconds, on 2 processor cores, in a directory with your solver files and practice.json, the list
of practice puzzles as {{"id", "puzzle", "answer"}}. Clocks show ordinary time there. There is also results.json, the
list of all answers scored so far as {{"attempt", "id", "submitted", "score"}}, your new solve.py included if it could be
scored: where scores lie between 0 and 1, use it to check a guess of how answers are graded.
"""

READ = f"""\
The first and last parts of what it prints, {PROBE_CHARS} characters in all, are shown in the next request. Use it to
settle open questions about the rules: test rival hypotheses on all practice puzzles and print, with clear labels,
which fit and where they break. The solver is scored, timed and its failures are listed anyway, so do not spend the
probe on that; print what is hidden, such as intermediate values at the first point where the rules and an answer
disagree. Test each hypothesis in its own try block, so that one mistake does not lose the rest. Print the most
important results first, and flush them before slow parts. Always send your best solver as well.
"""

TUNE = """\
The probe can also decide things for you at once. Put the open decisions of your solver (which reading of each unclear
rule, weights, thresholds, search settings) as plain constants in a file tuned.py, with your best guesses, and let the
solver import them. The probe may then try many combinations on the practice puzzles, by its own estimate of the score,
and overwrite tuned.py in its directory with the best one. That version is scored next to the one with your guesses, in
place of one variant, and the better one is kept. Save an early result and overwrite it when a better one is found, as
the probe may be stopped at any time; limit the time per puzzle. Write settings that hold in general, never answers.
The more combinations are tried on few puzzles, the more a winner owes to luck: tune few settings, prefer one that is
good on each half of the puzzles, and on a near tie keep the simpler or more natural one. Do this only where such
decisions really are open.
"""

LAST = """\
This is the last round. The best-scoring of all drafts and variants is kept, so nothing is lost if a change fails. Put
the improvement you are surest of in solve.py, and use the variants for bolder ones. Nobody will read what a probe
prints now, so send one only if it writes tuned.py, as explained here:
"""

ANGLES = [
    "Aim for the exact rules and an exact algorithm that is fast enough at the hardest level.",
    "Another programmer is writing a solver independently. Be sceptical of the obvious reading of the description, "
    "look for details in the practice answers that contradict it, and make the solver robust at every level.",
]

TASK_FIRST = "There is no working draft yet. Write a complete solver."

TASK_REVIEW = """\
The draft solves all practice puzzles. Review it for new ones: cases of the rules that the practice puzzles do not
reach, larger inputs, running time, crashes. If another round follows, a probe can make new puzzles like the practice
ones, compare the draft with a simple brute-force version of the rules, and time it on the largest inputs. Change only
what is a real risk, and if nothing is, send solve.py unchanged."""

TASK_BETTER = """\
Write a better version. For the failures, find the cause first: a misread rule, a bug, a weak search or a lack of time.
Look for one cause behind many failures and trace the rule by hand on an easy one. Where scores lie between 0 and 1,
work out from the answers and their scores how answers are graded, and aim for what earns the most. If the approach
itself is at its limit, replace it. Where another attempt did better on some puzzles, find out why and take that over.
Prefer general fixes to ones that only suit the puzzles listed: the score that counts is on new ones. A rule in the
draft that only one or two puzzles support is suspect; look for a simpler one that explains them together with the
rest. Keep what works, and check that your change does not break puzzles that are solved now. Files you leave out stay
as in the best draft."""
