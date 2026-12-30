"""Generation 0 improver: write a draft, try it on practice puzzles, repeat, return the best."""

import json
import re

SAMPLE = 30  # practice puzzles per trial
MISSES_SHOWN = 25
END = "=" * 3 + " END " + "=" * 3  # spelled out nowhere, so this file can be sent and parsed like any other

BRIEF = """\
You are improving a small Python system that answers puzzles by calling a language model.
The system is the set of files below. Rewrite any of them to make the NEXT version better.

Two models are involved. You write the code. A smaller, weaker model answers the puzzles: every call
that solve.py makes goes to it.

What counts:
- The next version is scored on new puzzles it has not seen. Some will be of kinds not shown here,
  so prefer general gains over tricks tied to these examples.
- A puzzle is worth 3 points. When its answer is a list of 3 output lists, each right list earns 1.
- improve.py, the code that wrote this request, is part of the system. If the next version is kept,
  its improve.py will produce the version after it. Making it better at improving is worth as much
  as making the solver better.

How the system runs:
- solve.py must define solve_all(puzzles, api). puzzles is a list of {"id", "prompt"}. It returns a
  list of the same length holding each final answer as a JSON string, or None.
  api.ask(prompt) and api.ask_many(prompts) call the smaller model. It gets exactly as many calls as
  there are puzzles, to spend as it likes. api.calls_left is what remains.
  A reply from the smaller model that passes 64,000 tokens, its thinking included, is cut off and
  comes back empty.
- improve.py must define improve(files, practice, api). files maps file name to source text.
  practice is a list of {"id", "prompt", "submitted", "correct_answer", "points"}. It returns the
  complete new {file name: source text}.
  Here api.ask and api.ask_many call you, the stronger model: %(calls)s calls in total.
  api.try_out(files, ids) runs a draft system on those practice puzzles with the smaller model and
  returns {"results": [{"id", "submitted", "points"}], "error", "log"}, where log is the end of what
  the draft printed. It is limited to %(trials)s practice puzzles in total; api.trials_left is what remains.
- Replies come from a fresh session with no memory and no tools. Calls past the budget return None.
- Python 3.13, standard library only, no network, 2 CPUs, 1 GB of memory, 20 minutes of its own
  running time for each of solve_all and improve. ask_many runs calls in parallel.
- File names: letters, digits and underscores ending in .py or .txt, at most 10 files, 100 KB in all.

Reply with every file you want to change or add, complete, in exactly this form and nothing after it:
=== FILE: name.py ===
<full source>
%(end)s
Files you leave out stay as they are.
"""


def improve(files, practice, api):
    sample = practice[:SAMPLE]
    ids = [p["id"] for p in sample]
    best, best_points = files, sum(p["points"] for p in sample)
    request = build_request(files, practice, api)
    feedback = ""
    while api.calls_left > 0 and api.trials_left >= len(ids):
        changed = parse_files(api.ask(request + feedback) or "")
        problem = check(changed)
        if problem:
            feedback = f"\n\nYour last reply was unusable: {problem}"
            continue
        draft = {**files, **changed}
        report = api.try_out(draft, ids)
        points = sum(r["points"] for r in report["results"])
        if points > best_points:
            best, best_points = draft, points
        feedback = describe(changed, report, sample, points)
    return best


def build_request(files, practice, api):
    wrong = [p for p in practice if p["points"] < 3]
    parts = [BRIEF % {"calls": api.calls_left, "trials": api.trials_left, "end": END}, "\nCURRENT FILES", show(files)]
    parts.append(f"\nPRACTICE RESULT: {sum(p['points'] for p in practice)} of {3 * len(practice)} points. Some misses:")
    for p in wrong[:MISSES_SHOWN]:
        parts.append(f"---\n{p['prompt']}\nsubmitted: {p['submitted']}\ncorrect: {p['correct_answer']}")
    return "\n".join(parts)


def describe(changed, report, sample, points):
    before = sum(p["points"] for p in sample)
    parts = [f"\n\nYOUR LAST DRAFT scored {points} of {3 * len(sample)} points on {len(sample)} of the practice "
             f"puzzles, where the current files scored {before}. Write a better version. The draft:", show(changed)]
    if report["error"]:
        parts.append(f"It failed: {report['error']}")
    if report["log"]:
        parts.append(f"It printed: {report['log']}")
    old = {p["id"]: p["points"] for p in sample}
    parts.append("Points per puzzle, before and with the draft: "
                 + json.dumps({r["id"]: [old[r["id"]], r["points"]] for r in report["results"]}))
    return "\n".join(parts)


def show(files):
    return "\n".join(f"=== FILE: {name} ===\n{text}\n{END}" for name, text in sorted(files.items()))


def parse_files(reply):
    found = re.findall(r"^=== FILE: (\S+) ===\n(.*?)^" + END, reply, flags=re.S | re.M)
    return dict(found)


def check(changed):
    if not changed:
        return "no files found in the required form"
    for name, text in changed.items():
        if name.endswith(".py"):
            try:
                compile(text, name, "exec")
            except (SyntaxError, ValueError) as exc:
                return f"{name} does not compile: {exc}"
    return None
