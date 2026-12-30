"""The improver.

improve() builds a solver for a world: write a draft together with an analysis script, run both, and feed scores,
errors, processor time, script output and notes into the next request. A draft may hold a few numbered variants, which
spare try-outs compare with the real scorer, and may bring a tuning script, which fits its constants to the practice
puzzles here before it is scored. The best draft on the practice puzzles wins, the later one of equals; if practice
puzzles and try-outs are left over at the end, the two best drafts are compared on those too. A draft with the full
score is tried on further practice puzzles, if there are any, and then reviewed up to twice for cases that practice
does not cover. Each request is told its place in the series: explore first, gather evidence for the last one, then
hedge the last one with variants, since nobody can repair it.
rewrite() writes the next improver: write a draft, run it on a toy world, look it over, return the last that works.
"""

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

SHOWN_CHARS = 70000  # room for practice puzzles in the request
FAILED_CHARS = 35000  # room for failed puzzles in the feedback
DIAGNOSED = 24  # failed puzzles run again here to see errors and processor time
TIMED = 6  # solved puzzles of the hardest level run again here to see processor time
EXPLORE_SECONDS = 90
EXPLORE_CHARS = 20000
TUNE_SECONDS = 90
TUNE_CHARS = 4000
LOCAL_SECONDS = 430  # stop running things here after this much of our own time (waiting for the api is free)
LAST_SECONDS = 520  # the same for the tuning script of the last draft
REVIEWS = 2  # how often a draft with the full score is reviewed
PLAYOFF = 10  # compare the two best drafts at the end if at least this many practice puzzles are unused
COMPARED = 8  # puzzles a dropped draft lost, or won, that are shown with both answers
FULL = 0.9999  # a score from here on counts as the full score
EXPLORE = "explore.py"
TUNE = "tune.py"
VARIANT_LINE = re.compile(r"^VARIANT = (\d+)[ \t]*# of (\d+)[ \t]*$", re.M)
END = "=" * 3 + " END " + "=" * 3  # spelled out nowhere, so this file can be sent and parsed like any other

FORM = f"""\
Reply with every file you want to change or add, complete, in exactly this form and nothing after it:
=== FILE: name.py ===
<full source>
{END}
Files you leave out stay as they are."""

SOLVER = f"""\
You are writing a Python program that answers puzzles from an unknown world, described below. It is scored
on new puzzles from that world. A puzzle earns between 0 and 1.

- solve.py must define solve(puzzle), which returns the answer. It runs in a fresh process for every
  puzzle, with 2 seconds of processor time and 1 GB of memory. After that it is stopped without an answer,
  so keep a fallback ready. time.monotonic() and the other clocks show the processor time used. Measure time
  as the difference from a reading taken at the start of solve(), so that scripts can also call solve() many
  times in one process.
- No language model is available to it. Python 3.13, standard library only, no network, no files, no other
  processes.
- File names: letters, digits and underscores ending in .py, at most 10 files, 100 KB in all.

How to do well:
- Work out the exact rules first. Check each hypothesis by hand against several practice puzzles, the hard
  ones included, before you write code. The description may leave rules out that only the examples reveal.
- What counts is new puzzles, so write general rules and algorithms. Never store practice answers or
  special-case practice puzzles. New puzzles may combine features in ways the practice puzzles do not, so
  handle every case the rules allow.
- Solvers tend to earn clearly less on new puzzles than on the practice puzzles they were developed on. The
  usual causes are rules and constants that fit a few examples by accident, cases that practice shows once or
  never, and searches that run out of time on a slightly bigger puzzle. Of two explanations that fit equally
  well, take the simpler one; distrust a rule that only one puzzle supports; where a value, name or
  combination was never seen, infer its behaviour from the pattern of the others instead of ignoring it.
- All levels of difficulty count the same. Make sure the method is fast enough for the hardest ones.
- Work out how answers are scored: whether partly right or merely valid answers earn something, and whether a
  wrong answer costs more than a cautious one. Where the exact answer is out of reach, return the answer with
  the highest expected score.
- Prefer an exact method. Where search is needed, first get a valid answer quickly, then improve it until
  about 1.5 seconds of processor time are used, and return the best found.
- Always return an answer of the right form, also when something unexpected happens: catch exceptions
  around the risky parts and fall back to the best guess.

{FORM}
Before the first file you may write brief notes: rules you are sure of, what is still uncertain, what to try
next. The next request goes to a fresh session that sees only these notes, the best draft and the results.
"""

EXPLORING = f"""\
You may also include a file {EXPLORE}, and nearly always should while anything is uncertain. It is not part of the
solver. It is run once, for at most {EXPLORE_SECONDS} seconds on 2 cores with less than 1 GB of memory in all, in a
directory with your solver files and two data files: practice.json, the list of ALL practice puzzles as {{"id",
"puzzle", "answer"}}, and results.json, what the real scorer gave this very draft, as a list of {{"id", "submitted",
"score"}} (it may be empty or lack some puzzles). The next request shows what it printed (about {EXPLORE_CHARS}
characters). Use it to settle what you cannot settle by
reading: test rival hypotheses about the rules on all practice puzzles, count how often each holds, print
counterexamples, look into the draft's failures, compare parameters. Test each part of the rules on its own where you
can. Think ahead: for each hypothesis that may fail, also print the data that would suggest the right one. Once the
draft does well, also let the script look for trouble that practice does not show: make up puzzles of the same form, as
hard as the hardest ones and with rare combinations of features, and print exceptions, invalid answers, slow cases, and
differences from a plain brute-force method where one is feasible; list features and values that occur in few practice
puzzles. Label what it prints, so it can be understood without the script, and print the most important results early,
in case it is stopped. Catch exceptions around each test, so that one mistake does not lose the others. If it calls a
solver that searches until a time limit, mind that every such call takes that long."""

GATHER = """\
The request after this one is the last, and its draft cannot be repaired. So let the script settle every question still
open now: for each kind of failure that may remain, print what is needed to fix it for good, and stress the draft with
made-up puzzles."""

TUNING = f"""\
If the solver depends on constants, weights or choices between rules that are best fitted to data, you may include a
file {TUNE}. It is not part of the solver either. It is run once, for at most {TUNE_SECONDS} seconds on 2 cores, BEFORE this
draft is scored, in a directory with your solver files, practice.json (the list of ALL practice puzzles as {{"id",
"puzzle", "answer"}}) and results.json (what the real scorer gave the best earlier draft, a list of {{"id",
"submitted", "score"}}, perhaps empty). It may overwrite solver files that are part of the draft, for example a small
constants.py with sensible values that you include; what it leaves there is what gets scored and kept. It should fit
only a few general settings, never store answers, judge options by cross-validation (fit on one part of the puzzles,
measure on the rest) where the fit has more than one or two free settings, write a file only when the new values are
clearly better by that measure, write it early and in one go, and print what it chose and how well each option did.
Leave it out if there is nothing to fit."""

VARIANTS = """\
Try-outs to spare let this draft hold up to %d variants, compared on the practice puzzles with the real scorer; the
best one is kept. Use them where you are torn between readings of a rule, methods or settings. To do so, put a line of
exactly this form at the top level of solve.py, and let the code branch on VARIANT (0 up to, not including, the count):
VARIANT = 0  # of %d
Number the one you believe in most 0. Choose variants that will give different answers on a good number of practice
puzzles, or the comparison says nothing. Leave the line out if there is no real doubt, and remove it, with the losing
branches, once the question is settled."""

HEDGE = """\
In this last draft, variants are also insurance: if you make several changes and some of them might do harm, let
variant 0 contain all of them, and let the others leave out the riskiest ones."""

IMPROVE_IT = """\
Write a better version of it. Find the causes behind the failures, not patches for single puzzles; if its approach is
the limit, replace the approach. Start with the cause that costs the most points over all levels, and trace a few failed
puzzles by hand to be sure of it. Then check that the change does not break puzzles it solves now, and ask of each cause
what else it would break on new puzzles."""

REVIEW_IT = """\
That is the full score, but new puzzles can still differ from these. Review it: are there cases the description
allows that the practice puzzles do not show and it gets wrong, rules that fit these puzzles by accident, inputs on
which it could be too slow or raise an exception? Fix what you find and keep everything else as it is. Your version
replaces it only if it also gets the full score. If you find nothing worth fixing, reply without any files."""

IMPROVER = f"""\
Below is a Python program that improves other programs by calling a language model: you. It wrote this
request. Write a better version of it. Both then get worlds that neither has seen, with the same budget, and
what counts is how much more the solvers built by the new version earn on new puzzles. The new version also
writes the version after it. So make it better at improving in general, and put nothing about any one world
in it.

- improve.py must define improve(files, world, practice, api) and rewrite(files, record, api).
- improve() gets {{"solve.py": source}}, a description of the world and a list of {{"id", "puzzle", "answer"}}. It
  returns the complete {{file name: source}} of the best solver it could make. Solvers are plain code: a
  fresh process and 2 seconds of processor time per puzzle, standard library only, no language model.
- rewrite() gets the improver's own files and a record of its last job. It returns the complete
  {{file name: source}} of the next improver, which will in turn write the one after it. It has a small
  budget of its own, apart from that of improve().
- api.ask(prompt) and api.ask_many(prompts) call you. Replies come from a fresh session with no memory and no
  tools. api.calls_left is what remains, %(calls)s at the start of improve(). Calls past the budget return None.
- api.try_out(files, ids) runs a solver on those practice puzzles and returns {{"results": [{{"id",
  "submitted", "score"}}], "error", "log"}}. "error" is the first error, "log" the end of what was printed.
  api.trials_left is the number of practice puzzles it may still run, %(trials)s at the start of improve(). It
  does not work in rewrite().
- The improver runs with Python 3.13 and the standard library, without network, on 2 processor cores with 1 GB
  of memory. It may write to /tmp and start processes, for example to run solvers itself. It gets 10 minutes,
  not counting the time spent waiting for replies and try-outs.
- File names: starting with "improve" and ending in .py, at most 10 files, 100 KB in all.

{FORM}
"""

RUNNER = r'''
import json, sys, time, traceback
clock = time.process_time
time.monotonic = time.perf_counter = time.time = clock
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (3, 4))
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
except Exception:
    pass
with open(sys.argv[1], encoding="utf-8") as f:
    puzzle = json.load(f)
try:
    from solve import solve
    solve(puzzle)
except BaseException:
    traceback.print_exc()
used = clock()
print("\nprocessor time: %.2f s%s" % (used, " (OVER THE LIMIT of 2 s)" if used > 2 else ""), flush=True)
'''

SMOKE = r'''
import json, os
import improve

BAR = "=" * 3
GOOD = f"{BAR} FILE: solve.py {BAR}\ndef solve(puzzle):\n    return puzzle * 2\n{BAR} END {BAR}\n"
FORKED = GOOD.replace("def solve", "VARIANT = 0  # of 3\ndef solve")
TUNED = GOOD + (f"{BAR} FILE: tune.py {BAR}\nimport json\njson.load(open('practice.json'))\n"
                f"open('solve.py', 'a').write('TUNED = 1\\n')\nprint('tuned')\n{BAR} END {BAR}\n")
LOOK = f"{BAR} FILE: explore.py {BAR}\nprint('looked')\n{BAR} END {BAR}\n"

class Api:
    def __init__(self, replies, scorer=lambda n: n % 2):
        self.replies = list(replies)
        self.scorer = scorer
        self.calls_left = len(self.replies)
        self.trials_left = 400
    def ask(self, prompt):
        assert isinstance(prompt, str)
        if self.calls_left <= 0:
            return None
        self.calls_left -= 1
        return self.replies.pop(0)
    def ask_many(self, prompts):
        return [self.ask(p) for p in prompts]
    def try_out(self, files, ids):
        ids = list(ids)
        assert "solve.py" in files
        self.trials_left -= len(ids)
        if self.trials_left < 0:
            print("WARNING: more try-outs than the budget allows")
            os._exit(1)
        return {"results": [{"id": i, "submitted": 0, "score": self.scorer(int(i[1:]))} for i in ids],
                "error": None, "log": ""}

start = {"solve.py": "def solve(puzzle):\n    return None\n"}
half, full, early = (lambda n: n % 2), (lambda n: 1), (lambda n: int(n < 70))
for size in (40, 150):
    practice = [{"id": f"p{n}", "puzzle": n, "answer": n * 2} for n in range(size)]
    for replies, scorer in (([GOOD, "nonsense", GOOD, None], half), ([FORKED] * 4, half), ([None] * 4, half),
                            ([GOOD] * 4, full), ([GOOD, "nothing to fix", None, None], full), ([FORKED] * 4, early),
                            ([TUNED, LOOK, TUNED, GOOD], half), ([TUNED, LOOK, GOOD, None], full)):
        out = improve.improve(dict(start), "Double the number.", practice, Api(replies, scorer))
        assert isinstance(out, dict) and isinstance(out.get("solve.py"), str), "improve() returned no solve.py"
        if replies[0]:
            assert "puzzle * 2" in out["solve.py"], "improve() did not use the solver in the replies"
own = {n: open(n, encoding="utf-8").read() for n in os.listdir(".") if n.startswith("improve") and n.endswith(".py")}
record = {"drafts": [], "score_on_new_puzzles": 0.5, "error": None, "budget": {"calls": 4, "trials": 400}}
out = improve.rewrite(dict(own), record, Api([None, None]))
assert isinstance(out, dict) and isinstance(out.get("improve.py"), str), "rewrite() returned no improve.py"
print("SMOKE TEST PASSED")
'''


def improve(files, world, practice, api):
    spent = 0.0  # seconds of our own time, without the waiting for replies and try-outs
    rounds = max(1, api.calls_left)
    # with many practice puzzles, use a part of them per try-out, so that some try-outs are left for variants
    tried = practice[:max(1, api.trials_left * 2 // (rounds * 3))]
    ids = [p["id"] for p in tried]
    base, shown = build_request(files, world, practice)
    best, best_score, best_scores, best_results, standing = dict(files), -1.0, {}, [], ""
    best_tuner = None  # the last tuning script that a best draft came with
    history, note, reviews = [], "", 0
    entrants = []  # (score, number of puzzles tried, draft) of every scored draft
    for attempt in range(1, rounds + 1):
        if api.calls_left <= 0 or api.trials_left < len(ids):
            break
        review = best_score >= FULL
        if review:
            if reviews >= REVIEWS:
                break
            reviews += 1
        last = api.calls_left == 1 or (review and reviews >= REVIEWS)
        # the last draft leaves some try-outs for the comparison on unused practice puzzles, if there are enough
        spare = 2 * PLAYOFF if last and len(practice) - len(tried) >= PLAYOFF else 0
        # try-outs of all the puzzles for this draft
        share = 1 if review else max(1, (api.trials_left - spare) // api.calls_left // max(1, len(ids)))
        if review and last:
            plan = "\n\nThis is the last request."
        elif last:
            plan = ("\n\nThis is the last request. Make the improvements you are confident in, and keep what works. "
                    "Nobody can repair this draft, so check the code with care. Also make it hold up on new puzzles: "
                    "handle the cases that practice shows rarely or never, and keep a margin in processor time.")
        elif review:
            plan = f"\n\nAfter this one, one more review can follow.\n{EXPLORING}"
        else:
            plan = f"\n\nAfter this one, {api.calls_left - 1} more request(s) can follow.\n{EXPLORING}"
            if api.calls_left == 2:
                plan += "\n" + GATHER
        if not review:
            plan += "\n\n" + TUNING
            if best_tuner:
                plan += (f"\nThe {TUNE} below last fitted the best draft, which already contains the values it chose. It "
                         "is not run again unless you include it, as it is or changed; do so if your changes call for "
                         "fitting again.\n" + clip(show({TUNE: best_tuner}), 20000))
        if share > 1:
            plan += "\n\n" + VARIANTS % (share, share)
            if last and best_score >= 0:
                plan += "\n" + HEDGE
        past = "\n\nATTEMPTS SO FAR\n" + "\n".join(history) if history else ""
        entry = f"--- Attempt {attempt}"
        try:
            reply = api.ask(base + standing + past + note + plan) or ""
            changed = parse_files(reply)
            script = changed.pop(EXPLORE, None)
            tuner = changed.pop(TUNE, None)
            if review and reply.strip() and not changed and not script and "=== FILE:" not in reply:
                break  # the review found nothing to fix
            remarks = clip(reply.split("=== FILE:")[0].strip(), 6000)
            draft = {**best, **changed}
            problem = (None if tuner and not changed else check(changed)) or check_solver(draft)
            tuned = ""
            seconds = min(TUNE_SECONDS, (LAST_SECONDS if last else LOCAL_SECONDS) - spent)
            if tuner and not problem and seconds > 5:
                began = time.monotonic()
                draft, tuned = tune(draft, tuner, practice, best_results, seconds)
                spent += time.monotonic() - began
                changed = {name: text for name, text in draft.items() if text != best.get(name)}
            compared, report, scores, score, widened = "", None, {}, -1.0, False
            if not problem:
                draft, report, scores, score, compared = try_variants(api, draft, ids, share)
                if score >= FULL and not last:
                    more, extra = widen(api, draft, practice, len(tried))
                    if more:
                        widened = True
                        tried = tried + more
                        ids = [p["id"] for p in tried]
                        report = {**report, "results": report["results"] + extra["results"],
                                  "error": report.get("error") or extra.get("error")}
                        scores = {r["id"]: r["score"] or 0 for r in report["results"]}
                        score = sum(scores.values()) / len(ids)
                entrants.append((score, len(ids), draft))
            explored = ""
            if script and not last and LOCAL_SECONDS - spent > 5:
                began = time.monotonic()
                explored = explore(best if problem else draft, script, practice,
                                   best_results if problem else report["results"],
                                   min(EXPLORE_SECONDS, LOCAL_SECONDS - spent))
                spent += time.monotonic() - began
            details = compared + (f"\nIts notes: {remarks}" if remarks else "") + (
                f"\nIts {TUNE} (run before scoring) printed:\n{tuned}" if tuned else "") + (
                f"\nIts {EXPLORE} printed:\n{explored}" if explored else "")
            if problem:
                if script and not changed and "=== FILE:" in reply:
                    # the note on an earlier attempt still holds
                    history.append(f"{entry} changed no solver file and only ran {EXPLORE}.{details}")
                    continue
                if "=== FILE:" in reply and not changed:
                    problem += " (perhaps it was cut off: keep the reply shorter)"
                history.append(f"{entry} was unusable: {problem}{details}")
                if changed:
                    note = (f"\n\nThe reply of attempt {attempt} was unusable: {problem}\nIts files, to repair:\n"
                            + clip(show(changed), 40000))
                continue
            gained = [i for i in ids if i in best_scores and scores.get(i, 0) > best_scores[i]]
            lost = [i for i in ids if i in best_scores and scores.get(i, 0) < best_scores[i]]
            # Of equals the later one is kept: it was written with more evidence.
            # A widened draft had the full score on the puzzles that the best one was tried on.
            if score >= best_score or widened:
                against = ""
                if best_scores and (gained or lost):
                    against = (f" Against the best draft before it, it did better on {json.dumps(gained)} and worse on "
                               f"{json.dumps(lost)}.")
                best, best_score, best_scores, best_results, note = draft, score, scores, report["results"], ""
                best_tuner = tuner or best_tuner
                history.append(f"{entry} scored {score:.3f} and was the best at that point.{against}{details}")
                standing = (f"\n\nTHE BEST DRAFT SO FAR (attempt {attempt}) scored {score:.3f} out of 1 on {len(ids)} "
                            f"practice puzzles. {REVIEW_IT if score >= FULL else IMPROVE_IT}\nThe draft:\n" + show(draft))
                runs = {}
                if not last:
                    began = time.monotonic()
                    runs = diagnose(draft, tried, scores, LOCAL_SECONDS - spent)
                    spent += time.monotonic() - began
                standing += "\n" + describe(report, tried, scores, runs, shown)
            else:
                history.append(f"{entry} scored {score:.3f}, worse than the best, and was dropped.{details}")
                note = (f"\n\nATTEMPT {attempt} was dropped with {score:.3f}. Against the best draft it did better on "
                        f"{json.dumps(gained)} and worse on {json.dumps(lost)}. "
                        f"First error: {clip(str(report.get('error')), 3000)}\n"
                        + side_by_side(gained, lost, tried, best_results, report["results"])
                        + "Find out why it lost these before you reuse its ideas. "
                        "Keep what helped, drop what hurt, or take another way. The files it changed:\n"
                        + clip(show(changed), 40000))
        except Exception as exc:  # never lose the best draft
            history.append(f"{entry} could not be fully evaluated: {exc!r}")
            note = ""  # it described an earlier attempt
    if best_score < FULL:
        best = playoff(api, entrants, practice, len(tried), best)
    return best


def rewrite(files, record, api):
    budget = {"calls": 4, "trials": 400, **(record.get("budget") or {})}
    request = "\n".join([IMPROVER % budget, "\nTHE PROGRAM", show(files), "\nITS LAST JOB",
                         clip(json.dumps(record, default=str), 20000)])
    good, feedback = None, ""
    for _ in range(3):
        if api.calls_left <= 0:
            break
        try:
            reply = api.ask(request + feedback) or ""
        except Exception:  # never lose a draft that works
            break
        if not reply.strip():
            continue  # nothing came back: ask the same again
        if good and "=== FILE:" not in reply:
            break  # nothing left to fix
        changed = parse_files(reply)
        draft = {**files, **(good or {}), **changed}
        problem = check(changed) or check_improver(draft)
        if problem is None:
            good = draft
            feedback = ("\n\nYOUR DRAFT\n" + show(draft) + "\nIt ran without errors on a toy world. Look it over for "
                        "mistakes and weak spots, and write the final version. Files you leave out stay as they are in "
                        "this draft. If there is nothing worth changing, reply without any files.")
        else:
            feedback = f"\n\nYour last reply was unusable: {problem}"
            if changed:
                feedback += "\nIts files, to repair:\n" + show(changed)
            if good:
                feedback += "\nThe files before it, which work:\n" + show(good)
    return good or files


def try_variants(api, draft, ids, share):
    """Try the draft, or each of its variants while the share of try-outs lasts.

    Returns the best one's files, report, scores and mean score, and a text comparing the variants."""
    source = draft["solve.py"]
    line = VARIANT_LINE.search(source)
    options = [(0, draft)]
    if line:
        first, count = int(line.group(1)), min(int(line.group(2)), 20)
        options = [(n, {**draft, "solve.py": f"{source[:line.start()]}VARIANT = {n}  # of {count}{source[line.end():]}"})
                   for n in [first] + [n for n in range(count) if n != first]]
    outcomes = []
    for n, candidate in options[:share]:
        if outcomes and api.trials_left < len(ids):
            break
        try:
            report = api.try_out(candidate, ids)
            scores = {r["id"]: r["score"] or 0 for r in report["results"]}
        except Exception:
            if outcomes:
                break
            raise
        score = sum(scores.values()) / max(1, len(ids))
        outcomes.append((n, candidate, report, scores, score))
        if score >= FULL:
            break
    n, candidate, report, scores, score = max(outcomes, key=lambda o: o[4])  # the first of equals
    text = ""
    if len(outcomes) > 1:
        text = "\nIts variants scored " + ", ".join(f"VARIANT {o[0]}: {o[4]:.3f}" for o in outcomes)
        text += f". VARIANT {n} was kept."
        differ = [i for i in ids if len({round(o[3].get(i, 0), 4) for o in outcomes}) > 1]
        if differ:
            table = {i: [round(o[3].get(i, 0), 2) for o in outcomes] for i in differ}
            text += " Puzzles on which they differ, scores in the same order: " + clip(json.dumps(table), 3000)
            ideal = sum(max(o[3].get(i, 0) for o in outcomes) for i in ids) / max(1, len(ids))
            if ideal > score + 0.001:
                text += (f" The best variant for each puzzle would give {ideal:.3f}: look for the rule behind it, or a "
                         "way to tell from the puzzle or the candidate answers which one to trust.")
        else:
            text += " They scored the same on every puzzle, so practice does not decide between them."
    return candidate, report, scores, score, text


def side_by_side(gained, lost, tried, old, new):
    """Show what the best draft and a dropped one answered where their scores differ."""
    before = {r["id"]: r for r in old}
    after = {r["id"]: r for r in new}
    parts = []
    for title, moved in (("worse", lost), ("better", gained)):
        for p in [p for p in tried if p["id"] in moved][:COMPARED]:
            i = p["id"]
            lines = [f"--- {i}, on which it did {title}", f"answer: {clip(json.dumps(p['answer']), 600)}"]
            for who, found in (("the best draft", before.get(i, {})), ("the dropped one", after.get(i, {}))):
                said = clip(json.dumps(found.get("submitted"), default=str), 600)
                lines.append(f"{who} said ({found.get('score') or 0:.2f}): {said}")
            parts.append("\n".join(lines))
    return "\n".join(parts) + "\n" if parts else ""


def widen(api, draft, practice, start):
    """Try a draft with the full score on practice puzzles not used so far.

    Leaves enough try-outs to run the next one or two drafts on all of them. Returns the puzzles and the report."""
    later = max(1, min(2, api.calls_left))
    room = (api.trials_left - later * start) // (later + 1)
    more = practice[start:start + room] if room > 0 else []
    if not more:
        return [], None
    try:
        report = api.try_out(draft, [p["id"] for p in more])
        return (more, report) if report["results"] else ([], None)
    except Exception:
        return [], None


def playoff(api, entrants, practice, start, best):
    """Compare the two best drafts on practice puzzles not used so far, if there are enough; return the winner."""
    try:
        rivals = []
        # the later one of equals first, as in improve()
        for score, count, draft in sorted(reversed(entrants), key=lambda e: -e[0]):
            if count == start and all(draft != other for _, other in rivals):
                rivals.append((score, draft))
        rivals = rivals[:2]
        more = [p["id"] for p in practice[start:start + api.trials_left // 2]]
        if len(rivals) < 2 or len(more) < PLAYOFF:
            return best
        totals = []
        for score, draft in rivals:
            report = api.try_out(draft, more)
            totals.append(score * start + sum(r["score"] or 0 for r in report["results"]))
        return rivals[1][1] if totals[1] > totals[0] else rivals[0][1]
    except Exception:
        return best


def build_request(files, world, practice):
    """The part of the request that stays the same, and the ids of the puzzles printed in it."""
    shown, blocks, room = set(), [], SHOWN_CHARS
    for p in practice:
        block = show_puzzle(p)
        if blocks and len(block) > room:
            continue
        blocks.append(block)
        shown.add(p["id"])
        room -= len(block)
    parts = [SOLVER, "\nTHE WORLD\n" + world, "\nTHE FILES AT THE START", show(files),
             f"\nPRACTICE PUZZLES, {len(blocks)} of {len(practice)}. The full list goes through five levels of "
             "difficulty in turn, easiest first."]
    return "\n".join(parts + blocks), shown


def show_puzzle(p):
    return (f"--- {p['id']}\npuzzle: {clip(json.dumps(p['puzzle']), 12000)}\n"
            f"answer: {clip(json.dumps(p['answer']), 6000)}")


def describe(report, tried, scores, runs, shown):
    parts = []
    if report.get("error"):
        parts.append(f"First error: {clip(str(report['error']), 3000)}")
    if report.get("log"):
        parts.append(f"It printed: {clip(str(report['log']), 3000)}")
    levels = []
    for level in range(5):
        own = [scores.get(p["id"], 0) for p in tried[level::5]]
        if own:
            levels.append(f"{sum(own) / len(own):.2f}")
    parts.append("Mean score per level, easiest first: " + ", ".join(levels))
    values = [scores.get(p["id"], 0) for p in tried]
    whole, zero = sum(v >= FULL for v in values), sum(v <= 0 for v in values)
    parts.append(f"{whole} puzzles got the full score, {len(values) - whole - zero} a part of it, {zero} nothing.")
    seen = [scores.get(p["id"], 0) for p in tried if p["id"] in shown]
    unseen = [scores.get(p["id"], 0) for p in tried if p["id"] not in shown]
    if seen and unseen:
        parts.append(f"Mean score on the {len(seen)} puzzles printed above: {sum(seen) / len(seen):.3f}, on the "
                     f"{len(unseen)} others: {sum(unseen) / len(unseen):.3f} (much lower would mean that it fits the "
                     "printed ones too closely, or that the others are larger)")
    parts.append("Score per puzzle: " + json.dumps({i: round(s, 2) for i, s in scores.items()}))
    timed = []
    for i, text in runs.items():
        used = re.search(r"processor time: ([\d.]+ s)", text)
        if scores.get(i, 0) >= FULL:
            timed.append(f"{i}: {used.group(1) if used else 'stopped'}")
    if timed:
        parts.append("Processor time on some hard puzzles it solved: " + ", ".join(timed))
    said = {r["id"]: r.get("submitted") for r in report["results"]}
    failed = [p for p in tried if scores.get(p["id"], 0) < FULL]
    if failed:
        parts.append("Puzzles without the full score:")
    room, omitted = FAILED_CHARS, []
    for p in failed:
        i = p["id"]
        head = f"--- {i} (printed above)\nanswer: {clip(json.dumps(p['answer']), 3000)}" if i in shown else show_puzzle(p)
        block = (f"{head}\nthe draft said: {clip(json.dumps(said.get(i), default=str), 3000)}\n"
                 f"score: {scores.get(i, 0):.2f}")
        if i in runs:
            block += f"\nwhen run again: {runs[i]}"
        if len(block) > room:  # a shorter one may still fit
            omitted.append(i)
            continue
        parts.append(block)
        room -= len(block)
    if omitted:
        parts.append("(left out for lack of room: " + ", ".join(map(str, omitted)) + ")")
    return "\n".join(parts)


def diagnose(draft, tried, scores, seconds):
    """Run failed puzzles and a few solved ones here, to see each one's error, printed text and processor time."""
    failed = [p for p in tried if scores.get(p["id"], 0) < FULL][:DIAGNOSED]
    solved = [p for p in tried[4::5] if scores.get(p["id"], 0) >= FULL][:TIMED]
    if seconds <= 0:
        return {}
    deadline = time.monotonic() + min(seconds, 60)
    folder = tempfile.mkdtemp()
    try:
        write_files(folder, {**draft, "run_one_puzzle.py": RUNNER})

        def one(job):
            n, p = job
            if time.monotonic() > deadline:
                return None
            name = f"puzzle_{n}.json"
            write_files(folder, {name: json.dumps(p["puzzle"])})
            text, _ = run([sys.executable, "run_one_puzzle.py", name], folder, 10)
            if "processor time:" not in text:
                text += "\nstopped: over the time limit, or crashed"
            return p["id"], clip(text.strip(), 900)

        with ThreadPoolExecutor(2) as pool:
            return dict(r for r in pool.map(one, enumerate(failed + solved)) if r)
    except Exception:
        return {}
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def explore(solver, script, practice, results, seconds):
    folder = tempfile.mkdtemp()
    try:
        write_files(folder, {**solver, EXPLORE: script, "practice.json": json.dumps(practice),
                             "results.json": json.dumps(results, default=str)})
        text, finished = run([sys.executable, "-u", EXPLORE], folder, seconds)
        return clip(text.strip(), EXPLORE_CHARS) + ("" if finished else "\n(stopped at the time limit)")
    except Exception as exc:
        return f"(could not be run: {exc!r})"
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def tune(draft, script, practice, results, seconds):
    """Let the draft's tuning script rewrite the draft's files. Returns the files to score and what it printed."""
    folder = tempfile.mkdtemp()
    try:
        write_files(folder, {**draft, TUNE: script, "practice.json": json.dumps(practice),
                             "results.json": json.dumps(results, default=str)})
        text, finished = run([sys.executable, "-u", TUNE], folder, seconds)
        text = clip(text.strip(), TUNE_CHARS) or "(nothing)"
        if not finished:
            text += "\n(stopped at the time limit)"
        tuned = {}
        for name in draft:
            with open(os.path.join(folder, name), encoding="utf-8") as f:
                tuned[name] = f.read()
        problem = check(tuned) or check_solver(tuned)
        if problem:
            return draft, f"{text}\n(what it wrote was not used: {problem})"
        rewritten = [name for name in draft if tuned[name] != draft[name]]
        return tuned, f"{text}\n(files it rewrote: {', '.join(rewritten) or 'none'})"
    except Exception as exc:
        return draft, f"(could not be used: {exc!r})"
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def run(command, folder, seconds):
    """Run a command; return what it printed (start and end if long) and whether it finished in time."""
    with tempfile.TemporaryFile() as out:
        process = subprocess.Popen(command, cwd=folder, stdin=subprocess.DEVNULL, stdout=out,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        finished = True
        try:
            process.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            finished = False
        try:
            os.killpg(process.pid, signal.SIGKILL)  # also whatever it started
        except OSError:
            pass
        process.wait()
        size = out.seek(0, 2)
        out.seek(0)
        data = out.read(20000)
        if size > 40000:
            out.seek(size - 20000)
            data += b"\n...\n"
        data += out.read(20000)
    return data.decode("utf-8", "replace"), finished


def write_files(folder, files):
    for name, text in files.items():
        with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
            f.write(text)


def clip(text, limit):
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]} ...[{len(text) - 2 * half} characters left out]... {text[-half:]}"


def show(files):
    return "\n".join(f"=== FILE: {name} ===\n{text}\n{END}" for name, text in sorted(files.items()))


def parse_files(reply):
    reply = reply.replace("\r\n", "\n")
    files, rest = {}, 0
    for found in re.finditer(r"^=== FILE: (\S+) ===[ \t]*\n(.*?)^" + END, reply, flags=re.S | re.M):
        files[found.group(1)] = unfence(found.group(2))
        rest = found.end()
    # a last file without its end line still counts if it compiles
    tail = re.search(r"^=== FILE: (\S+) ===[ \t]*\n(.*)\Z", reply[rest:], flags=re.S | re.M)
    if tail and tail.group(1) not in files:
        text = unfence(tail.group(2))
        if text.strip() and check({tail.group(1): text}) is None:
            files[tail.group(1)] = text
    return files


def unfence(text):
    fenced = re.fullmatch(r"\s*```\w*\n(.*?)^```\s*", text, flags=re.S | re.M)
    return fenced.group(1) if fenced else text


def check(changed):
    if not changed:
        return "no files found in the required form"
    for name, text in changed.items():
        if not re.fullmatch(r"\w+\.py", name):
            return f"{name} is not an allowed file name"
        try:
            compile(text, name, "exec")
        except (SyntaxError, ValueError) as exc:
            return f"{name} does not compile: {exc}"
    return None


def check_size(files):
    if len(files) > 10:
        return "more than 10 files"
    if sum(len(text.encode("utf-8", "replace")) for text in files.values()) > 100_000:
        return "more than 100 KB in all"
    return None


def check_solver(files):
    if not re.search(r"\bsolve\b", files.get("solve.py", "")):
        return "solve.py does not define solve(puzzle)"
    return check_size(files)


def check_improver(files):
    """Run the improver on a toy world with canned replies; return what is wrong with it, or None."""
    if any(not name.startswith("improve") for name in files):
        return 'a file name does not start with "improve"'
    problem = check_size(files)
    if problem:
        return problem
    folder = tempfile.mkdtemp()
    try:
        write_files(folder, {**files, "smoke_test.py": SMOKE})
        text, finished = run([sys.executable, "smoke_test.py"], folder, 150)
    except Exception as exc:
        return f"it could not be run on a toy world: {exc!r}"
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    if not finished:
        return "it took more than 150 seconds on a toy world with canned replies"
    if "SMOKE TEST PASSED" not in text:
        return "it failed on a toy world with canned replies:\n" + clip(text.strip(), 4000)
    return None
