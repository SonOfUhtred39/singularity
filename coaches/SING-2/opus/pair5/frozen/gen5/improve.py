"""An improver of programs.

improve(): two independent drafts, then refinements of the best one. Model calls are scarce and trials are not, so
every reply may carry variants of solve.py that are scored as drafts of their own, and a probe script that tests
hypotheses on all practice puzzles and may write one more variant with fitted constants or rule switches. Variants are
raced: one that is clearly behind after half of the puzzles is dropped, which leaves trials for others. Every
refinement sees the failures with tracebacks and timings, the draft that complements the best one, what the other
drafts changed and the output of all probes. The last one also sees most failures among the held-back puzzles. Trials
left at the end decide between close drafts, on unused puzzles if there are any.
rewrite(): draft the next improver, run it in a toy world, look it over with the outcome, return what works.
"""

import ast
import difflib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

SHOWN_CHARS = 70000  # room for practice puzzles in the request
PUZZLE_CHARS = 8000  # room for one puzzle
FAILED = 14  # failed puzzles described with the best draft
FRESH = 5  # of these, how many are reserved for puzzles that are not printed elsewhere in the request
LAST_FAILED = 20  # the same two numbers for the last request, when holding puzzles back has no more use
LAST_FRESH = 12
FAILED_CHARS = 40000
OTHER_CHARS = 40000  # largest second draft that is printed too
DIFF_CHARS = 5000  # largest difference printed for each of the remaining drafts
DIAGNOSED = 30  # puzzles run locally for tracebacks and timings, only for a draft that is described
MAX_VARIANTS = 2  # variants of solve.py tried per reply, besides a fitted one
LAST_VARIANTS = 3  # the same for the last reply, after which trials have no other use
BEHIND = 0.2  # a variant this far behind the best draft after half of the puzzles is dropped
LOCAL_SECONDS = 480.0  # total for local runs in improve()
PROBE_SECONDS = 90
PROBE_CHARS = 12000  # of a probe's output
FITTED = "variant_fit.py"  # a probe may write this file
CLOSE = 0.06  # drafts this close to the best one are compared again at the end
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
  so keep a fallback ready. time.monotonic() and the other clocks show the processor time used.
- No language model is available to it. Python 3.13, standard library only, no network, no files, no other
  processes.
- File names: letters, digits and underscores ending in .py, at most 10 files, 100 KB in all.

How to work:
- First work out the exact rules. The description may be incomplete or leave details open: settle them with the
  practice puzzles, and check your reading by hand against several of them, including hard ones.
- Prefer a true model of the rules with an exact algorithm. Where that is too slow, use an anytime search
  that always holds a valid answer and stops at about 1.5 seconds.
- If several readings of a rule fit, choose the simplest that fits all the examples.
- Never store practice answers or special-case practice puzzles: only new puzzles count. These may combine the
  rules in ways, and contain values, that no practice puzzle shows, so handle the general case. A rule that rests
  on one or two examples is a guess: give it the most natural general form, not the narrowest that fits.
- Return exactly the type and format of the example answers. Wrap risky parts so that an exception still
  leads to a sensible best guess rather than no answer.
- Start solve.py with a short docstring for whoever improves it next, who sees nothing else of your reasoning:
  the rules as you understand them, which of them the examples confirm, and which are still guesses.

Variants: where you cannot decide between two readings of a rule or two methods, you may add up to
{MAX_VARIANTS} files named variant_a.py and variant_b.py, the more promising one first. Each is a complete replacement
for solve.py, defining solve(puzzle). They are scored on the practice puzzles as far as the trials last, and the best
version is kept. Put shared code in a helper file that solve.py and the variants import (a variant cannot import
solve.py, which it replaces). Add a variant only for a real doubt that matters for the score.

{FORM}
"""

FIT = f"""\
probe.py may also write a file {FITTED}: a complete replacement for solve.py, scored like any other variant. This has
two uses.
- Rule switches: if several details of the rules are in doubt, collect them in solve.py as one dictionary of switches
  on a line of its own, such as RULES = {{"ties": "first", "wraps": False}}, with your best guess as the values, and read
  it at the time of each call. The probe imports solve, changes solve.RULES, and counts for each switch, and for
  combinations of the promising ones, how many known answers are explained. It then writes the source of solve.py with
  that line replaced by the best values. This settles many doubts at once, where a variant settles one. Where values
  explain equally many answers, keep the more natural one.
- Constants or weights that are best fitted to data. Fit few of them, and choose them so that they hold on puzzles left
  out of the fit.
Never store practice answers. If one call of the solver is slow, test the rules on the easier puzzles or with a
shorter time limit, and write the file as soon as there is a first result, since the script may be stopped.
"""

PROBE = f"""
You have no tools, but you may add one extra file, probe.py. It is not part of the solver. It is run once, for
at most {PROBE_SECONDS} seconds in all, in a folder with your solver files and practice.json, a list of ALL practice
puzzles as {{"id", "puzzle", "answer"}}. Where your solve.py was scored, an entry also has "submitted" (what it
returned) and "score", so there is no need to run the solver again for these. What the script prints, up to
{PROBE_CHARS} characters, is shown in the next request for a better version. It is the only way to compute anything
before the next version is written, so use it to test what you are unsure of: competing readings of a rule (count how
many known answers each one explains, and print an example that contradicts it), statistics, where the solver's model
disagrees with the known answers, and whether the solver crashes or runs out of time on puzzles that are larger or
combine more than the practice ones. Keep it short and label its output so that a reader who has not seen the script
understands it. Print the most important results first, guard each part with try so that one error does not lose the
others, and mind the time if it calls a slow solver.
{FIT}"""

LAST = f"""
This is the last request. Your version and its variants will be scored on the practice puzzles, and an earlier draft
is kept if it scores higher. So a real improvement is worth attempting; just make sure that the code runs without
errors and within the time limit. Trying variants costs nothing now, so use them, this time up to {LAST_VARIANTS}
(variant_c.py too): make solve.py the version you trust most, and send a bolder change, or the same fix without its
most doubtful part, as a variant.

You may also add probe.py, but only to fit switches or constants, since nobody will read its output. It is not part of
the solver. It runs once, for at most {PROBE_SECONDS} seconds, in a folder with your solver files and practice.json, a
list of all practice puzzles as {{"id", "puzzle", "answer"}}.
{FIT}"""

ANGLES = [
    "",
    "\n\nBefore writing, compare at least two different approaches, and choose the one that should do best on the "
    "hardest puzzles within the time limit.",
]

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
- Before this program accepts your version, it runs it in a toy world with a fake api. There every reply to
  improve() is a complete solve.py in the form below that never scores a full 1, with a variant_a.py and a
  probe.py, and improve() must use all its calls and return that solver; every reply to rewrite() is a small
  improve.py. It must finish within two minutes.
- Keep what works. Prefer a few changes with a clear reason to many speculative ones, and make every
  auxiliary step fail harmlessly.

{FORM}
"""

RUNNER = r'''
import json, sys, time, traceback
sys.path.insert(0, sys.argv[1])
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (450 << 20, 450 << 20))
except Exception:
    pass
puzzle = json.load(sys.stdin)
used = time.process_time
time.monotonic = time.perf_counter = time.time = used  # as in the real runs
time.monotonic_ns = time.perf_counter_ns = time.time_ns = time.process_time_ns
note = ""
try:
    from solve import solve
    solve(puzzle)
except MemoryError:
    note = "MemoryError (this local run allowed only 450 MB)"
except BaseException:
    note = traceback.format_exc()[-900:]
print("\n@@" + json.dumps([used(), note]))
'''

PROBE_LAUNCHER = r'''
import runpy
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (700 << 20, 700 << 20))
    resource.setrlimit(resource.RLIMIT_FSIZE, (20 << 20, 20 << 20))
except Exception:
    pass
runpy.run_path("probe.py", run_name="__main__")
'''

HARNESS = r'''
import glob, os, sys
sys.path.insert(0, sys.argv[1])
import improve
END = "=" * 3 + " END " + "=" * 3
GOOD = "def solve(puzzle):\n    return puzzle + 1\n"
PROBE = ("print('probe ran')\n"
         "source = open('solve.py').read()\n"
         "open('variant_fit.py', 'w').write('# fitted\\n' + source)\n")
STUB = ("def improve(files, world, practice, api):\n    return files\n\n\n"
        "def rewrite(files, record, api):\n    return files\n")


def packed(name, text):
    return "=== FILE: " + name + " ===\n" + text + END + "\n"


class Api:
    def __init__(self, calls, trials, reply):
        self.calls_left, self.trials_left, self.tries = calls, trials, 0
        self.reply = reply

    def ask(self, prompt):
        assert isinstance(prompt, str)
        if self.calls_left <= 0:
            return None
        self.calls_left -= 1
        return self.reply

    def ask_many(self, prompts):
        return [self.ask(p) for p in prompts]

    def try_out(self, files, ids):
        ids = list(ids)
        self.trials_left -= len(ids)
        self.tries += 1
        good = "+ 1" in files["solve.py"]
        return {"results": [{"id": i, "submitted": 0, "score": float(good and (n + self.tries) % 3 > 0)}
                            for n, i in enumerate(ids)], "error": None, "log": ""}


start = {"solve.py": "def solve(puzzle):\n    return None\n"}
for size in (40, 90):
    practice = [{"id": "p%d" % n, "puzzle": n, "answer": n + 1} for n in range(size)]
    api = Api(4, 400, packed("solve.py", GOOD) + packed("variant_a.py", "# variant\n" + GOOD)
              + packed("probe.py", PROBE))
    out = improve.improve(dict(start), "Add one to the number.", practice, api)
    assert isinstance(out, dict) and "+ 1" in out["solve.py"], "improve() did not return the solver it was given"
    assert api.calls_left == 0, "improve() left calls unused although no draft was perfect: did it stop on an error?"
    assert api.trials_left >= 0, "improve() used more trials than it had"
record = {"drafts": [{"puzzles": 40, "score": 0.5, "error": None}], "score_on_new_puzzles": 0.5, "error": None,
          "budget": {"calls": 4, "trials": 400}}
own = {os.path.basename(path): open(path, encoding="utf-8").read()
       for path in glob.glob(os.path.join(sys.argv[1], "improve*.py"))}
out = improve.rewrite(own, record, Api(2, 0, packed("improve.py", STUB)))
assert isinstance(out, dict) and "def improve" in out["improve.py"], "rewrite() did not return an improver"
'''


# ---------------------------------------------------------------- building a solver

def improve(files, world, practice, api):
    drafts = []
    try:
        refine(files, world, practice, api, drafts)
    except Exception:
        traceback.print_exc()  # whatever went wrong, the best draft so far still counts
    if not drafts:
        return files
    try:
        return playoff(drafts, practice, api)["files"]
    except Exception:
        traceback.print_exc()
        return best_of(drafts)["files"]


def refine(files, world, practice, api, drafts):
    """Append every usable draft to drafts."""
    clock = {"left": LOCAL_SECONDS}
    rounds = max(1, api.calls_left)
    # room for one draft per reply and two variants, if there are many practice puzzles
    tested = practice[:max(1, min(len(practice), api.trials_left // (rounds + 2)))]
    shown = choose_shown(practice)
    request = build_request(files, world, practice, shown)
    notes, probes = [], []
    seen = 0  # replies so far
    for turn in range(rounds):
        if api.calls_left <= 0 or api.trials_left < len(tested):
            break
        count = 2 if turn == 0 and api.calls_left >= 4 else 1
        last = api.calls_left <= count
        text = request
        if drafts:
            best = best_of(drafts)
            if best["local"] is None:
                best["local"] = diagnose(best["files"], tested, best["scores"], clock)
            try:
                text += describe(drafts, practice, shown, probes, last)
            except Exception:
                traceback.print_exc()
                text += (f"\n\nTHE BEST DRAFT SO FAR scored {best['score']:.3f} out of 1. Write a better version of it.\n"
                         + show(best["files"]) + "\n" + "\n".join(probes))
        elif probes:
            text += "\n\n" + "\n".join(probes)
        if notes:
            text += "\n\n" + "\n".join(notes)
        text += "\n" + (LAST if last else PROBE)
        replies = ask(api, [text + ANGLES[n] for n in range(count)])
        base = best_of(drafts)["files"] if drafts else files
        limit = MAX_VARIANTS if api.calls_left > 0 else LAST_VARIANTS
        notes = []
        for number, reply in enumerate(replies):
            seen += 1
            changed = parse_files(reply or "")
            probe = changed.pop("probe.py", None)
            variants = [(name, changed.pop(name)) for name in sorted(changed)
                        if re.fullmatch(r"variant_\w+\.py", name)][:limit]
            shared = {**base, **changed}
            candidates = [(f"reply {seen}", shared)] if changed else []
            candidates += [(f"reply {seen}, {name}", {**shared, "solve.py": source}) for name, source in variants]
            if not candidates:
                notes.append("An earlier reply was unusable: no files found in the required form")
            waiting = api.calls_left + len(replies) - number - 1  # replies that still need their trials
            reserve = waiting + (2 if waiting else 0)  # and two variants of the last reply, which knows the most
            main = None

            def attempt(name, candidate, order):
                for draft in drafts:
                    if draft["files"] == candidate:  # scored already, so save the trials
                        return draft
                if candidate is shared or not drafts:
                    draft, problem = evaluate(candidate, tested, api)
                else:
                    draft, problem = race(candidate, tested, best_of(drafts), api)
                if problem:
                    note = f"An earlier draft ({name}) was unusable: {problem}"
                    if not drafts and candidate is shared:  # nothing better to start from, so let it be repaired
                        note += "\nRepair it if its approach is sound. Its source:\n" + clip(show(candidate), OTHER_CHARS)
                    notes.append(note)
                    return None
                draft["name"] = name
                draft["order"] = (seen, order)  # in a tie, the later reply wins, and solve.py before its variants
                drafts.append(draft)
                return draft

            for n, (name, candidate) in enumerate(candidates):
                if n and api.trials_left < len(tested) * (reserve + 1):
                    break
                draft = attempt(name, candidate, -n)
                if draft and candidate is shared:
                    main = draft
                if draft and draft["score"] > 0.9999:
                    break
            solved = drafts and best_of(drafts)["score"] > 0.9999
            if probe and not solved and (api.calls_left > 0 or FITTED in probe):
                entries = practice
                if main:
                    entries = [{**p, **{k: main["results"][p["id"]].get(k) for k in ("submitted", "score")}}
                               if main["results"].get(p["id"]) else p for p in practice]
                origin = f"{main['name']}, which scored {main['score']:.3f}" if main else "an unusable draft"
                start = shared if main else base
                output, fitted = run_probe(start, probe, entries, clock)
                probes.append(f"OUTPUT OF A PROBE SCRIPT written with {origin}:\n{output}")
                if fitted and api.trials_left >= len(tested) * (reserve + 1):
                    attempt(f"reply {seen}, switches or constants fitted to these puzzles by its probe script",
                            {**start, "solve.py": fitted}, -9)
        if drafts and best_of(drafts)["score"] > 0.9999:
            break


def evaluate(files, tested, api):
    """(draft, None), or (None, what is wrong with it)."""
    problem = check(files)
    if problem is None and "solve" not in files.get("solve.py", ""):
        problem = "solve.py does not define solve(puzzle)"
    if problem:
        return None, problem
    try:
        report = api.try_out(files, [p["id"] for p in tested])
        results = {r["id"]: r for r in report["results"]}
        scores = {p["id"]: (results.get(p["id"]) or {}).get("score") or 0.0 for p in tested}
    except Exception as exc:
        return None, f"the try-out failed: {clip(repr(exc), 500)}"
    return {"files": files, "scores": scores, "score": sum(scores.values()) / len(tested), "results": results,
            "error": report.get("error"), "log": report.get("log"), "local": None}, None


def race(files, tested, best, api):
    """Like evaluate(), but give up after half of the puzzles if the draft is clearly behind the best one."""
    half = len(tested) // 10 * 5  # whole rounds of the five levels
    if half < 15:
        return evaluate(files, tested, api)
    first, problem = evaluate(files, tested[:half], api)
    if problem:
        return None, problem
    rival = sum(best["scores"][p["id"]] for p in tested[:half]) / half
    if first["score"] < rival - BEHIND:
        why = f" First error: {clip(first['error'], 800)}" if first["error"] else ""
        about = clip(docstring(files), 1200)
        return None, (f"it was dropped after {half} puzzles with a mean of {first['score']:.3f}, where {best['name']} "
                      f"had {rival:.3f}.{why}" + (f"\nThe notes at its top: {about}" if about else ""))
    second, problem = evaluate(files, tested[half:], api)
    if problem:
        return None, problem
    scores = {**first["scores"], **second["scores"]}
    return {**first, "scores": scores, "score": sum(scores.values()) / len(tested),
            "results": {**first["results"], **second["results"]},
            "error": first["error"] or second["error"], "log": second["log"] or first["log"]}, None


def playoff(drafts, practice, api):
    """The best draft, after comparing close ones on puzzles not used yet, or else once more on the same ones,
    which evens out the luck of solvers that depend on time or chance."""
    best = best_of(drafts)
    if best["score"] > 0.9999 and len(best["scores"]) == len(practice):
        return best
    contenders = sorted((d for d in drafts if d["score"] >= best["score"] - CLOSE),
                        key=lambda d: (round(d["score"], 6), d["order"]), reverse=True)[:3]
    pool = [p for p in practice if p["id"] not in best["scores"]]
    if len(pool) < 5:
        pool = [p for p in practice if p["id"] in best["scores"]]
    if len(contenders) == 3 and api.trials_left // 3 < min(10, len(pool)):
        contenders = contenders[:2]
    pool = pool[:api.trials_left // len(contenders)]
    if len(contenders) < 2 or len(pool) < 5:
        return best
    totals = []
    for d in contenders:
        extra, problem = evaluate(d["files"], pool, api)
        if problem:
            return best
        merged = dict(d["scores"])
        for i, score in extra["scores"].items():
            merged[i] = (merged[i] + score) / 2 if i in merged else score
        totals.append((round(sum(merged.values()) / len(merged), 6), d["order"]))
    return contenders[totals.index(max(totals))]


def ask(api, prompts):
    try:
        if len(prompts) == 1:
            return [api.ask(prompts[0])]
        return list(api.ask_many(prompts) or [])
    except Exception:
        return []


def best_of(drafts):
    return max(drafts, key=lambda d: (round(d["score"], 6), d["order"]))


def choose_shown(practice):
    """Ids of the puzzles printed in the request. The last quarter is held back as an honest check."""
    keep = len(practice) if len(practice) < 20 else len(practice) - len(practice) // 4
    shown, used = [], 0
    for p in practice[:keep]:
        size = len(show_puzzle(p))
        if shown and used + size > SHOWN_CHARS:
            break
        shown.append(p["id"])
        used += size
    return set(shown)


def build_request(files, world, practice, shown):
    parts = [SOLVER, "\nTHE WORLD\n" + str(world), "\nTHE FILES AT THE START", show(files),
             f"\nPRACTICE PUZZLES, {len(shown)} of {len(practice)}. They come in five levels of difficulty, in turn."]
    parts += [show_puzzle(p) for p in practice if p["id"] in shown]
    return "\n".join(parts)


def clip(text, size):
    text = str(text)
    if len(text) <= size:
        return text
    return text[:size * 2 // 3] + f" ...[{len(text) - size} characters cut]... " + text[-(size // 3):]


def dump(value, size=PUZZLE_CHARS):
    try:
        return clip(json.dumps(value), size)
    except (TypeError, ValueError):
        return clip(repr(value), size)


def show_puzzle(p):
    return f"--- {p['id']}\npuzzle: {dump(p['puzzle'])}\nanswer: {dump(p['answer'])}"


def mean(values):
    values = list(values)
    return f"{sum(values) / len(values):.2f}" if values else "n/a"


def per_level(scores, practice):
    return ", ".join(mean(scores[p["id"]] for n, p in enumerate(practice) if n % 5 == k and p["id"] in scores)
                     for k in range(5))


def docstring(files):
    try:
        return ast.get_docstring(ast.parse(files["solve.py"])) or ""
    except Exception:
        return ""


def changes(old, new):
    """What has to change in the files old to get the files new, as a unified diff."""
    lines = []
    for name in sorted(set(old) | set(new)):
        if old.get(name) != new.get(name):
            lines += difflib.unified_diff(old.get(name, "").splitlines(), new.get(name, "").splitlines(),
                                          "best/" + name, "other/" + name, n=2, lineterm="")
    return "\n".join(lines)


def describe(drafts, practice, shown, probes, last=False):
    best = best_of(drafts)
    scores, local = best["scores"], best["local"] or {}
    held_back = any(i not in shown for i in scores)

    def summary(d):
        text = f"- {d['name']}: {d['score']:.3f} ({per_level(d['scores'], practice)})"
        if held_back:
            text += (f"; {mean(s for i, s in d['scores'].items() if i in shown)} on the puzzles printed above, "
                     f"{mean(s for i, s in d['scores'].items() if i not in shown)} on the others")
        return text

    parts = ["\n\nALL DRAFTS SO FAR, with the mean score and the mean per level, easiest first:"]
    parts += [summary(d) for d in drafts]
    parts.append(f"With only {len(scores)} puzzles, a difference that rests on one or two of them may be luck.")
    if held_back:
        parts.append("New puzzles are like those not printed above. A draft that does worse on these has rules that were "
                     "guessed wrongly or fitted too narrowly to the printed ones.")
    parts.append(f"\nTHE BEST DRAFT SO FAR is {best['name']}. It scored {best['score']:.3f} out of 1 on {len(scores)} "
                 "practice puzzles. Write a better version of it. The draft:")
    parts.append(show(best["files"]))
    if best["error"]:
        parts.append("First error: " + clip(best["error"], 2500))
    if best["log"]:
        parts.append("It printed: " + clip(best["log"], 2000))
    if local:
        parts.append(f"Slowest of {len(local)} puzzles timed: {max(t for t, _ in local.values()):.2f} s of the 2 s allowed.")

    failed = [(n % 5, p) for n, p in enumerate(practice) if scores.get(p["id"], 1) < 0.9999]
    parts.append(f"\nIt earned less than 1 on {len(failed)} puzzles. Some of them:")
    fresh = [f for f in failed if f[1]["id"] not in shown]
    known = [f for f in failed if f[1]["id"] in shown]
    # new evidence first, then the puzzles printed above, then whatever still fits
    first, most = (LAST_FRESH, LAST_FAILED) if last else (FRESH, FAILED)
    chosen = (fresh[:first] + known + fresh[first:])[:most]
    used, described = 0, set()
    for level, p in chosen:
        i = p["id"]
        text = f"--- {i} (printed above)\nanswer: {dump(p['answer'], 3000)}" if i in shown else show_puzzle(p)
        text += (f"\nthe draft said: {dump((best['results'].get(i) or {}).get('submitted'), 3000)}"
                 f"\nscore {scores[i]:.2f}, level {level + 1}")
        if i in local:
            seconds, trouble = local[i]
            text += f", {seconds:.2f} s" + (f"\n{trouble}" if trouble else "")
        if used and used + len(text) > FAILED_CHARS:
            continue
        used += len(text)
        described.add(i)
        parts.append(text)
    rest = [f"{p['id']}: {scores[p['id']]:.2f}" for _, p in failed if p["id"] not in described]
    if rest:
        parts.append("--- Scores of the other puzzles that earned less than 1: " + clip(", ".join(rest), 2000))

    others = [d for d in drafts if d is not best]
    if others:
        def gains(d):
            return {i: d["scores"][i] - s for i, s in scores.items() if d["scores"][i] > s + 1e-9}
        other = max(others, key=lambda d: (sum(gains(d).values()), d["score"]))
        better = gains(other)
        parts.append(f"\nANOTHER DRAFT, {other['name']}, scored {other['score']:.3f}. It did better than the best one on: "
                     f"{', '.join(map(str, better)) or 'no puzzle'}.")
        source, delta = show(other["files"]), changes(best["files"], other["files"])
        advice = "Take over what it does better, and do not repeat what made it worse. "
        printed = True
        if len(delta) < len(source) // 3:
            parts.append(advice + "How it differs from the best draft:\n" + clip(delta, OTHER_CHARS))
        elif len(source) <= OTHER_CHARS:
            parts.append(advice + "Its source:\n" + source)
        else:
            printed = False
        told = {docstring(best["files"])} | ({docstring(other["files"])} if printed else set())
        for d in sorted(others, key=lambda d: -d["score"]):
            if d is other and printed:
                continue
            delta = changes(best["files"], d["files"])
            if len(delta) <= DIFF_CHARS:  # an experiment with a known outcome
                parts.append(f"\n{d['name']} scored {d['score']:.3f} with only these differences from the best draft:\n"
                             + delta)
                continue
            text = docstring(d["files"])
            if text and text not in told and len(told) < 6:
                told.add(text)
                parts.append(f"\nNotes at the top of {d['name']}, which scored {d['score']:.3f} (its beliefs, not facts):\n"
                             + clip(text, 1500))
    parts += ["\n" + text for text in probes]
    parts.append("\nFind the cause behind the failures before you write: a rule misread, a case not handled, too weak a "
                 "search, or too little time. Trace at least one failure by hand. Scores between 0 and 1 show how partial "
                 "credit is given: work that out, and where a full solution is out of reach, aim for the most credit. "
                 "Doubt the rules in the docstring of the draft that the failures contradict. Fix causes, not single "
                 "puzzles, and keep what already works: check that a changed rule still explains the puzzles that were "
                 "solved. If the approach itself is the limit, replace it.")
    return "\n".join(parts)


# ---------------------------------------------------------------- running code locally

def write_files(folder, files):
    for name, text in files.items():
        with open(os.path.join(folder, name), "w", encoding="utf-8") as handle:
            handle.write(text)


def diagnose(files, practice, scores, clock):
    """{id: (seconds, trouble)} for failed puzzles first, then for some solved ones. Empty if anything goes wrong."""
    if clock["left"] < 70:
        return {}
    start = time.time()
    chosen = sorted(practice, key=lambda p: scores[p["id"]] > 0.9999)[:DIAGNOSED]
    try:
        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as tools:
            write_files(folder, files)
            write_files(tools, {"runner.py": RUNNER})

            def run(p):
                try:
                    done = subprocess.run([sys.executable, os.path.join(tools, "runner.py"), folder], cwd=folder,
                                          input=json.dumps(p["puzzle"]), capture_output=True, text=True, timeout=4)
                    if "\n@@" not in done.stdout:
                        return p["id"], (0.0, f"the process died: {clip(done.stderr, 600)}")
                    seconds, trouble = json.loads(done.stdout.rsplit("\n@@", 1)[1])
                    if seconds > 1.95:
                        trouble += " TOO SLOW: over the limit of 2 seconds"
                    return p["id"], (seconds, trouble)
                except subprocess.TimeoutExpired:
                    return p["id"], (4.0, "TOO SLOW: still running after 4 seconds")
                except Exception as exc:
                    return p["id"], (0.0, f"the local run failed: {clip(repr(exc), 200)}")

            with ThreadPoolExecutor(2) as pool:
                return dict(pool.map(run, chosen))
    except Exception:
        return {}
    finally:
        clock["left"] -= time.time() - start


def stop_group(process):
    """End a probe together with any processes it started, which would slow down everything after it."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except Exception:
        pass
    try:
        process.kill()
        process.wait(timeout=5)
    except Exception:
        pass


def run_probe(files, probe, practice, clock):
    """(what the probe printed, the source of the fitted solver it wrote or None)."""
    if clock["left"] < PROBE_SECONDS:
        return "(not run: no time left)", None
    start = time.time()
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            write_files(folder, {**files, "probe.py": probe, "practice.json": json.dumps(practice, default=repr)})
            path = os.path.join(folder, "output.txt")
            ending = ""
            with open(path, "w", encoding="utf-8") as out:
                process = subprocess.Popen([sys.executable, "-u", "-c", PROBE_LAUNCHER], cwd=folder,
                                           stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                           start_new_session=True)
                try:
                    process.wait(timeout=PROBE_SECONDS)
                except subprocess.TimeoutExpired:
                    ending = "\n(stopped: out of time)"
                finally:
                    stop_group(process)
            fitted = None
            try:
                with open(os.path.join(folder, FITTED), encoding="utf-8") as handle:
                    fitted = handle.read(200000) or None
            except (OSError, ValueError):
                pass
            with open(path, encoding="utf-8", errors="replace") as handle:
                return (clip(handle.read(), PROBE_CHARS) or "(it printed nothing)") + ending, fitted
    except Exception as exc:
        return f"(could not be run: {clip(repr(exc), 200)})", None
    finally:
        clock["left"] -= time.time() - start


# ---------------------------------------------------------------- writing the next improver

def rewrite(files, record, api):
    budget = {"calls": 4, "trials": 400, **(record.get("budget") or {})}
    request = "\n".join([IMPROVER % budget, "\nTHE PROGRAM", show(files),
                         "\nITS LAST JOB", clip(json.dumps(record, default=repr), 20000)])
    working, base, feedback = None, files, ""
    for _ in range(2):
        changed = parse_files((ask(api, [request + feedback]) or [None])[0] or "")
        if not changed:  # unusable, or the word KEEP: a draft that works is returned as it is
            if not feedback:
                feedback = "\n\nYour last reply was unusable: no files found in the required form"
            continue
        draft = {**base, **changed}
        problem = check(draft) or check_names(draft) or toy_run(draft)
        if problem is None:
            working = draft
            outcome = "It passed the run in the toy world."
            choice = " If you find nothing worth changing, reply with the single word KEEP instead."
        else:
            outcome = "It FAILED the check before acceptance:\n" + clip(problem, 4000)
            choice = ""
        base = draft
        feedback = ("\n\nYOUR DRAFT\n" + show(draft) + "\n" + outcome +
                    "\nLook it over for mistakes and weak spots, and write the final version. Files you leave out stay "
                    "as they are in the draft." + choice)
    return working or files


def check_names(files):
    if "improve.py" not in files:
        return "improve.py is missing"
    for name in files:
        if not name.startswith("improve"):
            return f"the file name {name} does not start with improve"
    for wanted in ("improve", "rewrite"):
        if not re.search(rf"\b{wanted}\b", files["improve.py"]):
            return f"improve.py does not define {wanted}()"
    return None


def toy_run(files):
    """Run an improver with a fake api. Returns what went wrong, or None."""
    try:
        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as tools:
            write_files(folder, files)
            write_files(tools, {"harness.py": HARNESS})
            done = subprocess.run([sys.executable, os.path.join(tools, "harness.py"), folder], cwd=folder,
                                  stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
            return None if done.returncode == 0 else (done.stderr[-3500:] or f"exit code {done.returncode}")
    except subprocess.TimeoutExpired:
        return "it did not finish in the toy world in time"
    except OSError:
        return None  # processes cannot be started here, which says nothing about the draft


# ---------------------------------------------------------------- files in requests and replies

def show(files):
    return "\n".join(f"=== FILE: {name} ===\n{text}\n{END}" for name, text in sorted(files.items()))


def parse_files(reply):
    reply = reply.replace("\r\n", "\n")
    matches = list(re.finditer(r"^=== FILE: (\S+) ===[ \t]*\n(.*?)^" + END, reply, flags=re.S | re.M))
    files = {match.group(1): unfenced(match.group(2)) for match in matches}
    # a last file whose closing line was forgotten; after complete files it only counts if it was not cut off
    rest = reply[matches[-1].end():] if matches else reply
    tail = re.search(r"^=== FILE: (\S+) ===[ \t]*\n(.*)\Z", rest, flags=re.S | re.M)
    if tail and tail.group(1) not in files:
        text = unfenced(tail.group(2))
        if not files or compiles(text):
            files[tail.group(1)] = text
    return files


def unfenced(text):
    fenced = re.fullmatch(r"\s*```\w*\n(.*?)\n?```\s*", text, flags=re.S)
    return fenced.group(1) + "\n" if fenced else text


def compiles(text):
    try:
        compile(text, "reply", "exec")
        return True
    except (SyntaxError, ValueError):
        return False


def check(files):
    if not files:
        return "no files found in the required form"
    if len(files) > 10:
        return "more than 10 files"
    if sum(len(text.encode("utf-8", "replace")) for text in files.values()) > 100000:
        return "the files are larger than 100 KB in all"
    for name, text in files.items():
        if not re.fullmatch(r"[A-Za-z0-9_]+\.py", name):
            return f"{name} is not an allowed file name"
        try:
            compile(text, name, "exec")
        except (SyntaxError, ValueError) as exc:
            return f"{name} does not compile: {exc}"
    return None
