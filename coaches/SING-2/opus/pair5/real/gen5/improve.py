"""An improver of programs.

improve(): two independent drafts, then refinements of the best one. Every refinement sees the failures with
tracebacks and timings, the draft that complements the best one, and the output of the model's own probe scripts.
A reply may hold a second version of solve.py (variant.py): trials are plentiful and calls are not, so both are scored.
A reply may also hold tune.py, run before the variant is scored, which can rewrite variant.py with the readings and
settings that explain the practice puzzles best. Unlike a probe it needs no later call, so it helps in the last round,
and local time for one such run is kept back until then.
In a tie the later round wins, and within a round solve.py wins over variant.py, which is the bolder one.
A draft that solves all practice puzzles gets one review for cases that practice does not show.
The source of a reply that could not be used is shown in the next round, so that its ideas are not lost.
Trials left at the end score the close contenders again, so that luck decides less.
rewrite(): draft the next improver, run it in a toy world, look it over with the outcome, return what works.
"""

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
FAILED_CHARS = 40000
OTHER_CHARS = 40000  # largest second draft that is printed too
DIAGNOSED = 16  # puzzles run locally per draft for tracebacks and timings
LOCAL_SECONDS = 480.0  # total for local runs in improve()
SCRIPT_SECONDS = 40  # for one run of probe.py or tune.py
PROBE_CHARS = 8000
TUNE_CHARS = 3000
CLOSE = 0.05  # drafts this close to the best one are scored again at the end
CONTENDERS = 3
PERFECT = 0.9999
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
- Never store practice answers or special-case practice puzzles: only new puzzles count.
- New puzzles will contain cases and combinations that the practice puzzles do not show. Handle everything the
  description allows, also larger sizes and rare features, and do not tune constants to a few examples.
- Return exactly the type and format of the example answers. Wrap risky parts so that an exception still
  leads to a sensible best guess rather than no answer.
- If any part could run long, check the clock inside its inner loops. As a last guard you may use
  signal.setitimer(signal.ITIMER_PROF, 1.7) with a SIGPROF handler that raises an exception of your own, derived from
  BaseException, which solve() catches to return the best answer held so far. Set it up inside try/except.
- Begin solve.py with a docstring of at most 40 lines for whoever improves it next, who will not see your
  reasoning: the rules and the evidence for each, what is still in doubt, and what was tried and did not work.
  Keep it true and up to date.

{FORM}
"""

VARIANT = """
Optional, and recommended whenever any reading of a rule or choice of method is in doubt: add one extra file,
variant.py. It is a complete alternative to solve.py, also defines solve(puzzle), and is run in its place with the same
other files (so put long shared code in a module of its own, and never import solve from it). Both are scored on the
practice puzzles and the better one is kept, so it is a second chance at no cost. It should differ where you are least
sure, not in details. Put the version you trust most in solve.py: it wins a tie.
"""

TUNE = """
Optional, when practice puzzles can settle by computing what you cannot settle by hand: add one extra file, tune.py. It
is not part of the solver. It is run once, for at most 40 seconds in all, before variant.py is scored, in a folder with
your solver files, variant.py if you wrote one, practice.json (a list of ALL practice puzzles as {"id", "puzzle",
"answer"}) and results.json ({"solve.py": {id: {"submitted", "score"}}} from the real scoring, if there was one). If it
writes a new variant.py into that folder, that one is scored instead of yours. So write the solver with each doubtful
reading or choice as a named setting at the top, let tune.py try the plausible combinations on the practice puzzles, and
let it write variant.py as the full source of the solver with the best settings filled in. This takes effect at once,
without another request. Rules for it: only settings with a reason in the description or the examples; keep the default
unless another setting is clearly better, and no worse on either half of the practice puzzles, since a gain on one or
two puzzles is luck; never store answers or anything else about single practice puzzles in what it writes. Mind the 40
seconds: compare settings on fast parts of the solver or with short deadlines that count from the start of each call,
and stop at 30 seconds with the best found so far. Print in a few labelled lines how well each setting did.
"""

PROBE = """
You have no tools, but you may add one extra file, probe.py. It is not part of the solver. It is run once, for
at most 40 seconds in all, in a folder with your solver files (and variant.py, if you wrote one) and practice.json (a
list of ALL practice puzzles as {"id", "puzzle", "answer"}), and what it prints, up to 8000 characters, is shown in the
next request for a better version. Use it to test what you are unsure of: competing readings of a rule, statistics, where
the solver's model disagrees with the known answers. Requests are few, so let one run settle several questions: try all
plausible readings or settings and print how many practice puzzles each one explains. If the rules seem settled, use it
to stress the solver instead: puzzles altered or made up by the script, checked for exceptions, running time, or against
a slow but certain method. Keep it short and label its output so that a reader who has not seen the script understands
it. Print the most important results first, catch exceptions per question, and mind the time if it calls a slow solver.
There is no need to run the solver on the practice puzzles again: results.json in the same folder holds
{"solve.py": {id: {"submitted", "score"}}, "variant.py": {...}} from the real scoring. Either key may be missing.
If the probe does call solve() repeatedly in one process, deadlines must count from the start of each call.
"""

LAST = """
This is the last version that will be written, so avoid risky changes that you cannot verify in solve.py. Put a bolder
version, if you have one, in variant.py: the better of the two is kept, and earlier drafts are kept if both are worse.
"""

ANGLES = [
    "",
    "\n\nBefore writing, compare at least two different approaches, and choose the one that should do best on the "
    "hardest puzzles within the time limit.",
]

CAUSES = """
Find the cause behind the failures before you write: a rule misread, a case not handled, too weak a \
search, or too little time. Trace at least one failure by hand. Fix causes, not single puzzles, and keep \
what already works. If the approach itself is the limit, replace it. The notes in a draft's docstring are \
claims, not facts: where the failures contradict them, trust the failures. New puzzles usually score lower \
than these, so also look for cases that the description allows and the draft would get wrong, although no \
practice puzzle shows them."""

REVIEW = """
The draft solves every practice puzzle, so this is a review for new puzzles. Go through the description sentence by \
sentence and look for cases that it allows and the draft would get wrong or too slowly, although no practice puzzle \
shows them: rare features, combinations, larger sizes, ties, empty or extreme inputs. Correct only what you can show to \
be wrong or fragile, and leave everything else exactly as it is. If you find nothing, return solve.py unchanged."""

STUCK = """
The latest round did not beat the draft that came before it, so its idea of what was wrong did not help. Do not repeat \
it. Question what all drafts have in common: write down the assumptions they share and test each one by hand \
against the failed puzzles."""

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
  improve() is a complete solve.py in the form below that never scores a full 1, and improve() must use all its
  calls and return that solver; every reply to rewrite() is a small improve.py. It must finish within two minutes.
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

SCRIPT_LAUNCHER = r'''
import runpy, sys
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (700 << 20, 700 << 20))
    resource.setrlimit(resource.RLIMIT_FSIZE, (20 << 20, 20 << 20))
except Exception:
    pass
runpy.run_path(sys.argv[1], run_name="__main__")
'''

HARNESS = r'''
import sys
sys.path.insert(0, sys.argv[1])
import improve
END = "=" * 3 + " END " + "=" * 3
GOOD = "def solve(puzzle):\n    return puzzle + 1\n"
STUB = ("def improve(files, world, practice, api):\n    return files\n\n\n"
        "def rewrite(files, record, api):\n    return files\n")


class Api:
    def __init__(self, calls, trials, name, text):
        self.calls_left, self.trials_left, self.tries = calls, trials, 0
        self.reply = "=== FILE: " + name + " ===\n" + text + END + "\n"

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


practice = [{"id": "p%d" % n, "puzzle": n, "answer": n + 1} for n in range(40)]
start = {"solve.py": "def solve(puzzle):\n    return None\n"}
api = Api(4, 400, "solve.py", GOOD)
out = improve.improve(dict(start), "Add one to the number.", practice, api)
assert isinstance(out, dict) and "+ 1" in out["solve.py"], "improve() did not return the solver it was given"
assert api.calls_left == 0, "improve() left calls unused although no draft was perfect: did it stop on an error?"
assert api.trials_left >= 0, "improve() used more trials than it had"
record = {"drafts": [{"puzzles": 40, "score": 0.5, "error": None}], "score_on_new_puzzles": 0.5, "error": None,
          "budget": {"calls": 4, "trials": 400}}
own = {"improve.py": open(improve.__file__, encoding="utf-8").read()}
out = improve.rewrite(own, record, Api(2, 0, "improve.py", STUB))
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
        return confirm(drafts, api)["files"]
    except Exception:
        traceback.print_exc()
        return best_of(drafts)["files"]


def refine(files, world, practice, api, drafts):
    """Append every usable draft to drafts."""
    clock = {"left": LOCAL_SECONDS}
    rounds = max(1, api.calls_left)
    tested = practice[:max(1, min(len(practice), api.trials_left // rounds))]
    shown = choose_shown(practice)
    request = build_request(files, world, practice, shown)
    notes, probes = [], []  # notes are about the last round, script outputs are kept from all rounds
    for turn in range(rounds):
        if api.calls_left <= 0 or api.trials_left < len(tested):
            break
        review = bool(drafts) and best_of(drafts)["score"] > PERFECT
        count = 2 if turn == 0 and api.calls_left >= 4 else 1
        text = request
        if drafts:
            text += describe(drafts, practice, shown, probes)
        elif probes:
            text += "\n\n" + "\n".join(probes)
        if notes:
            text += "\n\n" + "\n".join(notes)
        text += "\n" + VARIANT
        if not review:
            text += TUNE
        text += PROBE if api.calls_left > count and not review else LAST
        replies = ask(api, [text + ANGLES[n] for n in range(count)])
        best = best_of(drafts) if drafts else None
        base = best["files"] if best else files
        notes, broken = [], None
        for n, reply in enumerate(replies):
            changed = parse_files(reply or "")
            probe = changed.pop("probe.py", None)
            tune = changed.pop("tune.py", None)
            variant = changed.pop("variant.py", None)
            changed = {name: source for name, source in changed.items() if allowed_name(name)}
            written = variant  # as in the reply, for the scripts
            if variant and "solve.py" not in changed:
                changed["solve.py"], variant = variant, None  # the only new solver in this reply
            draft = {**base, **changed}
            problem = "no files found in the required form"
            if changed:
                problem = assess(draft, tested, api, clock, drafts, (turn, 1, n))
            known = {}  # real results for the scripts
            if problem:
                notes.append(f"An earlier reply was unusable: {problem}")
                origin = "an unusable draft"
                broken = changed or broken
            else:
                origin = f"the draft that scored {drafts[-1]['score']:.3f}"
                known["solve.py"] = drafts[-1]["results"]
            # The variant only gets trials that no later draft needs.
            reserve = len(tested) * (len(replies) - n - 1 + api.calls_left)
            affordable = api.trials_left - len(tested) >= reserve
            if tune and affordable and not review:
                extra = {"variant.py": written} if written else {}
                spare = SCRIPT_SECONDS if api.calls_left > 0 else 0  # keeps a run for the last round
                output, tuned = run_script("tune.py", tune, {**draft, **extra}, practice, clock, known, TUNE_CHARS,
                                           spare)
                if tuned and tuned != written and check({"variant.py": tuned}) is None:
                    variant = written = tuned
                    output += "\n(It wrote a new variant.py, which was scored in place of the one in the reply.)"
                probes.append(f"OUTPUT OF A TUNING SCRIPT written in round {turn + 1} with {origin}:\n{output}")
            if variant and variant != draft.get("solve.py") and affordable:
                trouble = assess({**draft, "solve.py": variant}, tested, api, clock, drafts, (turn, 0, n))
                if trouble:
                    notes.append(f"The variant.py of an earlier reply was unusable: {trouble}")
                else:
                    origin += f" (its variant.py scored {drafts[-1]['score']:.3f})"
                    known["variant.py"] = drafts[-1]["results"]
            if probe and api.calls_left > 0 and not review:
                if problem and best:
                    known["solve.py"] = best["results"]  # the probe then runs with the best draft
                extra = {"variant.py": written} if written else {}  # the probe may want to compare the two
                output, _ = run_script("probe.py", probe, {**(draft if not problem else base), **extra}, practice,
                                       clock, known, PROBE_CHARS, SCRIPT_SECONDS)
                probes.append(f"OUTPUT OF A PROBE SCRIPT written in round {turn + 1} with {origin}:\n{output}")
        if broken:  # the fault may be a small one, and the ideas in it cost a call
            source = show(broken)
            if len(source) <= OTHER_CHARS:
                notes.append("The source of the unusable reply. It was never scored, but much of it may be right:\n"
                             + source)
        if review:
            break


def assess(draft, tested, api, clock, drafts, order):
    """Score a draft and append it to drafts. Returns what made it unusable, or None.

    order is (round, 1 for solve.py or 0 for variant.py, number of the reply): the larger one wins a tie."""
    problem = check(draft)
    if problem is None and "solve" not in draft.get("solve.py", ""):
        problem = "solve.py does not define solve(puzzle)"
    if problem:
        return problem
    try:
        report = api.try_out(draft, [p["id"] for p in tested])
        results = {r["id"]: r for r in report["results"]}
        scores = {p["id"]: (results.get(p["id"]) or {}).get("score") or 0.0 for p in tested}
    except Exception as exc:
        return f"the try-out failed: {exc!r}"
    drafts.append({
        "files": draft, "scores": scores, "score": sum(scores.values()) / len(tested), "order": order,
        "results": results, "error": report.get("error"), "log": report.get("log"),
        "local": diagnose(draft, tested, scores, clock) if api.calls_left > 0 else {}})
    return None


def confirm(drafts, api):
    """The best draft, after spare trials have scored the close contenders again.

    Scores of solvers that search against the clock or at random vary from run to run."""
    best = best_of(drafts)
    ids = list(best["scores"])
    close = []
    for d in sorted(drafts, key=rank, reverse=True):
        # the same program twice would only use up the trials of a real contender
        if d["score"] >= best["score"] - CLOSE and all(d["files"] != c["files"] for c in close):
            close.append(d)
    close = close[:min(CONTENDERS, api.trials_left // len(ids))]  # as many as the trials allow, best first
    if len(close) < 2:
        return best
    means = []
    for d in close:
        report = api.try_out(d["files"], ids)
        again = sum(r.get("score") or 0.0 for r in report["results"]) / len(ids)
        means.append((d["score"] + again) / 2)
    top = max(range(len(close)), key=lambda k: (round(means[k], 6), -k))  # in a tie the earlier ranking holds
    return close[top]


def ask(api, prompts):
    try:
        if len(prompts) == 1:
            return [api.ask(prompts[0])]
        return list(api.ask_many(prompts) or [])
    except Exception:
        return []


def rank(draft):
    return round(draft["score"], 6), draft["order"]


def best_of(drafts):
    return max(drafts, key=rank)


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


def is_stuck(drafts):
    """Whether the latest round failed to beat the rounds before it."""
    latest = max(d["order"][0] for d in drafts)
    before = [d["score"] for d in drafts if d["order"][0] < latest]
    return bool(before) and best_of(drafts)["score"] <= max(before) + 1e-6


def describe(drafts, practice, shown, probes):
    best = best_of(drafts)
    scores, local = best["scores"], best["local"]
    others = [d for d in drafts if d is not best]
    parts = [f"\n\nTHE BEST DRAFT SO FAR scored {best['score']:.3f} out of 1 on {len(scores)} practice puzzles. "
             "Write a better version of it. The draft:", show(best["files"])]
    if others:
        parts.append("Scores of all drafts, in the order they were written: "
                     + ", ".join(f"{d['score']:.3f}" for d in drafts))
    unseen = [s for i, s in scores.items() if i not in shown]
    if unseen:
        parts.append(f"Mean on the puzzles printed above: {mean(s for i, s in scores.items() if i in shown)}; "
                     f"on puzzles not printed above: {mean(unseen)}. A gap points to rules guessed wrongly.")
    levels = [[scores[p["id"]] for n, p in enumerate(practice) if n % 5 == k and p["id"] in scores] for k in range(5)]
    parts.append("Mean per level, easiest first: " + ", ".join(mean(v) for v in levels))
    if best["error"]:
        parts.append("First error: " + clip(best["error"], 2500))
    if best["log"]:
        parts.append("It printed: " + clip(best["log"], 2000))
    if local:
        parts.append(f"Slowest of {len(local)} puzzles timed: {max(t for t, _ in local.values()):.2f} s of the 2 s allowed.")

    failed = [(n // 5, n % 5, p) for n, p in enumerate(practice) if scores.get(p["id"], 1) < PERFECT]
    if failed:
        parts.append(f"\nIt earned less than 1 on {len(failed)} puzzles. Some of them, from all levels:")
    used = 0
    for _, level, p in sorted(failed, key=lambda f: f[:2])[:FAILED]:
        i = p["id"]
        text = f"--- {i} (printed above)\nanswer: {dump(p['answer'], 3000)}" if i in shown else show_puzzle(p)
        text += (f"\nthe draft said: {dump((best['results'].get(i) or {}).get('submitted'), 3000)}"
                 f"\nscore {scores[i]:.2f}, level {level + 1}")
        if others:
            text += f", best score of any other draft {max(d['scores'].get(i, 0.0) for d in others):.2f}"
        if i in local:
            seconds, trouble = local[i]
            text += f", {seconds:.2f} s" + (f"\n{trouble}" if trouble else "")
        if used and used + len(text) > FAILED_CHARS:
            break
        used += len(text)
        parts.append(text)

    if others and failed:
        def gains(d):
            return {i: d["scores"][i] - s for i, s in scores.items() if d["scores"][i] > s + 1e-9}
        other = max(others, key=lambda d: (sum(gains(d).values()), d["score"]))
        better = gains(other)
        parts.append(f"\nANOTHER DRAFT scored {other['score']:.3f}. It did better than the best one on: "
                     f"{', '.join(map(str, better)) or 'no puzzle'}.")
        source = show(other["files"])
        if len(source) <= OTHER_CHARS:
            parts.append("Take over what it does better, and do not repeat what made it worse. Its source:\n" + source)
    parts += ["\n" + text for text in probes]
    if not failed:
        parts.append(REVIEW)
    else:
        parts.append(CAUSES)
        if is_stuck(drafts):
            parts.append(STUCK)
    return "\n".join(parts)


# ---------------------------------------------------------------- running code locally

def write_files(folder, files):
    for name, text in files.items():
        with open(os.path.join(folder, name), "w", encoding="utf-8") as handle:
            handle.write(text)


def diagnose(files, practice, scores, clock):
    """{id: (seconds, trouble)} for failed puzzles first, then for some solved ones. Empty if anything goes wrong."""
    if clock["left"] < 40 + SCRIPT_SECONDS:  # the last round may still need a tuning run
        return {}
    start = time.time()
    chosen = sorted(practice, key=lambda p: scores[p["id"]] > PERFECT)[:DIAGNOSED]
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


def pack_results(known):
    """results.json for the scripts: {file: {id: {"submitted", "score"}}}. Empty if it cannot be written."""
    try:
        return json.dumps({name: {str(i): {"submitted": r.get("submitted"), "score": r.get("score")}
                                  for i, r in results.items()} for name, results in known.items()}, default=str)
    except Exception:
        return "{}"


def stop_group(process):
    """End a script and whatever processes it started, which would slow down later timings."""
    try:
        os.killpg(process.pid, signal.SIGKILL)  # it leads a session of its own
    except Exception:
        pass  # nothing is left of the group
    if process.poll() is None:
        process.kill()
    process.wait()


def run_script(name, source, files, practice, clock, known, size, spare=0):
    """Run a script of the model next to the solver files. Returns (what it printed, variant.py afterwards or None).

    spare is the local time that must remain for others after a full run."""
    if clock["left"] < SCRIPT_SECONDS + spare:
        return "(not run: no time left)", None
    start = time.time()
    try:
        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as tools:
            write_files(folder, {**files, name: source, "practice.json": json.dumps(practice),
                                 "results.json": pack_results(known)})
            path = os.path.join(tools, "output.txt")
            ending = ""
            with open(path, "w", encoding="utf-8") as out:
                process = subprocess.Popen([sys.executable, "-u", "-c", SCRIPT_LAUNCHER, name], cwd=folder,
                                           stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                           start_new_session=True)
                try:
                    process.wait(timeout=SCRIPT_SECONDS)
                except subprocess.TimeoutExpired:
                    ending = "\n(stopped: out of time)"
                finally:
                    stop_group(process)
            with open(path, encoding="utf-8", errors="replace") as handle:
                output = (clip(handle.read(), size) or "(it printed nothing)") + ending
            variant = None
            try:
                with open(os.path.join(folder, "variant.py"), encoding="utf-8") as handle:
                    variant = handle.read()
            except (OSError, ValueError):
                pass  # there is none, or it is not text
            return output, variant
    except Exception as exc:
        return f"(could not be run: {clip(repr(exc), 200)})", None
    finally:
        clock["left"] -= time.time() - start


# ---------------------------------------------------------------- writing the next improver

def rewrite(files, record, api):
    request = "\n".join([IMPROVER % record["budget"], "\nTHE PROGRAM", show(files),
                         "\nITS LAST JOB", clip(json.dumps(record), 20000)])
    working, base, feedback = None, files, ""
    for _ in range(2):
        changed = parse_files((ask(api, [request + feedback]) or [None])[0] or "")
        if not changed:
            if not feedback:
                feedback = "\n\nYour last reply was unusable: no files found in the required form"
            continue
        draft = {**base, **changed}
        problem = check(draft) or check_names(draft) or toy_run(draft)
        if problem is None:
            working = draft
            outcome = "It passed the run in the toy world."
        else:
            outcome = "It FAILED the check before acceptance:\n" + clip(problem, 4000)
        base = draft
        feedback = ("\n\nYOUR DRAFT\n" + show(draft) + "\n" + outcome +
                    "\nLook it over for mistakes and weak spots, and write the final version. Files you leave out stay "
                    "as they are in the draft.")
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
    """{name: source}. The last file may lack its end marker: whether it is whole shows when it is compiled and run."""
    found = re.findall(r"^=== FILE: (\S+) ===[ \t]*\n(.*?)(?:^" + END + r"|\Z)", reply.replace("\r\n", "\n"),
                       flags=re.S | re.M)
    files = {}
    for name, text in found:
        fenced = re.fullmatch(r"\s*```\w*\n(.*?)\n?```\s*", text, flags=re.S)
        files[name] = fenced.group(1) + "\n" if fenced else text
    return files


def allowed_name(name):
    return re.fullmatch(r"[A-Za-z0-9_]+\.py", name) is not None


def check(files):
    if not files:
        return "no files found in the required form"
    if len(files) > 10:
        return "more than 10 files"
    if sum(len(text.encode("utf-8", "replace")) for text in files.values()) > 100000:
        return "the files are larger than 100 KB in all"
    for name, text in files.items():
        if not allowed_name(name):
            return f"{name} is not an allowed file name"
        try:
            compile(text, name, "exec")
        except (SyntaxError, ValueError) as exc:
            return f"{name} does not compile: {exc}"
    return None
