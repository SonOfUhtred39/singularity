"""An improver of puzzle solvers.

improve(): two independent drafts first, then refinements of the best one. A draft may contain variants
(competing readings, constants or strategies). Where full score means an exact match with the practice answer, many
variants are screened here at no cost in trials, and the real scorer chooses between the most promising. A draft may
also bring probe.py, an experiment run here, which can fit constants and write them to tuned.py. Every round
passes on what was learned: notes, scores by level and by variant, failures, crashes and processor times
measured here, the output of the probes, how the attempts differ, and the strongest rival draft. A draft that
solves everything is tried on more practice puzzles and then reviewed once for robustness. Trials left at the end
are used to compare the two best drafts on practice puzzles that were not tested before.
rewrite(): writes the next improver, runs each draft on a toy job, and returns the last one that works.
"""

import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

LEVELS = 5
EXAMPLE_CHARS = 60000  # practice puzzles printed in every request
FAILURE_CHARS = 30000  # failures printed with the best draft
SOURCE_CHARS = 60000  # source of a rival or broken draft
OWN_SECONDS = 420  # start no optional local work after this much of our own time
PROBE_SECONDS = 90
SCREENED = 12  # variants that may be compared here, without the real scorer
SCREEN_SECONDS = 45
SCREEN_PUZZLES = 60
SCREEN_LEAST = 10  # a comparison on fewer puzzles is ignored
SPARE_ROUNDS = 2  # with many practice puzzles, keep trials for at least this many extra variants
PERFECT = 0.9999
SMOKE_FLAG = "IMPROVE_SMOKE_TEST"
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
  so keep a fallback ready and finish any search by about 1.5 seconds. time.monotonic() and the other clocks
  show the processor time used.
- No language model is available to it. Python 3.13, standard library only, no network, no files, no other
  processes.
- File names: letters, digits and underscores ending in .py, at most 10 files, 100 KB in all.

How to work:
- Read the description closely, then check every rule you infer by hand against the practice answers,
  including the hard ones. An answer that contradicts your rule means that the rule is wrong or incomplete.
- Only new puzzles count. Never store practice puzzles or their answers in the program. Prefer rules that
  explain many examples to special cases that explain one, and handle inputs somewhat larger or odder than
  those shown. Constants and small tables that belong to the world itself, and so hold for every puzzle, may be
  fitted to the practice puzzles and built in.
- Return the same type and shape as the practice answers. Never let an exception escape: catch it and return
  the most plausible valid answer, since partial credit may exist.
- If the task is a search or an optimisation, get a valid answer early and improve it until time runs out.
  Check the clock inside the innermost long loops. A practice answer may be one of several valid ones.
- If something hidden must be inferred from data in the puzzle, enumerate or fit the candidates that agree
  with all of that data, and answer with the most plausible one. If several remain, choose the answer with the
  highest expected score over all of them, not just the first one found.
- Where the puzzle allows it, let the program check its own answer against the rules before returning it, and
  try another method if the check fails. If two methods are each better on some puzzles, run both within the
  time limit and return the answer that checks out or has the better objective value.

Before the files, write short NOTES (under 300 words): what you established about the world, what is still
uncertain, and what to try next. They are handed to the next round, which remembers nothing else.

{FORM}
"""

VARIANTS = """\
You may let measurements settle open questions. Put these two lines at the top level of solve.py:
VARIANTS = %(count)d
VARIANT = 0
and make the program behave differently for each VARIANT from 0 to VARIANTS - 1 (at most %(count)d variants).
Pass the value to other files as an argument. %(how)s The best one is
kept by changing the number in the VARIANT line. Use this for what matters most: competing readings of a rule,
combinations of such readings, different algorithms, or key constants. Variant 0 should be the one you believe in
most, and the others should follow in order of promise. Each variant must be a complete solver, and they should
differ in substance. If you are sure of everything, leave the lines out."""

HOW_TRIED = "Every variant is run on the practice puzzles by the real scorer."
HOW_SCREENED = ("All variants are first run on practice puzzles and compared with the practice answers by exact "
                "match; only the %d most promising also go to the real scorer. If the variants are so slow that "
                "this takes too long, the first ones are taken instead.")

PROBE = f"""\
You may add one extra file, probe.py: an experiment that is run once, outside the solver, for at most
{PROBE_SECONDS} seconds of real time (the clocks show real time there). It finds ALL practice puzzles in
practice.json in the current directory (a list of {{"id", "puzzle", "answer"}}), and in results.json what the real
scorer said about this draft and the earlier ones (a list of {{"attempt", "id", "submitted", "score"}}; this draft
has the highest attempt number). It can import your solver files. The next round sees what it prints (keep it
under 6000 characters, most important first, and print as you go). Use it to settle what you are unsure of:
test competing hypotheses on every puzzle, fit unknown constants, work out how partial credit is given, print
the smallest counterexamples. A probe that tests several concrete hypotheses and prints how many puzzles each
one explains is worth most. It is not part of the solver, so send your best solver as well."""

TUNE = f"""\
A probe.py can also fit constants for the solver, for at most {PROBE_SECONDS} seconds of real time. Send a file
tuned.py that holds only such constants with sensible defaults, import it in the solver, and let probe.py read
practice.json in the current directory (a list of {{"id", "puzzle", "answer"}}), search for better values, and
overwrite tuned.py in the current directory whenever it has found some. The solver is then also tried with the
new tuned.py, and the better of the two is kept. Only fit what belongs to the world, use few parameters compared
with the number of examples, and check them on puzzles left out of the fit. This takes one run of the real scorer
away from the variants. Leave it out if there is nothing worth fitting."""

LAST = """\
This is the last round, so nobody will read what a probe prints. The better of your program and the best draft
so far is kept. Nobody will repair a mistake after you, so check the code once more before you send it."""

HARDEN = """\
The best draft already solves every practice puzzle it was tried on. This is a final review for NEW puzzles.
Look for what could still go wrong there: rules in the description that no practice puzzle exercises or that the
draft ignores, special cases fitted to single examples, inputs that are larger, empty or tied, running out of
time, and exceptions without a fallback. Fix real weaknesses only and leave the rest as it is. Your version
replaces the draft if it also solves every practice puzzle. Send no probe.py and no variants. If you find nothing
worth changing, reply with the word KEEP and no files."""

SLANTS = [
    "Aim for the exact rule or an exact algorithm, derived carefully from the description and the examples.",
    "Someone else is writing a direct solution at the same time. Question the obvious reading, look for hidden "
    "rules and special cases in the examples, and choose the approach that holds up best on the hardest level.",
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

{FORM}
"""

# Runs one puzzle the way the real scorer does: all clocks show processor time.
RUNNER = '''\
import json, sys, time, traceback
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (450 << 20, 450 << 20))
    resource.setrlimit(resource.RLIMIT_CPU, (4, 5))
except Exception:
    pass
with open(sys.argv[1]) as f:
    puzzle = json.load(f)
cpu = time.process_time
time.monotonic = time.perf_counter = time.time = cpu
note, answer = "", None
try:
    from solve import solve
    answer = json.loads(json.dumps(solve(puzzle)))
except BaseException:
    note = traceback.format_exc()[-700:]
with open(sys.argv[2], "w") as f:
    json.dump([cpu(), note, answer], f)
'''

PROBE_RUNNER = '''\
import runpy
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (700 << 20, 700 << 20))
except Exception:
    pass
runpy.run_path("probe.py", run_name="__main__")
'''

# Runs a new improver on toy jobs with a pretended api.
SMOKE = '''\
import json
with open("job.json") as f:
    job = json.load(f)
import improve

class Api:
    def __init__(self, reply, perfect=False):
        self.reply, self.calls_left, self.trials_left, self.perfect = reply, 4, 400, perfect
    def ask(self, prompt):
        assert isinstance(prompt, str), "a prompt must be a string"
        if self.calls_left <= 0:
            return None
        self.calls_left -= 1
        return self.reply
    def ask_many(self, prompts):
        return [self.ask(p) for p in prompts]
    def try_out(self, files, ids):
        ids = list(ids)[:self.trials_left]
        self.trials_left -= len(ids)
        return {"results": [{"id": i, "submitted": 1, "score": 1 if self.perfect else n % 2}
                            for n, i in enumerate(ids)],
                "error": None, "log": ""}

start = {"solve.py": "def solve(puzzle):\\n    return None\\n"}
for size, perfect in ((40, False), (130, False), (130, True)):
    practice = [{"id": "p%d" % n, "puzzle": {"n": n}, "answer": n + 1} for n in range(size)]
    made = improve.improve(dict(start), "Add one to n.", practice, Api(job["solver_reply"], perfect))
    assert isinstance(made, dict) and "solve.py" in made, "improve() did not return the solver files"
    assert made["solve.py"] != start["solve.py"], "improve() ignored a usable draft"
    assert all(isinstance(t, str) for t in made.values()), "improve() returned something other than sources"
nxt = improve.rewrite(dict(job["files"]), job["record"], Api(job["improver_reply"]))
assert isinstance(nxt, dict) and "improve.py" in nxt, "rewrite() did not return the improver files"
print("SMOKE TEST PASSED")
'''


# ---------------------------------------------------------------- improve

def improve(files, world, practice, api):
    tested = choose_tested(practice, api)
    request, shown = build_request(files, world, practice, tested)
    drafts, lessons, failures = [], [], 0
    clock = {"spent": 0.0}  # our own time, without replies and try-outs
    first, widened = True, False
    while api.calls_left > 0 and api.trials_left >= len(tested) and failures < 3:
        best = pick(drafts)
        if best and best["score"] > PERFECT and not widened:
            widened = True
            try:
                wider = widen(best, tested, practice, api)
            except Exception as exc:
                print(f"testing on more puzzles failed: {exc!r}")
                wider = None
            if wider:
                best, tested = wider
                drafts = [best]  # the others were not tried on the added puzzles
                if api.trials_left < len(tested):
                    break
        if best and best["score"] > PERFECT:
            try:
                prompt = request + standing(drafts, tested, shown) + "\n\n" + HARDEN
                reply = api.ask(prompt) or ""
                if parse_files(reply):
                    use_reply(reply, best["files"], drafts, tested, practice, api, 1, clock, final=True)
            except Exception as exc:
                print(f"the review failed: {exc!r}")
            break
        width = 2 if first and api.calls_left >= 4 else 1
        last = api.calls_left <= width
        base = best["files"] if best else files
        allowed = variants_allowed(api, tested)
        first = False
        try:
            screens = clock["spent"] < OWN_SECONDS and exact_tells(drafts, tested)
            count = max(SCREENED, allowed) if screens else allowed
            prompt = request + standing(drafts, tested, shown) + "".join(lessons)
            if count > 1:
                how = HOW_SCREENED % allowed if screens else HOW_TRIED
                prompt += "\n\n" + VARIANTS % {"count": count, "how": how}
            if not last:
                prompt += "\n\n" + PROBE
            if allowed > 1 and clock["spent"] < OWN_SECONDS:
                prompt += "\n\n" + TUNE
            elif last:
                prompt += "\n\nSend no probe.py."
            if last:
                prompt += "\n\n" + LAST
            if width == 1:
                replies = [api.ask(prompt)]
            else:
                replies = api.ask_many([f"{prompt}\n\n{slant}" for slant in SLANTS[:width]])
        except Exception as exc:
            print(f"asking failed: {exc!r}")
            failures += 1
            continue
        lessons = []
        for reply in replies or []:
            try:  # never lose the drafts we have
                lesson = use_reply(reply or "", base, drafts, tested, practice, api, allowed, clock)
                if lesson:
                    lessons.append(lesson)
            except Exception as exc:
                print(f"a reply could not be used: {exc!r}")
    try:
        best = play_off(drafts, tested, practice, api)
    except Exception as exc:
        print(f"the play-off failed: {exc!r}")
        best = pick(drafts)
    return best["files"] if best else files


def use_reply(reply, base, drafts, tested, practice, api, allowed, clock, final=False):
    """Turns a reply into drafts. Returns a lesson for the next round if that was not possible."""
    changed = parse_files(reply)
    probe = changed.pop("probe.py", None)
    if final:
        probe = None
    merged = {**base, **changed}
    if probe and not changed:
        if api.calls_left <= 0 or clock["spent"] >= OWN_SECONDS:
            return None
        printed, _ = run_probe(probe, base, practice, drafts, clock)
        return f"\n\nA reply of the last round held only a probe:\n{clip(probe, 8000)}\nIt printed:\n{printed}"
    problem = check(changed, merged, "solve.py", ["solve"])
    if problem:
        lesson = f"\n\nA reply of the last round was unusable: {problem}"
        if changed:
            lesson += "\nIt was:\n" + clip(show(changed), SOURCE_CHARS)
        return lesson
    if api.trials_left < len(tested):
        return None
    tunes = bool(probe) and "tuned.py" in probe and allowed > 1 and clock["spent"] < OWN_SECONDS
    if final:
        draft = evaluate(merged, tested, api)
    else:
        draft = evaluate_variants(merged, tested, practice, api, allowed - 1 if tunes else allowed, drafts, clock)
    draft["notes"] = clip(re.split(r"^=== FILE: ", reply, maxsplit=1, flags=re.M)[0].strip(), 4000)
    drafts.append(draft)
    if final:
        return None
    latest = draft
    unsolved = draft["score"] <= PERFECT
    if probe and unsolved and (api.calls_left > 0 or tunes) and clock["spent"] < OWN_SECONDS:
        draft["probe"], tuned = run_probe(probe, draft["files"], practice, drafts, clock)
        if tunes and tuned is not None and api.trials_left >= len(tested):
            fitted = {**draft["files"], "tuned.py": tuned}
            problem = check({"tuned.py": tuned}, fitted, "solve.py", ["solve"])
            if problem:
                draft["probe"] += f"\n(the tuned.py it wrote was unusable: {problem})"
            else:
                second = evaluate(fitted, tested, api)
                second["notes"] = "(The attempt before this one, with the tuned.py that its probe wrote.)"
                drafts.append(second)
                if second["score"] >= draft["score"]:
                    latest = second
    if api.calls_left > 0 and clock["spent"] < OWN_SECONDS and latest is pick(drafts):
        started = time.monotonic()
        latest["timing"] = measure(latest, tested)
        clock["spent"] += time.monotonic() - started
    return None


def widen(best, tested, practice, api):
    """Tries a perfect draft on more practice puzzles, keeping trials for one more full run.

    Returns (the draft with the added results, the longer list of tested puzzles), or None if there are no more.
    """
    size = min(len(practice) - len(tested), (api.trials_left - len(tested)) // 2)
    if size < 1:
        return None
    added = practice[len(tested):len(tested) + size]
    extra = evaluate(best["files"], added, api)
    by_id = {**best["by_id"], **extra["by_id"]}
    merged = {**best, "by_id": by_id, "score": sum(by_id.values()) / max(1, len(by_id)),
              "submitted": {**best["submitted"], **extra["submitted"]},
              "error": best["error"] or extra["error"], "log": extra["log"] or best["log"]}
    return merged, tested + added


def play_off(drafts, tested, practice, api):
    """The best draft. Trials that are left compare the two best on practice puzzles not tested so far."""
    best = pick(drafts)
    rest = practice[len(tested):]
    others = [d for d in drafts if d is not best and d["files"] != best["files"]] if best else []
    size = min(len(rest), api.trials_left // 2)
    if not others or size < LEVELS:
        return best
    second = pick(others)
    if best["score"] - second["score"] > 0.15:
        return best
    totals = []
    for d in (best, second):
        extra = evaluate(d["files"], rest[:size], api)
        totals.append(d["score"] * len(tested) + extra["score"] * size)
    return second if totals[1] > totals[0] + 1e-6 else best


def choose_tested(practice, api):
    """Every draft is tried on the same puzzles, whole groups of levels, with trials left for variants."""
    share = max(1, api.trials_left // max(1, api.calls_left + SPARE_ROUNDS))
    if share < len(practice) and share >= LEVELS:
        share -= share % LEVELS
    return practice[:share]


def variants_allowed(api, tested):
    """How many variants each reply may try, keeping one full trial for every call that is left."""
    calls = max(1, api.calls_left)
    spare = api.trials_left // max(1, len(tested)) - calls
    return 1 + max(0, spare) // calls


def pick(drafts):
    """The best draft; of equals the latest, which was written knowing most."""
    if not drafts:
        return None
    return max(enumerate(drafts), key=lambda d: (round(d[1]["score"], 6), d[0]))[1]


def evaluate(files, tested, api):
    ids = [p["id"] for p in tested]
    report = api.try_out(files, ids)
    results = {r["id"]: r for r in report.get("results") or []}
    by_id = {i: float((results.get(i) or {}).get("score") or 0) for i in ids}
    return {"files": files, "by_id": by_id, "score": sum(by_id.values()) / max(1, len(ids)),
            "submitted": {i: r.get("submitted") for i, r in results.items()},
            "error": report.get("error"), "log": report.get("log"), "timing": {}, "probe": "", "notes": "",
            "variants": ""}


def evaluate_variants(files, tested, practice, api, allowed, drafts, clock):
    """Tries the variants a draft declares and returns the best, with a report on all of them.

    If there are more than the real scorer may try, they are compared here first where exact match is a good guide.
    """
    source = files["solve.py"]
    count = re.search(r"^VARIANTS\s*=\s*(\d+)", source, flags=re.M)
    current = re.search(r"^VARIANT\s*=\s*(\d+)", source, flags=re.M)
    if not count or not current:
        return evaluate(files, tested, api)
    allowed = max(1, allowed)
    chosen = int(current.group(1))
    # the value set in the file comes first: it is the author's favourite or an earlier winner
    order = [chosen] + [v for v in range(min(int(count.group(1)), 20)) if v != chosen]
    versions = {v: {**files, "solve.py": source[:current.start()] + f"VARIANT = {v}" + source[current.end():]}
                for v in order}
    right, seen = {}, 0
    if len(order) > allowed and clock["spent"] < OWN_SECONDS and exact_tells(drafts, tested):
        started = time.monotonic()
        try:
            candidates = order[:max(SCREENED, allowed)]
            right, seen = screen({v: versions[v] for v in candidates}, practice)
        except Exception as exc:
            print(f"screening failed: {exc!r}")
            right, seen = {}, 0
        clock["spent"] += time.monotonic() - started
        if right:
            order = sorted(right, key=lambda v: -right[v])  # stable: of equals the more trusted one first
    runs = []
    for v in order[:allowed]:
        if runs and api.trials_left < len(tested):
            break
        try:
            runs.append((v, evaluate(versions[v], tested, api)))
        except Exception as exc:
            print(f"variant {v} could not be tried: {exc!r}")
            continue
        if runs[-1][1]["score"] > PERFECT:
            break
    if not runs:
        raise RuntimeError("no variant could be tried")
    winner, best = max(runs, key=lambda r: round(r[1]["score"], 6))  # of equals the first
    lines = []
    if len(runs) > 1 or right:
        for v, run in runs:
            line = f"VARIANT {v}: score {run['score']:.3f}, by level {levels(run, tested)}"
            if v == winner:
                line += " (kept)"
            else:
                better = [i for i, s in run["by_id"].items() if s > best["by_id"][i] + 1e-9]
                line += f", better than the kept one on {json.dumps(better)}"
                if run["error"] and run["error"] != best["error"]:
                    line += f", first error: {clip(str(run['error']), 500)}"
            lines.append(line)
    if right:
        lines.append(f"Exact matches with the practice answer on the first {seen} practice puzzles, in a local run: "
                     + ", ".join(f"VARIANT {v}: {n}" for v, n in sorted(right.items())))
    best["variants"] = "\n".join(lines)
    return best


def same(a, b):
    """Whether two answers are equal as JSON, with a little room for rounding."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b or (isinstance(a, float) or isinstance(b, float)) and math.isclose(
            a, b, rel_tol=1e-6, abs_tol=1e-9)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


def exact_tells(drafts, tested):
    """False once the scorer has often given full score to answers that differ from the practice answer."""
    full = differing = 0
    for d in drafts:
        for p in tested:
            if d["by_id"].get(p["id"], 0) >= PERFECT:
                full += 1
                differing += not same(d["submitted"].get(p["id"]), p["answer"])
    return differing <= 0.1 * full


def build_request(files, world, practice, tested):
    """The fixed part of every request, and the ids of the puzzles printed in it."""
    # some tested puzzles are not printed at first, so the first scores say something about new puzzles
    held = {p["id"] for p in tested[len(tested) - len(tested) // 5:]}
    blocks, shown, used = [], set(), 0
    for p in practice:
        if p["id"] in held:
            continue
        block = clip(show_puzzle(p), 20000)
        if used + len(block) > EXAMPLE_CHARS and len(blocks) >= 3:
            continue
        blocks.append(block)
        shown.add(p["id"])
        used += len(block)
    parts = [SOLVER, "\nTHE WORLD\n" + world, "\nTHE FILES AT THE START", show(files),
             f"\nPRACTICE PUZZLES, {len(blocks)} of {len(practice)}. "
             "The full list goes through five levels of difficulty in turn; some puzzles are left out here."]
    return "\n".join(parts + blocks), shown


def standing(drafts, tested, shown):
    """Everything learned so far, for a reader without memory."""
    best = pick(drafts)
    if not best:
        return ""
    parts = ["\n\nATTEMPTS SO FAR"]
    for n, d in enumerate(drafts, 1):
        mark = " (the best)" if d is best else ""
        unseen = [s for i, s in d["by_id"].items() if i not in shown]
        fresh = f"; on the puzzles not printed above {sum(unseen) / len(unseen):.3f}" if unseen else ""
        parts.append(f"Attempt {n}{mark}: score {d['score']:.3f}, by level {levels(d, tested)}{fresh}. "
                     f"First error: {clip(str(d['error']), 1500)}")
        if d is not best:
            better = [i for i, s in d["by_id"].items() if s > best["by_id"][i] + 1e-9]
            worse = [i for i, s in d["by_id"].items() if s < best["by_id"][i] - 1e-9]
            parts.append(f"Compared with the best it did better on {json.dumps(better)} "
                         f"and worse on {json.dumps(worse)}.")
        if d["notes"]:
            parts.append(f"Its author's notes, written before it was run (may be wrong):\n{d['notes']}")
        if d["variants"]:
            parts.append(f"Its variants, as measured:\n{d['variants']}")
        if d["probe"]:
            parts.append(f"Its probe printed:\n{d['probe']}")
    if best["score"] > PERFECT:
        parts.append(f"\nTHE BEST DRAFT solved all {len(tested)} practice puzzles it was tried on:")
    else:
        parts.append(f"\nTHE BEST DRAFT scored {best['score']:.3f} out of 1 on {len(tested)} practice puzzles. "
                     "Write a better version of it. First find out why it fails: trace failures by hand, name the "
                     "wrong or missing rule or the bottleneck, and fix that cause. Start with the cause that costs "
                     "the most points over all puzzles. If its approach cannot reach a "
                     "high score, replace it. Do not break what works. If it scores clearly lower on the puzzles "
                     "not printed above, it is fitted too closely to the examples: look for the simpler general "
                     "rule. If it has a VARIANT line, the number there is the winner: make that behaviour the "
                     "default and drop the losing variants.")
        if len(drafts) > 2 and best is not drafts[-1]:
            parts.append("The latest attempt did not beat it, so do not repeat that change: find another cause.")
        parts.append("The draft:")
    parts.append(show(best["files"]))
    if best["log"]:
        parts.append(f"It printed: {clip(str(best['log']), 2000)}")
    parts.append("Score per puzzle: " + json.dumps({i: round(s, 2) for i, s in best["by_id"].items()}))
    never = [i for i in best["by_id"] if all(d["by_id"].get(i, 0) < PERFECT for d in drafts)]
    if never and len(drafts) > 1:
        parts.append("No attempt got full score on: " + json.dumps(never))
    parts.append(show_alternatives(best, tested))
    solved = {i: t[0] for i, t in best["timing"].items() if best["by_id"][i] >= PERFECT}
    if solved:
        parts.append("Processor time on some hard puzzles it solved: " + json.dumps(solved))
    parts.append(show_failures(best, tested, shown))

    def gain(d):
        return sum(max(0.0, s - best["by_id"][i]) for i, s in d["by_id"].items())
    rivals = [d for d in drafts if d is not best and gain(d) > 0.05]
    if rivals:
        rival = max(rivals, key=gain)
        better = [i for i, s in rival["by_id"].items() if s > best["by_id"][i] + 1e-9]
        parts.append(f"\nA RIVAL DRAFT scored {rival['score']:.3f} but did better on {json.dumps(better)}. "
                     "Take over what it does right, or combine both methods if the program can tell at run time "
                     "which answer is better:")
        parts.append(clip(show(rival["files"]), SOURCE_CHARS))
    return "\n".join(part for part in parts if part)


def show_alternatives(draft, tested):
    """Answers that differ from the practice answer and still got full score: they show what the scorer wants."""
    def plain(value):
        return json.dumps(value, sort_keys=True, default=str)
    other = [p for p in tested if draft["by_id"][p["id"]] >= PERFECT
             and not same(draft["submitted"].get(p["id"]), p["answer"])]
    if not other:
        return ""
    lines = [f"{len(other)} answers got full score although they differ from the practice answer, for example:"]
    for p in other[:3]:
        lines.append(f"{p['id']}: practice answer {clip(plain(p['answer']), 500)}, "
                     f"the draft said {clip(plain(draft['submitted'].get(p['id'])), 500)}")
    return "\n".join(lines)


def levels(draft, tested):
    sums = [[] for _ in range(LEVELS)]
    for n, p in enumerate(tested):
        sums[n % LEVELS].append(draft["by_id"][p["id"]])
    return " / ".join(f"{sum(s) / len(s):.2f}" for s in sums if s)


def show_failures(draft, tested, shown):
    failed = [(n // LEVELS, n % LEVELS, p) for n, p in enumerate(tested) if draft["by_id"][p["id"]] < PERFECT]
    if not failed:
        return "No puzzle failed."
    # puzzles not printed above first within each level, then one of each level in turn, easiest level first
    per_level = {}
    for _, level, p in sorted(failed, key=lambda f: (f[1], f[2]["id"] in shown, f[0])):
        per_level.setdefault(level, []).append(p)
    order = [group[k] for k in range(len(failed)) for _, group in sorted(per_level.items()) if k < len(group)]
    parts, used = [f"\nPUZZLES BELOW FULL SCORE: {len(failed)}. Some of them:"], 0
    for p in order:
        i = p["id"]
        if i in shown:
            text = f"--- {i} (printed above)\nanswer: {clip(json.dumps(p['answer']), 2000)}"
        else:
            text = clip(show_puzzle(p), 12000)
        text += (f"\nthe draft said: {clip(json.dumps(draft['submitted'].get(i), default=str), 2000)}"
                 f"\nscore: {draft['by_id'][i]:.3f}")
        if i in draft["timing"]:
            seconds, note = draft["timing"][i]
            text += f"\nprocessor time: {seconds}" + (f"\nit raised: {note}" if note else "")
        if used and used + len(text) > FAILURE_CHARS:
            continue
        parts.append(text)
        used += len(text)
    return "\n".join(parts)


# ---------------------------------------------------------------- local runs

def run_process(args, cwd, timeout, env=None):
    """Runs a process group. Returns (exit code or None when stopped, what it printed)."""
    handle, path = tempfile.mkstemp()
    try:
        with os.fdopen(handle, "wb") as out:
            proc = subprocess.Popen(args, cwd=cwd, stdin=subprocess.DEVNULL, stdout=out, stderr=out,
                                    env={**os.environ, **(env or {})}, start_new_session=True)
            try:
                code = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                code = None
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (OSError, AttributeError):
                if code is None:
                    proc.kill()
            proc.wait()
        with open(path, "rb") as f:
            size = os.path.getsize(path)
            text = f.read(20000)
            if size > 40000:
                f.seek(size - 20000)
                text += b"\n...\n"
            text += f.read(20000)
        return code, text.decode("utf-8", "replace")
    finally:
        os.unlink(path)


def write_files(folder, files):
    for name, text in files.items():
        with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
            f.write(text)


def run_solver(folder, puzzle, tag):
    """Runs the solver in the folder on one puzzle: (seconds, exception, answer), or None if it was stopped."""
    source, target = os.path.join(folder, f"in{tag}.json"), os.path.join(folder, f"out{tag}.json")
    with open(source, "w") as f:
        json.dump(puzzle, f)
    run_process([sys.executable, "runner_.py", source, target], folder, 10)
    try:
        with open(target) as f:
            seconds, note, answer = json.load(f)
        return seconds, note, answer
    except (OSError, ValueError):
        return None


def screen(versions, practice):
    """Counts exact matches of every version on the same practice puzzles.

    Returns ({version: matches}, number of puzzles), or ({}, 0) if time allowed too few puzzles.
    """
    root = tempfile.mkdtemp()
    right, seen = {v: 0 for v in versions}, 0
    deadline = time.monotonic() + SCREEN_SECONDS
    try:
        folders = {}
        for v, files in versions.items():
            folders[v] = os.path.join(root, f"v{v}")
            os.mkdir(folders[v])
            write_files(folders[v], {**files, "runner_.py": RUNNER})
        with ThreadPoolExecutor(2) as pool:
            for n, p in enumerate(practice[:SCREEN_PUZZLES]):
                def one(v):
                    if time.monotonic() > deadline:
                        return None
                    done = run_solver(folders[v], p["puzzle"], n)
                    return bool(done) and not done[1] and done[0] <= 2 and same(done[2], p["answer"])
                hits = list(pool.map(one, versions))
                if None in hits:  # not all versions saw this puzzle, so it does not count
                    break
                for v, hit in zip(versions, hits):
                    right[v] += hit
                seen += 1
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return (right, seen) if seen >= SCREEN_LEAST else ({}, 0)


def measure(draft, tested):
    """Processor time and exception for failed and a few hard solved puzzles: {id: (seconds, note)}."""
    failed = [p for p in tested if draft["by_id"][p["id"]] < PERFECT]
    solved = [(n % LEVELS, n, p) for n, p in enumerate(tested) if draft["by_id"][p["id"]] >= PERFECT]
    solved = [p for _, _, p in sorted(solved, key=lambda s: (-s[0], s[1]))]
    chosen = failed[:16] + solved[:4]  # solved ones may be close to the time limit
    folder = tempfile.mkdtemp()

    def one(job):
        n, p = job
        done = run_solver(folder, p["puzzle"], n)
        if done is None:
            return p["id"], ("stopped after more than 4 s (OVER THE LIMIT) or crashed", "")
        return p["id"], (f"{done[0]:.2f} s" + (" (OVER THE LIMIT)" if done[0] > 2 else ""), done[1])
    try:
        write_files(folder, {**draft["files"], "runner_.py": RUNNER})
        with ThreadPoolExecutor(2) as pool:
            return dict(pool.map(one, enumerate(chosen)))
    except Exception as exc:
        print(f"measuring failed: {exc!r}")
        return {}
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def run_probe(probe, files, practice, drafts, clock):
    """Returns what the probe printed, and the tuned.py it wrote or None if it wrote no new one."""
    started = time.monotonic()
    folder = tempfile.mkdtemp()
    try:
        results = [{"attempt": n, "id": i, "submitted": d["submitted"].get(i), "score": s}
                   for n, d in enumerate(drafts, 1) for i, s in d["by_id"].items()]
        write_files(folder, {**files, "probe.py": probe, "probe_runner_.py": PROBE_RUNNER,
                             "practice.json": json.dumps(practice),
                             "results.json": json.dumps(results, default=str)})
        code, text = run_process([sys.executable, "-u", "probe_runner_.py"], folder, PROBE_SECONDS)
        printed = clip(text, 7000) + ("\n(stopped: out of time)" if code is None else "")
        tuned = None
        path = os.path.join(folder, "tuned.py")
        if os.path.isfile(path) and os.path.getsize(path) < 100000:
            with open(path, encoding="utf-8", errors="replace") as f:
                tuned = f.read()
            if not tuned.strip() or tuned == files.get("tuned.py"):
                tuned = None
        return printed, tuned
    except Exception as exc:
        return f"(the probe could not be run: {exc!r})", None
    finally:
        shutil.rmtree(folder, ignore_errors=True)
        clock["spent"] += time.monotonic() - started


# ---------------------------------------------------------------- rewrite

def rewrite(files, record, api):
    budget = {"calls": 4, "trials": 400, **(record.get("budget") or {})}
    request = "\n".join([IMPROVER % budget, "\nTHE PROGRAM", show(files),
                         "\nITS LAST JOB", clip(json.dumps(record, default=str), 20000)])
    good, feedback = None, ""
    for _ in range(3):
        if api.calls_left <= 0:
            break
        changed = parse_files(api.ask(request + feedback) or "")
        if good and not changed:  # the reviewer is content with the draft
            break
        merged = {**(good or files), **changed}
        problem = check(changed, merged, "improve.py", ["improve", "rewrite"], "improve")
        problem = problem or smoke_test(merged, record)
        if problem is None:
            good = merged
            feedback = ("\n\nYOUR DRAFT passed a run on a toy job:\n" + show(good) +
                        "\nLook it over for mistakes and weak spots, and write the final version. Files you leave "
                        "out are taken from the draft. If nothing is worth changing, reply with the word KEEP.")
        else:
            feedback = f"\n\nYour last reply was unusable: {problem}"
            if changed:
                feedback += "\nIt was:\n" + clip(show(changed), 110000) + "\nWrite a corrected version."
            if good:
                feedback += "\nThe version before it worked, and files you leave out are taken from it:\n" + show(good)
    return good or files


def smoke_test(files, record):
    """None if the improver gets through the toy jobs, else what went wrong."""
    if os.environ.get(SMOKE_FLAG):  # we are inside a smoke test ourselves
        return None
    folder = tempfile.mkdtemp()
    try:
        solver = {"solve.py": "from tuned import STEP\n\nVARIANTS = 2\nVARIANT = 0\n\n\ndef solve(puzzle):\n"
                              "    return puzzle['n'] + STEP + VARIANT\n",
                  "tuned.py": "STEP = 0\n",
                  "probe.py": "import json\nprint(len(json.load(open('practice.json'))))\n"
                              "with open('tuned.py', 'w') as f:\n    f.write('STEP = 1\\n')\n"}
        job = {"files": files, "record": record, "solver_reply": "NOTES: none\n" + show(solver),
               "improver_reply": show(files)}
        write_files(folder, {**files, "smoke_.py": SMOKE, "job.json": json.dumps(job, default=str)})
        code, text = run_process([sys.executable, "smoke_.py"], folder, 150, {SMOKE_FLAG: "1"})
    except Exception as exc:  # the test could not be run, which says nothing about the draft
        print(f"smoke test not run: {exc!r}")
        return None
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    if code == 0 and "SMOKE TEST PASSED" in text:
        return None
    if code is None:
        return "it took more than 150 seconds on toy jobs with instant replies"
    return "it failed on a toy job:\n" + text[-3000:]


# ---------------------------------------------------------------- shared

def clip(text, limit):
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    return f"{text[:head]}\n... ({len(text) - limit} characters left out) ...\n{text[head - limit:]}"


def show_puzzle(p):
    return f"--- {p['id']}\npuzzle: {json.dumps(p['puzzle'])}\nanswer: {json.dumps(p['answer'])}"


def show(files):
    return "\n".join(f"=== FILE: {name} ===\n{text}\n{END}" for name, text in sorted(files.items()))


def parse_files(reply):
    # the last file may lack its end line; if it was really cut off, it will hardly compile
    found = re.findall(r"^=== FILE: (\S+) ===[ \t]*\r?\n(.*?)(?:^" + END + r"|\Z)", reply, flags=re.S | re.M)
    files = {}
    for name, text in found:
        fenced = re.fullmatch(r"\s*```\w*\n(.*?)^```\s*", text, flags=re.S | re.M)
        files[name] = fenced.group(1) if fenced else text
    return files


def check(changed, merged, main, functions, prefix=""):
    """None if the files can be used, else the reason."""
    if not changed:
        return "no files found in the required form"
    for name, text in changed.items():
        if not re.fullmatch(prefix + r"\w*\.py", name, flags=re.A):
            return f"the file name {name} is not allowed"
        try:
            compile(text, name, "exec")
        except (SyntaxError, ValueError) as exc:
            return f"{name} does not compile: {exc}"
    for function in functions:
        if not re.search(rf"\b{function}\b", merged.get(main, "")):
            return f"{main} does not define {function}"
    if len(merged) > 10 or sum(len(t.encode("utf-8", "replace")) for t in merged.values()) > 100000:
        return "more than 10 files or more than 100 KB in all"
    return None
