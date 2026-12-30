"""An improver of programs.

improve() builds a solver for a world: two independent drafts, then refinements of the best one. Every request
carries as many practice puzzles as fit. A reply may bring variants of solve.py, which are scored with the trials
that would otherwise be left over, and a probe.py, an experiment on the practice puzzles that is run here and whose
output goes into the next requests. A probe may also write tuned.py, the settings of the solver: so a reply can have
rival readings and parameters compared by computation, even in the last round. The best draft is also run here on the
practice puzzles, to measure its time and to tell crashes from timeouts.
rewrite() writes the next improver: a draft, a smoke test with a fake api, a second look, and the last version that
passes the test is returned.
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

try:
    import resource
except ImportError:
    resource = None

SHOWN_CHARS = 80_000  # room for practice puzzles in a request
FAILED = 14  # failures listed for the best draft
CLIP = 1500  # characters of one value in the list of failures
SOURCE_CHARS = 50_000  # room for the source of the second-best draft
OWN_SECONDS = 510  # for probes and measurements together, of the 10 minutes allowed
PROBE_SECONDS = 90
PROBE_CHARS = 12_000
TUNED_CHARS = 60_000  # a larger tuned.py is refused
TIMED = 40  # at most this many practice puzzles are run here to measure the time
MEASURE_SECONDS = 80
ONE_SECONDS = 4  # wall time for one puzzle run here
MAX_VARIANTS = 4
RUNS_PER_CALL = 2  # with many practice puzzles, score on fewer of them, so that variants can be scored too
PERFECT = 0.9999
END = "=" * 3 + " END " + "=" * 3  # spelled out nowhere, so this file can be sent and parsed like any other

SPENT = {"seconds": 0.0}  # used by probes and measurements in this job

FORM = f"""\
Reply with every file you want to change or add, complete, in exactly this form and nothing after it:
=== FILE: name.py ===
<full source>
{END}
Files you leave out stay as they are."""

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
of all practice puzzles as {{"id", "puzzle", "answer"}}. Clocks show ordinary time there.
"""

READ = f"""\
The first and last parts of what it prints, {PROBE_CHARS} characters in all, are shown in the next request. Use it to
settle open questions about the rules: test rival hypotheses on all practice puzzles and print, with clear labels,
which fit and where they break. The solver is scored, timed and its failures are listed anyway, so do not spend the
probe on that; print what is hidden, such as intermediate values at the first point where the rules and an answer
disagree. Print the most important results first, and flush them before slow parts. Always send your best solver as
well.
"""

TUNE = """\
The probe can also decide things for you at once. Put the open decisions of your solver (which reading of each unclear
rule, weights, thresholds, search settings) as plain constants in a file tuned.py, with your best guesses, and let the
solver import them. The probe may then try many combinations on the practice puzzles, by its own estimate of the score,
and overwrite tuned.py in its directory with the best one. That version is scored next to the one with your guesses, in
place of one variant, and the better one is kept. Save an early result and overwrite it when a better one is found, as
the probe may be stopped at any time; limit the time per puzzle. Write settings that hold in general, never answers,
and on a near tie keep the simpler or more natural setting. Do this only where such decisions really are open.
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

# Runs in a directory with the files of a new improver. rewrite() only gets empty replies here, so tests do not nest.
SMOKE = '''\
import glob
import improve

END = "=" * 3 + " END " + "=" * 3
GOOD = "=== FILE: solve.py ===\\ndef solve(puzzle):\\n    return puzzle\\n" + END + "\\n"
VARIANT = "=== FILE: variant_b.py ===\\ndef solve(puzzle):\\n    x = 1\\n    return puzzle\\n" + END + "\\n"
PROBE = "=== FILE: probe.py ===\\nprint('hello')\\n" + END + "\\n"
TUNABLE = ("=== FILE: solve.py ===\\nimport tuned\\ndef solve(puzzle):\\n    return puzzle\\n" + END + "\\n"
           + "=== FILE: tuned.py ===\\nA = 0\\n" + END + "\\n"
           + "=== FILE: probe.py ===\\nopen('tuned.py', 'w').write('A = 1')\\n" + END + "\\n")
VARIED = GOOD + VARIANT
PROBING = VARIED + PROBE


class Api:
    def __init__(self, replies, trials, perfect=False):
        self.replies, self.calls_left, self.trials_left = list(replies), len(replies), trials
        self.perfect = perfect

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
        assert "solve.py" in files and len(ids) <= self.trials_left
        self.trials_left -= len(ids)
        results = []
        for n, i in enumerate(ids):
            right = self.perfect or n % 3 == 0
            results.append({"id": i, "submitted": 1 if right else None, "score": 1.0 if right else 0.0})
        return {"results": results, "error": "an error", "log": "a log"}


practice = [{"id": f"p{n}", "puzzle": {"n": n}, "answer": n} for n in range(20)]
for perfect in (False, True):
    for replies in ([PROBING, None, "nonsense", GOOD], [GOOD] * 4, [VARIED] * 4, [VARIANT + PROBE] * 4,
                    [TUNABLE + VARIANT] * 4, [None] * 4):
        made = improve.improve({"solve.py": "def solve(puzzle):\\n    return None\\n"}, "A world.", practice,
                               Api(replies, 200, perfect))
        assert isinstance(made, dict) and "solve.py" in made, "improve() must return the solver files"
        if replies[0]:
            assert "return puzzle" in made["solve.py"], "improve() must return the best draft, not the files at the start"
own = {}
for name in glob.glob("improve*.py"):
    with open(name, encoding="utf-8") as f:
        own[name] = f.read()
record = {"drafts": [{"puzzles": 40, "score": 0.5, "error": None}], "score_on_new_puzzles": 0.5, "error": None,
          "budget": {"calls": 4, "trials": 400}}
made = improve.rewrite(own, record, Api([None, None], 0))
assert isinstance(made, dict) and "improve.py" in made, "rewrite() must return the improver files"
print("SMOKE TEST PASSED")
'''

# Runs one puzzle in a directory with the solver files, to tell crashes from timeouts and to measure the time.
ONE = '''\
import json
import time
import traceback

with open("puzzle.json", encoding="utf-8") as f:
    puzzle = json.load(f)
start = time.process_time()
try:
    from solve import solve
    answer = solve(puzzle)
    print("\\nreturned", repr(answer)[:300], "after", round(time.process_time() - start, 2), "s")
except BaseException:
    print("\\n" + traceback.format_exc()[-1200:])
'''


# ---------------------------------------------------------------- improve

def improve(files, world, practice, api):
    SPENT["seconds"] = 0.0
    count = min(len(practice), max(1, api.trials_left // max(1, RUNS_PER_CALL * api.calls_left)))
    tested = practice[:count]
    request, shown = build_request(files, world, practice)
    attempts, best, reviewed, unread, number = [], None, False, False, 0
    for turn in range(10):
        perfect = best is not None and best["score"] >= PERFECT
        if api.calls_left <= 0 or (perfect and reviewed and not unread):
            break
        reviewed = reviewed or perfect  # a perfect draft gets a review, and another if that one sent a probe
        unread = False
        try:
            if turn == 0 and api.calls_left >= 3:
                offer = offer_variants(len(ANGLES), tested, api)
                more = rounds_after(api.calls_left - len(ANGLES)) + PROBE + READ + TUNE
                prompts = [f"{request}\n\nYOUR TASK\n{angle}\n\n{offer}\n{more}\n{closing()}" for angle in ANGLES]
                replies = api.ask_many(prompts) or []
            else:
                if api.calls_left > 1:
                    more = rounds_after(api.calls_left - 1) + PROBE + READ + TUNE
                else:
                    more = LAST + PROBE + TUNE
                known = safe_standing(best, attempts, practice, shown)
                offer = offer_variants(1, tested, api)
                replies = [api.ask(f"{request}{known}\n\n{offer}\n{more}\n{closing()}")]
        except Exception:  # never lose the best draft; the smoke test looks for this output
            traceback.print_exc()
            continue
        base = best["files"] if best else files
        for n, reply in enumerate(replies):
            number += 1
            try:
                waiting = len(replies) - n - 1 + api.calls_left
                for attempt in judge(reply, f"draft {number}", base, tested, practice, api, waiting):
                    attempts.append(attempt)
                    unread = unread or bool(attempt["probe"])
                    if attempt["score"] < 0:
                        continue
                    # On a tie a later draft wins, but a variant does not beat the solve.py it came with.
                    if (best is None or attempt["score"] > best["score"]
                            or (attempt["score"] == best["score"] and not attempt["variant"])):
                        best = attempt
            except Exception:
                traceback.print_exc()
    return best["files"] if best else files


def rounds_after(count):
    return f"After this round, {count} more will follow at most.\n"


def variants_allowed(spare, waiting):
    """How many variants of a reply are scored. spare: full runs beyond one for every reply still to come."""
    if spare <= 0:
        return 0
    return min(MAX_VARIANTS, max(1, -(-spare // (waiting + 1))))


def offer_variants(replies, tested, api):
    """The part of a request about variants, with the number that the trials allow."""
    calls = max(1, api.calls_left)
    spare = api.trials_left // max(1, len(tested)) - calls
    count = variants_allowed(spare, calls - 1)
    if replies > 1:
        count = min(count, 2)
    if count <= 0:
        return "Send no variants of solve.py: only solve.py itself can be scored in this round."
    names = ", ".join(f"variant_{letter}.py" for letter in "bcdefgh"[:count])
    return VARIANTS % {"count": count, "names": names}


def judge(reply, label, base, tested, practice, api, waiting):
    """Turns a reply into attempts: its solver first, then the one its probe tuned, then its variants."""
    found = parse_files(reply)
    probe = found.pop("probe.py", None)
    found = {name: text for name, text in found.items() if re.fullmatch(r"\w+\.py", name)}
    variants = {name: found.pop(name) for name in sorted(found) if name.startswith("variant_")}
    merged = {**base, **found}
    if len(merged) > 10 and "solve.py" in found:
        merged = found
    attempts = []
    if found or not variants:
        main = new_attempt(label, merged)
        main["problem"] = check(found)
        score(main, tested, api)
        attempts.append(main)
    # Every reply still to come keeps the trials for its solver, and a fair share of the rest.
    spare = (api.trials_left - waiting * len(tested)) // max(1, len(tested))
    slots = variants_allowed(spare, waiting)

    printed = ""
    if probe and (api.calls_left > 0 or "tuned" in probe):
        printed, tuned = run_probe({**merged, **variants}, probe, practice, api.calls_left > 0)
        if tuned and tuned != merged.get("tuned.py"):
            with_tuned = {**merged, "tuned.py": tuned}
            problem = check(with_tuned)  # all files, so that no trials go to a solver that cannot run
            used = any("tuned" in text for name, text in merged.items() if name != "tuned.py")
            before = attempts[0]["score"] if attempts else -1.0
            if used and slots > 0 and before < PERFECT:
                attempt = new_attempt(f"{label}, with the tuned.py that its probe wrote", with_tuned, tuned, "tuned.py")
                attempt["problem"] = problem
                score(attempt, tested, api)
                attempts.append(attempt)
                if problem is None:
                    slots -= 1
                if attempt["score"] > before:
                    merged = with_tuned  # the variants build on the better settings
            elif not used and check({"tuned.py": tuned}) is None:
                merged = with_tuned  # only the variants use it

    for name, text in list(variants.items())[:max(0, slots)]:
        attempt = new_attempt(f"{label}, {name}", {**merged, "solve.py": text}, text)
        attempt["problem"] = check(attempt["files"])
        score(attempt, tested, api)
        attempts.append(attempt)
    if not attempts:
        attempts.append(new_attempt(label, merged))
        attempts[0]["problem"] = "it had only variants, and no trials were left to score them"
    if printed:
        attempts[0]["probe"] = printed
        attempts[0]["probe_source"] = probe
    return attempts


def run_probe(files, probe, practice, more_rounds):
    """Runs a probe. Returns what it printed and the tuned.py in its directory afterwards, or None."""
    left = OWN_SECONDS - SPENT["seconds"]
    if more_rounds:
        left -= PROBE_SECONDS // 2  # keep some time for the probe of the last round
    seconds = int(min(PROBE_SECONDS, left))
    if seconds < 5:
        return "(not run: no time was left for probes)", None
    start = time.monotonic()
    kept = {"tuned.py": None}
    output, code = run_script({**files, "practice.json": json.dumps(practice), "probe.py": probe}, "probe.py", seconds,
                              kept)
    SPENT["seconds"] += time.monotonic() - start
    output = clip(output, PROBE_CHARS)
    if code is None:
        output += f"\n(stopped after {seconds} seconds)"
    tuned = kept["tuned.py"]
    if tuned and len(tuned) > TUNED_CHARS:
        output += "\n(its tuned.py was too large and was ignored)"
        tuned = None
    return output or "(nothing)", tuned


def new_attempt(label, files, variant="", slot="solve.py"):
    """variant: the text that sets this attempt apart from the main solver of its reply, in the file slot."""
    return {"label": label, "files": files, "variant": variant, "slot": slot, "score": -1.0, "report": None,
            "problem": None, "probe": "", "probe_source": "", "times": None}


def score(attempt, tested, api):
    if attempt["problem"] is not None:
        return
    if api.trials_left < len(tested):
        attempt["problem"] = "no trials were left to score it"
        return
    try:
        report = api.try_out(attempt["files"], [p["id"] for p in tested])
        attempt["score"] = sum(r["score"] or 0 for r in report["results"]) / max(1, len(tested))
        attempt["report"] = report
    except Exception as exc:
        attempt["score"] = -1.0
        attempt["problem"] = f"the try-out failed: {exc!r}"


def build_request(files, world, practice):
    """The part all requests share, and the ids of the practice puzzles printed in it."""
    texts, shown, room = [], set(), SHOWN_CHARS
    for n, p in enumerate(practice):
        text = show_puzzle(n, p)
        if len(text) <= room:
            texts.append(text)
            shown.add(p["id"])
            room -= len(text)
    if not texts and practice:
        texts.append(clip(show_puzzle(0, practice[0]), SHOWN_CHARS))
    head = [SOLVER, "\nTHE WORLD\n" + world, "\nTHE FILES AT THE START", show(files),
            f"\nPRACTICE PUZZLES, {len(texts)} of {len(practice)}. They come in five levels of difficulty, in turn."]
    return "\n".join(head + texts), shown


def closing():
    return "Think first and keep the written analysis short. Then:\n" + FORM


def dump(value):
    """JSON for a request, with characters beyond ASCII left readable."""
    text = json.dumps(value, default=repr, ensure_ascii=False)
    return text.encode("utf-8", "replace").decode("utf-8")


def show_puzzle(n, p):
    return f"--- {p['id']} (level {n % 5 + 1})\npuzzle: {dump(p['puzzle'])}\nanswer: {dump(p['answer'])}"


def safe_standing(best, attempts, practice, shown):
    """standing(), or the bare minimum if that fails, so that no call is lost."""
    try:
        return standing(best, attempts, practice, shown)
    except Exception:
        traceback.print_exc()
        if best is None:
            return "\n\nYOUR TASK\nThere is no working draft yet. Write a complete solver."
        return (f"\n\nTHE BEST DRAFT SO FAR scored {best['score']:.3f} out of 1 on the practice puzzles:\n"
                + show(best["files"]) + "\n\nYOUR TASK\nFind its mistakes and write a better version.")


def standing(best, attempts, practice, shown):
    """What is known so far: all scores, the best draft, one other, and what the probes printed."""
    parts = []
    if attempts:
        parts.append("\n\nALL ATTEMPTS SO FAR, in order")
        for a in attempts:
            parts.append(f"- {a['label']}: " + (clip(a["problem"], 500) if a["problem"] else f"{a['score']:.3f}"))
            if best and a is not best and a["report"]:
                ahead = better_on(a, best)
                if ahead:
                    parts.append("  better than the best draft on: " + ", ".join(ahead))
            if a["variant"] and a is not best and len(a["variant"]) <= 2000:
                parts.append(f"  with this in place of {a['slot']}:\n" + a["variant"])
    if best:
        parts.append(f"\n\nTHE BEST DRAFT SO FAR ({best['label']}) scored {best['score']:.3f} out of 1 on the practice "
                     "puzzles. The draft:")
        parts.append(show(best["files"]))
        parts.append(describe(best, attempts, practice, shown))
    other = pick_other(best, attempts)
    if other:
        parts.append(f"\n\nANOTHER ATTEMPT ({other['label']})")
        if other["problem"]:
            parts.append(f"It was unusable: {other['problem']}")
        else:
            parts.append(f"It scored {other['score']:.3f}. First error: "
                         + clip(str(other["report"].get("error")), 2000))
            parts.append("Score per puzzle: " + scores_line(other))
        source = show(other["files"])
        if (best is None or other["files"] != best["files"]) and len(source) <= SOURCE_CHARS:
            parts.append("Its files, for ideas worth taking over:\n" + source)
    for attempt in attempts:
        if attempt["probe"]:
            parts.append(f"\n\nAN EARLIER PROBE, sent with {attempt['label']}\n" + clip(attempt["probe_source"], 6000)
                         + "\nIT PRINTED\n" + attempt["probe"])
    if best and best["score"] >= PERFECT:
        parts.append(
            "\n\nYOUR TASK\nThe draft solves all practice puzzles. Review it for new ones: cases of the rules that the "
            "practice puzzles do not reach, larger inputs, running time, crashes. If another round follows, a probe can "
            "make new puzzles like the practice ones, compare the draft with a simple brute-force version of the rules, "
            "and time it on the largest inputs. Change only what is a real risk, and if nothing is, send solve.py "
            "unchanged.")
    elif best:
        parts.append(
            "\n\nYOUR TASK\nWrite a better version. For the failures, find the cause first: a misread rule, a bug, a "
            "weak search or a lack of time. Look for one cause behind many failures and trace the rule by hand on an "
            "easy one. Where scores lie between 0 and 1, work out from the answers and their scores how answers are "
            "graded, and aim for what earns the most. If the approach itself is at its limit, replace it. Where another "
            "attempt did better on some puzzles, find out why and take that over. Prefer general fixes to ones that "
            "only suit the puzzles listed: the score that counts is on new ones. Keep what works, and check that your "
            "change does not break puzzles that are solved now. Files you leave out stay as in the best draft.")
    else:
        parts.append("\n\nYOUR TASK\nThere is no working draft yet. Write a complete solver.")
    return "\n".join(parts)


def better_on(attempt, best):
    mine = {r["id"]: r["score"] or 0 for r in best["report"]["results"]}
    return [str(r["id"]) for r in attempt["report"]["results"] if (r["score"] or 0) > mine.get(r["id"], 0) + 0.01]


def pick_other(best, attempts):
    """The latest solver if it is not the best one, as it shows what did not work; else the second best."""
    others = [a for a in attempts if a is not best]
    if not others:
        return None
    mains = [n for n, a in enumerate(attempts) if not a["variant"]]
    place = next((n for n, a in enumerate(attempts) if a is best), -1)
    if mains and mains[-1] > place:
        return attempts[mains[-1]]
    return max(others, key=lambda a: a["score"])


def scores_line(attempt):
    return json.dumps({r["id"]: round(r["score"] or 0, 2) for r in attempt["report"]["results"]})


def best_rival(puzzle_id, attempts):
    """The highest-scoring result of any attempt on one puzzle, with the label of the attempt."""
    top = None
    for a in attempts:
        for r in (a["report"] or {}).get("results", []):
            if r["id"] == puzzle_id and (top is None or (r["score"] or 0) > top[0]):
                top = (r["score"] or 0, a["label"], r["submitted"])
    return top


def describe(attempt, attempts, practice, shown):
    report = attempt["report"]
    results = {r["id"]: r for r in report["results"]}
    if attempt["times"] is None:
        attempt["times"] = measure(attempt["files"], practice)
    times = attempt["times"]
    parts = []
    if report.get("error"):
        parts.append(f"First error: {clip(str(report['error']), 2000)}")
    if report.get("log"):
        parts.append(f"It printed: {clip(str(report['log']), 2000)}")
    levels = {}
    for n, p in enumerate(practice):
        if p["id"] in results:
            levels.setdefault(n % 5 + 1, []).append(results[p["id"]]["score"] or 0)
    parts.append("Mean score per level: " + ", ".join(f"{k}: {sum(v) / len(v):.2f}" for k, v in sorted(levels.items())))
    parts.append("Score per puzzle: " + scores_line(attempt))
    if times:
        parts.append("Processor time per puzzle, of the 2 seconds allowed, measured in a separate run: "
                     + ", ".join(f"{key}: {took}" for key, (took, _) in times.items()))
    failed = [(n % 5, n, p) for n, p in enumerate(practice)
              if p["id"] in results and (results[p["id"]]["score"] or 0) < PERFECT]
    failed.sort(key=lambda f: f[:2])  # the easiest first
    if len(failed) > FAILED:  # mostly easy ones, and some from the hard end
        failed = failed[:FAILED - 4] + failed[-4:]
    if failed:
        parts.append("Puzzles without full score:")
    diagnosed = 0
    for level, _, p in failed:
        result = results[p["id"]]
        text = f"--- {p['id']} (level {level + 1}), score {result['score'] or 0:.2f}"
        if p["id"] not in shown:
            text += "\npuzzle: " + clip(dump(p["puzzle"]), 2 * CLIP)
        text += "\nexpected: " + clip(dump(p["answer"]), CLIP)
        text += "\nthe draft said: " + clip(dump(result["submitted"]), CLIP)
        rival = best_rival(p["id"], attempts)
        if rival and rival[0] > (result["score"] or 0) + 0.01:
            text += f"\n{rival[1]} scored {rival[0]:.2f} with: " + clip(dump(rival[2]), CLIP)
        if result["submitted"] is None and diagnosed < 4 and p["id"] in times:
            diagnosed += 1
            text += "\nrun again by itself: " + times[p["id"]][1]
        parts.append(text)
    return "\n".join(parts)


def measure(files, practice):
    """Runs the solver here, two puzzles at a time. Returns {id: (time as text, what happened)}."""
    start = time.monotonic()
    allowed = min(MEASURE_SECONDS, OWN_SECONDS - SPENT["seconds"])

    def one(p):
        if time.monotonic() - start > allowed:
            return None
        output, code = run_script({**files, "puzzle.json": json.dumps(p["puzzle"]), "run_one_puzzle.py": ONE},
                                  "run_one_puzzle.py", ONE_SECONDS)
        if code is None:
            return p["id"], (f"over {ONE_SECONDS} s", f"still running after {ONE_SECONDS} seconds, so it ran out of time")
        found = re.findall(r"after ([\d.]+) s\s*$", output)
        text = clip(output.strip(), CLIP) or f"it ended with exit code {code} and no output"
        return p["id"], (f"{found[-1]} s" if found else "crashed", text)

    # The levels come in turn, so any stretch of the list covers them all.
    with ThreadPoolExecutor(2) as pool:
        rows = list(pool.map(one, practice[:TIMED]))
    SPENT["seconds"] += time.monotonic() - start
    return dict(row for row in rows if row)


# ---------------------------------------------------------------- rewrite

def rewrite(files, record, api):
    request = "\n".join([IMPROVER % record["budget"], "\nTHE PROGRAM", show(files), "\nITS LAST JOB", json.dumps(record)])
    draft, good, feedback, testable = files, None, "", None
    for _ in range(3):
        if api.calls_left <= 0:
            break
        try:
            reply = api.ask(request + feedback)
        except Exception:  # never lose a good draft
            traceback.print_exc()
            break
        found = parse_files(reply)
        found = {name: text for name, text in found.items() if re.fullmatch(r"improve\w*\.py", name)}
        problem = check(found)
        draft = {**draft, **found}  # even if broken, so that the next request can show what to repair
        if problem is None:
            problem = check(draft) or check_improver(draft)
        if problem is None:
            if testable is None:
                testable = smoke(files) is None  # if even this version fails here, the test says nothing
            problem = smoke(draft) if testable else None
        if problem is None:
            if good is not None:
                return draft
            good = draft
            task = ("It passed a smoke test with a fake api. Look it over for mistakes and weak spots, and write the "
                    "final version.")
        else:
            task = f"Your last reply had a problem:\n{problem}\nRepair it, look for other weak spots, and write the final version."
        feedback = ""
        if draft != files:
            feedback = "\n\nYOUR DRAFT\n" + show(draft)
        feedback += f"\n\n{task}\nFiles you leave out stay as in the latest version shown.\n{FORM}"
    return good or files


def check_improver(files):
    source = files.get("improve.py", "")
    for name in ("improve", "rewrite"):
        if not re.search(rf"^(def {name}\(|from \S+ import .*\b{name}\b)", source, flags=re.M):
            return f"improve.py does not define {name}()"
    if len(files) > 10 or sum(len(text.encode()) for text in files.values()) > 100_000:
        return "more than 10 files or 100 KB"
    return None


def smoke(files):
    """Runs an improver on a toy job. Returns None if it works, else what went wrong."""
    output, code = run_script({**files, "smoke_test.py": SMOKE}, "smoke_test.py", 120)
    if "SMOKE TEST PASSED" in output and "Traceback" not in output:
        return None
    if code is None:
        return "a smoke test with a fake api did not end within 120 seconds"
    return "a smoke test with a fake api failed or printed a traceback:\n" + clip(output, 4000)


# ---------------------------------------------------------------- shared

def run_script(files, main, seconds, kept=None):
    """Runs a script in a new directory with these files. Returns its output and exit code, None if it was stopped.

    kept: a dict whose keys are file names; the values are set to what these files hold afterwards.
    """
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as home:
            for name, text in files.items():
                with open(os.path.join(home, name), "w", encoding="utf-8") as f:
                    f.write(text)
            path = os.path.join(home, "output.txt")
            with open(path, "wb") as out:
                process = subprocess.Popen([sys.executable, "-u", main], cwd=home, stdin=subprocess.DEVNULL, stdout=out,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                limit(process.pid)
                try:
                    code = process.wait(seconds)
                except subprocess.TimeoutExpired:
                    code = None
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except OSError:
                    pass
                process.wait()
            for name in kept or ():
                try:
                    with open(os.path.join(home, name), encoding="utf-8", errors="replace") as f:
                        kept[name] = f.read()
                except OSError:
                    pass
            with open(path, encoding="utf-8", errors="replace") as f:
                return f.read(), code
    except Exception as exc:
        return f"could not run {main}: {exc!r}", -1


def limit(pid):
    """Limits a child from outside, as code between fork and exec is not safe while threads are running."""
    try:
        resource.prlimit(pid, resource.RLIMIT_AS, (700 * 2**20, 700 * 2**20))
        resource.prlimit(pid, resource.RLIMIT_FSIZE, (10 * 2**20, 10 * 2**20))
    except Exception:
        pass


def clip(text, size):
    if len(text) <= size:
        return text
    return f"{text[:size // 2]} ...[{len(text) - size} characters left out]... {text[-(size // 2):]}"


def show(files):
    return "\n".join(f"=== FILE: {name} ===\n{text}\n{END}" for name, text in sorted(files.items()))


def parse_files(reply):
    """The files in a reply. A last file without its end line is taken as it is; check() and the tests judge it."""
    reply = (reply or "").replace("\r\n", "\n")
    found = dict(re.findall(r"^=== FILE: (\S+) ===[ \t]*\n(.*?)(?:^" + END + r"|\Z)", reply, flags=re.S | re.M))
    for name, text in found.items():
        fenced = re.fullmatch(r"\s*```\w*\n(.*?)\n?```\s*", text, flags=re.S)
        if fenced:
            found[name] = fenced.group(1) + "\n"
    return found


def check(changed):
    if not changed:
        return "no files found in the required form"
    for name, text in changed.items():
        try:
            compile(text, name, "exec")
        except (SyntaxError, ValueError) as exc:
            return f"{name} does not compile: {exc}"
    return None
