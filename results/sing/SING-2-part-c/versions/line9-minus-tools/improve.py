"""The improver."""

import difflib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import traceback

SHOWN_CHARS = 70_000  # room for practice puzzles in a request
FAILED = 14  # failures listed for the best draft
CLIP = 1500  # characters of one value in the list of failures
SOURCE_CHARS = 50_000  # room for the source of the second draft shown
NOTES_CHARS = 6000  # room for the notes of one reply
VARIANTS = 3  # most variants of solve.py scored per reply, if there are trials for them
PERFECT = 0.9999
END = "=" * 3 + " END " + "=" * 3  # spelled out nowhere, so this file can be sent and parsed like any other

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
  the general rule. Where the evidence is ambiguous, take the simplest rule that explains all the answers. Handle
  cases the description allows even if no practice puzzle shows them.
- Solvers tend to score lower on new puzzles than on the practice puzzles. The usual reasons are rules bent to fit one
  or two puzzles, rare combinations of rules that the practice puzzles hardly show, and hard puzzles that run out of
  time. Think about how each rule interacts with every other one, and about ties, order, borders and empty cases.
- Return exactly the type and format of the practice answers.
- If the task needs search, use an exact method where it is fast enough, and otherwise keep the best answer found
  so far and return it at about 1.6 seconds. Catch exceptions and return a plausible answer rather than none.
"""


LAST = """\
This is the last round. Your
solver is kept only if it scores at least as well as the best draft, so put every correction you are sure of in solve.py
and leave doubtful ones to a variant, if you may send variants. One bad change must not lose the good ones.
Nobody can repair a slip any more either, so read your code once more for syntax errors, wrong names and missing imports.
"""

FIRST = """\
Write the first solver. Aim for the exact rules and an exact algorithm that is fast enough at the hardest level. Be
sceptical of the obvious reading of the description and look for details in the practice answers that contradict it.
Later rounds will see how it scored."""

REPAIR = """\
Write a better version. For the failures, find the cause first: a misread rule, a bug, a weak search or a lack of time.
Look for one cause behind many failures and trace the rule by hand on an easy one. Compare answers with partial scores
to the expected ones to learn how scoring works. If the approach itself is at its limit, replace it: the best draft is
kept if your version scores lower, so a bold change is safe. Keep what works, and check that your change does not break
puzzles that are solved now. Fix every cause you can find in this round, not only the first. A correction must be a
general rule that also agrees with the puzzles solved now, not a patch for the one that failed. Earlier notes may be
wrong: trust the practice answers over them. Files you leave out stay as in the best draft."""

LOW = """
The score is still low, so doubt the basic reading of the rules or the choice of method before the details. Work out the
rules afresh from the practice puzzles, and only then decide whether to keep the draft."""

STUCK = """
The last round did not beat the best score. Do not repeat its idea: work out why it did not help. The drafts so far
probably share a wrong assumption. List the assumptions they have in common, test each by hand on the puzzles that no
attempt solved, and look for a different cause or use a different method."""

UNUSABLE = """
The last reply was unusable, but its ideas were never tested. If they are sound, repair the mistake and send them again."""

REVIEW = """\
The draft solves all practice puzzles, but new ones count. Review it: look for cases that the description allows
and no practice puzzle shows, rules that fit the practice puzzles by accident, special cases that will not generalize,
crashes, and puzzles that could take more than 2 seconds. Correct only what you are sure of and keep the rest as it is.
Files you leave out stay as in the draft. If nothing needs a change, send solve.py unchanged."""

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
GOOD = "Some notes.\\n=== FILE: solve.py ===\\ndef solve(puzzle):\\n    return puzzle\\n" + END + "\\n"
ONLY_PROBE = "=== FILE: probe.py ===\\nprint('hello')\\nwith open('settings.py', 'w') as f:\\n"
ONLY_PROBE += "    f.write('A = 1')\\n" + END + "\\n"
PROBING = GOOD + ONLY_PROBE
PROBING += "=== FILE: variant_1.py ===\\ndef solve(puzzle):\\n    x = 1\\n    return puzzle\\n" + END + "\\n"
BROKEN = "=== FILE: solve.py ===\\ndef solve(puzzle:\\n" + END + "\\n"


class Api:
    """Every n-th puzzle is solved, whatever the solver does."""

    def __init__(self, replies, trials, every=3):
        self.replies, self.calls_left, self.trials_left = list(replies), len(replies), trials
        self.every = every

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
        results = [{"id": i, "submitted": None if n % self.every else 1, "score": 0.0 if n % self.every else 1.0}
                   for n, i in enumerate(ids)]
        return {"results": results, "error": "an error", "log": "a log"}


practice = [{"id": f"p{n}", "puzzle": {"n": n}, "answer": n} for n in range(40)]
START = {"solve.py": "def solve(puzzle):\\n    return None\\n"}
for replies, every in (([PROBING, None, "nonsense", GOOD], 3), ([GOOD] * 4, 3), ([PROBING] * 4, 3),
                       ([None] * 4, 3), ([BROKEN, BROKEN, BROKEN, GOOD], 3), ([PROBING] * 4, 1),
                       ([GOOD, ONLY_PROBE, ONLY_PROBE, GOOD], 3), ([GOOD, BROKEN, None, GOOD], 3)):
    made = improve.improve(dict(START), "A world.", practice, Api(replies, 400, every))
    assert isinstance(made, dict) and "solve.py" in made, "improve() must return the solver files"
    assert "probe.py" not in made, "a probe is not part of the solver"
    if replies[-1]:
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


# ---------------------------------------------------------------- improve

def improve(files, world, practice, api):
    count = min(len(practice), max(1, api.trials_left // max(1, api.calls_left)))
    tested = practice[:count]
    request, shown = build_request(files, world, practice)
    attempts, best = [], None
    for turn in range(20):
        if api.calls_left <= 0:
            break
        try:
            before = best
            allowed = extras(api, count, api.calls_left)
            situation = standing(best, attempts, practice, shown) if attempts else "\n\nYOUR TASK\n" + FIRST
            more = "" if api.calls_left > 1 else LAST
            reply = api.ask(f"{request}{situation}\n\n{more}\n{variant_text(allowed)}\n{closing()}")
            base = best["files"] if best else files
            made = judge(reply, base, tested, practice, api, allowed, attempts, turn)
            for attempt in made:
                attempts.append(attempt)
                if attempt["score"] < 0:
                    continue
                if (best is None or attempt["score"] > best["score"]
                        or (attempt["score"] == best["score"] and not attempt["variant"]
                            and attempt["files"] != best["files"])):
                    best = attempt
            if (before and before["score"] >= PERFECT and made[0]["problem"] is None
                    and made[0]["files"] == before["files"]):
                break  # a review of a perfect draft found nothing to change
        except Exception:  # never lose the best draft; the smoke test looks for this output
            traceback.print_exc()
    return best["files"] if best else files


def extras(api, count, coming):
    """Further attempts one reply may have scored: trials no main solver will need, shared by the replies to come."""
    coming = max(1, coming)
    return max(0, (api.trials_left // max(1, count) - coming) // coming)


def variant_text(allowed):
    allowed = min(allowed, VARIANTS)
    if not allowed:
        return ""
    names = "one file named variant_1.py" if allowed == 1 else f"variant_1.py up to variant_{allowed}.py"
    return f"""\
Where you cannot decide between readings of a rule or between methods, you may also
add {names}. A variant is tried in place of solve.py, next to your other files, and whichever scores best
on the practice puzzles is kept. So a variant must define solve(puzzle) itself and cannot import the original solve.py.
Put shared code in another file with a setting for the open question, and keep solve.py and the variants short. Send
variants only for real doubts, with the most likely choice in solve.py.
"""


def judge(reply, base, tested, practice, api, allowed, earlier, turn):
    """Turns a reply into scored attempts: the main one and its variants."""
    found = parse_files(reply)
    variants = [found.pop(name) for name in sorted(found) if re.fullmatch(r"variant_\w+\.py", name)]
    found = {name: text for name, text in found.items() if re.fullmatch(r"\w+\.py", name)}
    # A reply with only variants builds on the files it was shown.
    problem = None if not found and variants else check(found)
    main = new_attempt({**base, **found}, problem, "", turn)
    main["sent"] = bool(found)
    main["notes"] = parse_notes(reply)
    if main["problem"] is None:
        score(main, tested, api, earlier)
    made = [main]

    def add(start, changed, kind):
        """Scores another attempt, made by changing the files in start. Returns whether it used trials."""
        attempt = new_attempt({**start, **changed}, check(changed), kind, turn)
        if any(attempt["files"] == other["files"] for other in made):
            return False
        attempt["diff"] = difference(main["files"], attempt["files"])
        used = False
        if attempt["problem"] is None:
            used = score(attempt, tested, api, earlier)
        made.append(attempt)
        return used

    start = main["files"]
    for text in variants[:VARIANTS]:
        if allowed <= 0:
            break
        if add(start, {"solve.py": text}, "a variant of the solver before it"):
            allowed -= 1
    return made


def difference(old, new):
    lines = []
    for name in sorted(new):
        if new[name] != old.get(name):
            lines += difflib.unified_diff(old.get(name, "").splitlines(), new[name].splitlines(), name, name + " (new)",
                                          lineterm="", n=1)
    return clip("\n".join(lines), 2 * CLIP)


def new_attempt(files, problem, variant, turn):
    if problem is None and (len(files) > 10 or sum(len(text.encode()) for text in files.values()) > 100_000):
        problem = "more than 10 files or 100 KB"
    return {"files": files, "score": -1.0, "report": None, "problem": problem, "variant": variant, "diff": "",
            "notes": "", "turn": turn, "sent": False, "described": ""}


def score(attempt, tested, api, earlier):
    """Scores an attempt, from the earlier result if the same files were scored before. Returns whether it used trials."""
    for other in earlier:
        if other["report"] and other["files"] == attempt["files"]:
            attempt["score"], attempt["report"] = other["score"], other["report"]
            return False
    if api.trials_left < len(tested):
        attempt["problem"] = "no trials were left to score it"
        return False
    try:
        report = api.try_out(attempt["files"], [p["id"] for p in tested])
        attempt["score"] = sum(r["score"] or 0 for r in report["results"]) / max(1, len(tested))
        attempt["report"] = report
    except Exception as exc:
        attempt["score"] = -1.0
        attempt["problem"] = f"the try-out failed: {exc!r}"
    return True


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
    return ("Think first. Then begin the reply with notes of at most 400 words, for a later round that has no memory of "
            "this one: the rules you settled and the puzzles that prove them, readings you ruled out and why, what is "
            "still open, and what you would try next. State as fact only what you checked. After the notes:\n" + FORM)


def show_puzzle(n, p):
    return f"--- {p['id']} (level {n % 5 + 1})\npuzzle: {json.dumps(p['puzzle'])}\nanswer: {json.dumps(p['answer'])}"


def gains(one, two):
    """The puzzles on which the first attempt beats the second: {id: (score of the first, score of the second)}."""
    if not one or not two or not one["report"] or not two["report"]:
        return {}
    old = {r["id"]: r["score"] or 0 for r in two["report"]["results"]}
    return {r["id"]: (r["score"] or 0, old.get(r["id"], 0)) for r in one["report"]["results"]
            if (r["score"] or 0) > old.get(r["id"], 0) + 1e-6}


def gains_line(found):
    return ", ".join(f"{i} ({x:.2f} against {y:.2f})" for i, (x, y) in found.items())


def unsolved(attempts):
    """The puzzles that no attempt solved fully, with the best score any attempt had on them."""
    top = {}
    for attempt in attempts:
        if attempt["report"]:
            for r in attempt["report"]["results"]:
                top[r["id"]] = max(top.get(r["id"], 0), r["score"] or 0)
    return {i: x for i, x in top.items() if x < PERFECT}


def last_failure(attempts):
    """The main attempt of the last round if it was unusable, else None."""
    main = [a for a in attempts if not a["variant"]][-1]
    return main if main["problem"] else None


def is_stuck(attempts):
    """Whether the last round was scored and failed to raise the best score."""
    last = attempts[-1]["turn"]
    old = [a["score"] for a in attempts if a["turn"] < last]
    new = [a["score"] for a in attempts if a["turn"] == last]
    return bool(old) and max(new) >= 0 and max(new) <= max(old) + 1e-9


def standing(best, attempts, practice, shown):
    """What is known so far: the best draft, the most useful other one and the notes."""
    parts = []
    if best:
        parts.append(f"\n\nTHE BEST DRAFT SO FAR scored {best['score']:.3f} out of 1 on the practice puzzles. The draft:")
        parts.append(show(best["files"]))
        if not best["described"]:
            best["described"] = describe(best, practice, shown)
        parts.append(best["described"])
    if len(attempts) > 1 or not best:
        parts.append("\n\nALL ATTEMPTS, in order:")
        for attempt in attempts:
            kind = attempt["variant"] or "a solver"
            parts.append(f"- round {attempt['turn'] + 1}: {kind}, {outcome(attempt)}"
                         + (" (the best draft above)" if attempt is best else ""))
            if attempt["diff"]:
                parts.append("  It differed from that solver in this:\n" + attempt["diff"])
        never = unsolved(attempts)
        if best and never:
            parts.append("No attempt fully solved these (best score of any attempt): "
                         + ", ".join(f"{i} ({x:.2f})" for i, x in never.items()))
    failure = last_failure(attempts)
    broken = [a for a in attempts if a["problem"] and a["sent"]]
    if broken and (not best or broken[-1] is failure):
        source = show(broken[-1]["files"])
        if len(source) <= SOURCE_CHARS:
            parts.append(f"\n\nTHE FILES OF THE LAST UNUSABLE ATTEMPT ({broken[-1]['problem']}), to repair or replace:\n"
                         + source)
    others = [a for a in attempts if a is not best and a["report"] and best and a["files"] != best["files"]]
    if others:  # the one that adds most to the best draft
        other = max(others, key=lambda a: (sum(x - y for x, y in gains(a, best).values()), a["score"]))
        parts.append(f"\n\nANOTHER ATTEMPT, of round {other['turn'] + 1}, scored {other['score']:.3f}. First error: "
                     + clip(str(other["report"].get("error")), 2000))
        parts.append("Score per puzzle: " + scores_line(other))
        better, worse = gains(other, best), gains(best, other)
        if better:
            parts.append("It beat the best draft on these, so look at what it does right there: " + gains_line(better))
        if worse:
            parts.append("The best draft beat it on these: " + gains_line(worse))
        source = show(other["files"])
        if len(source) <= SOURCE_CHARS:
            parts.append("Its files, for ideas worth taking over:\n" + source)
    for attempt in attempts:
        if attempt["notes"]:
            parts.append(f"\n\nNOTES OF ROUND {attempt['turn'] + 1}, written before its solver was run "
                         f"({outcome(attempt)})\n" + attempt["notes"])
    if not best:
        task = "There is no working draft yet. Write a complete solver and send all of its files."
    elif best["score"] >= PERFECT:
        task = REVIEW
    else:
        task = REPAIR
        if best["score"] < 0.5:
            task += LOW
        if failure and failure["sent"]:
            task += UNUSABLE
        elif is_stuck(attempts):
            task += STUCK
    parts.append("\n\nYOUR TASK\n" + task)
    return "\n".join(parts)


def outcome(attempt):
    return f"unusable: {attempt['problem']}" if attempt["problem"] else f"scored {attempt['score']:.3f}"


def scores_line(attempt):
    return json.dumps({r["id"]: round(r["score"] or 0, 2) for r in attempt["report"]["results"]})


def describe(attempt, practice, shown):
    report = attempt["report"]
    results = {r["id"]: r for r in report["results"]}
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
    failed = [(n % 5, n, p) for n, p in enumerate(practice)
              if p["id"] in results and (results[p["id"]]["score"] or 0) < PERFECT]
    failed.sort(key=lambda f: f[:2])  # the easiest first
    if len(failed) > FAILED:  # mostly easy ones, and some from the hard end
        failed = failed[:FAILED - 4] + failed[-4:]
    if failed:
        parts.append("Puzzles without full score:")
    for level, _, p in failed:
        result = results[p["id"]]
        submitted = result.get("submitted")
        text = f"--- {p['id']} (level {level + 1}), score {result['score'] or 0:.2f}"
        if p["id"] not in shown:
            text += "\npuzzle: " + clip(json.dumps(p["puzzle"]), 2 * CLIP)
        text += "\nexpected: " + clip(json.dumps(p["answer"]), CLIP)
        text += "\nthe draft said: " + clip(json.dumps(submitted, default=repr), CLIP)
        parts.append(text)
    return "\n".join(parts)


# ---------------------------------------------------------------- rewrite

def rewrite(files, record, api):
    request = "\n".join([IMPROVER % record["budget"], "\nTHE PROGRAM", show(files), "\nITS LAST JOB", json.dumps(record)])
    draft, good, feedback, testable = files, None, "", None
    for _ in range(3):
        if api.calls_left <= 0:
            break
        found = parse_files(api.ask(request + feedback))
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
    output, code = run_script({**files, "smoke_test.py": SMOKE}, "smoke_test.py", 100)
    if "SMOKE TEST PASSED" in output and "Traceback" not in output:
        return None
    if code is None:
        return "a smoke test with a fake api did not end within 100 seconds"
    return "a smoke test with a fake api failed or printed a traceback:\n" + clip(output, 4000)


# ---------------------------------------------------------------- shared

def run_script(files, main, seconds, written=None):
    """Runs a script in a new directory with these files. Returns its output and exit code, None if it was stopped.
    Python files that it created or changed are added to the dict written, if one is given."""
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as home:
            for name, text in files.items():
                with open(os.path.join(home, name), "w", encoding="utf-8") as f:
                    f.write(text)
            path = os.path.join(home, "output.txt")
            with open(path, "wb") as out:
                process = subprocess.Popen([sys.executable, "-u", main], cwd=home, stdin=subprocess.DEVNULL, stdout=out,
                                           stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=limit)
                try:
                    code = process.wait(seconds)
                except subprocess.TimeoutExpired:
                    code = None
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except OSError:
                    pass
                process.wait()
            if written is not None:
                collect(home, files, main, written)
            with open(path, encoding="utf-8", errors="replace") as f:
                return f.read(), code
    except Exception as exc:
        return f"could not run {main}: {exc!r}", -1


def collect(home, files, main, written):
    for name in sorted(os.listdir(home)):
        path = os.path.join(home, name)
        if name == main or not re.fullmatch(r"\w+\.py", name) or not os.path.isfile(path):
            continue
        try:
            if os.path.getsize(path) > 100_000:
                continue
            with open(path, encoding="utf-8") as f:
                text = f.read()
        except (OSError, ValueError):
            continue
        if text.strip() and text != files.get(name):
            written[name] = text


def limit():
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (700 * 2**20, 700 * 2**20))
        resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 2**20, 10 * 2**20))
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


def parse_notes(reply):
    """What a reply says before its first file."""
    return clip(re.split(r"^=== FILE: ", reply or "", maxsplit=1, flags=re.M)[0].strip(), NOTES_CHARS)


def check(changed):
    if not changed:
        return "no files found in the required form"
    for name, text in changed.items():
        try:
            compile(text, name, "exec")
        except (SyntaxError, ValueError) as exc:
            return f"{name} does not compile: {exc}"
    return None
