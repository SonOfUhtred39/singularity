"""An improver of programs.

improve() builds a solver for a world: two independent drafts, then refinements of the best one. Every request
carries as many practice puzzles as fit. A reply may bring a probe.py, an experiment on the practice puzzles that is
run here and whose output goes into the next requests, and variants of solve.py, which are scored with spare trials.
The spare trials are spread over all rounds, so that the last one can still try variants.
rewrite() writes the next improver: a draft, a smoke test with a fake api, a second look, and the last version that
passes the test is returned.
"""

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

SHOWN_CHARS = 70_000  # room for practice puzzles in a request
FAILED = 14  # failures listed for the best draft
CLIP = 1500  # characters of one value in the list of failures
SOURCE_CHARS = 50_000  # room for the source of the second draft shown
PROBE_SECONDS = 50
PROBE_CHARS = 12_000
VARIANTS = 3  # most variants of solve.py scored per reply, if there are trials for them
TIMED = 10  # practice puzzles run here to measure the processor time
LOCAL_SECONDS = 420  # for all probes and timings of one improve(), of the 10 minutes it gets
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
- Return exactly the type and format of the practice answers.
- If the task needs search, use an exact method where it is fast enough, and otherwise keep the best answer found
  so far and return it at about 1.6 seconds. Catch exceptions and return a plausible answer rather than none.
"""

PROBE = f"""\
You cannot run code yourself, but you may add one file named probe.py. It is not part of the solver. It is run once for
up to {PROBE_SECONDS} seconds in a directory with your solver files and practice.json, the list of all practice puzzles
as {{"id", "puzzle", "answer"}}. The first and last parts of what it prints, {PROBE_CHARS} characters in all, are shown
in the next request. Use it to settle open questions about the rules: test rival hypotheses on all practice puzzles
and print, with clear labels, which fit and where they break. It can also fit unknown constants, or import your solver
and print the intermediate steps of the first puzzles it gets wrong. Print the most telling lines first and flush.
Always send your best solver as well.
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
PROBING = GOOD + "=== FILE: probe.py ===\\nprint('hello')\\n" + END + "\\n"
PROBING += "=== FILE: variant_1.py ===\\ndef solve(puzzle):\\n    x = 1\\n    return puzzle\\n" + END + "\\n"


class Api:
    def __init__(self, replies, trials):
        self.replies, self.calls_left, self.trials_left = list(replies), len(replies), trials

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
        results = [{"id": i, "submitted": None if n % 3 else 1, "score": 0.0 if n % 3 else 1.0} for n, i in enumerate(ids)]
        return {"results": results, "error": "an error", "log": "a log"}


practice = [{"id": f"p{n}", "puzzle": {"n": n}, "answer": n} for n in range(40)]
for replies in ([PROBING, None, "nonsense", GOOD], [GOOD] * 4, [PROBING] * 4, [None] * 4):
    made = improve.improve({"solve.py": "def solve(puzzle):\\n    return None\\n"}, "A world.", practice, Api(replies, 400))
    assert isinstance(made, dict) and "solve.py" in made, "improve() must return the solver files"
    if GOOD in replies:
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

SPENT = [0.0]  # seconds used by scripts in the current improve()


# ---------------------------------------------------------------- improve

def improve(files, world, practice, api):
    SPENT[0] = 0.0
    count = min(len(practice), max(1, api.trials_left // max(1, api.calls_left)))
    tested = practice[:count]
    request, shown = build_request(files, world, practice)
    attempts, best = [], None
    for turn in range(10):
        if api.calls_left <= 0 or (best and best["score"] >= 0.9999):
            break
        try:
            allowed = variants_allowed(api, count)
            extra = variant_text(allowed)
            if turn == 0 and api.calls_left >= 3:
                prompts = [f"{request}\n\nYOUR TASK\n{angle}\n\n{PROBE}\n{extra}\n{closing()}" for angle in ANGLES]
                replies = api.ask_many(prompts) or []
            else:
                more = PROBE if api.calls_left > 1 else "This is the last round: send no probe.py.\n"
                replies = [api.ask(f"{request}{standing(best, attempts, practice, shown)}\n\n{more}\n{extra}\n"
                                   f"{closing()}")]
            base = best["files"] if best else files
            for reply in replies:
                for attempt in judge(reply, base, tested, practice, api, allowed):
                    attempts.append(attempt)
                    if attempt["score"] < 0:
                        continue
                    if (best is None or attempt["score"] > best["score"]
                            or (attempt["score"] == best["score"] and not attempt["variant"])):
                        best = attempt
        except Exception:  # never lose the best draft; the smoke test looks for this output
            traceback.print_exc()
    return best["files"] if best else files


def variants_allowed(api, count):
    """Variants per reply: the trials that no main solver will need, shared evenly by the replies still to come."""
    calls = max(1, api.calls_left)
    spare = api.trials_left // max(1, count) - calls
    return max(0, min(VARIANTS, spare // calls))


def variant_text(allowed):
    if not allowed:
        return ""
    names = "one file named variant_1.py" if allowed == 1 else f"variant_1.py up to variant_{allowed}.py"
    return f"""\
Where you cannot decide between readings of a rule or between methods, you may also add {names}.
A variant is tried in place of solve.py, next to your other files, and whichever scores best on the practice
puzzles is kept. So a variant must define solve(puzzle) itself and cannot import the original solve.py. Put shared code
in another file with a setting for the open question, and keep solve.py and the variants short. Send variants only for
real doubts, with the most likely choice in solve.py.
"""


def judge(reply, base, tested, practice, api, allowed):
    """Turns a reply into attempts, the main one first and then its variants, with scores and the probe's output."""
    found = parse_files(reply)
    probe = found.pop("probe.py", None)
    variants = [found.pop(name) for name in sorted(found) if re.fullmatch(r"variant_\w+\.py", name)]
    found = {name: text for name, text in found.items() if re.fullmatch(r"\w+\.py", name)}
    main = new_attempt({**base, **found}, check(found), False)
    main["probe_source"] = probe or ""
    if main["problem"] is None:
        score(main, tested, api)
    made = [main]
    helpers = {name: text for name, text in found.items() if name != "solve.py"}
    for text in variants[:allowed]:
        changed = {**helpers, "solve.py": text}
        attempt = new_attempt({**base, **changed}, check(changed), True)
        if attempt["files"] == main["files"]:
            continue
        lines = difflib.unified_diff(main["files"].get("solve.py", "").splitlines(), text.splitlines(),
                                     "solve.py", "variant", lineterm="", n=1)
        attempt["diff"] = clip("\n".join(lines), 2 * CLIP)
        if attempt["problem"] is None:
            score(attempt, tested, api)
        made.append(attempt)
    if probe and api.calls_left > 0:
        output, code = run_local({**main["files"], "practice.json": json.dumps(practice), "probe.py": probe},
                                 "probe.py", PROBE_SECONDS)
        output = clip(output, PROBE_CHARS)
        if code is None:
            output += "\n(stopped, it ran out of time)"
        main["probe"] = output or "(nothing)"
    return made


def new_attempt(files, problem, variant):
    return {"files": files, "score": -1.0, "report": None, "problem": problem, "variant": variant, "diff": "",
            "probe": "", "probe_source": ""}


def score(attempt, tested, api):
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


def show_puzzle(n, p):
    return f"--- {p['id']} (level {n % 5 + 1})\npuzzle: {json.dumps(p['puzzle'])}\nanswer: {json.dumps(p['answer'])}"


def gains(other, best):
    """The puzzles on which another attempt beats the best one: {id: (its score, the best draft's score)}."""
    if not best or not other["report"]:
        return {}
    old = {r["id"]: r["score"] or 0 for r in best["report"]["results"]}
    return {r["id"]: (r["score"] or 0, old.get(r["id"], 0)) for r in other["report"]["results"]
            if (r["score"] or 0) > old.get(r["id"], 0) + 1e-6}


def standing(best, attempts, practice, shown):
    """What is known so far: the best draft, the most useful other one, and what the probes printed."""
    parts = []
    if best:
        parts.append(f"\n\nTHE BEST DRAFT SO FAR scored {best['score']:.3f} out of 1 on the practice puzzles. The draft:")
        parts.append(show(best["files"]))
        parts.append(describe(best, practice, shown))
    if len(attempts) > 1 or not best:
        parts.append("\n\nALL ATTEMPTS, in order:")
        for attempt in attempts:
            kind = "a variant of the solver before it" if attempt["variant"] else "a solver"
            result = f"unusable: {attempt['problem']}" if attempt["problem"] else f"scored {attempt['score']:.3f}"
            parts.append(f"- {kind}, {result}" + (" (the best draft above)" if attempt is best else ""))
            if attempt["diff"]:
                parts.append("  It differed from that solver in this:\n" + attempt["diff"])
    others = [a for a in attempts if a is not best and a["report"] and best and a["files"] != best["files"]]
    if others:  # the one that adds most to the best draft
        other = max(others, key=lambda a: (sum(x - y for x, y in gains(a, best).values()), a["score"]))
        parts.append(f"\n\nANOTHER ATTEMPT scored {other['score']:.3f}. First error: "
                     + clip(str(other["report"].get("error")), 2000))
        parts.append("Score per puzzle: " + scores_line(other))
        better = gains(other, best)
        if better:
            parts.append("It beat the best draft on these, so look at what it does right there: "
                         + ", ".join(f"{i} ({x:.2f} against {y:.2f})" for i, (x, y) in better.items()))
        source = show(other["files"])
        if len(source) <= SOURCE_CHARS:
            parts.append("Its files, for ideas worth taking over:\n" + source)
    for attempt in attempts:
        if attempt["probe"]:
            parts.append("\n\nAN EARLIER PROBE\n" + clip(attempt["probe_source"], 6000)
                         + "\nIT PRINTED\n" + attempt["probe"])
    if best:
        parts.append(
            "\n\nYOUR TASK\nWrite a better version. For the failures, find the cause first: a misread rule, a bug, a "
            "weak search or a lack of time. Look for one cause behind many failures and trace the rule by hand on an "
            "easy one. Compare answers with partial scores to the expected ones to learn how scoring works. If the "
            "approach itself is at its limit, replace it: the best draft is kept if your version scores lower, so a "
            "bold change is safe. Keep what works, and check that your change does not break puzzles that are solved "
            "now. Files you leave out stay as in the best draft.")
    else:
        parts.append("\n\nYOUR TASK\nThere is no working draft yet. Write a complete solver.")
    return "\n".join(parts)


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
    parts.append("Processor time, of the 2 seconds allowed: " + timing(attempt["files"], practice))
    failed = [(n % 5, n, p) for n, p in enumerate(practice)
              if p["id"] in results and (results[p["id"]]["score"] or 0) < 0.9999]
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
            text += "\npuzzle: " + clip(json.dumps(p["puzzle"]), 2 * CLIP)
        text += "\nexpected: " + clip(json.dumps(p["answer"]), CLIP)
        text += "\nthe draft said: " + clip(json.dumps(result["submitted"], default=repr), CLIP)
        if result["submitted"] is None and diagnosed < 4:
            diagnosed += 1
            text += "\nrun again by itself: " + diagnose(attempt["files"], p["puzzle"])
        parts.append(text)
    return "\n".join(parts)


def run_local(files, main, seconds):
    """run_script() within the time that improve() has for scripts."""
    left = LOCAL_SECONDS - SPENT[0]
    if left < 3:
        return "(not run, the improver has no time left for it)", -1
    start = time.monotonic()
    try:
        return run_script(files, main, min(seconds, left))
    finally:
        SPENT[0] += time.monotonic() - start


def run_one(files, puzzle):
    return run_local({**files, "puzzle.json": json.dumps(puzzle), "run_one_puzzle.py": ONE}, "run_one_puzzle.py", 6)


def timing(files, practice):
    """Processor time on the last few practice puzzles, which cover all levels."""
    parts = []
    first = max(0, len(practice) - TIMED)
    for n, p in enumerate(practice[first:], first):
        if LOCAL_SECONDS - SPENT[0] < 10:
            break
        output, code = run_one(files, p["puzzle"])
        found = re.findall(r"after ([\d.]+) s\s*$", output)
        took = f"{found[-1]} s" if found else "over 6 s" if code is None else "failed"
        parts.append(f"{p['id']} (level {n % 5 + 1}): {took}")
    return ", ".join(parts) or "not measured"


def diagnose(files, puzzle):
    output, code = run_one(files, puzzle)
    if code is None:
        return "still running after 6 seconds, so it ran out of time"
    return clip(output.strip(), CLIP) or f"it ended with exit code {code} and no output"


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

def run_script(files, main, seconds):
    """Runs a script in a new directory with these files. Returns its output and exit code, None if it was stopped."""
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
            with open(path, encoding="utf-8", errors="replace") as f:
                return f.read(), code
    except Exception as exc:
        return f"could not run {main}: {exc!r}", -1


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


def check(changed):
    if not changed:
        return "no files found in the required form"
    for name, text in changed.items():
        try:
            compile(text, name, "exec")
        except (SyntaxError, ValueError) as exc:
            return f"{name} does not compile: {exc}"
    return None
