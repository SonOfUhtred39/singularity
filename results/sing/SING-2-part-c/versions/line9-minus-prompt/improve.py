"""The improver."""

import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import traceback

PROBE_SECONDS = 90
PROBE_CHARS = 12_000
VARIANTS = 3  # most variants of solve.py scored per reply, if there are trials for them
TIMED = 10  # practice puzzles run here to measure the processor time
LOCAL_SECONDS = 480  # for all probes and timings of one improve(), of the 10 minutes it gets
PERFECT = 0.9999
END = "=" * 3 + " END " + "=" * 3  # spelled out nowhere, so this file can be sent and parsed like any other

FORM = f"""\
Reply with every file you want to change or add, complete, in exactly this form and nothing after it:
=== FILE: name.py ===
<full source>
{END}
Files you leave out stay as they are."""


PROBE = f"""\
You may add one file named probe.py. It is not part of the solver. It is run once for
up to {PROBE_SECONDS} seconds of real time, on 2 cores with 700 MB of memory, in a directory with your solver files and
two data files:
- practice.json, the list of all practice puzzles as {{"id", "puzzle", "answer"}}.
- attempts.json, the official results of all solvers scored so far, in order, as {{"round", "kind", "score", "results"}}
  with results a list of {{"id", "submitted", "score"}}. The solver you send now is scored before the probe runs, so it
  is the last entry (unless it was unusable).
If it writes or overwrites solver files in its directory, the solver with those files is scored as a further attempt
and kept if it is better. The first and last parts of what it prints, {PROBE_CHARS} characters in all, are shown in the next request, if there is one.
"""


REVIEW = "If nothing needs a change, send solve.py unchanged and no probe."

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

# Runs one puzzle in a directory with the solver files, to tell crashes from timeouts and to measure the time.
# The clocks show processor time, as they do when a solver is scored.
ONE = '''\
import json
import time
import traceback

time.monotonic = time.perf_counter = time.time = time.process_time
time.monotonic_ns = time.perf_counter_ns = time.time_ns = time.process_time_ns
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

SHOWN = 10  # practice puzzles printed in the request


FAILED = 4  # failed ones printed with the best draft
CLIP = 1500  # characters of one value in the list of failures


SOLVER = f"""\
You are writing a Python program that answers puzzles from an unknown world, described below. It is scored
on new puzzles from that world. A puzzle earns between 0 and 1.

- solve.py must define solve(puzzle), which returns the answer. It runs in a fresh process for every
  puzzle, with 2 seconds of processor time and 1 GB of memory. After that it is stopped without an answer,
  so keep a fallback ready. time.monotonic() and the other clocks show the processor time used.
- No language model is available to it. Python 3.13, standard library only, no network, no files, no other
  processes.
- File names: letters, digits and underscores ending in .py, at most 10 files, 100 KB in all.

{FORM}
"""


def build_request(files, world, practice):
    parts = [SOLVER, "\nTHE WORLD\n" + world, "\nTHE FILES AT THE START", show(files),
             f"\nPRACTICE PUZZLES, {min(SHOWN, len(practice))} of {len(practice)}. They come in five levels of difficulty, in turn."]
    for p in practice[:SHOWN]:
        parts.append(show_puzzle(p))
    return "\n".join(parts)


def show_puzzle(p):
    return f"--- {p['id']}\npuzzle: {json.dumps(p['puzzle'])}\nanswer: {json.dumps(p['answer'])}"


def describe(draft, report, practice, score):
    parts = [f"\n\nTHE BEST DRAFT SO FAR scored {score:.2f} out of 1 on the {len(practice)} practice puzzles. "
             "Write a better version of it. The draft:", show(draft)]
    if report["error"]:
        parts.append(f"First error: {report['error']}")
    if report["log"]:
        parts.append(f"It printed: {report['log']}")
    results = {r["id"]: r for r in report["results"]}
    parts.append("Score per puzzle: " + json.dumps({i: round(r["score"], 2) for i, r in results.items()}))
    failed = [(n % 5, n, p) for n, p in enumerate(practice) if results.get(p["id"], {"score": 1})["score"] < 1]
    for _, _, p in sorted(failed, key=lambda f: f[:2])[:FAILED]:  # the easiest first
        parts.append(f"{show_puzzle(p)}\nthe draft said: {json.dumps(results[p['id']]['submitted'])}")
    return "\n".join(parts)


def improve(files, world, practice, api):
    SPENT[0] = 0.0
    count = min(len(practice), max(1, api.trials_left // max(1, api.calls_left)))
    tested = practice[:count]
    request = build_request(files, world, practice)
    attempts, best, note = [], None, ""
    for turn in range(20):
        if api.calls_left <= 0:
            break
        try:
            before = best
            allowed = extras(api, count, api.calls_left)
            situation = standing(best, attempts, practice, tested, note)
            reply = api.ask(f"{request}{situation}\n\n{PROBE}\n{variant_text(allowed)}")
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
            scored = [a for a in made if a["score"] >= 0 and (a["sent"] or a["variant"])]
            if any(a is best for a in scored) or (not scored and made[0]["score"] >= 0):
                note = ""
            elif scored:
                top = max(scored, key=lambda a: a["score"])
                points, report = top["score"], top["report"]
                note = f"\n\nYour last attempt at a better version scored {points:.2f} and was dropped. First error: {report['error']}"
            else:
                problem = made[0]["problem"]
                note = f"\n\nYour last reply was unusable: {problem}"
            if (before and before["score"] >= PERFECT and made[0]["problem"] is None
                    and made[0]["files"] == before["files"] and not made[0]["probe"]):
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
You may also add {names}. A variant is tried in place of solve.py, next to your other files, and whichever scores best
on the practice puzzles is kept. So a variant must define solve(puzzle) itself and cannot import the original solve.py.
"""


def judge(reply, base, tested, practice, api, allowed, earlier, turn):
    """Turns a reply into scored attempts: the main one, the one with files its probe wrote, and its variants."""
    found = parse_files(reply)
    probe = found.pop("probe.py", None)
    variants = [found.pop(name) for name in sorted(found) if re.fullmatch(r"variant_\w+\.py", name)]
    found = {name: text for name, text in found.items() if re.fullmatch(r"\w+\.py", name)}
    # A reply with only a probe or variants builds on the files it was shown.
    problem = None if not found and (probe or variants) else check(found)
    main = new_attempt({**base, **found}, problem, "", turn)
    main["sent"] = bool(found)
    if main["problem"] is None:
        score(main, tested, api, earlier)
    made = [main]

    def add(start, changed, kind):
        """Scores another attempt, made by changing the files in start. Returns whether it used trials."""
        attempt = new_attempt({**start, **changed}, check(changed), kind, turn)
        if any(attempt["files"] == other["files"] for other in made):
            return False
        used = False
        if attempt["problem"] is None:
            used = score(attempt, tested, api, earlier)
        made.append(attempt)
        return used

    if probe:
        written = {}
        output, code = run_local({**main["files"], "practice.json": json.dumps(practice),
                                  "attempts.json": history(earlier + made), "probe.py": probe},
                                 "probe.py", PROBE_SECONDS, written)
        output = clip(output, PROBE_CHARS)
        if code is None:
            output += "\n(stopped, it ran out of time)"
        main["probe"] = output or "(nothing)"
        if written and allowed > 0 and add(main["files"], written,
                                           "the solver before it with the files its probe wrote"):
            allowed -= 1
    start = max(made, key=lambda a: a["score"])["files"]  # variants also profit from settings the probe found
    for text in variants[:VARIANTS]:
        if allowed <= 0:
            break
        if add(start, {"solve.py": text}, "a variant of the solver before it"):
            allowed -= 1
    return made


def history(attempts):
    """The official results so far, as the text of a file for probes."""
    return json.dumps([{"round": a["turn"] + 1, "kind": a["variant"] or "a solver", "score": a["score"],
                        "results": [{"id": r["id"], "submitted": r.get("submitted"), "score": r["score"] or 0}
                                    for r in a["report"]["results"]]}
                       for a in attempts if a["report"]], default=repr)


def new_attempt(files, problem, variant, turn):
    if problem is None and (len(files) > 10 or sum(len(text.encode()) for text in files.values()) > 100_000):
        problem = "more than 10 files or 100 KB"
    return {"files": files, "score": -1.0, "report": None, "problem": problem, "variant": variant, "diff": "",
            "probe": "", "probe_source": "", "notes": "", "turn": turn, "sent": False, "described": ""}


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


def standing(best, attempts, practice, tested, note):
    parts = []
    if best:
        if not best["described"]:  # it runs the draft, so do it only once
            best["described"] = describe(best["files"], best["report"], tested, best["score"]) + tool_output(best, practice)
        parts.append(best["described"])
    parts += ["\n\nprobe.py printed:\n" + a["probe"] for a in attempts if a["probe"]]
    parts.append(note)
    if best and best["score"] >= PERFECT:
        parts.append("\n\n" + REVIEW)
    return "".join(parts)


def tool_output(attempt, practice):
    results = {r["id"]: r for r in attempt["report"]["results"]}
    parts = ["\nProcessor time: " + timing(attempt["files"], practice)]
    failed = sorted([(n % 5, n, p) for n, p in enumerate(practice)
                     if p["id"] in results and (results[p["id"]]["score"] or 0) < PERFECT], key=lambda f: f[:2])
    if len(failed) > 14:
        failed = failed[:10] + failed[-4:]
    diagnosed = 0
    for _, _, p in failed:
        if results[p["id"]].get("submitted") is None and diagnosed < 4:
            diagnosed += 1
            parts.append(f"{p['id']} run again by itself: " + diagnose(attempt["files"], p["puzzle"]))
    return "\n".join(parts)


def run_local(files, main, seconds, written=None):
    """run_script() within the time that improve() has for scripts."""
    left = LOCAL_SECONDS - SPENT[0]
    if left < 3:
        return "(not run, the improver has no time left for it)", -1
    start = time.monotonic()
    try:
        return run_script(files, main, min(seconds, left), written)
    finally:
        SPENT[0] += time.monotonic() - start


def run_one(files, puzzle):
    return run_local({**files, "puzzle.json": json.dumps(puzzle), "run_one_puzzle.py": ONE}, "run_one_puzzle.py", 6)


def timing(files, practice):
    """Processor time on the last few practice puzzles, which cover all levels."""
    parts = []
    first = max(0, len(practice) - TIMED)
    for n, p in enumerate(practice[first:], first):
        if LOCAL_SECONDS - SPENT[0] < PROBE_SECONDS:  # leave time for a probe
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


def check(changed):
    if not changed:
        return "no files found in the required form"
    for name, text in changed.items():
        try:
            compile(text, name, "exec")
        except (SyntaxError, ValueError) as exc:
            return f"{name} does not compile: {exc}"
    return None
