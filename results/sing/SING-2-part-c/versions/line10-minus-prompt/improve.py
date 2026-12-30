"""The improver."""

import ast
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

try:
    import resource
except ImportError:
    resource = None

LEVELS = 5
PROBE = "probe.py"
PROBE_SECONDS = 60
PROBE_CHARS = 8_000
SWITCHES = "switches.json"
MOST_SWITCHES = 6  # settings tried for one reply, if the try-outs allow it
RUNNER = "run_one_puzzle.py"
LOCAL_SECONDS = 60  # for one local run over the practice puzzles
LOCAL_TOTAL = 400  # no local run or probe starts after this many seconds of them, to stay within the 10 minutes
SCRIPT_MEMORY = 700 * 1024 * 1024  # a script that takes more must not bring down the improver
SCRIPT_OUTPUT = 50 * 1024 * 1024
END = "=" * 3 + " END " + "=" * 3  # spelled out nowhere, so this file can be sent and parsed like any other

FORM = f"""\
Reply with every file you want to change or add, complete, in exactly this form and nothing after it:
=== FILE: name.py ===
<full source>
{END}
Files you leave out stay as they are."""


SWITCHING = f"""
You may let the real scoring
decide. Make the choice a constant at the top level of solve.py, one per line as NAME = value, set to the value you
believe in, and send a file {SWITCHES} in the same form as the others, holding a JSON list of other settings to try,
for example
[{{"TIES_GO_LEFT": false}}, {{"METHOD": "beam", "WIDTH": 40}}]
The solver is scored on the practice puzzles as sent, then with each setting in turn. A setting that earns more is
kept, and the next ones are tried on top of it. A setting is applied by assigning the constants again at the end of
solve.py: the code must read them when solve() runs, not copy them into default arguments, other constants or other
modules at import. It is optional.
"""

PROBING = f"""
You may also send a file {PROBE}, which is not part of the solver. It is run once, for at most
{PROBE_SECONDS} seconds, after your solver has been scored, in a directory with your solver files and two more:
practice.json, a list of all practice puzzles as {{"id", "puzzle", "answer"}}, and scores.json, a list of the answers
that drafts gave so far, yours included, with the real scores, as {{"draft", "id", "submitted", "score"}}. The next
session sees the last {PROBE_CHARS} characters it prints.
"""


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

A crash of the improver costs everything, so prefer a few sound changes to many clever ones, and keep what works.

{FORM}
"""


# ---------------------------------------------------------------- building a solver

SHOWN = 10  # practice puzzles printed in the request


FAILED = 4  # failed ones printed with the best draft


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
    state = {"best": None, "attempts": [], "spent": 0.0}
    try:
        search(files, world, practice, api, state)
    except Exception as exc:  # whatever happens, hand over the best solver so far
        print(f"improve() stopped early: {exc!r}")
    return state["best"]["files"] if state["best"] else files


def search(files, world, practice, api, state):
    # two shares more than there are calls, so that some try-outs are left for switches
    tested = practice[:max(1, min(len(practice), api.trials_left // (max(1, api.calls_left) + 2)))]
    request = build_request(files, world, practice)
    request += SWITCHING
    note, tried = "", False
    while api.calls_left > 0 and api.trials_left >= len(tested):
        calls = api.calls_left
        probing = PROBING if calls > 1 else ""
        base = state["best"]["files"] if state["best"] else files
        if not state["attempts"] and not tried and calls >= 3:
            replies = api.ask_many([request + probing for _ in range(2)]) or []
        else:
            standing = tool_output(state, tested) if state["best"] else ""
            replies = [api.ask(request + probing + standing + note)]
        note, tried = "", True
        for n, reply in enumerate(replies):
            try:
                note += handle(reply or "", base, tested, practice, api, state, len(replies) - n - 1)
            except Exception as exc:  # one bad reply must not cost the calls that are left
                print(f"a reply could not be handled: {exc!r}")
                note += f"\n\nAn earlier reply could not be handled in full: {clip(repr(exc), 500)}"
    use_leftovers(state, tested, api)


def use_leftovers(state, tested, api):
    """Spend try-outs that nobody needs any more on settings that had to wait, on top of the best draft."""
    best = state["best"]
    if best is None or api.trials_left < len(tested):
        return
    settings = []
    for attempt in [best] + [a for a in reversed(state["attempts"]) if a is not best]:
        for setting in attempt["untried"]:
            if setting not in settings:
                settings.append(setting)
    try_switches(best, settings, tested, api, 0)


def handle(reply, base, tested, practice, api, state, waiting):
    """Try what a reply offers. Returns what the next session must be told apart from the attempts."""
    changed = solver_files(reply)
    probe = changed.pop(PROBE, None)
    settings, _ = read_switches(reply)
    problem = check(changed)
    if problem and (changed or not (probe or settings)):
        return f"\n\nYour last reply was unusable: {problem}"
    draft = {**base, **changed}
    if not changed and not settings:  # only an experiment
        output = timed(state, run_probe, draft, probe, practice, scored_answers(state)) if api.calls_left > 0 else ""
        return f"\n\n{PROBE} printed:\n{output or '(nothing)'}"
    if api.trials_left < len(tested):
        return ""
    attempt = {"files": draft, "probe": "", "local": {}, "untried": [], **score(draft, tested, api)}
    attempt["reports"] = [attempt["report"]]  # with those of all settings tried, kept or not
    state["attempts"].append(attempt)
    keep_best(state, attempt)
    try:
        try_switches(attempt, settings, tested, api, waiting + api.calls_left)
    finally:
        keep_best(state, attempt)
    if api.calls_left > 0:  # only a later session can use these
        attempt["local"] = timed(state, run_local, attempt["files"], tested) or {}
        if probe:
            attempt["probe"] = timed(state, run_probe, attempt["files"], probe, practice, scored_answers(state)) or ""
    if state["best"] is not attempt:
        points, report = attempt["score"], attempt["report"]
        return f"\n\nYour last attempt at a better version scored {points:.2f} and was dropped. First error: {report['error']}"
    return ""


def timed(state, work, *args):
    """Do local work unless its share of the time is used up. Returns None then."""
    if state["spent"] > LOCAL_TOTAL:
        return None
    start = time.monotonic()
    try:
        return work(*args)
    finally:
        state["spent"] += time.monotonic() - start


def score(draft, tested, api):
    report = api.try_out(draft, [p["id"] for p in tested])
    scores = {r["id"]: r["score"] or 0 for r in report["results"]}
    return {"report": report, "scores": scores, "score": sum(scores.values()) / len(tested)}


def scored_answers(state):
    """All answers given so far with their real scores, those of settings that were not kept included."""
    return [{"draft": n, "id": r["id"], "submitted": r.get("submitted"), "score": r["score"] or 0}
            for n, a in enumerate(state["attempts"], 1) for report in a["reports"] for r in report["results"]]


def keep_best(state, attempt):
    if state["best"] is None or attempt["score"] >= state["best"]["score"]:
        state["best"] = attempt


def read_switches(reply):
    """Returns (list of settings, complaint about an unreadable file)."""
    text = parse_files(reply, lenient=True).get(SWITCHES)
    if text is None:
        return [], ""
    try:
        settings = json.loads(text)
    except ValueError as exc:
        return [], f"{SWITCHES} could not be read: {exc}"
    if isinstance(settings, dict):
        settings = [settings]
    if not isinstance(settings, list):
        return [], f"{SWITCHES} did not hold a list"
    return [s for s in settings if isinstance(s, dict) and s][:MOST_SWITCHES], ""


def constants(source):
    """The names assigned at the top level of a source, each with the repr of its last value, or None if computed."""
    found = {}
    try:
        body = ast.parse(source).body
    except (SyntaxError, ValueError):
        return found
    for node in body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
        else:
            continue
        try:
            value = repr(ast.literal_eval(node.value))
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            value = None
        for target in targets:
            if isinstance(target, ast.Name):
                found[target.id] = value
    return found


def try_switches(attempt, settings, tested, api, drafts_to_come):
    """Score other settings of the draft with try-outs that no later draft needs, and keep what earns more."""
    spare = api.trials_left - drafts_to_come * len(tested)
    allowed = max(0, spare // (drafts_to_come + 1) // len(tested))
    for setting in settings:
        source = attempt["files"].get("solve.py", "")
        present = constants(source)
        unknown = [k for k in setting if k not in present]
        if unknown:
            continue
        if all(present[k] == repr(v) for k, v in setting.items()):
            continue
        if allowed <= 0:
            attempt["untried"].append(setting)
            continue
        lines = "".join(f"{k} = {v!r}\n" for k, v in setting.items())
        draft = {**attempt["files"], "solve.py": source.rstrip("\n") + "\n\n# setting chosen by trial\n" + lines}
        problem = check({"solve.py": draft["solve.py"]})
        if problem:
            continue
        allowed -= 1
        result = score(draft, tested, api)
        attempt["reports"].append(result["report"])
        better = result["score"] > attempt["score"] + 1e-6
        if better:
            attempt.update(result, files=draft)


def solver_files(reply):
    found = parse_files(reply, lenient=True)
    return {name: text for name, text in found.items() if re.fullmatch(r"\w+\.py", name)}


# ---------------------------------------------------------------- running things locally

RUN_ONE = '''\
import io
import json
import sys
import time
import traceback

try:
    import resource
    for kind, amount in ((resource.RLIMIT_CPU, 3), (resource.RLIMIT_AS, 450 * 1024 * 1024),
                         (resource.RLIMIT_FSIZE, 50 * 1024 * 1024)):
        try:
            resource.setrlimit(kind, (amount, amount))
        except (ValueError, OSError):
            pass
except ImportError:
    pass

clock = time.process_time
time.time = time.monotonic = time.perf_counter = clock
time.time_ns = time.monotonic_ns = time.perf_counter_ns = time.process_time_ns
number, target = int(sys.argv[1]), sys.argv[2]
with open("puzzles.json", encoding="utf-8") as f:
    puzzle = json.load(f)[number]
printed = io.StringIO()
sys.stdout = sys.stderr = printed
crash = ""
try:
    import solve
    solve.solve(puzzle)
except BaseException:
    crash = traceback.format_exc()[-1500:]
used = clock()
with open(target, "w", encoding="utf-8") as f:
    json.dump({"time": round(used, 2), "crash": crash, "printed": printed.getvalue()[-500:]}, f)
'''


def run_local(draft, puzzles):
    """Run the draft on each puzzle in its own process. Returns {id: {"time", "crash", "printed"}}, or less."""
    folder = tempfile.mkdtemp(prefix="local_")
    stop = time.monotonic() + LOCAL_SECONDS

    def one(number):
        if time.monotonic() > stop:
            return None
        target = os.path.join(folder, f"result_{number}.json")
        try:
            subprocess.run([sys.executable, RUNNER, str(number), target], cwd=folder, stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8)
        except subprocess.TimeoutExpired:
            pass
        try:
            with open(target, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return {"time": None, "crash": "", "printed": ""}

    try:
        write_files(folder, {**draft, RUNNER: RUN_ONE})
        with open(os.path.join(folder, "puzzles.json"), "w", encoding="utf-8") as f:
            json.dump([p["puzzle"] for p in puzzles], f)
        with ThreadPoolExecutor(2) as pool:
            found = list(pool.map(one, range(len(puzzles))))
        return {p["id"]: r for p, r in zip(puzzles, found) if r}
    except Exception as exc:  # this is only extra evidence
        print(f"the local run failed: {exc!r}")
        return {}
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def local_line(result):
    """What the local run showed for one puzzle, as text to add to its block."""
    if not result:
        return ""
    if result["time"] is None:
        return "\nlocal run: stopped without an answer, out of time or memory"
    text = f"\nlocal run: {result['time']:.2f} s"
    if result["crash"]:
        text += "\ncrash: " + clip(result["crash"].strip(), 900)
    if result["printed"].strip():
        text += "\nprinted: " + result["printed"].strip()
    return text.encode("utf-8", "replace").decode("utf-8")  # a request must not hold broken characters


def local_summary(attempt, tested):
    local = attempt["local"]
    if not local:
        return ""
    levels = {}
    for n, p in enumerate(tested):
        if p["id"] in local:
            used = local[p["id"]]["time"]
            levels.setdefault(n % LEVELS + 1, []).append(3.0 if used is None else used)
    text = "Longest processor time per puzzle in a local run (limit 2 s): " + ", ".join(
        f"level {k}: {max(v):.2f}" for k, v in sorted(levels.items()))
    stopped = [i for i, r in local.items() if r["time"] is None]
    crashed = [i for i, r in local.items() if r["crash"]]
    if stopped:
        text += f"\nStopped without an answer: {json.dumps(stopped)}"
    if crashed:
        text += f"\nCrashed: {json.dumps(crashed)}"
    return text


def run_probe(draft, probe, practice, scored):
    folder = tempfile.mkdtemp(prefix="probe_")
    try:
        write_files(folder, {**draft, PROBE: probe, "practice.json": json.dumps(practice),
                             "scores.json": json.dumps(scored, default=str)})
        return run_script(folder, PROBE, PROBE_SECONDS)[1][-PROBE_CHARS:]
    except Exception as exc:
        return f"the probe could not be run: {exc!r}"
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def write_files(folder, files):
    for name, text in files.items():
        with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
            f.write(text)


def set_limits():
    for kind, amount in ((resource.RLIMIT_AS, SCRIPT_MEMORY), (resource.RLIMIT_FSIZE, SCRIPT_OUTPUT)):
        try:
            resource.setrlimit(kind, (amount, amount))
        except (ValueError, OSError):
            pass  # a stricter limit is already in force


def run_script(folder, name, seconds):
    """Run a script in its folder. Returns (it ended well, the end of its output)."""
    path = os.path.join(folder, "output.txt")
    with open(path, "wb") as out:
        proc = subprocess.Popen([sys.executable, "-u", name], cwd=folder, stdin=subprocess.DEVNULL, stdout=out,
                                stderr=subprocess.STDOUT, start_new_session=True,
                                preexec_fn=set_limits if resource else None)
        try:
            good, ending = proc.wait(timeout=seconds) == 0, ""
        except subprocess.TimeoutExpired:
            good, ending = False, f"\n(stopped after {seconds} seconds)"
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)  # whatever it started goes too
            except (OSError, AttributeError):
                pass
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    with open(path, "rb") as f:
        f.seek(max(0, os.path.getsize(path) - 20_000))
        return good, f.read().decode("utf-8", "replace") + ending


# ---------------------------------------------------------------- what the requests say


def clip(text, limit):
    if len(text) <= limit:
        return text
    return f"{text[:limit // 2]} ...[{len(text) - limit} characters cut]... {text[-(limit // 2):]}"


# ---------------------------------------------------------------- writing the next improver

def rewrite(files, record, api):
    request = "\n".join([IMPROVER % record["budget"], "\nTHE PROGRAM", show(files), "\nITS LAST JOB",
                         clip(json.dumps(record), 30_000)])
    accepted, feedback = files, ""
    for _ in range(2):
        changed = parse_files(api.ask(request + feedback) or "")
        candidate = {**accepted, **changed}
        problem = check(changed) or check_improver(candidate)
        if problem is None:
            accepted = candidate
            feedback = ("\n\nYOUR DRAFT\n" + show(candidate) + "\nIt passed a dry run with a fake api. Look it over for "
                        "mistakes and weak spots, and write the final version.")
        elif changed:
            feedback = ("\n\nYOUR DRAFT\n" + show(changed) + f"\nIt was unusable: {clip(problem, 5000)}\n"
                        "Repair it and write the final version, all changed files complete.")
        else:
            feedback = f"\n\nYour last reply was unusable: {problem}"
    return accepted


DRY_RUN = '''\
import contextlib
import io
import json
import improve

MARK = "=" * 3
SOLVER = "def solve(puzzle):\\n    return puzzle\\n"
GOOD = f"notes\\n{MARK} FILE: solve.py {MARK}\\n{SOLVER}{MARK} END {MARK}\\n"
PROBE_ONLY = f"{MARK} FILE: probe.py {MARK}\\nprint('probe ran')\\n{MARK} END {MARK}\\n"
PROBED = GOOD + PROBE_ONLY
SWITCHED = (f"notes\\n{MARK} FILE: solve.py {MARK}\\nWIDTH = 1\\n{SOLVER}{MARK} END {MARK}\\n"
            f"{MARK} FILE: switches.json {MARK}\\n" + '[{"WIDTH": 2}, {"NONE": 1}, {"WIDTH": null}, 5]'
            + f"\\n{MARK} END {MARK}\\n")
BROKEN = f"notes\\n{MARK} FILE: solve.py {MARK}\\ndef solve(:\\n{MARK} END {MARK}\\n"
USELESS = f"{MARK} FILE: improve.py {MARK}\\nx = 1\\n{MARK} END {MARK}\\n"


class Api:
    def __init__(self, reply, calls=4, trials=400):
        self.reply, self.calls_left, self.trials_left, self.runs = reply, calls, trials, 0

    def ask(self, prompt):
        assert isinstance(prompt, str)
        if self.calls_left <= 0:
            return None
        self.calls_left -= 1
        return self.reply

    def ask_many(self, prompts):
        return [self.ask(p) for p in prompts]

    def try_out(self, files, ids):
        assert "solve.py" in files
        ids = list(ids)[:self.trials_left]
        self.trials_left -= len(ids)
        self.runs += 1
        results = [{"id": i, "submitted": None if n % 3 else [n], "score": (n + self.runs) % 3 / 2}
                   for n, i in enumerate(ids)]
        return {"results": results, "error": "ValueError: x" if self.runs % 2 else None, "log": "text"}


practice = [{"id": f"p{n}", "puzzle": {"n": n}, "answer": [n]} for n in range(40)]
for reply in (GOOD, PROBED, SWITCHED, PROBE_ONLY, BROKEN, "nothing useful", None):
    api = Api(reply)
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        made = improve.improve({"solve.py": "def solve(puzzle):\\n    return None\\n"}, "A world.", practice, api)
    printed = printed.getvalue()
    print(printed)
    # errors that improve() catches and survives are bugs all the same
    for sign in ("stopped early", "could not be handled", "no facts about the scoring"):
        assert sign not in printed, "improve() caught an error of its own: " + printed[-2000:]
    assert isinstance(made, dict) and "solve.py" in made, "improve() returned no solve.py"
    assert all(isinstance(t, str) for t in made.values()), "improve() returned something other than text"
    compile(made["solve.py"], "solve.py", "exec")
    if reply in (GOOD, PROBED, SWITCHED):
        assert api.runs > 1, "improve() did not go on trying drafts"
        assert SOLVER.strip() in made["solve.py"], "improve() did not return the draft it was given"
own = {"improve.py": open("improve.py", encoding="utf-8").read()}
record = {"drafts": [{"puzzles": 40, "score": 0.5, "error": None}], "score_on_new_puzzles": 0.5, "error": None,
          "budget": {"calls": 4, "trials": 400}}
for reply in (None, USELESS):
    made = improve.rewrite(own, record, Api(reply, 2, 0))
    assert isinstance(made, dict) and "improve.py" in made, "rewrite() returned no improve.py"
'''


def check_improver(files):
    """Run a candidate improver against a fake api. Returns the problem or None."""
    if "improve.py" not in files:
        return "improve.py is missing"
    if any(not re.fullmatch(r"improve\w*\.py", name) for name in files):
        return "file names must start with improve and end in .py"
    if len(files) > 10 or sum(len(t.encode()) for t in files.values()) > 100_000:
        return "more than 10 files or 100 KB"
    folder = tempfile.mkdtemp(prefix="dry_")
    try:
        write_files(folder, {**files, "dry_run.py": DRY_RUN})
        good, output = run_script(folder, "dry_run.py", 200)
        return None if good else "a dry run with a fake api failed:\n" + output[-4000:]
    except Exception as exc:
        return f"the dry run could not be made: {exc!r}"
    finally:
        shutil.rmtree(folder, ignore_errors=True)


# ---------------------------------------------------------------- files in requests and replies

def show(files):
    return "\n".join(f"=== FILE: {name} ===\n{text}\n{END}" for name, text in sorted(files.items()))


def parse_files(reply, lenient=False):
    """Read the files in a reply. If lenient, a file may lack its end line."""
    stop = f"(?:^{END}|(?=^=== FILE: \\S+ ===)|\\Z)" if lenient else f"^{END}"
    found = re.findall(r"^=== FILE: (\S+) ===[ \t]*\n(.*?)" + stop, reply.replace("\r\n", "\n"), flags=re.S | re.M)
    return {name: unfence(text) for name, text in found}


def unfence(text):
    fenced = re.fullmatch(r"\s*```\w*\n(.*?)\n?```\s*", text, flags=re.S)
    return fenced.group(1) + "\n" if fenced else text


def check(changed):
    if not changed:
        return "no files found in the required form"
    for name, text in changed.items():
        try:
            compile(text, name, "exec")
        except (SyntaxError, ValueError) as exc:
            return f"{name} does not compile: {exc}"
    return None


def tool_output(state, tested):
    best = state["best"]
    parts = [describe(best["files"], best["report"], tested, best["score"]), local_summary(best, tested)]
    levels = {}
    for n, p in enumerate(tested):
        if best["scores"].get(p["id"], 0) < 0.999:
            levels.setdefault(n % LEVELS, []).append((n, p))
    order = sorted((rank, level, n) for level, group in levels.items() for rank, (n, _) in enumerate(group))
    for _, _, n in order[:15]:
        i = tested[n]["id"]
        r = best["local"].get(i)
        if r and (r["crash"] or r["printed"].strip()):
            parts.append(f"{i}{local_line(r)}")
    for a in state["attempts"]:
        if a is not best and a["local"]:
            parts.append("\nANOTHER ATTEMPT\n" + local_summary(a, tested))
        if a["probe"]:
            parts.append(f"{PROBE} printed:\n{a['probe'] if a is best else a['probe'][-4000:]}")
    return "\n".join(p for p in parts if p)
