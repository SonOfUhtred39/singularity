"""An improver of programs.

improve() builds a solver for a world: two independent drafts side by side, then refinements of the best one. Every
request carries the evidence so far: scores by level, failures, how the scoring treated answers that differ from the
examples, notes of earlier sessions, what a local run of the draft showed for each puzzle (time, crash, printed
diagnostics), and the output of an optional probe.py, a script the model may send along to test its ideas on all
practice puzzles and on all answers scored so far. A reply may also name switches: other values for constants in
solve.py. Spare try-outs go into scoring them, and the settings that earn more are kept. Settings that had to wait are
tried on the best draft at the end, if try-outs are left.
rewrite() writes the next improver, and runs each candidate against a fake api before trusting it.
"""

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
SHOWN_CHARS = 70_000  # practice puzzles printed in the request
FAILED_CHARS = 36_000  # details of failed ones
FAILED = 15
RIVAL_CHARS = 40_000  # largest second draft that is printed in full
BROKEN_CHARS = 40_000  # largest unusable reply that is printed for repair
PROBE = "probe.py"
PROBE_SECONDS = 60
PROBE_CHARS = 8_000
SWITCHES = "switches.json"
MOST_SWITCHES = 6  # settings tried for one reply, if the try-outs allow it
RUNNER = "run_one_puzzle.py"
LOCAL_SECONDS = 60  # for one local run over the practice puzzles
LOCAL_TOTAL = 400  # no local run or probe starts after this many seconds of them, to stay within the 10 minutes
PRINTED_CHARS = 500  # what solve() printed on one puzzle
SCRIPT_MEMORY = 700 * 1024 * 1024  # a script that takes more must not bring down the improver
SCRIPT_OUTPUT = 50 * 1024 * 1024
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

How to do well:
- Work out the exact rules first. Check every hypothesis by hand against several of the practice puzzles,
  the hard ones too, before you build on it. The description may leave things out that only the examples show.
- Return answers in the same form and types as in the examples. An example answer may be one of several good
  ones, or the only one accepted: judge which from the description and the scores.
- If the rules allow it, let the program check its own answer against them before returning it.
- If answers can earn partial credit, work out from the description and any scores you see what exactly is
  rewarded. Let the program compute that value itself, and return the answer with the highest one it can find.
- If the answer needs search, choose an algorithm that copes with the hardest level, keep the best valid answer
  found so far, and stop by the clock at about 1.4 seconds in all. Take the starting time inside solve(), not at
  import, so that a test script can call solve() many times. Guard risky parts with try/except so that a crash
  still yields a sensible answer.
- Print a short diagnostic when something unexpected happens: a caught exception, a fallback used, a search cut
  off by the clock, an answer that fails its own check. A later session sees the last {PRINTED_CHARS} characters
  printed on each puzzle that lost points. Printing does not affect the score.
- New puzzles differ from the practice ones. Never store practice answers; prefer general rules to special cases.

Before the files, write short notes (at most 25 lines): the rules you are sure of, the ones you guess, what you
changed and why, and what to try next. A later session sees these notes but nothing else of your thinking.

{FORM}
"""

SWITCHING = f"""
Where you cannot decide between two readings of a rule, two methods or two settings, you may let the real scoring
decide. Make the choice a constant at the top level of solve.py, one per line as NAME = value, set to the value you
believe in, and send a file {SWITCHES} in the same form as the others, holding a JSON list of other settings to try,
for example
[{{"TIES_GO_LEFT": false}}, {{"METHOD": "beam", "WIDTH": 40}}]
The solver is scored on the practice puzzles as sent, then with each setting in turn. A setting that earns more is
kept, and the next ones are tried on top of it. Often only the first one or two are tried, and never more than
{MOST_SWITCHES}, so put the most valuable first. A setting is applied by assigning the constants again at the end of
solve.py: the code must read them when solve() runs, not copy them into default arguments, other constants or other
modules at import. If solve.py already ends with such lines, move their values to the constants themselves and drop
the lines. Use this for real doubts that matter for many puzzles, not for fine tuning. It is optional.
"""

PROBING = f"""
You may also send a file {PROBE}, which is not part of the solver. It is run once, for at most
{PROBE_SECONDS} seconds, after your solver has been scored, in a directory with your solver files and two more:
practice.json, a list of all practice puzzles as {{"id", "puzzle", "answer"}}, and scores.json, a list of the answers
that drafts gave so far, yours included, with the real scores, as {{"draft", "id", "submitted", "score"}}. The next
session sees the last {PROBE_CHARS} characters it prints, but not its source, so let every line say what was tested.
Its best use is what you cannot settle by reading: check each rule you believe, and its rivals, against every known
answer, and print how often each holds and the first few exceptions. If it is not certain how points are given,
compute the score under each plausible formula for every entry of scores.json and print which formula fits. It can
also compare methods or settings, but a solver that uses its full time on every puzzle may not get through all of
them, so take a sample then. Scores and the solver's time per puzzle are measured anyway. Print compactly, the most
important last, and flush as you go. Send it in addition to a complete solver, not instead of one.
"""

ANGLES = [
    "\n\nWrite the first version. Put most of your care into finding the exact rules and following them faithfully.",
    "\n\nWrite the first version. Put most of your care into the strongest method for the hardest level, once the "
    "rules are clear, and into making good use of the time allowed.",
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

A crash of the improver costs everything, so prefer a few sound changes to many clever ones, and keep what works.

{FORM}
"""


# ---------------------------------------------------------------- building a solver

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
    request, shown = build_request(files, world, practice)
    request += SWITCHING
    note = ""
    while api.calls_left > 0 and api.trials_left >= len(tested):
        calls = api.calls_left
        probing = PROBING if calls > 1 else ""
        base = state["best"]["files"] if state["best"] else files
        if not state["attempts"] and not note and calls >= 3:
            replies = api.ask_many([request + probing + angle for angle in ANGLES]) or []
        else:
            standing = describe(state, tested, shown) if state["best"] else ANGLES[0]
            last = "" if calls > 1 else (
                f"\n\nThis is the last session, so send a finished solver. {SWITCHES} is still tried, and the best "
                "setting is what counts in the end.")
            replies = [api.ask(request + probing + standing + note + last)]
        note = ""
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
    settings, complaint = read_switches(reply)
    problem = check(changed)
    if problem and (changed or not (probe or settings)):
        return unusable(reply, changed, problem)
    draft = {**base, **changed}
    if not changed and not settings:  # only an experiment
        output = timed(state, run_probe, draft, probe, practice, scored_answers(state)) if api.calls_left > 0 else ""
        return f"\n\nAN EXPERIMENT\nNotes: {notes_of(reply)}\nIt printed:\n{output or '(nothing)'}"
    if api.trials_left < len(tested):
        return ""
    attempt = {"files": draft, "notes": notes_of(reply), "probe": "", "local": {}, "untried": [],
               "switches": [complaint] if complaint else [], **score(draft, tested, api)}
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
        label = clip(json.dumps(setting), 400)
        source = attempt["files"].get("solve.py", "")
        present = constants(source)
        unknown = [k for k in setting if k not in present]
        if unknown:
            attempt["switches"].append(
                f"{label}: not tried, solve.py has no line at its top level that starts with NAME = for {unknown}")
            continue
        if all(present[k] == repr(v) for k, v in setting.items()):
            attempt["switches"].append(f"{label}: not tried, solve.py has these values already")
            continue
        if allowed <= 0:
            attempt["switches"].append(f"{label}: not tried, no try-outs to spare")
            attempt["untried"].append(setting)
            continue
        lines = "".join(f"{k} = {v!r}\n" for k, v in setting.items())
        draft = {**attempt["files"], "solve.py": source.rstrip("\n") + "\n\n# setting chosen by trial\n" + lines}
        problem = check({"solve.py": draft["solve.py"]})
        if problem:
            attempt["switches"].append(f"{label}: not tried, {problem}")
            continue
        allowed -= 1
        result = score(draft, tested, api)
        attempt["reports"].append(result["report"])
        better = result["score"] > attempt["score"] + 1e-6
        attempt["switches"].append(
            f"{label}: {result['score']:.3f} ({by_level(result, tested)}) against {attempt['score']:.3f} without it, "
            + ("kept, the lines are at the end of solve.py" if better else "not kept"))
        if better:
            attempt.update(result, files=draft)


def unusable(reply, changed, problem):
    """Tell the next session about a reply that failed, with its files if a small repair may save them."""
    text = f"\n\nAn earlier reply was unusable: {problem}"
    code = show(changed)
    if changed and len(code) <= BROKEN_CHARS:
        text += (f"\nIts notes:\n{notes_of(reply)}\nIts files, never tried. Repair and use them if the idea is good:\n"
                 f"{code}\n(end of the unusable reply)")
    return text


def solver_files(reply):
    found = parse_files(reply, lenient=True)
    return {name: text for name, text in found.items() if re.fullmatch(r"\w+\.py", name)}


def notes_of(reply):
    return clip(re.split(r"^=== FILE: ", reply or "", maxsplit=1, flags=re.M)[0].strip(), 4000) or "(none)"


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

def build_request(files, world, practice):
    blocks, shown, used = [], set(), 0
    for n, p in enumerate(practice):
        block = show_puzzle(p, n)
        if blocks and used + len(block) > SHOWN_CHARS:
            continue
        blocks.append(block)
        shown.add(p["id"])
        used += len(block)
    parts = [SOLVER, "\nTHE WORLD\n" + world, "\nTHE FILES AT THE START", show(files),
             f"\nPRACTICE PUZZLES, {len(blocks)} of {len(practice)}. They come in five levels of difficulty, in turn."]
    return "\n".join(parts + blocks) + "\n(end of the practice puzzles)\n", shown


def show_puzzle(p, n):
    return (f"--- {p['id']} (level {n % LEVELS + 1})\npuzzle: {json.dumps(p['puzzle'])}\n"
            f"answer: {json.dumps(p['answer'])}")


def by_level(attempt, tested):
    levels = {}
    for n, p in enumerate(tested):
        levels.setdefault(n % LEVELS + 1, []).append(attempt["scores"].get(p["id"], 0))
    return ", ".join(f"level {k}: {sum(v) / len(v):.2f}" for k, v in sorted(levels.items()))


def switch_summary(attempt):
    if not attempt["switches"]:
        return ""
    return f"Its {SWITCHES}, tried with the real scoring:\n" + "\n".join(attempt["switches"])


def scoring_facts(state, tested):
    """How the real scoring treated answers equal to the example and answers that differ from it."""
    known = {p["id"]: json.dumps(p["answer"], sort_keys=True, default=str) for p in tested}
    seen, same, other = set(), Counter(), Counter()
    for r in scored_answers(state):
        if r["submitted"] is None or r["id"] not in known:
            continue
        said = json.dumps(r["submitted"], default=str)
        if (r["id"], said) in seen:
            continue
        seen.add((r["id"], said))
        equal = said == known[r["id"]] or r["submitted"] == json.loads(known[r["id"]])
        (same if equal else other)[f"{r['score']:.2f}"] += 1

    def listing(counts):
        return ", ".join(f"{s} ({n} times)" for s, n in counts.most_common(12)) or "none seen"

    return ("What the real scoring gave over all attempts, each different answer counted once:\n"
            f"answers equal to the example answer: {listing(same)}\n"
            f"answers that differ from it: {listing(other)}")


def describe(state, tested, shown):
    best = state["best"]
    report = best["report"]
    parts = [f"\n\nTHE BEST DRAFT SO FAR scored {best['score']:.3f} out of 1 on {len(tested)} practice puzzles "
             f"({by_level(best, tested)}). The draft:", show(best["files"]),
             f"Notes of the session that wrote it:\n{best['notes']}"]
    if report.get("error"):
        parts.append(f"First error: {clip(str(report['error']), 3000)}")
    if report.get("log"):
        parts.append(f"It printed: {clip(str(report['log']), 3000)}")
    parts += [text for text in (local_summary(best, tested), switch_summary(best)) if text]
    if best["probe"]:
        parts.append(f"Its {PROBE} printed:\n{best['probe']}")
    parts.append("Score per puzzle: " + json.dumps({i: round(s, 2) for i, s in best["scores"].items()}))
    try:
        parts.append(scoring_facts(state, tested))
    except Exception as exc:  # only extra evidence
        print(f"no facts about the scoring: {exc!r}")
    parts += failures(state, tested, shown)
    parts += others(state, tested)
    if best["score"] > 0.999:
        parts.append("\nIt solves all practice puzzles. Look for what could go wrong on new ones: rules guessed from "
                     "few examples, larger inputs, slow cases, odd inputs. Fix those and keep the rest.")
    else:
        parts.append("\nWrite a better version. First find out why points are lost: a wrong or missing rule, a bug, a "
                     "weak method or lack of time. Trace a failed puzzle by hand and go for the cause that costs the "
                     "most points over all levels. Where a score lies between 0 and 1, work out how it follows from "
                     "the answer given, and aim the program at exactly that. Treat the notes as claims, not facts: a "
                     "rule that a known answer contradicts is wrong. Check a changed rule against puzzles that are "
                     "solved now, too. If small repairs have stopped helping, replace the method. Keep what works.")
    return "\n".join(parts)


def failures(state, tested, shown):
    best = state["best"]
    submitted = {r["id"]: r.get("submitted") for r in best["report"]["results"]}
    levels = {}
    for n, p in enumerate(tested):
        if best["scores"].get(p["id"], 0) < 0.999:
            levels.setdefault(n % LEVELS, []).append((n, p))
    order = sorted((rank, level, n) for level, group in levels.items() for rank, (n, _) in enumerate(group))
    if not order:
        return []
    parts, used = [f"\nPUZZLES THAT LOST POINTS, some of {len(order)}:"], 0
    for _, _, n in order[:FAILED]:  # from every level, the easiest first
        p = tested[n]
        if p["id"] in shown:
            head = (f"--- {p['id']} (level {n % LEVELS + 1}, puzzle printed above)\n"
                    f"answer: {clip(json.dumps(p['answer']), 3000)}")
        else:
            head = show_puzzle(p, n)
        block = (f"{head}\nscore {best['scores'].get(p['id'], 0):.2f}, the draft said: "
                 f"{clip(json.dumps(submitted.get(p['id']), default=str), 3000)}{better_answer(state, p['id'])}"
                 f"{local_line(best['local'].get(p['id']))}")
        if used and used + len(block) > FAILED_CHARS:
            continue
        parts.append(block)
        used += len(block)
    return parts


def better_answer(state, puzzle_id):
    """The answer of another attempt that earned more on this puzzle, as text to add to its block."""
    best = state["best"]
    rivals = [a for a in state["attempts"] if a is not best]
    if not rivals:
        return ""
    rival = max(rivals, key=lambda a: a["scores"].get(puzzle_id, 0))
    points = rival["scores"].get(puzzle_id, 0)
    if points <= best["scores"].get(puzzle_id, 0) + 0.005:
        return ""
    said = next((r.get("submitted") for r in rival["report"]["results"] if r["id"] == puzzle_id), None)
    return f"\nanother attempt scored {points:.2f} with: {clip(json.dumps(said, default=str), 1500)}"


def others(state, tested):
    best, parts = state["best"], []
    rivals = [a for a in state["attempts"] if a is not best]

    def gain(a):
        return sum(max(0, s - best["scores"].get(i, 0)) for i, s in a["scores"].items())

    for a in rivals:
        better = [i for i, s in a["scores"].items() if s > best["scores"].get(i, 0) + 0.005]
        parts.append(f"\nANOTHER ATTEMPT scored {a['score']:.3f} ({by_level(a, tested)}). It did better than the best "
                     f"draft on: {json.dumps(better)}. First error: {clip(str(a['report'].get('error')), 800)}\n"
                     f"Its notes:\n{a['notes']}")
        parts += [text for text in (local_summary(a, tested), switch_summary(a)) if text]
        if a["probe"]:
            parts.append(f"Its {PROBE} printed:\n{a['probe'][-4000:]}")
    if rivals:
        rival = max(rivals, key=gain)
        code = show(rival["files"])
        if gain(rival) >= 0.5 and len(code) <= RIVAL_CHARS:
            parts.append(f"\nThe attempt that scored {rival['score']:.3f} has strengths the best draft lacks. Take over "
                         "what is better in it. If the program can judge answers itself, it may run both methods "
                         "within the time limit and return the better answer. Its files:\n"
                         f"{code}\n(end of the other attempt)")
    return parts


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
