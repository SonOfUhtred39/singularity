"""The improver."""

import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

PERFECT = 0.9999
PROBE = "probe.py"
PROBE_SECONDS = 120
PROBE_CHARS = 16000
VARIANTS = ("solve_b.py", "solve_c.py", "solve_d.py", "solve_e.py")
USUAL_VARIANTS = 2  # in every round but the last, which may use all the trials that are left
LOCAL_SECONDS = 45  # for timing one draft here
WORK_SECONDS = 540  # for all timing and probing of one job; the improver itself gets 600
END = "=" * 3 + " END " + "=" * 3  # spelled out nowhere, so this file can be sent and parsed like any other

FORM = f"""\
Reply with every file you want to change or add, complete, in exactly this form and nothing after it:
=== FILE: name.py ===
<full source>
{END}
Files you leave out stay as they are."""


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

Calls are the scarce resource, so ask what each one learns and passes on. A crash loses everything: keep what
works, prefer a few sound changes to many clever ones, and trace the new code by hand before you answer.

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

Probe: you may also send a file named {PROBE}. It is not part of the solver. It is run once, after your draft
has been tried, for up to {PROBE_SECONDS} seconds of real time on 2 cores with 700 MB of memory, and what it prints (up to {PROBE_CHARS} characters) is shown to the next session. In its working directory are your solver's files, to
import, practice.json (all practice puzzles, a list of {{"id", "puzzle", "answer"}}), results.json
({{id: {{"submitted", "score"}}}} for your draft) and scored.json (a list of {{"id", "submitted", "score"}} with every
different answer that any version so far has given).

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
    state = {"best": dict(files), "score": -1.0, "results": {}, "worked": 0.0, "answers": []}
    try:
        build(files, world, practice, api, state)
    except Exception as exc:  # whatever happens, hand over the best solver so far
        print(f"improve stopped early: {exc!r}")
    return state["best"]


def build(files, world, practice, api, state):
    rounds = api.calls_left
    size = min(len(practice), api.trials_left // max(1, rounds))
    tried = practice[:max(1, size)]
    ids = [p["id"] for p in tried]
    request = build_request(files, world, practice)
    standing = note = probed = earlier = ""
    for number in range(1, rounds + 1):
        if api.calls_left <= 0 or api.trials_left < len(ids):
            break
        spare = spare_variants(api, len(ids))
        perfect = state["score"] > PERFECT
        reply = ask(api, request + earlier + standing + note + probed + closing(spare, perfect))
        last = api.calls_left <= 0
        if probed:
            head, text = probed.split(":\n", 1)
            earlier += head + ":\n" + clip(text, 5000)
        # a stray file with another kind of name must not spoil the whole reply
        changed = {name: text for name, text in parse_files(reply).items() if re.fullmatch(r"\w+\.py", name)}
        probe = changed.pop(PROBE, None)
        if perfect and reply and not changed and not probe:
            break  # the review found nothing to change
        variants = take_variants(changed)
        changed = rescue(changed, variants)
        problem = check(changed) or too_big({**state["best"], **changed})
        if problem:
            note = "" if probe and not changed else f"\n\nYour last reply was unusable: {problem}"
            probed = ""
            if probe and not last:
                probed = work(state, PROBE_SECONDS, probe_report, probe, state["best"], practice, state["results"],
                              state["answers"])
            continue

        # try the solver, then its variants as far as the trials go
        attempts = [attempt("solve.py", changed, state["best"], ids, api)]
        for name, text in list(variants.items())[:spare]:
            if api.trials_left < len(ids):
                break
            if check({name: text}) is None:
                attempts.append(attempt(name, {**changed, "solve.py": text}, state["best"], ids, api))
        chosen = max(attempts, key=lambda a: a["score"])  # the first of equals
        draft, report, score = chosen["draft"], chosen["report"], chosen["score"]
        results = {r["id"]: r for r in report["results"]}
        for a in attempts:
            for r in a["report"]["results"]:
                entry = {"id": r["id"], "submitted": r["submitted"], "score": r["score"]}
                if entry not in state["answers"]:
                    state["answers"].append(entry)

        if score >= state["score"]:
            state["best"], state["score"], state["results"] = draft, score, results
            if last:
                break
            standing = describe(draft, report, tried, score) + work(state, LOCAL_SECONDS, local_report, draft, tried, score)
            note = ""
        else:
            if last:
                break
            note = f"\n\nYour last attempt at a better version scored {score:.2f} and was dropped. First error: {report['error']}"
        probed = ""
        if probe:
            probed = work(state, PROBE_SECONDS, probe_report, probe, draft, practice, results, state["answers"])


def ask(api, prompt):
    """Ask once. A call that fails counts as an empty reply."""
    try:
        return api.ask(prompt) or ""
    except Exception as exc:
        print(f"a call failed: {exc!r}")
        return ""


def attempt(name, changed, base, ids, api):
    """Try one version of the solver on the practice puzzles."""
    draft = {**base, **changed}
    try:
        report = api.try_out(draft, ids)
    except Exception as exc:
        report = {"results": [], "error": f"the try-out failed: {exc!r}", "log": ""}
    found = {r["id"]: r["score"] or 0 for r in report["results"]}
    scores = {i: found.get(i, 0) for i in ids}
    return {"name": name, "changed": changed, "draft": draft, "report": report, "scores": scores,
            "score": sum(scores.values()) / len(ids)}


def spare_variants(api, size):
    """How many variants the next reply may bring, keeping enough trials for the rounds after it."""
    later = api.calls_left - 1
    if later > 0:
        most, reserve = USUAL_VARIANTS, later + USUAL_VARIANTS  # variants help most in the last round
    else:
        most, reserve = len(VARIANTS), 0
    return max(0, min(most, api.trials_left // size - 1 - reserve))


def take_variants(changed):
    """Take the variants of solve.py out of the changed files."""
    variants = {}
    for name in VARIANTS:
        used = re.compile(r"\b(?:import|from)\s+" + name[:-3] + r"\b")
        if name in changed and not any(used.search(t) for n, t in changed.items() if n != name):
            variants[name] = changed.pop(name)
    if variants and not changed:  # only variants came: the first one is the solver
        changed["solve.py"] = variants.pop(next(iter(variants)))
    return variants


def rescue(changed, variants):
    """If solve.py is broken but one of its variants is sound, let the variant take its place."""
    if "solve.py" not in changed or check(changed) is None:
        return changed
    for name in list(variants):
        repaired = {**changed, "solve.py": variants[name]}
        if check(repaired) is None:
            del variants[name]
            return repaired
    return changed


def work(state, seconds, task, *args):
    """Do a task that takes about that long at most, unless the time for such work has run out."""
    if state["worked"] + seconds > WORK_SECONDS:
        return ""
    start = time.monotonic()
    try:
        return task(*args)
    except Exception as exc:
        print(f"{task.__name__} failed: {exc!r}")
        return ""
    finally:
        state["worked"] += time.monotonic() - start


def closing(spare, perfect):
    text = ""
    if perfect:
        text += "\n\nIf nothing needs changing, reply with a short note and no files."
    if spare > 0:
        names = ", ".join(VARIANTS[:spare])
        text += (f"\n\nVariants: besides solve.py you may send up to {spare} more: {names}. Each is a full replacement "
                 "for solve.py that also defines solve(puzzle). All are tried on the practice puzzles, and the best "
                 "takes the place of solve.py; they must not import solve or one another.")
    return text


# ---------------------------------------------------------------- running things here

LIMIT = """\
import resource as _r
def _limit(kind, most):
    try:
        _r.setrlimit(kind, (most, most))
    except (ValueError, OSError):
        pass
_limit(_r.RLIMIT_AS, %d << 20)
_limit(_r.RLIMIT_FSIZE, 1 << 25)
"""

TIMED = LIMIT % 450 + """\
_limit(_r.RLIMIT_CPU, 3)
import json, sys, time
puzzle = json.load(sys.stdin)
from solve import solve
solve(puzzle)
print("\\n@@cpu", time.process_time(), flush=True)
"""

PROBING = LIMIT % 700 + """\
import runpy
runpy.run_path("probe.py", run_name="__main__")
"""


def run(code, folder, seconds, given=""):
    """Run Python code in a folder. Returns what it printed and whether it ran out of time."""
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as source:
        source.write(given.encode())
        source.seek(0)
        # -u: what was printed before a stop must not be lost in a buffer
        process = subprocess.Popen([sys.executable, "-u", "-c", code], cwd=folder, stdin=source, stdout=out,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        late = False
        try:
            process.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            late = True
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except OSError:
            pass
        process.wait()
        out.seek(0)
        return out.read(2_000_000).decode(errors="replace"), late


def write_files(folder, files):
    for name, text in files.items():
        with open(os.path.join(folder, os.path.basename(name)), "w", encoding="utf-8") as f:
            f.write(text)


def local_report(draft, tried, score):
    """Processor time and crashes per puzzle, which try_out does not tell."""
    stop = time.monotonic() + LOCAL_SECONDS
    with tempfile.TemporaryDirectory() as folder:
        write_files(folder, draft)

        def one(p):
            if time.monotonic() > stop:
                return None
            return p["id"], *run(TIMED, folder, 6, json.dumps(p["puzzle"]))

        with ThreadPoolExecutor(2) as pool:
            runs = [r for r in pool.map(one, tried) if r]
    times, broken = {}, []
    for i, text, _ in runs:
        found = re.findall(r"^@@cpu ([\d.]+)", text, flags=re.M)
        if found:
            times[i] = round(float(found[-1]), 2)
        else:
            broken.append((i, text.strip()[-1200:] or "stopped, out of time or memory"))
    if not times and score > 0:
        return ""  # it works in the try-out, so the trouble is with this machine
    parts = [f"\n\nTIMING. {len(runs)} puzzles were run again on another machine."]
    if times:
        slow = {i: t for i, t in times.items() if t > 1.6}
        parts.append(f"Processor seconds: median {sorted(times.values())[len(times) // 2]}, "
                     f"most {max(times.values())}. Close to the limit or over it: {json.dumps(slow)}")
    if broken:
        parts.append(f"No answer on {[i for i, _ in broken]}. For example:")
        parts += [f"{i}: {text}" for i, text in broken[:3]]
    return "\n".join(parts)


def probe_report(probe, draft, practice, results, answers):
    with tempfile.TemporaryDirectory() as folder:
        write_files(folder, {**draft, PROBE: probe, "practice.json": json.dumps(practice),
                             "results.json": json.dumps(results), "scored.json": json.dumps(answers)})
        text, late = run(PROBING, folder, PROBE_SECONDS)
    ending = f"\n(stopped after {PROBE_SECONDS} seconds)" if late else ""
    return f"\n\n{PROBE} printed:\n{clip(text, PROBE_CHARS)}{ending}"


# ---------------------------------------------------------------- writing the next improver

REHEARSAL = """\
import json, sys
sys.path.insert(0, ".")
import improve
END = "=" * 3 + " END " + "=" * 3
SOLVE = "def solve(puzzle):\\n    return puzzle * %d\\n"
HEAD = "=== FILE: %s ===\\n"

class Api:
    def __init__(self, calls, trials):
        self.calls_left, self.trials_left, self.n = calls, trials, 0
    def ask(self, prompt):
        assert isinstance(prompt, str)
        if self.calls_left <= 0:
            return None
        self.calls_left -= 1
        self.n += 1
        return self.reply()
    def reply(self):
        if self.n == 2:
            return "no files here"
        reply = "Notes.\\n" + HEAD % "solve.py" + SOLVE % min(self.n, 2) + END
        if self.n == 1:
            reply += "\\n" + HEAD % "solve_b.py" + SOLVE % 0 + END
            reply += "\\n" + HEAD % "probe.py" + "print('probed')\\n" + END
        return reply
    def ask_many(self, prompts):
        return [self.ask(p) for p in prompts]
    def try_out(self, files, ids):
        ids = list(ids)
        assert len(ids) <= self.trials_left
        self.trials_left -= len(ids)
        space = {}
        exec(files["solve.py"], space)
        results = []
        for i in ids:
            n = int(i[1:])
            said = space["solve"](n)
            results.append({"id": i, "submitted": said, "score": float(said == 2 * n)})
        return {"results": results, "error": None, "log": ""}

class Easy(Api):
    def reply(self):
        if self.n > 1:
            return "Nothing to change."
        return "Notes.\\n" + HEAD % "solve.py" + SOLVE % 2 + END

practice = [{"id": "p%d" % n, "puzzle": n, "answer": 2 * n} for n in range(1, 41)]
start = {"solve.py": "def solve(puzzle):\\n    return None\\n"}
made = improve.improve(dict(start), "Double the number.", practice, Api(4, 400))
assert isinstance(made, dict) and isinstance(made.get("solve.py"), str), "improve() returned no solver"
space = {}
exec(made["solve.py"], space)
assert space["solve"](3) == 6, ("improve() did not return the best solver. The first reply held a bad one and a "
                                "probe.py, the second no files, the later ones a perfect solver")
made = improve.improve(dict(start), "Double the number.", practice, Easy(4, 400))
space = {}
exec(made["solve.py"], space)
assert space["solve"](3) == 6, ("improve() did not return the best solver. The first reply held a perfect one, "
                                "the later ones no files")
made = improve.improve(dict(start), "Double the number.", practice, Api(0, 400))
assert isinstance(made, dict) and "solve.py" in made, "improve() without replies must return the old solver"
record = {"drafts": [], "score_on_new_puzzles": 0.5, "error": None, "budget": {"calls": 4, "trials": 400}}
own = {"improve.py": open("improve.py", encoding="utf-8").read()}
kept = improve.rewrite(dict(own), record, Api(0, 0))
assert isinstance(kept, dict) and "improve.py" in kept, "rewrite() without replies must return the old files"
print("@@rehearsed")
"""


def rewrite(files, record, api):
    budget = {"calls": 4, "trials": 400, **(record.get("budget") or {})}
    request = "\n".join([IMPROVER % budget, "\nTHE PROGRAM", show(files), "\nITS LAST JOB",
                         clip(json.dumps(record), 30000)])
    good, feedback, passed = dict(files), "", 0
    for _ in range(3):
        reply = ask(api, request + feedback)
        if not reply:
            break
        changed = parse_files(reply)
        if passed and not changed:
            break  # the review found nothing to change
        draft = {**good, **changed}
        problem = check(changed) or check_improver(draft)
        if problem:
            feedback = f"\n\nYOUR LAST REPLY was unusable: {problem}"
            if changed:
                feedback += "\nIts files:\n" + show(changed)
            if passed:
                feedback += "\n\nThe version before it, which works and which your files will be added to:\n" + show(good)
            continue
        good, passed = draft, passed + 1
        if passed == 2:
            break
        feedback = ("\n\nYOUR DRAFT, which passed a short rehearsal with a stand-in api\n" + show(draft)
                    + "\nLook it over for mistakes and weak spots, and send the files that need changes, complete. "
                      "If none do, reply with a short note and no files.")
    return good


def check_improver(files):
    if any(not re.fullmatch(r"improve\w*\.py", name) for name in files):
        return 'file names must start with "improve" and end in .py'
    problem = too_big(files)
    if problem:
        return problem
    try:
        with tempfile.TemporaryDirectory() as folder:
            write_files(folder, files)
            text, late = run(REHEARSAL, folder, 100)
    except Exception as exc:
        print(f"rehearsal failed to run: {exc!r}")
        return None
    if "@@rehearsed" in text:
        return None
    return "a rehearsal with a stand-in api " + ("took too long" if late else "failed") + ":\n" + text[-3000:]


# ---------------------------------------------------------------- text

def clip(text, room):
    if len(text) <= room:
        return text
    half = room // 2
    return f"{text[:half]}\n[... {len(text) - 2 * half} characters left out ...]\n{text[-half:]}"


def show(files):
    return "\n".join(f"=== FILE: {name} ===\n{text}\n{END}" for name, text in sorted(files.items()))


def parse_files(reply):
    found = {}
    pattern = r"^=== FILE: (\S+) ===[ \t]*\n(.*?)(?:^" + END + r"|\Z)"
    for name, text in re.findall(pattern, reply.replace("\r\n", "\n"), flags=re.S | re.M):
        fenced = re.fullmatch(r"\s*```\w*\n(.*?)\n?```\s*", text, flags=re.S)
        found[name] = fenced.group(1) + "\n" if fenced else text
    return found


def too_big(files):
    if len(files) > 10 or sum(len(t.encode(errors="replace")) for t in files.values()) > 100_000:
        return "more than 10 files or 100 KB in all"
    return None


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
