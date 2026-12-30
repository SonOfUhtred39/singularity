"""The improver."""

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

PROBE_SECONDS = 90
PROBE_CHARS = 12000
LOCAL_PUZZLES = 40  # at most this many puzzles run locally per draft, for timings and tracebacks
LOCAL_SECONDS = 400  # no new local work after this much of it, out of the 10 minutes there are
MANY_CALLS = 6  # from this many calls on, the first round has two independent drafts
REVIEWS = 2  # at most this many reviews of a draft that solves every practice puzzle
PERFECT = 0.9999
REHEARSING = "IMPROVER_REHEARSAL"  # set in the environment during a rehearsal, where errors must not be hidden
END = "=" * 3 + " END " + "=" * 3  # spelled out nowhere, so this file can be sent and parsed like any other

FORM = f"""\
Reply with every file you want to change or add, complete, in exactly this form and nothing after it:
=== FILE: name.py ===
<full source>
{END}
Files you leave out stay as they are."""


VARIANTS = """
You may let the practice puzzles decide: put the choice in a file settings.py that the solver imports, and add up to %d alternative version(s) of that file
named settings_2.py, settings_3.py. Each is tried in the place of settings.py, and only the version that scores best
is kept, under the name settings.py. The solver must never import the numbered files.
"""

PROBE = f"""
You may also add a file named probe.py. It is not part of the solver. It is run once, in a folder with your solver files and practice.json (the list of ALL practice
puzzles, each {{"id", "puzzle", "answer"}}), for at most {PROBE_SECONDS} seconds on 2 cores, and what it prints (up to {PROBE_CHARS} characters) is shown in the next request.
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

{FORM}
"""

RECORD_NOTE = """
(Each entry of "drafts" is one try-out. Fewer drafts than calls means that calls were lost: no reply, an unusable one,
a reply with only a probe, or an error inside the improver.)"""

local = {"spent": 0.0}  # seconds of local work in this job


# ---------------------------------------------------------------- improve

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
    if not practice:
        return files
    local["spent"] = 0.0
    attempts = []
    try:
        search(files, world, practice, api, attempts)
    except Exception:
        report_error()  # and still return the best solver found so far
    best = best_of(attempts)
    return best["files"] if best else files


def report_error():
    """Inside an except block: raise again in a rehearsal, else only print."""
    if os.environ.get(REHEARSING):
        raise
    traceback.print_exc()


def search(files, world, practice, api, attempts):
    size = min(len(practice), max(1, api.trials_left // max(1, api.calls_left)))
    tested = practice[:size]
    request = build_request(files, world, practice)
    note = ""

    # First round: a draft, or independent ones if there are calls enough to refine the best of them well.
    width = 2 if api.calls_left >= MANY_CALLS else 1
    spare = api.trials_left // size - api.calls_left
    extra = max(0, min(2, spare // width))
    opening = request + (VARIANTS % extra if extra else "") + (PROBE if api.calls_left > width else "")
    try:
        replies = api.ask_many([opening for _ in range(width)]) or []
    except Exception:
        report_error()
        replies = []
    for n, reply in enumerate(replies):
        waiting = len(replies) - n - 1
        try:
            note = take(reply, files, tested, practice, api, attempts, extra, waiting) or note
        except Exception:
            report_error()

    # Then refinements of the best draft, or reviews of one that solves everything.
    reviews = 0
    for _ in range(max(0, api.calls_left)):
        if api.calls_left <= 0 or api.trials_left < size:
            break
        best = best_of(attempts)
        perfect = bool(best) and best["score"] > PERFECT
        if perfect:
            if reviews >= REVIEWS:
                break
            reviews += 1
        extra = 0 if perfect else max(0, min(2, api.trials_left // size - api.calls_left))
        prompt = request + (VARIANTS % extra if extra else "") + (PROBE if api.calls_left > 1 else "")
        if best:
            try:
                prompt += describe(best["files"], best["report"], tested, best["score"]) + tool_output(best, attempts)
            except Exception:
                report_error()
                prompt += f"\n\nTHE BEST DRAFT SO FAR scored {best['score']:.2f} out of 1.\n" + show(best["files"])
        prompt += note
        try:
            reply = api.ask(prompt)
            note = take(reply, best["files"] if best else files, tested, practice, api, attempts, extra, 0)
        except Exception:
            report_error()
            note = ""


def tool_output(best, attempts):
    parts = []
    if best["local"]:
        parts.append("\nProcessor seconds per puzzle in a local run: "
                     + ", ".join(f"{i}: {seconds}" for i, (seconds, _) in best["local"].items()))
        bad = [(i, t) for i, (_, t) in best["local"].items() if t and best["scores"][i] < PERFECT][:12]
        lucky = [(i, t) for i, (_, t) in best["local"].items() if t and best["scores"][i] >= PERFECT][:3]
        parts += [f"{i} in a local run: {trouble}" for i, trouble in bad + lucky]
    parts += [f"\nOUTPUT OF THE PROBE:\n{a['probe']}" for a in attempts if a["probe"]]
    return "\n".join(parts)


def take(reply, base, tested, practice, api, attempts, extra, waiting):
    """Try the solver in a reply, and its alternative settings, and add them to the attempts.

    waiting is the number of other replies still to be tried. Returns a note on what was wrong with the reply, or "".
    """
    changed = parse_files(reply or "")
    if not changed:
        changed = loose_solver(reply or "")
    probe = changed.pop("probe.py", None)
    numbered = sorted(name for name in changed if re.fullmatch(r"settings_\d+\.py", name))
    variants = [changed.pop(name) for name in numbered]
    if not changed and variants and "settings.py" in base:
        changed["settings.py"] = variants.pop(0)  # a reply that only offers other settings for the base
    if not changed and probe:
        if api.calls_left <= 0:
            return ""
        return ("\n\nOUTPUT OF THE PROBE:\n"
                + run_probe(base, probe, practice))
    draft = {**base, **changed}
    problem = check(changed, r"[A-Za-z0-9_]+\.py", draft)
    if problem:
        note = f"\n\nYour last reply was unusable: {problem}"
        if probe and api.calls_left > 0:  # its findings may still be of use
            note += "\nOUTPUT OF THE PROBE:\n" + run_probe(base, probe, practice)
        return note
    if api.trials_left < len(tested):
        return ""
    try:
        main = evaluate(draft, tested, api)
    except Exception as exc:
        return f"\n\nAn earlier reply could not be tried out: {exc!r}"
    attempts.append(main)
    main["group"] = len(attempts)

    if "settings.py" in draft and main["score"] <= PERFECT:
        for text in variants[:extra]:
            if api.trials_left < len(tested) * (1 + waiting + api.calls_left):
                break
            other = {**draft, "settings.py": text}
            if text == draft["settings.py"] or check({"settings.py": text}, r"settings\.py", other):
                continue
            try:
                result = evaluate(other, tested, api)
            except Exception:
                continue
            result["group"] = main["group"]
            result["variant"] = True
            attempts.append(result)

    # Local runs inform the next round, and decide between equal scores after the last one.
    group = [a for a in attempts if a["group"] == main["group"]]
    winner = best_of(group)
    winner["local"] = run_locally(winner["files"], tested[:LOCAL_PUZZLES])
    troubles = sum(1 for _, trouble in winner["local"].values() if trouble)
    for a in group:
        a["troubles"] = troubles
    if probe and api.calls_left > 0:  # somebody will read the findings
        winner["probe"] = run_probe(winner["files"], probe, practice)
    if best_of(attempts)["group"] != main["group"]:
        score, report = winner["score"], winner["report"]
        return f"\n\nYour last attempt at a better version scored {score:.2f} and was dropped. First error: {report['error']}"
    return ""


def evaluate(draft, tested, api):
    report = api.try_out(draft, [p["id"] for p in tested])
    results = {r["id"]: r for r in report.get("results") or []}
    scores = {p["id"]: (results.get(p["id"]) or {}).get("score") or 0.0 for p in tested}
    return {
        "files": draft,
        "results": results,
        "scores": scores,
        "score": sum(scores.values()) / len(tested),
        "report": report,
        "error": report.get("error"),
        "log": report.get("log"),
        "probe": "",
        "local": {},
        "troubles": 0,
        "variant": False,
        "group": 0,
    }


def best_of(attempts):
    """The best score; among equals fewer local troubles, then the later round, then the model's own first choice."""
    return max(attempts, key=lambda a: (round(a["score"], 6), -a["troubles"], a["group"], not a["variant"]),
               default=None)


# ---------------------------------------------------------------- rewrite

def rewrite(files, record, api):
    request = "\n".join([IMPROVER % record["budget"], "\nTHE PROGRAM", show(files), "\nITS LAST JOB",
                         json.dumps(record), RECORD_NOTE])
    accepted, feedback = None, ""
    for _ in range(3):
        if api.calls_left <= 0:
            break
        reply = api.ask(request + feedback) or ""
        changed = parse_files(reply)
        if accepted and not changed:
            break  # the review found nothing to change
        base = accepted or files
        draft = {**base, **changed}
        problem = check(changed, r"improve\w*\.py", draft) or rehearse(draft)
        if problem is None:
            accepted = draft
            feedback = ("\n\nYOUR DRAFT\n" + show(draft) + "\nIt ran without errors in a rehearsal with a fake api. Look it "
                        "over for mistakes and weak spots, and write the final version. If it needs no change, reply "
                        "without any files, and the draft is kept.")
        else:
            feedback = f"\n\nYour last reply was unusable: {problem}"
            if not reply.strip() or cut_off(reply):
                feedback += "\nIt was empty or cut off, so it was probably too long. Make fewer changes and be brief."
            if changed:
                feedback += "\nIts files were:\n" + show(changed)
            if accepted:
                feedback += "\nThe last version that worked:\n" + show(accepted)
            feedback += "\nWrite a corrected version."
    return accepted or files


DRIVER = r'''
import json
import os

os.environ["IMPROVER_REHEARSAL"] = "1"
import improve

with open("rehearsal.json", encoding="utf-8") as f:
    data = json.load(f)


class Api:
    def __init__(self, reply, perfect=False):
        self.reply, self.perfect, self.calls_left, self.trials_left = reply, perfect, 4, 400

    def ask(self, prompt):
        assert isinstance(prompt, str), "the prompt must be a string"
        if self.calls_left <= 0:
            return None
        self.calls_left -= 1
        return self.reply

    def ask_many(self, prompts):
        return [self.ask(p) for p in prompts]

    def try_out(self, files, ids):
        ids = list(ids)
        assert len(ids) <= self.trials_left, "tried out more puzzles than the budget allows"
        self.trials_left -= len(ids)
        if self.perfect:
            return {"results": [{"id": i, "submitted": [n], "score": 1.0} for n, i in enumerate(ids)],
                    "error": None, "log": ""}
        results = [{"id": i, "submitted": None if n % 3 == 0 else [n], "score": n % 3 / 2} for n, i in enumerate(ids)]
        return {"results": results, "error": "an example error", "log": "an example log"}


def good(out, name):
    assert isinstance(out, dict) and name in out, "the result must be a dict with " + name
    assert all(isinstance(v, str) for v in out.values()), "sources must be strings"


practice = [{"id": f"p{n}", "puzzle": {"n": n}, "answer": [n]} for n in range(40)]
for reply, perfect in ((data["solver"], False), (data["solver"], True), ("no files here", False), (None, False)):
    out = improve.improve({"solve.py": "def solve(puzzle):\n    return None\n"}, "A world.", practice,
                          Api(reply, perfect))
    good(out, "solve.py")
    if reply == data["solver"]:
        assert "EXAMPLE" in out["solve.py"], "improve() did not return the solver that the replies held"
record = {"drafts": [{"puzzles": 40, "score": 0.5, "error": None}], "score_on_new_puzzles": 0.5, "error": None,
          "budget": {"calls": 4, "trials": 400}}
for reply in (data["improver"], None):
    good(improve.rewrite(data["files"], record, Api(reply)), "improve.py")
print("REHEARSAL PASSED")
'''

# The fake reply holds an improver that calls nothing, so a rehearsal inside a rehearsal ends there. Its solver has
# the word that the driver looks for, so that it passes and the path of an accepted draft is rehearsed too.
TINY = ("def improve(files, world, practice, api):\n    return {'solve.py': '# EXAMPLE\\n'}\n\n\n"
        "def rewrite(files, record, api):\n    return files\n")


def rehearse(files):
    """Run an improver with a fake api. Returns what went wrong, or None."""
    solver = "from settings import EXAMPLE\n\n\ndef solve(puzzle):\n    return [EXAMPLE // (puzzle['n'] % 4)]\n"
    data = {"files": files, "improver": show({"improve.py": TINY}),
            "solver": show({"solve.py": solver, "settings.py": "EXAMPLE = 1\n", "settings_2.py": "EXAMPLE = 2\n",
                            "probe.py": "print('an example finding')\n"})}
    try:
        code, output = run_python({**files, "rehearsal_driver.py": DRIVER, "rehearsal.json": json.dumps(data)},
                                  "rehearsal_driver.py", 150)
    except Exception:
        return None  # the rehearsal itself is not possible here, which says nothing about the draft
    if code == 0 and "REHEARSAL PASSED" in output:
        return None
    reason = "it took too long" if code is None else "it failed"
    return f"in a rehearsal with a fake api {reason}:\n{clip(output, 4000)}"


# ---------------------------------------------------------------- local runs

RUNNER = r'''
import json
import time
import traceback

with open("local_puzzle.json", encoding="utf-8") as f:
    puzzle = json.load(f)
try:
    from solve import solve
    json.dumps(solve(puzzle))
except BaseException:
    traceback.print_exc()
    print("\n@@CRASHED", flush=True)
print("\n@@SECONDS %.2f" % time.process_time(), flush=True)
'''

# Sets the limits inside the child, then runs the script. (A preexec_fn could deadlock, as threads start processes.)
BOOT = r'''
import runpy
import sys
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (700 << 20, 700 << 20))
    resource.setrlimit(resource.RLIMIT_FSIZE, (20 << 20, 20 << 20))
    if int(sys.argv[2]):
        resource.setrlimit(resource.RLIMIT_CPU, (int(sys.argv[2]), int(sys.argv[2])))
except Exception:
    pass
sys.argv = [sys.argv[1]]
runpy.run_path(sys.argv[0], run_name="__main__")
'''


def run_locally(files, puzzles):
    """Run a solver here. Returns {id: (processor seconds as text, what went wrong or "")}."""
    def one(p):
        if time.monotonic() - start + local["spent"] > LOCAL_SECONDS:
            return None
        try:
            code, output = run_python({**files, "local_runner.py": RUNNER, "local_puzzle.json": json.dumps(p["puzzle"])},
                                      "local_runner.py", 6, cpu=3)
        except Exception:
            return None
        found = re.search(r"@@SECONDS ([\d.]+)\s*\Z", output)
        if not found:
            return "-", f"it was stopped (time or memory) or ended early, exit code {code}. " + clip(output.strip(), 600)
        seconds = found.group(1)
        if "@@CRASHED" in output:
            return seconds, "it crashed:\n" + clip(output.split("@@CRASHED")[0].strip(), 1500)
        trouble = ""
        if float(seconds) > 1.9:
            trouble = f"it needed {seconds} seconds of processor time, too close to the limit or over it. "
        if "Traceback (most recent call last)" in output:
            trouble += "it caught an error and went on:\n" + clip(output[:found.start()].strip(), 1500)
        return seconds, trouble

    start = time.monotonic()
    with ThreadPoolExecutor(2) as pool:
        outcomes = list(pool.map(one, puzzles))
    local["spent"] += time.monotonic() - start
    return {p["id"]: outcome for p, outcome in zip(puzzles, outcomes) if outcome}


def run_probe(files, probe, practice):
    if local["spent"] > LOCAL_SECONDS:
        return "(not run, for lack of time)"
    start = time.monotonic()
    try:
        code, output = run_python({**files, "probe.py": probe, "practice.json": json.dumps(practice)},
                                  "probe.py", PROBE_SECONDS)
    except Exception as exc:
        return f"(the probe could not be run: {exc!r})"
    finally:
        local["spent"] += time.monotonic() - start
    output = clip(output, PROBE_CHARS)
    if code is None:
        output += f"\n(stopped after {PROBE_SECONDS} seconds)"
    return output


def run_python(texts, script, seconds, cpu=0):
    """Run a script in a new folder holding these texts. Returns (exit code or None if stopped, output)."""
    folder = tempfile.mkdtemp()
    try:
        for name, text in texts.items():
            with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
                f.write(text)
        path = os.path.join(folder, "output.txt")
        with open(path, "wb") as out:
            process = subprocess.Popen([sys.executable, "-u", "-c", BOOT, script, str(cpu)], cwd=folder,
                                       stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            try:
                code = process.wait(timeout=seconds)
            except subprocess.TimeoutExpired:
                code = None
            try:
                os.killpg(process.pid, signal.SIGKILL)  # also whatever it left running
            except OSError:
                pass
            process.wait()
        with open(path, encoding="utf-8", errors="replace") as f:
            return code, f.read()
    finally:
        shutil.rmtree(folder, ignore_errors=True)


# ---------------------------------------------------------------- shared

def clip(text, size):
    if len(text) <= size:
        return text
    return text[:size // 2] + "\n[... cut ...]\n" + text[-(size // 2):]


def show(files):
    return "\n".join(f"=== FILE: {name} ===\n{text}\n{END}" for name, text in sorted(files.items()))


def parse_files(reply):
    reply = reply.replace("\r\n", "\n")
    found = re.findall(r"^[ \t*`]*=== FILE: `?([^\s`]+)`? ===[ \t*`]*\n(.*?)(?:^[ \t*`]*" + END + r"|\Z)", reply,
                       flags=re.S | re.M)
    files = {}
    for name, text in found:
        if text.strip() == "<full source>":
            continue  # the form itself, quoted before the real files
        fenced = re.fullmatch(r"\s*```\w*\n(.*?)^```\s*", text, flags=re.S | re.M)
        files[name] = fenced.group(1) if fenced else text
    return files


def loose_solver(reply):
    """The solver from a reply that ignored the form but holds it in a fenced block. {} if there is none."""
    blocks = re.findall(r"^```\w*[ \t]*\n(.*?)^```", reply.replace("\r\n", "\n"), flags=re.S | re.M)
    blocks = [b for b in blocks if re.search(r"^def solve\(", b, flags=re.M)]
    return {"solve.py": max(blocks, key=len)} if blocks else {}


def cut_off(reply):
    """Whether the last file in a reply lacks its closing line."""
    start = reply.rfind("=== FILE: ")
    return start >= 0 and END not in reply[start:]


def check(changed, names, whole):
    """What is wrong with the changed files, or with the whole program they lead to. None if nothing is."""
    if not changed:
        return "no files found in the required form"
    for name, text in changed.items():
        if not re.fullmatch(names, name):
            return f"the file name {name} is not allowed"
        try:
            compile(text, name, "exec")
        except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
            return f"{name} does not compile: {exc}"
    if len(whole) > 10:
        return "more than 10 files"
    if sum(len(text.encode("utf-8", "replace")) for text in whole.values()) > 100000:
        return "more than 100 KB in all"
    return None
