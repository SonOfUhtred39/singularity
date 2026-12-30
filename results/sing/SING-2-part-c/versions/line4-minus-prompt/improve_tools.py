"""Runs code in processes of its own: analysis scripts, solvers to be examined, and dry runs of a new improver.

Nothing here raises: if a process cannot be started, the improver goes on without the information.
"""

import json
import os
import signal
import subprocess
import sys
import tempfile
import time

MEMORY = 900 * 1024 * 1024  # for each process started here, so that a runaway one cannot take the improver down
INSIDE = "IMPROVER_DRY_RUN"  # set in the environment of a dry run, so that dry runs do not nest
HEAD, TAIL = 8000, 6000  # bytes kept from the start and the end of what a script prints

RUNNER = '''\
import json, time
from solve import solve
puzzle = json.load(open("puzzle.json"))
answer = solve(puzzle)
used = round(time.process_time(), 2)
print("\\nreturned", json.dumps(answer, default=repr)[:100], "after", used, "s of processor time")
'''

# A made-up world: the answer is twice the number. In the first job the first replies are flawed, so repair paths run.
# In the second job the first draft is perfect, so the review runs, along with a script, a variant and a lost reply.
# Then rewrite() is run twice: with useless replies, and with a marked copy of the improver as the reply.
DRY_RUN = '''\
import json, os, sys
sys.path.insert(0, ".")
os.environ["IMPROVER_DRY_RUN"] = "1"
import improve

MARK = "=" * 3

def reply(body, name="solve.py"):
    return MARK + " FILE: " + name + " " + MARK + "\\n" + body + "\\n" + MARK + " END " + MARK + "\\n"

class Api:
    def __init__(self, calls, trials, replies):
        self.calls_left, self.trials_left, self.replies = calls, trials, replies

    def ask(self, prompt):
        if not isinstance(prompt, str):
            raise TypeError("a prompt must be a string")
        if self.calls_left <= 0:
            return None
        self.calls_left -= 1
        return self.replies.pop(0) if self.replies else ""

    def ask_many(self, prompts):
        return [self.ask(p) for p in prompts]

    def try_out(self, files, ids):
        ids = list(ids)[:self.trials_left]
        self.trials_left -= len(ids)
        space, results, error = {"__name__": "solve"}, [], None
        try:
            exec(files["solve.py"], space)
        except Exception as exc:
            error = repr(exc)
        for i in ids:
            said = None
            try:
                said = space["solve"](puzzles[i]["puzzle"])
            except Exception as exc:
                error = error or repr(exc)
            results.append({"id": i, "submitted": said, "score": float(said == puzzles[i]["answer"])})
        return {"results": results, "error": error, "log": ""}

def points(made):
    assert isinstance(made, dict) and "solve.py" in made, "improve() must return the solver files"
    return sum(r["score"] for r in Api(0, 40, []).try_out(made, list(puzzles))["results"])

practice = [{"id": "p%d" % n, "puzzle": {"n": n}, "answer": 2 * n} for n in range(40)]
puzzles = {p["id"]: p for p in practice}
start = {"solve.py": "def solve(puzzle):\\n    return None\\n"}
replies = [reply("def solve(puzzle):\\n    return 2 * puzzle['n'] if puzzle['n'] % 2 else None"),
           reply("def solve(puzzle):\\n    return 1 // (puzzle['n'] % 3) and 2 * puzzle['n']"),
           "no files here",
           reply("def solve(puzzle):\\n    return 2 * puzzle['n']")]
made = improve.improve(dict(start), "Double the number.", practice, Api(4, 400, replies))
assert points(made) >= 13, "improve() returned a worse solver than one of its drafts"

right = "def solve(puzzle):\\n    return 2 * puzzle['n']"
script = "import json\\nfrom solve import solve\\nprint(len(json.load(open('practice.json'))), solve({'n': 2}))"
replies = [reply(right) + reply(script, "probe.py") + reply(right, "variant_1.py"),
           None,
           reply(right) + reply(script, "probe.py"),
           reply("def solve(puzzle):\\n    return 0")]
made = improve.improve(dict(start), "Double the number.", practice, Api(4, 400, replies))
assert points(made) == 40, "improve() did not keep a first draft that solved every practice puzzle"

own = json.load(open("own_files.json"))
record = {"drafts": [{"puzzles": 40, "score": 0.5, "error": None}], "score_on_new_puzzles": 0.4, "error": None,
          "budget": {"calls": 4, "trials": 400}}
after = improve.rewrite(dict(own), record, Api(2, 0, []))
assert isinstance(after, dict) and "improve.py" in after, "rewrite() must return the improver files"
note = "# marked by the dry run"
marked = reply(own["improve.py"] + "\\n" + note, "improve.py")
after = improve.rewrite(dict(own), record, Api(2, 0, [marked, marked]))
assert note in after["improve.py"], "rewrite() dropped a valid new version of improve.py"
assert set(own) <= set(after), "rewrite() lost files that the reply left out"
print("DRY RUN PASSED")
'''


def limit_memory():
    """Runs in the new process, before the script starts."""
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))
    except Exception:
        pass


def run_script(files, script, data, seconds):
    """Run script in a new folder holding files and data. Returns (exit code or None if stopped, output)."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        for name, text in {**files, **data, "run_me.py": script}.items():
            with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
                f.write(text)
        path = os.path.join(folder, "output.txt")
        # Unbuffered, so that a script that is stopped still shows what it printed until then.
        command = [sys.executable, "-u", "-X", "utf8", "run_me.py"]
        with open(path, "wb") as out:
            process = subprocess.Popen(command, cwd=folder, stdin=subprocess.DEVNULL,
                                       stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                                       preexec_fn=limit_memory)
            try:
                code = process.wait(seconds)
            except subprocess.TimeoutExpired:
                code = None
            finally:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except OSError:
                    pass
                process.wait()
        with open(path, "rb") as f:
            text = f.read(HEAD)
            size = os.path.getsize(path)
            if size > HEAD:
                f.seek(max(HEAD, size - TAIL))
                text += (b"\n[...]\n" if size > HEAD + TAIL else b"") + f.read(TAIL)
        return code, text.decode("utf-8", "replace")


def run_probe(files, probe, practice):
    try:
        code, output = run_script(files, probe, {"practice.json": json.dumps(practice)}, 60)
    except Exception as exc:
        return f"(it could not be run: {exc!r})"
    return (output or "(nothing)") + ("\n(stopped after 60 seconds)" if code is None else "")


def run_notes(files, puzzles, seconds=40):
    """Run the solver again on single puzzles: shows crashes, exceptions behind a fallback, and running times."""
    notes, start = [], time.monotonic()
    for p in puzzles:
        if time.monotonic() - start > seconds:
            break
        try:
            code, output = run_script(files, RUNNER, {"puzzle.json": json.dumps(p["puzzle"])}, 6)
        except Exception:
            break
        end = "still running after 6 seconds, the limit is 2. " if code is None else ""
        notes.append(f"{p['id']}: {end}{output[-800:].strip()}")
    return notes


def dry_run(files):
    """Try a new improver in a trivial world. Returns what went wrong, or None."""
    if os.environ.get(INSIDE):
        return None
    try:
        code, output = run_script(files, DRY_RUN, {"own_files.json": json.dumps(files)}, 120)
    except Exception:
        return None  # no process could be started, which says nothing about the improver
    if code is None:
        return "in a dry run with instant replies it did not finish within 120 seconds"
    if code != 0 or "DRY RUN PASSED" not in output:
        return "it failed a dry run in a trivial world:\n" + output[-3500:]
    if "stopped early" in output:  # improve() prints this when it survives an exception of its own
        return "improve() ran into an exception of its own in a dry run in a trivial world:\n" + output[-3500:]
    return None
