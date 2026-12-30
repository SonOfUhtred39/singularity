"""Runs code in processes of its own: analysis scripts, crashing solvers, and dry runs of a new improver.

Nothing here raises: if a process cannot be started, the improver goes on without the information.
"""

import json
import os
import signal
import subprocess
import sys
import tempfile

MEMORY = 900 * 1024 * 1024  # for each process started here, so that a runaway one cannot take the improver down
INSIDE = "IMPROVER_DRY_RUN"  # set in the environment of a dry run, so that dry runs do not nest

RUNNER = '''\
import json, time
from solve import solve
puzzle = json.load(open("puzzle.json"))
start = time.process_time()
answer = solve(puzzle)
print("returned", json.dumps(answer)[:200], "after", round(time.process_time() - start, 2), "s of processor time")
'''

# A made-up world: the answer is twice the number. The first replies are flawed, so repair paths run as well,
# and the second one has an option to settle.
# Then rewrite() is run twice: with useless replies, and with a marked copy of the improver as the reply.
DRY_RUN = '''\
import json, os, sys, types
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
            for name, text in files.items():
                if name != "solve.py":
                    module = types.ModuleType(name[:-3])
                    exec(text, module.__dict__)
                    sys.modules[name[:-3]] = module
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

practice = [{"id": "p%d" % n, "puzzle": {"n": n}, "answer": 2 * n} for n in range(40)]
puzzles = {p["id"]: p for p in practice}
start = {"solve.py": "def solve(puzzle):\\n    return None\\n"}
replies = [reply("def solve(puzzle):\\n    return 2 * puzzle['n'] if puzzle['n'] % 2 else None"),
           reply("from options import OPTIONS\\ndef solve(puzzle):\\n"
                 "    return 2 * puzzle['n'] if puzzle['n'] % 3 <= OPTIONS['most'] else 1 // 0")
           + reply("OPTIONS = {'most': 0}\\nALTERNATIVES = {'most': [0, 1]}", "options.py"),
           "no files here",
           reply("def solve(puzzle):\\n    return 2 * puzzle['n']")]
api = Api(4, 400, replies)
made = improve.improve(dict(start), "Double the number.", practice, api)
assert isinstance(made, dict) and "solve.py" in made, "improve() must return the solver files"
right = sum(r["score"] for r in Api(0, 40, []).try_out(made, list(puzzles))["results"])
assert right >= 13, "improve() returned a worse solver than one of its drafts"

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
        with open(path, "wb") as out:
            process = subprocess.Popen([sys.executable, "run_me.py"], cwd=folder, stdin=subprocess.DEVNULL,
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
            text = f.read(4000)
            size = os.path.getsize(path)
            if size > 4000:
                f.seek(max(4000, size - 3000))
                text += (b"\n[...]\n" if size > 7000 else b"") + f.read(3000)
        return code, text.decode("utf-8", "replace")


def run_probe(files, probe, practice):
    try:
        code, output = run_script(files, probe, {"practice.json": json.dumps(practice)}, 60)
    except Exception as exc:
        return f"(it could not be run: {exc!r})"
    return (output or "(nothing)") + ("\n(stopped after 60 seconds)" if code is None else "")


def crash_notes(files, puzzles):
    """Run the solver again on puzzles it left unanswered, to tell crashes from slowness."""
    notes = []
    for p in puzzles:
        try:
            code, output = run_script(files, RUNNER, {"puzzle.json": json.dumps(p["puzzle"])}, 8)
        except Exception:
            break
        end = "still running after 8 seconds, the limit is 2. " if code is None else ""
        notes.append(f"No answer on {p['id']}. Run again on its own: {end}{output[-700:].strip()}")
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
    if "stopped early" in output:  # printed when improve() survives an exception of its own
        return "improve() ran into an exception of its own in a dry run in a trivial world:\n" + output[-3500:]
    return None
