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
from concurrent.futures import ThreadPoolExecutor

DIAGNOSED = 40  # puzzles run again here, failed ones first, to see errors and processor time
EXPLORE_SECONDS = 100
EXPLORE_CHARS = 14000
LOCAL_SECONDS = 480  # stop running things here after this much of our own time (waiting for the api is free)
ALTERNATIVES = 2  # most alternatives to solve.py tried per reply
FULL = 0.9999  # a score from here on counts as the full score
EXPLORE = "explore.py"
TUNED = "tuned"  # the directory in which the script may leave a tuned version of the solver
ALT = re.compile(r"alt_\w+\.py")
END = "=" * 3 + " END " + "=" * 3  # spelled out nowhere, so this file can be sent and parsed like any other

FORM = f"""\
Reply with every file you want to change or add, complete, in exactly this form and nothing after it:
=== FILE: name.py ===
<full source>
{END}
Files you leave out stay as they are."""


SCRIPT = f"""\
The file {EXPLORE} is not part of the solver. It is run once, for at most %d seconds, with 2 processor cores and
800 MB of memory, in a directory with your solver files (alternatives included), practice.json, the list of ALL practice
puzzles as {{"id", "puzzle", "answer"}}, and results.json, the list of {{"id", "submitted", "score"}} that your solve.py
just got on them (it may be empty or cover only some)."""

EXPLORING = f"""\
Also include a file {EXPLORE}. The next request shows what it printed (about {EXPLORE_CHARS} characters)."""

TUNING = f"""\
{EXPLORE} may also improve the solver by itself: any complete .py files it writes into the existing directory {TUNED}/
replace the solver files of the same name (or are added to them), and that version is tried on the practice puzzles too,
if enough trial runs are left."""


REVIEW = "If you find nothing worth fixing, reply without files."

STRESS = f"Also include a file {EXPLORE}; the next request shows what it printed."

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

RUNNER = r'''
import json, sys, time, traceback
clock = time.process_time
time.monotonic = time.perf_counter = time.time = clock
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (3, 4))
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
except Exception:
    pass
with open(sys.argv[1], encoding="utf-8") as f:
    puzzle = json.load(f)
try:
    from solve import solve
    solve(puzzle)
except BaseException:
    traceback.print_exc()
used = clock()
print("\nprocessor time: %.2f s%s" % (used, " (OVER THE LIMIT of 2 s)" if used > 2 else ""), flush=True)
'''

SMOKE = r'''
import json, os
import improve

BAR = "=" * 3
def block(name, text):
    return f"{BAR} FILE: {name} {BAR}\n{text}\n{BAR} END {BAR}\n"
GOOD = block("solve.py", "def solve(puzzle):\n    return puzzle * 2")
SCRIPT = block("explore.py", "import json, os\nprint(len(json.load(open('practice.json'))))\n"
               "os.makedirs('tuned', exist_ok=True)\n"
               "with open('tuned/solve.py', 'w') as f:\n"
               "    f.write('def solve(puzzle):\\n    return 2 * puzzle  # tuned puzzle * 2')")
MORE = GOOD + block("alt_1.py", "def solve(puzzle):\n    return 2 * puzzle  # puzzle * 2") + SCRIPT
BROKEN = block("solve.py", "def solve(puzzle:\n    return")

class Api:
    def __init__(self, replies, perfect=False):
        self.replies = list(replies)
        self.perfect = perfect
        self.calls_left = len(self.replies)
        self.trials_left = 400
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
        assert "solve.py" in files
        self.trials_left -= len(ids)
        return {"results": [{"id": i, "submitted": 0, "score": 1 if self.perfect else n % 2}
                            for n, i in enumerate(ids)], "error": None, "log": ""}

practice = [{"id": f"p{n}", "puzzle": n, "answer": n * 2} for n in range(40)]
start = {"solve.py": "def solve(puzzle):\n    return None\n"}
for replies, perfect in (([GOOD, "nonsense", GOOD, None], False), ([GOOD] * 4, False), ([MORE] * 4, False),
                         ([None] * 4, False), ([MORE] * 4, True), ([GOOD, "nothing to fix", None, None], True),
                         ([GOOD, BROKEN, GOOD, None], True), ([GOOD, SCRIPT, SCRIPT, SCRIPT], False)):
    api = Api(replies, perfect)
    out = improve.improve(dict(start), "Double the number.", practice, api)
    assert api.trials_left >= 0, "improve() ran more practice puzzles than allowed"
    assert isinstance(out, dict) and isinstance(out.get("solve.py"), str), "improve() returned no solve.py"
    if replies[0]:
        assert "puzzle * 2" in out["solve.py"], "improve() did not use the solver in the replies"
own = {n: open(n, encoding="utf-8").read() for n in os.listdir(".") if n.startswith("improve") and n.endswith(".py")}
record = {"drafts": [], "score_on_new_puzzles": 0.5, "error": None, "budget": {"calls": 4, "trials": 400}}
out = improve.rewrite(dict(own), record, Api([None, None]))
assert isinstance(out, dict) and isinstance(out.get("improve.py"), str), "rewrite() returned no improve.py"
print("SMOKE TEST PASSED")
'''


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
    spent = 0.0  # seconds of our own time, without the waiting for replies and try-outs
    rounds = max(1, api.calls_left)
    # With many practice puzzles, try a part of them, so that some runs are left for alternatives and tuned versions.
    tried = practice[:max(1, api.trials_left // (rounds + 3))]
    ids = [p["id"] for p in tried]
    base = build_request(files, world, practice)
    best, best_score, best_results, standing = dict(files), -1.0, [], ""
    outputs, note, done = [], "", False
    for attempt in range(1, rounds + 1):
        if api.calls_left <= 0 or api.trials_left < len(ids) or done:
            break
        reviewing = best_score >= FULL
        last = api.calls_left == 1
        allowed = 0 if reviewing else alternatives_allowed(api.trials_left, len(ids), api.calls_left)
        script_seconds = 0 if reviewing and last else int(min(EXPLORE_SECONDS, LOCAL_SECONDS - spent))
        if script_seconds < 10:
            script_seconds = 0
        plan = ""
        if reviewing:
            plan = "\n\n" + REVIEW
            if script_seconds:
                plan += f"\n{STRESS}\n{SCRIPT % script_seconds}"
        elif last:
            if script_seconds and api.trials_left >= 2 * len(ids):
                plan += (f"\n\nYou may also include a file {EXPLORE}.\n{SCRIPT % script_seconds}\n{TUNING}")
        else:
            if script_seconds:
                plan += f"\n\n{EXPLORING}\n{SCRIPT % script_seconds}\n{TUNING}"
        if allowed:
            plan += "\n\n" + alternatives_text(allowed)
        past = "".join(outputs)
        try:
            reply = api.ask(base + standing + past + note + plan) or ""
            if reviewing and reply and "=== FILE:" not in reply:
                break  # reviewed, and nothing to fix
            changed = parse_files(reply)
            script = changed.pop(EXPLORE, None)
            alts = {name: changed.pop(name) for name in list(changed) if ALT.fullmatch(name)}

            # The drafts in this reply: solve.py itself, then the alternatives to it.
            drafts = []
            problem = check(changed) or check_solver({**best, **changed})
            if not problem:
                drafts.append(("solve.py", {**best, **changed}))
            if not changed or not check(changed):
                for name, text in list(alts.items())[:allowed]:
                    draft = {**best, **changed, "solve.py": text}
                    if not (check({"solve.py": text}) or check_solver(draft)):
                        drafts.append((name, draft))

            outcomes = []  # (score, scores, label, draft, report)
            for label, draft in drafts:
                if api.trials_left < len(ids):
                    break
                try:
                    outcomes.append(try_draft(api, label, draft, ids))
                except Exception as exc:  # keep the outcomes of the other drafts
                    problem = f"{label} could not be tried out: {exc!r}"

            explored = ""
            if script and script_seconds:
                subject, results = (outcomes[0][3], outcomes[0][4]["results"]) if outcomes else (best, best_results)
                began = time.monotonic()
                explored, tuned = explore({**subject, **alts}, script, practice, results, script_seconds)
                spent += time.monotonic() - began
                if reviewing:
                    tuned = {}  # tuning cannot raise a full score
                draft = {**subject, **tuned}
                if draft != subject:
                    fault = check(tuned) or check_solver(draft)
                    if fault:
                        explored += f"\n(its tuned version is unusable: {fault})"
                    elif not room_for_tuned(api.trials_left, len(ids), api.calls_left):
                        explored += "\n(its tuned version was not tried, for lack of trial runs)"
                    else:
                        try:
                            outcomes.append(try_draft(api, f"the version tuned by {EXPLORE}", draft, ids))
                        except Exception as exc:
                            explored += f"\n(its tuned version could not be tried out: {exc!r})"
            if explored:
                outputs.append(f"\n\n{EXPLORE} printed:\n{explored}")

            if not outcomes:
                if script and not changed and not alts:
                    continue
                problem = problem or "nothing in it could be run"
                note = f"\n\nYour last reply was unusable: {problem}"
                continue

            top = max(outcomes, key=lambda o: o[0])  # the first of equals
            score, scores, label, draft, report = top
            gain = score > best_score + 1e-9
            # Of equals, the later one was written with more evidence; this holds only for a deliberate solve.py.
            tie = not gain and score >= best_score - 1e-9 and label == "solve.py" and draft != best
            if gain or tie or (reviewing and score >= FULL):
                best, best_score, best_results, note = draft, score, report["results"], ""
                done = reviewing and not explored  # without new evidence, another review has nothing to add
                standing = describe(draft, report, tried, score)
                if not last:
                    began = time.monotonic()
                    runs = diagnose(draft, tried, scores, LOCAL_SECONDS - spent)
                    spent += time.monotonic() - began
                    times = {}
                    for i, text in runs.items():
                        used = re.findall(r"processor time: ([\d.]+) s", text)
                        if used and scores.get(i, 0) >= FULL:
                            times[i] = float(used[-1])
                    if times:
                        standing += "\nSeconds of processor time on puzzles with the full score: " + json.dumps(times)
                    standing += "".join(f"\n{i} when run again: {t}" for i, t in runs.items() if scores.get(i, 0) < FULL)
            else:
                note = f"\n\nYour last attempt at a better version scored {score:.2f} and was dropped. First error: {report['error']}"
        except Exception:  # never lose the best draft
            pass
    return best


def try_draft(api, label, draft, ids):
    """Run a draft on the practice puzzles; return (score, scores, label, draft, report)."""
    report = api.try_out(draft, ids)
    scores = {r["id"]: r["score"] or 0 for r in report["results"]}
    return sum(scores.values()) / max(1, len(ids)), scores, label, draft, report


def alternatives_allowed(trials, size, calls):
    """How many alternatives this reply may hold, keeping one run for each later request and spare ones for the last."""
    if size <= 0:
        return 0
    runs = trials // size - 1  # without the run of solve.py itself
    if calls > 1:
        runs -= (calls - 2) + 1 + ALTERNATIVES
    elif runs > 1:
        runs -= 1  # for a tuned version
    return max(0, min(ALTERNATIVES, runs))


def room_for_tuned(trials, size, later):
    """Whether a tuned version can be tried, with one run left for each later request and a spare one for the last."""
    return trials >= size * (1 + (later + 1 if later > 0 else 0))


def alternatives_text(allowed):
    names = " and ".join(f"alt_{n}.py" for n in range(1, allowed + 1))
    return (f"Besides solve.py you may include {names}. Each is a complete replacement for solve.py (it defines "
            "solve(puzzle) too) and is tried on the practice puzzles in its place, with all other files the same; the "
            "best scorer is kept.")


def rewrite(files, record, api):
    request = "\n".join([IMPROVER % record["budget"], "\nTHE PROGRAM", show(files), "\nITS LAST JOB",
                         clip(json.dumps(record, default=str), 20000)])
    good, feedback = None, ""
    for _ in range(3):
        if api.calls_left <= 0:
            break
        reply = api.ask(request + feedback) or ""
        changed = parse_files(reply)
        if good and reply and not changed and "=== FILE:" not in reply:
            break  # looked over, and nothing to change
        draft = {**files, **(good or {}), **changed}
        problem = check(changed) or check_improver(draft)
        if problem is None:
            good = draft
            feedback = ("\n\nYOUR DRAFT\n" + show(draft) + "\nIt ran without errors on a toy world. Look it over for "
                        "mistakes and weak spots, and write the final version. If nothing is worth changing, reply "
                        "without files.")
        else:
            feedback = f"\n\nYour last reply was unusable: {problem}"
            if changed:
                feedback += "\nIts files, to repair:\n" + show(changed)
            if good:
                feedback += "\nThe files before it, which work:\n" + show(good)
    return good or files


def diagnose(draft, tried, scores, seconds):
    """Run puzzles here, failed ones first, to see each one's error, printed text and processor time."""
    chosen = sorted(tried, key=lambda p: scores.get(p["id"], 0) >= FULL)[:DIAGNOSED]
    if not chosen or seconds <= 0:
        return {}
    deadline = time.monotonic() + min(seconds, 50)
    folder = tempfile.mkdtemp()
    try:
        write_files(folder, {**draft, "run_one_puzzle.py": RUNNER})

        def one(job):
            n, p = job
            if time.monotonic() > deadline:
                return None
            name = f"puzzle_{n}.json"
            write_files(folder, {name: json.dumps(p["puzzle"])})
            text, _ = run([sys.executable, "run_one_puzzle.py", name], folder, 10)
            if "processor time:" not in text:
                text += "\nstopped: over the time limit, or crashed"
            return p["id"], clip(text.strip(), 900)

        with ThreadPoolExecutor(2) as pool:
            return dict(r for r in pool.map(one, enumerate(chosen)) if r)
    except Exception:
        return {}
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def explore(solver, script, practice, results, seconds):
    """Run the analysis script; return what it printed and the solver files it left in the directory for tuned ones."""
    folder = tempfile.mkdtemp()
    try:
        write_files(folder, {**solver, EXPLORE: script, "practice.json": json.dumps(practice),
                             "results.json": json.dumps(results, default=str)})
        os.mkdir(os.path.join(folder, TUNED))
        # The memory limit makes a greedy script fail by itself, instead of taking the improver down with it.
        command = ["sh", "-c", 'ulimit -v 800000; exec "$0" "$@"', sys.executable, "-u", EXPLORE]
        text, finished = run(command, folder, seconds)
        text = clip(text.strip(), EXPLORE_CHARS) + ("" if finished else "\n(stopped at the time limit)")
        try:
            tuned = read_tuned(os.path.join(folder, TUNED))
        except Exception as exc:
            tuned = {}
            text += f"\n(its tuned version could not be read: {exc!r})"
        return text, tuned
    except Exception as exc:
        return f"(could not be run: {exc!r})", {}
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def read_tuned(folder):
    tuned = {}
    if not os.path.isdir(folder):
        return tuned
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if not name.endswith(".py") or name == EXPLORE or ALT.fullmatch(name) or not os.path.isfile(path):
            continue
        if os.path.getsize(path) > 100_000:
            raise ValueError(f"{name} is larger than 100 KB")
        with open(path, encoding="utf-8") as f:
            tuned[name] = f.read()
    return tuned


def run(command, folder, seconds):
    """Run a command; return what it printed (start and end if long) and whether it finished in time."""
    with tempfile.TemporaryFile() as out:
        process = subprocess.Popen(command, cwd=folder, stdin=subprocess.DEVNULL, stdout=out,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        finished = True
        try:
            process.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            finished = False
        try:
            os.killpg(process.pid, signal.SIGKILL)  # also whatever it started
        except OSError:
            pass
        process.wait()
        size = out.seek(0, 2)
        out.seek(0)
        data = out.read(20000)
        if size > 40000:
            out.seek(size - 20000)
            data += b"\n...\n"
        data += out.read(20000)
    return data.decode("utf-8", "replace"), finished


def write_files(folder, files):
    for name, text in files.items():
        with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
            f.write(text)


def clip(text, limit):
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]} ...[{len(text) - 2 * half} characters left out]... {text[-half:]}"


def show(files):
    return "\n".join(f"=== FILE: {name} ===\n{text}\n{END}" for name, text in sorted(files.items()))


def parse_files(reply):
    reply = reply.replace("\r\n", "\n")
    files, position = {}, 0
    for match in re.finditer(r"^=== FILE: (\S+) ===[ \t]*\n(.*?)^" + END, reply, flags=re.S | re.M):
        files[match.group(1)] = unfence(match.group(2))
        position = match.end()
    # A last file without its end line is used if it compiles; otherwise the reply was cut off inside it.
    rest = re.search(r"^=== FILE: (\S+) ===[ \t]*\n(.*)\Z", reply[position:], flags=re.S | re.M)
    if rest:
        text = unfence(rest.group(2))
        if text.strip() and check({rest.group(1): text}) is None:
            files[rest.group(1)] = text
    return files


def unfence(text):
    fenced = re.fullmatch(r"\s*```\w*\n(.*?)^```\s*", text, flags=re.S | re.M)
    return fenced.group(1) if fenced else text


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


def check_size(files):
    if len(files) > 10:
        return "more than 10 files"
    if sum(len(text.encode("utf-8", "replace")) for text in files.values()) > 100_000:
        return "more than 100 KB in all"
    return None


def check_solver(files):
    if not re.search(r"\bsolve\b", files.get("solve.py", "")):
        return "solve.py does not define solve(puzzle)"
    return check_size(files)


def check_improver(files):
    """Run the improver on a toy world with canned replies; return what is wrong with it, or None."""
    if any(not name.startswith("improve") for name in files):
        return 'a file name does not start with "improve"'
    problem = check_size(files)
    if problem:
        return problem
    folder = tempfile.mkdtemp()
    try:
        write_files(folder, {**files, "smoke_test.py": SMOKE})
        text, finished = run([sys.executable, "smoke_test.py"], folder, 120)
    except Exception as exc:
        return f"it could not be run on a toy world: {exc!r}"
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    if not finished:
        return "it took more than 120 seconds on a toy world with canned replies"
    if "SMOKE TEST PASSED" not in text:
        return "it failed on a toy world with canned replies:\n" + clip(text.strip(), 4000)
    return None
