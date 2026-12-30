"""The improver."""

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

BROKEN_CHARS = 60000  # room for a reply that could not be used; a whole improver has to fit
EXPLORE_SECONDS = 90
TIMING_SECONDS = 70  # for running one draft here on the practice puzzles
TIMING_MB = 480  # two solvers at once have to fit into the memory
LOCAL_SECONDS = 430  # own time after which no experiment or timing is started, of the 10 minutes
VARIANTS = 3  # rival settings tried per reply
PERFECT = 0.9999
END = "=" * 3 + " END " + "=" * 3  # spelled out nowhere, so this file can be sent and parsed like any other

FORM = f"""\
Reply with every file you want to change or add, complete, in exactly this form and nothing after it:
=== FILE: name.py ===
<full source>
{END}
Files you leave out stay as they are."""


EXPLORE = f"""
You may add a file explore.py. It is not part of the solver. It is run once, for at most {EXPLORE_SECONDS} seconds in
all, next to your solver files and to practice.json, the list of all practice puzzles as {{"id", "puzzle", "answer"}}.
Also there is scored.json, a list of {{"draft", "id", "submitted", "score"}} with the answers of all drafts so far.
The next session sees what it prints.
If the solver imports options.py, explore.py may also tune it: write the best constants to options.py in the current
folder, as a complete module. The version left at the end is then tested on the practice puzzles and kept if it scores
better.
"""

LAST = f"""
If the solver imports constants from options.py that are worth tuning, explore.py may search for better
ones. It runs once for at most {EXPLORE_SECONDS} seconds next to the solver files, practice.json (a list of
{{"id", "puzzle", "answer"}}) and scored.json (a list of {{"draft", "id", "submitted", "score"}} for all drafts so far),
and writes a complete new options.py to the current folder, which is kept if it scores better on the practice puzzles.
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

A crash earns nothing, so a simple change that surely works beats an elaborate one that may not. Keep what works.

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

Rival settings: put constants in a module options.py that the solver imports. You may then add up to {VARIANTS}
complete alternatives to that module, named options_b.py, options_c.py and options_d.py. Each is tested in the place
of options.py on the practice puzzles, trials permitting, and the best one is kept as options.py. The solver
must not import the alternatives itself.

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
    calls = max(1, api.calls_left)
    size = min(len(practice), max(1, api.trials_left // (calls + 2)))  # some trials are kept for rival settings
    tested = practice[:size]
    request = build_request(files, world, practice)
    drafts, clock = [], [0.0]
    reviewed = False

    replies = [api.ask(request + closing(api, False))]
    for _ in range(20):
        note = ""
        for reply in replies:
            try:
                problem = take(reply, files, drafts, tested, practice, api, clock)
            except Exception as exc:  # a lost draft must not lose the others
                traceback.print_exc()
                problem = f"it could not be tried out: {exc!r}"
            if problem:
                note = f"\n\nYour last reply was unusable: {problem}"
            elif pick(drafts) is not drafts[-1]:
                score, report = drafts[-1]["score"], drafts[-1]["report"]
                note = f"\n\nYour last attempt at a better version scored {score:.2f} and was dropped. First error: {report['error']}"
        best = pick(drafts)
        perfect = bool(best) and best["score"] > PERFECT
        if api.calls_left <= 0 or api.trials_left < size or (perfect and reviewed):
            break
        reviewed = perfect
        prompt = request
        if best:
            best["described"] = True
            try:
                prompt += describe(best["files"], best["report"], tested, best["score"]) + tool_output(best, drafts, tested, clock)
            except Exception:  # the plain facts will do
                traceback.print_exc()
                prompt += (f"\n\nTHE BEST DRAFT SO FAR scored {best['score']:.2f} out of 1. "
                           "Write a better version of it. The draft:\n" + show(best["files"]))
        prompt += note
        prompt += "\n" + closing(api, perfect)
        replies = [api.ask(prompt)]
    best = pick(drafts)
    return best["files"] if best else files


def tool_output(best, drafts, tested, clock):
    scores = best["scores"]
    failed, count = [], [0] * 5
    for n, p in enumerate(tested):
        if scores[p["id"]] < PERFECT:
            failed.append((count[n % 5], n % 5, n, p))
            count[n % 5] += 1
    failed = [f[3] for f in sorted(failed, key=lambda f: f[:3])]
    if "timed" not in best:
        first = failed[:10]
        chosen = {p["id"] for p in first}
        best["timed"] = run_puzzles(best["files"], first + [p for p in tested if p["id"] not in chosen], clock)
    parts = [""]
    if best["timed"]:
        timed = best["timed"]
        slowest = sorted(timed.items(), key=lambda t: -t[1][0])[:6]
        parts.append("Processor time, the slowest: " + ", ".join(f"{i} {s:.2f} s" for i, (s, _) in slowest))
        parts += [f"{p['id']} run again with a limit of 4 seconds: {timed[p['id']][1]}" for p in failed[:10] if p["id"] in timed]
    parts += [f"\nexplore.py printed:\n{d['explored']}" for d in drafts if d["explored"]]
    return "\n".join(parts) if len(parts) > 1 else ""


def closing(api, perfect):
    return LAST if api.calls_left - 1 <= 0 or perfect else EXPLORE


def take(reply, files, drafts, tested, practice, api, clock):
    """Try out the draft in a reply and add it to the drafts. Returns what was wrong with the reply, if anything."""
    reply = reply or ""
    changed = parse_files(reply) or parse_fenced(reply)
    explore = changed.pop("explore.py", None)
    variants = {n: changed.pop(n) for n in sorted(changed) if re.fullmatch(r"options_[A-Za-z0-9]+\.py", n)}
    base = pick(drafts)
    # until a draft has been shown to a session, replies start from the original files, later ones from the best
    start = base["files"] if base and base.get("described") else files
    if explore and not changed and not variants and base and base.get("described"):
        # an experiment alone still tells something
        experiment(base, explore, drafts, tested, practice, api, clock)
        return "it held an experiment but no solver"
    if not changed and not (variants and "options.py" in start):
        return "no files found in the required form"
    draft = {**start, **changed}
    problem = check(draft)
    if problem:
        return problem
    if api.trials_left < len(tested):
        return "no trials left"
    entry = {"number": len(drafts) + 1, "explored": ""}
    entry.update(measure(draft, tested, api))
    drafts.append(entry)
    try:
        try_variants(entry, variants, tested, api)
    except Exception:  # the draft as sent stands
        traceback.print_exc()
    if explore:
        try:
            experiment(entry, explore, drafts, tested, practice, api, clock)
        except Exception:
            traceback.print_exc()
    return None


def measure(draft, tested, api):
    report = api.try_out(draft, [p["id"] for p in tested]) or {}
    results = {r["id"]: r for r in report.get("results") or []}
    scores = {p["id"]: float((results.get(p["id"]) or {}).get("score") or 0) for p in tested}
    full = {"error": report.get("error"), "log": report.get("log"),
            "results": [{"id": i, "score": s, "submitted": (results.get(i) or {}).get("submitted")} for i, s in scores.items()]}
    return {"report": full, "files": draft, "scores": scores, "results": results, "score": sum(scores.values()) / len(tested),
            "error": report.get("error"), "log": report.get("log")}


def try_variants(entry, variants, tested, api):
    """Try rival versions of options.py with trials that later sessions do not need. The best one stays."""
    if not variants or "options.py" not in entry["files"]:
        return
    for name, text in list(variants.items())[:VARIANTS]:
        try_rival(entry, name, text, tested, api)


def try_rival(entry, name, text, tested, api):
    """Put another options.py into a draft if it scores better. Returns what happened."""
    if api.trials_left < len(tested) * (max(0, api.calls_left) + 1):
        return f"{name}: not tried, too few trials"
    rival = {**entry["files"], "options.py": text}
    problem = check(rival)
    if problem:
        return f"{name}: {problem}"
    found = measure(rival, tested, api)
    said = f"{name}: {found['score']:.3f}"
    if found["score"] > entry["score"] + 1e-6:
        entry.update(found)
        entry.pop("timed", None)
        said += " (better, so put in place as options.py)"
    return said


def experiment(entry, explore, drafts, tested, practice, api, clock):
    """Run the experiment sent with a draft. If it wrote a new options.py, try that too."""
    before = entry["files"].get("options.py")
    if api.calls_left <= 0 and before is None:
        return  # nobody would see the output
    printed, tuned = run_explore(entry["files"], explore, practice, scored_answers(drafts), clock)
    entry["explored"] = clip((entry["explored"] + "\n" + printed).strip(), 16000)
    if before is not None and tuned and tuned.strip() and tuned.strip() != before.strip():
        try_rival(entry, "options.py as tuned by explore.py", tuned, tested, api)


def scored_answers(drafts):
    """What every draft answered and earned, as JSON."""
    try:
        return json.dumps([{"draft": d["number"], "id": i, "submitted": (d["results"].get(i) or {}).get("submitted"),
                            "score": s} for d in drafts for i, s in d["scores"].items()], default=str)
    except Exception:
        traceback.print_exc()
        return "[]"


def pick(drafts):
    """The best draft. On a tie the later one, which was written with more evidence."""
    return max(drafts, key=lambda d: (round(d["score"], 6), d["number"]), default=None)


def describe_broken(broken):
    """Replies that could not be used, with their text: a slip in the form need not cost the ideas."""
    parts, room = [], BROKEN_CHARS
    for problem, reply in broken:
        parts.append(f"\n\nAN EARLIER REPLY WAS UNUSABLE: {problem}")
        if reply and room > 0:
            text = clip(reply, room)
            room -= len(text)
            parts.append("\nIts text, in case parts of it are worth repairing:\n" + quote(text))
    return "".join(parts)


# ---------------------------------------------------------------- running things here

LIMITS = """\
import sys
sys.path.insert(0, ".")
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (%d, %d))
    resource.setrlimit(resource.RLIMIT_AS, (%d << 20, %d << 20))
    resource.setrlimit(resource.RLIMIT_FSIZE, (20 << 20, 20 << 20))
except Exception:
    pass
"""

RUN_EXPLORE = """\
import runpy
runpy.run_path("explore.py", run_name="__main__")
"""

RUN_PUZZLE = """\
import json, time, traceback
time.monotonic = time.perf_counter = time.time = time.process_time
with open("puzzle.json") as f:
    puzzle = json.load(f)
try:
    from solve import solve
    solve(puzzle)
except BaseException:
    traceback.print_exc()
print("processor time used: %.2f s" % time.process_time())
"""


def run_local(files, code, seconds, args=(), fetch=None):
    """Run code in a fresh process next to these files. Returns what it printed, errors included.

    fetch may be a dict with file names as keys. Their contents after the run become its values."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        for name, text in files.items():
            with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
                f.write(text)
        path = os.path.join(folder, "printed.txt")
        ending = ""
        with open(path, "wb") as out:
            try:
                done = subprocess.run([sys.executable, "-u", "-c", code, *args], cwd=folder, stdin=subprocess.DEVNULL,
                                      stdout=out, stderr=subprocess.STDOUT, timeout=seconds)
                if done.returncode:
                    ending = f"\n[ended with exit code {done.returncode}]"
            except subprocess.TimeoutExpired:
                ending = f"\n[stopped after {seconds} seconds]"
        for name in list(fetch or ()):
            try:
                with open(os.path.join(folder, name), encoding="utf-8", errors="replace") as f:
                    fetch[name] = f.read(200_000)
            except OSError:
                fetch[name] = None
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read() + ending


def run_explore(draft, explore, practice, scored, clock):
    """Returns what the experiment printed, and options.py as it left it."""
    if clock[0] > LOCAL_SECONDS:
        return "", None
    began = time.monotonic()
    try:
        files = {**draft, "explore.py": explore, "practice.json": json.dumps(practice), "scored.json": scored}
        code = LIMITS % (EXPLORE_SECONDS, EXPLORE_SECONDS, 700, 700) + RUN_EXPLORE
        fetch = {"options.py": None}
        printed = clip(run_local(files, code, EXPLORE_SECONDS, fetch=fetch), 14000)
        return printed, fetch["options.py"]
    except Exception as exc:
        return f"it could not be run: {exc!r}", None
    finally:
        clock[0] += time.monotonic() - began


def run_puzzles(draft, puzzles, clock):
    """Run a draft here, two puzzles at a time, while time permits. Returns {id: (seconds, what it printed)}."""
    began = time.monotonic()
    deadline = began + min(TIMING_SECONDS, LOCAL_SECONDS - clock[0])
    code = LIMITS % (4, 4, TIMING_MB, TIMING_MB) + RUN_PUZZLE

    def one(p):
        if time.monotonic() >= deadline:
            return None
        try:
            printed = run_local({**draft, "puzzle.json": json.dumps(p["puzzle"])}, code, 10).strip()
        except Exception:
            return None
        used = re.search(r"processor time used: ([\d.]+) s\Z", printed)
        return (float(used.group(1)) if used else 4.0), clip(printed, 1500)

    try:
        with ThreadPoolExecutor(2) as pool:
            found = list(pool.map(one, puzzles))
        return {p["id"]: f for p, f in zip(puzzles, found) if f}
    except Exception:
        traceback.print_exc()
        return {}
    finally:
        clock[0] += time.monotonic() - began


# ---------------------------------------------------------------- writing the next improver

def rewrite(files, record, api):
    budget = {"calls": 4, "trials": 400, **(record.get("budget") or {})}
    request = "\n".join([IMPROVER % budget, "\nTHE PROGRAM", show(files), "\nITS LAST JOB",
                         clip(json.dumps(record, default=str), 20000)])
    good, feedback = None, ""
    for turn in range(3):
        if turn == 2 and good:
            break
        reply = api.ask(request + feedback)
        if not reply:
            break
        changed = parse_files(reply)
        draft = {**(good or files), **changed}
        problem = check(changed) or check(draft, "improve")
        if problem:
            feedback = describe_broken([(problem, reply)])
            continue
        passed, printed = smoke(draft)
        if passed:
            good = draft
            verdict = "It passed a smoke test with a fake api."
            if "Traceback" in printed:  # an error it caught itself, which would otherwise stay hidden
                verdict += " But it caught errors of its own on the way, which need mending:\n" + printed
        else:
            verdict = "It failed a smoke test with a fake api:\n" + printed
        feedback = ("\n\nYOUR DRAFT\n" + show(draft) + "\n" + verdict + "\nLook it over for mistakes and weak spots, "
                    "and write the final version. Send every file you changed from THE PROGRAM, complete.")
    return good or files


SMOKE = """\
import json, sys
sys.path.insert(0, ".")
import improve
with open("replies.json") as f:
    solver_replies, improver_reply = json.load(f)

class Api:
    def __init__(self, replies, calls, trials, perfect=False):
        self.replies, self.calls_left, self.trials_left, self.asked = replies, calls, trials, 0
        self.perfect = perfect
    def ask(self, prompt):
        assert isinstance(prompt, str)
        if self.calls_left <= 0:
            return None
        self.calls_left -= 1
        self.asked += 1
        return self.replies[(self.asked - 1) % len(self.replies)]
    def ask_many(self, prompts):
        return [self.ask(p) for p in prompts]
    def try_out(self, files, ids):
        ids = list(ids)
        assert "solve.py" in files and len(ids) <= self.trials_left
        self.trials_left -= len(ids)
        if self.perfect:
            return {"results": [{"id": i, "submitted": None, "score": 1.0} for i in ids], "error": None, "log": ""}
        return {"results": [{"id": i, "submitted": None, "score": ((n + self.asked) % 3) / 2}
                            for n, i in enumerate(ids)], "error": "ValueError: example", "log": "example"}

start = {"solve.py": "def solve(puzzle):\\n    return None\\n"}
practice = [{"id": "p%d" % n, "puzzle": {"n": n}, "answer": n} for n in range(40)]
for shift in range(len(solver_replies) + 1):
    perfect = shift == len(solver_replies)
    replies = solver_replies if perfect else solver_replies[shift:] + solver_replies[:shift]
    made = improve.improve(dict(start), "An example world.", practice, Api(replies, 4, 400, perfect))
    assert isinstance(made, dict) and isinstance(made.get("solve.py"), str), "improve() returned no solver"
    assert "puzzle['n']" in made["solve.py"], "improve() did not return the solver from the replies"
with open("improve.py") as f:
    own = {"improve.py": f.read()}
record = {"drafts": [], "score_on_new_puzzles": 0.5, "error": None, "budget": {"calls": 4, "trials": 400}}
made = improve.rewrite(own, record, Api([improver_reply], 2, 0))
assert isinstance(made, dict) and isinstance(made.get("improve.py"), str), "rewrite() returned no improver"
print("SMOKE TEST PASSED")
"""


def smoke(draft):
    """Run an improver with a fake api. Returns whether it works, and what it printed."""
    solver = "Notes.\n" + show({"solve.py": "import options\n\n\ndef solve(puzzle):\n    return puzzle['n']\n",
                                "options.py": "A = 1\n", "options_b.py": "A = 2\n",
                                "explore.py": "print('explored')\nwith open('options.py', 'w') as f:\n"
                                              "    f.write('A = 3\\n')\n"})
    # this tiny improver starts no smoke test of its own, so the nesting ends here
    tiny = show({"improve.py": "import re\n\n\ndef improve(files, world, practice, api):\n"
                               "    while api.calls_left > 0:\n"
                               "        reply = api.ask(world) or ''\n"
                               "        if 'def solve' in reply:\n"
                               "            return {'solve.py': \"def solve(puzzle):\\n    return puzzle['n']\\n\"}\n"
                               "    return files\n\n\n"
                               "def rewrite(files, record, api):\n    return files\n"})
    try:
        printed = run_local({**draft, "replies.json": json.dumps([[solver, "no files here", None], tiny])}, SMOKE, 200)
    except Exception as exc:
        return False, f"it could not be run: {exc!r}"
    return "SMOKE TEST PASSED" in printed, clip(printed, 5000)


# ---------------------------------------------------------------- small things


def clip(text, limit):
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n[... {len(text) - 2 * half} characters left out ...]\n{text[len(text) - half:]}"


def quote(text):
    """Mark every line, so that the text cannot be mistaken for the files to build on."""
    return re.sub(r"^", "| ", text, flags=re.M)


def show(files):
    return "\n".join(f"=== FILE: {name} ===\n{text}\n{END}" for name, text in sorted(files.items()))


def parse_files(reply):
    """The Python files in a reply. The closing line of the last one may be missing. Other files are left out, since
    a stray text file should not cost the whole reply."""
    found = re.findall(r"^=== FILE: (\S+) ===[ \t]*\n(.*?)(?:^" + END + r"|\Z)", reply.replace("\r\n", "\n"),
                       flags=re.S | re.M)
    files = {}
    for name, text in found:
        name = name.strip("`'\"*").split("/")[-1]
        if not name.endswith(".py") or text.strip() == "<full source>":
            continue
        fenced = re.fullmatch(r"\s*```\w*\n(.*?)^```\s*", text, flags=re.S | re.M)
        files[name] = fenced.group(1) if fenced else text
    return files


def parse_fenced(reply):
    """A solver sent as a plain code block instead of the required form."""
    blocks = re.findall(r"^```\w*[ \t]*\n(.*?)^```", reply.replace("\r\n", "\n"), flags=re.S | re.M)
    blocks = [b for b in blocks if re.search(r"^def solve\(", b, flags=re.M)]
    return {"solve.py": blocks[-1]} if blocks else {}


def check(changed, prefix=""):
    if not changed:
        return "no files found in the required form"
    if len(changed) > 10 or sum(len(t.encode("utf-8", "replace")) for t in changed.values()) > 100_000:
        return "more than 10 files or 100 KB"
    for name, text in changed.items():
        if not re.fullmatch(prefix + r"[A-Za-z0-9_]*\.py", name):
            return f"{name} is not an allowed file name"
        try:
            compile(text, name, "exec")
        except (SyntaxError, ValueError) as exc:
            return f"{name} does not compile: {exc}"
    return None
