"""The improver."""

import json
import os
import re
import signal
import subprocess
import sys
import tempfile

MAX_VARIANTS = 2  # per session, if the trials allow
PROBE_CHARS = 16000
RECORD_CHARS = 20000
PROBE_SECONDS = 120  # three probes and three timers must fit well within the 10 minutes
TIMER_SECONDS = 45
DRY_RUN_SECONDS = 120
REWRITE_CALLS = 3  # at most, if the budget allows
FULL = 0.9999  # scores from here on count as full marks
MEMORY_BYTES = 900 * 1024 * 1024  # per started process
OUTPUT_BYTES = 20 * 1024 * 1024
PROBE = "probe.py"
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

A few sound changes beat many risky ones: a crash in the new version loses everything. Keep what works.

{FORM}
"""

# Prints the processor time the solver takes for each puzzle, each in a process of its own.
TIMER = r'''
import json
import os
import resource
import time

with open("practice.json", encoding="utf-8") as f:
    puzzles = json.load(f)
start = time.monotonic()
for p in puzzles:
    if time.monotonic() - start > @SECONDS@:
        break
    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            sink = os.open(os.devnull, os.O_WRONLY)
            os.dup2(sink, 1)
            os.dup2(sink, 2)
            resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
            import solve
            solve.solve(p["puzzle"])
            code = 0
        finally:
            os._exit(code)
    _, status, usage = os.wait4(pid, 0)
    mark = "" if status == 0 else "(stopped)" if os.WIFSIGNALED(status) else "(error)"
    print(f"{p['id']}={usage.ru_utime + usage.ru_stime:.2f}{mark}", end=" ", flush=True)
'''

# Runs a new improver on a toy job with a stand-in api. It must survive missing and useless replies.
DRY_RUN = r'''
import sys
sys.path.insert(0, sys.argv[1])
import improve

END = "=" * 3 + " END " + "=" * 3
SOURCE = "def solve(puzzle):\n    return puzzle + 1  # better\n"
SOLVER = "Notes.\n=== FILE: solve.py ===\n" + SOURCE + END + "\n"
GOOD = SOLVER + "=== FILE: probe.py ===\nprint('probe ran')\n" + END + "\n"
VARIANT = ("Notes.\n=== FILE: solve.py ===\ndef solve(puzzle):\n    return None\n" + END
           + "\n=== FILE: variant_1.py ===\n" + SOURCE + END + "\n")
# Must stay a useless improver: a working one would start dry runs without end.
USELESS = "=== FILE: improve.py ===\ndef improve(*args):\n    return {}\n" + END + "\n"


class Api:
    def __init__(self, replies, calls=4, trials=400, top=0.5):
        self.replies, self.calls_left, self.trials_left, self.top = replies, calls, trials, top

    def ask(self, prompt):
        assert isinstance(prompt, str)
        if self.calls_left <= 0:
            return None
        self.calls_left -= 1
        return self.replies[self.calls_left % len(self.replies)]

    def ask_many(self, prompts):
        return [self.ask(p) for p in prompts]

    def try_out(self, files, ids):
        ids = list(ids)
        self.trials_left -= len(ids)
        assert self.trials_left >= 0, "more trials used than allowed"
        good = "better" in files["solve.py"]
        return {"results": [{"id": i, "submitted": 1 if good else None, "score": self.top if good else 0.0} for i in ids],
                "error": None if good else "ValueError: toy", "log": ""}


practice = [{"id": f"p{n}", "puzzle": n, "answer": n + 1} for n in range(40)]
start = {"solve.py": "def solve(puzzle):\n    return None\n"}
for top in (0.5, 1.0):
    for replies in ([SOLVER], [GOOD], [None], ["nothing useful", GOOD], [VARIANT]):
        out = improve.improve(dict(start), "Add one.", practice, Api(replies, top=top))
        assert isinstance(out, dict) and "solve.py" in out, "improve() did not return the solver files"
        if replies[-1] and replies[-1] != VARIANT:
            assert "better" in out["solve.py"], "improve() did not return the best draft"
record = {"drafts": [], "score_on_new_puzzles": 0.5, "error": None, "budget": {"calls": 4, "trials": 400}}
with open(improve.__file__, encoding="utf-8") as f:
    own = {"improve.py": f.read()}
for reply in (None, "nothing useful", USELESS):
    out = improve.rewrite(dict(own), record, Api([reply], calls=2, trials=0))
    assert isinstance(out, dict) and "improve.py" in out, "rewrite() did not return the improver files"
print("DRY RUN PASSED")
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

You may also send {PROBE}, a throwaway script that is not part of the solver. It is run once, for at most
{PROBE_SECONDS} seconds on 2 processor cores, in a directory with the solver's files, practice.json (a list of
{{"id", "puzzle", "answer"}} with all practice puzzles) and attempts.json (a list with every attempt so far, those of the
same reply included: {{"session", "label", "score", "results": [{{"id", "submitted", "score"}}]}}). The end of this
request in the next session shows what it printed.

When the end of this request allows variants, you may also send variant_1.py and so on: each is tried in place of
solve.py, together with the other files of your reply, and the one that scores best on the practice puzzles is kept as
solve.py. A variant must not import solve.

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
    calls = api.calls_left
    if not practice or calls < 1:
        return files
    tried = practice[:max(1, api.trials_left // calls)]
    ids = [p["id"] for p in tried]
    request = build_request(files, world, practice)
    best, best_score = files, -1.0
    standing, note, probe_note, history = "", "", "", []
    for turn in range(calls):
        if api.calls_left <= 0 or api.trials_left < len(ids):
            break
        last = turn == calls - 1
        review = best_score >= FULL  # the best draft has full marks: look for cases it has not met
        extra = 0 if review else variants_allowed(api.trials_left // len(ids), calls - turn)
        ending = closing_review(calls - turn - 1) if review else closing(calls - turn - 1, extra)
        reply = ask(api, request + standing + note + probe_note + ending)
        if not reply:
            continue
        changed = parse_files(reply)
        if review and not changed:
            break  # nothing to correct
        probe = changed.pop(PROBE, None)
        if probe and not changed:
            note = ""
            if not last:
                probe_note = safely(run_probe, probe, best, practice, history)
            continue

        attempts = split_variants(changed, extra)
        outcomes, problems = [], []
        for label, part in attempts:
            draft = {**best, **part}
            problem = check(part) or check(draft)
            if problem is None and "solve.py" not in draft:
                problem = "solve.py is missing"
            if problem is None and api.trials_left < len(ids):
                problem = "no trials were left for it"
            if problem is None:
                try:
                    report = api.try_out(draft, ids)
                    scores = {r["id"]: r["score"] or 0 for r in report["results"]}
                    outcomes.append({"label": label, "part": part, "draft": draft, "report": report, "scores": scores,
                                     "score": sum(scores.values()) / len(ids)})
                    history.append({"session": turn + 1, "label": label, "score": outcomes[-1]["score"],
                                    "results": report["results"]})
                except Exception as exc:
                    problem = f"it could not be tried out: {exc!r}"
            if problem:
                problems.append(problem)
        if not outcomes:
            problem = "; ".join(problems)
            note = f"\n\nYour last reply was unusable: {problem}"
            if probe and not last:
                probe_note = safely(run_probe, probe, best, practice, history)
            continue

        top = max(outcomes, key=lambda o: o["score"])  # the first one, if several are equal
        # A review corrects weaknesses that practice does not show, so there it is enough to keep full marks.
        if top["score"] > best_score or (review and top["score"] >= FULL):
            best, best_score, note = top["draft"], top["score"], ""
            standing = (safely(describe, best, top["report"], tried, best_score)
                        or f"\n\nTHE BEST DRAFT SO FAR scored {best_score:.2f} out of 1:\n{show(best)}")
            if not last:
                standing += safely(measure_time, best, tried)
        else:
            score, report = top["score"], top["report"]
            note = f"\n\nYour last attempt at a better version scored {score:.2f} and was dropped. First error: {report['error']}"
        if not last:
            probe_note = safely(run_probe, probe, top["draft"], practice, history) if probe else ""
    return best


def ask(api, prompt):
    try:
        return api.ask(prompt)
    except Exception:
        return None


def safely(function, *args):
    """The text the function returns, or nothing if it fails: a missing remark must not cost the job."""
    try:
        return function(*args)
    except Exception:
        return ""


def to_json(value):
    """JSON where possible. Submitted answers may hold anything, such as keys that JSON does not allow."""
    try:
        return json.dumps(value, default=str)
    except Exception:
        return json.dumps(repr(value))


def variants_allowed(runs_left, sessions_left):
    """How many variants this session may try, so that every later session keeps at least one run."""
    spare = runs_left - sessions_left
    if spare <= 0:
        return 0
    return min(MAX_VARIANTS, -(-spare // sessions_left))


def split_variants(changed, extra):
    """The attempts in a reply: [(label, changed files)], the main one first."""
    common = dict(changed)
    variants = []
    for name in sorted(changed):
        if re.fullmatch(r"variant\w*\.py", name, flags=re.A):
            variants.append((name, common.pop(name)))
    attempts = []
    if "solve.py" in common or not variants:
        attempts.append(("solve.py", common))
    room = extra + 1 - len(attempts)
    attempts += [(name, {**common, "solve.py": text}) for name, text in variants[:room]]
    return attempts


def rewrite(files, record, api):
    request = "\n".join([IMPROVER % record["budget"], "\nTHE PROGRAM", show(files), "\nITS LAST JOB",
                         clip(to_json(record), RECORD_CHARS)])
    good, current, feedback = None, {}, ""
    for _ in range(REWRITE_CALLS):
        if api.calls_left <= 0:
            break
        reply = ask(api, request + feedback)
        if not reply:
            continue
        changed = parse_files(reply)
        merged = {**files, **current, **changed}
        if good == merged:
            break  # the review found nothing to change
        problem = check(changed, "improve") or check(merged, "improve")
        if problem is None:
            current = {**current, **changed}
            problem = dry_run(merged)
            if problem is None:
                good = merged
        if problem:
            feedback = (f"\n\nYOUR LAST REPLY failed: {problem}\nThe files it left:\n{show({**current, **changed})}\n"
                        "Write the corrected version.")
        else:
            feedback = ("\n\nYOUR DRAFT\n" + show(current) + "\nIt passed a dry run with a stand-in api. Look it over for "
                        "mistakes and weak spots, and write the final version. Files you leave out stay as in the draft. "
                        "If nothing needs to change, say so and send no files.")
    return good or files


def dry_run(files):
    """None if the improver survives a toy job, otherwise what went wrong."""
    output, status = run_script(DRY_RUN, "dry_run.py", files, {}, DRY_RUN_SECONDS)
    if status == "finished" and "DRY RUN PASSED" in output:
        return None
    return f"the dry run on a toy job {status}. It printed:\n{clip(output, 5000)}"


def run_probe(source, files, practice, history):
    problem = check({PROBE: source})
    if problem:
        return f"\n\nTHE LAST PROBE was not run: {problem}"
    try:
        attempts = json.dumps(history, default=str)
    except Exception:  # keep the shape, with the submitted answers as text
        attempts = json.dumps([{**a, "results": [{**r, "submitted": repr(r.get("submitted"))} for r in a["results"]]}
                               for a in history], default=str)
    extra = {"practice.json": json.dumps(practice), "attempts.json": attempts}
    output, status = run_script(source, PROBE, files, extra, PROBE_SECONDS)
    return f"\n\nTHE LAST PROBE {status} and printed:\n{clip(output, PROBE_CHARS) or '(nothing)'}"


def measure_time(files, tried):
    """The processor time of the draft per puzzle, as text for the request. Empty if it cannot be measured."""
    source = TIMER.replace("@SECONDS@", str(TIMER_SECONDS - 5))
    output, _ = run_script(source, "timer_run.py", files, {"practice.json": json.dumps(tried)}, TIMER_SECONDS)
    pairs = re.findall(r"\S+=\d+\.\d\d(?:\(\w+\))?(?= )", output)
    if not pairs:
        return ""
    return f"\nSeconds of processor time it took per puzzle: {clip(' '.join(pairs), 4000)}"


def set_limits():
    """Runs in the new process, so that a runaway script cannot take the improver down with it."""
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY_BYTES, MEMORY_BYTES))
        resource.setrlimit(resource.RLIMIT_FSIZE, (OUTPUT_BYTES, OUTPUT_BYTES))
    except Exception:
        pass


def run_script(source, name, files, extra, seconds):
    """Runs a script in its own directory next to the files. Returns its output and how it ended."""
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            for file_name, text in {**files, **extra, name: source}.items():
                with open(os.path.join(folder, file_name), "w", encoding="utf-8") as f:
                    f.write(text)
            log = os.path.join(folder, "output.log")
            with open(log, "wb") as out:
                process = subprocess.Popen([sys.executable, "-u", name, folder], cwd=folder, stdin=subprocess.DEVNULL,
                                           stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                                           preexec_fn=set_limits)
                try:
                    code = process.wait(timeout=seconds)
                    status = "finished" if code == 0 else f"failed with exit code {code}"
                except subprocess.TimeoutExpired:
                    status = f"was stopped after {seconds} seconds"
                finally:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except OSError:
                        pass
                    process.wait()
            with open(log, "rb") as f:
                return f.read(OUTPUT_BYTES).decode("utf-8", "replace"), status
    except Exception as exc:
        return "", f"could not be run ({exc!r})"


def closing(calls_after, extra):
    allowed = f"\n\nVariants of solve.py you may send: {extra}." if extra else ""
    return allowed


def closing_review(calls_after):
    return "\n\nIf nothing is left to correct or test, say so and send no files, which ends the work."


def clip(text, size):
    if len(text) <= size:
        return text
    half = size // 2
    return f"{text[:half]}\n[... {len(text) - 2 * half} characters left out ...]\n{text[-half:]}"


def show(files):
    return "\n".join(f"=== FILE: {name} ===\n{text}\n{END}" for name, text in sorted(files.items()))


def parse_files(reply):
    """The files in a reply. The last one may lack its end line; if it was cut off, the checks and trials show it."""
    found = dict(re.findall(r"^=== FILE: (\S+) ===[ \t]*\n(.*?)(?:^" + END + r"|\Z)", reply.replace("\r\n", "\n"),
                            flags=re.S | re.M))
    return {name: unfence(text) for name, text in found.items()}


def unfence(text):
    """Drops a code fence around a whole file."""
    lines = text.strip().split("\n")
    if len(lines) > 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1]) + "\n"
    return text


def check(files, prefix=""):
    """None if the files are allowed and compile, otherwise what is wrong."""
    if not files:
        return "no complete files found in the required form"
    for name, text in files.items():
        if not re.fullmatch(prefix + r"\w*\.py", name, flags=re.A) or name == ".py":
            return f"{name} is not an allowed file name"
        try:
            compile(text, name, "exec")
        except Exception as exc:
            return f"{name} does not compile: {exc}"
    if len(files) > 10:
        return "there are more than 10 files"
    if sum(len(text.encode("utf-8", "replace")) for text in files.values()) > 100000:
        return "the files are larger than 100 KB in all"
    return None
