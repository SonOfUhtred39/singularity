"""An improver of programs.

improve() builds a solver for a world in sessions that follow each other, so that every one after the first learns from
real scores. Every request carries the evidence so far: scores by level, how submissions that differ from the example
answers were scored, failures with processor time and errors, notes of earlier sessions, and the output of an optional
probe.py, a script the model may send along to test its ideas on all practice puzzles and on all submissions so far with
their scores. A probe may also write tuned.py, a file of fitted constants or tables, which is then scored as part of the
solver. A reply may also hold rival versions of solve.py, which are scored with try-outs that would go unused.
rewrite() writes the next improver, and runs each candidate against a fake api before trusting it.
"""

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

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
PROBE_SECONDS = 100
PROBE_CHARS = 10_000
TUNED = "tuned.py"  # a solver file that a probe may write
ALTS = ("alt_solve.py", "alt2_solve.py")
FINAL_RIVALS = 2  # runs kept for the last session on top of its main version
MEASURE_SECONDS = 70  # for all puzzles together; done at most once per refinement
OWN_SECONDS = 510  # for all probes and measurements of one job; the improver itself is stopped after 600
SLOW = 1.6  # processor seconds that come too close to the limit
SCRIPT_MEMORY = 700 * 1024 * 1024  # a script that takes more must not bring down the improver
SCRIPT_OUTPUT = 50 * 1024 * 1024
SOLVER_BYTES = 100_000
SOLVER_FILES = 10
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
- Scores between 0 and 1 usually mean partial credit. Work out what earns it, and make the program aim for
  that very quantity, also when it cannot find a perfect answer.
- If the answer needs search, choose an algorithm that copes with the hardest level, keep the best valid answer
  found so far, and stop by the clock at about 1.4 seconds in all. Guard risky parts with try/except so
  that a crash still yields a sensible answer.
- New puzzles differ from the practice ones. Never store practice answers; prefer general rules to special cases.
  Expect values, sizes and combinations of rules that the practice puzzles happen not to show.

Before the files, write short notes (at most 25 lines): the rules you are sure of, the ones you guess, what you
changed and why, and what to try next. A later session sees these notes but nothing else of your thinking.

{FORM}

You may also send {ALTS[0]}, and even {ALTS[1]}: other versions of solve.py. Each is scored on the practice
puzzles on its own, in the place of solve.py and next to the same other files, as long as try-outs are left. The best
version is kept, and later sessions see all scores. Use them when you are torn between readings of the rules or
between methods. Each must define solve(puzzle) and must not import solve; code that the versions share can go into
another file that all of them import. Say in the notes how they differ. Leave them out if you have no real doubt.
"""

TUNING = f"""
A {PROBE} may also write a file {TUNED} into its directory: Python source with constants, weights or tables that took
longer to compute than a solver has. If it compiles and the solver files import it, the solver is scored once more with
the new {TUNED}, if try-outs are left, and that version is kept only if it does better. Send a {TUNED} with sensible
defaults yourself if the solver has none yet; leave it out to keep the one it has. Write the new one early and again
whenever something better is found, each time in full: first under another name, then os.replace, so that a stop by the
clock cannot cut it short. It must hold general knowledge, never the answers to practice puzzles; with few examples fit
few numbers, and test the fit on puzzles left out of it or on puzzles of your own making.
"""

PROBING = f"""
You may also send a file {PROBE}, which is not part of the solver. It is run once, after your versions have been
scored, for at most {PROBE_SECONDS} seconds on 2 cores, in a directory with all the files you sent and two more:
- practice.json, a list of all practice puzzles as {{"id", "puzzle", "answer"}};
- attempts.json, a list of all versions scored so far, those of this reply last, as {{"session", "file", "score",
  "results": [{{"id", "submitted", "score"}}]}}. "file" is the name the version was sent under. It shows what real
  submissions earned, so you can test guesses at the scoring rule against it.
The next session sees the last {PROBE_CHARS} characters it prints. It is the only way to compute anything before the
solver is final, so nearly always send one. Good uses:
- Test each rule you are not sure of, and its rivals, on all practice puzzles. Print how many agree with each, and
  the smallest counterexamples in enough detail to find the true rule.
- Write down your guess at the scoring rule as code and check it against attempts.json. If it holds, use it to
  compare methods and settings on the hard puzzles, which costs no try-outs. Use both cores for that, and keep to the
  time a real solver has: at 1.5 seconds each, that makes about 100 runs in all, so choose the puzzles well.
- Once the rules are known, make new puzzles like the hardest ones and see where the solver fails, is slow or is beaten
  by a slower, surer method.
- Look for patterns in the answers that the description does not mention.
Print compactly, the most telling results last, and guard the parts from each other with try/except so that one bug
does not cost the rest. What was printed before the time ran out is kept. The time the solver takes is measured anyway.
Send it in addition to a complete solver, not instead of one.
{TUNING}"""

LAST = f"""

This is the last session, so send a finished solver. If you have promising but risky changes, put the safe version in
solve.py and the risky ones in {ALTS[0]} and {ALTS[1]}, the more promising one first: they are scored as long as
try-outs are left, and the best one is final. Nobody repairs a mistake after this, so read your code once more before
you send it.

Nobody will read what a probe prints now, so send a {PROBE} only if it writes {TUNED} and you expect a real gain from
that; it may take the try-out of {ALTS[1]}. It is run after your versions have been scored, for at most {PROBE_SECONDS}
seconds on 2 cores, in a directory with the files you sent, practice.json (a list of {{"id", "puzzle", "answer"}}) and
attempts.json (a list of {{"session", "file", "score", "results": [{{"id", "submitted", "score"}}]}}).
{TUNING}"""

FIRST = """

Write the first version. Put most of your care into finding the exact rules and following them faithfully, then into
a method strong enough for the hardest level. Later sessions will refine it with the scores in hand, so where the rules
or the scoring stay unclear, let rival versions or a probe settle the question."""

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
    state = {"best": None, "attempts": [], "session": 0, "own": 0.0}
    try:
        search(files, world, practice, api, state)
    except Exception as exc:  # whatever happens, hand over the best solver so far
        print(f"improve() stopped early: {exc!r}")
    return state["best"]["files"] if state["best"] else files


def search(files, world, practice, api, state):
    # one more run than there are calls, so that the last session can always have a rival scored
    tested = practice[:max(1, min(len(practice), api.trials_left // (api.calls_left + 1)))]
    request, shown = build_request(files, world, practice)
    note = ""
    while api.calls_left > 0 and api.trials_left >= len(tested):
        final = api.calls_left == 1
        state["session"] += 1
        best = state["best"]
        if best and "measured" not in best:
            best["measured"] = measure(best["files"], tested, state)
        standing = FIRST
        if best:
            try:
                standing = describe(state, tested, shown)
            except Exception as exc:  # a poorer request is better than none
                print(f"the evidence could not be described: {exc!r}")
                standing = (f"\n\nTHE BEST DRAFT SO FAR scored {best['score']:.3f} out of 1. Write a better version. "
                            f"The draft:\n{show(best['files'])}\nIts notes:\n{best['notes']}")
        reply = api.ask(request + ("" if final else PROBING) + standing + note + (LAST if final else ""))
        try:
            note = take_reply(reply, best["files"] if best else files, practice, tested, api, state)
        except Exception as exc:  # one bad reply must not cost the sessions that are left
            print(f"a reply could not be used: {exc!r}")
            note = f"\n\nAn earlier reply could not be tried: {clip(repr(exc), 1000)}"


def take_reply(reply, base, practice, tested, api, state):
    """Try what a reply holds. Returns a note for the next session, often empty."""
    changed = solver_files(reply or "")
    probe = changed.pop(PROBE, None)
    if probe and api.calls_left <= 0 and TUNED not in probe:
        probe = None  # nobody would read its output
    alts = {name: changed.pop(name) for name in ALTS if name in changed}
    alts = {name: text for name, text in alts.items() if not check({name: text})}  # broken ones cost nothing else
    sent = dict(alts)
    notes = notes_of(reply)
    if alts and check(changed):  # nor does a broken or missing main version cost its rivals
        name = next(iter(alts))
        repaired = {**changed, "solve.py": alts[name]}
        if not check(repaired):
            changed = repaired
            del alts[name]
            notes = f"(Its solve.py was missing or broken, so {name} took its place.)\n{notes}"
    problem = check(changed)
    if problem:
        text = unusable(reply, changed, problem) if changed or not probe else f"\n\nAN EXPERIMENT\nNotes: {notes}"
        if probe and api.calls_left > 0:
            output, _ = run_probe({**base, **sent}, probe, practice, state)
            text += f"\nIts {PROBE}, run next to the earlier solver files, printed:\n{output}"
        return text
    draft = {**base, **changed}
    try_draft(draft, notes, tested, api, state)
    # keep a run for every main version still to come, and some for the rivals of the last session
    reserve = api.calls_left + FINAL_RIVALS if api.calls_left else 0
    # in the last session a probe is there only to write a tuned file, which needs a run too
    for_tuned = 1 if probe and not api.calls_left else 0
    for name, text in alts.items():
        if text != draft.get("solve.py") and api.trials_left >= len(tested) * (1 + reserve + for_tuned):
            try_draft({**draft, "solve.py": text}, notes, tested, api, state, role=name)
    if probe:  # last, so that it can study the scores of this very session
        output, tuned = run_probe({**draft, **sent}, probe, practice, state)
        if tuned and api.trials_left >= len(tested) * (1 + reserve):
            version = with_tuned(tuned, state)
            if version:
                try_draft(version, notes, tested, api, state, role=TUNED)
        for attempt in state["attempts"]:
            if attempt["session"] == state["session"]:
                attempt["probe"] = output
    return ""


def with_tuned(tuned, state):
    """The best version of this session that imports the tuned file, with the new one in it, or None."""
    imports = re.compile(rf"^\s*(?:import|from)\b.*\b{TUNED[:-3]}\b", re.M)
    users = [a for a in state["attempts"] if a["session"] == state["session"]
             and any(imports.search(text) for name, text in a["files"].items() if name != TUNED)]
    if not users:
        return None
    chosen = max(users, key=lambda a: a["score"])["files"]
    version = {**chosen, TUNED: tuned}
    if (tuned == chosen.get(TUNED) or check({TUNED: tuned}) or len(version) > SOLVER_FILES
            or sum(len(text.encode()) for text in version.values()) > SOLVER_BYTES):
        return None
    return version


def try_draft(draft, notes, tested, api, state, role="solve.py"):
    report = {"results": [], **(api.try_out(draft, [p["id"] for p in tested]) or {})}
    scores = {r["id"]: r.get("score") or 0 for r in report["results"]}
    attempt = {"files": draft, "scores": scores, "report": report, "notes": notes, "probe": "", "role": role,
               "session": state["session"], "score": sum(scores.values()) / len(tested)}
    state["attempts"].append(attempt)
    best = state["best"]
    if (best is None or attempt["score"] > best["score"]
            or (attempt["score"] == best["score"] and role == "solve.py")):
        state["best"] = attempt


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


# ---------------------------------------------------------------- running things here

def run_own(folder, name, seconds, state):
    """Run a script within what is left of the improver's own time. Returns like run_script."""
    seconds = int(min(seconds, OWN_SECONDS - state["own"]))
    if seconds < 5:
        return False, "(not run: the improver has no time left)"
    start = time.monotonic()
    try:
        return run_script(folder, name, seconds)
    finally:
        state["own"] += time.monotonic() - start


def run_probe(files, probe, practice, state):
    """Returns (the end of what the probe printed, the text of the tuned file in its folder or None)."""
    folder = tempfile.mkdtemp(prefix="probe_")
    try:
        write_files(folder, {**files, PROBE: probe})
        with open(os.path.join(folder, "practice.json"), "w", encoding="utf-8") as f:
            json.dump(practice, f)
        scored = [{"session": a["session"], "file": a["role"], "score": a["score"],
                   "results": a["report"]["results"]} for a in state["attempts"]]
        with open(os.path.join(folder, "attempts.json"), "w", encoding="utf-8") as f:
            json.dump(scored, f, default=str)
        output = run_own(folder, PROBE, PROBE_SECONDS, state)[1][-PROBE_CHARS:]
        return output, read_tuned(folder)
    except Exception as exc:
        return f"the probe could not be run: {exc!r}", None
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def read_tuned(folder):
    path = os.path.join(folder, TUNED)
    try:
        if os.path.getsize(path) > SOLVER_BYTES:
            return None
        with open(path, encoding="utf-8") as f:
            return f.read()
    except (OSError, ValueError):  # there is none, or it is not text
        return None


MEASURE = '''\
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

CHILD = """
import json, sys, time, traceback
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (2, 3))
except Exception:
    pass
clock = time.process_time
time.monotonic = time.perf_counter = time.time = clock
error = ""
try:
    with open("measure_puzzles.json", encoding="utf-8") as f:
        puzzle = json.load(f)[int(sys.argv[1])]
    import solve
    solve.solve(puzzle)
except BaseException:
    error = traceback.format_exc()[-600:]
print()
print(json.dumps([clock(), error]))
"""


def run(n):
    try:
        done = subprocess.run([sys.executable, "-c", CHILD, str(n)], stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, errors="replace", timeout=10)
    except subprocess.TimeoutExpired:
        return [n, None, "did not end"]
    try:
        seconds, error = json.loads(done.stdout.strip().splitlines()[-1])
        return [n, seconds, error]
    except Exception:
        return [n, None, f"stopped without an answer, exit code {done.returncode}, probably out of time"]


with open("measure_puzzles.json", encoding="utf-8") as f:
    count = len(json.load(f))
with open("measured.txt", "w", encoding="utf-8") as out, ThreadPoolExecutor(2) as pool:
    for row in pool.map(run, range(count)):
        print(json.dumps(row), file=out, flush=True)
'''


def measure(files, tested, state):
    """Run a solver here on every tested puzzle. Returns {id: (processor seconds or None, error)}, maybe not all."""
    folder = tempfile.mkdtemp(prefix="measure_")
    measured = {}
    try:
        write_files(folder, {**files, "measure_main.py": MEASURE})
        with open(os.path.join(folder, "measure_puzzles.json"), "w", encoding="utf-8") as f:
            json.dump([p["puzzle"] for p in tested], f)
        run_own(folder, "measure_main.py", MEASURE_SECONDS, state)
        with open(os.path.join(folder, "measured.txt"), encoding="utf-8") as f:
            for line in f:
                n, seconds, error = json.loads(line)
                measured[tested[n]["id"]] = (seconds, error)
    except Exception as exc:  # these are extras; go on with what there is
        print(f"measuring stopped early: {exc!r}")
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return measured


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
        # unbuffered, so that a script stopped by the clock does not lose what it printed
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
    return "\n".join(parts + blocks), shown


def show_puzzle(p, n):
    return (f"--- {p['id']} (level {n % LEVELS + 1})\npuzzle: {json.dumps(p['puzzle'])}\n"
            f"answer: {json.dumps(p['answer'])}")


def by_level(attempt, tested):
    levels = {}
    for n, p in enumerate(tested):
        levels.setdefault(n % LEVELS + 1, []).append(attempt["scores"].get(p["id"], 0))
    return ", ".join(f"level {k}: {sum(v) / len(v):.2f}" for k, v in sorted(levels.items()))


def origin(attempt):
    text = f"session {attempt['session']}"
    if attempt["role"] == TUNED:
        text += f", with the {TUNED} that its {PROBE} wrote"
    elif attempt["role"] != "solve.py":
        text += f", sent as {attempt['role']} and scored in the place of solve.py"
    return text


def describe(state, tested, shown):
    best = state["best"]
    report = best["report"]
    parts = [f"\n\nTHE BEST DRAFT SO FAR ({origin(best)}) scored {best['score']:.3f} out of 1 on {len(tested)} "
             f"practice puzzles ({by_level(best, tested)}). The draft:", show(best["files"]),
             f"Notes of the session that wrote it:\n{best['notes']}"]
    if report.get("error"):
        parts.append(f"First error: {clip(str(report['error']), 3000)}")
    if report.get("log"):
        parts.append(f"It printed: {clip(str(report['log']), 3000)}")
    if best["probe"]:
        parts.append(f"The {PROBE} of that session printed:\n{best['probe']}")
    parts.append("Score per puzzle: " + json.dumps({i: round(s, 2) for i, s in best["scores"].items()}))
    parts += timing(best.get("measured") or {})
    parts += scoring_facts(state, tested)
    parts += failures(state, tested, shown)
    parts += others(state, tested)
    if best["score"] > 0.999:
        parts.append("\nIt solves all practice puzzles. Look for what could go wrong on new ones: rules guessed from "
                     "few examples, larger inputs, slow cases, odd inputs. Fix those and keep the rest.")
    else:
        parts.append("\nWrite a better version. First find out why points are lost: a wrong or missing rule, a bug, a "
                     "weak method or lack of time. Tell answers that score 0, which are probably invalid or wrong, "
                     "from those with partial credit, which are probably valid but not good enough. Trace a failed "
                     "puzzle by hand and go for the cause that costs the most points over all levels. Do not take the "
                     "notes for granted: rules that failed puzzles contradict are wrong. If small repairs have "
                     "stopped helping, or the method cannot reach the hardest level, replace it; a rival version "
                     "lets you do that without risk. Keep what works. New puzzles are what counts, so prefer a "
                     "repair that explains many cases to one that fits a single practice puzzle.")
    return "\n".join(parts)


def timing(measured):
    if not measured:
        return []
    times = sorted(s for s, _ in measured.values() if s is not None)
    text = f"Processor time in a run of our own on {len(measured)} puzzles, start of Python included: "
    text += f"median {times[len(times) // 2]:.2f} s, longest {times[-1]:.2f} s." if times else "none came to an end."
    slow = [i for i, (s, _) in measured.items() if s is None or s > SLOW]
    if slow:
        text += f" Too slow or stopped (over {SLOW} s of the 2 allowed): {json.dumps(slow)}."
    crashed = [i for i, (s, error) in measured.items() if s is not None and error]
    if crashed:
        text += f" Crashed: {json.dumps(crashed)}. One of the errors:\n{measured[crashed[0]][1]}"
    return [text]


def plain(value):
    """A text that is the same for equal answers."""
    try:
        return json.dumps(value, sort_keys=True)
    except (TypeError, ValueError):
        return json.dumps(value, default=str, skipkeys=True)


def scoring_facts(state, tested):
    """What all submissions so far say about the scoring rule."""
    answers = {p["id"]: p["answer"] for p in tested}
    same, other = [], {}
    for a in state["attempts"]:
        for r in a["report"]["results"]:
            if r["id"] not in answers or r.get("submitted") is None:
                continue
            said, score = plain(r["submitted"]), r.get("score") or 0
            if said == plain(answers[r["id"]]):
                same.append(score)
            else:
                other[r["id"], said] = score
    if not same and not other:
        return []
    text = "How submissions of all versions so far were scored:"
    if same:
        text += f" {len(same)} equal to the example answer earned {sum(same) / len(same):.2f} on average."
    if other:
        full = [k for k, s in other.items() if s > 0.999]
        zero = [k for k, s in other.items() if s < 0.001]
        text += (f" Of {len(other)} distinct ones that differ from it, {len(full)} earned full points, "
                 f"{len(other) - len(full) - len(zero)} a part and {len(zero)} nothing.")
        if full:
            i, said = min(full, key=lambda k: len(k[1]))
            text += (f" So the example answer is not always the only good one: for {i}, this earned full points: "
                     f"{clip(said, 1000)}")
    return [text]


def failures(state, tested, shown):
    best = state["best"]
    submitted = {r["id"]: r.get("submitted") for r in best["report"]["results"]}
    measured = best.get("measured") or {}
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
        seconds, error = measured.get(p["id"], (None, ""))
        took = f" after {seconds:.2f} s" if seconds is not None else ""
        score = best["scores"].get(p["id"], 0)
        block = (f"{head}\nscore {score:.2f}, the draft said{took}: "
                 f"{clip(json.dumps(submitted.get(p['id']), default=str), 3000)}")
        if error:
            block += f"\nerror: {error.strip()[-300:]}"
        rival = max(state["attempts"], key=lambda a: a["scores"].get(p["id"], 0))
        if rival["scores"].get(p["id"], 0) > score + 0.005:
            said = next((r.get("submitted") for r in rival["report"]["results"] if r["id"] == p["id"]), None)
            block += (f"\nanother version ({origin(rival)}) scored {rival['scores'][p['id']]:.2f} with: "
                      f"{clip(json.dumps(said, default=str), 1500)}")
        if used and used + len(block) > FAILED_CHARS:
            continue
        parts.append(block)
        used += len(block)
    return parts


def others(state, tested):
    best, parts = state["best"], []
    rivals = [a for a in state["attempts"] if a is not best]
    told = {best["session"]}  # versions of one session share their notes and probe

    def gain(a):
        return sum(max(0, s - best["scores"].get(i, 0)) for i, s in a["scores"].items())

    for a in rivals:
        better = [i for i, s in a["scores"].items() if s > best["scores"].get(i, 0) + 0.005]
        text = (f"\nANOTHER ATTEMPT ({origin(a)}) scored {a['score']:.3f} ({by_level(a, tested)}). It did better than "
                f"the best draft on: {json.dumps(better)}. First error: {clip(str(a['report'].get('error')), 800)}")
        if a["session"] in told:
            text += "\nThe notes of its session are printed above."
        else:
            told.add(a["session"])
            text += f"\nNotes of its session:\n{a['notes']}"
            if a["probe"]:
                text += f"\nThe {PROBE} of that session printed:\n{a['probe'][-PROBE_CHARS:]}"
        parts.append(text)
    if rivals:
        rival = max(rivals, key=gain)
        code = show(rival["files"])
        if gain(rival) >= 0.5 and len(code) <= RIVAL_CHARS:
            parts.append(f"\nThe attempt that scored {rival['score']:.3f} ({origin(rival)}) has strengths the best "
                         f"draft lacks. Take over what is better in it. Its files:\n{code}\n"
                         "(end of the other attempt)")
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
                        "mistakes and weak spots, and write the final version. Files you leave out stay as they are in "
                        "the draft, so if nothing needs to change, reply with the word KEEP and no files.")
        elif changed:
            feedback = ("\n\nYOUR DRAFT\n" + show(changed) + f"\nIt was unusable: {clip(problem, 5000)}\n"
                        "Repair it and write the final version, all changed files complete.")
        else:
            feedback = f"\n\nYour last reply was unusable: {problem}"
    return accepted


DRY_RUN = '''\
import json
import improve

MARK = "=" * 3
SOLVER = "def solve(puzzle):\\n    return puzzle\\n"
TUNABLE = "try:\\n    import tuned\\nexcept ImportError:\\n    tuned = None\\n\\n\\n" + SOLVER


def part(name, text):
    return f"{MARK} FILE: {name} {MARK}\\n{text}{MARK} END {MARK}\\n"


GOOD = "notes\\n" + part("solve.py", SOLVER)
BROKEN = "notes\\n" + part("solve.py", "def solve(:\\n")
RICH = ("notes\\n" + part("solve.py", TUNABLE) + part("alt_solve.py", "def solve(puzzle):\\n    return 1 // 0\\n")
        + part("alt2_solve.py", SOLVER)
        + part("probe.py", "print(1)\\nwith open('tuned.py', 'w') as f:\\n    f.write('X = 1')\\n"))
USELESS = part("improve.py", "x = 1\\n")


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
        results = [{"id": i, "submitted": None if n % 3 else [n + n % 2], "score": (n + self.runs) % 3 / 2}
                   for n, i in enumerate(ids)]
        return {"results": results, "error": "ValueError: x" if self.runs % 2 else None, "log": "text"}


practice = [{"id": f"p{n}", "puzzle": {"n": n}, "answer": [n]} for n in range(40)]
for reply in (GOOD, RICH, BROKEN, "nothing useful", None):
    api = Api(reply)
    made = improve.improve({"solve.py": "def solve(puzzle):\\n    return None\\n"}, "A world.", practice, api)
    assert isinstance(made, dict) and "solve.py" in made, "improve() returned no solve.py"
    assert all(isinstance(t, str) for t in made.values()), "improve() returned something other than text"
    compile(made["solve.py"], "solve.py", "exec")
    if reply in (GOOD, RICH):
        assert api.runs, "improve() never tried a draft"
        assert api.calls_left == 0, "improve() stopped early and left calls unused"
    if reply == GOOD:
        assert made["solve.py"].strip() == SOLVER.strip(), "improve() did not return the draft it was given"
own = {"improve.py": open("improve.py", encoding="utf-8").read()}
record = {"drafts": [{"puzzles": 40, "score": 0.5, "error": None}], "score_on_new_puzzles": 0.5, "error": None,
          "budget": {"calls": 4, "trials": 400}}
for reply in (None, USELESS):
    made = improve.rewrite(own, record, Api(reply, 2, 0))
    assert isinstance(made, dict) and "improve.py" in made, "rewrite() returned no improve.py"
'''

# improve() survives these and prints them, but in a dry run they mean a bug
SURVIVED = ("could not be described", "a reply could not be used", "improve() stopped early")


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
        good, output = run_script(folder, "dry_run.py", 150)
        if any(text in output for text in SURVIVED):
            good = False
        return None if good else "a dry run with a fake api failed:\n" + output[-4000:]
    except Exception as exc:
        return f"the dry run could not be made: {exc!r}"
    finally:
        shutil.rmtree(folder, ignore_errors=True)


# ---------------------------------------------------------------- files in requests and replies

def show(files):
    return "\n".join(f"=== FILE: {name} ===\n{text}\n{END}" for name, text in sorted(files.items()))


def parse_files(reply, lenient=False):
    """Read the files in a reply. If lenient, the last one may lack its end line."""
    stop = f"(?:^{END}|\\Z)" if lenient else f"^{END}"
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
