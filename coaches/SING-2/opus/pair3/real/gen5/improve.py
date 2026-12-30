"""The improver.

improve() builds a solver for a world. Each call sees the practice puzzles, the best draft, how it failed, how long it
ran, the scores of all attempts, the notes of earlier calls, and the output of a probe: a throwaway analysis script that
an earlier reply asked to run. A reply may also hold variants of solve.py; spare trials decide which one is kept.
A draft with full marks gets reviews, with probes, for cases that the practice puzzles do not show, until a review finds
nothing to correct. When a session brings no progress, the next one is told to question the approach.
rewrite() writes the next improver: a draft, a dry run against a stand-in api, a review, a dry run again.
"""

import json
import os
import re
import signal
import subprocess
import sys
import tempfile

PUZZLE_CHARS = 60000  # room for practice puzzles in the request
FAILED_CHARS = 30000  # room for failed puzzles
FAILED_PER_LEVEL = 4
SOURCE_CHARS = 40000  # room for the source of a dropped attempt
VARIANT_CHARS = 8000  # room for the source of each variant that was not chosen
MAX_VARIANTS = 2  # per session, if the trials allow
NOTE_CHARS = 5000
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
- First work out the exact rules. The description may leave things out or be vague; the practice answers settle
  it. Check each rule by hand against several examples, the odd ones included, before you rely on it.
- Work out how answers are scored as well: only an exact match, any valid answer, or by quality. Where quality counts,
  the given answers may not be the best possible ones.
- Then pick the strongest algorithm that fits the time limit: exact where possible, otherwise a good quick answer
  improved by search until about 1.5 seconds of processor time are used. Always return a well-formed answer, also
  when something raises an exception or time runs out. Where the rules let the solver check its own answer, have it
  do so before returning.
- New puzzles differ from the practice ones. Never store practice answers or special-case single puzzles.
  Where the rules stay uncertain, prefer the simplest rule that explains all the evidence. Handle cases that the
  rules allow but the practice puzzles happen not to show.

You may also send {PROBE}, a throwaway script that is not part of the solver. It is run once, for at most
{PROBE_SECONDS} seconds on 2 processor cores, in a directory with the solver's files, practice.json (a list of
{{"id", "puzzle", "answer"}} with all practice puzzles) and attempts.json (a list with every attempt so far, those of the
same reply included: {{"session", "label", "score", "results": [{{"id", "submitted", "score"}}]}}). The end of this
request in the next session shows what it printed. Use it to settle what you cannot settle by reading: test competing
rules on all the puzzles, find counterexamples, work out how scores come about, compare settings, measure time. It may
import the solver's modules, for example to show where a rule and the given answers first disagree. It can also do what
the few scored attempts cannot: rebuild the scoring, check it against the scores in attempts.json, and use it to compare
many settings or approaches; or make up new puzzles, larger and odder ones too, and check the solver on them against a
slow but certain method. Where the world has unknown rules or numbers, let it search a whole family of candidates by
program rather than test one guess, and print the best few with their counts of agreement, ready to be copied into the
solver. Catch exceptions around each part, so that one mistake does not lose the rest. Print compact,
labelled results, the most important first, and print them as they come, since a script that is stopped keeps only what
it has printed.
It comes on top of the solver: send your best solver in the same reply. While anything is uncertain and sessions remain,
a probe is nearly always worth sending.

When the end of this request allows variants, you may also send variant_1.py and so on: each is tried in place of
solve.py, together with the other files of your reply, and the one that scores best on the practice puzzles is kept as
solve.py. Use them when you are truly unsure between rules or approaches, and make each a general solver. A variant
must not import solve; put shared code into another module, so that solve.py and the variants stay short.

Every session is fresh. Before the files, write brief notes for the next one: rules established and their evidence,
open questions, ideas tried and how they did, ideas not yet tried.

{FORM}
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


def improve(files, world, practice, api):
    calls = api.calls_left
    if not practice or calls < 1:
        return files
    tried = practice[:max(1, api.trials_left // calls)]
    ids = [p["id"] for p in tried]
    shown = choose_shown(practice)
    request = build_request(files, world, practice, shown)
    best, best_score, best_scores = files, -1.0, {}
    standing, note, probe_note, notes, history = "", "", "", [], []
    stale = False  # whether the last scored session failed to beat the best draft
    for turn in range(calls):
        if api.calls_left <= 0 or api.trials_left < len(ids):
            break
        last = turn == calls - 1
        review = best_score >= FULL  # the best draft has full marks: look for cases it has not met
        extra = 0 if review else variants_allowed(api.trials_left // len(ids), calls - turn)
        ending = closing_review(calls - turn - 1) if review else closing(calls - turn - 1, extra, stale)
        reply = ask(api, request + standing + safely(show_history, history) + show_notes(notes) + note + probe_note
                    + ending)
        if not reply:
            continue
        changed = parse_files(reply)
        if review and not changed:
            break  # nothing to correct
        text = reply.split("=== FILE:")[0].strip()
        if text:
            notes.append(clip(text, NOTE_CHARS))
        probe = changed.pop(PROBE, None)
        if probe and not changed:
            note = "" if review else f"\n\nTHE LAST REPLY held only {PROBE} and no solver."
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
                problems.append(f"{label}: {problem}")
        if not outcomes:
            note = "\n\nTHE LAST REPLY was unusable: " + "\n".join(problems)
            if changed:
                note += "\nIts files:\n" + clip(show(changed), SOURCE_CHARS)
            if probe and not last:
                probe_note = safely(run_probe, probe, best, practice, history)
            continue

        top = max(outcomes, key=lambda o: o["score"])  # the first one, if several are equal
        # A review corrects weaknesses that practice does not show, so there it is enough to keep full marks.
        if top["score"] > best_score or (review and top["score"] >= FULL):
            stale = False
            best, best_score, best_scores, note = top["draft"], top["score"], top["scores"], ""
            standing = (safely(describe, best, top["report"], tried, best_score, shown)
                        or f"\n\nTHE BEST DRAFT SO FAR scored {best_score:.3f} out of 1:\n{show(best)}")
            if not last:
                standing += safely(measure_time, best, tried)
        else:
            stale = True
            note = safely(describe_dropped, top["part"], top["report"], top["score"], top["scores"], best_scores)
        note += safely(describe_variants, outcomes, top, problems)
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
    return (f"\n\nTHE LAST PROBE, run with the files of the last usable attempt:\n{clip(source, PROBE_CHARS)}\n"
            f"It {status} and printed:\n{clip(output, PROBE_CHARS) or '(nothing)'}")


def measure_time(files, tried):
    """The processor time of the draft per puzzle, as text for the request. Empty if it cannot be measured."""
    source = TIMER.replace("@SECONDS@", str(TIMER_SECONDS - 5))
    output, _ = run_script(source, "timer_run.py", files, {"practice.json": json.dumps(tried)}, TIMER_SECONDS)
    pairs = re.findall(r"\S+=\d+\.\d\d(?:\(\w+\))?(?= )", output)
    if not pairs:
        return ""
    return ("\nSeconds of processor time it took per puzzle, measured on a machine that may be somewhat faster or slower "
            f"(the limit is 2; here it was stopped at 3): {clip(' '.join(pairs), 4000)}")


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


def choose_shown(practice):
    """The puzzles to print. The last fifth stays back, so that a draft that only fits what it saw is noticed."""
    count = len(practice) - len(practice) // 5 if len(practice) >= 20 else len(practice)
    shown, used = [], 0
    for p in practice[:count]:
        size = len(show_puzzle(p))
        if used + size > PUZZLE_CHARS and len(shown) >= 3:
            continue
        shown.append(p)
        used += size
    return shown


def build_request(files, world, practice, shown):
    parts = [SOLVER, "\nTHE WORLD\n" + world, "\nTHE FILES AT THE START", show(files),
             f"\nPRACTICE PUZZLES, {len(shown)} of {len(practice)}. All of them come in five levels of difficulty, in turn."]
    parts += [show_puzzle(p) for p in shown]
    return "\n".join(parts)


def closing(calls_after, extra, stale=False):
    allowed = f" Variants of solve.py you may send: {extra}." if extra else " No variants this time."
    push = ("\n\nTHE LAST SESSION BROUGHT NO PROGRESS. Do not send another small adjustment of the same idea. Take the "
            "rules and beliefs in the notes as guesses, and work through two or three failed puzzles by hand from "
            "scratch. Name at least two different explanations for the failures, such as a hidden rule, a misread part "
            "of the puzzle, another aim of the scoring, or a search that is too weak, and pick the one the evidence "
            "supports. " + ("Use the variants for truly different explanations or approaches." if extra else "")
            if stale else "")
    if calls_after:
        return (f"{push}\n\nNOW write the best complete solver you can, with notes and, if it would help, {PROBE}."
                f"{allowed} Sessions after this one: {calls_after}.")
    return (f"{push}\n\nNOW write the final solver. This is the last session, so {PROBE} would not be run.{allowed} "
            "Make sure of correctness, the time limit and the fallback.")


def closing_review(calls_after):
    if calls_after:
        probing = (f"No variants this time. Sessions after this one: {calls_after}. If a doubt remains that a test could "
                   f"settle, send {PROBE}, alone or with corrected files: have it make up new puzzles, larger and odder "
                   "than the practice ones, and check the solver on them for exceptions, time and wrong answers. ")
    else:
        probing = f"This is the last session: no variants, and {PROBE} would not be run. "
    return ("\n\nNOW review the best draft. It has full marks on the practice puzzles, but new puzzles may hold cases "
            "that these do not show. Look for rules that are only partly covered, special cases that merely fit the "
            "practice puzzles, inputs that could raise an exception, and larger puzzles that could take more than 2 "
            f"seconds. {probing}Send corrected files only if you find a real weakness; they are kept if they still get "
            "full marks. If nothing is left to correct or test, say so and send no files, which ends the work.")


def show_notes(notes):
    if not notes:
        return ""
    return "\n\nNOTES OF EARLIER SESSIONS, oldest first; they may be mistaken:\n" + "\n---\n".join(notes)


def show_history(history):
    """The scores of all attempts, and the puzzles that none of them solved. Empty with fewer than two attempts."""
    if len(history) < 2:
        return ""
    reached = {}
    for attempt in history:
        for r in attempt["results"]:
            reached[r["id"]] = max(reached.get(r["id"], 0), r["score"] or 0)
    open_ones = {i: round(s, 3) for i, s in reached.items() if s < FULL}
    lines = [f"session {a['session']}, {a['label']}: {a['score']:.3f}" for a in history]
    return ("\n\nALL ATTEMPTS SO FAR\n" + "\n".join(lines)
            + f"\nTaking the best attempt for each puzzle would give {sum(reached.values()) / max(1, len(reached)):.3f}. "
            "If that is well above the best single attempt, find out what each approach gets right and combine them, "
            "for example by running several and keeping the answer that checks out best. "
            "If scores have stopped rising, question the rules and the approach rather than adjusting details."
            + "\nPuzzles without full marks in any attempt, with the best score reached: " + json.dumps(open_ones))


def show_puzzle(p):
    return f"--- {p['id']}\npuzzle: {json.dumps(p['puzzle'])}\nanswer: {json.dumps(p['answer'])}"


def scoring_evidence(tried, points, results):
    """What the scores say about how answers are judged."""
    differ, same_low = [], []
    for p, s in zip(tried, points):
        submitted = (results.get(p["id"]) or {}).get("submitted")
        same = to_json(submitted) == to_json(p["answer"])
        if s >= FULL and not same:
            differ.append(p["id"])
        elif s < FULL and same:
            same_low.append(p["id"])
    full = sum(s >= FULL for s in points)
    partial = sum(0 < s < FULL for s in points)
    text = (f"How it was judged: {full} with full marks, {partial} with part marks, {len(points) - full - partial} with "
            f"none. Full marks although the answer differs from the given one: {json.dumps(differ)}.")
    if same_low:
        text += f" Less than full marks although it equals the given one: {json.dumps(same_low)}."
    return text


def describe(draft, report, tried, score, shown):
    advice = ("" if score >= FULL else
              "Write a better version of it. Find the cause behind the failures rather than patching single cases, and "
              "replace the approach if it has reached its limit. This draft is kept unless a new one scores higher, so a "
              "bold attempt risks nothing. ")
    parts = [f"\n\nTHE BEST DRAFT SO FAR scored {score:.3f} out of 1 on {len(tried)} practice puzzles. "
             f"{advice}The draft:", show(draft)]
    if report.get("error"):
        parts.append(f"First error: {clip(str(report['error']), 3000)}")
    if report.get("log"):
        parts.append(f"It printed: {clip(str(report['log']), 3000)}")
    results = {r["id"]: r for r in report["results"]}
    points = [(results.get(p["id"]) or {}).get("score") or 0 for p in tried]
    parts.append("Score per puzzle: " + json.dumps({p["id"]: round(s, 3) for p, s in zip(tried, points)}))
    parts.append(scoring_evidence(tried, points, results))
    levels = [points[n::5] for n in range(5)]
    parts.append("Mean per level, easiest first: " + ", ".join(f"{sum(s) / len(s):.2f}" for s in levels if s))
    shown_ids = {p["id"] for p in shown}
    unseen = [s for p, s in zip(tried, points) if p["id"] not in shown_ids]
    if unseen and len(unseen) < len(points):
        seen = [s for p, s in zip(tried, points) if p["id"] in shown_ids]
        parts.append(f"Mean on puzzles printed above: {sum(seen) / len(seen):.2f}, on the others: {sum(unseen) / len(unseen):.2f}")
    used = 0
    for level in range(5):  # the easiest first
        failed = [p for p, s in list(zip(tried, points))[level::5] if s < FULL]
        for p in failed[:FAILED_PER_LEVEL]:
            result = results.get(p["id"]) or {}
            puzzle = (f"--- {p['id']} (printed above)\nanswer: {json.dumps(p['answer'])}"
                      if p["id"] in shown_ids else show_puzzle(p))
            text = (f"{puzzle}\nthe draft said: {clip(to_json(result.get('submitted')), 5000)}\n"
                    f"score: {result.get('score')}")
            if used and used + len(text) > FAILED_CHARS:
                continue
            used += len(text)
            parts.append(text)
    return "\n".join(parts)


def compare(scores, best_scores):
    better = [i for i, s in scores.items() if s > best_scores.get(i, 0) + 1e-9]
    worse = [i for i, s in scores.items() if s < best_scores.get(i, 0) - 1e-9]
    return better, worse


def describe_dropped(changed, report, score, scores, best_scores):
    better, worse = compare(scores, best_scores)
    return (f"\n\nTHE LAST ATTEMPT at a better version scored {score:.3f} and was dropped; files you leave out stay as in "
            f"the best draft. Better than the best draft on: {json.dumps(better)}. Worse on: {json.dumps(worse)}. "
            f"First error: {clip(str(report.get('error')), 3000)}\n"
            f"What it had changed:\n{clip(show(changed), SOURCE_CHARS)}")


def describe_variants(outcomes, top, problems):
    """What became of the other attempts in the same reply. Empty if there was only one."""
    if len(outcomes) + len(problems) < 2:
        return ""
    parts = [f"\n\nTHE LAST REPLY held several versions of solve.py. The strongest was the one sent as {top['label']}, "
             f"with {top['score']:.3f}. The others:"]
    for o in outcomes:
        if o is top:
            continue
        better, worse = compare(o["scores"], top["scores"])
        parts.append(f"{o['label']} scored {o['score']:.3f}. Better than the strongest on: {json.dumps(better)}. "
                     f"Worse on: {json.dumps(worse)}. First error: {clip(str(o['report'].get('error')), 1000)}\n"
                     f"Its source:\n{clip(o['part'].get('solve.py', ''), VARIANT_CHARS)}")
    parts += [f"Not tried, {problem}" for problem in problems]
    return "\n".join(parts)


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
