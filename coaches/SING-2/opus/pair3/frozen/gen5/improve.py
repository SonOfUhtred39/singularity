"""The improver.

improve() builds a solver for a world. Each call sees the practice puzzles, the best draft, how it failed, the
notes of earlier calls with the scores they led to, and the output of probes: throwaway analysis scripts that earlier
replies asked to run.
A probe may leave tuned.py, fitted constants or tables. A draft that imports it is tried out again with it at once,
and later drafts can import it too.
A reply may also hold variants of solve.py; spare try-outs decide between them.
rewrite() writes the next improver: a draft, a dry run against a stand-in api, a review, a dry run again.
"""

import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace

PUZZLE_CHARS = 60000  # room for practice puzzles in the request
FAILED_CHARS = 30000  # room for failed puzzles
FAILED_PER_LEVEL = 4
SOURCE_CHARS = 40000  # room for the source of dropped attempts
NOTE_CHARS = 5000
PROBE_CHARS = 14000
OLD_PROBE_CHARS = 6000  # for the output of each probe before the last one
PROBE_SECONDS = 120
TIMED_PUZZLES = 10  # run locally to measure the processor time of a new best draft
TIMER_SECONDS = 40
LOCAL_SECONDS = 500  # for all probes and timings of one job together; the improver gets 10 minutes
MAX_VARIANTS = 3  # per reply, on top of solve.py
RUNS_PER_CALL = 2  # with many practice puzzles, try out on few enough to afford this many runs per call
DRY_RUN_SECONDS = 120
REWRITE_CALLS = 3  # at most, if the budget allows
MEMORY_BYTES = 900 * 1024 * 1024  # per started process
OUTPUT_BYTES = 20 * 1024 * 1024
PROBE = "probe.py"
TUNED = "tuned.py"
TUNED_BYTES = 30000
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
- Work out how answers are scored as well: whether a practice answer is the only right one or one of several, and
  whether a partly right or less than optimal answer still earns something. Scores of earlier drafts are evidence.
- Then pick the strongest algorithm that fits the time limit: exact where possible, otherwise a good quick answer
  improved by search until about 1.5 seconds of processor time are used. Always return a well-formed answer, also
  when something raises an exception or time runs out.
- If two algorithms win on different puzzles and the solver can judge the quality of an answer itself, let it run
  both within the time limit and return the better answer.
- New puzzles differ from the practice ones. Never store practice answers or special-case single puzzles.
  Where the rules stay uncertain, prefer the simplest rule that explains all the evidence.
- When a draft fails on many puzzles, suspect a wrong or missing rule before you tune anything.

You may also send variants, variant_1.py and so on, as many as the end of this request allows. Each is a complete
replacement for solve.py and is tried out in its place, with the other files of your reply. The one that scores
best is kept as solve.py. Use them to let the real score decide between competing rules or algorithms, not for
trivial differences. Send your favourite as solve.py. To keep them short, put shared code in another file that
solve.py and the variants import; a variant cannot import solve.py, whose place it takes.

You may also send {PROBE}, a throwaway script that is not part of the solver. It is run once, for at most
{PROBE_SECONDS} seconds, in a directory with the solver's files (the best variant as solve.py) and these:
- practice.json: a list of {{"id", "puzzle", "answer"}} with all practice puzzles;
- results.json: a list of {{"id", "submitted", "score"}} from trying out those solver files, possibly empty;
- history.json: a list of {{"attempt", "id", "submitted", "score"}} from all try-outs of all sessions so far, the best
  evidence of how answers are scored;
- each attempt of your reply that was tried out: variants under their own names, your solve.py as variant_0.py.
It has 2 processor cores. The end of this request in the next session shows what it printed. Use it to settle what
you cannot settle by reading:
- test every rule you rely on, and each plausible alternative, on all the puzzles, and print the counterexamples;
- rebuild the scoring from history.json, and compare the quality of the draft's answers with the practice answers;
- compare algorithms and settings, and measure time.
Print compact, labelled results, the most important first, and print as you go, in case it is stopped. Run each
section of it in its own try that prints the exception, so that one mistake does not lose the other results. Clocks
show ordinary time there. A solver that searches until its time is up takes that long on every puzzle, so run it on a
sample or use both cores. The probe comes on top of the solver: send your best solver in the same reply.
If the world calls for fitted constants, weights or small tables, the probe may fit them and write them to {TUNED} in
its directory, as valid Python of at most {TUNED_BYTES} bytes. That file is then added to the drafts of the later
sessions, which can import it. A draft you send in the same reply can use it too: import it inside a try, with
default values if it is missing. That draft is then tried out a second time with the new {TUNED}, if try-outs are
left, and the better version is kept. Write {TUNED} early and again whenever the fit improves, in case the probe is
stopped. Fit general parameters only, few compared to the evidence, and print how well they do on puzzles left out
of the fit. Never write practice answers into it.

Every session is fresh. Before the files, write brief notes for the next one: rules established and their evidence,
what each file you send tries, open questions, ideas not yet tried.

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

# Runs a new improver on a toy job with a stand-in api. It must survive missing and useless replies.
DRY_RUN = r'''
import sys
sys.path.insert(0, sys.argv[1])
import improve

END = "=" * 3 + " END " + "=" * 3
SOURCE = "def solve(puzzle):\n    return puzzle + 1  # better\n"
SOLVER = "Notes.\n=== FILE: solve.py ===\n" + SOURCE + END + "\n"
PROBE = "=== FILE: probe.py ===\nopen('tuned.py', 'w').write('X = 1')\nprint('probe ran')\n" + END + "\n"
GOOD = SOLVER + "=== FILE: variant_1.py ===\ndef solve(puzzle):\n    return None\n" + END + "\n" + PROBE
TUNING = ("Notes.\n=== FILE: solve.py ===\ntry:\n    from tuned import X\nexcept ImportError:\n    X = 1\n" + SOURCE
          + END + "\n" + PROBE)
VARIANT = SOLVER.replace("solve.py", "variant_1.py") + "=== FILE: shared.py ===\nX = 1\n" + END + "\n"
CUT_OFF = "Notes.\n=== FILE: solve.py ===\ndef solve(puzzle):\n    return"
# Must stay a useless improver: a working one would start dry runs without end.
USELESS = "=== FILE: improve.py ===\ndef improve(*args):\n    return {}\n" + END + "\n"


class Api:
    def __init__(self, replies, calls=4, trials=400):
        self.replies, self.calls_left, self.trials_left = replies, calls, trials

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
        assert self.trials_left >= 0, "more try-outs than the budget allows"
        good = "better" in files["solve.py"]
        score = (0.6 if "tuned.py" in files else 0.5) if good else 0.0
        return {"results": [{"id": i, "submitted": 1 if good else None, "score": score} for i in ids],
                "error": None if good else "ValueError: toy", "log": ""}


start = {"solve.py": "def solve(puzzle):\n    return None\n"}
for size, cases in ((40, ([SOLVER], [GOOD], [TUNING], [None], ["nothing useful", GOOD], [CUT_OFF, GOOD], [VARIANT])),
                    (150, ([SOLVER], [GOOD], [None], ["nothing useful", TUNING]))):
    practice = [{"id": f"p{n}", "puzzle": n, "answer": n + 1} for n in range(size)]
    for replies in cases:
        out = improve.improve(dict(start), "Add one.", practice, Api(replies))
        assert isinstance(out, dict) and "solve.py" in out, "improve() did not return the solver files"
        if replies[-1]:
            assert "better" in out["solve.py"], "improve() did not return the best draft"
record = {"drafts": [], "score_on_new_puzzles": 0.5, "error": None, "budget": {"calls": 4, "trials": 400}}
with open(improve.__file__, encoding="utf-8") as f:
    own = {"improve.py": f.read()}
for reply in (None, "nothing useful", USELESS):
    out = improve.rewrite(dict(own), record, Api([reply], calls=2, trials=0))
    assert isinstance(out, dict) and "improve.py" in out, "rewrite() did not return the improver files"
print("DRY RUN PASSED")
'''

# Measures the processor time of a solver on the puzzles in timed.json, two at a time.
TIMER = r'''
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

CHILD = """
import json, resource, sys, time
resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
puzzle = json.load(sys.stdin)
from solve import solve
solve(puzzle)
print()
print(f"{time.process_time():.2f} s")
"""


def measure(item):
    try:
        done = subprocess.run([sys.executable, "-c", CHILD], input=json.dumps(item["puzzle"]), text=True,
                              capture_output=True, timeout=10)
    except subprocess.TimeoutExpired:
        return f"{item['id']}: no answer after 10 s of waiting"
    if done.returncode == 0:
        return f"{item['id']}: {done.stdout.strip().splitlines()[-1]}"
    if done.returncode < 0:
        return f"{item['id']}: stopped, more than 3 s"
    return f"{item['id']}: failed, {(done.stderr.strip().splitlines() or ['?'])[-1][:300]}"


with open("timed.json", encoding="utf-8") as f:
    items = json.load(f)
with ThreadPoolExecutor(2) as pool:
    for line in pool.map(measure, items):
        print(line)
'''


def improve(files, world, practice, api):
    calls = api.calls_left
    if not practice or calls < 1:
        return files
    tried = choose_tried(practice, api.trials_left, calls)
    shown = choose_shown(practice)
    job = SimpleNamespace(
        practice=practice, tried=tried, ids=[p["id"] for p in tried], shown=shown,
        request=build_request(files, world, practice, shown),
        best=files, best_score=-1.0, best_scores={}, best_results=[], tuned={},
        standing="", note="", probe_note="", probe_output="", old_probes=[], notes=[], history=[],
        seconds_left=float(LOCAL_SECONDS))
    for turn in range(calls):
        if api.calls_left <= 0 or api.trials_left < len(job.ids) or job.best_score >= 0.9999:
            break
        try:
            take_turn(job, api, calls - turn - 1)
        except Exception:
            # The best draft must survive any mistake here. The dry run looks for this output.
            traceback.print_exc()
    return job.best


def take_turn(job, api, calls_after):
    """One session: ask, try out what came back, prepare what the next session will see."""
    # A share of the try-outs left, rounded up; it always leaves at least one run for each later session.
    affordable = api.trials_left // len(job.ids)
    runs = max(1, min(-(-affordable // (calls_after + 1)), affordable - calls_after))
    reply = api.ask(job.request + job.standing + show_notes(job.notes) + show_old_probes(job.old_probes) + job.note
                    + job.probe_note + closing(calls_after, min(MAX_VARIANTS, runs - 1)))
    if not reply:
        return
    changed = parse_files(reply)
    text = clip(reply.split("=== FILE:")[0].strip(), NOTE_CHARS) or "(no notes)"
    job.notes.append(text)
    probe = changed.pop(PROBE, None)
    if probe and runs > 1 and TUNED in probe and uses_tuned(changed):
        runs -= 1  # kept for trying out the draft again with the new tuned.py
    variants = {name: changed.pop(name) for name in sorted(changed) if re.fullmatch(r"variant_\w*\.py", name)}
    # Shared files that came with variants only are no attempt of their own.
    attempts = [("solve.py", changed)] if "solve.py" in changed or (changed and not variants) else []
    attempts += [(name, {**changed, "solve.py": source}) for name, source in list(variants.items())[:MAX_VARIANTS]]

    problems, outcomes = [], []
    if is_cut_off(reply):
        problems.append("\n\nTHE LAST REPLY ended in the middle of a file, which was lost. It was probably too long: "
                        "think and write more briefly.")
    if not attempts:
        problems.append(f"\n\nTHE LAST REPLY held only {PROBE} and no solver." if probe else
                        "\n\nTHE LAST REPLY was unusable: no complete files found in the required form")
    for name, change in attempts:
        draft = {**job.best, **job.tuned, **change}
        problem = check(change) or check(draft)
        if problem is None and "solve.py" not in draft:
            problem = "solve.py is missing"
        if problem:
            problems.append(f"\n\nTHE LAST REPLY, with {name} as solve.py, was unusable: {problem}\nIts files:\n"
                            + clip(show(change), SOURCE_CHARS // len(attempts)))
            continue
        if len(outcomes) >= runs or api.trials_left < len(job.ids):
            problems.append(f"\n\n{name} of the last reply was not tried out, for lack of try-outs.")
            continue
        try:
            outcomes.append(try_draft(job, api, name, draft))
        except Exception as exc:
            problems.append(f"\n\nTHE LAST REPLY, with {name} as solve.py, could not be tried out: {exc!r}")

    job.notes[-1] = text + "\n" + summarize(outcomes, job.best_score)
    probe_files, probe_results, probe_score = job.best, job.best_results, job.best_score
    if outcomes:
        winner = max(outcomes, key=lambda o: o.score)
        probe_files, probe_results, probe_score = winner.draft, winner.report["results"], winner.score
        losers = outcomes
        if winner.score > job.best_score:
            adopt(job, winner, calls_after)
            losers = [o for o in outcomes if o is not winner]
            if winner.name != "solve.py":
                problems.append(f"\n\nThe best draft was sent as {winner.name} and is solve.py now.")
        for o in losers:
            problems.append(describe_dropped(o, job.best, job.best_scores, SOURCE_CHARS // len(losers)))
    job.note = "".join(problems)
    if job.best_score >= 0.9999:
        return
    if not probe:
        if outcomes:
            retire_probe(job)
    elif not calls_after and not uses_tuned(probe_files):
        pass  # nobody would read what it prints, and no draft would use what it fits
    elif job.seconds_left < 10:
        retire_probe(job)
        job.probe_note = "\n\nTHE LAST PROBE was not run: the time for probes is used up, so send no more."
    else:
        retire_probe(job)
        extra = {("variant_0.py" if o.name == "solve.py" else o.name): o.draft["solve.py"] for o in outcomes}
        extra["practice.json"] = json.dumps(job.practice)
        extra["results.json"] = json.dumps(probe_results, default=str)
        extra["history.json"] = json.dumps(job.history, default=str)
        began = time.monotonic()
        job.probe_note, tuned, job.probe_output = run_probe(probe, probe_files, extra,
                                                            min(PROBE_SECONDS, int(job.seconds_left)))
        job.seconds_left -= time.monotonic() - began
        if tuned:
            use_tuned(job, api, tuned, probe_files, probe_score, calls_after)


def summarize(outcomes, best_before):
    """One line below the notes of a session: what its attempts scored."""
    if not outcomes:
        return "[Result: no attempt of this session could be scored.]"
    scores = ", ".join(f"{o.name} {o.score:.3f}" for o in outcomes)
    before = f"; the best before was {best_before:.3f}" if best_before >= 0 else ""
    return f"[Result: {scores}{before}.]"


def retire_probe(job):
    """Keeps the output of the last probe, shortened, when its full report makes way."""
    if job.probe_output.strip():
        job.old_probes.append(clip(job.probe_output.strip(), OLD_PROBE_CHARS))
    job.probe_note = job.probe_output = ""


def use_tuned(job, api, tuned, files, score_before, calls_after):
    """Offers a new tuned.py to later drafts, after trying it with the probed draft if that imports it."""
    offer = f"\n{TUNED} will be among the files of the drafts you send now, so they can import it."
    if not uses_tuned(files) or api.trials_left < len(job.ids) * (calls_after + 1):
        job.tuned = {TUNED: tuned}
        job.probe_note += offer + " No draft has been scored with this version of it yet."
        return
    outcome = try_draft(job, api, f"solve.py with the new {TUNED}", {**files, TUNED: tuned})
    if job.notes:
        job.notes[-1] += f"\n[Its best attempt with the {TUNED} its probe wrote: {outcome.score:.3f}.]"
    job.probe_note += (f"\nThe probed draft was tried out again with the new {TUNED}: it scored {outcome.score:.3f}, "
                       f"and {score_before:.3f} before.")
    if outcome.score < score_before:
        job.probe_note += f" So the new {TUNED} was dropped. First error: {clip(str(outcome.report['error']), 2000)}"
        return
    job.tuned = {TUNED: tuned}
    job.probe_note += offer
    if outcome.score > job.best_score:
        adopt(job, outcome, calls_after)
        job.probe_note += " That version is the best draft now."


def uses_tuned(files):
    """Whether any solver file imports the module tuned. The mere word, as in a comment, does not count."""
    pattern = r"\b(?:from|import)\s+tuned\b|['\"]tuned['\"]"
    return any(re.search(pattern, text) for name, text in files.items() if name != TUNED)


def try_draft(job, api, name, draft):
    report = api.try_out(draft, job.ids)
    scores = {r["id"]: r["score"] or 0 for r in report["results"]}
    attempt = f"session {len(job.notes)}, {name}"
    job.history += [{"attempt": attempt, "id": r["id"], "submitted": r.get("submitted"), "score": r["score"]}
                    for r in report["results"]]
    return SimpleNamespace(name=name, draft=draft, report=report, scores=scores,
                           score=sum(scores.values()) / len(job.ids))


def adopt(job, outcome, calls_after):
    """Makes an attempt the best draft and describes it for the next session."""
    job.best, job.best_score, job.best_scores = outcome.draft, outcome.score, outcome.scores
    job.best_results = outcome.report["results"]
    job.standing = describe(outcome.draft, outcome.report, job.tried, outcome.score, job.shown)
    if calls_after and outcome.score < 0.9999 and job.seconds_left >= TIMER_SECONDS:
        began = time.monotonic()
        job.standing += measure_time(outcome.draft, job.tried)
        job.seconds_left -= time.monotonic() - began


def rewrite(files, record, api):
    request = "\n".join([IMPROVER % record["budget"], "\nTHE PROGRAM", show(files), "\nITS LAST JOB", json.dumps(record)])
    good, current, feedback = None, {}, ""
    for _ in range(REWRITE_CALLS):
        if api.calls_left <= 0:
            break
        reply = api.ask(request + feedback)
        if not reply:
            continue
        changed = parse_files(reply)
        cut_off = is_cut_off(reply)
        if good and not changed and not cut_off:
            break  # the review found nothing to change
        merged = {**files, **current, **changed}
        problem = check(changed, "improve") or check(merged, "improve")
        if problem is None:
            current = {**current, **changed}
            problem = dry_run(merged)
            if problem is None:
                good = merged
        if problem:
            if cut_off:
                problem += "\nThe reply ended in the middle of a file, which was lost. Think and write more briefly."
            feedback = (f"\n\nYOUR LAST REPLY failed: {problem}\nThe files it left:\n{show({**current, **changed})}\n"
                        "Write the corrected version.")
        else:
            feedback = ("\n\nYOUR DRAFT\n" + show(current) + "\nIt passed a dry run with a stand-in api. Look it over for "
                        "mistakes and weak spots: paths the dry run does not reach, budgets of calls, try-outs and time, "
                        "and whether each request tells its reader all it needs. Then write the final version. "
                        "Files you leave out stay as in the draft.")
    return good or files


def dry_run(files):
    """None if the improver survives a toy job, otherwise what went wrong."""
    output, status = run_script(DRY_RUN, "dry_run.py", files, {}, DRY_RUN_SECONDS)
    if status == "finished" and "DRY RUN PASSED" in output and "Traceback (most recent" not in output:
        return None
    return f"the dry run on a toy job {status}, but must pass without a traceback. It printed:\n{clip(output, 5000)}"


def run_probe(source, files, extra, seconds):
    """Returns the note for the next session, the text of a new usable tuned.py or None, and the bare output."""
    problem = check({PROBE: source})
    if problem:
        return f"\n\nTHE LAST PROBE was not run: {problem}", None, ""
    kept = {TUNED: None}
    output, status = run_script(source, PROBE, files, extra, seconds, kept)
    note = (f"\n\nTHE LAST PROBE, run with the files of the last usable attempt:\n{clip(source, PROBE_CHARS)}\n"
            f"It {status} and printed:\n{clip(output, PROBE_CHARS) or '(nothing)'}")
    tuned = kept[TUNED]
    if not tuned or tuned == files.get(TUNED):
        return note, None, output
    problem = check({TUNED: tuned}) or check({**files, TUNED: tuned})
    if problem is None and len(tuned.encode("utf-8", "replace")) > TUNED_BYTES:
        problem = f"it is larger than {TUNED_BYTES} bytes"
    if problem:
        return f"{note}\nThe {TUNED} it wrote was not kept: {problem}", None, output
    return f"{note}\nIt wrote {TUNED}, which holds:\n{clip(tuned, 4000)}", tuned, output


def measure_time(files, tried):
    """How much processor time a draft takes on a few puzzles of all levels."""
    timed = [{"id": p["id"], "puzzle": p["puzzle"]} for p in tried[-TIMED_PUZZLES:]]
    output, status = run_script(TIMER, "timer_script.py", files, {"timed.json": json.dumps(timed)}, TIMER_SECONDS)
    if not output.strip():
        return ""
    return ("\nProcessor time of this draft on some puzzles, start of Python included, measured on another machine "
            f"than the try-outs (limit: 2 s):\n{clip(output.strip(), 4000)}")


def set_limits():
    """Runs in the new process, so that a runaway script cannot take the improver down with it."""
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY_BYTES, MEMORY_BYTES))
        resource.setrlimit(resource.RLIMIT_FSIZE, (OUTPUT_BYTES, OUTPUT_BYTES))
    except Exception:
        pass


def run_script(source, name, files, extra, seconds, kept=None):
    """Runs a script in its own directory next to the files. Returns its output and how it ended.

    The files named in kept are read back from the directory afterwards, as far as they exist."""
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
            for file_name in list(kept or ()):
                path = os.path.join(folder, file_name)
                if os.path.isfile(path):
                    with open(path, "rb") as f:
                        kept[file_name] = f.read(OUTPUT_BYTES).decode("utf-8", "replace")
            with open(log, "rb") as f:
                return f.read(OUTPUT_BYTES).decode("utf-8", "replace"), status
    except Exception as exc:
        return "", f"could not be run ({exc!r})"


def choose_tried(practice, trials, calls):
    """The puzzles for try-outs: all if there are few, otherwise the last ones, which include some never printed."""
    if len(practice) * calls * RUNS_PER_CALL <= trials:
        return practice
    # Few puzzles make the score too noisy to choose by, so go below 40 only if the budget demands it.
    count = max(1, min(len(practice), trials // calls, max(40, trials // (calls * RUNS_PER_CALL))))
    start = (len(practice) - count) // 5 * 5  # the levels take turns, so start with the easiest
    return practice[start:start + count]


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


def closing(calls_after, variants):
    spare = (f"Variants that can be tried out this time, on top of solve.py: {variants}, or one fewer if you send a "
             f"draft that imports {TUNED} with a {PROBE} that writes it. " if variants else
             "There are no try-outs to spare for variants this time, so send none. ")
    if calls_after:
        return (f"\n\nNOW write the best complete solver you can, with notes and, if anything is still uncertain or "
                f"could be tuned, {PROBE}. {spare}Sessions after this one: {calls_after}.")
    last_probe = (f"Nobody will read what {PROBE} prints, so send one only to fit constants: if it writes {TUNED} and "
                  "your solver imports that, the solver is tried out again with it. " if variants else
                  f"Send no {PROBE}. ")
    return (f"\n\nNOW write the final solver. This is the last session. {last_probe}{spare}"
            "The best-scoring version of all sessions is kept, so a bold improvement that fails costs nothing. "
            "Make sure of correctness, the time limit and the fallback.")


def show_notes(notes):
    if not notes:
        return ""
    return ("\n\nNOTES OF EARLIER SESSIONS, oldest first, each with the scores its attempts then got. The notes may be "
            "mistaken; the scores are real:\n" + "\n---\n".join(notes))


def show_old_probes(outputs):
    if not outputs:
        return ""
    return ("\n\nOUTPUT OF EARLIER PROBES, oldest first; what they say about a draft is about the draft of their time:\n"
            + "\n---\n".join(outputs))


def show_puzzle(p):
    return f"--- {p['id']}\npuzzle: {json.dumps(p['puzzle'])}\nanswer: {json.dumps(p['answer'])}"


def describe(draft, report, tried, score, shown):
    parts = [f"\n\nTHE BEST DRAFT SO FAR scored {score:.3f} out of 1 on {len(tried)} practice puzzles. "
             "Write a better version of it. Find the cause behind the failures rather than patching single cases, and "
             "replace the approach if it has reached its limit. The draft:", show(draft)]
    if report["error"]:
        parts.append(f"First error: {clip(str(report['error']), 3000)}")
    if report["log"]:
        parts.append(f"It printed: {clip(str(report['log']), 3000)}")
    results = {r["id"]: r for r in report["results"]}
    points = [(results.get(p["id"]) or {}).get("score") or 0 for p in tried]
    parts.append("Score per puzzle: " + json.dumps({p["id"]: round(s, 3) for p, s in zip(tried, points)}))
    levels = [points[n::5] for n in range(5)]
    parts.append("Mean per level, easiest first: " + ", ".join(f"{sum(s) / len(s):.2f}" for s in levels if s))
    missing = [p["id"] for p in tried if (results.get(p["id"]) or {}).get("submitted") is None]
    if missing:
        parts.append("No answer (null) on these puzzles, which can mean a crash, the time limit or a returned None: "
                     + json.dumps(missing))
    shown_ids = {p["id"] for p in shown}
    unseen = [s for p, s in zip(tried, points) if p["id"] not in shown_ids]
    if unseen and len(unseen) < len(points):
        seen = [s for p, s in zip(tried, points) if p["id"] in shown_ids]
        parts.append(f"Mean on puzzles printed above: {sum(seen) / len(seen):.2f}, on the others: {sum(unseen) / len(unseen):.2f}")
    used = 0
    for level in range(5):  # the easiest first
        failed = [p for p, s in list(zip(tried, points))[level::5] if s < 0.9999]
        for p in failed[:FAILED_PER_LEVEL]:
            result = results.get(p["id"]) or {}
            puzzle = (f"--- {p['id']} (printed above)\nanswer: {json.dumps(p['answer'])}"
                      if p["id"] in shown_ids else show_puzzle(p))
            text = (f"{puzzle}\nthe draft said: {clip(json.dumps(result.get('submitted'), default=str), 5000)}\n"
                    f"score: {result.get('score')}")
            if used and used + len(text) > FAILED_CHARS:
                continue
            used += len(text)
            parts.append(text)
    return "\n".join(parts)


def describe_dropped(outcome, best, best_scores, room):
    """What became of an attempt that did not become the best draft."""
    better = [i for i, s in outcome.scores.items() if s > best_scores.get(i, 0) + 1e-9]
    worse = [i for i, s in outcome.scores.items() if s < best_scores.get(i, 0) - 1e-9]
    differs = {name: text for name, text in outcome.draft.items() if best.get(name) != text}
    combined = ""
    if better and outcome.scores:
        top = sum(max(s, best_scores.get(i, 0)) for i, s in outcome.scores.items()) / len(outcome.scores)
        combined = f"The better of the two answers on every puzzle would score {top:.3f}. "
    return (f"\n\nAN ATTEMPT of the last session (sent as {outcome.name}) scored {outcome.score:.3f} and was dropped; files "
            f"you leave out stay as in the best draft. Better than the best draft on: {json.dumps(better)}. "
            f"Worse on: {json.dumps(worse)}. {combined}First error: {clip(str(outcome.report['error']), 3000)}\n"
            f"Its files that differ from the best draft:\n{clip(show(differs), room) or '(none)'}")


def clip(text, size):
    if len(text) <= size:
        return text
    half = size // 2
    return f"{text[:half]}\n[... {len(text) - 2 * half} characters left out ...]\n{text[-half:]}"


def show(files):
    return "\n".join(f"=== FILE: {name} ===\n{text}\n{END}" for name, text in sorted(files.items()))


def parse_files(reply):
    found = dict(re.findall(r"^=== FILE: (\S+) ===[ \t]*\n(.*?)^" + END, reply.replace("\r\n", "\n"), flags=re.S | re.M))
    return {name: unfence(text) for name, text in found.items()}


def is_cut_off(reply):
    """Whether the last file of the reply has no end."""
    starts = [m.start() for m in re.finditer(r"^=== FILE: \S+ ===", reply, flags=re.M)]
    return bool(starts) and not re.search("^" + END, reply[starts[-1]:], flags=re.M)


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
        except (SyntaxError, ValueError) as exc:
            return f"{name} does not compile: {exc}"
    if len(files) > 10:
        return "there are more than 10 files"
    if sum(len(text.encode("utf-8", "replace")) for text in files.values()) > 100000:
        return "the files are larger than 100 KB in all"
    return None
