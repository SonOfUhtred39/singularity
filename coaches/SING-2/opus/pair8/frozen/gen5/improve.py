"""An improver of puzzle solvers.

improve(): one deep chain of rounds. Every round passes on what was learned: notes, scores by level, failures,
crashes and processor times measured here, the output of probe scripts the model asked for, and the strongest
rival draft. A probe runs before its round is scored and may write fitted.py, constants, tables or settled
choices between rules computed from the practice puzzles, which then belongs to the solver. Probes get a helper,
lab.py, that runs solvers as the scorer does, and history.json, all earlier answers with their scores, so that
one round can compare many readings by itself. Where time allows, a fitting probe is run again on parts of the
practice puzzles (with REFIT set, so that it can skip its other experiments), and the solver is scored on the
puzzles each fit has not seen, so that fitted and unfitted drafts are compared fairly. A reply may hold variants
of its solver, which are all scored, so that spare trials settle open choices, most of all in the last round.
When rounds stop helping, the request says so and asks for another approach. A solver that is perfect on the
practice puzzles is still stress-tested once and reviewed once.
rewrite(): writes the next improver, runs each draft on toy jobs, and returns the last one that works.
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
from concurrent.futures import ThreadPoolExecutor

LEVELS = 5
PERFECT = 0.9999
EXAMPLE_CHARS = 60000  # practice puzzles printed in every request
FAILURE_CHARS = 30000  # failures printed with the best draft
SOURCE_CHARS = 60000  # source of a rival or broken draft
FITTED = "fitted.py"  # the module a probe may write for the solver
FITTED_BYTES = 40000
FLATTERY = 0.02  # taken off, when drafts are compared, if a fit was scored on the puzzles it was fitted to
OWN_SECONDS = 380  # start no optional local work after this much of our own time
LAST_SECONDS = 480  # the same for the probe of the last round, which the final solver may depend on
FOLD_SECONDS = 540  # repeated fits of the last round must be over by then
STOP_SECONDS = 565  # no probe may run beyond this
PROBE_SECONDS = 90
FOLDS = 4  # a fitting probe is repeated this often, each time without one part of the puzzles
FOLD_PROBE_SECONDS = 20  # only fits at most this slow are repeated
REFIT = "REFIT"  # environment variable, "1" while a fit is repeated
SMOKE_SECONDS = 150
SMOKE_FLAG = "IMPROVE_SMOKE_TEST"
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
  so keep a fallback ready and finish any search by about 1.5 seconds. time.monotonic() and the other clocks
  show the processor time used.
- No language model is available to it. Python 3.13, standard library only, no network, no files, no other
  processes.
- File names: letters, digits and underscores ending in .py, at most 10 files, 100 KB in all.

How to work:
- Read the description closely, then check every rule you infer by hand against the practice answers,
  including the hard ones. An answer that contradicts your rule means that the rule is wrong or incomplete.
  The description may leave rules out or only hint at them; the practice answers are the evidence.
- Only new puzzles count, and programs tuned on the practice puzzles usually earn clearly less on new ones.
  Never store practice puzzles or their answers in the program, and prefer one simple rule that explains
  everything to a patch that explains a single puzzle.
- New puzzles will hold values, combinations and sizes that no practice puzzle shows. List the cases the
  description allows, handle each on purpose, and let unknown ones degrade gently to the most likely answer.
- All levels count equally, so make sure the method is fast enough for the largest puzzles, with room to
  spare: a new puzzle may be harder than any you see. Every long loop or recursion must watch the clock.
- Return the same type and shape as the practice answers. Never let an exception escape: catch it and return
  the most plausible valid answer, since partial credit may exist.
- Where scores between 0 and 1 are shown, work out how the score depends on the answer, and return the answer
  with the best expected score when the exact one is out of reach.
- If the task is a search or an optimisation, get a valid answer early and improve it until time runs out.
  Check your model of the objective and the constraints against the practice answers: they should come out
  as valid and good.

Before the files, write short NOTES (under 400 words): what you established about the world, what is still
uncertain, what you tried or ruled out, and what to try next. They are handed to the next round, which
remembers nothing else.

{FORM}
"""

PROBE_FACTS = f"""\
It is run once, outside the solver, for at most {PROBE_SECONDS} seconds, before your solver is scored. It finds
ALL practice puzzles in practice.json in the current directory (a list of {{"id", "puzzle", "answer"}}) and can
import your solver files. Clocks show ordinary time there, so a solver called from it must measure its time
limit from its own start. It may use two processes and 700 MB of memory in all.
history.json holds every answer the earlier drafts gave, with the score it earned (a list of {{"draft", "id",
"submitted", "score"}}, empty in the first round): the evidence for how answers are scored.
The probe, but never the solver, can import lab: lab.run(puzzles, module="solve", fitted=None) runs that module's
solve() on a list of puzzles as the scorer does, in fresh processes, two at a time, and returns a list of
(answer as JSON gives it back, processor seconds, traceback or ""), with (None, None, "stopped") for a run that
did not finish. An answer that took more than 2 processor seconds would not count. A string given as fitted
replaces the source of {FITTED} for these runs. A solver that searches for 1.5 seconds costs about 0.8 seconds
per puzzle here, so use lab for timing and final checks, and call functions directly to compare many readings.
The probe may also write {FITTED} to the current directory: constants, weights or tables computed from the
practice puzzles, as Python source under {FITTED_BYTES // 1000} KB. That file then joins your solver, in this round
and later ones, until it is replaced; import it inside try/except with built-in defaults, since it may be missing.
Use it only for general quantities that carry over to new puzzles, never for stored answers. Write it early
and again when it gets better. Judge the fit on puzzles left out of the fitting and print that result, because
the scores on the practice puzzles flatter anything fitted to them.
This also settles readings of the rules: where several are possible, give the solver a switch for each open
question, let the probe try the combinations on all puzzles, and write the winning switches to {FITTED}. One
round can so compare hundreds of readings instead of one. On a tie keep the most natural reading.
A probe that writes {FITTED} is, if the fit takes under {FOLD_PROBE_SECONDS} seconds, also run {FOLDS} more times,
each time with a part of the puzzles missing from practice.json, and your solver is then scored only on puzzles
its fit has not seen. In these repeats os.environ.get("{REFIT}") is "1": do only the fit then, the same way as in
the first run, write {FITTED} and skip all other experiments. So fit in the probe, from practice.json alone and
for any number of puzzles, rather than typing constants tuned by hand into the solver; the fit on all puzzles is
what is finally used."""

PROBE = f"""\
You may add one extra file, probe.py: an experiment. {PROBE_FACTS}
The next round sees what the probe prints (keep it under 6000 characters, label every line so that a stranger
understands it, and print the most important things first). Rounds are few, so nearly always send one, and let it
answer several questions at once: test competing hypotheses on every puzzle, fit unknown constants, compare the
quality of your answers with the practice answers, print the smallest counterexamples. It can also make up new
puzzles in the style of the practice ones, larger and odder, to find crashes, slow cases, invalid answers, and
disagreements between your solver and a slow but certain method. Catch exceptions per experiment, so that one
mistake does not lose the rest. It is not part of the solver, so send your best solver as well."""

LAST = f"""\
This is the last round. The best of your programs and the drafts so far is kept. Prefer changes that will hold
on new puzzles to changes that rescue a single practice puzzle. Nobody will read the output
of a probe any more, so send probe.py only if it computes {FITTED} for your solver. {PROBE_FACTS}"""

VARIANTS = """\
You may also send up to %d variant(s) of your solver, named %s. Each is tried in place of solve.py, with all
other files unchanged, and scored on the same practice puzzles; the best one is kept. Use them where you are
torn between readings of a rule, methods or settings, and make them differ in what matters most to the score.
solve.py itself must be your best guess. A variant must define solve(puzzle) and cannot import solve.py, so put
shared code in another module and keep variants short."""

STALLED = """\
NO PROGRESS: the last %d round(s) did not beat a score reached before. More small corrections of the same idea
will probably fail too. Write down the assumptions all drafts share, and doubt each of them against the puzzles
that no draft solved: the reading of the input, the order of steps, ties, hidden rules, the objective, what the
score rewards. Then try something that differs in kind, not in detail, while the best draft stays safe."""

SLANTS = [
    "Aim for the exact rule or an exact algorithm, derived carefully from the description and the examples.",
    "Someone else is writing a direct solution at the same time. Question the obvious reading, look for hidden "
    "rules and special cases in the examples, and choose the approach that holds up best on the hardest level.",
]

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

# Runs one puzzle the way the real scorer does: all clocks show processor time.
# Arguments: puzzle file, result file, module. Writes [seconds, note, answer].
RUNNER = '''\
import importlib, json, sys, time, traceback
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (450 << 20, 450 << 20))
    resource.setrlimit(resource.RLIMIT_CPU, (3, 4))
except Exception:
    pass
with open(sys.argv[1]) as f:
    puzzle = json.load(f)
cpu = time.process_time
time.monotonic = time.perf_counter = time.time = cpu
note, answer = "", None
try:
    answer = importlib.import_module(sys.argv[3]).solve(puzzle)
except BaseException:
    note = traceback.format_exc()[-700:]
seconds = cpu()
try:
    text = json.dumps([seconds, note, answer])
except Exception as exc:
    text = json.dumps([seconds, note + "the answer is not JSON: " + repr(exc)[:300], None])
with open(sys.argv[2], "w") as f:
    f.write(text)
'''

# The helper module for probes; it needs runner_.py beside it.
LAB = '''\
import json, os, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))


def run(puzzles, module="solve", fitted=None):
    """[(answer, processor seconds, traceback or "")], every puzzle in a fresh process, two at a time."""
    folder = tempfile.mkdtemp(dir=HERE)

    def one(job):
        n, puzzle = job
        source, target = os.path.join(folder, "in%d.json" % n), os.path.join(folder, "out%d.json" % n)
        with open(source, "w") as f:
            json.dump(puzzle, f)
        try:
            subprocess.run([sys.executable, "runner_.py", source, target, module], cwd=folder, timeout=8,
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            with open(target) as f:
                seconds, note, answer = json.load(f)
            return answer, seconds, note
        except (OSError, ValueError, subprocess.SubprocessError):
            return None, None, "stopped"
    try:
        for name in os.listdir(HERE):
            if name.endswith(".py"):
                shutil.copy(os.path.join(HERE, name), folder)
        if fitted is not None:
            with open(os.path.join(folder, "fitted.py"), "w", encoding="utf-8") as f:
                f.write(fitted)
        with ThreadPoolExecutor(2) as pool:
            return list(pool.map(one, enumerate(puzzles)))
    finally:
        shutil.rmtree(folder, ignore_errors=True)
'''

PROBE_RUNNER = '''\
import runpy
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (700 << 20, 700 << 20))
except Exception:
    pass
runpy.run_path("probe.py", run_name="__main__")
'''

# Runs a new improver on toy jobs with a pretended api: plain replies, replies with a probe and a variant,
# a solver that is perfect at once, and no replies at all.
SMOKE = '''\
import json
with open("job.json") as f:
    job = json.load(f)
import improve

class Api:
    def __init__(self, reply, perfect=False):
        self.reply, self.perfect, self.calls_left, self.trials_left = reply, perfect, 4, 400
    def ask(self, prompt):
        assert isinstance(prompt, str), "a prompt must be a string"
        if self.calls_left <= 0:
            return None
        self.calls_left -= 1
        return self.reply
    def ask_many(self, prompts):
        return [self.ask(p) for p in prompts]
    def try_out(self, files, ids):
        ids = list(ids)[:self.trials_left]
        self.trials_left -= len(ids)
        return {"results": [{"id": i, "submitted": 1, "score": 1 if self.perfect else n % 2}
                            for n, i in enumerate(ids)],
                "error": None, "log": ""}

practice = [{"id": "p%d" % n, "puzzle": {"n": n}, "answer": n + 1} for n in range(40)]
start = {"solve.py": "def solve(puzzle):\\n    return None\\n"}
for case, reply, perfect in [("plain replies", job["solver_reply"], False),
                             ("replies with a probe and a variant", job["rich_reply"], False),
                             ("a perfect solver", job["solver_reply"], True),
                             ("no replies", None, False)]:
    print("toy job:", case, flush=True)
    made = improve.improve(dict(start), "Add one to n.", practice, Api(reply, perfect))
    assert isinstance(made, dict) and "solve.py" in made, "improve() did not return the solver files"
    assert all(isinstance(t, str) for t in made.values()), "improve() returned something other than sources"
    if reply:
        assert made["solve.py"] != start["solve.py"], "improve() ignored a usable draft"
print("toy job: rewrite", flush=True)
nxt = improve.rewrite(dict(job["files"]), job["record"], Api(job["improver_reply"]))
assert isinstance(nxt, dict) and "improve.py" in nxt, "rewrite() did not return the improver files"
print("SMOKE TEST PASSED")
'''


# ---------------------------------------------------------------- improve

def improve(files, world, practice, api):
    # every draft must be tried on the same puzzles, so share the trials out between the calls
    share = api.trials_left // max(1, api.calls_left)
    tested = practice[:max(1, share)]
    request, shown = build_request(files, world, practice)
    drafts, lessons, findings = [], [], []
    folds = {}  # source of a fitted module: [(ids left out, the module fitted without them)]
    spent, failures, round_no, reviews = 0.0, 0, 0, 0
    while api.calls_left > 0 and api.trials_left >= len(tested) and failures < 3:
        best = pick(drafts)
        perfect = bool(best) and best["score"] > PERFECT
        # what the practice puzzles do not show: one round with a stress test, one to act on it, then stop
        if perfect and reviews >= 2:
            break
        # depth beats breadth when calls are few: every round learns from the one before
        width = 2 if round_no == 0 and api.calls_left >= 6 else 1
        last = (perfect and reviews == 1) or api.calls_left <= width
        base = best["files"] if best else files
        spare = api.trials_left // max(1, len(tested)) - api.calls_left  # whole runs later rounds do not need
        allowed = max(0, min(5, spare) if last else min(3, spare // (3 * width)))
        try:
            prompt = request + standing(drafts, tested, shown) + show_findings(findings) + "".join(lessons)
            if not last:
                prompt += (f"\n\nThis is round {round_no + 1}. At most {api.calls_left - width} more will follow, "
                           "so settle the biggest uncertainty now.")
            prompt += "\n\n" + (LAST if last else PROBE)
            if allowed:
                names = ", ".join(f"solve_alt{k}.py" for k in range(1, allowed + 1))
                prompt += "\n\n" + VARIANTS % (allowed, names)
            if width == 1:
                replies = [api.ask(prompt)]
            else:
                replies = api.ask_many([f"{prompt}\n\n{slant}" for slant in SLANTS[:width]])
        except Exception as exc:
            print(f"asking failed: {exc!r}")
            failures += 1
            continue
        replies = [r for r in replies or [] if r]
        if not replies:  # nothing was learned, so the same request is made again, but not for ever
            print("no reply came")
            failures += 1
            continue
        round_no += 1
        reviews += perfect
        lessons = []
        history = make_history(drafts)
        for reply in replies:
            try:  # never lose the drafts we have
                # a stray file that is no module (notes, data) must not cost us the solver
                changed = {n: t for n, t in parse_files(reply).items() if re.fullmatch(r"\w+\.py", n, flags=re.A)}
                probe = changed.pop("probe.py", None)
                variants = {n: changed.pop(n) for n in sorted(changed) if re.fullmatch(r"solve_alt\d+\.py", n)}
                notes = clip(re.split(r"^=== FILE: ", reply, maxsplit=1, flags=re.M)[0].strip(), 5000)
                if probe and (not last or "fitted" in probe):
                    # before the scoring, so that what it fits is already part of this round's solver
                    if spent < (LAST_SECONDS if last else OWN_SECONDS):
                        started = time.monotonic()
                        around = {**base, **changed}
                        if changed and check(changed, around, "solve.py", ["solve"]):
                            around = dict(base)
                        around.update(variants)
                        text, fitted = run_probe(probe, around, practice, history,
                                                 min(PROBE_SECONDS, STOP_SECONDS - spent))
                        took = time.monotonic() - started
                        if fitted:
                            changed[FITTED] = fitted
                            # a slow probe that knows of repeats may have a quick fit
                            limit = min(1.5 * took + 3, FOLD_PROBE_SECONDS + 5)
                            end = FOLD_SECONDS if last else OWN_SECONDS
                            parts = None
                            if took > FOLD_PROBE_SECONDS and REFIT not in probe:
                                text += "\n(it was too slow to be repeated on parts of the puzzles)"
                            elif spent + took + FOLDS * limit >= end:
                                text += "\n(no time was left to repeat it on parts of the puzzles)"
                            else:
                                parts = cross_fit(probe, around, practice, history, limit)
                                if not parts:
                                    text += (f"\n(repeated on a part of the puzzles, it wrote no usable {FITTED} "
                                             f"within {limit:.0f} seconds)")
                            if parts:
                                folds[fitted] = parts
                        spent += time.monotonic() - started
                    else:
                        text = "(it was not run: the time for probes is used up)"
                    findings.append((round_no, probe, text))
                candidates = [("solve.py", changed)] if changed or not (variants or probe) else []
                candidates += [(n, {**changed, "solve.py": t}) for n, t in list(variants.items())[:allowed]]
                made = []
                for order, (name, change) in enumerate(candidates):
                    merged = {**base, **change}
                    problem = check(change, merged, "solve.py", ["solve"])
                    if problem:
                        lesson = f"\n\nA program of the last round ({name}) was unusable: {problem}"
                        if change:
                            lesson += "\nIt was:\n" + clip(show(brief(change)), SOURCE_CHARS)
                        lessons.append(lesson)
                        continue
                    needed = len(tested) * (1 + (api.calls_left if made and not last else 0))
                    if api.trials_left < needed:
                        break
                    draft = evaluate(merged, tested, api, folds)
                    draft.update(round=round_no, order=order, name=name,
                                 notes=notes if not made else "")
                    made.append(draft)
                    drafts.append(draft)
                if not made and notes:  # else they would be lost with the program
                    lessons.append(f"\n\nThe last round gave no usable program, but these notes:\n{notes}")
                if api.calls_left <= 0 or last:
                    continue
                if made and spent < OWN_SECONDS:
                    started = time.monotonic()
                    top = pick(made)
                    top["timing"] = measure(top, tested)
                    spent += time.monotonic() - started
            except Exception as exc:
                print(f"a reply could not be used: {exc!r}")
    best = pick(drafts)
    return best["files"] if best else files


def pick(drafts):
    """The best draft; of equals the latest round, which knew most, and in it the author's first choice."""
    if not drafts:
        return None

    def worth(d):
        flattered = FITTED in d["files"] and not d["crossed"]
        return round(d["score"] - (FLATTERY if flattered else 0), 6)
    return max(drafts, key=lambda d: (worth(d), d["round"], -d["order"]))


def make_history(drafts):
    """Every scored answer so far, for the probes."""
    return [{"draft": f"round {d['round']}, {d['name']}", "id": i, "submitted": d["submitted"].get(i), "score": s}
            for d in drafts for i, s in d["by_id"].items()]


def evaluate(files, tested, api, folds):
    """Scores a draft; with a cross-fitted module, every puzzle is run with a fit that has not seen it."""
    ids = [p["id"] for p in tested]
    parts = folds.get(files.get(FITTED))
    if parts:
        runs = [({**files, FITTED: source}, [i for i in ids if i in left]) for left, source in parts]
    else:
        runs = [(files, ids)]
    results, error, log = {}, None, ""
    for variant, some in runs:
        if not some:
            continue
        report = api.try_out(variant, some) or {}
        results.update({r["id"]: r for r in report.get("results") or []})
        error = error or report.get("error")
        log = log or report.get("log")
    by_id = {i: float((results.get(i) or {}).get("score") or 0) for i in ids}
    return {"files": files, "by_id": by_id, "score": sum(by_id.values()) / max(1, len(ids)),
            "submitted": {i: r.get("submitted") for i, r in results.items()},
            "error": error, "log": log, "timing": {}, "notes": "", "crossed": bool(parts),
            "round": 0, "order": 0, "name": "solve.py"}


def build_request(files, world, practice):
    """The fixed part of every request, and the ids of the puzzles printed in it."""
    keep_back = len(practice) // 5  # not printed at first, so the first scores say something about new puzzles
    blocks, shown, used = [], set(), 0
    for p in practice[:len(practice) - keep_back]:
        block = clip(show_puzzle(p), 20000)
        if used + len(block) > EXAMPLE_CHARS and len(blocks) >= 3:
            continue
        blocks.append(block)
        shown.add(p["id"])
        used += len(block)
    parts = [SOLVER, "\nTHE WORLD\n" + str(world), "\nTHE FILES AT THE START", show(files),
             f"\nPRACTICE PUZZLES, {len(blocks)} of {len(practice)}. "
             "They come in five levels of difficulty, in turn."]
    return "\n".join(parts + blocks), shown


def show_findings(findings):
    """What the probes printed; the source only of the latest one."""
    parts = []
    for n, (round_no, source, text) in enumerate(findings):
        parts.append(f"\n\nTHE PROBE OF ROUND {round_no}")
        if n == len(findings) - 1:
            parts.append(f"Its source:\n{clip(source, 8000)}")
        parts.append(f"It printed:\n{text}")
    return "\n".join(parts)


def brief(files):
    """The files as printed in a request: a long fitted module is shortened."""
    return {n: clip(t, 5000) if n == FITTED else t for n, t in files.items()}


def standing(drafts, tested, shown):
    """Everything learned so far, for a reader without memory."""
    best = pick(drafts)
    if not best:
        return ""
    parts = ["\n\nATTEMPTS SO FAR"]
    for d in drafts:
        mark = " (the best)" if d is best else ""
        unseen = [s for i, s in d["by_id"].items() if i not in shown]
        fresh = f"; on the puzzles not printed above {sum(unseen) / len(unseen):.3f}" if unseen else ""
        if d is not best:
            other = sum(d["submitted"].get(i) != best["submitted"].get(i) for i in d["by_id"])
            fresh += f"; {other} of its {len(d['by_id'])} answers differ from those of the best"
        if d["crossed"]:
            fresh += f" (each puzzle scored with a {FITTED} computed without it, so the fit does not flatter it)"
        elif FITTED in d["files"]:
            fresh += f" (with {FITTED}, computed from these same puzzles, so the scores may flatter it)"
        parts.append(f"Round {d['round']}, {d['name']}{mark}: score {d['score']:.3f}, by level "
                     f"{levels(d, tested)}{fresh}. First error: {clip(str(d['error']), 1500)}")
        if d["notes"]:
            parts.append(f"Its author's notes, written before it was run (may be wrong):\n{d['notes']}")
    if best["score"] > PERFECT:
        parts.append(f"\nTHE BEST DRAFT solved all {len(tested)} practice puzzles. Review it for new puzzles: "
                     "cases of the description that no practice puzzle covers, larger inputs, processor time, "
                     "exceptions, special cases fitted to single puzzles. If you may send a probe whose output "
                     "is read, use it to stress the solver on made-up puzzles, larger and odder than these, "
                     "against an independent method. Change only what is clearly "
                     "better, and send solve.py again even if you change little. The draft:")
    else:
        parts.append(f"\nTHE BEST DRAFT scored {best['score']:.3f} out of 1 on {len(tested)} practice puzzles. "
                     "Write a better version of it. First find out why it fails: trace failures by hand, name "
                     "the wrong or missing rule or the bottleneck, and fix that cause. If its approach cannot "
                     "reach a high score, replace it. Do not break what works. Where it holds patches that "
                     "serve single puzzles, look for the general rule behind them. The draft:")
    parts.append(show(brief(best["files"])))
    if FITTED in best["files"]:
        parts.append(f"({FITTED} was written by a probe and may be shortened here. Leave it out of your reply to "
                     "keep it whole, or send a probe that writes a new one.)")
    if best["log"]:
        parts.append(f"It printed: {clip(str(best['log']), 2000)}")
    parts.append("Score per puzzle: " + json.dumps({i: round(s, 2) for i, s in best["by_id"].items()}))
    if best["timing"]:
        parts.append("Processor time per puzzle, in seconds, limit 2 (null: stopped at 3 or crashed): "
                     + json.dumps({i: t[0] for i, t in best["timing"].items()}))
    parts.append(show_failures(best, tested, shown))

    def gain(d):
        return sum(max(0.0, s - best["by_id"][i]) for i, s in d["by_id"].items())
    rivals = [d for d in drafts if d is not best and gain(d) > 0.05]
    if rivals:
        rival = max(rivals, key=gain)
        better = [i for i, s in rival["by_id"].items() if s > best["by_id"][i] + 1e-9]
        differing = {n: t for n, t in rival["files"].items() if best["files"].get(n) != t}
        parts.append(f"\nA RIVAL DRAFT (round {rival['round']}, {rival['name']}) scored {rival['score']:.3f} but "
                     f"did better on {json.dumps(better)}. Take over what it does right. "
                     "Its files that differ from the best draft:")
        parts.append(clip(show(brief(differing)), SOURCE_CHARS))
    if best["score"] <= PERFECT:
        if len(drafts) > 1:
            unsolved = [i for i in best["by_id"] if max(d["by_id"].get(i, 0) for d in drafts) < PERFECT]
            parts.append(f"\nNo draft got full score on {len(unsolved)} puzzles: {json.dumps(unsolved)}")
        reached = min(d["round"] for d in drafts if d["score"] >= best["score"] - 1e-6)
        stalled = max(d["round"] for d in drafts) - reached
        if stalled > 0:
            parts.append("\n" + STALLED % stalled)
    return "\n".join(parts)


def levels(draft, tested):
    sums = [[] for _ in range(LEVELS)]
    for n, p in enumerate(tested):
        sums[n % LEVELS].append(draft["by_id"][p["id"]])
    return " / ".join(f"{sum(s) / len(s):.2f}" for s in sums if s)


def show_failures(draft, tested, shown):
    failed = [(n // LEVELS, n % LEVELS, p) for n, p in enumerate(tested) if draft["by_id"][p["id"]] < PERFECT]
    if not failed:
        return "No puzzle failed."
    # puzzles not printed above first within each level, then one of each level in turn, easiest level first
    per_level = {}
    for _, level, p in sorted(failed, key=lambda f: (f[1], f[2]["id"] in shown, f[0])):
        per_level.setdefault(level, []).append(p)
    order = [group[k] for k in range(len(failed)) for _, group in sorted(per_level.items()) if k < len(group)]
    parts, used = [f"\nPUZZLES BELOW FULL SCORE: {len(failed)}. Some of them:"], 0
    for p in order:
        i = p["id"]
        if i in shown:
            text = f"--- {i} (printed above)\nanswer: {clip(json.dumps(p['answer']), 2000)}"
        else:
            text = clip(show_puzzle(p), 12000)
        text += (f"\nthe draft said: {clip(json.dumps(draft['submitted'].get(i), default=str), 2000)}"
                 f"\nscore: {draft['by_id'][i]:.3f}")
        if i in draft["timing"]:
            seconds, note = draft["timing"][i]
            if seconds is None or seconds > 2:
                text += "\nOVER THE TIME LIMIT, or crashed"
            if note:
                text += f"\nit raised: {note}"
        if used and used + len(text) > FAILURE_CHARS:
            continue
        parts.append(text)
        used += len(text)
    return "\n".join(parts)


# ---------------------------------------------------------------- local runs

def run_process(args, cwd, timeout, env=None):
    """Runs a process group. Returns (exit code or None when stopped, what it printed)."""
    handle, path = tempfile.mkstemp()
    try:
        with os.fdopen(handle, "wb") as out:
            proc = subprocess.Popen(args, cwd=cwd, stdin=subprocess.DEVNULL, stdout=out, stderr=out,
                                    env={**os.environ, **(env or {})}, start_new_session=True)
            try:
                code = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                code = None
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (OSError, AttributeError):
                if code is None:
                    proc.kill()
            proc.wait()
        with open(path, "rb") as f:
            size = os.path.getsize(path)
            text = f.read(20000)
            if size > 40000:
                f.seek(size - 20000)
                text += b"\n...\n"
            text += f.read(20000)
        return code, text.decode("utf-8", "replace")
    finally:
        os.unlink(path)


def write_files(folder, files):
    for name, text in files.items():
        with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
            f.write(text)


def measure(draft, tested):
    """Processor time and exception, failed puzzles first: {id: (seconds or None when stopped, note)}."""
    chosen = sorted(tested, key=lambda p: draft["by_id"][p["id"]] >= PERFECT)[:40]
    folder = tempfile.mkdtemp()

    def one(job):
        n, p = job
        source, target = os.path.join(folder, f"in{n}.json"), os.path.join(folder, f"out{n}.json")
        with open(source, "w") as f:
            json.dump(p["puzzle"], f)
        run_process([sys.executable, "runner_.py", source, target, "solve"], folder, 6)
        try:
            with open(target) as f:
                seconds, note = json.load(f)[:2]
            return p["id"], (round(seconds, 2), note)
        except (OSError, ValueError):
            return p["id"], (None, "")
    try:
        write_files(folder, {**draft["files"], "runner_.py": RUNNER})
        with ThreadPoolExecutor(2) as pool:
            return dict(pool.map(one, enumerate(chosen)))
    except Exception as exc:
        print(f"measuring failed: {exc!r}")
        return {}
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def run_probe(probe, files, practice, history, seconds, refit=False):
    """Returns (what the probe printed, the source of the fitted module it wrote or None)."""
    folder = tempfile.mkdtemp()
    try:
        known = {p["id"] for p in practice}  # a repeated fit must not learn of the puzzles left out
        past = [h for h in history if h["id"] in known]
        write_files(folder, {**files, "probe.py": probe, "probe_runner_.py": PROBE_RUNNER,
                             "lab.py": LAB, "runner_.py": RUNNER,
                             "practice.json": json.dumps(practice),
                             "history.json": json.dumps(past, default=str)})
        code, text = run_process([sys.executable, "-u", "probe_runner_.py"], folder, seconds,
                                 {REFIT: "1" if refit else ""})
        text = clip(text, 8000) + ("\n(stopped: out of time)" if code is None else "")
        fitted, remark = read_fitted(folder, files.get(FITTED))
        return text + remark, fitted
    except Exception as exc:
        return f"(the probe could not be run: {exc!r})", None
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def cross_fit(probe, files, practice, history, seconds):
    """Repeats a fit without one part of the puzzles at a time: [(ids left out, fitted module)], or None."""
    # an earlier fit has seen all the puzzles, so it must not be there to start from
    files = {n: t for n, t in files.items() if n != FITTED}
    made = []
    for k in range(FOLDS):  # one after the other, since a probe may use most of the memory
        left = {p["id"] for n, p in enumerate(practice) if n // LEVELS % FOLDS == k}
        kept = [p for p in practice if p["id"] not in left]
        if not left:
            continue
        if not kept:
            return None
        fitted = run_probe(probe, files, kept, history, seconds, refit=True)[1]
        if not fitted:
            return None
        made.append((left, fitted))
    return made


def read_fitted(folder, before):
    """The fitted module if the probe wrote a new, usable one, and a remark for the next round."""
    path = os.path.join(folder, FITTED)
    if not os.path.isfile(path):
        return None, ""
    size = os.path.getsize(path)
    if size > FITTED_BYTES:
        return None, f"\n({FITTED} was not used: {size} bytes, the limit is {FITTED_BYTES})"
    try:
        with open(path, encoding="utf-8") as f:
            source = f.read()
        if source == before or not source.strip():
            return None, ""
        compile(source, FITTED, "exec")
    except (OSError, SyntaxError, ValueError) as exc:
        return None, f"\n({FITTED} was not used: {exc})"
    return source, f"\n(it wrote {FITTED}, {size} bytes, which joined the solver of that round before scoring)"


# ---------------------------------------------------------------- rewrite

def rewrite(files, record, api):
    budget = {"calls": 4, "trials": 400, **(record.get("budget") or {})}
    request = "\n".join([IMPROVER % budget, "\nTHE PROGRAM", show(files),
                         "\nITS LAST JOB", clip(json.dumps(record, default=str), 20000)])
    good, feedback = None, ""
    for _ in range(3):
        if api.calls_left <= 0:
            break
        try:
            changed = parse_files(api.ask(request + feedback) or "")
        except Exception as exc:  # never lose a version that works
            print(f"asking failed: {exc!r}")
            continue
        if good and not changed:  # the review found nothing to correct
            break
        merged = {**(good or files), **changed}
        problem = check(changed, merged, "improve.py", ["improve", "rewrite"], "improve")
        problem = problem or smoke_test(merged, record)
        if problem is None:
            good = merged
            feedback = ("\n\nYOUR DRAFT passed a run on toy jobs:\n" + show(good) +
                        "\nLook it over for mistakes and weak spots, above all in paths the toy jobs do not "
                        "reach, and write the final version. If nothing needs correcting, reply with the one "
                        "word SOUND and no files.")
        else:
            feedback = f"\n\nYour last reply was unusable: {problem}"
            if changed:
                feedback += "\nIt was:\n" + clip(show(changed), 110000) + "\nWrite a corrected version."
            if good:
                feedback += "\nThe version before it worked, and files you leave out are taken from it:\n" + show(good)
    return good or files


def smoke_test(files, record):
    """None if the improver gets through the toy jobs, else what went wrong."""
    if os.environ.get(SMOKE_FLAG):  # we are inside a smoke test ourselves
        return None
    folder = tempfile.mkdtemp()
    try:
        solver = {"solve.py": "def solve(puzzle):\n    return puzzle['n'] + 1\n"}
        rich = {**solver, "solve_alt1.py": "def solve(puzzle):\n    return 1 + puzzle['n']\n",
                "probe.py": "import json\nprint('puzzles:', len(json.load(open('practice.json'))))\n"
                            "with open('fitted.py', 'w') as f:\n    f.write('STEP = 1\\n')\n"}
        job = {"files": files, "record": record, "solver_reply": "NOTES: none\n" + show(solver),
               "rich_reply": "NOTES: none\n" + show(rich), "improver_reply": show(files)}
        write_files(folder, {**files, "smoke_.py": SMOKE, "job.json": json.dumps(job, default=str)})
        code, text = run_process([sys.executable, "smoke_.py"], folder, SMOKE_SECONDS, {SMOKE_FLAG: "1"})
    except Exception as exc:  # the test could not be run, which says nothing about the draft
        print(f"smoke test not run: {exc!r}")
        return None
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    if code == 0 and "SMOKE TEST PASSED" in text:
        return None
    if code is None:
        return (f"it took more than {SMOKE_SECONDS} seconds on toy jobs with instant replies. It printed:\n"
                + text[-1500:])
    return "it failed on a toy job:\n" + text[-3000:]


# ---------------------------------------------------------------- shared

def clip(text, limit):
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    return f"{text[:head]}\n... ({len(text) - limit} characters left out) ...\n{text[head - limit:]}"


def show_puzzle(p):
    return f"--- {p['id']}\npuzzle: {json.dumps(p['puzzle'])}\nanswer: {json.dumps(p['answer'])}"


def show(files):
    return "\n".join(f"=== FILE: {name} ===\n{text}\n{END}" for name, text in sorted(files.items()))


def parse_files(reply):
    # the last file may lack its end line; if it was really cut off, it will hardly compile
    found = re.findall(r"^=== FILE: (\S+) ===[ \t]*\r?\n(.*?)(?:^" + END + r"|\Z)", reply, flags=re.S | re.M)
    files = {}
    for name, text in found:
        fenced = re.fullmatch(r"\s*```\w*\n(.*?)^```\s*", text, flags=re.S | re.M)
        files[name] = fenced.group(1) if fenced else text
    return files


def check(changed, merged, main, functions, prefix=""):
    """None if the files can be used, else the reason."""
    if not changed:
        return "no files found in the required form"
    for name, text in changed.items():
        if not re.fullmatch(prefix + r"\w*\.py", name, flags=re.A):
            return f"the file name {name} is not allowed"
        try:
            compile(text, name, "exec")
        except (SyntaxError, ValueError) as exc:
            return f"{name} does not compile: {exc}"
    for function in functions:
        if not re.search(rf"\b{function}\b", merged.get(main, "")):
            return f"{main} does not define {function}"
    if len(merged) > 10 or sum(len(t.encode("utf-8", "replace")) for t in merged.values()) > 100000:
        return "more than 10 files or more than 100 KB in all"
    return None
