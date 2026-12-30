"""An improver.

improve() builds a solver for a world: two independent drafts, then refinements of the best one. Every refinement
sees scores, failures with processor time and tracebacks, what rival drafts answered there, a sweep over all practice
puzzles that reveals slow cases and exceptions the solver swallowed, the notes and rival drafts of earlier sessions, and
the output of experiments (explore.py) that earlier sessions asked for. An experiment may also write tuned.py, a module
of settled switches, fitted constants or tables; it joins the solver if that raises the score. A draft that solves all
practice puzzles gets one review aimed at new puzzles. At the end a rival draft is packed in as a backup that answers
when the best one crashes, if the score does not suffer.
rewrite() writes the next improver: draft, smoke test with a fake api, review. Only a version that runs is returned.
"""

import collections
import concurrent.futures
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time

SHOWN_CHARS = 80000  # room for practice puzzles in the request
FAILED = 10  # failed puzzles printed in full with the best draft
FAILED_CHARS = 40000
BRIEF_CHARS = 8000  # room for the other failures, in short
RIVAL_CHARS = 40000  # room for the source of a rival draft
BROKEN_CHARS = 40000  # room for a reply that could not be used
EXPLORE_SECONDS = 90
SWEEP_SECONDS = 45  # for running a draft on all practice puzzles here
LOCAL_SECONDS = 400  # own time for experiments and diagnosis, of the 10 minutes
TUNED = "tuned.py"  # what an experiment may write for the solver
TUNED_BYTES = 60000
TUNED_SHOWN = 8000  # characters of it printed in a request
BACKUP = "backup_solver.py"  # the rival draft packed into the final solver
PERFECT = 0.9999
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
- First work out the exact rules. Check every hypothesis by hand against several practice answers, the harder
  ones included, before you rely on it. The description may leave things out that only the answers reveal.
- Only general rules earn anything on new puzzles. Never store practice answers or special-case a practice puzzle.
- New puzzles may contain cases the practice puzzles lack, and be somewhat larger. Handle them in the most plausible way.
- If answers can be checked or valued by a rule, code that rule and have the solver verify its own answer.
- Prefer exact and efficient algorithms. Where search is needed, keep the best answer so far and return it at
  about 1.5 seconds of processor time, counted from a clock reading taken on entry to solve(). Catch exceptions and
  return a well-formed best guess: where partial credit exists, any plausible answer beats none.
- A reply that is cut off is lost, so send solve.py first, any experiment last, and keep both free of padding.

{FORM}
"""

EXPLORE_BASICS = f"""
You cannot run anything yourself, but you may add a file explore.py. It is not part of the solver. It is run
once, for at most {EXPLORE_SECONDS} seconds on 2 cores, next to your solver files (so `from solve import solve` works),
to practice.json, the list of all practice puzzles as {{"id", "puzzle", "answer"}}, and to tries.json, a list of
{{"draft", "id", "submitted", "score"}} with what your draft and earlier ones answered and the true score of that. Where
the way answers are scored is unclear, tries.json lets you test a scoring rule before you optimise for it.

explore.py may improve your solver by itself: if it writes a file {TUNED} (a Python module, at most
{TUNED_BYTES // 1000} KB) into the current directory, your solver is tried again with that file added, and the file
is kept if the score rises. So where you are unsure of a rule, do not just guess: put the rival readings behind
switches in solve.py, let explore.py compare the combinations over all practice puzzles, and write the winner to
{TUNED}. The same works for fitted constants and precomputed tables. Rules for this:
- solve.py must work without it: `try: import tuned` and defaults of your own otherwise.
- If the draft you start from already has a {TUNED}, it stays in place. When you change what its names mean, send a
  new {TUNED} along with solve.py, or use new names.
- Few switches with a clear meaning generalise, many free parameters do not. Never write practice answers into it.
- Write a first version early and overwrite it when something better is found, since the time may run out. Bound the
  time of each trial, and catch exceptions, so that one bad case does not end the experiment.
- explore.py calls solve() many times in one process, where the clocks run on from call to call. Measure time from the
  entry to solve(), never from import or from zero, and keep no state between calls. A solver that searches until its
  deadline uses up the {EXPLORE_SECONDS} seconds on a few dozen puzzles: make the time limit a module variable that
  explore.py can lower, or test the rules directly, without the search.
"""

EXPLORE = EXPLORE_BASICS + """
The next session, which improves on your work, sees the first and last few thousand characters explore.py prints.
Use that too to settle what you are unsure of: test rival hypotheses over all practice puzzles, print for each how many
puzzles it fits and the smallest counterexamples, compare parameters. Make the tests independent sections, each in its
own try block and the most important first, so that a mistake in one does not lose the findings of the others.
Before the first file, write a few lines of notes for that session: the rules you are sure of, those you guess, and
what to try next. It remembers nothing else. Always send a solver too, not the experiment alone.
"""

LAST = EXPLORE_BASICS + f"""
This is the last session: nobody will read what an experiment prints, so send explore.py only if it writes {TUNED}.
Deliver the most reliable solver you can.
"""

SECOND_VIEW = """
Someone else is writing a solver from the same material. Yours is worth most if it does not share their mistakes:
question the obvious reading of the rules, and consider a different method from the first that comes to mind.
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

def improve(files, world, practice, api):
    if not practice:
        return files
    # two try-outs per call, the draft and the draft with what its experiment tuned, and one for the final solver
    size = min(len(practice), max(1, api.trials_left // max(1, 2 * api.calls_left + 1)))
    tested = practice[:size]
    request, shown = build_request(files, world, practice)
    drafts, clock = [], [0.0]
    reviewed = False  # whether a perfect draft has had its review

    prompts = [request + EXPLORE]
    if api.calls_left >= 3:
        prompts.append(request + EXPLORE + SECOND_VIEW)
    try:
        replies = api.ask_many(prompts) or []
    except Exception:  # the calls that remain may still work
        replies = []
    for _ in range(20):
        broken = []
        for reply in replies:
            try:
                problem = take(reply, files, drafts, tested, practice, api, clock)
            except Exception as exc:  # a lost draft must not lose the others
                problem = f"it could not be tried out: {exc!r}"
            if problem:
                broken.append((problem, reply or ""))
        best = pick(drafts)
        perfect = bool(best) and best["score"] > PERFECT
        if api.calls_left <= 0 or api.trials_left < size or (perfect and reviewed):
            break
        reviewed = perfect
        prompt = request
        if best:
            best["described"] = True
            try:
                prompt += describe(best, drafts, tested, shown, clock)
            except Exception:  # the plain facts will do
                prompt += (f"\n\nTHE BEST DRAFT SO FAR scored {best['score']:.3f} out of 1. "
                           "Write a better version of it. The draft:\n" + show_draft(best["files"]))
        prompt += describe_broken(broken)
        prompt += "\n" + (EXPLORE if api.calls_left > 1 and not perfect else LAST)
        try:
            replies = [api.ask(prompt)]
        except Exception:  # a failed call must not lose the drafts
            replies = []
    best = pick(drafts)
    if not best:
        return files
    try:
        return with_backup(best, drafts, tested, practice, api)
    except Exception:  # the best draft alone will do
        return best["files"]


def take(reply, files, drafts, tested, practice, api, clock):
    """Try out the draft in a reply and add it to the drafts. Returns what was wrong with the reply, if anything."""
    changed = parse_files(reply or "")
    explore = changed.pop("explore.py", None)
    if TUNED in changed and len(changed) > 1 and check({TUNED: changed[TUNED]}):
        del changed[TUNED]  # the solver works without it
    base = pick(drafts)
    # drafts of the first round start from the original files, later ones from the best
    refines = bool(base and base.get("described"))
    start = base["files"] if refines else files
    if explore and not changed and refines:  # an experiment alone still tells something
        experiment(base, explore, drafts, tested, practice, api, clock)
        return "it held an experiment but no solver"
    draft = {**start, **changed}
    problem = check(changed) or check(draft)
    if problem:
        return problem
    if api.trials_left < len(tested):
        return "no trials left"
    entry = {"number": len(drafts) + 1, "files": draft, **measure(draft, tested, api), "refines": refines,
             "notes": clip(reply.split("=== FILE:")[0].strip(), 4000), "explored": ""}
    drafts.append(entry)
    if explore:
        experiment(entry, explore, drafts, tested, practice, api, clock)
    return None


def measure(draft, tested, api):
    report = api.try_out(draft, [p["id"] for p in tested]) or {}
    results = {r["id"]: r for r in report.get("results") or []}
    scores = {p["id"]: float((results.get(p["id"]) or {}).get("score") or 0) for p in tested}
    return {"scores": scores, "results": results, "score": sum(scores.values()) / len(tested),
            "error": report.get("error"), "log": report.get("log")}


def experiment(entry, explore, drafts, tested, practice, api, clock):
    """Run the experiment of a draft. What it tuned joins the draft if that raises the score."""
    if api.calls_left <= 0 and "tuned" not in explore:
        return  # nobody would read it
    tries = [{"draft": d["number"], "id": i, "submitted": r.get("submitted"), "score": d["scores"].get(i, 0.0)}
             for d in drafts for i, r in d["results"].items()]
    printed, tuned = run_explore(entry["files"], explore, practice, tries, clock)
    entry["explored"] = clip((entry["explored"] + "\n" + printed).strip(), 16000)
    if not tuned or tuned == entry["files"].get(TUNED):
        return
    draft = {**entry["files"], TUNED: tuned}
    problem = check(draft)
    if not problem and api.trials_left < len(tested) * (1 + max(0, api.calls_left)):
        problem = "no trials to spare for it"
    if problem:
        entry["explored"] += f"\n[It wrote {TUNED}, which was not used: {problem}]"
        return
    found = measure(draft, tested, api)
    verdict = f"[It wrote {TUNED}. With it the draft scored {found['score']:.3f}, without it {entry['score']:.3f}. "
    if found["score"] > entry["score"] + 1e-6:
        entry.update(found, files=draft)
        verdict += "It was kept.]"
    else:
        verdict += "It was dropped. It read:]\n" + quote(clip(tuned, 1500))
        if found["error"]:
            verdict += f"\n[First error with it: {clip(str(found['error']), 1500)}]"
    entry["explored"] += "\n" + verdict


def pick(drafts):
    """The best draft. On a tie the later one, which was written with more evidence."""
    return max(drafts, key=lambda d: (round(d["score"], 6), d["number"]), default=None)


# ---------------------------------------------------------------- a backup for the final solver

# appended to solve.py, so that the original stays as it is
GUARD = '''

# ---- safety net: when the solver above crashes or runs out of time, a second solver answers
_guarded_solve = solve
_guard_busy = False


def _guard_alarm(signum, frame):
    raise TimeoutError("out of processor time")


def solve(puzzle, *args, **kwargs):
    global _guard_busy
    if _guard_busy:  # the solver calls itself
        return _guarded_solve(puzzle, *args, **kwargs)
    _guard_busy = True
    untouched, stop = puzzle, None
    try:
        try:
            import copy
            untouched = copy.deepcopy(puzzle)  # the solver may change its puzzle before it fails
        except Exception:
            pass
        try:
            import signal
            import time
            signal.signal(signal.SIGPROF, _guard_alarm)
            signal.setitimer(signal.ITIMER_PROF, max(0.05, 1.8 - time.process_time()))
            stop = lambda: signal.setitimer(signal.ITIMER_PROF, 0)
        except Exception:
            pass
        try:
            answer = _guarded_solve(puzzle, *args, **kwargs)
        finally:
            if stop:
                stop()
        if answer is not None or NONE_IS_AN_ANSWER:
            return answer
    except (Exception, SystemExit):
        pass
    finally:
        _guard_busy = False
    try:
        import backup_solver
        return backup_solver.solve(untouched)
    except (Exception, SystemExit):
        return None
'''

BACKUP_CODE = '''"""A second solver, kept as text because its modules have the same names as those of the first."""
import importlib
import importlib.abc
import importlib.util
import sys

FILES = FILES_HERE
HIDDEN = HIDDEN_HERE  # modules of the first solver


class Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path=None, target=None):
        if name in FILES:
            return importlib.util.spec_from_loader(name, self)
        if name in HIDDEN:
            raise ModuleNotFoundError("No module named " + repr(name), name=name)
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        name = module.__name__
        exec(compile(FILES[name], name + ".py", "exec"), module.__dict__)


def solve(puzzle):
    names = set(FILES) | set(HIDDEN)
    saved = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    finder = Finder()
    sys.meta_path.insert(0, finder)
    try:
        return importlib.import_module("solve").solve(puzzle)
    finally:
        sys.meta_path.remove(finder)
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)
'''


def with_backup(best, drafts, tested, practice, api):
    """The files of the best draft, with a rival as its backup if that does no harm on the practice puzzles."""
    lost = [i for i, s in best["scores"].items() if s <= 0]
    rivals = [d for d in drafts if d is not best and d["score"] > 0 and d["files"] != best["files"]]
    if not rivals or api.trials_left < len(tested) or BACKUP in best["files"]:
        return best["files"]
    rival = max(rivals, key=lambda d: (sum(d["scores"][i] for i in lost), d["score"]))
    sources = {name[:-3]: text for name, text in rival["files"].items()}
    hidden = sorted(name[:-3] for name in best["files"])
    none_fits = any(p["answer"] is None for p in practice)
    packed = BACKUP_CODE.replace("HIDDEN_HERE", repr(hidden)).replace("FILES_HERE", repr(sources))
    final = {**best["files"], BACKUP: packed,
             "solve.py": best["files"]["solve.py"] + GUARD.replace("NONE_IS_AN_ANSWER", repr(none_fits))}
    if check(final):
        return best["files"]
    found = measure(final, tested, api)
    return final if found["score"] >= best["score"] - 1e-6 else best["files"]


# ---------------------------------------------------------------- writing the requests

def build_request(files, world, practice):
    limit = max(1, len(practice) - len(practice) // 4)  # the rest shows whether a draft generalises
    blocks, room = [], SHOWN_CHARS
    for p in practice[:limit]:
        block = show_puzzle(p)
        if len(blocks) >= 5 and len(block) > room:
            break
        blocks.append(block)
        room -= len(block)
    parts = [SOLVER, "\nTHE WORLD\n" + str(world), "\nTHE FILES AT THE START", show(files),
             f"\nPRACTICE PUZZLES, {len(blocks)} of {len(practice)}. They come in five levels of difficulty, in turn."]
    return "\n".join(parts + blocks), {p["id"] for p in practice[:len(blocks)]}


def show_puzzle(p):
    return (f"--- {p['id']}\npuzzle: {clip(json.dumps(p['puzzle']), 12000)}\n"
            f"answer: {clip(json.dumps(p['answer']), 6000)}")


def show_draft(files):
    """The files of a draft, with a long table of tuned values cut short."""
    return show({name: clip(text, TUNED_SHOWN) if name == TUNED else text for name, text in files.items()})


def describe(best, drafts, tested, shown, clock):
    scores = best["scores"]
    others = [d for d in drafts if d is not best]
    head = (f"\n\nTHE BEST DRAFT SO FAR (draft {best['number']}) scored {best['score']:.3f} out of 1 on "
            f"{len(tested)} practice puzzles. ")
    if best["score"] > PERFECT:
        head += ("Nothing is left to fix there, but new puzzles will differ. Review it for what could still fail: rules "
                 "the practice puzzles hardly test, special cases that were fitted rather than understood, cases that "
                 "raise exceptions, and larger puzzles that take too long. Change only what you have a clear reason to "
                 "change, and send the complete solver. The draft:")
    else:
        head += ("Write a better version of it. Find the cause behind the failures rather "
                 "than patching single cases, and start over if its approach is wrong. Tell apart failures from a wrong "
                 "or missing rule, from a weak search, and from lack of time, and work first on the cause that costs the "
                 "most points. Do not break what it already solves. The draft:")
    parts = [head, show_draft(best["files"])]
    if best["notes"]:
        parts.append("Notes of its author, which may be mistaken:\n" + best["notes"])
    if best["error"]:
        parts.append(f"First error: {clip(str(best['error']), 3000)}")
    if best["log"]:
        parts.append(f"It printed: {clip(str(best['log']), 3000)}")
    if drafts[-1] is not best and drafts[-1].get("refines"):
        parts.append(f"The latest attempt to improve on it, draft {drafts[-1]['number']}, did not succeed. Do not repeat "
                     "it: doubt the assumptions both share, and go after another cause or use another method.")
    parts.append("Score per puzzle: " + json.dumps({i: round(s, 2) for i, s in scores.items()}))
    levels = [[scores[p["id"]] for p in tested[n::5]] for n in range(5)]
    parts.append("Mean per level, easiest first: " + ", ".join(f"{mean(v):.2f}" for v in levels if v))
    seen = [s for i, s in scores.items() if i in shown]
    unseen = [s for i, s in scores.items() if i not in shown]
    if seen and unseen:
        parts.append(f"Mean on the puzzles printed above: {mean(seen):.2f}, on the others: {mean(unseen):.2f}")
    if len(drafts) > 1:
        ideal = mean([max(d["scores"][i] for d in drafts) for i in scores])
        if ideal > best["score"] + 1e-6:
            parts.append(f"Taking the best of all drafts on each puzzle would score {ideal:.3f}. Work out why a rival "
                         "wins where it does. Where a rule can value answers, a solver may also try both methods "
                         "within its time and return the better answer.")

    failed, count = [], [0] * 5
    for n, p in enumerate(tested):
        if scores[p["id"]] < PERFECT:
            failed.append((count[n % 5], n % 5, n, p))
            count[n % 5] += 1
    failed = [f[3] for f in sorted(failed, key=lambda f: f[:3])]  # every level, the easiest first
    failed_ids = {p["id"] for p in failed}
    runs = sweep(best["files"], failed + [p for p in tested if p["id"] not in failed_ids], clock)
    try:
        parts.append(summarize(runs))
    except Exception:
        pass
    if failed:
        parts.append("\nSOME PUZZLES IT DID NOT FULLY SOLVE. Where drafts agree on a wrong answer, suspect a rule they "
                     "all misread.")
    room, printed = FAILED_CHARS, 0
    for p in failed[:FAILED]:
        own = said(best, p)
        block = (f"{show_puzzle(p)}\nthe draft said: {clip(own, 6000)}\n"
                 f"score: {scores[p['id']]:.2f}\n")
        for d in others:
            answer = said(d, p)
            answer = "the same" if answer == own else clip(answer, 1500)
            block += f"draft {d['number']} said: {answer} (score {d['scores'][p['id']]:.2f})\n"
        if runs.get(p["id"]):
            block += "run again with a limit of 4 seconds instead of 2: " + clip(runs[p["id"]], 1500)
        if len(block) > room and room < FAILED_CHARS:
            break
        parts.append(block)
        printed += 1
        room -= len(block)
    brief, room = [], BRIEF_CHARS
    for p in failed[printed:]:
        line = (f"{p['id']}: score {scores[p['id']]:.2f}, said {clip(said(best, p), 400)}, "
                f"answer {clip(json.dumps(p['answer']), 400)}")
        if len(line) > room:
            break
        brief.append(line)
        room -= len(line)
    if brief:
        parts.append("\nOTHER PUZZLES IT DID NOT FULLY SOLVE, IN SHORT\n" + "\n".join(brief))

    room = RIVAL_CHARS
    for d in sorted(others, key=lambda d: -d["score"]):
        gained = [i for i in scores if d["scores"][i] > scores[i] + 1e-6]
        lost = [i for i in scores if d["scores"][i] < scores[i] - 1e-6]
        parts.append(f"\nANOTHER DRAFT (draft {d['number']}) scored {d['score']:.3f}. Better than the best draft on "
                     f"{json.dumps(gained)}, worse on {json.dumps(lost)}.")
        if d["error"]:
            parts.append(f"Its first error: {clip(str(d['error']), 1500)}")
        if d["notes"]:
            parts.append("Notes of its author:\n" + d["notes"])
        source = show_draft(d["files"])
        if gained and len(source) <= room:
            room -= len(source)
            parts.append("Its source, for ideas worth taking over:\n" + quote(source))
    for d in drafts:
        if d["explored"]:
            parts.append(f"\nWHAT THE EXPERIMENT OF DRAFT {d['number']} PRINTED\n{d['explored']}")
    return "\n".join(parts)


def said(draft, p):
    return json.dumps((draft["results"].get(p["id"]) or {}).get("submitted"), default=str)


def summarize(runs):
    """What the runs of a draft on the practice puzzles tell about its time and its hidden exceptions."""
    if not runs:
        return ""
    times, slow, raised, example = [], [], collections.Counter(), {}
    for i, text in runs.items():
        found = re.findall(r"^processor time used: ([\d.]+) s", text, flags=re.M)
        used = float(found[-1]) if found else None
        if used is not None:
            times.append(used)
        if used is None or used > 1.7:
            slow.append(i)
        for where, message in re.findall(r"^exception: (.*? line \d+): ?(.*)$", text, flags=re.M):
            raised[where] += 1
            example.setdefault(where, message)
    lines = [f"\nRUNS OF THIS DRAFT ON {len(runs)} PRACTICE PUZZLES, with a limit of 4 seconds"]
    if times:
        times.sort()
        lines.append(f"Processor time: median {times[len(times) // 2]:.2f} s, longest {times[-1]:.2f} s.")
    if slow:
        lines.append("Took over 1.7 s or never finished: " + clip(json.dumps(slow), 1500))
    if raised:
        lines.append("Exceptions raised in its files, those it caught included (some may be intended):")
        for where, n in raised.most_common(8):
            lines.append(f"- {where}, on {n} puzzles, for example: {clip(example[where], 200)}")
    return "\n".join(lines)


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
    resource.setrlimit(resource.RLIMIT_AS, (700 << 20, 700 << 20))
    resource.setrlimit(resource.RLIMIT_FSIZE, (20 << 20, 20 << 20))
except Exception:
    pass
"""

RUN_EXPLORE = """\
import runpy
runpy.run_path("explore.py", run_name="__main__")
"""

# also lists the exceptions raised in the solver's own files, which it may have caught
RUN_PUZZLE = """\
import json, os, signal, sys, time, traceback
with open("puzzle.json") as f:
    puzzle = json.load(f)
own = {name for name in os.listdir(".") if name.endswith(".py")}
raised, last, events = {}, [None], [0]

def on_raise(code, offset, exc):
    try:
        events[0] += 1
        if events[0] > 5000 or len(raised) >= 5:  # enough seen, stop slowing the solver down
            sys.monitoring.set_events(4, 0)
            return
        if exc is last[0] or isinstance(exc, (StopIteration, GeneratorExit)):
            return
        name = os.path.basename(code.co_filename)
        if name not in own:
            return
        last[0] = exc
        text = " ".join(str(exc).split())[:150]
        if "tuned" in text:
            return
        where = "%s in %s, %s line %d" % (type(exc).__name__, code.co_name, name, sys._getframe(1).f_lineno)
        raised.setdefault(where, text)
    except Exception:
        pass

def report():
    for where, text in raised.items():
        print("exception: %s: %s" % (where, text))

def too_long(signum, frame):
    print("still running after 3.5 s, at:")
    traceback.print_stack(frame, limit=6)
    report()
    sys.stdout.flush()
    os._exit(1)

try:
    signal.signal(signal.SIGPROF, too_long)
    signal.setitimer(signal.ITIMER_PROF, 3.5)
except Exception:
    pass
try:
    sys.monitoring.use_tool_id(4, "diagnosis")
    sys.monitoring.register_callback(4, sys.monitoring.events.RAISE, on_raise)
    sys.monitoring.set_events(4, sys.monitoring.events.RAISE)
except Exception:
    pass
try:
    from solve import solve
    solve(puzzle)
except BaseException:
    traceback.print_exc()
used = time.process_time()
report()
print("processor time used: %.2f s" % used)
"""


def run_local(files, code, seconds, collect=None):
    """Run code in a fresh process next to these files. Returns what it printed, errors included.

    The files named in the dict collect are read back into it afterwards, if they exist."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        for name, text in files.items():
            with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
                f.write(text)
        path = os.path.join(folder, "printed.txt")
        ending = ""
        with open(path, "wb") as out:
            proc = subprocess.Popen([sys.executable, "-u", "-c", code], cwd=folder, stdin=subprocess.DEVNULL,
                                    stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                if proc.wait(timeout=seconds):
                    ending = f"\n[ended with exit code {proc.returncode}]"
            except subprocess.TimeoutExpired:
                ending = f"\n[stopped after {seconds} seconds]"
            finally:
                try:  # its worker processes too
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    pass
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        for name in list(collect or {}):
            try:
                wanted = os.path.join(folder, name)
                if os.path.getsize(wanted) <= TUNED_BYTES:
                    with open(wanted, encoding="utf-8") as f:
                        collect[name] = f.read()
                else:
                    ending += f"\n[{name} was too large and is ignored]"
            except (OSError, ValueError):
                pass
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read() + ending


def run_explore(draft, explore, practice, tries, clock):
    """Returns what the experiment printed and the text of the tuned module it wrote, or None."""
    if clock[0] > LOCAL_SECONDS:
        return "", None
    began = time.monotonic()
    collect = {TUNED: None}
    try:
        files = {**draft, "explore.py": explore, "practice.json": json.dumps(practice),
                 "tries.json": json.dumps(tries, default=str)}
        code = LIMITS % (EXPLORE_SECONDS, EXPLORE_SECONDS) + RUN_EXPLORE
        printed = clip(run_local(files, code, EXPLORE_SECONDS, collect), 12000)
        return printed, collect[TUNED]
    except Exception as exc:
        return f"it could not be run: {exc!r}", None
    finally:
        clock[0] += time.monotonic() - began


def sweep(draft, puzzles, clock):
    """Run a draft on these puzzles, two at a time, as far as the time allows. Returns {id: what was printed}."""
    if clock[0] > LOCAL_SECONDS:
        return {}
    began, runs = time.monotonic(), {}

    def run(p):
        if time.monotonic() - began > SWEEP_SECONDS:
            return
        try:
            files = {**draft, "puzzle.json": json.dumps(p["puzzle"])}
            runs[p["id"]] = run_local(files, LIMITS % (4, 4) + RUN_PUZZLE, 8).strip()
        except Exception:
            pass

    try:
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            list(pool.map(run, puzzles))
    except Exception:
        pass
    clock[0] += time.monotonic() - began
    return runs


# ---------------------------------------------------------------- writing the next improver

def rewrite(files, record, api):
    budget = {"calls": 4, "trials": 400, **(record.get("budget") or {})}
    request = "\n".join([IMPROVER % budget, "\nTHE PROGRAM", show(files), "\nITS LAST JOB",
                         clip(json.dumps(record, default=str), 20000)])
    good, feedback = None, ""
    for turn in range(3):
        if turn == 2 and good:
            break
        try:
            reply = api.ask(request + feedback)
        except Exception:  # a failed call must not lose a good draft
            break
        if not reply:
            break
        changed = parse_files(reply)
        draft = {**(good or files), **changed}
        problem = check(changed) or check(draft, "improve")
        if problem:
            feedback = describe_broken([(problem, reply)])
            continue
        problem = smoke(draft)
        if problem is None:
            good = draft
            verdict = "It passed a smoke test with a fake api."
        else:
            verdict = "It failed a smoke test with a fake api:\n" + problem
        feedback = ("\n\nYOUR DRAFT\n" + show(draft) + "\n" + verdict + "\nLook it over for mistakes and weak spots, "
                    "and write the final version. Send every file you changed from THE PROGRAM, complete.")
    return good or files


SMOKE = """\
import json, os, subprocess, sys
sys.path.insert(0, ".")
import improve
with open("replies.json") as f:
    solver_replies, improver_reply = json.load(f)

class Api:
    def __init__(self, replies, calls, trials):
        self.replies, self.calls_left, self.trials_left, self.asked = replies, calls, trials, 0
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
        bonus = 3 if "tuned.py" in files else 0  # so that a tuned module is kept
        return {"results": [{"id": i, "submitted": None, "score": 1.0 if n < bonus else ((n + self.asked) % 3) / 2}
                            for n, i in enumerate(ids)], "error": "ValueError: example", "log": "example"}

start = {"solve.py": "def solve(puzzle):\\n    return None\\n"}
practice = [{"id": "p%d" % n, "puzzle": {"n": n}, "answer": n} for n in range(40)]
for shift in range(len(solver_replies)):
    made = improve.improve(dict(start), "An example world.", practice,
                           Api(solver_replies[shift:] + solver_replies[:shift], 4, 400))
    assert isinstance(made, dict) and isinstance(made.get("solve.py"), str), "improve() returned no solver"
    assert "puzzle['n']" in made["solve.py"], "improve() did not return the solver from the replies"
    folder = "made%d" % shift
    os.makedirs(folder)
    for name, text in made.items():
        with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
            f.write(text)
    ran = subprocess.run([sys.executable, "-c", "from solve import solve; print(solve({'n': 7}))"], cwd=folder,
                         capture_output=True, text=True, timeout=30)
    assert ran.stdout.strip() == "7", "the solver improve() returned does not work: " + ran.stdout + ran.stderr
with open("improve.py") as f:
    own = {"improve.py": f.read()}
record = {"drafts": [], "score_on_new_puzzles": 0.5, "error": None, "budget": {"calls": 4, "trials": 400}}
made = improve.rewrite(own, record, Api([improver_reply], 2, 0))
assert isinstance(made, dict) and isinstance(made.get("improve.py"), str), "rewrite() returned no improver"
print("SMOKE TEST PASSED")
"""


def smoke(draft):
    """Run an improver with a fake api. Returns None if it works, else what it printed."""
    solver = "Notes.\n" + show({"solve.py": "def solve(puzzle):\n    return puzzle['n']\n",
                                "explore.py": "print('explored')\n"
                                              "with open('tuned.py', 'w') as f:\n    f.write('SWITCH = 1\\n')\n"})
    # a different solver, so that there are rivals to compare and combine
    second = "Notes.\n" + show({"solve.py": "def solve(puzzle):\n    value = puzzle['n']\n    return value\n"})
    # this tiny improver starts no smoke test of its own, so the nesting ends here
    tiny = show({"improve.py": "import re\n\n\ndef improve(files, world, practice, api):\n"
                               "    while api.calls_left > 0:\n"
                               "        reply = api.ask(world) or ''\n"
                               "        if 'def solve' in reply:\n"
                               "            return {'solve.py': \"def solve(puzzle):\\n    return puzzle['n']\\n\"}\n"
                               "    return files\n\n\n"
                               "def rewrite(files, record, api):\n    return files\n"})
    replies = [[solver, second, "no files here", None], tiny]
    try:
        printed = run_local({**draft, "replies.json": json.dumps(replies)}, SMOKE, 150)
    except Exception as exc:
        return f"it could not be run: {exc!r}"
    return None if "SMOKE TEST PASSED" in printed else clip(printed, 5000)


# ---------------------------------------------------------------- small things

def mean(values):
    return sum(values) / len(values) if values else 0.0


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


HEADER = r"^=== FILE: (\S+) ===[ \t]*\n"


def parse_files(reply):
    """The files in a reply. Forgives a missing end mark, between two files or after the last one."""
    reply = reply.replace("\r\n", "\n")
    found, position = [], 0
    for match in re.finditer(HEADER + r"(.*?)^" + END, reply, flags=re.S | re.M):
        found.append(match.groups())
        position = match.end()
    rest = re.search(HEADER + r"(.*)\Z", reply[position:], flags=re.S | re.M)
    if rest:
        found.append(rest.groups())
    files = {}
    for name, text in found:
        text = unfence(text)
        pieces = re.split(HEADER, text, flags=re.M)
        if len(pieces) > 1 and not compiles(text):  # several files run together
            files[name] = unfence(pieces[0])
            for inner, part in zip(pieces[1::2], pieces[2::2]):
                files[inner] = unfence(part)
        else:
            files[name] = text
    return files


def unfence(text):
    fenced = re.fullmatch(r"\s*```\w*\n(.*?)^```\s*", text, flags=re.S | re.M)
    return fenced.group(1) if fenced else text


def compiles(text):
    try:
        compile(text, "text", "exec")
        return True
    except (SyntaxError, ValueError):
        return False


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
