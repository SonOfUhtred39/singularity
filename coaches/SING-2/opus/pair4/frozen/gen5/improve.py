"""The improver.

improve() builds a solver for a world: a first draft, then rounds that repair the best one, guided by scores, wrong
answers, crashes, running times and the output of analysis scripts the model asked for. (With many calls to spend,
two independent first drafts are written side by side.) Drafts may leave doubtful rules open as options, which
spare try-outs settle without another call. A draft that solves all practice puzzles gets up to two reviews for new
puzzles. A lost call, a broken reply or a failing try-out costs only itself: the remaining calls are still used.
Optional local work stops when the improver's own time runs short.
rewrite() writes the next improver: a draft, a dry run of it in a made-up world, and a review.
"""

import json
import re
import time

from improve_local import local_answers
from improve_options import tune
from improve_timing import time_notes
from improve_tools import crash_notes, dry_run, run_probe

SHOWN_CHARS = 60_000  # practice puzzles printed in a request
FAILED_CHARS = 30_000  # wrong answers printed with the best draft
OTHER_CHARS = 40_000  # largest second draft printed next to the best one
SOLVED = 0.9999  # a score from here on counts as fully solved
REVIEWS = 2  # usable reviews of a perfect draft before stopping
OWN_SECONDS = 560  # of the 10 minutes, which do not include waiting for replies and try-outs
CLOCK = {"start": time.monotonic(), "waited": 0.0}
END = "=" * 3 + " END " + "=" * 3  # spelled out nowhere, so this file can be sent and parsed like any other

FORM = f"""\
Reply with every file you want to change or add, complete, in exactly this form and nothing after it:
=== FILE: name.py ===
<full source>
{END}
Files you leave out stay as they are."""

SOLVER = """\
You are writing a Python program that answers puzzles from an unknown world, described below. It is scored
on new puzzles from that world. A puzzle earns between 0 and 1.

- solve.py must define solve(puzzle), which returns the answer. It runs in a fresh process for every
  puzzle, with 2 seconds of processor time and 1 GB of memory. After that it is stopped without an answer,
  so keep a fallback ready. time.monotonic() and the other clocks show the processor time used.
- No language model is available to it. Python 3.13, standard library only, no network, no files, no other
  processes.
- File names: letters, digits and underscores ending in .py, at most 10 files, 100 KB in all.
- You have no tools in this session and cannot run anything. Reason it through, then send the finished solver
  files in this one reply. A reply that is cut off or holds no files is lost, so leave ample room for the files:
  if a rule stays unclear after a fair effort, take the likeliest reading and go on.

How to do well:
- Only new puzzles count. Never store practice answers or special-case practice puzzles; find the rule that
  produces them. New puzzles may be larger or combine features that the practice puzzles show separately.
- The description may be incomplete or easy to misread. Before writing code, work several practice puzzles
  through by hand, the harder ones too, and settle on the reading that agrees with every answer.
- Match the form of the practice answers exactly: types, nesting, order, spelling, tie-breaking.
- Prefer an exact, efficient algorithm. If a search may run long, make it keep its best answer so far and
  return it at about 1.5 seconds.
- Always return a plausible, well-formed answer. If the main method raises, print the traceback (it is
  reported back) and return the fallback.
- Begin solve.py with a short docstring: the rules as you settled them, which of them the practice answers
  confirm, and which are still in doubt. The next version is written by someone who sees only the files.
"""

OPTIONS = """
Optional: where the evidence leaves a rule open, do not just guess. Make the readings switchable, and they are
tried out on the practice puzzles for you; the best combination found is kept. For this, send a file options.py
with nothing in it but two literal dictionaries, for example
OPTIONS = {"ties": "first", "wraps": False}
ALTERNATIVES = {"ties": ["last"], "wraps": [True]}
and let the solver use "from options import OPTIONS". OPTIONS holds your best guesses, ALTERNATIVES the other
readings worth trying, the most doubtful rules first. Values are changed one at a time, and often only three to
eight changes can be tried, so list real doubts about rules, not numbers to be fitted. Explain each option in the
docstring of solve.py, since comments in options.py get lost. Drop options that are settled.
"""

SOLO = ("\nWork out the precise rules first, then implement them faithfully with the most reliable exact method. Be "
        "sceptical of the obvious reading: list the points where the description is silent or ambiguous, decide each "
        "one by the practice answers, and pay special attention to the hardest level, both its rules and its "
        "running time.")

ANGLES = [
    "\nWork out the precise rules first, then implement them faithfully with the most reliable exact method.",
    "\nAnother programmer is writing the obvious solution. Be the sceptic: list the points where the description "
    "is silent or ambiguous, decide each one by the practice answers, and pay special attention to the hardest "
    "level, both its rules and its running time.",
]

PROBE = """
Recommended while any rule is in doubt: besides the solver files, also send a file probe.py. It is not part of the
solver and does not replace it: the solver files are needed in this reply in any case. It is run once, for at most
60 seconds, in a folder with your solver files and practice.json, the full list of {"id", "puzzle", "answer"}. What
it prints (keep it under 6000 characters) is shown to whoever writes the next version. Use it to test hypotheses
about rules over all practice puzzles: count for each reading how many answers it explains, and print the smallest
counterexamples with the intermediate values. It may import your solver. Label its output clearly, and catch
exceptions around each part so that one mistake does not lose the rest.
"""

STRESS = """
Recommended: besides the solver files, also send a file probe.py, a stress test. It is run once, for at most 60
seconds, in a folder with your solver files and practice.json, the full list of {"id", "puzzle", "answer"}. What it
prints (keep it under 6000 characters) is shown to the next reviewer. Let it make up new puzzles, larger ones and
ones that combine features, and report crashes, long running times, and answers that break the rules or
differ from a simple slow method. Catch exceptions around each part. The solver files are needed in this reply in
any case: send solve.py again even if you change nothing in it.
"""

LAST = """
THIS IS THE LAST VERSION: nobody repairs it afterwards. Reread the finished code for slips such as undefined names,
wrong indices and missing imports. Where a change to a working draft might do harm, make it an option as described
above, with the old behaviour among the ALTERNATIVES, so that the try-outs can undo it.
"""

REPAIR = ("Write a better version of it. Find the cause behind each group of failures and fix that cause; if "
          "the approach itself is wrong or too slow, replace it. Trace at least one small failed puzzle by hand up to "
          "the point where the draft and the right answer part, and check a new reading against solved puzzles "
          "too. A fix should be a general rule that also holds for unseen puzzles, not a patch for one of these. "
          "Do not break what works. The draft:")

REVIEW = ("It solves all of them, so review it for new puzzles: rules it guessed or left out, features that could "
          "be combined or larger than seen here, running time, special cases fitted to the practice puzzles, "
          "missing fallbacks. Fix only real weaknesses and keep the rest as it is. The draft:")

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

Make a few well-reasoned changes rather than many. A crash in the improver costs everything, so keep what works
and guard what might fail. A gap between practice score and score on new puzzles means overfitting. Fewer drafts
in the record than calls in the budget means that replies were lost or unusable.

{FORM}
"""


# ---------------------------------------------------------------- the improver's own time

def waiting(call, *args):
    """Make a call to the api without counting its duration as the improver's own time."""
    begun = time.monotonic()
    try:
        return call(*args)
    finally:
        CLOCK["waited"] += time.monotonic() - begun


def seconds_left():
    return OWN_SECONDS - (time.monotonic() - CLOCK["start"] - CLOCK["waited"])


# ---------------------------------------------------------------- building a solver

def improve(files, world, practice, api):
    CLOCK.update(start=time.monotonic(), waited=0.0)
    best = {"files": files, "score": -1.0, "scores": {}, "report": None}

    def local(draft, puzzles):
        """Answers computed here, as long as enough time stays for the analysis in later rounds."""
        return local_answers(draft, puzzles) if seconds_left() >= (240 if api.calls_left > 0 else 60) else None

    try:
        rounds = max(1, api.calls_left)
        tested = practice[:max(1, min(len(practice), api.trials_left // rounds))]
        # The first drafts do not see the last quarter, which shows whether they generalise.
        seen = practice[:max(5, len(practice) * 3 // 4)]
        # Findings of analysis scripts stay in all later requests, notes on unusable replies only in the next one.
        other, findings, notes, first, reviews = None, [], [], True, 0
        for _ in range(rounds + 2):  # bounded, in case failing calls are not counted
            if api.calls_left <= 0 or api.trials_left < len(tested) or reviews >= REVIEWS:
                break
            reviewing = best["score"] >= SOLVED  # a few usable reviews of a perfect draft, then stop
            # A repair that knows the failures is worth more than a second blind draft, unless calls abound.
            count = 2 if first and api.calls_left >= 6 else 1
            request = build_request(files, world, seen if first else practice, len(practice))
            if best["report"]:
                try:
                    request += standing(best, other, tested, seen)
                except Exception as exc:  # a plainer request is better than none
                    print(f"standing() stopped early: {exc!r}")
                    request += (f"\n\nTHE BEST DRAFT SO FAR scored {best['score']:.3f} out of 1. "
                                + (REVIEW if reviewing else REPAIR) + "\n" + show(best["files"]))
            request += "".join(findings[-3:] + notes)
            request += "\n" + OPTIONS
            later = api.calls_left - count
            if reviewing:
                request += STRESS if later > 0 and reviews + 1 < REVIEWS else LAST
            elif later > 0:
                request += PROBE + (f"\nAfter this reply, {later} more round(s) can repair the solver, knowing its "
                                    "wrong answers and what the script printed.\n")
            else:
                request += LAST
            angles = (ANGLES if count > 1 else [SOLO]) if first else [""]
            prompts = [request + angles[n] + "\n\n" + FORM for n in range(count)]
            replies = ask_all(api, prompts)
            notes, first = [], False
            base = best["files"] if best["report"] else files
            for n, reply in enumerate(replies):
                try:
                    changed = parse_files(reply or "") or lone_block(reply or "")
                    probe = changed.pop("probe.py", None)
                    draft = drop_unused_options({**base, **changed}, changed)
                    if probe and api.calls_left > 0 and seconds_left() >= 90:
                        findings.append("\n\nAN ANALYSIS SCRIPT sent with an earlier draft:\n" + clip(probe, 8000)
                                        + "\nIt printed:\n" + run_probe(draft, probe, practice))
                    problem = check(changed) or check_solver(draft)
                    if problem:
                        note = unusable(problem, changed, probe, reply)
                        if note not in notes:
                            notes.append(note)
                        continue
                    if api.trials_left < len(tested):
                        break
                    attempt = evaluate(draft, tested, api)
                    if reviewing:
                        reviews += 1
                    try:
                        reserve = reserved(api, len(tested), len(replies) - n - 1)
                        attempt = tune(attempt, tested, evaluate, api, reserve, SOLVED, local)
                    except Exception as exc:  # the untuned draft is still good
                        print(f"tune() stopped early: {exc!r}")
                    if attempt["score"] >= best["score"]:  # on a tie the later one, written with more knowledge
                        if best["report"]:
                            other = best
                        best = attempt
                    else:
                        other = attempt
                except Exception as exc:  # one bad reply must not cost the calls that remain
                    print(f"handling a reply stopped early: {exc!r}")
    except Exception as exc:  # whatever happens, hand in the best solver so far
        print(f"improve() stopped early: {exc!r}")
    return best["files"]


def ask_all(api, prompts):
    """One reply or None for every prompt; a call that raises counts as an empty reply."""
    try:
        replies = waiting(api.ask_many, prompts) if len(prompts) > 1 else [waiting(api.ask, prompts[0])]
        return list(replies or []) or [None]
    except Exception as exc:
        print(f"a call in improve() failed: {exc!r}")
        return [None]


def reserved(api, full, waiting_drafts):
    """Trials that settling the options of one draft must leave: a full try-out for every reply to come, and a
    fair share of the spare ones for the drafts waiting in this round and for the later rounds together."""
    needed = full * (api.calls_left + waiting_drafts)
    spare = max(0, api.trials_left - needed)
    return needed + spare - spare // (waiting_drafts + 1 + (1 if api.calls_left > 0 else 0))


def drop_unused_options(draft, changed):
    """Without an options.py left over from the draft before, if the new solver no longer uses it."""
    if "options.py" in draft and "options.py" not in changed:
        if not any(re.search(r"\boptions\b", text) for name, text in draft.items() if name != "options.py"):
            return {name: text for name, text in draft.items() if name != "options.py"}
    return draft


def unusable(problem, changed, probe, reply):
    """Tell the next author why a reply could not be used, with what can be saved from it."""
    if changed:
        return (f"\n\nAn earlier reply was unusable: {problem}. If its last file breaks off, the reply was too long: "
                "write more compactly. Take over what is good in it:\n" + clip(show(changed), OTHER_CHARS))
    if probe:
        return "\n\nAn earlier reply held only the analysis script. This time the solver files are needed."
    if reply:
        return f"\n\nAn earlier reply was unusable: {problem}. It read:\n{clip(reply, 4000)}"
    return ("\n\nAn earlier session on this task ended without any reply, perhaps because it ran out of room while "
            "still thinking. Settle on the most important improvements early and be sure to send the files.")


def evaluate(draft, tested, api):
    report = waiting(api.try_out, draft, [p["id"] for p in tested])
    scores = {r["id"]: r["score"] or 0 for r in report["results"]}
    return {"files": draft, "score": sum(scores.values()) / len(tested), "scores": scores, "report": report}


def build_request(files, world, shown, total):
    texts, used = [], 0
    for n, p in enumerate(shown):
        text = clip(show_puzzle(p), 20_000)
        if n >= 5 and used + len(text) > SHOWN_CHARS:
            break
        texts.append(text)
        used += len(text)
    head = (f"\nPRACTICE PUZZLES, {len(texts)} of {total}. They come in five levels of difficulty, in turn: "
            "the first is level 1, the fifth level 5, the sixth level 1 again.")
    return "\n".join([SOLVER, "\nTHE WORLD\n" + world, "\nTHE FILES AT THE START", show(files), head] + texts)


def standing(best, other, tested, seen):
    """Describe the best draft, what it gets wrong, and a second draft if there is one."""
    report, scores = best["report"], best["scores"]
    results = {r["id"]: r for r in report["results"]}
    seen_ids = {p["id"] for p in seen}
    levels = [average([scores.get(p["id"], 0) for p in tested[n::5]]) for n in range(5)]
    parts = [f"\n\nTHE BEST DRAFT SO FAR scored {best['score']:.3f} out of 1 on {len(tested)} practice puzzles. "
             + (REVIEW if best["score"] >= SOLVED else REPAIR),
             show(best["files"]),
             "Average per level, easiest first: " + ", ".join(levels),
             "Average on the puzzles its first author saw: "
             + average([scores.get(p["id"], 0) for p in tested if p["id"] in seen_ids])
             + "; on the others: " + average([scores.get(p["id"], 0) for p in tested if p["id"] not in seen_ids])]
    if best.get("tuning"):
        parts.append("Its options were tried out, and options.py above holds the best values found:\n"
                     + clip("\n".join(best["tuning"]), 4000))
    timing = time_notes(best["files"], tested) if seconds_left() >= 90 else ""
    if timing:
        parts.append(timing)
    if report.get("error"):
        parts.append("First error: " + clip(str(report["error"]), 3000))
    if report.get("log"):
        parts.append("It printed: " + clip(str(report["log"]), 3000))

    failed = [(n // 5, n % 5, p) for n, p in enumerate(tested) if scores.get(p["id"], 0) < SOLVED]
    failed = [p for _, _, p in sorted(failed, key=lambda f: f[:2])]  # some of every level
    if failed:
        parts.append("Not fully solved: "
                     + json.dumps({p["id"]: round(scores.get(p["id"], 0), 2) for p in failed}))
    other_said = {r["id"]: r.get("submitted") for r in other["report"]["results"]} if other else {}
    shared = [p["id"] for p in failed if results.get(p["id"], {}).get("submitted") is not None
              and results[p["id"]]["submitted"] == other_said.get(p["id"])]
    if shared:
        parts.append("On these, another draft gave exactly the same imperfect answer, which points to a rule that "
                     "both misread rather than to a slip in the code: " + json.dumps(shared))
    silent = [p for p in failed if results.get(p["id"], {}).get("submitted") is None]
    if seconds_left() >= 90:
        parts.extend(crash_notes(best["files"], silent[:5]))
    used = 0
    for p in failed:
        submitted = results.get(p["id"], {}).get("submitted")
        said = json.dumps(submitted)
        text = (clip(show_puzzle(p), 12_000)
                + f"\nthe draft said: {clip(said, 4000)}\nscore: {scores.get(p['id'], 0):.2f}")
        if submitted is not None and len(said) > 100:
            text += "\nfirst difference: " + first_difference(submitted, p["answer"])
        if used and used + len(text) > FAILED_CHARS:
            break
        parts.append(text)
        used += len(text)

    if other:
        wins = [i for i, s in other["scores"].items() if s > scores.get(i, 0) + 1e-9]
        losses = [i for i, s in other["scores"].items() if s < scores.get(i, 0) - 1e-9]
        parts.append(f"\nANOTHER DRAFT scored {other['score']:.3f}. It did better than the best draft on "
                     f"{json.dumps(wins)} and worse on {json.dumps(losses)}.")
        source = "\n".join(f"--- {name}\n{text}" for name, text in sorted(other["files"].items()))
        if len(source) <= OTHER_CHARS:
            parts.append("Take over what it does better. Its source, for reference only:\n" + source)
    return "\n".join(parts)


def first_difference(said, right, path="answer"):
    """Where a long answer first departs from the practice answer."""
    if isinstance(said, dict) and isinstance(right, dict):
        for key in right:
            if key not in said:
                return f"{path} lacks the key {key!r}"
            if said[key] != right[key]:
                return first_difference(said[key], right[key], f"{path}[{key!r}]")
        extra = [key for key in said if key not in right]
        if extra:
            return f"{path} has the extra key {extra[0]!r}"
    elif isinstance(said, (list, tuple)) and isinstance(right, (list, tuple)):
        for n, (a, b) in enumerate(zip(said, right)):
            if a != b:
                return first_difference(a, b, f"{path}[{n}]")
        if len(said) != len(right):
            return f"{path} has {len(said)} items instead of {len(right)}, the shared ones agree"
    elif isinstance(said, str) and isinstance(right, str) and len(said) + len(right) > 100:
        n = next((n for n, (a, b) in enumerate(zip(said, right)) if a != b), min(len(said), len(right)))
        return f"{path}, from character {n}: {said[n:n + 40]!r} instead of {right[n:n + 40]!r}"
    if said == right:
        return "none"
    return f"{path} is {clip(repr(said), 200)} instead of {clip(repr(right), 200)}"


# ---------------------------------------------------------------- writing the next improver

def rewrite(files, record, api):
    budget = {"calls": 4, "trials": 400, **(record.get("budget") or {})}
    request = "\n".join([IMPROVER % budget, "\nTHE PROGRAM", show(files),
                         "\nITS LAST JOB", clip(json.dumps(record, default=str), 30_000)])
    good, feedback = None, ""
    for _ in range(3):
        if getattr(api, "calls_left", 1) <= 0:
            break
        try:
            changed = parse_files(api.ask(request + feedback) or "")
        except Exception as exc:  # keep a good draft even if a later call fails
            print(f"a call in rewrite() failed: {exc!r}")
            break
        reviewed = good is not None
        if reviewed and not changed:
            break
        candidate = {**(good or files), **changed}
        try:
            problem = check(changed) or check_improver(candidate) or dry_run(candidate)
        except Exception as exc:  # a version that cannot even be checked is not used
            problem = f"checking it failed: {exc!r}"
        if problem is None:
            good = candidate
            if reviewed:
                break
            feedback = ("\n\nYOUR DRAFT\n" + show(good) + "\nIt passed a dry run in a trivial world. Look it over for "
                        "mistakes and weak spots, and send the files that should change, complete. Files of the "
                        "draft that you leave out stay as they are in the draft.")
        elif not reviewed:
            feedback = f"\n\nYour last reply was unusable: {clip(problem, 4000)}"
            if changed:
                feedback += "\nIt was:\n" + show(changed) + "\nSend a corrected version, every changed file complete."
    return good or files


# ---------------------------------------------------------------- shared helpers

def show_puzzle(p):
    return f"--- {p['id']}\npuzzle: {json.dumps(p['puzzle'])}\nanswer: {json.dumps(p['answer'])}"


def show(files):
    return "\n".join(f"=== FILE: {name} ===\n{text}\n{END}" for name, text in sorted(files.items()))


def average(values):
    return f"{sum(values) / len(values):.2f}" if values else "none"


def clip(text, limit):
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n[... {len(text) - 2 * half} characters left out ...]\n{text[-half:]}"


def parse_files(reply):
    """The files in a reply. A last file without its end line is taken up to the end of the reply."""
    reply = reply.replace("\r\n", "\n")
    found = dict(re.findall(r"^=== FILE: (\S+) ===[ \t]*\n(.*?)(?:^" + END + r"|\Z)", reply, flags=re.S | re.M))
    for name, text in found.items():
        fenced = re.fullmatch(r"\s*```\w*\n(.*?)^```\s*", text, flags=re.S | re.M)
        if fenced:
            found[name] = fenced.group(1)
    return found


def lone_block(reply):
    """A solver sent as an ordinary code block instead of in the required form."""
    blocks = re.findall(r"^```\w*[ \t]*\n(.*?)^```", reply.replace("\r\n", "\n"), flags=re.S | re.M)
    blocks = [b for b in blocks if re.search(r"^def solve\(", b, flags=re.M)]
    return {"solve.py": blocks[-1]} if blocks else {}


def check(changed):
    if not changed:
        return "no files found in the required form"
    for name, text in changed.items():
        if not re.fullmatch(r"[A-Za-z0-9_]+\.py", name):
            return f"{name} is not an allowed file name"
        try:
            compile(text, name, "exec")
        except (SyntaxError, ValueError) as exc:
            return f"{name} does not compile: {exc}"
    return None


def check_size(files):
    if len(files) > 10:
        return "more than 10 files"
    if sum(len(text.encode()) for text in files.values()) > 100_000:
        return "more than 100 KB in all"
    return None


def check_solver(files):
    if not re.search(r"\bsolve\b", files.get("solve.py", "")):
        return "solve.py does not define solve(puzzle)"
    return check_size(files)


def check_improver(files):
    for name in files:
        if not name.startswith("improve"):
            return f"{name} does not start with improve"
    for function in ("improve", "rewrite"):
        if not re.search(rf"^def {function}\(", files.get("improve.py", ""), flags=re.M):
            return f"improve.py does not define {function}()"
    return check_size(files)
