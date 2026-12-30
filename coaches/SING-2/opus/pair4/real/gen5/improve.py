"""The improver.

improve() builds a solver for a world: two independent drafts written side by side, then rounds that repair the
best one, guided by scores, wrong answers, crashes, running times and the output of analysis scripts the model asked
for. A reply may carry variants of solve.py, which are scored with practice runs that would otherwise go unused.
A repair that scores the same as its base replaces it, since it also carries work on rare cases; a draft that solves
all practice puzzles is reviewed for new puzzles, a second time if the first review sent a script to stress it.
rewrite() writes the next improver: a draft, a dry run of it in a made-up world, and a review.
"""

import json
import re

from improve_tools import dry_run, run_notes, run_probe

SHOWN_CHARS = 90_000  # practice puzzles printed in a request
FAILED_CHARS = 45_000  # wrong answers printed with the best draft
OTHER_CHARS = 40_000  # largest second draft printed next to the best one
MAX_VARIANTS = 3  # alternatives to solve.py tried per reply
SOLVED = 0.9999  # a score from here on counts as fully solved
MARK = "=" * 3  # the markers are spelled out nowhere, so this file can be sent and parsed like any other
END = MARK + " END " + MARK

FORM = f"""\
Reply with every file you want to change or add, complete, in exactly this form and nothing after it:
{MARK} FILE: name.py {MARK}
<full source>
{END}
Close every file with its own END line. Files you leave out stay as they are."""

SOLVER = """\
You are writing a Python program that answers puzzles from an unknown world, described below. It is scored
on new puzzles from that world. A puzzle earns between 0 and 1.

- solve.py must define solve(puzzle), which returns the answer. It runs in a fresh process for every
  puzzle, with 2 seconds of processor time and 1 GB of memory. After that it is stopped without an answer,
  so keep a fallback ready. time.monotonic() and the other clocks show the processor time used.
- No language model is available to it. Python 3.13, standard library only, no network, no files, no other
  processes.
- File names: letters, digits and underscores ending in .py, at most 10 files, 100 KB in all.

How to do well:
- Only new puzzles count. Never store practice answers or special-case practice puzzles; find the rule that
  produces them. New puzzles may be larger or combine features that the practice puzzles show separately.
- The description may be incomplete or easy to misread. Before writing code, work several practice puzzles
  through by hand, the harder ones too, and settle on the reading that agrees with every answer.
- Go through the description sentence by sentence and make sure the code covers every feature it names, also
  those that few or no practice puzzles show.
- Match the form of the practice answers exactly: types, nesting, order, spelling, tie-breaking.
- Prefer an exact, efficient algorithm. If a search may run long, make it keep its best answer so far and
  return it at about 1.5 seconds.
- Always return a plausible, well-formed answer. If the main method raises, print the traceback (it is
  reported back) and return the fallback. Where an answer can be checked against the rules cheaply, check it
  before returning it.
- Whoever writes the next version sees your files but remembers nothing else. Begin solve.py with a short
  docstring: the rules you established and the practice puzzles that prove them, readings that were ruled out,
  and points still in doubt. Keep it true when you change the code.
"""

ANGLES = [
    "\nWork out the precise rules first, then implement them faithfully with the most reliable exact method.",
    "\nAnother programmer is writing the obvious solution. Be the sceptic: list the points where the description "
    "is silent or ambiguous, decide each one by the practice answers, and pay special attention to the hardest "
    "level, both its rules and its running time.",
]

LAST = """

This is the last version: nobody will repair it. Fix the failures whose cause you can establish, and do not add
rules that merely fit single practice puzzles. Then make sure the program holds up on new puzzles: rare features and
combinations of features, larger sizes within the time limit, and a well-formed answer in every case.
"""

REVIEW = """

The draft solves every practice puzzle, so there are no failures to repair. Review it for new puzzles instead. Compare
it with the description sentence by sentence and look for features it handles wrongly or not at all, combinations of
features that no practice puzzle shows, rules that merely fit the practice puzzles, and sizes at which it gets too
slow. Change only what you can show to be wrong or fragile, and leave the rest exactly as it is. If nothing needs
changing, send solve.py unchanged.
"""

PROBE = """
Optional, and recommended whenever a rule is in doubt: you may also send a file probe.py. It is not part of the
solver. It is run once, for at most 60 seconds, in a folder with your solver files and practice.json, the full list
of {"id", "puzzle", "answer"}. What it prints (keep it under 12000 characters) is shown to whoever writes the next
version. Two good uses:
- Test competing hypotheses about the rules over all practice puzzles, for example by counting how many answers
  agree with each, and label the output clearly.
- Stress the solver on puzzles it has never seen: generate valid new ones, larger than the practice puzzles and with
  features combined, and report exceptions, long running times, answers that break the rules, and disagreements with a
  simple brute-force reference on small cases. Print the smallest puzzle for each kind of trouble.
Print early and flush, so that a script that is stopped still tells something. Always send a working solver as well: a
reply with only probe.py wastes a version.
"""

VARIANTS = f"""
Optional: where you cannot decide between readings of a rule or between methods, also send up to {MAX_VARIANTS} files
variant_1.py, variant_2.py, ... Each is tried in place of solve.py, next to your other files, and scored on the
practice puzzles; the best version is kept. A variant must define solve(puzzle) and must not import solve. Keep
variants short by putting the shared code in another module with a switch for the doubtful rule. With the code in
core.py and a module-level switch RULE there, which its functions read when they are called, a whole variant is:
import core
core.RULE = "other reading"
from core import solve
Use variants for real alternatives that would hold for new puzzles too, not for tuning to the practice puzzles.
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

Make a few well-reasoned changes rather than many. A crash in the improver costs everything, so keep what works
and guard what might fail. A gap between practice score and score on new puzzles means overfitting.

{FORM}
"""


# ---------------------------------------------------------------- building a solver

def improve(files, world, practice, api):
    best = {"files": files, "score": -1.0, "scores": {}, "report": None}
    try:
        rounds = max(1, api.calls_left)
        tested = practice[:max(1, min(len(practice), api.trials_left // rounds))]
        # The first drafts do not see the last quarter, which shows whether they generalise.
        seen = practice[:max(5, len(practice) * 3 // 4)]
        other, notes, first = None, [], True
        findings = []  # analysis scripts and their output: facts about the world, shown in every later request
        history = []  # the scores of every version tried, to find puzzles that none of them solves
        brief = False  # after an empty reply: a shorter request
        plain = False  # after a request could not be built: a simpler request
        reviewed = False  # a draft without failures is reviewed, again only if a new script has run; then we stop
        turns = 0
        while (api.calls_left > 0 and api.trials_left >= len(tested) and not reviewed
               and turns < 12):
            turns += 1
            asked = False
            try:
                opening, first = first, False
                perfect = best["score"] >= SOLVED
                count = 2 if opening and api.calls_left >= 3 else 1
                limit = SHOWN_CHARS // 2 if brief else SHOWN_CHARS
                request = build_request(files, world, seen if opening else practice, len(practice), limit)
                if best["report"]:
                    if plain:
                        request += (f"\n\nTHE BEST DRAFT SO FAR scored {best['score']:.3f} out of 1. Write a better "
                                    "version of it. The draft:\n" + show(best["files"]))
                    else:
                        request += standing(best, None if brief else other, tested, seen, history)
                request += "".join(findings[-1:] if brief else findings) + "".join(notes)
                if brief:
                    request += "\n\nAn earlier request got no reply. Be economical, and be sure to send the files."
                if perfect:
                    request += REVIEW
                    if api.calls_left > count:
                        request += "\n" + PROBE
                else:
                    if api.calls_left > count:
                        request += "\n" + PROBE
                    else:
                        request += LAST
                    if api.trials_left >= len(tested) * (api.calls_left + 1):
                        request += "\n" + VARIANTS
                prompts = [request + (ANGLES[n] if opening else "") + "\n\n" + FORM for n in range(count)]
                asked = True
                shown_notes, notes, brief = notes, [], False
                replies = api.ask_many(prompts) if count > 1 else [api.ask(prompts[0])]
                replies = list(replies or [])
                brief = not any(replies)
                if brief:  # nobody has answered these notes yet
                    notes = shown_notes
                    continue
                reviewed = perfect
                repairing = bool(best["report"]) and count == 1
                base = best["files"] if repairing else files
                for position, reply in enumerate(replies):
                    waiting = len(replies) - position - 1  # replies of this round still to be tried
                    changed = parse_files(reply or "")
                    probe = changed.pop("probe.py", None)
                    names = sorted(n for n in changed if re.fullmatch(r"variant_\w+\.py", n))
                    variants = [(n, changed.pop(n)) for n in names][:MAX_VARIANTS]
                    draft = {**base, **changed}
                    if probe and api.calls_left > 0:
                        findings.append("\n\nAN ANALYSIS SCRIPT sent with an earlier draft:\n" + clip(probe, 8000)
                                        + "\nIt printed:\n" + run_probe(draft, probe, practice))
                        reviewed = False  # its output deserves another look
                    problem = None
                    if changed or not variants:
                        problem = check(changed) or check_solver(draft)
                    if problem:
                        note = f"\n\nAn earlier reply was unusable: {problem}"
                        if changed:
                            note += "\nIt was:\n" + clip(show(changed), 30_000)
                        notes.append(note)
                        if check(changed):
                            continue
                    elif changed:
                        if api.trials_left < len(tested):
                            break
                        attempt = evaluate(draft, tested, api)
                        history.append(attempt["scores"])
                        best, other = place(attempt, best, other, repairing)
                    for name, source in variants:
                        # Keep enough practice runs for every reply that is still to come.
                        if api.trials_left < len(tested) * (1 + waiting + api.calls_left):
                            break
                        version = {**draft, "solve.py": source}
                        problem = check({name: source}) or check_solver(version)
                        if problem:
                            notes.append(f"\n\n{name} of an earlier reply was unusable: {problem}")
                            continue
                        attempt = evaluate(version, tested, api)
                        history.append(attempt["scores"])
                        notes.append(f"\n\nA VARIANT of solve.py sent with an earlier draft scored "
                                     f"{attempt['score']:.3f}:\n" + clip(source, 3000))
                        best, other = place(attempt, best, other)
            except Exception as exc:  # lose this round, not the calls that remain
                print(f"a round of improve() stopped early: {exc!r}")
                plain = plain or not asked
    except Exception as exc:  # whatever happens, hand in the best solver so far
        print(f"improve() stopped early: {exc!r}")
    return best["files"]


def place(attempt, best, other, repaired=False):
    """Returns the new best draft and the draft to show next to it.

    A repaired version of the best draft wins a tie: what it adds for rare cases does not show in the score.
    The draft next to it is the one that does most on puzzles where the new best falls short.
    """
    gain = attempt["score"] - best["score"]
    if gain > 1e-9:
        return attempt, companion(attempt, [best, other])
    if repaired and gain > -1e-9:
        return attempt, companion(attempt, [other, best])
    return best, companion(best, [attempt, other])


def companion(best, drafts):
    """The draft that adds most to the best one; the first of them if they add the same."""
    def adds(draft):
        return round(sum(max(0, s - best["scores"].get(i, 0)) for i, s in draft["scores"].items()), 6)
    return max((d for d in drafts if d and d["report"]), key=adds, default=None)


def evaluate(draft, tested, api):
    report = api.try_out(draft, [p["id"] for p in tested])
    scores = {r["id"]: r["score"] or 0 for r in report["results"]}
    return {"files": draft, "score": sum(scores.values()) / len(tested), "scores": scores, "report": report}


def build_request(files, world, shown, total, limit=SHOWN_CHARS):
    texts, used = [], 0
    for n, p in enumerate(shown):
        text = clip(show_puzzle(p), 20_000)
        if n >= 5 and used + len(text) > limit:
            break
        texts.append(text)
        used += len(text)
    head = (f"\nPRACTICE PUZZLES, {len(texts)} of {total}. They come in five levels of difficulty, in turn: "
            "the first is level 1, the fifth level 5, the sixth level 1 again.")
    return "\n".join([SOLVER, "\nTHE WORLD\n" + world, "\nTHE FILES AT THE START", show(files), head] + texts)


def standing(best, other, tested, seen, history=()):
    """Describe the best draft, what it gets wrong, and a second draft if there is one."""
    report, scores = best["report"], best["scores"]
    results = {r["id"]: r for r in report["results"]}
    seen_ids = {p["id"] for p in seen}
    levels = [average([scores.get(p["id"], 0) for p in tested[n::5]]) for n in range(5)]
    task = ("Write a better version of it. Find the cause behind each group of failures and fix that cause; if "
            "the approach itself is wrong or too slow, replace it. Work at least one failure of each group through "
            "by hand until you get the expected answer. Check each new rule against puzzles that are "
            "already solved, so that you do not break what works. The best version is kept whatever you send, so "
            "a well-founded bold change is safe. ")
    if best["score"] >= SOLVED:
        task = "What to do with it is explained at the end. "
    parts = [f"\n\nTHE BEST DRAFT SO FAR scored {best['score']:.3f} out of 1 on {len(tested)} practice puzzles. "
             + task + "The draft:",
             show(best["files"]),
             "Average per level, easiest first: " + ", ".join(levels),
             "Average on the puzzles its first author saw: "
             + average([scores.get(p["id"], 0) for p in tested if p["id"] in seen_ids])
             + "; on the others: " + average([scores.get(p["id"], 0) for p in tested if p["id"] not in seen_ids])]
    if report.get("error"):
        parts.append("First error: " + clip(str(report["error"]), 3000))
    if report.get("log"):
        parts.append("It printed: " + clip(str(report["log"]), 3000))

    failed = [(n // 5, n % 5, p) for n, p in enumerate(tested) if scores.get(p["id"], 0) < SOLVED]
    failed = [p for _, _, p in sorted(failed, key=lambda f: f[:2])]  # some of every level
    parts.append("Not fully solved: " + json.dumps({p["id"]: round(scores.get(p["id"], 0), 2) for p in failed}))
    if any(scores.get(p["id"], 0) > 0 for p in failed):
        parts.append("Some of these earned part of the points. Compare what was submitted with the answers to infer "
                     "how partial credit is given, and use that when an exact answer is out of reach.")
    differing = [p["id"] for p in tested if scores.get(p["id"], 0) >= SOLVED
                 and results.get(p["id"], {}).get("submitted") != p["answer"]]
    if differing:
        parts.append("Full points although the submitted answer differs from the practice answer: "
                     + json.dumps(differing) + ". So more than one answer can be right, and a different answer "
                     "alone does not show that a rule is wrong.")
    if len(history) > 1:
        never = [p["id"] for p in failed if all(s.get(p["id"], 0) < SOLVED for s in history)]
        if never:
            parts.append(f"None of the {len(history)} versions tried so far fully solved these: {json.dumps(never)}. "
                         "Suspect something that all versions took for granted: question the rules stated in the "
                         "docstring, and look for what these puzzles have in common that solved ones lack.")
    silent = [p for p in failed if results.get(p["id"], {}).get("submitted") is None]
    silent_ids = {p["id"] for p in silent}
    wrong = [p for p in failed if p["id"] not in silent_ids]
    solved = [p for p in tested[4::5] + tested[3::5] if scores.get(p["id"], 0) >= SOLVED]
    again = run_notes(best["files"], silent[:6] + wrong[:8] + solved[:4])
    if again:
        parts.append("RUN AGAIN one at a time, unanswered puzzles first, then wrong answers, then some hard ones it "
                     "solved. Look for hidden exceptions and for times close to the limit of 2 seconds:")
        parts.extend(again)
    used = 0
    for p in failed:
        said = json.dumps(results.get(p["id"], {}).get("submitted"), default=repr)
        text = (clip(show_puzzle(p), 12_000)
                + f"\nthe draft said: {clip(said, 4000)}\nscore: {scores.get(p['id'], 0):.2f}")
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


# ---------------------------------------------------------------- writing the next improver

def rewrite(files, record, api):
    good, feedback = None, ""
    try:
        request = "\n".join([IMPROVER % record["budget"], "\nTHE PROGRAM", show(files),
                             "\nITS LAST JOB", clip(json.dumps(record, default=repr), 30_000)])
        for _ in range(3):
            if getattr(api, "calls_left", 1) <= 0:
                break
            changed = parse_files(api.ask(request + feedback) or "")
            reviewed = good is not None
            if reviewed and not changed:
                break
            candidate = {**(good or files), **changed}
            problem = check(changed) or check_improver(candidate) or dry_run(candidate)
            if problem is None:
                good = candidate
                if reviewed:
                    break
                feedback = ("\n\nYOUR DRAFT\n" + show(good) + "\nIt passed a dry run in a trivial world. Look it over "
                            "for mistakes and weak spots, and send the files that should change, complete.")
            elif not reviewed:
                feedback = f"\n\nYour last reply was unusable: {clip(problem, 4000)}"
                if changed:
                    feedback += ("\nIt was:\n" + show(changed)
                                 + "\nSend a corrected version, every changed file complete.")
    except Exception as exc:  # keep a draft that already passed its dry run
        print(f"rewrite() stopped early: {exc!r}")
    return good or files


# ---------------------------------------------------------------- shared helpers

def show_puzzle(p):
    return f"--- {p['id']}\npuzzle: {json.dumps(p['puzzle'])}\nanswer: {json.dumps(p['answer'])}"


def show(files):
    return "\n".join(f"{MARK} FILE: {name} {MARK}\n{text}\n{END}" for name, text in sorted(files.items()))


def average(values):
    return f"{sum(values) / len(values):.2f}" if values else "none"


def clip(text, limit):
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n[... {len(text) - 2 * half} characters left out ...]\n{text[-half:]}"


def parse_files(reply):
    reply = reply.replace("\r\n", "\n")
    header = rf"^{MARK} FILE: (\S+) {MARK}[ \t]*\n"
    found = unfence(dict(re.findall(header + r"(.*?)^" + END, reply, flags=re.S | re.M)))
    # Perhaps an END line is missing: let a file also end at the next header or at the end of the reply.
    pieces = re.split(header, reply, flags=re.M)
    loose = unfence({name: re.split("^" + END, text, maxsplit=1, flags=re.M)[0]
                     for name, text in zip(pieces[1::2], pieces[2::2])})
    if loose and (check(found) or set(loose) - set(found)):
        if not found or check(loose) is None:
            return loose
    return found


def unfence(found):
    for name, text in found.items():
        fenced = re.fullmatch(r"\s*```\w*\n(.*?)^```\s*", text, flags=re.S | re.M)
        if fenced:
            found[name] = fenced.group(1)
    return found


def check(changed):
    if not changed:
        return "no files found in the required form"
    for name, text in changed.items():
        if not re.fullmatch(r"[A-Za-z0-9_]+\.py", name):
            return f"{name} is not an allowed file name"
        try:
            compile(text, name, "exec")
        except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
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
