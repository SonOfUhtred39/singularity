"""An improver of programs.

improve() builds a solver for a world in successive rounds. Every round sees the scores, failures, local timings and
tracebacks of the best solver so far, notes left by earlier rounds, and the output of an optional probe script that
the model writes for itself. A reply may also hold variants of its solver, so that rival readings of the rules are
settled by scores and not by guesses. Versions are run locally first: an answer that was scored before for the same
puzzle keeps its score, and only new answers cost trials, so that many variants can be compared.
A solver with a full practice score is not the end: the calls that remain go into making it hold on new puzzles.
rewrite() writes the next improver, and accepts only versions that survive a rehearsal with a fake api.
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
import traceback

SHOWN = 40  # at most this many practice puzzles printed in the request
SHOWN_CHARS = 70000  # and at most about this many characters of them
FAILED = 15  # failed ones detailed with the best draft
FAILED_CHARS = 40000
OTHER_CHARS = 40000  # largest second draft printed for its ideas
NOTES_CHARS = 4000
PROBE_SECONDS = 90
PROBE_CHARS = 16000
TIMER_SECONDS = 60
OWN_SECONDS = 480  # for all probes and timings of one job together
ROUND_SECONDS = 110  # of which this much is kept for every later round before variants are run locally
MOST_VARIANTS = 4  # per reply
SAFE_SECONDS = 1.6  # a local run slower than this does not show that the real one would finish
ENOUGH_MATCHES = 3  # so many practice answers must have earned full scores before others are taken to do so
PERFECT = 0.9999
REHEARSING = "IMPROVER_REHEARSAL"  # set in the environment during a rehearsal, where errors must not be hidden
END = "=" * 3 + " END " + "=" * 3  # spelled out nowhere, so this file can be sent and parsed like any other

clock = {"left": OWN_SECONDS}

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
- First work out the exact rules. The description may be incomplete or leave details open: check your reading
  by hand against several practice answers, and let the answers decide where they disagree with it.
- A practice answer may be the only right one, one of several, or just a good one. Work out which it is, and
  what a new answer is therefore judged by, before choosing a method.
- Only new puzzles count. Never store practice answers or tune to single puzzles; find the general rule.
  Solvers usually earn less on new puzzles than on practice: new ones combine rules in ways that practice does
  not show, and may be larger. Of two rules that fit the practice answers, prefer the simpler and more natural
  one, and cover every case that the description allows, also those that no practice puzzle contains.
- Prefer an exact method. Where it may be too slow, search with a deadline around 1.5 seconds, always holding
  the best valid answer so far, and return that. Catch exceptions and return a well-formed fallback answer.
- If the program can check its own answer against the rules, let it do so before returning.

Begin your reply with short notes (at most 300 words) for whoever continues your work, who sees nothing else of
your thinking: which rules you confirmed and on which puzzles, what is still a guess, what you changed and why,
and what to try next. Then come the files.

{FORM}
"""

PROBE = f"""
You may also add a file named probe.py. It is not part of the solver, and does not replace it: always send the
solver too. It is run once, after your solver was scored, for at most {PROBE_SECONDS} seconds on 2 cores with 700 MB, in a
folder with your solver files, any variants, and these files:
- practice.json: the list of ALL practice puzzles, each {{"id", "puzzle", "answer"}}
- results.json: what your solver earned, a list of {{"id", "submitted", "score"}}
- history.json: the same for every solver scored so far, a list of {{"attempt", "score", "results"}}
What it prints (up to {PROBE_CHARS} characters) is shown in the next request, to whoever improves this solver. It is the
only way to compute anything on the data between rounds, so it is nearly always worth sending. Use it to test rival
guesses about the rules on all the data (many at once: count for each how many answers it explains), to check that
every practice answer is legal and optimal under the rules as you coded them (and print the exceptions), to find what
the lost points have in common, to work out how partial scores arise, to compare the solver with a slow but surely
right method on puzzles you generate, or to see whether more time or other settings would help. Give each experiment
its own try block and time limit, and print short, labelled findings, the most important first.
"""

VARIANT = """
You may also add up to %d other version(s) of solve.py, in files named variant1.py, variant2.py and so on. Each is
scored separately, in the place of solve.py with all other files the same, and the best of all is kept. Use them
where the scores can settle what you cannot: the likeliest rival readings of a doubtful rule, or a bolder method next
to a safe one. Number them by importance: trials are limited, and only answers that no earlier version gave to the
same puzzle use them up, so variants that differ on few puzzles are cheap, while the last of several very different
ones may go unscored. Change one doubtful thing per variant, so that its score has a clear meaning. To keep them
short, put the shared code in another module with an option for the difference, so that solve.py and the variants only
call it. A variant must define solve(puzzle) and must not import solve. Put your best guess in solve.py, and say in
your notes how the others differ.
"""

IMPROVE_IT = """
Write a better version of the best draft. First find out why it loses points: a misread rule, a wrong \
answer format, a bug, or too weak or slow a search. Work through a failed puzzle by hand to be sure: if the \
practice answer breaks the rules as the draft has them, or a draft answer that seems at least as good scores \
less, a rule is misread, and no stronger search will help. Fix the causes that will matter most on new \
puzzles, and keep what works. If its approach has reached its limit, or the scores hardly moved from one \
attempt to the next, question its assumptions and replace it with a stronger one. Beware of special cases that \
only repair single practice puzzles: look for the one rule behind them. A difference of one or two puzzles \
between attempts may be chance; look at which puzzles changed, and why, before you conclude anything from it. \
Where attempts won on different puzzles for sound reasons, combine what made each of them right."""

HARDEN_IT = """
The best draft has a full score on these practice puzzles, but new puzzles may still defeat it. Make it hold there. \
Compare the code with the description line by line: is every case that it allows handled, also those no practice \
puzzle contains? Is any rule a guess that merely fits the practice answers, or a special case made for one of them? \
Would a puzzle somewhat larger or harder than these run out of time, or make a heuristic miss the best answer? Is \
there always a well-formed answer before the time limit? Repair what you find and leave the rest alone; your version \
replaces the draft only if it also gets the full score. If you are sure nothing needs to change, reply with the \
single word KEEP."""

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


# ---------------------------------------------------------------- improve

def improve(files, world, practice, api):
    if not practice:
        return files
    clock["left"] = OWN_SECONDS
    attempts = []
    try:
        search(files, world, practice, api, attempts)
    except Exception:
        if os.environ.get(REHEARSING):
            raise
        traceback.print_exc()  # and still return the best solver found so far
    best = best_of(attempts)
    return best["files"] if best else files


def search(files, world, practice, api, attempts):
    # Small enough for two scored versions per round, if there are that many practice puzzles at all.
    size = min(len(practice), max(1, api.trials_left // max(1, 2 * api.calls_left)))
    tested = practice[:size]
    shown = pick_shown(practice)
    shown_ids = {p["id"] for p in shown}
    request = build_request(files, world, practice, shown)
    rounds, note = api.calls_left, ""

    while api.calls_left > 0 and api.trials_left >= size:
        best = best_of(attempts)
        perfect = bool(best) and best["score"] > PERFECT
        share = max(size, api.trials_left // api.calls_left)  # an even share; what is not used carries over
        variants = 0
        if not perfect and (attempts or share >= 2 * size):  # scores cannot tell variants of a perfect solver apart
            variants = MOST_VARIANTS
        prompt = request
        if api.calls_left > 1:
            prompt += PROBE
        if variants:
            prompt += VARIANT % variants
        if best:
            prompt += describe(best, attempts, tested, shown_ids)
        prompt += note
        prompt += f"\n\nThis is round {rounds - api.calls_left + 1} of {rounds}."
        if api.calls_left == 1:
            prompt += " It is the last: nobody will correct your version, so check it with care."
            if variants:
                prompt += " Variants are still scored, and the best version of all is the final one."
        elif not best:
            prompt += (" Send a complete solver, as good as you can make it, and use the extra files to settle what is "
                       "still in doubt: later rounds build on what this one finds out.")
        reply = api.ask(prompt) or ""
        if perfect and not parse_files(reply) and re.search(r"\A\W*KEEP\b|\bKEEP\W*\Z", reply):
            break
        note = take(reply, best["files"] if best else files, tested, practice, api, attempts, share, 1 + variants)


def take(reply, base, tested, practice, api, attempts, share, most):
    """Try the solver in a reply and its variants, at most `most` in all and with at most `share` trials.

    Adds them to the attempts. Returns a note on what was wrong, or "".
    """
    reply = reply or ""
    changed = {name: text for name, text in parse_files(reply).items() if name.endswith(".py")}
    probe = changed.pop("probe.py", None)
    variants = {name: changed.pop(name) for name in sorted(changed) if re.fullmatch(r"variant\w*\.py", name)}
    versions = [("solve.py", changed)] + [(name, {**changed, "solve.py": text}) for name, text in variants.items()]

    usable, problems, unscored = [], [], []
    for name, new in versions:
        whole = prune({**base, **new})
        problem = check(new, r"[A-Za-z0-9_]+\.py", whole)
        if problem:
            problems.append(f"{name}: {problem}")
        elif all(whole != other for _, other in usable):
            usable.append((name, whole))

    made = []
    first = len(attempts) + 1
    for name, whole in usable:
        if len(made) >= most:
            unscored.append(name)
            continue
        timing = {}
        if attempts and clock["left"] > TIMER_SECONDS / 2 + ROUND_SECONDS * api.calls_left:
            timing = time_solver(whole, tested)
        known = known_results(timing, attempts, tested)
        cost = sum(p["id"] not in known for p in tested)
        if cost > min(share, api.trials_left):
            unscored.append(name)
            continue
        share -= cost
        try:
            attempt = score_draft(whole, tested, api, known)
        except Exception as exc:
            if os.environ.get(REHEARSING):
                raise
            problems.append(f"{name} could not be tried out: {exc!r}")
            continue
        attempt["timing"] = timing
        attempt["name"] = name
        if made:
            attempt["variant_of"] = first
        else:
            attempt["notes"] = clip(reply.split("=== FILE:", 1)[0].strip(), NOTES_CHARS)
        made.append(attempt)
        attempts.append(attempt)  # before the extras, so that nothing there can lose it
        if attempt["score"] > PERFECT:
            break

    findings = ""
    # What a probe may import, also modules that the solver does not use; broken files stay out.
    sound = {name: text for name, text in {**changed, **variants}.items()
             if check({name: text}, r"[A-Za-z0-9_]+\.py", {}) is None}
    beside = {**base, **sound}
    if made and api.calls_left > 0:
        better = best_of(made)
        if not better["timing"]:
            better["timing"] = time_solver(better["files"], tested)
        if probe:
            made[0]["probe"] = run_probe({**beside, **made[0]["files"]}, probe, practice, made[0], attempts)
    elif probe and not made and api.calls_left > 0:
        # The solver was missing or broken, but the probe may still have something to tell.
        findings = run_probe(beside, probe, practice, best_of(attempts), attempts)

    note = ""
    if unscored:
        note += "\n\nNot scored, because too few trials were left for this round: " + ", ".join(unscored) + "."
    if not problems:
        return note
    note += "\n\nThe last reply was unusable" + (" in part" if made else "") + ": " + "; ".join(problems)
    sent = {**changed, **variants}
    if not made:
        notes = clip(reply.split("=== FILE:", 1)[0].strip(), NOTES_CHARS)
        if notes:
            note += "\nIts notes were:\n" + notes
        if sent and sum(map(len, sent.values())) < OTHER_CHARS:
            note += "\nIts files were:\n" + show(sent)
    if findings:
        note += ("\nIts probe was run with those of its files that compile, on top of the solver from before that "
                 "reply, and printed:\n" + findings)
    return note


def prune(files):
    """Without the modules that solve.py does not mention, directly or through others: leftovers of older drafts."""
    keep, todo = set(), ["solve.py"]
    while todo:
        name = todo.pop()
        if name in keep or name not in files:
            continue
        keep.add(name)
        for other in files:
            stem = other[:-3] if other.endswith(".py") else other
            if other not in keep and re.search(r"\b" + re.escape(stem) + r"\b", files[name]):
                todo.append(other)
    return {name: text for name, text in files.items() if name in keep}


def canonical(answer):
    return json.dumps(answer, sort_keys=True, default=str)


def scored_answers(attempts):
    """{(puzzle id, answer as text): result} for every answer that was scored so far."""
    return {(i, canonical(r["submitted"])): r for a in attempts for i, r in a["results"].items()
            if r.get("submitted") is not None and r.get("score") is not None}


def split_scores(attempts, tested):
    """The scores of distinct answers equal to the practice answer, and of those that differ from it."""
    right = {p["id"]: canonical(p["answer"]) for p in tested}
    same, different = [], []
    for (i, text), r in scored_answers(attempts).items():
        (same if right.get(i) == text else different).append(r["score"])
    return same, different


def known_results(timing, attempts, tested):
    """Results for the puzzles where a local run gave, in good time, an answer whose score is known.

    That is one scored before, or the practice answer itself, once several of those have all earned the full score.
    """
    scored = scored_answers(attempts)
    same, _ = split_scores(attempts, tested)
    trusted = len(same) >= ENOUGH_MATCHES and min(same) > PERFECT
    known = {}
    for p in tested:
        i, t = p["id"], timing.get(p["id"])
        if not t or t.get("answer") is None or t["stopped"] or t["seconds"] >= SAFE_SECONDS:
            continue
        text = canonical(t["answer"])
        if (i, text) in scored:
            known[i] = scored[i, text]
        elif trusted and text == canonical(p["answer"]):
            known[i] = {"id": i, "submitted": t["answer"], "score": 1.0}
    return known


def score_draft(draft, tested, api, known):
    """Score a solver on the tested puzzles, trying out only those without a known result."""
    ids = [p["id"] for p in tested if p["id"] not in known]
    report = api.try_out(draft, ids) if ids else {}
    results = {**known, **{r["id"]: r for r in report.get("results") or []}}
    scores = {p["id"]: (results.get(p["id"]) or {}).get("score") or 0.0 for p in tested}
    return {
        "files": draft,
        "results": results,
        "scores": scores,
        "score": sum(scores.values()) / len(tested),
        "error": report.get("error"),
        "log": report.get("log"),
        "notes": "",
        "timing": {},
        "probe": "",
        "variant_of": None,  # the number of the attempt that this is a variant of
        "name": "solve.py",
    }


def best_of(attempts):
    """The highest score; among equals the latest, but a main version before its own variant."""
    return max(reversed(attempts), key=lambda a: (round(a["score"], 9), a["variant_of"] is None), default=None)


def pick_shown(practice):
    shown, used = [], 0
    for p in practice[:SHOWN]:
        used += len(show_puzzle(p))
        if shown and used > SHOWN_CHARS:
            break
        shown.append(p)
    return shown


def build_request(files, world, practice, shown):
    parts = [SOLVER, "\nTHE WORLD\n" + world, "\nTHE FILES AT THE START", show(files),
             f"\nPRACTICE PUZZLES, {len(shown)} of {len(practice)}. They come in five levels of difficulty, in turn."]
    parts.extend(show_puzzle(p) for p in shown)
    return "\n".join(parts) + "\n"


def show_puzzle(p):
    return f"--- {p['id']}\npuzzle: {json.dumps(p['puzzle'])}\nanswer: {json.dumps(p['answer'])}"


def level_scores(attempt, tested):
    levels = {}
    for n, p in enumerate(tested):
        levels.setdefault(n % 5 + 1, []).append(attempt["scores"][p["id"]])
    return ", ".join(f"level {k}: {sum(v) / len(v):.2f}" for k, v in sorted(levels.items()))


def level_times(attempt, tested):
    levels = {}
    for n, p in enumerate(tested):
        t = attempt["timing"].get(p["id"])
        if t:
            levels.setdefault(n % 5 + 1, []).append(t["seconds"])
    return ", ".join(f"level {k}: {sum(v) / len(v):.2f} (most {max(v):.2f})" for k, v in sorted(levels.items()))


def origin(attempt):
    return f", {attempt['name']} sent along with attempt {attempt['variant_of']}" if attempt["variant_of"] else ""


def judging(attempts, tested):
    """What the scores so far show about how answers are judged."""
    lines = []
    for what, scores in zip(("equal to the practice answer", "different from the practice answer"),
                            split_scores(attempts, tested)):
        if scores:
            full = sum(s > PERFECT for s in scores)
            none = sum(s <= 0 for s in scores)
            lines.append(f"{len(scores)} {what} ({full} with full score, {len(scores) - full - none} with part of it, "
                         f"{none} with nothing)")
    return "How answers are judged: of the distinct answers scored in all attempts, " + "; ".join(lines) + "." if lines else ""


def describe(best, attempts, tested, shown_ids):
    number = next(n for n, a in enumerate(attempts, 1) if a is best)
    others = [(n, a) for n, a in enumerate(attempts, 1) if a is not best]
    parts = [f"\n\nTHE BEST DRAFT SO FAR (attempt {number}{origin(best)}) scored {best['score']:.3f} out of 1 on "
             f"{len(tested)} practice puzzles ({level_scores(best, tested)}).", show(best["files"])]
    if best["error"]:
        parts.append(f"First error: {clip(str(best['error']), 3000)}")
    if best["log"]:
        parts.append(f"It printed: {clip(str(best['log']), 3000)}")
    parts.append("Score per puzzle: " + json.dumps({i: round(s, 2) for i, s in best["scores"].items()}))
    judged = judging(attempts, tested)
    if judged:
        parts.append(judged)
    if best["timing"]:
        parts.append(f"Processor seconds per puzzle, measured locally: {level_times(best, tested)}")
        stopped = [str(i) for i, t in best["timing"].items() if t["stopped"]]
        if stopped:
            parts.append("Stopped at the time limit, or killed, in the local run: " + ", ".join(stopped))
        kinds = {}
        for i, t in best["timing"].items():
            if t["error"].strip():
                kinds.setdefault(t["error"].strip().splitlines()[-1], []).append((i, t["error"]))
        for cases in sorted(kinds.values(), key=len, reverse=True)[:3]:
            parts.append(f"Crashed on {len(cases)} puzzles like this one, {cases[0][0]}:\n{cases[0][1]}")

    # Failures from every level: first the first failure of each level, then the second of each, and so on.
    seen, failed = {}, []
    for n, p in enumerate(tested):
        if best["scores"][p["id"]] < PERFECT:
            level = n % 5
            seen[level] = seen.get(level, 0) + 1
            failed.append((seen[level], level, n, p))
    failed.sort(key=lambda f: f[:3])
    if failed:
        parts.append(f"\nIt lost points on {len(failed)} puzzles. Some of them (null means a crash, a timeout or no answer):")
    used = 0
    for _, _, _, p in failed[:FAILED]:
        i = p["id"]
        text = f"--- {i} (printed above)" if i in shown_ids else show_puzzle(p)
        text += f"\nthe draft said: {clip(submitted(best, i), 3000)}\nscore: {best['scores'][i]:.2f}"
        timing = best["timing"].get(i)
        if timing:
            text += f"\nprocessor seconds: {timing['seconds']:.2f}"
        rival = max(others, key=lambda o: o[1]["scores"][i], default=None)
        if rival and rival[1]["scores"][i] > best["scores"][i] + 1e-9:
            text += (f"\nattempt {rival[0]} said: {clip(submitted(rival[1], i), 1500)}"
                     f"\nand scored: {rival[1]['scores'][i]:.2f}")
        used += len(text)
        if used > FAILED_CHARS and used > len(text):
            break
        parts.append(text)

    for n, a in others:
        better = [i for i, s in a["scores"].items() if s > best["scores"][i] + 1e-9]
        worse = [i for i, s in a["scores"].items() if s < best["scores"][i] - 1e-9]
        parts.append(f"\nAttempt {n}{origin(a)}: scored {a['score']:.3f} ({level_scores(a, tested)}), not the best draft. "
                     f"Better than the best draft on: {', '.join(map(str, better)) or 'none'}. "
                     f"Worse on: {', '.join(map(str, worse)) or 'none'}. First error: {clip(str(a['error']), 1000)}")

    def gain(a):
        return sum(max(0.0, s - best["scores"][i]) for i, s in a["scores"].items())

    helpful = max(others, key=lambda o: gain(o[1]), default=None)
    if helpful and gain(helpful[1]) > 0:
        source = "\n".join(f"##### {name}\n{text}" for name, text in sorted(helpful[1]["files"].items())
                           if best["files"].get(name) != text)
        if source and len(source) <= OTHER_CHARS:
            parts.append(f"\nAttempt {helpful[0]} did better on some puzzles. Its files, where they differ from the best "
                         "draft, for their ideas only:\n" + source)
    for n, a in enumerate(attempts, 1):
        whose = f"attempt {n}" + (" (the best draft)" if a is best else "")
        if a["notes"]:
            parts.append(f"\nNOTES BY THE AUTHOR of {whose}, written before it was scored, so they may be wrong:\n{a['notes']}")
        if a["probe"]:
            parts.append(f"\nOUTPUT OF THE PROBE written with {whose}:\n{a['probe']}")

    parts.append(HARDEN_IT if best["score"] > PERFECT else IMPROVE_IT)
    return "\n".join(parts)


def submitted(attempt, name):
    return json.dumps((attempt["results"].get(name) or {}).get("submitted"), default=str)


# ---------------------------------------------------------------- rewrite

def rewrite(files, record, api):
    request = "\n".join([IMPROVER % record["budget"], "\nTHE PROGRAM", show(files), "\nITS LAST JOB", json.dumps(record)])
    accepted, feedback = None, ""
    for _ in range(3):
        if api.calls_left <= 0:
            break
        reply = api.ask(request + feedback) or ""
        changed = parse_files(reply)
        if accepted and reply.strip() and not changed:
            break  # nothing left to change
        base = accepted or files
        draft = {**base, **changed}
        problem = check(changed, r"improve\w*\.py", draft) or rehearse(draft)
        if problem is None:
            accepted = draft
            feedback = ("\n\nYOUR DRAFT\n" + show(draft) + "\nIt ran without errors in a rehearsal with a fake api. Look it "
                        "over for mistakes and weak spots, and write the final version. If nothing needs to change, "
                        "reply with the single word KEEP.")
        else:
            feedback = f"\n\nYour last reply was unusable: {problem}"
            if changed:
                feedback += "\nIts files were:\n" + show(changed)
            if accepted:
                feedback += "\nThe last version that worked:\n" + show(accepted)
            feedback += "\nWrite a corrected version."
    return accepted or files


DRIVER = r'''
import json
import os

os.environ["IMPROVER_REHEARSAL"] = "1"
import improve

with open("rehearsal.json", encoding="utf-8") as f:
    data = json.load(f)


class Api:
    """Gives these replies in turn, and the last one again and again."""

    def __init__(self, *replies, perfect=False):
        self.replies, self.perfect, self.calls_left, self.trials_left = list(replies), perfect, 4, 400

    def ask(self, prompt):
        assert isinstance(prompt, str), "the prompt must be a string"
        if self.calls_left <= 0:
            return None
        self.calls_left -= 1
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]

    def ask_many(self, prompts):
        return [self.ask(p) for p in prompts]

    def try_out(self, files, ids):
        ids = list(ids)
        assert len(ids) <= self.trials_left, "tried out more puzzles than the budget allows"
        self.trials_left -= len(ids)
        if self.perfect:
            return {"results": [{"id": i, "submitted": [1], "score": 1.0} for i in ids], "error": None, "log": ""}
        results = [{"id": i, "submitted": None if n % 3 == 0 else [n % 3], "score": n % 3 / 2}
                   for n, i in enumerate(ids)]
        return {"results": results, "error": "an example error", "log": "an example log"}


def good(out, name):
    assert isinstance(out, dict) and name in out, "the result must be a dict with " + name
    assert all(isinstance(v, str) for v in out.values()), "sources must be strings"


practice = [{"id": f"p{n}", "puzzle": {"n": n}, "answer": [n]} for n in range(40)]
for api in (Api(data["solver"]), Api(data["probe"]), Api("no files here"), Api(None),
            Api(data["solver"], data["probe"], "KEEP", perfect=True)):
    good(improve.improve({"solve.py": "def solve(puzzle):\n    return None\n"}, "A world.", practice, api), "solve.py")
record = {"drafts": [{"puzzles": 40, "score": 0.5, "error": None}], "score_on_new_puzzles": 0.5, "error": None,
          "budget": {"calls": 4, "trials": 400}}
for reply in (data["improver"], None):
    good(improve.rewrite(data["files"], record, Api(reply)), "improve.py")
print("REHEARSAL PASSED")
'''

# The fake reply holds an improver that calls nothing, so a rehearsal inside a rehearsal ends there.
TINY = "def improve(files, world, practice, api):\n    return files\n\n\ndef rewrite(files, record, api):\n    return files\n"


def rehearse(files):
    """Run an improver with a fake api. Returns what went wrong, or None."""
    solver = "def solve(puzzle):\n    if puzzle['n'] == 7:\n        raise ValueError('an example crash')\n    return [1]\n"
    probe = {"probe.py": "print('an example finding')\n"}
    data = {"files": files, "improver": show({"improve.py": TINY}),
            "probe": "Only a probe.\n" + show(probe),
            "solver": "Example notes.\n" + show({"solve.py": solver, **probe,
                                                 "variant1.py": "def solve(puzzle):\n    return [2]\n",
                                                 "variant2.py": "def solve(puzzle) return\n"})}
    try:
        code, output = run_python({**files, "rehearsal_driver.py": DRIVER, "rehearsal.json": json.dumps(data)},
                                  "rehearsal_driver.py", 130)
    except Exception:
        return None  # the rehearsal itself is not possible here, which says nothing about the draft
    if code == 0 and "REHEARSAL PASSED" in output:
        return None
    reason = "it took too long" if code is None else "it failed"
    return f"in a rehearsal with a fake api {reason}:\n{clip(output, 4000)}"


# ---------------------------------------------------------------- local runs

# Runs the solver on every puzzle, each in its own forked process, two at a time, and prints one JSON line for each.
TIMER = r'''
import json
import os
import resource
import signal
import traceback

with open("timer_puzzles.json", encoding="utf-8") as f:
    todo = list(enumerate(json.load(f)))


def child(n, puzzle):
    try:
        signal.alarm(10)
        resource.setrlimit(resource.RLIMIT_CPU, (2, 3))
        null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(null, 1)
        os.dup2(null, 2)
        import solve
        text = json.dumps(solve.solve(puzzle))
        with open(f"timer_{n}.json", "w", encoding="utf-8") as f:
            f.write(text)
    except BaseException:
        with open(f"timer_{n}.txt", "w", encoding="utf-8") as f:
            f.write(traceback.format_exc()[-1500:])
    finally:
        os._exit(0)


running = {}
while todo or running:
    while todo and len(running) < 2:
        n, p = todo.pop(0)
        pid = os.fork()
        if pid == 0:
            child(n, p["puzzle"])
        running[pid] = n, p["id"]
    pid, status, usage = os.wait4(-1, 0)
    if pid not in running:
        continue
    n, name = running.pop(pid)
    error, answer = "", None
    if os.path.exists(f"timer_{n}.txt"):
        with open(f"timer_{n}.txt", encoding="utf-8", errors="replace") as f:
            error = f.read()
    try:
        with open(f"timer_{n}.json", encoding="utf-8") as f:
            answer = json.load(f)
    except (OSError, ValueError):
        pass
    print(json.dumps({"id": name, "seconds": round(usage.ru_utime + usage.ru_stime, 3),
                      "stopped": os.WIFSIGNALED(status), "error": error, "answer": answer}), flush=True)
'''


def run_own(texts, script, seconds):
    """run_python within the time this job may still spend on its own work."""
    seconds = min(seconds, clock["left"])
    if seconds < 5:
        raise RuntimeError("no time left for local runs")
    start = time.monotonic()
    try:
        return run_python(texts, script, seconds)
    finally:
        clock["left"] -= time.monotonic() - start


def time_solver(files, puzzles):
    """Returns {id: {"seconds", "stopped", "error", "answer"}} for as many puzzles as there was time for."""
    timing = {}
    try:
        _, output = run_own({**files, "timer_main.py": TIMER, "timer_puzzles.json": json.dumps(puzzles)},
                            "timer_main.py", TIMER_SECONDS)
        for line in output.splitlines():
            try:
                row = json.loads(line)
                timing[row["id"]] = {"seconds": float(row["seconds"]), "stopped": bool(row["stopped"]),
                                     "error": str(row["error"]), "answer": row.get("answer")}
            except (ValueError, KeyError, TypeError):
                continue
    except Exception:
        traceback.print_exc()  # timings are only an extra
    return timing


def run_probe(files, probe, practice, attempt, attempts):
    """Run a probe next to these solver files. attempt is the one whose results it gets, or None."""
    try:
        results = list(attempt["results"].values()) if attempt else []
        history = [{"attempt": n, "score": a["score"], "results": list(a["results"].values())}
                   for n, a in enumerate(attempts, 1)]
        code, output = run_own({**files, "probe.py": probe, "practice.json": json.dumps(practice),
                                "results.json": json.dumps(results, default=str),
                                "history.json": json.dumps(history, default=str)}, "probe.py", PROBE_SECONDS)
    except Exception as exc:
        return f"(the probe could not be run: {exc!r})"
    output = clip(output, PROBE_CHARS)
    if code is None:
        output += "\n(the probe was stopped at its time limit)"
    return output


# ---------------------------------------------------------------- shared

def limit_child():
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (700 << 20, 700 << 20))
        resource.setrlimit(resource.RLIMIT_FSIZE, (20 << 20, 20 << 20))
    except Exception:
        pass


def run_python(texts, script, seconds):
    """Run a script in a new folder holding these texts. Returns (exit code or None if stopped, output)."""
    folder = tempfile.mkdtemp()
    try:
        for name, text in texts.items():
            with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
                f.write(text)
        path = os.path.join(folder, "output.txt")
        with open(path, "wb") as out:
            process = subprocess.Popen([sys.executable, "-u", script], cwd=folder, stdin=subprocess.DEVNULL, stdout=out,
                                       stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=limit_child)
            try:
                code = process.wait(timeout=seconds)
            except subprocess.TimeoutExpired:
                code = None
            try:
                os.killpg(process.pid, signal.SIGKILL)  # also whatever it left running
            except OSError:
                pass
            process.wait()
        with open(path, encoding="utf-8", errors="replace") as f:
            return code, f.read()
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def clip(text, size):
    if len(text) <= size:
        return text
    return text[:size // 2] + "\n[... cut ...]\n" + text[-(size // 2):]


def show(files):
    return "\n".join(f"=== FILE: {name} ===\n{text}\n{END}" for name, text in sorted(files.items()))


def parse_files(reply):
    reply = reply.replace("\r\n", "\n")
    found = re.findall(r"^=== FILE: (\S+) ===[ \t]*\n(.*?)(?:^" + END + r"|\Z)", reply, flags=re.S | re.M)
    files = {}
    for name, text in found:
        fenced = re.fullmatch(r"\s*```\w*\n(.*?)^```\s*", text, flags=re.S | re.M)
        files[name] = fenced.group(1) if fenced else text
    return files


def check(changed, names, whole):
    """What is wrong with the changed files, or with the whole program they lead to. None if nothing is."""
    if not changed:
        return "no files found in the required form"
    for name, text in changed.items():
        if not re.fullmatch(names, name):
            return f"the file name {name} is not allowed"
        try:
            compile(text, name, "exec")
        except (SyntaxError, ValueError) as exc:
            return f"{name} does not compile: {exc}"
    if len(whole) > 10:
        return "more than 10 files"
    if sum(len(text.encode("utf-8", "replace")) for text in whole.values()) > 100000:
        return "more than 100 KB in all"
    return None
