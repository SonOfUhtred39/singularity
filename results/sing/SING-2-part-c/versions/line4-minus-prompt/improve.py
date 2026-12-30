"""The improver."""

import json
import re

from improve_tools import dry_run, run_notes, run_probe
SHOWN_CHARS = 90_000  # practice puzzles printed in a request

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


PROBE = """
You may also send a file probe.py. It is not part of the
solver. It is run once, for at most 60 seconds, in a folder with your solver files and practice.json, the full list
of {"id", "puzzle", "answer"}. What it prints (keep it under 12000 characters) is shown to whoever writes the next
version.
"""

VARIANTS = f"""
You may also send up to {MAX_VARIANTS} files
variant_1.py, variant_2.py, ... Each is tried in place of solve.py, next to your other files, and scored on the
practice puzzles; the best version is kept. A variant must define solve(puzzle) and must not import solve.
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

SHOWN = 10  # practice puzzles printed in the request


FAILED = 4  # failed ones printed with the best draft


SOLVER_FORM = f"""\
Reply with every file you want to change or add, complete, in exactly this form and nothing after it:
{MARK} FILE: name.py {MARK}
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

{SOLVER_FORM}
"""


def build_request(files, world, practice, limit=None):
    parts = [SOLVER, "\nTHE WORLD\n" + world, "\nTHE FILES AT THE START", show(files),
             f"\nPRACTICE PUZZLES, {min(SHOWN, len(practice))} of {len(practice)}. They come in five levels of difficulty, in turn."]
    if limit is not None:
        texts, used = [], 0
        for n, p in enumerate(practice[:SHOWN]):
            text = show_puzzle(p)
            if n >= 5 and used + len(text) > limit:
                break
            texts.append(text)
            used += len(text)
        parts[-1] = parts[-1].replace(f", {min(SHOWN, len(practice))} of", f", {len(texts)} of")
        return "\n".join(parts + texts)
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
    best = {"files": files, "score": -1.0, "scores": {}, "report": None}
    try:
        rounds = max(1, api.calls_left)
        tested = practice[:max(1, min(len(practice), api.trials_left // rounds))]
        note, first = "", True
        findings = []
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
                request = build_request(files, world, practice, SHOWN_CHARS // 2 if brief else None)
                if best["report"]:
                    if plain:
                        request += (f"\n\nTHE BEST DRAFT SO FAR scored {best['score']:.2f} out of 1. Write a better "
                                    "version of it. The draft:\n" + show(best["files"]))
                    else:
                        request += standing(best, tested)
                request += "".join(findings[-1:] if brief else findings) + note
                if brief:
                    request += "\n\nAn earlier request got no reply. Be economical, and be sure to send the files."
                if api.calls_left > count:
                    request += "\n" + PROBE
                if not perfect and api.trials_left >= len(tested) * (api.calls_left + 1):
                    request += "\n" + VARIANTS
                prompts = [request for n in range(count)]
                asked = True
                replies = api.ask_many(prompts) if count > 1 else [api.ask(prompts[0])]
                replies = list(replies or [])
                brief = not any(replies)
                if brief:  # nobody has answered these notes yet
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
                        findings.append("\n\nprobe.py printed:\n" + run_probe(draft, probe, practice))
                        reviewed = False  # its output deserves another look
                    problem = None
                    if changed or not variants:
                        problem = check(changed) or check_solver(draft)
                    tried = []
                    if problem:
                        note = f"\n\nYour last reply was unusable: {problem}"
                        if check(changed):
                            continue
                    elif changed:
                        if api.trials_left < len(tested):
                            break
                        attempt = evaluate(draft, tested, api)
                        tried.append(attempt)
                        best = place(attempt, best, repairing)
                    for name, source in variants:
                        # Keep enough practice runs for every reply that is still to come.
                        if api.trials_left < len(tested) * (1 + waiting + api.calls_left):
                            break
                        version = {**draft, "solve.py": source}
                        problem = check({name: source}) or check_solver(version)
                        if problem:
                            continue
                        attempt = evaluate(version, tested, api)
                        tried.append(attempt)
                        best = place(attempt, best)
                    if tried:
                        top = max(tried, key=lambda a: a["score"])
                        score, report = top["score"], top["report"]
                        note = "" if any(a is best for a in tried) else f"\n\nYour last attempt at a better version scored {score:.2f} and was dropped. First error: {report['error']}"
            except Exception as exc:  # lose this round, not the calls that remain
                print(f"a round of improve() stopped early: {exc!r}")
                plain = plain or not asked
    except Exception as exc:  # whatever happens, hand in the best solver so far
        print(f"improve() stopped early: {exc!r}")
    return best["files"]


def place(attempt, best, repaired=False):
    """Returns the new best draft. A repaired version of the best draft wins a tie."""
    gain = attempt["score"] - best["score"]
    if gain > 1e-9:
        return attempt
    if repaired and gain > -1e-9:
        return attempt
    return best


def evaluate(draft, tested, api):
    report = api.try_out(draft, [p["id"] for p in tested])
    scores = {r["id"]: r["score"] or 0 for r in report["results"]}
    return {"files": draft, "score": sum(scores.values()) / len(tested), "scores": scores, "report": report}


def standing(best, tested):
    report, scores = best["report"], best["scores"]
    results = {r["id"]: r for r in report["results"]}
    parts = [describe(best["files"], report, tested, best["score"])]
    failed = [(n // 5, n % 5, p) for n, p in enumerate(tested) if scores.get(p["id"], 0) < SOLVED]
    failed = [p for _, _, p in sorted(failed, key=lambda f: f[:2])]  # some of every level
    silent = [p for p in failed if results.get(p["id"], {}).get("submitted") is None]
    silent_ids = {p["id"] for p in silent}
    wrong = [p for p in failed if p["id"] not in silent_ids]
    solved = [p for p in tested[4::5] + tested[3::5] if scores.get(p["id"], 0) >= SOLVED]
    again = run_notes(best["files"], silent[:6] + wrong[:8] + solved[:4])
    if again:
        parts.append("RUN AGAIN one at a time:")
        parts.extend(again)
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


def show(files):
    return "\n".join(f"{MARK} FILE: {name} {MARK}\n{text}\n{END}" for name, text in sorted(files.items()))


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
