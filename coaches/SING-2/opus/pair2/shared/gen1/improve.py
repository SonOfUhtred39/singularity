"""An improver of programs.

improve() builds a solver for a world: two independent drafts, then refinements of the best one, each informed by
scores, failures, earlier attempts and the output of an optional probe script that the model writes for itself.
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
import traceback

SHOWN = 30  # at most this many practice puzzles printed in the request
SHOWN_CHARS = 60000  # and at most about this many characters of them
FAILED = 10  # failed ones detailed with the best draft
FAILED_CHARS = 30000
OTHER_CHARS = 40000  # largest second draft printed for its ideas
PROBE_SECONDS = 60
PROBE_CHARS = 8000
REHEARSING = "IMPROVER_REHEARSAL"  # set in the environment during a rehearsal, where errors must not be hidden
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
- First work out the exact rules. The description may be incomplete or leave details open: check your reading
  by hand against several practice answers, and let the answers decide where they disagree with it.
- Only new puzzles count. Never store practice answers or tune to single puzzles; find the general rule.
- Prefer an exact method. Where it may be too slow, search with a deadline around 1.5 seconds, always holding
  the best valid answer so far, and return that. Catch exceptions and return a well-formed fallback answer.
- If the program can check its own answer against the rules, let it do so before returning.

{FORM}
"""

PROBE = f"""
You may also add a file named probe.py. It is not part of the solver, and does not replace it: always send the
solver too. It is run once, in a folder with your solver files and practice.json (the list of ALL practice
puzzles, each {{"id", "puzzle", "answer"}}), for at most {PROBE_SECONDS} seconds, and what it prints (up to {PROBE_CHARS}
characters) is shown in the next request, to whoever improves this solver. Use it to test guesses about the
rules on all the data, to compare variants, or to measure time. Print short, labelled findings.
"""

ANGLES = [
    "\n\nPut most of your effort into getting every rule exactly right, including those only the examples reveal.",
    "\n\nPut most of your effort into a method strong and fast enough for the hardest level, once the rules are clear.",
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


# ---------------------------------------------------------------- improve

def improve(files, world, practice, api):
    if not practice:
        return files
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
    size = min(len(practice), max(1, api.trials_left // max(1, api.calls_left)))
    tested = practice[:size]
    shown = pick_shown(practice)
    shown_ids = {p["id"] for p in shown}
    request = build_request(files, world, practice, shown)
    note = ""

    prompts = [request + (PROBE if api.calls_left > 2 else "") + angle for angle in ANGLES[:max(1, api.calls_left - 1)]]
    for reply in api.ask_many(prompts) or []:
        note = take(reply, files, tested, practice, api, attempts) or note

    while api.calls_left > 0 and api.trials_left >= size:
        best = best_of(attempts)
        if best and best["score"] > 0.9999:
            break
        prompt = request + (PROBE if api.calls_left > 1 else "")
        if best:
            prompt += describe(best, attempts, tested, shown_ids)
        prompt += note
        if api.calls_left == 1:
            prompt += "\n\nThis is the last round: nobody will correct your version, so check it with care."
        note = take(api.ask(prompt), best["files"] if best else files, tested, practice, api, attempts)


def take(reply, base, tested, practice, api, attempts):
    """Try the solver in a reply and add it to the attempts. Returns a note on what was wrong with the reply, or ""."""
    changed = parse_files(reply or "")
    probe = changed.pop("probe.py", None)
    draft = {**base, **changed}
    problem = check(changed, r"[A-Za-z0-9_]+\.py", draft)
    if problem:
        note = f"\n\nAn earlier reply was unusable: {problem}"
        if changed and not attempts and sum(map(len, changed.values())) < OTHER_CHARS:
            note += "\nIts files were:\n" + show(changed)
        return note
    if api.trials_left < len(tested):
        return ""
    try:
        report = api.try_out(draft, [p["id"] for p in tested])
    except Exception as exc:
        return f"\n\nAn earlier reply could not be tried out: {exc!r}"
    results = {r["id"]: r for r in report.get("results") or []}
    scores = {p["id"]: (results.get(p["id"]) or {}).get("score") or 0.0 for p in tested}
    attempts.append({
        "files": draft,
        "results": results,
        "scores": scores,
        "score": sum(scores.values()) / len(tested),
        "error": report.get("error"),
        "log": report.get("log"),
        "probe": run_probe(draft, probe, practice) if probe and api.calls_left > 0 else "",
    })
    return ""


def best_of(attempts):
    return max(attempts, key=lambda a: a["score"], default=None)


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
    return "\n".join(parts)


def show_puzzle(p):
    return f"--- {p['id']}\npuzzle: {json.dumps(p['puzzle'])}\nanswer: {json.dumps(p['answer'])}"


def level_scores(attempt, tested):
    levels = {}
    for n, p in enumerate(tested):
        levels.setdefault(n % 5 + 1, []).append(attempt["scores"][p["id"]])
    return ", ".join(f"level {k}: {sum(v) / len(v):.2f}" for k, v in sorted(levels.items()))


def describe(best, attempts, tested, shown_ids):
    parts = [f"\n\nTHE BEST DRAFT SO FAR scored {best['score']:.3f} out of 1 on {len(tested)} practice puzzles "
             f"({level_scores(best, tested)}).", show(best["files"])]
    if best["error"]:
        parts.append(f"First error: {clip(str(best['error']), 3000)}")
    if best["log"]:
        parts.append(f"It printed: {clip(str(best['log']), 3000)}")
    parts.append("Score per puzzle: " + json.dumps({i: round(s, 2) for i, s in best["scores"].items()}))

    # Failures from every level: first the first failure of each level, then the second of each, and so on.
    seen, failed = {}, []
    for n, p in enumerate(tested):
        if best["scores"][p["id"]] < 0.9999:
            level = n % 5
            seen[level] = seen.get(level, 0) + 1
            failed.append((seen[level], level, n, p))
    failed.sort(key=lambda f: f[:3])
    if failed:
        parts.append(f"\nIt lost points on {len(failed)} puzzles. Some of them (null means a crash, a timeout or no answer):")
    used = 0
    for _, _, _, p in failed[:FAILED]:
        said = json.dumps((best["results"].get(p["id"]) or {}).get("submitted"), default=str)
        text = f"--- {p['id']} (printed above)" if p["id"] in shown_ids else show_puzzle(p)
        text += f"\nthe draft said: {clip(said, 3000)}\nscore: {best['scores'][p['id']]:.2f}"
        used += len(text)
        if used > FAILED_CHARS and used > len(text):
            break
        parts.append(text)

    others = [(n, a) for n, a in enumerate(attempts, 1) if a is not best]
    for n, a in others:
        better = [i for i, s in a["scores"].items() if s > best["scores"][i] + 1e-9]
        worse = [i for i, s in a["scores"].items() if s < best["scores"][i] - 1e-9]
        parts.append(f"\nAttempt {n} scored {a['score']:.3f} ({level_scores(a, tested)}) and is not the best draft. "
                     f"Better than the best draft on: {', '.join(map(str, better)) or 'none'}. "
                     f"Worse on: {', '.join(map(str, worse)) or 'none'}. First error: {clip(str(a['error']), 1000)}")

    def gain(a):
        return sum(max(0.0, s - best["scores"][i]) for i, s in a["scores"].items())

    helpful = max((a for _, a in others), key=gain, default=None)
    if helpful and gain(helpful) > 0:
        source = "\n".join(f"##### {name}\n{text}" for name, text in sorted(helpful["files"].items()))
        if len(source) <= OTHER_CHARS:
            parts.append("\nThe source of the other attempt that did better on some puzzles, for its ideas only:\n" + source)
    for n, a in enumerate(attempts, 1):
        if a["probe"]:
            whose = "the best draft" if a is best else f"attempt {n}"
            parts.append(f"\nOUTPUT OF THE PROBE written with {whose}:\n{a['probe']}")

    parts.append(
        "\nWrite a better version of the best draft. First find out why it loses points: a misread rule, a wrong "
        "answer format, a bug, or too weak or slow a search. Work through a failed puzzle by hand to be sure. Fix the "
        "causes that will matter most on new puzzles, and keep what works. If its approach has reached its limit, "
        "replace it with a stronger one.")
    return "\n".join(parts)


# ---------------------------------------------------------------- rewrite

def rewrite(files, record, api):
    request = "\n".join([IMPROVER % record["budget"], "\nTHE PROGRAM", show(files), "\nITS LAST JOB", json.dumps(record)])
    accepted, feedback = None, ""
    for _ in range(3):
        if api.calls_left <= 0:
            break
        changed = parse_files(api.ask(request + feedback) or "")
        base = accepted or files
        draft = {**base, **changed}
        problem = check(changed, r"improve\w*\.py", draft) or rehearse(draft)
        if problem is None:
            accepted = draft
            feedback = ("\n\nYOUR DRAFT\n" + show(draft) + "\nIt ran without errors in a rehearsal with a fake api. Look it "
                        "over for mistakes and weak spots, and write the final version.")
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
    def __init__(self, reply):
        self.reply, self.calls_left, self.trials_left = reply, 4, 400

    def ask(self, prompt):
        assert isinstance(prompt, str), "the prompt must be a string"
        if self.calls_left <= 0:
            return None
        self.calls_left -= 1
        return self.reply

    def ask_many(self, prompts):
        return [self.ask(p) for p in prompts]

    def try_out(self, files, ids):
        ids = list(ids)
        assert len(ids) <= self.trials_left, "tried out more puzzles than the budget allows"
        self.trials_left -= len(ids)
        results = [{"id": i, "submitted": None if n % 3 == 0 else [n], "score": n % 3 / 2} for n, i in enumerate(ids)]
        return {"results": results, "error": "an example error", "log": "an example log"}


def good(out, name):
    assert isinstance(out, dict) and name in out, "the result must be a dict with " + name
    assert all(isinstance(v, str) for v in out.values()), "sources must be strings"


practice = [{"id": f"p{n}", "puzzle": {"n": n}, "answer": [n]} for n in range(40)]
for reply in (data["solver"], "no files here", None):
    good(improve.improve({"solve.py": "def solve(puzzle):\n    return None\n"}, "A world.", practice, Api(reply)), "solve.py")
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
    data = {"files": files, "improver": show({"improve.py": TINY}),
            "solver": show({"solve.py": "def solve(puzzle):\n    return [1]\n",
                            "probe.py": "print('an example finding')\n"})}
    try:
        code, output = run_python({**files, "rehearsal_driver.py": DRIVER, "rehearsal.json": json.dumps(data)},
                                  "rehearsal_driver.py", 100)
    except Exception:
        return None  # the rehearsal itself is not possible here, which says nothing about the draft
    if code == 0 and "REHEARSAL PASSED" in output:
        return None
    reason = "it took too long" if code is None else "it failed"
    return f"in a rehearsal with a fake api {reason}:\n{clip(output, 4000)}"


# ---------------------------------------------------------------- shared

def run_probe(files, probe, practice):
    try:
        code, output = run_python({**files, "probe.py": probe, "practice.json": json.dumps(practice)},
                                  "probe.py", PROBE_SECONDS)
    except Exception as exc:
        return f"(the probe could not be run: {exc!r})"
    output = clip(output, PROBE_CHARS)
    if code is None:
        output += f"\n(stopped after {PROBE_SECONDS} seconds)"
    return output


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
