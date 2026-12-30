"""The improver.

improve() builds a solver for a world. Every reply may hold, besides the solver, notes, a probe.py and variants.
The probe is an analysis program that is run here on all the practice data, and whose output goes into the next
request. Variants are other versions of solve.py, tried with practice trials that would otherwise go unused; the best
one is kept. So each fresh session starts from what the earlier ones learned, and from measurements it could not
make itself. In the first round some practice puzzles are held back, so that the first scores also tell how well the
rules carry over to unseen puzzles; later rounds see everything. A perfect practice score does not end the job: the
calls left go to what new puzzles may still break. The last round may bring more variants, as far as trials are left,
so that one bad change does not sink the good ones sent with it.
rewrite() writes the next improver, and runs every draft against a stand-in api before trusting it.
"""

import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

LEVELS = 5  # practice puzzles come in this many levels, in turn
SHOWN_CHARS = 90000  # room for practice puzzles in the request
FAILED_CHARS = 24000  # room for failed puzzles in the feedback
HISTORY_CHARS = 24000  # room for what rounds before the last one learned
PERFECT = 0.9999
PROBE = "probe.py"
PROBE_SECONDS = 120
PROBE_CHARS = 16000
PRINTED = "WHAT IT PRINTED:\n"
VARIANTS = ("solve_b.py", "solve_c.py", "solve_d.py", "solve_e.py")
USUAL_VARIANTS = 2  # in every round but the last, which may use all the trials that are left
LOCAL_SECONDS = 45  # for timing one draft here
WORK_SECONDS = 540  # for all timing and probing of one job; the improver itself gets 600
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
- First work out the exact rules of the world. Check every rule you believe in by hand against several of the
  examples, the hard ones included, before you build on it. The description may leave things out; the examples
  do not lie.
- Only new puzzles count. Never store practice answers or special-case practice puzzles; find the general rule.
- New puzzles will hold values, sizes and combinations of rules that no practice puzzle shows, so solvers tend to
  do clearly worse on them than in practice. Handle every case the description allows, and where the examples leave
  a rule open, take the simplest reading that fits them all. A rule that rests on one or two examples, or a constant
  tuned until a puzzle passes, is a guess: look for the plain mechanism that explains it along with the rest.
- Prefer an exact method. Where search is needed, make it an anytime search that keeps its best answer so far
  and returns by about 1.5 seconds. Wrap risky parts so that some valid answer always comes back.
- Scores between 0 and 1 mean that partly right answers earn something. Where the full answer is out of reach,
  return the one that should earn the most.

Notes: begin your reply with short notes, before the first file. You will not remember this session; the
notes are handed to the next one. Say which rules you confirmed and on how many examples, which ideas you ruled
out, what is still uncertain, and what to try next.

Probe: you may also send a file named {PROBE}. It is not part of the solver. It is run once, after your draft
has been tried, for up to {PROBE_SECONDS} seconds of real time on 2 cores with 700 MB of memory, and what it prints
(up to {PROBE_CHARS} characters) is shown to the next session. In its working directory are your solver's files, to
import, practice.json (all practice puzzles, a list of {{"id", "puzzle", "answer"}}), results.json
({{id: {{"submitted", "score"}}}} for your draft) and scored.json (a list of {{"id", "submitted", "score"}} with every
different answer that any version so far has given). Use it for what you cannot do by hand: test competing hypotheses
on all the data, compare variants or settings, find where an intermediate step goes wrong. If the scoring rule can be
rebuilt, write it down as code, check it against scored.json, and use it to measure alternatives. Once the rules are
mostly known, it can also make fresh puzzles like the hardest ones, and look for crashes, slow cases, and cases where
the solver disagrees with a simpler, slower method. Print compact conclusions with a few telling cases, the most
important first, and guard each part so that one error does not lose the rest.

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

Calls are the scarce resource, so ask what each one learns and passes on. A crash loses everything: keep what
works, prefer a few sound changes to many clever ones, and trace the new code by hand before you answer.

{FORM}
"""


# ---------------------------------------------------------------- building a solver

def improve(files, world, practice, api):
    state = {"best": dict(files), "score": -1.0, "results": {}, "worked": 0.0, "answers": []}
    try:
        build(files, world, practice, api, state)
    except Exception as exc:  # whatever happens, hand over the best solver so far
        print(f"improve stopped early: {exc!r}")
    return state["best"]


def build(files, world, practice, api, state):
    rounds = api.calls_left
    size = min(len(practice), api.trials_left // max(1, rounds))
    tried = practice[:max(1, size)]
    ids = [p["id"] for p in tried]
    request, shown = build_request(files, world, practice)
    held = hold_back(ids, rounds)
    first_request, first_shown = build_request(files, world, practice, held) if held else (request, shown)
    standing = note = probed = carried = ""
    best_scores = {}
    ever = {}  # the best score any version got on each puzzle
    history = []  # one entry per round; the last one is told in full elsewhere in the request
    for number in range(1, rounds + 1):
        if api.calls_left <= 0 or api.trials_left < len(ids):
            break
        spare = spare_variants(api, len(ids))
        perfect = state["score"] > PERFECT
        reply = ask(api, (first_request if number == 1 else request) + recall(history[:-1]) + standing
                    + overview(ever, best_scores) + carried + note + probed
                    + closing(api.calls_left, spare, perfect))
        last = api.calls_left <= 0
        # a stray file with another kind of name must not spoil the whole reply
        changed = {name: text for name, text in parse_files(reply).items() if re.fullmatch(r"\w+\.py", name)}
        probe = changed.pop(PROBE, None)
        if perfect and reply and not changed and not probe:
            break  # the review found nothing to change
        variants = take_variants(changed)
        changed = rescue(changed, variants)
        notes = clip(re.split(r"^=== FILE: ", reply, maxsplit=1, flags=re.M)[0].strip(), 8000)
        problem = check(changed) or too_big({**state["best"], **changed})
        if problem:
            if probe and not changed:
                note = f"\n\nTHE LAST REPLY held only a probe and no solver files. Its notes:\n{notes}"
            else:
                note = f"\n\nTHE LAST REPLY was unusable: {problem}\nIts notes:\n{notes}"
            if changed:
                note += "\nIts files, to be repaired:\n" + clip(show(changed), 50000)
            probed = ""
            if probe and not last:
                probed = work(state, PROBE_SECONDS, probe_report, probe, state["best"], practice, state["results"],
                              state["answers"], "the best draft so far")
            history.append(remember(number, "no usable solver", notes, probed))
            continue

        # try the solver, then its variants as far as the trials go
        attempts = [attempt("solve.py", changed, state["best"], ids, api)]
        for name, text in list(variants.items())[:spare]:
            if api.trials_left < len(ids):
                break
            if check({name: text}) is None:
                attempts.append(attempt(name, {**changed, "solve.py": text}, state["best"], ids, api))
        chosen = max(attempts, key=lambda a: a["score"])  # the first of equals
        draft, report, scores, score = chosen["draft"], chosen["report"], chosen["scores"], chosen["score"]
        rivals = compare(chosen, attempts)
        results = {r["id"]: r for r in report["results"]}
        for a in attempts:
            for i, s in a["scores"].items():
                ever[i] = max(s, ever.get(i, 0))
            for r in a["report"]["results"]:
                entry = {"id": r["id"], "submitted": r["submitted"], "score": r["score"]}
                if entry not in state["answers"]:
                    state["answers"].append(entry)
        if number == 1:
            carried = carry_over(scores, first_shown)

        if score >= state["score"]:
            state["best"], state["score"], state["results"] = draft, score, results
            best_scores = scores
            if last:
                break
            standing = (describe(draft, report, tried, scores, shown, notes) + rivals
                        + work(state, LOCAL_SECONDS, local_report, draft, tried, score))
            note, which = "", "the best draft so far"
            outcome = f"scored {score:.3f}, the best until then"
        else:
            if last:
                break
            better = [i for i in ids if scores[i] > best_scores.get(i, 0)]
            worse = [i for i in ids if scores[i] < best_scores.get(i, 0)]
            note = (f"\n\nTHE LAST ATTEMPT to better that draft scored {score:.3f} and was dropped. "
                    f"First error: {clip(str(report['error']), 3000)}\n"
                    f"It did better on {better} and worse on {worse}.\n"
                    f"Its notes:\n{notes}\nThe files it changed, in case parts are worth merging:\n"
                    + clip(show(chosen["changed"]), 40000) + rivals)
            which = "the last attempt, which was dropped"
            outcome = f"scored {score:.3f} and was dropped"
        probed = ""
        if probe:
            probed = work(state, PROBE_SECONDS, probe_report, probe, draft, practice, results, state["answers"], which)
        history.append(remember(number, outcome, notes, probed))


def ask(api, prompt):
    """Ask once. A call that fails counts as an empty reply."""
    try:
        return api.ask(prompt) or ""
    except Exception as exc:
        print(f"a call failed: {exc!r}")
        return ""


def hold_back(ids, rounds):
    """The puzzles the first round is not shown: about a quarter, the same number from every level."""
    if rounds < 2 or len(ids) < 4 * LEVELS:
        return set()
    count = max(LEVELS, len(ids) // 4 // LEVELS * LEVELS)
    return set(ids[-count:])


def carry_over(scores, seen):
    """Compare the first draft's scores on puzzles its author was shown and on puzzles held back from it."""
    old = [s for i, s in scores.items() if i in seen]
    new = [s for i, s in scores.items() if i not in seen]
    if not old or not new:
        return ""
    return (f"\n\nHOW RULES CARRY OVER: the author of round 1 was shown only part of the practice puzzles. That solver "
            f"scored {sum(old) / len(old):.3f} on {len(old)} puzzles its author saw and {sum(new) / len(new):.3f} on "
            f"{len(new)} it did not see. The second number is the honest one for new puzzles, though rough. If it is "
            "clearly lower, some rules were fitted too closely to the examples or cases were missed: look for those.")


def overview(ever, best_scores):
    """Tell which puzzles no version solved, and which ones the best draft lost."""
    if not ever:
        return ""
    never = [i for i, s in ever.items() if s < PERFECT]
    lost = [i for i, s in ever.items() if s > best_scores.get(i, 0) + 1e-9]
    text = ""
    if never:
        text += (f"\n\nNO VERSION SO FAR got full score on {never}. What these have in common may point to a rule that "
                 "is still missing or wrong.")
    if lost:
        text += f"\n\nSOME OTHER VERSION did better than the best draft on {lost}, so these are within reach."
    return text


def attempt(name, changed, base, ids, api):
    """Try one version of the solver on the practice puzzles."""
    draft = {**base, **changed}
    try:
        report = api.try_out(draft, ids)
    except Exception as exc:
        report = {"results": [], "error": f"the try-out failed: {exc!r}", "log": ""}
    found = {r["id"]: r["score"] or 0 for r in report["results"]}
    scores = {i: found.get(i, 0) for i in ids}
    return {"name": name, "changed": changed, "draft": draft, "report": report, "scores": scores,
            "score": sum(scores.values()) / len(ids)}


def spare_variants(api, size):
    """How many variants the next reply may bring, keeping enough trials for the rounds after it."""
    later = api.calls_left - 1
    if later > 0:
        most, reserve = USUAL_VARIANTS, later + USUAL_VARIANTS  # variants help most in the last round
    else:
        most, reserve = len(VARIANTS), 0
    return max(0, min(most, api.trials_left // size - 1 - reserve))


def take_variants(changed):
    """Take the variants of solve.py out of the changed files."""
    variants = {}
    for name in VARIANTS:
        used = re.compile(r"\b(?:import|from)\s+" + name[:-3] + r"\b")
        if name in changed and not any(used.search(t) for n, t in changed.items() if n != name):
            variants[name] = changed.pop(name)
    if variants and not changed:  # only variants came: the first one is the solver
        changed["solve.py"] = variants.pop(next(iter(variants)))
    return variants


def rescue(changed, variants):
    """If solve.py is broken but one of its variants is sound, let the variant take its place."""
    if "solve.py" not in changed or check(changed) is None:
        return changed
    for name in list(variants):
        repaired = {**changed, "solve.py": variants[name]}
        if check(repaired) is None:
            del variants[name]
            return repaired
    return changed


def compare(chosen, attempts):
    """Tell how the versions sent in one reply did against each other."""
    if len(attempts) < 2:
        return ""
    parts = ["\n\nVERSIONS sent together in that reply: "
             + ", ".join(f"{a['name']} scored {a['score']:.3f}" for a in attempts)
             + f". {chosen['name']} was the best and is the solve.py shown above. Where versions win on different "
               "puzzles, look for the rule that explains both. The others:"]
    for a in attempts:
        if a is chosen:
            continue
        better = [i for i, s in a["scores"].items() if s > chosen["scores"][i]]
        worse = [i for i, s in a["scores"].items() if s < chosen["scores"][i]]
        parts.append(f"{a['name']} did better on {better} and worse on {worse}. "
                     f"First error: {clip(str(a['report']['error']), 1000)}\n"
                     f"Its source:\n{clip(a['draft'].get('solve.py', ''), 8000)}")
    return "\n".join(parts)


def remember(number, outcome, notes, probed):
    text = f"--- Round {number}: {outcome}. Notes:\n{clip(notes, 4000)}"
    if PRINTED in probed:
        text += "\nIts probe printed:\n" + clip(probed.rsplit(PRINTED, 1)[1], 5000)
    return text


def recall(history):
    if not history:
        return ""
    return ("\n\nEARLIER ROUNDS, oldest first. Later findings may have overturned these:\n"
            + clip("\n".join(history), HISTORY_CHARS))


def work(state, seconds, task, *args):
    """Do a task that takes about that long at most, unless the time for such work has run out."""
    if state["worked"] + seconds > WORK_SECONDS:
        return ""
    start = time.monotonic()
    try:
        return task(*args)
    except Exception as exc:
        print(f"{task.__name__} failed: {exc!r}")
        return ""
    finally:
        state["worked"] += time.monotonic() - start


def closing(calls, spare, perfect):
    if calls == 1:
        text = (f"\n\nThis is the last round: send no {PROBE}. Send the solver you trust most to do well on new "
                "puzzles; it replaces the best draft only if it scores at least as well on the practice puzzles. "
                "Nobody can repair it after you, so keep what works, trace your changes by hand on a few puzzles, and "
                "also cover the cases that the description allows and practice does not show.")
    else:
        text = (f"\n\nAfter this reply, {calls - 1} more round(s) follow. Send the best solver you can now, and a "
                f"{PROBE} that will tell the next session what it most needs to know. If small repairs have stopped "
                "paying, question the assumed rules or the method itself.")
    if perfect:
        text += ("\n\nThe best draft already has full score on the practice puzzles, so all that is left to gain is on "
                 "new ones. Review it for that: cases the description allows but practice does not show, guesses that "
                 "merely fit the examples, crashes, and hard puzzles that could take too long. Change only what you "
                 "are sure makes it sounder, and keep the rest as it is. If nothing needs changing, reply with a "
                 "short note and no files.")
    if spare > 0:
        names = ", ".join(VARIANTS[:spare])
        text += (f"\n\nVariants: besides solve.py you may send up to {spare} more: {names}. Each is a full replacement "
                 "for solve.py that "
                 "also defines solve(puzzle). All are tried on the practice puzzles, and the best takes the place of "
                 "solve.py; among equals solve.py wins, so put the reading you find most plausible there. "
                 "The trials for them are set aside and cost nothing, so whenever a rule, a method or a "
                 "setting is in doubt, send the other likely choice as a variant instead of only guessing. "
                 "Keep them short by putting shared code in a module of another name that each of "
                 "them imports; they must not import solve or one another.")
        if calls == 1 and not perfect:
            text += (" One bad change can sink the good ones sent with it, and then all of them are lost. So let one "
                     "variant hold only the repairs you are surest of, and let the others differ in which of the "
                     "doubtful changes they include.")
    return text


def build_request(files, world, practice, held=()):
    """The part of the request that stays the same, and the ids of the puzzles it shows."""
    open_ones = [p for p in practice if p["id"] not in held]
    texts, room = [], SHOWN_CHARS
    for n, p in enumerate(open_ones):
        text = clip(show_puzzle(p), 12000)
        if n >= LEVELS and len(text) > room:
            break
        texts.append(text)
        room -= len(text)
    heading = (f"\nPRACTICE PUZZLES, {len(texts)} of {len(practice)}. "
               "They come in five levels of difficulty, in turn.")
    if held:
        heading += (" Some are held back from you in this round. Your solver is tried on them too, which shows how "
                    "well your rules carry over to puzzles you have not seen.")
    parts = [SOLVER, "\nTHE WORLD\n" + world, "\nTHE FILES AT THE START", show(files), heading] + texts
    return "\n".join(parts), {p["id"] for p in open_ones[:len(texts)]}


def show_puzzle(p):
    return f"--- {p['id']}\npuzzle: {json.dumps(p['puzzle'])}\nanswer: {json.dumps(p['answer'])}"


def describe(draft, report, tried, scores, shown, notes):
    mean = sum(scores.values()) / len(scores)
    parts = [f"\n\nTHE BEST DRAFT SO FAR scored {mean:.3f} out of 1 on {len(tried)} practice puzzles. "
             "Write a better version of it. The draft:", show(draft), f"Notes of its author:\n{notes}"]
    if report["error"]:
        parts.append(f"First error: {clip(str(report['error']), 3000)}")
    if report["log"]:
        parts.append(f"It printed: {clip(str(report['log']), 3000)}")
    levels = []
    for level in range(LEVELS):
        own = [scores[p["id"]] for p in tried[level::LEVELS]]
        if own:
            levels.append(f"{sum(own) / len(own):.2f}")
    parts.append("Mean score per level, easiest first: " + ", ".join(levels))
    parts.append("Score per puzzle: " + json.dumps({i: round(s, 2) for i, s in scores.items()}))
    submitted = {r["id"]: r["submitted"] for r in report["results"]}
    failed = [(n % LEVELS, n, p) for n, p in enumerate(tried) if scores[p["id"]] < 1]
    room = FAILED_CHARS
    if failed:
        parts.append("Puzzles without full score, the easiest first:")
    for _, _, p in sorted(failed, key=lambda f: f[:2]):
        if p["id"] in shown:
            text = f"--- {p['id']} (shown above)\nanswer: {clip(json.dumps(p['answer']), 2000)}"
        else:
            text = clip(show_puzzle(p), 6000)
        text += (f"\nthe draft said, for a score of {scores[p['id']]:.2f}: "
                 f"{clip(json.dumps(submitted.get(p['id'])), 2000)}")
        if len(text) > room:
            continue  # a shorter one may still fit
        room -= len(text)
        parts.append(text)
    return "\n".join(parts)


# ---------------------------------------------------------------- running things here

LIMIT = """\
import resource as _r
def _limit(kind, most):
    try:
        _r.setrlimit(kind, (most, most))
    except (ValueError, OSError):
        pass
_limit(_r.RLIMIT_AS, %d << 20)
_limit(_r.RLIMIT_FSIZE, 1 << 25)
"""

TIMED = LIMIT % 450 + """\
_limit(_r.RLIMIT_CPU, 3)
import json, sys, time
puzzle = json.load(sys.stdin)
from solve import solve
solve(puzzle)
print("\\n@@cpu", time.process_time(), flush=True)
"""

PROBING = LIMIT % 700 + """\
import runpy
runpy.run_path("probe.py", run_name="__main__")
"""


def run(code, folder, seconds, given=""):
    """Run Python code in a folder. Returns what it printed and whether it ran out of time."""
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as source:
        source.write(given.encode())
        source.seek(0)
        # -u: what was printed before a stop must not be lost in a buffer
        process = subprocess.Popen([sys.executable, "-u", "-c", code], cwd=folder, stdin=source, stdout=out,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        late = False
        try:
            process.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            late = True
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except OSError:
            pass
        process.wait()
        out.seek(0)
        return out.read(2_000_000).decode(errors="replace"), late


def write_files(folder, files):
    for name, text in files.items():
        with open(os.path.join(folder, os.path.basename(name)), "w", encoding="utf-8") as f:
            f.write(text)


def local_report(draft, tried, score):
    """Processor time and crashes per puzzle, which try_out does not tell."""
    stop = time.monotonic() + LOCAL_SECONDS
    with tempfile.TemporaryDirectory() as folder:
        write_files(folder, draft)

        def one(p):
            if time.monotonic() > stop:
                return None
            return p["id"], *run(TIMED, folder, 6, json.dumps(p["puzzle"]))

        with ThreadPoolExecutor(2) as pool:
            runs = [r for r in pool.map(one, tried) if r]
    times, broken = {}, []
    for i, text, _ in runs:
        found = re.findall(r"^@@cpu ([\d.]+)", text, flags=re.M)
        if found:
            times[i] = round(float(found[-1]), 2)
        else:
            broken.append((i, text.strip()[-1200:] or "stopped, out of time or memory"))
    if not times and score > 0:
        return ""  # it works in the try-out, so the trouble is with this machine
    parts = [f"\n\nTIMING. {len(runs)} puzzles were run again on another machine."]
    if times:
        slow = {i: t for i, t in times.items() if t > 1.6}
        parts.append(f"Processor seconds: median {sorted(times.values())[len(times) // 2]}, "
                     f"most {max(times.values())}. Close to the limit or over it: {json.dumps(slow)}")
    if broken:
        parts.append(f"No answer on {[i for i, _ in broken]}. For example:")
        parts += [f"{i}: {text}" for i, text in broken[:3]]
    return "\n".join(parts)


def probe_report(probe, draft, practice, results, answers, which):
    with tempfile.TemporaryDirectory() as folder:
        write_files(folder, {**draft, PROBE: probe, "practice.json": json.dumps(practice),
                             "results.json": json.dumps(results), "scored.json": json.dumps(answers)})
        text, late = run(PROBING, folder, PROBE_SECONDS)
    ending = f"\n(stopped after {PROBE_SECONDS} seconds)" if late else ""
    return (f"\n\nTHE PROBE sent with the last reply, run with the files of {which}:\n{clip(probe, 12000)}\n"
            f"{PRINTED}{clip(text, PROBE_CHARS)}{ending}")


# ---------------------------------------------------------------- writing the next improver

REHEARSAL = """\
import json, sys
sys.path.insert(0, ".")
import improve
END = "=" * 3 + " END " + "=" * 3
SOLVE = "def solve(puzzle):\\n    return puzzle * %d\\n"
HEAD = "=== FILE: %s ===\\n"

class Api:
    def __init__(self, calls, trials):
        self.calls_left, self.trials_left, self.n = calls, trials, 0
    def ask(self, prompt):
        assert isinstance(prompt, str)
        if self.calls_left <= 0:
            return None
        self.calls_left -= 1
        self.n += 1
        return self.reply()
    def reply(self):
        if self.n == 2:
            return "no files here"
        reply = "Notes.\\n" + HEAD % "solve.py" + SOLVE % min(self.n, 2) + END
        if self.n == 1:
            reply += "\\n" + HEAD % "solve_b.py" + SOLVE % 0 + END
            reply += "\\n" + HEAD % "probe.py" + "print('probed')\\n" + END
        return reply
    def ask_many(self, prompts):
        return [self.ask(p) for p in prompts]
    def try_out(self, files, ids):
        ids = list(ids)
        assert len(ids) <= self.trials_left
        self.trials_left -= len(ids)
        space = {}
        exec(files["solve.py"], space)
        results = []
        for i in ids:
            n = int(i[1:])
            said = space["solve"](n)
            results.append({"id": i, "submitted": said, "score": float(said == 2 * n)})
        return {"results": results, "error": None, "log": ""}

class Easy(Api):
    def reply(self):
        if self.n > 1:
            return "Nothing to change."
        return "Notes.\\n" + HEAD % "solve.py" + SOLVE % 2 + END

practice = [{"id": "p%d" % n, "puzzle": n, "answer": 2 * n} for n in range(1, 41)]
start = {"solve.py": "def solve(puzzle):\\n    return None\\n"}
made = improve.improve(dict(start), "Double the number.", practice, Api(4, 400))
assert isinstance(made, dict) and isinstance(made.get("solve.py"), str), "improve() returned no solver"
space = {}
exec(made["solve.py"], space)
assert space["solve"](3) == 6, ("improve() did not return the best solver. The first reply held a bad one and a "
                                "probe.py, the second no files, the later ones a perfect solver")
made = improve.improve(dict(start), "Double the number.", practice, Easy(4, 400))
space = {}
exec(made["solve.py"], space)
assert space["solve"](3) == 6, ("improve() did not return the best solver. The first reply held a perfect one, "
                                "the later ones no files")
made = improve.improve(dict(start), "Double the number.", practice, Api(0, 400))
assert isinstance(made, dict) and "solve.py" in made, "improve() without replies must return the old solver"
record = {"drafts": [], "score_on_new_puzzles": 0.5, "error": None, "budget": {"calls": 4, "trials": 400}}
own = {"improve.py": open("improve.py", encoding="utf-8").read()}
kept = improve.rewrite(dict(own), record, Api(0, 0))
assert isinstance(kept, dict) and "improve.py" in kept, "rewrite() without replies must return the old files"
print("@@rehearsed")
"""


def rewrite(files, record, api):
    budget = {"calls": 4, "trials": 400, **(record.get("budget") or {})}
    request = "\n".join([IMPROVER % budget, "\nTHE PROGRAM", show(files), "\nITS LAST JOB",
                         clip(json.dumps(record), 30000)])
    good, feedback, passed = dict(files), "", 0
    for _ in range(3):
        reply = ask(api, request + feedback)
        if not reply:
            break
        changed = parse_files(reply)
        if passed and not changed:
            break  # the review found nothing to change
        draft = {**good, **changed}
        problem = check(changed) or check_improver(draft)
        if problem:
            feedback = f"\n\nYOUR LAST REPLY was unusable: {problem}"
            if changed:
                feedback += "\nIts files:\n" + show(changed)
            if passed:
                feedback += "\n\nThe version before it, which works and which your files will be added to:\n" + show(good)
            continue
        good, passed = draft, passed + 1
        if passed == 2:
            break
        feedback = ("\n\nYOUR DRAFT, which passed a short rehearsal with a stand-in api\n" + show(draft)
                    + "\nLook it over for mistakes and weak spots, and send the files that need changes, complete. "
                      "If none do, reply with a short note and no files.")
    return good


def check_improver(files):
    if any(not re.fullmatch(r"improve\w*\.py", name) for name in files):
        return 'file names must start with "improve" and end in .py'
    problem = too_big(files)
    if problem:
        return problem
    try:
        with tempfile.TemporaryDirectory() as folder:
            write_files(folder, files)
            text, late = run(REHEARSAL, folder, 100)
    except Exception as exc:
        print(f"rehearsal failed to run: {exc!r}")
        return None
    if "@@rehearsed" in text:
        return None
    return "a rehearsal with a stand-in api " + ("took too long" if late else "failed") + ":\n" + text[-3000:]


# ---------------------------------------------------------------- text

def clip(text, room):
    if len(text) <= room:
        return text
    half = room // 2
    return f"{text[:half]}\n[... {len(text) - 2 * half} characters left out ...]\n{text[-half:]}"


def show(files):
    return "\n".join(f"=== FILE: {name} ===\n{text}\n{END}" for name, text in sorted(files.items()))


def parse_files(reply):
    found = {}
    pattern = r"^=== FILE: (\S+) ===[ \t]*\n(.*?)(?:^" + END + r"|\Z)"
    for name, text in re.findall(pattern, reply.replace("\r\n", "\n"), flags=re.S | re.M):
        fenced = re.fullmatch(r"\s*```\w*\n(.*?)\n?```\s*", text, flags=re.S)
        found[name] = fenced.group(1) + "\n" if fenced else text
    return found


def too_big(files):
    if len(files) > 10 or sum(len(t.encode(errors="replace")) for t in files.values()) > 100_000:
        return "more than 10 files or 100 KB in all"
    return None


def check(changed):
    if not changed:
        return "no files found in the required form"
    for name, text in changed.items():
        if not re.fullmatch(r"\w+\.py", name):
            return f"{name} is not an allowed file name"
        try:
            compile(text, name, "exec")
        except (SyntaxError, ValueError) as exc:
            return f"{name} does not compile: {exc}"
    return None
