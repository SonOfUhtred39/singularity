"""The improver.

improve() builds a solver for a world. Every reply may hold, besides the solver, notes, a probe.py and alternatives
to solve.py. The probe is an analysis program that is run here on all the practice data, and whose output goes into
the next request. It may also leave tuned solver files behind, which are tried out and kept if they score better, so
that even the last reply can still learn from the data; the last probe gets all the working time that is left. The
alternatives are tried out next to solve.py, and the best of them is kept. So each fresh session starts from what the
earlier ones learned, and from measurements it could not make itself, among them a tally of which puzzles any version
ever solved. The try-outs are shared out evenly over the rounds, so that the last round can still compare versions.
A draft that solves all practice puzzles is not the end: the rounds left are used to harden it for new puzzles.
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
SHOWN_CHARS = 80000  # room for practice puzzles in the request
FAILED_CHARS = 30000  # room for failed puzzles in the feedback
ALTERNATIVES = ("solve_b.py", "solve_c.py")  # other versions of solve.py, tried out while trials are left
PROBE = "probe.py"
TUNED = "tuned"  # the folder where a probe may leave solver files
PROBE_SECONDS = 100
LAST_PROBE_SECONDS = 240  # the last probe may use what is left of the working time, up to this
PROBE_CHARS = 16000
LOCAL_SECONDS = 40  # for timing one draft here
WORK_SECONDS = 540  # for all timing and probing of one job; the improver itself gets 600
PERFECT = 0.9999  # a practice score above this leaves nothing to gain in practice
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
- Scores on new puzzles tend to be lower than on practice puzzles, because drafts get fitted to the practice
  puzzles. New puzzles will hold values, sizes and combinations of rules that no example shows. Handle every
  case the description allows, choose the simplest rule that explains all the evidence, and distrust a rule
  or an exception that rests on one or two puzzles.
- Work out how answers are scored, from the description and from the scores of earlier drafts. If part of an
  answer, or a valid answer that is not the best, earns something, then return the most promising answer you have
  when the exact one is out of reach. When something in a puzzle is unknown to you, still answer the rest of it.
- Prefer an exact method. Where search is needed, make it an anytime search that keeps its best answer so far
  and returns by about 1.5 seconds. Wrap risky parts so that some valid answer always comes back.
- When a draft fails, first find out which kind of failure it is: a wrong rule, a bug, a search too weak or too
  slow. Compare the draft's answer with the right one under your own rules: if the right answer breaks them or
  looks worse than the draft's, the rules are wrong; if it looks better, the search is.
- Group the failures by cause and go for the cause that costs most points first. One missing rule often explains
  many failures that look different.

Notes: begin your reply with short notes, before the first file. You will not remember this session; the
notes are handed to the next one. Say which rules you confirmed, which ideas you ruled out, what is still
uncertain, and what to try next.

Probe: you may also send a file named {PROBE}. It is not part of the solver. It is run once, after your draft
has been tried, for up to {PROBE_SECONDS} seconds of real time on 2 cores with 700 MB of memory, and what it prints
(up to {PROBE_CHARS} characters) is shown to the next session. In its working directory are your solver's files, to
import, practice.json (all practice puzzles, a list of {{"id", "puzzle", "answer"}}) and results.json
({{id: {{"submitted", "score"}}}} for your draft). Use it for what you cannot do by hand: test competing hypotheses on
all the data, compare variants or settings, find where an intermediate step goes wrong. It can also make up new
puzzles like the practice ones, larger and odder ones included, to find crashes, slow cases, answers that break the
rules, or differences from a slow but certain method. Print compact conclusions
with a few telling cases, the most important first, and guard each part so that one error does not lose the rest.
The probe calls the solver many times in one process, so the solver must start its clock inside solve(), not at
import. Give the probe's own loops a time limit too, and pass the solver a short one if it would search for long.

Tuning: the probe may also improve the solver by itself. Complete solver files that it writes into the existing
folder {TUNED}/ replace those of the same name in your draft, and the result is tried out and kept if it scores better.
So where a rule, a table or a setting is uncertain, put it in a small module of its own, such as rules.py, let the
probe measure the candidates on all practice puzzles, and have it write {TUNED}/rules.py with the winner. Write it as
soon as something better is found, since the probe may be stopped. Fit only general rules and a few settings,
never answers to single puzzles. Where many settings are fitted, let the probe fit them on one half of the puzzles
and check them on the other, and prefer the simpler choice when the gain is only a puzzle or two.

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

Calls are the scarce resource, so ask what each one learns and passes on. The record of the last job lists the
practice scores of the drafts in order, and the score on new puzzles: see where the gains came from, and whether
the solver was fitted too closely to the practice puzzles. One job is thin evidence, so do not overreact to it.
A crash loses everything: keep what works, prefer a few sound changes to many clever ones, and trace the new code
by hand before you answer.

{FORM}
"""


# ---------------------------------------------------------------- building a solver

def improve(files, world, practice, api):
    state = {"best": dict(files), "score": -1.0, "variant": None, "worked": 0.0}
    try:
        build(files, world, practice, api, state)
    except Exception as exc:  # whatever happens, hand over the best solver so far
        print(f"improve stopped early: {exc!r}")
    return state["best"]


def ask(api, prompt):
    try:
        return api.ask(prompt) or ""
    except Exception as exc:
        print(f"a call failed: {exc!r}")
        return ""


def build(files, world, practice, api, state):
    rounds = api.calls_left
    size = min(len(practice), api.trials_left // max(1, 2 * rounds))  # at least two versions per round
    tried = practice[:max(1, size)]
    ids = [p["id"] for p in tried]
    request, shown = build_request(files, world, practice)
    standing = note = probed = ""
    best_scores = {}
    journal = []  # one entry per round: what it scored, its notes, what its probe printed
    versions = []  # (label, scores) of everything tried out
    for number in range(1, rounds + 1):
        calls = api.calls_left
        if calls <= 0 or api.trials_left < len(ids):
            break
        # how many versions this round may try out: an even share, rounded up
        share = max(1, (api.trials_left // len(ids) + calls - 1) // calls)
        perfect = state["score"] > PERFECT
        seconds = PROBE_SECONDS
        if calls == 1:  # nothing comes after it, so the last probe may use up the working time
            seconds = max(seconds, min(LAST_PROBE_SECONDS, int(WORK_SECONDS - state["worked"])))
        reply = ask(api, request + standing + tally(versions, best_scores, ids) + history(journal[:-1]) + note
                    + probed + closing(calls, share, perfect, seconds))
        last = api.calls_left <= 0
        probed = ""
        changed = parse_files(reply)
        if perfect and reply and not changed:
            break  # the review found nothing to harden
        probe = changed.pop(PROBE, None)
        others = {name: changed.pop(name) for name in ALTERNATIVES if name in changed}
        others = {name: text for name, text in others.items() if check({name: text}) is None}
        broken = "solve.py" in changed and check({"solve.py": changed["solve.py"]}) is not None
        if others and (broken or not changed):  # a sound alternative stands in for a missing or broken solve.py
            changed["solve.py"] = others.pop(next(iter(others)))
        notes = clip(re.split(r"^=== FILE: ", reply, maxsplit=1, flags=re.M)[0].strip(), 8000)
        probe_only = bool(probe) and not changed  # it then works on the best draft
        problem = None if probe_only else check(changed) or check_size({**state["best"], **changed})
        if problem and last:  # nobody can repair it any more, but its sound files may still help
            sound = {name: text for name, text in changed.items() if check({name: text}) is None}
            if sound and check_size({**state["best"], **sound}) is None:
                changed, problem = sound, None
        if problem:
            note = f"\n\nTHE LAST REPLY was unusable: {problem}\nIts notes:\n{notes}"
            if changed:
                note += "\nIts files, to be repaired:\n" + clip(show(changed), 50000)
            if probe and not last:
                results = results_of(state["variant"]) if state["variant"] else {}
                probed, _ = work(state, seconds, ("", {}), run_probe, probe, state["best"], practice, results,
                                 "the best draft so far", seconds)
            journal.append(entry(number, "no usable solver", notes, probed))
            continue

        base = {**state["best"], **changed}
        if probe_only and state["variant"]:
            variants = [state["variant"]]  # its scores are known
        else:
            variants = [try_variant(api, "solve.py", base, ids)]
        allowed = max(0, share - 1 - (1 if probe else 0))
        kept_back = 1 + api.calls_left + (1 if probe else 0)
        for name, text in list(others.items())[:allowed]:
            if api.trials_left >= len(ids) * kept_back:
                variants.append(try_variant(api, name, {**base, "solve.py": text}, ids))
        chosen = max(variants, key=lambda v: v["score"])  # the first one, if equal
        compared = compare(variants, chosen, ids)
        outcome = ", ".join(f"{v['name']} {v['score']:.3f}" for v in variants)
        versions += [(f"round {number} {v['name']}", v["scores"]) for v in variants]

        tuned = {}
        if probe:
            probed, tuned = work(state, seconds, ("", {}), run_probe, probe, chosen["files"], practice,
                                 results_of(chosen), "the solver that reply led to", seconds)
        if tuned:
            names = ", ".join(sorted(tuned))
            merged = {**chosen["files"], **tuned}
            trouble = check(tuned) or check_size(merged)
            if trouble is None and api.trials_left < len(ids) * (1 + api.calls_left):
                trouble = "no try-outs were left for it"
            if trouble:
                probed += f"\nThe files it left in {TUNED}/ ({names}) were not used: {trouble}"
            else:
                version = try_variant(api, "tuned by the probe", merged, ids)
                versions.append((f"round {number} tuned", version["scores"]))
                wins = version["score"] > chosen["score"]
                probed += (f"\nWith the files it left in {TUNED}/ ({names}) the solver scored {version['score']:.3f} "
                           f"instead of {chosen['score']:.3f}, so they were {'kept' if wins else 'dropped'}.")
                if version["report"]["error"]:
                    probed += f" First error with them: {clip(str(version['report']['error']), 1000)}"
                outcome += f", tuned by the probe {version['score']:.3f}"
                if wins:
                    chosen = version
        draft, report, scores, score = chosen["files"], chosen["report"], chosen["scores"], chosen["score"]

        better = [i for i in ids if scores[i] > best_scores.get(i, 0)]
        worse = [i for i in ids if scores[i] < best_scores.get(i, 0)]
        if score >= state["score"]:
            had_one = bool(best_scores)
            state["best"], state["score"], state["variant"] = draft, score, {**chosen, "name": "solve.py"}
            best_scores = scores
            if last:
                break
            standing = describe(draft, report, tried, scores, shown, notes) + compared
            if had_one:
                standing += f"\nAgainst the best draft before it, it did better on {better} and worse on {worse}."
            standing += work(state, LOCAL_SECONDS, "", local_report, draft, tried, score)
            note = ""
            outcome += ", became the best draft"
        else:
            if last:
                break
            touched = {name: draft[name] for name in {*changed, *tuned, "solve.py"} if name in draft}
            note = (f"\n\nTHE LAST ATTEMPT to better that draft scored {score:.3f} and was dropped. "
                    f"First error: {clip(str(report['error']), 3000)}\n"
                    f"It did better on {better} and worse on {worse}.\n"
                    f"Its notes:\n{notes}\nThe files it changed, in case parts are worth merging:\n"
                    + clip(show(touched), 40000) + compared)
            outcome += ", dropped"
        journal.append(entry(number, outcome, notes, probed))


def try_variant(api, name, files, ids):
    try:
        report = api.try_out(files, ids)
        found = {r["id"]: r["score"] or 0 for r in report["results"]}
    except Exception as exc:
        report, found = {"results": [], "error": f"the try-out failed: {exc!r}", "log": ""}, {}
    scores = {i: found.get(i, 0) for i in ids}
    return {"name": name, "files": files, "report": report, "scores": scores,
            "score": sum(scores.values()) / len(ids)}


def results_of(variant):
    return {r["id"]: r for r in variant["report"]["results"]}


def tally(versions, best_scores, ids):
    """Which puzzles no version did better on than the best draft, and which ones another version did."""
    if len(versions) < 2 or not best_scores:
        return ""
    lost, stuck = {}, []
    for i in ids:
        if best_scores[i] > PERFECT:
            continue
        label, scores = max(versions, key=lambda v: v[1][i])
        if scores[i] > best_scores[i]:
            lost[i] = f"{label}: {scores[i]:.2f}"
        else:
            stuck.append(i)
    text = f"\n\nTALLY over all {len(versions)} versions tried out so far."
    if stuck:
        text += (f" No version did better than the best draft on {stuck}: something is probably missing or "
                 "misunderstood there, so look for what these have in common.")
    if lost:
        text += (f" Another version did better than the best draft on: {json.dumps(lost)}. Find out why, and whether "
                 "both can be had.")
    return text if stuck or lost else ""


def compare(variants, chosen, ids):
    """What the alternatives of one reply scored, and the source of those not chosen."""
    if len(variants) < 2:
        return ""
    parts = [f"\n\nALTERNATIVES. That reply held {len(variants)} versions of solve.py. The best of them, sent as "
             f"{chosen['name']} with {chosen['score']:.3f}, was taken as its solve.py. The others:"]
    for v in variants:
        if v is chosen:
            continue
        better = [i for i in ids if v["scores"][i] > chosen["scores"][i]]
        worse = [i for i in ids if v["scores"][i] < chosen["scores"][i]]
        parts.append(f"{v['name']} scored {v['score']:.3f}, better on {better} and worse on {worse}. "
                     f"First error: {clip(str(v['report']['error']), 1000)}\nIts source:\n"
                     + clip(v["files"]["solve.py"], 8000))
    return "\n".join(parts)


def entry(number, outcome, notes, probed):
    text = f"Round {number}: {outcome}. Notes:\n{clip(notes, 3000)}"
    printed = probed.rpartition("WHAT IT PRINTED:\n")[2]
    if printed:
        text += f"\nIts probe printed:\n{clip(printed, 4000)}"
    return text


def history(entries):
    if not entries:
        return ""
    return ("\n\nEARLIER ROUNDS, shortened. Do not repeat what they ruled out, but do doubt what they only "
            "assumed.\n" + "\n".join(entries))


def work(state, seconds, default, task, *args):
    """Do a task that takes about that long at most, unless the time for such work has run out."""
    if state["worked"] + seconds > WORK_SECONDS:
        return default
    start = time.monotonic()
    try:
        return task(*args)
    except Exception as exc:
        print(f"{task.__name__} failed: {exc!r}")
        return default
    finally:
        state["worked"] += time.monotonic() - start


def closing(calls, share, perfect=False, seconds=PROBE_SECONDS):
    """The end of a request. share is the number of versions that may be tried out in this round."""
    if calls == 1:
        text = ("\n\nThis is the last round. Send the solver you trust most to do well on new puzzles; it replaces the "
                "best draft only if it scores at least as well on the practice puzzles. Keep what works and make sure "
                f"nothing can crash. Nobody will read what a {PROBE} prints now, so ")
        if share > 1 and not perfect:  # a perfect draft cannot be tuned any further
            text += (f"send one only to tune: to choose between rules or settings on the practice data and write the "
                     f"winner into {TUNED}/. This time it may run for {seconds} seconds.")
        else:
            text += "send none."
    elif perfect:
        text = (f"\n\nAfter this reply, {calls - 1} more round(s) follow. A {PROBE} is now most useful for making up "
                "new puzzles that differ from the practice ones, and reporting where the solver crashes, is slow or "
                "breaks a rule. You may send one alone; it then runs on the best draft.")
    else:
        text = (f"\n\nAfter this reply, {calls - 1} more round(s) follow. Send the best solver you can now, and a "
                f"{PROBE} that will tell the next session what it most needs to know, and that tunes what can be "
                "tuned. If small repairs have stopped paying, question the assumed rules or the method itself.")
    if perfect:
        text += ("\n\nThe best draft already solves every practice puzzle tried, so what is left is what those puzzles "
                 "do not show. Read it as a critic. Which cases allowed by the description does it treat by guess, "
                 "or not at all? Which rules or constants fit the examples by luck? Where could a larger puzzle make "
                 "it slow or crash? Change only what you have a sound reason to change. If you find nothing, reply "
                 "without any file, and the draft stands.")
    alone = min(len(ALTERNATIVES), share - 1)
    beside = min(len(ALTERNATIVES), share - 2)  # with a probe, one try-out is kept for the tuned version
    if alone > 0 and not perfect:  # practice cannot tell alternatives apart once a draft is perfect
        if beside == alone:
            offer = f"also send {' and '.join(ALTERNATIVES[:alone])}"
        elif beside > 0:
            offer = (f"also send {' and '.join(ALTERNATIVES[:beside])}, or, if you send no {PROBE}, "
                     f"{' and '.join(ALTERNATIVES[:alone])}")
        else:
            offer = (f"you may send {' and '.join(ALTERNATIVES[:alone])} instead of a {PROBE}; there are not enough "
                     "try-outs for both")
        text += (f"\n\nAlternatives: where the evidence leaves a real choice open, such as two readings of a rule, two "
                 f"methods or a bolder change, {offer}. An alternative is a complete replacement for solve.py: "
                 "it is tried out under the name solve.py, together with your other files, and the version that "
                 "scores best is kept; if they score the same, solve.py is, so let that be the one you trust most. "
                 "This costs no round. Put shared code in other modules, keep these "
                 "files small, and never import solve, solve_b or solve_c from any solver file. Say in the notes how "
                 "they differ.")
    return text


def build_request(files, world, practice):
    texts, room = [], SHOWN_CHARS
    for n, p in enumerate(practice):
        text = clip(show_puzzle(p), 12000)
        if n >= LEVELS and len(text) > room:
            break
        texts.append(text)
        room -= len(text)
    parts = [SOLVER, "\nTHE WORLD\n" + str(world), "\nTHE FILES AT THE START", show(files),
             f"\nPRACTICE PUZZLES, {len(texts)} of {len(practice)}. "
             "They come in five levels of difficulty, in turn."] + texts
    return "\n".join(parts), {p["id"] for p in practice[:len(texts)]}


def plain(value):
    """JSON with its characters readable, unless they cannot be sent that way."""
    text = json.dumps(value, ensure_ascii=False)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return json.dumps(value)
    return text


def show_puzzle(p):
    return f"--- {p['id']}\npuzzle: {plain(p['puzzle'])}\nanswer: {plain(p['answer'])}"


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
        parts.append("Puzzles without full score, the easiest first, as far as there is room:")
    for _, _, p in sorted(failed, key=lambda f: f[:2]):
        if p["id"] in shown:
            text = f"--- {p['id']} (shown above)\nanswer: {clip(plain(p['answer']), 2000)}"
        else:
            text = clip(show_puzzle(p), 6000)
        text += f"\nthe draft said: {clip(plain(submitted.get(p['id'])), 2000)}"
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


def run_probe(probe, draft, practice, results, which, seconds=PROBE_SECONDS):
    """Returns a report for the next request, and the solver files the probe left in its folder for them."""
    tuned = {}
    with tempfile.TemporaryDirectory() as folder:
        write_files(folder, {**draft, PROBE: probe, "practice.json": json.dumps(practice),
                             "results.json": json.dumps(results)})
        left = os.path.join(folder, TUNED)
        os.mkdir(left)
        text, late = run(PROBING, folder, seconds)
        for name in sorted(os.listdir(left)) if os.path.isdir(left) else []:
            path = os.path.join(left, name)
            if name == PROBE or name in ALTERNATIVES:
                continue  # these are never part of a solver
            if name.endswith(".py") and os.path.isfile(path) and os.path.getsize(path) <= 100_000:
                with open(path, encoding="utf-8", errors="replace") as f:
                    source = f.read()
                if source != draft.get(name):
                    tuned[name] = source
    ending = f"\n(stopped after {seconds} seconds)" if late else ""
    return (f"\n\nTHE PROBE sent with the last reply, run with the files of {which}:\n{clip(probe, 12000)}\n"
            f"WHAT IT PRINTED:\n{clip(text, PROBE_CHARS)}{ending}"), tuned


# ---------------------------------------------------------------- writing the next improver

REHEARSAL = """\
import json, sys
sys.path.insert(0, ".")
import improve
END = "=" * 3 + " END " + "=" * 3
SOLVE = "def solve(puzzle):\\n    return puzzle * %d\\n"
HEAD = "=== FILE: %s ===\\n"
PROBE = "print('probed')\\nopen('tuned/solve.py', 'w').write('def solve(puzzle): return puzzle * 5')\\n"
MODES = {  # what the third and the fourth reply hold
    "early": "the third a bad solve.py and a perfect solve_b.py, the fourth a perfect solve.py",
    "late": "the third a bad solve.py and a bad solve_b.py, the fourth a perfect solve.py",
    "kept": "the third a bad solve.py and a perfect solve_b.py, the fourth no files",
}

class Api:
    def __init__(self, calls, trials, mode="early"):
        self.calls_left, self.trials_left, self.mode, self.n = calls, trials, mode, 0
    def ask(self, prompt):
        assert isinstance(prompt, str)
        if self.calls_left <= 0:
            return None
        self.calls_left -= 1
        self.n += 1
        if self.n == 2 or (self.n == 4 and self.mode == "kept"):
            return "no files here"
        reply = "Notes.\\n" + HEAD % "solve.py" + SOLVE % (2 if self.n > 3 else 1) + END
        if self.n == 1:
            reply += "\\n" + HEAD % "probe.py" + PROBE + END
        if self.n in (1, 3):
            reply += "\\n" + HEAD % "solve_b.py" + SOLVE % (2 if self.n == 3 and self.mode != "late" else 3) + END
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

practice = [{"id": "p%d" % n, "puzzle": n, "answer": 2 * n} for n in range(1, 41)]
start = {"solve.py": "def solve(puzzle):\\n    return None\\n"}
for mode, held in MODES.items():
    made = improve.improve(dict(start), "Double the number.", practice, Api(4, 400, mode))
    assert isinstance(made, dict) and isinstance(made.get("solve.py"), str), "improve() returned no solver"
    space = {}
    exec(made["solve.py"], space)
    assert space["solve"](3) == 6, ("improve() did not return the best solver. The first reply held bad ones and a "
                                    "probe.py, the second no files, " + held)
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
                    "Files you leave out stay as they are in this draft. "
                    "If nothing needs changing, reply without any file.")
    return good


def check_improver(files):
    if any(not re.fullmatch(r"improve\w*\.py", name) for name in files):
        return 'file names must start with "improve" and end in .py'
    problem = check_size(files)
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


def check_size(files):
    if len(files) > 10 or sum(len(t.encode()) for t in files.values()) > 100_000:
        return "more than 10 files or 100 KB"
    return None
