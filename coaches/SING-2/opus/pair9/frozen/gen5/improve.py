"""An improver of programs.

improve() builds a solver for a world: two independent drafts, then refinements of the best one. Every request
carries as many practice puzzles as fit. A reply may bring variants of solve.py, which are scored with the trials
that would otherwise be left over, and a probe.py, an experiment on the practice puzzles that is run here and whose
output goes into the next requests. A probe may also write tuned.py, the settings of the solver: so a reply can have
rival readings and parameters compared by computation, even in the last round. The best draft is also run here on the
practice puzzles, to measure its time and to tell crashes from timeouts.
The first drafts are written without seeing some of the practice puzzles. They are scored on those too, which shows
how well their rules carry over to new puzzles; later rounds see everything.

The other files, split so that a later version can change one without repeating the rest:
improve_prompts.py: the fixed texts of the requests for solvers.
improve_tools.py: running scripts, and reading, showing and checking files.
improve_rewrite.py: rewrite(), which writes the next improver, and its smoke test.
"""

import json
import re
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from improve_prompts import (ANGLES, LAST, PROBE, PROBE_CHARS, PROBE_SECONDS, READ, SOLVER, TASK_BETTER, TASK_FIRST,
                             TASK_REVIEW, TUNE, VARIANTS)
from improve_rewrite import rewrite  # noqa: F401  (part of the interface of this file)
from improve_tools import FORM, check, clip, parse_files, run_script, show

SHOWN_CHARS = 80_000  # room for practice puzzles in a request
FAILED = 14  # failures listed for the best draft
CLIP = 1500  # characters of one value in the list of failures
SOURCE_CHARS = 50_000  # room for the source of the second-best draft
OWN_SECONDS = 510  # for probes and measurements together, of the 10 minutes allowed
TUNED_CHARS = 60_000  # a larger tuned.py is refused
TIMED = 40  # at most this many practice puzzles are run here to measure the time
MEASURE_SECONDS = 80
ONE_SECONDS = 4  # wall time for one puzzle run here
MAX_VARIANTS = 4
RUNS_PER_CALL = 2  # with many practice puzzles, score on fewer of them, so that variants can be scored too
PERFECT = 0.9999

SPENT = {"seconds": 0.0}  # used by probes and measurements in this job

# Runs one puzzle in a directory with the solver files, to tell crashes from timeouts and to measure the time.
ONE = '''\
import json
import time
import traceback

with open("puzzle.json", encoding="utf-8") as f:
    puzzle = json.load(f)
start = time.process_time()
try:
    from solve import solve
    answer = solve(puzzle)
    print("\\nreturned", repr(answer)[:300], "after", round(time.process_time() - start, 2), "s")
except BaseException:
    print("\\n" + traceback.format_exc()[-1200:])
'''


# ---------------------------------------------------------------- the rounds

def improve(files, world, practice, api):
    SPENT["seconds"] = 0.0
    count = min(len(practice), max(1, api.trials_left // max(1, RUNS_PER_CALL * api.calls_left)))
    tested = practice[:count]
    held = hold_out(tested) if api.calls_left >= 3 else frozenset()
    attempts, best, reviewed, unread, number = [], None, False, False, 0
    for turn in range(10):
        perfect = best is not None and best["score"] >= PERFECT
        if api.calls_left <= 0 or (perfect and reviewed and not unread):
            break
        reviewed = reviewed or perfect  # a perfect draft gets a review, and another if that one sent a probe
        unread = False
        if turn > 0:
            held = frozenset()  # only the first drafts are written without them
        try:
            request, shown = build_request(files, world, practice, held)
            if turn == 0 and api.calls_left >= 3:
                offer = offer_variants(len(ANGLES), tested, api)
                more = rounds_after(api.calls_left - len(ANGLES)) + PROBE + READ + TUNE
                prompts = [f"{request}\n\nYOUR TASK\n{angle}\n\n{offer}\n{more}\n{closing()}" for angle in ANGLES]
                replies = api.ask_many(prompts) or []
            else:
                if api.calls_left > 1:
                    more = rounds_after(api.calls_left - 1) + PROBE + READ + TUNE
                else:
                    more = LAST + PROBE + TUNE
                known = safe_standing(best, attempts, practice, shown)
                offer = offer_variants(1, tested, api)
                replies = [api.ask(f"{request}{known}\n\n{offer}\n{more}\n{closing()}")]
        except Exception:  # never lose the best draft; the smoke test looks for this output
            traceback.print_exc()
            continue
        base = best["files"] if best else files
        visible = [p for p in practice if p["id"] not in held]
        for n, reply in enumerate(replies):
            number += 1
            try:
                waiting = len(replies) - n - 1 + api.calls_left
                # The probe of a first draft must not see the results on the puzzles held out either.
                history = [] if held else attempts
                for attempt in judge(reply, f"draft {number}", base, tested, visible, api, waiting, history):
                    attempt["held"] = held
                    attempts.append(attempt)
                    unread = unread or bool(attempt["probe"])
                    if attempt["score"] < 0:
                        continue
                    # On a tie a later draft wins, but a variant does not beat the solve.py it came with.
                    if (best is None or attempt["score"] > best["score"]
                            or (attempt["score"] == best["score"] and not attempt["variant"])):
                        best = attempt
            except Exception:
                traceback.print_exc()
    return best["files"] if best else files


def hold_out(tested):
    """The ids of scored practice puzzles that the first drafts do not get to see: whole blocks of five levels."""
    if len(tested) < 20:
        return frozenset()
    size = min(20, 5 * (len(tested) // 20))
    return frozenset(p["id"] for p in tested[-size:])


def rounds_after(count):
    return f"After this round, {count} more will follow at most.\n"


def variants_allowed(spare, waiting):
    """How many variants of a reply are scored. spare: full runs beyond one for every reply still to come."""
    if spare <= 0:
        return 0
    return min(MAX_VARIANTS, max(1, -(-spare // (waiting + 1))))


def offer_variants(replies, tested, api):
    """The part of a request about variants, with the number that the trials allow."""
    calls = max(1, api.calls_left)
    spare = api.trials_left // max(1, len(tested)) - calls
    count = variants_allowed(spare, calls - 1)
    if replies > 1:
        count = min(count, 2)
    if count <= 0:
        return "Send no variants of solve.py: only solve.py itself can be scored in this round."
    names = ", ".join(f"variant_{letter}.py" for letter in "bcdefgh"[:count])
    return VARIANTS % {"count": count, "names": names}


# ---------------------------------------------------------------- judging a reply

def judge(reply, label, base, tested, visible, api, waiting, history):
    """Turns a reply into attempts: its solver first, then the one its probe tuned, then its variants.

    visible: the practice puzzles that the probe may use. history: the earlier attempts it may learn from.
    """
    found = parse_files(reply)
    probe = found.pop("probe.py", None)
    found = {name: text for name, text in found.items() if re.fullmatch(r"\w+\.py", name)}
    variants = {name: found.pop(name) for name in sorted(found) if name.startswith("variant_")}
    merged = {**base, **found}
    if len(merged) > 10 and "solve.py" in found:
        merged = found
    attempts = []
    if found or not variants:
        main = new_attempt(label, merged)
        main["problem"] = check(found)
        score(main, tested, api)
        attempts.append(main)
    # Every reply still to come keeps the trials for its solver, and a fair share of the rest.
    spare = (api.trials_left - waiting * len(tested)) // max(1, len(tested))
    slots = variants_allowed(spare, waiting)

    printed = ""
    if probe and (api.calls_left > 0 or "tuned" in probe):
        results = past_results(history + attempts, {p["id"] for p in visible})
        printed, tuned = run_probe({**merged, **variants}, probe, visible, results, api.calls_left > 0)
        if tuned and tuned != merged.get("tuned.py"):
            with_tuned = {**merged, "tuned.py": tuned}
            problem = check(with_tuned)  # all files, so that no trials go to a solver that cannot run
            used = any("tuned" in text for name, text in merged.items() if name != "tuned.py")
            before = attempts[0]["score"] if attempts else -1.0
            if used and slots > 0 and before < PERFECT:
                attempt = new_attempt(f"{label}, with the tuned.py that its probe wrote", with_tuned, tuned, "tuned.py")
                attempt["problem"] = problem
                score(attempt, tested, api)
                attempts.append(attempt)
                if problem is None:
                    slots -= 1
                if attempt["score"] > before:
                    merged = with_tuned  # the variants build on the better settings
            elif not used and check({"tuned.py": tuned}) is None:
                merged = with_tuned  # only the variants use it

    for name, text in list(variants.items())[:max(0, slots)]:
        attempt = new_attempt(f"{label}, {name}", {**merged, "solve.py": text}, text)
        attempt["problem"] = check(attempt["files"])
        score(attempt, tested, api)
        attempts.append(attempt)
    if not attempts:
        attempts.append(new_attempt(label, merged))
        attempts[0]["problem"] = "it had only variants, and no trials were left to score them"
    if printed:
        attempts[0]["probe"] = printed
        attempts[0]["probe_source"] = probe
    return attempts


def past_results(attempts, ids):
    """All scored answers to the puzzles with these ids, for the probe."""
    return [{"attempt": a["label"], "id": r["id"], "submitted": r["submitted"], "score": r["score"] or 0}
            for a in attempts if a["report"] for r in a["report"]["results"] if r["id"] in ids]


def run_probe(files, probe, practice, results, more_rounds):
    """Runs a probe. Returns what it printed and the tuned.py in its directory afterwards, or None."""
    left = OWN_SECONDS - SPENT["seconds"]
    if more_rounds:
        left -= PROBE_SECONDS // 2  # keep some time for the probe of the last round
    seconds = int(min(PROBE_SECONDS, left))
    if seconds < 5:
        return "(not run: no time was left for probes)", None
    start = time.monotonic()
    kept = {"tuned.py": None}
    output, code = run_script({**files, "practice.json": json.dumps(practice),
                               "results.json": json.dumps(results, default=repr), "probe.py": probe},
                              "probe.py", seconds, kept)
    SPENT["seconds"] += time.monotonic() - start
    output = clip(output, PROBE_CHARS)
    if code is None:
        output += f"\n(stopped after {seconds} seconds)"
    tuned = kept["tuned.py"]
    if tuned and len(tuned) > TUNED_CHARS:
        output += "\n(its tuned.py was too large and was ignored)"
        tuned = None
    return output or "(nothing)", tuned


def new_attempt(label, files, variant="", slot="solve.py"):
    """variant: the text that sets this attempt apart from the main solver of its reply, in the file slot."""
    return {"label": label, "files": files, "variant": variant, "slot": slot, "score": -1.0, "report": None,
            "problem": None, "probe": "", "probe_source": "", "times": None, "held": frozenset()}


def score(attempt, tested, api):
    if attempt["problem"] is not None:
        return
    if api.trials_left < len(tested):
        attempt["problem"] = "no trials were left to score it"
        return
    try:
        report = api.try_out(attempt["files"], [p["id"] for p in tested])
        attempt["score"] = sum(r["score"] or 0 for r in report["results"]) / max(1, len(tested))
        attempt["report"] = report
    except Exception as exc:
        attempt["score"] = -1.0
        attempt["problem"] = f"the try-out failed: {exc!r}"


# ---------------------------------------------------------------- requests

def build_request(files, world, practice, held=frozenset()):
    """The part all requests share, and the ids of the practice puzzles printed in it."""
    texts, shown, room = [], set(), SHOWN_CHARS
    for n, p in enumerate(practice):
        if p["id"] in held:
            continue
        text = show_puzzle(n, p)
        if len(text) <= room:
            texts.append(text)
            shown.add(p["id"])
            room -= len(text)
    if not texts and practice:
        texts.append(clip(show_puzzle(0, practice[0]), SHOWN_CHARS))
    title = f"\nPRACTICE PUZZLES, {len(texts)} of {len(practice)}. They come in five levels of difficulty, in turn."
    if held:
        title += (f" {len(held)} others are kept back, from you and from your probe: your solver is scored on them too, "
                  "to see whether its rules hold for puzzles you have not seen.")
    head = [SOLVER, "\nTHE WORLD\n" + world, "\nTHE FILES AT THE START", show(files), title]
    return "\n".join(head + texts), shown


def closing():
    return "Think first and keep the written analysis short. Then:\n" + FORM


def dump(value):
    """JSON for a request, with characters beyond ASCII left readable."""
    text = json.dumps(value, default=repr, ensure_ascii=False)
    return text.encode("utf-8", "replace").decode("utf-8")


def show_puzzle(n, p):
    return f"--- {p['id']} (level {n % 5 + 1})\npuzzle: {dump(p['puzzle'])}\nanswer: {dump(p['answer'])}"


def safe_standing(best, attempts, practice, shown):
    """standing(), or the bare minimum if that fails, so that no call is lost."""
    try:
        return standing(best, attempts, practice, shown)
    except Exception:
        traceback.print_exc()
        if best is None:
            return "\n\nYOUR TASK\n" + TASK_FIRST
        return (f"\n\nTHE BEST DRAFT SO FAR scored {best['score']:.3f} out of 1 on the practice puzzles:\n"
                + show(best["files"]) + "\n\nYOUR TASK\n" + TASK_BETTER)


def split_scores(attempt):
    """How a first draft did on the puzzles its author saw and on those kept back, as text."""
    if not attempt["held"] or not attempt["report"]:
        return ""
    seen, unseen = [], []
    for r in attempt["report"]["results"]:
        (unseen if r["id"] in attempt["held"] else seen).append(r["score"] or 0)
    if not seen or not unseen:
        return ""
    return (f" ({sum(seen) / len(seen):.3f} on the {len(seen)} its author could study, "
            f"{sum(unseen) / len(unseen):.3f} on the {len(unseen)} kept back)")


def standing(best, attempts, practice, shown):
    """What is known so far: all scores, the best draft, one other, and what the probes printed."""
    parts = []
    if attempts:
        parts.append("\n\nALL ATTEMPTS SO FAR, in order")
        for a in attempts:
            parts.append(f"- {a['label']}: " + (clip(a["problem"], 500) if a["problem"]
                                                else f"{a['score']:.3f}{split_scores(a)}"))
            if best and a is not best and a["report"]:
                ahead = better_on(a, best)
                if ahead:
                    parts.append("  better than the best draft on: " + ", ".join(ahead))
            if a["variant"] and a is not best and len(a["variant"]) <= 2000:
                parts.append(f"  with this in place of {a['slot']}:\n" + a["variant"])
        held = next((a["held"] for a in attempts if split_scores(a)), None)
        if held:
            parts.append(
                "The first drafts were written without these puzzles, which now count as practice puzzles like the "
                "others: " + ", ".join(str(p["id"]) for p in practice if p["id"] in held)
                + ". Scores on them are the fairest forecast for new puzzles, though they are few. If a draft does "
                "clearly worse on them, some of its rules or settings were fitted to the examples: find those and "
                "replace them by what holds in general.")
    if best:
        parts.append(f"\n\nTHE BEST DRAFT SO FAR ({best['label']}) scored {best['score']:.3f} out of 1 on the practice "
                     "puzzles. The draft:")
        parts.append(show(best["files"]))
        parts.append(describe(best, attempts, practice, shown))
    other = pick_other(best, attempts)
    if other:
        parts.append(f"\n\nANOTHER ATTEMPT ({other['label']})")
        if other["problem"]:
            parts.append(f"It was unusable: {other['problem']}")
        else:
            parts.append(f"It scored {other['score']:.3f}. First error: "
                         + clip(str(other["report"].get("error")), 2000))
            parts.append("Score per puzzle: " + scores_line(other))
        source = show(other["files"])
        if (best is None or other["files"] != best["files"]) and len(source) <= SOURCE_CHARS:
            parts.append("Its files, for ideas worth taking over:\n" + source)
    for attempt in attempts:
        if attempt["probe"]:
            parts.append(f"\n\nAN EARLIER PROBE, sent with {attempt['label']}\n" + clip(attempt["probe_source"], 6000)
                         + "\nIT PRINTED\n" + attempt["probe"])
    if best is None:
        task = TASK_FIRST
    else:
        task = TASK_REVIEW if best["score"] >= PERFECT else TASK_BETTER
    parts.append("\n\nYOUR TASK\n" + task)
    return "\n".join(parts)


def better_on(attempt, best):
    mine = {r["id"]: r["score"] or 0 for r in best["report"]["results"]}
    return [str(r["id"]) for r in attempt["report"]["results"] if (r["score"] or 0) > mine.get(r["id"], 0) + 0.01]


def pick_other(best, attempts):
    """The latest solver if it is not the best one, as it shows what did not work; else the second best."""
    others = [a for a in attempts if a is not best]
    if not others:
        return None
    mains = [n for n, a in enumerate(attempts) if not a["variant"]]
    place = next((n for n, a in enumerate(attempts) if a is best), -1)
    if mains and mains[-1] > place:
        return attempts[mains[-1]]
    return max(others, key=lambda a: a["score"])


def scores_line(attempt):
    return json.dumps({r["id"]: round(r["score"] or 0, 2) for r in attempt["report"]["results"]})


def best_rival(puzzle_id, attempts):
    """The highest-scoring result of any attempt on one puzzle, with the label of the attempt."""
    top = None
    for a in attempts:
        for r in (a["report"] or {}).get("results", []):
            if r["id"] == puzzle_id and (top is None or (r["score"] or 0) > top[0]):
                top = (r["score"] or 0, a["label"], r["submitted"])
    return top


def describe(attempt, attempts, practice, shown):
    report = attempt["report"]
    results = {r["id"]: r for r in report["results"]}
    if attempt["times"] is None:
        attempt["times"] = measure(attempt["files"], practice)
    times = attempt["times"]
    parts = []
    if report.get("error"):
        parts.append(f"First error: {clip(str(report['error']), 2000)}")
    if report.get("log"):
        parts.append(f"It printed: {clip(str(report['log']), 2000)}")
    levels = {}
    for n, p in enumerate(practice):
        if p["id"] in results:
            levels.setdefault(n % 5 + 1, []).append(results[p["id"]]["score"] or 0)
    parts.append("Mean score per level: " + ", ".join(f"{k}: {sum(v) / len(v):.2f}" for k, v in sorted(levels.items())))
    parts.append("Score per puzzle: " + scores_line(attempt))
    if times:
        parts.append("Processor time per puzzle, of the 2 seconds allowed, measured in a separate run: "
                     + ", ".join(f"{key}: {took}" for key, (took, _) in times.items()))
    failed = [(n % 5, n, p) for n, p in enumerate(practice)
              if p["id"] in results and (results[p["id"]]["score"] or 0) < PERFECT]
    failed.sort(key=lambda f: f[:2])  # the easiest first
    if len(failed) > FAILED:  # mostly easy ones, and some from the hard end
        failed = failed[:FAILED - 4] + failed[-4:]
    if failed:
        parts.append("Puzzles without full score:")
    diagnosed = 0
    for level, _, p in failed:
        result = results[p["id"]]
        text = f"--- {p['id']} (level {level + 1}), score {result['score'] or 0:.2f}"
        if p["id"] not in shown:
            text += "\npuzzle: " + clip(dump(p["puzzle"]), 2 * CLIP)
        text += "\nexpected: " + clip(dump(p["answer"]), CLIP)
        text += "\nthe draft said: " + clip(dump(result["submitted"]), CLIP)
        rival = best_rival(p["id"], attempts)
        if rival and rival[0] > (result["score"] or 0) + 0.01:
            text += f"\n{rival[1]} scored {rival[0]:.2f} with: " + clip(dump(rival[2]), CLIP)
        if result["submitted"] is None and diagnosed < 4 and p["id"] in times:
            diagnosed += 1
            text += "\nrun again by itself: " + times[p["id"]][1]
        parts.append(text)
    return "\n".join(parts)


def measure(files, practice):
    """Runs the solver here, two puzzles at a time. Returns {id: (time as text, what happened)}."""
    start = time.monotonic()
    allowed = min(MEASURE_SECONDS, OWN_SECONDS - SPENT["seconds"])

    def one(p):
        if time.monotonic() - start > allowed:
            return None
        output, code = run_script({**files, "puzzle.json": json.dumps(p["puzzle"]), "run_one_puzzle.py": ONE},
                                  "run_one_puzzle.py", ONE_SECONDS)
        if code is None:
            return p["id"], (f"over {ONE_SECONDS} s", f"still running after {ONE_SECONDS} seconds, so it ran out of time")
        found = re.findall(r"after ([\d.]+) s\s*$", output)
        text = clip(output.strip(), CLIP) or f"it ended with exit code {code} and no output"
        return p["id"], (f"{found[-1]} s" if found else "crashed", text)

    # The levels come in turn, so any stretch of the list covers them all.
    with ThreadPoolExecutor(2) as pool:
        rows = list(pool.map(one, practice[:TIMED]))
    SPENT["seconds"] += time.monotonic() - start
    return dict(row for row in rows if row)
