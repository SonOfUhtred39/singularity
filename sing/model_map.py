"""The model map of MODEL-MAP.md: the original coach with older models, on the exam of Part B. Nothing is rewritten.

    python -m sing.model_map run opus-4.5     # continues where it stopped; shows no score
    python -m sing.model_map run opus         # the newest model only sits two jobs per question set again
    python -m sing.model_map status opus      # the whole family
    python -m sing.model_map open opus        # refuses until every model of the family is finished and Part B is open
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from harness.loop import BudgetSpent, Meter, Player, _load, _save
from harness.models import CONTESTANTS, EARLIER, CallFailed, PlanLimit, Refused

from . import confirm
from .bench import CALLS, NEAR_THE_TOP, NEAR_ZERO, T95, Bench, average, by_tier, rating, seed
from .report_card import RESIT

# Release dates as the vendors give them, oldest first. The last model of each family was measured in Part B.
FAMILIES = {
    "opus": {"opus-4.5": "2025-11-24", "opus-4.6": "2026-02-05", "opus-4.7": "2026-04-16", "opus-4.8": "2026-05-28",
             "opus-5": "2026-07-24", "opus-5.5": "2026-09-22", "opus": "2026-12-21"},
    "astra": {"sol-5.6": "2026-07-09", "astra-6": "2026-09-03", "astra-6.2": "2026-11-17", "astra": "2026-12-11"},
}
SETS = 5  # question sets 1 to 5 of Part B, six jobs each
MOST_REPLACED = 3  # question sets that a safety filter cut short, per model
MOST_EMPTY = 0.2  # of a model's answers. Above it the length limit was measured, not the model
FEWEST_COMMON = 3  # question sets that all models have finished. Models are only compared on those
FOR_A_SLOPE, FOR_A_BEND = 4, 5  # models on the scale
LONGEST_ANSWER = 128_000  # tokens, as in Part B, for models without a limit of their own in harness/models.py


def answers_in(stage: Path) -> list[str]:
    """All answers of the model in one job. A coach that never asked leaves no file."""
    path = stage / "calls.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    return [a["reply"] for a in map(json.loads, lines) if "reply" in a]


def run_set(lab: Bench, number: int, exam: list[str]) -> dict:
    """The original coach sits the exam once, with the questions of pair `number` of Part B."""
    if done := _load(lab.folder / "set.json"):
        return done
    coach = seed("improve.py")
    done = dict(zip(exam, lab.together([(f"exam-{w}", coach, lab.worlds[w], f"pair{number}-exam") for w in exam])))
    answers = [a for w in exam for a in answers_in(lab.folder / f"exam-{w}")]
    result = {"set": number, "exam": {w: job["score"] for w, job in done.items()},
              "tiers": {w: by_tier([_load(lab.folder / f"exam-{w}" / "exam" / "result.json")["puzzles"]]) for w in exam},
              "output_tokens": round(sum(job["output_tokens"] for job in done.values()) / len(exam)),
              "answers": len(answers), "empty": sum(not a.strip() for a in answers)}
    _save(lab.folder / "set.json", result)
    return result


def slope_weights(years: list[float]) -> list[float]:
    """Of the values at these times, for the slope of a straight line fitted through them."""
    middle = sum(years) / len(years)
    return [(y - middle) / sum((x - middle) ** 2 for x in years) for y in years]


def bend_weights(years: list[float]) -> list[float]:
    """The same for the bend of a parabola: how much steeper it gets per year."""
    squares = [y * y for y in years]
    steep = sum(w * s for w, s in zip(slope_weights(years), squares))
    level = sum(squares) / len(years) - steep * sum(years) / len(years)
    rest = [s - level - steep * y for s, y in zip(squares, years)]
    return [2 * r / sum(v * v for v in rest) for r in rest]


def fitted(weights: list[float], years: list[float], values: list[float], bent: bool) -> tuple[float, list[float]]:
    """Slope or bend of a curve through these models, with its 90% range. The unit is the model: how far models lie from the curve
    says how uneven progress is, and that is far more than the luck of the questions."""
    middle, line = sum(values) / len(values), slope_weights(years)
    slope, centre = sum(w * v for w, v in zip(line, values)), sum(years) / len(years)
    rest = [v - middle - slope * (y - centre) for v, y in zip(values, years)]
    left, free = sum(r * r for r in rest), len(values) - 2
    if bent:
        bend = bend_weights(years)
        left, free = left - sum(b * r for b, r in zip(bend, rest)) ** 2 / sum(b * b for b in bend), free - 1
    value = sum(w * v for w, v in zip(weights, values))
    half = (max(left, 0) / free * sum(w * w for w in weights)) ** 0.5 * T95[free - 1]
    return value, [value - half, value + half]


def without_each(weigh, years: list[float], values: list[float]) -> list[float]:
    """The lowest and highest slope or bend if any one model is left out. One lucky release should not carry a claim."""
    rest = [(years[:i] + years[i + 1:], values[:i] + values[i + 1:]) for i in range(len(years))]
    found = [sum(w * v for w, v in zip(weigh(y), some)) for y, some in rest]
    return [min(found), max(found)]


def curve(models: list[dict]) -> dict:
    """Slope and bend of the rating over time, for models that are on the scale."""
    models = [m for m in models if NEAR_ZERO <= average(m["points"])[0] <= NEAR_THE_TOP]
    years, values = [m["years"] for m in models], [average(m["ratings"])[0] for m in models]
    result = {"models": [m["model"] for m in models], "rating_per_year": None, "bend": None}
    for name, fewest, weigh in (("rating_per_year", FOR_A_SLOPE, slope_weights), ("bend", FOR_A_BEND, bend_weights)):
        if len(models) >= fewest:
            result[name] = part(fitted(weigh(years), years, values, name == "bend")) | {"without_any_one_model": [round(v, 1) for v in without_each(weigh, years, values)]}
    return result


def part(value: tuple[float, list[float] | None]) -> dict:
    return {"value": round(value[0], 1), "range": value[1] and [round(v, 1) for v in value[1]]}


def claims(models: list[dict], again: list[float]) -> dict:
    """By MODEL-MAP.md and its changes. Each model: name, released, sets (as saved by run_set). "again": for each question set, how much
    better the newest model did in its repeated jobs than in the same jobs of Part B."""
    drift = average([100 * v for v in again]) if len(again) >= FEWEST_COMMON else None
    changed = drift and abs(drift[0]) >= confirm.FEWEST_POINTS and not drift[1][0] <= 0 <= drift[1][1]
    measured = [m for m in models if len(m["sets"]) >= SETS]
    common = sorted(set.intersection(*({s["set"] for s in m["sets"]} for m in measured))) if measured else []
    start, rows = date.fromisoformat(models[0]["released"]), []
    for m in measured:
        sets = {s["set"]: s for s in m["sets"]}
        rows.append({"model": m["model"], "released": m["released"], "years": (date.fromisoformat(m["released"]) - start).days / 365.25,
                     "points": [100 * sum(sets[n]["exam"].values()) / len(sets[n]["exam"]) for n in common],
                     "ratings": [sum(rating(w, v) for w, v in sets[n]["exam"].items()) / len(sets[n]["exam"]) for n in common],
                     "empty": sum(s["empty"] for s in m["sets"]) / max(sum(s["answers"] for s in m["sets"]), 1)})
    fair = bool(drift) and not changed and len(common) >= FEWEST_COMMON  # or nothing is claimed
    sound = [r for r in rows if r["empty"] <= MOST_EMPTY]
    oldest, newest = models[0]["model"], models[-1]["model"]
    by_name = {r["model"]: r for r in sound} if len(common) > 1 else {}
    difference = lambda a, b: average([y - x for x, y in zip(by_name[a]["points"], by_name[b]["points"], strict=True)])
    clearly = lambda gap: gap is not None and gap[0] >= confirm.FEWEST_POINTS and gap[1][0] > 0
    main = curve(sound) if by_name else {"models": [], "rating_per_year": None, "bend": None}
    whole = difference(oldest, newest) if oldest in by_name and newest in by_name else None
    drawn = difference(main["models"][0], main["models"][-1]) if len(main["models"]) > 1 and main["models"][-1] == newest else None
    surely = lambda found: bool(found) and found["range"][0] > 0 and found["without_any_one_model"][0] > 0
    better = fair and clearly(drawn) and surely(main["rating_per_year"])
    steps = {f"{a} > {b}": difference(a, b) for a, b in zip(by_name, list(by_name)[1:])}
    return {
        "claims": {f"{newest} does better than {oldest}": fair and clearly(whole), "models get better over time": better,
                   "speeding up (suggestive)": better and surely(main["bend"])},
        "newest_model_seems_to_have_changed": None if drift is None else changed, "newest_again_minus_part_b_points": drift and part(drift),
        "question_sets_compared": common, "not_measured": [m["model"] for m in models if m not in measured],
        "newest_minus_oldest_points": whole and part(whole), "curve": main, "curve_with_cut_off_models": curve(rows) if by_name else None,
        "steps": {name: part(step) | {"reading": "up" if step[1][0] > 0 else "down" if step[1][1] < 0 else "unclear"} for name, step in steps.items()},
        "average_step_points": round(sum(s[0] for s in steps.values()) / len(steps), 1) if steps else None,
        "models": [{"model": r["model"], "released": r["released"], "points": part(average(r["points"])), "rating": part(average(r["ratings"])),
                    "without_an_answer": round(r["empty"], 2)} for r in rows if common],
    }


def family_of(model: str) -> str:
    return next(name for name, members in FAMILIES.items() if model in members)


def finished(model: str) -> tuple[list[int], list[int]]:
    """Question sets that are done, and those that a safety filter cut short."""
    numbers = lambda file: sorted(int(p.parent.name.removeprefix("set")) for p in (confirm.RUNS / "map" / model).glob(f"set*/{file}"))
    return numbers("set.json"), numbers("void.json")


def missing(model: str) -> list[int]:
    done, void = finished(model)
    if len(void) > MOST_REPLACED:
        return []  # this model can't be measured
    return [n for n in range(1, SETS + len(void) + 1) if n not in done + void]


def run(args) -> None:
    exam = confirm.load(confirm.PUZZLES | confirm.TRANSFER)
    names = list(RESIT if args.model in CONTESTANTS else exam)
    model = (CONTESTANTS | EARLIER)[args.model]("medium")
    model.max_tokens = model.max_tokens or LONGEST_ANSWER
    player = Player(model, Meter(args.max_calls or round(1.1 * (SETS + MOST_REPLACED) * len(names) * CALLS)))

    def one(number: int) -> None:
        folder = confirm.RUNS / "map" / args.model / f"set{number}"
        try:
            run_set(Bench(folder, player, exam, args.jobs, vault=confirm.VAULT), number, names)
            print(f"{time.strftime('%H:%M')} set {number} is finished", flush=True)
        except Refused as exc:  # not sent again: the set is replaced by the next one
            _save(folder / "void.json", {"why": str(exc), "at": time.strftime("%Y-%m-%d %H:%M")})
            print(f"{time.strftime('%H:%M')} set {number} was cut short by a safety filter", flush=True)

    while todo := missing(args.model):
        with ThreadPoolExecutor(args.at_once) as pool:
            list(pool.map(one, todo))
    print("Nothing is left to do for this model.")


def status(args) -> None:
    for model in FAMILIES[family_of(args.model)]:
        done, void = finished(model)
        print(f"{model}: finished {done or 'none'}, cut short {void or 'none'}, left {missing(model) or 'none'}")


def part_b(model: str) -> dict[int, dict]:
    """The original coach's exam in Part B, by question set, in the form of run_set. Its share of empty answers comes from the same jobs."""
    sets = {}
    for number in [n for n in confirm.finished(model)[0] if n <= SETS + MOST_REPLACED]:
        folder = confirm.RUNS / model / f"pair{number}"
        pair = _load(folder / "pair.json")
        answers = [a for w in pair["exam"]["real"][0] for a in answers_in(folder / "shared" / f"exam-{w}-gen0")]
        sets[number] = {"set": number, "exam": pair["exam"]["real"][0], "tiers": pair["tiers"]["real"][0], "output_tokens": pair["output_tokens"]["real"][0],
                        "answers": len(answers), "empty": sum(not a.strip() for a in answers)}
    return sets


def open_results(args) -> None:
    family = family_of(args.model)
    if not (confirm.RESULTS / f"{family}.json").exists():
        raise SystemExit("Part B of the newest model is not open yet.")
    if left := {m: missing(m) for m in FAMILIES[family] if missing(m)}:
        raise SystemExit(f"Not finished: {left}. The whole family is opened together.")
    read = lambda model: [_load(confirm.RUNS / "map" / model / f"set{n}" / "set.json") for n in finished(model)[0]]
    newest, resit = part_b(family), {s["set"]: s["exam"] for s in read(family)}
    models = [{"model": m, "released": day, "sets": list(newest.values()) if m == family else read(m)} for m, day in FAMILIES[family].items()]
    again = [sum(score - newest[n]["exam"][w] for w, score in scores.items()) / len(scores) for n, scores in resit.items() if n in newest]
    result = {"benchmark": f"{confirm.EDITION} model map", "family": family, **claims(models, again),
              "for_comparison": {"gain_of_five_rewrites_in_part_b_points": _load(confirm.RESULTS / f"{family}.json")["gain_points"]},
              "cut_short": {m: finished(m)[1] for m in FAMILIES[family] if finished(m)[1]}, "sets": {m["model"]: m["sets"] for m in models}}
    _save(confirm.RESULTS / f"{family}-model-map.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "sets"}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m sing.model_map")
    commands = parser.add_subparsers(required=True)
    for name, go in (("run", run), ("status", status), ("open", open_results)):
        command = commands.add_parser(name)
        command.add_argument("model", choices=[m for members in FAMILIES.values() for m in members])
        if go is run:
            command.add_argument("--at-once", type=int, default=2, help="question sets side by side")
            command.add_argument("--jobs", type=int, default=6, help="jobs side by side, per question set")
            command.add_argument("--max-calls", type=int, help="hard limit on model calls for this command")
        command.set_defaults(go=go)
    args = parser.parse_args()
    try:
        args.go(args)
    except (BudgetSpent, CallFailed, PlanLimit) as exc:
        raise SystemExit(f"Stopped: {exc}\nNothing was scored as wrong. Run the same command to continue.") from None


if __name__ == "__main__":
    main()
