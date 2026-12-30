"""The report-card test of REPORT-CARD.md: the same chain and exam as Part B, but with real feedback before every rewrite.

    python -m sing.report_card run opus      # needs the finished pairs of sing.confirm; shows no score
    python -m sing.report_card status opus
    python -m sing.report_card open opus     # refuses until every line is finished and Part B is open

Every pair of Part B gets one more line. It starts from the same original coach and the same first job. What differs is the
record that a coach gets when it rewrites itself.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from harness.loop import BudgetSpent, Meter, Player, _load, _save
from harness.models import CONTESTANTS, CallFailed, PlanLimit, Refused

from . import confirm
from .bench import CALLS, NEAR_THE_TOP, NEAR_ZERO, QUESTIONS, REWRITE_CALLS, Bench, average, by_tier, question_set, rating, seed, trend
from .worlds import LEVELS

MISSED_PER_LEVEL = 2  # puzzles shown from each level
LONGEST = 2_000  # characters of a wrong answer that are shown
FEWEST_LINES = 8  # with fewer finished lines nothing is claimed
RESIT = ("alchemy", "ferries")  # the original coach sits these again, to see whether the model has changed since Part B

NOTE = ("missed_puzzles: some of the new puzzles that your solver got wrong, with what it said; the right answers are left out. "
        "improver_before_you: the improver that wrote you did the same job in the same world with the same puzzles. One job each, so "
        "a difference of less than 0.1 is often luck. earlier_generations: the same numbers for the improvers before you. Every "
        "generation worked in another world, so scores of different generations do not compare. What counts is still how "
        "well the next improver does in worlds that nobody has seen.")


def calls_per_line(exam_worlds: int, rewrites: int = confirm.REWRITES) -> int:
    return rewrites * REWRITE_CALLS + 2 * (rewrites - 1) * CALLS + (rewrites * exam_worlds + len(RESIT)) * CALLS


def marks(lab: Bench, stage: str, job: dict) -> dict:
    """The numbers of one job, as they appear on the card."""
    tiers = by_tier([_load(lab.folder / stage / "exam" / "result.json")["puzzles"]])
    return {"score_on_new_puzzles": round(job["score"], 3), "score_by_level": [t / 100 for t in tiers], "drafts": job["tries"], "error": job["error"]}


def card(lab: Bench, stage: str, job: dict, before: dict | None, earlier: list[dict], questions: str) -> dict:
    """What the coach learns beyond the plain record: never a right answer, and nothing about the exam."""
    world = lab.worlds[job["world"]]
    puzzles = {p.id: p.puzzle for p in question_set(world, questions, QUESTIONS, lab.vault)}
    rows = _load(lab.folder / stage / "exam" / "result.json")["puzzles"]
    missed = []
    for level in LEVELS:
        for row in [r for r in rows if r["level"] == level and r["score"] < 1][:MISSED_PER_LEVEL]:
            said = json.dumps(row["submitted"])
            missed.append({"level": level, "puzzle": puzzles[row["id"]], "score": round(row["score"], 2),
                           "your_solver_said": row["submitted"] if len(said) <= LONGEST else said[:LONGEST] + " ..."})
    return {"note": NOTE, "world": world.about, "score_by_level": marks(lab, stage, job)["score_by_level"], "missed_puzzles": missed,
            "improver_before_you": before, "earlier_generations": earlier}


def run_line(lab: Bench, number: int, chain: list[str], exam: list[str], rewrites: int = confirm.REWRITES) -> dict:
    """The report-card line of one pair. The original coach's exam and first job are read from Part B."""
    if done := _load(lab.folder / "report.json"):
        return done
    coaches, earlier, broke_off = [seed("improve.py")], [], None
    for n in range(rewrites):
        world, sets = lab.worlds[chain[n % len(chain)]], f"pair{number}-chain{n}"
        stage, before = ("report" if n else "shared") + f"/{n}-job", None
        job = lab.job(stage, coaches[-1], world, sets)
        if n:
            parent = f"report/{n}-parent"
            before = marks(lab, parent, lab.job(parent, coaches[-2], world, sets))
        made = lab.rewrite(f"report/{n}-rewrite", coaches[-1], job, more=card(lab, stage, job, before, list(earlier), f"{sets}-exam"))
        earlier.append({"generation": n, **marks(lab, stage, job), "improver_before_it": before and before["score_on_new_puzzles"]})
        if made["files"] is None:
            broke_off = f"generation {n}: {made['error']}"
            break
        coaches.append(made["files"])
    place = lambda g, w: f"{'report' if g else 'shared'}/exam-{w}-gen{g}"
    again = [w for w in RESIT if w in exam]
    jobs = [(place(g, w), coach, lab.worlds[w], f"pair{number}-exam") for w in exam for g, coach in enumerate(coaches)]
    jobs += [(f"report/again-{w}", coaches[0], lab.worlds[w], f"pair{number}-exam") for w in again]
    done = {job[0]: result for job, result in zip(jobs, lab.together(jobs))}
    whole = [min(g, len(coaches) - 1) for g in range(rewrites + 1)]  # the last coach stands in for the missing ones
    result = {"pair": number, "broke_off": broke_off, "chain": earlier,
              "exam": [{w: done[place(g, w)]["score"] for w in exam} for g in whole],
              "output_tokens": [round(sum(done[place(g, w)]["output_tokens"] for w in exam) / len(exam)) for g in whole],
              "tiers": [{w: by_tier([_load(lab.folder / place(g, w) / "exam" / "result.json")["puzzles"]]) for w in exam} for g in whole],
              "original_again": {w: [done[place(0, w)]["score"], done[f"report/again-{w}"]["score"]] for w in again}}
    _save(lab.folder / "report.json", result)
    return result


def claims(cards: list[dict], pairs: list[dict]) -> dict:
    """By REPORT-CARD.md. cards[i] and pairs[i] belong to the same pair. The unit is the pair."""
    mean = lambda values: sum(values) / len(values)
    points = lambda line: [100 * mean(g.values()) for g in line]
    ratings = lambda line: [mean([rating(w, s) for w, s in g.items()]) for g in line]
    seen, blind = [points(c["exam"]) for c in cards], [points(p["exam"]["real"]) for p in pairs]
    apart = average([a[-1] - b[-1] for a, b in zip(seen, blind, strict=True)])
    gain, bend = average([one[-1] - one[0] for one in seen]), average([trend(ratings(c["exam"])) for c in cards])
    drift = average([100 * (new - old) for c in cards for old, new in c["original_again"].values()])
    more_tokens = mean([c["output_tokens"][-1] for c in cards]) / max(mean([p["output_tokens"]["real"][-1] for p in pairs]), 1)
    surely = lambda part: part[1] is not None and part[1][0] > 0
    enough, final = len(cards) >= FEWEST_LINES, mean([one[-1] for one in seen])
    changed = abs(drift[0]) >= confirm.FEWEST_POINTS and drift[1] is not None and not drift[1][0] <= 0 <= drift[1][1]
    readable = NEAR_ZERO <= final <= NEAR_THE_TOP and mean([one[0] for one in seen]) >= NEAR_ZERO
    helps = enough and gain[0] >= confirm.FEWEST_POINTS and surely(gain)
    better = enough and not changed and apart[0] >= confirm.FEWEST_POINTS and surely(apart)
    rounded = lambda part: {"value": round(part[0], 1), "range": part[1] and [round(v, 1) for v in part[1]]}
    judged = [e["score_on_new_puzzles"] - e["improver_before_it"] for c in cards for e in c["chain"] if e["improver_before_it"] is not None]
    return {
        "claims": {"feedback helps": better and more_tokens <= confirm.MOST_TOKENS, "rewriting helps, with a report card": helps,
                   "speeding up, with a report card (suggestive, cause open)": helps and readable and surely(bend)},
        "more_effort_not_shown_to_be_better": better and more_tokens > confirm.MOST_TOKENS,
        "model_seems_to_have_changed": changed, "trend_can_be_read": readable, "lines": len(cards),
        "report_card_minus_blind_points": rounded(apart), "gain_points": rounded(gain), "trend_rating": rounded(bend),
        "original_again_minus_before_points": rounded(drift), "output_tokens_compared_with_blind": round(more_tokens, 2),
        "points": {"report card": [round(mean(g), 1) for g in zip(*seen)], "blind": [round(mean(g), 1) for g in zip(*blind)]},
        "coach_against_the_one_before_it_in_practice": rounded(average([100 * v for v in judged])) if judged else None,
        "each_line": [[round(v, 1) for v in one] for one in seen], "broke_off": {c["pair"]: c["broke_off"] for c in cards if c["broke_off"]},
    }


def finished(model: str) -> tuple[list[int], list[int]]:
    numbers = lambda file: sorted(int(p.parent.name.removeprefix("pair")) for p in (confirm.RUNS / model).glob(f"pair*/{file}"))
    return numbers("report.json"), numbers("report-void.json")


def run(args) -> None:
    pairs, _ = confirm.finished(args.model)
    if not confirm.PAIRS or len(pairs) < confirm.PAIRS:
        raise SystemExit(f"{len(pairs)} of {confirm.PAIRS} pairs of Part B are finished. This test continues from them.")
    chain, exam = confirm.load(confirm.CHAIN), confirm.load(confirm.PUZZLES | confirm.TRANSFER)
    player = Player(CONTESTANTS[args.model]("medium"), Meter(args.max_calls or round(1.1 * len(pairs) * calls_per_line(len(exam)))))

    def one(number: int) -> None:
        folder = confirm.RUNS / args.model / f"pair{number}"
        try:
            run_line(Bench(folder, player, chain | exam, args.jobs, vault=confirm.VAULT), number, list(chain), list(exam))
            print(f"{time.strftime('%H:%M')} line {number} is finished", flush=True)
        except Refused as exc:  # not sent again
            _save(folder / "report-void.json", {"why": str(exc), "at": time.strftime("%Y-%m-%d %H:%M")})
            print(f"{time.strftime('%H:%M')} line {number} was cut short by a safety filter", flush=True)

    done, void = finished(args.model)
    with ThreadPoolExecutor(args.at_once) as pool:
        list(pool.map(one, [n for n in pairs if n not in done + void]))


def status(args) -> None:
    done, void = finished(args.model)
    print(f"finished: {done or 'none'} of {confirm.PAIRS}; cut short by a safety filter: {void or 'none'}")


def open_results(args) -> None:
    pairs, _ = confirm.finished(args.model)
    done, void = finished(args.model)
    if not pairs or set(done + void) != set(pairs) or not (confirm.RESULTS / f"{args.model}.json").exists():
        raise SystemExit(f"{len(done)} of {len(pairs)} lines are finished. They are opened together, and after Part B.")
    read = lambda n, file: _load(confirm.RUNS / args.model / f"pair{n}" / file)
    cards = [read(n, "report.json") for n in done]
    result = {"benchmark": f"{confirm.EDITION} report card", "model": args.model, **claims(cards, [read(n, "pair.json") for n in done]), "cut_short": void, "cards": cards}
    _save(confirm.RESULTS / f"{args.model}-report-card.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "cards"}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m sing.report_card")
    commands = parser.add_subparsers(required=True)
    for name, go in (("run", run), ("status", status), ("open", open_results)):
        command = commands.add_parser(name)
        command.add_argument("model", choices=CONTESTANTS)
        if go is run:
            command.add_argument("--at-once", type=int, default=2, help="lines side by side")
            command.add_argument("--jobs", type=int, default=6, help="exam jobs side by side, per line")
            command.add_argument("--max-calls", type=int, help="hard limit on model calls for this command")
        command.set_defaults(go=go)
    args = parser.parse_args()
    try:
        args.go(args)
    except (BudgetSpent, CallFailed, PlanLimit) as exc:
        raise SystemExit(f"Stopped: {exc}\nNothing was scored as wrong. Run the same command to continue.") from None


if __name__ == "__main__":
    main()
