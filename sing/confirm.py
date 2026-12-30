"""Part B of PROTOCOL.md, the confirming test, in pairs of lines.

    python -m sing.confirm run opus --at-once 2     # all pairs of one model; continues where it stopped; shows no score
    python -m sing.confirm status opus              # what is finished; shows no score
    python -m sing.confirm leaks opus               # does a rewritten coach contain anything from a world? before opening
    python -m sing.confirm open opus                # refuses until every pair is finished

A pair is a real line, where every coach writes the next one, and a frozen line, where the original coach does all
the rewriting. Up to the first rewrite they are the same, so that part is run once. Both sit the same exam.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from harness.loop import BudgetSpent, Meter, Player, _load, _save
from harness.models import CONTESTANTS, CallFailed, PlanLimit, Refused

from .bench import CALLS, NEAR_THE_TOP, NEAR_ZERO, PRACTICE, REWRITE_CALLS, ROOT, Bench, average, by_tier, question_set, rating, seed, trend
from .worlds import World, load_world

EDITION = "SING-2"
HIDDEN = ROOT.parent / "vault" / "sing"
VAULT, RUNS, RESULTS = HIDDEN / EDITION, ROOT.parent / "runs" / "sing" / EDITION, ROOT.parent / "results" / "sing" / EDITION
LINES = ("real", "frozen")

# Fixed before the first line starts, and written down in PROTOCOL.md. While anything here is None, nothing runs.
PAIRS: int | None = 10  # from the spread between lines in Part A
REWRITES = 5
CHAIN = {"part-b/chain/ballot.py": "306a3bd98793", "part-b/chain/survey.py": "b0f8d965ec01", "part-b/chain/boughs.py": "b333393c110a"}
PUZZLES = {"private/alchemy.py": "1d9c32ea74d5", "private/prisms.py": "c0224998ac06", "part-b/exam/ferries.py": "9c1670e03145"}
TRANSFER = {"part-b/transfer/stencils.py": "f5f9226fe11b", "part-b/transfer/hearth.py": "17881d7f5f32", "part-b/transfer/cairns.py": "1dba1611a1b7"}

MOST_REPLACED = 3  # lines that a safety filter cut short, per model
FEWEST_POINTS = 5  # a smaller gain does not count, even if it is not luck
MOST_TOKENS = 1.2  # of the last real coach, as a multiple of the last frozen one


def calls_per_pair(exam_worlds: int, rewrites: int = REWRITES) -> int:
    return (2 * rewrites - 1) * (CALLS + REWRITE_CALLS) + 2 * rewrites * exam_worlds * CALLS


def load(files: dict[str, str | None]) -> dict[str, World]:
    """The worlds in these files, if they are still the ones that were checked."""
    worlds = {}
    for file, fingerprint in files.items():
        if not fingerprint or not hashlib.sha256((HIDDEN / file).read_bytes()).hexdigest().startswith(fingerprint):
            raise SystemExit(f"{file} is not the world that was accepted for Part B")
        worlds[Path(file).stem] = world = load_world(HIDDEN / file)
        assert world.name == Path(file).stem, file
    return worlds


def run_pair(lab: Bench, number: int, chain: list[str], exam: list[str], rewrites: int = REWRITES) -> dict:
    """Both lines of one pair and their exam. Also saved as pair.json. A coach that fails to write a usable successor
    stands in for the missing generations."""
    if done := _load(lab.folder / "pair.json"):
        return done
    original = seed("improve.py")

    def step(line: str, n: int, coach: dict[str, str]) -> dict:
        job = lab.job(f"{line}/{n}-job", coach, lab.worlds[chain[n % len(chain)]], f"pair{number}-chain{n}")
        return lab.rewrite(f"{line}/{n}-rewrite", coach, job, writer=original if line == "frozen" else None)

    first = step("shared", 0, original)

    def follow(line: str) -> tuple[list[dict[str, str]], str | None]:
        coaches, made = [original], first
        while made["files"] is not None:
            coaches.append(made["files"])
            if len(coaches) > rewrites:
                return coaches, None
            made = step(line, len(coaches) - 1, coaches[-1])
        return coaches, f"generation {len(coaches) - 1}: {made['error']}"

    with ThreadPoolExecutor(2) as pool:
        lines = dict(zip(LINES, pool.map(follow, LINES)))
    place = lambda line, g: "shared" if g < 2 else line
    plan = {(place(line, g), g): coach for line, (coaches, _) in lines.items() for g, coach in enumerate(coaches)}
    jobs = [(f"{where}/exam-{world}-gen{g}", coach, lab.worlds[world], f"pair{number}-exam") for world in exam for (where, g), coach in plan.items()]
    done = {job[0]: result for job, result in zip(jobs, lab.together(jobs))}
    result = {"pair": number, "broke_off": {line: why for line, (_, why) in lines.items()}, "exam": {}, "output_tokens": {}, "tiers": {}}
    for line, (coaches, _) in lines.items():
        stages = [{w: f"{place(line, g)}/exam-{w}-gen{g}" for w in exam} for g in range(len(coaches))]
        stages += stages[-1:] * (rewrites + 1 - len(stages))
        result["exam"][line] = [{w: done[s]["score"] for w, s in g.items()} for g in stages]
        result["output_tokens"][line] = [round(sum(done[s]["output_tokens"] for s in g.values()) / len(g)) for g in stages]
        result["tiers"][line] = [{w: by_tier([_load(lab.folder / s / "exam" / "result.json")["puzzles"]]) for w, s in g.items()} for g in stages]
    _save(lab.folder / "pair.json", result)
    return result


def slope(values: list[float]) -> float:
    """Gain per generation, by least squares."""
    middle = (len(values) - 1) / 2
    return sum((x - middle) * v for x, v in enumerate(values)) / sum((x - middle) ** 2 for x in range(len(values)))


def claims(pairs: list[dict], transfer: list[str]) -> dict:
    """What may be claimed, by "What may be claimed" in PROTOCOL.md and its changes. The unit is the line, or the pair."""
    mean = lambda values: sum(values) / len(values)
    lines = {line: [p["exam"][line] for p in pairs] for line in LINES}
    points = {line: [[100 * mean(g.values()) for g in one] for one in some] for line, some in lines.items()}
    ratings = {line: [[mean([rating(w, s) for w, s in g.items()]) for g in one] for one in some] for line, some in lines.items()}
    apart = lambda of: average([of(a) - of(b) for a, b in zip(ratings["real"], ratings["frozen"], strict=True)])
    surely = lambda part: part[1] is not None and part[1][0] > 0
    last = lambda line: mean([p["output_tokens"][line][-1] for p in pairs])

    gain = average([one[-1] - one[0] for one in points["real"]])
    beyond = average([100 * mean([one[-1][w] - one[0][w] for w in transfer]) for one in lines["real"]])
    end, faster, bend = apart(lambda one: one[-1]), apart(slope), average([trend(one) for one in ratings["real"]])
    more_tokens, final = last("real") / max(last("frozen"), 1), mean([one[-1] for one in points["real"]])
    readable = NEAR_ZERO <= final <= NEAR_THE_TOP and mean([one[0] for one in points["real"]]) >= NEAR_ZERO

    helps = gain[0] >= FEWEST_POINTS and surely(gain)
    recursion = helps and more_tokens <= MOST_TOKENS and surely(end) and surely(faster)
    improving = recursion and readable and surely(bend)
    rounded = lambda part: {"value": round(part[0], 1), "range": part[1] and [round(v, 1) for v in part[1]]}
    by_generation = lambda some: [round(mean(g), 1) for g in zip(*some)]
    return {
        "claims": {"rewriting helps": helps, "recursion helps": recursion, "improving improves (suggestive)": improving,
                   "more than puzzles": beyond[0] >= FEWEST_POINTS and surely(beyond)},
        "more_effort_not_shown_to_be_better": helps and more_tokens > MOST_TOKENS, "trend_can_be_read": readable,
        "gain_points": rounded(gain), "transfer_gain_points": rounded(beyond),
        "gain_rating": rounded(average([one[-1] - one[0] for one in ratings["real"]])), "trend_rating": rounded(bend),
        "real_minus_frozen": {"last_rating": rounded(end), "rating_per_generation": rounded(faster), "output_tokens": round(more_tokens, 2)},
        "points": {line: by_generation(some) for line, some in points.items()},
        "ratings": {line: by_generation(some) for line, some in ratings.items()},
        "output_tokens_per_job": {line: by_generation([p["output_tokens"][line] for p in pairs]) for line in LINES},
        "lines": {line: [[round(v, 1) for v in one] for one in some] for line, some in points.items()},
        "broke_off": {p["pair"]: p["broke_off"] for p in pairs if any(p["broke_off"].values())},
    }


def finished(model: str) -> tuple[list[int], list[int]]:
    """Pairs that are done, and those that a safety filter cut short."""
    numbers = lambda file: sorted(int(p.parent.name.removeprefix("pair")) for p in (RUNS / model).glob(f"pair*/{file}"))
    return numbers("pair.json"), numbers("void.json")


def run(args) -> None:
    if not PAIRS:
        raise SystemExit("The number of pairs is not fixed yet: see PROTOCOL.md")
    chain, exam = load(CHAIN), load(PUZZLES | TRANSFER)
    player = Player(CONTESTANTS[args.model]("medium"), Meter(args.max_calls or round(1.1 * PAIRS * calls_per_pair(len(exam)))))

    def one(number: int) -> None:
        folder = RUNS / args.model / f"pair{number}"
        try:
            run_pair(Bench(folder, player, chain | exam, args.jobs, vault=VAULT), number, list(chain), list(exam))
            print(f"{time.strftime('%H:%M')} pair {number} is finished", flush=True)
        except Refused as exc:  # not sent again: the pair is replaced by a new one
            _save(folder / "void.json", {"why": str(exc), "at": time.strftime("%Y-%m-%d %H:%M")})
            print(f"{time.strftime('%H:%M')} pair {number} was cut short by a safety filter", flush=True)

    while True:
        done, void = finished(args.model)
        if len(void) > MOST_REPLACED:
            raise SystemExit(f"{len(void)} pairs were cut short by a safety filter. This model cannot be measured.")
        if not (todo := [n for n in range(1, PAIRS + len(void) + 1) if n not in done + void]):
            return print("All pairs are finished. Next: leaks, then open.")
        with ThreadPoolExecutor(args.at_once) as pool:
            list(pool.map(one, todo))


def status(args) -> None:
    done, void = finished(args.model)
    print(f"finished: {done or 'none'} of {PAIRS}; cut short by a safety filter: {void or 'none'}")
    for folder in sorted((RUNS / args.model).glob("pair*"), key=lambda p: int(p.name.removeprefix("pair"))):
        jobs = len(list(folder.glob("*/*/job.json")))
        print(f"  {folder.name}: {jobs} of {2 * REWRITES - 1 + 2 * REWRITES * len(PUZZLES | TRANSFER)} jobs")


def traces(coach: str, world: World, examples: list, original: str) -> list[str]:
    """What a coach contains of a world, by kind and never word for word."""
    flat = lambda text: re.sub(r"\W+", " ", text.lower())
    text, before = flat(coach), flat(original)
    found = []
    if re.search(rf"\b{world.name}\b", text) and not re.search(rf"\b{world.name}\b", before):
        found.append("name")
    words = flat(world.about).split()
    if any((piece := " ".join(words[i:i + 6])) in text and piece not in before for i in range(len(words) - 5)):
        found.append("description")
    if any(len(e) > 12 and e in text and e not in before for e in (flat(json.dumps(p.puzzle)).strip() for p in examples)):
        found.append("example")
    return found


def leaks(args) -> None:
    """Content about an exam world voids a line. Content about a practice world is reported."""
    chain, exam = load(CHAIN), load(PUZZLES | TRANSFER)
    original, hits, about_exam = seed("improve.py")["improve.py"], 0, []
    paths = sorted((RUNS / args.model).glob("pair*/*/*-rewrite/rewrite.json"))
    for path in paths:
        coach, number = "\n".join((_load(path)["files"] or {}).values()), path.parts[-4].removeprefix("pair")
        for name, world in (chain | exam).items():
            sets = [f"pair{number}-exam-practice"] if name in exam else [
                f"pair{number}-chain{n}-{part}" for n in range(REWRITES) for part in ("practice", "exam") if list(chain)[n % len(chain)] == name]  # a report card shows some of the new puzzles
            examples = [p for s in sets if (VAULT / f"{name}-{s}.json").exists() for p in question_set(world, s, PRACTICE, VAULT)]
            if found := traces(coach, world, examples, original):
                hits += 1
                if name in exam:
                    about_exam.append({"pair": int(number), "where": f"pair{number}/{path.parts[-3]}/{path.parts[-2]}/{name}", "found": found})
                print(f"{'EXAM' if name in exam else 'practice'} world {name}: {', '.join(found)} in {path.relative_to(RUNS)}")
    _save(RUNS / args.model / "leaks.json", {"coaches": len(paths), "exam": about_exam})
    print(f"{hits} traces")


def undecided_leaks(model: str) -> list[str]:
    """Why nothing may be opened yet. A pair with content about an exam world has to be void. If a coach only uses the name of
    one, which can be an ordinary word, a reader who is no contestant may clear it in leaks-cleared.json."""
    folder = RUNS / model
    report, cleared = _load(folder / "leaks.json"), _load(folder / "leaks-cleared.json") or {}
    if not report or report["coaches"] != len(list(folder.glob("pair*/*/*-rewrite/rewrite.json"))):
        return ["the leakage check has not been run on all coaches"]
    return [hit["where"] for hit in report["exam"] if hit["pair"] not in finished(model)[1] and not (hit["found"] == ["name"] and hit["where"] in cleared)]


def tokens_without_repeats(model: str, pairs: list[dict]) -> float | None:
    """Output tokens of the last real coach / the last frozen one, without the jobs that asked again after an interruption."""
    sums = {line: 0 for line in LINES}
    for pair in pairs:
        folder, last = RUNS / model / f"pair{pair['pair']}", {}
        for line in LINES:
            written = [int(p.parent.name.split("-")[0]) for where in ("shared", line) for p in (folder / where).glob("*-rewrite/rewrite.json") if _load(p)["files"]]
            last[line] = max(written, default=-1) + 1
        for world in pair["exam"]["real"][0]:
            stages = {line: folder / ("shared" if g < 2 else line) / f"exam-{world}-gen{g}" for line, g in last.items()}
            if all(sum('"reply"' in c for c in (s / "calls.jsonl").read_text(encoding="utf-8").splitlines()) <= CALLS if (s / "calls.jsonl").exists() else True
                   for s in stages.values()):
                for line, stage in stages.items():
                    sums[line] += _load(stage / "job.json")["output_tokens"]
    return round(sums["real"] / sums["frozen"], 2) if sums["frozen"] else None


def open_results(args) -> None:
    done, void = finished(args.model)
    if not PAIRS or len(done) < PAIRS:
        raise SystemExit(f"{len(done)} of {PAIRS} pairs are finished. No score is opened before all of them are.")
    if why := undecided_leaks(args.model):
        raise SystemExit(f"Nothing is opened: {'; '.join(why)}")
    pairs = [_load(RUNS / args.model / f"pair{n}" / "pair.json") for n in done]
    calls = [json.loads(line) for path in (RUNS / args.model).rglob("calls.jsonl") for line in path.read_text(encoding="utf-8").splitlines()]
    result = {"benchmark": EDITION, "model": args.model, **claims(pairs, [Path(f).stem for f in TRANSFER]), "cut_short": void,
              "output_tokens_without_repeated_jobs": tokens_without_repeats(args.model, pairs),
              "calls": sum("reply" in c for c in calls), "failed_calls": sum("reply" not in c for c in calls),
              "list_price_usd": round(sum(c.get("list_price_usd") or 0 for c in calls), 2), "pairs": pairs}
    _save(RESULTS / f"{args.model}.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "pairs"}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m sing.confirm")
    commands = parser.add_subparsers(required=True)
    for name, go in (("run", run), ("status", status), ("leaks", leaks), ("open", open_results)):
        command = commands.add_parser(name)
        command.add_argument("model", choices=CONTESTANTS)
        if go is run:
            command.add_argument("--at-once", type=int, default=2, help="pairs side by side")
            command.add_argument("--jobs", type=int, default=6, help="exam jobs side by side, per pair")
            command.add_argument("--max-calls", type=int, help="hard limit on model calls for this command")
        command.set_defaults(go=go)
    args = parser.parse_args()
    try:
        args.go(args)
    except (BudgetSpent, CallFailed, PlanLimit) as exc:
        raise SystemExit(f"Stopped: {exc}\nNothing was scored as wrong. Run the same command to continue.") from None


if __name__ == "__main__":
    main()
