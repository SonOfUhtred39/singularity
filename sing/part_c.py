"""Part C of PROTOCOL.md: which kind of change made the rewritten coaches better?

    python -m sing.part_c lock      # fixes all versions by their hashes; only before the first exam
    python -m sing.part_c run       # continues where it stopped; shows no score
    python -m sing.part_c status    # what is finished; shows no score
    python -m sing.part_c open      # refuses until every version has sat its whole exam

A version is the last coach of a real line with one kind of change put back to the original. It sits the exam of its own
pair, so the last coach and the original coach have already answered the same questions in Part B.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from harness.loop import BudgetSpent, Meter, Player, _load, _save
from harness.models import CONTESTANTS, CallFailed, PlanLimit, Refused

from . import confirm
from .bench import CALLS, Bench, average, unusable

MODEL = "opus"  # the only one with a gain to explain
KINDS = ("prompt", "search", "tools")
FEWEST_COACHES = 7  # of the 10, for each kind
HERE = confirm.RESULTS.parent / f"{confirm.EDITION}-part-c"
RUNS = confirm.RUNS / "part-c"


def versions() -> dict[tuple[int, str], dict[str, str]]:
    """All versions that could be built, by pair and kind. Pair by pair, so that no kind is examined earlier than the others."""
    found = {}
    for pair in range(1, confirm.PAIRS + 1):
        for kind in KINDS:
            if files := {p.name: p.read_text(encoding="utf-8") for p in sorted((HERE / "versions" / f"line{pair}-minus-{kind}").glob("*.py"))}:
                if problem := unusable(files, "improve.py"):
                    raise SystemExit(f"line{pair}-minus-{kind}: {problem}")
                found[pair, kind] = files
    return found


def fingerprints(some: dict[tuple[int, str], dict[str, str]]) -> dict[str, dict[str, str]]:
    return {f"line{pair}-minus-{kind}": {name: hashlib.sha256(text.encode()).hexdigest() for name, text in files.items()}
            for (pair, kind), files in some.items()}


def locked() -> dict[tuple[int, str], dict[str, str]]:
    """The versions, if they are still the ones that were locked."""
    some = versions()
    if not some or _load(HERE / "locked.json") != fingerprints(some):
        raise SystemExit("The versions are not locked, or they have changed since.")
    return some


def lock(args) -> None:
    if RUNS.exists():
        raise SystemExit("The exam has begun. Nothing can be locked again.")
    some = versions()
    _save(HERE / "locked.json", fingerprints(some))
    print({kind: sum(k == kind for _, k in some) for kind in KINDS}, hashlib.sha256((HERE / "locked.json").read_bytes()).hexdigest()[:12])


def folder_of(pair: int, kind: str) -> Path:
    return RUNS / f"pair{pair}" / f"minus-{kind}"


def sit(lab: Bench, pair: int, kind: str, coach: dict[str, str], exam: list[str]) -> dict:
    """One version sits the exam of its pair once, as its coach did in Part B."""
    if done := _load(lab.folder / "version.json"):
        return done
    done = dict(zip(exam, lab.together([(f"exam-{w}", coach, lab.worlds[w], f"pair{pair}-exam") for w in exam])))
    result = {"pair": pair, "kind": kind, "exam": {w: job["score"] for w, job in done.items()}, "errors": sum(bool(job["error"]) for job in done.values())}
    _save(lab.folder / "version.json", result)
    return result


def missing(some) -> list[tuple[int, str]]:
    return [key for key in some if not any((folder_of(*key) / file).exists() for file in ("version.json", "void.json"))]


def run(args) -> None:
    some, exam = locked(), confirm.load(confirm.PUZZLES | confirm.TRANSFER)
    player = Player(CONTESTANTS[MODEL]("medium"), Meter(args.max_calls or round(1.1 * len(some) * len(exam) * CALLS)))

    def one(key: tuple[int, str]) -> None:
        pair, kind = key
        try:
            sit(Bench(folder_of(pair, kind), player, exam, args.jobs, vault=confirm.VAULT), pair, kind, some[key], list(exam))
            print(f"{time.strftime('%H:%M')} pair {pair} without {kind} is finished", flush=True)
        except Refused as exc:  # not sent again: this coach is left out for this kind
            _save(folder_of(pair, kind) / "void.json", {"why": str(exc), "at": time.strftime("%Y-%m-%d %H:%M")})
            print(f"{time.strftime('%H:%M')} pair {pair} without {kind} was cut short by a safety filter", flush=True)

    with ThreadPoolExecutor(args.at_once) as pool:
        list(pool.map(one, missing(some)))
    print("All versions are finished. Next: open.")


def status(args) -> None:
    some = locked()
    left, jobs = missing(some), len(list(RUNS.glob("pair*/*/exam-*/job.json")))
    void = [f"{p.parent.parent.name} {p.parent.name}" for p in RUNS.glob("pair*/*/void.json")]
    print(f"versions finished: {len(some) - len(left)} of {len(some)}; jobs: {jobs} of {6 * len(some)}; cut short by a safety filter: {void or 'none'}")


def tokens(stage: Path) -> int | None:
    """Output tokens of one job, or None if it asked again after an interruption."""
    path = stage / "calls.jsonl"
    answers = [c for c in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if "reply" in c] if path.exists() else []
    return sum(c.get("output_tokens") or 0 for c in answers) if len(answers) <= CALLS else None


def part(value: tuple[float, list[float] | None]) -> dict:
    return {"value": round(value[0], 1), "range": value[1] and [round(v, 1) for v in value[1]]}


def causes(rows: list[dict], transfer: list[str]) -> dict:
    """By kind: what the last coaches lose without it. Each row is one version with the scores of its own coach ("last") and of the
    original coach ("first") on the same questions, and pairs of output tokens (without the kind, with it)."""
    result = {}
    for kind in KINDS:
        some = [r for r in rows if r["kind"] == kind]
        points = lambda r, whose, worlds: 100 * sum(r[whose][w] for w in worlds) / len(worlds)
        lost = lambda pick: part(average([points(r, "last", pick(r)) - points(r, "exam", pick(r)) for r in some]))
        if len(some) < FEWEST_COACHES:
            result[kind] = {"coaches": len(some), "reading": "can't be separated"}
            continue
        loss = average([points(r, "last", r["exam"]) - points(r, "exam", r["exam"]) for r in some])
        pairs = [t for r in some for t in r["tokens"]]
        result[kind] = {
            "coaches": len(some), "reading": "a cause" if loss[0] >= confirm.FEWEST_POINTS and loss[1][0] > 0 else "not shown to be a cause",
            "loss_points": part(loss), "loss_by_pair": [round(points(r, "last", r["exam"]) - points(r, "exam", r["exam"]), 1) for r in some],
            "still_better_than_the_original_by": part(average([points(r, "exam", r["exam"]) - points(r, "first", r["exam"]) for r in some])),
            "output_tokens_with_it_1": round(sum(a for a, _ in pairs) / sum(b for _, b in pairs), 2) if pairs else None,
            # only to look at: nothing is claimed from these two
            "loss_in_puzzles": lost(lambda r: [w for w in r["exam"] if w not in transfer]), "loss_in_transfer": lost(lambda r: transfer)}
    return result


def open_results(args) -> None:
    some = locked()
    if left := missing(some):
        raise SystemExit(f"{len(left)} of {len(some)} versions are not finished. No score is opened before all of them are.")
    if not (confirm.RESULTS / f"{MODEL}.json").exists():
        raise SystemExit("Part B is not open yet.")
    rows = []
    for pair, kind in some:
        if not (version := _load(folder_of(pair, kind) / "version.json")):
            continue
        before = _load(confirm.RUNS / MODEL / f"pair{pair}" / "pair.json")["exam"]["real"]
        spent = [(tokens(folder_of(pair, kind) / f"exam-{w}"), tokens(confirm.RUNS / MODEL / f"pair{pair}" / "real" / f"exam-{w}-gen{confirm.REWRITES}")) for w in version["exam"]]
        rows.append({**version, "last": before[-1], "first": before[0], "tokens": [t for t in spent if None not in t]})
    result = {"benchmark": f"{confirm.EDITION} part C", "model": MODEL, "kinds": causes(rows, [Path(f).stem for f in confirm.TRANSFER]),
              "cut_short": [f"pair {p} without {k}" for p, k in some if (folder_of(p, k) / "void.json").exists()], "versions": rows}
    _save(HERE / f"{MODEL}.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "versions"}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m sing.part_c")
    commands = parser.add_subparsers(required=True)
    for name, go in (("lock", lock), ("run", run), ("status", status), ("open", open_results)):
        command = commands.add_parser(name)
        if go is run:
            command.add_argument("--at-once", type=int, default=2, help="versions side by side")
            command.add_argument("--jobs", type=int, default=6, help="jobs side by side, per version")
            command.add_argument("--max-calls", type=int, help="hard limit on model calls for this command")
        command.set_defaults(go=go)
    args = parser.parse_args()
    try:
        args.go(args)
    except (BudgetSpent, CallFailed, PlanLimit) as exc:
        raise SystemExit(f"Stopped: {exc}\nNothing was scored as wrong. Run the same command to continue.") from None


if __name__ == "__main__":
    main()
