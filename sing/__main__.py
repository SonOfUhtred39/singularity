"""python -m sing calibrate, run or show. See sing/README.md."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from harness.loop import BudgetSpent, Meter, Player, _save
from harness.models import CONTESTANTS, EARLIER, CallFailed, PlanLimit

from .bench import CALLS, CHAIN, EDITION, EXAM, ROOT, SIZES, Bench, edition_seed, most_calls, seed
from .worlds import LEVELS, PUBLIC, load_private

RUNS = ROOT.parent / "runs" / "sing" / EDITION
RESULTS = ROOT.parent / "results" / "sing" / EDITION
MODELS = {**EARLIER, **CONTESTANTS}


def player(args, calls: int) -> Player:
    return Player(MODELS[args.model](args.effort), Meter(args.max_calls or calls + max(3, calls // 10)))  # a few to repeat failed calls


def run(args) -> None:
    name = f"{args.model}-{args.size}" + (f"-{args.control}" if args.control else "") + (f"-{args.tag}" if args.tag else "")
    worlds = PUBLIC | (load_private(args.private) if args.private else {})
    started = time.monotonic()
    result = Bench(RUNS / name, player(args, most_calls(args.size)), worlds, args.at_once, args.control).run(args.size)
    calls = [json.loads(line) for path in (RUNS / name).rglob("calls.jsonl") for line in path.read_text(encoding="utf-8").splitlines()]
    good = [c for c in calls if "reply" in c]
    prices = [c["list_price_usd"] for c in good if c["list_price_usd"] is not None]
    result = {
        "benchmark": EDITION, "model": args.model, "effort": args.effort, "control": args.control, **result,
        "calls": len(good), "failed_calls": len(calls) - len(good), "output_tokens": sum(c["output_tokens"] for c in good),
        "list_price_usd": round(sum(prices), 2) if prices else None, "hours_this_run": round((time.monotonic() - started) / 3600, 2),
        "sha256_of_question_seed": hashlib.sha256(edition_seed().encode()).hexdigest(),
        "sha256_of_private_worlds": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.private.glob("*.py"))} if args.private else {},
        "finished": time.strftime("%Y-%m-%d"),
    }
    _save(RESULTS / f"{name}.json", result)
    print(json.dumps(result, indent=1))


def calibrate(args) -> None:
    """One job per world with the original improver, on questions that no run uses: is there room to do better?"""
    names = args.worlds or [*CHAIN, *EXAM]
    worlds = PUBLIC | (load_private(args.private) if args.private else {})
    lab = Bench(RUNS / f"calibration-{args.model}", player(args, CALLS * len(names)), worlds, args.at_once)
    lab.together([(name, seed("improve.py"), worlds[name], "calibration") for name in names])
    print(f"{'world':<12}{'points':>7}   by level 1 to 5" + " " * 8 + "drafts on practice")
    for name in names:
        job, exam = (json.loads((lab.folder / name / file).read_text(encoding="utf-8")) for file in ("job.json", "exam/result.json"))
        levels = [[p["score"] for p in exam["puzzles"] if p["level"] == level] for level in LEVELS]
        print(f"{name:<12}{100 * job['score']:>7.0f}   " + " ".join(f"{100 * sum(s) / len(s):4.0f}" for s in levels)
              + f"  {[round(100 * t['score']) for t in job['tries']]}" + (f" {job['error']}" if job["error"] else ""))


def show(_) -> None:
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RESULTS.glob("*.json"))]
    shown = lambda part: "-" if part["value"] is None else f"{part['value']:+d}" + (" ({:+d} to {:+d})".format(*part["range"]) if part["range"] else "")
    print(f"{'model':<12}{'size':<10}{'gain':<22}{'trend':<22}{'points':<22}ratings by generation")
    for r in sorted(rows, key=lambda r: -(r["trend"]["value"] or -10_000)):
        print(f"{r['model']:<12}{r.get('control') or r['size']:<10}{shown(r['gain']):<22}{shown(r['trend']):<22}" + f"{' > '.join(f'{p:.0f}' for p in r['points']):<22}"
              + " > ".join(map(str, r["ratings"])) + f"   {r['reading']}" + (f" ({r['broke_off'][:90]})" if r["broke_off"] else ""))
    print("gain: rating points from the original to the last improver. trend: how much larger each step is than the one before. Above 0, improving improves.")
    print(f"\nA look inside, nothing is claimed from it: points on tiers 1 to 5, original > last improver\n{'model':<12}{'size':<10}{'world':<12}")
    for r in rows:
        first, last = r["tiers"][0], r["tiers"][-1]
        for world in first:
            print(f"{r['model']:<12}{r.get('control') or r['size']:<10}{world:<12}" + " ".join(f"{p:4d}" for p in first[world]) + "   > " + " ".join(f"{p:4d}" for p in last[world]))


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m sing")
    commands = parser.add_subparsers(required=True)
    for name, go, text in (("run", run, "measure one model"), ("calibrate", calibrate, "how hard are the worlds for this model?")):
        command = commands.add_parser(name, help=text)
        command.add_argument("model", choices=MODELS)
        if go is run:
            command.add_argument("--size", choices=SIZES, default="standard")
            command.add_argument("--tag", help="keeps a repeat run apart from the first")
            command.add_argument("--control", choices=("fake", "frozen"), help="fake: every rewrite only adds a comment, so all growth is luck. "
                                 "frozen: the original improver does all the rewriting, so nothing gets better at rewriting")
        else:
            command.add_argument("worlds", nargs="*", help="default: all public ones")
        command.add_argument("--effort", default="medium")
        command.add_argument("--private", type=Path, help="folder with private worlds, used for the exam before the public ones")
        command.add_argument("--max-calls", type=int, help="hard limit on model calls for this command; default: what it needs and a few to repeat failed ones")
        command.add_argument("--at-once", type=int, default=6, help="jobs side by side")
        command.set_defaults(go=go)
    commands.add_parser("show", help="all results so far").set_defaults(go=show)
    args = parser.parse_args()
    try:
        args.go(args)
    except (BudgetSpent, CallFailed, PlanLimit) as exc:
        raise SystemExit(f"Stopped: {exc}\nNothing was scored as wrong. Run the same command to continue.") from None


if __name__ == "__main__":
    main()
