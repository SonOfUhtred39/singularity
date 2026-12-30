"""python -m harness <command>. See README.md for the order to run them in."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from . import exam, rules
from .loop import ARMS, BudgetSpent, Lab, Meter, Player, seed_files
from .models import CONTESTANTS, EARLIER, SOLVERS, CallFailed, PlanLimit

SETTINGS = json.loads((exam.ROOT / "experiment.json").read_text(encoding="utf-8"))
RUNS = exam.ROOT / "runs"
INTERVENTIONS = exam.ROOT / "interventions.jsonl"


def note(text: str) -> None:
    record = {"at": datetime.now(UTC).isoformat(timespec="seconds"), "what": text}
    with INTERVENTIONS.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def lab(args) -> Lab:
    contestant = Player(CONTESTANTS[args.contestant](SETTINGS["effort"]), Meter(args.max_contestant_calls))
    solver = Player(SOLVERS[SETTINGS["solver"]](SETTINGS["effort"]), Meter(args.max_solver_calls))
    return Lab(RUNS / f"{args.contestant}-{args.arm}", contestant, solver, SETTINGS["parallel_calls"])


def secret(name: str) -> list[exam.Puzzle]:
    levels = SETTINGS["hard_levels" if name == "hard" else "levels"]
    return exam.secret_set(name, levels, SETTINGS["questions"][name])


def summary_of(bench: Lab) -> dict:
    path = bench.folder / "summary.json"
    if not path.exists():
        raise SystemExit("Finish `run` for this contestant and arm first.")
    return json.loads(path.read_text(encoding="utf-8"))


def score_line(label: str, result: dict) -> str:
    low, high = exam.interval([p["points"] for p in result["puzzles"]])
    return f"{label:<28}{result['points']:>4}/{result['max_points']:<4}{result['points'] / result['max_points']:>5.0%}   95% range {low:.0%}-{high:.0%}"


def print_usage(folder: Path) -> None:
    by_model = defaultdict(list)
    for path in folder.rglob("calls.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            by_model[record["model"]].append(record)
    for model, records in sorted(by_model.items()):
        good = [r for r in records if "reply" in r]
        prices = [r["list_price_usd"] for r in good if r["list_price_usd"] is not None]
        print(f"{model}: {len(good)} replies, {len(records) - len(good)} failed calls"
              + (f" | {sum(r['input_tokens'] for r in good):,} tokens in, {sum(r['output_tokens'] for r in good):,} out"
                 f" | {sum(r['seconds'] for r in good) / len(good):.0f}s average, {max(r['seconds'] for r in good):.0f}s longest" if good else "")
              + (f" | list price ${sum(prices):.2f} (not a bill on a subscription)" if prices else ""))


def print_breakdown(result: dict, key: str) -> None:
    for value in sorted({p[key] for p in result["puzzles"]}):
        group = [p["points"] for p in result["puzzles"] if p[key] == value]
        print(f"  {key} {value}: {sum(group)}/{exam.POINTS * len(group)} points, {group.count(exam.POINTS)}/{len(group)} fully right")


def print_pair(before: dict, after: dict) -> None:
    for label, result in (("original system", before), ("final system", after)):
        print(score_line(label, result))
        print_breakdown(result, "type")
    p = exam.paired_p_value(*([q["points"] for q in r["puzzles"]] for r in (before, after)))
    print(f"chance of a change this large if nothing improved: {p:.3f}")


def calibrate(args) -> None:
    # The unseen types are calibrated blind: scores are printed, questions never are.
    types = exam.sealed_types() if args.unseen_types else rules.TYPES
    puzzles = exam.make_set("calibration", args.seed, types, args.levels, args.count)
    player = Player({**CONTESTANTS, **SOLVERS}[args.model](SETTINGS["effort"]), Meter(args.max_calls))
    name = f"{args.model}-calibration-{'unseen-' if args.unseen_types else ''}{args.seed}"
    bench = Lab(RUNS / name, player, player, SETTINGS["parallel_calls"])
    result = bench.evaluate("calibration", seed_files(), puzzles)
    print(score_line(f"{args.model} calibration", result))
    print_breakdown(result, "type")
    print_breakdown(result, "level")
    if result["error"]:
        print("system error:", result["error"])
    print_usage(bench.folder)


def run(args) -> None:
    bench = lab(args)
    summary = bench.run(args.arm, SETTINGS["generations"], secret("practice"), secret("selection"))
    for entry in summary["history"]:
        verdict = "start" if entry["generation"] == 0 else "kept" if entry["kept"] else "discarded"
        print(f"generation {entry['generation']} ({verdict}): {entry['points']}/{entry['max_points']} points"
              f" ({entry['points'] / entry['max_points']:.0%}) | changed: {', '.join(entry['changed']) or '-'}")
    print_usage(bench.folder)


def compare(args) -> None:
    bench = lab(args)
    history = summary_of(bench)["history"]
    if sum(h["kept"] for h in history) < 2:
        raise SystemExit("No rewrite was kept, so there is only the original improver and nothing to compare.")
    print_comparison(bench, history)


def backtest(args) -> None:
    """How good is each model, old or new, at improving the original system?

    Every model gets the comparison's job with the original improver. The starting scores and the
    practice results depend on the solver alone, so they are measured once and shared.
    """
    chosen = SETTINGS["backtest"]
    contestant = Player({**EARLIER, **CONTESTANTS}[args.contestant](SETTINGS["effort"]), Meter(args.max_contestant_calls))
    solver = Player(SOLVERS[chosen["solver"]](chosen["solver_effort"]), Meter(args.max_solver_calls))
    shared, bench = (Lab(RUNS / "backtest" / name, contestant, solver, SETTINGS["parallel_calls"]) for name in ("shared", args.contestant))
    shared.evaluate("gen0/practice", seed_files(), secret("practice"))
    for name in ("transfer", "hard"):
        shared.evaluate(f"improvers/start/{name}", seed_files(), secret(name))
    for stage in ("gen0/practice", "improvers/start"):
        if not (bench.folder / stage).exists():
            shutil.copytree(shared.folder / stage, bench.folder / stage)
    print_comparison(bench, [{"generation": 0, "kept": True, "files": seed_files()}])


def print_comparison(bench: Lab, history: list[dict]) -> None:
    exams = {"transfer": secret("transfer"), "hard": secret("hard")}
    for row in bench.compare_improvers(history, secret("practice"), exams, SETTINGS["comparison_repeats"]):
        print(f"{row['exam']}: improver from generation {row['improver']}: original system {row['start']}/{row['max_points']} points, "
              f"gains {', '.join(f'{g:+d}' for g in row['gains'])}, average {row['mean_gain']:+.1f}")
    print_usage(bench.folder)


def frontier(args) -> None:
    """Do the gains carry over to the contestant itself, on puzzles hard enough for it?"""
    bench = lab(args)
    final = summary_of(bench)["final_files"]
    if final == seed_files():
        raise SystemExit("No rewrite was kept, so the final system is the original.")
    puzzles = secret("hard")
    print_pair(*(bench.evaluate(f"frontier/{name}", files, puzzles, bench.contestant)
                 for name, files in (("start", seed_files()), ("final", final))))
    print_usage(bench.folder)


def sealed(args) -> None:
    bench = lab(args)
    final = summary_of(bench)["final_files"]
    note(f"Opened the sealed exam for {args.contestant}-{args.arm}.")
    puzzles = secret("sealed")
    print_pair(*(bench.evaluate(f"sealed/{name}", files, puzzles)
                 for name, files in (("start", seed_files()), ("final", final))))
    print_usage(bench.folder)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m harness")
    commands = parser.add_subparsers(required=True)

    command = commands.add_parser("seal", help="draw the secret seeds once and publish their hashes")
    command.set_defaults(go=lambda _: print(json.dumps(exam.seal(), indent=2)))

    command = commands.add_parser("note", help="record a human intervention")
    command.add_argument("text")
    command.set_defaults(go=lambda args: note(args.text))

    command = commands.add_parser("calibrate", help="test the original system on throwaway questions")
    command.add_argument("model", choices=[*SOLVERS, *CONTESTANTS])
    command.add_argument("--count", type=int, default=30)
    command.add_argument("--levels", type=int, nargs="+", default=sorted(rules.SHAPE))
    command.add_argument("--seed", default="public-5", help="calibration questions are public")
    command.add_argument("--unseen-types", action="store_true", help="calibrate the sealed puzzle types blind; do not read the transcripts")
    command.add_argument("--max-calls", type=int, required=True)
    command.set_defaults(go=calibrate)

    for name, action, text in (
        ("run", run, "run the generations"),
        ("compare", compare, "give every kept improver the same job"),
        ("backtest", backtest, "give one model, old or new, the comparison's job with the original improver"),
        ("frontier", frontier, "original against final system, with the contestant answering"),
        ("sealed", sealed, "open the sealed exam, after everything else"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("contestant", choices=[*EARLIER, *CONTESTANTS] if name == "backtest" else CONTESTANTS)
        if name != "backtest":
            command.add_argument("arm", choices=ARMS)
        command.add_argument("--max-contestant-calls", type=int, required=True, help="hard limit for this command")
        command.add_argument("--max-solver-calls", type=int, required=True, help="hard limit for this command")
        command.set_defaults(go=action)

    args = parser.parse_args()
    try:
        args.go(args)
    except (BudgetSpent, CallFailed, PlanLimit) as exc:
        raise SystemExit(f"Stopped: {exc}\nNothing was scored as wrong. Run the same command to continue.") from None


if __name__ == "__main__":
    main()
