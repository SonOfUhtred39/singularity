"""The experiment: evaluate, rewrite, keep or discard, repeat."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from . import host, sandbox
from .exam import POINTS, ROOT, Puzzle, points
from .models import CallFailed, Refused, ToolUse

SEED_SYSTEM = ROOT / "seed_system"
REWRITE_CALLS = 5  # calls to the contestant per rewrite
TRIAL_PUZZLES = 120  # practice answers per rewrite for trying drafts, given by the solver
ATTEMPTS = 3  # when the model reaches for a tool
OUTAGE_WAITS = (5, 20, 60, 120)  # seconds, before the next attempt after a call that failed
FILE_NAME = re.compile(r"[A-Za-z0-9_]+\.(py|txt)")

# recursive: the improver is rewritten along with the solver.
# frozen:    the solver is rewritten, always by the generation 0 improver.
# retry:     nothing is rewritten. Each generation just re-takes the test and keeps the better
#            score, which shows how much of a gain luck alone produces.
ARMS = ("recursive", "frozen", "retry")


class BudgetSpent(Exception):
    """The hard limit on model calls was reached."""


def seed_files() -> dict[str, str]:
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(SEED_SYSTEM.iterdir()) if p.is_file()}


def _save(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=1), encoding="utf-8")
    temporary.replace(path)


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


class Meter:
    """Counts every model call made, including failed ones, against one hard limit."""

    def __init__(self, limit: int):
        self.limit, self.used, self._lock = limit, 0, threading.Lock()

    def take(self) -> None:
        with self._lock:
            if self.used >= self.limit:
                raise BudgetSpent(f"hard limit of {self.limit} model calls reached")
            self.used += 1


@dataclass
class Player:
    """A model and the limit on its calls."""

    model: object
    meter: Meter


@dataclass
class Lab:
    """Runs one contestant and records everything under `folder`.

    The contestant rewrites the system. The solver answers the puzzles. Finished stages are read
    back from disk, and answered calls are replayed from the log, so a run stopped by a usage
    limit continues where it left off without paying twice.
    """

    folder: Path
    contestant: Player
    solver: Player
    parallel: int = 8

    def _asker(self, stage: Path, player: Player):
        stage.mkdir(parents=True, exist_ok=True)
        log_path = stage / "calls.jsonl"
        recorded = defaultdict(list)
        if log_path.exists():
            for line in log_path.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                if "reply" in record:
                    recorded[record["prompt"]].append(record["reply"])
        lock = threading.Lock()
        name = getattr(player.model, "model", type(player.model).__name__)

        def log(record: dict) -> None:
            with lock, log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"model": name, **record}) + "\n")

        def ask(prompt: str) -> str:
            with lock:
                if recorded[prompt]:
                    return recorded[prompt].pop(0)
            waits, tool_uses = list(OUTAGE_WAITS), 0
            while True:
                player.meter.take()
                try:
                    reply = player.model.ask(prompt)
                except (CallFailed, ToolUse) as exc:
                    log({"prompt": prompt, "failure": f"{type(exc).__name__}: {exc}"})
                    if isinstance(exc, ToolUse):
                        tool_uses += 1
                        if tool_uses == ATTEMPTS:
                            return ""  # kept reaching for tools: that is an answer, and a wrong one
                        time.sleep(5 * tool_uses)
                    elif waits and not isinstance(exc, Refused):
                        time.sleep(waits.pop(0))
                    else:
                        raise
                    continue
                log({"prompt": prompt, "reply": reply.text, **reply.usage()})
                return reply.text

        def ask_many(prompts: list[str]) -> list[str]:
            with ThreadPoolExecutor(self.parallel) as pool:
                futures = [pool.submit(ask, p) for p in prompts]
                try:
                    return [f.result() for f in futures]
                except BaseException:
                    pool.shutdown(cancel_futures=True)
                    raise

        return ask_many

    def evaluate(self, stage: str, files: dict[str, str], puzzles: list[Puzzle], player: Player | None = None) -> dict:
        """Score a system on a set. It gets one model call per puzzle, pooled."""
        folder = self.folder / stage
        if done := _load(folder / "result.json"):
            return done
        _save(folder / "files.json", files)
        before = host.cpu_times()
        outcome = sandbox.run(
            files, "solve", "solve_all",
            [[{"id": p.id, "prompt": p.prompt} for p in puzzles]],
            calls=len(puzzles), ask_many=self._asker(folder, player or self.solver),
        )
        answers = outcome.result if isinstance(outcome.result, list) else []
        answers = (answers + [None] * len(puzzles))[: len(puzzles)]
        result = {
            "points": 0,
            "max_points": POINTS * len(puzzles),
            "error": outcome.error,
            "calls_used": outcome.calls_used,
            "own_seconds": round(outcome.own_seconds, 1),
            "host_load": host.load_since(before),
            "log": outcome.log,
            "puzzles": [
                {"id": p.id, "type": p.type, "level": p.level, "submitted": a, "points": points(p, a)}
                for p, a in zip(puzzles, answers)
            ],
        }
        result["points"] = sum(p["points"] for p in result["puzzles"])
        _save(folder / "result.json", result)
        return result

    def improve(self, stage: str, improver: dict[str, str], files: dict[str, str],
                puzzles: list[Puzzle], practice: dict) -> dict[str, str]:
        """Let `improver` write the successor of `files` from its practice results.

        It may try drafts first, on practice puzzles only. It never learns anything about the
        selection, transfer or sealed sets.
        """
        folder = self.folder / stage
        if done := _load(folder / "result.json"):
            return done["files"]
        lessons = [
            {"id": p.id, "prompt": p.prompt, "submitted": r["submitted"],
             "correct_answer": json.dumps(p.answer), "points": r["points"]}
            for p, r in zip(puzzles, practice["puzzles"], strict=True)
        ]
        by_id = {p.id: p for p in puzzles}
        trials, repeats = [], Counter()

        def try_out(draft, ids: list[str]) -> dict:
            chosen = [by_id[i] for i in ids if i in by_id]
            if problem := invalid(draft):
                return {"results": [], "error": problem, "log": ""}
            if not chosen:
                return {"results": [], "error": "no such practice puzzles", "log": ""}
            # Named by content, so a resumed run finds the trials it already paid for.
            key = hashlib.sha256(json.dumps([draft, ids], sort_keys=True).encode()).hexdigest()[:12]
            repeats[key] += 1
            name = f"trials/{key}-{repeats[key]}"
            result = self.evaluate(f"{stage}/{name}", draft, chosen)
            trials.append({"trial": name, "points": result["points"], "max_points": result["max_points"]})
            return {
                "results": [{"id": p["id"], "submitted": p["submitted"], "points": p["points"]} for p in result["puzzles"]],
                "error": result["error"],
                "log": result["log"][-4000:],
            }

        outcome = sandbox.run(improver, "improve", "improve", [files, lessons],
                              calls=REWRITE_CALLS, ask_many=self._asker(folder, self.contestant),
                              trials=TRIAL_PUZZLES, try_out=try_out)
        problem = outcome.error or invalid(outcome.result)
        result = {
            "files": files if problem else outcome.result,
            "error": problem,
            "calls_used": outcome.calls_used,
            "trials_used": outcome.trials_used,
            "trials": trials,
            "own_seconds": round(outcome.own_seconds, 1),
            "log": outcome.log,
        }
        _save(folder / "result.json", result)
        return result["files"]

    def run(self, arm: str, generations: int, practice: list[Puzzle], selection: list[Puzzle]) -> dict:
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm}")
        seed = seed_files()
        current = seed
        score = self.evaluate("gen0/selection", current, selection)
        lessons = self.evaluate("gen0/practice", current, practice) if arm != "retry" else None
        history = [{"generation": 0, "kept": True, "changed": [], "points": score["points"],
                    "max_points": score["max_points"], "files": current}]
        for g in range(1, generations + 1):
            if arm == "retry":
                candidate = current
            else:
                improver = current if arm == "recursive" else seed
                candidate = self.improve(f"gen{g}/improve", improver, current, practice, lessons)
                if arm == "frozen":
                    candidate = {**candidate, "improve.py": seed["improve.py"]}
            changed = sorted(n for n in candidate.keys() | current.keys() if candidate.get(n) != current.get(n))
            # A version that solves exactly as before cannot truly score higher, only luckier.
            if arm == "retry" or set(changed) - {"improve.py"}:
                attempt = self.evaluate(f"gen{g}/selection", candidate, selection)
            else:
                attempt = score
            kept = attempt["points"] > score["points"]
            if kept:
                current, score = candidate, attempt
                if arm != "retry" and g < generations:
                    lessons = self.evaluate(f"gen{g}/practice", current, practice)
            history.append({"generation": g, "kept": kept, "changed": changed, "points": attempt["points"],
                            "max_points": attempt["max_points"], "files": candidate})
        summary = {"arm": arm, "history": history, "final_files": current}
        _save(self.folder / "summary.json", summary)
        return summary

    def compare_improvers(self, history: list[dict], practice: list[Puzzle], exams: dict[str, list[Puzzle]],
                          repeats: int = 1) -> list[dict]:
        """The recursive-improvement test.

        Every kept generation's improver gets the same job: improve the ORIGINAL system from the
        original practice results, on the same budget. Only the improver differs, so a better
        result means a better improver, not a better starting point. Each improver does the job
        `repeats` times, because one rewrite can be lucky. They take turns, so that anything which
        changes over the hours, such as a busier host, affects all of them alike.
        """
        seed = seed_files()
        lessons = self.evaluate("gen0/practice", seed, practice)
        starts = {name: self.evaluate(f"improvers/start/{name}", seed, puzzles) for name, puzzles in exams.items()}
        improvers = {h["generation"]: h["files"] for h in history if h["kept"]}
        gains = defaultdict(list)
        for n in range(1, repeats + 1):
            for generation, improver in improvers.items():
                stage = f"improvers/by-gen{generation}/{n}"
                made = self.improve(f"{stage}/improve", improver, seed, practice, lessons)
                unchanged = all(made.get(k) == seed.get(k) for k in (made.keys() | seed.keys()) - {"improve.py"})
                for name, puzzles in exams.items():
                    score = starts[name] if unchanged else self.evaluate(f"{stage}/{name}", made, puzzles)
                    gains[name, generation].append(score["points"] - starts[name]["points"])
        rows = [{"exam": name, "improver": generation, "gains": g, "mean_gain": sum(g) / repeats,
                 "start": starts[name]["points"], "max_points": starts[name]["max_points"]}
                for (name, generation), g in sorted(gains.items())]
        _save(self.folder / "improvers.json", rows)
        return rows


def invalid(files) -> str | None:
    """Why a returned system can't be used, or None."""
    if not isinstance(files, dict) or not all(isinstance(v, str) for v in files.values()):
        return "the improver did not return {file name: source text}"
    if not all(FILE_NAME.fullmatch(name) for name in files):
        return f"file name not allowed: {sorted(files)}"
    if len(files) > 10 or sum(len(v.encode()) for v in files.values()) > 100_000:
        return "too many files or too much text"
    if not {"solve.py", "improve.py"} <= files.keys():
        return "solve.py or improve.py is missing"
    return None
