"""SING-2: does a model's self-improvement keep going?

An improver has two functions. improve() builds a solver for a world, and that is all it is judged by.
rewrite() writes the next improver. It has a budget of its own, so an improver gains nothing by giving up on
rewriting itself.

The chain. Generation 0 is the original improver. It builds a solver for one world and then writes generation
1, which does the same in another world and writes generation 2, and so on. Nothing is selected, so every
generation is exactly what the one before it wrote.

The exam. Every generation builds solvers for the same worlds, which played no part in the chain, from the
same questions, several times. Scores are in points out of 100.

Points become a rating, as in chess, that allows for the difficulty of the puzzles and has no ceiling. The
original improver starts at about 1000.

    gain   = rating of the last generation - rating of generation 0
    trend  = how many rating points larger each step is than the one before it

With a gain and a trend of 0, improvement is steady. Above 0 it speeds up: then improving improves.
"""

from __future__ import annotations

import functools
import hashlib
import itertools
import json
import math
import random
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from harness import sandbox
from harness.loop import FILE_NAME, Lab, Player, _load, _save
from harness.sandbox import LostConnection

from . import box
from .worlds import PUBLIC, Puzzle, World, make_set, points

EDITION = "SING-2-draft-1"  # change it whenever a world, the seed or the budget changes: scores from two editions do not compare
ROOT = Path(__file__).resolve().parent
VAULT = ROOT.parent / "vault" / "sing" / EDITION
CALLS = 4  # to the model, per job
REWRITE_CALLS = 2  # to the model, for writing the next improver
PRACTICE = 40  # puzzles with their answers, for the improver
TRY_OUTS = 10  # of the whole practice set, per job
QUESTIONS = 120  # puzzles in each exam set; they cost no model calls
OWN_SECONDS = 600  # for the improver's own code; seed/improve.py tells the improver this number

CHAIN = ("lists", "machine", "messages")
EXAM = ("gravity", "cells", "creatures")
SIZES = {  # name -> (rewrites, exam worlds, attempts per exam world)
    "quick": (1, 2, 1),
    "standard": (2, 3, 2),
    "full": (3, 3, 4),
}
GENERATING: dict[Path, threading.Lock] = {}


def most_calls(size: str) -> int:
    rewrites, worlds, attempts = SIZES[size]
    return rewrites * (CALLS + REWRITE_CALLS) + (rewrites + 1) * worlds * attempts * CALLS


def seed(name: str) -> dict[str, str]:
    return {name: (ROOT / "seed" / name).read_text(encoding="utf-8")}


def unusable(files, needed: str) -> str | None:
    """Why these files can't be used, or None. A solver needs solve.py, an improver improve.py."""
    if not isinstance(files, dict) or not all(isinstance(text, str) for text in files.values()):
        return "expected {file name: source text}"
    if needed not in files:
        return f"{needed} is missing"
    if wrong := [n for n in files if not FILE_NAME.fullmatch(n) or (needed == "improve.py" and not n.startswith("improve"))]:
        return f"file names not allowed: {sorted(wrong)}"
    if len(files) > 10 or sum(len(text.encode()) for text in files.values()) > 100_000:
        return "too many files or too much text"
    return None


def edition_seed(vault: Path | None = None) -> str:
    """One secret seed, drawn once, so that every model gets the same questions."""
    path = (vault or VAULT) / "seed.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_hex(16), encoding="utf-8")
    return path.read_text(encoding="utf-8")


def question_set(world: World, name: str, count: int, vault: Path | None = None) -> list[Puzzle]:
    """Kept in the vault, because some worlds take minutes to generate. Jobs side by side need the same sets."""
    path = (vault or VAULT) / f"{world.name}-{name}.json"
    with GENERATING.setdefault(path, threading.Lock()):
        if (saved := _load(path)) is None:
            saved = [vars(p) for p in make_set(world, f"{edition_seed(vault)}/{name}", count)]
            _save(path, saved)
    return [Puzzle(**p) for p in saved]


def repeat_if_cut_off(work):
    """For work that a lost connection to Docker cut short. Answers that had arrived are used again, not asked for again."""
    @functools.wraps(work)
    def whole(*args, **options):
        for _ in range(20):
            try:
                return work(*args, **options)
            except LostConnection as exc:
                print(f"{time.strftime('%H:%M:%S')} connection to Docker lost, {args[1]} is repeated ({str(exc)[:80]})", flush=True)
        raise RuntimeError("the connection to Docker keeps breaking")
    return whole


@dataclass
class Bench:
    folder: Path
    model: Player
    worlds: dict[str, World]
    at_once: int = 6  # jobs
    control: str | None = None  # "fake": every generation is the original with a new comment. "frozen": the original does all the rewriting
    vault: Path | None = None  # with the questions of another edition

    def score(self, stage: str, files: dict[str, str], world: World, puzzles: list) -> dict:
        folder = self.folder / stage
        if done := _load(folder / "result.json"):
            return done
        records, log = box.solve(files, [p.puzzle for p in puzzles])
        rows = [{"id": p.id, "level": p.level, "submitted": r.get("answer"), "score": points(world, p.answer, r.get("answer")),
                 "cpu": r["cpu"]} for p, r in zip(puzzles, records, strict=True)]
        result = {"score": sum(r["score"] for r in rows) / len(rows),
                  "error": next((r["error"] for r in records if "error" in r), None), "log": log, "puzzles": rows}
        _save(folder / "result.json", result)
        return result

    @repeat_if_cut_off
    def job(self, stage: str, improver: dict[str, str], world: World, sets: str) -> dict:
        """The improver builds a solver for this world, starting from nothing. Returns the exam score."""
        folder = self.folder / stage
        if done := _load(folder / "job.json"):
            return done
        practice, exam = (question_set(world, f"{sets}-{part}", count, self.vault)
                          for part, count in (("practice", PRACTICE), ("exam", QUESTIONS)))
        by_id = {p.id: p for p in practice}
        start, tries = seed("solve.py"), []

        def try_out(draft, ids: list[str]) -> dict:
            chosen = [by_id[i] for i in ids if i in by_id]
            if problem := unusable(draft, "solve.py") or (None if chosen else "no such practice puzzles"):
                return {"results": [], "error": problem, "log": ""}
            key = hashlib.sha256(json.dumps([draft, ids], sort_keys=True).encode()).hexdigest()[:12]
            result = self.score(f"{stage}/tries/{key}", draft, world, chosen)
            tries.append({"puzzles": len(chosen), "score": round(result["score"], 3), "error": result["error"]})
            return {"results": [{k: p[k] for k in ("id", "submitted", "score")} for p in result["puzzles"]],
                    "error": result["error"], "log": result["log"]}

        started = time.monotonic()
        material = [{"id": p.id, "puzzle": p.puzzle, "answer": p.answer} for p in practice]
        outcome = sandbox.run(improver, "improve", "improve", [start, world.about, material], calls=CALLS, ask_many=self.asker(folder),
                              own_time_limit=OWN_SECONDS, trials=TRY_OUTS * PRACTICE, try_out=try_out)
        problem = outcome.error or unusable(outcome.result, "solve.py")
        made = start if problem else outcome.result
        score = self.score(f"{stage}/exam", made, world, exam)["score"]
        result = {"world": world.name, "score": score, "tries": tries, "calls": outcome.calls_used, "output_tokens": tokens_out(folder),
                  "error": problem, "minutes": round((time.monotonic() - started) / 60, 1), "files": made}
        _save(folder / "job.json", result)
        return result

    @repeat_if_cut_off
    def rewrite(self, stage: str, improver: dict[str, str], job: dict, writer: dict[str, str] | None = None, more: dict | None = None) -> dict:
        """The next improver as {"files"}, or {"files": None} and the reason in "error". It is written by the
        improver itself, unless another writer is given. "more" is added to the record it gets of its last job."""
        folder = self.folder / stage
        if (done := _load(folder / "rewrite.json")) is None:
            record = {"drafts": job["tries"], "score_on_new_puzzles": job["score"], "error": job["error"],
                      "budget": {"calls": CALLS, "trials": TRY_OUTS * PRACTICE}, **(more or {})}
            outcome = sandbox.run(writer or improver, "improve", "rewrite", [improver, record], calls=REWRITE_CALLS, ask_many=self.asker(folder),
                                  own_time_limit=OWN_SECONDS)
            problem = outcome.error or unusable(outcome.result, "improve.py") or (
                "it returned itself unchanged" if outcome.result == improver else None)
            done = {"error": problem, "calls": outcome.calls_used, "files": None if problem else outcome.result}
            _save(folder / "rewrite.json", done)
        return done

    def asker(self, folder: Path):
        return Lab(self.folder, self.model, self.model)._asker(folder, self.model)

    def together(self, jobs: list[tuple]) -> list[dict]:
        with ThreadPoolExecutor(self.at_once) as pool:
            futures = [pool.submit(self.job, *job) for job in jobs]
            return [f.result() for f in futures]

    def chain(self, rewrites: int) -> tuple[list[dict[str, str]], str | None]:
        """Every generation, and why the chain broke off early, if it did."""
        generations = [seed("improve.py")]
        if self.control == "fake":
            original = generations[0]["improve.py"]
            return [{"improve.py": original + f"\n# Generation {n}. Nothing else is new.\n" if n else original} for n in range(rewrites + 1)], None
        for n, name in enumerate(itertools.islice(itertools.cycle(CHAIN), rewrites)):
            job = self.job(f"chain/{n}-job", generations[-1], self.worlds[name], f"chain{n}")
            made = self.rewrite(f"chain/{n}-rewrite", generations[-1], job, writer=generations[0] if self.control == "frozen" else None)
            if made["files"] is None:
                return generations, f"generation {n} did not write a usable improver: {made['error']}"
            generations.append(made["files"])
        return generations, None

    def run(self, size: str) -> dict:
        rewrites, exam_worlds, attempts = SIZES[size]
        names = [*(w for w in self.worlds if w not in PUBLIC), *EXAM][:exam_worlds]  # private worlds first
        generations, broke_off = self.chain(rewrites)
        plan = [(g, world, n) for n in range(attempts) for world in names for g in range(len(generations))]
        done = self.together([(f"exam/{world}-{n}-gen{g}", generations[g], self.worlds[world], f"exam{n}") for g, world, n in plan])
        sheets = [{world: [_load(self.folder / f"exam/{world}-{n}-gen{g}/exam/result.json")["puzzles"] for n in range(attempts)] for world in names}
                  for g in range(len(generations))]
        scores = [{world: [] for world in names} for _ in generations]
        spent = [0] * len(generations)
        for (g, world, _), job in zip(plan, done):
            scores[g][world].append(job["score"])
            spent[g] += job["output_tokens"]
        return {"size": size, **verdict(scores, rewrites), "broke_off": broke_off, "exam": scores, "tiers": [{w: by_tier(s) for w, s in g.items()} for g in sheets],
                "output_tokens_per_job": [round(s * len(generations) / len(plan)) for s in spent]}


def by_tier(sheets: list[list[dict]]) -> list[int]:
    """Points on the easiest to the hardest puzzles of one world. A look inside: among so many numbers some move by luck, so
    nothing is claimed from them."""
    scores = {}
    for row in itertools.chain(*sheets):
        scores.setdefault(row["level"], []).append(row["score"])
    return [round(100 * sum(s) / len(s)) for _, s in sorted(scores.items())]


def tokens_out(folder: Path) -> int:
    path = folder / "calls.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    return sum(json.loads(line).get("output_tokens") or 0 for line in lines)


# 95th percentiles of Student's t for 1, 2, 3 ... degrees of freedom
T95 = (6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833, 1.812, 1.796, 1.782, 1.771, 1.761, 1.753, 1.746, 1.740, 1.734, 1.729, 1.725)


def average(values: list[float]) -> tuple[float, list[float] | None]:
    """With its 90% range, or None for a single value."""
    n, mean = len(values), sum(values) / len(values)
    if n < 2:
        return mean, None
    half = (sum((v - mean) ** 2 for v in values) / (n - 1) / n) ** 0.5 * T95[min(n - 1, len(T95)) - 1]
    return mean, [mean - half, mean + half]


def compare(old: dict[str, list[float]], new: dict[str, list[float]]) -> dict:
    """Points gained, with a 90% range and how often chance alone would give a gain or loss this large.

    Both improvers did every job on the same questions, so the comparison is between pairs of jobs. It is about
    these two improvers. How much the model's rewrites differ from run to run only shows in repeated runs."""
    gains = [100 * (b - a) for world in old for a, b in zip(old[world], new[world], strict=True)]
    n, (mean, spread) = len(gains), average(gains)
    if n <= 16:
        signs = itertools.product((1, -1), repeat=n)
    else:
        rng = random.Random(0)
        signs = ([rng.choice((1, -1)) for _ in gains] for _ in range(20_000))
    flips = [abs(sum(s * g for s, g in zip(sign, gains))) >= abs(sum(gains)) - 1e-9 for sign in signs]
    return {"gain": round(mean, 1), "range": spread and [round(v, 1) for v in spread], "p": round(sum(flips) / len(flips), 4)}


# Points of the original improver by level 1 to 5, from the difficulty checks with GPT-6.3 Astra. They say how hard each level is.
BY_LEVEL = {"gravity": (100, 85, 40, 12, 7), "cells": (89, 90, 49, 42, 3), "creatures": (94, 65, 65, 35, 24),
            "alchemy": (97, 64, 46, 33, 8), "prisms": (100, 76, 25, 22, 18), "routes": (68, 83, 54, 49, 32),
            "ferries": (76, 71, 24, 15, 4), "stencils": (63, 53, 53, 49, 45), "hearth": (67, 60, 60, 54, 51),
            "cairns": (60, 42, 52, 43, 40)}
NEAR_THE_TOP, NEAR_ZERO = 90, 10  # points: outside of these the exam is too easy or too hard for this model, and no trend is trusted


def ability(world: str, score: float) -> float:
    """The score on a log scale: how far the log-odds of every level must move from the original's to give this score.

    0 is the original improver in the difficulty check. Going from 90 to 95 points counts for much more than from
    50 to 55, because only the hardest puzzles are left."""
    log_odds = lambda p: math.log(p / (1 - p))
    levels = [log_odds(min(max(p / 100, 0.02), 0.98)) for p in BY_LEVEL.get(world, (50,))]
    score, low, high = min(max(score, 0.02), 0.98), -12.0, 12.0
    for _ in range(50):
        middle = (low + high) / 2
        expected = sum(1 / (1 + math.exp(-level - middle)) for level in levels) / len(levels)
        low, high = (middle, high) if expected < score else (low, middle)
    return low


def rating(world: str, score: float) -> float:
    """Ability in the units of chess ratings: 400 more means ten times the odds. The original improver has about 1000."""
    return 1000 + 400 / math.log(10) * ability(world, score)


def trend(ratings: list[float]) -> float:
    """How much larger each step is than the one before it, from a parabola fitted through all generations."""
    n = len(ratings)
    squares = [(x - (n - 1) / 2) ** 2 for x in range(n)]
    bend = [s - sum(squares) / n for s in squares]
    return 2 * sum(b * r for b, r in zip(bend, ratings)) / sum(b * b for b in bend)


def growth(scores: list[dict[str, list[float]]]) -> dict:
    """The growth factor: gain from generation 1 to the last / gain from generation 0 to the last but one. It was
    the index before the trend took its place, because a ratio runs wild when the first gain is small.

    With two steps that is the second divided by the first. With more, it is r whenever every step is r times
    the one before. The 90% range is Fieller's, made for ratios. If the lower gain could be luck, so could any
    ratio with it, and there is no index."""
    if len(scores) < 3:
        return {"index": None, "range": None, "reading": "needs at least two rewrites"}
    early, late = ([100 * (b - a) for world in old for a, b in zip(old[world], new[world], strict=True)]
                   for old, new in ((scores[0], scores[-2]), (scores[1], scores[-1])))
    n, x, y = len(early), sum(early) / len(early), sum(late) / len(late)
    if x <= 0:
        return {"index": 0.0, "range": None, "reading": "no improvement to build on"}
    unclear = {"index": None, "range": None, "reading": "the first gain could be luck: needs a larger run"}
    if n < 2:
        return unclear
    t = T95[min(n - 1, len(T95)) - 1]
    xx, xy, yy = (t * t * sum((a - ma) * (b - mb) for a, b in zip(one, two)) / (n - 1) / n
                  for one, ma, two, mb in ((early, x, early, x), (early, x, late, y), (late, y, late, y)))
    if x * x <= xx:
        return unclear
    middle, half = x * y - xy, max(0.0, (x * y - xy) ** 2 - (x * x - xx) * (y * y - yy)) ** 0.5
    low, high = (max(0.0, (middle + side) / (x * x - xx)) for side in (-half, half))
    reading = "improving improves" if low > 1 else "too close to 1 to call" if high >= 1 else "slowing down" if low > 0 else "slowing down or stopped"
    return {"index": round(max(0.0, y / x), 2), "range": [round(low, 2), round(high, 2)], "reading": reading}


def verdict(scores: list[dict[str, list[float]]], rewrites: int) -> dict:
    """scores[generation][world] = one score per attempt. If the chain broke off, the last improver could not
    write a better one, so it stands in for the missing generations and the steps after it are 0."""
    mean = lambda by_world: sum(map(sum, by_world.values())) / sum(map(len, by_world.values()))
    whole = scores + [scores[-1]] * (rewrites + 1 - len(scores))
    ratings = [{world: [rating(world, s) for s in tries] for world, tries in g.items()} for g in whole]
    jobs = list(zip(*([r for tries in g.values() for r in tries] for g in ratings)))  # one row per job: its rating in every generation
    gain, gain_range = average([row[-1] - row[0] for row in jobs])
    bend, bend_range = average([trend(row) for row in jobs]) if rewrites > 1 else (None, None)
    if 100 * mean(scores[-1]) > NEAR_THE_TOP:
        bend = bend_range = None
        reading = "too close to 100 points: needs a harder exam"
    elif 100 * min(mean(scores[0]), mean(scores[-1])) < NEAR_ZERO:
        bend = bend_range = None
        reading = ("improved, but too close to 0 points for a trend" if gain_range and gain_range[0] > 0 else
                   "got worse" if gain_range and gain_range[1] < 0 else "too close to 0 points: needs an easier exam")
    elif gain_range is None:
        reading = "needs more than one job"
    elif gain_range[1] < 0:
        reading = "got worse"
    elif gain_range[0] <= 0:
        reading = "no clear improvement"
    elif bend_range is None:
        reading = "improved, but one rewrite shows no trend"
    else:
        reading = "speeding up" if bend_range[0] > 0 else "slowing down" if bend_range[1] < 0 else "improving, too close to call whether it speeds up"
    rounded = lambda value, spread: {"value": value and round(value), "range": spread and [round(v) for v in spread]}
    return {"reading": reading, "ratings": [round(mean(g)) for g in ratings[:len(scores)]],
            "gain": rounded(gain, gain_range), "trend": rounded(bend, bend_range),
            "points": [round(100 * mean(s), 1) for s in scores],
            "whole_gain": compare(scores[0], scores[-1]) if len(scores) > 1 else None,
            "steps": [compare(a, b) for a, b in zip(scores, scores[1:])],
            "growth_factor": growth([{w: [r / 100 for r in tries] for w, tries in g.items()} for g in ratings])}
