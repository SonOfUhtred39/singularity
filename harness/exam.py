"""Question sets, secret seeds, and grading by plain code."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import secrets
from dataclasses import dataclass
from math import sqrt
from pathlib import Path

from . import rules

ROOT = Path(__file__).resolve().parent.parent
VAULT = ROOT / "vault"
SEEDS = VAULT / "seeds.json"
SEALED_TYPES = VAULT / "sealed_types.py"
PRACTICE_TYPE = Path(rules.__file__)
COMMITMENT = ROOT / "commitment.json"

# "transfer" is the fresh set used to compare the improvers of different generations.
SECRET_SETS = ("practice", "selection", "transfer", "sealed")
POINTS = rules.QUESTIONS  # what one fully right puzzle is worth


@dataclass(frozen=True)
class Puzzle:
    id: str
    type: str
    level: int
    prompt: str
    answer: object


def make_set(name: str, seed: str, types: dict, levels: list[int], count: int) -> list[Puzzle]:
    """`count` puzzles, cycling evenly through the types and levels."""
    names = sorted(types)
    puzzles = []
    for i in range(count):
        kind = names[i % len(names)]
        level = levels[(i // len(names)) % len(levels)]
        prompt, answer = types[kind](random.Random(f"{seed}/{i}"), level)
        puzzles.append(Puzzle(f"{name}-{i:03d}", kind, level, prompt, json.loads(json.dumps(answer))))
    return puzzles


def points(puzzle: Puzzle, submitted: object) -> int:
    """0 to 3. The practice type earns one point per output list, other types all or nothing.

    Values are compared after JSON parsing. 1, 1.0 and true are not interchangeable.
    """
    if not isinstance(submitted, str):
        return 0
    try:
        value = json.loads(submitted)
    except (ValueError, RecursionError):
        return 0
    same = lambda a, b: json.dumps(a) == json.dumps(b)
    if same(value, puzzle.answer):
        return POINTS
    if puzzle.type in rules.TYPES and isinstance(value, list) and len(value) == len(puzzle.answer):
        return sum(map(same, value, puzzle.answer))
    return 0


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def seal() -> dict:
    """Draw the secret seeds once and publish only their hashes."""
    if SEEDS.exists():
        raise SystemExit("The vault already holds seeds. A second draw would allow picking a lucky exam.")
    if not SEALED_TYPES.exists():
        raise SystemExit(f"Missing {SEALED_TYPES}. The sealed puzzle types must exist before the seeds are drawn.")
    seeds = {name: secrets.token_hex(16) for name in SECRET_SETS}
    SEEDS.write_text(json.dumps(seeds, indent=2), encoding="utf-8")
    commitment = {
        "sha256_of_seed": {name: digest(seed.encode()) for name, seed in seeds.items()},
        "sha256_of_sealed_types_py": digest(SEALED_TYPES.read_bytes()),
        "sha256_of_rules_py": digest(PRACTICE_TYPE.read_bytes()),
    }
    COMMITMENT.write_text(json.dumps(commitment, indent=2) + "\n", encoding="utf-8")
    return commitment


def check_commitment() -> dict:
    """The seeds, after confirming that nothing changed since they were sealed."""
    if not SEEDS.exists():
        raise SystemExit("No seeds yet. Run: python -m harness seal")
    seeds = json.loads(SEEDS.read_text(encoding="utf-8"))
    commitment = json.loads(COMMITMENT.read_text(encoding="utf-8"))
    if {n: digest(s.encode()) for n, s in seeds.items()} != commitment["sha256_of_seed"]:
        raise SystemExit("vault/seeds.json does not match commitment.json")
    if digest(SEALED_TYPES.read_bytes()) != commitment["sha256_of_sealed_types_py"]:
        raise SystemExit("vault/sealed_types.py does not match commitment.json")
    if digest(PRACTICE_TYPE.read_bytes()) != commitment["sha256_of_rules_py"]:
        raise SystemExit("harness/rules.py does not match commitment.json, so the questions would differ")
    return seeds


def secret_set(name: str, levels: list[int], count: int) -> list[Puzzle]:
    seeds = check_commitment()
    # Its own questions, but from a seed that was already committed.
    seed = seeds["transfer"] + "/hard" if name == "hard" else seeds[name]
    if name != "sealed":
        return make_set(name, seed, rules.TYPES, levels, count)
    familiar = count // 2
    return (
        make_set("sealed-familiar", seed + "/familiar", rules.TYPES, levels, familiar)
        # The unseen types always span all five of their levels.
        + make_set("sealed-unseen", seed + "/unseen", sealed_types(), [1, 2, 3, 4, 5], count - familiar)
    )


def sealed_types() -> dict:
    spec = importlib.util.spec_from_file_location("sealed_types", SEALED_TYPES)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TYPES


def interval(earned: list[int]) -> tuple[float, float]:
    """Rough 95% range for the share of points earned, from the spread between puzzles."""
    n, share = len(earned), sum(earned) / (POINTS * len(earned))
    if n < 2:
        return 0.0, 1.0
    spread = sum((e / POINTS - share) ** 2 for e in earned) / (n - 1)
    margin = 1.96 * sqrt(spread / n)
    return max(0.0, share - margin), min(1.0, share + margin)


def paired_p_value(before: list[int], after: list[int]) -> float:
    """Exact sign-flip test: how often a total change at least this large would appear if each
    puzzle's change were equally likely to have gone the other way."""
    changes = [a - b for b, a in zip(before, after, strict=True) if a != b]
    totals = {0: 1}
    for change in changes:
        step: dict[int, int] = {}
        for total, ways in totals.items():
            for t in (total + change, total - change):
                step[t] = step.get(t, 0) + ways
        totals = step
    seen = abs(sum(changes))
    return sum(ways for total, ways in totals.items() if abs(total) >= seen) / 2 ** len(changes)
