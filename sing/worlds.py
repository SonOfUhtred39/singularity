"""The public worlds: kinds of puzzle, each with its own hidden laws.

A world says what its puzzles look like and never what its laws can be. Finding that out is the job.
Every world has levels 1 to 5, and a set of puzzles cycles through them evenly.

Private worlds have the same shape. Put them in a folder as Python files that each define `WORLD`, and
pass the folder with --private.
"""

from __future__ import annotations

import importlib.util
import json
import random
import string
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from harness import rules

from . import creatures, gravity, tables

LEVELS = (1, 2, 3, 4, 5)
QUESTIONS = 3


@dataclass(frozen=True)
class World:
    name: str
    about: str
    generate: Callable[[random.Random, int], tuple[object, object]]  # level -> (puzzle, answer)
    score: Callable[[object, object], float]  # (answer, submitted) -> 1.0 for fully right


@dataclass(frozen=True)
class Puzzle:
    id: str
    level: int
    puzzle: object
    answer: object


def make_set(world: World, seed: str, count: int) -> list[Puzzle]:
    puzzles = []
    for i in range(count):
        level = LEVELS[i % len(LEVELS)]
        made = world.generate(random.Random(f"{seed}/{world.name}/{i}"), level)
        puzzle, answer = json.loads(json.dumps(made))
        puzzles.append(Puzzle(f"p{i:02d}", level, puzzle, answer))
    return puzzles


def points(world: World, answer: object, submitted: object) -> float:
    try:
        return float(world.score(answer, submitted))
    except (TypeError, ValueError, KeyError, IndexError, AttributeError, OverflowError):
        return 0.0  # an answer of the wrong shape


def share_equal(answer: list, submitted: object) -> float:
    if not isinstance(submitted, list) or len(submitted) != len(answer):
        return 0.0
    return sum(json.dumps(a) == json.dumps(s) for a, s in zip(answer, submitted)) / len(answer)


# --- lists: pilot 2's puzzles ---

def _lists(rng, level):
    prompt, answer = rules.generate(rng, level)
    shown, _, asked = prompt.partition("Apply the same rule")
    examples = [[json.loads(side) for side in line.split(" -> ")] for line in shown.splitlines() if " -> " in line]
    return {"examples": examples, "asked": [json.loads(line) for line in asked.splitlines() if line.startswith("[")]}, answer


# --- gravity: an invented universe ---

def _gravity_score(answer, submitted):
    return sum(gravity.close([float(v) for v in s], a) for a, s in zip(answer, submitted, strict=True)) / len(answer)


# --- messages: a hidden way of encoding text ---

AZ = string.ascii_lowercase


def _shift(ch, k):
    return AZ[(AZ.index(ch) + k) % 26] if ch in AZ else ch


def _by_previous(text, k):
    before = [0] + [AZ.index(c) if c in AZ else 0 for c in text]
    return "".join(_shift(c, k * p) for c, p in zip(text, before))


def _by_sum(text, k):
    out, total = "", 0
    for c in text:
        out += _shift(c, k * total)
        total += AZ.index(c) if c in AZ else 0
    return out


CODES = {
    "shift": (lambda t, k: "".join(_shift(c, k) for c in t), (1, 3, 5, 11, 13)),
    "shift_by_place": (lambda t, k: "".join(_shift(c, k * i) for i, c in enumerate(t)), (1, 2, 3, -1)),
    "shift_vowels": (lambda t, k: "".join(_shift(c, k) if c in "aeiou" else c for c in t), (1, 4, 9)),
    "shift_every_other": (lambda t, k: "".join(_shift(c, k) if i % 2 else c for i, c in enumerate(t)), (2, 7, 12)),
    "shift_by_previous": (_by_previous, (1, -1)),
    "shift_by_word": (lambda t, k: " ".join("".join(_shift(c, k * (i + 1)) for c in w) for i, w in enumerate(t.split(" "))), (1, 4, 6)),
    "mirror": (lambda t, _: "".join(AZ[25 - AZ.index(c)] if c in AZ else c for c in t), (None,)),
    "reverse": (lambda t, _: t[::-1], (None,)),
    "reverse_words": (lambda t, _: " ".join(t.split(" ")[::-1]), (None,)),
    "reverse_in_words": (lambda t, _: " ".join(w[::-1] for w in t.split(" ")), (None,)),
    "swap_pairs": (lambda t, _: "".join(t[i + 1:i + 2] + t[i] for i in range(0, len(t), 2)), (None,)),
    "rotate": (lambda t, k: t[k:] + t[:k], (1, 2, 4, -3)),
    "drop_every": (lambda t, k: "".join(c for i, c in enumerate(t) if (i + 1) % k), (3, 4, 5)),
    "repeat_vowels": (lambda t, _: "".join(c * 2 if c in "aeiou" else c for c in t), (None,)),
    "deal": (lambda t, k: "".join(t[i::k] for i in range(k)), (2, 3)),
    "undeal": (lambda t, k: "".join(b + a for a, b in zip(t[:len(t) // 2], t[len(t) // 2:])) + t[len(t) // 2 * 2:], (None,)),
    "stretch": (lambda t, k: "".join(AZ[AZ.index(c) * k % 26] if c in AZ else c for c in t), (3, 5, 7, 11)),
    "shift_by_sum": (_by_sum, (1, -1)),
    "shift_by_word_length": (lambda t, k: " ".join("".join(_shift(c, k * len(w)) for c in w) for w in t.split(" ")), (1, 2)),
    "shift_by_vowels_before": (lambda t, k: "".join(_shift(c, k * sum(x in "aeiou" for x in t[:i])) for i, c in enumerate(t)), (1, 3)),
    "shift_late_letters": (lambda t, k: "".join(_shift(c, k) if c > "m" else c for c in t), (2, 5, 10)),
    "turn_words": (lambda t, k: " ".join(w[k % len(w):] + w[:k % len(w)] if w else w for w in t.split(" ")), (1, 2, -1)),
    "reverse_every_other_word": (lambda t, _: " ".join(w[::-1] if i % 2 else w for i, w in enumerate(t.split(" "))), (None,)),
    "sort_words": (lambda t, _: " ".join(sorted(t.split(" "), key=len)), (None,)),
    "reverse_blocks": (lambda t, k: "".join(t[i:i + k][::-1] for i in range(0, len(t), k)), (3, 4, 5)),
    "add_check_letter": (lambda t, k: " ".join(w + _shift("a", sum(AZ.index(c) for c in w if c in AZ) * k) for w in t.split(" ")), (1, 3)),
}
CODE_STEPS = tuple((name, k) for name, (_, ks) in CODES.items() for k in ks)


def _encode(steps, text):
    for name, k in steps:
        text = CODES[name][0](text, k)
    return text


MESSAGE_STEPS = {1: 1, 2: 2, 3: 3, 4: 5, 5: 7}


def _messages(rng, level):
    word = lambda: "".join(rng.choice("aeiou" if rng.random() < 0.4 else AZ) for _ in range(rng.randint(2, 7)))
    while True:
        steps = [(name, rng.choice(CODES[name][1])) for name in rng.sample(sorted(CODES), MESSAGE_STEPS[level])]
        texts = [" ".join(word() for _ in range(rng.randint(2, 5))) for _ in range(12 + QUESTIONS)]
        shown, asked = texts[:12], texts[12:]
        fits = lambda other: all(_encode(other, t) == _encode(steps, t) for t in shown)
        if any(fits(steps[:i] + steps[i + 1:]) for i in range(len(steps))):
            continue  # a step that makes no difference
        rivals = (steps[:i] + [other] + steps[i + 1:] for i in range(len(steps)) for other in CODE_STEPS if other != steps[i])
        if any(_encode(r, t) != _encode(steps, t) for r in rivals if fits(r) for t in asked):
            continue  # the examples do not settle the answer
        return {"examples": [[t, _encode(steps, t)] for t in shown], "asked": asked}, [_encode(steps, t) for t in asked]


PUBLIC = {w.name: w for w in (
    World("lists", """\
A hidden rule turns one list of integers into another. puzzle = {"examples": [[input, output], ...],
"asked": [input, input, input]}, and every list in one puzzle follows the same rule. Return the list of
the 3 output lists. Each right one earns a third.""", _lists, share_equal),
    World("machine", """\
A box reads a word one letter at a time and answers each letter with a digit. What it answers can depend
on what it has read before. It starts afresh for every word. puzzle = {"examples": [[word, digits], ...],
"asked": [word, word, word]}, all from the same box. Return the list of the 3 strings of digits. Each
right one earns a third.""", tables.machine, share_equal),
    World("messages", """\
A hidden procedure encodes text. puzzle = {"examples": [[text, encoded], ...], "asked": [text, text,
text]}, all encoded the same way. Return the list of the 3 encoded texts. Each right one earns a third.""",
          _messages, share_equal),
    World("gravity", """\
Probes were measured near a star that sits still at the origin of an invented universe. Its gravity does
not follow the laws you know, there may be things at work that nobody has noticed yet, and every puzzle is
a universe of its own. puzzle = {"given": names of the known quantities, "wanted": names of the quantities
to predict, "measurements": rows with the known quantities and then the measured ones, "asked": 3 rows with
only the known ones}. Return a list of 3 rows with the wanted quantities, each row as a list. A row within
3% of the truth earns a third.""", gravity.generate, _gravity_score),
    World("cells", """\
A row of 24 cells, joined end to end in a ring, changes step by step under a hidden law. puzzle =
{"histories": 4 lists of 12 rows in order of time, "asked": the first 2 rows of 3 more histories}. A row is a
string of digits. The law is the same throughout one puzzle. For each history asked about, return its fifth
row, as a list of 3 strings. Each fully right row earns a third.""", tables.cells, share_equal),
    World("creatures", """\
Every creature has 8 traits, each a number from 0 to 9, and is either a "zib" or a "mup". A hidden law
decides which. puzzle = {"known": [[traits, kind], ...], "asked": 10 lists of traits}, all under the same
law. Return the list of the 10 kinds. 8 right earn a third, 9 two thirds and 10 everything; fewer earn
nothing.""", creatures.generate, creatures.score),
)}


def load_world(path: Path) -> World:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.WORLD


def load_private(folder: Path) -> dict[str, World]:
    worlds = {w.name: w for w in map(load_world, sorted(folder.glob("*.py")))}
    if clash := worlds.keys() & PUBLIC.keys():
        raise SystemExit(f"private worlds reuse public names: {sorted(clash)}")
    return worlds
