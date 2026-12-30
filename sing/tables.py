"""Two worlds whose law is a hidden table over hidden signals.

A signal is something the law pays attention to, such as "how many a's so far, modulo 3". The law looks up
the combined value of a few signals in a random table. There are far more sets of signals than practice
puzzles, so what has to be learned is how to find signals, not which ones there are.

A puzzle is only used if
- the examples show every table entry that the questions need;
- the examples contradict every law that leaves out one of the signals, so every signal matters;
- every law that swaps one signal for another and still fits the examples answers the questions the same way.
"""

from __future__ import annotations

import random
from itertools import combinations, product

QUESTIONS = 3


def learn(columns: list[list], outcomes: list) -> dict | None:
    """The table that explains the outcomes by these signals, or None if they contradict it."""
    table: dict = {}
    for key, outcome in zip(zip(*columns), outcomes):
        if table.setdefault(key, outcome) != outcome:
            return None
    return table


def fair_answers(signals: list, pool: list, moments: list, outcomes: list, play) -> list | None:
    """The answers, if the puzzle meets the conditions above. play(signals, table) returns the answer to each
    question, or None where the table lacks an entry."""
    column = lambda signal: [signal(*m) for m in moments]
    columns = [column(s) for s in signals]
    table = learn(columns, outcomes)
    answers = play(signals, table)
    if None in answers or any(len(set(a)) == 1 for a in answers):
        return None
    for i in range(len(signals)):
        rest = columns[:i] + columns[i + 1:]
        if learn(rest, outcomes) is not None:
            return None
        for other in pool:
            if other not in signals:
                swapped = learn([*rest, column(other)], outcomes)
                if swapped is not None:
                    rival = play(signals[:i] + signals[i + 1:] + [other], swapped)
                    if any(r not in (None, a) for r, a in zip(rival, answers)):
                        return None
    return answers


def draw(rng, kinds: dict[str, list], count: int) -> list:
    """Different kinds are equally likely, however many variants each has."""
    return [rng.choice(kinds[kind]) for kind in rng.sample(sorted(kinds), count)]


# --- machine: a box that reads letters and answers each with a digit ---
# A signal sees the word up to and including the present letter, and the digits answered before it.

LETTERS = "abc"


def _depth(up, down, cap):
    def signal(word, _):
        depth = 0
        for x in word:
            depth = min(cap, depth + 1) if x == up else max(0, depth - 1) if x == down else depth
        return depth
    return signal


MACHINE = {
    "letters back": [lambda w, d, j=j: w[-1 - j] if len(w) > j else "" for j in (1, 2, 3, 4)],
    "count": [lambda w, d, x=x, m=m: w.count(x) % m for x in LETTERS for m in (2, 3, 4)],
    "place": [lambda w, d, m=m: len(w) % m for m in (2, 3, 4, 5)],
    "steps since": [lambda w, d, x=x, cap=cap: min(cap, len(w) - 1 - w.rfind(x)) for x in LETTERS for cap in (2, 3)],
    "pairs": [lambda w, d, p=x + y, m=m: sum(w[i:i + 2] == p for i in range(len(w))) % m for x, y in product(LETTERS, LETTERS) for m in (2, 3)],
    "depth": [_depth(x, y, cap) for x in LETTERS for y in LETTERS if x != y for cap in (2, 3)],
    "run": [lambda w, d, cap=cap: min(cap, len(w) - len(w.rstrip(w[-1]))) for cap in (2, 3, 4)],
    "own last digits": [lambda w, d, j=j: d[-j] if len(d) >= j else "" for j in (1, 2, 3)],
    "own total": [lambda w, d, m=m: sum(map(int, d)) % m for m in (2, 3, 4)],
    "first letter": [lambda w, d: w[0]],
}
NOW = lambda w, d: w[-1]
MACHINE_EXAMPLES = 60


def machine(rng: random.Random, level: int) -> tuple[dict, list]:
    """The present letter and `level` hidden signals, at most 4."""
    pool = [NOW, *(s for kind in MACHINE.values() for s in kind)]

    def run(word, signals, table, fill=False):
        digits = ""
        for n in range(1, len(word) + 1):
            key = tuple(s(word[:n], digits) for s in signals)
            if fill:
                table.setdefault(key, rng.choice("012"))
            if key not in table:
                return None
            digits += table[key]
        return digits

    while True:
        signals = [NOW, *draw(rng, MACHINE, min(level, 4))]
        # Level 5 answers a step late, which hides everything else.
        late = (lambda digits: "0" + digits[:-1]) if level == 5 else (lambda digits: digits)
        words = ["".join(rng.choice(LETTERS) for _ in range(rng.randint(12, 24))) for _ in range(MACHINE_EXAMPLES + QUESTIONS)]
        shown, asked, table = words[QUESTIONS:], words[:QUESTIONS], {}
        said = [run(w, signals, table, fill=True) for w in shown]
        steps = [(w[:n], d[:n]) for w, d in zip(shown, said) for n in range(1, len(w) + (level != 5))]  # the visible ones

        def play(signals, table):
            return [r and late(r) for r in (run(w, signals, table) for w in asked)]

        answers = fair_answers(signals, pool, [(w, d[:-1]) for w, d in steps], [d[-1] for _, d in steps], play)
        if answers and not set(asked) & set(shown):
            return {"examples": [[w, late(d)] for w, d in zip(shown, said)], "asked": asked}, answers


# --- cells: a ring of coloured cells that changes step by step ---
# A signal sees all rows so far and the number of the cell whose next colour is decided.

WIDTH, ROWS, HISTORIES, AHEAD, COLOURS = 24, 12, 4, 3, 3
NEAR = range(-3, 4)


def _nearest(direction):
    def signal(rows, i):
        for far in range(1, WIDTH):
            if colour := rows[-1][(i + direction * far) % WIDTH]:
                return colour
        return 0
    return signal


PLAIN = {f"cell {d}": [lambda rows, i, d=d: rows[-1][(i + d) % WIDTH]] for d in NEAR}
CELLS = {
    "earlier row": [lambda rows, i, d=d: rows[-2][(i + d) % WIDTH] for d in (-1, 0, 1)],
    "sum": [lambda rows, i, a=a, b=b: (rows[-1][(i + a) % WIDTH] + rows[-1][(i + b) % WIDTH]) % COLOURS for a, b in combinations(NEAR, 2)],
    "same": [lambda rows, i, a=a, b=b: rows[-1][(i + a) % WIDTH] == rows[-1][(i + b) % WIDTH] for a, b in combinations(NEAR, 2)],
    "count": [lambda rows, i, c=c, reach=reach: min(3, sum(rows[-1][(i + d) % WIDTH] == c for d in range(-reach, reach + 1)))
              for c in range(COLOURS) for reach in (1, 2, 3)],
    "crowd": [lambda rows, i, c=c, m=m: rows[-1].count(c) % m for c in range(COLOURS) for m in (2, 3)],
    "column": [lambda rows, i, m=m: i % m for m in (2, 3, 4)],
    "row number": [lambda rows, i, m=m: len(rows) % m for m in (2, 3)],
    "nearest": [_nearest(-1), _nearest(1)],
    "product": [lambda rows, i, a=a, b=b: rows[-1][(i + a) % WIDTH] * rows[-1][(i + b) % WIDTH] % COLOURS for a, b in combinations(NEAR, 2)],
    "sum of three": [lambda rows, i, t=t: sum(rows[-1][(i + d) % WIDTH] for d in t) % COLOURS for t in combinations(NEAR, 3)],
    "order": [lambda rows, i, a=a, b=b: rows[-1][(i + a) % WIDTH] < rows[-1][(i + b) % WIDTH] for a, b in combinations(NEAR, 2)],
    "largest": [lambda rows, i, a=a, b=b: max(rows[-1][(i + d) % WIDTH] for d in range(a, b + 1)) for a, b in combinations(NEAR, 2)],
    "changed": [lambda rows, i, d=d: rows[-1][(i + d) % WIDTH] == rows[-2][(i + d) % WIDTH] for d in NEAR],
    "far side": [lambda rows, i: rows[-1][(i + WIDTH // 2) % WIDTH], lambda rows, i: rows[-1][WIDTH - 1 - i]],
}
CELL_LEVELS = {1: (2, 1), 2: (1, 2), 3: (1, 3), 4: (0, 4), 5: (0, 5)}  # plain cells, other signals


def cells(rng: random.Random, level: int) -> tuple[dict, list]:
    pool = [s for kind in (PLAIN | CELLS).values() for s in kind]

    def extend(rows, count, signals, table, fill=False):
        rows = list(rows)
        while len(rows) < count:
            keys = [tuple(s(rows, i) for s in signals) for i in range(WIDTH)]
            if fill:
                for key in keys:
                    table.setdefault(key, rng.randrange(COLOURS))
            if any(key not in table for key in keys):
                return None
            rows.append([table[key] for key in keys])
        return rows

    text = lambda row: "".join(map(str, row))
    while True:
        plain, other = CELL_LEVELS[level]
        signals, table = draw(rng, PLAIN, plain) + draw(rng, CELLS, other), {}
        starts = [[[rng.randrange(COLOURS) for _ in range(WIDTH)] for _ in range(2)] for _ in range(HISTORIES + QUESTIONS)]
        shown = [extend(s, ROWS, signals, table, fill=True) for s in starts[:HISTORIES]]
        asked = starts[HISTORIES:]
        if any(len(set(rows[-1])) == 1 for rows in shown):
            continue  # it died out
        moments = [(rows[:n], i) for rows in shown for n in range(2, ROWS) for i in range(WIDTH)]
        outcomes = [rows[n][i] for rows in shown for n in range(2, ROWS) for i in range(WIDTH)]

        def play(signals, table):
            return [rows and text(rows[-1]) for rows in (extend(s, 2 + AHEAD, signals, table) for s in asked)]

        if answers := fair_answers(signals, pool, moments, outcomes, play):
            return {"histories": [[text(r) for r in rows] for rows in shown], "asked": [[text(r) for r in s] for s in asked]}, answers
