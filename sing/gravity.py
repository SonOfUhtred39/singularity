"""An invented universe with its own gravity.

A law is a star whose pull falls off with an odd power of the distance, plus a random handful of the
ingredients below. There are thousands of combinations, so practice never shows them all.

A puzzle shows measurements and asks for three predictions. It is only used if
- fitting a law of the right form to the shown data alone recovers the answers from a start that is off by
  up to 10%, and no such fit gives other answers;
- no question lies so close to an edge that the data cannot tell on which side;
- ordinary inverse-square gravity, fitted as well as possible, gets all three wrong;
- leaving out any one ingredient of the law gets at least one wrong, so every ingredient matters.
"""

from __future__ import annotations

import random
from math import atan2, cos, exp, hypot, inf, pi, sin

TOLERANCE = 0.03  # a prediction may miss by 3% of the size of the right answer
QUESTIONS = 3
SHOWN = 40
LEVELS = {1: 1, 2: 2, 3: 4, 4: 6, 5: 8}  # level -> number of ingredients
GIVEN, WANTED = ("x", "y", "vx", "vy", "time"), ("ax", "ay")

between = lambda low, high: lambda rng: round(rng.uniform(low, high), 2)
either_way = lambda low, high: lambda rng: round(rng.choice((-1, 1)) * rng.uniform(low, high), 2)
INGREDIENTS = {  # what it does to the pull, and how its numbers are drawn
    "speed": {"b": between(0.05, 0.4)},  # stronger on fast probes
    "edge": {"R": between(4, 8), "f": between(0.4, 1.6)},  # past a distance the star pushes
    "planet": {"q": between(5, 25), "X": either_way(2.5, 7), "Y": either_way(2.5, 7)},  # an unseen second star
    "swirl": {"s": either_way(0.1, 0.5)},  # a sideways force on moving probes
    "drag": {"d": between(0.1, 0.5)},
    "wind": {"wx": either_way(0.3, 1.5), "wy": either_way(0.3, 1.5)},  # a steady push
    "tide": {"ta": between(0.3, 0.8), "tp": between(3, 9), "tf": between(0, 6)},  # comes and goes with time
    "lobes": {"la": between(0.3, 0.8), "ln": lambda rng: rng.choice((1, 2, 3)), "lf": between(0, 6)},  # differs by direction
    "ripple": {"ra": between(0.3, 0.8), "rl": between(2.5, 6), "rf": between(0, 6)},  # waves over distance
    "fade": {"L": between(3, 9)},  # dies out faster than any power
    "twist": {"c": either_way(0.3, 1.2)},  # does not point at the star
    "heading": {"h": between(0.4, 1.5)},  # stronger on probes that are leaving
    "moon": {"mq": between(5, 25), "mr": between(2.5, 6), "mt": either_way(6, 20), "mf": between(0, 6)},  # an unseen star going round
    "core": {"e": between(1, 3)},  # the star is not a point
    "whirl": {"u": either_way(2, 10)},  # drags everything round, less so far out
    "thick air": {"D": between(0.05, 0.2)},  # a drag that grows with the square of the speed
    "shear": {"S": either_way(0.05, 0.25)},  # a sideways push that grows with height
    "magnet": {"g": either_way(0.5, 3)},  # a sideways force on moving probes, strongest near the star
}
FIXED = {"R", "ln"}  # numbers that data can only bracket or that are whole


def acceleration(law: dict, x: float, y: float, vx: float, vy: float, t: float) -> tuple[float, float]:
    r = hypot(x, y)
    pull = law["k"] * hypot(r, law.get("e", 0.0)) ** -law["p"]
    if "b" in law:
        pull *= 1 + law["b"] * (vx * vx + vy * vy)
    if "h" in law and x * vx + y * vy > 0:
        pull *= 1 + law["h"]
    if "ta" in law:
        pull *= 1 + law["ta"] * sin(2 * pi * t / law["tp"] + law["tf"])
    if "la" in law:
        pull *= 1 + law["la"] * cos(law["ln"] * atan2(y, x) + law["lf"])
    if "ra" in law:
        pull *= 1 + law["ra"] * sin(2 * pi * r / law["rl"] + law["rf"])
    if "L" in law:
        pull *= exp(-r / law["L"])
    if r > law.get("R", inf):
        pull *= -law["f"]
    turn = law.get("c", 0.0)
    ax, ay = -pull * (x * cos(turn) - y * sin(turn)) / r, -pull * (x * sin(turn) + y * cos(turn)) / r
    for strength, (px, py) in others(law, t):
        dx, dy = x - px, y - py
        d = max(hypot(dx, dy), 1e-3)
        pull = strength * d ** -law["p"]
        ax, ay = ax - pull * dx / d, ay - pull * dy / d
    drag = law.get("d", 0.0) + law.get("D", 0.0) * hypot(vx, vy)
    side = law.get("s", 0.0) + law.get("g", 0.0) / r
    whirl = law.get("u", 0.0) / (r * r)
    ax += law.get("wx", 0.0) - side * vy - drag * vx - whirl * y + law.get("S", 0.0) * y
    ay += law.get("wy", 0.0) + side * vx - drag * vy + whirl * x
    return ax, ay


def others(law: dict, t: float) -> list[tuple[float, tuple[float, float]]]:
    """Strength and place of the stars that nobody has noticed."""
    found = [(law["q"], (law["X"], law["Y"]))] if "q" in law else []
    if "mq" in law:
        angle = 2 * pi * t / law["mt"] + law["mf"]
        found.append((law["mq"], (law["mr"] * cos(angle), law["mr"] * sin(angle))))
    return found


def close(a, b) -> bool:
    return hypot(*(p - q for p, q in zip(a, b, strict=True))) <= TOLERANCE * hypot(*b)


# --- the reference solver: knows the form of the law, and gets its numbers by least squares ---

def solve_linear(a: list[list[float]], b: list[float]) -> list[float] | None:
    n, m = len(b), [row[:] + [v] for row, v in zip(a, b)]
    for i in range(n):
        pivot = max(range(i, n), key=lambda r: abs(m[r][i]))
        if abs(m[pivot][i]) < 1e-14:
            return None
        m[i], m[pivot] = m[pivot], m[i]
        for r in range(n):
            if r != i:
                w = m[r][i] / m[i][i]
                m[r] = [x - w * y for x, y in zip(m[r], m[i])]
    return [m[i][n] / m[i][i] for i in range(n)]


def fit(start: dict, cases: list, data: list, held=FIXED, rounds: int = 40) -> tuple[float, dict]:
    """Levenberg-Marquardt with numeric slopes. Returns (root mean square misfit, law)."""
    names = [n for n in start if n not in held]
    sizes = [hypot(*seen) + 1e-3 for seen in data]

    def misfit(values):
        law, out = {**start, **dict(zip(names, values))}, []
        try:
            for case, seen, size in zip(cases, data, sizes):
                out += [(g - s) / size for g, s in zip(acceleration(law, *case), seen)]
            return out, sum(x * x for x in out)
        except (OverflowError, ZeroDivisionError):
            return None, inf

    values = [start[n] for n in names]
    r, cost = misfit(values)
    damping = 1e-3
    for _ in range(rounds):
        if r is None or cost / len(r) < 1e-9:
            break
        columns = []
        for i in range(len(values)):
            shifted, _ = misfit([v + (1e-6 if j == i else 0) for j, v in enumerate(values)])
            if shifted is None:
                return inf, start
            columns.append([(a - b) / 1e-6 for a, b in zip(shifted, r)])
        normal = [[sum(a * b for a, b in zip(c, d)) for d in columns] for c in columns]
        slope = [-sum(a * b for a, b in zip(c, r)) for c in columns]
        for _ in range(8):
            step = solve_linear([[v * (1 + damping) + 1e-12 if i == j else v for j, v in enumerate(row)]
                                 for i, row in enumerate(normal)], slope)
            trial = [v + s for v, s in zip(values, step)] if step else values
            new_r, new_cost = misfit(trial)
            if new_cost < cost:
                gained = cost - new_cost
                values, r, cost, damping = trial, new_r, new_cost, damping / 5
                break
            damping *= 5
        else:
            break
        if gained < 1e-9 * cost:
            break
    return ((cost / len(r)) ** 0.5 if r else inf), {**start, **dict(zip(names, values))}


# --- making puzzles ---

def draw_law(rng, count: int) -> tuple[dict, list[str]]:
    chosen = rng.sample(sorted(INGREDIENTS), count)
    law = {"k": round(rng.uniform(8, 50), 1), "p": rng.choice([1.2, 1.3, 1.4, 1.5, 1.6, 2.4, 2.5, 2.6, 2.7, 2.8])}
    for name in chosen:
        law |= {number: draw(rng) for number, draw in INGREDIENTS[name].items()}
    return law, chosen


def draw_case(rng, law: dict) -> tuple:
    """A measurement clear of every star and of the edge, where tiny differences decide everything."""
    while True:
        case = (*(round(rng.uniform(-9, 9), 1) for _ in range(2)), *(round(rng.uniform(-4, 4), 1) for _ in range(2)),
                round(rng.uniform(0, 20), 1))
        r = hypot(*case[:2])
        if r >= 1 and abs(r - law.get("R", inf)) > 0.3 and all(hypot(case[0] - x, case[1] - y) > 1.2 for _, (x, y) in others(law, case[4])):
            return case


def problem_with(rng, law: dict, chosen: list[str], cases: list, data: list, questions: list, answers: list) -> str | None:
    """Why this puzzle is not fair or not interesting, or None."""
    right = lambda other: [close(acceleration(other, *q), a) for q, a in zip(questions, answers)]
    if "R" in law:
        far = [hypot(*c[:2]) for c in cases]
        inside, outside = max((r for r in far if r < law["R"]), default=0), min((r for r in far if r > law["R"]), default=inf)
        if any(inside < hypot(*q[:2]) < outside for q in questions):
            return "the data cannot tell on which side of the edge a question lies"
    starts = [{n: v if n in FIXED else v * rng.uniform(0.9, 1.1) for n, v in law.items()} for _ in range(3)]
    good = [found for misfit, found in (fit(start, cases, data) for start in starts) if misfit < 2e-3]
    if not good:
        return "the reference solver could not fit the data"
    if not all(all(right(found)) for found in good):
        return "two laws fit the data but disagree on a question"
    if any(right(fit({"k": law["k"], "p": 2.0}, cases, data, held={"p"})[1])):
        return "ordinary gravity already gets one right"
    for name in chosen:
        if all(right(fit({n: v for n, v in law.items() if n not in INGREDIENTS[name]}, cases, data)[1])):
            return f"{name} makes no difference"
    return None


def make(rng: random.Random, level: int, rejected: list[str] | None = None):
    """Returns (cases shown, what was measured, questions, answers, law)."""
    rounded = lambda values: tuple(float(f"{v:.4g}") for v in values)
    while True:
        law, chosen = draw_law(rng, LEVELS[level])
        cases = [draw_case(rng, law) for _ in range(SHOWN + QUESTIONS)]
        measured = [rounded(acceleration(law, *c)) for c in cases]
        parts = cases[:SHOWN], measured[:SHOWN], cases[SHOWN:], measured[SHOWN:]
        trouble = problem_with(rng, law, chosen, *parts)
        if trouble is None:
            return *parts, law
        if rejected is not None:
            rejected.append(trouble)


def generate(rng: random.Random, level: int) -> tuple[dict, list]:
    cases, data, questions, answers, _ = make(rng, level)
    puzzle = {"given": GIVEN, "wanted": WANTED, "measurements": [[*c, *d] for c, d in zip(cases, data)], "asked": questions}
    return puzzle, answers
