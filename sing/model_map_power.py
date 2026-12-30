"""How often MODEL-MAP.md makes each claim, for made-up truths. No model calls.    python -m sing.model_map_power"""

import math
import random
from concurrent.futures import ProcessPoolExecutor
from datetime import date

from . import model_map

DAYS = model_map.FAMILIES["opus"]
RUNS = 600
TRUTHS = {  # rating by years since the first model
    "no progress": lambda y: 1000,
    "steady, 750 to 1100": lambda y: 750 + 327 * y,
    "speeding up, 750 to 1100": lambda y: 750 + 113 * y + 200 * y * y,
    "speeding up strongly, 800 to 1200": lambda y: 800 - 54 * y + 400 * y * y,
}


def points(rating: float) -> float:
    """In a world where every level is worth 50 points at a rating of 1000."""
    return 1 / (1 + 10 ** ((1000 - rating) / 400))


def claimed(case: tuple) -> list[int]:
    """Percent of runs in which each claim is made. Uneven: how far models lie from the curve, in rating points. Noise: spread from
    question set to question set, in points. Jump: added to the newest model alone."""
    truth, models, uneven, noise, jump = case
    rng, hits = random.Random(str(case)), [0, 0, 0]
    names = list(DAYS)[-models:]
    for _ in range(RUNS):
        family = []
        for name in names:
            years = (date.fromisoformat(DAYS[name]) - date.fromisoformat(DAYS["opus-4.5"])).days / 365.25
            true = points(TRUTHS[truth](years) + rng.gauss(0, uneven) + (jump if name == names[-1] else 0))
            sets = [{f"w{i}": min(max(rng.gauss(true, noise * math.sqrt(6) / 100), 0), 1) for i in range(6)} for _ in range(5)]
            family.append({"model": name, "released": DAYS[name], "sets": [{"set": n, "exam": s, "answers": 24, "empty": 0} for n, s in enumerate(sets, 1)]})
        for i, made in enumerate(model_map.claims(family, [0.0, 0.01, -0.01])["claims"].values()):
            hits[i] += made
    return [round(100 * h / RUNS) for h in hits]


def main() -> None:
    cases = [(t, m, u, 1.6, 0) for m in (7, 5) for t in TRUTHS for u in (0, 30, 60)]
    cases += [(t, 7, 30, 4.0, 0) for t in TRUTHS]
    cases += [("no progress", 7, 30, 1.6, 80), ("steady, 750 to 1100", 7, 0, 1.6, 120), ("steady, 750 to 1100", 7, 30, 1.6, 120)]
    print("truth | models | uneven | noise | jump of the newest | newest beats oldest, better over time, speeding up (%)")
    with ProcessPoolExecutor(4) as pool:
        for case, result in zip(cases, pool.map(claimed, cases)):
            print(*case, result, sep=" | ", flush=True)


if __name__ == "__main__":
    main()
