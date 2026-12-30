"""Which of two kinds is this creature? The law combines yes-or-no tests of its traits.

A puzzle is only used if the known creatures contradict every law that leaves out one of the tests, and
every law that swaps one test for another and still fits them says the same about the creatures asked about.
"""

from __future__ import annotations

import operator
import random
from functools import cache
from itertools import combinations, permutations

TRAITS, KNOWN, ASKED = 8, 120, 10
WAYS = {"and": operator.and_, "or": operator.or_, "xor": operator.xor}


@cache
def tests() -> dict[str, list]:
    """Every test there is, by kind."""
    spots, limits = range(TRAITS), range(2, 8)
    pairs, ordered = list(combinations(spots, 2)), list(permutations(spots, 2))
    return {
        "over": [lambda v, a=a, t=t: v[a] > t for a in spots for t in limits],
        "more than": [lambda v, a=a, b=b: v[a] > v[b] for a, b in pairs],
        "sum over": [lambda v, a=a, b=b, t=t: v[a] + v[b] > t for a, b in pairs for t in range(6, 13)],
        "divides": [lambda v, a=a, k=k: v[a] % k == 0 for a in spots for k in (2, 3)],
        "sum divides": [lambda v, a=a, b=b, k=k: (v[a] + v[b]) % k == 0 for a, b in pairs for k in (2, 3)],
        "far apart": [lambda v, a=a, b=b, k=k: abs(v[a] - v[b]) > k for a, b in pairs for k in (2, 3, 4)],
        "more than two": [lambda v, a=a, b=b, c=c, t=t: v[a] + v[b] > v[c] + t for a, b in pairs for c in spots if c not in (a, b) for t in (3, 5, 7)],
        "product": [lambda v, a=a, b=b, c=c: v[a] * v[b] > v[c] * 5 for a, b in pairs for c in spots if c not in (a, b)],
        "how many over": [lambda v, t=t, n=n: sum(x > t for x in v) >= n for t in limits for n in (3, 4, 5)],
        "how many different": [lambda v, n=n: len(set(v)) >= n for n in (5, 6)],
        "ranked": [lambda v, n=n, t=t: sorted(v)[n] > t for n in spots for t in limits],
        "where is the largest": [lambda v, n=n: v.index(max(v)) < n for n in (2, 3, 4)],
        "beats its neighbours": [lambda v, a=a: v[a] > v[a - 1] and v[a] > v[(a + 1) % TRAITS] for a in spots],
        "rises": [lambda v, n=n: sum(x < y for x, y in zip(v, v[1:])) >= n for n in (3, 4)],
        "total divides": [lambda v, k=k: sum(v) % k == 0 for k in (2, 3)],
    }


def generate(rng: random.Random, count: int) -> tuple[dict, list]:
    """`count` tests, joined one after the other."""
    kinds = tests()
    everything = (1 << KNOWN + ASKED) - 1
    known = (1 << KNOWN) - 1
    while True:
        herd = [[rng.randint(0, 9) for _ in range(TRAITS)] for _ in range(KNOWN + ASKED)]
        mask = lambda test: sum(1 << i for i, v in enumerate(herd) if test(v))  # one bit per creature
        chosen = [mask(rng.choice(kinds[kind])) for kind in rng.sample(sorted(kinds), count)]
        ways = [rng.choice(sorted(WAYS)) for _ in chosen[1:]]

        def law(masks):
            joined = masks[0]
            for way, m in zip(ways, masks[1:]):
                joined = WAYS[way](joined, m)
            return joined

        truth = law(chosen)
        if not 0.35 * KNOWN <= (truth & known).bit_count() <= 0.65 * KNOWN or not 3 <= (truth >> KNOWN).bit_count() <= 7:
            continue
        swap = lambda i, m: law(chosen[:i] + [m] + chosen[i + 1:]) ^ truth  # the creatures on which it differs
        if any(not swap(i, m) & known for i in range(count) for m in (0, everything)):
            continue  # a test that makes no difference
        pool = [mask(t) for kind in kinds.values() for t in kind]
        if any((off := swap(i, m)) and not off & known for i in range(count) for m in pool):
            continue  # the known creatures do not settle it
        names = ["zib" if truth >> i & 1 else "mup" for i in range(KNOWN + ASKED)]
        return {"known": [[v, n] for v, n in zip(herd[:KNOWN], names)], "asked": herd[KNOWN:]}, names[KNOWN:]


def score(answer, submitted) -> float:
    """Knowing the law roughly gets most creatures right, so only the last three count. Guessing earns 0.02."""
    if not isinstance(submitted, list) or len(submitted) != len(answer):
        return 0.0
    return max(0, sum(a == s for a, s in zip(answer, submitted)) - (ASKED - 3)) / 3
