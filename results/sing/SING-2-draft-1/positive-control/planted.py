"""Positive control, second half. Made-up lines with a known truth, and the spread of real scores. Protocol, third round, points 4 and 5.
A job's score = points expected at the planted ability in that world + a real deviation drawn from the pool. Then exactly the protocol's claims."""
import json, math, pathlib, random, sys
sys.path.insert(0, ".")
from sing import bench
here = pathlib.Path(__file__)
WORLDS = list(bench.BY_LEVEL)
odds = lambda p: math.log(p / (1 - p))
LEVELS = {w: [odds(min(max(p / 100, .02), .98)) for p in bench.BY_LEVEL[w]] for w in WORLDS}
expected = lambda w, a: sum(1 / (1 + math.exp(-l - a)) for l in LEVELS[w]) / 5
table = {w: [bench.ability(w, i / 1000) for i in range(1001)] for w in WORLDS}

# A: same world, original coach, other job (other questions, sometimes the other model)
by_world = {}
for r in json.loads(here.with_name("dose.json").read_text()):
    if r["calls"] == 4: by_world.setdefault(r["world"], []).append(r["score"])
A = [(v - sum(g) / len(g)) * (len(g) / (len(g) - 1)) ** .5 for g in by_world.values() if len(g) > 1 for v in g]
# B: Astra's rough run on the cloud: what is left after taking out the job's and the generation's average
rows = {}
for name, _, now, _ in json.loads((here.parent / "rescore" / "astra-standard-chain1-cloud.json").read_text()):
    w, n, g = name.split("-"); rows.setdefault((w, n), {})[int(g[3:])] = now / 100
job = {k: sum(v.values()) / 3 for k, v in rows.items()}; gen = [sum(v[g] for v in rows.values()) / 6 for g in range(3)]; all_ = sum(gen) / 3
B = [(rows[k][g] - job[k] - gen[g] + all_) * (18 / 10) ** .5 for k in rows for g in range(3)]
sd = lambda x: (sum(v * v for v in x) / len(x)) ** .5
print(f"spread of one job in points: A {100*sd(A):.1f} ({len(A)} values), B {100*sd(B):.1f} ({len(B)} values)")

xs = [x - 2.5 for x in range(6)]; SLOPE = [x / sum(v * v for v in xs) for x in xs]
first = next(a / 1000 for a in range(2000) if sum(expected(w, a / 1000) - expected(w, 0) for w in WORLDS) / 6 >= .05)
rng = random.Random(5)
UNIT = 400 / math.log(10)

def line(step, factor, wobble, pool):
    """Per generation: average points and rating of one job in each of the 6 worlds."""
    a, out = 0.0, []
    for g in range(6):
        s = [min(max(expected(w, a) + rng.choice(pool), 0), 1) for w in WORLDS]
        out.append((sum(s) / 6, 1000 + UNIT * sum(table[w][round(1000 * v)] for w, v in zip(WORLDS, s)) / 6))
        a += step + rng.gauss(0, wobble); step *= factor
    return out

def low_diff(x, y):
    n = len(x); mx, my = sum(x) / n, sum(y) / n
    v = (sum((i - mx) ** 2 for i in x) + sum((i - my) ** 2 for i in y)) / (n - 1) / n
    return mx - my - bench.T95[min(2 * n - 2, 20) - 1] * v ** .5

def study(real, frozen, wobble, pool, lines, times=1000):
    hit = {"helps": 0, "trend": 0, "recursion": 0, "claim3": 0, "easy": 0}
    for _ in range(times):
        r, f = ([line(*kind, wobble, pool) for _ in range(lines)] for kind in (real, frozen))
        gain = bench.average([100 * (l[-1][0] - l[0][0]) for l in r])
        helps = gain[0] >= 5 and gain[1][0] > 0
        speeds = bench.average([bench.trend([v for _, v in l]) for l in r])[1][0] > 0
        slope = lambda l: sum(s * v for s, (_, v) in zip(SLOPE, l))
        recursion = low_diff([l[-1][1] for l in r], [l[-1][1] for l in f]) > 0 and low_diff([slope(l) for l in r], [slope(l) for l in f]) > 0
        easy = 100 * sum(l[-1][0] for l in r) / lines > 90
        hit["easy"] += easy; hit["helps"] += helps; hit["recursion"] += helps and recursion
        hit["trend"] += helps and speeds and not easy; hit["claim3"] += helps and recursion and speeds and not easy
    return {k: round(100 * v / times) for k, v in hit.items()}

if __name__ == "__main__":
    print(f"first step of 5 points = {first:.2f} ability = {UNIT*first:.0f} rating points")
    print("spread wobble lines | truth | frozen lines | gain seen | speeding up | recursion | all three claims | exam too easy")
    for pool_name, pool in (("A", A), ("B", B)):
        for wobble in (.15, .3):
            for lines in (6, 8, 12):
                for truth, factor in (("steady", 1.0), ("growing", 1.3)):
                    for fz, frozen in (("flat", (0.0, 1.0)), ("steady", (first, 1.0))):
                        if truth == "steady" and fz == "steady": continue
                        h = study((first, factor), frozen, wobble, pool, lines, 500)
                        print(f"{pool_name} {wobble:4} {lines:2} | {truth:7} x{factor} | {fz:6} | {h['helps']:3}% | {h['trend']:3}% | {h['recursion']:3}% | {h['claim3']:3}% | {h['easy']:3}%", flush=True)