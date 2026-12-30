"""Planted lines again, but each real line and its frozen partner share generations 0 and 1, and are compared as a pair."""
import random, sys
sys.path.insert(0, "."); sys.path.insert(0, sys.argv[1])
import planted as P
from sing import bench
low = lambda v: bench.average(v)[1][0]
slope = lambda l: sum(s * v for s, (_, v) in zip(P.SLOPE, l))
def study(real, frozen, wobble, pool, lines, shared, times=300):
    n = 0
    for _ in range(times):
        r = [P.line(*real, wobble, pool) for _ in range(lines)]
        if shared:
            f = []
            for l in r:
                # same start; afterwards the frozen line goes its own way from where the real one stood after the first rewrite
                g = P.line(*frozen, wobble, pool); f.append(l[:2] + g[2:])
            rec = low([a[-1][1] - b[-1][1] for a, b in zip(r, f)]) > 0 and low([slope(a) - slope(b) for a, b in zip(r, f)]) > 0
        else:
            f = [P.line(*frozen, wobble, pool) for _ in range(lines)]
            rec = P.low_diff([l[-1][1] for l in r], [l[-1][1] for l in f]) > 0 and P.low_diff([slope(l) for l in r], [slope(l) for l in f]) > 0
        gain = bench.average([100 * (l[-1][0] - l[0][0]) for l in r])
        n += rec and gain[0] >= 5 and gain[1][0] > 0 and low([bench.trend([v for _, v in l]) for l in r]) > 0 and 100 * sum(l[-1][0] for l in r) / lines <= 90
    return round(100 * n / times)
print("pairs | wobble | growing found: separate, shared | steady called growing: separate, shared")
for lines in (8, 10):
    for wobble in (.15, .3):
        row = [study((P.first, k), (P.first, 1.0) if k > 1 else (0.0, 1.0), wobble, P.B, lines, sh) for k in (1.3, 1.0) for sh in (False, True)]
        print(lines, "|", wobble, "|", *row, flush=True)