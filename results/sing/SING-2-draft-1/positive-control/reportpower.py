"""How often would the report-card test see a real difference? 10 pairs, last generation, points. Rule: at least 5 points and the 90% range above 0."""
import sys
sys.path.insert(0, "."); sys.path.insert(0, sys.argv[1])
import planted as P
from sing import bench
def step_for(points):  # ability per step so that five steps give this many points
    return next(a / 1000 for a in range(3000) if sum(P.expected(w, a / 1000) - P.expected(w, 0) for w in P.WORLDS) / 6 >= points / 100) / 5 if points else 0.0
print("true difference | spread .05 | .21 | .3   (claims in % of 1000 tests)")
for d in map(int, sys.argv[2:] or (0, 3, 5, 8, 10, 15)):
    row = []
    for wobble in (.05, .21, .3):
        n = 0
        for _ in range(1000):
            diffs = [100 * (P.line(step_for(d), 1.0, wobble, P.B)[-1][0] - P.line(0.0, 1.0, wobble, P.B)[-1][0]) for _ in range(10)]
            m, r = bench.average(diffs); n += m >= 5 and r[0] > 0
        row.append(round(n / 10))
    print(f"{d:>15} |", " | ".join(f"{v:3}%" for v in row), flush=True)
