"""How much do steps differ from line to line, beyond the noise of the exam? Full-size lines finished so far."""
import json, math, pathlib, random, sys
sys.path.insert(0, ".")
from sing import bench
here = pathlib.Path(__file__)
def jobs_from(ex, skip=()): return [[bench.rating(w, ex[g][w][n]) for g in range(4)] for w in ex[0] if w not in skip for n in range(len(ex[0][w]))]
lines = {}
for k in ("opus-full-chain1", "opus-full-chain2", "opus-5.5-full-chain1", "astra-full-chain1-private"):
    ex = json.load(open(f"results/sing/SING-2-draft-1/{k}.json"))["exam"]; lines[k] = (jobs_from(ex), jobs_from(ex, ("routes",)))
t = {}
for name, _, now, _ in json.loads((here.parent / "rescore/astra-full-chain1-cloud.json").read_text()):
    w, n, g = name.split("-"); t.setdefault((w, n), {})[int(g[3:])] = bench.rating(w, now / 100)
astra = [[v[g] for g in range(4)] for v in t.values()]; lines["astra-full-chain1-private"] = tuple(x + astra for x in lines["astra-full-chain1-private"]) if "both" in sys.argv else lines["astra-full-chain1-private"]
var = lambda v: sum((x - sum(v) / len(v)) ** 2 for x in v) / (len(v) - 1)
for which, label in ((0, "all worlds"), (1, "without routes")):
    print("==", label)
    steps, noise = {}, {}
    for k, both in lines.items():
        rows = both[which]; d = [[r[g + 1] - r[g] for r in rows] for g in range(3)]
        steps[k] = [sum(x) / len(x) for x in d]; noise[k] = [var(x) / len(x) for x in d]
        first = bench.average(d[0]); print(k, "steps", [round(x) for x in steps[k]], "noise sd", [round(x ** .5) for x in noise[k]], "| first rewrite", round(first[0]), [round(x) for x in first[1]])
    between = sum(var([steps[k][g] for k in lines]) for g in range(3)) / 3; within = sum(noise[k][g] for k in lines for g in range(3)) / 9
    w = max(0, between - within) ** .5
    print(f"spread of steps between lines {between**.5:.0f}, of which exam noise {within**.5:.0f}; left for the lines themselves {w:.0f} rating points = {w*math.log(10)/400:.2f} on the ability scale")
    pooled = [r[1] - r[0] for both in lines.values() for r in both[which]]; m, rng = bench.average(pooled); print("first rewrite, all lines, jobs as unit:", round(m), [round(x) for x in rng], len(pooled), "| lines as unit:", [round(x) for x in (lambda a: [a[0], *a[1]])(bench.average([steps[k][0] for k in lines]))])
    later = [r[3] - r[1] for both in lines.values() for r in both[which]]; m, rng = bench.average(later); print("after the first rewrite (gen 1 to 3):", round(m), [round(x) for x in rng])