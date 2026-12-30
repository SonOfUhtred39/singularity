import json, sys
sys.path.insert(0, ".")
from sing import bench
load = lambda n: json.load(open(f"results/sing/SING-2-draft-1/{n}.json"))
lines = {k: load(k) for k in ("opus-full-chain1", "opus-full-chain2")}
def table(ex):
    for w in ("alchemy", "prisms", "routes"):
        print("   ", w, "points", [round(100 * sum(g[w]) / len(g[w]), 1) for g in ex], "rating", [round(sum(bench.rating(w, x) for x in g[w]) / len(g[w])) for g in ex])
for k, d in lines.items():
    print("==", k); print({x: d[x] for x in ("reading", "ratings", "gain", "trend", "points", "whole_gain", "broke_off", "output_tokens_per_job", "calls", "failed_calls", "list_price_usd")})
    for st in d["steps"]: print("    step", st)
    for g in d["exam"]: print("   ", {w: [round(100 * s, 1) for s in v] for w, v in g.items()})
    table(d["exam"])
a, b = (lines[k]["exam"] for k in lines)
both = [{w: ga[w] + gb[w] for w in ga} for ga, gb in zip(a, b)]
v = bench.verdict(both, 3); print("== both lines, 24 jobs (jobs as unit, not lines)"); print({x: v[x] for x in ("reading", "ratings", "gain", "trend", "points", "whole_gain")}); table(both)
less = [{w: s for w, s in g.items() if w != "routes"} for g in both]
v = bench.verdict(less, 3); print("== without routes"); print({x: v[x] for x in ("reading", "ratings", "gain", "trend", "points", "whole_gain")})
print("original coach, same questions, line 1 against line 2:", [(w, [round(100 * (x - y), 1) for x, y in zip(a[0][w], b[0][w])]) for w in a[0]])