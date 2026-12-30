"""The verdict from scores measured on the cloud machine. official.py <run> <rewrites>"""
import json, pathlib, sys
sys.path.insert(0, ".")
from sing import bench
rows = json.loads((pathlib.Path(__file__).with_name("rescore") / f"{sys.argv[1]}-cloud.json").read_text())
scores = {}
for name, _, now, _ in sorted(rows):
    world, n, gen = name.split("-")
    scores.setdefault(int(gen[3:]), {}).setdefault(world, []).append(now / 100)
v = bench.verdict([scores[g] for g in sorted(scores)], int(sys.argv[2]))
print(json.dumps({k: v[k] for k in ("reading", "ratings", "gain", "trend", "points", "whole_gain")}))