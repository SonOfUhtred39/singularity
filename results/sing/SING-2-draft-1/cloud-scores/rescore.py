"""Runs finished solvers again, wherever DOCKER_HOST points, on the same exam questions. No model calls."""
import json, os, pathlib, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, ".")
from sing import bench, box
from sing.worlds import PUBLIC, load_private, points

run, at_once = sys.argv[1], int(sys.argv[2])
worlds = PUBLIC | load_private(pathlib.Path("vault/sing/private"))
root = pathlib.Path("runs/sing/SING-2-draft-1") / run / "exam"
keep = pathlib.Path(__file__).with_name("rescore"); keep.mkdir(exist_ok=True)


def again(job):
    name = job.parent.name
    world, n, _ = name.split("-")
    d = json.loads(job.read_text(encoding="utf-8"))
    puzzles = bench.question_set(worlds[world], f"exam{n}-exam", bench.QUESTIONS)
    records, _ = box.solve(d["files"], [p.puzzle for p in puzzles])
    scores = [points(worlds[world], p.answer, r.get("answer")) for p, r in zip(puzzles, records, strict=True)]
    return name, 100 * d["score"], 100 * sum(scores) / len(scores), sum(r["cpu"] for r in records) / 60


if __name__ == "__main__":
    started = time.monotonic()
    with ThreadPoolExecutor(at_once) as pool:
        rows = list(pool.map(again, sorted(root.glob("*/job.json"))))
    where = "cloud" if os.environ.get("DOCKER_HOST") else "pc"
    (keep / f"{run}-{where}.json").write_text(json.dumps(rows))
    for name, before, now, cpu in rows: print(f"{name:<20} before {before:5.1f}  now {now:5.1f}  {now - before:+5.1f}   cpu {cpu:4.1f} min")
    print(where, "average change", round(sum(r[2] - r[1] for r in rows) / len(rows), 2), "| took", round((time.monotonic() - started) / 60, 1), "min")