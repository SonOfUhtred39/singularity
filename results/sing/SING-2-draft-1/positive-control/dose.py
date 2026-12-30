"""Positive control: the original coach stopped after 1, 2, 3 or 4 calls. Rebuilt from saved replies, scored on the exam. No model calls.
Uses only jobs whose scores had been opened before: both difficulty checks and Astra's rough run, original coach only."""
import hashlib, importlib.util, json, pathlib, sys, time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
sys.path.insert(0, ".")
from sing import bench, box
from sing.worlds import PUBLIC, load_private, points

root = pathlib.Path("runs/sing/SING-2-draft-1")
worlds = PUBLIC | load_private(pathlib.Path("vault/sing/private"))
spec = importlib.util.spec_from_file_location("seed_improve", "sing/seed/improve.py"); coach = importlib.util.module_from_spec(spec); spec.loader.exec_module(coach)
jobs = [(root / f"calibration-{m}" / w, w, "calibration", m) for m in ("astra", "opus") for w in worlds if (root / f"calibration-{m}" / w / "job.json").exists()]
jobs += [(root / "astra-standard-chain1/exam" / f"{w}-{n}-gen0", w, f"exam{n}", "astra") for w in bench.EXAM for n in (0, 1)]


def stopped(folder, world, sets, calls):
    """What the original coach would have returned with this many calls."""
    replies = [r["reply"] for r in map(json.loads, (folder / "calls.jsonl").read_text(encoding="utf-8").splitlines()) if "reply" in r]
    practice = bench.question_set(worlds[world], f"{sets}-practice", bench.PRACTICE)
    api = SimpleNamespace(calls_left=calls, trials_left=400)
    def ask(_):
        api.calls_left -= 1
        return replies.pop(0) if replies else ""
    def try_out(draft, ids):
        api.trials_left -= len(ids)
        if bench.unusable(draft, "solve.py"): return {"results": [], "error": "unusable", "log": ""}
        key = hashlib.sha256(json.dumps([draft, ids], sort_keys=True).encode()).hexdigest()[:12]
        saved = json.loads((folder / "tries" / key / "result.json").read_text(encoding="utf-8"))
        return {"results": [{k: p[k] for k in ("id", "submitted", "score")} for p in saved["puzzles"]], "error": saved["error"], "log": saved["log"]}
    api.ask, api.try_out = ask, try_out
    return coach.improve(bench.seed("solve.py"), worlds[world].about, [{"id": p.id, "puzzle": p.puzzle, "answer": p.answer} for p in practice], api)


def work(job):
    (folder, world, sets, model), calls = job
    files = stopped(folder, world, sets, calls)
    same = files == json.loads((folder / "job.json").read_text(encoding="utf-8"))["files"]
    puzzles = bench.question_set(worlds[world], f"{sets}-exam", bench.QUESTIONS)
    records, _ = box.solve(files, [p.puzzle for p in puzzles])
    score = sum(points(worlds[world], p.answer, r.get("answer")) for p, r in zip(puzzles, records, strict=True)) / len(puzzles)
    return {"model": model, "world": world, "sets": sets, "calls": calls, "score": score, "ability": bench.ability(world, score), "same_as_job": same}


if __name__ == "__main__":
    started = time.monotonic()
    with ThreadPoolExecutor(12) as pool:
        rows = list(pool.map(work, [(j, k) for k in (1, 2, 3, 4) for j in jobs]))
    pathlib.Path(__file__).with_name("dose.json").write_text(json.dumps(rows))
    print(len(jobs), "jobs; rebuilt solver equals the saved one after 4 calls:", sum(r["same_as_job"] for r in rows if r["calls"] == 4), "| minutes", round((time.monotonic() - started) / 60, 1))
    for k in (1, 2, 3, 4):
        r = [x for x in rows if x["calls"] == k]
        print(k, "calls:", round(100 * sum(x["score"] for x in r) / len(r), 1), "points, ability", round(sum(x["ability"] for x in r) / len(r), 2))