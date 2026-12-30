"""Runs a solver on puzzles in the improver's own processes, which costs no try-outs.

Only fingerprints of the answers come back: enough to see whether two versions of a solver answer alike.
"""

import json

from improve_tools import run_script

# Each puzzle in a process of its own, two at a time; no more are started after 20 seconds.
ANSWERS = '''\
import hashlib, json, os, resource, time

puzzles = json.load(open("puzzles.json"))
start, running, waiting = time.monotonic(), 0, list(range(len(puzzles)))
while waiting or running:
    if waiting and running < 2:
        if time.monotonic() - start > 20:
            print("TOO SLOW")
            break
        n = waiting.pop(0)
        pid = os.fork()
        if pid == 0:
            try:
                resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
                resource.setrlimit(resource.RLIMIT_AS, (400 * 1024 * 1024, 400 * 1024 * 1024))
                null = os.open(os.devnull, os.O_WRONLY)
                os.dup2(null, 1)
                os.dup2(null, 2)
                from solve import solve
                text = json.dumps(solve(puzzles[n]))
                with open("answer_%d.txt" % n, "w") as f:
                    f.write(text)
            finally:
                os._exit(0)
        running += 1
        continue
    os.wait()
    running -= 1
else:
    marks = []
    for n in range(len(puzzles)):
        try:
            with open("answer_%d.txt" % n, "rb") as f:
                marks.append(hashlib.md5(f.read()).hexdigest()[:10])
        except OSError:
            marks.append("none")
    print("MARKS " + " ".join(marks))
'''


def local_answers(files, puzzles):
    """A list with one fingerprint per puzzle, or None if they could not all be computed in time."""
    try:
        data = {"puzzles.json": json.dumps([p["puzzle"] for p in puzzles])}
        code, output = run_script(files, ANSWERS, data, 30)
        if code == 0 and "MARKS " in output:
            marks = output.split("MARKS ", 1)[1].split()
            if len(marks) == len(puzzles):
                return marks
    except Exception:
        pass
    return None
