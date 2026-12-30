"""Measures how much processor time a solver takes on practice puzzles, which try-outs do not report.

Like improve_tools, it never raises: without a measurement the improver goes on without the information.
"""

import json

from improve_tools import run_script

# Runs each puzzle in a process of its own, two at a time, and starts no more after 40 seconds.
# Each gets at most 400 MB, so that two hungry solvers together cannot exhaust the improver's 1 GB.
TIMER = '''\
import json, os, resource, time

puzzles = json.load(open("puzzles.json"))
total, start, running, times = len(puzzles), time.monotonic(), {}, {}
while puzzles or running:
    if puzzles and len(running) < 2 and time.monotonic() - start < 40:
        p = puzzles.pop(0)
        pid = os.fork()
        if pid == 0:
            try:
                resource.setrlimit(resource.RLIMIT_CPU, (4, 4))
                resource.setrlimit(resource.RLIMIT_AS, (400 * 1024 * 1024, 400 * 1024 * 1024))
                null = os.open(os.devnull, os.O_WRONLY)
                os.dup2(null, 1)
                os.dup2(null, 2)
                from solve import solve
                solve(p["puzzle"])
            finally:
                os._exit(0)
        running[pid] = p["id"]
        continue
    if not running:
        break
    pid, _, usage = os.wait4(-1, 0)
    if pid in running:
        times[running.pop(pid)] = usage.ru_utime + usage.ru_stime
slowest = sorted(times.items(), key=lambda t: -t[1])[:8]
print("TIMES Processor time, measured on", len(times), "of", total, "practice puzzles (limit 2 s, stopped at 4 s):",
      sum(t > 1.8 for t in times.values()), "took over 1.8 s. Slowest:",
      ", ".join("%s %.2f s" % t for t in slowest))
'''


def time_notes(files, puzzles):
    """One line about the solver's running time, or an empty string."""
    try:
        data = {"puzzles.json": json.dumps([{"id": p["id"], "puzzle": p["puzzle"]} for p in puzzles])}
        code, output = run_script(files, TIMER, data, 55)
        if code == 0 and "TIMES " in output:
            return output.split("TIMES ", 1)[1].strip()
    except Exception:
        pass
    return ""

