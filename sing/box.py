"""Runs a solver on puzzles inside a locked container, on a budget of processor time.

The budget is processor time and not time on the clock, so a busy computer does not cost a system
points. Every puzzle gets a fresh process that cannot start others, keep files or see the network. The
next puzzle is only sent in once this one is answered, so a solver cannot look at the others.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import threading
import uuid

from harness.sandbox import DOCKER_FAILED, IMAGE, LINK, LostConnection

CPU_SECONDS = 2  # per puzzle
STALL_SECONDS = 40  # on the clock, per puzzle, for a solver that sleeps instead of working
LONGEST_ANSWER = 1_000_000  # bytes
SLOTS = threading.Semaphore(int(os.environ.get("SING_SLOTS") or max(1, (os.cpu_count() or 2) // 2 - 1)))  # containers working at once

RUNNER = r'''
import ctypes, importlib.abc, importlib.util, json, os, resource, select, signal, sys, time, traceback

ctypes.CDLL(None).prctl(4, 0)  # PR_SET_DUMPABLE: a solver cannot reach into this process through /proc
job = json.loads(sys.stdin.readline())
files, limit, stall, longest = job["files"], job["cpu"], job["stall"], job["longest"]


class Modules(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Imports the system's files from memory, because nothing in here can be written."""

    def find_spec(self, name, path=None, target=None):
        return importlib.util.spec_from_loader(name, self) if name + ".py" in files else None

    def exec_module(self, module):
        name = module.__name__ + ".py"
        exec(compile(files[name], name, "exec"), module.__dict__)


sys.meta_path.insert(0, Modules())
link = os.dup(1)
os.dup2(2, 1)  # print() goes to the log
while line := sys.stdin.readline():
    receive, give = os.pipe()
    child = os.fork()
    if child == 0:
        for end in (0, link, receive):
            os.close(end)
        resource.setrlimit(resource.RLIMIT_CPU, (limit, limit))
        # A solver that watches the clock should see the time it is really charged for.
        time.time = time.monotonic = time.perf_counter = time.process_time
        time.time_ns = time.monotonic_ns = time.perf_counter_ns = time.process_time_ns
        try:
            import solve
            reply = json.dumps({"answer": solve.solve(json.loads(line))})
        except BaseException:
            reply = json.dumps({"error": traceback.format_exc()[-1500:]})
        with os.fdopen(give, "w") as pipe:
            pipe.write(reply)
        sys.stdout.flush()
        os._exit(0)
    os.close(give)
    reply, deadline, stopped = b"", time.monotonic() + stall, None
    while not stopped:
        if not select.select([receive], [], [], max(0, deadline - time.monotonic()))[0]:
            stopped = f"no answer after {stall} seconds on the clock"
        elif not (chunk := os.read(receive, 65536)):
            break
        elif len(reply := reply + chunk) > longest:
            stopped = "the answer is too long"
    if stopped:
        os.kill(child, signal.SIGKILL)
    os.close(receive)
    _, status, used = os.wait4(child, 0)
    cpu = used.ru_utime + used.ru_stime
    try:
        record = {"error": stopped} if stopped else json.loads(reply)
    except ValueError:
        record = {"error": f"stopped after {limit} seconds of processor time" if cpu > limit - 0.1 else
                           "killed, probably for using too much memory" if os.WIFSIGNALED(status) else "no answer"}
    record["cpu"] = round(cpu, 2)
    os.write(link, (json.dumps(record) + "\n").encode())
'''


def send(process: subprocess.Popen, message) -> None:
    process.stdin.write(json.dumps(message) + "\n")
    process.stdin.flush()


def solve(files: dict[str, str], puzzles: list) -> tuple[list[dict], str]:
    """One record per puzzle, {"answer"} or {"error"}, plus {"cpu"}; and the end of what was printed."""
    with SLOTS:
        mark = LINK.mark()
        try:
            records, log, whole = solve_once(files, puzzles)
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            if LINK.broke_since(mark):
                raise LostConnection(str(exc)) from exc
            raise
        if not whole and LINK.broke_since(mark):
            raise LostConnection("a solver was cut off")
    return records, log


def solve_once(files: dict[str, str], puzzles: list) -> tuple[list[dict], str, bool]:
    name = f"exam-{uuid.uuid4().hex[:12]}"
    command = [
        "docker", "run", "--rm", "-i", "--name", name, "--network", "none", "--read-only", "--user", "65534:65534",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--pids-limit", "2",
        "--memory", "1g", "--memory-swap", "1g", "--cpus", "1", IMAGE, "python", "-I", "-u", "-c", RUNNER,
    ]
    stop = lambda: subprocess.run(["docker", "kill", name], capture_output=True)
    records, log = [], [""]

    def read_log(pipe):
        while chunk := pipe.read(4000):
            log[0] = (log[0] + chunk)[-4000:]

    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, encoding="utf-8", errors="replace") as process:
        watchdog = threading.Timer(60 + (STALL_SECONDS + 5) * len(puzzles), stop)
        reader = threading.Thread(target=read_log, args=(process.stderr,), daemon=True)
        watchdog.start()
        reader.start()
        try:
            with contextlib.suppress(OSError):  # the container ended early
                send(process, {"files": files, "cpu": CPU_SECONDS, "stall": STALL_SECONDS, "longest": LONGEST_ANSWER})
                for puzzle in puzzles:
                    send(process, puzzle)
                    if not (line := process.stdout.readline()):
                        break
                    records.append(json.loads(line))
            with contextlib.suppress(OSError):
                process.stdin.close()
            code = process.wait(timeout=60)
            reader.join(timeout=5)
        finally:
            watchdog.cancel()
            stop()
    if code == DOCKER_FAILED:
        raise RuntimeError(f"Docker could not start the container: {log[0][-500:]}")
    missing = {"error": f"the container ended early: {log[0][-300:]}", "cpu": 0.0}
    return records + [missing] * (len(puzzles) - len(records)), log[0], code == 0 and len(records) == len(puzzles)
