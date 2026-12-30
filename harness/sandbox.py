"""Starts the locked-down container and enforces its limits from outside."""

from __future__ import annotations

import atexit
import contextlib
import json
import queue
import subprocess
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

IMAGE = "python@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f"  # 3.13-slim
RUNNER = Path(__file__).with_name("runner.py").read_text(encoding="utf-8")
MAX_MESSAGE = 20_000_000
LOG_TAIL = 20_000
DOCKER_FAILED = 125  # exit code when docker run itself fails, as opposed to the program in it


class LostConnection(RuntimeError):
    """Docker, or the way to it, was gone for a moment. No program did that, so the work has to be repeated."""


class Link:
    """Tells a lost connection from a program that ended by itself, which look the same from outside.

    A silent stream from Docker stays open next to the containers. All of them share one way to Docker, so if it
    breaks, the stream ends as well. A program in a container has no influence on it."""

    def __init__(self):
        self.breaks, self.up, self.stream = 0, threading.Event(), None
        self._start, self._started = threading.Lock(), False

    def _watch(self) -> None:
        while True:
            if subprocess.run(["docker", "version"], capture_output=True).returncode == 0:
                self.stream = subprocess.Popen(["docker", "events", "--filter", "event=sing-nothing"], stdin=subprocess.DEVNULL,
                                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self.up.set()
                self.stream.wait()
                self.breaks += 1
                self.up.clear()
            time.sleep(1)

    def mark(self, patience: float = 3600) -> int:
        """Waits for Docker to be there. The number is for `broke_since`."""
        with self._start:
            if not self._started:
                self._started = True
                threading.Thread(target=self._watch, daemon=True).start()
                atexit.register(lambda: self.stream and self.stream.kill())
        if not self.up.wait(patience):
            raise RuntimeError("Docker cannot be reached")
        return self.breaks

    def broke_since(self, mark: int) -> bool:
        for _ in range(30):  # the stream may end a moment after the container
            if self.breaks != mark or not self.up.is_set():
                return True
            time.sleep(0.1)
        return False


LINK = Link()


@dataclass
class Outcome:
    result: object = None
    error: str | None = None  # the system's own failure: it crashed, stalled or broke the protocol
    reported: bool = False  # the program told the error itself, so no lost connection is to blame
    calls_used: int = 0
    trials_used: int = 0
    own_seconds: float = 0.0  # time spent in the system's code, not waiting for the model
    log: str = ""


def _command(name: str) -> list[str]:
    return [
        "docker", "run", "--rm", "-i", "--name", name,
        "--network", "none",
        "--read-only", "--tmpfs", "/tmp:rw,size=64m,mode=1777",
        "--user", "65534:65534",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--pids-limit", "64", "--memory", "1g", "--memory-swap", "1g", "--cpus", "2",
        IMAGE, "python", "-I", "-u", "-c", RUNNER,
    ]


def run(*args, **options) -> Outcome:
    """`run_once`, but a failure while the connection to Docker broke is nobody's failure and raises LostConnection."""
    mark = LINK.mark()
    try:
        outcome = run_once(*args, **options)
    except LostConnection:
        raise
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
        if LINK.broke_since(mark):
            raise LostConnection(str(exc)) from exc
        raise
    if outcome.error and not outcome.reported and LINK.broke_since(mark):
        raise LostConnection(outcome.error)
    return outcome


def run_once(
    files: dict[str, str],
    module: str,
    function: str,
    arguments: list,
    calls: int,
    ask_many: Callable[[list[str]], list[str]],
    own_time_limit: float = 1200,
    trials: int = 0,
    try_out: Callable[[object, list[str]], dict] | None = None,
) -> Outcome:
    """Run `module.function(*arguments, api)` from `files` inside a new container.

    `ask_many` and `try_out` run on the host. If one raises, the container is stopped and the
    exception passes through, so an outage or usage limit is never scored as a wrong answer.
    """
    name = f"exam-{uuid.uuid4().hex[:12]}"
    process = subprocess.Popen(
        _command(name), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace",
    )
    messages: queue.Queue = queue.Queue()
    log: list[str] = []

    def read_messages():
        while line := process.stdout.readline(MAX_MESSAGE):
            messages.put(line)
        messages.put(None)

    def read_log():
        while chunk := process.stderr.read(1000):
            log.append(chunk)
            del log[: max(0, len(log) - LOG_TAIL // 1000)]

    threads = [threading.Thread(target=t, daemon=True) for t in (read_messages, read_log)]
    for thread in threads:
        thread.start()

    outcome = Outcome()

    def send(message) -> bool:
        # Only this write may be blamed on the container. Errors raised by `ask_many` are the
        # host's own and must pass through.
        try:
            process.stdin.write(json.dumps(message) + "\n")
            process.stdin.flush()
            return True
        except OSError as exc:
            outcome.error = f"lost contact with the container: {exc}"
            return False

    try:
        if not send({"files": files, "module": module, "function": function, "arguments": arguments,
                     "calls": calls, "trials": trials}):
            return outcome
        while True:
            waiting_since = time.monotonic()
            try:
                line = messages.get(timeout=max(0.0, own_time_limit - outcome.own_seconds))
            except queue.Empty:
                outcome.error = f"stopped after {own_time_limit:.0f}s of its own running time"
                return outcome
            finally:
                outcome.own_seconds += time.monotonic() - waiting_since
            if line is None:
                if process.wait(timeout=30) == DOCKER_FAILED:
                    raise RuntimeError(f"Docker could not start the container: {''.join(log)[-500:]}")
                outcome.error = "the container ended without a result"
                return outcome
            try:
                message = json.loads(line)
                op = message["op"]
                prompts = [str(p) for p in message["prompts"]] if op == "ask" else []
                drafts = message["files"] if op == "try" else None
                ids = list(dict.fromkeys(str(i) for i in message["ids"])) if op == "try" else []
            except (ValueError, KeyError, TypeError):
                outcome.error = "unreadable message from the container"
                return outcome
            if op == "ask":
                allowed = prompts[: calls - outcome.calls_used]
                outcome.calls_used += len(allowed)
                replies = ask_many(allowed) if allowed else []
                if not send({
                    "replies": replies + [None] * (len(prompts) - len(allowed)),
                    "calls_left": calls - outcome.calls_used,
                }):
                    return outcome
            elif op == "try":
                allowed = ids[: trials - outcome.trials_used]
                outcome.trials_used += len(allowed)
                report = try_out(drafts, allowed) if allowed else {"results": [], "error": "no trial puzzles left", "log": ""}
                if not send({"report": report, "trials_left": trials - outcome.trials_used}):
                    return outcome
            elif op == "done":
                outcome.result = message.get("result")
                return outcome
            else:
                outcome.error, outcome.reported = str(message.get("error")), True
                return outcome
    finally:
        subprocess.run(["docker", "kill", name], capture_output=True)
        process.wait(timeout=30)
        for thread in threads:
            thread.join(timeout=5)
        for pipe in (process.stdin, process.stdout, process.stderr):
            with contextlib.suppress(OSError):
                pipe.close()
        outcome.log = "".join(log)
