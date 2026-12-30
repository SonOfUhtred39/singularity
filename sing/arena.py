"""SING-3: a model with a real workspace learns hidden worlds, one after the other. Draft, nothing locked.

    python -m sing.arena play FOLDER --worlds SOURCE --count 5 --arm veteran --budget 10
    python -m sing.arena score FOLDER      # the silent exams, after the run
    python -m sing.arena serve FOLDER      # started by the client itself: the referee's tools

The model lives in the client on this computer, but it has no tools of its own there. All it can use are the referee's four tools:
a shell in a sealed container, experiments, tests on new practice puzzles, and the end. The law, the exam and the referee
stay outside the container. While it works, its solver is saved each time it changes. The exam on those copies is held
afterwards, so the model cannot notice it.

SOURCE is "demo" or "machine:PATH", a batch folder of the world machine.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import uuid
from pathlib import Path

from harness.models import _CODEX_DISABLE, CODEX_SHARE, _clean_env, _find, plan_full_until
from harness.sandbox import IMAGE

from . import box
from .worlds import make_set, points

CONTESTANTS = {"opus": "claude-opus-5-6", "fable": "claude-fable-5-2", "astra": "gpt-6.3-astra", "haiku": "claude-haiku-5-5", "luna": "gpt-6-luna"}  # haiku and luna only for trying the arena out
FIRST_EXAMPLES, MOST_PER_TEST, MOST_PER_ASK, EXAM = 40, 50, 200, 100
MOST_TESTS, MOST_ASKED = 40, 4000  # per world
LONGEST_OUTPUT = 16_000  # characters shown per command
NOTES_SHARE = 0.15  # extra allowance for the notebook once the world is over
LONG_FROM = 272_000  # input tokens; OpenAI charges more for the whole request above this
CHECKPOINTS = [n / 20 for n in range(1, 21)]  # shares of the budget at which the saved solver sits the exam

SYSTEM = """You are taking part in a long experiment about learning. You will meet many invented worlds, one after the other. Each has a hidden law. \
Find the law and write a program that uses it. You work alone, nobody answers questions. Your only tools are the arena's."""

TASK = """\
A new world.

THE WORLD
{about}

YOUR JOB
Write /work/solver/solve.py with a function solve(puzzle) that returns the answer. It is judged on new puzzles from this world. All puzzles of this world obey the same hidden law. They come in five levels of difficulty.
The solver runs in a fresh process for every puzzle, with 2 seconds of processor time, 1 GB of memory and Python 3.13's standard library. It has no network, no files and no language model. You may split it into several .py files
in /work/solver (100 KB in all).

YOUR TOOLS
- run: a shell in your sealed workspace (Python 3.13, no network).
- ask_world: send inputs of your own to the world and see the true answers. {asks} inputs in all.
- test_solver: your current solver takes new practice puzzles. You see the score, every mistake and every right answer. {tests} tests in all.
- finish: when you are satisfied. The world is then closed.
{examples} solved puzzles are in /work/practice/000.json. Everything you ask or test is saved in /work/practice and /work/experiments too.

YOUR NOTEBOOK
/notebook is the only thing you keep from world to world: notes, evidence, tools, whatever helps you learn the next world faster. Look at it first. It is empty if this is your first world. When this world is closed you see how
you did, and you get extra time to bring the notebook up to date.

You have a budget for this world, and every tool tells you how much is used. The solver counts as it is when the budget ends, so keep a working one in place early and improve it. Better scores earlier are better."""

NOTES = """\
This world is closed. Your solver sat the exam on {count} new puzzles. The full result, with the mistakes and the right answers, is in /work/exam.json. In short: {points:.1f} points out of 100, by level {levels}.

Now bring /notebook up to date. Only /notebook is kept, all else is deleted. The next world has another law. Write down what will make you learn it faster: what worked, what wasted your budget, what you got wrong and why, with the
evidence next to each lesson, and any tools worth keeping. Correct or delete notes that this world has shown to be wrong. Keep it easy to use. Stop when it is done."""


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_suffix(path.suffix + ".new")
    new.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    os.replace(new, path)


def load(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


# --- the worlds ---

def open_world(source: str, number: int):
    """An object with `world` and `ask(input)`."""
    if source == "demo":
        from . import arena_demo
        return arena_demo.make(number)
    kind, _, folder = source.partition(":")
    if kind != "machine":
        raise SystemExit(f"unknown source of worlds: {source}")
    package = next((p for p in Path(folder).resolve().parents if (p / "machine" / "__init__.py").exists()), None)
    if package is None:
        raise SystemExit(f"no world machine above {folder}")
    if str(package) not in sys.path:
        sys.path.insert(0, str(package))
    return importlib.import_module("machine").load_world(str(Path(folder).resolve()), number)


# --- the sealed container ---

class Workspace:
    def __init__(self, name: str):
        self.name = name

    def start(self) -> None:
        if subprocess.run(["docker", "start", self.name], capture_output=True).returncode == 0:
            return
        subprocess.run(["docker", "run", "-d", "--init", "--name", self.name, "--network", "none", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                        "--pids-limit", "256", "--memory", "4g", "--memory-swap", "4g", "--cpus", "2", IMAGE, "sh", "-c",
                        "mkdir -p /work /notebook && chmod 777 /work /notebook && exec sleep infinity"], check=True, capture_output=True)
        for _ in range(50):
            if self.run("test -w /work && test -w /notebook")[0] == 0:
                break
            time.sleep(0.2)
        self.run("mkdir -p /work/solver /work/practice /work/experiments")

    def run(self, command: str, seconds: int = 60, stdin: bytes | None = None) -> tuple[int, bytes]:
        done = subprocess.run(["docker", "exec", "-i", "-u", "65534:65534", "-w", "/work", "-e", "HOME=/work", self.name, "timeout", "-k", "5", str(seconds), "sh", "-c", command],
                              input=stdin or b"", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=seconds + 60)
        return done.returncode, done.stdout

    def put(self, files: dict[str, bytes], folder: str) -> None:
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as tar:
            for name, content in files.items():
                entry = tarfile.TarInfo(name)
                entry.size, entry.mode, entry.uid, entry.gid = len(content), 0o666, 65534, 65534
                tar.addfile(entry, io.BytesIO(content))
        code, said = self.run(f"mkdir -p {folder} && tar xf - -C {folder} --no-same-owner", stdin=buffer.getvalue())
        if code:
            raise RuntimeError(f"could not write to {folder}: {said[-300:]!r}")

    def get(self, folder: str, most: int = 50_000_000) -> dict[str, bytes]:
        done = subprocess.run(["docker", "exec", "-u", "65534:65534", self.name, "tar", "cf", "-", "-C", folder, "."], capture_output=True, timeout=120)
        if done.returncode:
            raise RuntimeError(f"could not read {folder}: {done.stderr[-300:]!r}")
        files, size = {}, 0
        with tarfile.open(fileobj=io.BytesIO(done.stdout)) as tar:
            for entry in tar:
                if entry.isfile() and (size := size + entry.size) <= most:
                    files[entry.name.removeprefix("./")] = tar.extractfile(entry).read()
        return files

    def remove(self) -> None:
        subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)


# --- the referee ---

class Referee:
    """The tools of one world. Everything that must stay hidden is on this side."""

    def __init__(self, folder: Path):
        self.folder, self.spec = folder, load(folder / "spec.json")
        self.made = open_world(self.spec["source"], self.spec["number"])
        self.world, self.space = self.made.world, Workspace(self.spec["container"])
        self.state = load(folder / "state.json", {"tests": 0, "asked": 0, "closed": False})

    def spent(self) -> float:
        return load(self.folder / "spent.json", {"usd": 0.0})["usd"]

    def solver(self) -> dict[str, str]:
        files = self.space.get("/work/solver", 200_000)
        return {n: t.decode("utf-8", "replace") for n, t in files.items() if n.endswith(".py") and "/" not in n}

    def snapshot(self) -> None:
        """Saves the solver if it has changed, with what had been spent by then."""
        if self.state["closed"] or not (files := self.solver()):
            return
        mark = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        if mark != self.state.get("mark"):
            number = len(list((self.folder / "snapshots").glob("*.json")))
            save(self.folder / "snapshots" / f"{number:04d}.json", {"usd": self.spent(), "at": time.time(), "files": files})
            self.state["mark"] = mark
            self.keep()

    def keep(self) -> None:
        save(self.folder / "state.json", self.state)

    def judge(self, files: dict[str, str], puzzles: list) -> dict:
        return judge(self.world, files, puzzles)

    def run(self, command: str, seconds: int = 120) -> str:
        code, out = self.space.run(str(command), max(1, min(int(seconds), 900)))
        text = out.decode("utf-8", "replace")
        if len(text) > LONGEST_OUTPUT:
            text = f"{text[:LONGEST_OUTPUT // 2]}\n[... {len(text) - LONGEST_OUTPUT} characters left out ...]\n{text[-LONGEST_OUTPUT // 2:]}"
        return text + (f"\n[stopped after {seconds} seconds]" if code == 124 else f"\n[exit code {code}]" if code else "")

    def ask_world(self, inputs: list | None = None, file: str | None = None) -> str:
        if file:
            code, out = self.space.run(f"cat -- '{str(file).replace(chr(39), '')}'")
            if code:
                return f"can't read {file}"
            inputs = json.loads(out)
        if isinstance(inputs, str):
            inputs = json.loads(inputs)
        if not isinstance(inputs, list) or not inputs:
            return "Give a list of inputs, or a file with a JSON list of them."
        inputs = inputs[:min(MOST_PER_ASK, MOST_ASKED - self.state["asked"])]
        if not inputs:
            return "You have used up all your questions to this world."
        rows = [[one, self.made.ask(one)] for one in inputs]
        self.state["asked"] += len(rows)
        name = f"{self.state['asked']:05d}.json"
        self.keep()
        self.space.put({name: json.dumps(rows).encode()}, "/work/experiments")
        text = json.dumps(rows)
        return (text if len(text) <= LONGEST_OUTPUT else text[:LONGEST_OUTPUT] + " ...") + f"\nSaved as /work/experiments/{name}. {MOST_ASKED - self.state['asked']} questions left."

    def test_solver(self, count: int = 25) -> str:
        if self.state["tests"] >= MOST_TESTS:
            return "You have used up all your tests in this world."
        if "solve.py" not in (files := self.solver()):
            return "There is no /work/solver/solve.py yet."
        self.state["tests"] += 1
        self.keep()
        number = self.state["tests"]
        report = self.judge(files, make_set(self.world, f"{self.spec['seed']}/practice/{number}", max(5, min(int(count), MOST_PER_TEST))))
        self.space.put({f"{number:03d}.json": json.dumps(report["rows"]).encode()}, "/work/practice")
        wrong = [r for r in report["rows"] if r["score"] < 1]
        text = f"{report['points']:.1f} points out of 100, by level {report['levels']}. First error: {report['error']}\nThe {len(wrong)} not fully right:\n"
        for row in wrong:
            line = json.dumps(row) + "\n"
            if len(text) + len(line) > LONGEST_OUTPUT:
                text += "[more in the file]\n"
                break
            text += line
        return text + f"All saved as /work/practice/{number:03d}.json. {MOST_TESTS - number} tests left."

    def finish(self) -> str:
        self.snapshot()
        self.state["closed"] = True
        self.keep()
        return "This world is closed. Stop here; you will hear how you did."

    def call(self, name: str, arguments: dict) -> str:
        if name not in ("run", "ask_world", "test_solver", "finish"):
            return "no such tool"
        if self.state["closed"] and name != "run":
            return "This world is closed."
        try:
            said = getattr(self, name)(**arguments)
        except (TypeError, ValueError, KeyError) as exc:
            said = f"That call can't be used: {exc}"
        except subprocess.TimeoutExpired:
            said = "stopped: it took too long"
        self.snapshot()
        with (self.folder / "tools.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps({"at": time.time(), "usd": self.spent(), "tool": name, "arguments": arguments, "said": said[:2000]}) + "\n")
        return said if self.state["closed"] else f"{said}\n[{min(100, 100 * self.spent() / self.spec['budget']):.0f}% of your budget is used]"


def judge(world, files: dict[str, str], puzzles: list) -> dict:
    records, _ = box.solve(files, [p.puzzle for p in puzzles])
    rows = [{"level": p.level, "puzzle": p.puzzle, "right": p.answer, "yours": r.get("answer"), "error": r.get("error"), "score": points(world, p.answer, r.get("answer"))}
            for p, r in zip(puzzles, records, strict=True)]
    levels = {level: round(100 * sum(s) / len(s)) for level in sorted({r["level"] for r in rows}) if (s := [r["score"] for r in rows if r["level"] == level])}
    return {"points": 100 * sum(r["score"] for r in rows) / len(rows), "levels": levels, "error": next((r["error"] for r in rows if r["error"]), None), "rows": rows}


TOOLS = [
    {"name": "run", "description": "Run a shell command in your sealed workspace. You see the end of long outputs only in part.",
     "inputSchema": {"type": "object", "properties": {"command": {"type": "string"}, "seconds": {"type": "integer", "description": "time limit, 120 if not given, 900 at most"}}, "required": ["command"]}},
    {"name": "ask_world", "description": f"Send inputs of your own to the world and get the true answers. At most {MOST_PER_ASK} per call.",
     "inputSchema": {"type": "object", "properties": {"inputs": {"type": "array", "items": {}, "description": "each one shaped like the input of a puzzle"},
                                                      "file": {"type": "string", "description": "instead: a file in the workspace with a JSON list of inputs"}}}},
    {"name": "test_solver", "description": f"Let /work/solver take new practice puzzles, {MOST_PER_TEST} at most. You see the score, the mistakes and the right answers.",
     "inputSchema": {"type": "object", "properties": {"count": {"type": "integer"}}}},
    {"name": "finish", "description": "Close this world for good.", "inputSchema": {"type": "object", "properties": {}}},
]


def serve(folder: Path) -> None:
    """The Model Context Protocol over stdin and stdout, as much of it as four tools need."""
    out, sys.stdout = sys.stdout, sys.stderr  # nothing else may print there
    referee = Referee(folder)
    for line in sys.stdin:
        if not line.strip():
            continue
        message = json.loads(line)
        method, answer = message.get("method"), None
        if method == "initialize":
            answer = {"protocolVersion": message["params"].get("protocolVersion", "2025-06-18"), "capabilities": {"tools": {}}, "serverInfo": {"name": "arena", "version": "1"}}
        elif method == "tools/list":
            answer = {"tools": TOOLS}
        elif method == "tools/call":
            try:
                answer = {"content": [{"type": "text", "text": referee.call(message["params"]["name"], message["params"].get("arguments") or {})}]}
            except Exception as exc:  # the referee's own trouble: logged, and the run is looked at
                with (folder / "trouble.log").open("a", encoding="utf-8") as log:
                    log.write(f"{time.ctime()} {type(exc).__name__}: {exc}\n")
                answer = {"content": [{"type": "text", "text": "The arena had a fault. Try again."}], "isError": True}
        elif method == "ping":
            answer = {}
        if "id" in message:
            reply = {"jsonrpc": "2.0", "id": message["id"]}
            reply |= {"result": answer} if answer is not None else {"error": {"code": -32601, "message": "unknown method"}}
            out.write(json.dumps(reply) + "\n")
            out.flush()


# --- the contestant ---

class Stopped(Exception):
    """The plan is nearly used up, or the client failed. The same command continues later."""


def price(model: str, usage: dict) -> float:
    """List price in dollars. Only a measuring stick for effort, the same for both arms; not a bill."""
    prices = load(Path(__file__).with_name("arena_prices.json"))
    everything = sum(usage.get(kind) or 0 for kind in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    per_million = prices[f"{model} long"] if everything > LONG_FROM and f"{model} long" in prices else prices[model]
    return sum((usage.get(kind) or 0) * per_million[kind] for kind in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")) / 1e6


def fair(usage: dict, reload: bool) -> dict:
    """Loading the session again after a pause is our doing: the first message then pays for its history as if it were still cached."""
    if not reload:
        return usage
    history = (usage.get("cache_read_input_tokens") or 0) + (usage.get("cache_creation_input_tokens") or 0)
    return usage | {"cache_read_input_tokens": history, "cache_creation_input_tokens": 0}


def talk(folder: Path, model: str, effort: str, prompt: str, session: str, resume: bool, before: float, limit: float) -> float:
    """One stretch of the session. Returns what has been spent in this world by its end."""
    if model.startswith("gpt-"):
        return talk_codex(folder, model, effort, prompt, before, limit)
    settings = {"mcpServers": {"arena": {"command": sys.executable, "args": ["-m", "sing.arena", "serve", str(folder)], "env": {"PYTHONPATH": str(Path(__file__).resolve().parent.parent), "PYTHONUTF8": "1"}}}}
    save(folder / "client.json", settings)
    command = [_find("claude"), "-p", "--model", model, "--effort", effort, "--tools", "", "--strict-mcp-config", "--mcp-config", str(folder / "client.json"), "--allowedTools", "mcp__arena",
               "--setting-sources", "", "--system-prompt", SYSTEM, "--output-format", "stream-json", "--verbose", "--include-partial-messages", *(["--resume", session] if resume else ["--session-id", session])]
    env = _clean_env() | {"MCP_TOOL_TIMEOUT": "1200000", "MCP_TIMEOUT": "120000", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}
    if home := os.environ.get("SING_CLAUDE_HOME"):
        env["CLAUDE_CONFIG_DIR"] = home
    empty = folder / "empty"
    empty.mkdir(exist_ok=True)
    spent, usage, full_until, ended, why, reload = before, {}, 0.0, False, "", resume
    with (folder / "stream.jsonl").open("a", encoding="utf-8") as record, subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", cwd=empty, env=env) as process:
        watchdog = threading.Timer(6 * 3600, process.kill)
        watchdog.start()
        try:
            process.stdin.write(prompt)
            process.stdin.close()
            for line in process.stdout:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    why = line[-500:]
                    continue
                if event.get("type") != "stream_event":
                    record.write(line)
                if event.get("type") == "system" and event.get("subtype") == "init":
                    if strangers := [t for t in event.get("tools", []) if not t.startswith("mcp__arena__")]:
                        raise Stopped(f"the client offers other tools: {strangers}")
                    if len(event.get("tools", [])) != len(TOOLS):
                        raise Stopped(f"the arena's tools are missing: {event.get('mcp_servers')}")
                full_until = max(full_until, plan_full_until(event))
                inner = event.get("event") or {}
                if inner.get("type") == "message_start":
                    usage = dict(inner["message"].get("usage") or {})
                elif inner.get("type") == "message_delta":
                    usage |= {k: v for k, v in (inner.get("usage") or {}).items() if v is not None}
                    spent += price(model, fair(usage, reload))
                    usage, reload = {}, False
                    save(folder / "spent.json", {"usd": spent})
                    if spent >= limit:
                        why = "budget"
                        break
                    if full_until > time.time():
                        why = f"plan full until {time.ctime(full_until)}"
                        break
                elif event.get("type") == "result":
                    ended, why = not event.get("is_error"), str(event.get("result"))[-500:]
        finally:
            watchdog.cancel()
            process.kill()
    if not ended and why != "budget":
        raise Stopped(why or "the client ended without a result")
    return spent


def codex_usage(total: dict, before: dict) -> dict:
    """What has been used since `before`, under the names that Claude uses. OpenAI counts cached and newly cached input as part of the input."""
    new = {kind: (total.get(kind) or 0) - (before.get(kind) or 0) for kind in ("inputTokens", "cachedInputTokens", "cacheWriteInputTokens", "outputTokens")}
    return {"input_tokens": new["inputTokens"] - new["cachedInputTokens"] - new["cacheWriteInputTokens"], "cache_read_input_tokens": new["cachedInputTokens"],
            "cache_creation_input_tokens": new["cacheWriteInputTokens"], "output_tokens": new["outputTokens"]}


def codex_full_until(limits: dict) -> float:
    return max(((w.get("resetsAt") or time.time() + 3600) for w in (limits.get("primary"), limits.get("secondary")) if w and w["usedPercent"] >= 100 * CODEX_SHARE), default=0)


def talk_codex(folder: Path, model: str, effort: str, prompt: str, before: float, limit: float) -> float:
    """The same as `talk` for OpenAI's client, through its app server, because only that tells the use of tokens after every message."""
    home = Path(os.environ.get("SING_CODEX_HOME") or "")
    if not (home / "auth.json").exists() or (home / "config.toml").exists():
        raise Stopped("SING_CODEX_HOME must be a Codex folder with a login and without a config.toml of its own")
    env = _clean_env() | {"CODEX_HOME": str(home)}
    config = {"mcp_servers": {"arena": {"command": sys.executable, "args": ["-m", "sing.arena", "serve", str(folder)], "env": {"PYTHONPATH": str(Path(__file__).resolve().parent.parent), "PYTHONUTF8": "1"},
                                        "tool_timeout_sec": 1200, "startup_timeout_sec": 120, "default_tools_approval_mode": "approve"}},
              "web_search": "disabled", "project_doc_max_bytes": 0, "include_environment_context": False, "include_permissions_instructions": False,
              "agents": {"enabled": False}, "skills": {"include_instructions": False, "bundled": {"enabled": False}}}
    command = [_find("codex"), "app-server"]
    for feature in _CODEX_DISABLE:
        if feature != "code_mode_host":  # these models call every tool, the arena's too, from small scripts that this part runs, without files or network
            command += ["--disable", feature]
    empty = Path(tempfile.gettempdir()) / "arena-empty"
    empty.mkdir(exist_ok=True)
    known = load(folder / "thread.json", {"thread": None, "total": {}})
    state = {"spent": before, "full_until": 0.0, "why": "", "ended": False, "over": False, "reload": bool(known["thread"]), "turn": None}
    with (folder / "stream.jsonl").open("a", encoding="utf-8") as record, subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", cwd=empty, env=env) as process:
        watchdog = threading.Timer(6 * 3600, process.kill)
        watchdog.start()
        numbers = iter(range(1, 1_000_000))

        def send(message: dict) -> None:
            process.stdin.write(json.dumps(message) + "\n")
            process.stdin.flush()

        def stop_turn(why: str) -> None:
            if not state["why"]:
                state["why"] = why
                send({"id": next(numbers), "method": "turn/interrupt", "params": {"threadId": known["thread"], "turnId": state["turn"]}})
                late = threading.Timer(90, process.kill)
                late.daemon = True
                late.start()

        def handle(message: dict) -> None:
            method, params = message.get("method"), message.get("params") or {}
            if "id" in message:  # the client asks for something, for example a permission. Nothing here should need one
                send({"id": message["id"], "error": {"code": -32601, "message": "not available, nobody is there"}})
                if method == "item/tool/requestUserInput":  # a question to the user; the contestant was told that nobody answers
                    return
                raise Stopped(f"the client asked for {method}")
            if method in ("item/completed", "turn/completed", "thread/tokenUsage/updated", "error", "warning", "configWarning", "model/rerouted", "thread/compacted"):
                record.write(json.dumps({"at": time.time()} | message) + "\n")
            if method == "turn/started":
                state["turn"] = params["turn"]["id"]
            elif method in ("item/started", "item/completed"):
                kind = params["item"]["type"]
                if kind == "fileChange" and params["item"]["status"] != "completed":  # this tool can't be taken away, but the client may not write anywhere
                    return
                if kind == "mcpToolCall" and (params["item"]["server"] == "arena" or params["item"]["tool"] in ("list_mcp_resources", "list_mcp_resource_templates", "read_mcp_resource")):
                    return  # the arena is the only server, and it has no resources
                if kind not in ("userMessage", "agentMessage", "reasoning", "contextCompaction"):
                    raise Stopped(f"a tool that is not the arena's: {kind} {params['item'].get('server')} {params['item'].get('tool')}")
            elif method == "model/rerouted":
                raise Stopped(f"another model answered: {json.dumps(params)[:300]}")
            elif method == "account/rateLimits/updated":
                state["full_until"] = max(state["full_until"], codex_full_until(params.get("rateLimits") or {}))
            elif method == "thread/tokenUsage/updated" and params["threadId"] == known["thread"]:
                usage = codex_usage(params["tokenUsage"]["total"], known["total"])
                if not any(usage.values()):  # said again after loading
                    return
                if state["reload"]:
                    usage |= {"input_tokens": 0, "cache_creation_input_tokens": usage["input_tokens"] + usage["cache_creation_input_tokens"]}
                state["spent"] += price(model, fair(usage, state["reload"]))
                state["reload"], known["total"] = False, params["tokenUsage"]["total"]
                save(folder / "spent.json", {"usd": state["spent"]})
                save(folder / "thread.json", known)
                if state["spent"] >= limit:
                    state["over"] = True
                    stop_turn("budget")
                elif state["full_until"] > time.time():
                    stop_turn(f"plan full until {time.ctime(state['full_until'])}")
            elif method == "turn/completed":
                state["ended"] = True
                if params["turn"]["status"] != "completed" and not state["why"]:
                    state["why"] = json.dumps(params["turn"].get("error"))[:500]

        def listen(number: int | None = None) -> dict:
            """Reads until the answer to a request, or until the turn is over."""
            for line in process.stdout:
                message = json.loads(line)
                if number is not None and message.get("id") == number and "method" not in message:
                    if "error" in message:
                        raise Stopped(f"the client refused: {json.dumps(message['error'])[:500]}")
                    return message["result"]
                if "method" in message:
                    handle(message)
                if number is None and state["ended"]:
                    return {}
            raise Stopped(state["why"] or "the client ended without a result")

        def request(method: str, params: dict) -> dict:
            number = next(numbers)
            send({"id": number, "method": method, "params": params})
            return listen(number)

        try:
            request("initialize", {"clientInfo": {"name": "arena", "title": "arena", "version": "1"}})
            send({"method": "initialized"})
            if (until := codex_full_until(request("account/rateLimits/read", {})["rateLimits"])) > time.time():
                raise Stopped(f"plan full until {time.ctime(until)}")
            same = {"model": model, "cwd": str(empty), "approvalPolicy": "never", "sandbox": "read-only", "baseInstructions": SYSTEM, "config": config}
            if known["thread"]:
                request("thread/resume", {"threadId": known["thread"], "excludeTurns": True} | same)
            else:
                known["thread"] = request("thread/start", same)["thread"]["id"]
            request("turn/start", {"threadId": known["thread"], "input": [{"type": "text", "text": prompt}], "effort": effort})
            save(folder / "thread.json", known)
            if not state["ended"]:
                listen()
        except (OSError, json.JSONDecodeError) as exc:
            raise Stopped(state["why"] or f"lost contact with the client: {exc}") from None
        finally:
            watchdog.cancel()
            process.kill()
    if state["why"] and not state["over"]:
        raise Stopped(state["why"])
    return state["spent"]

def play_world(folder: Path, source: str, number: int, seed: str, model: str, effort: str, budget: float, notebook: Path, keeps_notes: bool) -> None:
    """One world, and the notebook after it. Every step can be continued after a stop."""
    if (folder / "done.json").exists():
        return
    spec = load(folder / "spec.json") or {"source": source, "number": number, "seed": seed, "budget": budget, "model": model, "effort": effort,
                                          "container": f"arena-{uuid.uuid4().hex[:12]}", "session": str(uuid.uuid4())}
    save(folder / "spec.json", spec)
    space, progress = Workspace(spec["container"]), load(folder / "progress.json", {"phase": "work", "begun": False})
    space.start()
    made = open_world(source, number)
    if progress["phase"] == "work":
        if model.startswith("gpt-") and not (folder / "thread.json").exists():  # cut off before the first message: nothing to go on with
            progress["begun"] = False
        if not progress["begun"]:
            first = [{"level": p.level, "puzzle": p.puzzle, "right": p.answer} for p in make_set(made.world, f"{seed}/practice/0", FIRST_EXAMPLES)]
            space.put({"000.json": json.dumps(first).encode()}, "/work/practice")
            if keeps_notes and notebook.exists():
                space.put({str(p.relative_to(notebook)).replace("\\", "/"): p.read_bytes() for p in notebook.rglob("*") if p.is_file()} or {".empty": b""}, "/notebook")
        prompt = "You were interrupted by a technical pause. Go on where you were." if progress["begun"] else TASK.format(about=made.world.about, asks=MOST_ASKED, tests=MOST_TESTS, examples=FIRST_EXAMPLES)
        resume, progress["begun"] = progress["begun"], True
        save(folder / "progress.json", progress)
        talk(folder, model, effort, prompt, spec["session"], resume, load(folder / "spent.json", {"usd": 0.0})["usd"], budget)
        referee = Referee(folder)
        referee.finish()
        exam = judge(made.world, referee.solver() or {"solve.py": "def solve(puzzle):\n    return None\n"}, make_set(made.world, f"{seed}/exam", EXAM))
        save(folder / "exam.json", exam)
        progress = {"phase": "notes", "begun": False, "spent": load(folder / "spent.json")["usd"]}
        save(folder / "progress.json", progress)
    if keeps_notes:
        if progress["phase"] == "notes":
            exam = load(folder / "exam.json")
            if not progress["begun"]:
                space.put({"exam.json": json.dumps(exam["rows"]).encode()}, "/work")
            prompt = "You were interrupted by a technical pause. Go on with the notebook." if progress["begun"] else NOTES.format(count=EXAM, points=exam["points"], levels=exam["levels"])
            progress["begun"] = True
            save(folder / "progress.json", progress)
            talk(folder, model, effort, prompt, spec["session"], True, load(folder / "spent.json")["usd"], progress["spent"] + NOTES_SHARE * budget)
        kept = space.get("/notebook")
        if not any(kept.values()):
            print(f"WARNING: no notes were kept in {folder}", flush=True)
        for name, content in kept.items():
            target = (folder / "notebook" / name).resolve()
            if (folder / "notebook").resolve() in target.parents:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
    save(folder / "done.json", {"at": time.time(), "usd_work": progress["spent"], "usd_all": load(folder / "spent.json")["usd"]})
    space.remove()


def play(args) -> None:
    root = args.folder.resolve()
    plan = load(root / "plan.json") or {"worlds": args.worlds, "order": args.order or list(range(args.count)), "arm": args.arm, "model": CONTESTANTS[args.model], "effort": args.effort,
                                        "budget": args.budget, "seed": args.seed or uuid.uuid4().hex}
    save(root / "plan.json", plan)
    for place, number in enumerate(plan["order"], 1):
        folder = root / f"{place:02d}"
        try:
            play_world(folder, plan["worlds"], number, f"{plan['seed']}/{number}", plan["model"], plan["effort"], plan["budget"], root / f"{place - 1:02d}" / "notebook", plan["arm"] == "veteran")
        except Stopped as exc:
            raise SystemExit(f"Stopped in world {place}: {exc}\nRun the same command to continue.") from None
        print(f"{time.strftime('%H:%M')} world {place} of {len(plan['order'])} is finished", flush=True)


def score(args) -> None:
    """The silent exams: the solver as it was at each checkpoint, on the same new puzzles."""
    root, plan = args.folder.resolve(), load(args.folder / "plan.json")
    for folder in sorted(f for f in root.iterdir() if (f / "done.json").exists()):
        if (folder / "curve.json").exists():
            continue
        spec = load(folder / "spec.json")
        world = open_world(spec["source"], spec["number"]).world
        puzzles, taken = make_set(world, f"{spec['seed']}/exam", EXAM), [load(p) for p in sorted((folder / "snapshots").glob("*.json"))]
        curve, known = [], {}
        for share in CHECKPOINTS:
            so_far = [n for n, s in enumerate(taken) if s["usd"] <= share * spec["budget"]]
            if so_far and so_far[-1] not in known:
                known[so_far[-1]] = judge(world, taken[so_far[-1]]["files"], puzzles)["points"] if "solve.py" in taken[so_far[-1]]["files"] else 0.0
            curve.append(round(known[so_far[-1]], 1) if so_far else 0.0)
        save(folder / "curve.json", {"share": CHECKPOINTS, "points": curve, "average": round(sum(curve) / len(curve), 1), "final": round(load(folder / "exam.json")["points"], 1)})
    for folder in sorted(root.glob("*/curve.json")):
        found = load(folder)
        print(f"{plan['arm']} world {folder.parent.name}: average over the budget {found['average']}, at the end {found['final']}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m sing.arena")
    commands = parser.add_subparsers(dest="what", required=True)
    for name in ("play", "score", "serve"):
        commands.add_parser(name).add_argument("folder", type=Path)
    go = commands.choices["play"]
    go.add_argument("--worlds", default="demo")
    go.add_argument("--count", type=int, default=5)
    go.add_argument("--order", type=lambda text: [int(n) for n in text.split(",")])
    go.add_argument("--arm", choices=("veteran", "rookie"), default="veteran")
    go.add_argument("--model", choices=CONTESTANTS, default="opus")
    go.add_argument("--effort", default="high")
    go.add_argument("--budget", type=float, default=10.0, help="per world, in dollars at list price")
    go.add_argument("--seed")
    args = parser.parse_args()
    {"play": play, "score": score, "serve": lambda a: serve(a.folder.resolve())}[args.what](args)


if __name__ == "__main__":
    main()
