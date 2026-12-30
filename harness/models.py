"""Model adapters: one prompt in, one text reply out, no tools.

The calls run on the host using the logins already stored by the Claude Code and
Codex CLIs. Nothing here reads or copies those credentials. Every call is a new
session with no memory, started in an empty temporary directory.

A model that could run tools could read the answer key from disk, so tools are
switched off, and any reply that shows tool activity is rejected, not scored.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import asdict, dataclass

SYSTEM_PROMPT = (
    "You are answering a single self-contained request. You have no tools. "
    "Reply with text only and follow the output format the request asks for."
)

# Session variables of an enclosing Claude Code / Codex / T3 session must not leak
# into the calls, and neither must API keys: billing should be the CLI's own login.
_SCRUB_PREFIXES = ("CLAUDE", "CODEX", "ANTHROPIC", "OPENAI", "T3")

# Codex features that give the model a tool or outside context.
_CODEX_DISABLE = (
    "shell_tool",
    "unified_exec",
    "apps",
    "plugins",
    "remote_plugin",
    "browser_use",
    "browser_use_external",
    "in_app_browser",
    "computer_use",
    "image_generation",
    "view_image",
    "multi_agent",
    "goals",
    "hooks",
    "tool_suggest",
    "sleep_tool",
    "code_mode_host",
    "memories",
)

PLAN_SHARE = 0.97  # of any limit of the Claude plan
CODEX_SHARE = 0.97  # of any limit of the Codex plan. The rest is a cushion for calls under way, so that no credits are spent
METER_SECONDS = 300  # how long a reading of the Codex meter is good for

_CODEX_TEXT_ITEMS = {"agent_message", "reasoning"}


class CallFailed(Exception):
    """The call produced no usable reply (limit reached, outage, timeout)."""


class Refused(CallFailed):
    """The provider's safety filter turned the request down. It is not sent again, reworded or not."""


class PlanLimit(Exception):
    """Most of the subscription's allowance is used. Carrying on could cost paid credits."""


class ToolUse(Exception):
    """The model used a tool. The reply is void."""


@dataclass
class Reply:
    text: str
    seconds: float
    input_tokens: int
    output_tokens: int
    list_price_usd: float | None = None  # what the CLI reports; not a bill on a subscription

    def usage(self) -> dict:
        record = asdict(self)
        del record["text"]
        return record


def _clean_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if not k.upper().startswith(_SCRUB_PREFIXES)}


def _find(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise CallFailed(f"{name} is not installed or not on PATH")
    return path


def _run(command: list[str], prompt: str, cwd: str, timeout: float) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            command,
            input=prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=cwd,
            env=_clean_env(),
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise CallFailed(f"timed out after {timeout:.0f}s") from exc


class ClaudeModel:
    """A reply that reaches `max_tokens`, thinking included, is stopped there and counts as empty.

    Left alone, the CLI would tell the model to carry on, up to three more times. The limit is in
    tokens and not seconds, so that a busy host never decides what gets cut off.

    Past the plan's limits the CLI carries on with paid credits. So once a reply reports that `PLAN_SHARE`
    of any limit is used, no new call starts until that limit resets.
    """

    full_until = 0.0  # shared by all Claude models, like the plan

    def __init__(self, model: str, effort: str, max_tokens: int, timeout: float = 3600):
        self.model, self.effort, self.max_tokens, self.timeout = model, effort, max_tokens, timeout

    def ask(self, prompt: str) -> Reply:
        command = [
            _find("claude"), "-p",
            "--model", self.model,
            "--effort", self.effort,
            "--tools", "",
            "--safe-mode",
            "--strict-mcp-config",
            "--no-session-persistence",
            "--system-prompt", SYSTEM_PROMPT,
            "--output-format", "stream-json", "--verbose", "--include-partial-messages",
        ]
        if time.time() < ClaudeModel.full_until:
            raise PlanLimit(f"{PLAN_SHARE:.0%} of the Claude plan is used until {time.ctime(ClaudeModel.full_until)}")
        env = _clean_env() | {"CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(self.max_tokens)}
        if home := os.environ.get("SING_CLAUDE_HOME"):  # the folder of a second subscription's login
            env["CLAUDE_CONFIG_DIR"] = home
        started = time.monotonic()
        result, other, timed_out = "", "", threading.Event()
        with tempfile.TemporaryDirectory(prefix="exam-call-", ignore_cleanup_errors=True) as cwd:
            with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding="utf-8", errors="replace", cwd=cwd, env=env) as process:
                timer = threading.Timer(self.timeout, lambda: (timed_out.set(), process.kill()))
                timer.start()
                try:
                    process.stdin.write(prompt)
                    process.stdin.close()
                    for line in process.stdout:
                        try:
                            event = json.loads(line)
                        except json.JSONDecodeError:
                            other += line
                            continue
                        ClaudeModel.full_until = max(ClaudeModel.full_until, plan_full_until(event))
                        if usage := cut_off(event):
                            return Reply("", round(time.monotonic() - started, 1), _tokens_in(usage), usage.get("output_tokens") or 0)
                        if event.get("type") == "result":
                            result = line
                except OSError as exc:
                    other += f"lost contact with claude: {exc}"
                finally:
                    timer.cancel()
                    if not result:
                        process.kill()
        if timed_out.is_set():
            raise CallFailed(f"timed out after {self.timeout:.0f}s")
        return parse_claude(result, other, process.returncode, self.model, time.monotonic() - started)


def cut_off(event: dict) -> dict | None:
    """The usage record if this event says the reply reached its token limit."""
    inner = event.get("event") or {}
    if inner.get("type") == "message_delta" and inner.get("delta", {}).get("stop_reason") == "max_tokens":
        return inner.get("usage") or {"output_tokens": 0}
    return None


def plan_full_until(event: dict) -> float:
    """When the plan has room again, if this event says that a limit is nearly reached, or else 0."""
    windows = (event.get("rate_limit_info") or {}).get("unifiedWindows") or {}
    return max((w.get("resetsAt") or 0 for w in windows.values() if (w.get("utilization") or 0) >= PLAN_SHARE), default=0)


def _tokens_in(usage: dict) -> int:
    return sum(usage.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))


def parse_claude(stdout: str, stderr: str, code: int, model: str, seconds: float) -> Reply:
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise CallFailed(f"claude exit {code}: {(stderr or stdout)[-400:].strip()}") from exc
    if code != 0 or data.get("is_error") or data.get("subtype") != "success":
        refused = "anthropic.com/legal/aup" in str(data.get("result"))
        raise (Refused if refused else CallFailed)(f"claude exit {code}: {str(data.get('result') or data)[:400]}")
    if data.get("num_turns", 1) != 1:
        raise ToolUse(f"claude took {data['num_turns']} turns; expected 1")
    others = [m for m in data.get("modelUsage", {}) if not m.startswith(model)]
    usage = data.get("usage", {})
    if others:
        raise CallFailed(f"another model took part in the reply: {others}")
    return Reply(
        text=data.get("result") or "",
        seconds=round(seconds, 1),
        input_tokens=_tokens_in(usage),
        output_tokens=usage.get("output_tokens") or 0,
        list_price_usd=data.get("total_cost_usd"),
    )


def codex_windows() -> list[dict]:
    """The Codex plan's limits, each with `usedPercent` and `resetsAt`. Asks the local CLI, not a model."""
    with subprocess.Popen([_find("codex"), "app-server"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          text=True, encoding="utf-8", errors="replace", env=_clean_env()) as process:
        timer = threading.Timer(60, process.kill)
        timer.start()
        try:
            def send(message: dict) -> None:
                process.stdin.write(json.dumps(message) + "\n")
                process.stdin.flush()

            send({"id": 1, "method": "initialize", "params": {"clientInfo": {"name": "sing", "title": "sing", "version": "1"}}})
            for line in process.stdout:
                message = json.loads(line)
                if message.get("id") == 1:
                    send({"method": "initialized"})
                    send({"id": 2, "method": "account/rateLimits/read"})
                elif message.get("id") == 2:
                    limits = message["result"]["rateLimits"]
                    return [limits[name] for name in ("primary", "secondary") if limits.get(name)]
        except (OSError, KeyError, TypeError, json.JSONDecodeError):
            pass
        finally:
            timer.cancel()
            process.kill()
    raise CallFailed("the Codex plan's meter could not be read")


class CodexModel:
    """Codex only reports tokens at the end, so a reply over `max_tokens` is emptied afterwards. The
    result is the same as for Claude, but the call runs to its end first.

    Past the plan's limits Codex can carry on with bought credits. So no new call starts once `CODEX_SHARE`
    of any limit is used, by whomever, and none starts if the meter can't be read."""

    meter = threading.Lock()  # these three are shared by all Codex models, like the plan
    read_at = 0.0
    full_until = 0.0

    @classmethod
    def check_plan(cls) -> None:
        with cls.meter:
            if time.time() - cls.read_at > METER_SECONDS:
                windows = codex_windows()
                cls.full_until = max((w["resetsAt"] or 0 for w in windows if w["usedPercent"] >= 100 * CODEX_SHARE), default=0)
                cls.read_at = time.time()
            if time.time() < cls.full_until:
                raise PlanLimit(f"{CODEX_SHARE:.0%} of the Codex plan is used until {time.ctime(cls.full_until)}")

    def __init__(self, model: str, effort: str, max_tokens: int | None = None, timeout: float = 3600):
        self.model, self.effort, self.max_tokens, self.timeout = model, effort, max_tokens, timeout

    def ask(self, prompt: str) -> Reply:
        self.check_plan()
        started = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="exam-call-") as cwd:
            command = [
                _find("codex"), "exec",
                "--model", self.model,
                "-c", f'model_reasoning_effort="{self.effort}"',
                "-c", 'web_search="disabled"',
                "--sandbox", "read-only",
                "--ephemeral",
                "--ignore-user-config",
                "--ignore-rules",
                "--skip-git-repo-check",
                "--no-subagents",
                "--json",
                "--cd", cwd,
            ]
            for feature in _CODEX_DISABLE:
                command += ["--disable", feature]
            done = _run(command + ["-"], f"{SYSTEM_PROMPT}\n\n{prompt}", cwd, self.timeout)
        reply = parse_codex(done.stdout, done.stderr, done.returncode, time.monotonic() - started)
        if self.max_tokens and reply.output_tokens > self.max_tokens:
            reply.text = ""
        return reply


def parse_codex(stdout: str, stderr: str, code: int, seconds: float) -> Reply:
    text, usage, errors = None, {}, []
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = event.get("type", "")
        if kind.startswith("item."):
            item = event.get("item", {})
            item_type = item.get("type")
            if item_type == "error":
                errors.append(str(item.get("message")))
            elif item_type not in _CODEX_TEXT_ITEMS:
                raise ToolUse(f"codex used {item_type}")
            elif item_type == "agent_message" and kind == "item.completed":
                text = item.get("text", "")
        elif kind == "turn.completed":
            usage = event.get("usage", {})
        elif kind in ("error", "turn.failed"):
            errors.append(str(event.get("message") or event.get("error")))
    if code != 0 or text is None:
        detail = "; ".join(errors) or stderr[-400:].strip()
        raise CallFailed(f"codex exit {code}: {detail[:400]}")
    return Reply(
        text=text,
        seconds=round(seconds, 1),
        input_tokens=usage.get("input_tokens") or 0,
        output_tokens=usage.get("output_tokens") or 0,
    )


SOLVER_TOKENS = 64_000  # per answer; seed_system/improve.py tells the improver this number

# The contestants rewrite the system. The solver answers the puzzles, the same one for both.
CONTESTANTS = {
    "opus": lambda effort: ClaudeModel("claude-opus-5-6", effort, 128_000),
    "astra": lambda effort: CodexModel("gpt-6.3-astra", effort, 128_000),
}
# Earlier generations of both contestants, oldest first, for the backtest.
EARLIER = {
    "opus-4.5": lambda effort: ClaudeModel("claude-opus-4-5-20251101", effort, 64_000),
    "opus-4.6": lambda effort: ClaudeModel("claude-opus-4-6", effort, 128_000),
    "opus-4.7": lambda effort: ClaudeModel("claude-opus-4-7", effort, 128_000),
    "opus-4.8": lambda effort: ClaudeModel("claude-opus-4-8", effort, 128_000),
    "opus-5": lambda effort: ClaudeModel("claude-opus-5", effort, 128_000),
    "opus-5.5": lambda effort: ClaudeModel("claude-opus-5-5", effort, 128_000),
    "sol-5.6": lambda effort: CodexModel("gpt-5.6-sol", effort),
    "astra-6": lambda effort: CodexModel("gpt-6-astra", effort),
    "astra-6.2": lambda effort: CodexModel("gpt-6.2-astra", effort),
}
SOLVERS = {
    "haiku": lambda effort: ClaudeModel("claude-haiku-5-5", effort, SOLVER_TOKENS),
    "terra": lambda effort: CodexModel("gpt-6.1-terra", effort, SOLVER_TOKENS),
    "luna": lambda effort: CodexModel("gpt-6-luna", effort, SOLVER_TOKENS),
}
