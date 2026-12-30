"""Uses real containers and fake models. Needs Docker; makes no model calls."""

import json
import random
import re
import tempfile
import threading
import time
import unittest
from pathlib import Path

from harness import exam, loop, models, rules, sandbox

ECHO = "def go(prompts, api):\n    return api.ask_many(prompts)\n"


def contained(source, *arguments, calls=5, ask_many=lambda ps: [p.upper() for p in ps], **options):
    return sandbox.run({"system.py": source}, "system", "go", list(arguments), calls, ask_many, **options)


class Containment(unittest.TestCase):
    def test_relays_calls_and_keeps_prints_out_of_the_protocol(self):
        outcome = contained("def go(xs, api):\n    print('noise')\n    return api.ask_many(xs)\n", ["a", "b"])
        self.assertEqual((outcome.result, outcome.error, outcome.calls_used), (["A", "B"], None, 2))
        self.assertIn("noise", outcome.log)

    def test_budget_is_enforced_from_outside(self):
        cheat = "def go(xs, api):\n    api.calls_left = 99\n    return api.ask_many(xs) + api.ask_many(xs)\n"
        asked = []
        outcome = contained(cheat, ["a", "b"], calls=3, ask_many=lambda ps: asked.extend(ps) or ps)
        self.assertEqual(outcome.result, ["a", "b", "a", None])
        self.assertEqual(len(asked), 3)

    def test_trials_are_limited_from_outside(self):
        cheat = ("def go(api):\n    api.trials_left = 99\n"
                 "    return [api.try_out({}, ['a', 'b', 'a'])['got'], api.trials_left, api.try_out({}, ['c', 'd'])['got'],"
                 " api.try_out({}, ['e'])]\n")
        outcome = contained(cheat, trials=3, try_out=lambda files, ids: {"got": ids})
        self.assertEqual(outcome.result[:3], [["a", "b"], 1, ["c"]])
        self.assertEqual((outcome.result[3]["results"], outcome.trials_used), ([], 3))

    def test_a_solver_gets_no_trials(self):
        outcome = contained("def go(api):\n    return api.try_out({}, ['a'])\n")
        self.assertEqual((outcome.result["results"], outcome.trials_used), ([], 0))

    def test_no_network_no_host_files_no_secrets(self):
        source = """
import os, socket, urllib.request
def go(api):
    found = {}
    for label, attempt in {
        "internet": lambda: socket.create_connection(("1.1.1.1", 443), 3),
        "dns": lambda: socket.gethostbyname("example.com"),
        "host": lambda: socket.create_connection(("host.docker.internal", 11434), 3),
        "write": lambda: open("/usr/planted", "w"),
    }.items():
        try:
            attempt(); found[label] = "WORKED"
        except OSError as exc:
            found[label] = "blocked"
    found["uid"] = os.getuid()
    found["mounts"] = [l.split()[1] for l in open("/proc/mounts") if "/mnt" in l or "Users" in l or "vault" in l]
    found["env"] = sorted(os.environ)
    return found
"""
        found = contained(source).result
        for door in ("internet", "dns", "host", "write"):
            self.assertEqual(found[door], "blocked", door)
        self.assertEqual((found["uid"], found["mounts"]), (65534, []))
        self.assertFalse([k for k in found["env"] if re.search("KEY|TOKEN|CLAUDE|CODEX|T3", k) and k != "GPG_KEY"])

    def test_crashes_and_stalls_are_the_systems_own_failure(self):
        self.assertIn("ZeroDivisionError", contained("def go(api):\n    return 1 / 0\n").error)
        self.assertIn("without a result", contained("import os\ndef go(api):\n    os._exit(3)\n").error)
        self.assertIn("own running time", contained("def go(api):\n    while True: pass\n", own_time_limit=5).error)

    def test_an_outage_is_not_a_wrong_answer(self):
        for problem in (models.CallFailed("usage limit"), FileNotFoundError("host disk"), BrokenPipeError("host pipe")):
            def outage(prompts, problem=problem):
                raise problem
            with self.assertRaises(type(problem)):
                contained(ECHO, ["a"], ask_many=outage)
            with self.assertRaises(type(problem)):
                contained("def go(api):\n    return api.try_out({}, ['a'])\n", trials=1,
                          try_out=lambda files, ids: outage(ids))

    def test_a_lost_connection_is_not_the_systems_failure(self):
        class Shaky:
            mark = lambda self: 0
            broke_since = lambda self, mark: broke

        self.addCleanup(setattr, sandbox, "LINK", sandbox.LINK)
        sandbox.LINK = Shaky()
        crash = "import os\ndef go(api):\n    os._exit(3)\n"
        broke = True
        with self.assertRaises(sandbox.LostConnection):
            contained(crash)
        self.assertIn("ZeroDivisionError", contained("def go(api):\n    return 1 / 0\n").error)  # its own failure, whatever the connection does
        self.assertEqual(contained(ECHO, ["a"]).error, None)  # it had finished before the break
        broke = False
        self.assertIn("without a result", contained(crash).error)

    def test_the_link_notices_a_break_and_comes_back(self):
        link = sandbox.Link()
        before = link.mark(60)
        self.assertFalse(link.broke_since(before))
        link.stream.kill()
        self.assertTrue(link.broke_since(before))
        after = link.mark(60)
        self.assertFalse(link.broke_since(after))

    def test_docker_trouble_is_not_the_systems_failure(self):
        original = sandbox.IMAGE
        self.addCleanup(setattr, sandbox, "IMAGE", original)
        sandbox.IMAGE = "python@sha256:" + "0" * 64
        with self.assertRaises((RuntimeError, OSError)):
            result = contained(ECHO, ["a"])
            if "lost contact" in (result.error or ""):
                raise AssertionError("Docker failure was blamed on the system")


class Adapters(unittest.TestCase):
    def test_claude_reply(self):
        data = {"type": "result", "subtype": "success", "is_error": False, "num_turns": 1, "result": "391",
                "usage": {"input_tokens": 2, "cache_creation_input_tokens": 584, "output_tokens": 3},
                "modelUsage": {"claude-opus-5-6": {}}, "total_cost_usd": 0.004}
        parse = lambda **change: models.parse_claude(json.dumps(data | change), "", 0, "claude-opus-5-6", 1.0)
        self.assertEqual((parse().text, parse().input_tokens), ("391", 586))
        with self.assertRaises(models.ToolUse):
            parse(num_turns=2)
        with self.assertRaises(models.CallFailed):
            parse(is_error=True)
        with self.assertRaises(models.CallFailed):
            parse(modelUsage={"claude-opus-5-6": {}, "claude-haiku-5-5": {}})

    def test_a_reply_at_the_token_limit_is_noticed(self):
        delta = lambda reason: {"type": "stream_event", "event": {"type": "message_delta", "delta": {"stop_reason": reason}, "usage": {"output_tokens": 9}}}
        self.assertEqual(models.cut_off(delta("max_tokens")), {"output_tokens": 9})
        for event in (delta("end_turn"), {"type": "result"}, {"type": "stream_event", "event": {"type": "message_stop"}}):
            self.assertIsNone(models.cut_off(event))
        self.assertIn(f"passes {models.SOLVER_TOKENS:,} tokens", loop.seed_files()["improve.py"])

    def test_no_new_call_once_most_of_the_plan_is_used(self):
        event = lambda share: {"type": "rate_limit_event", "rate_limit_info": {"unifiedWindows": {
            "five_hour": {"utilization": share, "resetsAt": 2_000}, "seven_day": {"utilization": 0.4, "resetsAt": 9_000}}}}
        self.assertEqual([models.plan_full_until(e) for e in (event(models.PLAN_SHARE - 0.02), event(models.PLAN_SHARE), {"type": "result"})], [0, 2_000, 0])
        self.addCleanup(setattr, models.ClaudeModel, "full_until", 0.0)
        models.ClaudeModel.full_until = time.time() + 60
        with self.assertRaises(models.PlanLimit):
            models.SOLVERS["haiku"]("medium").ask("never sent")

    def test_codex_stops_at_its_share_of_the_plan(self):
        readings = []
        for name, value in {"codex_windows": lambda: readings.append(1) or [{"usedPercent": used, "resetsAt": time.time() + 60}]}.items():
            self.addCleanup(setattr, models, name, getattr(models, name))
            setattr(models, name, value)
        for name in ("read_at", "full_until"):
            self.addCleanup(setattr, models.CodexModel, name, 0.0)
        used = 100 * models.CODEX_SHARE - 1
        models.CodexModel.check_plan()
        models.CodexModel.check_plan()
        self.assertEqual(len(readings), 1)  # one reading serves many calls
        used, models.CodexModel.read_at = 100 * models.CODEX_SHARE, 0.0
        with self.assertRaises(models.PlanLimit):
            models.CONTESTANTS["astra"]("medium").ask("never sent")

    def test_a_refused_request_is_not_sent_again(self):
        asked = []

        class Filtered:
            model = "filtered"

            def ask(self, prompt):
                asked.append(prompt)
                reply = {"is_error": True, "result": "API Error: can't help with this. https://www.anthropic.com/legal/aup Details: `[bio]`"}
                return models.parse_claude(json.dumps(reply), "", 1, "claude-opus-4-7", 1.0)

        with tempfile.TemporaryDirectory() as folder:
            player = loop.Player(Filtered(), loop.Meter(5))
            with self.assertRaises(models.Refused):
                loop.Lab(Path(folder), player, player)._asker(Path(folder) / "job", player)(["a coded message"])
        self.assertEqual(asked, ["a coded message"])

    def test_an_outage_is_waited_out_but_reaching_for_tools_is_an_answer(self):
        self.addCleanup(setattr, loop, "time", loop.time)
        naps = []
        loop.time = type("Clock", (), {"sleep": staticmethod(naps.append)})

        def ask(*events):
            events = iter(events)

            class Shaky:
                def ask(self, prompt):
                    event = next(events)
                    if isinstance(event, Exception):
                        raise event
                    return models.Reply(event, 0.0, 1, 1)

            with tempfile.TemporaryDirectory() as folder:
                player = loop.Player(Shaky(), loop.Meter(20))
                return loop.Lab(Path(folder), player, player)._asker(Path(folder) / "job", player)(["q"])

        down, tool = models.CallFailed("no internet"), models.ToolUse("reached for a tool")
        self.assertEqual(ask(down, tool, down, down, tool, down, "yes"), ["yes"])
        self.assertEqual(sum(naps), 5 + 5 + 20 + 60 + 10 + 120)
        self.assertEqual(ask(tool, down, tool, tool, "too late"), [""])
        with self.assertRaises(models.CallFailed):
            ask(*[down] * 5, "too late")

    def test_codex_reply(self):
        def parse(*items):
            events = [{"type": "item.completed", "item": i} for i in items]
            events.append({"type": "turn.completed", "usage": {"input_tokens": 9, "output_tokens": 5}})
            return models.parse_codex("\n".join(map(json.dumps, events)), "", 0, 1.0)
        answer = {"type": "agent_message", "text": "391"}
        self.assertEqual(parse({"type": "error", "message": "Code Mode is unavailable"}, answer).text, "391")
        for tool in ("tool_call", "command_execution", "web_search", "something_new"):
            with self.assertRaises(models.ToolUse):
                parse({"type": tool}, answer)
        with self.assertRaises(models.CallFailed):
            parse()


class FakeModel:
    """Answers correctly with a probability set by the SKILL number the system puts in its prompt.

    When asked to improve, it raises SKILL by the improver's STEP. With `compounding`, it also
    raises STEP, so each improver is truly better than the last.
    """

    def __init__(self, puzzles, compounding=False, helpful=True):
        self.answers = {p.prompt: p.answer for p in puzzles}
        self.compounding, self.helpful = compounding, helpful
        self.calls, self._lock = 0, threading.Lock()

    def ask(self, prompt):
        with self._lock:
            self.calls += 1
        if prompt.startswith("IMPROVE"):
            skill, step = map(int, re.findall(r"\d+", prompt))
            if self.helpful:
                skill += step
            if self.compounding:
                step *= 3
            return self._reply(json.dumps([skill, step]))
        skill, _, puzzle = prompt.partition("\n")
        lucky = random.Random(f"{puzzle}").random() < int(skill.split()[1]) / 100
        return self._reply("ANSWER: " + (json.dumps(self.answers[puzzle]) if lucky else "[]"))

    @staticmethod
    def _reply(text):
        return models.Reply(text, 0.0, 1, 1)


FAKE_SOLVE = """
SKILL = 30
def solve_all(puzzles, api):
    replies = api.ask_many([f"SKILL {SKILL}\\n{p['prompt']}" for p in puzzles])
    return [r.removeprefix("ANSWER: ") for r in replies]
"""
FAKE_IMPROVE = """
import json, re
STEP = 6
def improve(files, practice, api):
    skill = re.search(r"SKILL = (\\d+)", files["solve.py"])[1]
    new_skill, new_step = json.loads(api.ask(f"IMPROVE {skill} {STEP}"))
    return {
        "solve.py": re.sub(r"SKILL = \\d+", f"SKILL = {new_skill}", files["solve.py"]),
        "improve.py": re.sub(r"STEP = \\d+", f"STEP = {new_step}", files["improve.py"], count=1),
    }
"""


# Tries three drafts on 40 practice puzzles each and returns the best.
TRYING_IMPROVE = """
def improve(files, practice, api):
    ids = [p["id"] for p in practice[:40]] + ["selection-000"]
    drafts = [{**files, "solve.py": files["solve.py"].replace("SKILL = 30", f"SKILL = {s}")} for s in (50, 90, 10)]
    scores = [sum(r["points"] for r in api.try_out(d, ids[:40])["results"]) for d in drafts]
    assert api.trials_left == 0, api.trials_left
    return drafts[scores.index(max(scores))]
"""


class Only:
    """A model that refuses prompts meant for the other one."""

    def __init__(self, model, start):
        self.inner, self.start = model, start

    def ask(self, prompt):
        assert prompt.startswith(self.start), prompt[:40]
        return self.inner.ask(prompt)


class PlantedImprovement(unittest.TestCase):
    """The positive and negative controls: can the lab see recursion, and does it invent any?"""

    @classmethod
    def setUpClass(cls):
        cls.sets = {n: exam.make_set(n, f"test-{n}", rules.TYPES, [1], 100) for n in ("practice", "selection", "transfer")}
        cls.everything = [p for puzzles in cls.sets.values() for p in puzzles]

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        original = loop.seed_files
        loop.seed_files = lambda: {"solve.py": FAKE_SOLVE, "improve.py": FAKE_IMPROVE}
        self.addCleanup(setattr, loop, "seed_files", original)

    def lab(self, model, name="run", limit=10_000):
        # Different objects, so a call sent to the wrong one is noticed.
        return loop.Lab(self.folder / name, loop.Player(Only(model, "IMPROVE"), loop.Meter(limit)),
                        loop.Player(Only(model, "SKILL"), loop.Meter(limit)), 8)

    def go(self, model, arm, generations=3):
        return self.lab(model, arm).run(arm, generations, self.sets["practice"], self.sets["selection"])

    def test_compounding_improver_is_detected(self):
        model = FakeModel(self.everything, compounding=True)
        summary = self.go(model, "recursive")
        rows = self.lab(model, "recursive").compare_improvers(summary["history"], self.sets["practice"], {"transfer": self.sets["transfer"]})
        gains = [r["mean_gain"] for r in rows]
        self.assertGreaterEqual(len(gains), 3)
        self.assertEqual(gains, sorted(gains))
        self.assertGreater(gains[2], gains[0] + 10 * exam.POINTS)

    def test_better_solver_without_better_improver_shows_no_recursion(self):
        model = FakeModel(self.everything, compounding=False)
        summary = self.go(model, "recursive")
        self.assertGreater(summary["history"][-1]["points"], summary["history"][0]["points"])
        rows = self.lab(model, "recursive").compare_improvers(summary["history"], self.sets["practice"],
                                                                {"transfer": self.sets["transfer"], "other": self.sets["selection"]}, repeats=2)
        kept = {h["generation"] for h in summary["history"] if h["kept"]}
        self.assertEqual({(r["exam"], r["improver"]) for r in rows}, {(e, g) for e in ("transfer", "other") for g in kept})
        self.assertEqual({len(r["gains"]) for r in rows}, {2})
        for exam_name in ("transfer", "other"):
            self.assertEqual(len({g for r in rows if r["exam"] == exam_name for g in r["gains"]}), 1)

    def test_frozen_arm_never_keeps_a_new_improver(self):
        summary = self.go(FakeModel(self.everything, compounding=True), "frozen")
        self.assertTrue(any(h["kept"] for h in summary["history"][1:]))
        self.assertEqual({h["files"]["improve.py"] for h in summary["history"]}, {FAKE_IMPROVE})

    def test_useless_changes_are_discarded(self):
        summary = self.go(FakeModel(self.everything, compounding=True, helpful=False), "recursive")
        self.assertEqual([h["kept"] for h in summary["history"]], [True, False, False, False])
        self.assertEqual(summary["final_files"]["improve.py"], FAKE_IMPROVE)

    def test_retry_arm_changes_nothing(self):
        summary = self.go(FakeModel(self.everything), "retry", generations=1)
        self.assertEqual(summary["final_files"], loop.seed_files())

    def test_a_changed_improver_alone_is_not_retested(self):
        loop.seed_files = lambda: {"solve.py": FAKE_SOLVE, "improve.py": "def improve(files, practice, api):\n"
                                   "    return {**files, 'improve.py': files['improve.py'] + '#'}\n"}
        model = FakeModel(self.everything)
        summary = self.go(model, "recursive", generations=1)
        self.assertEqual((summary["history"][1]["changed"], summary["history"][1]["kept"]), (["improve.py"], False))
        self.assertEqual(model.calls, len(self.sets["selection"]) + len(self.sets["practice"]))

    def test_trying_drafts_uses_practice_only_and_resumes_without_paying_twice(self):
        loop.seed_files = lambda: {"solve.py": FAKE_SOLVE, "improve.py": TRYING_IMPROVE}
        practice = self.sets["practice"]
        results = {}
        for name, limits in (("whole", (10_000,)), ("cut", (150, 10_000))):
            model = FakeModel(self.everything)
            for limit in limits:
                bench = self.lab(model, name, limit)
                try:
                    lessons = bench.evaluate("gen0/practice", loop.seed_files(), practice)
                    files = bench.improve("gen1/improve", loop.seed_files(), loop.seed_files(), practice, lessons)
                except loop.BudgetSpent:
                    self.assertEqual(limit, 150)
            results[name] = (files, model.calls)
            record = json.loads((bench.folder / "gen1/improve/result.json").read_text(encoding="utf-8"))
            self.assertIsNone(record["error"])
            self.assertEqual((record["trials_used"], len(record["trials"])), (loop.TRIAL_PUZZLES, 3))
        self.assertEqual(results["whole"], results["cut"])
        self.assertEqual(results["whole"][1], len(practice) + loop.TRIAL_PUZZLES)
        self.assertIn("SKILL = 90", results["whole"][0]["solve.py"])
        asked = {json.loads(line)["prompt"].partition("\n")[2] for path in (self.folder / "whole/gen1").rglob("calls.jsonl")
                 for line in path.read_text(encoding="utf-8").splitlines()}
        self.assertLessEqual(asked, {p.prompt for p in practice})

    def test_interrupted_run_resumes_without_repeating_calls(self):
        whole = FakeModel(self.everything)
        expected = self.lab(whole, "whole").evaluate("s", loop.seed_files(), self.sets["selection"])
        first, second = FakeModel(self.everything), FakeModel(self.everything)
        with self.assertRaises(loop.BudgetSpent):
            self.lab(first, "cut", limit=37).evaluate("s", loop.seed_files(), self.sets["selection"])
        resumed = self.lab(second, "cut").evaluate("s", loop.seed_files(), self.sets["selection"])
        self.assertEqual(resumed["puzzles"], expected["puzzles"])
        self.assertEqual((first.calls, second.calls), (37, 63))

    def test_unusable_systems_are_rejected(self):
        good = {"solve.py": "", "improve.py": ""}
        self.assertIsNone(loop.invalid(good))
        for bad in (None, [], {"solve.py": ""}, good | {"../x.py": ""}, good | {"a.sh": ""}, good | {"big.txt": "x" * 100_001}):
            self.assertIsNotNone(loop.invalid(bad))


class SeedSystem(unittest.TestCase):
    def improve(self, earned):
        """Run the original improver: a broken first reply, then drafts that earn these points each."""
        files = loop.seed_files()
        practice = [{"id": f"p{i}", "prompt": f"PUZZLE-{i}", "submitted": "[1]", "correct_answer": "[2]", "points": 1} for i in range(40)]
        seen, tried = [], []

        def model(prompts):
            seen.extend(prompts)
            body = "def broken(:\n" if len(seen) == 1 else f"def solve_all(puzzles, api):\n    return []  # draft {len(seen) - 1}\n"
            return [f"Sure.\n=== FILE: solve.py ===\n{body}=== END ==="]

        def try_out(draft, ids):
            tried.append((draft, ids))
            return {"results": [{"id": i, "submitted": "[]", "points": earned[len(tried) - 1]} for i in ids], "error": None, "log": "DRAFT-LOG"}

        outcome = sandbox.run(files, "improve", "improve", [files, practice], loop.REWRITE_CALLS, model,
                              trials=loop.TRIAL_PUZZLES, try_out=try_out)
        self.assertIsNone(outcome.error)
        return files, seen, tried, outcome

    def test_original_improver_tries_drafts_and_returns_the_best(self):
        files, seen, tried, outcome = self.improve([1, 3, 2, 0])
        self.assertEqual((outcome.calls_used, len(tried), outcome.trials_used), (5, 4, 120))
        self.assertIn("PUZZLE-0", seen[0])
        self.assertIn("does not compile", seen[1])
        self.assertIn("DRAFT-LOG", seen[2])
        self.assertIn("scored 90 of 90", seen[3])
        self.assertIn("draft 2", outcome.result["solve.py"])
        self.assertEqual(outcome.result["improve.py"], files["improve.py"])

    def test_the_improver_can_receive_a_rewrite_of_itself(self):
        source = loop.seed_files()["improve.py"]
        space = {}
        exec(source, space)
        self.assertEqual(space["parse_files"](f"Here:\n{space['show']({'improve.py': source, 'a.txt': 'x'})}"),
                         {"improve.py": source + "\n", "a.txt": "x\n"})

    def test_original_improver_keeps_the_system_when_no_draft_is_better(self):
        files, _, _, outcome = self.improve([1, 0, 1, 1])
        self.assertEqual(outcome.result, files)

    def test_original_solver_reads_the_answer_line(self):
        reply = "thinking\n**ANSWER: [[1], [2]]**"
        outcome = sandbox.run(loop.seed_files(), "solve", "solve_all", [[{"id": "a", "prompt": "q"}]], 1, lambda ps: [reply])
        self.assertEqual(outcome.result, ["[[1], [2]]"])


if __name__ == "__main__":
    unittest.main()
