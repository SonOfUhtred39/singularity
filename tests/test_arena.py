"""The arena of SING-3, without calling a model. Needs Docker for the last two tests."""

import json
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
import uuid
from pathlib import Path

from sing import arena, arena_demo

DOCKER = subprocess.run(["docker", "version"], capture_output=True).returncode == 0
RIGHT = "def solve(p):\n    t = p[1:] + p[:1]\n    return [(n + 3) % 100 if n % 2 else n // 2 for n in t]\n"


class Prices(unittest.TestCase):
    def test_every_contestant_has_a_price(self):
        for model in arena.CONTESTANTS.values():
            self.assertGreater(arena.price(model, {"output_tokens": 1_000_000}), 0)


class Pauses(unittest.TestCase):
    def test_a_contestant_does_not_pay_for_our_pause(self):
        cold = {"output_tokens": 10, "cache_creation_input_tokens": 300_000, "cache_read_input_tokens": 0}
        warm = {"output_tokens": 10, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 300_000}
        model = arena.CONTESTANTS["opus"]
        self.assertAlmostEqual(arena.price(model, arena.fair(cold, True)), arena.price(model, warm))
        self.assertEqual(arena.fair(cold, False), cold)


class Codex(unittest.TestCase):
    FIRST = {"inputTokens": 1000, "cachedInputTokens": 200, "cacheWriteInputTokens": 300, "outputTokens": 50, "totalTokens": 1050}

    def test_no_token_is_counted_twice(self):
        self.assertEqual(arena.codex_usage(self.FIRST, {}), {"input_tokens": 500, "cache_read_input_tokens": 200, "cache_creation_input_tokens": 300, "output_tokens": 50})
        self.assertFalse(any(arena.codex_usage(self.FIRST, self.FIRST).values()))  # the same report again

    def test_long_requests_cost_more(self):
        model = arena.CONTESTANTS["astra"]
        self.assertAlmostEqual(arena.price(model, {"cache_read_input_tokens": 272_000, "output_tokens": 1000}), 0.272 * 0.4 + 0.04)
        self.assertAlmostEqual(arena.price(model, {"cache_read_input_tokens": 272_001, "output_tokens": 1000}), 0.272001 * 0.8 + 0.06)

    def test_stops_before_credits_are_used(self):
        self.assertEqual(arena.codex_full_until({"primary": {"usedPercent": 96, "resetsAt": 5}, "secondary": None}), 0)
        self.assertEqual(arena.codex_full_until({"primary": {"usedPercent": 97, "resetsAt": 5}, "secondary": None}), 5)

    def test_a_login_folder_with_settings_of_its_own_is_refused(self):
        with tempfile.TemporaryDirectory() as home:
            for name in ("auth.json", "config.toml"):
                (Path(home) / name).write_text("", encoding="utf-8")
            with unittest.mock.patch.dict("os.environ", {"SING_CODEX_HOME": home}), self.assertRaises(arena.Stopped):
                arena.talk_codex(Path(home), "gpt-6-luna", "low", "x", 0.0, 1.0)


class Demo(unittest.TestCase):
    def test_one_law_per_world_and_the_same_answer_everywhere(self):
        made = arena_demo.make(0)
        for puzzle in arena.make_set(made.world, "x", 20):
            self.assertEqual(made.ask(puzzle.puzzle), puzzle.answer)


class Machine(unittest.TestCase):
    def test_a_finished_batch_is_loaded_from_its_own_folder(self):
        with tempfile.TemporaryDirectory() as room:
            batch = Path(room) / "batches" / "small"
            (Path(room) / "machine").mkdir()
            batch.mkdir(parents=True)
            (Path(room) / "machine" / "__init__.py").write_text("def load_world(folder, number):\n    return folder, number\n", encoding="utf-8")
            before = list(sys.path)
            try:
                folder, number = arena.open_world(f"machine:{batch}", 3)
            finally:
                sys.path[:] = before
                sys.modules.pop("machine", None)
            self.assertEqual((Path(folder), number), (batch.resolve(), 3))
            with self.assertRaises(SystemExit):
                arena.open_world(f"machine:{Path(room).anchor}", 0)


@unittest.skipUnless(DOCKER, "needs Docker")
class World(unittest.TestCase):
    def setUp(self):
        self.room = tempfile.TemporaryDirectory()
        self.folder = Path(self.room.name)
        self.name = f"arena-test-{uuid.uuid4().hex[:8]}"
        arena.save(self.folder / "spec.json", {"source": "demo", "number": 0, "seed": "s", "budget": 1.0, "container": self.name})
        self.space = arena.Workspace(self.name)
        self.space.start()
        self.referee = arena.Referee(self.folder)

    def tearDown(self):
        self.space.remove()
        self.room.cleanup()

    def test_a_world_from_first_try_to_the_silent_exam(self):
        self.assertIn("no /work/solver/solve.py", self.referee.call("test_solver", {}))
        self.space.put({"solve.py": b"def solve(p):\n    return p\n"}, "/work/solver")
        said = self.referee.call("test_solver", {"count": 10})
        self.assertIn("not fully right", said)
        arena.save(self.folder / "spent.json", {"usd": 0.5})
        self.space.put({"solve.py": RIGHT.encode()}, "/work/solver")
        self.assertIn("100.0 points", self.referee.call("test_solver", {"count": 10}))
        self.assertEqual(self.referee.made.law([1, 2, 3]), json.loads(self.referee.call("ask_world", {"inputs": [[1, 2, 3]]}).splitlines()[0])[0][1])
        self.assertIn("50% of your budget", self.referee.call("run", {"command": "true"}))
        self.referee.call("finish", {})
        self.assertIn("closed", self.referee.call("ask_world", {"inputs": [[1, 2, 3]]}))
        self.assertEqual([0.0, 0.5], [arena.load(p)["usd"] for p in sorted((self.folder / "snapshots").glob("*.json"))])

    def test_the_limits_hold_and_nothing_hidden_is_told(self):
        self.referee.state["asked"] = arena.MOST_ASKED
        self.assertIn("used up", self.referee.call("ask_world", {"inputs": [[1, 2, 3]]}))
        self.referee.state["tests"] = arena.MOST_TESTS
        self.space.put({"solve.py": RIGHT.encode()}, "/work/solver")
        self.assertIn("used up", self.referee.call("test_solver", {}))
        self.assertIn("can't be used", self.referee.call("run", {"nonsense": 1}))
        found = self.referee.call("run", {"command": "grep -rl -e snapshots -e spec.json /work /notebook /tmp 2>/dev/null; echo done"})
        self.assertTrue(found.startswith("done"))


if __name__ == "__main__":
    unittest.main()
