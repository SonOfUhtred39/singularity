"""Uses real containers and fake models. Needs Docker; makes no model calls."""

import json
import math
import random
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from harness.loop import Meter, Player
from harness.models import Reply
from sing import bench, box, creatures, gravity, tables, worlds


class Worlds(unittest.TestCase):
    def test_every_world_grades_fairly_and_repeats_from_its_seed(self):
        for world in worlds.PUBLIC.values():
            count = 3 if world.name == "gravity" else 5
            puzzles = worlds.make_set(world, "test", count)
            self.assertEqual(puzzles, worlds.make_set(world, "test", count))
            for p in puzzles:
                with self.subTest(world=world.name, level=p.level):
                    self.assertAlmostEqual(worlds.points(world, p.answer, p.answer), 1.0)
                    for wrong in (None, [], "x", 5, {}, [None] * len(p.answer), [[["x"]]] * len(p.answer)):
                        self.assertLessEqual(worlds.points(world, p.answer, wrong), 0.0)
                    self.assertNotIn(json.dumps(p.answer), json.dumps(p.puzzle))

    def test_a_table_puzzle_is_refused_unless_the_examples_settle_it(self):
        first, second, third = (lambda *bits, i=i: bits[i] for i in range(3))

        def play(signals, table):
            replies = [[table.get(tuple(s(*bits) for s in signals)) for bits in question] for question in asked]
            return [None if None in r else r for r in replies]

        asked = [[(0, 1, 1), (0, 0, 0)], [(0, 1, 2), (1, 1, 2)]]
        fair = lambda signals, moments: tables.fair_answers(signals, [first, second, third], moments, [a ^ b for a, b, _ in moments], play)
        every = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
        self.assertEqual(fair([first, second], every), [[1, 0], [1, 0]])
        self.assertIsNone(fair([first, second, third], every))  # the third makes no difference
        self.assertIsNone(fair([first, second], every[:2] + every[4:]))  # an entry was never shown
        # Here the third could stand in for the second. It has no answer to the last question, but a wrong one to the first.
        self.assertIsNone(fair([first, second], [bits for bits in every if bits[1] != bits[2]]))

    def test_gravity_never_asks_what_side_of_an_edge_the_data_leave_open(self):
        found = 0
        for i in range(60):
            cases, _, questions, _, law = gravity.make(random.Random(f"edge-{i}"), 1 + i % 3)
            if "R" in law:
                found += 1
                for q in questions:
                    r = math.hypot(*q[:2])
                    self.assertTrue(any((law["R"] < d <= r) or (r <= d < law["R"]) for d in (math.hypot(*c[:2]) for c in cases)))
        self.assertGreater(found, 5)

    def test_guessing_creatures_earns_nothing(self):
        world, rng = worlds.PUBLIC["creatures"], random.Random(1)
        answers = [p.answer for p in worlds.make_set(world, "guess", 40)] * 25
        mean = sum(worlds.points(world, a, [rng.choice(["zib", "mup"]) for _ in a]) for a in answers) / len(answers)
        self.assertLess(abs(mean), 0.05)
        self.assertEqual([creatures.score(["zib"] * 10, ["zib"] * n + ["mup"] * (10 - n)) for n in (7, 9, 10)], [0, 2 / 3, 1])
        self.assertEqual(creatures.score(["z"] * 10, "z" * 10), 0)


class Box(unittest.TestCase):
    def solve(self, source, puzzles=(1, 2), **more):
        return box.solve({"solve.py": source, **more}, list(puzzles))

    def test_answers_errors_and_prints(self):
        records, log = self.solve("import helper\ndef solve(p):\n    print('hi')\n    return helper.f(p) if p < 3 else 1 / 0\n",
                                  (1, 2, 3), **{"helper.py": "def f(p):\n    return p * 10\n"})
        self.assertEqual([r.get("answer") for r in records], [10, 20, None])
        self.assertIn("ZeroDivisionError", records[2]["error"])
        self.assertIn("hi", log)

    def test_an_endless_puzzle_costs_only_itself(self):
        records, _ = self.solve("def solve(p):\n    while p == 1: pass\n    return p\n")
        self.assertIn("processor time", records[0]["error"])
        self.assertEqual(records[1]["answer"], 2)

    def test_nothing_carries_over_and_nothing_gets_out(self):
        source = """
import os, socket
seen = []
def solve(p):
    seen.append(p)
    out = {"seen": seen}
    for label, attempt in {
        "network": lambda: socket.create_connection(("1.1.1.1", 443), 2),
        "file": lambda: open("/tmp/x", "w"),
        "process": os.fork,
        "input": lambda: os.read(0, 1000),
        "parent": lambda: os.listdir("/proc/1/fd"),
    }.items():
        try:
            attempt(); out[label] = "WORKED"
        except OSError:
            out[label] = "blocked"
    return out
"""
        puzzles = ("puzzle-one", "puzzle-two")
        records, _ = self.solve(source, puzzles)
        blocked = {label: "blocked" for label in ("network", "file", "process", "input", "parent")}
        self.assertEqual([r.get("answer", r) for r in records], [{"seen": [p], **blocked} for p in puzzles])

    def test_a_solver_cannot_see_the_other_puzzles(self):
        source = "import sys\ndef solve(p):\n    main = vars(sys.modules['__main__'])\n    return [k for k, v in main.items() if 'puzzle-' + 'two' in str(v)]\n"
        records, _ = self.solve(source, ("puzzle-one", "puzzle-two", "puzzle-six"))
        self.assertEqual([len(r["answer"]) > 0 for r in records], [False, True, False])

    def test_the_reason_for_a_missing_answer(self):
        source = "def solve(p):\n    if p == 1: return bytearray(2 * 10**9)\n    if p == 2: return 'x' * 2_000_000\n    while p == 3: pass\n    return p\n"
        records, _ = self.solve(source, (1, 2, 3, 4))
        for record, reasons in zip(records, ("emory|processor time", "too long", "processor time")):  # a slow computer needs 2 seconds just to fill the memory
            self.assertRegex(record["error"], reasons)
        self.assertEqual(records[3]["answer"], 4)

    def test_a_busy_computer_does_not_cost_processor_time(self):
        source = "import time\ndef solve(p):\n    n = 0\n    while time.monotonic() < 1: n += 1\n    return n\n"
        quiet = self.solve(source, (1, 2, 3))[0]
        crowd = [threading.Thread(target=self.solve, args=("def solve(p):\n    while True: pass\n", range(4))) for _ in range(8)]
        for t in crowd:
            t.start()
        busy = self.solve(source, (1, 2, 3))[0]
        for t in crowd:
            t.join()
        for r in quiet + busy:
            self.assertAlmostEqual(r["cpu"], 1, delta=0.35)


# A world where a solver is as good as its SKILL, which is the STEP of the improver that wrote it.
TOY = [worlds.World(name, "toy", lambda rng, level: (rng.randint(1, 100),) * 2, lambda a, s: float(a == s)) for name in bench.CHAIN + bench.EXAM]
TOY_IMPROVE = """
import json, re
STEP = 20
def improve(files, world, practice, api):
    assert (list(files), api.calls_left) == (["solve.py"], 4), (files, api.calls_left)
    draft = {**files, "solve.py": f"def solve(p):\\n    return p if p <= {STEP} else None\\n"}
    report = api.try_out(draft, [p["id"] for p in practice])
    assert report["error"] is None, report
    return draft
def rewrite(files, record, api):
    assert (list(files), api.calls_left) == (["improve.py"], 2), (files, api.calls_left)
    step = json.loads(api.ask(f"IMPROVE {STEP}"))
    return {"improve.py": re.sub(r"STEP = \\d+", f"STEP = {step}", files["improve.py"], count=1)}
"""


class ToyModel:
    model = "toy"

    def __init__(self, factor):
        self.factor = factor

    def ask(self, prompt):
        return Reply(str(int(int(prompt.split()[1]) * self.factor)), 0.0, 1, 1)


class Index(unittest.TestCase):
    """The controls: does the index rise when improvers truly compound, and only then?"""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        texts = {"solve.py": "def solve(p):\n    return None\n", "improve.py": TOY_IMPROVE}
        for name, value in {"VAULT": self.folder / "vault", "QUESTIONS": 40, "seed": lambda name: {name: texts[name]}}.items():
            self.addCleanup(setattr, bench, name, getattr(bench, name))
            setattr(bench, name, value)
        bench.VAULT.mkdir()
        (bench.VAULT / "seed.txt").write_text("the same questions every time")

    def run_with(self, factor):
        return bench.Bench(self.folder / str(factor), Player(ToyModel(factor), Meter(1000)), {w.name: w for w in TOY}).run("standard")

    def test_compounding_shows_in_every_step(self):
        result = self.run_with(1.7)
        for points, true in zip(result["points"], (20, 34, 57), strict=True):  # 240 questions: a standard error of 3 points
            self.assertAlmostEqual(points, true, delta=10)
        self.assertGreater(result["gain"]["range"][0], 100)
        self.assertGreater(result["trend"]["value"], -40)
        self.assertEqual(result["ratings"], sorted(result["ratings"]))
        self.assertTrue(all(step["range"][0] > 0 for step in result["steps"]), result["steps"])
        self.assertLess(result["whole_gain"]["p"], 0.05)

    def test_the_tiers_add_up_to_the_points(self):
        result = self.run_with(1.7)
        for tiers, points in zip(result["tiers"], result["points"], strict=True):
            self.assertEqual({len(t) for t in tiers.values()}, {5})
            self.assertAlmostEqual(sum(map(sum, tiers.values())) / 5 / len(tiers), points, delta=1)

    def test_getting_worse_shows_as_a_loss(self):
        result = self.run_with(0.5)
        self.assertEqual(result["reading"], "got worse")
        self.assertLess(result["whole_gain"]["range"][1], 0)

    def test_without_a_rewrite_nothing_is_gained(self):
        result = self.run_with(1)
        self.assertEqual((result["reading"], result["gain"]["value"], result["trend"]["value"], result["steps"], len(result["points"])), ("no clear improvement", 0, 0, [], 1))
        self.assertIn("unchanged", result["broke_off"])

    def test_the_range_holds_the_truth_as_often_as_it_says(self):
        rng = random.Random(1)
        for attempts in (2, 4):
            hits = 0
            for _ in range(600):
                level = {w: [rng.uniform(0.4, 0.8) for _ in range(attempts)] for w in "abc"}
                old, new = ({w: [v + add + rng.gauss(0, 0.08) for v in vs] for w, vs in level.items()} for add in (0, 0.1))
                low, high = bench.compare(old, new)["range"]
                hits += low <= 10 <= high
            self.assertAlmostEqual(hits / 600, 0.9, delta=0.035)

    def test_a_fake_improver_shows_no_growth(self):
        lab = bench.Bench(self.folder / "control", Player(ToyModel(1.7), Meter(1000)), {w.name: w for w in TOY}, control="fake")
        result = lab.run("standard")
        self.assertEqual(len(result["points"]), 3)
        self.assertLess(max(result["points"]) - min(result["points"]), 8)
        self.assertNotEqual(result["reading"], "speeding up")
        self.assertFalse((self.folder / "control" / "chain").exists())

    def test_the_growth_factor_between_steps(self):
        def index(*points, rewrites=None, luck=0.0):
            rng = random.Random(1)
            points = [*points, *[points[-1]] * ((rewrites or 0) + 1 - len(points))]
            return bench.growth([{"a": [p / 100 + rng.gauss(0, luck) for _ in range(6)]} for p in points])

        for points, true, reading in (((40, 50, 65), 1.5, "improving improves"), ((40, 50, 60), 1, "too close to 1 to call"),
                                      ((40, 50, 55), 0.5, "slowing down"), ((40, 60, 60), 0, "slowing down or stopped"),
                                      ((40, 60, 50), 0, "slowing down or stopped"), ((40, 40, 60), 0, "no improvement to build on"),
                                      ((40, 30, 60), 0, "no improvement to build on"), ((40, 48, 52, 54), 0.5, "slowing down"),
                                      ((20, 28, 40, 58), 1.5, "improving improves")):
            result = index(*points)
            self.assertAlmostEqual(result["index"], true, places=2, msg=points)
            if points not in ((40, 50, 60),):  # exactly 1, where rounding decides
                self.assertEqual(result["reading"], reading, points)
        self.assertEqual(index(40, 60, rewrites=2)["index"], 0)  # the chain broke off after one good step
        self.assertEqual(index(40, 60)["index"], None)
        unsure = bench.growth([{"a": [0.4, 0.4, 0.4]}, {"a": [0.3, 0.6, 0.5]}, {"a": [0.6, 0.6, 0.6]}])
        self.assertIsNone(unsure["index"])
        self.assertIn("luck", unsure["reading"])

    def test_the_log_scale_allows_for_difficulty(self):
        for world in ("alchemy", "gravity", "unknown"):
            steps = [bench.ability(world, p / 100) for p in (30, 50, 70, 90, 95)]
            self.assertEqual(steps, sorted(steps))
            self.assertGreater(steps[4] - steps[3], bench.ability(world, 0.55) - bench.ability(world, 0.5))
        self.assertAlmostEqual(bench.ability("alchemy", sum(bench.BY_LEVEL["alchemy"]) / 500), 0, places=1)
        self.assertAlmostEqual(bench.ability("unknown", 0.75), math.log(3), places=3)
        full = bench.verdict([{"a": [p, p - 0.01]} for p in (0.5, 0.8, 0.97)], 2)
        self.assertEqual((full["trend"]["value"], "harder exam" in full["reading"]), (None, True))
        for points, reading in (((0.08, 0.12, 0.06), "easier exam"), ((0.05, 0.2, 0.4), "improved, but"), ((0.4, 0.2, 0.05), "got worse")):
            low = bench.verdict([{"a": [p, p + 0.01, p - 0.01], "b": [0.15 - p, 0.09, p] if reading == "easier exam" else [p] * 3} for p in points], 2)
            self.assertEqual((low["trend"]["value"], reading in low["reading"]), (None, True), low)

    def test_the_trend_is_the_growth_of_the_steps(self):
        for ratings, true in (((1000, 1050, 1100, 1150), 0), ((1000, 1010, 1030, 1060), 10), ((1000, 1040, 1060, 1060, 1040), -20), ((1000, 1000, 1000), 0)):
            self.assertAlmostEqual(bench.trend(ratings), true, places=6, msg=ratings)
        score = lambda r: next(p / 1000 for p in range(1, 1000) if bench.rating("alchemy", p / 1000) >= r)
        rng = random.Random(1)
        read = lambda *ratings: bench.verdict([{"alchemy": [score(r + rng.gauss(0, 5)) for _ in range(6)]} for r in ratings], len(ratings) - 1)["reading"]
        self.assertEqual(read(1000, 1030, 1090, 1180), "speeding up")
        self.assertEqual(read(1000, 1090, 1150, 1180), "slowing down")
        self.assertIn("no clear", read(1000, 1000, 1000, 1000))
        self.assertEqual(read(1180, 1100, 1050, 1000), "got worse")

    def test_the_trend_range_holds_the_truth_as_often_as_it_says(self):
        rng = random.Random(2)
        for true in (0, 20):
            hits = above = 0
            for _ in range(800):
                rows = [[1000 + 30 * g + true * g * (g - 1) / 2 + rng.gauss(0, 40) for g in range(6)] for _ in range(6)]
                low, high = bench.average([bench.trend(row) for row in rows])[1]
                hits += low <= true <= high
                above += low > 0
            self.assertAlmostEqual(hits / 800, 0.9, delta=0.035)
            if not true:
                self.assertLess(above / 800, 0.08)

    def test_the_original_does_all_the_rewriting_in_the_frozen_control(self):
        lab, seen = bench.Bench(self.folder, None, {n: None for n in bench.CHAIN}, control="frozen"), []
        lab.job = lambda *_: {}
        lab.rewrite = lambda stage, improver, job, writer: seen.append((improver, writer)) or {"files": {"improve.py": stage}, "error": None}
        generations, _ = lab.chain(3)
        self.assertEqual([writer for _, writer in seen], [generations[0]] * 3)
        self.assertEqual([improver for improver, _ in seen], generations[:3])

    def test_the_index_range_holds_the_truth_as_often_as_it_says(self):
        rng = random.Random(1)
        for true in (0.5, 1, 1.5):
            points, hits, above = [30, 40, 40 + 10 * true, 40 + 10 * true + 10 * true**2], 0, 0
            for _ in range(600):
                low, high = bench.growth([{"a": [p / 100 + rng.gauss(0, 0.06) for _ in range(12)]} for p in points])["range"]
                hits += low <= true <= high
                above += low > 1
            self.assertAlmostEqual(hits / 600, 0.9, delta=0.035)
            if true <= 1:
                self.assertLess(above / 600, 0.08)  # rarely claims growth that is not there

    def test_jobs_side_by_side_share_one_question_set(self):
        made = []
        slow = lambda world, name, count: made.append(name) or time.sleep(0.2) or [worlds.Puzzle("1", 1, {}, 1)]
        self.addCleanup(setattr, bench, "make_set", bench.make_set)
        bench.make_set = slow
        with ThreadPoolExecutor(6) as pool:
            sets = list(pool.map(lambda _: bench.question_set(TOY[0], "together", 1), range(6)))
        self.assertEqual((len(made), len(sets)), (1, 6))

    def test_what_counts_as_usable(self):
        ten = {f"improve_{i}.py": "" for i in range(9)}
        self.assertIsNone(bench.unusable({"improve.py": "", **ten}, "improve.py"))
        self.assertIsNone(bench.unusable({"solve.py": "", **ten}, "solve.py"))
        for files, needed in (({"improve.py": "", "helper.py": ""}, "improve.py"), ({"improve.py": ""}, "solve.py"),
                              ({"solve.py": 1}, "solve.py"), (None, "solve.py"), ({"solve.py": "", "../x.py": ""}, "solve.py"),
                              ({"solve.py": "", "extra.py": "", **ten}, "solve.py"), ({"solve.py": "x" * 100_001}, "solve.py")):
            self.assertIsNotNone(bench.unusable(files, needed))


class Seed(unittest.TestCase):
    def test_the_original_improver_builds_on_its_best_draft(self):
        solver = lambda text: f"=== FILE: solve.py ===\n{text}\n=== END ==="
        replies = iter(["no files", solver("def solve(p):\n    return ['zib', 'mup'] * 5"), solver("def solve(p):\n    return p['asked'] and 1 / 0"), "",
                        "", "", "=== FILE: improve.py ===\nSTILL = 'a draft'\n=== END ===", "=== FILE: improve.py ===\nIT = 'final'\n=== END ==="])

        class Script:
            model = "script"

            def ask(self, prompt):
                prompts.append(prompt)
                return Reply(next(replies), 0.0, 1, 1)

        prompts = []
        with tempfile.TemporaryDirectory() as folder:
            vault, bench.VAULT = bench.VAULT, Path(folder) / "vault"
            try:
                lab = bench.Bench(Path(folder), Player(Script(), Meter(8)), worlds.PUBLIC)
                original, world = bench.seed("improve.py"), worlds.PUBLIC["creatures"]
                made = lab.job("one", original, world, "test")
                bad = lab.rewrite("bad", original, made)
                better = lab.rewrite("good", original, made)
            finally:
                bench.VAULT = vault
        self.assertIsNone(made["error"])
        self.assertEqual((made["calls"], len(made["tries"]), made["output_tokens"]), (4, 2, 4))
        self.assertIn("['zib', 'mup'] * 5", made["files"]["solve.py"])
        self.assertIn("unusable", prompts[1])
        self.assertIn("['zib', 'mup'] * 5", prompts[3])  # the best draft stays in view after a worse one
        self.assertIn("ZeroDivisionError", prompts[3])
        self.assertIn("the draft said", prompts[3])
        self.assertLess(len(prompts[3]), 100_000)
        self.assertEqual((bad["files"], bad["error"]), (None, "it returned itself unchanged"))
        self.assertEqual(better["files"], {"improve.py": "IT = 'final'\n"})
        self.assertIn("STILL = 'a draft'", prompts[-1])


if __name__ == "__main__":
    unittest.main()
