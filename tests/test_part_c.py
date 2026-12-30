"""Part C with made-up scores and a toy coach. One test needs Docker; none makes a model call."""

import json
import random
import tempfile
import unittest
from pathlib import Path

from harness.loop import Meter, Player, _save
from sing import bench, confirm, part_c
from tests.test_sing import TOY, TOY_IMPROVE, ToyModel

WORLDS, TRANSFER = [f"w{i}" for i in range(6)], ["w3", "w4", "w5"]


def rows(rng, truth, coaches=10, noise=0.03):
    """truth: points that a version loses, by kind."""
    made = []
    for pair in range(1, coaches + 1):
        first, last = ({w: middle + rng.gauss(0, noise) for w in WORLDS} for middle in (0.48, 0.54))
        for kind, loss in truth.items():
            made.append({"pair": pair, "kind": kind, "first": first, "last": last, "exam": {w: last[w] - loss / 100 + rng.gauss(0, noise) for w in WORLDS},
                         "tokens": [(100, 150)] * 6})
    return made


class Causes(unittest.TestCase):
    def test_only_a_large_and_sure_loss_is_a_cause(self):
        found = part_c.causes(rows(random.Random(1), {"prompt": 9, "search": 2, "tools": 0}), TRANSFER)
        self.assertEqual([found[k]["reading"] for k in part_c.KINDS], ["a cause", "not shown to be a cause", "not shown to be a cause"])
        self.assertAlmostEqual(found["prompt"]["loss_points"]["value"], 9, delta=2)
        self.assertAlmostEqual(found["prompt"]["still_better_than_the_original_by"]["value"], -3, delta=3)
        self.assertEqual(found["prompt"]["output_tokens_with_it_1"], 0.67)

    def test_no_loss_is_hardly_ever_called_a_cause(self):
        rng = random.Random(2)
        self.assertEqual(sum(part_c.causes(rows(rng, dict.fromkeys(part_c.KINDS, 0)), TRANSFER)[k]["reading"] == "a cause" for _ in range(200) for k in part_c.KINDS), 0)

    def test_too_few_coaches_give_no_answer(self):
        found = part_c.causes(rows(random.Random(3), {"prompt": 9}, coaches=6), TRANSFER)
        self.assertEqual({k: v["reading"] for k, v in found.items()}, dict.fromkeys(part_c.KINDS, "can't be separated"))
        self.assertEqual(part_c.causes(rows(random.Random(3), {"prompt": 9}, coaches=7), TRANSFER)["prompt"]["reading"], "a cause")


class Running(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        texts = {"solve.py": "def solve(p):\n    return None\n"}
        for place, name, value in ((part_c, "HERE", self.folder / "results"), (part_c, "RUNS", self.folder / "runs"), (bench, "QUESTIONS", 40),
                                   (bench, "seed", lambda name: {name: texts[name]})):
            self.addCleanup(setattr, place, name, getattr(place, name))
            setattr(place, name, value)

    def write(self, pair, kind, text):
        path = self.folder / "results" / "versions" / f"line{pair}-minus-{kind}" / "improve.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def test_changed_versions_are_refused(self):
        self.write(1, "prompt", TOY_IMPROVE)
        self.assertRaises(SystemExit, part_c.locked)
        part_c.lock(None)
        self.assertEqual(list(part_c.locked()), [(1, "prompt")])
        self.write(1, "prompt", TOY_IMPROVE + "\n# new\n")
        self.assertRaises(SystemExit, part_c.locked)
        self.write(1, "prompt", TOY_IMPROVE)
        self.write(2, "tools", TOY_IMPROVE)  # one that was added later
        self.assertRaises(SystemExit, part_c.locked)
        (self.folder / "runs").mkdir()
        self.assertRaises(SystemExit, part_c.lock, None)

    def test_a_version_sits_its_exam_once_and_nothing_opens_early(self):
        for kind in ("search", "prompt"):
            self.write(3, kind, TOY_IMPROVE)
        part_c.lock(None)
        some = part_c.locked()
        self.assertEqual(list(some), [(3, "prompt"), (3, "search")])
        (self.folder / "vault").mkdir()
        (self.folder / "vault" / "seed.txt").write_text("the same questions every time")
        lab = bench.Bench(part_c.folder_of(3, "prompt"), Player(ToyModel(1.0), Meter(50)), {w.name: w for w in TOY}, vault=self.folder / "vault")
        result = part_c.sit(lab, 3, "prompt", some[3, "prompt"], list(bench.EXAM))
        self.assertEqual((set(result["exam"]), result["errors"]), (set(bench.EXAM), 0))
        self.assertTrue((self.folder / "vault" / f"{bench.EXAM[0]}-pair3-exam-exam.json").exists())
        lab.model = None
        self.assertEqual(part_c.sit(lab, 3, "prompt", {}, list(bench.EXAM)), json.loads(json.dumps(result)))
        self.assertEqual(part_c.missing(some), [(3, "search")])
        self.assertRaises(SystemExit, part_c.open_results, None)
        _save(part_c.folder_of(3, "search") / "void.json", {"why": "a safety filter"})
        self.assertEqual(part_c.missing(some), [])

    def test_a_job_that_asked_again_does_not_count_for_effort(self):
        for name, answers in (("clean", 4), ("again", 5)):
            (self.folder / name).mkdir()
            (self.folder / name / "calls.jsonl").write_text('{"reply": "x", "output_tokens": 10}\n' * answers + '{"error": "lost"}\n')
        self.assertEqual([part_c.tokens(self.folder / n) for n in ("clean", "again")], [40, None])


if __name__ == "__main__":
    unittest.main()
