"""The model map with fake models. One test needs Docker; none makes a model call."""

import json
import random
import tempfile
import unittest
from pathlib import Path

from harness.loop import Meter, Player
from harness.models import CONTESTANTS, EARLIER
from sing import bench, model_map
from tests.test_sing import TOY, TOY_IMPROVE, ToyModel

DAYS = model_map.FAMILIES["opus"]


def family(rng, truth, spread=2.0, empty=None, jobs=6):
    """truth: points by model. Every world of a set gets about the same."""
    return [{"model": m, "released": DAYS[m], "sets": [
        {"set": n, "exam": {f"w{i}": min(max(rng.gauss(points, spread * jobs ** 0.5) / 100, 0), 1) for i in range(jobs)}, "answers": 24,
         "empty": round(24 * (empty or {}).get(m, 0))} for n in range(1, 6)]} for m, points in truth.items()]


class Claims(unittest.TestCase):
    def test_weights_find_the_slope_and_bend_of_a_known_curve(self):
        years = [0, 0.2, 0.4, 0.5, 0.67, 0.83, 1.07]
        values = [900 + 300 * y + 250 * y * y for y in years]
        self.assertAlmostEqual(sum(w * v for w, v in zip(model_map.bend_weights(years), values)), 500)
        straight = [900 + 300 * y for y in years]
        self.assertAlmostEqual(sum(w * v for w, v in zip(model_map.slope_weights(years), straight)), 300)
        self.assertAlmostEqual(sum(w * v for w, v in zip(model_map.bend_weights(years), straight)), 0)

    def test_a_flat_family_claims_nothing_and_a_rising_one_does(self):
        rng = random.Random(1)
        flat = [model_map.claims(family(rng, dict.fromkeys(DAYS, 50)), [0.01, -0.01, 0.0])["claims"] for _ in range(200)]
        self.assertLess(sum(c["opus does better than opus-4.5"] for c in flat), 5)
        rising = model_map.claims(family(rng, dict(zip(DAYS, (12, 14, 17, 22, 32, 45, 65)))), [0.01, -0.01, 0.0])
        self.assertTrue(rising["claims"]["opus does better than opus-4.5"])
        self.assertEqual(rising["steps"]["opus-5.5 > opus"]["reading"], "up")

    def test_models_off_the_scale_or_without_answers_stay_out_of_the_curve(self):
        truth = dict(zip(DAYS, (4, 30, 35, 40, 45, 50, 55)))
        result = model_map.claims(family(random.Random(2), truth, empty={"opus-4.6": 0.6}), [0.0, 0.01, -0.01])
        self.assertEqual(result["curve"]["models"], ["opus-4.7", "opus-4.8", "opus-5", "opus-5.5", "opus"])
        self.assertEqual(result["curve_with_cut_off_models"]["models"][0], "opus-4.6")
        self.assertNotIn("opus-4.5 > opus-4.6", result["steps"])
        self.assertEqual(len(result["models"]), 7)

    def test_the_first_claim_is_only_about_the_oldest_and_the_newest(self):
        """Found by the outside review: with one of them left out, two other models were compared under the same name."""
        truth = dict(zip(DAYS, (12, 40, 44, 48, 52, 56, 60)))
        cut_off = model_map.claims(family(random.Random(6), truth, empty={"opus-4.5": 0.58}), [0.0, 0.01, -0.01])
        self.assertFalse(cut_off["claims"]["opus does better than opus-4.5"])
        self.assertIsNone(cut_off["newest_minus_oldest_points"])
        self.assertTrue(cut_off["claims"]["models get better over time"])  # among the six that are left, and they are named
        self.assertEqual(cut_off["curve"]["models"][0], "opus-4.6")

    def test_one_jump_is_no_speeding_up(self):
        straight = [{"model": m, "years": i / 6, "points": [50] * 5, "ratings": [800 + 50 * i] * 5} for i, m in enumerate(DAYS)]
        straight[-1]["ratings"] = [1220] * 5
        bend = model_map.curve(straight)["bend"]
        self.assertGreater(bend["range"][0], 0)
        self.assertLessEqual(bend["without_any_one_model"][0], 0)

    def test_models_are_compared_on_the_same_questions(self):
        models = family(random.Random(7), dict(zip(DAYS, (12, 14, 17, 22, 32, 45, 65))))
        for number, one in enumerate(models[2]["sets"], 2):  # its set 1 was cut short and replaced by set 6
            one["set"] = number
        result = model_map.claims(models, [0.0, 0.01, -0.01])
        self.assertEqual(result["question_sets_compared"], [2, 3, 4, 5])
        models[3]["sets"] = models[3]["sets"][:2]
        self.assertEqual(model_map.claims(models, [0.0, 0.01, -0.01])["not_measured"], ["opus-4.8"])
        self.assertFalse(any(model_map.claims(models, [0.0])["claims"].values()))  # nobody knows whether the newest has changed

    def test_too_few_models_show_no_bend(self):
        result = model_map.claims(family(random.Random(3), dict(zip(DAYS, (4, 5, 6, 20, 35, 45, 65)))), [0.0, 0.01, -0.01])
        self.assertIsNone(result["curve"]["bend"])
        self.assertFalse(result["claims"]["speeding up (suggestive)"])

    def test_a_newest_model_that_changed_is_left_out(self):
        result = model_map.claims(family(random.Random(4), dict.fromkeys(DAYS, 50) | {"opus": 80}), [0.1, 0.11, 0.09])
        self.assertTrue(result["newest_model_seems_to_have_changed"])
        self.assertFalse(any(result["claims"].values()))


class Running(unittest.TestCase):
    def test_every_model_is_known_and_dates_are_in_order(self):
        for name, members in model_map.FAMILIES.items():
            self.assertEqual(list(members)[-1], name)
            self.assertIn(name, CONTESTANTS)
            self.assertTrue(set(members) - {name} <= set(EARLIER))
            self.assertEqual(sorted(members.values()), list(members.values()))

    def test_one_set_is_run_once(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "vault").mkdir()
            (folder / "vault" / "seed.txt").write_text("the same questions every time")
            texts = {"solve.py": "def solve(p):\n    return None\n", "improve.py": TOY_IMPROVE}
            before = bench.seed, model_map.seed, bench.QUESTIONS
            bench.seed = model_map.seed = lambda name: {name: texts[name]}
            bench.QUESTIONS = 40
            try:
                lab = bench.Bench(folder / "set1", Player(ToyModel(1.0), Meter(50)), {w.name: w for w in TOY}, vault=folder / "vault")
                result = model_map.run_set(lab, 1, list(bench.EXAM))
                self.assertEqual(set(result["exam"]), set(bench.EXAM))
                self.assertEqual((result["answers"], result["empty"]), (0, 0))  # the toy coach only asks when it rewrites
                self.assertTrue((folder / "vault" / f"{bench.EXAM[0]}-pair1-exam-exam.json").exists())
                lab.model = None
                self.assertEqual(model_map.run_set(lab, 1, list(bench.EXAM)), json.loads(json.dumps(result)))
            finally:
                bench.seed, model_map.seed, bench.QUESTIONS = before


if __name__ == "__main__":
    unittest.main()
