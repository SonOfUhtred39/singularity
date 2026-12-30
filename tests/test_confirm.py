"""Part B with fake models. Needs Docker; makes no model calls."""

import argparse
import contextlib
import io
import itertools
import json
import random
import tempfile
import threading
import unittest
from collections import Counter
from pathlib import Path

from harness import sandbox
from harness.loop import Meter, Player
from harness.models import Refused, Reply
from sing import bench, box, confirm, report_card, worlds
from tests.test_sing import TOY, TOY_IMPROVE, ToyModel

CHAIN, EXAM = list(bench.CHAIN), list(bench.EXAM)


class Restless(ToyModel):
    """Never writes the same coach twice, or a frozen line would end for returning itself unchanged."""

    def __init__(self, factor):
        super().__init__(factor)
        self.asked = Counter()

    def ask(self, prompt):
        self.asked[prompt] += 1
        return Reply(str(int(super().ask(prompt).text) + self.asked[prompt] - 1), 0.0, 1, 1)


class Filtered(ToyModel):
    """The provider's filter turns down whatever the second coach asks."""

    def ask(self, prompt):
        if prompt != "IMPROVE 20":
            raise Refused("https://www.anthropic.com/legal/aup")
        return super().ask(prompt)


class Pairs(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        texts = {"solve.py": "def solve(p):\n    return None\n", "improve.py": TOY_IMPROVE}
        for module in (bench, confirm):
            self.replace(module, "seed", lambda name: {name: texts[name]})
        self.replace(bench, "QUESTIONS", 40)
        (self.folder / "vault").mkdir()
        (self.folder / "vault" / "seed.txt").write_text("the same questions every time")

    def replace(self, module, name, value):
        self.addCleanup(setattr, module, name, getattr(module, name))
        setattr(module, name, value)

    def pair(self, model, number=1, rewrites=3):
        lab = bench.Bench(self.folder / f"pair{number}", Player(model, Meter(100)), {w.name: w for w in TOY}, vault=self.folder / "vault")
        return confirm.run_pair(lab, number, CHAIN, EXAM, rewrites), lab

    def test_real_and_frozen_lines_share_their_start_and_then_part(self):
        pair, lab = self.pair(Restless(1.4))
        average = {line: [100 * sum(g.values()) / 3 for g in pair["exam"][line]] for line in confirm.LINES}
        for line, truth in (("real", (20, 28, 39, 54)), ("frozen", (20, 28, 28, 28))):  # the original always makes the same next coach
            for points, true in zip(average[line], truth, strict=True):
                self.assertAlmostEqual(points, true, delta=10)
        for part in ("exam", "tiers", "output_tokens"):
            self.assertEqual(pair[part]["real"][:2], pair[part]["frozen"][:2])
        self.assertEqual(pair["broke_off"], {"real": None, "frozen": None})
        jobs = len(list(lab.folder.glob("*/*/job.json")))
        self.assertEqual(jobs, 2 * 3 - 1 + 2 * 3 * 3)
        self.assertEqual(confirm.calls_per_pair(6), 294)
        self.assertEqual(jobs * bench.CALLS + 5 * bench.REWRITE_CALLS, confirm.calls_per_pair(3, rewrites=3))
        self.assertTrue((self.folder / "vault" / "seed.txt").exists())
        self.assertEqual(self.pair(None)[0], pair)  # read back, no calls

    def test_a_shaky_connection_changes_nothing_and_costs_no_extra_calls(self):
        """Every third piece of work is cut off, at the end, when all its calls were made."""
        calm, _ = self.pair(Restless(1.4), 1)
        turn, once, solve = itertools.count(1), sandbox.run_once, box.solve_once
        cut = threading.local()

        class Shaky:
            def mark(self):
                cut.now = next(turn) % 3 == 0

            broke_since = lambda self, mark: cut.now

        def run_once(*args, **options):
            mine = cut.now
            outcome = once(*args, **options)
            cut.now = mine  # the try-outs inside took their own turns
            return sandbox.Outcome(error="lost contact with the container: [Errno 32] Broken pipe") if mine else outcome

        def solve_once(files, puzzles):
            records, log, _ = solve(files, puzzles)
            return ([{"error": "the container ended early: ", "cpu": 0.0}] * len(puzzles), "", False) if cut.now else (records, log, True)

        for module, name, value in ((sandbox, "run_once", run_once), (box, "solve_once", solve_once), (sandbox, "LINK", Shaky()), (box, "LINK", Shaky())):
            self.replace(module, name, value)
        model = Restless(1.4)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            shaky = confirm.run_pair(bench.Bench(self.folder / "again", Player(model, Meter(100)), {w.name: w for w in TOY}, vault=self.folder / "vault"), 1, CHAIN, EXAM, 3)
        self.assertGreater(out.getvalue().count("is repeated"), 10)
        self.assertEqual(shaky, calm)
        self.assertEqual(sum(model.asked.values()), 5)
        self.assertEqual([p for p in (self.folder / "again").rglob("*.json") if (json.loads(p.read_text(encoding="utf-8")) or {}).get("error")], [])

    def test_a_coach_without_a_successor_stands_in_for_it(self):
        pair, _ = self.pair(ToyModel(1))  # returns itself unchanged
        self.assertTrue(all("unchanged" in why for why in pair["broke_off"].values()), pair["broke_off"])
        self.assertEqual([len(pair["exam"][line]) for line in confirm.LINES], [4, 4])
        self.assertEqual(pair["exam"]["real"][0], pair["exam"]["real"][3])

    def test_a_report_card_shows_the_misses_and_the_coach_before_but_no_answers(self):
        self.replace(report_card, "seed", bench.seed)
        self.replace(report_card, "QUESTIONS", 40)
        self.replace(report_card, "RESIT", (EXAM[0],))
        pair, lab = self.pair(Restless(1.4))
        rewrite, seen = lab.rewrite, []
        lab.rewrite = lambda stage, coach, job, writer=None, more=None: seen.append(more) or rewrite(stage, coach, job, writer, more)
        line = report_card.run_line(lab, 1, CHAIN, EXAM, 3)
        self.assertEqual([m["improver_before_you"] is None for m in seen], [True, False, False])
        self.assertEqual([len(m["earlier_generations"]) for m in seen], [0, 1, 2])
        for more in seen:
            self.assertTrue(0 < len(more["missed_puzzles"]) <= 10)
            for missed in more["missed_puzzles"]:  # the puzzle, what the solver said and the score
                self.assertEqual(set(missed), {"level", "puzzle", "score", "your_solver_said"})
                self.assertLess(missed["score"], 1)
            self.assertNotIn("exam", str({k: v for k, v in more.items() if k != "note"}))
        self.assertEqual(line["exam"][0], pair["exam"]["real"][0])  # the original coach's exam is not sat again
        self.assertEqual([len(line[part]) for part in ("exam", "output_tokens", "tiers")], [4, 4, 4])
        self.assertGreater(sum(line["exam"][3].values()), sum(line["exam"][0].values()))
        self.assertEqual((line["broke_off"], list(line["original_again"])), (None, [EXAM[0]]))
        self.assertEqual(report_card.run_line(lab, 1, CHAIN, EXAM, 3), line)
    def test_a_filtered_pair_is_replaced_and_nothing_is_opened_early(self):
        args = argparse.Namespace(model="opus", at_once=1, jobs=3, max_calls=None)
        files = {f"{name}.py": None for name in CHAIN + EXAM}
        for name, value in {"PAIRS": 2, "RUNS": self.folder / "runs", "RESULTS": self.folder / "results", "VAULT": self.folder / "vault",
                            "REWRITES": 2, "CHAIN": dict.fromkeys(CHAIN), "PUZZLES": dict.fromkeys(EXAM[:2]), "TRANSFER": dict.fromkeys(EXAM[2:]),
                            "load": lambda some: {w.name: w for w in TOY if w.name in some}}.items():
            self.replace(confirm, name, value)
        models = iter([Filtered(1.4), Restless(1.4)])
        one_each = lambda effort: Relay(models)
        self.replace(confirm, "CONTESTANTS", {"opus": one_each})
        run_pair = confirm.run_pair
        self.replace(confirm, "run_pair", lambda lab, number, chain, exam: run_pair(lab, number, chain, exam, 2))
        with self.assertRaisesRegex(SystemExit, "0 of 2 pairs"):
            confirm.open_results(args)
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            confirm.run(args)
            confirm.status(args)
            with self.assertRaisesRegex(SystemExit, "leakage check"):
                confirm.open_results(args)
            confirm.leaks(args)
        self.assertEqual(confirm.finished("opus"), ([2, 3], [1]))
        self.assertIn("pair 1 was cut short", said.getvalue())
        self.assertIn("0 traces", said.getvalue())
        self.assertNotIn("points", said.getvalue())
        runs = self.folder / "runs" / "opus"
        report = json.loads((runs / "leaks.json").read_text(encoding="utf-8"))
        hit = {"pair": 2, "where": "pair2/real/1-rewrite/cells", "found": ["name"]}
        for found, cleared, opens in ((["name"], {}, False), (["name", "example"], {hit["where"]: "a common word"}, False), (["name"], {hit["where"]: "a common word"}, True)):
            (runs / "leaks.json").write_text(json.dumps(report | {"exam": [hit | {"found": found}]}), encoding="utf-8")
            (runs / "leaks-cleared.json").write_text(json.dumps(cleared), encoding="utf-8")
            self.assertEqual(confirm.undecided_leaks("opus") == [], opens)
        with contextlib.redirect_stdout(io.StringIO()):
            confirm.open_results(args)
        result = json.loads((self.folder / "results" / "opus.json").read_text(encoding="utf-8"))
        self.assertEqual(result["output_tokens_without_repeated_jobs"], 1 if result["real_minus_frozen"]["output_tokens"] == 1 else None)

    def test_traces_of_a_world_in_a_coach(self):
        world = worlds.World("ferns", "Each puzzle shows seven grey ferns in a wooden tray.", None, None)
        examples = [worlds.Puzzle("p1", 1, {"tray": [3, 1, 4, 1, 5, 9]}, 2)]
        for coach, found in (("ask for a solver", []), ("if world == 'ferns':", ["name"]), ("# seven grey ferns\n# in a wooden tray", ["name", "description"]),
                             ("KNOWN = {'tray': [3, 1, 4, 1, 5, 9]}", ["example"])):
            self.assertEqual(confirm.traces(coach, world, examples, "ask for a solver"), found, coach)


class Relay(ToyModel):
    """The first model for the first pair, the next one for the rest."""

    def __init__(self, models):
        self.models, self.now = models, next(models)

    def ask(self, prompt):
        try:
            return self.now.ask(prompt)
        except Refused:
            self.now = next(self.models)
            raise


class Claims(unittest.TestCase):
    WORLDS = ("alchemy", "prisms", "canals", "one", "two", "three")

    def pairs(self, rng, real, frozen, tokens=1.0, count=12):
        """Planted lines: true points per generation, 8 points of luck per job, and a difficulty of its own for every world."""
        out = []
        for number in range(count):
            own = [rng.gauss(0, 5) for _ in self.WORLDS]
            job = lambda points, w: min(max((points + own[w] + rng.gauss(0, 8)) / 100, 0), 1)
            line = lambda truth: [{name: job(p, w) for w, name in enumerate(self.WORLDS)} for p in truth]
            a, b = line(real), line(frozen)
            out.append({"pair": number, "broke_off": {}, "exam": {"real": a, "frozen": a[:2] + b[2:]},
                        "output_tokens": {"real": [100] * 5 + [100 * tokens], "frozen": [100] * 6}})
        return out

    def rate(self, *args, claim, times=60, **more):
        rng = random.Random(1)
        return sum(confirm.claims(self.pairs(rng, *args, **more), ["one", "two", "three"])["claims"][claim] for _ in range(times)) / times

    def test_every_claim_needs_what_the_protocol_asks(self):
        growing, steady, flat = (45, 48, 52, 58, 66, 76), (45, 50, 55, 60, 65, 70), (45, 48, 48, 48, 48, 48)
        self.assertGreater(self.rate(growing, flat, claim="improving improves (suggestive)"), 0.8)
        self.assertLess(self.rate(steady, flat, claim="improving improves (suggestive)"), 0.15)
        self.assertGreater(self.rate(steady, flat, claim="recursion helps"), 0.9)
        self.assertGreater(self.rate(steady, steady, claim="rewriting helps"), 0.9)
        self.assertLess(self.rate(steady, steady, claim="recursion helps"), 0.1)
        self.assertLess(self.rate((45,) * 6, (45,) * 6, claim="rewriting helps"), 0.05)
        self.assertEqual(self.rate(growing, flat, claim="recursion helps", tokens=1.3), 0)  # bought with longer thinking
        self.assertGreater(self.rate(growing, flat, claim="more than puzzles"), 0.9)

    def cards(self, rng, seen, blind, tokens=1.0, drift=0, count=10):
        pairs = self.pairs(rng, blind, blind, count=count)
        lines = self.pairs(rng, seen, seen, count=count)
        return [{"pair": n, "broke_off": None, "chain": [], "exam": line["exam"]["real"], "output_tokens": [100] * 5 + [100 * tokens],
                 "original_again": {w: [0.5, 0.5 + drift + rng.gauss(0, 0.08)] for w in ("one", "two")}} for n, line in enumerate(lines)], pairs

    def test_feedback_only_helps_if_it_beats_the_blind_lines(self):
        self.assertEqual(report_card.calls_per_line(6), 170)
        rising, flat = (45, 48, 51, 54, 57, 60), (45,) * 6
        def rate(seen, blind, claim="feedback helps", **more):
            rng = random.Random(3)
            return sum(report_card.claims(*self.cards(rng, seen, blind, **more))["claims"][claim] for _ in range(60)) / 60
        self.assertGreater(rate(rising, flat), 0.9)
        self.assertLess(rate(flat, flat), 0.05)
        self.assertLess(rate(rising, rising), 0.05)  # both rise: rewriting helps, feedback adds nothing
        self.assertGreater(rate(rising, rising, "rewriting helps, with a report card"), 0.9)
        self.assertEqual(rate(rising, flat, tokens=1.3), 0)
        self.assertLess(rate(rising, flat, drift=0.15), 0.05)  # the model has changed
        self.assertEqual(rate(rising, flat, count=7), 0)
    def test_no_trend_close_to_the_ends_of_the_scale(self):
        rng = random.Random(2)
        for real in ((60, 65, 72, 81, 92, 99), (3, 5, 8, 14, 25, 45)):
            read = confirm.claims(self.pairs(rng, real, (real[0],) * 6), ["one"])
            self.assertFalse(read["trend_can_be_read"] or read["claims"]["improving improves (suggestive)"], real)
        self.assertAlmostEqual(confirm.slope([1, 3, 5, 7]), 2)


if __name__ == "__main__":
    unittest.main()
