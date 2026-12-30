import json
import random
import re
import unittest

from harness import exam, rules


class HiddenRules(unittest.TestCase):
    def test_same_seed_same_puzzle(self):
        for level in rules.SHAPE:
            self.assertEqual(rules.generate(random.Random("x"), level), rules.generate(random.Random("x"), level))

    def test_prompt_shape_and_no_answer_in_prompt(self):
        for level in rules.SHAPE:
            for seed in range(6):
                prompt, answer = rules.generate(random.Random(f"{level}-{seed}"), level)
                self.assertEqual(len(answer), rules.QUESTIONS)
                self.assertEqual(len(re.findall(r"^\[.*\] -> \[.*\]$", prompt, flags=re.M)), rules.EXAMPLES)
                asked = prompt.split("lists:\n")[1]
                for output in answer:
                    self.assertNotIn(json.dumps(output), asked)

    def test_answers_differ_between_puzzles(self):
        answers = [json.dumps(rules.generate(random.Random(s), 3)[1]) for s in range(20)]
        self.assertEqual(len(set(answers)), 20)

    def test_ambiguous_trigger_is_rejected(self):
        """From the first calibration: "contains 2" fit every example as well as the true trigger."""
        rule = (("negate_multiples", 2), ("multiply", 3), ("add_next", None),
                ("if", "has_multiple_of_5", ("add_at_odd_places", -4), ("add_if_odd", 5)))
        examples = [[-7, 12, 2, 0, -6, 18, 4], [15, 19, 11, -2, -7, 19], [-2, 3, 13, 6, 8, -1], [-2, 10, 4, 2, 5],
                    [6, 4, -1, 13, -6], [-9, -8, 19, 15, 2, 15, -8], [3, 15, 5, 13, 3, 13, 15], [18, -3, 16, 6, 11]]
        questions = [[4, 1, 20, 8, 3, 1], [19, 9, -9, 5, 13, 16, -4, 7], [-4, 17, -3, 14, 7]]
        self.assertFalse(rules._branches_are_fair(rule, examples, questions))
        self.assertTrue(rules._branches_are_fair(rule[:3], examples, questions))

    def test_odd_count_trigger_is_rejected(self):
        """From the third calibration: "at least 4 odd numbers" also fit, and a contestant was marked wrong for it."""
        rule = (("multiply", -1), ("if", "max_even", ("differences", None), ("add_at_odd_places", -4)))
        examples = [[7, 2, 4, 3, 2, -8], [-8, 17, -8, -4, -6, 2, 8], [-5, 16, 2, -8, 14, 10, 4, 4], [18, -8, -7, 14, 0, 8],
                    [-1, 4, 17, -4, 19, -7, 6], [2, 17, 7, -2, 18, 19, 4], [-2, 1, 5, 11, 14], [1, -4, 6, 2, -1],
                    [10, 13, -1, -7, 11, 18], [17, 10, 19, -2, 4, 13], [20, 6, -6, -5, 10], [1, 18, 17, 17, 1]]
        questions = [[15, 3, 3, 1, 2, 6, -3, -9], [-1, 9, -3, 2, -2], [5, -9, 8, -9, 0, -7, 19]]
        self.assertFalse(rules._branches_are_fair(rule, examples, questions))

    def test_corner_case_the_examples_never_show_is_rejected(self):
        """From pilot 1: 18 appears twice in a question, but no example repeats its maximum."""
        rule = (("drop_max", None), ("if", "has_multiple_of_5", ("add_next", None), ("dedupe", None)), ("sort", True))
        inputs = [[14, 11, 7, 17, 13, 10], [13, 11, 2, -6, 17, -3, -9], [20, 7, 13, 4, -7], [20, 14, 15, 16, -7, -6, 18, 17],
                  [4, 9, 7, 11, 15], [-8, 7, 8, 11, 12, 0, 3], [15, -5, 1, -7, 17, -5], [-2, -1, 15, -2, -6, -9, 12, 11],
                  [17, 18, 12, -9, 3], [4, 3, 12, 13, 16, -1, 15], [5, 12, 12, 5, 13], [9, -1, 6, 4, 20, 19, 15, 18]]
        pairs = lambda lists: [(xs, rules.apply_rule(rule, xs)) for xs in lists]
        fair = pairs([[10, -4, -9, 8, 6], [-3, 8, -8, -1, -9, 9], [2, -9, 18, -6, 8, 9, 17]])
        unfair = pairs([[10, -4, -9, 8, 6], [-3, 8, -8, -1, -9, 9], [2, -9, 18, -6, 8, 18, 9, 17]])
        fits = lambda other, some: all(rules.apply_rule(other, xs) == ys for xs, ys in some)
        rivals = [r for r in rules._other_readings(rule) if fits(r, pairs(inputs))]
        self.assertTrue(rivals)
        self.assertTrue(all(fits(r, fair) for r in rivals))
        self.assertFalse(rules._acceptable(rule, 2, pairs(inputs), unfair))

    def test_known_steps(self):
        self.assertEqual(rules.apply_rule((("running_sum", None), ("reverse", None)), [1, 2, 3]), [6, 3, 1])
        branch = ("if", "sum_even", ("reverse", None), ("add", 2))
        self.assertEqual(rules.apply_rule((branch,), [1, 2, 3]), [3, 2, 1])
        self.assertEqual(rules.apply_rule((branch,), [1, 2, 4]), [3, 4, 6])
        self.assertEqual(rules.apply_rule((("swap_pairs", None),), [1, 2, 3]), [2, 1, 3])


class Grading(unittest.TestCase):
    puzzle = exam.Puzzle("p", "t", 1, "", [[1, 2], [3]])

    def test_exact_answers_only(self):
        self.assertEqual(exam.points(self.puzzle, "[[1,2],[3]]"), 3)
        for wrong in ("[[1,2],[4]]", "[[1.0,2],[3]]", "[[true,2],[3]]", "", "nonsense", None, 7, [[1, 2], [3]], "[" * 100_000):
            self.assertEqual(exam.points(self.puzzle, wrong), 0, wrong)

    def test_practice_type_earns_a_point_per_list(self):
        puzzle = exam.Puzzle("p", "hidden_rule", 1, "", [[1, 2], [3], [4]])
        for submitted, earned in (("[[1,2],[3],[4]]", 3), ("[[1,2],[9],[4]]", 2), ("[[3],[1,2],[4]]", 1),
                                  ("[[1,2],[3]]", 0), ("[[1,2],[3],[4],[5]]", 0), ("[[1,2.0],[3.0],[true]]", 0), ("{}", 0)):
            self.assertEqual(exam.points(puzzle, submitted), earned, submitted)

    def test_statistics(self):
        low, high = exam.interval([3, 0] * 20)
        self.assertAlmostEqual(low, 0.343, places=3)
        self.assertAlmostEqual(high, 0.657, places=3)
        self.assertEqual(exam.paired_p_value([3, 0], [3, 0]), 1.0)
        self.assertAlmostEqual(exam.paired_p_value([0] * 6, [3] * 6), 2 / 64)
        self.assertAlmostEqual(exam.paired_p_value([0, 0, 1], [1, 2, 0]), 6 / 8)  # +1 +2 -1: only |total| 0 is smaller

    def test_sets_are_balanced_and_reproducible(self):
        one = exam.make_set("s", "seed", rules.TYPES, [1, 2], 6)
        self.assertEqual(one, exam.make_set("s", "seed", rules.TYPES, [1, 2], 6))
        self.assertEqual([p.level for p in one], [1, 2, 1, 2, 1, 2])
        self.assertNotEqual(one[0].prompt, exam.make_set("s", "other", rules.TYPES, [1, 2], 6)[0].prompt)


if __name__ == "__main__":
    unittest.main()
