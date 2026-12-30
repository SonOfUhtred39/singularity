"""The practice puzzle type: work out a hidden rule that rewrites a list of integers.

A rule is a chain of steps. Some steps are branches: a property of the whole list picks
which of two steps is applied. The solver sees 12 examples and must predict 3 new outputs.

`generate` rejects a puzzle when its examples also fit
- any one- or two-step rule,
- a one-change variation of the true rule that predicts something different,
- another reading of one of its steps (say, which copy of a repeated maximum is dropped) that
  predicts something different, or
- a branch trigger from a wide pool of natural ones that predicts something different.
This makes wrong-but-reasonable answers rare. It does not prove uniqueness over every
possible rule.
"""

from __future__ import annotations

import json
import math
import random
from functools import lru_cache

EXAMPLES, QUESTIONS = 12, 3
SHAPE = {1: (2, 1), 2: (3, 1), 3: (4, 1), 4: (5, 1), 5: (6, 2), 6: (7, 2)}  # level -> (steps, of which branches)
LIMIT = 999


def _dedupe(xs):
    return list(dict.fromkeys(xs))


def _move_max_front(xs):
    i = xs.index(max(xs))
    return [xs[i], *xs[:i], *xs[i + 1:]]


def _move_min_end(xs):
    i = xs.index(min(xs))
    return [*xs[:i], *xs[i + 1:], xs[i]]


def _running(xs, combine):
    out = []
    for x in xs:
        out.append(combine(out[-1], x) if out else x)
    return out


# name -> (function(list, parameter), possible parameters)
OPS = {
    "add": (lambda xs, k: [x + k for x in xs], (-5, -3, -2, 2, 3, 4, 7)),
    "multiply": (lambda xs, k: [x * k for x in xs], (-1, 2, 3)),
    "remainder": (lambda xs, k: [x % k for x in xs], (5, 7, 10)),
    "distance_from": (lambda xs, k: [abs(x - k) for x in xs], (0, 5, 10)),
    "add_position": (lambda xs, k: [x + k * i for i, x in enumerate(xs)], (1, 2, -1)),
    "add_if_even": (lambda xs, k: [x + k if x % 2 == 0 else x for x in xs], (-3, 1, 5)),
    "add_if_odd": (lambda xs, k: [x + k if x % 2 else x for x in xs], (-3, 1, 5)),
    "negate_multiples": (lambda xs, k: [-x if x % k == 0 else x for x in xs], (2, 3, 4)),
    "double_above": (lambda xs, k: [2 * x if x > k else x for x in xs], (5, 10)),
    "add_at_even_places": (lambda xs, k: [x + k * (i % 2 == 0) for i, x in enumerate(xs)], (-4, 3, 6)),
    "add_at_odd_places": (lambda xs, k: [x + k * (i % 2) for i, x in enumerate(xs)], (-4, 3, 6)),
    "reverse": (lambda xs, _: xs[::-1], (None,)),
    "sort": (lambda xs, k: sorted(xs, reverse=k), (False, True)),
    "rotate": (lambda xs, k: xs[k:] + xs[:k], (1, 2, -1)),
    "swap_pairs": (lambda xs, _: [xs[i ^ 1] if i ^ 1 < len(xs) else xs[i] for i in range(len(xs))], (None,)),
    "swap_halves": (lambda xs, _: xs[len(xs) // 2:] + xs[:len(xs) // 2], (None,)),
    "reverse_first": (lambda xs, k: xs[:k][::-1] + xs[k:], (3, 4)),
    "drop_first": (lambda xs, _: xs[1:], (None,)),
    "drop_last": (lambda xs, _: xs[:-1], (None,)),
    "drop_every_third": (lambda xs, _: [x for i, x in enumerate(xs) if i % 3 != 2], (None,)),
    "drop_multiples": (lambda xs, k: [x for x in xs if x % k], (3, 4, 5)),
    "drop_max": (lambda xs, _: [x for x in xs if x != max(xs)], (None,)),
    "dedupe": (lambda xs, _: _dedupe(xs), (None,)),
    "max_to_front": (lambda xs, _: _move_max_front(xs), (None,)),
    "min_to_end": (lambda xs, _: _move_min_end(xs), (None,)),
    "append_sum_mod": (lambda xs, k: [*xs, sum(xs) % k], (7, 10)),
    "append_length": (lambda xs, _: [*xs, len(xs)], (None,)),
    "prepend_range": (lambda xs, _: [max(xs) - min(xs), *xs], (None,)),
    "differences": (lambda xs, _: [b - a for a, b in zip(xs, xs[1:])], (None,)),
    "running_sum": (lambda xs, _: _running(xs, lambda a, b: a + b), (None,)),
    "running_max": (lambda xs, _: _running(xs, max), (None,)),
    "add_next": (lambda xs, _: [x + xs[(i + 1) % len(xs)] for i, x in enumerate(xs)], (None,)),
    "subtract_min": (lambda xs, _: [x - min(xs) for x in xs], (None,)),
    "subtract_first": (lambda xs, _: [x - xs[0] for x in xs], (None,)),
}



def _without(xs, i):
    return [*xs[:i], *xs[i + 1:]]


def _last(xs, x):
    return len(xs) - 1 - xs[::-1].index(x)


# Other fair readings of a step. They differ from it only in corner cases: ties, repeats, short
# lists, odd lengths, negative remainders. Never used to make a puzzle, only to reject one whose
# questions reach a corner that its examples do not show.
READINGS = {
    "drop_max": (lambda xs, _: _without(xs, xs.index(max(xs))), lambda xs, _: _without(xs, _last(xs, max(xs)))),
    "max_to_front": (lambda xs, _: [max(xs), *_without(xs, _last(xs, max(xs)))],
                     lambda xs, _: sorted(xs, key=lambda x: x != max(xs))),
    "min_to_end": (lambda xs, _: [*_without(xs, _last(xs, min(xs))), min(xs)],
                   lambda xs, _: sorted(xs, key=lambda x: x == min(xs))),
    "dedupe": (lambda xs, _: _dedupe(xs[::-1])[::-1],
               lambda xs, _: [x for i, x in enumerate(xs) if i == 0 or x != xs[i - 1]],
               lambda xs, _: [x for x in xs if xs.count(x) == 1]),
    "swap_halves": (lambda xs, _: xs[(len(xs) + 1) // 2:] + xs[:(len(xs) + 1) // 2],
                    lambda xs, _: xs[(len(xs) + 1) // 2:] + xs[len(xs) // 2:(len(xs) + 1) // 2] + xs[:len(xs) // 2]),
    "swap_pairs": (lambda xs, _: OPS["swap_pairs"][0](xs[::-1], None)[::-1],),
    "reverse_first": (lambda xs, k: xs[:k][::-1] + xs[k:] if len(xs) >= k else xs,),
    "double_above": (lambda xs, k: [2 * x if x >= k else x for x in xs],),
    "remainder": (lambda xs, k: [int(math.fmod(x, k)) for x in xs],),
    "append_sum_mod": (lambda xs, k: [*xs, int(math.fmod(sum(xs), k))],),
    "drop_multiples": (lambda xs, k: [x for x in xs if x % k or x == 0],),
}

CONDITIONS = {
    "sum_even": lambda xs: sum(xs) % 2 == 0,
    "first_above_last": lambda xs: xs[0] > xs[-1],
    "length_even": lambda xs: len(xs) % 2 == 0,
    "max_even": lambda xs: max(xs) % 2 == 0,
    "has_multiple_of_5": lambda xs: any(x % 5 == 0 for x in xs),
}


def traits(xs) -> list[int]:
    """Numbers a careful solver might compare with a cut-off, or test for divisibility, to explain a branch."""
    ordered, size = sorted(xs), len(xs)
    top, bottom = xs.index(ordered[-1]), xs.index(ordered[0])
    return [
        size, sum(xs), ordered[-1], ordered[0], ordered[-1] - ordered[0], ordered[size // 2],
        xs[0], xs[1], xs[2] if size > 2 else 0, xs[-2], xs[-1], xs[0] + xs[-1], xs[0] - xs[-1], xs[0] - xs[1], xs[-1] - xs[-2],
        xs[1] - xs[-1], xs[1] - xs[-2], xs[0] - xs[-2],
        abs(xs[0]), abs(xs[-1]), max(map(abs, xs)), min(map(abs, xs)),
        top, bottom, top - bottom, 2 * top - size, 2 * bottom - size,
        len(set(xs)), size - len(set(xs)), sum(b > a for a, b in zip(xs, xs[1:])),
        sum(x % 2 for x in xs), 2 * sum(x % 2 for x in xs) - size,
        *(sum(x % k == 0 for x in xs) for k in range(2, 11)),
        *(sum(x % k == 0 and x != 0 for x in xs) for k in range(2, 11)),
        *(sum(x > t for x in xs) for t in (-5, -1, 0, 1, 5, 10, 15)),
    ]


def _rival_trigger(truth, lists) -> bool:
    """Whether some natural trigger sorts the examples like the true one but a question differently.

    `truth` says which way each example goes. `lists` holds the examples and then the questions,
    and `truth` covers both.
    """
    shown = len(lists) - QUESTIONS
    for values in zip(*map(traits, lists)):
        yes = [v for v, t in zip(values[:shown], truth) if t]
        no = [v for v, t in zip(values[:shown], truth) if not t]
        for high, low, high_side in ((yes, no, True), (no, yes, False)):
            # Any cut-off in the gap between the two groups fits the examples.
            if min(high) > max(low) and any(
                    v < min(high) if t == high_side else v > max(low)
                    for v, t in zip(values[shown:], truth[shown:])):
                return True
    flipped = [not t for t in truth]
    guesses = [[v % k == r for v in values]
               for values in zip(*map(traits, lists)) for k in (2, 3, 4, 5) for r in range(k)]
    guesses += [[v in xs for xs in lists] for v in sorted({v for xs in lists for v in xs})]
    return any(guess[:shown] == side[:shown] and guess[shown:] != side[shown:]
               for guess in guesses for side in (truth, flipped))


@lru_cache(maxsize=1)
def simple_steps() -> tuple:
    return tuple((name, k) for name, (_, ks) in OPS.items() for k in ks)


def apply_step(step, xs):
    if step[0] == "if":
        _, condition, yes, no = step
        step = yes if CONDITIONS[condition](xs) else no
    name, k, *reading = step
    return (READINGS[name][reading[0]] if reading else OPS[name][0])(xs, k)


def apply_rule(rule, xs):
    """The output, or None when the rule leaves too little or too much to work with."""
    for step in rule:
        if len(xs) < 2:
            return None
        xs = apply_step(step, xs)
    if len(xs) < 2 or any(abs(x) > LIMIT for x in xs):
        return None
    return xs


def _random_input(rng):
    return [rng.randint(-9, 20) for _ in range(rng.randint(5, 8))]


def _random_rule(rng, level):
    steps, branches = SHAPE[level]
    rule = [rng.choice(simple_steps()) for _ in range(steps)]
    for place in rng.sample(range(steps), branches):
        yes, no = rng.sample(simple_steps(), 2)
        rule[place] = ("if", rng.choice(sorted(CONDITIONS)), yes, no)
    return tuple(rule)


def _fits(rule, pairs):
    return all(apply_rule(rule, xs) == ys for xs, ys in pairs)


def _variations(rule):
    """Every rule that differs from this one in a single step, branch arm or condition."""
    for i, step in enumerate(rule):
        before, after = rule[:i], rule[i + 1:]
        yield before + after
        for other in simple_steps():
            yield (*before, other, *after)
            if step[0] == "if":
                yield (*before, ("if", step[1], other, step[3]), *after)
                yield (*before, ("if", step[1], step[2], other), *after)
        if step[0] == "if":
            for condition in CONDITIONS:
                yield (*before, ("if", condition, step[2], step[3]), *after)


def _other_readings(rule):
    """The same rule with one step read another way."""
    for i, step in enumerate(rule):
        before, after = rule[:i], rule[i + 1:]
        if step[0] == "if":
            for arm in (2, 3):
                name, k = step[arm]
                for r in range(len(READINGS.get(name, ()))):
                    yield (*before, (*step[:arm], (name, k, r), *step[arm + 1:]), *after)
        else:
            for r in range(len(READINGS.get(step[0], ()))):
                yield (*before, (*step, r), *after)


def _branches_are_fair(rule, example_inputs, question_inputs):
    """Each side is used by at least three examples, and the examples pin down the trigger.

    A rival trigger may look at the original list or at the list the branch sees.
    """
    shown = len(example_inputs)
    originals = example_inputs + question_inputs
    seen = list(originals)
    for step in rule:
        if step[0] == "if":
            taken = [CONDITIONS[step[1]](xs) for xs in seen]
            if min(taken[:shown].count(True), taken[:shown].count(False)) < 3:
                return False
            if _rival_trigger(taken, originals) or _rival_trigger(taken, seen):
                return False
        seen = [apply_step(step, xs) for xs in seen]
    return True


def _acceptable(rule, level, examples, questions):
    outputs = [ys for _, ys in examples + questions]
    if any(ys is None for ys in outputs):
        return False
    if len({json.dumps(ys) for ys in outputs}) < len(outputs):
        return False
    if any(xs == ys for xs, ys in examples + questions):
        return False
    if not _branches_are_fair(rule, [xs for xs, _ in examples], [xs for xs, _ in questions]):
        return False
    # Every step has to matter, or the puzzle is easier than its level says.
    if any(_fits(rule[:i] + rule[i + 1:], examples) for i in range(len(rule))):
        return False
    for other in (*_other_readings(rule), *_variations(rule)):
        if _fits(other, examples) and not _fits(other, questions):
            return False
    first_in, first_out = examples[0]
    for one in simple_steps():
        if _fits((one,), examples):
            return False
        middle = apply_step(one, first_in)
        if len(middle) < 2:
            continue
        for two in simple_steps():
            if apply_step(two, middle) == first_out and _fits((one, two), examples):
                return False
    return True


def generate(rng: random.Random, level: int) -> tuple[str, object]:
    while True:
        rule = _random_rule(rng, level)
        inputs = [_random_input(rng) for _ in range(EXAMPLES + QUESTIONS)]
        pairs = [(xs, apply_rule(rule, xs)) for xs in inputs]
        examples, questions = pairs[:EXAMPLES], pairs[EXAMPLES:]
        if _acceptable(rule, level, examples, questions):
            break
    shown = "\n".join(f"{json.dumps(xs)} -> {json.dumps(ys)}" for xs, ys in examples)
    asked = "\n".join(json.dumps(xs) for xs, _ in questions)
    prompt = (
        "A hidden rule turns one list of integers into another. The rule is a fixed procedure of "
        "several steps and may treat lists differently depending on their contents. "
        "It is the same for every line below.\n\n"
        f"Examples:\n{shown}\n\n"
        f"Apply the same rule to each of these {QUESTIONS} lists:\n{asked}\n\n"
        f"Finish with one last line holding a JSON list of the {QUESTIONS} output lists, in order:\n"
        "ANSWER: [[...], [...], [...]]"
    )
    return prompt, [ys for _, ys in questions]


TYPES = {"hidden_rule": generate}
