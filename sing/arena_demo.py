"""Easy public worlds, only for trying the arena out. No contestant is measured on them."""

from types import SimpleNamespace

from .worlds import World

ABOUT = """\
A machine turns a list of whole numbers into another list of whole numbers. A puzzle is the input, a list of {fewest} to 12 numbers from 0 to 99, and the answer is the output list.
An answer earns the share of places that are right, and nothing if the length is wrong."""


def make(number: int) -> SimpleNamespace:
    add, turn = 3 + 2 * number, 1 + number % 3

    def law(numbers):
        turned = numbers[turn:] + numbers[:turn]
        return [(n + add) % 100 if n % 2 else n // 2 for n in turned]

    def ask(numbers):
        if not isinstance(numbers, list) or not 3 <= len(numbers) <= 12 or not all(type(n) is int and 0 <= n <= 99 for n in numbers):
            return {"invalid": "a list of 3 to 12 whole numbers from 0 to 99, please"}
        return law(numbers)

    def generate(rng, level):
        numbers = [rng.randrange(100) for _ in range(rng.randint(3, 4 + level))]
        return numbers, law(numbers)

    def score(answer, submitted):
        return sum(a == s for a, s in zip(answer, submitted)) / len(answer) if isinstance(submitted, list) and len(submitted) == len(answer) else 0.0

    return SimpleNamespace(world=World(f"demo{number}", ABOUT.format(fewest=3), generate, score), ask=ask, law=law)
