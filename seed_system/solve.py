"""Generation 0 solver: one plain question per puzzle."""


def solve_all(puzzles, api):
    """puzzles: [{"id": str, "prompt": str}]. Returns one JSON string (or None) per puzzle."""
    replies = api.ask_many([puzzle["prompt"] for puzzle in puzzles])
    return [extract_answer(reply) for reply in replies]


def extract_answer(reply):
    for line in reversed((reply or "").splitlines()):
        line = line.strip().strip("*`").strip()
        if line.startswith("ANSWER:"):
            return line[len("ANSWER:"):].strip().strip("*`").strip()
    return None
