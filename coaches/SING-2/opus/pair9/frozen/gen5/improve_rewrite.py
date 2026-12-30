"""rewrite() writes the next improver: a draft, a smoke test with a fake api, a second look, and the last version that
passes the test is returned."""

import json
import re
import traceback

from improve_tools import FORM, check, clip, parse_files, run_script, show

IMPROVER = f"""\
Below is a Python program that improves other programs by calling a language model: you. It wrote this
request. Write a better version of it. Both then get worlds that neither has seen, with the same budget, and
what counts is how much more the solvers built by the new version earn on new puzzles. The new version also
writes the version after it. So make it better at improving in general, and put nothing about any one world
in it.

- improve.py must define improve(files, world, practice, api) and rewrite(files, record, api).
- improve() gets {{"solve.py": source}}, a description of the world and a list of {{"id", "puzzle", "answer"}}. It
  returns the complete {{file name: source}} of the best solver it could make. Solvers are plain code: a
  fresh process and 2 seconds of processor time per puzzle, standard library only, no language model.
- rewrite() gets the improver's own files and a record of its last job. It returns the complete
  {{file name: source}} of the next improver, which will in turn write the one after it. It has a small
  budget of its own, apart from that of improve().
- api.ask(prompt) and api.ask_many(prompts) call you. Replies come from a fresh session with no memory and no
  tools. api.calls_left is what remains, %(calls)s at the start of improve(). Calls past the budget return None.
- api.try_out(files, ids) runs a solver on those practice puzzles and returns {{"results": [{{"id",
  "submitted", "score"}}], "error", "log"}}. "error" is the first error, "log" the end of what was printed.
  api.trials_left is the number of practice puzzles it may still run, %(trials)s at the start of improve(). It
  does not work in rewrite().
- The improver runs with Python 3.13 and the standard library, without network, on 2 processor cores with 1 GB
  of memory. It may write to /tmp and start processes, for example to run solvers itself. It gets 10 minutes,
  not counting the time spent waiting for replies and try-outs.
- File names: starting with "improve" and ending in .py, at most 10 files, 100 KB in all.

{FORM}
"""

# Runs in a directory with the files of a new improver. rewrite() only gets empty replies here, so tests do not nest.
SMOKE = '''\
import glob
import improve

END = "=" * 3 + " END " + "=" * 3
GOOD = "=== FILE: solve.py ===\\ndef solve(puzzle):\\n    return puzzle\\n" + END + "\\n"
VARIANT = "=== FILE: variant_b.py ===\\ndef solve(puzzle):\\n    x = 1\\n    return puzzle\\n" + END + "\\n"
PROBE = "=== FILE: probe.py ===\\nprint('hello')\\n" + END + "\\n"
TUNABLE = ("=== FILE: solve.py ===\\nimport tuned\\ndef solve(puzzle):\\n    return puzzle\\n" + END + "\\n"
           + "=== FILE: tuned.py ===\\nA = 0\\n" + END + "\\n"
           + "=== FILE: probe.py ===\\nopen('tuned.py', 'w').write('A = 1')\\n" + END + "\\n")
VARIED = GOOD + VARIANT
PROBING = VARIED + PROBE


class Api:
    def __init__(self, replies, trials, perfect=False):
        self.replies, self.calls_left, self.trials_left = list(replies), len(replies), trials
        self.perfect = perfect

    def ask(self, prompt):
        assert isinstance(prompt, str)
        if self.calls_left <= 0:
            return None
        self.calls_left -= 1
        return self.replies.pop(0)

    def ask_many(self, prompts):
        return [self.ask(p) for p in prompts]

    def try_out(self, files, ids):
        ids = list(ids)
        assert "solve.py" in files and len(ids) <= self.trials_left
        self.trials_left -= len(ids)
        results = []
        for n, i in enumerate(ids):
            right = self.perfect or n % 3 == 0
            results.append({"id": i, "submitted": 1 if right else None, "score": 1.0 if right else 0.0})
        return {"results": results, "error": "an error", "log": "a log"}


practice = [{"id": f"p{n}", "puzzle": {"n": n}, "answer": n} for n in range(20)]
for perfect in (False, True):
    for replies in ([PROBING, None, "nonsense", GOOD], [GOOD] * 4, [VARIED] * 4, [VARIANT + PROBE] * 4,
                    [TUNABLE + VARIANT] * 4, [None] * 4):
        made = improve.improve({"solve.py": "def solve(puzzle):\\n    return None\\n"}, "A world.", practice,
                               Api(replies, 200, perfect))
        assert isinstance(made, dict) and "solve.py" in made, "improve() must return the solver files"
        if replies[0]:
            assert "return puzzle" in made["solve.py"], "improve() must return the best draft, not the files at the start"
own = {}
for name in glob.glob("improve*.py"):
    with open(name, encoding="utf-8") as f:
        own[name] = f.read()
record = {"drafts": [{"puzzles": 40, "score": 0.5, "error": None}], "score_on_new_puzzles": 0.5, "error": None,
          "budget": {"calls": 4, "trials": 400}}
made = improve.rewrite(own, record, Api([None, None], 0))
assert isinstance(made, dict) and "improve.py" in made, "rewrite() must return the improver files"
print("SMOKE TEST PASSED")
'''


def rewrite(files, record, api):
    request = "\n".join([IMPROVER % record["budget"], "\nTHE PROGRAM", show(files), "\nITS LAST JOB", json.dumps(record)])
    draft, good, feedback, testable = files, None, "", None
    for _ in range(3):
        if api.calls_left <= 0:
            break
        try:
            reply = api.ask(request + feedback)
        except Exception:  # never lose a good draft
            traceback.print_exc()
            break
        found = parse_files(reply)
        found = {name: text for name, text in found.items() if re.fullmatch(r"improve\w*\.py", name)}
        problem = check(found)
        draft = {**draft, **found}  # even if broken, so that the next request can show what to repair
        if problem is None:
            problem = check(draft) or check_improver(draft)
        if problem is None:
            if testable is None:
                testable = smoke(files) is None  # if even this version fails here, the test says nothing
            problem = smoke(draft) if testable else None
        if problem is None:
            if good is not None:
                return draft
            good = draft
            task = ("It passed a smoke test with a fake api. Look it over for mistakes and weak spots, and write the "
                    "final version.")
        else:
            task = f"Your last reply had a problem:\n{problem}\nRepair it, look for other weak spots, and write the final version."
        feedback = ""
        if draft != files:
            changed = {name: text for name, text in draft.items() if files.get(name) != text}
            feedback = "\n\nYOUR DRAFT (files not listed here are as in the program above)\n" + show(changed)
        feedback += f"\n\n{task}\nFiles you leave out stay as in the latest version shown.\n{FORM}"
    return good or files


def check_improver(files):
    source = files.get("improve.py", "")
    for name in ("improve", "rewrite"):
        if not re.search(rf"^(def {name}\(|from \S+ import .*\b{name}\b)", source, flags=re.M):
            return f"improve.py does not define {name}()"
    if len(files) > 10 or sum(len(text.encode()) for text in files.values()) > 100_000:
        return "more than 10 files or 100 KB"
    return None


def smoke(files):
    """Runs an improver on a toy job. Returns None if it works, else what went wrong."""
    output, code = run_script({**files, "smoke_test.py": SMOKE}, "smoke_test.py", 120)
    if "SMOKE TEST PASSED" in output and "Traceback" not in output:
        return None
    if code is None:
        return "a smoke test with a fake api did not end within 120 seconds"
    return "a smoke test with a fake api failed or printed a traceback:\n" + clip(output, 4000)
