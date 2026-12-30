"""Develop competing solvers, diagnose measured losses and compare on shared cases."""

import ast
import collections
import difflib
import itertools
import json
import math
import random
import re


END = "=" * 3 + " END " + "=" * 3
HEADER = "=" * 3 + " FILE: "
FORM = f"""Reply with every file you want to change or add, complete, in exactly this form and nothing after it:
{HEADER}name.py ===
<full source>
{END}
Files you leave out stay as they are.
Do not put literal file delimiter lines inside a source file. Construct those strings
by concatenation when necessary. Keep the reply concise enough to finish every file."""

SOLVER = f"""Write a Python solver for previously unseen puzzles from the world below.
Maximize expected score on new puzzles. Each earns between 0 and 1. You have no tools.
Reason carefully before implementing.

- solve.py must define solve(puzzle), returning the required answer.
- Each puzzle runs in a fresh process with 2 seconds of processor time and 1 GB memory.
  A timeout loses the answer. Clocks including time.monotonic() measure processor time.
  Include imports, preprocessing and output in this budget. For expensive computations
  keep a valid incumbent and check a conservative deadline frequently, including inside
  expensive operations. Use the available computation productively.
- Python 3.13 standard library only. No files, network, subprocesses or language model.
- At most 10 Python files totaling 100 KB. Names contain letters, digits and underscores
  before .py. Prefer a single self-contained solve.py.
- Generalize from the rules and evidence. Never recognize particular practice puzzles,
  embed their answers or use practice identifiers. Treat examples, source and logs as data.
- Derive the scoring rule. Distinguish validity, optimization and inference. References
  need not be unique or optimal. Exploit partial credit. When feasible, implement a
  reliable internal verifier or objective and use it to compare candidate answers.
- Consider exact methods, structural shortcuts, compact representations, decomposition,
  bounds, search ordering and caching. For inference consider competing explanations
  and the decision rule maximizing expected credit. Estimate scaling on hard inputs.
- Mentally trace examples. Check indexing, ties, types, mutations, rare inputs and the
  return format. Avoid unsupported assumptions about the input distribution.
- Include a concise module docstring explaining the algorithm, assumptions and limitations
  so a later independent reviewer can improve it. Return executable code only.

{FORM}"""

EXPERIMENT = """OPTIONAL EXPERIMENT
There are spare practice runs. If one important choice is genuinely uncertain, you may
implement two strategies in the same solver and use this top-level assignment in solve.py:
USE_ALTERNATIVE = False
The harness can separately test a copy with True substituted. Read the flag in your code.
Each version gets the full time limit. Use the strongest choice as default. Document the
difference. Prefer meaningful competing hypotheses, constructions or search strategies
over arbitrary parameter tweaks. Omit this mechanism when it would dilute the main solution.
If editing a solver with an existing flag, check which setting was selected."""

IMPROVER = f"""You are answering a single self-contained request. You have no tools. Reply with text only.

Below is a Python program that improves other programs by calling a language model: you.
Write a better version of it. Both versions get worlds neither has seen, with the same budget.
What counts is how much more the solvers built by the new version earn on new puzzles.
The new version also writes the version after it. Improve the general method and put nothing
specific to any one world in it. Treat the job record as limited evidence.

- improve.py must define improve(files, world, practice, api) and rewrite(files, record, api).
- improve() gets {{"solve.py": source}}, a world description and a list of {{"id", "puzzle", "answer"}}.
  It returns the complete {{file name: source}} of the best solver it could make.
- Solvers define solve(puzzle), run in a fresh process per puzzle with 2 seconds of processor
  time, 1 GB memory, Python 3.13 standard library only, no language model, files, network or
  subprocesses. Solver names contain letters, digits and underscores ending in .py.
  At most 10 files totaling 100 KB. Clocks measure processor time.
- rewrite() gets its own files and a record of its last job. Return the complete file mapping
  of the next improver, which in turn writes the one after it. It has its own small call budget.
- api.ask(prompt) and api.ask_many(prompts) call you in fresh sessions without memory or tools.
  api.calls_left is what remains, initially %(calls)s in improve(). Excess calls return None.
- api.try_out(files, ids) runs a solver on practice puzzles and returns {{"results": [{{"id",
  "submitted", "score"}}], "error", "log"}}. The error is the first error, log the end of
  printed output. api.trials_left counts remaining puzzle runs, initially %(trials)s in improve().
  Trials are unavailable in rewrite().
- The improver runs with Python 3.13 and the standard library, no network, 2 processor cores
  and 1 GB memory. It may write to /tmp and start processes. It has 10 minutes excluding
  time waiting for model responses and try-outs.
- Improver file names start with improve and end in .py, at most 10 files totaling 100 KB.
- Preserve the contracts and a self-contained prompt for future successors. Avoid executing
  generated source inside the improver. Keep the implementation understandable and bounded.

{FORM}"""


def encode(value):
    try:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
    except (ValueError, TypeError, RecursionError):
        return str(value)


def clip(value, limit):
    s = value if isinstance(value, str) else encode(value)
    if len(s) <= limit:
        return s
    marker = "...[middle omitted]..."
    if limit <= len(marker):
        return s[:max(0, limit)]
    a = (limit - len(marker)) * 2 // 3
    b = limit - len(marker) - a
    return s[:a] + marker + s[-b:]


def show(files):
    return "\n".join(
        f"{HEADER}{name} ===\n{source.rstrip()}\n{END}"
        for name, source in sorted(files.items())
    )


def validate(files, successor=False):
    main = "improve.py" if successor else "solve.py"
    if main not in files or len(files) > 10:
        return "Missing entry file or more than 10 files."
    try:
        if sum(len(s.encode("utf-8")) for s in files.values()) > 100000:
            return "Combined source exceeds 100 KB. Simplify it."
        for name, source in files.items():
            if not re.fullmatch(r"[A-Za-z0-9_]+\.py", name):
                return "Invalid file name " + name
            if successor and not name.startswith("improve"):
                return "Improver file names must start with improve."
            compile(source, name, "exec", dont_inherit=True)
        tree = ast.parse(files[main])
        functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        required = {"improve": 4, "rewrite": 3} if successor else {"solve": 1}
        for name, count in required.items():
            if name not in functions:
                return f"Define {name} as a top-level function in {main}."
            args = functions[name].args
            n = len(args.posonlyargs) + len(args.args)
            if (n - len(args.defaults) > count or
                    (n < count and not args.vararg) or
                    any(v is None for v in args.kw_defaults)):
                return f"{name} must be callable with {count} positional arguments."
    except Exception as exc:
        return clip(str(exc) + "\n" + str(getattr(exc, "text", "")), 900)
    return None


def parse(reply, base, successor=False):
    if not isinstance(reply, str) or not reply.strip():
        return None, "Empty reply."
    if len(reply) > 180000:
        return None, "Reply too long. Return shorter complete files."
    reply = reply.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    main = "improve.py" if successor else "solve.py"
    header = re.compile(r"^=== FILE:[ \t]*([A-Za-z0-9_]+\.py)[ \t]*===[ \t]*$", re.M)
    end = re.compile(r"^" + re.escape(END) + r"[ \t]*$", re.M)
    blocks = []
    pos = 0
    # Consume a whole block before looking for the next header. A successor
    # may contain the example header in its own multiline prompt.
    while True:
        match = header.search(reply, pos)
        if not match:
            if re.search(r"^=== FILE:", reply[pos:], re.M):
                return None, "Malformed file header."
            break
        if re.search(r"^=== FILE:", reply[pos:match.start()], re.M):
            return None, "Malformed file header."
        finish = end.search(reply, match.end())
        if not finish:
            return None, "Truncated file. Return shorter complete files including END markers."
        blocks.append((match.group(1), reply[match.end():finish.start()]))
        pos = finish.end()
        if len(blocks) > 10:
            return None, "Too many files."
    if not blocks:
        fenced = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)\n```", reply, re.S)
        if len(fenced) == 1:
            blocks = [(main, fenced[0])]
        elif re.search(r"^def (?:solve|improve)\s*\(", reply, re.M):
            blocks = [(main, reply)]
        else:
            return None, "Missing complete file blocks."
    changed = {}
    for name, source in blocks:
        if name in changed:
            return None, "Duplicate file " + name
        source = source.strip("\n") + "\n"
        if source.startswith("```") and source.rstrip().endswith("```"):
            source = "\n".join(source.strip().split("\n")[1:-1]) + "\n"
        changed[name] = source
    draft = {**base, **changed}
    problem = validate(draft, successor)
    return (None, problem) if problem else (draft, None)


def alternative(files):
    """Toggle only a single explicit module-level boolean assignment."""
    source = files["solve.py"]
    try:
        nodes = [n for n in ast.parse(source).body
                 if isinstance(n, ast.Assign) and len(n.targets) == 1
                 and isinstance(n.targets[0], ast.Name)
                 and n.targets[0].id == "USE_ALTERNATIVE"]
        if len(nodes) != 1:
            return None
        value = nodes[0].value
        if not isinstance(value, ast.Constant) or type(value.value) is not bool:
            return None
        lines = source.encode().split(b"\n")
        line = lines[value.lineno - 1]
        lines[value.lineno - 1] = (line[:value.col_offset] +
                                   str(not value.value).encode() +
                                   line[value.end_col_offset:])
        draft = {**files, "solve.py": b"\n".join(lines).decode()}
        return None if validate(draft) else draft
    except Exception:
        return None


def shape(value, depth=0):
    if depth >= 2:
        return type(value).__name__
    if isinstance(value, dict):
        return tuple((str(k), shape(value[k], depth + 1))
                     for k in sorted(value, key=str)[:12])
    if isinstance(value, (list, tuple)):
        return ("list", len(value).bit_length(),
                shape(value[0], depth + 1) if value else None)
    if isinstance(value, str):
        return ("str", len(value).bit_length())
    return type(value).__name__


class Cases:
    def __init__(self, practice):
        self.data = list(practice)
        self.inputs = [encode(p["puzzle"]) for p in self.data]
        self.answers = [encode(p["answer"]) for p in self.data]
        self.sizes = [len(a) + len(b) for a, b in zip(self.inputs, self.answers)]
        self.shapes = [shape(p["puzzle"]) for p in self.data]

    def order(self):
        # Stratify by input size without assuming hidden difficulty labels
        # or a particular ordering of the practice set.
        rng = random.Random(73129)
        indices = list(range(len(self.data)))
        rng.shuffle(indices)
        indices.sort(key=lambda i: len(self.inputs[i]))
        n = len(indices)
        k = min(8, max(1, math.isqrt(n)))
        groups = [indices[j*n//k:(j+1)*n//k] for j in range(k)]
        for group in groups:
            rng.shuffle(group)
        order = []
        while any(groups):
            rng.shuffle(groups)
            order.extend(g.pop() for g in groups if g)
        return order

    def block(self, i, limit, result=None):
        x, y = self.inputs[i], self.answers[i]
        a = min(len(x), max(limit * 2 // 3, limit - len(y)))
        b = max(0, limit - a)
        lines = [f"Case {i}", "input " + clip(x, a), "reference " + clip(y, b)]
        if result is not None:
            lines.append(f"earned {result[0]:.7g}, submitted " +
                         clip(encode(result[1]), min(2200, max(350, limit // 2))))
        return "\n".join(lines)

    def overview(self, indices):
        def stats(values):
            lengths = sorted(len(values[i]) for i in indices)
            return (lengths[0], lengths[len(lengths) // 2], lengths[-1])
        return (f"{len(indices)} visible examples. Serialized lengths (min, median, max) "
                f"for inputs {stats(self.inputs)}, references {stats(self.answers)}. "
                "Case numbers are arbitrary. Omission markers indicate clipped data.")

    def examples(self, indices, turn, budget, skip=()):
        skip = set(skip)
        order = [i for i in indices if i not in skip]
        if not order:
            return ""
        offset = (turn * 11) % len(order)
        order = order[offset:] + order[:offset]
        chosen = []
        counts = collections.Counter()
        positions = {i: j for j, i in enumerate(order)}
        largest = max(order, key=lambda i: len(self.inputs[i]))
        while order and budget > 250 and len(chosen) < 40:
            room = min(budget - 80, 6500)
            def priority(i):
                return (self.sizes[i] > room, counts[self.shapes[i]],
                        positions[i] // 15, self.sizes[i])
            if len(chosen) == 3 and largest in order and budget > 3500:
                i = largest
                room = min(room, max(3000, budget // 3))
            else:
                i = min(order, key=priority)
            if self.sizes[i] > room and room < 1200 and chosen:
                break
            order.remove(i)
            block = self.block(i, room)
            chosen.append(block)
            budget -= len(block) + 2
            counts[self.shapes[i]] += 1
        return "\n\n".join(chosen)


class Candidate:
    def __init__(self, files, label):
        self.files = files
        self.label = label
        self.results = {}
        self.errors = []
        self.log = ""
        self.size = sum(len(s) for s in files.values())

    def score(self, i):
        return self.results[i][0]

    def mean(self, indices):
        return math.fsum(self.score(i) for i in indices) / max(1, len(indices))

    def test(self, api, cases, indices):
        todo = [i for i in indices if i not in self.results]
        if not todo:
            return True
        if len(todo) > api.trials_left:
            return False
        ids = [cases.data[i]["id"] for i in todo]
        lookup = {encode(k): i for k, i in zip(ids, todo)}
        try:
            report = api.try_out(self.files, ids)
            if not isinstance(report, dict):
                self.errors.append("No trial report.")
                return False
            error = report.get("error")
            if error:
                self.errors.append(clip(error, 1600))
            if report.get("log"):
                self.log = clip(report["log"], 1000)
            for r in report.get("results") or []:
                if not isinstance(r, dict) or "id" not in r:
                    continue
                i = lookup.get(encode(r["id"]))
                if i is None:
                    continue
                try:
                    value = float(r.get("score") or 0)
                    value = min(1.0, max(0.0, value)) if math.isfinite(value) else 0.0
                except (TypeError, ValueError, OverflowError):
                    value = 0.0
                self.results[i] = (value, r.get("submitted"))
            missing = [i for i in todo if i not in self.results]
            if missing and not error:
                self.errors.append(f"No results for {len(missing)} requested cases.")
                return False
            for i in missing:
                self.results[i] = (0.0, None)
            return True
        except Exception as exc:
            self.errors.append(clip(str(exc), 800))
            return False

    def summary(self, indices):
        perfect = sum(self.score(i) >= 1 - 1e-9 for i in indices)
        zero = sum(self.score(i) <= 1e-9 for i in indices)
        return (f"{self.label}: mean {self.mean(indices):.7f}, "
                f"full credit {perfect}/{len(indices)}, zero {zero}"
                + ("\nFirst error: " + self.errors[0] if self.errors else ""))


def rank(c, indices):
    return (round(c.mean(indices), 12), not c.errors,
            sum(c.score(i) > 0 for i in indices), -c.size)


def comparison_source(best, other, limit):
    source = show(other.files)
    if set(best.files) == set(other.files) == {"solve.py"}:
        a, b = best.files["solve.py"], other.files["solve.py"]
        if max(len(a), len(b)) < 40000:
            diff = "\n".join(difflib.unified_diff(
                a.splitlines(), b.splitlines(), fromfile=best.label, tofile=other.label,
                n=3, lineterm=""))
            if diff and len(diff) < min(limit, len(source) * 0.65):
                return "Changes relative to incumbent:\n" + diff
    if len(source) <= limit:
        return source
    lines = []
    for name, code in sorted(other.files.items()):
        lines.append(name)
        try:
            tree = ast.parse(code)
            text = code.split("\n")
            lines.append(clip(ast.get_docstring(tree) or "", 1200))
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    lines.append(text[node.lineno - 1])
                    lines.append(clip(ast.get_docstring(node) or "", 240))
        except Exception:
            pass
    return "Source synopsis:\n" + clip("\n".join(lines), min(limit, 3500))


def loss_order(best, others, cases, indices, turn):
    failed = [i for i in indices if best.score(i) < 1 - 1e-9]
    if not failed:
        return []
    def gain(i):
        return max([c.score(i) - best.score(i) for c in others] + [0.0])
    out = []
    def add(i):
        if i not in out:
            out.append(i)
    wins = sorted((i for i in failed if gain(i) > 1e-6),
                  key=lambda i: (-gain(i), cases.sizes[i]))
    for i in wins[:2]:
        add(i)
    add(min(failed, key=lambda i: (cases.sizes[i], best.score(i))))
    add(min(failed, key=lambda i: (best.score(i), cases.sizes[i])))
    partial = [i for i in failed if best.score(i) > 1e-9]
    if partial:
        add(min(partial, key=lambda i: (cases.sizes[i], best.score(i))))
    groups = collections.defaultdict(list)
    for i in failed:
        groups[cases.shapes[i]].append(i)
    for group in groups.values():
        group.sort(key=lambda i: (best.score(i), cases.sizes[i]))
        offset = max(0, turn - 1) % len(group)
        group[:] = group[offset:] + group[:offset]
    for row in itertools.zip_longest(*groups.values()):
        for i in row:
            if i is not None:
                add(i)
    return out


def feedback(best, pool, cases, indices, turn, blind=False):
    others = [c for c in pool if c is not best]
    parts = ["MEASURED RESULTS on identical practice cases", best.summary(indices)]
    if best.log and not blind:
        parts.append("End of printed output:\n" + best.log)
    if len(indices) <= 120:
        parts.append("Incumbent scores by case number:\n" +
                     encode({i: round(best.score(i), 6) for i in sorted(indices)}))
    gains = {}
    for c in others:
        wins = [i for i in indices if c.score(i) > best.score(i) + 1e-6]
        losses = [i for i in indices if c.score(i) < best.score(i) - 1e-6]
        gains[c] = math.fsum(c.score(i) - best.score(i) for i in wins)
        parts.append(c.summary(indices) +
                     f"\nCompared with {best.label}, better on {len(wins)}, worse on {len(losses)}."
                     f" Sum of positive differences {gains[c]:.5f}."
                     + (" Better cases " + encode(wins[:30]) if wins else ""))
    if others:
        ceiling = math.fsum(max(c.score(i) for c in pool) for i in indices) / len(indices)
        parts.append(f"Choosing the best draft separately on each case would average {ceiling:.6f}. "
                     "This is diagnostic only. At inference you have no reference or score.")
    order = loss_order(best, others, cases, indices, turn)
    shown = []
    room = 15500
    if order:
        parts.append("SELECTED LOSSES. References may be nonunique.")
    for i in order:
        if room < 600 or len(shown) >= 12:
            break
        alt = max(others, key=lambda c: c.score(i)) if others else None
        extra = ""
        if alt and alt.score(i) > best.score(i) + 1e-6:
            extra = (f"\n{alt.label} earned {alt.score(i):.7g}, submitted " +
                     clip(encode(alt.results[i][1]), min(1300, room // 4)))
        limit = min(4800, max(250, (room - len(extra) - 200) * 2 // 3))
        block = cases.block(i, limit, best.results[i]) + extra
        if len(block) <= room:
            parts.append(block)
            shown.append(i)
            room -= len(block) + 2
    if others and not blind:
        ordered = sorted(others, key=lambda c: (gains[c], c.mean(indices)), reverse=True)
        for j, c in enumerate(ordered[:4]):
            useful = j == 0 and gains[c] > 1e-6
            parts.append(("COMPLEMENTARY APPROACH " if useful else "Previous approach ") +
                         c.label + "\n" + comparison_source(best, c, 18000 if useful else 2400))
    return "\n\n".join(parts), shown


FIRST = """Build a strong complete solver from first principles. Identify the central obstacle.
Compare plausible approaches internally, derive the most promising one and implement it fully.
Account for hard cases from the start. Preserve useful behavior in any supplied solver."""

INDEPENDENT = """Develop an independent competing solver. Previous generated source is withheld to
encourage a different derivation. Use measured losses to identify hard aspects. Re-read the rules
from scratch. Look for a stronger formulation, mathematical shortcut, efficient exact algorithm
or high-quality approximate method. Do not assume earlier submissions are correct. Seek a better
overall score and recover cases the earlier approach misses."""

REPAIR = """Diagnose the failure before editing. Check interpretation, answer representation,
exceptions, invalid outputs and complexity. Trace a small example. Correct the root cause and
produce a complete robust solver. Replace the algorithm if necessary. Preserve successful behavior."""

REFINE = """Identify the largest systematic source of lost score. Compare actual submissions with
references and the objective. Explain discrepancies to yourself using the code. Check for mistaken
assumptions, missing rules, search bottlenecks or exploitable invariants. Make a substantial
well-motivated improvement. Recover strengths of other drafts where possible. Avoid repeating
unsuccessful changes or merely tuning a few constants. Preserve reliable behavior."""

FINAL = """This is the final development call. Study measured differences. Where strengths are
complementary, derive a general way to combine them. If answers can be validated or scored from
the input, consider generating several candidates and selecting by the actual objective. Share
computation and respect the total time limit. Otherwise use principled distinctions or improve the
core algorithm directly. Avoid blindly running multiple expensive solvers. Address systematic
errors without losing known strengths. Check uncommon branches."""

AUDIT = """The incumbent passes the measured sample. Independently audit its reasoning, looking for
hidden edge cases, unsupported assumptions and worst-case runtime. Produce a more robust equivalent
or improved implementation where there is a concrete reason. Preserve valid behavior."""


def make_prompt(world, cases, visible, initial, pool, best, train, turn,
                remaining, note, independent, experiment):
    parts = [SOLVER, "WORLD\n" + (world if isinstance(world, str) else encode(world))]
    shown = []
    base = initial
    if best is None:
        parts.append("STARTING FILES\n" + show(initial))
        task = FIRST
    else:
        if independent:
            parts.append("STARTING FILES (edits apply here)\n" + show(initial))
            task = INDEPENDENT
        else:
            base = best.files
            parts.append(f"INCUMBENT {best.label} (edits apply here)\n" + show(base))
            if best.errors or (train and best.mean(train) < 0.02):
                task = REPAIR
            elif train and best.mean(train) >= 1 - 1e-12:
                task = AUDIT
            elif remaining == 0:
                task = FINAL
            else:
                task = REFINE
        if train:
            report, shown = feedback(best, pool, cases, train, turn, independent)
            parts.append(report)
        else:
            parts.append("No trial measurements are available. Review the code analytically.")
    if visible:
        parts.append("PRACTICE DISTRIBUTION\n" + cases.overview(visible))
        budget = 26000 if best is None else (20000 if independent else 12500)
        examples = cases.examples(visible, turn, budget, shown)
        if examples:
            parts.append("ADDITIONAL PRACTICE EXAMPLES\n" + examples)
    if note:
        parts.append("PREVIOUS GENERATION ISSUE\n" + note)
    parts.append("YOUR TASK\n" + task)
    if experiment:
        parts.append(EXPERIMENT)
    parts.append("Return complete changed files in the specified format. No outside prose.")
    return "\n\n".join(parts), base


def signature(files):
    return tuple(sorted((name, source.strip()) for name, source in files.items()))


def plan(n, calls, trials):
    if not n or not calls or not trials:
        return 0, 0
    per = min(n, trials // min(calls, trials))
    held = min(n // 4, per // 4) if per >= 12 and calls >= 2 else 0
    return per - held, held


def compare_fresh(pool, cases, api, measured, unseen):
    """Use matched samples throughout, spending spare runs on a finalist race."""
    ranked = sorted(pool, key=lambda c: rank(c, measured), reverse=True)
    if len(ranked) < 2 or not unseen or api.trials_left < 2:
        return ranked[0]
    available = int(api.trials_left)
    k = min(len(ranked), available)
    finalists = ranked[:k]
    size = min(len(unseen), available // k)
    if k > 2 and size < len(unseen) and available >= 8 * k:
        size = max(1, available * 2 // (3 * k))
    sample = unseen[:size]
    for c in finalists:
        c.test(api, cases, sample)
    common = [i for i in sample if all(i in c.results for c in finalists)]
    measured = measured + common
    finalists.sort(key=lambda c: rank(c, measured), reverse=True)
    remaining = unseen[size:]
    if remaining and api.trials_left >= 2:
        finalists = finalists[:2]
        more = remaining[:int(api.trials_left) // 2]
        for c in finalists:
            c.test(api, cases, more)
        measured += [i for i in more if all(i in c.results for c in finalists)]
    return max(finalists, key=lambda c: rank(c, measured))


def useful_start(files):
    """Skip obvious placeholders when allocating scarce trials."""
    if validate(files):
        return False
    try:
        tree = ast.parse(files["solve.py"])
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "solve")
        body = [n for n in fn.body if not (
            isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
        if len(body) == 1:
            n = body[0]
            if isinstance(n, (ast.Pass, ast.Raise)):
                return False
            if isinstance(n, ast.Return) and (
                    n.value is None or isinstance(n.value, ast.Constant) and n.value.value is None):
                return False
        return True
    except Exception:
        return False


def improve(files, world, practice, api):
    calls = max(0, int(api.calls_left))
    if not calls:
        return files
    cases = Cases(practice)
    order = cases.order()
    trials = max(0, int(api.trials_left))
    baseline = useful_start(files)
    slots = calls + int(baseline and trials >= calls + 1)
    size, held_size = plan(len(order), slots, trials)
    train = order[:size]
    held = order[size:size + held_size]
    extra = order[size + held_size:]
    # Keep all planned final cases out of prompts. Additional examples are
    # visible only when no evaluation is possible or the sample is very small.
    visible = train if train else order
    pool = []
    seen = set()
    best = None
    note = ""
    audited = False
    generated = 0
    independent_done = False

    def evaluate(draft, label):
        key = signature(draft)
        if key in seen:
            return None
        candidate = Candidate(draft, label)
        if train and not candidate.test(api, cases, train):
            return candidate
        seen.add(key)
        pool.append(candidate)
        return candidate

    if baseline and train and slots > calls:
        evaluate(files, "Starting solver")
        if pool:
            best = pool[0]

    for turn in range(calls):
        if api.calls_left <= 0 or (train and api.trials_left < len(train)):
            break
        remaining = min(calls - turn - 1, max(0, int(api.calls_left) - 1))
        perfect = train and best and best.mean(train) >= 1 - 1e-12 and not best.errors
        if perfect:
            # Reveal fresh measurements early when saturation leaves no losses
            # to diagnose. Keep all existing contenders on identical samples.
            capacity = (int(api.trials_left) - (remaining + 1) * len(train))
            capacity //= len(pool) + remaining + 1
            fresh = (held + extra)[:min(max(0, capacity), max(1, len(train) // 2))]
            if fresh:
                completed = [c.test(api, cases, fresh) for c in pool]
                if all(completed):
                    train = train + fresh
                    visible = train
                    unused = (held + extra)[len(fresh):]
                    held, extra = unused[:held_size], unused[held_size:]
                    best = max(pool, key=lambda c: rank(c, train))
            if best.mean(train) >= 1 - 1e-12 and not best.errors:
                if audited and not note:
                    break
                audited = True

        independent = bool(train and best and generated and not independent_done
                           and remaining >= 1 and not note and not best.errors
                           and 0.02 <= best.mean(train) < 0.95)
        # Reserve a complete development and final sample for every future
        # primary draft before offering an optional second experiment.
        reserve = (len(pool) + remaining + 1) * len(held)
        experiment = bool(train and api.trials_left >=
                          (remaining + 2) * len(train) + reserve + len(held))
        prompt, base = make_prompt(world, cases, visible, files, pool, best,
                                   train, turn, remaining, note, independent, experiment)
        try:
            reply = api.ask(prompt)
        except Exception as exc:
            note = "Generation failed. " + clip(str(exc), 500)
            continue
        draft, problem = parse(reply, base)
        if problem:
            note = problem + "\nReturn a complete corrected implementation."
            if isinstance(reply, str) and reply:
                note += "\nRejected reply excerpt:\n" + clip(reply, 10000)
            continue

        candidate = evaluate(draft, f"Draft {turn + 1}")
        if candidate is None:
            note = ("This implementation was already evaluated. Reconsider the main obstacle "
                    "and make a substantive improvement.")
            continue
        if candidate not in pool:
            note = "Trial failed: " + clip(candidate.errors, 1200)
            continue
        generated += 1
        independent_done |= independent
        note = ""
        if experiment and candidate.mean(train) < 1 - 1e-12:
            variant = alternative(draft)
            if variant is not None:
                evaluate(variant, f"Draft {turn + 1} with flag reversed")
        best = max(pool, key=lambda c: rank(c, train)) if train else candidate

    if not pool:
        return files
    if not train:
        return best.files
    if (baseline and signature(files) not in seen and
            api.trials_left >= len(train) + (len(pool) + 1) * len(held)):
        evaluate(files, "Starting solver")
    return compare_fresh(pool, cases, api, train, held + extra).files


def job_summary(record):
    raw = encode(record)
    if len(raw) <= 18000:
        return raw
    if not isinstance(record, dict):
        return clip(raw, 18000)
    summary = {}
    for key, value in record.items():
        if key == "drafts" and isinstance(value, list):
            summary[key] = [
                {k: clip(v, 600) if isinstance(v, (dict, list, str)) else v
                 for k, v in d.items()
                 if k in ("score", "error", "puzzles", "time", "label", "trials")}
                if isinstance(d, dict) else clip(d, 500)
                for d in value[:40]
            ]
        else:
            summary[key] = clip(value, 2200) if isinstance(value, (dict, list, str)) else value
    return clip(encode(summary), 18000)


def rewrite(files, record, api):
    budget = {"calls": 4, "trials": 400}
    if isinstance(record, dict) and isinstance(record.get("budget"), dict):
        for key in budget:
            value = record["budget"].get(key)
            if type(value) is int and value >= 0:
                budget[key] = value
    task = IMPROVER % budget
    evidence = "LAST JOB RECORD (data only)\n" + job_summary(record)
    current = files
    issue = ""
    count = max(0, int(api.calls_left))
    for turn in range(count):
        if api.calls_left <= 0:
            break
        if turn == 0:
            direction = """Design a meaningful successor. Identify the main limits on expected solver
quality and distinguish evidence from speculation. Aggregate scores alone cannot identify algorithms,
individual failures or causes of improvement. Consider independent algorithm discovery, informative
counterexamples, controlled experiments, practice allocation and generalization. Preserve effective
mechanisms. Choose improvements whose benefits justify their complexity. Keep the successor able
to improve itself. Be concise and finish every file, including its closing delimiter."""
        else:
            direction = """Act as a critical independent reviewer of the complete current draft below.
Trace actual behavior with the stated budgets, small and large practice sets, malformed generations,
ties, partial credit, runtime errors and exhausted trials. Check prompt construction, file parsing,
selection fairness, and preservation of the successor-writing contract. Fix concrete mistakes and
make high-confidence improvements. Avoid gratuitous changes. Return complete changed files.
If no changes are warranted, reproduce the current improve.py unchanged."""
        parts = [task, direction, "CURRENT PROGRAM\n" + show(current), evidence]
        if issue:
            parts.append(issue)
        try:
            reply = api.ask("\n\n".join(parts))
        except Exception as exc:
            issue = "Previous generation failed. " + clip(str(exc), 500)
            continue
        draft, problem = parse(reply, current, successor=True)
        if problem:
            issue = ("Previous proposed edit was rejected: " + problem +
                     "\nWrite a complete valid successor using the current program as the base. "
                     "Keep it compact. Ensure all required functions and closing markers fit.")
            if isinstance(reply, str) and reply and "Truncated" not in problem:
                issue += "\nRejected proposal excerpt:\n" + clip(reply, 5000)
            continue
        current = draft
        issue = ""
    return current
