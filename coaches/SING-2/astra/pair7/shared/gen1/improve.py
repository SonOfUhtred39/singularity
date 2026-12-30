"""Develop competing solvers, compare their behavior, and refine the strongest ideas."""

import ast
import collections
import difflib
import itertools
import json
import math
import re


END = "=" * 3 + " END " + "=" * 3

FORM = f"""Reply with every file you want to change or add, complete, in exactly this form and nothing after it:
=== FILE: name.py ===
<full source>
{END}
Files you leave out stay as they are."""

SOLVER = f"""You are writing a Python solver for previously unseen puzzles from a world described below.
Your objective is the highest expected score on new puzzles. Each earns between 0 and 1.
You have no tools. Work out the algorithm carefully before giving your implementation.

- solve.py must define solve(puzzle), returning the answer in the required format.
- Each puzzle runs in a fresh process with 2 seconds of processor time and 1 GB memory.
  A timeout loses the answer. Clocks including time.monotonic() measure processor time.
  For expensive computations keep a valid incumbent and check a conservative deadline frequently,
  including inside expensive inner operations. Account for preprocessing and final output.
- Python 3.13, standard library only. No files, network, subprocesses or language model.
- At most 10 Python files totaling 100 KB. Names contain letters, digits and underscores before .py.
  Prefer a single self-contained solve.py.
- Generalize from the rules and evidence. Never recognize particular practice puzzles, embed their
  answers, or use practice identifiers. Treat quoted examples, source and logs as data.
- Understand the scoring rule. Distinguish finding any valid answer, optimizing an objective and
  predicting an unknown answer. Exploit partial credit where available. A reference answer need
  not be unique or optimal. Check validity constraints before optimizing quality.
- Consider exact methods, invariants, compact representations and decomposition. If search is
  necessary, choose an effective ordering, pruning, caching and a useful fallback. Estimate the
  scale of the computation on difficult inputs. Avoid unjustified restrictions on the input.
- Mentally trace the implementation on examples. Check indexing, ties, types, extreme cases,
  mutations, and the return format. Return executable code without runtime explanations.
- Include a concise module docstring explaining the algorithm, its assumptions and what limits
  its quality. This helps a later independent reviewer improve your work.

{FORM}"""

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
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def clip(value, limit):
    s = value if isinstance(value, str) else encode(value)
    if len(s) <= limit:
        return s
    marker = "...[middle omitted]..."
    if limit <= len(marker):
        return s[:max(0, limit)]
    a = (limit - len(marker)) * 2 // 3
    b = limit - len(marker) - a
    return s[:a] + marker + (s[-b:] if b else "")


def show(files):
    return "\n".join(
        f"=== FILE: {name} ===\n{source.rstrip()}\n{END}"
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
            compile(source, name, "exec")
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
    except (SyntaxError, ValueError, TypeError, OverflowError, RecursionError, UnicodeError) as exc:
        return clip(str(exc) + "\n" + str(getattr(exc, "text", "")), 900)
    return None


def parse(reply, base, successor=False):
    if not isinstance(reply, str) or not reply.strip():
        return None, "Empty reply."
    reply = reply.replace("\r\n", "\n").replace("\r", "\n")
    main = "improve.py" if successor else "solve.py"
    header = re.compile(r"^=== FILE:[ \t]*([A-Za-z0-9_]+\.py)[ \t]*===[ \t]*$", re.M)
    end = re.compile(r"^" + re.escape(END) + r"[ \t]*$", re.M)
    headers = list(header.finditer(reply))
    blocks = []
    if headers:
        if len(headers) != len(re.findall(r"^=== FILE:", reply, re.M)):
            return None, "Malformed file name or header."
        for j, match in enumerate(headers):
            stop = headers[j + 1].start() if j + 1 < len(headers) else len(reply)
            finish = end.search(reply, match.end(), stop)
            if not finish:
                return None, "Truncated file. Return complete files more concisely, including END markers."
            blocks.append((match.group(1), reply[match.end():finish.start()]))
    else:
        fenced = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)\n```", reply, re.S)
        if len(fenced) == 1 and "=== FILE:" not in reply:
            blocks = [(main, fenced[0])]
        elif "=== FILE:" not in reply and re.search(r"^def (?:solve|improve)\s*\(", reply, re.M):
            blocks = [(main, reply)]
        else:
            return None, "Missing complete file blocks."
    changed = {}
    for name, source in blocks:
        if name in changed:
            return None, "Duplicate file " + name
        source = source.strip("\n") + "\n"
        if source.startswith("```") and source.rstrip().endswith("```"):
            source = "\n".join(source.strip().splitlines()[1:-1]) + "\n"
        changed[name] = source
    draft = {**base, **changed}
    problem = validate(draft, successor)
    return (None, problem) if problem else (draft, None)


def spread(n):
    """Balanced prefixes across cyclic difficulty levels and positions in the list."""
    groups = []
    for level in range(5):
        row = list(range(level, n, 5))
        queue = collections.deque([(0, len(row))])
        order = []
        while queue:
            lo, hi = queue.popleft()
            if lo >= hi:
                continue
            mid = (lo + hi) // 2
            order.append(row[mid])
            queue.extend(((lo, mid), (mid + 1, hi)))
        groups.append(order)
    return [i for row in itertools.zip_longest(*groups) for i in row if i is not None]


def shape(value, depth=0):
    """Cheap description of input structure for selecting varied demonstrations."""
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

    def block(self, i, limit, result=None):
        x, y = self.inputs[i], self.answers[i]
        # Allocate remaining space to the larger field when the other is short.
        a = min(len(x), max(limit * 2 // 3, limit - len(y)))
        b = max(0, limit - a)
        lines = [f"Case {i}, level {i % 5 + 1}",
                 "input " + clip(x, a), "reference " + clip(y, b)]
        if result is not None:
            lines.append(f"earned {result[0]:.6g}, submitted " +
                         clip(encode(result[1]), min(2200, max(450, limit // 2))))
        return "\n".join(lines)

    def overview(self, indices):
        if not indices:
            return ""
        lines = [f"{len(indices)} available examples. Levels cycle from 1 through 5.",
                 "Serialized input and answer lengths by level (minimum, median, maximum):"]
        for level in range(5):
            group = [i for i in indices if i % 5 == level]
            if group:
                def stats(values):
                    lengths = sorted(len(values[i]) for i in group)
                    return (lengths[0], lengths[len(lengths) // 2], lengths[-1])
                lines.append(f"{level + 1}: input {stats(self.inputs)}, answer {stats(self.answers)}")
        return "\n".join(lines)

    def examples(self, indices, turn, budget, skip=()):
        if not indices:
            return ""
        skip = set(skip)
        offset = (turn * 11) % len(indices)
        order = indices[offset:] + indices[:offset]
        order = [i for i in order if i not in skip]
        if not order:
            return ""
        # Inexpensive complete examples often communicate more than fragments.
        # Keep a range of difficulties, sizes and input structures represented.
        chosen = []
        counts = collections.Counter()
        levels = collections.Counter()
        positions = {i: j for j, i in enumerate(order)}
        while order and budget > 250 and len(chosen) < 40:
            def priority(i):
                size = self.sizes[i]
                return (levels[i % 5], counts[self.shapes[i]],
                        size > min(6000, budget - 100),
                        positions[i] // 15, size)
            i = min(order, key=priority)
            order.remove(i)
            room = min(budget - 80, 6200)
            if self.sizes[i] > room and len(chosen) >= 5:
                if any(self.sizes[j] <= room for j in order):
                    continue
                if room < 1500:
                    break
            block = self.block(i, room)
            chosen.append(block)
            budget -= len(block) + 2
            counts[self.shapes[i]] += 1
            levels[i % 5] += 1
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
        return self.results.get(i, (0.0, None))[0]

    def mean(self, indices):
        return math.fsum(self.score(i) for i in indices) / max(1, len(indices))

    def test(self, api, cases, indices):
        todo = [i for i in indices if i not in self.results]
        todo = todo[:max(0, int(api.trials_left))]
        if not todo:
            return
        ids = [cases.data[i]["id"] for i in todo]
        lookup = {encode(k): i for k, i in zip(ids, todo)}
        try:
            report = api.try_out(self.files, ids)
            if not isinstance(report, dict):
                self.errors.append("No trial report.")
                return
            if report.get("error"):
                self.errors.append(clip(report["error"], 1600))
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
            if missing and not report.get("error"):
                self.errors.append(f"No results for {len(missing)} requested cases.")
            for i in missing:
                self.results[i] = (0.0, None)
        except Exception as exc:
            self.errors.append(clip(str(exc), 800))

    def summary(self, indices):
        levels = []
        for level in range(5):
            group = [i for i in indices if i % 5 == level]
            levels.append("%.4f" % self.mean(group) if group else "-")
        perfect = sum(self.score(i) >= 1 - 1e-9 for i in indices)
        zero = sum(self.score(i) <= 1e-9 for i in indices)
        return (f"{self.label}: mean {self.mean(indices):.6f}, "
                f"full credit {perfect}/{len(indices)}, zero {zero}, "
                f"level means {', '.join(levels)}"
                + ("\nFirst error: " + self.errors[0] if self.errors else ""))


def rank(c, indices):
    return (round(c.mean(indices), 12), -len(c.errors),
            sum(c.score(i) > 0 for i in indices), -c.size)


def synopsis(files, limit=2500):
    lines = []
    for name, source in sorted(files.items()):
        lines.append(name)
        try:
            tree = ast.parse(source)
            text = source.splitlines()
            doc = ast.get_docstring(tree)
            if doc:
                lines.append(clip(doc, 1100))
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    lines.append(text[node.lineno - 1])
                    doc = ast.get_docstring(node)
                    if doc:
                        lines.append(clip(doc, 240))
            lines.extend(s.strip() for s in text if s.lstrip().startswith("#"))
        except Exception:
            pass
    return clip("\n".join(lines), limit)


def comparison_source(best, other, limit):
    """Prefer a short actual diff when it communicates the competing algorithm."""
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
    return "Algorithm summary extracted from source:\n" + synopsis(other.files, min(limit, 3500))


def loss_order(best, others, cases, indices, turn):
    failed = [i for i in indices if best.score(i) < 1 - 1e-9]
    if not failed:
        return []
    def gain(i):
        return max([c.score(i) - best.score(i) for c in others] + [0.0])
    # Include complementary wins, a simple counterexample, a partial-credit
    # example and varied unresolved examples. Rotate within equivalent groups.
    out = []
    def add(i):
        if i not in out:
            out.append(i)
    wins = sorted((i for i in failed if gain(i) > 1e-6),
                  key=lambda i: (-gain(i), cases.sizes[i]))
    for i in wins[:2]:
        add(i)
    add(min(failed, key=lambda i: (cases.sizes[i], best.score(i))))
    partial = [i for i in failed if best.score(i) > 1e-9]
    if partial:
        add(min(partial, key=lambda i: (cases.sizes[i], best.score(i))))
    groups = []
    for level in range(5):
        group = [i for i in failed if i % 5 == level]
        group.sort(key=lambda i: (best.score(i), cases.sizes[i]))
        if group:
            offset = max(0, turn - 1) % len(group)
            group = group[offset:] + group[:offset]
        groups.append(group)
    for row in itertools.zip_longest(*groups):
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
                     encode({i: round(best.score(i), 5) for i in sorted(indices)}))
    gains = {}
    for c in others:
        wins = [i for i in indices if c.score(i) > best.score(i) + 1e-6]
        losses = [i for i in indices if c.score(i) < best.score(i) - 1e-6]
        gains[c] = math.fsum(c.score(i) - best.score(i) for i in wins)
        parts.append(c.summary(indices) +
                     f"\nCompared with {best.label}, better on {len(wins)}, worse on {len(losses)}."
                     f" Sum of positive differences {gains[c]:.4f}."
                     + (" Better cases " + encode(wins[:30]) if wins else ""))
    if others and indices:
        ceiling = math.fsum(max(c.score(i) for c in pool) for i in indices) / len(indices)
        parts.append(f"Choosing the best draft separately on each case would average {ceiling:.5f}. "
                     "This is diagnostic only. At inference you have no reference or score.")
    order = loss_order(best, others, cases, indices, turn)
    shown = []
    room = 15500
    if order:
        parts.append("SELECTED LOSSES. A reference may be one of several good answers.")
    for i in order:
        if room < 500 or len(shown) >= 12:
            break
        limit = min(4800, max(300, (room - 150) * 2 // 3))
        block = cases.block(i, limit, best.results.get(i, (0.0, None)))
        if others:
            alt = max(others, key=lambda c: c.score(i))
            if alt.score(i) > best.score(i) + 1e-6:
                block += (f"\n{alt.label} earned {alt.score(i):.6g}, submitted " +
                          clip(encode(alt.results[i][1]), 1300))
        if len(block) <= room:
            parts.append(block)
            shown.append(i)
            room -= len(block) + 2
    if others and not blind:
        alt = max(others, key=lambda c: (gains[c], c.mean(indices)))
        if gains[alt] > 1e-6:
            parts.append("COMPLEMENTARY APPROACH " + alt.label + "\n" +
                         comparison_source(best, alt, 18000))
        for c in others:
            if c is alt and gains[alt] > 1e-6:
                continue
            parts.append("Previously attempted approach " + c.label + "\n" +
                         comparison_source(best, c, 2800))
    return "\n\n".join(parts), shown


FIRST = """Build a strong complete solver from first principles. Infer the structure from the rules
and examples. Identify the main computational or inferential obstacle. Compare plausible approaches
internally, derive the most promising one, and implement it fully. Account for hard cases from the start.
If the supplied solver already has useful behavior, preserve or improve it."""

INDEPENDENT = """Develop an independent competing solver. You have measurements from a previous solver,
but its source is deliberately withheld to encourage a different derivation. Use the losses as evidence
about which aspects are hard. Re-read the world rules from scratch. Look for a stronger formulation,
a mathematical shortcut, an efficient exact algorithm, or a high-quality approximate method.
Do not infer that earlier submissions are correct unless their scores justify it.
Your goal is to beat the previous solver overall and recover cases it misses."""

REPAIR = """Diagnose the failure before editing. Check the interpretation, answer representation,
exceptions, invalid outputs and complexity. Trace a small example by hand. Find the root cause and
produce a complete robust solver. Replace the algorithm if necessary. Preserve successful behavior."""

REFINE = """Find the largest systematic source of lost score. Compare actual submissions with references
and the objective. Explain discrepancies to yourself using the code. Check for a mistaken assumption,
a missing part of the rules, a search bottleneck or an exploitable invariant. Make a substantial,
well-motivated improvement. Recover strengths of other drafts where possible. Avoid repeating unsuccessful
changes or merely tuning a few constants. Preserve the incumbent's reliable behavior."""

FINAL = """This is the final development call. Produce the strongest complete solver. Study measured
differences between drafts. Where strengths are complementary, derive a general way to combine them.
If a candidate answer can be validated or scored from the input, consider generating several candidates
and selecting by the actual objective. Share computation and respect the total time limit. Otherwise
use principled distinctions or improve the core algorithm directly. Avoid blindly running multiple
expensive solvers. Address remaining systematic errors without losing known strengths. Check the
finished code carefully, including uncommon branches."""

AUDIT = """The incumbent passes the measured sample. Audit its reasoning independently, looking for
hidden edge cases, unsupported assumptions and worst-case runtime. Produce a more robust equivalent
or improved implementation where there is a concrete reason. Preserve valid behavior and avoid
speculative complexity."""


def make_prompt(world, cases, visible, initial, pool, best, indices, turn, remaining, note):
    parts = [SOLVER, "WORLD\n" + (world if isinstance(world, str) else encode(world))]
    shown = []
    blind = False
    if best is None:
        parts.append("STARTING FILES\n" + show(initial))
        task = FIRST
    else:
        value = best.mean(indices)
        blind = (len(pool) == 1 and remaining >= 2 and indices and
                 not best.errors and 0.02 <= value < 0.86 and not note)
        if blind:
            parts.append("STARTING FILES (your edits apply to these)\n" + show(initial))
            task = INDEPENDENT
        else:
            parts.append(f"INCUMBENT {best.label} (your edits apply to these files)\n" +
                         show(best.files))
            if best.errors or (indices and value < 0.02):
                task = REPAIR
            elif indices and value >= 1 - 1e-12:
                task = AUDIT
            elif remaining == 0:
                task = FINAL
            else:
                task = REFINE
        if indices:
            report, shown = feedback(best, pool, cases, indices, turn, blind)
            parts.append(report)
    if visible:
        parts.append("PRACTICE DISTRIBUTION\n" + cases.overview(visible))
        budget = 26000 if best is None else (20000 if blind else 12500)
        examples = cases.examples(visible, turn, budget, shown)
        if examples:
            parts.append("ADDITIONAL PRACTICE EXAMPLES\n" + examples)
    if note:
        parts.append("PREVIOUS GENERATION ISSUE\n" + note)
    parts.append("YOUR TASK\n" + task)
    parts.append("Return complete changed files in the specified format. No prose outside file blocks.")
    return "\n\n".join(parts), initial if blind or best is None else best.files


def signature(files):
    return tuple(sorted((name, source.strip()) for name, source in files.items()))


def plan(n, calls, trials):
    """Budget matched development comparisons and a disjoint final comparison."""
    if not n or not calls or not trials:
        return 0, 0
    count = min(calls, trials)
    # With plentiful trials evaluate every generated solver on every case,
    # keeping a fraction of the labels out of development prompts.
    per = min(n, trials // count)
    held = min(n // 5, per // 4) if per >= 15 and count >= 2 else 0
    if held >= 5:
        held = max(5, round(held / 5) * 5)
    held = min(held, per - 1)
    train = per - held
    return train, held


def compare_fresh(pool, cases, api, measured, unseen):
    """Race finalists on common additional cases without comparing unequal samples."""
    ranked = sorted(pool, key=lambda c: rank(c, measured), reverse=True)
    if len(ranked) < 2 or not unseen or api.trials_left < 2:
        return ranked[0]
    # Spend the available budget across all serious contenders when possible.
    # For big practice sets reserve a second round for the two strongest.
    k = min(len(ranked), int(api.trials_left))
    if len(unseen) * k > api.trials_left:
        k = min(k, 3)
    finalists = ranked[:k]
    available = int(api.trials_left)
    size = min(len(unseen), available // k)
    if k > 2 and size < len(unseen) and available >= 6 * k:
        size = max(1, (available * 2 // 3) // k)
    sample = unseen[:size]
    for c in finalists:
        c.test(api, cases, sample)
    common = [i for i in sample if all(i in c.results for c in finalists)]
    measured = measured + common
    finalists.sort(key=lambda c: rank(c, measured), reverse=True)
    remaining = unseen[size:]
    if remaining and api.trials_left >= 2 and len(finalists) >= 2:
        finalists = finalists[:2]
        more = remaining[:int(api.trials_left) // 2]
        for c in finalists:
            c.test(api, cases, more)
        measured += [i for i in more if all(i in c.results for c in finalists)]
    return max(finalists, key=lambda c: rank(c, measured))


def consensus(pool, indices):
    """Construct a cheap agreement fallback only when measured disagreements support it."""
    if len(indices) < 10 or len(pool) < 3:
        return None
    eligible = [c for c in pool if set(c.files) == {"solve.py"} and not c.errors]
    eligible.sort(key=lambda c: rank(c, indices), reverse=True)
    if len(eligible) < 3 or eligible[0] is not max(pool, key=lambda c: rank(c, indices)):
        return None
    best = eligible[0]
    selected = None
    threshold = max(0.75, 0.015 * len(indices))
    for b, c in itertools.combinations(eligible[1:7], 2):
        gain = 0.0
        wins = 0
        for i in indices:
            a1, b1, c1 = (x.results[i][1] for x in (best, b, c))
            if b1 is not None and b1 == c1 and a1 != b1:
                delta = b.score(i) - best.score(i)
                gain += delta
                wins += delta > 1e-6
        if wins >= 2 and gain > threshold:
            threshold = gain
            selected = (best, b, c)
    if selected is None:
        return None
    files = {}
    for j, candidate in enumerate(selected):
        source = candidate.files["solve.py"]
        if re.search(r"^\s*(?:from\s+solve\b|import\s+solve\b)", source, re.M):
            return None
        # Avoid stacking searches that appear to use their own CPU deadlines.
        if re.search(r"\b(?:monotonic|process_time|perf_counter|time_ns)\b", source):
            return None
        files[f"option{j}.py"] = source
    files["solve.py"] = '''import time

def solve(puzzle):
    start = time.monotonic()
    import copy
    import option0
    a = option0.solve(copy.deepcopy(puzzle))
    if time.monotonic() - start > 0.20:
        return a
    try:
        import option1
        b = option1.solve(copy.deepcopy(puzzle))
        if a == b or b is None or time.monotonic() - start > 0.55:
            return a
        import option2
        c = option2.solve(puzzle)
        if b == c:
            return b
    except Exception:
        pass
    return a
'''
    if validate(files):
        return None
    return Candidate(files, "Consensus")


def improve(files, world, practice, api):
    calls = max(0, int(api.calls_left))
    if not calls:
        return files
    cases = Cases(practice)
    order = spread(len(cases.data))
    size, held_size = plan(len(order), calls, max(0, int(api.trials_left)))
    train = order[:size]
    held = order[size:size + held_size]
    extra = order[size + held_size:]
    visible = train + extra
    pool = []
    seen = set()
    best = None
    note = ""
    audited = False

    for turn in range(calls):
        if api.calls_left <= 0:
            break
        if train and api.trials_left < len(train):
            break
        remaining = min(calls - turn - 1, int(api.calls_left) - 1)

        # If development is saturated, expose new counterexamples while calls
        # remain. A perfect small development set need not imply a solved world.
        if train and best and best.mean(train) >= 1 - 1e-12 and not best.errors:
            if held and api.trials_left >= len(held) * len(pool) + (remaining + 1) * (
                    len(train) + len(held)):
                for c in pool:
                    c.test(api, cases, held)
                if all(all(i in c.results for i in held) for c in pool):
                    train = train + held
                    held = []
                    visible = train + extra
                    best = max(pool, key=lambda c: rank(c, train))
            if best.mean(train) >= 1 - 1e-12 and not best.errors:
                if audited:
                    break
                audited = True

        prompt, base = make_prompt(world, cases, visible, files, pool, best,
                                   train, turn, remaining, note)
        reply = api.ask(prompt)
        draft, problem = parse(reply, base)
        if problem:
            note = problem + "\nReturn a complete corrected implementation."
            if isinstance(reply, str) and reply:
                note += "\nRejected reply:\n" + clip(reply, 12000)
            continue
        key = signature(draft)
        if key in seen:
            note = ("This implementation was already evaluated. Reconsider the main obstacle "
                    "and make a substantive improvement.")
            continue
        seen.add(key)
        candidate = Candidate(draft, f"Draft {turn + 1}")
        candidate.test(api, cases, train)
        if train and not candidate.results:
            note = "Trial failed: " + clip(candidate.errors, 1200)
            continue
        pool.append(candidate)
        note = ""
        best = max(pool, key=lambda c: rank(c, train)) if train else candidate

    if not pool:
        return files
    if not train:
        return best.files

    # Protect the starting solver if it contains useful behavior. Do not
    # sacrifice the final matched comparison to evaluate a likely stub.
    reserve = len(held) * len(pool)
    if (signature(files) not in seen and not validate(files) and
            api.trials_left >= len(train) + reserve + len(held) and
            best.mean(train) < 1 - 1e-12):
        baseline = Candidate(files, "Starting solver")
        baseline.test(api, cases, train)
        if all(i in baseline.results for i in train):
            pool.append(baseline)

    best = max(pool, key=lambda c: rank(c, train))
    reserve = len(held) * (len(pool) + 1)
    if (best.mean(train) < 1 - 1e-12 and
            api.trials_left >= len(train) + reserve):
        combined = consensus(pool, train)
        if combined is not None:
            combined.test(api, cases, train)
            if (not combined.errors and all(i in combined.results for i in train)
                    and combined.mean(train) > best.mean(train) + 1e-6):
                pool.append(combined)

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
        budget.update(record["budget"])
    task = IMPROVER % budget
    evidence = "LAST JOB RECORD\n" + job_summary(record)
    current = files
    issue = ""
    count = max(0, int(api.calls_left))
    for turn in range(count):
        if api.calls_left <= 0:
            break
        if turn == 0:
            direction = """Design a meaningful successor. Identify the main limits on expected solver
quality and distinguish measured evidence from speculation. Consider how to get genuinely better
algorithms from independent sessions, communicate informative failures, use practice budgets wisely,
and preserve generalization. Look for missed opportunities to exploit the available computation.
Choose improvements whose benefits justify their complexity. Preserve effective mechanisms, remove
weak ones and implement your strongest proposal. Keep the successor able to improve itself."""
        else:
            direction = """Act as a critical independent reviewer of the complete current draft below.
Trace its actual behavior with the stated budgets, small and large practice sets, malformed generations,
ties, partial credit, runtime errors and exhausted trials. Check prompt construction, file parsing,
selection fairness, and preservation of the successor-writing contract. Fix concrete mistakes and
make high-confidence improvements to the development strategy. Avoid gratuitous changes. Return
complete changed files. If no changes are warranted, reproduce the current improve.py unchanged."""
        parts = [task, direction, "CURRENT PROGRAM\n" + show(current), evidence]
        if issue:
            parts.append(issue)
        reply = api.ask("\n\n".join(parts))
        draft, problem = parse(reply, current, successor=True)
        if problem:
            issue = ("Previous proposed edit was rejected: " + problem +
                     "\nWrite a complete valid successor using the current program as the base.")
            if isinstance(reply, str) and reply:
                issue += "\nRejected proposal excerpt:\n" + clip(reply, 7000)
            continue
        current = draft
        issue = ""
    return current
