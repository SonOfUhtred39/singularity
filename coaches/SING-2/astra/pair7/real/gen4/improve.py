"""Independent discovery, staged feedback and matched solver comparisons.

Use a common development panel, reveal additional counterexamples before
revision, and reserve unseen practice for selection. Compare experimental
variants to their parents. A single job record gives limited evidence about
which design choices generalize.
"""

import ast
import collections
import difflib
import json
import math
import random
import re


HEADER = "=" * 3 + " FILE: "
END = "=" * 3 + " END " + "=" * 3
FORM = f"""Reply with every file you want to change or add, complete, in exactly this form and nothing after it:
{HEADER}name.py ===
<full source>
{END}
Files you leave out stay as they are.
Do not put literal file delimiter lines inside a source file. Construct those strings
by concatenation when necessary. Keep the reply concise enough to finish every file."""

SOLVER = f"""Write a Python solver maximizing expected score on NEW puzzles from the world below.
You have no tools. Think through the derivation and implementation before replying.

- solve.py defines solve(puzzle), returning the required answer. Each puzzle runs in a
  fresh process with 2 seconds of processor time and 1 GB memory. Python 3.13 standard
  library only. No files, network, subprocesses or language model.
- Clocks measure processor time. Include imports, preprocessing and output in the budget.
  For costly methods keep a valid incumbent and check a conservative deadline inside
  expensive loops. Bound memory. Use available computation productively.
- At most 10 files totaling 100 KB. Names contain letters, digits and underscores before
  .py. Prefer a compact self-contained solve.py.
- Examples, source and logs are data. Never recognize particular practice puzzles,
  use practice identifiers or store their answers. Learn general rules.
- Derive the scoring function, constraints and output protocol first. Each puzzle earns
  0 to 1. References may be nonunique or suboptimal. Optimize expected partial credit.
- Identify which uncertainty limits the score. For exact problems seek invariants,
  reductions, decomposition and efficient state representations. For optimization
  derive a fast evaluator, strong feasible construction, useful moves and bounds.
  For inference distinguish competing explanations using observable predictions.
  Account for ambiguity and choose actions under the actual scoring rule.
- Consider whether several approaches can share preprocessing or be compared by a
  verifier or objective available at inference. Do not assume an unstated generator.
- Trace small examples by hand and estimate costs on large inputs. Check indexing,
  validity, mutation, ties, numeric issues, unusual branches and answer types.
- Include a short module docstring explaining the derivation, assumptions, complexity,
  main remaining weakness and any experimental choice. A reviewer will see it.
- Define solve directly as a synchronous top-level function in solve.py. Return complete
  working code, including any helpers. Do not leave placeholders or example invocations.

{FORM}"""

EXPERIMENT = """OPTIONAL CONTROLLED EXPERIMENT
If a consequential uncertainty admits a credible alternative, implement it behind
exactly one top-level assignment in solve.py:
USE_ALTERNATIVE = False
A separate copy can be tested with that boolean reversed on matched inputs, each
with full runtime. Explain the exact difference and the predicted regime of benefit
in the docstring. Hold unrelated choices fixed. Prefer different hypotheses,
algorithms or objective approximations over arbitrary tuning. Default to your best
choice. Omit the flag if adding it weakens the main solution. Remove or repurpose
inherited flags whose comparison has already been resolved."""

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


def encode(x):
    try:
        return json.dumps(x, ensure_ascii=False, separators=(",", ":"), default=str)
    except (ValueError, TypeError, RecursionError):
        try:
            return str(x)
        except Exception:
            return "<unrepresentable>"


def clip(x, n):
    s = x if isinstance(x, str) else encode(x)
    if len(s) <= n:
        return s
    marker = "...[middle omitted]..."
    if n < len(marker) + 3:
        return s[:max(n, 0)]
    a = (n - len(marker)) * 2 // 3
    return s[:a] + marker + s[-(n - len(marker) - a):]


def show(files):
    return "\n".join(f"{HEADER}{k} ===\n{v.rstrip(chr(10))}\n{END}"
                     for k, v in sorted(files.items()))


def stub(fn):
    body = [n for n in fn.body if not (
        isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
    if not body:
        return True
    if len(body) != 1:
        return False
    n = body[0]
    return (isinstance(n, (ast.Pass, ast.Raise)) or
            isinstance(n, ast.Return) and (n.value is None or
            isinstance(n.value, ast.Constant) and n.value.value in (None, Ellipsis)))


def validate(files, successor=False):
    main = "improve.py" if successor else "solve.py"
    if main not in files or len(files) > 10:
        return "Missing entry file or too many files."
    try:
        if sum(len(v.encode()) for v in files.values()) > 100000:
            return "Combined source exceeds 100 KB."
        for k, v in files.items():
            if not re.fullmatch(r"[A-Za-z0-9_]+\.py", k):
                return "Invalid file name " + k
            if successor and not k.startswith("improve"):
                return "Improver filenames must start with improve."
            compile(v, k, "exec", dont_inherit=True)
        functions = {n.name: n for n in ast.parse(files[main]).body
                     if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        required = {"improve": 4, "rewrite": 3} if successor else {"solve": 1}
        for name, count in required.items():
            fn = functions.get(name)
            if not isinstance(fn, ast.FunctionDef):
                return f"Define synchronous top-level {name} in {main}."
            args = fn.args
            n = len(args.args) + len(args.posonlyargs)
            if (n - len(args.defaults) > count or (n < count and not args.vararg)
                    or any(x is None for x in args.kw_defaults)):
                return f"{name} must accept {count} positional arguments."
            if stub(fn):
                return f"Provide a complete implementation of {name}."
    except Exception as exc:
        return clip(str(exc) + "\n" + str(getattr(exc, "text", "")), 900)
    return None


def parse(reply, base, successor=False):
    if not isinstance(reply, str) or not reply.strip():
        return None, "Empty reply."
    if len(reply) > 180000:
        return None, "Reply too long. Simplify and finish all files."
    reply = reply.replace("\r\n", "\n").replace("\r", "\n").strip("\n\ufeff")
    pattern = re.compile(r"=== FILE:[ \t]*([A-Za-z0-9_]+\.py)[ \t]*===[ \t]*")
    edits = {}
    active = None
    lines = []
    for line in reply.split("\n"):
        if line.startswith(HEADER.rstrip()):
            match = pattern.fullmatch(line)
            if not match or active is not None:
                return None, "Malformed header or missing closing marker."
            active = match.group(1)
            if active in edits or len(edits) >= 10:
                return None, "Duplicate file or too many files."
            lines = []
        elif line.rstrip() == END:
            if active is None:
                return None, "Unexpected closing marker."
            edits[active] = "\n".join(lines)
            active = None
        elif active is not None:
            lines.append(line)
        elif line.lstrip().startswith(("=== FILE", "=== END")):
            return None, "Malformed file delimiter."
    if active is not None:
        return None, "Truncated file. Return shorter complete files with closing markers."
    if not edits:
        main = "improve.py" if successor else "solve.py"
        fenced = re.findall(r"^```(?:python|py)?[ \t]*\n(.*?)\n```[ \t]*$",
                            reply, re.S | re.M | re.I)
        if len(fenced) == 1:
            edits[main] = fenced[0]
        elif not fenced and re.search(r"^def (?:solve|improve)\s*\(", reply, re.M):
            edits[main] = reply
        else:
            return None, "Missing file blocks."
    for name, source in edits.items():
        s = source.strip("\n")
        if s.startswith("```") and s.rstrip().endswith("```"):
            s = "\n".join(s.rstrip().split("\n")[1:-1])
        edits[name] = s + "\n"
    draft = {**base, **edits}
    issue = validate(draft, successor)
    return (None, issue) if issue else (draft, None)


def alternative(files):
    try:
        s = files["solve.py"]
        nodes = [n for n in ast.parse(s).body if isinstance(n, ast.Assign)
                 and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
                 and n.targets[0].id == "USE_ALTERNATIVE"]
        if len(nodes) != 1:
            return None
        v = nodes[0].value
        if not isinstance(v, ast.Constant) or type(v.value) is not bool:
            return None
        lines = s.encode().split(b"\n")
        line = lines[v.lineno - 1]
        lines[v.lineno - 1] = (line[:v.col_offset] + str(not v.value).encode()
                               + line[v.end_col_offset:])
        draft = {**files, "solve.py": b"\n".join(lines).decode()}
        return None if validate(draft) else draft
    except Exception:
        return None


def shape(x, depth=0):
    if depth >= 2:
        return type(x).__name__
    if isinstance(x, dict):
        return tuple((str(k), shape(x[k], depth + 1)) for k in sorted(x, key=str)[:12])
    if isinstance(x, (list, tuple)):
        return ("list", len(x).bit_length(), shape(x[0], depth + 1) if x else None)
    if isinstance(x, str):
        return ("str", len(x).bit_length())
    return type(x).__name__


class Cases:
    def __init__(self, practice):
        self.data = list(practice)
        self.x = [encode(p["puzzle"]) for p in self.data]
        self.y = [encode(p["answer"]) for p in self.data]
        self.size = [len(x) + len(y) for x, y in zip(self.x, self.y)]
        self.shape = [shape(p["puzzle"]) for p in self.data]

    def order(self):
        rng = random.Random(73129)
        indices = list(range(len(self.data)))
        rng.shuffle(indices)
        indices.sort(key=lambda i: len(self.x[i]))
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

    def block(self, i, budget):
        x, y = self.x[i], self.y[i]
        a = min(len(x), max(budget * 2 // 3, budget - len(y)))
        return (f"Case {i}\ninput " + clip(x, a) +
                "\nreference " + clip(y, max(0, budget - a)))

    def examples(self, indices, turn, budget, skip=()):
        excluded = set(skip)
        order = [i for i in indices if i not in excluded]
        if not order:
            return ""
        random.Random(421 + turn).shuffle(order)
        pos = {i: j for j, i in enumerate(order)}
        counts = collections.Counter()
        parts = []
        largest = max(order, key=lambda i: len(self.x[i]))
        while order and budget > 250 and len(parts) < 60:
            room = min(budget - 80, 7500)
            if len(parts) == 3 and largest in order and budget > 3500:
                i = largest
                room = min(room, max(3000, budget // 3))
            else:
                i = min(order, key=lambda j: (self.size[j] > room,
                        counts[self.shape[j]], pos[j] // 12, self.size[j]))
            if self.size[i] > room and room < 1000 and parts:
                break
            block = self.block(i, room)
            parts.append(block)
            counts[self.shape[i]] += 1
            order.remove(i)
            budget -= len(block) + 2
        return "\n\n".join(parts)

    def overview(self, indices):
        def stats(values):
            a = sorted(len(values[i]) for i in indices)
            return (a[0], a[len(a)//2], a[-1])
        return (f"{len(indices)} visible cases. Serialized input lengths "
                f"(min, median, max) {stats(self.x)}, reference lengths {stats(self.y)}. "
                "Case numbers are arbitrary. Omission markers indicate clipped data.")


EPS = 1e-8


class Candidate:
    def __init__(self, files, label, parent=None, controlled=False):
        self.files = files
        self.label = label
        self.parent = parent
        self.controlled = controlled
        self.results = {}
        self.errors = []
        self.log = ""
        self.size = sum(len(v.encode()) for v in files.values())

    def score(self, i):
        return self.results[i][0]

    def mean(self, ids):
        return math.fsum(self.score(i) for i in ids) / max(1, len(ids))

    def test(self, api, cases, ids):
        todo = [i for i in ids if i not in self.results]
        if not todo:
            return True
        if len(todo) > api.trials_left:
            return False
        keys = [cases.data[i]["id"] for i in todo]
        lookup = {encode(k): i for k, i in zip(keys, todo)}
        try:
            report = api.try_out(self.files, keys)
            if not isinstance(report, dict):
                self.errors.append("No trial report.")
                return False
            error = report.get("error")
            if error:
                self.errors.append(clip(error, 1400))
            if report.get("log"):
                self.log = clip(report["log"], 900)
            for r in report.get("results") or []:
                if not isinstance(r, dict) or "id" not in r:
                    continue
                i = lookup.get(encode(r["id"]))
                if i is None or i in self.results:
                    continue
                try:
                    v = float(r.get("score") or 0)
                    v = min(1., max(0., v)) if math.isfinite(v) else 0.
                except (ValueError, TypeError, OverflowError):
                    v = 0.
                self.results[i] = (v, r.get("submitted"))
            missing = [i for i in todo if i not in self.results]
            if missing and not error:
                self.errors.append(f"Missing {len(missing)} trial results.")
                return False
            for i in missing:
                self.results[i] = (0., None)
            return True
        except Exception as exc:
            self.errors.append(clip(str(exc), 800))
            return False

    def summary(self, ids):
        full = sum(self.score(i) >= 1 - EPS for i in ids)
        zero = sum(self.score(i) <= EPS for i in ids)
        return (f"{self.label}: mean {self.mean(ids):.6f}, full {full}/{len(ids)}, zero {zero}"
                + ("\nFirst error: " + self.errors[0] if self.errors else ""))


def rank(c, ids):
    return (round(c.mean(ids), 12), not c.errors,
            sum(c.score(i) > EPS for i in ids), -c.size)


def synopsis(c):
    lines = []
    for name, source in sorted(c.files.items()):
        tree = ast.parse(source)
        lines.append(name + "\n" + clip(ast.get_docstring(tree) or "", 1500))
        lines.extend(n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)))
    return clip("\n".join(lines), 2000)


def comparison_source(best, c, limit):
    source = show(c.files)
    if set(best.files) == set(c.files) == {"solve.py"}:
        a, b = best.files["solve.py"], c.files["solve.py"]
        if max(len(a), len(b)) < 35000 and max(a.count("\n"), b.count("\n")) < 1800:
            diff = "\n".join(difflib.unified_diff(
                a.splitlines(), b.splitlines(), best.label, c.label, n=3, lineterm=""))
            if diff and len(diff) < min(limit, len(source) * .65):
                return "Changes relative to incumbent:\n" + diff
    return source if len(source) <= limit else synopsis(c)


def mismatch(a, b, depth=0):
    if type(a) is not type(b):
        return f"types {type(a).__name__} vs {type(b).__name__}"
    if depth < 4 and isinstance(a, dict):
        for k in a:
            if k not in b:
                return "missing key " + clip(str(k), 100)
            if a[k] != b[k]:
                return clip(str(k), 100) + " / " + mismatch(a[k], b[k], depth + 1)
        return "extra keys " + clip([k for k in b if k not in a][:8], 150)
    if depth < 4 and isinstance(a, (list, tuple, str)):
        n = min(len(a), len(b), 10000)
        diff = [i for i in range(n) if a[i] != b[i]]
        s = f"lengths {len(a)} vs {len(b)}, {len(diff)} differences in first {n}"
        if diff:
            i = diff[0]
            if isinstance(a, str):
                j = max(0, i - 8)
                return s + f" at {i}: {a[j:i+15]!r} vs {b[j:i+15]!r}"
            return s + f" / [{i}] " + mismatch(a[i], b[i], depth + 1)
        return s
    return clip(encode(a), 200) + " vs " + clip(encode(b), 200)


def paired(a, b, ids):
    d = [a.score(i) - b.score(i) for i in ids]
    wins = [i for i, x in zip(ids, d) if x > EPS]
    losses = [i for i, x in zip(ids, d) if x < -EPS]
    gain = math.fsum(max(0., x) for x in d)
    loss = math.fsum(max(0., -x) for x in d)
    same = sum(a.results[i][1] == b.results[i][1] for i in ids)
    return (f"{a.label} vs {b.label}: {len(wins)} wins, {len(losses)} losses, "
            f"{same} identical submissions, total gains {gain:.5f}, losses {loss:.5f}. "
            f"Win cases {wins[:10]}, loss cases {losses[:10]}.")


def gaps(best, pool, ids):
    upper = {i: max(c.score(i) for c in pool) for i in ids}
    recover = math.fsum(upper[i] - best.score(i) for i in ids)
    common = math.fsum(1 - upper[i] for i in ids)
    return upper, recover, common


def diagnostics(best, pool, cases, ids, fresh, turn):
    others = [c for c in pool if c is not best]
    parts = ["MATCHED DEVELOPMENT RESULTS", best.summary(ids)]
    if best.log:
        parts.append("End of printed output:\n" + best.log)
    gains = {}
    for c in others:
        gains[c] = math.fsum(max(0., c.score(i) - best.score(i)) for i in ids)
        parts.extend([c.summary(ids), paired(c, best, ids)])
    for c in pool:
        if c.parent in pool and (c.controlled or c.parent is not best):
            kind = "FLAG ONLY" if c.controlled else "REVISION, potentially many changes"
            parts.append(kind + "\n" + paired(c, c.parent, ids))
    if fresh:
        new = set(fresh)
        earlier = [i for i in ids if i not in new]
        parts.append(f"Newly revealed batch {fresh}. Prior drafts were written before "
                     "these cases were revealed. Small samples are noisy.\n" +
                     "\n".join(f"{c.label}: earlier {c.mean(earlier):.5f}, "
                               f"new {c.mean(fresh):.5f}" for c in pool))
    upper, recover, common = gaps(best, pool, ids)
    parts.append(f"Total incumbent shortfall {recover+common:.5f}. An oracle choosing "
                 f"among drafts per case recovers {recover:.5f}, leaving {common:.5f}. "
                 "No oracle is available at inference. Scores alone do not explain causes.")
    if len(ids) <= 100:
        parts.append("Case, input characters, scores in order " +
                     ", ".join(c.label for c in pool) + "\n" +
                     encode([[i, len(cases.x[i])] + [round(c.score(i), 6) for c in pool]
                             for i in sorted(ids, key=lambda j: len(cases.x[j]))]))

    failed = [i for i in ids if best.score(i) < 1 - EPS]
    chosen = []
    chosen_set = set()

    def add(i, reason):
        if i is not None and i not in chosen_set:
            chosen.append((i, reason))
            chosen_set.add(i)

    def smallest(group):
        return min(group, key=lambda i: cases.size[i], default=None)

    if failed:
        shared = [i for i in failed if upper[i] < 1 - EPS]
        wins = [i for i in failed if upper[i] > best.score(i) + EPS]
        if best.errors:
            add(smallest(i for i in failed if best.results[i][1] is None),
                "missing submission, check error")
        add(min((i for i in fresh if i in failed),
                key=lambda i: (best.score(i), cases.size[i]), default=None),
            "new counterexample")
        add(smallest(shared), "small shared loss")
        add(max(wins, key=lambda i: (upper[i]-best.score(i), -cases.size[i]),
                default=None), "largest recoverable gap")
        add(min(shared, key=lambda i: (upper[i], cases.size[i]), default=None),
            "low credit across drafts")
        add(smallest(i for i in failed if best.score(i) > EPS), "partial credit")
        if others:
            rival = max(others, key=lambda c: gains[c])
            reverse = [i for i in ids if best.score(i) > rival.score(i) + EPS]
            add(max(reverse, key=lambda i: (best.score(i)-rival.score(i), -cases.size[i]),
                    default=None), f"regression risk for {rival.label}")
        for i, _ in chosen[:2]:
            success = [j for j in ids if best.score(j) > best.score(i) + EPS
                       and cases.shape[j] == cases.shape[i]]
            add(min(success, key=lambda j: (abs(len(cases.x[j])-len(cases.x[i])),
                                             -best.score(j)), default=None),
                f"higher credit, similar structure to {i}")
        add(max(failed, key=lambda i: len(cases.x[i])), "large failed input")
        groups = collections.defaultdict(list)
        for i in failed:
            pattern = tuple(round(c.score(i), 1) for c in pool)
            groups[cases.shape[i], pattern].append(i)
        for group in sorted(groups.values(), key=len, reverse=True):
            group.sort(key=lambda i: cases.size[i])
            add(group[turn % len(group)], "additional failure pattern")
        for i in sorted(failed, key=lambda j: (best.score(j), cases.size[j])):
            add(i, "additional loss")

    room = 19500
    shown = []
    if chosen:
        parts.append("CONTRASTING CASES. Interpret reference differences under the "
                     "objective. Structural similarity is approximate.")
    for i, reason in chosen:
        if room < 700 or len(shown) >= 13:
            break
        score, submitted = best.results[i]
        better = [c for c in others if c.score(i) > score + EPS]
        rival = (max(better, key=lambda c: c.score(i)) if better else
                 min(others, key=lambda c: c.score(i), default=None))
        extra = ""
        if rival and abs(rival.score(i)-score) > EPS:
            extra = (f"\n{rival.label} earned {rival.score(i):.7g}, submitted "
                     + clip(encode(rival.results[i][1]), 1000))
        if cases.size[i] > 2000 and score < 1 - EPS:
            extra += "\nReference comparison: " + clip(
                mismatch(cases.data[i]["answer"], submitted), 700)
        limit = min(4400, max(200, (room - len(extra) - 180) * 2 // 3))
        block = (reason + "\n" + cases.block(i, limit)
                 + f"\n{best.label} earned {score:.7g}, submitted "
                 + clip(encode(submitted), min(1700, max(180, limit // 2))) + extra)
        if len(block) <= room:
            parts.append(block)
            shown.append(i)
            room -= len(block) + 2

    ordered = sorted(others, key=lambda c: (gains[c], c.mean(ids)), reverse=True)
    room = 22000
    full_given = False
    for c in ordered:
        relative = c.parent is best and c.controlled or best.parent is c and best.controlled
        limit = min(room, 4500 if full_given else 16500)
        source = comparison_source(best, c, limit)
        if len(source) <= room:
            parts.append("OTHER DRAFT " + c.label + "\n" + source)
            room -= len(source)
            if not relative and len(source) > 2000:
                full_given = True
    return "\n\n".join(parts), shown, recover, common


FIRST = """Develop a strong solver from first principles. Identify the central obstacle.
Compare several feasible approaches internally and implement the strongest. Account
for hard cases from the outset. Preserve useful behavior in supplied starting code."""

INDEPENDENT = """This is an independent algorithm discovery call. No generated code or
scores are shown. Derive the task yourself. Seek a formulation an obvious direct
solution would miss. Consider inversion, decomposition, a reduction to a standard
algorithm, a different state space, or competing generative explanations. Derive
what the examples actually constrain. Implement the strongest complete approach
you can justify. Do not sacrifice expected score merely for novelty."""

CHALLENGE = """Independent challenge. Earlier implementations have substantial common
losses. Their code and predictions are deliberately withheld to avoid anchoring.
Some examples below were selected because earlier solvers struggled. That selection
is biased. Derive a fresh approach from the rules and test your reasoning against
these examples. Look especially for a misleading natural assumption, a stronger
representation, a tractable exact subproblem or a more faithful inference model.
Deliver a complete competitive solver."""

REPAIR = """Trace a concrete failure through the actual code. Check protocol, validity,
exceptions, complexity and interpretation. Correct the root cause. Replace the
algorithm if warranted. Preserve successful behavior."""

PIVOT = """Much of the measured shortfall remains even with oracle selection among drafts.
Independently rederive the objective. Trace a shared loss and identify a falsifiable
explanation. Compare with nearby successes. Challenge the representation or underlying
assumptions. Develop a stronger algorithm or inference rule where justified. A small
fix is appropriate when it explains the failures. Avoid arbitrary tuning."""

COMBINE = """Study paired wins and regressions. Explain them using properties detectable
at inference. When the objective is computable, generate alternatives and select by
that objective, sharing work and respecting one total deadline. Otherwise derive a
principled decision rule or improve the core method. Do not fit a router to a few
practice cases. Address shared losses too."""

AUDIT = """The incumbent earned full credit on measured cases. Audit correctness on
unseen inputs, hidden edge cases and worst-case runtime. Seek counterexamples to
assumptions including cases outside observed sizes. Preserve working behavior."""

FINAL = """Final development call. Use the evidence to maximize expected new-puzzle
credit. Check changes against regressions and newly revealed failures. Avoid
repeating unsuccessful choices. Verify that every branch returns a valid answer
within budget. If an experiment resolved a choice, use the evidence appropriately."""


def prompt_for(world, cases, visible, initial, pool, best, train, fresh,
               turn, last, mode, experiment, note):
    parts = [SOLVER, "WORLD\n" + (world if isinstance(world, str) else encode(world))]
    shown = []
    if mode in ("independent", "challenge") or best is None:
        base = initial
        parts.append("STARTING FILES\n" + show(base))
        task = {"independent": INDEPENDENT, "challenge": CHALLENGE}.get(mode, FIRST)
        budget = 27500
        if mode == "challenge":
            upper, _, _ = gaps(best, pool, train)
            hard = sorted((i for i in train if upper[i] < 1 - EPS),
                          key=lambda i: (upper[i], cases.size[i]))
            chosen = []
            seen = set()
            for i in hard:
                if cases.shape[i] not in seen:
                    chosen.append(i)
                    seen.add(cases.shape[i])
            selected = set(chosen)
            chosen.extend(i for i in hard if i not in selected)
            blocks = []
            for i in chosen[:7]:
                block = cases.block(i, min(3800, budget - 14000))
                blocks.append(block)
                shown.append(i)
                budget -= len(block) + 2
                if budget < 15000:
                    break
            parts.append("SELECTED CHALLENGES\n" + "\n\n".join(blocks))
    else:
        base = best.files
        parts.append(f"INCUMBENT {best.label} (edits apply here)\n" + show(base))
        budget = 12000
        if train:
            report, shown, recover, common = diagnostics(best, pool, cases, train, fresh, turn)
            parts.append(report)
            if best.errors:
                task = REPAIR
            elif best.mean(train) >= 1 - EPS:
                task = AUDIT
            elif recover > .35 * common:
                task = COMBINE
            else:
                task = PIVOT
                if best.mean(train) < .02:
                    task = REPAIR + "\n" + task
                if last and recover > EPS:
                    task += "\n" + COMBINE
        else:
            task = ("No measurements available. Review the derivation and code carefully. "
                    "Preserve the incumbent unless you can justify the change.")
            budget = 20000
    if visible:
        parts.append("PRACTICE DISTRIBUTION\n" + cases.overview(visible))
        examples = cases.examples(visible, turn, budget, shown)
        if examples:
            parts.append("PRACTICE EXAMPLES\n" + examples)
    if note and mode == "review":
        parts.append("PREVIOUS GENERATION ISSUE\n" + note)
    parts.append("YOUR TASK\n" + task)
    if last and mode == "review":
        parts.append(FINAL)
    if experiment:
        parts.append(EXPERIMENT)
    else:
        parts.append("No separate flag experiment is planned. Activate your preferred method.")
    parts.append("Return complete changed files in the specified format. No outside prose.")
    return "\n\n".join(parts), base


def signature(files):
    return tuple(sorted((k, v.rstrip("\n")) for k, v in files.items()))


def allocation(n, calls, trials, baseline):
    """Budget full panels for primary drafts and affordable experiments."""
    if not n or not calls or not trials:
        return 0, 0, 0
    primary = calls + int(baseline)
    capacity = trials // primary
    if n <= capacity:
        per = n
    else:
        per = max(1, trials // (primary + min(2, calls)))
    held = max(1, per // 4) if per >= 8 and primary >= 2 else 0
    dev = per - held
    late = max(2, dev // 4) if dev >= 12 and calls >= 3 else 0
    return dev - late, late, held


def fresh_race(pool, cases, api, train, unseen):
    """Screen all affordable contenders, then spend surplus on leaders.

    Every comparison uses the same cases for the remaining contenders.
    A failed report cannot improve a candidate by hiding difficult cases.
    """
    ranked = sorted(pool, key=lambda c: rank(c, train), reverse=True)
    if len(ranked) == 1 or not unseen or api.trials_left < 2:
        return ranked[0]
    available = int(api.trials_left)
    k = min(len(ranked), available)
    if available < k * len(unseen):
        k = min(k, max(2, available // 8))
    finalists = ranked[:k]
    size = min(len(unseen), available // k)
    if k > 2 and size < len(unseen) and available >= 8 * k:
        size = max(1, available * 2 // (3 * k))
    fresh = []

    def run(group, batch):
        finished = [c for c in group if c.test(api, cases, batch)]
        if finished:
            fresh.extend(batch)
            return finished
        # A service failure affecting everyone leaves earlier evidence intact.
        return group

    def key(c):
        weight = 1 + min(.5, len(fresh) / max(1, len(train)))
        total = c.mean(train)*len(train) + weight*c.mean(fresh)*len(fresh)
        return (round(total, 10), not c.errors, round(c.mean(fresh), 12),
                sum(c.score(i) > EPS for i in train + fresh), -c.size)

    finalists = run(finalists, unseen[:size])
    finalists.sort(key=key, reverse=True)
    if len(finalists) >= 2 and len(unseen) > size and api.trials_left >= 2:
        more = unseen[size:size + int(api.trials_left)//2]
        finalists = run(finalists[:2], more)
    return max(finalists, key=key)


def improve(files, world, practice, api):
    calls = max(0, int(api.calls_left))
    if not calls:
        return files
    cases = Cases(practice)
    order = cases.order()
    trials = max(0, int(api.trials_left))
    baseline = bool(order) and not validate(files) and trials >= calls + 1
    size, late, held = allocation(len(order), calls, trials, baseline)
    train = order[:size]
    unseen = order[size:]
    pool = []
    seen = {}
    note = ""
    generated = 0
    independent_done = False
    audited = False
    challenged = False

    def evaluate(draft, label, parent=None, controlled=False):
        key = signature(draft)
        if key in seen:
            return None
        c = Candidate(draft, label, parent, controlled)
        if train and not c.test(api, cases, train):
            return c
        seen[key] = c
        pool.append(c)
        return c

    if baseline:
        evaluate(files, "Starting solver")

    for turn in range(calls):
        if api.calls_left <= 0:
            break
        if train and api.trials_left < len(train):
            if pool:
                break
            train, unseen = [], []
            late = held = 0
        remaining = min(calls-turn-1, max(0, int(api.calls_left)-1))
        best = (max(pool, key=lambda c: rank(c, train)) if pool and train
                else pool[-1] if pool else None)
        perfect = bool(best and train and not best.errors and
                       all(best.score(i) >= 1-EPS for i in train))
        fresh = []

        # Reveal a matched batch before the last revision or an early audit.
        # Count every incumbent, every future primary and the selection reserve.
        if train and pool and unseen and (remaining == 0 or perfect):
            slots = len(pool) + remaining + 1
            spare = int(api.trials_left) - (remaining+1)*len(train) - slots*held
            wanted = late
            if perfect:
                wanted = max(wanted, max(2, len(train)//2))
            count = min(wanted, max(0, len(unseen)-held), max(0, spare//slots))
            if count:
                batch = unseen[:count]
                completed = [c.test(api, cases, batch) for c in pool]
                # Never expose a partially tested cohort as unseen selection data.
                unseen = unseen[count:]
                late = max(0, late-count)
                if all(completed):
                    fresh = batch
                    train += batch
                    best = max(pool, key=lambda c: rank(c, train))
                    perfect = not best.errors and all(
                        best.score(i) >= 1-EPS for i in train)

        if perfect and audited and not note and (independent_done or remaining == 0):
            break

        mode = "review"
        if generated and train and remaining >= 1 and not note:
            if not independent_done and (not perfect or audited):
                mode = "independent"
            elif independent_done and not challenged and not perfect and not best.errors:
                upper, recover, common = gaps(best, pool, train)
                shared = sum(upper[i] < 1-EPS for i in train)
                # Preserve a feedback-driven revision after independent discovery.
                if (shared >= 3 and common >= .18*len(train)
                        and recover < .15*common and best.mean(train) >= .02):
                    mode = "challenge"

        slots = len(pool) + remaining + 2
        reserve = (remaining + 2)*len(train) + slots*(late + held)
        experiment = bool(train and not perfect and api.trials_left >= reserve)
        prompt, base = prompt_for(world, cases, train or order, files, pool, best,
                                  train, fresh, turn, remaining == 0, mode, experiment, note)
        try:
            reply = api.ask(prompt)
        except Exception as exc:
            note = "Generation failed. " + clip(str(exc), 500)
            continue
        draft, problem = parse(reply, base)
        if problem:
            note = problem + "\nReturn a complete corrected implementation."
            if isinstance(reply, str) and reply:
                note += "\nRejected reply excerpt:\n" + clip(reply, 8000)
            continue
        parent = best if mode == "review" else None
        c = evaluate(draft, f"Draft {turn+1}", parent)
        if c is not None and c not in pool:
            note = ("Trial failed: " + clip(c.errors, 1200) +
                    "\nUntested or incomplete draft:\n" + clip(show(draft), 8000))
            continue
        if mode == "independent":
            independent_done = True
        if mode == "challenge":
            challenged = True
        if perfect and mode == "review":
            audited = True
        if c is None:
            if not train:
                # A review can deliberately revert to an earlier draft.
                prior = seen[signature(draft)]
                pool.remove(prior)
                pool.append(prior)
            note = ("" if perfect else
                    "This implementation was already proposed. Reconsider the main "
                    "obstacle and make a substantive improvement.")
            continue
        generated += 1
        note = ""
        if experiment and c.mean(train) < 1-EPS:
            variant = alternative(draft)
            if variant is not None:
                evaluate(variant, f"Draft {turn+1} reversed flag", c, True)

    if not pool:
        return files
    if not train:
        return pool[-1].files
    return fresh_race(pool, cases, api, train, unseen).files


def job_summary(record):
    raw = encode(record)
    if len(raw) <= 18000:
        return raw
    if not isinstance(record, dict):
        return clip(raw, 18000)
    summary = {}
    for k, v in record.items():
        if k == "drafts" and isinstance(v, list):
            summary[k] = [
                {name: clip(value, 700) if isinstance(value, (dict, list, str)) else value
                 for name, value in d.items()
                 if name in ("score", "error", "puzzles", "time", "label", "trials",
                             "parent", "method", "description")}
                if isinstance(d, dict) else clip(d, 500) for d in v[:45]]
        else:
            summary[k] = clip(v, 2400) if isinstance(v, (dict, list, str)) else v
    return clip(encode(summary), 18000)


DESIGN = """Design a meaningful successor. Identify the main limits on expected solver
quality and distinguish evidence from speculation. Aggregate scores alone cannot identify
algorithms, individual failures or causes of improvement. Consider independent algorithm
discovery, informative counterexamples, controlled experiments, practice allocation and
generalization. Preserve effective mechanisms. Trace the actual call and trial schedule
before changing it. Choose improvements whose benefits justify their complexity.
Keep the successor able to improve itself. Be concise and finish every file, including
its closing delimiter."""

REVIEW = """Act as a critical independent reviewer of the complete current draft below.
Trace actual behavior with the stated budgets, small and large practice sets, malformed
generations, ties, partial credit, runtime errors and exhausted trials. Check prompt
construction, parsing, evidence exposure, selection fairness and preservation of the
successor-writing contract. Fix concrete mistakes and make high-confidence improvements.
Avoid gratuitous changes. Return complete changed files. If no changes are warranted,
reproduce the current improve.py unchanged."""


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
    accepted = False
    for _ in range(max(0, int(api.calls_left))):
        if api.calls_left <= 0:
            break
        parts = [task, REVIEW if accepted else DESIGN,
                 "CURRENT PROGRAM\n" + show(current), evidence]
        if issue:
            parts.append(issue)
        parts.append("Preserve both entry points and a complete self-contained successor "
                     "prompt. Return complete changed files in the required format.")
        try:
            reply = api.ask("\n\n".join(parts))
        except Exception as exc:
            issue = "Generation failed. " + clip(str(exc), 500)
            continue
        draft, problem = parse(reply, current, successor=True)
        if problem:
            issue = ("Previous proposal rejected: " + problem +
                     "\nUse the current program as base. Keep the successor compact "
                     "and include all required functions and closing markers.")
            if isinstance(reply, str) and reply and "Truncated" not in problem:
                issue += "\nRejected proposal excerpt:\n" + clip(reply, 5000)
            continue
        current = draft
        accepted = True
        issue = ""
    return current
