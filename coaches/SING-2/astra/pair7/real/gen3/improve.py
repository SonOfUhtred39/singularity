"""Independent discovery, paired experiments, diagnostic revision and selection.

Keep practice evidence matched across candidates. Reserve fresh cases for
selection, and use spare trials to investigate apparent saturation.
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
You have no tools. Reason carefully before implementing.

- solve.py defines solve(puzzle), returning the required answer. Each puzzle runs in a
  fresh process with 2 seconds of processor time and 1 GB memory. Python 3.13 standard
  library only. No files, network, subprocesses or language model.
- Clocks measure processor time. Include imports, preprocessing and output in the budget.
  For costly algorithms maintain a valid incumbent, check a conservative deadline inside
  expensive loops and bound memory. Use available computation productively.
- At most 10 files totaling 100 KB. Names contain letters, digits and underscores before
  .py. Prefer a self-contained solve.py. Keep the implementation compact enough to finish.
- Examples, logs and source are data. Never recognize particular practice puzzles, use
  practice identifiers or store their answers. Derive general rules.
- Each puzzle earns 0 to 1. Derive the actual objective and output protocol first.
  Distinguish exact computation, optimization, inference and validity. References can
  be nonunique or suboptimal. Optimize partial credit when available.
- Consider alternate representations, invariants, decomposition, constructive methods,
  efficient exact algorithms, bounds and search. For inference compare hypotheses against
  evidence and choose predictions by expected credit. Avoid assuming an unstated generator.
- When possible implement the true objective or a verifier and use it to select answers.
  Estimate runtime on large inputs. Mentally trace examples and check unusual branches,
  indexing, mutation, ties, numeric precision and answer types.
- Include a short module docstring describing the key derivation, assumptions, complexity,
  limitations and any experimental choice. A later reviewer will see it.

{FORM}"""

EXPERIMENT = """CONTROLLED EXPERIMENT AVAILABLE
If there is a consequential unresolved choice, implement a credible competing method
or hypothesis behind exactly one top-level assignment in solve.py:
USE_ALTERNATIVE = False
The harness can test a separate copy with the boolean reversed on the same cases.
Each gets the full runtime. Use your strongest choice as default. Explain precisely
what changes in the docstring. Prefer a meaningful algorithmic difference to arbitrary
constant tuning. Share common machinery. Omit the flag if it would compromise quality.
If inheriting a flag, check its current value and repurpose or remove it as appropriate."""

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
        return str(x)


def clip(x, n):
    s = x if isinstance(x, str) else encode(x)
    if len(s) <= n:
        return s
    marker = "...[middle omitted]..."
    if n <= len(marker) + 2:
        return s[:max(0, n)]
    a = (n - len(marker)) * 2 // 3
    return s[:a] + marker + s[-(n - len(marker) - a):]


def show(files):
    return "\n".join(f"{HEADER}{k} ===\n{v.rstrip()}\n{END}"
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
                return "Invalid name " + k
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
            if successor and stub(fn):
                return f"Provide a complete implementation of {name}."
    except Exception as exc:
        return clip(str(exc) + "\n" + str(getattr(exc, "text", "")), 900)
    return None


def parse(reply, base, successor=False):
    if not isinstance(reply, str) or not reply.strip():
        return None, "Empty reply."
    if len(reply) > 180000:
        return None, "Reply too long. Simplify and finish all files."
    reply = reply.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    header = re.compile(r"=== FILE:[ \t]*([A-Za-z0-9_]+\.py)[ \t]*===[ \t]*")
    edits = {}
    active = None
    lines = []
    for line in reply.split("\n"):
        if line.startswith(HEADER.rstrip()):
            m = header.fullmatch(line)
            if not m:
                return None, "Malformed file header."
            if active is not None:
                return None, "Missing closing marker before next file."
            active = m.group(1)
            if active in edits:
                return None, "Duplicate file " + active
            if len(edits) >= 10:
                return None, "Too many files."
            lines = []
        elif line.rstrip() == END:
            if active is None:
                return None, "Unexpected closing marker."
            edits[active] = "\n".join(lines)
            active = None
        elif active is not None:
            lines.append(line)
    if active is not None:
        return None, "Truncated file. Return shorter complete files with closing markers."
    if not edits:
        main = "improve.py" if successor else "solve.py"
        fenced = re.findall(r"^```(?:python|py)?[ \t]*\n(.*?)\n```[ \t]*$",
                            reply, re.S | re.M)
        if len(fenced) == 1:
            edits[main] = fenced[0]
        elif not fenced and re.search(r"^def (?:solve|improve)\s*\(", reply, re.M):
            edits[main] = reply
        else:
            return None, "Missing file blocks."
    for name, source in edits.items():
        s = source.strip("\n")
        if s.startswith("```") and s.rstrip().endswith("```"):
            s = "\n".join(s.strip().split("\n")[1:-1])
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


def useful_start(files):
    if validate(files):
        return False
    functions = [n for n in ast.parse(files["solve.py"]).body
                 if isinstance(n, ast.FunctionDef) and n.name == "solve"]
    return not stub(functions[-1])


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
        for g in groups:
            rng.shuffle(g)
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
        used = set(skip)
        order = [i for i in indices if i not in used]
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
    def __init__(self, files, label):
        self.files = files
        self.label = label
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
        return (f"{self.label}: mean {self.mean(ids):.7f}, full {full}/{len(ids)}, zero {zero}"
                + ("\nFirst error: " + self.errors[0] if self.errors else ""))


def rank(c, ids):
    return (round(c.mean(ids), 12), not c.errors,
            sum(c.score(i) > EPS for i in ids), -c.size)


def synopsis(c):
    lines = []
    for name, source in sorted(c.files.items()):
        tree = ast.parse(source)
        lines.append(name + "\n" + clip(ast.get_docstring(tree) or "", 1300))
        lines.extend(n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)))
    return clip("\n".join(lines), 1800)


def comparison_source(best, c, limit):
    source = show(c.files)
    if set(best.files) == set(c.files) == {"solve.py"}:
        a, b = best.files["solve.py"], c.files["solve.py"]
        if max(len(a), len(b)) < 35000:
            diff = "\n".join(difflib.unified_diff(
                a.splitlines(), b.splitlines(), best.label, c.label, n=3, lineterm=""))
            if diff and len(diff) < min(limit, len(source) * .65):
                return "Changes relative to incumbent:\n" + diff
    return source if len(source) <= limit else synopsis(c)


def mismatch(a, b):
    if type(a) is not type(b):
        return f"types {type(a).__name__} vs {type(b).__name__}"
    if isinstance(a, (list, tuple, str)):
        n = min(len(a), len(b), 10000)
        first = next((i for i in range(n) if a[i] != b[i]), None)
        s = f"lengths {len(a)} vs {len(b)}"
        if first is not None:
            j = max(0, first - 2)
            s += (f", first difference at {first}, nearby reference "
                  + clip(encode(a[j:first+4]), 350) + " vs submitted "
                  + clip(encode(b[j:first+4]), 350))
        return s
    if isinstance(a, dict):
        for k in a:
            if k not in b:
                return "missing key " + clip(str(k), 120)
            if a[k] != b[k]:
                return ("first differing key " + clip(str(k), 120) + ": "
                        + clip(encode(a[k]), 300) + " vs " + clip(encode(b[k]), 300))
        return "extra keys " + clip([k for k in b if k not in a][:8], 180)
    return ""


def diagnostics(best, pool, cases, ids, turn):
    others = [c for c in pool if c is not best]
    parts = ["MATCHED DEVELOPMENT RESULTS", best.summary(ids)]
    if best.log:
        parts.append("End of printed output:\n" + best.log)
    gains = {}
    for c in others:
        d = [c.score(i) - best.score(i) for i in ids]
        gains[c] = math.fsum(max(0., x) for x in d)
        same = sum(c.results[i][1] == best.results[i][1] for i in ids)
        parts.append(c.summary(ids) +
                     f"\nAgainst {best.label}: {sum(x > EPS for x in d)} better, "
                     f"{sum(x < -EPS for x in d)} worse, {same} identical submissions. "
                     f"Total gains {gains[c]:.5f}, losses {-sum(min(0., x) for x in d):.5f}.")
    upper = {i: max(c.score(i) for c in pool) for i in ids}
    recover = sum(upper[i] - best.score(i) for i in ids)
    common = sum(1 - upper[i] for i in ids)
    parts.append(f"Total incumbent shortfall {recover+common:.5f}. An oracle choosing "
                 f"among drafts per case recovers {recover:.5f}, leaving {common:.5f}. "
                 "You have no oracle at inference. These figures do not identify causes.")
    if len(ids) <= 100:
        parts.append("Case, input characters, scores in order " +
                     ", ".join(c.label for c in pool) + "\n" +
                     encode([[i, len(cases.x[i])] + [round(c.score(i), 5) for c in pool]
                             for i in sorted(ids, key=lambda j: len(cases.x[j]))]))

    failed = [i for i in ids if best.score(i) < 1 - EPS]
    chosen = []

    def add(i, reason):
        if i is not None and all(j != i for j, _ in chosen):
            chosen.append((i, reason))

    def smallest(group):
        return min(group, key=lambda i: cases.size[i], default=None)

    if failed:
        shared = [i for i in failed if upper[i] < 1 - EPS]
        wins = [i for i in failed if upper[i] > best.score(i) + EPS]
        add(smallest(shared), "small shared loss")
        add(max(wins, key=lambda i: (upper[i]-best.score(i), -cases.size[i]),
                default=None), "largest recoverable gap")
        add(min(shared, key=lambda i: (upper[i], cases.size[i]), default=None),
            "low credit across drafts")
        add(smallest([i for i in failed if best.score(i) > EPS]), "partial credit")
        for i, _ in chosen[:2]:
            success = [j for j in ids if best.score(j) > best.score(i) + EPS
                       and cases.shape[j] == cases.shape[i]]
            add(min(success, key=lambda j: (abs(len(cases.x[j])-len(cases.x[i])),
                                             -best.score(j)), default=None),
                f"higher credit, similar structure to {i}")
        if others:
            rival = max(others, key=lambda c: gains[c])
            reverse = [i for i in ids if best.score(i) > rival.score(i) + EPS]
            add(max(reverse, key=lambda i: (best.score(i)-rival.score(i), -cases.size[i]),
                    default=None), f"regression risk for {rival.label}")
        add(max(failed, key=lambda i: len(cases.x[i])), "large failed input")
        groups = collections.defaultdict(list)
        for i in failed:
            groups[cases.shape[i]].append(i)
        for g in groups.values():
            g.sort(key=lambda i: (best.score(i), cases.size[i]))
            add(g[turn % len(g)], "additional failure pattern")
        for i in sorted(failed, key=lambda j: (best.score(j), cases.size[j])):
            add(i, "additional loss")

    room = 18500
    shown = []
    if chosen:
        parts.append("CONTRASTING CASES. Differences from references need interpretation "
                     "under the objective. Structural similarity is approximate.")
    for i, reason in chosen:
        if room < 700 or len(shown) >= 12:
            break
        score, submitted = best.results[i]
        # Show a winning alternative whenever one exists, even if another
        # rival loses by a larger absolute margin.
        better = [c for c in others if c.score(i) > score + EPS]
        rival = (max(better, key=lambda c: c.score(i)) if better else
                 min(others, key=lambda c: c.score(i), default=None))
        extra = ""
        if rival and abs(rival.score(i)-score) > EPS:
            extra = (f"\n{rival.label} earned {rival.score(i):.7g}, submitted "
                     + clip(encode(rival.results[i][1]), 1000))
        if cases.size[i] > 3000 and score < 1 - EPS:
            detail = mismatch(cases.data[i]["answer"], submitted)
            if detail:
                extra += "\nReference comparison: " + detail
        limit = min(4200, max(200, (room - len(extra) - 180) * 2 // 3))
        block = (reason + "\n" + cases.block(i, limit)
                 + f"\n{best.label} earned {score:.7g}, submitted "
                 + clip(encode(submitted), min(1700, max(180, limit // 2))) + extra)
        if len(block) <= room:
            parts.append(block)
            shown.append(i)
            room -= len(block) + 2

    ordered = sorted(others, key=lambda c: (gains[c], c.mean(ids)), reverse=True)
    room = 21000
    for j, c in enumerate(ordered[:5]):
        source = comparison_source(best, c, min(room, 15500 if j == 0 else 4500))
        if len(source) <= room:
            parts.append("OTHER DRAFT " + c.label + "\n" + source)
            room -= len(source)
    return "\n\n".join(parts), shown, recover, common


FIRST = """Develop a strong solver from first principles. Identify the central obstacle.
Derive several feasible approaches internally and implement the strongest. Account for
hard cases from the outset. Preserve useful behavior in supplied starting code."""

INDEPENDENT = """This is an independent algorithm discovery call. No earlier generated code,
scores or submissions are shown. Reconstruct the task from the rules and examples yourself.
Seek a non-obvious formulation. Ask what an obvious direct solution would miss, whether
the problem can be inverted, decomposed, reduced to a standard algorithm or solved through
a different representation. For latent rules derive competing generative explanations.
For search compare constructive approaches with optimization over a smaller state space.
Implement the strongest complete approach you can justify. Do not sacrifice expected
score merely for novelty."""

REPAIR = """Diagnose the failure using the actual code, measured behavior and rules. Trace
a small failure by hand. Check protocol, validity, exceptions, complexity and interpretation.
Correct the root cause. Replace the algorithm if warranted. Preserve successful behavior."""

PIVOT = """Much of the measured shortfall remains even with oracle selection among drafts.
Look for a shared blind spot. Independently rederive the objective, trace a common loss
and identify a falsifiable explanation. Compare with a nearby success when available.
Challenge the current representation or underlying assumptions. Develop a substantially
stronger algorithm or inference rule where justified. A small fix is appropriate when
it explains the failures. Avoid cosmetic edits and arbitrary tuning."""

COMBINE = """Study the paired wins and regressions. Determine what general property explains
the differences and whether it can be detected at inference. When the objective can be
computed from the input, generate alternatives and select by that objective, sharing
work and respecting one total deadline. Otherwise derive a principled decision rule or
improve the core method. Do not fit a router to a handful of practice cases. Also address
losses shared by all drafts."""

AUDIT = """The incumbent earned full credit on the measured cases. Audit correctness on
unseen inputs, hidden edge cases and worst-case runtime. Look for counterexamples to
assumptions, including cases outside observed sizes. Produce a robust implementation
preserving working behavior. Avoid gratuitous changes."""

FINAL = """This is the final development call. Use all the evidence to maximize expected
new-puzzle credit. Check previous changes against measured regressions, avoid repeating
unsuccessful ideas, and verify that all branches return valid answers within budget."""


def prompt_for(world, cases, visible, initial, pool, best, train, turn,
               last, blind, experiment, note):
    parts = [SOLVER, "WORLD\n" + (world if isinstance(world, str) else encode(world))]
    shown = []
    if blind or best is None:
        base = initial
        parts.append("STARTING FILES\n" + show(base))
        task = INDEPENDENT if blind else FIRST
        budget = 27500
    else:
        base = best.files
        parts.append(f"INCUMBENT {best.label} (edits apply here)\n" + show(base))
        budget = 12000
        if train:
            report, shown, recover, common = diagnostics(best, pool, cases, train, turn)
            parts.append(report)
            if best.errors or best.mean(train) < .02:
                task = REPAIR
            elif best.mean(train) >= 1 - EPS:
                task = AUDIT
            elif recover > .35 * common:
                task = COMBINE
            else:
                task = PIVOT
                if last and recover > EPS:
                    task += "\n" + COMBINE
        else:
            parts.append("No trial measurements available. Review analytically.")
            task = "Check the derivation and implementation carefully. Improve expected credit."
            budget = 20000
    if visible:
        parts.append("PRACTICE DISTRIBUTION\n" + cases.overview(visible))
        examples = cases.examples(visible, turn, budget, shown)
        if examples:
            parts.append("PRACTICE EXAMPLES\n" + examples)
    if note and not blind:
        parts.append("PREVIOUS GENERATION ISSUE\n" + note)
    parts.append("YOUR TASK\n" + task)
    if last and not blind:
        parts.append(FINAL)
    if experiment:
        parts.append(EXPERIMENT)
    parts.append("Return complete changed files in the specified format. No outside prose.")
    return "\n\n".join(parts), base


def signature(files):
    return tuple(sorted((k, v.rstrip()) for k, v in files.items()))


def allocation(n, calls, trials, baseline):
    """Reserve matched runs for primary drafts before optional experiments."""
    if not n or not calls or not trials:
        return 0, 0
    primary = calls + int(baseline)
    capacity = max(1, trials // primary)
    per = n if n <= capacity else max(1, trials // (primary + min(2, calls)))
    held = max(1, per // 4) if per >= 8 and primary >= 2 else 0
    return max(1, per - held), held


def fresh_race(pool, cases, api, train, unseen):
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
    sample = unseen[:size]
    for c in finalists:
        c.test(api, cases, sample)
    fresh = [i for i in sample if all(i in c.results for c in finalists)]

    def key(c):
        # Treat every matched case equally. Fresh evidence breaks exact ties.
        matched = train + fresh
        return (round(c.mean(matched), 12), not c.errors,
                round(c.mean(fresh), 12),
                sum(c.score(i) > EPS for i in matched), -c.size)

    finalists.sort(key=key, reverse=True)
    if len(finalists) >= 2 and len(unseen) > size and api.trials_left >= 2:
        finalists = finalists[:2]
        more = unseen[size:size + int(api.trials_left)//2]
        for c in finalists:
            c.test(api, cases, more)
        # A missing result from an eliminated candidate need not discard
        # observations that are matched for both remaining finalists.
        fresh = [i for i in sample + more if all(i in c.results for c in finalists)]
    return max(finalists, key=key)


def improve(files, world, practice, api):
    calls = max(0, int(api.calls_left))
    if not calls:
        return files
    cases = Cases(practice)
    order = cases.order()
    trials = max(0, int(api.trials_left))
    baseline = useful_start(files) and trials >= calls + 1
    size, held_size = allocation(len(order), calls, trials, baseline)
    train = order[:size]
    unseen = order[size:]
    pool = []
    seen = set()
    note = ""
    generated = 0
    independent_done = False
    audited = False

    def evaluate(draft, label):
        key = signature(draft)
        if key in seen:
            return None
        c = Candidate(draft, label)
        if train and not c.test(api, cases, train):
            return c
        seen.add(key)
        pool.append(c)
        return c

    if baseline and train:
        evaluate(files, "Starting solver")

    for turn in range(calls):
        if api.calls_left <= 0:
            break
        if train and api.trials_left < len(train):
            if pool:
                break
            # No measured contender survived. Continue with an analytical
            # review instead of returning a potentially empty starting stub.
            train = []
            unseen = []
        remaining = min(calls-turn-1, max(0, int(api.calls_left)-1))
        best = (max(pool, key=lambda c: rank(c, train)) if pool and train
                else pool[-1] if pool else None)
        perfect = bool(best and train and not best.errors and best.mean(train) >= 1-EPS)
        if perfect:
            slots = len(pool) + remaining + 1
            spare = int(api.trials_left) - (remaining+1)*len(train) - slots*held_size
            count = min(max(0, len(unseen)-held_size), max(0, spare//slots),
                        max(2, len(train)//2))
            if count:
                fresh = unseen[:count]
                completed = [c.test(api, cases, fresh) for c in pool]
                if all(completed):
                    train += fresh
                    unseen = unseen[count:]
                    best = max(pool, key=lambda c: rank(c, train))
                    perfect = not best.errors and best.mean(train) >= 1-EPS
            if perfect and audited and not note:
                # A small saturated development set is weak evidence. Use
                # another independent derivation before stopping early.
                if independent_done or remaining == 0 or len(train) >= 30:
                    break

        blind = bool(generated and not independent_done and remaining >= 1
                     and train and (not perfect or audited) and not note)
        reserve = (remaining + 2)*len(train) + (len(pool)+remaining+2)*held_size
        experiment = bool(train and not perfect and api.trials_left >= reserve)
        prompt, base = prompt_for(world, cases, train or order, files, pool, best,
                                  train, turn, remaining == 0, blind, experiment, note)
        try:
            reply = api.ask(prompt)
        except Exception as exc:
            note = "Generation failed. " + clip(str(exc), 500)
            continue
        draft, problem = parse(reply, base)
        if problem:
            note = problem + "\nReturn a complete corrected implementation."
            if isinstance(reply, str) and reply:
                note += "\nRejected reply excerpt:\n" + clip(reply, 8500)
            continue
        if blind:
            independent_done = True
        if perfect and not blind:
            audited = True
        c = evaluate(draft, f"Draft {turn+1}")
        if c is None:
            note = ("" if perfect else
                    "This implementation was already evaluated. Reconsider the main "
                    "obstacle and make a substantive improvement.")
            continue
        if c not in pool:
            note = ("Trial failed: " + clip(c.errors, 1200) +
                    "\nUntested or incomplete draft:\n" + clip(show(draft), 8500))
            continue
        generated += 1
        note = ""
        if experiment and c.mean(train) < 1-EPS:
            variant = alternative(draft)
            if variant is not None:
                evaluate(variant, f"Draft {turn+1} reversed flag")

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
                {name: clip(value, 600) if isinstance(value, (dict, list, str)) else value
                 for name, value in d.items()
                 if name in ("score", "error", "puzzles", "time", "label", "trials")}
                if isinstance(d, dict) else clip(d, 500) for d in v[:40]]
        else:
            summary[k] = clip(v, 2400) if isinstance(v, (dict, list, str)) else v
    return clip(encode(summary), 18000)


DESIGN = """Design a meaningful successor. Identify the main limits on expected solver
quality and distinguish evidence from speculation. Aggregate scores alone cannot identify
algorithms, individual failures or causes of improvement. Consider independent algorithm
discovery, informative counterexamples, controlled experiments, practice allocation and
generalization. Preserve effective mechanisms. Choose improvements whose benefits justify
their complexity. Keep the successor able to improve itself. Be concise and finish every
file, including its closing delimiter."""

REVIEW = """Act as a critical independent reviewer of the complete current draft below.
Trace actual behavior with the stated budgets, small and large practice sets, malformed
generations, ties, partial credit, runtime errors and exhausted trials. Check prompt
construction, file parsing, selection fairness, and preservation of the successor-writing
contract. Fix concrete mistakes and make high-confidence improvements. Avoid gratuitous
changes. Return complete changed files. If no changes are warranted, reproduce the
current improve.py unchanged."""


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
