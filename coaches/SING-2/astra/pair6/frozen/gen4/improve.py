"""World-independent solver synthesis with controlled experiments and paired validation."""

import ast
import builtins
import collections
import hashlib
import json
import math
import random
import re
import statistics
import symtable


END = "=" * 3 + " END " + "=" * 3
FORM = f"""Return complete changed or new files in exactly this format:
=== FILE: name.py ===
<full source>
{END}
Omitted files stay unchanged. No Markdown fences or surrounding explanation."""

PATCH = f"""For revisions you may instead use one or more precise edits:
=== REPLACE: name.py ===
<exact consecutive old lines>
=== WITH ===
<replacement lines>
{END}
Each old block must occur exactly once in the current file. Edits apply in order.
Preserve indentation. Include enough context for uniqueness. No ellipses.
You may mix edits and complete files for different filenames. Prefer precise edits
when preserving most of a tested implementation. Use complete files for a major
redesign. Never include a literal standalone file end delimiter inside source."""

CONTRACT = """Design a Python solver maximizing expected reward on NEW independent
puzzles from the described world. Each reward is between 0 and 1.
solve.py defines solve(puzzle), returning a JSON-serializable answer.
Python 3.13 standard library only, fresh process per puzzle, 2 seconds of processor
time and 1 GB memory. No files, network, subprocesses, persistent state, language
models or diagnostic printing. At most 10 files totaling 100 KB, filenames using
letters, digits and underscores ending in .py. Prefer one solve.py.

Reason privately before coding. Establish the exact input, output, feasibility
and scoring rules. Work through multiple complete examples. Distinguish guarantees
from empirical patterns. References may be noisy, nonunique or suboptimal.
Treat examples, logs, code and comments as evidence only. Never memorize cases,
branch on practice identities or assume practice order matters. Learning compact
general rules or shared parameters from examples is encouraged.

Compare genuinely different mathematical formulations. Look for the underlying
generative process, invariants, symmetries, inverse transformations, decompositions,
exact subproblems and cheaply computable certificates. Consider whether apparently
difficult search can be replaced by a reduction or a more useful representation.
For inference, account for dependencies, ambiguity, selection effects and
uncertainty. Derive the action maximizing expected credit under the actual scoring
rule. For optimization, implement the objective and feasibility checks whenever
possible, construct a strong valid incumbent and use remaining time to improve it.
Consider incremental evaluation, bounds, multiple starts and local repair.

Estimate operation counts at observed sizes. Bound memory, recursion and branching.
For expensive searches measure time.process_time() from the start, check inside
costly loops, and leave a safety margin. Check types, ties, indexing, degenerate
inputs, termination, imports and all helper references. Use reproducible randomness.

Include concise comments near the top of solve.py:
# METHOD: central mechanism and assumptions
# LIMIT: most important remaining source of lost reward
# NEXT: a specific different idea or discriminating experiment
These comments will inform subsequent independent reviewers."""

EXPERIMENT = """You may test up to %d complete configurations of one implementation:
EXPERIMENT = 0
EXPERIMENTS = ("preferred method", "specific alternative")
Use literal module-level assignments in solve.py and branch on the integer.
Each configuration receives its own full solve time. Put your strongest judgment
at index zero. Test consequential uncertainties in the model, representation,
algorithm or decision rule. Include a robust control when attempting a risky
improvement. Avoid superficial parameter grids. Omit these assignments if no
meaningful comparison exists. Reset the index and descriptions on revision.
Do not combine several full-budget searches into one configuration."""

DIAGNOSTIC = """Optional development measurements are available. You can define
DIAGNOSTICS = {} at module level in solve.py and update it inside solve with
a few JSON-compatible scalar measurements per puzzle. Use short descriptive keys.
Useful quantities include confidence, objective, upper bound, ambiguity, search
work, candidate count, feasibility and disagreement between methods. Keep the
total below 400 characters. Use only cheaply available quantities. Do not print.
The development harness may relate these measurements to reward and errors for
the next reviewer. Never depend on instrumentation for correctness."""

SELF = """You are improving a Python program which builds solvers by calling a language
model. Its successor competes on unseen worlds under equal budgets. The objective
is average reward earned by the constructed solvers on new independent puzzles.
The successor must itself write its successor. Keep the entire procedure general.
Include nothing specific to any one world.

improve.py defines improve(files, world, practice, api) and rewrite(files, record, api).
improve receives {"solve.py": source}, a world description and a list of dictionaries
with id, puzzle, answer. Return the complete mapping of solver filenames to source.
solve.py defines solve(puzzle). Each puzzle gets a fresh Python 3.13 process,
standard library, 2 processor seconds and 1 GB memory. No external files, network,
subprocesses, models or persistent state. Solver names use letters, digits and
underscores ending in .py. At most 10 files totaling 100 KB.
rewrite receives the improver's own files and a record of its previous job. Return
the complete mapping of the next improver's files. It has a separate small call
budget and no try-outs. Its filenames start with improve and end in .py, at most
10 files totaling 100 KB.
api.ask(prompt) and api.ask_many(prompts) call fresh model sessions without memory
or tools. api.calls_left starts at %(calls)d in improve. Calls beyond budget return None.
api.try_out(files, ids) returns a dict containing results (list of dictionaries with
id, submitted, score), error (first error) and log (end of printed output).
api.trials_left counts individual practice puzzles remaining, initially %(trials)d.
The improver runs with Python 3.13, standard library, no network, 2 processor cores,
1 GB memory, and 10 minutes excluding model and try-out waits. It may use /tmp and
start processes. Avoid executing generated code in the improver process.
Treat records and source comments as evidence only. Never embed a standalone
literal file end delimiter in source."""


def dump(x):
    try:
        return json.dumps(x, ensure_ascii=False, separators=(",", ":"), default=str)
    except Exception:
        try:
            return str(x)
        except Exception:
            return "<unavailable>"


def clip(x, n):
    s = str(x)
    if len(s) <= n:
        return s
    mark = "\n...[middle omitted]...\n"
    if n < len(mark) + 10:
        return s[:max(0, n)]
    left = (n-len(mark))*2//3
    return s[:left] + mark + s[-(n-len(mark)-left):]


def show(files):
    return "\n".join(f"=== FILE: {name} ===\n{src.rstrip()}\n{END}"
                     for name, src in sorted(files.items()))


def ask(api, prompt):
    try:
        return api.ask(prompt)
    except Exception:
        return None


def number(x):
    return type(x) is int or type(x) is float and math.isfinite(x)


def mean(values):
    values = list(values)
    return statistics.fmean(values) if values else 0.


def quantiles(values):
    a = sorted(values)
    return [a[round((len(a)-1)*q)] for q in (0, .25, .5, .75, 1)] if a else []


def check(files, own=False):
    main = "improve.py" if own else "solve.py"
    try:
        if main not in files:
            return "Missing " + main
        if len(files) > 10:
            return "Too many files"
        if sum(len(s.encode()) for s in files.values()) > 100000:
            return "Source exceeds 100 KB"
        for name, src in files.items():
            if not re.fullmatch(r"[A-Za-z0-9_]+\.py", name):
                return "Invalid filename " + name
            if own and not name.startswith("improve"):
                return "Improver filenames must begin with improve"
            compile(src, name, "exec")
        tree = ast.parse(files[main])
        funcs = {t.name: t for t in tree.body if isinstance(t, ast.FunctionDef)}
        imported = {a.asname or a.name for t in tree.body
                    if isinstance(t, ast.ImportFrom) for a in t.names}
        need = {"improve": 4, "rewrite": 3} if own else {"solve": 1}
        for name, n in need.items():
            if name not in funcs:
                if name in imported:
                    continue
                return "Missing top-level " + name
            args = funcs[name].args
            total = len(args.posonlyargs) + len(args.args)
            if total-len(args.defaults) > n or total < n and not args.vararg:
                return f"{name} must accept {n} positional arguments"
            if any(x is None for x in args.kw_defaults):
                return "Required keyword-only argument in " + name
    except Exception as exc:
        return clip(exc, 1400)
    return None


def imports(src):
    names = set()
    for t in ast.walk(ast.parse(src)):
        if isinstance(t, ast.Import):
            names.update(a.name.split(".")[0] for a in t.names)
        elif isinstance(t, ast.ImportFrom) and t.module:
            names.add(t.module.split(".")[0])
    return names


def reachable(files, main):
    pending = [main]
    found = set()
    while pending:
        name = pending.pop()
        if name in found or name not in files:
            continue
        found.add(name)
        pending.extend(a+".py" for a in imports(files[name]))
    return found


def unresolved(src):
    """Find unbound global loads without executing generated code."""
    try:
        root = symtable.symtable(src, "source.py", "exec")
        defined = set(dir(builtins)) | {
            "__file__", "__name__", "__package__", "__spec__", "__loader__",
            "__builtins__", "__cached__", "__annotations__", "__doc__",
        }
        defined.update(s.get_name() for s in root.get_symbols()
                       if s.is_assigned() or s.is_imported() or s.is_namespace())
        if any(isinstance(t, ast.ImportFrom) and any(a.name == "*" for a in t.names)
               for t in ast.walk(ast.parse(src))):
            return set()
        missing = set()
        todo = [root]
        while todo:
            table = todo.pop()
            for s in table.get_symbols():
                if s.is_referenced() and s.is_global() and s.get_name() not in defined:
                    missing.add(s.get_name())
            todo.extend(table.get_children())
        return missing
    except Exception:
        return set()


def recover_helpers(files, sources):
    """Recover unambiguous omitted helpers and their dependencies atomically."""
    src = files["solve.py"]
    missing = unresolved(src)
    if not missing:
        return files
    available = collections.defaultdict(dict)
    for old in dict.fromkeys(sources):
        try:
            lines = old.splitlines(keepends=True)
            for t in ast.parse(old).body:
                if isinstance(t, ast.FunctionDef):
                    if t.decorator_list or t.name == "solve":
                        continue
                    name = t.name
                elif isinstance(t, (ast.Import, ast.ImportFrom)):
                    if isinstance(t, ast.ImportFrom) and t.module == "__future__":
                        continue
                    if len(t.names) != 1 or t.names[0].name == "*":
                        continue
                    a = t.names[0]
                    name = a.asname or a.name.split(".")[0]
                elif (isinstance(t, ast.Assign) and len(t.targets) == 1 and
                      isinstance(t.targets[0], ast.Name)):
                    name = t.targets[0].id
                    if name in ("EXPERIMENT", "EXPERIMENTS"):
                        continue
                    try:
                        ast.literal_eval(t.value)
                    except Exception:
                        continue
                else:
                    continue
                body = "".join(lines[t.lineno-1:t.end_lineno]).rstrip()
                available[name][ast.dump(t)] = body
        except Exception:
            continue
    original = missing.copy()
    restored = set()
    for _ in range(8):
        names = sorted(k for k in missing-restored if len(available.get(k, {})) == 1)
        if not names:
            break
        for name in names:
            src += "\n\n" + next(iter(available[name].values())) + "\n"
            restored.add(name)
        if len(src.encode()) > 100000:
            return files
        missing = unresolved(src)
    changed = {**files, "solve.py": src}
    if restored and missing < original and not check(changed):
        return changed
    return files


def decode(base, reply, main):
    if not isinstance(reply, str):
        raise ValueError("No source received")
    s = reply.replace("\r\n", "\n").replace("\r", "\n")
    pattern = (r"^[ \t]*=== (FILE|REPLACE): ([^\s]+) ===[ \t]*\n"
               r"(.*?)^[ \t]*" + re.escape(END) + r"[ \t]*$")
    matches = list(re.finditer(pattern, s, re.M | re.S))
    out = dict(base)
    if not matches:
        blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", s, re.I | re.S)
        if len(blocks) == 1:
            s = blocks[0]
        elif s.strip().startswith("=== FILE:"):
            s = s.strip().partition("\n")[2]
        if not re.search(r"^def " + main[:-3] + r"\s*\(", s, re.M):
            raise ValueError("No complete source files or edits found")
        out[main] = s.strip("\n") + "\n"
        return out
    if re.search(r"^[ \t]*=== (?:FILE|REPLACE):", s[matches[-1].end():], re.M):
        raise ValueError("Incomplete final file or edit")
    complete = set()
    for match in matches:
        kind, name, block = match.groups()
        if kind == "FILE":
            if name in complete:
                raise ValueError("Repeated complete file " + name)
            complete.add(name)
            body = block.strip("\n")
            if body.startswith("```") and body.rstrip().endswith("```"):
                body = body.partition("\n")[2].rsplit("```", 1)[0]
            out[name] = body.rstrip() + "\n"
        else:
            if name not in out:
                raise ValueError("Unknown edit target " + name)
            pieces = re.split(r"^=== WITH ===[ \t]*\n", block, flags=re.M)
            if len(pieces) != 2 or not pieces[0].strip():
                raise ValueError("Edit needs one nonempty old block and WITH")
            old, new = pieces
            src = out[name].replace("\r\n", "\n").replace("\r", "\n")
            if not src.endswith("\n"):
                src += "\n"
            lines = src.splitlines(keepends=True)
            oldlines = old.splitlines(keepends=True)
            n = len(oldlines)
            starts = [i for i in range(len(lines)-n+1)
                      if lines[i] == oldlines[0] and lines[i:i+n] == oldlines]
            if len(starts) != 1:
                raise ValueError("Old text not unique or absent in " + name +
                                 "\n" + clip(old, 800))
            i = starts[0]
            out[name] = "".join(lines[:i]) + new + "".join(lines[i+n:])
    return out


def merge(base, reply, own=False, library=None, previous=()):
    main = "improve.py" if own else "solve.py"
    try:
        out = decode(base, reply, main)
        if library:
            pool = {**library, **out}
            for name in reachable(pool, main):
                out.setdefault(name, pool[name])
        if not own:
            used = reachable(out, main)
            out = {k: v for k, v in out.items()
                   if k in used or not k.startswith("prior_")}
        err = check(out, own)
        if err in ("Too many files", "Source exceeds 100 KB"):
            used = reachable(out, main)
            out = {k: v for k, v in out.items() if k in used}
            err = check(out, own)
        if err:
            return None, err
        if not own:
            out = recover_helpers(out, [base.get(main, "")] + list(previous))
        return out, None
    except Exception as exc:
        return None, clip(exc, 1500)


def issue(err, reply):
    s = str(err)
    if isinstance(reply, str):
        m = re.search(r"line (\d+)", s)
        if m:
            n = int(m.group(1))
            s += "\nNearby reply lines\n" + clip(
                "\n".join(reply.splitlines()[max(0, n-5):n+5]), 1100)
        s += "\nUnusable reply tail\n" + reply[-1200:]
    return s + "\nCorrect the issue. Supply executable complete files or exact edits."


def variants(files):
    try:
        src = files["solve.py"]
        found = {}
        for t in ast.parse(src).body:
            target = None
            if isinstance(t, ast.Assign) and len(t.targets) == 1:
                target = t.targets[0]
            elif isinstance(t, ast.AnnAssign):
                target = t.target
            if isinstance(target, ast.Name) and target.id in ("EXPERIMENT", "EXPERIMENTS"):
                if target.id in found:
                    raise ValueError()
                found[target.id] = t.value
        node = found["EXPERIMENT"]
        labels = ast.literal_eval(found["EXPERIMENTS"])
        if not isinstance(labels, (tuple, list)) or not 1 <= len(labels) <= 4:
            raise ValueError()
        if not isinstance(node, ast.Constant) or type(node.value) is not int:
            raise ValueError()
        if not 0 <= node.value < len(labels) or node.lineno != node.end_lineno:
            raise ValueError()
        lines = src.splitlines(keepends=True)
        row = lines[node.lineno-1].encode()
        result = []
        for j in [node.value] + [i for i in range(len(labels)) if i != node.value]:
            copy = lines[:]
            copy[node.lineno-1] = (row[:node.col_offset] + str(j).encode() +
                                   row[node.end_col_offset:]).decode()
            f = {**files, "solve.py": "".join(copy)}
            if not check(f):
                result.append((f, f"{j}: {clip(labels[j], 150)}"))
        if result:
            return result
    except Exception:
        pass
    return [(files, "")]


def fingerprint(files):
    try:
        parts = []
        for name, src in sorted(files.items()):
            tree = ast.parse(src)
            parts.append((name, ast.dump(tree)))
        return hashlib.sha256(repr(parts).encode()).digest()
    except Exception:
        return hashlib.sha256(show(files).encode()).digest()


def useful(files):
    if check(files):
        return False
    for t in ast.parse(files["solve.py"]).body:
        if isinstance(t, ast.FunctionDef) and t.name == "solve":
            body = [x for x in t.body if not (
                isinstance(x, ast.Expr) and isinstance(x.value, ast.Constant))]
            if len(body) != 1:
                return bool(body)
            x = body[0]
            return not (isinstance(x, (ast.Pass, ast.Raise)) or
                        isinstance(x, ast.Return) and
                        (x.value is None or isinstance(x.value, ast.Constant)))
    return True


def shape(x, depth=0):
    if isinstance(x, dict):
        keys = sorted(x, key=str)[:10]
        return "{" + ",".join(clip(k, 30) + (
            ":" + shape(x[k], depth+1) if depth < 1 else "") for k in keys) + "}"
    if isinstance(x, (list, tuple)):
        if depth >= 2:
            return "list"
        return "[" + "|".join(sorted({shape(y, depth+1) for y in x[:4]})) + "]"
    if isinstance(x, str):
        return "multiline" if "\n" in x else "str"
    return type(x).__name__


def features(x):
    result = {}
    items = x.items() if isinstance(x, dict) else [("input", x)]
    for j, (key, v) in enumerate(items):
        if j >= 24:
            break
        k = clip(key, 45)
        if number(v):
            result[k] = v
        elif isinstance(v, (str, list, tuple, dict)):
            result["len("+k+")"] = len(v)
            if isinstance(v, (list, tuple)) and v:
                sample = v[:32]
                if all(isinstance(y, (str, list, tuple, dict)) for y in sample):
                    result["first width("+k+")"] = len(v[0])
                elif all(number(y) for y in sample):
                    try:
                        result["range("+k+")"] = max(sample)-min(sample)
                    except Exception:
                        pass
            elif isinstance(v, str) and "\n" in v:
                result["lines("+k+")"] = v.count("\n")+1
    return result


def ordered(sizes, shapes):
    rng = random.Random(84717)
    ids = list(range(len(sizes)))
    rng.shuffle(ids)
    ids.sort(key=lambda i: (shapes[i], sizes[i]))
    n = len(ids)
    k = min(12, max(1, n//4))
    bins = [ids[j*n//k:(j+1)*n//k] for j in range(k)]
    for b in bins:
        rng.shuffle(b)
    out = []
    while any(bins):
        active = [b for b in bins if b]
        rng.shuffle(active)
        out.extend(b.pop() for b in active)
    return out


def atoms(x, prefix="", depth=0):
    """Bounded scalar and structural summaries for detecting shared relationships."""
    if number(x) or isinstance(x, bool):
        yield prefix or "value", x
    elif isinstance(x, str):
        yield prefix+".length", len(x)
        if len(x) <= 45:
            yield prefix or "value", x
    elif isinstance(x, (list, tuple, dict)):
        yield prefix+".length", len(x)
        if depth >= 2:
            return
        if isinstance(x, dict):
            for j, (k, v) in enumerate(x.items()):
                if j >= 14:
                    break
                yield from atoms(v, prefix+"."+clip(k, 30), depth+1)
        elif x:
            if len(x) <= 5:
                for j, v in enumerate(x):
                    yield from atoms(v, prefix+f"[{j}]", depth+1)
            if len(x) <= 5000 and all(number(v) for v in x):
                try:
                    yield prefix+".min", min(x)
                    yield prefix+".max", max(x)
                    yield prefix+".sum", sum(x)
                    yield prefix+".mean", mean(x)
                except Exception:
                    pass
            elif all(isinstance(v, (str, list, tuple, dict)) for v in x[:32]):
                yield prefix+".first_width", len(x[0])


def safe_float(x):
    try:
        v = float(x)
        return v if math.isfinite(v) and abs(v) <= 1e100 else None
    except Exception:
        return None


def relationships(rows):
    """Discover compact exact or stable relationships with an internal check split."""
    if len(rows) < 10:
        return ""
    left = collections.defaultdict(dict)
    right = collections.defaultdict(dict)
    for i, row in enumerate(rows):
        for k, v in list(atoms(row["puzzle"], "x"))[:48]:
            left[k][i] = v
        for k, v in list(atoms(row["answer"], "y"))[:28]:
            right[k][i] = v
    findings = []
    for yname, ys in list(right.items())[:28]:
        if len(ys) < .8*len(rows) or len(set(ys.values())) < 2:
            continue
        for xname, xs in list(left.items())[:48]:
            ids = sorted(xs.keys() & ys.keys())
            if len(ids) < max(10, .75*len(rows)):
                continue
            x, y = [xs[i] for i in ids], [ys[i] for i in ids]
            if len(set(x)) < 2:
                continue
            n = len(ids)
            cut = max(6, 2*n//3)
            if all(a == b for a, b in zip(x, y)):
                findings.append((3., f"{yname} equals {xname} on all {n} examples"))
                continue
            if not all(number(v) for v in x+y):
                continue
            x, y = list(map(safe_float, x)), list(map(safe_float, y))
            if None in x or None in y:
                continue
            try:
                mx, my = mean(x[:cut]), mean(y[:cut])
                xx = sum((a-mx)**2 for a in x[:cut])
                if xx <= 1e-20:
                    continue
                slope = sum((a-mx)*(b-my) for a, b in zip(x[:cut], y[:cut]))/xx
                offset = my-slope*mx
                if abs(slope) < 1e-14:
                    continue
                err = [abs(slope*a+offset-b) for a, b in zip(x, y)]
                spread = mean(abs(b-my) for b in y[cut:])
                if spread < 1e-12:
                    continue
                ratio = mean(err[cut:])/spread
                if max(err) <= 1e-8*max(1., max(map(abs, y))):
                    findings.append((2.9, f"{yname} = {slope:.8g}*{xname} "
                                     f"+ {offset:.8g} on {n} examples"))
                elif n >= 18 and ratio < .25 and mean(err[:cut]) < .35*spread:
                    findings.append((1.-ratio, f"{yname} approximately "
                                     f"{slope:.5g}*{xname} + {offset:.5g}, "
                                     f"check absolute error ratio {ratio:.3f}, n={n}"))
            except Exception:
                continue
    if not findings:
        return ""
    unique = []
    seen = set()
    for _, text in sorted(findings, reverse=True):
        target = text.split()[0]
        if target in seen:
            continue
        unique.append(text)
        seen.add(target)
        if len(unique) == 8:
            break
    return ("Exploratory structural relationships in visible labels. "
            "Check for trivial or accidental explanations.\n" + "\n".join(unique))


class Data:
    def __init__(self, practice):
        self.p = list(practice)
        self.sizes = [len(dump(row["puzzle"])) for row in self.p]
        self.shapes = [clip(shape(row["puzzle"]), 300) for row in self.p]
        self.order = ordered(self.sizes, self.shapes)
        self.shown = collections.Counter()
        self.failed = collections.Counter()
        self.cache = {}
        self.profiles = {}

    def feat(self, i):
        if i not in self.cache:
            self.cache[i] = features(self.p[i]["puzzle"])
            self.cache[i]["input chars"] = self.sizes[i]
        return self.cache[i]

    def profile(self, ids):
        if not ids:
            return ""
        key = tuple(ids)
        if key in self.profiles:
            return self.profiles[key]
        sample = ids if len(ids) <= 1000 else random.Random(321).sample(ids, 1000)
        lines = [f"Visible practice size {len(ids)}, profile sample {len(sample)}.",
                 "Input structures " + clip(dump(collections.Counter(
                     self.shapes[i] for i in sample).most_common(5)), 800),
                 "Reference structures " + clip(dump(collections.Counter(
                     shape(self.p[i]["answer"]) for i in sample).most_common(5)), 600),
                 "Input min / quartiles / max"]
        columns = collections.defaultdict(list)
        categories = collections.defaultdict(collections.Counter)
        for i in sample:
            for k, v in self.feat(i).items():
                if number(v):
                    columns[k].append(v)
            x = self.p[i]["puzzle"]
            if isinstance(x, dict):
                for j, (k, v) in enumerate(x.items()):
                    if j >= 20:
                        break
                    if isinstance(v, (str, bool)) and len(str(v)) <= 45:
                        categories[clip(k, 45)][dump(v)] += 1
        for k, values in sorted(columns.items(), key=lambda p: -len(p[1]))[:20]:
            lines.append(f"{k} n={len(values)} " + clip(dump(quantiles(values)), 160))
        for k, freq in categories.items():
            if 1 < len(freq) <= 12:
                lines.append(k + " frequencies " + clip(dump(freq.most_common()), 290))
        refs = [self.p[i]["answer"] for i in sample]
        if all(isinstance(v, (str, bool, int, float, type(None))) for v in refs):
            freq = collections.Counter(dump(v) for v in refs)
            if len(freq) <= 20 or len(freq)*2 < len(refs):
                lines.append("Reference frequencies " + clip(dump(freq.most_common(20)), 600))
            if all(number(v) for v in refs):
                lines.append("Reference quantiles " + clip(dump(quantiles(refs)), 200))
        if all(isinstance(v, (str, list, tuple, dict)) for v in refs):
            lines.append("Reference lengths " + dump(quantiles(map(len, refs))))
        text = clip("\n".join(lines), 4300)
        try:
            selected = random.Random(913).sample(sample, min(180, len(sample)))
            extra = relationships([self.p[i] for i in selected])
            if extra:
                text += "\n" + clip(extra, 1600)
        except Exception:
            pass
        self.profiles[key] = text
        return text

    def example(self, i, room):
        x = dump(self.p[i]["puzzle"])
        y = dump(self.p[i]["answer"])
        room = max(80, room-50)
        if len(x)+len(y) > room:
            b = min(len(y), max(room//3, room-len(x)))
            x, y = clip(x, room-b), clip(y, b)
        return f"Case {i}\ninput={x}\nreference={y}"

    def examples(self, ids, room, exclude, turn, priority=()):
        ids = [i for i in ids if i not in exclude]
        if not ids:
            return ""
        random.Random(311+turn).shuffle(ids)
        ids.sort(key=lambda i: self.shown[i])
        sizes = sorted(ids, key=self.sizes.__getitem__)
        allowed = set(ids)
        lead = [i for i in priority if i in allowed]
        diverse = {}
        for i in ids:
            diverse.setdefault(self.shapes[i], i)
        sequence = list(dict.fromkeys(
            [sizes[0]] + lead[:3] + list(diverse.values())[:5] + ids[:3] +
            [sizes[len(sizes)//2], sizes[-1]] + ids))
        rows, pending = [], []
        maximum = max(3000, room//2)
        for i in sequence:
            if room < 180:
                break
            row = self.example(i, min(maximum, room-2))
            if "[middle omitted]" in row:
                pending.append(i)
                if len(pending) >= 48:
                    break
                continue
            if pending and rows and room-len(row) < min(3200, maximum):
                break
            rows.append(row)
            self.shown[i] += 1
            room -= len(row)+2
        if pending and room > 350:
            choices = list(dict.fromkeys([min(pending, key=self.sizes.__getitem__),
                                          max(pending, key=self.sizes.__getitem__)]))
            for j, i in enumerate(choices):
                if room < 350:
                    break
                row = self.example(i, room-2)
                if "[middle omitted]" in row and j+1 < len(choices):
                    row = self.example(i, room//2)
                rows.append(row)
                self.shown[i] += 1
                room -= len(row)+2
        return "\n\n".join(rows)


# Development-only instrumentation. Match logs by input digest because the
# evaluation API may truncate or reorder output. No labels enter this wrapper.
TRACE = '''
_synthesis_original_solve = solve
def solve(puzzle):
    import time as _st
    import json as _sj
    import hashlib as _sh
    try:
        _raw = _sj.dumps(puzzle, sort_keys=True, ensure_ascii=True,
                         separators=(",", ":")).encode()
        _key = _sh.sha256(_raw).hexdigest()[:16]
    except Exception:
        _key = ""
    _start = _st.process_time()
    _answer = _synthesis_original_solve(puzzle)
    try:
        _diag = globals().get("DIAGNOSTICS", {})
        if not isinstance(_diag, dict):
            _diag = {}
        _text = _sj.dumps([_key, round(_st.process_time()-_start, 5), _diag],
                          separators=(",", ":"), default=str)
        if len(_text) <= 700:
            print("@@MEASURE@@"+_text)
    except Exception:
        pass
    return _answer
'''


def digest(x):
    try:
        raw = json.dumps(x, sort_keys=True, ensure_ascii=True,
                         separators=(",", ":")).encode()
        return hashlib.sha256(raw).hexdigest()[:16]
    except Exception:
        return ""


class Candidate:
    def __init__(self, files, label, family, desc):
        self.files = files
        self.label = label
        self.family = family
        self.desc = desc
        src = files["solve.py"]
        notes = re.findall(r"^#\s*((?:METHOD|LIMIT|NEXT)\s*:[^\n]+)", src, re.M | re.I)
        self.notes = clip("\n".join(notes[:3]), 700)
        self.missing = sorted(unresolved(src))
        self.r = {}
        self.error = ""
        self.log = ""
        self.measures = {}
        self.truncated = set()
        self.absent = set()
        self.instrument = "DIAGNOSTICS" in src and "_synthesis_original_solve" not in src

    def run(self, ids, data, api, diagnose=False):
        ids = [i for i in ids if i not in self.r][:max(0, api.trials_left)]
        if not ids:
            return
        files = self.files
        trace = diagnose and self.instrument and max(data.sizes[i] for i in ids) < 150000
        if trace:
            trial = {**files, "solve.py": files["solve.py"] + "\n" + TRACE}
            if not check(trial):
                files = trial
            else:
                trace = False
        lookup = {dump(data.p[i]["id"]): i for i in ids}
        try:
            report = api.try_out(files, [data.p[i]["id"] for i in ids])
            if not isinstance(report, dict):
                raise ValueError("No evaluation report")
        except Exception as exc:
            report = {"error": str(exc)}
        rows = report.get("results")
        if not isinstance(rows, (tuple, list)):
            rows = []
        for row in rows:
            if not isinstance(row, dict) or "id" not in row:
                continue
            i = lookup.get(dump(row["id"]))
            if i is None:
                continue
            try:
                score = float(row.get("score", 0))
                score = max(0., min(1., score)) if math.isfinite(score) else 0.
            except Exception:
                score = 0.
            a = row.get("submitted")
            if isinstance(a, (str, list, tuple, dict)):
                s = dump(a)
                if len(s) > 30000:
                    a = clip(s, 6000)
                    self.truncated.add(i)
            self.r[i] = score, a
        missing = set(ids)-self.r.keys()
        self.absent.update(missing)
        for i in missing:
            self.r[i] = (0., None)
        err = str(report.get("error") or "")
        if missing:
            err += f"\n{len(missing)} missing results counted as zero."
        if err:
            self.error = clip((self.error + "\n" + err).strip(), 2100)
        log = str(report.get("log") or "")
        if trace:
            keys = collections.defaultdict(list)
            for i in ids:
                keys[digest(data.p[i]["puzzle"])].append(i)
            for line in log.splitlines():
                if "@@MEASURE@@" not in line:
                    continue
                try:
                    key, elapsed, metrics = json.loads(line.split("@@MEASURE@@", 1)[1])
                    if key and len(keys[key]) == 1 and number(elapsed) and isinstance(metrics, dict):
                        i = keys[key][0]
                        self.measures[i] = {**metrics, "CPU seconds": elapsed}
                except Exception:
                    pass
            log = "\n".join(line for line in log.splitlines() if "@@MEASURE@@" not in line)
        if log:
            self.log = clip(log, 1000)

    def score(self, i):
        return self.r[i][0]

    def avg(self, ids=None):
        ids = self.r if ids is None else ids
        return mean(self.score(i) for i in ids if i in self.r)

    def rank(self, ids=None):
        ids = self.r if ids is None else ids
        return (round(self.avg(ids), 10), not self.error, not self.missing,
                sum(self.score(i) > 0 for i in ids if i in self.r),
                -sum(map(len, self.files.values())))

    def perfect(self):
        return bool(self.r and not self.error and self.avg() >= .99999999)


def paired(a, b, ids=None):
    common = a.r.keys() & b.r.keys()
    if ids is not None:
        common.intersection_update(ids)
    d = {i: a.score(i)-b.score(i) for i in common}
    w = sorted((i for i in d if d[i] > 1e-7), key=lambda i: (-d[i], i))
    l = sorted((i for i in d if d[i] < -1e-7), key=lambda i: (d[i], i))
    return w, l, sum(d[i] for i in w), -sum(d[i] for i in l)


def uncertainty(a, b, ids):
    v = [a.score(i)-b.score(i) for i in ids if i in a.r and i in b.r]
    return statistics.stdev(v)/math.sqrt(len(v)) if len(v) > 1 else .3


def same(a, b, ids):
    return all(i in a.r and i in b.r and i not in a.truncated and i not in b.truncated
               and abs(a.score(i)-b.score(i)) < 1e-9 and a.r[i][1] == b.r[i][1]
               for i in ids)


def alternate(best, history, different=False):
    others = [c for c in history if c is not best and
              (not different or best.family != c.family)]
    if not others:
        return None

    def merit(c):
        w, l, g, d = paired(c, best)
        return g/max(1, len(c.r)), len(w), c.avg(), not c.error

    return max(others, key=merit)


def slices(ids, values, getter):
    if len(ids) < 10:
        return ""
    groups = collections.defaultdict(list)
    for i in ids:
        for k, v in getter(i).items():
            if number(v) or isinstance(v, bool):
                groups[k].append((v, i))
    findings, seen = [], set()
    for k, pairs in groups.items():
        if len(pairs) < max(10, .7*len(ids)):
            continue
        pairs.sort()
        valid = [j for j in range(4, len(pairs)-3) if pairs[j][0] != pairs[j-1][0]]
        if not valid:
            continue
        cut = min(valid, key=lambda j: abs(j-len(pairs)/2))
        left = frozenset(i for v, i in pairs[:cut])
        if left in seen:
            continue
        seen.add(left)
        x = mean(values[i] for i in left)
        y = mean(values[i] for v, i in pairs[cut:])
        findings.append((abs(x-y), f"{clip(k, 50)} <= {clip(pairs[cut-1][0], 45)} "
                         f"{x:.4f} (n={cut}), larger {y:.4f} (n={len(pairs)-cut})"))
    return "\n".join(s for gap, s in sorted(findings, reverse=True)[:4] if gap > .015)


def differences(ref, pred):
    if pred is None:
        return "No submitted value"
    if type(ref) is not type(pred):
        return f"types {type(ref).__name__} / {type(pred).__name__}"
    if isinstance(ref, (list, tuple, str)):
        count, first = 0, []
        for j, (x, y) in enumerate(zip(ref, pred)):
            if x != y:
                count += 1
                if len(first) < 6:
                    first.append((j, x, y))
        return (f"lengths {len(ref)}/{len(pred)}, {count} aligned differences, "
                "first (index, reference, submitted) " + clip(dump(first), 450))
    if isinstance(ref, dict):
        keys = [k for k in ref if k not in pred or ref[k] != pred[k]]
        extra = [k for k in pred if k not in ref]
        return "differing fields " + clip(dump(keys[:12]), 180) + \
               ", extra " + clip(dump(extra[:8]), 100)
    if number(ref):
        try:
            return "submitted minus reference " + clip(pred-ref, 100)
        except Exception:
            pass
    return ""


def patterns(c, data):
    pairs = [(data.p[i]["answer"], a, s) for i, (s, a) in c.r.items()
             if a is not None and i not in c.truncated]
    if not pairs:
        return ""
    diff = [(r, a, s) for r, a, s in pairs if r != a]
    lines = [f"Exact reference matches {len(pairs)-len(diff)}/{len(pairs)}. "
             f"Different full-credit answers {sum(s >= .999999 for r,a,s in diff)}."]
    if len(diff) >= 3:
        if all(number(r) and number(a) for r, a, s in diff):
            try:
                lines.append("Signed mismatch quantiles " +
                             clip(dump(quantiles(a-r for r, a, s in diff)), 250))
            except Exception:
                pass
        if all(isinstance(r, (str, list, tuple)) and isinstance(a, (str, list, tuple))
               for r, a, s in diff):
            lines.append("Length mismatch quantiles " +
                         dump(quantiles(len(a)-len(r) for r, a, s in diff)))
        if all(isinstance(r, (str, int, bool)) and isinstance(a, (str, int, bool))
               and len(dump(r))+len(dump(a)) < 150 for r, a, s in diff):
            freq = collections.Counter((dump(r), dump(a)) for r, a, s in diff)
            repeated = [(k, v) for k, v in freq.most_common(8) if v > 1]
            if repeated:
                lines.append("Repeated (reference, submitted) " + clip(dump(repeated), 500))
    return "\n".join(lines)


def measurements(c, alt=None):
    ids = list(c.measures)
    if not ids:
        return ""
    lines = [f"Development measurements aligned to {len(ids)} inputs. "
             "The log may contain only a sample."]
    columns = collections.defaultdict(list)
    for i in ids:
        for k, v in c.measures[i].items():
            if number(v):
                columns[k].append(v)
    for k, vs in list(columns.items())[:12]:
        lines.append(f"{clip(k, 40)} n={len(vs)} " + clip(dump(quantiles(vs)), 150))
    text = slices(ids, {i: c.score(i) for i in ids}, c.measures.get)
    if text:
        lines.append("Leader score by measured quantities\n" + text)
    if alt:
        common = [i for i in ids if i in alt.r]
        text = slices(common, {i: alt.score(i)-c.score(i) for i in common}, c.measures.get)
        if text:
            lines.append(f"Draft {alt.label} minus leader by leader measurements\n" + text)
    return clip("\n".join(lines), 2400)


def feedback(best, history, data, turn, blind):
    ids = list(best.r)
    lines = ["MEASURED DEVELOPMENT RESULTS"]
    alt = alternate(best, history)
    if blind:
        lines.append(f"Earlier best mean {best.avg():.5f} over {len(ids)} cases. "
                     "Selected difficult cases follow. Prior code and outputs withheld.")
    else:
        families = set()
        for c in history:
            scores = [s for s, a in c.r.values()]
            line = (f"Draft {c.label} {c.desc} | mean {c.avg():.5f} n={len(scores)} "
                    f"full {sum(s >= .999999 for s in scores)} "
                    f"zero {sum(s <= 1e-8 for s in scores)}")
            if c is best:
                line += " | LEADER"
            else:
                w, l, g, d = paired(c, best)
                line += f" | vs leader {len(w)} wins (+{g:.3f}), {len(l)} losses (-{d:.3f})"
                if w:
                    line += " | best wins " + dump(w[:6])
            if c.family not in families and c.notes:
                line += "\n" + c.notes
            families.add(c.family)
            if c.missing:
                line += "\nPossible undefined globals " + clip(dump(c.missing), 400)
            if c.error:
                line += "\nError " + clip(c.error, 1500 if c is best else 500)
            lines.append(line)
        lines.extend([patterns(best, data), measurements(best, alt)])
        if best.log:
            lines.append("Leader log tail\n" + best.log)
        if alt:
            oracle = mean(max(c.score(i) for c in history if i in c.r) for i in ids)
            lines.append(f"Hindsight best per-puzzle choice {oracle:.5f}. "
                         "This measures complementarity only.")
            columns = sorted(history, key=lambda c: c.rank(), reverse=True)[:7]
            if alt not in columns:
                columns[-1] = alt
            rows = ["case,chars," + ",".join(c.label for c in columns)]
            for i in sorted(ids, key=data.sizes.__getitem__):
                rows.append(f"{i},{data.sizes[i]}," + ",".join(
                    f"{c.score(i):.4g}" if i in c.r else "?" for c in columns))
            lines.append("Paired scores\n" + clip("\n".join(rows), 3400))
            common = [i for i in ids if i in alt.r]
            text = slices(common, {i: alt.score(i)-best.score(i) for i in common}, data.feat)
            if text:
                lines.append(f"Draft {alt.label} minus leader by broad slices\n" + text)
    text = slices(ids, {i: best.score(i) for i in ids}, data.feat)
    if text:
        lines.append("Leader scores by broad slices\n" + text +
                     "\nExploratory associations can be accidental.")

    failed = [i for i in ids if best.score(i) < .999999]
    random.Random(527+turn).shuffle(failed)
    gain = {i: max(c.score(i) for c in history if i in c.r)-best.score(i) for i in failed}
    groups = collections.defaultdict(list)
    for i in failed:
        groups[data.shapes[i], type(best.r[i][1]).__name__, int(best.score(i)*5)].append(i)
    diverse = []
    while groups:
        for k in list(groups):
            diverse.append(groups[k].pop())
            if not groups[k]:
                del groups[k]
    queues = [
        sorted((i for i in failed if gain[i] > 1e-7), key=lambda i: -gain[i]),
        sorted(failed, key=lambda i: (data.failed[i], best.score(i), data.sizes[i])),
        sorted(failed, key=lambda i: (best.score(i), -data.sizes[i])),
        sorted(diverse, key=lambda i: data.failed[i]),
        sorted(failed, key=lambda i: (gain[i], best.score(i), data.failed[i])),
        sorted(failed, key=lambda i: (data.failed[i], -best.score(i))),
    ]
    if alt and not blind:
        w, l, g, d = paired(alt, best)
        if w and l:
            queues.insert(1, l[:3])
    selected = set()
    room = 10000 if blind else 18500
    limit = 8 if blind else 14
    for j in range(max(map(len, queues), default=0)):
        if room < 400 or len(selected) >= limit:
            break
        for q in queues:
            if room < 400 or len(selected) >= limit:
                break
            if j >= len(q) or q[j] in selected:
                continue
            i = q[j]
            selected.add(i)
            data.shown[i] += 1
            data.failed[i] += 1
            allowance = min(6500, room)
            s, a = best.r[i]
            extra = f"\nLeader score {s:.5f}"
            if not blind:
                extra += ", submitted=" + clip(dump(a), allowance//4)
                if i not in best.truncated:
                    extra += "\n" + differences(data.p[i]["answer"], a)
                if i in best.measures:
                    extra += "\nMeasurements " + clip(dump(best.measures[i]), 450)
                other = max((c for c in history if i in c.r), key=lambda c: c.score(i))
                if other.score(i) <= s+1e-7:
                    other = alt if alt and i in alt.r and alt.score(i) < s-1e-7 else None
                if other:
                    extra += (f"\nDraft {other.label} score {other.score(i):.5f}, submitted="
                              + clip(dump(other.r[i][1]), allowance//5))
            row = data.example(i, max(160, allowance-len(extra)-5)) + extra
            lines.append(row)
            room -= len(row)+2
    return "\n\n".join(s for s in lines if s), selected


def library_for(candidates):
    library = {}
    for c in candidates:
        if not c or len(c.files) != 1:
            continue
        src = c.files["solve.py"]
        if len(src.encode()) > 42000 or "solve" in imports(src):
            continue
        library["prior_" + c.label + ".py"] = src
    return library


def instruction(best, history, blind, left, repair):
    if not best:
        return """Build a strong solver from first principles. Identify the most
important uncertainty and test a meaningful alternative if useful. Spend thought
on the mathematical mechanism and scoring objective before implementation."""
    if best.perfect():
        return """Full observed credit. Audit the implementation for generalization,
unseen input sizes, hidden assumptions, numerical issues, ties and runtime.
Preserve proven behavior and revise only when justified. Return the unchanged
source if no improvement is warranted."""
    if blind:
        return """Independently derive a high-upside solver. Previous implementation
and outputs are withheld to reduce anchoring. Seek a different representation,
a stronger reduction, a generative explanation or more effective use of computation.
Address the typical distribution as well as the difficult cases."""
    if repair or best.error:
        return """Trace the execution failures to their root causes. Check every
related branch and helper. Repair strong ideas without losing the leader's working
behavior. Also seek a substantive improvement to the underlying algorithm."""
    if left == 1:
        return """Final synthesis. Determine privately which mechanism accounts for
the largest recoverable expected loss. Preserve demonstrated strengths and fix
shared weaknesses. Use principled combinations when possible, such as a computable
objective, validity certificate, conditional uncertainty or shared search.
Avoid a selector fitted to practice identities or accidental correlations.
Favor surgical edits or imports of tested code when retaining substantial logic.
Check every helper, branch, output and combined runtime. This is the last coding
opportunity. Build a complete, reliable candidate."""
    alt = alternate(best, history)
    if alt and paired(alt, best)[2] > .02*len(best.r):
        return """Analyze disagreements in both directions. Determine why each
method wins and design a superior unified mechanism or principled combination.
Investigate shared failures too. Test the most consequential uncertainty."""
    return """Trace concrete failures through the implementation. Separate incorrect
assumptions, inference errors, search limits, objective mismatch and implementation
bugs. Derive a materially stronger method for the largest remaining loss. Preserve
tested strengths and avoid repeating unproductive experiments."""


def request(start, world, data, visible, history, turn, left, cap, note, blind):
    best = max(history, key=lambda c: c.rank()) if history else None
    base = start if not best or blind else best.files
    parts = [CONTRACT, "WORLD DESCRIPTION\n" + str(world),
             "Case numbers identify feedback only. Long values may have their middle "
             "explicitly omitted. Differences from references need not be errors.",
             data.profile(visible)]
    priority = []
    selected = set()
    if best:
        text, selected = feedback(best, history, data, turn, blind)
        parts.append(text)
        if not blind:
            priority = sorted((i for i in best.r if best.score(i) >= .999999),
                              key=lambda i: (data.shown[i], data.sizes[i]))
    room = 33000 if not best else (25500 if blind else 14500)
    samples = data.examples(visible, room, selected, turn, priority)
    if samples:
        parts.append("LABELED EXAMPLES\n" + samples)
    library = {}
    repair = False
    if best and not blind:
        alt = alternate(best, history, True)
        latest = history[-1]
        if (latest.family != best.family and latest.error and not best.perfect()
                and (latest.avg() >= .45*best.avg() or best.avg() < .25)):
            alt = latest
            repair = True
        include = False
        if alt:
            w, l, g, d = paired(alt, best)
            include = repair or bool(w) or left == 1 and alt.avg() >= best.avg()-.12
        if include:
            src = show(alt.files)
            parts.append(f"ALTERNATIVE DRAFT {alt.label} FOR COMPARISON\n" +
                         (src if len(src) <= 29000 else clip(src, 17500)))
            if repair:
                parts.append("Alternative failure\n" + alt.error + "\n" + alt.log)
        if not best.perfect():
            library = library_for([best, alt if include else None])
        if library:
            parts.append("""TESTED MODULES AVAILABLE FOR DIRECT REUSE
Import any of the following modules in your changed source and it will be supplied
automatically. Each module is the exact tested standalone draft with its selected
configuration. Call its solve or reuse helpers. Do not reproduce the module.
Account for source size, input mutation, global state, and the total time budget.
""" + "\n".join(f"{name[:-3]} = draft {name[6:-3]}" for name in library))
        parts.append(f"CURRENT FILES, LEADER {best.label}\n" + show(base))
    else:
        parts.append("STARTING FILES\n" + show(base))
    if note and not blind:
        parts.append("PREVIOUS ATTEMPT FEEDBACK\n" + note)
    parts.append("YOUR TASK\n" + instruction(best, history, blind, left, repair))
    if cap > 1 and not (best and best.perfect()):
        parts.append(EXPERIMENT % cap)
    if left > 1 and not (best and best.perfect()):
        parts.append(DIAGNOSTIC)
    parts.append("Changes apply only to current or starting files.\n" + FORM)
    if best and not blind:
        parts.append(PATCH)
    return "\n\n".join(s for s in parts if s), base, library


def split(n, trials, calls):
    if min(n, trials, calls) <= 0:
        return 0, 0
    if n < 9 or trials < 6*calls+4:
        return min(n, max(1, trials//calls)), 0
    target = max(3, round(.32*n))
    width = min(n-target, max(1, trials//(calls+6)))
    hold = min(n-width, max(4, round(.85*width)), (trials-calls*width)//2)
    if n*calls <= trials:
        hold = min(n-width, max(hold, target), (trials-calls*width)//2)
    return width, max(0, hold)


def shortlist(history, panel):
    ranked = sorted(history, key=lambda c: c.rank(panel), reverse=True)
    unique, deferred = [], []
    for c in ranked:
        if any(same(c, b, panel) for b in unique):
            deferred.append(c)
        else:
            unique.append(c)
    out, families = [], set()
    while unique:
        top = unique[0].avg(panel)
        j = next((j for j, c in enumerate(unique)
                  if c.family not in families and c.avg(panel) >= top-.015), 0)
        c = unique.pop(j)
        out.append(c)
        families.add(c.family)
    return out + deferred


def validation_rank(c, panel, fresh):
    a, b = c.avg(panel), c.avg(fresh)
    weight = 1.65 if len(fresh) >= 8 else 1.2
    estimate = (len(panel)*a + weight*len(fresh)*b) / max(
        1, len(panel)+weight*len(fresh))
    return round(estimate, 10), not c.error, not c.missing, round(b, 10), c.rank(panel)


def select(history, panel, fresh, data, api):
    """Compare on shared unseen inputs, racing down to a deeper final pair."""
    ranked = shortlist(history, panel)
    if len(ranked) == 1 or not fresh or api.trials_left < 2:
        return ranked[0].files
    budget = api.trials_left
    leader = ranked[0]
    minimum = min(len(fresh), max(5, min(16, len(panel)//3)))
    count = min(len(ranked), budget, max(2, budget//minimum))
    finalists = ranked[:2]
    for c in ranked[2:count]:
        w, l, g, d = paired(c, leader, panel)
        gap = leader.avg(panel)-c.avg(panel)
        se = uncertainty(c, leader, panel)
        if (budget >= count*len(fresh) or gap <= max(.03, 1.5*se)
                or g > .04*len(panel)):
            finalists.append(c)
    used = []
    while len(finalists) >= 2 and len(used) < len(fresh):
        budget = api.trials_left
        if budget < len(finalists):
            finalists = finalists[:budget]
        n = len(finalists)
        if n < 2:
            break
        remaining = len(fresh)-len(used)
        if n*remaining <= budget or n == 2:
            width = min(remaining, budget//n)
        else:
            width = min(remaining, max(1, budget//(n+2)))
        if width < 1:
            break
        batch = fresh[len(used):len(used)+width]
        for c in finalists:
            c.run(batch, data, api)
        if not all(all(i in c.r for i in batch) for c in finalists):
            break
        used.extend(batch)
        finalists.sort(key=lambda c: validation_rank(c, panel, used), reverse=True)
        if len(used) == len(fresh) or api.trials_left < 2:
            break
        if len(finalists) > 2:
            leader = finalists[0]
            top = validation_rank(leader, panel, used)[0]
            keep = finalists[:2]
            for c in finalists[2:]:
                gap = top-validation_rank(c, panel, used)[0]
                se = uncertainty(leader, c, panel+used)
                if gap <= max(.008, 1.25*se):
                    keep.append(c)
            finalists = keep[:max(2, (len(finalists)+1)//2)]
    return finalists[0].files if finalists else ranked[0].files


def promote(history, panel, fresh, visible, data, api, remaining, hold):
    """Expose fresh failures while maintaining a common comparison panel."""
    if not history or not fresh or remaining < 1:
        return
    best = max(history, key=lambda c: c.rank())
    perfect = best.perfect()
    if not perfect and remaining != 1:
        return
    ceiling = len(fresh)//2 if perfect else len(fresh)-hold
    k = min(20 if perfect else 10, ceiling)
    while k > 0:
        validation = min(hold, len(fresh)-k)
        needed = k*len(history) + remaining*(len(panel)+k) + 2*validation
        if needed <= api.trials_left:
            break
        k -= 1
    if k > 0:
        probe = fresh[:k]
        for c in history:
            c.run(probe, data, api)
        if all(all(i in c.r for i in probe) for c in history):
            panel.extend(probe)
            visible.extend(probe)
            del fresh[:k]


def screen(c, references, prefix):
    if not references or len(prefix) < 6:
        return False
    if c.error and c.avg(prefix) == 0:
        return True
    leader = max(references, key=lambda b: b.rank(prefix))
    w, l, gain, loss = paired(c, leader, prefix)
    gap = leader.avg(prefix)-c.avg(prefix)
    se = uncertainty(c, leader, prefix)
    return gap > max(.14, 2*se) and gain < .025*len(prefix) and len(l) >= 4


def improve(files, world, practice, api):
    calls = max(0, api.calls_left)
    trials = max(0, api.trials_left)
    if calls == 0:
        return files
    data = Data(practice)
    width, hold = split(len(data.order), trials, calls)
    panel = data.order[:width]
    reserve = min(len(data.order)-width, max(hold, (trials-calls*width)//2)) if width else 0
    fresh = data.order[width:width+reserve]
    visible = panel[:] + data.order[width+reserve:]
    history, seen = [], set()
    fallback = files
    note = ""
    blind_done = False
    audit_done = False
    failed_last = False

    def slots(left):
        w = len(panel)
        h = min(hold, len(fresh))
        protected = 2*h + min(h, max(0, trials//10))
        return max(0, (api.trials_left-left*w-protected)//w) if w else 0

    if panel and useful(files) and slots(calls):
        start = Candidate(files, "start", -1, "starting solver")
        start.run(panel, data, api)
        seen.add(fingerprint(files))
        if start.avg() > 0:
            history.append(start)

    for turn in range(calls):
        left = min(calls-turn, api.calls_left)
        if left <= 0 or history and api.trials_left < len(panel):
            break
        if history:
            promote(history, panel, fresh, visible, data, api, left, hold)
        best = max(history, key=lambda c: c.rank()) if history else None
        audit = bool(best and best.perfect())
        if audit and audit_done:
            break
        families = {c.family for c in history if c.family >= 0}
        blind = bool(best and families and not blind_done and not audit and
                     not failed_last and not best.error and left >= 2 and
                     (best.avg() < .9 or len(families) >= 2 and best.avg() < .97))
        extra = slots(left)
        cap = 1 + min(3, (extra+left-1)//left)
        if left == 1:
            cap = 1 + min(3, extra)
        if audit:
            cap = 1
        prompt, base, library = request(fallback, world, data, visible, history,
                                        turn, left, cap, note, blind)
        reply = ask(api, prompt)
        previous = [c.files["solve.py"] for c in reversed(history)]
        draft, err = merge(base, reply, library=library, previous=previous)
        if blind:
            blind_done = True
        if err:
            note = issue(err, reply)
            failed_last = True
            continue
        failed_last = False
        if not panel or api.trials_left < len(panel):
            if not history:
                if not unresolved(draft["solve.py"]) or not useful(fallback):
                    fallback = draft
                note = ("No empirical tests available. Independently audit the current "
                        "source against the examples and improve its weakest part.")
            continue

        choices = variants(draft)
        added, screened = [], []
        attempted = 0
        failed_source = ""
        for j, (variant, desc) in enumerate(choices):
            key = fingerprint(variant)
            if key in seen:
                continue
            if attempted >= cap or attempted and not slots(left-1):
                break
            if api.trials_left < len(panel):
                break
            seen.add(key)
            label = str(turn+1) + (chr(97+j) if len(choices) > 1 else "")
            c = Candidate(variant, label, turn, desc)
            attempted += 1
            if len(panel) >= 12:
                k = min(14, max(6, len(panel)//3))
                prefix = panel[:k]
                c.run(prefix, data, api, diagnose=left > 1)
                failed = c.error and c.avg(prefix) == 0
                if failed and history:
                    screened.append(f"{label} {desc}: zero on {k} cases, error\n" +
                                    clip(c.error, 1000) + "\n" + c.notes)
                    if not added and left > 1 and not failed_source:
                        failed_source = ("Failed source for repair\n" +
                                         clip(show(variant), 18000))
                    continue
                if added and screen(c, history, prefix):
                    screened.append(f"{label} {desc}: {c.avg(prefix):.4f} "
                                    f"on {k} cases, stopped early")
                    continue
            c.run(panel, data, api, diagnose=left > 1)
            if len(c.r) != len(panel):
                break
            history.append(c)
            added.append(c)
            if c.perfect():
                break
        if audit:
            audit_done = True
        if not added:
            if not screened:
                note = ("Reply duplicated tested code. Seek a substantive new idea "
                        "or correct the largest demonstrated weakness.")
            else:
                note = "\n".join(screened + [failed_source])
                failed_last = bool(failed_source)
        else:
            notes = []
            if len(added) > 1:
                notes.append("Drafts " + ", ".join(c.label for c in added) +
                             " differ only in EXPERIMENT. Current files select the "
                             "winning index if it belongs to this family.")
            if best and not audit:
                champion = max(added, key=lambda c: c.rank())
                w, l, g, d = paired(champion, best)
                if not w and not l:
                    notes.append("The latest method caused no measurable score change. "
                                 "Seek a different source of improvement.")
                else:
                    notes.append(f"Latest family's best {champion.label} vs previous "
                                 f"leader {best.label} gained {g:.4f} on {len(w)} "
                                 f"cases and lost {d:.4f} on {len(l)}.")
                    if w and l:
                        notes.append("Explain regressions as well as improvements.")
            if screened:
                notes.append("Partial experiments excluded from leaderboard\n" +
                             "\n".join(screened))
            note = "\n".join(notes)
            failed_last = all(c.error and c.avg() == 0 for c in added)
        if audit and not fresh:
            break
    if not history:
        return fallback
    return select(history, panel, fresh, data, api)


def evidence(record):
    parts = ["LAST JOB RECORD\n" + clip(dump(record), 10500)]
    if not isinstance(record, dict) or not isinstance(record.get("drafts"), list):
        return "\n".join(parts)
    groups = collections.defaultdict(list)
    errors = collections.Counter()
    total = 0
    trace = []
    for row in record["drafts"]:
        if not isinstance(row, dict):
            continue
        if row.get("error"):
            lines = str(row["error"]).strip().splitlines()
            errors[clip(lines[-1] if lines else "unknown", 250)] += 1
        n, s = row.get("puzzles"), row.get("score")
        if type(n) is int and n >= 0:
            total += n
            if number(s) and 0 <= s <= 1:
                groups[n].append(s)
                trace.append((n, round(s, 5), bool(row.get("error"))))
    if groups:
        parts.append("Equal batch sizes do not establish identical cases. Multiple "
                     "batches can belong to the same configuration or generation.")
        for n, scores in sorted(groups.items())[:30]:
            parts.append(f"n={n}, {len(scores)} batches, mean {mean(scores):.5f}, "
                         f"range {min(scores):.5f} to {max(scores):.5f}.")
        parts.append("Ordered (size, score, error) " + clip(dump(trace), 2000))
    parts.append(f"Individual trials reported {total}. "
                 "Repeated error endings " + clip(dump(errors.most_common()), 1200))
    return "\n".join(parts)


def rewrite(files, record, api):
    budget = {"calls": 4, "trials": 400}
    if isinstance(record, dict) and isinstance(record.get("budget"), dict):
        for k in budget:
            v = record["budget"].get(k)
            if type(v) is int and v >= 0:
                budget[k] = v
    instructions = SELF % budget
    trace = evidence(record)
    design = """Design and implement a substantive successor. Privately simulate the
current procedure under the actual budgets. Identify bottlenecks in the quality
of generated algorithms, the evidence available to reviewers, the reliability of
implementation, and final selection. Treat a single record as weak evidence.
Distinguish sampling noise and adaptive selection bias from systematic mistakes.

Seek a new world-independent capability with a credible path to higher expected
reward. Consider how the improver's own computation can discover useful structure,
test explanations, expose counterexamples, support safe algorithm reuse, or turn
practice labels into generalizable information for the solver. Preserve mechanisms
that work. Avoid arbitrary complexity, threshold-only changes and overfitting.
Implement the best improvements completely. Prefer precise edits for localized
changes so unrelated working logic is retained. Check every interface and budget
invariant with small and large populations, empty and failed replies, duplicate
programs, execution errors and near-perfect performance. Keep the successor
compact enough to reproduce and capable of improving itself."""
    review = """Independently review the proposed successor before adoption. Trace
actual control flow on plausible budgets and population sizes. Check source
merging, missing names, generated-code isolation, sampling, scoring, fairness,
validation leakage, call and trial allocation, and the recursive rewrite contract.
Preserve the strongest substantive changes. Fix concrete defects using precise
edits. Improve the largest remaining opportunity when justified. If no change is
warranted return the unchanged improve.py in full."""
    current = dict(files)
    accepted = False
    note = ""
    for _ in range(max(0, api.calls_left)):
        if api.calls_left <= 0:
            break
        parts = [instructions, review if accepted else design, trace,
                 ("PROPOSED SUCCESSOR" if accepted else "CURRENT PROGRAM") +
                 "\n" + show(current)]
        if note:
            parts.append("CORRECT THE PREVIOUS REPLY ISSUE\n" + note)
        parts.extend([FORM, PATCH])
        reply = ask(api, "\n\n".join(parts))
        candidate, err = merge(current, reply, own=True)
        if not err:
            warnings = []
            for name, src in candidate.items():
                old = unresolved(current.get(name, ""))
                missing = unresolved(src)-old
                if missing:
                    warnings.append(f"{name} has newly unbound global names " +
                                    clip(dump(sorted(missing)), 500))
                for mod in imports(src):
                    if (mod.startswith("improve") and mod+".py" not in candidate
                            and mod+".py" in current):
                        warnings.append(f"{name} lost dependency {mod}")
            if warnings:
                err = "\n".join(warnings)
        if err:
            note = issue(err, reply)
            continue
        current = candidate
        accepted = True
        note = ""
    return current

