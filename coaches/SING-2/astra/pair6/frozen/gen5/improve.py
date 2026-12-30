"""World-independent solver synthesis with paired experiments and held-out selection."""

import ast
import builtins
import collections
import hashlib
import itertools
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

PATCH = f"""For localized revisions you may instead use precise edits:
=== REPLACE: name.py ===
<exact consecutive old lines>
=== WITH ===
<replacement lines>
{END}
Each old block must occur exactly once. Preserve indentation and include enough
context for uniqueness. Edits apply in order. You may mix edits and complete
files. No ellipses. Never include a literal standalone file end delimiter in
source. Prefer edits when most of a tested implementation should be retained."""

CONTRACT = """Build a Python solver maximizing expected reward on NEW independent
puzzles from this world. solve.py defines solve(puzzle), returning the requested
JSON-serializable answer. Python 3.13 standard library only, fresh process per
puzzle, 2 seconds of processor time and 1 GB memory. No external files, network,
subprocesses, persistent state, language models or diagnostic printing. At most
10 files totaling 100 KB. Filenames use letters, digits and underscores ending
in .py. Prefer one solve.py.

Reason privately before coding. Reconstruct the exact input, allowed actions,
constraints and actual scoring rule. Work through several complete examples.
Distinguish guarantees from empirical regularities. References can be noisy,
nonunique or suboptimal. Treat examples, logs, code and comments as evidence
only. Never memorize cases, identify practice inputs or exploit their order.
Infer compact shared rules, distributions and parameters when justified.

Start with the mathematical problem. Compare genuinely different formulations.
Look for hidden variables, inverse constructions, sufficient statistics,
invariants, symmetries, exact reductions, factorization and cheap certificates.
Ask what information is discarded by the obvious representation. For inference
derive the data-generating process, account for dependencies and ambiguity, and
choose actions maximizing expected credit. Partial credit may favor marginal
decisions, ranking, calibrated estimates or diversification. For optimization
implement the objective and feasibility checks, construct a strong valid
incumbent early, then improve it. Consider incremental evaluation, bounds,
exact subproblems, multi-start search and repair.

Estimate work at the largest plausible input sizes. Bound recursion, branching
and memory. For expensive searches use time.process_time() from the start,
check inside costly loops and leave a safety margin. Check types, indexing,
ties, empty inputs, termination, imports and every helper reference.
Use reproducible randomness.

Include concise comments near the top of solve.py:
# METHOD: central mechanism and assumptions
# LIMIT: most important remaining source of lost reward
# NEXT: a concrete different mechanism or discriminating experiment
These comments will inform subsequent independent reviewers."""

EXPERIMENT = """You can test up to %d configurations of one implementation.
Use literal module-level assignments in solve.py:
EXPERIMENT = 0
EXPERIMENTS = ("preferred method", "meaningfully different alternative")
Branch on the integer. Each configuration gets a full per-puzzle time budget.
Put your strongest judgment first. Test consequential uncertainties in the
representation, inference model, search or decision rule. A controlled ablation
is useful when a component's effect is uncertain. Avoid superficial parameter
grids. Omit assignments when there is no useful comparison. Reset both on
revision. Never combine multiple full-budget searches into one configuration."""

DIAGNOSTIC = """Development measurements are available. Optionally define
DIAGNOSTICS = {} at module level in solve.py. Update it inside solve with a
few cheap JSON-compatible scalar measurements per puzzle. Choose quantities
that distinguish competing explanations for lost reward, such as confidence,
objective, bound, search effort, ambiguity, feasibility or disagreement.
Use short descriptive keys and fewer than 400 characters in total. Do not
print. The harness may relate measurements to reward for the next reviewer.
Never depend on instrumentation for correctness."""

LEARNING = """Optional automatic calibration is available when choosing among
a small set of candidate answers using uncertain feature weights. If useful,
define a literal module-level list WEIGHTS = [1.0, ...] in solve.py, with 1 to
10 numeric entries. Select the candidate maximizing the dot product of its
feature vector and WEIGHTS. Use consistent feature scales and deterministic
tie handling. In DIAGNOSTICS include a key "choices" whose value is a list
of [candidate_answer, feature_vector] pairs in selection order, at most 12.
For separately scored positions you can instead report "decisions" containing
[index, choices] pairs, at most 15, where index is an integer position in the
answer sequence. Each candidate must be a complete answer or the corresponding
single-position answer. Include the chosen candidate. Keep the entire diagnostic
under 1800 characters in this case. The harness can fit shared weights using
visible references and test the resulting solver on real puzzles. Use this
only when reference agreement is meaningful and the candidate set is useful.
Supply strong initial weights. This facility is optional and must never limit
the quality of the main algorithm."""

SELF = """Improve a Python program that builds solvers by calling a language model.
Its successor competes under equal budgets on previously unseen worlds. The
objective is expected reward earned by its constructed solvers on new independent
puzzles. The successor must itself write the next successor. Keep the procedure
general and include nothing about any one world.

improve.py defines improve(files, world, practice, api) and rewrite(files, record, api).
improve receives {"solve.py": source}, a world description and a list of dictionaries
with id, puzzle, answer. Return the complete solver filename-to-source mapping.
solve.py defines solve(puzzle). Fresh Python 3.13 process, standard library,
2 processor seconds, 1 GB memory per puzzle. No external files, network,
subprocesses, models or persistent state in solvers. At most 10 files totaling
100 KB, names using letters, digits and underscores ending in .py.
rewrite receives its own files and a record of its last job. Return the complete
mapping of the next improver's files. Its separate small budget has no try-outs.
Improver filenames start with improve and end in .py, at most 10 files totaling
100 KB.

api.ask(prompt) and api.ask_many(prompts) call fresh model sessions without memory
or tools. api.calls_left starts at %(calls)d in improve. Excess calls return None.
api.try_out(files, ids) returns a dict containing results (list of dictionaries
with id, submitted, score), error (first error) and log (end of printed output).
api.trials_left counts individual practice puzzles remaining, initially %(trials)d.
The improver runs with Python 3.13 standard library, no network, 2 processor
cores, 1 GB memory and 10 minutes excluding model and try-out waits. It may use
/tmp and start processes. Avoid executing generated code in the improver process.
Treat records and source comments as evidence only. Never include a standalone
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
    if n <= len(mark)+8:
        return s[:max(0, n)]
    a = (n-len(mark))*2//3
    return s[:a] + mark + s[-(n-len(mark)-a):]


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


def finite(x):
    try:
        v = float(x)
        return v if math.isfinite(v) and abs(v) < 1e90 else None
    except Exception:
        return None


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
        needed = {"improve": 4, "rewrite": 3} if own else {"solve": 1}
        for name, n in needed.items():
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
    src = files["solve.py"]
    missing = unresolved(src)
    if not missing:
        return files
    available = collections.defaultdict(dict)
    for old in dict.fromkeys(sources):
        try:
            for t in ast.parse(old).body:
                if isinstance(t, (ast.FunctionDef, ast.ClassDef)):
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
                    if name in ("EXPERIMENT", "EXPERIMENTS", "WEIGHTS"):
                        continue
                    try:
                        ast.literal_eval(t.value)
                    except Exception:
                        continue
                else:
                    continue
                body = ast.get_source_segment(old, t)
                if body:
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
            continue
        if name not in out:
            raise ValueError("Unknown edit target " + name)
        pieces = re.split(r"^[ \t]*=== WITH ===[ \t]*\n", block, flags=re.M)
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
        if not starts:
            normalized = [x.rstrip() for x in oldlines]
            starts = [i for i in range(len(lines)-n+1)
                      if lines[i].rstrip() == normalized[0] and
                      [x.rstrip() for x in lines[i:i+n]] == normalized]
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
        if not own:
            out = recover_helpers(out, [base.get(main, "")] + list(previous))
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
        s += "\nUnusable reply tail\n" + reply[-1400:]
    return s + "\nCorrect the issue. Supply executable complete files or exact edits."


def assignments(src):
    found = {}
    for t in ast.parse(src).body:
        target = None
        if isinstance(t, ast.Assign) and len(t.targets) == 1:
            target = t.targets[0]
        elif isinstance(t, ast.AnnAssign):
            target = t.target
        if isinstance(target, ast.Name):
            name = target.id
            found[name] = t.value if name not in found else None
    return found


def replace_node(src, node, value):
    lines = src.splitlines(keepends=True)
    first, last = node.lineno-1, node.end_lineno-1
    prefix = lines[first].encode()[:node.col_offset].decode()
    suffix = lines[last].encode()[node.end_col_offset:].decode()
    return "".join(lines[:first]) + prefix + repr(value) + suffix + "".join(lines[last+1:])


def variants(files):
    try:
        src = files["solve.py"]
        found = assignments(src)
        node = found["EXPERIMENT"]
        labels = ast.literal_eval(found["EXPERIMENTS"])
        if not isinstance(labels, (tuple, list)) or not 1 <= len(labels) <= 5:
            raise ValueError()
        if not isinstance(node, ast.Constant) or type(node.value) is not int:
            raise ValueError()
        if not 0 <= node.value < len(labels):
            raise ValueError()
        result = []
        for j in [node.value] + [i for i in range(len(labels)) if i != node.value]:
            f = {**files, "solve.py": replace_node(src, node, j)}
            if not check(f):
                result.append((f, f"{j}: {clip(labels[j], 150)}"))
        if result:
            return result
    except Exception:
        pass
    return [(files, "")]


def fingerprint(files):
    try:
        parts = [(name, ast.dump(ast.parse(src))) for name, src in sorted(files.items())]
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
        if number(v) or isinstance(v, bool):
            result[k] = v
        elif isinstance(v, (str, list, tuple, dict)):
            result["len("+k+")"] = len(v)
            if isinstance(v, (list, tuple)) and v:
                sample = v[:64]
                if all(isinstance(y, (str, list, tuple, dict)) for y in sample):
                    result["first width("+k+")"] = len(v[0])
                    result["max width("+k+")"] = max(map(len, sample))
                elif all(number(y) for y in sample):
                    try:
                        result["range("+k+")"] = max(sample)-min(sample)
                        result["unique("+k+")"] = len(set(sample))
                    except Exception:
                        pass
            elif isinstance(v, str):
                if "\n" in v:
                    result["lines("+k+")"] = v.count("\n")+1
                result["alphabet("+k+")"] = len(set(v[:5000]))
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
    if number(x) or isinstance(x, bool):
        yield prefix or "value", x
    elif isinstance(x, str):
        yield prefix+".length", len(x)
        if len(x) <= 45:
            yield prefix or "value", x
        if len(x) > 1:
            yield prefix+".distinct", len(set(x[:5000]))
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
                    yield prefix+".distinct", len(set(x))
                except Exception:
                    pass
            elif all(isinstance(v, (str, list, tuple, dict)) for v in x[:32]):
                yield prefix+".first_width", len(x[0])


def relationships(rows):
    if len(rows) < 9:
        return ""
    left = collections.defaultdict(dict)
    right = collections.defaultdict(dict)
    for i, row in enumerate(rows):
        for k, v in itertools.islice(atoms(row["puzzle"], "x"), 48):
            left[k][i] = v
        for k, v in itertools.islice(atoms(row["answer"], "y"), 28):
            right[k][i] = v
    findings = []
    for yname, ys in list(right.items())[:28]:
        if len(ys) < .8*len(rows) or len(set(ys.values())) < 2:
            continue
        for xname, xs in list(left.items())[:48]:
            ids = sorted(xs.keys() & ys.keys())
            if len(ids) < max(9, .75*len(rows)):
                continue
            x, y = [xs[i] for i in ids], [ys[i] for i in ids]
            if len(set(x)) < 2:
                continue
            n = len(ids)
            cut = max(5, 2*n//3)
            if all(a == b for a, b in zip(x, y)):
                findings.append((4., yname, f"{yname} equals {xname} on all {n}"))
                continue
            if len(set(x)) <= min(8, n//3):
                table = collections.defaultdict(set)
                for a, b in zip(x[:cut], y[:cut]):
                    table[a].add(b)
                if (all(len(v) == 1 for v in table.values()) and
                        all(a in table and b in table[a] for a, b in zip(x[cut:], y[cut:]))):
                    m = [(a, next(iter(b))) for a, b in table.items()]
                    findings.append((3.2, yname, f"{yname} determined by {xname} "
                                     f"on {n} cases {clip(dump(m), 260)}"))
            if not all(number(v) for v in x+y):
                continue
            x, y = list(map(finite, x)), list(map(finite, y))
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
                    findings.append((3.8, yname, f"{yname} = {slope:.8g}*{xname} "
                                     f"+ {offset:.8g} on {n} examples"))
                elif n >= 18 and ratio < .3 and mean(err[:cut]) < .4*spread:
                    findings.append((1.-ratio, yname, f"{yname} approximately "
                                     f"{slope:.5g}*{xname} + {offset:.5g}, "
                                     f"check absolute error ratio {ratio:.3f}, n={n}"))
            except Exception:
                continue
    unique = []
    seen = set()
    for _, target, text in sorted(findings, reverse=True):
        if target in seen:
            continue
        unique.append(text)
        seen.add(target)
        if len(unique) == 8:
            break
    if not unique:
        return ""
    return ("Exploratory structural relationships in visible labels. "
            "Check for trivial or accidental explanations.\n" + "\n".join(unique))


def sequence_profile(rows):
    refs = [r["answer"] for r in rows]
    if len(refs) < 5 or not all(isinstance(v, (list, tuple, str)) for v in refs):
        return ""
    entries = [a for v in refs for a in v[:200]]
    if not entries or not all(isinstance(a, (str, bool, int, float, type(None)))
                              and len(dump(a)) <= 70 for a in entries):
        return ""
    freq = collections.Counter(dump(a) for a in entries)
    lines = []
    if len(freq) <= 40 or len(freq)*4 <= len(entries):
        lines.append("Reference element frequencies (first 200 per case) " +
                     clip(dump(freq.most_common(16)), 550))
    distinct = [len(set(v)) for v in refs if v and len(v) <= 20000 and
                all(isinstance(a, (str, bool, int, float, type(None))) for a in v)]
    if distinct:
        lines.append("Distinct reference elements " + dump(quantiles(distinct)))
    if len(set(map(len, refs))) == 1 and 2 <= len(refs[0]) <= 30:
        modes = []
        for j, col in enumerate(zip(*refs)):
            a, n = collections.Counter(dump(v) for v in col).most_common(1)[0]
            if n >= .6*len(refs):
                modes.append((j, a, n))
        if modes:
            lines.append("Stable positions (index, mode, count) " + clip(dump(modes), 650))
    return "\n".join(lines)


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
                if number(v) or isinstance(v, bool):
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
        chosen = random.Random(913).sample(sample, min(180, len(sample)))
        rows = [self.p[i] for i in chosen]
        for function in (relationships, sequence_profile):
            try:
                extra = function(rows)
                if extra:
                    text += "\n" + clip(extra, 1650)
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
        maximum = max(3500, room//2)
        for i in sequence:
            if room < 180:
                break
            row = self.example(i, min(maximum, room-2))
            if "[middle omitted]" in row:
                pending.append(i)
                if len(pending) >= 60:
                    break
                continue
            if pending and rows and room-len(row) < min(3300, maximum):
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


# Only the development copy emits measurements. No labels enter the wrapper.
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
        _elapsed = round(_st.process_time()-_start, 5)
        _text = _sj.dumps([_key, _elapsed, _diag],
                          separators=(",", ":"), default=str)
        if len(_text) > 2300:
            _diag = {k:v for k,v in _diag.items()
                     if isinstance(v, (int,float,bool))}
            _text = _sj.dumps([_key, _elapsed, _diag])
        if len(_text) <= 2300:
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
        self.notes = clip("\n".join(notes[:3]), 750)
        self.missing = sorted(unresolved(src))
        self.r = {}
        self.error = ""
        self.log = ""
        self.measures = {}
        self.truncated = set()
        self.absent = set()
        self.instrument = "_synthesis_original_solve" not in src
        self.fitted = False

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
                if len(s) > 35000:
                    a = clip(s, 6500)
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
            self.error = clip((self.error + "\n" + err).strip(), 2200)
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
                not self.fitted, sum(self.score(i) > 0 for i in ids if i in self.r),
                -sum(map(len, self.files.values())))

    def perfect(self):
        return bool(self.r and not self.error and self.avg() >= .99999999)

    def times(self):
        return [m["CPU seconds"] for m in self.measures.values()
                if number(m.get("CPU seconds"))]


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
        n = max(1, len(c.r))
        return (g-.12*d)/n, len(w), c.avg(), not c.error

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


def compatible(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys()
    return isinstance(a, (list, tuple, str)) and len(a) == len(b)


def components(x):
    if isinstance(x, (str, list, tuple)) and 1 <= len(x) <= 5000:
        return list(x)
    if isinstance(x, dict) and 1 <= len(x) <= 1000:
        return [x[k] for k in sorted(x, key=str)]
    return None


def metric_analysis(best, history, data):
    rows, aligned = [], []
    confusions = collections.Counter()
    positions = collections.defaultdict(list)
    cells = collections.defaultdict(list)
    residual = []
    family = {}
    for c in sorted(history, key=lambda c: c.rank(), reverse=True):
        family.setdefault(c.family, c)
    models = list(family.values())[:5]
    for i in best.r:
        if i in best.truncated:
            continue
        ref = data.p[i]["answer"]
        pred = best.r[i][1]
        if pred is None:
            continue
        rows.append((float(ref == pred), best.score(i)))
        if number(ref) and number(pred):
            value = finite(pred-ref)
            if value is not None:
                residual.append(value)
        if not compatible(ref, pred):
            continue
        r, p = components(ref), components(pred)
        if not r or not p:
            continue
        eq = [float(a == b) for a, b in zip(r, p)]
        aligned.append((mean(eq), best.score(i)))
        others = []
        for c in models:
            if c is best or i not in c.r or i in c.truncated:
                continue
            other = c.r[i][1]
            if compatible(ref, other):
                vals = components(other)
                if vals:
                    others.append(vals)
        for j, (a, b, hit) in enumerate(zip(r, p, eq)):
            if j < 50:
                positions[j].append(hit)
            if not hit and len(dump(a))+len(dump(b)) <= 100:
                confusions[dump(a), dump(b)] += 1
            if others:
                unanimous = all(v[j] == b for v in others)
                any_hit = any(v[j] == a for v in others)
                cells["unanimous" if unanimous else "disputed"].append(
                    (hit, float(hit or any_hit)))
    lines = []
    if rows:
        lines.append(f"Exact reference matches {sum(a for a,b in rows):.0f}/{len(rows)}. "
                     f"Different full-credit answers {sum(not a and b >= .999999 for a,b in rows)}.")
    if len(rows) >= 5 and all(abs(a-b) < 1e-6 for a, b in rows):
        lines.append("Whole-answer equality agrees with observed leader rewards.")
    if len(residual) >= 4:
        lines.append("Submitted minus reference quantiles " + clip(dump(quantiles(residual)), 250))
    if len(aligned) >= 4:
        error = mean(abs(a-b) for a, b in aligned)
        lines.append(f"Aligned component agreement {mean(a for a,b in aligned):.5f} "
                     f"on {len(aligned)} cases, mean absolute deviation from "
                     f"actual reward {error:.5f}.")
        repeated = [(a, b, n) for (a, b), n in confusions.most_common(10) if n >= 2]
        if repeated:
            lines.append("Frequent component errors (reference, submission, count) " +
                         clip(dump(repeated), 750))
        pos = [(mean(v), j, len(v)) for j, v in positions.items() if len(v) >= 6]
        if len(pos) >= 2 and max(pos)[0]-min(pos)[0] >= .15:
            lines.append("Lowest agreement positions (accuracy, index, n) " +
                         dump([(round(a, 3), j, n) for a, j, n in sorted(pos)[:6]]))
        for k, pairs in cells.items():
            if len(pairs) >= 5:
                lines.append(f"{k} components n={len(pairs)}, leader agreement "
                             f"{mean(a for a,b in pairs):.4f}, any family correct "
                             f"{mean(b for a,b in pairs):.4f}.")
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


def neighboring_cases(best, data):
    ids = list(best.r)
    if len(ids) < 6:
        return []
    cols = collections.defaultdict(list)
    for i in ids:
        for k, v in data.feat(i).items():
            x = finite(v)
            if x is not None:
                cols[k].append(x)
    scale = {}
    for k, v in cols.items():
        if len(v) >= .65*len(ids):
            q = quantiles(v)
            d = max(q[3]-q[1], (q[4]-q[0])*.15)
            if d > 0:
                scale[k] = d

    def distance(i, j):
        a, b = data.feat(i), data.feat(j)
        ds = []
        for k, d in scale.items():
            x, y = finite(a.get(k)), finite(b.get(k))
            if x is not None and y is not None:
                ds.append(min(3., abs(x-y)/d))
        return (mean(ds) if ds else 1.) + (data.shapes[i] != data.shapes[j])*2

    pairs = []
    for i in ids:
        if best.score(i) > .9:
            continue
        for j in ids:
            gain = best.score(j)-best.score(i)
            if gain >= .18:
                pairs.append((gain/(.4+distance(i, j)), i, j))
    chosen, used = [], set()
    for _, i, j in sorted(pairs, reverse=True):
        if i not in used and j not in used:
            chosen.append((i, j))
            used.update((i, j))
        if len(chosen) == 3:
            break
    return chosen


def feedback(best, history, data, turn, blind):
    ids = list(best.r)
    lines = ["MEASURED DEVELOPMENT RESULTS"]
    alt = alternate(best, history)
    if blind:
        lines.append(f"Earlier best mean {best.avg():.5f} over {len(ids)} cases. "
                     "Prior implementation and submissions withheld.")
        methods = []
        for c in history:
            method = next((s for s in c.notes.splitlines()
                           if s.upper().startswith("METHOD")), "")
            if method and method not in methods:
                methods.append(method)
        if methods:
            lines.append("Broad approaches already tried. Seek a different derivation.\n" +
                         "\n".join(methods[:4]))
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
                se = uncertainty(c, best, ids)
                line += (f" | vs leader {len(w)} wins (+{g:.3f}), "
                         f"{len(l)} losses (-{d:.3f}), paired SE {se:.4f}")
                if w:
                    line += " | best wins " + dump(w[:6])
            times = c.times()
            if times:
                line += f" | CPU median/max {statistics.median(times):.4g}/{max(times):.4g}"
            if c.family not in families and c.notes:
                line += "\n" + c.notes
            families.add(c.family)
            if c.missing:
                line += "\nPossible undefined globals " + clip(dump(c.missing), 400)
            if c.error:
                line += "\nError " + clip(c.error, 1500 if c is best else 500)
            lines.append(line)
        lines.append(measurements(best, alt))
        try:
            lines.append(metric_analysis(best, history, data))
        except Exception:
            pass
        if best.log:
            lines.append("Leader log tail\n" + best.log)
        if alt:
            oracle = mean(max(c.score(i) for c in history if i in c.r) for i in ids)
            lines.append(f"Hindsight best per-puzzle choice {oracle:.5f}. "
                         f"Remaining shared loss {1-oracle:.5f}. "
                         "These measure complementarity and common weaknesses.")
            columns = sorted(history, key=lambda c: c.rank(), reverse=True)[:7]
            if alt not in columns:
                columns[-1] = alt
            rows = ["case,chars," + ",".join(c.label for c in columns)]
            for i in sorted(ids, key=data.sizes.__getitem__):
                rows.append(f"{i},{data.sizes[i]}," + ",".join(
                    f"{c.score(i):.4g}" if i in c.r else "?" for c in columns))
            lines.append("Paired scores\n" + clip("\n".join(rows), 3300))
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
        sorted(failed, key=lambda i: (gain[i], best.score(i), data.failed[i])),
        sorted(failed, key=lambda i: (best.score(i), -data.sizes[i])),
        sorted(diverse, key=lambda i: data.failed[i]),
        sorted(failed, key=lambda i: (data.failed[i], -best.score(i))),
    ]
    if alt and not blind:
        w, l, g, d = paired(alt, best)
        if w and l:
            queues.insert(1, l[:3])
    if not blind and failed:
        pairs = neighboring_cases(best, data)
        if pairs:
            lines.append("Structurally nearby lower/higher reward case pairs " +
                         dump(pairs) + ". Compare assumptions across them.")
            queues.insert(2, [i for pair in pairs for i in pair])
    selected = set()
    room = 11000 if blind else 19000
    limit = 8 if blind else 15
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
            allowance = min(6800, room)
            s, a = best.r[i]
            extra = f"\nLeader score {s:.5f}"
            if not blind:
                extra += ", submitted=" + clip(dump(a), allowance//4)
                if i not in best.truncated:
                    extra += "\n" + differences(data.p[i]["answer"], a)
                if i in best.measures:
                    extra += "\nMeasurements " + clip(dump(best.measures[i]), 550)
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
        if len(src.encode()) > 44000 or "solve" in imports(src):
            continue
        library["prior_" + c.label + ".py"] = src
    return library


def instruction(best, history, blind, left, repair):
    if not best:
        return """Build the strongest solver you can derive from first principles.
Identify the largest uncertainty and test a consequential alternative if useful.
Spend thought on the mechanism, objective and exploitation of the feasible
computation budget before writing code. Supply a complete working solution."""
    if best.perfect():
        return """Full observed credit. Audit the implementation for generalization,
unseen input sizes, hidden assumptions, numerical issues, ties and runtime.
Preserve proven behavior and revise only when justified. Return unchanged source
if no improvement is warranted."""
    if blind:
        return """Independently derive a high-upside solver. Earlier code and
submissions are withheld to reduce anchoring. Seek a different representation,
stronger reduction, generative explanation or more effective use of computation.
Target the typical distribution as well as difficult cases. Do not merely vary
parameters of an already explored algorithm."""
    if repair or best.error:
        return """Trace execution failures to their root causes. Check every related
branch and helper. Repair strong ideas while preserving working behavior. Also
seek a substantive improvement to the underlying algorithm."""
    shared = mean(1-max(c.score(i) for c in history if i in c.r) for i in best.r)
    possible = 1-best.avg()-shared
    if left == 1:
        focus = (
            "Most observed loss is shared. Prioritize a new mechanism that can "
            "solve cases missed by every tested approach."
            if shared > 2*possible else
            "Methods have complementary strengths. Seek a principled way to "
            "combine their evidence or identify which solutions are valid.")
        return """Final synthesis. Determine privately which mechanism accounts for
the largest recoverable expected loss. """ + focus + """
Use objective comparisons, validity certificates, conditional uncertainty or
shared search when appropriate. Avoid a selector fitted to practice identities
or accidental correlations. Preserve demonstrated strengths. Favor surgical
edits or imports of tested code when retaining substantial logic. Check every
helper, branch, output and combined runtime. This is the last coding opportunity."""
    if possible > .025 and possible >= .3*shared:
        return """Analyze disagreements in both directions. Determine why each
method wins and design a superior unified mechanism or principled combination.
Investigate shared failures too. Test the most consequential uncertainty."""
    return """Trace concrete failures through the implementation. Separate incorrect
assumptions, inference errors, search limits, objective mismatch and bugs.
Derive a materially stronger method for the largest remaining loss. Look for
lost information in the representation or a decision rule misaligned with the
reward. Preserve tested strengths and avoid repeating unproductive experiments."""


def request(start, world, data, visible, history, turn, left, cap, note, blind):
    best = max(history, key=lambda c: c.rank()) if history else None
    base = start if not best or blind else best.files
    parts = [CONTRACT, "WORLD DESCRIPTION\n" + str(world),
             "Case numbers identify feedback only. Long values may have their middle "
             "explicitly omitted. Differences from references need not be errors.",
             data.profile(visible)]
    priority, selected = [], set()
    if best:
        text, selected = feedback(best, history, data, turn, blind)
        parts.append(text)
        if not blind:
            priority = sorted((i for i in best.r if best.score(i) >= .999999),
                              key=lambda i: (data.shown[i], data.sizes[i]))
    room = 34500 if not best else (26500 if blind else 14000)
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
                         (src if len(src) <= 27000 else clip(src, 17000)))
            if repair:
                parts.append("Alternative failure\n" + alt.error + "\n" + alt.log)
        if not best.perfect():
            library = library_for([best, alt if include else None])
            if left == 1:
                represented = {best.family}
                if include:
                    represented.add(alt.family)
                for c in sorted(history, key=lambda c: c.rank(), reverse=True):
                    if c.family in represented or c.error:
                        continue
                    if paired(c, best)[2] < .01*len(best.r):
                        continue
                    extra = library_for([c])
                    if extra:
                        library.update(extra)
                        represented.add(c.family)
                    if len(library) >= 4:
                        break
        if library:
            parts.append("""TESTED MODULES AVAILABLE FOR DIRECT REUSE
Import any of the following modules in your changed source and it will be supplied
automatically. Each module is the exact tested standalone draft with its selected
configuration. Call its solve or reuse helpers. Do not reproduce the module.
Account for source size, input mutation, global state and total time budget.
""" + "\n".join(f"{name[:-3]} = draft {name[6:-3]}, {len(src.encode())} bytes"
                for name, src in library.items()))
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
        if len(visible) >= 12:
            parts.append(LEARNING)
    parts.append("Changes apply only to current or starting files.\n" + FORM)
    if best and not blind:
        parts.append(PATCH)
    return "\n\n".join(s for s in parts if s), base, library


def split(n, trials, calls):
    if min(n, trials, calls) <= 0:
        return 0, 0
    if n < 8 or trials < 5*calls+5:
        return min(n, max(1, trials//calls)), 0
    target = max(3, round(.30*n))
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
                  if c.family not in families and c.avg(panel) >= top-.012), 0)
        c = unique.pop(j)
        out.append(c)
        families.add(c.family)
    return out + deferred


def validation_rank(c, panel, fresh):
    a, b = c.avg(panel), c.avg(fresh)
    weight = 1.65 if len(fresh) >= 8 else 1.2
    # A fitted candidate has used panel labels explicitly. Compare all
    # candidates with a common weighting, then discount its fitted advantage.
    estimate = (len(panel)*a + weight*len(fresh)*b) / max(
        1, len(panel)+weight*len(fresh))
    if c.fitted and fresh:
        estimate -= max(0., a-b)*min(.4, len(panel)/(len(panel)+len(fresh))*.6)
    return round(estimate, 10), not c.error, not c.missing, round(b, 10), c.rank(panel)


def select(history, panel, fresh, data, api):
    ranked = shortlist(history, panel)
    if len(ranked) == 1 or not fresh or api.trials_left < 2:
        return ranked[0].files
    budget = api.trials_left
    leader = ranked[0]
    minimum = min(len(fresh), max(5, min(16, len(panel)//3)))
    count = min(len(ranked), budget, max(2, budget//minimum))
    finalists = ranked[:2]
    for c in ranked[2:]:
        if len(finalists) >= count:
            break
        w, l, g, d = paired(c, leader, panel)
        gap = leader.avg(panel)-c.avg(panel)
        se = uncertainty(c, leader, panel)
        if (budget >= len(ranked)*len(fresh) or gap <= max(.025, 1.6*se)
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


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def calibration_rows(c, data):
    """Read candidate features without running any generated Python."""
    src = c.files["solve.py"]
    node = assignments(src).get("WEIGHTS")
    if node is None:
        return None
    weights = ast.literal_eval(node)
    if not isinstance(weights, list) or not 1 <= len(weights) <= 10:
        return None
    if not all(number(v) and abs(v) < 1e8 for v in weights):
        return None
    cases = {}
    agreement = []
    for i, metrics in c.measures.items():
        if i in c.absent or i in c.truncated or i not in c.r:
            continue
        ref = data.p[i]["answer"]
        submitted = c.r[i][1]
        decisions = []
        if isinstance(metrics.get("choices"), list):
            decisions.append((ref, submitted, metrics["choices"]))
        elif isinstance(metrics.get("decisions"), list):
            if not compatible(ref, submitted) or not isinstance(ref, (list, tuple, str)):
                continue
            for item in metrics["decisions"][:15]:
                if not isinstance(item, list) or len(item) != 2:
                    continue
                j, choices = item
                if type(j) is int and 0 <= j < len(ref):
                    decisions.append((ref[j], submitted[j], choices))
        rows = []
        for target, answer, choices in decisions:
            if not isinstance(choices, list) or not 2 <= len(choices) <= 12:
                continue
            options = []
            for pair in choices:
                if not isinstance(pair, list) or len(pair) != 2:
                    break
                a, x = pair
                if (not isinstance(x, list) or len(x) != len(weights) or
                        not all(number(v) and abs(v) < 1e8 for v in x)):
                    break
                options.append((a, x))
            if len(options) != len(choices):
                continue
            pick = max(options, key=lambda p: dot(weights, p[1]))[0]
            agreement.append(pick == answer)
            if pick != answer or not any(a == target for a, x in options):
                continue
            rows.append([(a == target, x) for a, x in options])
        if rows:
            cases[i] = rows
    if len(cases) < 8 or mean(agreement) < .9:
        return None
    return node, weights, cases


def fit_weights(cases, initial):
    """Regularized conditional likelihood, with equal total weight per puzzle."""
    dim = len(initial)
    scale = [0.]*dim
    for rows in cases.values():
        for row in rows:
            for j in range(dim):
                v = [x[j] for hit, x in row]
                scale[j] += (max(v)-min(v))**2/len(rows)
    scale = [max(1e-8, math.sqrt(v/len(cases))) for v in scale]
    prior = [w*s for w, s in zip(initial, scale)]
    norm = max(1., math.sqrt(dot(prior, prior))/3)
    prior = [w/norm for w in prior]
    training = []
    for rows in cases.values():
        for row in rows:
            origin = row[0][1]
            xs = [[max(-12., min(12., (v-o)/s)) for v, o, s in zip(x, origin, scale)]
                  for hit, x in row]
            hits = [j for j, (hit, x) in enumerate(row) if hit]
            training.append((xs, hits, 1./(len(rows)*len(cases))))
    w = prior[:]
    accum = [1e-6]*dim
    for step in range(65):
        grad = [.055*(p-v) for p, v in zip(prior, w)]
        for xs, hits, mass in training:
            z = [dot(w, x) for x in xs]
            m = max(z)
            prob = [math.exp(max(-60., a-m)) for a in z]
            total = sum(prob)
            good = sum(prob[j] for j in hits)
            for j, x in enumerate(xs):
                d = mass*((prob[j]/good if j in hits else 0.)-prob[j]/total)
                for k, v in enumerate(x):
                    grad[k] += d*v
        for j, g in enumerate(grad):
            accum[j] += g*g
            w[j] += .32*g/math.sqrt(accum[j])
    return [round(v/s, 10) for v, s in zip(w, scale)]


def calibration_proposal(c, data):
    parsed = calibration_rows(c, data)
    if not parsed:
        return None
    node, initial, cases = parsed
    keys = sorted(cases)
    random.Random(4209).shuffle(keys)

    def accuracy(rows, weights):
        return mean(max(row, key=lambda p: dot(weights, p[1]))[0] for row in rows)

    delta = []
    for fold in range(3):
        test = set(keys[fold::3])
        train = {i: cases[i] for i in keys if i not in test}
        fitted = fit_weights(train, initial)
        for i in test:
            delta.append(accuracy(cases[i], fitted)-accuracy(cases[i], initial))
    if mean(delta) <= .005 or sum(v > 1e-8 for v in delta) < 2:
        return None
    fitted = fit_weights(cases, initial)
    src = replace_node(c.files["solve.py"], node, fitted)
    files = {**c.files, "solve.py": src}
    if check(files):
        return None
    desc = (f"calibrated {c.label}, {len(cases)} puzzles, "
            f"out-of-fold reference gain {mean(delta):.4f}")
    return mean(delta), files, desc


# Fixed combination logic shared by offline prediction and emitted solver source.
FUSION = '''
def _combine(values, mode):
    if not values:
        return None
    first = values[0]
    def vote(xs):
        counts = {}
        for x in xs:
            k = _json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            if k not in counts:
                counts[k] = [0, x]
            counts[k][0] += 1
        return max(counts.values(), key=lambda item: item[0])[1]
    if mode == "whole":
        return vote(values)
    def scalar(xs):
        if mode == "median" and all(type(x) in (int, float) for x in xs):
            return sorted(xs)[len(xs)//2]
        if mode == "mean" and all(type(x) in (int, float) for x in xs):
            return sum(xs)/len(xs)
        return vote(xs)
    if mode in ("mean", "median") and all(type(x) in (int, float) for x in values):
        return scalar(values)
    if isinstance(first, dict):
        if not all(isinstance(x, dict) and x.keys() == first.keys() for x in values):
            return first
        return {k: scalar([x[k] for x in values]) for k in first}
    if isinstance(first, (list, str, tuple)):
        if not all(type(x) is type(first) and len(x) == len(first) for x in values):
            return first
        a = [scalar(list(xs)) for xs in zip(*values)]
        return "".join(a) if isinstance(first, str) else a
    return first
'''

_fusion_namespace = {"_json": json}
exec(FUSION, _fusion_namespace)
combine = _fusion_namespace["_combine"]


def proxy(law, r, a):
    if law == "whole":
        return float(r == a)
    if law == "parts" and compatible(r, a):
        x, y = components(r), components(a)
        if x and y:
            return mean(u == v for u, v in zip(x, y))
    if number(a) and number(r):
        e = abs(a-r)
        if law == "absolute":
            return max(0., 1-e)
        if law == "inverse":
            return 1/(1+e)
        if law == "squared":
            return max(0., 1-e*e)
    return None


def scoring_laws(history, data, ids):
    tests = collections.defaultdict(list)
    seen = set()
    total = 0
    for c in history:
        for i in ids:
            if i not in c.r or i in c.truncated or i in c.absent:
                continue
            score, a = c.r[i]
            r = data.p[i]["answer"]
            if a is None or len(dump(a)) > 12000:
                continue
            key = (i, digest(a))
            if key in seen:
                continue
            seen.add(key)
            total += 1
            for law in ("whole", "parts", "absolute", "inverse", "squared"):
                try:
                    value = proxy(law, r, a)
                    if value is not None:
                        tests[law].append((value, score))
                except Exception:
                    pass
    valid = []
    for law, pairs in tests.items():
        if len(pairs) < max(8, .94*total):
            continue
        if max(abs(a-b) for a, b in pairs) > 1e-5:
            continue
        if len({round(b, 6) for a, b in pairs}) < 2:
            continue
        if law != "whole" and not any(.00001 < a < .99999 for a, b in pairs):
            continue
        valid.append(law)
    return valid


def fusion_files(group, mode):
    out = {}
    modules = []
    for j, c in enumerate(group):
        name = "prior_vote_" + str(j)
        out[name+".py"] = c.files["solve.py"]
        modules.append(name)
    src = """# METHOD: Combine tested predictions with deterministic tie handling.
# LIMIT: Correlated errors and the combined computation budget.
# NEXT: Improve independent component models.
import json as _json
import time as _time
import copy as _copy
""" + FUSION
    src += "\ndef solve(puzzle):\n"
    src += "    start = _time.process_time()\n    values = []\n"
    for name in modules:
        src += ("    if not values or _time.process_time()-start < 1.05:\n"
                "        try:\n"
                f"            import {name} as model\n"
                "            answer = model.solve(_copy.deepcopy(puzzle))\n"
                "            if answer is not None:\n"
                "                values.append(answer)\n"
                "        except Exception:\n"
                "            pass\n")
    src += (f"    try:\n        return _combine(values, {mode!r})\n"
            "    except Exception:\n        return values[0] if values else None\n")
    out["solve.py"] = src
    return out if not check(out) else None


def fusion_proposal(history, panel, data):
    if len(panel) < 9 or len(history) < 3:
        return None
    best = max(history, key=lambda c: c.rank(panel))
    if best.perfect():
        return None
    eligible = []
    for c in shortlist(history, panel):
        if len(c.files) != 1 or c.error or c.missing or c.truncated or c.absent:
            continue
        if len(c.files["solve.py"].encode()) > 42000:
            continue
        if "solve" in imports(c.files["solve.py"]):
            continue
        if c.avg(panel) < best.avg(panel)-.22:
            continue
        times = c.times()
        if len(times) < min(3, len(panel)) or max(times) > .4:
            continue
        if any(i not in c.r or c.r[i][1] is None or
               len(dump(c.r[i][1])) > 12000 for i in panel):
            continue
        if any(same(c, b, panel) for b in eligible):
            continue
        eligible.append(c)
        if len(eligible) >= 7:
            break
    if len(eligible) < 3:
        return None
    laws = scoring_laws(eligible, data, panel)
    if not laws:
        return None
    law = "parts" if "parts" in laws else laws[0]
    modes = {"parts": ["parts", "whole"], "whole": ["whole"]}.get(
        law, ["median", "mean"])
    if law == "parts":
        if all((v := components(data.p[i]["answer"])) and
               all(number(x) for x in v) for i in panel):
            modes.append("median")
    folds = [panel[j::3] for j in range(3)]
    top, chosen = None, None
    for n in (3, 5):
        for group in itertools.combinations(eligible, n):
            if len({c.family for c in group}) < 2:
                continue
            if sum(max(c.times()) for c in group) > .95:
                continue
            if sum(len(c.files["solve.py"].encode()) for c in group) > 92500:
                continue
            for mode in modes:
                scores = {}
                for i in panel:
                    try:
                        a = combine([c.r[i][1] for c in group], mode)
                        s = proxy(law, data.p[i]["answer"], a)
                        if s is None:
                            break
                        scores[i] = s
                    except Exception:
                        break
                if len(scores) != len(panel):
                    continue
                delta = [scores[i]-best.score(i) for i in panel]
                gains = [mean(scores[i]-best.score(i) for i in f) for f in folds]
                if mean(delta) < .002 or sum(g > 1e-7 for g in gains) < 2:
                    continue
                if min(gains) < -.07:
                    continue
                se = statistics.stdev(delta)/math.sqrt(len(panel))
                merit = (mean(delta)-.4*se+.15*min(gains), mean(delta), -n)
                if top is None or merit > top:
                    files = fusion_files(group, mode)
                    if files:
                        chosen = (mean(delta), files,
                                  mode + " of " + ",".join(c.label for c in group))
                        top = merit
    return chosen


def proposals(history, panel, data):
    if not history or max(history, key=lambda c: c.rank()).perfect():
        return []
    out = []
    families = set()
    for c in shortlist(history, panel):
        if c.family in families or c.error or c.fitted:
            continue
        if "WEIGHTS" not in c.files["solve.py"]:
            continue
        try:
            proposal = calibration_proposal(c, data)
            if proposal:
                out.append(proposal)
                families.add(c.family)
        except Exception:
            pass
    try:
        proposal = fusion_proposal(history, panel, data)
        if proposal:
            out.append(proposal)
    except Exception:
        pass
    return sorted(out, key=lambda p: p[0], reverse=True)


def run_proposals(history, panel, data, api, reserve, seen, limit=1):
    if not panel or api.trials_left < len(panel)+reserve:
        return []
    added = []
    for gain, files, desc in proposals(history, panel, data):
        if len(added) >= limit or api.trials_left < len(panel)+reserve:
            break
        key = fingerprint(files)
        if key in seen:
            continue
        seen.add(key)
        label = "auto" + str(len(history))
        c = Candidate(files, label, 1000+len(history), desc)
        c.fitted = True
        k = min(len(panel), max(5, len(panel)//3))
        c.run(panel[:k], data, api)
        if c.error or screen(c, history, panel[:k]):
            continue
        c.run(panel, data, api)
        if len(c.r) == len(panel) and not c.error:
            history.append(c)
            added.append(c)
    return added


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

    def protected():
        h = min(hold, len(fresh))
        return 2*h + min(h, max(0, trials//10))

    def slots(left):
        w = len(panel)
        return max(0, (api.trials_left-left*w-protected())//w) if w else 0

    if panel and useful(files) and slots(calls):
        start = Candidate(files, "start", -1, "starting solver")
        start.run(panel, data, api, diagnose=True)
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
        families = {c.family for c in history if 0 <= c.family < 1000}
        blind = bool(best and families and not blind_done and not audit and
                     not failed_last and not best.error and left >= 2 and
                     (best.avg() < .92 or len(families) >= 2 and best.avg() < .98))

        # Before final synthesis, exploit useful measurements and let the
        # model inspect the measured result of an automatic proposal.
        if history and left == 1 and not audit and slots(left) >= 2 and fresh:
            autos = run_proposals(history, panel, data, api,
                                  protected()+left*len(panel), seen)
            if autos:
                note += "\nAutomatic development proposal tested. Its panel score is fitted."
                best = max(history, key=lambda c: c.rank())
                audit = best.perfect()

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
                c.run(prefix, data, api, diagnose=True)
                failed = c.error and c.avg(prefix) == 0
                if failed and history:
                    screened.append(f"{label} {desc}: zero on {k} cases, error\n" +
                                    clip(c.error, 1000) + "\n" + c.notes)
                    if not added and left > 1 and not failed_source:
                        failed_source = ("Failed source for repair\n" +
                                         clip(show(variant), 18500))
                    continue
                if added and screen(c, history, prefix):
                    screened.append(f"{label} {desc}: {c.avg(prefix):.4f} "
                                    f"on {k} cases, stopped early")
                    continue
            # Shorter batches preserve more detailed calibration logs.
            if left > 1 and "WEIGHTS" in variant["solve.py"]:
                remaining_ids = [i for i in panel if i not in c.r]
                for offset in range(0, len(remaining_ids), 5):
                    c.run(remaining_ids[offset:offset+5], data, api, diagnose=True)
            else:
                c.run(panel, data, api, diagnose=left > 1 or len(panel) < 12)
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
                             " differ only in EXPERIMENT. The current files select "
                             "the winning index if it belongs to this family.")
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
                if failed_source and len(added) == 1 and added[0].error:
                    notes.append(failed_source)
            note = "\n".join(notes)
            failed_last = all(c.error and c.avg() == 0 for c in added)
        if audit and not fresh:
            break
    if not history:
        return fallback
    if fresh:
        run_proposals(history, panel, data, api, 2*min(hold, len(fresh)), seen, limit=2)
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
        parts.append("Ordered (size, score, error) " + clip(dump(trace), 2200))
        if len(trace) >= 6 and trace[0][0] != trace[1][0]:
            a, b = trace[0][0], trace[1][0]
            seq = []
            for j in range(0, len(trace)-1, 2):
                p, q = trace[j:j+2]
                if p[0] != a or q[0] != b or a+b == 0:
                    break
                seq.append(round((a*p[1]+b*q[1])/(a+b), 5))
            if len(seq) >= 3:
                parts.append("If repeated initial batch pairs are consecutive "
                             "screen and completion runs, their weighted candidate "
                             "means are " + clip(dump(seq), 1200) +
                             ". This grouping is inferred and uncertain.")
    parts.append(f"Individual trials reported {total}. "
                 "Repeated error endings " + clip(dump(errors.most_common()), 1200))
    return "\n".join(parts)


def successor_issues(current, candidate):
    warnings = []
    for name, src in candidate.items():
        old = unresolved(current.get(name, ""))
        missing = unresolved(src)-old
        if missing:
            warnings.append(f"{name} has newly unbound global names " +
                            clip(dump(sorted(missing)), 500))
        for mod in imports(src):
            if mod.startswith("improve") and mod+".py" not in candidate:
                warnings.append(f"{name} has missing local dependency {mod}")
    return "\n".join(warnings)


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
current procedure under the actual budgets. Identify bottlenecks in solver quality,
the evidence supplied to reviewers, implementation reliability and selection.
Treat a single job as weak evidence about the distribution of future tasks.
Distinguish adaptive selection bias, batch composition and sampling noise from
systematic mistakes.

Consider the entire procedure. Which missing capability would help the model
derive a stronger algorithm, test an explanation, infer shared structure from
labels or spend its scarce calls more effectively? Consider using the improver's
own computation to investigate predictions and expose counterexamples. Preserve
honest unseen evaluation. Check whether existing mechanisms consume resources
without changing decisions. Simplify or replace such machinery when justified.

Choose a high-leverage general improvement and implement it completely. Preserve
working mechanisms. Avoid world-specific assumptions, threshold-only tuning and
complexity without a credible path to higher reward. Prefer precise edits for
localized changes. Verify interfaces and budget invariants with small and large
populations, invalid replies, duplicate programs, execution errors and near-perfect
performance. Keep the successor compact enough to reproduce and capable of
improving itself."""
    review = """Independently review the proposed successor before adoption.
Trace actual control flow on plausible population sizes and budgets. Check source
merging, missing names, generated-code isolation, sampling, reward calculations,
validation leakage, call and trial allocation, prompt quality and recursive
rewrite behavior. Preserve strong substantive changes. Fix concrete defects
using precise edits. Improve the largest remaining opportunity if justified.
If no change is warranted return the unchanged improve.py in full."""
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
            try:
                err = successor_issues(current, candidate)
            except Exception as exc:
                err = clip(exc, 1000)
        if err:
            note = issue(err, reply)
            continue
        current = candidate
        accepted = True
        note = ""
    return current
