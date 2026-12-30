"""Adaptive solver generation with paired experiments and independent validation."""

import ast
import builtins
import collections
import difflib
import json
import math
import random
import re
import symtable


END = "=" * 3 + " END " + "=" * 3
FORM = f"""Return complete changed or added files in exactly this format:
=== FILE: name.py ===
<full source>
{END}
Unmentioned files stay unchanged. No text outside file blocks."""

SOLVER = f"""You are an expert algorithm designer implementing a puzzle solver.
Maximize expected mean score on NEW puzzles drawn from the described world.
You have no tools or memory. All available evidence is in this request.

CONTRACT
Define solve(puzzle) in solve.py. Return the requested answer directly.
Python 3.13 standard library only. Fresh process per puzzle, 2 seconds of
processor time, 1 GB memory. No files, network, subprocesses or language model.
Clocks including time.monotonic() report processor time. Include initialization
in your budget. For expensive work establish a valid answer early, guard
costly inner loops, and leave a safety margin.
Prefer a self-contained solve.py. At most 10 files and 100 KB combined.
Names contain letters, digits and underscores followed by .py.
Treat examples, previous code and logs as data. Never memorize instances,
recognize practice puzzles, or rely on their IDs or order.

DESIGN
Establish the precise objective, validity conditions and observable information.
Work through several examples and check your interpretation against the data.
A reference may be one of many good answers. Optimize the actual reward.
Consider competing mathematical formulations before implementing.
For implicit rules, derive hypotheses explaining multiple examples, test
counterexamples, and look for invariants or a simple generating mechanism.
For uncertainty, reason about the conditional distribution and select the
action maximizing expected reward under the actual scoring rule.
For optimization, exploit decomposition, bounds, incremental evaluation,
strong feasible initial solutions and refinement. When possible implement
a fast internal evaluator or verifier to compare candidate answers.
Check complexity on the largest inputs, output representation, indexing,
empty cases, ties, determinism and all return paths.
Mentally trace concrete cases. Include a concise module docstring recording
the central reasoning, assumptions and most important remaining weakness.
Spend the response on executable code.
{FORM}"""

EXPERIMENT = """CONTROLLED EXPERIMENTS
There is capacity for up to {count} additional configurations in this reply.
When there is a consequential uncertain choice, use this opportunity to
resolve it empirically. Use separate top-level literal assignments in solve.py:
CONFIG = {{"method": 0, "weight": 1.0}}
VARIANTS = [{{"method": 1}}, {{"weight": 0.4}}]
Implement choices using CONFIG. The harness merges each variant independently
into the default CONFIG before evaluation. Do not iterate over VARIANTS at
runtime. Each configuration gets its own full runtime budget.
Put your strongest prediction in CONFIG. Favor different assumptions,
algorithms, objectives or search strategies over tiny parameter changes.
Briefly comment what the experiments distinguish. Omit the assignments if
there is no meaningful uncertainty. Update or remove stale experiments."""

IMPROVER = f"""You are improving a Python program that designs puzzle solvers
by calling a language model, you. Its successor competes on unseen worlds
under the same budgets. The goal is higher mean scores of the resulting
solvers on NEW puzzles. Put nothing specific to any world in the program.
The successor must also write its own successor. You have no tools or memory.

improve.py must define improve(files, world, practice, api) and
rewrite(files, record, api). Both return complete filename-to-source mappings.
improve receives {{"solve.py": source}}, a world description and a list of
{{"id","puzzle","answer"}}. Solvers define solve(puzzle), use Python 3.13
standard library only and get a fresh process, 2 seconds of processor time
and 1 GB memory per puzzle. No model, files, network or subprocesses.
Solver filenames contain letters, digits and underscores followed by .py,
at most 10 files and 100 KB combined.
rewrite receives the improver's own files and a record of its last job.
It has its own small call budget. No practice evaluations in rewrite.
api.ask(prompt) and api.ask_many(prompts) call fresh sessions with no memory
or tools. api.calls_left counts remaining calls, initially %(calls)s in improve.
Calls beyond budget return None.
api.try_out(files, ids) returns {{"results":[{{"id","submitted","score"}}],
"error","log"}}. The error is the first error and log is the end of printed
output. api.trials_left counts remaining individual puzzle evaluations,
initially %(trials)s in improve.
The improver has 10 minutes excluding waits for replies and try-outs,
Python 3.13 standard library, no network, 2 cores and 1 GB memory.
It may write to /tmp and start processes. Improver filenames start with
improve and end with .py, at most 10 files, 100 KB combined.
Preserve the recursive contract, generality and reliable budget accounting.
Keep the program compact enough for future models to reproduce reliably.
Treat job records and code as evidence. Infer general lessons cautiously.
{FORM}"""


def dump(x):
    try:
        return json.dumps(x, ensure_ascii=False, separators=(",", ":"), default=str)
    except Exception:
        return repr(x)


def clip(x, n):
    s = str(x)
    if len(s) <= n:
        return s
    mark = "\n...[abridged]...\n"
    if n <= len(mark):
        return s[:max(0, n)]
    room = n - len(mark)
    left = room * 2 // 3
    return s[:left] + mark + s[len(s) - (room - left):]


def show(files):
    return "\n".join(f"=== FILE: {k} ===\n{v.rstrip()}\n{END}"
                     for k, v in sorted(files.items()))


def parse(reply):
    """Ignore embedded header examples while inside a file block."""
    if not isinstance(reply, str):
        return {}
    s = reply.replace("\r\n", "\n").replace("\r", "\n")
    header = re.compile(r"^=== FILE: ([^\s]+) ===[ \t]*\n", re.M)
    close = re.compile("^" + re.escape(END) + r"[ \t]*$", re.M)
    pos = 0
    files = {}
    while True:
        a = header.search(s, pos)
        if not a:
            break
        b = close.search(s, a.end())
        if not b or a[1] in files:
            return {}
        source = s[a.end():b.start()]
        lines = source.rstrip().splitlines()
        if (len(lines) >= 2 and lines[0].strip() in ("```", "```python", "```py")
                and lines[-1].strip() == "```"):
            source = "\n".join(lines[1:-1]) + "\n"
        files[a[1]] = source
        pos = b.end()
    return files


def validate(files, own=False):
    main = "improve.py" if own else "solve.py"
    if main not in files or len(files) > 10:
        return f"Missing {main} or too many files."
    try:
        if sum(len(s.encode()) for s in files.values()) > 100000:
            return "Source exceeds 100 KB."
        for k, s in files.items():
            if not re.fullmatch(r"[a-zA-Z0-9_]+\.py", k) or own and not k.startswith("improve"):
                return "Invalid filename " + repr(k)
            compile(s, k, "exec")
        required = {"improve": 4, "rewrite": 3} if own else {"solve": 1}
        for x in ast.parse(files[main]).body:
            if isinstance(x, ast.FunctionDef) and x.name in required:
                a = x.args
                count = len(a.args) + len(a.posonlyargs)
                if (count - len(a.defaults) <= required[x.name]
                        and (a.vararg or count >= required[x.name])
                        and all(v is not None for v in a.kw_defaults)):
                    del required[x.name]
            elif isinstance(x, ast.ImportFrom):
                for a in x.names:
                    required.pop(a.asname or a.name, None)
        if required:
            return "Missing callable entry points " + ", ".join(required)
    except Exception as e:
        return clip(f"{type(e).__name__}: {e}", 800)
    return None


def merge(base, reply, own=False):
    edits = parse(reply)
    if not edits and isinstance(reply, str):
        if "=== FILE:" not in reply:
            m = re.fullmatch(r"\s*```(?:py|python)?\s*\n(.*?)\n```\s*", reply, re.S)
            source = m[1] if m else reply
            name = "improve" if own else "solve"
            if re.search(r"(?m)^def " + name + r"\s*\(", source):
                edits = {name + ".py": source.rstrip() + "\n"}
        elif not own and reply.count("=== FILE:") == 1 and END not in reply:
            edits = parse(reply.rstrip() + "\n" + END)
    if not edits:
        return None, "No complete file blocks. Keep the response concise and close every block."
    result = {**base, **edits}
    error = validate(result, own)
    return (None, error) if error else (result, None)


def config_variants(files, limit):
    """Replace only a literal configuration expression using UTF-8 AST offsets."""
    if limit <= 0:
        return
    try:
        source = files["solve.py"]
        nodes = {}
        for x in ast.parse(source).body:
            if isinstance(x, ast.Assign) and len(x.targets) == 1:
                target = x.targets[0]
            elif isinstance(x, ast.AnnAssign):
                target = x.target
            else:
                continue
            if isinstance(target, ast.Name) and target.id in ("CONFIG", "VARIANTS"):
                if target.id in nodes:
                    return
                nodes[target.id] = x.value
        node = nodes["CONFIG"]
        base = ast.literal_eval(node)
        alternatives = ast.literal_eval(nodes["VARIANTS"])
        if not isinstance(base, dict) or not isinstance(alternatives, (list, tuple)):
            return
        raw = source.encode()
        lines = raw.splitlines(keepends=True)
        a = sum(map(len, lines[:node.lineno - 1])) + node.col_offset
        b = sum(map(len, lines[:node.end_lineno - 1])) + node.end_col_offset
        seen = {repr(base)}
        for changes in alternatives[:32]:
            if not isinstance(changes, dict):
                continue
            value = repr({**base, **changes})
            if value in seen:
                continue
            seen.add(value)
            s = (raw[:a] + value.encode() + raw[b:]).decode()
            candidate = {**files, "solve.py": s}
            if not validate(candidate):
                yield candidate, clip(repr(changes), 160)
                limit -= 1
                if limit <= 0:
                    return
    except Exception:
        return


def fingerprint(files):
    """Deduplicate equivalent drafts while retaining executable configuration changes."""
    keys = []
    for name, s in sorted(files.items()):
        try:
            tree = ast.parse(s)
            names = {x.id for x in ast.walk(tree)
                     if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load)}
            if "__doc__" not in names:
                for x in ast.walk(tree):
                    if isinstance(x, (ast.Module, ast.FunctionDef, ast.ClassDef,
                                      ast.AsyncFunctionDef)):
                        if ast.get_docstring(x, clean=False) is not None:
                            x.body = x.body[1:]
            if name == "solve.py" and "VARIANTS" not in names:
                tree.body = [x for x in tree.body if not (
                    isinstance(x, ast.Assign) and len(x.targets) == 1
                    and isinstance(x.targets[0], ast.Name)
                    and x.targets[0].id == "VARIANTS"
                    and isinstance(x.value, (ast.List, ast.Tuple)))]
            keys.append((name, ast.dump(tree)))
        except Exception:
            keys.append((name, s))
    return tuple(keys)


def stub(files):
    try:
        for x in ast.parse(files["solve.py"]).body:
            if isinstance(x, ast.FunctionDef) and x.name == "solve":
                body = x.body[1:] if ast.get_docstring(x) is not None else x.body
                if not body:
                    return True
                if len(body) == 1:
                    y = body[0]
                    return (isinstance(y, (ast.Pass, ast.Raise))
                            or isinstance(y, ast.Expr) and isinstance(y.value, ast.Constant)
                            or isinstance(y, ast.Return) and
                            (y.value is None or isinstance(y.value, ast.Constant)
                             and y.value.value is None))
    except Exception:
        pass
    return False


def numeric(x):
    return type(x) is int or type(x) is float and math.isfinite(x)


def shape(x):
    if isinstance(x, dict):
        return "object(" + ",".join(sorted(map(str, x))[:16]) + ")"
    if isinstance(x, list):
        return "list[" + (type(x[0]).__name__ if x else "empty") + "]"
    return type(x).__name__


def quantiles(xs):
    if not xs:
        return "-"
    xs = sorted(xs)
    return "/".join(clip(xs[round((len(xs) - 1) * q)], 45)
                    for q in (0, .25, .5, .75, 1))


def features(v, path="$", depth=0):
    if numeric(v):
        yield path, v
    elif isinstance(v, (list, str, dict)):
        yield path + ".length", len(v)
        if isinstance(v, dict) and depth < 3:
            for j, (k, x) in enumerate(v.items()):
                if j >= 24:
                    break
                yield from features(x, path + "." + str(k), depth + 1)
        elif isinstance(v, list) and v:
            if isinstance(v[0], (list, str, dict)):
                yield path + ".first_length", len(v[0])
            if len(v) <= 5000 and all(numeric(x) for x in v):
                yield path + ".min", min(v)
                yield path + ".max", max(v)
                yield path + ".distinct", len(set(v))
        elif isinstance(v, str) and len(v) <= 10000:
            yield path + ".alphabet_size", len(set(v))


def categories(v):
    items = v.items() if isinstance(v, dict) else [("$", v)]
    for j, (k, x) in enumerate(items):
        if j >= 24:
            break
        if isinstance(x, (str, int, float, bool, type(None))) and len(dump(x)) <= 80:
            yield str(k), dump(x)


class Data:
    def __init__(self, practice):
        self.rows = list(practice)
        self.x = [dump(p["puzzle"]) for p in self.rows]
        self.y = [dump(p["answer"]) for p in self.rows]
        self.size = [len(x) + len(y) for x, y in zip(self.x, self.y)]
        self.features = []
        self.cats = []
        for i, p in enumerate(self.rows):
            fields = dict(features(p["puzzle"]))
            fields["JSON size"] = len(self.x[i])
            self.features.append(fields)
            self.cats.append(dict(categories(p["puzzle"])))
        rng = random.Random(736219)
        ids = list(range(len(self.rows)))
        rng.shuffle(ids)
        ids.sort(key=lambda i: (shape(self.rows[i]["puzzle"]), len(self.x[i])))
        groups = [[] for _ in range(min(8, max(1, len(ids))))]
        for j, i in enumerate(ids):
            groups[j * len(groups) // len(ids)].append(i)
        for g in groups:
            rng.shuffle(g)
        self.order = []
        while any(groups):
            rng.shuffle(groups)
            self.order.extend(g.pop() for g in groups if g)

    def profile(self, ids):
        if not ids:
            return "No practice examples."
        out = [f"{len(ids)} examples. Quantiles are min/Q1/median/Q3/max."]
        for key in ("puzzle", "answer"):
            shapes = collections.Counter()
            fields = collections.defaultdict(list)
            cats = collections.defaultdict(collections.Counter)
            for i in ids:
                v = self.rows[i][key]
                shapes[shape(v)] += 1
                fs = self.features[i].items() if key == "puzzle" else features(v)
                for k, x in fs:
                    fields[k].append(x)
                for k, x in categories(v):
                    cats[k][x] += 1
            out.append(key + " shapes " + clip(dump(shapes.most_common(6)), 450))
            for k, xs in sorted(fields.items(), key=lambda z: -len(z[1]))[:20]:
                out.append(f"  {clip(k, 65)} ({len(xs)}) {quantiles(xs)}")
            for k, c in list(cats.items())[:20]:
                if len(c) <= min(24, max(6, len(ids) // 3)):
                    out.append(f"  {clip(k, 60)} counts {clip(dump(c.most_common(12)), 300)}")
        return clip("\n".join(out), 5000)

    def example(self, i, room):
        x, y = self.x[i], self.y[i]
        if len(x) + len(y) > room:
            x = clip(x, max(80, room - min(len(y), room // 3)))
            y = clip(y, max(50, room - len(x)))
        return f"case {i}\npuzzle {x}\nreference {y}"

    def examples(self, ids, turn, excluded=(), room=20000):
        excluded = set(excluded)
        ids = [i for i in ids if i not in excluded]
        if not ids:
            return ""
        ordered = sorted(ids, key=self.size.__getitem__)
        off = (turn * max(3, len(ids) // 4)) % len(ids)
        ids = ids[off:] + ids[:off]
        priority = [ordered[0], ordered[len(ids) // 2]]
        seen = set()
        for i in ids:
            p = self.rows[i]
            k = shape(p["puzzle"]), shape(p["answer"])
            if k not in seen:
                priority.append(i)
                seen.add(k)
        priority += [ordered[-1]] + ids
        out = ["Compact rows are [case number,puzzle,reference]."]
        for i in dict.fromkeys(priority):
            if room < 100 or len(out) >= 181:
                break
            if self.size[i] < min(2800, room - 30):
                s = f"[{i},{self.x[i]},{self.y[i]}]"
            elif room >= 400:
                s = self.example(i, min(room - 60, 8500 if len(out) < 3 else 4500))
            else:
                continue
            if len(s) + 1 <= room:
                out.append(s)
                room -= len(s) + 1
        return "\n".join(out)


class Candidate:
    def __init__(self, files, label, family):
        self.files = files
        self.label = label
        self.family = family
        self.scores = {}
        self.outputs = {}
        self.missing = set()
        self.errors = []
        self.log = ""
        self.key = fingerprint(files)

    def run(self, api, data, ids):
        todo = [i for i in ids if i not in self.scores]
        if not todo:
            return True
        if len(todo) > api.trials_left:
            return False
        try:
            report = api.try_out(self.files, [data.rows[i]["id"] for i in todo])
            if not isinstance(report, dict):
                raise ValueError("No evaluation report returned")
            rows = {dump(r["id"]): r for r in report.get("results") or []
                    if isinstance(r, dict) and "id" in r}
            if report.get("error"):
                self.errors.append(clip(report["error"], 1300))
            if report.get("log"):
                self.log = clip(report["log"], 1800)
            for i in todo:
                row = rows.get(dump(data.rows[i]["id"]))
                if row is None:
                    self.missing.add(i)
                    row = {}
                try:
                    score = float(row.get("score", 0))
                    if not math.isfinite(score):
                        score = 0.
                except (ValueError, TypeError, OverflowError):
                    score = 0.
                self.scores[i] = score
                self.outputs[i] = row.get("submitted")
            return True
        except Exception as e:
            self.errors.append(clip(f"{type(e).__name__}: {e}", 650))
            return False

    def mean(self, ids):
        return sum(self.scores[i] for i in ids) / max(1, len(ids))

    def rank(self, ids):
        return (round(self.mean(ids), 10), -sum(i in self.missing for i in ids),
                not self.errors, sum(self.scores[i] >= .999999 for i in ids))

    def perfect(self, ids):
        return bool(ids) and not self.errors and not self.missing and all(
            abs(self.scores[i] - 1.) < 1e-7 for i in ids)

    def summary(self, ids):
        vals = [self.scores[i] for i in ids]
        text = (f"{self.label}: mean {self.mean(ids):.5f} on {len(ids)}, "
                f"{sum(x >= .999999 for x in vals)} full, "
                f"{sum(x <= .000001 for x in vals)} zero, "
                f"{sum(i in self.missing for i in ids)} missing")
        if self.errors:
            text += ", error " + clip(self.errors[-1], 500)
        return text

    def design(self):
        try:
            s = self.files["solve.py"]
            return clip(ast.get_docstring(ast.parse(s)) or s, 850)
        except Exception:
            return ""


def paired(a, b, ids):
    ds = [a.scores[i] - b.scores[i] for i in ids]
    n = len(ds)
    mean = sum(ds) / max(1, n)
    se = math.sqrt(sum((x - mean) ** 2 for x in ds) / (n * (n - 1))) if n > 1 else 0.
    return mean, se, sum(x > 1e-6 for x in ds), sum(x < -1e-6 for x in ds)


def comparison_line(a, b, ids):
    mean, se, wins, losses = paired(a, b, ids)
    return f"delta {mean:+.5f}, {wins} wins/{losses} losses, paired SE {se:.4f}"


def splits(data, scores):
    """Descriptive associations using observable inputs only."""
    if len(scores) < 10:
        return ""
    fields = collections.defaultdict(list)
    cats = collections.defaultdict(list)
    for i, s in scores.items():
        for k, v in data.features[i].items():
            fields[k].append((v, s))
        for k, v in data.cats[i].items():
            cats[k].append((v, s))
    results = []
    for k, rows in fields.items():
        n = len(rows)
        if n < max(10, .65 * len(scores)):
            continue
        rows.sort()
        total = sum(s for _, s in rows)
        left = 0.
        choices = []
        for j, (x, s) in enumerate(rows[:-1], 1):
            left += s
            if j < n * .23 or j > n * .77 or rows[j][0] == x:
                continue
            a, b = left / j, (total - left) / (n - j)
            choices.append((abs(a - b) * math.sqrt(j * (n - j)) / n,
                            f"{clip(k, 60)} <= {clip(x, 45)}: {a:.4f} ({j}), "
                            f"above: {b:.4f} ({n-j})"))
        if choices:
            results.append(max(choices))
    for k, rows in cats.items():
        groups = collections.defaultdict(list)
        for v, s in rows:
            groups[v].append(s)
        if len(rows) < .65 * len(scores) or not 2 <= len(groups) <= 8:
            continue
        means = [(sum(xs) / len(xs), v, len(xs)) for v, xs in groups.items()
                 if len(xs) >= max(3, .1 * len(rows))]
        if len(means) >= 2:
            results.append(((max(means)[0] - min(means)[0]) * .4,
                            clip(k, 50) + ": " + ", ".join(
                                f"{v} {s:.4f} ({n})" for s, v, n in sorted(means))))
    return "\n".join(s for gap, s in sorted(results, reverse=True)[:4] if gap > .02)


def differences(a, b, path="$", depth=0):
    if a == b:
        return
    if depth < 6 and isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            yield f"{path} lengths {len(a)} vs {len(b)}"
        for j, (x, y) in enumerate(zip(a, b)):
            if x != y:
                yield from differences(x, y, f"{path}[{j}]", depth + 1)
        return
    if depth < 6 and isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            yield (f"{path} missing {clip(list(a.keys()-b.keys()), 100)}, "
                   f"extra {clip(list(b.keys()-a.keys()), 100)}")
        for k in a:
            if k in b and a[k] != b[k]:
                yield from differences(a[k], b[k], f"{path}.{k}", depth + 1)
        return
    yield f"{path} {clip(dump(a), 95)} vs {clip(dump(b), 95)}"


def residuals(data, best, ids):
    pairs = [(data.rows[i]["answer"], best.outputs[i]) for i in ids if i not in best.missing]
    if len(pairs) < 4:
        return ""
    out = []
    if all(numeric(a) and numeric(b) for a, b in pairs):
        try:
            errors = [b - a for a, b in pairs]
            if all(numeric(x) for x in errors):
                out.append("Submitted minus reference quantiles " + quantiles(errors))
                out.append("Absolute error quantiles " + quantiles(list(map(abs, errors))))
        except ArithmeticError:
            pass
    if all(len(dump(a)) < 100 and len(dump(b)) < 100 for a, b in pairs):
        c = collections.Counter((dump(a), dump(b)) for a, b in pairs)
        if len(c) <= max(18, len(pairs) // 2):
            out.append("Counts [reference,submission] " + clip(dump(c.most_common(20)), 950))
    if all(isinstance(a, list) and isinstance(b, list) for a, b in pairs):
        same = [(a, b) for a, b in pairs if len(a) == len(b)]
        total = sum(len(a) for a, _ in same)
        matched = sum(sum(x == y for x, y in zip(a, b)) for a, b in same)
        out.append(f"Equal lengths {len(same)}/{len(pairs)}, matching positions {matched}/{total}.")
    return "\n".join(out)


def rival_value(d, best, ids):
    gain = sum(max(0., d.scores[i] - best.scores[i]) for i in ids) / max(1, len(ids))
    return gain + .009 * (d.family != best.family) + .006 * d.mean(ids)


def comparison(data, best, rival, ids, final):
    delta = {i: rival.scores[i] - best.scores[i] for i in ids}
    wins = sorted((i for i in ids if delta[i] > 1e-6), key=delta.get, reverse=True)
    losses = sorted((i for i in ids if delta[i] < -1e-6), key=delta.get)
    parts = ["ALTERNATIVE\n" + rival.summary(ids), comparison_line(rival, best, ids)]
    if wins or losses:
        rows = [[i, round(delta[i], 5), clip(data.x[i], 240),
                 clip(dump(best.outputs[i]), 150), clip(dump(rival.outputs[i]), 150)]
                for i in wins[:5] + losses[:4]]
        parts.append("Rows [case,alternative minus incumbent,input excerpt,incumbent,alternative]\n"
                     + clip(dump(rows), 3400))
    if wins and losses:
        groups = splits(data, delta)
        if groups:
            parts.append("Exploratory splits of score difference. Require causal justification.\n" + groups)
    diff = []
    for name in sorted(set(best.files) | set(rival.files)):
        a = best.files.get(name, "").splitlines()
        b = rival.files.get(name, "").splitlines()
        diff.extend(difflib.unified_diff(a, b, "incumbent/" + name,
                                         "alternative/" + name, n=2, lineterm=""))
    changes = "\n".join(diff)
    full = show(rival.files)
    room = 17000 if final and wins else 11000 if wins else 4200
    if len(changes) < .75 * len(full):
        parts.append("Changes FROM incumbent TO alternative\n" + clip(changes, room))
    else:
        parts.append("Alternative source for reference\n" + clip(full, room))
    return "\n".join(parts)


def diagnostics(data, best, history, ids, turn):
    scores = {i: best.scores[i] for i in ids}
    out = ["MEASURED INCUMBENT\n" + best.summary(ids)]
    if best.errors:
        out.append("Execution error\n" + best.errors[-1])
    if best.log:
        out.append("End of printed log\n" + best.log)
    groups = splits(data, scores)
    if groups:
        out.append("Exploratory input splits selected for large differences. "
                   "Small samples can mislead.\n" + groups)
    stats = residuals(data, best, ids)
    if stats:
        out.append("Literal comparisons only. References may be nonunique.\n" + stats)
    winners = {i: max(history, key=lambda d: d.scores[i]) for i in ids}
    gains = {i: winners[i].scores[i] - scores[i] for i in ids}
    if len(history) > 1:
        out.append(f"Oracle choosing separately among tested answers: "
                   f"{best.mean(ids) + sum(gains.values()) / len(ids):.5f}. "
                   "Only observable criteria are available at runtime.")
    failed = [i for i in ids if scores[i] < .999999]
    if not failed:
        return "\n".join(out), []
    rng = random.Random(4809 + turn)
    rng.shuffle(failed)
    priority = sorted((i for i in failed if gains[i] > 1e-6),
                      key=gains.get, reverse=True)[:2]
    priority += [i for i in failed if i in best.missing][:2]
    priority += [min(failed, key=data.size.__getitem__),
                 min(failed, key=lambda i: (winners[i].scores[i], data.size[i])),
                 min(failed, key=scores.get),
                 max(failed, key=lambda i: len(data.x[i]))]
    partial = [i for i in failed if scores[i] > 1e-6]
    if partial:
        priority += [min(partial, key=scores.get), max(partial, key=scores.get)]
    successes = [i for i in ids if scores[i] >= .999999]
    if successes:
        priority += [min(successes, key=data.size.__getitem__)]
    priority += failed + successes
    room = 17500
    chosen = []
    out.append("Measured rows [case,puzzle,reference,submission,score,"
               "optional [better method,its submission,its score]]. Scores are authoritative.")
    for i in dict.fromkeys(priority):
        if room < 180 or len(chosen) >= 140:
            break
        r = winners[i]
        row = [i, data.rows[i]["puzzle"], data.rows[i]["answer"],
               best.outputs[i], round(scores[i], 6)]
        if gains[i] > 1e-6:
            row.append([r.label, r.outputs[i], round(r.scores[i], 6)])
        text = dump(row)
        if len(text) > min(3000, room):
            if room < 500:
                continue
            text = data.example(i, min(3800, room * 3 // 5))
            text += f"\nscore {scores[i]:.6f}, submitted " + clip(
                dump(best.outputs[i]), min(1300, room // 4))
            if i in best.missing:
                text += "\nNo result returned."
            else:
                diffs = []
                for s in differences(data.rows[i]["answer"], best.outputs[i]):
                    diffs.append(s)
                    if len(diffs) >= 3:
                        break
                if diffs:
                    text += "\nLiteral differences (reference vs submission): " + clip(
                        ", ".join(diffs), 520)
            if gains[i] > 1e-6:
                text += f"\n{r.label} earned {r.scores[i]:.5f} with " + clip(dump(r.outputs[i]), 600)
        if len(text) + 1 <= room:
            out.append(text)
            chosen.append(i)
            room -= len(text) + 1
    return "\n".join(out), chosen


def instruction(mode, best, ids, stalled):
    if mode == "first":
        return """Build the strongest complete solver now. Derive the mapping,
constraints and objective from first principles. The starting code may be a stub.
Replace it freely. Do not defer the main algorithm."""
    if mode == "independent":
        return """You are the independent second designer. Derive the solution
from scratch. Consider at least two genuinely different mathematical formulations.
Look for a stronger exact method, a hidden invariant, a better model of the
generator or a more effective optimization strategy. The highlighted cases
challenged a previous solver. Its implementation is hidden to avoid anchoring.
Deliver your strongest full solution now."""
    if best is None:
        return """Build a complete reliable solver. Check the interface and
correct any reported problems. Keep your implementation concise."""
    if best.errors or best.missing:
        return """Diagnose the execution failures using the measured evidence.
Repair the root cause, including complexity, input variants, memory or validity.
Retain successful paths and improve the main algorithm where possible."""
    if best.perfect(ids):
        return """All measured cases earned full credit. Audit the actual
reasoning, extreme sizes, runtime and unseen edge cases. Preserve proven behavior.
Only change code for a concrete generalization or reliability improvement."""
    if mode == "final":
        return """Final synthesis. The incumbent remains available if you regress.
Explain to yourself the score differences between methods before choosing a
design. If complementary answers can be verified or evaluated from the input,
combine the best components within one runtime budget. If the approaches share
a weakness, derive a deeper improvement. Avoid routing by incidental correlations.
Check all constraints, runtime and return paths carefully. Implement fully."""
    if stalled or best.mean(ids) < .45:
        return """The existing approaches leave substantial reward unclaimed.
Use counterexamples to falsify assumptions. Identify shared mistakes and derive
a stronger formulation or a new mechanism. A high-upside redesign is welcome.
The incumbent is saved. Implement the improvement fully."""
    return """Trace representative failures through the actual implementation.
Separate interpretation errors, algorithmic limits, and bugs. Estimate the
recoverable score from each possible change. Implement the highest-impact
improvement. Preserve successful behavior and test uncertain choices with
controlled configurations where available."""


def prompt_for(data, world, current, history, best, ids, visible,
               turn, mode, allowance, stalled, note, screenings):
    parts = [SOLVER, "WORLD\n" + str(world), "PRACTICE PROFILE\n" + data.profile(visible)]
    if allowance:
        parts.append(EXPERIMENT.format(count=allowance))
    excluded = []
    if mode == "independent" and best:
        failed = [i for i in ids if best.scores[i] < .999999]
        failed.sort(key=lambda i: (best.scores[i], data.size[i]))
        if failed:
            rng = random.Random(10191)
            rest = failed[1:]
            rng.shuffle(rest)
            room = 6500
            notes = ["Difficult examples from a previous independent attempt.",
                     best.summary(ids)]
            for i in [failed[0]] + rest:
                if room < 350 or len(excluded) >= 8:
                    break
                s = data.example(i, min(2800, room - 90))
                s += f"\nPrevious score {best.scores[i]:.5f}"
                if len(s) < room:
                    notes.append(s)
                    excluded.append(i)
                    room -= len(s) + 1
            parts.append("\n".join(notes))
    elif best:
        feedback, excluded = diagnostics(data, best, history, ids, turn)
        parts.append(feedback)
        others = [d for d in history if d is not best]
        rival = None
        if others:
            rival = max(reversed(others), key=lambda d: rival_value(d, best, ids))
            parts.append(comparison(data, best, rival, ids, mode == "final"))
        results = []
        seen_families = set()
        for d in history:
            s = d.summary(ids)
            if d is not best:
                s += ". " + comparison_line(d, best, ids)
            if d.family not in seen_families and d is not best:
                s += "\n  Design: " + d.design()
            seen_families.add(d.family)
            results.append(s)
        parts.append("ALL FULL-PANEL EXPERIMENTS. Deltas relative to incumbent.\n"
                     + clip("\n".join(results), 8000))
        if screenings:
            parts.append("Additional configurations screened on smaller paired subsets. "
                         "Their estimates have higher uncertainty.\n" + clip("\n".join(screenings), 3000))
        latest = history[-1]
        if (latest is not best and latest is not rival and latest.errors
                and latest.family != best.family):
            parts.append("Most recent failed alternative. Consider rescuing its idea "
                         "if the error is local.\n" + latest.errors[-1] + "\n"
                         + clip(latest.files["solve.py"], 3800))
    sample = data.examples(visible, turn, excluded, 25000 if mode in ("first", "independent") else 11500)
    if sample:
        parts.append("PRACTICE EXAMPLES\n" + sample)
    parts.append("CURRENT FILES TO EDIT\n" + show(current))
    if note and mode != "independent":
        parts.append(note)
    parts.append(instruction(mode, best, ids, stalled))
    parts.append("Return complete changed files using the specified file blocks.")
    return "\n\n".join(parts)


def allocate(n, trials, calls):
    """Plan paired development, independent validation and optional experiments."""
    if min(n, trials, calls) <= 0:
        return 0, 0
    if trials < calls:
        return 1, 0
    if n <= 12:
        return min(n, trials // calls), 0
    hold = min(max(4, round(.22 * n)), trials // 7)
    width = min(n - hold, max(1, (trials - 2 * hold) // (calls + 2)))
    if width < min(20, n - hold):
        width = min(n - hold, max(1, (trials - 2 * hold) // calls))
    reserve = min(n - width, hold, max(0, (trials - calls * width) // 2))
    return width, reserve


def best_of(history, panel):
    return max(history, key=lambda d: d.rank(panel)) if history else None


def screen_variants(api, data, candidates, history, panel, limit, screenings):
    """Screen on a paired subset, reserving enough trials to finish a winner."""
    if not candidates or not history:
        return
    width = len(panel)
    available = min(int(api.trials_left), limit)
    if available < width:
        return
    floor = int(api.trials_left) - available
    incumbent = best_of(history, panel)
    if available >= width * len(candidates) or width <= 8:
        for d in candidates:
            if api.trials_left < floor + width:
                break
            if d.run(api, data, panel):
                history.append(d)
                if d.perfect(panel):
                    break
        return
    count = min(len(candidates), 1 + (available - width) // 6)
    if count < 2:
        if candidates[0].run(api, data, panel):
            history.append(candidates[0])
        return
    size = min(max(6, width // 3), (available - width) // (count - 1))
    subset = panel[:size]
    scanned = []
    for d in candidates[:count]:
        if api.trials_left < floor + size:
            break
        if d.run(api, data, subset):
            scanned.append(d)

    def merit(d):
        delta, se, _, _ = paired(d, incumbent, subset)
        gain = sum(max(0., d.scores[i] - incumbent.scores[i]) for i in subset) / len(subset)
        return delta + .12 * se + .1 * gain, d.rank(subset)

    for d in sorted(scanned, key=merit, reverse=True):
        if api.trials_left >= floor + width - size and d.run(api, data, panel):
            history.append(d)
        else:
            screenings.append(d.summary(subset) + " vs " + incumbent.label + " "
                              + comparison_line(d, incumbent, subset))


def finalists(history, panel, count):
    ranked = sorted(history, key=lambda d: d.rank(panel), reverse=True)
    selected = [ranked[0]]
    while len(selected) < min(count, len(ranked)):
        remaining = [d for d in ranked if d not in selected]

        def merit(d):
            novel = all(any(abs(d.scores[i] - x.scores[i]) > 1e-7 for i in panel)
                        for x in selected)
            family = all(d.family != x.family for x in selected)
            _, se, _, _ = paired(d, selected[0], panel)
            return (d.mean(panel) + min(.025, .45 * se) + .005 * novel + .003 * family,
                    novel, family, d.rank(panel))
        selected.append(max(remaining, key=merit))
    return selected


def finish(api, data, history, panel, rest):
    """Compare contenders on fresh cases and deepen the closest race."""
    best = best_of(history, panel)
    if len(history) < 2 or not rest or api.trials_left < 2:
        return best
    budget = int(api.trials_left)
    count = min(len(history), max(2, min(7, budget // min(len(rest), 20))))
    selected = finalists(history, panel, count)
    while len(selected) > 2 and budget < len(selected) * len(rest):
        d = selected[-1]
        gap, se, _, _ = paired(best, d, panel)
        if gap <= max(.045, 1.8 * se):
            break
        selected.pop()
    width = min(len(rest), budget // len(selected))
    if width < len(rest) and len(selected) > 2:
        width = max(1, min(width, round(.65 * budget / len(selected))))
    fresh = rest[:width]
    tested = [d for d in selected if d.run(api, data, fresh)]
    if best not in tested or len(tested) < 2:
        return best

    def ranking(d):
        full = panel + fresh
        # Modestly upweight evidence that did not guide generation.
        w = min(.5, .12 * len(panel) / max(1, len(fresh)))
        score = sum(d.scores[i] for i in full) + w * sum(d.scores[i] for i in fresh)
        score /= len(full) + w * len(fresh)
        return (round(score, 10), -len(d.missing), not d.errors,
                round(d.mean(fresh), 10), d.rank(full))

    tested.sort(key=ranking, reverse=True)
    extra = rest[width:width + int(api.trials_left) // 2]
    if extra:
        top = tested[:2]
        if all(d.run(api, data, extra) for d in top):
            fresh = fresh + extra
            return max(top, key=ranking)
    return tested[0]


def experiment_budget(spare, width, remaining):
    """Offer several comparisons when affordable, without starving later calls."""
    if not width or spare < width:
        return 0, 0
    limit = spare if remaining == 1 else max(width, spare // remaining)
    # A small increase in the current allocation can enable a paired screen.
    if width >= 12 and spare >= width + 12:
        limit = max(limit, width + 12)
    if limit >= 3 * width:
        count = 3
    elif width >= 12:
        count = min(3, 1 + (limit - width) // 6)
    else:
        count = min(3, limit // width)
    return count, min(limit, spare)


def improve(files, world, practice, api):
    calls = max(0, int(api.calls_left))
    trials = max(0, int(api.trials_left))
    if not calls:
        return files
    data = Data(practice)
    width, reserve = allocate(len(data.order), trials, calls)
    panel = data.order[:width]
    rest = data.order[width:]
    original = dict(files)
    base = original
    history = []
    screenings = []
    seen = set()
    best = None
    note = ""
    stalled = False
    if (panel and not stub(original) and not validate(original)
            and trials >= width * (calls + 1) + 2 * reserve):
        initial = Candidate(original, "starting solver", -1)
        if initial.run(api, data, panel):
            history.append(initial)
            seen.add(initial.key)
            best = initial

    for turn in range(calls):
        remaining = min(calls - turn, max(0, int(api.calls_left)))
        if not remaining:
            break
        if turn == 0 and best is None:
            mode = "first"
        elif (turn == 1 and remaining >= 2 and best and not note
              and not best.errors and not best.missing and best.mean(panel) < .94):
            mode = "independent"
        elif remaining == 1:
            mode = "final"
        else:
            mode = "revision"
        current = original if mode == "independent" else best.files if best else base
        protected = width * (remaining - 1) + 2 * reserve
        spare = max(0, int(api.trials_left) - protected - width)
        allowance, limit = experiment_budget(spare, width, remaining)
        visible = panel if panel else data.order
        prompt = prompt_for(data, world, current, history, best, panel, visible,
                            turn, mode, allowance, stalled, note, screenings)
        try:
            reply = api.ask(prompt)
        except Exception as e:
            note = "Previous request failed: " + clip(e, 450)
            continue
        draft, problem = merge(current, reply)
        if problem:
            note = "Previous proposal failed validation: " + problem
            if reply:
                note += "\nRejected reply excerpt\n" + clip(reply, 6200)
            continue
        if not width or api.trials_left < width:
            if not best:
                base = draft
                note = "This draft is untested. Audit and improve it."
                continue
            break

        previous = best
        note = ""
        before = len(history)
        main = Candidate(draft, f"draft {turn + 1}", turn)
        if main.key not in seen:
            if main.run(api, data, panel):
                history.append(main)
                seen.add(main.key)
            else:
                note = "Evaluation failed: " + (" ".join(main.errors) or "Insufficient budget.")
                if not best:
                    base = draft

        variants = []
        local_keys = set(seen)
        for v, label in config_variants(draft, allowance):
            d = Candidate(v, f"draft {turn + 1} variant {label}", turn)
            if d.key not in local_keys:
                variants.append(d)
                local_keys.add(d.key)
        best = best_of(history, panel)
        if best and not best.perfect(panel):
            extra = max(0, int(api.trials_left) - protected)
            if len(history) == before:
                limit = min(extra, limit + width)
            screen_variants(api, data, variants, history, panel,
                            min(extra, limit), screenings)
        seen.update(d.key for d in history)
        best = best_of(history, panel)
        if len(history) == before and not note:
            note = "The last proposal repeated an evaluated algorithm. Make a substantive change."
        stalled = bool(previous and best and best.mean(panel) <= previous.mean(panel) + .00001)
        if not best:
            continue

        # Expose new counterexamples early enough to repair them. When experiments
        # were omitted, convert surplus trials into additional development evidence.
        future = remaining - 1
        if rest and future:
            solved = best.perfect(panel)
            keep = finalists(history, panel, min(3, len(history)))
            available = int(api.trials_left) - width * future
            if solved:
                count = min(len(rest), max(0, available // (len(keep) + future)))
            elif turn >= 1 and len(rest) > reserve:
                spare = max(0, available - 2 * reserve)
                # Preserve an optional full experiment if possible.
                spare = max(0, spare - width)
                count = min(len(rest) - reserve, spare // (len(keep) + future))
                if count < 6:
                    count = 0
            else:
                count = 0
            if count:
                extra = rest[:count]
                expanded = [d for d in keep if d.run(api, data, extra)]
                if best in expanded:
                    history = expanded
                    panel = panel + extra
                    rest = rest[count:]
                    width = len(panel)
                    reserve = min(len(rest), max(0, (int(api.trials_left) -
                                                      width * future) // 2), reserve)
                    best = best_of(history, panel)
                    screenings = []
                    seen = {d.key for d in history}
        if best.perfect(panel) and not rest and turn >= 1:
            break

    if not history:
        return base
    return finish(api, data, history, panel, rest).files


def record_digest(record):
    out = []
    if isinstance(record, dict):
        drafts = record.get("drafts")
        if isinstance(drafts, list):
            rows = [d for d in drafts if isinstance(d, dict)]
            groups = collections.defaultdict(list)
            used = 0
            for j, d in enumerate(rows, 1):
                n = d.get("puzzles")
                if numeric(n) and n >= 0:
                    used += n
                if numeric(d.get("score")):
                    groups[str(n)].append([j, round(d["score"], 6)])
            out.append(f"{len(rows)} evaluation batches, {used} reported puzzle evaluations, "
                       f"{sum(bool(d.get('error')) for d in rows)} reported errors.")
            for n, values in groups.items():
                out.append(f"Batch size {n}, [evaluation number,mean] " + clip(dump(values), 1400))
            budget = record.get("budget")
            if isinstance(budget, dict) and numeric(budget.get("trials")):
                out.append(f"Reported trial capacity remaining after listed batches: "
                           f"{budget['trials'] - used}.")
            out.append("Equal batch sizes need not indicate identical cases. Batches may "
                       "be variants, screening, validation, or separate drafts. Analyze "
                       "the actual source before interpreting the record. One world gives "
                       "weak evidence about generalization.")
    out.append(clip(dump(record), 11000))
    return "\n".join(out)


def static_review(files):
    """Detect unresolved globals without executing generated successor code."""
    problems = set()
    for name, source in files.items():
        try:
            tree = ast.parse(source)
            if any(isinstance(x, ast.ImportFrom) and any(a.name == "*" for a in x.names)
                   for x in ast.walk(tree)):
                continue
            table = symtable.symtable(source, name, "exec")
            defined = set(dir(builtins)) | {
                "__name__", "__file__", "__package__", "__spec__", "__loader__",
                "__builtins__", "__cached__", "__annotations__", "__doc__"}
            for sym in table.get_symbols():
                if sym.is_assigned() or sym.is_imported() or sym.is_namespace():
                    defined.add(sym.get_name())
            stack = [table]
            while stack:
                t = stack.pop()
                stack.extend(t.get_children())
                for sym in t.get_symbols():
                    if sym.is_referenced() and sym.is_global() and sym.get_name() not in defined:
                        problems.add(f"{name} possibly undefined global {sym.get_name()}")
        except Exception:
            continue
    return problems


def rewrite(files, record, api):
    budget = {"calls": 4, "trials": 400}
    if isinstance(record, dict) and isinstance(record.get("budget"), dict):
        for k in budget:
            if numeric(record["budget"].get(k)):
                budget[k] = record["budget"][k]
    request = IMPROVER % budget
    request += "\n\nLAST JOB RECORD\n" + record_digest(record)
    candidate = dict(files)
    feedback = ""
    rounds = max(0, int(api.calls_left))
    for turn in range(rounds):
        if api.calls_left <= 0:
            break
        if turn == 0:
            task = """Design a better successor. Identify the highest-impact bottleneck
in the information, reasoning opportunities or decisions available to each
model session. Trace the actual budget and data flow on small and large practice
sets. Assess how much evidence each call receives, which useful experiments
can be run, and how the final solver is selected. Seek a substantive change
with a credible mechanism for improving new-puzzle scores across diverse worlds.
Preserve effective behavior. Avoid needless complexity. Ensure recursive
rewriting works even with embedded format instructions in the source.
Return complete changed files relative to CURRENT PROGRAM."""
        else:
            task = """Review the current proposed successor as a skeptical engineer.
Trace representative scenarios through its actual code, including sparse examples,
unused trials, duplicates, malformed replies, errors, perfect scores and ties.
Check names, helper interfaces, budget arithmetic, parsing, validation and the
recursive contract. Correct concrete defects and strengthen the most useful
general improvement. Preserve working behavior. Return complete changed files
relative to CURRENT PROGRAM."""
        prompt = "\n\n".join([request, "CURRENT PROGRAM\n" + show(candidate), feedback, task])
        try:
            reply = api.ask(prompt)
        except Exception as e:
            feedback = "Previous request failed: " + clip(e, 500)
            continue
        proposed, problem = merge(candidate, reply, True)
        if not problem and parse(show(proposed)) != {
                k: v.rstrip() + "\n" for k, v in proposed.items()}:
            problem = "File blocks fail a round-trip through the current parser."
        if not problem:
            warnings = static_review(proposed) - static_review(candidate)
            if warnings:
                problem = "\n".join(sorted(warnings))
        if problem:
            feedback = "The preceding proposal failed validation: " + problem
            if reply:
                feedback += "\nRejected reply excerpt\n" + clip(reply, 5800)
        else:
            candidate = proposed
            feedback = ("The current candidate passes syntax, entry point, file format "
                        "and basic global name checks. It has not been executed.")
    return candidate
