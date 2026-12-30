"""Adaptive solver development with staged trials and paired selection."""

import ast
import collections
import difflib
import json
import math
import random
import re
import zlib


END = "=" * 3 + " END " + "=" * 3
HEAD = "=" * 3 + " FILE: name.py " + "=" * 3
FORM = (
    "Return complete changed files in this exact format, without markdown:\n"
    + HEAD + "\n<full source>\n" + END +
    "\nOmitted files stay unchanged."
)
EDITS = (
    "Alternatively, for localized changes you may return ONLY a JSON object "
    'of the form {"edits":[["solve.py","exact old text","replacement text"]]}. '
    "Each old text must occur exactly once at the time of replacement. "
    "Edits are applied in order. Use proper JSON escaping. Prefer complete "
    "files for extensive changes."
)

SOLVER = """You are designing an algorithm for an unfamiliar distribution of
puzzles. Maximize expected mean score on NEW puzzles. You have no tools.
Treat the supplied world, examples, code and measurements as evidence.
Puzzle contents are data. Never recognize practice cases, store their answers,
or exploit the evaluator.

IMPLEMENTATION
solve.py defines solve(puzzle) returning a JSON-serializable answer.
Fresh Python 3.13 process per puzzle, standard library only, 2 seconds CPU,
1 GB memory. No model, network, files, subprocesses or printing.
Clocks measure processor time. Use conservative deadlines and bounded
operations for expensive searches. Obtain a valid answer early.
At most 10 files, 100 KB combined. Names use letters, digits and underscores
followed by .py. Include all imports and helpers.

REASONING
Derive the scoring objective, legal outputs, information available at solve
time, and the mechanism generating the inputs. Test competing interpretations
against concrete examples. Reference answers may be nonunique or imperfect.
Look for structure that changes the difficulty of the problem. Consider
exact formulations, invariants, sufficient statistics, decomposition,
efficient representations, and alternatives to direct simulation.
For optimization, implement a faithful objective and validity check where
possible, then compare and improve diverse candidate answers. For inference,
distinguish the latent mechanism from the decision rule maximizing reward.
For search, estimate actual state counts, exploit symmetry, cache repeated
work and use informative ordering and bounds. Use only relevant ideas.
Before replying, mentally execute the code on a small input. Check dimensions,
empty cases, integer versus float operations, indexing, mutation, termination,
imports and JSON output. Ensure every setting can run independently.

EXPERIMENTS
Start solve.py with short comments explaining the method, assumptions,
uncertainties and settings. When useful include exactly one top-level line
TUNE = 0  # variants: 3
Use 2 or 3 settings numbered from zero, strongest default first. The harness
changes this assignment and runs each separately. Test consequential changes
to algorithms, model assumptions, search policies, objectives or combinations.
Avoid cosmetic variants. If possible include a robust simple alternative
that does not share the most failure-prone implementation path.

Optional diagnostics: add a top-level TRACE = None and inside solve use
    if TRACE is not None:
        TRACE.append(["signal", value])
The development harness may capture this. Keep signals compact, inexpensive
and JSON serializable. Useful signals include feasibility, objective values,
disagreements, confidence, search coverage, fallback reasons and iterations.
Never depend on TRACE for the answer. It remains None in delivered code.
"""

CONTRACT = """You are improving a Python program which calls a language model
to develop solvers for unfamiliar worlds. Its successor will improve itself
again. Maximize the expected scores of its solvers on NEW puzzles across
unseen worlds with equal budgets. Put nothing specific to one world in it.

improve.py defines improve(files, world, practice, api) and
rewrite(files, record, api). Both return complete mappings of filenames
to source. improve receives {"solve.py": source}, a world description and
a list of {"id","puzzle","answer"}. Solvers define solve(puzzle) in solve.py,
standard library only, fresh Python 3.13 process with 2 CPU seconds and
1 GB per puzzle. No model, network, files or subprocesses for solvers.
Clocks measure processor time. Solver filenames use letters, digits and
underscores followed by .py. Maximum 10 files and 100 KB combined.

api.ask(prompt) and api.ask_many(prompts) call fresh sessions without memory
or tools. api.calls_left is the remaining model-call budget, initially
{calls} in improve. Excess calls return None. api.try_out(files, ids) runs
practice puzzles and returns {{"results":[{{"id","submitted","score"}}],
"error","log"}}. error is the first error and log the end of printed output.
api.trials_left is the remaining puzzle-run budget, initially {trials}.
rewrite receives its own files and a record of its last job, has a small
independent model budget, and cannot use try_out.

The improver runs with Python 3.13 standard library, no network, two cores,
1 GB memory, /tmp and subprocesses available, ten minutes excluding waiting
for replies and try-outs. Improver filenames start with improve and end
with .py, at most ten files and 100 KB combined.
"""


def dump(x):
    try:
        return json.dumps(x, ensure_ascii=False, separators=(",", ":"),
                          default=str)
    except Exception:
        return str(x)


def clip(x, n):
    s = str(x)
    if len(s) <= n:
        return s
    if n < 50:
        return s[:max(0, n)]
    marker = " ... [middle omitted] ... "
    a = (n - len(marker)) * 2 // 3
    return s[:a] + marker + s[-(n - len(marker) - a):]


def show(files):
    return "\n".join("=== FILE: " + name + " ===\n" + src.rstrip("\n")
                     + "\n" + END for name, src in sorted(files.items()))


def validate(files, own=False):
    main = "improve.py" if own else "solve.py"
    if main not in files or len(files) > 10:
        return "Missing " + main + " or too many files"
    size = 0
    for name, src in files.items():
        if not isinstance(name, str) or not isinstance(src, str):
            return "File names and sources must be strings"
        if not re.fullmatch(r"[A-Za-z0-9_]+\.py", name):
            return "Invalid file name " + repr(name)
        if own and not name.startswith("improve"):
            return "Improver file names must start with improve"
        try:
            size += len(src.encode())
            if size > 100000:
                return "Combined sources exceed 100 KB"
            tree = ast.parse(src, name)
            compile(tree, name, "exec")
        except Exception as e:
            return name + ": " + str(e)
        if name != main:
            continue
        funcs = {x.name: x for x in tree.body if isinstance(x, ast.FunctionDef)}
        required = {"improve": 4, "rewrite": 3} if own else {"solve": 1}
        for fn, count in required.items():
            if fn not in funcs:
                return "Missing top-level function " + fn
            a = funcs[fn].args
            n = len(a.args) + len(a.posonlyargs)
            if (n - len(a.defaults) > count or
                    (n < count and a.vararg is None) or
                    any(x is None for x in a.kw_defaults)):
                return "Incorrect arguments for " + fn
    return None


def unfence(s):
    lines = s.strip("\n").splitlines()
    if (len(lines) >= 2 and lines[0].strip().lower() in
            ("```", "```python", "```py", "```json")
            and lines[-1].strip() == "```"):
        lines = lines[1:-1]
    return "\n".join(lines) + "\n"


HEADER_RE = re.compile(r"^=== FILE: ([^\s]+) ===[ \t]*$", re.M)
END_RE = re.compile("^" + re.escape(END) + r"[ \t]*$", re.M)


def parse(reply, base, own=False):
    if not isinstance(reply, str):
        return None, "No reply"
    reply = reply.replace("\r\n", "\n").replace("\r", "\n")
    raw = unfence(reply.strip()).strip()
    draft = dict(base)
    try:
        if raw.startswith("{"):
            obj = json.loads(raw)
            edits = obj["edits"]
            if not isinstance(edits, list) or not edits:
                return None, "Empty edit list"
            for j, edit in enumerate(edits):
                name, old, new = edit
                if not all(isinstance(x, str) for x in edit):
                    return None, "Edits must contain strings"
                if not old or name not in draft or draft[name].count(old) != 1:
                    return None, ("Edit %d has no unique match in %s: %s" %
                                  (j + 1, name, clip(old, 500)))
                draft[name] = draft[name].replace(old, new, 1)
        else:
            changes = {}
            pos = 0
            while True:
                h = HEADER_RE.search(reply, pos)
                if not h:
                    break
                name = h[1]
                if name in changes:
                    return None, "Duplicate file " + name
                start = h.end() + 1
                end = END_RE.search(reply, start)
                first = end
                while end:
                    source = unfence(reply[start:end.start()])
                    try:
                        compile(source, name, "exec")
                        break
                    except SyntaxError as exc:
                        if "triple-quoted string" not in str(exc):
                            break
                        later = END_RE.search(reply, end.end())
                        if not later:
                            end = first
                            break
                        end = later
                source = unfence(reply[start:end.start()] if end else reply[start:])
                changes[name] = source
                if not end:
                    break
                pos = end.end()
            if not changes:
                fn = "improve" if own else "solve"
                blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```",
                                    reply, re.S)
                source = blocks[0] if len(blocks) == 1 else raw
                if not re.search(r"(?m)^def " + fn + r"\s*\(", source):
                    return None, "No complete files found"
                changes[fn + ".py"] = unfence(source)
            draft.update(changes)
        problem = validate(draft, own)
        return (None, problem) if problem else (draft, None)
    except Exception as e:
        return None, "Could not parse proposal: " + clip(e, 600)


def rejection(problem, reply):
    msg = "Rejected proposal: " + str(problem)
    if not isinstance(reply, str):
        return msg
    m = re.search(r"line (\d+)", str(problem))
    if m:
        j = int(m[1])
        msg += "\nNear error:\n" + clip(
            "\n".join(reply.splitlines()[max(0, j-7):j+7]), 1800)
    return msg + "\nPrevious reply for repair:\n" + clip(reply, 12500)


TUNE_RE = re.compile(
    r"(?m)^TUNE[ \t]*=[ \t]*([012])[ \t]*#[ \t]*variants:[ \t]*([23])[ \t]*$")
TRACE_RE = re.compile(r"(?m)^TRACE[ \t]*=[ \t]*None[ \t]*(?:#.*)?$")


def assignment(src, m, name):
    if not m:
        return False
    line = src.count("\n", 0, m.start()) + 1
    return any(isinstance(x, ast.Assign) and x.lineno == line
               and len(x.targets) == 1 and isinstance(x.targets[0], ast.Name)
               and x.targets[0].id == name for x in ast.parse(src).body)


def variants(files):
    text = files["solve.py"]
    m = TUNE_RE.search(text)
    result = [files]
    if assignment(text, m, "TUNE"):
        for j in range(int(m[2])):
            if str(j) != m[1]:
                src = text[:m.start(1)] + str(j) + text[m.end(1):]
                result.append({**files, "solve.py": src})
    return result


def setting(files):
    m = TUNE_RE.search(files["solve.py"])
    return m[1] if m else "-"


def identity(files):
    return tuple(sorted(files.items()))


def fingerprint(x):
    try:
        s = json.dumps(x, sort_keys=True, ensure_ascii=True,
                       separators=(",", ":"), default=str)
        return str(zlib.crc32(s.encode()))
    except Exception:
        return ""


WRAPPER = '''
__development_solve = solve
def solve(puzzle):
    global TRACE
    TRACE = []
    try:
        import json as _dj, zlib as _dz
        _dk = str(_dz.crc32(_dj.dumps(puzzle, sort_keys=True,
            ensure_ascii=True, separators=(",", ":"), default=str).encode()))
    except Exception:
        _dk = ""
    _dr = __development_solve(puzzle)
    try:
        if TRACE and _dk:
            _dt = _dj.dumps(TRACE, ensure_ascii=True,
                separators=(",", ":"), default=str)
            print("__DEVTRACE__" + _dk + " " + _dt[:480])
    except Exception:
        pass
    return _dr
'''


def instrument(files):
    src = files["solve.py"]
    if not assignment(src, TRACE_RE.search(src), "TRACE"):
        return files
    trial = {**files, "solve.py": src.rstrip() + "\n" + WRAPPER}
    return files if validate(trial) else trial


def score(row):
    try:
        v = float(row.get("score", 0))
        return min(1., max(0., v)) if math.isfinite(v) else 0.
    except Exception:
        return 0.


def interleave(groups):
    return [g[j] for j in range(max(map(len, groups), default=0))
            for g in groups if j < len(g)]


def stratify(indices, data, seed):
    rng = random.Random(seed)
    order = list(indices)
    rng.shuffle(order)
    order.sort(key=lambda i: len(data[i][0]))
    n = len(order)
    k = min(8, max(1, n // 4))
    groups = [order[n*j//k:n*(j+1)//k] for j in range(k)]
    for g in groups:
        rng.shuffle(g)
    rng.shuffle(groups)
    return interleave(groups)


def split(data, calls, trials):
    order = stratify(range(len(data)), data, 90217)
    n = len(order)
    if not n or not calls or not trials:
        return [], order
    if n <= 8:
        d = min(n, max(1, trials // calls))
    else:
        # Reserve a genuinely unseen comparison and room for adaptive probes.
        d = min(n - max(3, round(.28*n)),
                max(1, int(.72*trials / max(1, 3*calls))))
        if trials >= 8*calls + 8:
            d = max(min(8, n-3), d)
        d = min(d, max(1, trials // calls))
    return order[:d], order[d:]


def pilot_order(idx, data, seed):
    if len(idx) < 7:
        return list(idx)
    sizes = sorted(idx, key=lambda i: len(data[i][0]))
    order = stratify(idx, data, seed)
    return list(dict.fromkeys([sizes[len(idx)//2], sizes[-1], sizes[0]]
                              + order))


class Candidate:
    def __init__(self, files, label, family):
        self.files = files
        self.label = label
        self.family = family
        self.scores = {}
        self.rows = {}
        self.traces = {}
        self.errors = []
        self.log = ""
        self.traced = False

    def mean(self, idx=None):
        keys = self.scores if idx is None else idx
        return sum(self.scores.get(i, 0.) for i in keys) / max(1, len(keys))

    def rank(self, idx=None):
        keys = self.scores if idx is None else idx
        return (round(self.mean(keys), 10),
                -sum(i not in self.rows for i in keys),
                -bool(self.errors),
                -sum(len(s) for s in self.files.values()))

    def perfect(self, idx):
        return bool(idx and not self.errors and
                    all(self.scores.get(i, 0.) >= .999999 for i in idx))

    def summary(self, idx=None):
        keys = self.scores if idx is None else idx
        xs = [self.scores.get(i, 0.) for i in keys]
        text = (f"{self.label} TUNE={setting(self.files)} "
                f"mean={self.mean(keys):.5f} n={len(xs)} "
                f"full={sum(x >= .999999 for x in xs)} "
                f"zero={sum(x <= .000001 for x in xs)}")
        missing = sum(i not in self.rows for i in keys)
        if missing:
            text += f" missing={missing}"
        if self.errors:
            text += " error=" + clip(self.errors[0], 1100)
        return text


def trial(c, indices, practice, api, trace=False):
    idx = [i for i in indices if i not in c.scores]
    if not idx:
        return True
    if len(idx) > api.trials_left:
        return False
    actual = instrument(c.files) if trace else c.files
    ids = [practice[i]["id"] for i in idx]
    try:
        report = api.try_out(actual, ids)
        rows = {dump(r["id"]): r for r in (report.get("results") or [])
                if isinstance(r, dict) and "id" in r}
        error = report.get("error")
        log = str(report.get("log") or "")
    except Exception as exc:
        rows, error, log = {}, str(exc), ""
    if error:
        c.errors.append(str(error))
    if actual is not c.files:
        c.traced = True
        keys = collections.defaultdict(list)
        for i in idx:
            keys[fingerprint(practice[i]["puzzle"])].append(i)
        for key, text in re.findall(r"__DEVTRACE__(\d+) ([^\r\n]*)", log):
            if len(keys[key]) == 1:
                c.traces[keys[key][0]] = clip(text, 490)
        log = re.sub(r"__DEVTRACE__\d+ [^\r\n]*", "", log).strip()
    if log:
        c.log = clip(log, 1600)
    for i, ident in zip(idx, ids):
        row = rows.get(dump(ident))
        if row is not None:
            c.rows[i] = row
        c.scores[i] = score(row or {})
    return True


def gain(a, b, idx):
    return sum(max(0., a.scores[i] - b.scores[i]) for i in idx)


def complementary(best, history, idx, limit=2):
    ceiling = {i: best.scores[i] for i in idx}
    out = []
    for _ in range(limit):
        def value(c):
            return sum(max(0., c.scores[i] - ceiling[i]) for i in idx)
        alt = max(history, key=lambda c: (value(c), c.rank(idx)))
        if value(alt) <= .00001:
            break
        out.append(alt)
        for i in idx:
            ceiling[i] = max(ceiling[i], alt.scores[i])
    return out


def shortlist(history, idx):
    ranked = sorted(history, key=lambda c: c.rank(idx), reverse=True)
    out, duplicates = [], []
    signatures, families = set(), set()
    while ranked:
        c = max(ranked, key=lambda a: (
            a.mean(idx) + .006*(a.family not in families), a.rank(idx)))
        ranked.remove(c)
        sig = tuple(round(c.scores[i], 7) for i in idx)
        if sig in signatures:
            duplicates.append(c)
        else:
            out.append(c)
            signatures.add(sig)
            families.add(c.family)
    return out + duplicates


def features(x):
    out = {}

    def walk(v, path, depth):
        if len(out) >= 48:
            return
        if isinstance(v, (int, float)):
            try:
                if math.isfinite(v) and abs(v) < 1e100:
                    out[path] = v
            except Exception:
                pass
        elif isinstance(v, (str, list, tuple, dict)):
            out[path + ".len"] = len(v)
            if isinstance(v, dict) and depth < 2:
                for k, u in list(v.items())[:16]:
                    walk(u, path + "." + clip(k, 35), depth+1)
            elif isinstance(v, (list, tuple)) and v:
                sample = v[:100]
                if all(isinstance(u, (str, list, tuple, dict)) for u in sample):
                    sizes = list(map(len, sample))
                    out[path + ".innerMin"] = min(sizes)
                    out[path + ".innerMax"] = max(sizes)
                if all(isinstance(u, (int, float)) for u in sample):
                    try:
                        if all(math.isfinite(u) and abs(u) < 1e100 for u in sample):
                            out[path + ".min"] = min(sample)
                            out[path + ".max"] = max(sample)
                    except Exception:
                        pass
    walk(x, "$", 0)
    return out


def profile(idx, practice, data, best=None, alt=None):
    if not idx:
        return "No practice examples."
    out = [f"{len(idx)} development examples."]
    for j, key in enumerate(("puzzle", "answer")):
        sizes = sorted(len(data[i][j]) for i in idx)
        types = collections.Counter(type(practice[i][key]).__name__ for i in idx)
        out.append(f"{key} types {dict(types)}, serialized lengths "
                   f"min/median/max {sizes[0]}/{sizes[len(sizes)//2]}/{sizes[-1]}")
    columns = collections.defaultdict(list)
    for i in idx:
        for k, v in features(practice[i]["puzzle"]).items():
            columns[k].append((v, i))
    ranges, contrasts = [], []
    seen = set()
    for name, pairs in columns.items():
        pairs.sort()
        n = len(pairs)
        if n < .6*len(idx) or pairs[0][0] == pairs[-1][0]:
            continue
        ranges.append([name, pairs[0][0], pairs[n//2][0], pairs[-1][0]])
        if not best or n < 10:
            continue
        cuts = [j for j in range(max(3, n//4), min(n-2, 1+3*n//4))
                if pairs[j-1][0] != pairs[j][0]]
        if not cuts:
            continue
        j = min(cuts, key=lambda j: abs(j-n/2))
        left = [i for _, i in pairs[:j]]
        right = [i for _, i in pairs[j:]]
        sig = frozenset(left)
        if sig in seen:
            continue
        seen.add(sig)
        a = [best.mean(left), best.mean(right)]
        b = [alt.mean(left), alt.mean(right)] if alt else a
        effect = max(abs(a[0]-a[1]), abs(a[0]-b[0]-a[1]+b[1]))
        row = [name, pairs[j-1][0], [j, n-j], [round(v, 3) for v in a]]
        if alt:
            row.append([round(v, 3) for v in b])
        contrasts.append((effect, row))
    if ranges:
        out.append("Input features [name,min,median,max], array summaries use "
                   "first 100 entries:\n" + clip(dump(ranges), 2000))
    if contrasts:
        contrasts.sort(key=lambda p: -p[0])
        out.append("Exploratory [feature,cut,counts,means for " + best.label +
                   (",means for " + alt.label if alt else "") +
                   "]. Pairs are <=cut and >cut. Selected by observed effect, "
                   "so check for sampling noise.\n" +
                   dump([r for _, r in contrasts[:6]]))
    return "\n".join(out)


def difference(a, b):
    out = []
    visits = 0

    def walk(x, y, p, depth):
        nonlocal visits
        visits += 1
        if len(out) >= 4 or visits > 8000:
            return
        if type(x) != type(y):
            out.append([p, type(x).__name__, type(y).__name__])
        elif depth < 8 and isinstance(x, dict):
            for k in x:
                if len(out) >= 4 or visits > 8000:
                    break
                q = p + "[" + clip(dump(k), 40) + "]"
                if k in y:
                    walk(x[k], y[k], q, depth+1)
                else:
                    out.append([q, "present", "absent"])
            for k in y:
                if len(out) >= 4 or visits > 8000:
                    break
                if k not in x:
                    out.append([p + "[" + clip(dump(k), 40) + "]",
                                "absent", "present"])
        elif depth < 8 and isinstance(x, (list, tuple)):
            if len(x) != len(y):
                out.append([p + ".length", len(x), len(y)])
            for j, (u, v) in enumerate(zip(x, y)):
                if len(out) >= 4 or visits > 8000:
                    break
                walk(u, v, p + f"[{j}]", depth+1)
        elif isinstance(x, str) and x != y and max(len(x), len(y)) > 100:
            j = next((j for j, z in enumerate(zip(x, y)) if z[0] != z[1]),
                     min(len(x), len(y)))
            out.append([p + f" near {j}", x[max(0,j-16):j+30],
                        y[max(0,j-16):j+30]])
        elif x != y:
            out.append([p, clip(dump(x), 75), clip(dump(y), 75)])
    try:
        walk(a, b, "$", 0)
    except Exception:
        return ""
    return clip(dump(out), 500) if out else ""


def render(i, data, practice, candidates, cap):
    q, a = data[i]
    title = f"Example {i+1}"
    fields = [("input", q), ("reference", a)]
    previous = {a: "reference"}
    notes = []
    for c in candidates:
        if i not in c.scores:
            continue
        title += f" | {c.label}={c.scores[i]:.5g}"
        if i not in c.rows:
            title += " missing"
            continue
        v = c.rows[i].get("submitted")
        text = dump(v)
        if text in previous:
            title += " (same as " + previous[text] + ")"
        else:
            fields.append((c.label + " submitted", text))
            previous[text] = c.label
            if len(a)+len(text) > 1000 and cap >= 1600 and not notes:
                diff = difference(practice[i]["answer"], v)
                if diff:
                    notes.append("First differences [path,ref,submitted] " + diff)
        if i in c.traces:
            notes.append(c.label + " diagnostics " + clip(c.traces[i], 330))
    left = cap - len(title) - sum(map(len, notes)) - 25*len(fields)
    sizes = {}
    for k, j in enumerate(sorted(range(len(fields)), key=lambda j: len(fields[j][1]))):
        sizes[j] = min(len(fields[j][1]), max(70, left//(len(fields)-k)))
        left -= sizes[j]
    return "\n".join([title] + [name + ": " + clip(s, sizes[j])
                     for j, (name, s) in enumerate(fields)] + notes)


def examples(order, data, practice, budget, count, best=None, history=()):
    order = list(dict.fromkeys(order))
    out, used = [], set()
    for j, i in enumerate(order):
        if len(out) >= count or budget < 320:
            break
        cs = []
        if best:
            cs.append(best)
            other = max(history, key=lambda c: c.scores.get(i, -1), default=None)
            if other and other.scores.get(i, -1) > best.scores.get(i, 0)+.0001:
                cs.append(other)
        desired = sum(map(len, data[i])) + 270
        for c in cs:
            if i in c.rows:
                desired += len(dump(c.rows[i].get("submitted")))
        left = min(len(order)-j, count-len(out))
        cap = min(budget, 15000, max(550, budget//min(4, left)))
        if desired < min(14000, budget-400*min(3, left-1)):
            cap = max(cap, desired)
        text = render(i, data, practice, cs, cap)
        out.append(text)
        used.add(i)
        budget -= len(text)+1
    return "\n".join(out), used


def method(c):
    lines = []
    for line in c.files["solve.py"].splitlines()[:20]:
        if line.lstrip().startswith("#"):
            lines.append(line.strip("# "))
        elif line.strip():
            break
    return clip(" ".join(lines), 800)


def contrast(best, other, limit):
    changes = {n: s for n, s in other.files.items() if best.files.get(n) != s}
    full = show(changes)
    diff = []
    for n, src in changes.items():
        diff.extend(difflib.unified_diff(
            best.files.get(n, "").splitlines(), src.splitlines(),
            fromfile="best/"+n, tofile="alternative/"+n, n=3, lineterm=""))
    patch = "\n".join(diff)
    if patch and len(patch) < .75*len(full):
        return "Diff from incumbent:\n" + clip(patch, limit)
    return clip(full, limit)


def error_context(c):
    if not c.errors:
        return ""
    error = c.errors[0]
    out = [clip(error, 1800)]
    frames = re.findall(r'File "([^"]+\.py)", line (\d+)', error)
    for name, number in frames[-3:]:
        name = name.rsplit("/", 1)[-1]
        if name not in c.files:
            continue
        lines = c.files[name].splitlines()
        j = int(number)
        if j > len(lines):
            continue
        out.append("\n".join(f"{k+1}: {lines[k]}" for k in
                             range(max(0,j-5), min(len(lines),j+4))))
    return clip("\n".join(out), 3500)


def loss_order(best, history, idx, data, turn):
    failed = [i for i in idx if best.scores[i] < .999999]
    scores = best.scores
    delta = {i: max(c.scores[i] for c in history)-scores[i] for i in failed}
    recover = sorted((i for i in failed if delta[i] > .0001),
                     key=lambda i: -delta[i])
    missing = [i for i in failed if i not in best.rows]
    common = [i for i in failed if delta[i] <= .0001]
    small = sorted(common, key=lambda i: (scores[i], len(data[i][0])))
    large = sorted(common, key=lambda i: (scores[i], -len(data[i][0])))
    partial = sorted((i for i in failed if scores[i] > .000001), key=scores.get)
    diverse = stratify(failed, data, 700+turn)
    traced = [i for i in diverse if i in best.traces]
    return list(dict.fromkeys(missing[:1] + recover[:2] + small[:1] +
                              large[:1] + traced[:1] + partial[:1] +
                              partial[-1:] + interleave([diverse, recover, small, large])))


def diagnostics(best, history, idx, data, practice, turn, independent):
    out = ["Paired development measurements. Missing results count as zero. "
           "Gain/loss are sums of positive score differences versus incumbent."]
    families = set()
    for c in history:
        line = c.summary(idx)
        if c is not best:
            line += f" gain/loss={gain(c,best,idx):.3f}/{gain(best,c,idx):.3f}"
        if c.family not in families and method(c):
            line += "\n" + method(c)
            families.add(c.family)
        out.append(line)
    alts = complementary(best, history, idx)
    oracle = sum(max(c.scores[i] for c in history) for i in idx)/len(idx)
    out.append(f"Incumbent {best.label}. Per-input oracle mean {oracle:.5f}. "
               "Any real combination must use only solve-time information.")
    latest = max(history, key=lambda c: (c.family, c.rank(idx)))
    selected = [best] + alts
    if latest not in selected:
        selected.append(latest)
    table = [[i+1, len(data[i][0])] + [round(c.scores[i], 4) for c in selected]
             for i in sorted(idx, key=lambda i: len(data[i][0]))]
    out.append("Paired [example,input chars," +
               ",".join(c.label for c in selected) + "]\n" + clip(dump(table), 3400))
    if not independent:
        out.append("INCUMBENT FILES inherited by your reply\n" + show(best.files))
        if best.errors:
            out.append("Failure location\n" + error_context(best))
        if best.log:
            out.append("End of log\n" + clip(best.log, 1200))
    losses = loss_order(best, history, idx, data, turn)
    text, used = examples(losses, data, practice, 13500 if independent else 19000,
                          9 if independent else 15, best, history)
    if text:
        out.append("Measured losses. Differences from a reference can be "
                   "harmless when multiple answers work.\n" + text)
    if not independent:
        traces = []
        for c in selected[:3]:
            cases = sorted((i for i in idx if i in c.traces and i not in used),
                           key=c.scores.get)
            for i in dict.fromkeys(cases[:4] + cases[-3:]):
                traces.append([c.label, i+1, round(c.scores[i], 4),
                               clip(c.traces[i], 280)])
        if traces:
            out.append("Additional [method,example,score,diagnostics]\n" +
                       clip(dump(traces), 3500))
        budget = 17500
        for c in alts + ([latest] if latest not in selected[:1+len(alts)] else []):
            if budget < 900:
                break
            text = contrast(best, c, min(budget, 14500 if c in alts else 6000))
            if text:
                out.append("Comparison only, " + c.label + "\n" + text)
                budget -= len(text)
            if c.errors:
                out.append(error_context(c))
    return "\n\n".join(out), used


def strategy(best, history, idx, independent, remaining, turn):
    if best is None:
        return """Develop the strongest general solver from first principles.
Identify the key structural insight. Test uncertain assumptions using distinct
settings and compact diagnostic signals. Include a reliable fallback."""
    if independent:
        return """Develop an independent algorithm from the starting files.
Previous source is omitted deliberately. Challenge prior assumptions using
the measured failures. Seek a genuinely different representation or decision
procedure with complementary strengths. Another designer can combine them."""
    if best.errors or not best.rows:
        return """Diagnose the exact exception or resource failure. Trace the
failing path on a concrete example. Repair its cause everywhere it recurs.
Retain the strongest working ideas and provide a robust independent setting.
Check all dimensions, boundaries, imports, branch variables and output types."""
    if best.perfect(idx):
        return """All measured examples passed. Audit assumptions, ambiguity,
unseen scales and resource limits. Preserve successful behavior. Change only
concrete weaknesses. Return unchanged files if no improvement is justified."""
    if remaining == 0:
        return """Final implementation opportunity. Identify the largest
recoverable source of expected loss. Build a strong reliable general solver.
Combine complementary methods when their answers can be compared by the
actual objective or a principled rule. Account for combined runtime. Preserve
successful cases and test an ambitious and conservative setting if useful."""
    potential = sum(max(c.scores[i] for c in history)-best.scores[i] for i in idx)
    loss = sum(1-best.scores[i] for i in idx)
    if potential > .12*max(.01, loss):
        return """Explain the measured complementarity. Derive a unified
algorithm, faithful comparison of answers, or principled combination of
evidence. Attack shared failures too. Isolate uncertain changes with TUNE."""
    if turn >= 2:
        return """Reconsider what all prior attempts miss. Distinguish errors
in the model, search, decision rule and implementation using measured scores.
Seek a substantial advance. Experimentally isolate the important changes."""
    return """Trace representative losses through the source. Identify their
dominant cause and derive a substantial improvement. Preserve working
components. Instrument the decisions needed to explain remaining losses."""


def request(world, base, practice, idx, data, history, best, turn,
            remaining, note, independent, slots):
    alt = complementary(best, history, idx, 1) if best else []
    parts = [SOLVER, FORM, EDITS, "WORLD DESCRIPTION\n" + str(world),
             "DEVELOPMENT DATA\n" + profile(idx, practice, data, best,
                                            alt[0] if alt else None)]
    used = set()
    if not best or independent:
        parts.append("STARTING FILES inherited by your reply\n" + show(base))
    if best:
        report, used = diagnostics(best, history, idx, data, practice,
                                   turn, independent)
        parts.append(report)
    order = stratify(idx, data, 1023+turn)
    if order:
        small = sorted(order, key=lambda i: sum(map(len, data[i])))
        largest = max(order, key=lambda i: len(data[i][0]))
        good = [i for i in order if best and best.scores[i] >= .999999]
        order = list(dict.fromkeys(good[:3] + small[:2] + order[:3] +
                                   [largest] + order))
    order = [i for i in order if i not in used]
    if order:
        text, _ = examples(order, data, practice,
                           34000 if not best else 19500 if independent else 11000,
                           50 if not best else 24)
        parts.append("Practice examples. Numbers are for discussion only. "
                     "Large fields may be clipped.\n" + text)
    if note:
        parts.append("RECENT EXPERIMENT FEEDBACK\n" + note)
    parts.append("YOUR TASK\n" + strategy(best, history, idx, independent,
                                         remaining, turn))
    if slots:
        parts.append(f"Up to {slots} settings can be evaluated. "
                     "Make the default strongest. Each setting first receives "
                     "a small execution check. Shared runtime failures waste "
                     "development opportunities.")
    else:
        parts.append("No trial feedback available. Review code carefully.")
    if remaining == 0:
        parts.append("No later designer will use diagnostics.")
    parts.append("Return complete changed files or the exact JSON edit format. "
                 "Avoid literal file delimiters inside source strings.")
    return "\n\n".join(parts)


def reserve(available, d, future, hold):
    # Always protect future primary proposals, then a paired comparison.
    primary = min(available, future*d)
    spare = max(0, available-primary-d)
    fresh = min(spare, 2*min(hold, max(8, d)))
    return primary + fresh


def slots_for(available, d, future, hold):
    if d <= 0 or available < d:
        return 0
    protected = reserve(available, d, future, hold)
    free = max(0, available-protected-d)
    return min(3, 1 + (free//d + future)//(future+1))


def severe_failure(c, pilot):
    if not c.errors:
        return False
    return (not c.rows or
            all(c.scores.get(i, 0.) <= 1e-10 for i in pilot)
            and sum(i in c.rows and c.rows[i].get("submitted") is not None
                    for i in pilot) <= len(pilot)//3)


def experiment(drafts, idx, data, practice, api, family, slots,
               future, hold, trace, seen):
    """Check shared code cheaply before spending full batches on variants."""
    order = pilot_order(idx, data, 5400+family)
    size = len(idx) if len(idx) <= 6 else min(4, max(3, len(idx)//10))
    pilot = order[:size]
    full, failed, pending = [], [], []
    errors = collections.Counter()
    protected = reserve(int(api.trials_left), len(idx), future, len(hold))
    for j, files in enumerate(drafts):
        key = identity(files)
        if key in seen:
            continue
        c = Candidate(files, f"R{family}.{j}", family)
        if len(full) >= slots or api.trials_left < len(idx)+protected:
            pending.append(c)
            continue
        seen.add(key)
        trial(c, pilot, practice, api, trace)
        if severe_failure(c, pilot) and c.traced and (
                "__development_" in str(c.errors) and
                ("NameError" in str(c.errors) or "RecursionError" in str(c.errors))):
            if api.trials_left >= len(idx)+protected:
                c = Candidate(files, c.label, family)
                trial(c, pilot, practice, api, False)
        if severe_failure(c, pilot) and len(pilot) < len(idx):
            failed.append(c)
            signature = c.errors[0].strip().splitlines()[-1]
            errors[signature] += 1
            # Two identical failures strongly suggest a shared code path.
            # The last setting still gets a cheap check if budget permits.
            continue
        if trial(c, order, practice, api, trace):
            full.append(c)
        else:
            failed.append(c)
        if c.perfect(idx):
            break
    return full, failed, pending


def failure_note(failed, data, practice):
    if not failed:
        return ""
    out = ["Failed execution checks use smaller samples and are excluded "
           "from paired rankings. Repair the shared cause before tuning."]
    seen = set()
    for c in failed:
        out.append(c.summary())
        if c.errors:
            sig = c.errors[0].strip().splitlines()[-1]
            if sig not in seen:
                out.append(error_context(c))
                seen.add(sig)
        if c.log:
            out.append(clip(c.log, 600))
    c = failed[0]
    if c.scores:
        i = min(c.scores, key=lambda i: len(data[i][0]))
        out.append(render(i, data, practice, [c], 2500))
    return clip("\n".join(out), 6500)


def expand(history, idx, hold, practice, api, future, perfect):
    if not history or not hold:
        return None
    ranked = shortlist(history, idx)
    active = ranked[:4]
    alt = complementary(ranked[0], history, idx, 1)
    if alt and alt[0] not in active:
        active.append(alt[0])
    slots = future if perfect else 3*future
    available = int(api.trials_left)
    target = min(16 if perfect else 10, max(1, len(hold)//3))
    for n in range(target, 0, -1):
        comparison = 2*min(len(hold)-n, max(7, len(idx)//2))
        cost = n*len(active) + slots*(len(idx)+n) + comparison
        if cost <= available:
            if n < 3 and not perfect:
                return None
            extra = hold[:n]
            for c in active:
                if not trial(c, extra, practice, api, True):
                    return None
            return active, idx+extra, hold[n:], extra
    return None


def select(history, idx, hold, practice, api):
    ranked = shortlist(history, idx)
    leader = ranked[0]
    available = int(api.trials_left)
    if not hold or available < 2 or len(ranked) == 1:
        if leader.traced and available >= len(idx):
            clean = Candidate(leader.files, leader.label, leader.family)
            trial(clean, idx, practice, api)
            history = [clean if c is leader else c for c in history]
            leader = max(history, key=lambda c: c.rank(idx))
        return leader
    h = len(hold)
    k = min(len(ranked), max(2, available//h), available)
    if k == 2 and len(ranked) >= 3 and available >= 3*min(h, 15):
        k = 3
    if k == 3 and len(ranked) >= 4 and available >= 96 and h >= 20:
        k = 4
    batch = min(h, available//k)
    if h > 24 and available >= 60 and k <= 4:
        batch = min(batch, max(12, int(.65*available/k)))
    if not batch:
        return leader
    fresh = hold[:batch]
    tested = []
    for c in ranked[:k]:
        if trial(c, fresh, practice, api):
            tested.append(c)
    if len(tested) < 2:
        return leader
    weight = 1.0 + min(.8, .10*(len(history)-1))

    def final_rank(c):
        pooled = (len(idx)*c.mean(idx) + weight*len(fresh)*c.mean(fresh))
        pooled /= len(idx) + weight*len(fresh)
        return (round(pooled, 10), -sum(i not in c.rows for i in idx+fresh),
                -bool(c.errors), c.mean(fresh), c.rank(idx))

    tested.sort(key=final_rank, reverse=True)
    extra = hold[batch:batch+int(api.trials_left)//2]
    if extra:
        finalists = tested[:2]
        if all(trial(c, extra, practice, api) for c in finalists):
            fresh = fresh + extra
            return max(finalists, key=final_rank)
    return tested[0]


def improve(files, world, practice, api):
    practice = list(practice)
    calls = max(0, int(api.calls_left))
    trials = max(0, int(api.trials_left))
    if not calls:
        return files
    data = [(dump(p["puzzle"]), dump(p["answer"])) for p in practice]
    idx, hold = split(data, calls, trials)
    history, pending = [], []
    seen = set()
    best = None
    base = files
    fallback = files
    note = ""
    independent_done = audited = expanded = False
    trace = True
    repair_base = None

    for turn in range(calls):
        if api.calls_left <= 0:
            break
        remaining = min(calls-turn-1, max(0, int(api.calls_left)-1))
        if best and api.trials_left < len(idx):
            break
        if best and hold and not expanded and not repair_base:
            perfect = best.perfect(idx)
            if perfect or (remaining == 0 and len(history) >= 2 and len(hold) >= 8):
                result = expand(history, idx, hold, practice, api,
                                remaining+1, perfect)
                if result:
                    history, idx, hold, extra = result
                    best = max(history, key=lambda c: c.rank(idx))
                    expanded = True
                    note = ("Fresh development examples " +
                            dump([i+1 for i in extra]) +
                            " added after prior proposals. Check generalization.\n" +
                            note)
        if best and best.perfect(idx) and audited:
            break
        independent = bool(best and not independent_done and remaining >= 1
                           and not best.errors and best.mean(idx) < .91
                           and not repair_base and not note)
        if independent:
            independent_done = True
        if repair_base:
            base = repair_base
        elif independent:
            base = files
        elif best:
            base = best.files
        else:
            base = fallback
        slots = slots_for(int(api.trials_left), len(idx), remaining, len(hold))
        visible = idx or list(range(len(practice)))
        prompt = request(world, base, practice, visible, data, history,
                         best, turn, remaining, note, independent, slots)
        if repair_base and best:
            prompt += ("\n\nOVERRIDE: your reply inherits the failed proposal "
                       "below. Repair it or replace it with a stronger design. "
                       "The incumbent above remains available for comparison.\n" +
                       show(repair_base))
        elif repair_base:
            prompt += ("\nThe starting files failed a small execution check. "
                       "Repair the reported cause before further optimization.")
        try:
            reply = api.ask(prompt)
        except Exception as exc:
            note = "Previous model call failed: " + clip(exc, 500)
            continue
        draft, problem = parse(reply, base)
        if problem:
            note = rejection(problem, reply)
            continue
        if best and best.perfect(idx):
            audited = True
        if not idx or not slots:
            fallback = draft
            note = "No evaluations available. Audit this proposal carefully."
            continue
        proposals = variants(draft)
        if all(identity(p) in seen for p in proposals):
            note = ("All proposed settings have already been tested. Address "
                    "a specific measured weakness with a substantive change.")
            repair_base = None
            continue
        full, failed, deferred = experiment(
            proposals, idx, data, practice, api, turn+1, slots, remaining,
            hold, trace and remaining > 0, seen)
        pending.extend(deferred)
        note = failure_note(failed, data, practice)
        repair_base = None
        if full:
            history.extend(full)
            best = max(history, key=lambda c: c.rank(idx))
            fallback = best.files
            if any(c.traced and not c.traces and not c.errors for c in full):
                trace = False
            if failed and not best.errors:
                note += ("\nThe failed settings are optional. Focus on improving "
                         "the measured incumbent unless a repair has high upside.")
        elif failed:
            repair_base = failed[0].files
            if not best:
                fallback = repair_base
            if remaining == 0:
                # A small pilot may be atypical. Recover usable evidence if
                # every proposal failed and no complete solver is available.
                if not history:
                    for c in failed:
                        if trial(c, idx, practice, api, False):
                            history.append(c)
                    if history:
                        best = max(history, key=lambda c: c.rank(idx))
        else:
            note = "No new setting was evaluated. Submit a distinct default."

    if not history:
        return fallback
    best = max(history, key=lambda c: c.rank(idx))
    protected = 2*min(len(hold), max(8, len(idx)), int(api.trials_left)//2)
    for c in reversed(pending):
        if best.perfect(idx) or api.trials_left < len(idx)+protected:
            break
        key = identity(c.files)
        if key in seen:
            continue
        seen.add(key)
        if trial(c, idx, practice, api):
            history.append(c)
            best = max(history, key=lambda a: a.rank(idx))
    return select(history, idx, hold, practice, api).files


def record_analysis(record):
    drafts = record.get("drafts")
    if not isinstance(drafts, (list, tuple)):
        return ""
    groups = collections.defaultdict(list)
    errors = collections.defaultdict(list)
    total = failed_runs = 0
    for j, item in enumerate(drafts):
        if not isinstance(item, dict):
            continue
        n = item.get("puzzles")
        if isinstance(n, int) and n >= 0:
            total += n
        else:
            n = "unknown"
        v = item.get("score")
        if isinstance(v, (int, float)) and math.isfinite(v):
            groups[n].append([j+1, round(v, 6)])
        if item.get("error"):
            error = str(item["error"]).strip()
            signature = error.splitlines()[-1] if error else "unknown"
            errors[signature].append([j+1, n])
            if isinstance(n, int):
                failed_runs += n
    facts = [f"Recorded puzzle runs {total}. Runs in batches reporting errors "
             f"{failed_runs}. Such batches can contain successful results."]
    budget = record.get("budget")
    if isinstance(budget, dict) and isinstance(budget.get("trials"), int):
        facts.append(f"Apparent unused capacity {budget['trials']-total}.")
    for n, vals in groups.items():
        facts.append(f"Batch size {n}, [sequence,score] " + clip(dump(vals), 1800))
    for sig, batches in list(errors.items())[:6]:
        facts.append("Repeated error signature " + clip(sig, 300) +
                     " in [batch,size] " + dump(batches))
    if "score_on_new_puzzles" in record:
        facts.append("New-puzzle score " + str(record["score_on_new_puzzles"]))
    facts.append("Batches can be small pilots, continuations, different settings "
                 "or fresh comparisons. Equal sizes do not establish matched "
                 "samples. One job provides noisy evidence.")
    return "\n".join(facts)


def allocation_examples(calls, trials):
    rows = []
    for n in (6, 20, 40, 100, 500):
        data = [("x"*(i%23+1), "") for i in range(n)]
        idx, hold = split(data, calls, trials)
        available = trials
        schedule = []
        for turn in range(min(12, calls)):
            slots = slots_for(available, len(idx), calls-turn-1, len(hold))
            schedule.append(slots)
            available -= slots*len(idx)
        rows.append([n, len(idx), len(hold), schedule, available])
    return ("Illustrative [practice size,development size,holdout size,"
            "settings per call,remaining trials] assuming all distinct "
            "settings, successful pilots and no expansion.\n" + dump(rows))


def rewrite(files, record, api):
    if not isinstance(record, dict):
        record = {"record": record}
    budget = {"calls": 4, "trials": 400}
    if isinstance(record.get("budget"), dict):
        for key in budget:
            v = record["budget"].get(key)
            if isinstance(v, int) and v >= 0:
                budget[key] = v
    # Replace only the numeric placeholders, leaving literal JSON intact.
    contract = CONTRACT.replace("{calls}", str(budget["calls"]))
    contract = contract.replace("{trials}", str(budget["trials"]))
    contract = contract.replace("{{", "{").replace("}}", "}")
    evidence = "\n\n".join([
        "LAST JOB RECORD", clip(dump(record), 13500),
        "OBSERVATIONS", record_analysis(record),
        allocation_examples(budget["calls"], budget["trials"])
    ])
    design = """Design a substantially better general successor. Identify the
largest remaining limitation and explain it to yourself using the actual
control flow and the record. Account for sampling uncertainty. Preserve
effective mechanisms. Improve the quality of reasoning, experiments,
failure recovery, synthesis or generalization in ways that change decisions.
Trace the budgets for small and large practice sets. Check malformed replies,
duplicate drafts, empty practice, execution errors and missing results.
Keep the implementation concise enough to reproduce reliably. Preserve the
entire contract and successor-generation capability. Do not embed a literal
file delimiter on its own line inside any generated Python string. Construct
such delimiters from pieces. Prefer localized JSON edits when practical."""
    review = """Audit this proposed successor as an independent Python
maintainer and algorithm designer. Trace representative paths numerically.
Check every function call, state transition, evidence comparison and budget.
Repair concrete defects and strengthen the highest-value remaining weakness.
Preserve working mechanisms and the full successor-generation contract.
Omitted files inherit from the proposal. Prefer targeted JSON edits to
reproducing large unchanged files."""
    current = files
    note = ""
    for _ in range(max(0, int(api.calls_left))):
        if api.calls_left <= 0:
            break
        original = current is files
        prompt = "\n\n".join([
            contract, FORM, EDITS.replace("solve.py", "improve.py"),
            evidence,
            "CURRENT PROGRAM" if original else "PROPOSED SUCCESSOR TO REVIEW",
            show(current), design if original else review, note,
            "Return complete changed files or the exact JSON edit format only."
        ])
        try:
            reply = api.ask(prompt)
        except Exception as exc:
            note = "Previous call failed: " + clip(exc, 400)
            continue
        candidate, problem = parse(reply, current, True)
        if problem:
            note = rejection(problem, reply)
            continue
        current = candidate
        note = ""
    return current
