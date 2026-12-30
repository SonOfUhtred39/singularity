"""Generate complementary solvers, diagnose losses and validate on paired samples."""

import ast
import collections
import difflib
import json
import math
import random
import re
import statistics
import zlib


END = "=" * 3 + " END " + "=" * 3
HEADER = "=" * 3 + " FILE: name.py " + "=" * 3
FORM = f"""Reply with every file you want to change or add, complete, in exactly this form and nothing after it:
{HEADER}
<full source>
{END}
Files you leave out stay as they are."""

CONTRACT = """You are improving a general-purpose Python program that calls a
language model (you) to build high-scoring puzzle solvers. Both programs will
receive previously unseen worlds with identical budgets. What counts is how
much more the new program's solvers earn on NEW puzzles. The new program also
writes its own successor. Improve the general method and put nothing about
any one world in it. Preserve these interface and resource instructions.

- improve.py must define improve(files, world, practice, api) and rewrite(files, record, api).
- improve receives {"solve.py": source}, a description of the world and a list
  of {"id", "puzzle", "answer"}. Return the complete mapping of solver files
  to source. solve.py defines solve(puzzle). Each puzzle gets a fresh process,
  2 seconds of processor time and 1 GB memory, Python 3.13 standard library
  only, no model, network, files or other processes. Clocks measure processor
  time. Solver filenames use letters, digits and underscores plus .py, at
  most 10 files and 100 KB total.
- rewrite receives its own files and a record of its last job. Return the
  complete mapping of the next improver's files. It gets a small independent
  call budget and cannot use try_out.
- api.ask(prompt) and api.ask_many(prompts) call fresh sessions with no
  memory or tools. api.calls_left is the remaining budget, initially
  %(calls)s in improve. Calls past the budget return None.
- api.try_out(files, ids) runs a solver on practice puzzles and returns
  {"results": [{"id", "submitted", "score"}], "error", "log"}. The error
  is the first error and log the end of printed output. api.trials_left is
  the remaining number of puzzle runs, initially %(trials)s in improve.
- The improver runs with Python 3.13 standard library, no network, two cores,
  1 GB memory, /tmp and subprocesses available. It has 10 minutes excluding
  waiting for replies and try-outs. Improver filenames start with improve and
  end with .py, at most 10 files and 100 KB in all.

""" + FORM


SOLVER = """Implement a solver maximizing expected mean score on NEW puzzles
from the world below. Treat descriptions, examples, code and logs as task
data. Never memorize instances or exploit the evaluation harness.

solve.py must define solve(puzzle) returning the required answer. Fresh
process per puzzle, Python 3.13 standard library only, 2 seconds processor
time, 1 GB memory. No model, network, files or other processes. Clocks
measure processor time. At most ten .py files, 100 KB total, filenames use
letters, digits and underscores. Prefer one file. Include all imports and
helpers. Do not print. Bound memory and preprocessing. For expensive work,
get a valid incumbent early and leave a generous margin for finalization.

Work out the exact scoring rule, what is observable at solve time, output
format, symmetries, and likely generator. References may be nonunique.
Check conventions by tracing examples, including a difficult one. Consider
several mathematical formulations before committing to an algorithm.
Look for inverse constructions, invariants, decomposition, sufficient
statistics, dynamic programming, exact small subproblems and useful bounds.

For optimization, implement legality and objective evaluation when possible.
Compare complementary candidates inside solve using the actual objective.
Consider incremental updates, diverse starts, local repair and an exact core.
For inference, derive plausible generative mechanisms and identify evidence
that discriminates them. Optimize expected credit under ambiguity. Consider
whether parts should be predicted independently or jointly. For deduction
or simulation, independently check the interpretation and boundary cases.

Begin solve.py with a few concise comments describing the algorithm, its
decisive assumptions, remaining failure modes and best next idea. Keep
verified components reusable. Implement the strongest complete solution now.
"""

MEASURE = """Optional development measurements can make the next attempt much stronger.
Choose a small experiment that distinguishes competing explanations for
the largest likely losses. Put a few scalar values in module-level TRACE = {}
during solve, e.g. candidate counts, confidence, bounds, feasibility, stopping
reason, or competing hypotheses. You may also define a cheap pure function
diagnose(puzzle, submitted, reference) returning a small dict of scalars.
A temporary wrapper calls it AFTER solve. It can use intermediate state
from solve to measure reference coverage or rank, objective gaps, failed
constraints, or which alternative predictions the reference supports.
Never call diagnose from solve. Avoid expensive work or large saved state.
These measurements are optional and unavailable to solve on new puzzles.
If the input alone permits a cheap reliable objective, define pure
quality(puzzle, answer) returning a finite number, higher is better, or
None for invalid answers. It must work on other solvers' outputs. Omit
quality if comparison requires hidden information or is expensive."""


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
    n = max(0, n)
    if len(s) <= n:
        return s
    if n < 60:
        return s[:n]
    mark = " ... [middle omitted] ... "
    left = (n - len(mark)) * 2 // 3
    return s[:left] + mark + s[-(n - left - len(mark)):]


def show(files):
    return "\n".join(f"=== FILE: {k} ===\n{v.rstrip()}\n{END}"
                     for k, v in sorted(files.items()))


def validate(files, self_mode=False):
    main = "improve.py" if self_mode else "solve.py"
    if main not in files or len(files) > 10:
        return "Missing " + main + " or too many files"
    total = 0
    for k, v in files.items():
        if not isinstance(k, str) or not re.fullmatch(r"[A-Za-z0-9_]+\.py", k):
            return "Invalid filename " + repr(k)
        if self_mode and not k.startswith("improve"):
            return "Improver filenames must start with improve"
        try:
            total += len(v.encode("utf-8"))
            if total > 100000:
                return "Total source exceeds 100 KB"
            tree = ast.parse(v, k)
            compile(v, k, "exec")
        except Exception as exc:
            return f"{k}: {exc}"
        if k == main:
            defs = {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}
            required = {"improve": 4, "rewrite": 3} if self_mode else {"solve": 1}
            for name, arity in required.items():
                if name not in defs:
                    return f"Define top-level {name} in {main}"
                a = defs[name].args
                count = len(a.args) + len(a.posonlyargs)
                if ((count < arity and not a.vararg)
                        or count - len(a.defaults) > arity
                        or any(x is None for x in a.kw_defaults)):
                    return f"{name} must accept {arity} positional arguments"
    return None


def read_reply(reply, base, self_mode=False):
    if not isinstance(reply, str) or not reply.strip():
        return None, "Empty response. Supply complete files."
    reply = reply.replace("\r\n", "\n").replace("\r", "\n")
    header = re.compile(r"^=== FILE:[ \t]*(\S+?)[ \t]*===[ \t]*$", re.M)
    stop = re.compile("^" + re.escape(END) + r"[ \t]*$", re.M)
    changes = {}

    def clean(src):
        lines = src.strip("\n").split("\n")
        if (len(lines) >= 2 and lines[0].strip().lower() in
                ("```", "```python", "```py") and lines[-1].strip() == "```"):
            lines = lines[1:-1]
        return "\n".join(lines) + "\n"

    pos = 0
    while True:
        h = header.search(reply, pos)
        if not h:
            break
        k = h[1]
        e = stop.search(reply, h.end())
        nxt = header.search(reply, h.end())
        if k in changes:
            return None, "Duplicate file " + k
        if (nxt and (not e or nxt.start() < e.start())) or (self_mode and not e):
            return None, "Missing end marker for " + k
        changes[k] = clean(reply[h.end():e.start() if e else len(reply)])
        pos = e.end() if e else len(reply)
    if not changes:
        blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", reply, re.S)
        src = blocks[0] if len(blocks) == 1 else reply.strip()
        name = "improve" if self_mode else "solve"
        if re.search(r"(?m)^def " + name + r"\s*\(", src):
            changes[name + ".py"] = clean(src)
    if not changes:
        return None, "Missing file delimiters or complete source"
    result = {**base, **changes}
    problem = validate(result, self_mode)
    return (None, problem) if problem else (result, None)


def identity(files):
    try:
        return tuple((k, ast.dump(ast.parse(v))) for k, v in sorted(files.items()))
    except Exception:
        return tuple(sorted(files.items()))


def defines(files, name):
    try:
        return any(isinstance(f, ast.FunctionDef) and f.name == name
                   for f in ast.parse(files["solve.py"]).body)
    except Exception:
        return False


def substantive(files):
    if validate(files):
        return False
    fn = next(f for f in ast.parse(files["solve.py"]).body
              if isinstance(f, ast.FunctionDef) and f.name == "solve")
    body = list(fn.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body.pop(0)
    if len(body) != 1:
        return bool(body)
    stmt = body[0]
    if isinstance(stmt, (ast.Raise, ast.Pass)):
        return False
    if isinstance(stmt, ast.Return):
        return stmt.value is not None and not isinstance(stmt.value, ast.Constant)
    return True


TUNE = re.compile(r"(?m)^TUNE[ \t]*=[ \t]*([0-9]+)[ \t]*"
                  r"#[ \t]*variants:[ \t]*([23])\b[^\n]*$")


def variants(files):
    src = files["solve.py"]
    tree = ast.parse(src)
    for m in TUNE.finditer(src):
        line = 1 + src.count("\n", 0, m.start())
        if not any(isinstance(f, ast.Assign) and f.lineno == line and
                   len(f.targets) == 1 and isinstance(f.targets[0], ast.Name)
                   and f.targets[0].id == "TUNE" for f in tree.body):
            continue
        out = []
        for j in range(int(m[2])):
            if str(j) != m[1]:
                changed = src[:m.start(1)] + str(j) + src[m.end(1):]
                candidate = {**files, "solve.py": changed}
                if not validate(candidate):
                    out.append(candidate)
        return out
    return []


def kind(x):
    if isinstance(x, dict):
        return "object(" + ",".join(sorted(map(str, x))[:12]) + ")"
    if isinstance(x, (list, tuple)):
        return "list/" + (type(x[0]).__name__ if x else "empty")
    return type(x).__name__


def quantiles(values):
    v = sorted(values)
    return [v[round(p * (len(v) - 1))] for p in (0, .25, .5, .75, 1)] if v else []


def stratify(data):
    rng = random.Random(314159)
    groups = collections.defaultdict(list)
    for i, (q, a, shape) in enumerate(data):
        groups[shape].append(i)
    weighted = []
    for g in groups.values():
        rng.shuffle(g)
        g.sort(key=lambda i: len(data[i][0]))
        bins = min(6, max(1, len(g) // 5))
        for j in range(bins):
            part = g[j * len(g) // bins:(j + 1) * len(g) // bins]
            rng.shuffle(part)
            offset = rng.random()
            for k, i in enumerate(part):
                weighted.append(((k + offset) / len(part), rng.random(), i))
    return [i for _, _, i in sorted(weighted)]


def partition(data, calls, trials):
    order = stratify(data)
    n = len(order)
    if not n or not trials:
        return [], [], []
    if n < 9 or calls <= 1:
        size = min(n, max(1, trials // max(1, calls)))
        return order[:size], [], order[size:]
    # Forty examples and four calls give 20 initial, 6 fresh, 14 blind.
    # Large pools provide a wider blind comparison instead of more variants.
    wanted = n - max(3, round(.35 * n))
    size = min(wanted, max(1, trials // (2 * calls + 4)))
    if size < min(8, wanted):
        size = min(wanted, max(1, trials // (calls + 1)))
    fresh = min(9, round(.23 * size)) if calls >= 3 and size >= 12 else 0
    return order[:size-fresh], order[size-fresh:size], order[size:]


def profile(indices, practice, data):
    if not indices:
        return "No practice examples."
    lines = [f"{len(indices)} examples. Quantiles are min,Q1,median,Q3,max."]
    for col, field in enumerate(("puzzle", "answer")):
        vals = [practice[i][field] for i in indices]
        lines.append(field + " JSON lengths " +
                     dump(quantiles([len(data[i][col]) for i in indices])))
        lines.append("Structures " + clip(dump(collections.Counter(
            kind(x) for x in vals).most_common(5)), 280))
        if all(isinstance(x, dict) for x in vals):
            keys = collections.Counter(k for x in vals for k in x)
            for k, count in keys.most_common(12):
                vs = [x[k] for x in vals if k in x]
                if all(type(x) in (int, float) for x in vs):
                    info = "numeric " + dump(quantiles(vs))
                elif all(isinstance(x, (str, list, tuple, dict)) for x in vs):
                    info = kind(vs[0]) + " lengths " + dump(quantiles(list(map(len, vs))))
                    if all(isinstance(x, (list, tuple)) and x and
                           isinstance(x[0], (str, list, tuple)) for x in vs):
                        info += " widths " + dump(quantiles([len(x[0]) for x in vs]))
                    if all(isinstance(x, str) and len(x) <= 40 for x in vs):
                        freq = collections.Counter(vs)
                        if len(freq) <= 8:
                            info += " " + dump(freq.most_common())
                else:
                    info = dump(collections.Counter(type(x).__name__ for x in vs))
                lines.append(f"  {clip(k, 40)} present {count}: {clip(info, 180)}")
        elif all(isinstance(x, (str, list, tuple)) for x in vals):
            lines.append("Lengths " + dump(quantiles(list(map(len, vals)))))
            if all(x and isinstance(x[0], (str, list, tuple)) for x in vals):
                lines.append("First widths " + dump(quantiles([len(x[0]) for x in vals])))
        if col and all(len(data[i][1]) <= 70 for i in indices):
            freq = collections.Counter(data[i][1] for i in indices)
            if len(freq) <= 18:
                lines.append("Reference frequencies " + clip(dump(freq.most_common()), 500))
    return clip("\n".join(lines), 2400)


def fingerprint(puzzle):
    s = json.dumps(puzzle, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return zlib.crc32(s.encode())


# Only temporary practice files contain this wrapper and its reference table.
PROBE = r'''

__improve_original_solve = solve
def solve(puzzle):
    import time as _timer, json as _json, zlib as _z
    try:
        _s = _json.dumps(puzzle, sort_keys=True, ensure_ascii=True, separators=(',',':'))
        _key = _z.crc32(_s.encode())
        del _s
    except Exception:
        _key = None
    _start = _timer.process_time()
    _out = __improve_original_solve(puzzle)
    _elapsed = _timer.process_time() - _start
    try:
        _fields = {}
        def _collect(_d, _prefix, _limit):
            if isinstance(_d, dict):
                for _j, (_k, _v) in enumerate(_d.items()):
                    if _j >= _limit:
                        break
                    if type(_v) in (int, float, bool, str, type(None)):
                        _fields[_prefix+str(_k)[:22]] = _v[:48] if type(_v) is str else _v
        _collect(globals().get('TRACE'), '', 8)
        if _elapsed < 1.45 and callable(globals().get('diagnose')):
            try:
                _refs = __REFERENCE_TABLE__
                if _key in _refs:
                    import copy as _copy
                    _collect(diagnose(_copy.deepcopy(puzzle), _copy.deepcopy(_out),
                                      _json.loads(_refs[_key])), 'ref.', 7)
            except Exception as _exc:
                _fields['diagnostic_error'] = str(_exc)[:50]
        print('@measure@'+_json.dumps([_key,round(_elapsed,5),_fields],separators=(',',':')))
    except Exception:
        pass
    return _out
'''


def instrument(files, indices, practice):
    if "__improve_original_solve" in files["solve.py"]:
        return files, {}
    lookup = collections.defaultdict(list)
    try:
        for i in indices:
            if len(dump(practice[i]["puzzle"])) > 80000:
                return files, {}
            lookup[fingerprint(practice[i]["puzzle"])].append(i)
    except Exception:
        return files, {}
    lookup = {k: v[0] for k, v in lookup.items() if len(v) == 1}
    refs = {}
    if defines(files, "diagnose"):
        room = min(40000, 96000 - sum(len(s.encode()) for s in files.values()))
        for k, i in sorted(lookup.items(), key=lambda p: len(dump(practice[p[1]]["answer"]))):
            try:
                s = json.dumps(practice[i]["answer"], ensure_ascii=True, separators=(",", ":"))
                cost = len(repr(s)) + 18
                if cost <= room:
                    refs[k] = s
                    room -= cost
            except Exception:
                pass
    for table in (refs, {}):
        src = files["solve.py"] + PROBE.replace("__REFERENCE_TABLE__", repr(table))
        tested = {**files, "solve.py": src}
        if not validate(tested):
            return tested, lookup
    return files, {}


def measurements(log, lookup):
    result = {}
    for part in str(log or "").split("@measure@")[1:]:
        try:
            (key, sec, fields), _ = json.JSONDecoder().raw_decode(part)
            if key in lookup and math.isfinite(sec) and sec >= 0 and isinstance(fields, dict):
                result[lookup[key]] = (sec, fields)
        except Exception:
            pass
    return result


def score(row):
    try:
        x = float(row.get("score", 0))
        return x if math.isfinite(x) else 0.
    except Exception:
        return 0.


def evaluate(api, files, indices, practice, label, family, probe=False):
    ids = [practice[i]["id"] for i in indices]
    tested, lookup = instrument(files, indices, practice) if probe else (files, {})
    try:
        report = api.try_out(tested, ids)
        rows = {dump(r["id"]): r for r in report.get("results") or []
                if isinstance(r, dict) and "id" in r and r.get("score") is not None}
        error, log = report.get("error"), report.get("log")
    except Exception as exc:
        rows, error, log = {}, str(exc), ""
    found = {i: rows[dump(k)] for i, k in zip(indices, ids) if dump(k) in rows}
    scores = {i: score(found.get(i, {})) for i in indices}
    return dict(files=files, label=label, family=family, rows=found, scores=scores,
                mean=sum(scores.values()) / max(1, len(scores)),
                missing=len(indices) - len(found), error=error,
                traces=measurements(log, lookup), log=clip(log or "", 2400),
                probed=tested is not files)


def merge(a, b):
    scores = {**a["scores"], **b["scores"]}
    rows = {**a["rows"], **b["rows"]}
    return {**a, "scores": scores, "rows": rows,
            "mean": sum(scores.values()) / max(1, len(scores)),
            "missing": len(scores) - len(rows),
            "error": a["error"] or b["error"], "log": b["log"] or a["log"],
            "traces": {**a["traces"], **b["traces"]},
            "probed": a["probed"] or b["probed"]}


def rank(c):
    times = [t for t, _ in c["traces"].values()]
    return (round(c["mean"], 10), -c["missing"], not bool(c["error"]),
            not bool(times and max(times) > 1.80), -sum(map(len, c["files"].values())))


def prediction(c, i):
    if i not in c["rows"]:
        return None
    x = c["rows"][i].get("submitted")
    try:
        return json.dumps(x, sort_keys=True, separators=(",", ":"), default=str)
    except Exception:
        return dump(x)


def signature(c):
    return tuple((i, round(v, 7), hash(prediction(c, i)))
                 for i, v in sorted(c["scores"].items()))


def gains(a, b):
    return sum(max(0, x - b["scores"][i]) for i, x in a["scores"].items()
               if i in b["scores"])


def complement(best, history):
    choices = []
    for c in history:
        if c is best:
            continue
        wins = sum(x > best["scores"][i] + .001 for i, x in c["scores"].items())
        if wins:
            value = gains(c, best) * (1 + .05 * min(6, wins))
            if c["family"] != best["family"]:
                value *= 1.15
            choices.append((value, rank(c), c))
    return max(choices, key=lambda x: x[:2])[2] if choices else None


def method(c):
    lines = []
    src = c["files"]["solve.py"]
    for line in src.splitlines()[:18]:
        if line.lstrip().startswith("#"):
            lines.append(line.strip("# "))
        elif line.strip():
            break
    m = TUNE.search(src)
    if m:
        lines.insert(0, "TUNE=" + m[1])
    return clip(" ".join(lines), 540)


def summary(c):
    values = list(c["scores"].values())
    line = (f'{c["label"]} mean {c["mean"]:.5f}, '
            f'{sum(x >= .999999 for x in values)}/{len(values)} full, '
            f'{sum(x <= .000001 for x in values)} zero')
    if c["missing"]:
        line += f', {c["missing"]} missing'
    if c["error"]:
        line += ", first error " + clip(c["error"], 420)
    if c["traces"]:
        times = [t for t, _ in c["traces"].values()]
        line += f", CPU median/max {statistics.median(times):.4g}/{max(times):.4g}s"
    return line


def display_order(indices, data, turn):
    if not indices:
        return []
    order = sorted(indices, key=lambda i: len(data[i][0]) + len(data[i][1]))
    bins = min(5, len(order))
    groups = []
    for j in range(bins):
        g = order[j * len(order) // bins:(j + 1) * len(order) // bins]
        random.Random(7789 + turn * 101 + j).shuffle(g)
        groups.append(g)
    first = [order[0], order[len(order) // 2], order[-1]] if not turn else []
    rest = [g[j] for j in range(max(map(len, groups))) for g in groups if j < len(g)]
    return list(dict.fromkeys(first + rest))


def focus(best, other, history, indices, data, turn, fresh):
    s = best["scores"]
    size = lambda i: len(data[i][0]) + len(data[i][1])
    losses = [i for i in indices if s[i] < .999999]
    upper = {i: max(c["scores"][i] for c in history) for i in indices}
    shared = sorted(losses, key=lambda i: (upper[i], size(i)))
    new = sorted((i for i in losses if i in fresh), key=lambda i: (s[i], size(i)))
    wanted = [i for i in losses if i not in best["rows"]][:1] + new[:1] + shared[:1]
    if other:
        d = {i: other["scores"][i] - s[i] for i in indices}
        wins = sorted((i for i in indices if d[i] > .001), key=lambda i: (-d[i], size(i)))
        fails = sorted((i for i in indices if d[i] < -.001), key=lambda i: (d[i], size(i)))
        wanted += wins[:1] + fails[:1] + wins[1:3] + fails[1:2]
    if losses:
        wanted += [min(losses, key=size), max(losses, key=size)]
        partial = [i for i in losses if s[i] > .000001]
        if partial:
            wanted += [max(partial, key=s.get), min(partial, key=s.get)]
        timed = [i for i in losses if i in best["traces"]]
        if timed:
            wanted.append(max(timed, key=lambda i: best["traces"][i][0]))
    good = [i for i in indices if s[i] >= .999999]
    if good and shared:
        wanted.append(min(good, key=lambda i: abs(size(i) - size(shared[0]))))
    wanted += new[1:] + display_order(losses, data, turn)
    wanted += list(fresh) + display_order(indices, data, turn)
    return list(dict.fromkeys(wanted))


def differences(a, b):
    found = []
    left = 3000

    def walk(x, y, path):
        nonlocal left
        if left <= 0 or len(found) >= 5:
            return
        left -= 1
        if isinstance(x, dict) and isinstance(y, dict):
            for k in x:
                if left <= 0 or len(found) >= 5:
                    break
                if k in y:
                    walk(x[k], y[k], path + "." + str(k))
                else:
                    found.append([path + "." + str(k), "missing"])
            for k in y:
                if left <= 0 or len(found) >= 5:
                    break
                if k not in x:
                    found.append([path + "." + str(k), "extra"])
        elif isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
            if len(x) != len(y):
                found.append([path, "lengths", len(x), len(y)])
            for j, (u, v) in enumerate(zip(x, y)):
                if left <= 0 or len(found) >= 5:
                    break
                walk(u, v, path + f"[{j}]")
        elif x != y or type(x) is not type(y):
            if isinstance(x, str) and isinstance(y, str) and max(len(x), len(y)) > 100:
                j = next((j for j, (u, v) in enumerate(zip(x, y)) if u != v),
                         min(len(x), len(y)))
                found.append([path, j, x[max(0, j-12):j+25], y[max(0, j-12):j+25]])
            else:
                found.append([path, clip(dump(x), 65), clip(dump(y), 65)])
    try:
        walk(a, b, "$")
    except Exception:
        return ""
    return clip(dump(found), 400) if found else ""


def examples(order, data, practice, budget, best=None, other=None):
    parts = []
    order = list(dict.fromkeys(order))
    for j, i in enumerate(order):
        if budget < 180:
            break
        q, a, _ = data[i]
        fields = [("puzzle", q), ("reference", a)]
        title = f"--- example {i+1}"
        extra = ""
        for c in (best, other):
            if c is None:
                continue
            title += f', {c["label"]}={c["scores"].get(i, 0):.5g}'
            row = c["rows"].get(i)
            if row is None:
                title += " (missing)"
                continue
            if c is other and best and prediction(c, i) == prediction(best, i):
                title += " (same output)"
                continue
            value = row.get("submitted")
            s = dump(value)
            if s == a:
                title += " (matches reference)"
            else:
                fields.append((c["label"] + " submitted", s))
            if c is best and len(s) + len(a) > 1000 and s != a:
                diff = differences(practice[i]["answer"], value)
                if diff:
                    extra = "\nSample differences [path,reference,submitted] " + diff
        remaining = len(order) - j
        full = sum(len(k) + len(v) + 4 for k, v in fields) + len(title) + len(extra)
        cap = min(13000, max(250, budget // min(4, remaining)))
        if full <= min(13000, budget - 500 * min(3, remaining - 1)):
            cap = max(cap, full + 10)
        cap = min(cap, budget)
        if len(extra) > cap // 4:
            extra = ""
        free = max(80, cap - len(extra) - len(title) - 25 * len(fields))
        lengths = [0] * len(fields)
        for k, h in enumerate(sorted(range(len(fields)), key=lambda t: len(fields[t][1]))):
            lengths[h] = min(len(fields[h][1]), max(20, free // (len(fields) - k)))
            free -= lengths[h]
        piece = title + "\n" + "\n".join(
            name + ": " + clip(value, size)
            for (name, value), size in zip(fields, lengths)) + extra
        parts.append(clip(piece, budget))
        budget -= len(parts[-1]) + 1
    return "\n".join(parts)


def trace_report(c, indices):
    traces = c["traces"]
    if not traces:
        return ""
    cols = collections.defaultdict(dict)
    for i in indices:
        if i in traces:
            t, fields = traces[i]
            for k, v in fields.items():
                if type(v) in (int, float, bool, str):
                    cols[k][i] = v
    contrasts = []
    for k, values in cols.items():
        if len(values) < 6:
            continue
        groups = collections.defaultdict(list)
        for i, x in values.items():
            groups[dump(x)].append(i)
        if len(groups) > 5:
            if not all(type(x) in (int, float) for x in values.values()):
                continue
            try:
                ordered = sorted((x, i) for i, x in values.items() if math.isfinite(x))
                cuts = [j for j in range(3, len(ordered) - 2)
                        if ordered[j-1][0] != ordered[j][0]]
                if not cuts:
                    continue
                j = min(cuts, key=lambda x: abs(2*x - len(ordered)))
                boundary = clip(ordered[j-1][0], 20)
                groups = {"<=" + boundary: [i for _, i in ordered[:j]],
                          ">" + boundary: [i for _, i in ordered[j:]]}
            except Exception:
                continue
        rows = [[clip(g, 25), len(ix), round(statistics.mean(c["scores"][i] for i in ix), 4)]
                for g, ix in groups.items() if len(ix) >= 2]
        if len(rows) >= 2:
            effect = max(r[2] for r in rows) - min(r[2] for r in rows)
            contrasts.append((effect, str(k), rows))
    lines = []
    if contrasts:
        lines.append("Exploratory measurements [group,count,mean score]. Small samples.")
        for effect, k, rows in sorted(contrasts, key=lambda x: x[0], reverse=True)[:5]:
            lines.append(k + " " + dump(rows))
    ordered = sorted(traces, key=lambda i: c["scores"][i])
    interleaved = []
    while ordered:
        interleaved.append(ordered.pop(0))
        if ordered:
            interleaved.append(ordered.pop())
    rows = [[i+1, round(c["scores"][i], 4), *traces[i]] for i in interleaved]
    lines.append("Rows [example,score,solve CPU seconds,measurements]. "
                 "ref.* uses the reference after prediction and cannot be seen by solve.\n"
                 + clip(dump(rows), 1900))
    return "\n".join(lines)


def evidence(best, other, history, indices, fresh, data):
    parts = ["Paired development results. Missing submissions count as zero."]
    families = set()
    for c in sorted(history, key=rank, reverse=True):
        line = summary(c)
        if c is not best:
            different = sum(prediction(c, i) != prediction(best, i) for i in indices)
            line += (f" | vs base gained {gains(c, best):.3f}, "
                     f"lost {gains(best, c):.3f} total, {different} different outputs")
        if fresh:
            line += f" | fresh mean {statistics.mean(c['scores'][i] for i in fresh):.4f}"
        if c["family"] not in families:
            families.add(c["family"])
            line += "\n  " + method(c)
        else:
            m = TUNE.search(c["files"]["solve.py"])
            if m:
                line += " TUNE=" + m[1]
        parts.append(line)
    upper = {i: max(c["scores"][i] for c in history) for i in indices}
    oracle = statistics.mean(upper.values())
    parts.append(f"Perfect per-input selection would average {oracle:.5f}. "
                 f"Shared deficit {1-oracle:.5f}, selection deficit "
                 f"{oracle-best['mean']:.5f}. Solve cannot see scores.")
    if fresh:
        parts.append("Newly revealed examples " + dump([i+1 for i in fresh])
                     + " were absent from previous prompts.")
    cols = [best] + ([other] if other else [])
    rows = [[i+1, len(data[i][0])] + [round(c["scores"][i], 4) for c in cols]
            + [round(upper[i], 4)] for i in sorted(indices)]
    parts.append("Rows [example,input chars," + ",".join(c["label"] for c in cols)
                 + ",best of all attempts]\n" + clip(dump(rows), 1800))
    report = trace_report(best, indices)
    if report:
        parts.append(report)
    if other and other["traces"] and other["family"] != best["family"]:
        parts.append("Comparison measurements\n" + clip(trace_report(other, indices), 1000))
    if best["log"] and "@measure@" not in best["log"]:
        parts.append("End of printed log " + clip(best["log"], 650))
    return "\n".join(parts)


def alt_source(best, other, limit):
    changed = {k: v for k, v in other["files"].items() if best["files"].get(k) != v}
    if not changed or limit < 300:
        return ""
    full = show(changed)
    if len(full) < 35000:
        changes = []
        for name, src in changed.items():
            changes.extend(difflib.unified_diff(
                best["files"].get(name, "").splitlines(), src.splitlines(),
                fromfile="base/" + name, tofile="comparison/" + name, n=3, lineterm=""))
        patch = "\n".join(changes)
        if patch and len(patch) < min(limit, .75 * len(full)):
            return "Diff from base to comparison:\n" + patch
    return "Comparison source, possibly excerpted:\n" + clip(full, limit)


TASKS = {
    "build": """Derive and implement the strongest general approach now.
Identify the most important unresolved assumption and measure it so a later
session can test it empirically. Spend effort on the algorithm itself.""",
    "independent": """Develop an independent competitor from first principles.
The earlier source is withheld to reduce anchoring. Work backwards from
low-scoring examples. Look for a different representation, latent structure,
exact subroutine, inference model or search method. Implement a materially
different algorithm unless the earlier formulation is demonstrably exact.
In that case improve its robustness or tractability.""",
    "repair": """Trace the concrete execution, timeout or submission failure
through the source. Correct its cause and related edge cases, then address
the largest remaining algorithmic loss. The measurement wrapper is temporary.""",
    "audit": """Development scores are perfect. Check the specification and
hidden edge cases, extrapolate to larger inputs, and audit resource bounds.
Preserve demonstrated behavior unless you find a concrete correctness risk.""",
    "synthesize": """The competitors have complementary wins. Explain those
wins using their actual code and the evidence. Combine strengths using a
shared algorithm, objective comparison, reliable confidence, or observable
structural properties. Check legality and CPU time for the combined method.
Avoid fitting thresholds to example identities. Also attack shared failures.""",
    "breakthrough": """The attempts share substantial losses. Revisit the
central mathematical model, scoring interpretation and generator assumptions.
Use the measured internal quantities to falsify an explanation. Derive a
new formulation or substantially stronger algorithm. Preserve sound helpers.
A further adjustment of the same constants is unlikely to be informative.""",
    "revise": """Identify the largest recoverable loss. Trace a failure and
a nearby success. Determine whether the failure comes from missing candidates,
ranking, feasibility, misinterpreted rules or genuine uncertainty. Strengthen
that stage, preserve the rest and check for regressions and resource risks.""",
    "rescue": """A recent alternative failed to execute. Inspect its actual
changes alongside the working base and recover any sound idea. Fix concrete
defects. Abandon the alternative if its mechanism is weak.""",
    "finish": """This is the final opportunity. Earlier solutions remain
available. Identify the strongest unimplemented idea from the failures,
measurements and competing code. Implement it completely. Check the exact
objective and output contract against examples. If the existing strategies
are complementary, combine them only where the input provides a principled
decision. Preserve useful behavior and keep a safe fallback.""",
}


def choose_mode(best, history, independent, remaining, note):
    if best is None:
        return "build"
    if best["error"] or best["missing"]:
        return "repair"
    if best["mean"] >= .999999:
        return "audit"
    if note:
        return "revise"
    if not independent and remaining and best["mean"] < .96:
        return "independent"
    recent = [c for c in history if c["family"] == history[-1]["family"]]
    if (recent and recent[0]["family"] != best["family"]
            and all(c["error"] or c["missing"] for c in recent)):
        return "rescue"
    other = complement(best, history)
    loss = 1 - best["mean"]
    if other and gains(other, best) / len(best["scores"]) >= max(.01, .16 * loss):
        return "synthesize"
    if not remaining:
        return "finish"
    if len({c["family"] for c in history}) >= 2 and loss >= .12:
        return "breakthrough"
    return "revise"


def request(world, base, indices, practice, data, history, best, mode,
            turn, remaining, note, room, fresh):
    parts = [SOLVER]
    if remaining:
        parts.append(MEASURE)
    parts.extend(["WORLD DESCRIPTION\n" + str(world),
                  "DEVELOPMENT DISTRIBUTION\n" + profile(indices, practice, data)])
    independent = mode == "independent"
    informed = best is not None and not independent
    other = complement(best, history) if informed else None
    if informed:
        recent = max((c for c in history if c["family"] == history[-1]["family"]),
                     key=rank)
        if mode == "rescue":
            other = recent
        elif other is None and recent["family"] != best["family"]:
            if recent["error"] or recent["mean"] >= best["mean"] - .065:
                other = recent
        parts.append(evidence(best, other, history, indices, fresh, data))
    source = show(base)
    if len(source) > 36000:
        source = "Large base excerpt. Replace changed files completely.\n" + clip(source, 36000)
    parts.append(("CURRENT BEST, base for your reply" if informed else "STARTING FILES")
                 + "\n" + source)
    if note:
        parts.append("Feedback on previous response\n" + clip(note, 2400))
    budget = max(6500, min(26000, 47500 - sum(map(len, parts))))
    if informed:
        if other and other is not best:
            limit = min(14000 if mode in ("synthesize", "rescue", "finish") else 6500,
                        max(0, budget - 6500), budget // 2)
            src = alt_source(best, other, limit)
            if src:
                parts.append("Comparison only. " + summary(other) + "\n" + src
                             + "\nOmitted files inherit from CURRENT BEST.")
                budget -= len(src)
        order = focus(best, other, history, indices, data, turn, fresh)
        body = examples(order, data, practice, budget, best, other)
        parts.append("SELECTED CONTRASTS. Reference differences alone need "
                     "not imply a scoring error.\n" + body)
    else:
        order = display_order(indices, data, turn)
        if independent:
            weak = sorted(indices, key=lambda i: (best["scores"][i], len(data[i][0])))
            order = list(dict.fromkeys(weak[:2] + order))
        body = examples(order, data, practice, budget)
        parts.append("PRACTICE EXAMPLES. Large values may be truncated.\n" + body)
        if independent:
            parts.append("Earlier approach, for identifying a distinct opportunity\n"
                         + summary(best) + "\n" + method(best)
                         + "\nLowest scores [example,score]\n"
                         + dump([[i+1, round(best["scores"][i], 3)] for i in weak[:8]]))
    parts.append("YOUR TASK\n" + TASKS[mode])
    if not remaining:
        parts.append("Final proposal. Existing candidates remain available. "
                     "No need to add development diagnostics.")
    if room:
        parts.append(f"""There is room to evaluate {room} additional policies.
Only if credible alternatives cannot be reliably compared inside solve,
include this exact top-level assignment in solve.py:
TUNE = 0  # variants: {room+1}
Zero is your strongest default. Each higher integer must test a materially
different model, algorithm or decision rule. Explain each policy in brief
comments. Omit TUNE when policies would usually agree. Prefer combining
methods inside solve when a reliable objective is available.""")
    else:
        parts.append("Prioritize one strong default. Extra policies may go untested.")
    parts.append(FORM)
    return "\n\n".join(parts)


def fast(c):
    times = [t for t, _ in c["traces"].values()]
    return (not c["missing"] and not c["error"] and len(times) >= 2
            and max(times) < .70)


def portfolio(a, b, evaluator):
    if any(set(c["files"]) != {"solve.py"} for c in (a, b)):
        return None
    files = {"candidate_a.py": a["files"]["solve.py"],
             "candidate_b.py": b["files"]["solve.py"]}
    src = '''# Select the stronger legal answer under an input-derived objective.
import copy
import math
import time
import candidate_a as _a

def solve(puzzle):
    start = time.process_time()
    try:
        first = _a.solve(copy.deepcopy(puzzle))
    except Exception:
        import candidate_b as _b
        return _b.solve(puzzle)
    if time.process_time() - start > .75:
        return first
    try:
        import candidate_b as _b
        second = _b.solve(copy.deepcopy(puzzle))
        quality = EVALUATOR.quality
        def value(answer):
            try:
                x = quality(puzzle, answer)
                if x is not None and math.isfinite(x):
                    return x
            except Exception:
                pass
            return -math.inf
        if value(second) > value(first):
            return second
    except Exception:
        pass
    return first
'''
    files["solve.py"] = src.replace("EVALUATOR", "_a" if evaluator is a else "_b")
    return None if validate(files) else files


def portfolio_options(history):
    options = []
    ranked = sorted((c for c in history if fast(c)), key=rank, reverse=True)
    for j, a in enumerate(ranked):
        for b in ranked[j+1:]:
            benefit = gains(b, a)
            if benefit < .005:
                continue
            for evaluator in (a, b):
                if not defines(evaluator["files"], "quality"):
                    continue
                files = portfolio(a, b, evaluator)
                if files:
                    ceiling = a["mean"] + benefit / len(a["scores"])
                    options.append((ceiling, benefit, files, a, b))
    options.sort(key=lambda x: x[:2], reverse=True)
    return options


def finalists(history):
    ranked = sorted(history, key=rank, reverse=True)
    unique, duplicates, seen = [], [], set()
    for c in ranked:
        sig = signature(c)
        if sig in seen:
            duplicates.append(c)
        else:
            unique.append(c)
            seen.add(sig)
    ordered, families = [], set()
    while unique:
        leader = unique[0]
        pick = next((c for c in unique if c["family"] not in families
                     and c["mean"] >= leader["mean"] - .035), leader)
        ordered.append(pick)
        families.add(pick["family"])
        unique.remove(pick)
    # Identical development predictions may hide different extrapolation.
    for c in duplicates:
        if c["family"] not in families:
            ordered.append(c)
            families.add(c["family"])
    return ordered


def selection_key(c, dev, blind):
    d = sum(c["scores"][i] for i in dev)
    b = sum(c["scores"][i] for i in blind)
    w = 1 + min(1., 2 * len(blind) / max(1, len(dev)))
    value = (d + w * b) / max(1, len(dev) + w * len(blind))
    return (round(value, 10), -c["missing"], not bool(c["error"]),
            round(b, 10), rank(c)[-2], rank(c)[-1])


def select(history, holdout, practice, api):
    candidates = finalists(history)
    available = max(0, int(api.trials_left))
    if len(candidates) < 2 or not holdout or available < 2:
        return candidates[0]
    dev = list(candidates[0]["scores"])
    target = min(len(holdout), max(12, min(36, len(dev))))
    k = min(len(candidates), available, max(2, available // target), 6)
    active = candidates[:k]
    blind = []
    while len(active) >= 2 and len(blind) < len(holdout):
        left = len(holdout) - len(blind)
        size = min(left, max(0, int(api.trials_left)) // len(active))
        if not size:
            break
        if len(active) > 2 and size < left and size >= 8:
            size = max(5, size * 2 // 3)
        batch = holdout[len(blind):len(blind) + size]
        tested = []
        for c in active:
            if api.trials_left < size:
                return max(active, key=lambda x: selection_key(x, dev, blind))
            t = evaluate(api, c["files"], batch, practice, c["label"], c["family"])
            tested.append(merge(c, t))
        blind.extend(batch)
        active = sorted(tested, key=lambda c: selection_key(c, dev, blind), reverse=True)
        if len(active) > 2 and len(blind) < len(holdout):
            active = active[:max(2, (len(active) + 1) // 2)]
    return max(active, key=lambda x: selection_key(x, dev, blind))


def improve(files, world, practice, api):
    practice = list(practice)
    calls = max(0, int(api.calls_left))
    trials = max(0, int(api.trials_left))
    if not calls:
        return files
    data = [(dump(p["puzzle"]), dump(p["answer"]), kind(p["puzzle"])) for p in practice]
    dev, hidden, holdout = partition(data, calls, trials)
    total = len(dev) + len(hidden)
    reserve = min(max(0, trials - calls * total),
                  min(5, calls + 1) * min(len(holdout), max(1, total)))
    history, seen, pending = [], set(), []
    best = None
    starting = files
    independent = audited = False
    note = ""

    def test(candidate, label, family, probe=True):
        nonlocal best
        key = identity(candidate)
        if key in seen or not dev or api.trials_left < len(dev):
            return None
        seen.add(key)
        c = evaluate(api, candidate, dev, practice, label, family, probe)
        history.append(c)
        best = max(history, key=rank)
        return c

    def future(remaining):
        return reserve + len(history) * len(hidden) + remaining * (len(dev) + len(hidden))

    def reveal():
        nonlocal best, hidden
        batch, hidden = hidden, []
        if not batch:
            return []
        expanded = []
        for c in history:
            t = evaluate(api, c["files"], batch, practice, c["label"], c["family"], True)
            expanded.append(merge(c, t))
        history[:] = expanded
        dev.extend(batch)
        if history:
            best = max(history, key=rank)
        return batch

    if dev and substantive(files) and trials >= reserve + (calls + 1) * total:
        test(files, "starting solver", 0)

    for turn in range(calls):
        if api.calls_left <= 0:
            break
        remaining = min(calls - turn - 1, max(0, int(api.calls_left) - 1))
        fresh = []
        if hidden and (remaining <= 1 or turn >= 2 or best and best["mean"] >= .999999):
            if api.trials_left >= len(history) * len(hidden) + (remaining + 1) * total:
                fresh = reveal()
        if best and api.trials_left < len(dev):
            break
        mode = choose_mode(best, history, independent, remaining, note)
        if mode == "audit" and audited and not fresh:
            break
        base = starting if mode in ("build", "independent") else best["files"]
        room = 0
        if dev:
            cost = len(dev) + len(hidden)
            available = int(api.trials_left) - future(remaining)
            room = max(0, min(2, available // cost - 1))
            if remaining >= 2:
                room = min(room, 1)
            if mode in ("audit", "repair"):
                room = 0
        visible = dev or list(range(len(practice)))
        prompt = request(world, base, visible, practice, data, history, best, mode,
                         turn, remaining, note, room, fresh)
        try:
            reply = api.ask(prompt)
        except Exception as exc:
            note = "Model call failed: " + clip(exc, 300)
            continue
        draft, problem = read_reply(reply, base)
        if problem:
            note = problem
            if reply:
                note += "\nEnd of rejected response:\n" + str(reply)[-1700:]
            continue
        if not dev or api.trials_left < len(dev):
            if best is None:
                starting = draft
                note = ("No evaluation available. Review this draft against the "
                        "rules, fix concrete defects and preserve correct code.")
            continue
        family = turn + 1
        proposals = [draft] + variants(draft)
        new = [(c, f"round {family}.{j}", family)
               for j, c in enumerate(proposals, 1) if identity(c) not in seen]
        if not new:
            if mode == "audit" and not hidden:
                break
            note = "Already tested this implementation. Make a substantive improvement."
            continue
        note = ""
        if mode == "audit":
            audited = True
        if mode == "independent":
            independent = True
        primary = test(*new[0], probe=bool(remaining))
        if primary is None:
            continue

        # Resolve possible instrumentation failures with the exact solver.
        if (primary["probed"] and (primary["missing"] or primary["error"])
                and api.trials_left >= future(remaining) + len(dev)):
            clean = evaluate(api, primary["files"], dev, practice,
                             primary["label"], primary["family"])
            history[history.index(primary)] = clean
            primary = clean
            best = max(history, key=rank)

        extra = 0
        for proposal in new[1:]:
            if best["mean"] >= .999999 and not best["error"]:
                break
            if extra >= room or api.trials_left < future(remaining) + len(dev) + len(hidden):
                pending.append(proposal)
                continue
            if extra and remaining and any(
                    c is not primary and c["family"] == family
                    and signature(c) == signature(primary) for c in history):
                pending.append(proposal)
                continue
            if test(*proposal, probe=bool(remaining)):
                extra += 1

    if best is None:
        return starting
    holdout = hidden + holdout
    hidden = []
    protected = max(reserve, min(int(api.trials_left), 3 * min(len(holdout), len(dev))))

    if best["mean"] < .999999 and api.trials_left >= len(dev) + protected:
        tried = 0
        for ceiling, benefit, candidate, a, b in portfolio_options(history):
            if (tried >= 2 or api.trials_left < len(dev) + protected
                    or ceiling <= best["mean"] + .0001):
                break
            label = "combined " + a["label"] + " + " + b["label"]
            c = test(candidate, label, calls + 1 + tried, False)
            if c:
                tried += 1
                if c["mean"] >= ceiling - .0001:
                    break

    for proposal in reversed(pending):
        if api.trials_left < len(dev) + protected or best["mean"] >= .999999:
            break
        test(*proposal, probe=False)

    if (identity(files) not in seen and best["mean"] < .999999
            and api.trials_left >= len(dev) + 2 * min(len(dev), len(holdout))
            and not validate(files)
            and (substantive(files) or best["mean"] <= .000001 or best["error"])):
        test(files, "starting solver", 0, False)

    # When possible verify the leading instrumented implementation cleanly.
    # Replace its measurements rather than counting repeated puzzles twice.
    if (best["probed"] and api.trials_left >= len(dev) + protected
            and (not holdout or best["error"] or best["missing"]
                 or any(t > 1.6 for t, _ in best["traces"].values()))):
        clean = evaluate(api, best["files"], dev, practice, best["label"], best["family"])
        history[history.index(best)] = clean
        best = max(history, key=rank)

    chosen = select(history, holdout, practice, api)
    if (chosen["mean"] <= .000001 and (chosen["error"] or chosen["missing"])
            and substantive(files)):
        original = next((c for c in history if c["family"] == 0), None)
        if original is None or not (original["error"] or original["missing"]):
            return files
    return chosen["files"]


def record_analysis(record):
    drafts = record.get("drafts") or []
    if not isinstance(drafts, (list, tuple)):
        return ""
    scores, sizes, errors = [], [], []
    grouped = collections.defaultdict(list)
    for item in drafts:
        if not isinstance(item, dict):
            continue
        value = item.get("score")
        size = item.get("puzzles")
        if isinstance(value, (int, float)) and math.isfinite(value):
            scores.append(value)
            if isinstance(size, int):
                grouped[size].append(round(value, 5))
        if isinstance(size, int):
            sizes.append(size)
        if item.get("error"):
            errors.append(clip(item["error"], 250))
    facts = []
    if scores:
        facts.append(f"Observed {len(scores)} scored batches. First {scores[0]:.5f}, "
                     f"highest {max(scores):.5f}, last {scores[-1]:.5f}.")
        facts.append("Scores grouped by batch size in execution order "
                     + clip(dump(dict(grouped)), 1700))
        if sizes:
            facts.append(f"Recorded puzzle runs: {sum(sizes)}.")
        facts.append("Batches can include policy variants, baseline checks, "
                     "instrumentation retries, combinations, sequential challenges "
                     "and validation. Equal sizes do not establish identical samples. "
                     "Aggregate scores cannot identify transfer gains or a failure mode.")
    new = record.get("score_on_new_puzzles")
    if isinstance(new, (int, float)):
        facts.append(f"Score on new puzzles: {new:.5f}.")
    if errors:
        facts.append(f"{len(errors)} recorded errors. Examples: " + dump(errors[:3]))
    return "\n".join(facts)


def rewrite(files, record, api):
    if not isinstance(record, dict):
        record = {"record": record}
    budget = {"calls": 4, "trials": 400}
    if isinstance(record.get("budget"), dict):
        for k in budget:
            v = record["budget"].get(k)
            if isinstance(v, int) and v >= 0:
                budget[k] = v
    contract = CONTRACT % budget
    evidence = "\n\n".join(["LAST JOB RECORD", clip(dump(record), 14000),
                            "OBSERVATIONS", record_analysis(record)])
    design = """Design a better successor. Treat this job as noisy evidence.
Analyze the actual prompts, algorithm diversity, diagnostic experiments,
practice allocation and paired selection. Identify the highest-leverage
bottleneck for unseen performance. Develop a concrete improvement with a
plausible causal path to better algorithms or selection. Preserve useful
behavior and avoid world-specific assumptions. Consider which information
a fresh model needs to discover a genuinely better solution. Evaluate
whether optional machinery earns its complexity and trial cost. Keep
practice-only diagnostics isolated from final solver behavior. Avoid
prompts so large they crowd out reasoning and implementation. Check ordinary
budgets numerically, empty practice, malformed replies, incomplete trials
and tight budgets. Keep the successor able to explain its full contract
and improve again."""
    review = """Review the proposed successor critically as both an algorithm
designer and Python maintainer. Simulate control flow with the stated
budgets. Check actual sample and prompt sizes, selection fairness, parsing,
fallbacks, compatibility, runtime safety, and accidental loss of useful
behavior. Correct concrete defects and strengthen the most important
remaining weakness. Preserve the full contract for future rewrite calls.
Omitted files inherit from this proposal."""
    current = files
    feedback = ""
    for _ in range(max(0, int(api.calls_left))):
        if api.calls_left <= 0:
            break
        original = current is files
        prompt = "\n\n".join([
            contract, evidence,
            "CURRENT PROGRAM" if original else "PROPOSED SUCCESSOR TO REVIEW",
            show(current), design if original else review, feedback,
            "Return complete changed files only, using the required delimiters."
        ])
        try:
            reply = api.ask(prompt)
        except Exception as exc:
            feedback = "Previous model call failed: " + clip(exc, 300)
            continue
        candidate, problem = read_reply(reply, current, True)
        if problem:
            feedback = "Previous reply rejected: " + problem
            if reply:
                feedback += "\nRejected reply ending:\n" + str(reply)[-1200:]
            continue
        current = candidate
        feedback = ""
    return current
