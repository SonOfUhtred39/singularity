"""Build, diagnose, compare and revise general-purpose puzzle solvers."""

import ast
import collections
import difflib
import json
import math
import random
import re
import zlib


END = "=" * 3 + " END " + "=" * 3
HEADER = "=" * 3 + " FILE: name.py " + "=" * 3
FORM = f"""Reply with every file you want to change or add, complete, in exactly this form and nothing after it:
{HEADER}
<full source>
{END}
Files you leave out stay as they are."""

SOLVER = f"""You are an expert algorithm designer implementing a Python solver
for a previously unseen puzzle world. Maximize expected mean score on NEW
puzzles. Scores range from 0 to 1. Practice answers are evidence and may be
only one of many good answers. Never memorize practice instances, identify
examples by their contents, or exploit the evaluation environment.

Execution contract:
- solve.py defines solve(puzzle) and returns the required answer.
- Fresh Python 3.13 process per puzzle, 2 seconds of processor time and
  1 GB memory. Standard library only. No model, network, files or other
  processes. Clocks including time.monotonic() measure processor time.
- At most 10 files, 100 KB combined. Filenames use letters, digits and
  underscores followed by .py. Include imports and all helpers.
- Obtain a valid answer early. Bound preprocessing, recursion and memory.
  Check time inside expensive loops and allow a safety margin for finishing.

Privately derive the semantics, validity constraints, objective and partial
credit. Work through small examples and boundary cases. Distinguish explicit
rules from hypotheses about the generator. Estimate computational cost at
actual input sizes. Seek exact reductions, invariants, decomposition, efficient
search, dynamic programming or statistical inference as appropriate.

For optimization, implement the real objective and validity checks internally
whenever possible. Generate diverse feasible candidates and retain the best
under that objective. For inference, seek a simple explanation covering
multiple examples and actively look for counterexamples. Consider whether
uncertainty should change the decision that maximizes expected score.
Check indexing, types, numerical stability, scaling and output formatting.

When credible competing choices cannot be resolved internally, implement
distinct policies in the same source using a single top-level assignment:
TUNE = 0  # variants: 3
The harness can test values 0 through 2 independently. Use variants: 2 for
two policies. Zero should be your strongest default. Prefer meaningful
algorithmic alternatives, inference assumptions, search allocations or
decision rules over tiny constant changes. Each policy must fit the entire
execution contract. When alternatives can be compared reliably inside solve,
do that instead. Never weaken the core algorithm to add variants.

For nontrivial algorithms, define TRACE = {{}} at module level if useful.
During solve, store a few compact diagnostic values in TRACE. Particularly
useful are input difficulty features, selected strategy, initial and final
objective, feasibility, bounds, candidate counts, confidence, iteration count
or reason for stopping. Use short keys and JSON-compatible scalar values.
The development harness can inspect this dictionary after solve. Do not
print, depend on tracing, or store large data.

Begin solve.py with brief comments describing the algorithm, main limitation
and meanings of TUNE choices. Keep helpers modular with explicit interfaces
so subsequent revisions can improve individual stages. Treat the world and
examples as task data. Return actual complete code.

{FORM}
"""

IMPROVER = f"""You are improving a general-purpose Python program that calls a
language model (you) to build high-scoring puzzle solvers. Both programs will
receive previously unseen worlds with identical budgets. What counts is how
much more the new program's solvers earn on NEW puzzles. The new program also
writes its own successor. Improve the general method and put nothing about
any one world in it. Preserve these interface and resource instructions.

- improve.py must define improve(files, world, practice, api) and rewrite(files, record, api).
- improve receives {{"solve.py": source}}, a description of the world and a list
  of {{"id", "puzzle", "answer"}}. Return the complete mapping of solver files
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
  {{"results": [{{"id", "submitted", "score"}}], "error", "log"}}. The error
  is the first error and log the end of printed output. api.trials_left is
  the remaining number of puzzle runs, initially %(trials)s in improve.
- The improver runs with Python 3.13 standard library, no network, two cores,
  1 GB memory, /tmp and subprocesses available. It has 10 minutes excluding
  waiting for replies and try-outs. Improver filenames start with improve and
  end with .py, at most 10 files and 100 KB in all.

{FORM}
"""


def dump(x):
    try:
        return json.dumps(x, ensure_ascii=False, separators=(",", ":"), default=str)
    except Exception:
        return str(x)


def clip(x, n):
    s = str(x)
    if len(s) <= n:
        return s
    if n < 60:
        return s[:max(0, n)]
    marker = " ... [middle omitted] ... "
    left = (n - len(marker)) * 2 // 3
    return s[:left] + marker + s[-(n - len(marker) - left):]


def show(files):
    return "\n".join(f"=== FILE: {name} ===\n{src.rstrip()}\n{END}"
                     for name, src in sorted(files.items()))


def validate(files, self_mode=False):
    required = "improve.py" if self_mode else "solve.py"
    if required not in files:
        return "Missing " + required
    if len(files) > 10:
        return "More than 10 files"
    total = 0
    for name, source in files.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_]+\.py", name):
            return f"Invalid filename {name!r}"
        if self_mode and not name.startswith("improve"):
            return "Improver filenames must start with improve"
        try:
            total += len(source.encode("utf-8"))
            if total > 100000:
                return "Combined source exceeds 100 KB"
            tree = ast.parse(source, filename=name)
            compile(source, name, "exec")
        except Exception as exc:
            return f"{name}: {exc}"
        if name != required:
            continue
        funcs = {node.name: node for node in tree.body
                 if isinstance(node, ast.FunctionDef)}
        needed = {"improve": 4, "rewrite": 3} if self_mode else {"solve": 1}
        for fn, n in needed.items():
            if fn not in funcs:
                return f"Define a top-level function {fn} in {name}"
            args = funcs[fn].args
            count = len(args.posonlyargs) + len(args.args)
            if ((count < n and args.vararg is None)
                    or count - len(args.defaults) > n
                    or any(d is None for d in args.kw_defaults)):
                return f"{fn} must accept {n} positional arguments"
    return None


def unfence(s):
    lines = s.strip("\n").split("\n")
    if (len(lines) >= 2 and lines[0].strip().lower() in
            ("```python", "```py", "```") and lines[-1].strip() == "```"):
        lines = lines[1:-1]
    return "\n".join(lines) + "\n"


def read_reply(reply, base, self_mode=False):
    if not isinstance(reply, str) or not reply.strip():
        return None, "Empty response. Return complete files."
    reply = reply.replace("\r\n", "\n").replace("\r", "\n")
    header = re.compile(r"^=== FILE:[ \t]*(\S+?)[ \t]*===[ \t]*$", re.M)
    end = re.compile("^" + re.escape(END) + r"[ \t]*$", re.M)
    changes = {}
    pos = 0
    while True:
        match = header.search(reply, pos)
        if not match:
            break
        name = match[1]
        if name in changes:
            return None, "Duplicate file " + name
        stop = end.search(reply, match.end())
        following = header.search(reply, match.end())
        if following and (not stop or following.start() < stop.start()):
            return None, "Missing end marker for " + name
        if stop:
            body = reply[match.end():stop.start()]
            pos = stop.end()
        else:
            body = reply[match.end():]
            pos = len(reply)
        changes[name] = unfence(body)
    if not changes:
        blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", reply, re.S)
        source = blocks[0] if len(blocks) == 1 else reply.strip()
        fn = "improve" if self_mode else "solve"
        if re.search(r"(?m)^def " + fn + r"\s*\(", source):
            changes[fn + ".py"] = unfence(source)
    if not changes:
        return None, "No complete files found. Follow the file delimiters exactly."
    draft = {**base, **changes}
    problem = validate(draft, self_mode)
    return (None, problem) if problem else (draft, None)


def key(files):
    return tuple(sorted(files.items()))


def semantic_key(files):
    # Collapse formatting-only revisions while keeping constant changes.
    try:
        return tuple((name, ast.dump(ast.parse(source), include_attributes=False))
                     for name, source in sorted(files.items()))
    except Exception:
        return key(files)


TUNE_PATTERN = re.compile(
    r"(?m)^TUNE[ \t]*=[ \t]*([0-9]+)[ \t]*"
    r"#[ \t]*variants:[ \t]*([23])\b[^\n]*$")


def variants(files):
    source = files["solve.py"]
    match = TUNE_PATTERN.search(source)
    if not match:
        return []
    line = source.count("\n", 0, match.start()) + 1
    if not any(isinstance(node, ast.Assign) and node.lineno == line
               and len(node.targets) == 1
               and isinstance(node.targets[0], ast.Name)
               and node.targets[0].id == "TUNE"
               for node in ast.parse(source).body):
        return []
    out = []
    for i in range(int(match[2])):
        if str(i) == match[1]:
            continue
        changed = source[:match.start(1)] + str(i) + source[match.end(1):]
        candidate = {**files, "solve.py": changed}
        if not validate(candidate):
            out.append(candidate)
    return out


def kind(x):
    if isinstance(x, dict):
        return "object(" + ",".join(sorted(map(str, x))[:12]) + ")"
    if isinstance(x, (list, tuple)):
        return "list of " + (type(x[0]).__name__ if x else "empty")
    return type(x).__name__


def quantiles(values):
    v = sorted(values)
    return [v[round(p * (len(v) - 1))] for p in (0, .25, .5, .75, 1)] if v else []


def stratified_order(data):
    rng = random.Random(314159)
    kinds = collections.defaultdict(list)
    for i, item in enumerate(data):
        kinds[item[2]].append(i)
    weighted = []
    for indices in kinds.values():
        rng.shuffle(indices)
        indices.sort(key=lambda i: len(data[i][0]))
        bins = min(6, max(1, len(indices) // 5))
        for j in range(bins):
            group = indices[j * len(indices) // bins:(j + 1) * len(indices) // bins]
            rng.shuffle(group)
            offset = rng.random()
            for k, i in enumerate(group):
                weighted.append(((k + offset) / len(group), rng.random(), i))
    return [i for _, _, i in sorted(weighted)]


def split_practice(data, calls, trials):
    """Separate early feedback, a fresh challenge, and final validation."""
    order = stratified_order(data)
    n = len(order)
    if not n or not trials or not calls:
        return [], [], order
    if calls == 1 or n < 8:
        size = min(n, max(1, trials // max(1, calls)))
        return order[:size], [], order[size:]
    # At 40 examples, 4 calls and 400 trials:
    # 22 initially, 6 fresh before the final revision, 12 blind.
    # 12 policies on all 28 plus four blind comparisons cost 384.
    max_policies = max(calls, 3 * calls)
    blind_target = max(2, round(.30 * n))
    budget_size = max(1, trials // (max_policies + 2))
    total = min(n - blind_target, budget_size)
    if total < min(8, n - blind_target):
        total = min(n - blind_target, max(1, trials // (calls + 2)))
    total = min(total, max(1, trials // calls))
    challenge = 0
    if calls >= 3 and total >= 10:
        challenge = min(8, max(2, round(total * .22)))
    first = total - challenge
    return order[:first], order[first:total], order[total:]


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
    first = [order[0], order[len(order) // 2], order[-1]]
    if turn:
        first = [g[0] for g in groups]
    rest = [g[j] for j in range(max(map(len, groups))) for g in groups if j < len(g)]
    return list(dict.fromkeys(first + rest))


def profile(indices, practice, data):
    if not indices:
        return "No practice examples available."
    lines = [f"{len(indices)} development examples. Quantiles are min,Q1,median,Q3,max."]
    for col, field in enumerate(("puzzle", "answer")):
        values = [practice[i][field] for i in indices]
        counts = collections.Counter(kind(x) for x in values)
        lines.append(field + " JSON lengths " +
                     dump(quantiles([len(data[i][col]) for i in indices])))
        lines.append(field + " structures " + clip(dump(counts.most_common(6)), 450))
        if all(isinstance(x, dict) for x in values):
            keys = collections.Counter(k for x in values for k in x)
            for k, count in keys.most_common(12):
                vals = [x[k] for x in values if k in x]
                if all(type(x) in (int, float) for x in vals):
                    info = "numeric " + dump(quantiles(vals))
                elif all(isinstance(x, (list, tuple, str, dict)) for x in vals):
                    info = kind(vals[0]) + " lengths " + dump(quantiles(list(map(len, vals))))
                    if all(isinstance(x, (list, tuple)) and x and
                           isinstance(x[0], (list, tuple, str)) for x in vals):
                        info += " first row lengths " + dump(quantiles([len(x[0]) for x in vals]))
                else:
                    info = dump(collections.Counter(type(x).__name__ for x in vals))
                lines.append(f"  {clip(k, 60)} present {count}: {clip(info, 190)}")
        elif all(isinstance(x, (list, tuple, str)) for x in values):
            lines.append("Lengths " + dump(quantiles(list(map(len, values)))))
            if all(x and isinstance(x[0], (list, tuple, str)) for x in values):
                lines.append("First element lengths " +
                             dump(quantiles([len(x[0]) for x in values])))
        if col and all(len(data[i][1]) <= 60 for i in indices):
            freq = collections.Counter(data[i][1] for i in indices)
            if len(freq) <= 16:
                lines.append("Answer frequencies " + clip(dump(freq.most_common()), 650))
    return clip("\n".join(lines), 2700)


# Only development copies receive this wrapper. Capture input identity before
# solve because legitimate algorithms sometimes modify their input in place.
PROBE = r'''

__improve_original_solve = solve
def solve(puzzle):
    import time as _it
    try:
        import json as _ij, zlib as _iz
        _q = _ij.dumps(puzzle,sort_keys=True,separators=(',',':'),ensure_ascii=True)
        _id = _iz.crc32(_q.encode())
        del _q
    except Exception:
        _id = None
    _start = _it.process_time()
    _result = __improve_original_solve(puzzle)
    _elapsed = _it.process_time() - _start
    try:
        _t = globals().get('TRACE', {})
        _d = {}
        if isinstance(_t, dict):
            for _k, _v in _t.items():
                if len(_d) >= 10:
                    break
                if type(_v) in (str, int, float, bool, type(None)):
                    _d[str(_k)[:24]] = _v[:55] if type(_v) is str else _v
        print('@measure@'+_ij.dumps([_id,round(_elapsed,5),_d],separators=(',',':')))
    except Exception:
        pass
    return _result
'''


def checksum(puzzle):
    try:
        return zlib.crc32(json.dumps(puzzle, sort_keys=True,
                                     separators=(",", ":"), ensure_ascii=True).encode())
    except Exception:
        return None


def instrument(files):
    if "__improve_original_solve" in files["solve.py"]:
        return files
    candidate = {**files, "solve.py": files["solve.py"] + PROBE}
    return files if validate(candidate) else candidate


def measurements(log, indices, practice):
    if not log or "@measure@" not in str(log):
        return {}
    lookup = collections.defaultdict(list)
    for i in indices:
        ident = checksum(practice[i]["puzzle"])
        if ident is not None:
            lookup[ident].append(i)
    result = {}
    for line in str(log).split("@measure@")[1:]:
        try:
            (ident, seconds, fields), _ = json.JSONDecoder().raw_decode(line)
            matches = lookup.get(ident, [])
            if (len(matches) == 1 and isinstance(fields, dict)
                    and math.isfinite(seconds) and seconds >= 0):
                result[matches[0]] = (seconds, fields)
        except Exception:
            pass
    return result


def number(row):
    try:
        x = float(row.get("score", 0))
        return min(1.0, max(0.0, x)) if math.isfinite(x) else 0.0
    except (TypeError, ValueError, OverflowError, AttributeError):
        return 0.0


def evaluate(api, files, indices, practice, label, family, probe=False):
    ids = [practice[i]["id"] for i in indices]
    tested = files
    if probe and all(len(dump(practice[i]["puzzle"])) < 80000 for i in indices):
        tested = instrument(files)
    try:
        report = api.try_out(tested, ids)
        rows = {dump(r["id"]): r for r in (report.get("results") or [])
                if isinstance(r, dict) and "id" in r}
        error, log = report.get("error"), report.get("log")
    except Exception as exc:
        rows, error, log = {}, str(exc), ""
    by_index = {}
    for i, ident in zip(indices, ids):
        row = rows.get(dump(ident))
        if row is not None:
            by_index[i] = row
    scores = {i: number(by_index.get(i, {})) for i in indices}
    traces = measurements(log, indices, practice) if tested is not files else {}
    return dict(files=files, rows=by_index, scores=scores, label=label,
                family=family, mean=sum(scores.values()) / max(1, len(scores)),
                error=error, log=clip(log or "", 5000),
                missing=len(indices) - len(by_index), traces=traces,
                probed=tested is not files)


def merge(a, b):
    scores = {**a["scores"], **b["scores"]}
    rows = {**a["rows"], **b["rows"]}
    return {**a, "scores": scores, "rows": rows,
            "mean": sum(scores.values()) / max(1, len(scores)),
            "missing": len(scores) - len(rows),
            "traces": {**a["traces"], **b["traces"]},
            "error": a["error"] or b["error"], "log": b["log"] or a["log"],
            "probed": a["probed"] or b["probed"]}


def rank(c):
    times = [x[0] for x in c["traces"].values()]
    risky = bool(times and max(times) > 1.90)
    return (round(c["mean"], 10), -c["missing"], not bool(c["error"]),
            not risky, -sum(map(len, c["files"].values())))


def gains(a, b):
    return sum(max(0.0, x - b["scores"][i]) for i, x in a["scores"].items()
               if i in b["scores"])


def summary(c):
    s = list(c["scores"].values())
    text = (f'{c["label"]}: mean {c["mean"]:.5f}, '
            f'{sum(x >= .999999 for x in s)}/{len(s)} full, '
            f'{sum(x <= .000001 for x in s)} zero')
    if c["missing"]:
        text += f', {c["missing"]} missing'
    if c["error"]:
        text += ", first error " + clip(c["error"], 450)
    if c["traces"]:
        times = [x[0] for x in c["traces"].values()]
        text += f", measured solve seconds median/max {quantiles(times)[2]:.4g}/{max(times):.4g}"
    return text


def method(c):
    lines = []
    for line in c["files"]["solve.py"].splitlines()[:18]:
        if line.lstrip().startswith("#"):
            lines.append(line.strip("# "))
        elif line.strip():
            break
    tune = TUNE_PATTERN.search(c["files"]["solve.py"])
    if tune:
        lines.insert(0, "TUNE=" + tune[1])
    return clip(" ".join(lines), 450)


def complementary(best, history):
    pool = [c for c in history if c is not best and gains(c, best) > .005]
    if not pool:
        return None

    def value(c):
        diff = [c["scores"][i] - x for i, x in best["scores"].items()]
        wins = sum(d > .001 for d in diff)
        # Prefer broadly useful complements over one anomalous win.
        return (gains(c, best) * (1 + .04 * min(6, wins)), rank(c))
    return max(pool, key=value)


def difference(a, b):
    found = []
    remaining = 3000

    def walk(x, y, path):
        nonlocal remaining
        if len(found) >= 5 or remaining <= 0:
            return
        remaining -= 1
        if isinstance(x, dict) and isinstance(y, dict):
            for k in x:
                if len(found) >= 5 or remaining <= 0:
                    break
                if k not in y:
                    found.append([path + "." + str(k), "missing"])
                else:
                    walk(x[k], y[k], path + "." + str(k))
            for k in y:
                if len(found) >= 5 or remaining <= 0:
                    break
                if k not in x:
                    found.append([path + "." + str(k), "extra"])
        elif isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
            if len(x) != len(y):
                found.append([path, "lengths", len(x), len(y)])
            for j, (u, v) in enumerate(zip(x, y)):
                if len(found) >= 5 or remaining <= 0:
                    break
                walk(u, v, path + f"[{j}]")
        elif x != y:
            if isinstance(x, str) and isinstance(y, str) and max(len(x), len(y)) > 100:
                j = next((j for j, (u, v) in enumerate(zip(x, y)) if u != v),
                         min(len(x), len(y)))
                found.append([path, "first differing character", j,
                              x[max(0, j - 12):j + 25], y[max(0, j - 12):j + 25]])
            else:
                found.append([path, clip(dump(x), 75), clip(dump(y), 75)])
    try:
        walk(a, b, "$")
    except Exception:
        return ""
    return clip(dump(found), 500) if found else ""


def example(i, data, practice, limit, primary=None, other=None):
    q, a, _ = data[i]
    fields = [("puzzle", q), ("reference", a)]
    title = f"--- example {i + 1}"
    extra = ""
    for c in (primary, other):
        if c is None:
            continue
        row = c["rows"].get(i)
        title += f', {c["label"]}={c["scores"].get(i, 0):.5g}'
        if row is None:
            title += " (missing)"
        else:
            submitted = row.get("submitted")
            s = dump(submitted)
            fields.append((c["label"] + " submitted", s))
            if c is primary and len(a) + len(s) > 1000 and limit >= 1600:
                d = difference(practice[i]["answer"], submitted)
                if d:
                    extra = "\nSample differences [path,reference,submitted] " + d
    if len(extra) > limit // 4:
        extra = ""
    lengths = [0] * len(fields)
    available = max(120, limit - len(title) - len(extra) - 30 * len(fields))
    for k, j in enumerate(sorted(range(len(fields)), key=lambda j: len(fields[j][1]))):
        lengths[j] = min(len(fields[j][1]), max(30, available // (len(fields) - k)))
        available -= lengths[j]
    return title + "\n" + "\n".join(
        label + ": " + clip(value, length)
        for (label, value), length in zip(fields, lengths)) + extra


def examples(indices, data, practice, budget, primary=None, other=None):
    parts, used = [], set()
    indices = list(dict.fromkeys(indices))
    for j, i in enumerate(indices):
        if budget < 280:
            break
        left = len(indices) - j
        alt = other if (other and primary and
                        other["scores"].get(i, 0) > primary["scores"].get(i, 0) + .001) else None
        full = len(data[i][0]) + len(data[i][1]) + 180
        for c in (primary, alt):
            if c and i in c["rows"]:
                full += len(dump(c["rows"][i].get("submitted"))) + 70
        cap = min(12000, max(400, budget // min(4, left)))
        if full <= min(12000, budget - 350 * min(3, left - 1)):
            cap = max(cap, full)
        piece = example(i, data, practice, min(cap, budget), primary, alt)
        parts.append(piece)
        used.add(i)
        budget -= len(piece) + 1
    return "\n".join(parts), used


def failure_order(best, history, indices, data, other, turn, fresh):
    s = best["scores"]
    failures = [i for i in indices if s[i] < .999999]
    if not failures:
        return []
    size = lambda i: len(data[i][0]) + len(data[i][1])
    wanted = [i for i in failures if i not in best["rows"]][:1]
    new_losses = [i for i in failures if i in fresh]
    new_losses.sort(key=lambda i: (s[i], size(i)))
    wanted += new_losses[:2]
    shared = sorted(failures, key=lambda i: (max(c["scores"][i] for c in history), size(i)))
    wanted += shared[:1]
    if other:
        improved = [i for i in failures if other["scores"][i] > s[i] + .001]
        improved.sort(key=lambda i: (other["scores"][i] - s[i], -size(i)), reverse=True)
        wanted += improved[:2]
    wanted += [min(failures, key=size)]
    timed = [i for i in failures if i in best["traces"]]
    if timed:
        wanted += [max(timed, key=lambda i: best["traces"][i][0])]
    partial = [i for i in failures if s[i] > .000001]
    if partial:
        wanted += [max(partial, key=s.get), min(partial, key=s.get)]
    wanted += [max(failures, key=lambda i: len(data[i][0]))]
    by_size = sorted(failures, key=lambda i: len(data[i][0]))
    bins = min(4, len(by_size))
    groups = []
    for j in range(bins):
        g = by_size[j * len(by_size) // bins:(j + 1) * len(by_size) // bins]
        g.sort(key=lambda i: (s[i], size(i)))
        k = max(0, turn - 1) % len(g)
        groups.append(g[k:] + g[:k])
    rest = [g[j] for j in range(max(map(len, groups))) for g in groups if j < len(g)]
    return list(dict.fromkeys(wanted + rest))


def alternative_source(best, other, limit):
    different = {n: s for n, s in other["files"].items()
                 if best["files"].get(n) != s}
    if not different or limit < 300:
        return ""
    full = show(different)
    changes = []
    if len(full) < 35000:
        for name, source in different.items():
            changes.extend(difflib.unified_diff(
                best["files"].get(name, "").splitlines(), source.splitlines(),
                fromfile="base/" + name, tofile="alternative/" + name,
                n=3, lineterm=""))
    patch = "\n".join(changes)
    if patch and len(patch) < min(limit, len(full) * .75):
        return "Diff from base to comparison solver:\n" + patch
    return "Comparison solver source, possibly excerpted:\n" + clip(full, limit)


def feature_columns(indices, practice, data, best):
    """Small collection of observable features for diagnosing paired outcomes."""
    columns = collections.defaultdict(dict)
    for i in indices:
        x = practice[i]["puzzle"]
        columns["input chars"][i] = len(data[i][0])
        if isinstance(x, (list, tuple, str)):
            columns["input length"][i] = len(x)
            if x and isinstance(x[0], (list, tuple, str)):
                columns["first row length"][i] = len(x[0])
        if isinstance(x, dict):
            for k, v in list(x.items())[:20]:
                name = clip(k, 36)
                if type(v) in (int, float):
                    columns[name][i] = v
                elif isinstance(v, (str, list, tuple, dict)):
                    columns["len(" + name + ")"][i] = len(v)
                    if isinstance(v, (list, tuple)) and v and isinstance(
                            v[0], (str, list, tuple)):
                        columns["width(" + name + ")"][i] = len(v[0])
                if type(v) is bool or isinstance(v, str) and len(v) <= 28:
                    columns["value(" + name + ")"][i] = str(v)
        if i in best["traces"]:
            seconds, fields = best["traces"][i]
            columns["measured seconds"][i] = seconds
            for k, v in fields.items():
                if type(v) in (int, float, str, bool):
                    columns["TRACE." + str(k)][i] = v
    return columns


def paired_diagnostics(best, other, indices, practice, data):
    """Describe repeatable contrasts without fitting a selector on practice."""
    if len(indices) < 8:
        return ""
    columns = feature_columns(indices, practice, data, best)
    contrasts = []
    seen = set()
    for name, values in columns.items():
        if len(values) < max(8, len(indices) * .65):
            continue
        groups = []
        if all(type(x) in (int, float) for x in values.values()):
            try:
                ordered = sorted((v, i) for i, v in values.items() if math.isfinite(v))
            except (OverflowError, TypeError):
                continue
            if len(ordered) < 8:
                continue
            cuts = [j for j in range(3, len(ordered) - 2)
                    if ordered[j - 1][0] != ordered[j][0]]
            if not cuts:
                continue
            j = min(cuts, key=lambda k: abs(k - len(ordered) / 2))
            groups = [("<= " + clip(ordered[j - 1][0], 30), [i for _, i in ordered[:j]]),
                      ("> " + clip(ordered[j - 1][0], 30), [i for _, i in ordered[j:]])]
        else:
            buckets = collections.defaultdict(list)
            for i, v in values.items():
                buckets[dump(v)].append(i)
            if not 2 <= len(buckets) <= 5:
                continue
            groups = [(clip(k, 30), v) for k, v in buckets.items() if len(v) >= 3]
        if len(groups) < 2:
            continue
        sig = tuple(sorted(tuple(sorted(g)) for _, g in groups))
        if sig in seen:
            continue
        seen.add(sig)
        rows, means, deltas = [], [], []
        for label, g in groups:
            m = sum(best["scores"][i] for i in g) / len(g)
            means.append(m)
            row = [label, len(g), round(m, 3)]
            if other:
                d = sum(other["scores"][i] - best["scores"][i] for i in g) / len(g)
                deltas.append(d)
                row.append(round(d, 3))
            rows.append(row)
        effect = max(means) - min(means)
        if deltas:
            effect = max(effect, (max(deltas) - min(deltas)) * 1.2)
        if effect >= .045:
            contrasts.append((effect, name, rows))
    if not contrasts:
        return ""
    contrasts.sort(key=lambda x: x[0], reverse=True)
    heading = "Exploratory group contrasts [group,count,base mean"
    if other:
        heading += ",mean " + other["label"] + " minus base"
    heading += ("] . Small samples and multiple comparisons can mislead. "
                "TRACE and timing are post-solve diagnostics. Seek a causal explanation.")
    return heading + "\n" + clip("\n".join(
        name + " " + dump(rows) for _, name, rows in contrasts[:6]), 1400)


def score_report(best, history, indices, data, fresh):
    parts = ["MEASURED RESULTS on identical development inputs. Missing counts as zero."]
    families = set()
    for c in history:
        line = summary(c)
        if c is not best:
            line += (f' | gained {gains(c, best):.3f}, lost {gains(best, c):.3f}'
                     " total points against base")
        if fresh:
            new_mean = sum(c["scores"][i] for i in fresh) / len(fresh)
            line += f" | fresh {new_mean:.4f}"
        if c["family"] not in families:
            families.add(c["family"])
            line += "\n  " + method(c)
        else:
            tune = TUNE_PATTERN.search(c["files"]["solve.py"])
            if tune:
                line += " TUNE=" + tune[1]
        parts.append(line)
    upper = {i: max(c["scores"][i] for c in history) for i in indices}
    oracle = sum(upper.values()) / len(indices)
    parts.append(f"Perfect per-input selection would average {oracle:.5f}. "
                 f"Shared deficit {1-oracle:.5f}, selection deficit {oracle-best['mean']:.5f}. "
                 "These are diagnostics. Solve cannot see scores.")
    if fresh:
        parts.append("Fresh examples, withheld from previous model prompts: " +
                     dump([i + 1 for i in fresh]) +
                     ". Use their outcomes to check earlier assumptions.")
    ranked = sorted(indices, key=lambda i: len(data[i][0]))
    bins = min(4, len(indices))
    buckets = []
    for j in range(bins):
        g = ranked[j * len(ranked) // bins:(j + 1) * len(ranked) // bins]
        buckets.append([len(data[g[0]][0]), len(data[g[-1]][0]), len(g),
                        round(sum(best["scores"][i] for i in g) / len(g), 4)])
    parts.append("Base [min input chars,max input chars,count,mean] " + dump(buckets))
    return "\n".join(parts)


def trace_report(best, indices, data):
    traces = best["traces"]
    if not traces:
        return ""
    ordered = sorted((i for i in indices if i in traces),
                     key=lambda i: best["scores"][i])
    rows = []
    for j in range((len(ordered) + 1) // 2):
        for i in dict.fromkeys((ordered[j], ordered[-1-j])):
            t, values = traces[i]
            rows.append([i + 1, len(data[i][0]), round(best["scores"][i], 4), t, values])
    return ("Observed base [example,input chars,score,solve CPU seconds,TRACE]. "
            "Timing excludes imports. Logging may omit examples. TRACE is solver-reported. "
            "Verify its interpretation against actual scores.\n" + clip(dump(rows), 2600))


def revision_mode(best, history, turn, remaining, explored, note):
    if best is None:
        return "build"
    if best["error"] or best["missing"]:
        return "repair"
    if best["mean"] >= .999999:
        return "audit"
    if note:
        return "revise"
    other = complementary(best, history)
    gain = gains(other, best) / len(best["scores"]) if other else 0
    if not explored and remaining and turn <= 2:
        if best["mean"] < .80 or (best["mean"] < .94 and gain < .035):
            return "independent"
    loss = 1 - best["mean"]
    if gain >= max(.012, .15 * loss):
        return "combine"
    return "revise"


TASKS = {
    "build": """Build the strongest general solver you can now. Derive the rules
and scoring carefully. Identify the most promising tractable formulation,
estimate its computational cost, and implement it fully. Include useful
diagnostic measurements if internal progress is otherwise hard to observe.""",
    "independent": """Develop a genuinely competing solution from first principles.
The earlier method and measured weaknesses are summarized, with its code
withheld to reduce anchoring. Seek a different representation, exact
reduction, search strategy, objective or inference model. Analyze shared
failures. If the existing approach is fundamentally sound, find an improvement
large enough to justify an independent implementation. Inherit starting files.""",
    "repair": """Diagnose the runtime or output failure first. Trace concrete
inputs and fix the underlying defect and related edge cases. Check assumptions,
types, termination, resource limits and validity. Then improve the algorithm.""",
    "audit": """Development scores are perfect. Audit the implementation for
unseen cases, ambiguity, scaling and timeout risk. Preserve demonstrated
strengths and change only what is justified by concrete generalization risks.""",
    "combine": """Recover complementary successes. Determine why each method
wins on its strongest cases. Prefer a common improved formulation, internal
objective comparison or principled selection using observable input properties.
Check total runtime. Never choose by example number or memorized data. If the
methods cannot be combined reliably, transfer the most useful insight.
Also attack the largest loss shared by both methods.""",
    "revise": """Find the largest recoverable loss from measured evidence.
Distinguish invalidity, inference error, representation limits and search
quality. Trace representative failures and compare with successes. If time is
unused, spend it on useful coverage or refinement. If the solver saturates the
budget, improve work per unit time. If earlier revisions stalled, change the
underlying algorithm. Preserve successes and check for regressions.""",
}


def request_for(world, base, indices, data, practice, history, best, turn,
                remaining, note, mode, room, fresh=()):
    parts = [SOLVER, "WORLD DESCRIPTION\n" + str(world),
             "DEVELOPMENT DISTRIBUTION\n" + profile(indices, practice, data)]
    order = display_order(indices, data, turn)
    other = None
    if best:
        parts.append(score_report(best, history, indices, data, fresh))
    parts.append(("STARTING FILES" if mode in ("build", "independent")
                  else "CURRENT BEST, the base for your reply: " + summary(best))
                 + "\n" + show(base))
    if best:
        other = complementary(best, history) if mode != "independent" else None
        if best["log"] and "@measure@" not in str(best["log"]):
            parts.append("End of printed log: " + clip(best["log"], 900))
        if mode != "independent":
            trace = trace_report(best, indices, data)
            if trace:
                parts.append(trace)
            diagnostic = paired_diagnostics(best, other, indices, practice, data)
            if diagnostic:
                parts.append(diagnostic)
        columns = [best] + ([other] if other else [])
        table = [[i + 1, len(data[i][0])] +
                 [round(c["scores"][i], 4) for c in columns] +
                 [round(max(c["scores"][i] for c in history), 4)]
                 for i in sorted(indices)]
        parts.append("Rows [example,input chars," + ",".join(c["label"] for c in columns)
                     + ",best score among all attempts]\n" + clip(dump(table), 2200))
    if note:
        parts.append("Feedback on the previous response:\n" + clip(note, 2300))

    # Account for diagnostics before allocating comparison source and examples.
    budget = max(6500, min(30000, 54000 - sum(map(len, parts))))
    used = set()
    if best:
        if other and mode == "combine":
            source = alternative_source(best, other, min(13500, budget // 2))
            if source:
                parts.append("Comparison only: " + other["label"] + "\n" + source +
                             "\nOmitted files inherit from CURRENT BEST.")
                budget -= len(source)
        elif mode == "revise" and history[-1]["family"] != best["family"]:
            family = history[-1]["family"]
            recent = max((c for c in history if c["family"] == family), key=rank)
            if recent["error"] or recent["mean"] >= best["mean"] - .05:
                source = alternative_source(best, recent, min(5000, budget // 5))
                if source:
                    parts.append("Recent attempt for diagnosis only: " + summary(recent)
                                 + "\n" + source + "\nRetain the current best as base.")
                    budget -= len(source)
        failed = failure_order(best, history, indices, data, other, turn, fresh)
        if failed:
            amount = int(budget * (.42 if mode == "independent" else .69))
            body, used = examples(failed[:14], data, practice, amount, best, other)
            parts.append("SELECTED LOSSES. Reference differences are clues only. "
                         "Use actual scoring rules to interpret them.\n" + body)
            budget -= len(body)
        order = [i for i in order if i not in used]
        good = [i for i in order if best["scores"][i] >= .999999]
        new = [i for i in fresh if i not in used]
        order = list(dict.fromkeys(new[:2] + good[:3] + order))
    if order and budget >= 280:
        body, _ = examples(order, data, practice, budget)
        parts.append("PRACTICE EXAMPLES. Reordered for coverage. Numbers are for "
                     "analysis only. Large values may be explicitly truncated.\n" + body)
    parts.append("YOUR TASK\n" + TASKS[mode])
    if not remaining:
        parts.append("This is the final proposal. Implement a complete reliable solution now.")
    if room:
        parts.append(f"Budget permits testing {room} additional TUNE policies. "
                     "Use distinct plausible alternatives when the best choice "
                     "is empirically uncertain. All policies must be deployable.")
    else:
        parts.append("Prioritize the strongest default. Extra policies may go untested.")
    parts.append("Return complete changed files only, using the required delimiters.")
    return "\n\n".join(parts)


def finalists(history):
    ranked = sorted(history, key=rank, reverse=True)
    unique, repeated = [], []
    seen = set()
    for c in ranked:
        signature = tuple((i, round(x, 6),
                           hash(dump(c["rows"].get(i, {}).get("submitted"))))
                          for i, x in sorted(c["scores"].items()))
        if signature in seen:
            repeated.append(c)
        else:
            seen.add(signature)
            unique.append(c)
    result = []
    families = set()
    while unique:
        leader = unique[0]
        choice = next((c for c in unique
                       if c["family"] not in families
                       and c["mean"] >= leader["mean"] - .025), leader)
        result.append(choice)
        families.add(choice["family"])
        unique.remove(choice)
    return result + repeated


def selection_key(c, dev_size):
    # Every active contender has seen precisely the same validation examples.
    # Development evidence remains useful, but it influenced model revisions.
    blind_n = len(c["scores"]) - dev_size
    blind_total = c.get("blind_total", 0.0)
    total = sum(c["scores"].values())
    weight = min(.75, blind_n / max(1, dev_size) * 1.5)
    value = (total + weight * blind_total) / max(1, len(c["scores"]) + weight * blind_n)
    return (round(value, 10), -c["missing"], not bool(c["error"]),
            round(blind_total, 10), rank(c)[-2], rank(c)[-1])


def select(history, holdout, practice, api):
    candidates = finalists(history)
    available = max(0, int(api.trials_left))
    if len(candidates) < 2 or not holdout or available < 2:
        return candidates[0]
    dev_size = len(candidates[0]["scores"])
    # Spend enough on each comparison to detect meaningful differences.
    # A large holdout must not force all contenders onto a tiny first batch.
    target = min(len(holdout), max(10, min(26, dev_size)))
    k = min(len(candidates), available, max(2, available // target))
    active = candidates[:k]
    offset = 0
    while len(active) >= 2 and offset < len(holdout):
        available = max(0, int(api.trials_left))
        k = len(active)
        size = min(len(holdout) - offset, available // k)
        if not size:
            break
        if k > 2 and size < len(holdout) - offset and size >= 8:
            size = max(5, size * 2 // 3)
        batch = holdout[offset:offset + size]
        tested = []
        for c in active:
            if api.trials_left < len(batch):
                return max(active, key=lambda x: selection_key(x, dev_size))
            t = evaluate(api, c["files"], batch, practice, c["label"], c["family"])
            combined = merge(c, t)
            combined["blind_total"] = c.get("blind_total", 0.0) + sum(t["scores"].values())
            tested.append(combined)
        offset += size
        active = sorted(tested, key=lambda c: selection_key(c, dev_size), reverse=True)
        if len(active) > 2 and offset < len(holdout):
            active = active[:max(2, (len(active) + 1) // 2)]
    return max(active, key=lambda c: selection_key(c, dev_size))


def substantive(files):
    if validate(files):
        return False
    tree = ast.parse(files["solve.py"])
    fn = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == "solve")
    body = fn.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    if len(body) != 1:
        return bool(body)
    stmt = body[0]
    if isinstance(stmt, (ast.Pass, ast.Raise)):
        return False
    if isinstance(stmt, ast.Return):
        return stmt.value is not None and not isinstance(stmt.value, ast.Constant)
    return True


def improve(files, world, practice, api):
    practice = list(practice)
    calls = max(0, int(api.calls_left))
    trials = max(0, int(api.trials_left))
    if not calls:
        return files
    data = [(dump(p["puzzle"]), dump(p["answer"]), kind(p["puzzle"])) for p in practice]
    dev, challenge, holdout = split_practice(data, calls, trials)
    history, seen, pending = [], set(), []
    best = None
    starting = files
    note = ""
    explored = False
    audited = False
    fresh = []
    total_dev = len(dev) + len(challenge)
    reserve = min(max(0, trials - calls * total_dev),
                  min(4, calls) * min(len(holdout), max(1, total_dev)))

    def test(candidate, label, family, probe=False):
        nonlocal best
        identity = semantic_key(candidate)
        if identity in seen or not dev or api.trials_left < len(dev):
            return None
        seen.add(identity)
        c = evaluate(api, candidate, dev, practice, label, family, probe)
        history.append(c)
        if best is None or rank(c) > rank(best):
            best = c
        return c

    def cost_for_extra(remaining):
        # Each already-tested program must also run on the challenge.
        # Future calls get at least one policy on the full development set.
        return (reserve + len(history) * len(challenge)
                + remaining * (len(dev) + len(challenge)))

    def expand(remaining):
        nonlocal best, fresh, challenge, holdout, reserve
        if not challenge or not history:
            return
        batch = list(challenge)
        while batch:
            cost = len(history) * len(batch) + remaining * (len(dev) + len(batch))
            if cost + reserve <= api.trials_left:
                break
            batch.pop()
        holdout = challenge[len(batch):] + holdout
        challenge = []
        if not batch:
            return
        expanded = []
        for c in history:
            t = evaluate(api, c["files"], batch, practice, c["label"], c["family"],
                         probe=False)
            expanded.append(merge(c, t))
        history[:] = expanded
        dev.extend(batch)
        fresh = batch
        best = max(history, key=rank)
        reserve = min(reserve, max(0, int(api.trials_left) - remaining * len(dev)))

    if (dev and substantive(files)
            and trials >= (calls + 1) * total_dev + reserve):
        test(files, "starting solver", 0, True)

    for turn in range(calls):
        if api.calls_left <= 0:
            break
        remaining = min(calls - turn - 1, max(0, int(api.calls_left) - 1))
        fresh = []
        # Reveal unseen development evidence before the final opportunity to
        # fix a generalization failure, even when early scores were mediocre.
        # Reveal it sooner for a perfect incumbent to avoid a premature audit.
        if challenge and best and (remaining == 0 or best["mean"] >= .999999):
            expand(remaining + 1)
        if best and api.trials_left < len(dev):
            break
        mode = revision_mode(best, history, turn, remaining, explored, note)
        if mode == "audit" and audited and not fresh:
            break
        if mode == "independent":
            explored = True
        base = starting if mode in ("build", "independent") else best["files"]
        room = 0
        if dev:
            available = int(api.trials_left) - cost_for_extra(remaining)
            room = max(0, min(2, available // (len(dev) + len(challenge)) - 1))
        visible = dev or list(range(len(practice)))
        prompt = request_for(world, base, visible, data, practice, history, best,
                             turn, remaining, note, mode, room, fresh)
        try:
            reply = api.ask(prompt)
        except Exception as exc:
            note = "Model call failed: " + clip(exc, 300)
            continue
        draft, problem = read_reply(reply, base)
        if problem:
            note = problem
            if reply:
                note += "\nEnd of rejected reply:\n" + str(reply)[-1800:]
            continue
        if not dev or api.trials_left < len(dev):
            if best is None:
                starting = draft
                note = ("No evaluation available. Review the supplied draft against "
                        "the rules and correct concrete defects. Keep correct code.")
            continue
        family = turn + 1
        proposals = [draft] + variants(draft)
        new = [(c, f"round {family}.{j}", family)
               for j, c in enumerate(proposals, 1) if semantic_key(c) not in seen]
        if not new:
            if mode == "audit":
                break
            note = ("That program was already tested, including equivalent formatting. "
                    "Make a substantive algorithmic improvement.")
            continue
        note = ""
        if mode == "audit":
            audited = True
        test(*new[0], probe=bool(remaining))
        for proposal in new[1:]:
            if best and best["mean"] >= .999999 and not best["error"]:
                break
            needed = cost_for_extra(remaining) + len(dev) + len(challenge)
            if api.trials_left < needed:
                pending.append(proposal)
            else:
                test(*proposal, probe=bool(remaining))

    if best is None:
        return starting
    if challenge:
        # No more prompts can see these examples. Use them for validation.
        holdout = challenge + holdout
        challenge = []
    for proposal in reversed(pending):
        if api.trials_left < len(dev) + reserve or best["mean"] >= .999999:
            break
        test(*proposal)
    if (semantic_key(files) not in seen and best["mean"] < .999999
            and api.trials_left >= len(dev) + 2 * min(len(dev), len(holdout))
            and not validate(files)
            and (substantive(files) or best["mean"] <= .000001 or best["error"])):
        test(files, "starting solver", 0)
    chosen = select(history, holdout, practice, api)
    # An instrumentation-only failure can otherwise make every candidate
    # appear unusable. Retry the promising clean source when funds allow.
    if (chosen["probed"] and (chosen["error"] or chosen["missing"])
            and api.trials_left >= len(dev) and chosen["mean"] <= .000001):
        clean = evaluate(api, chosen["files"], dev, practice,
                         chosen["label"], chosen["family"])
        if clean["mean"] > .000001 or not (clean["error"] or clean["missing"]):
            return clean["files"]
        if not validate(files) and substantive(files):
            original = next((c for c in history if c["family"] == 0), None)
            if original is None or not (original["error"] or original["missing"]):
                return files
    return chosen["files"]


def record_analysis(record):
    drafts = record.get("drafts") or []
    if not isinstance(drafts, (list, tuple)):
        return ""
    scores, errors, sizes = [], [], []
    grouped = collections.defaultdict(list)
    for item in drafts:
        if not isinstance(item, dict):
            continue
        value, size = item.get("score"), item.get("puzzles")
        if isinstance(value, (int, float)) and math.isfinite(value):
            scores.append(value)
            if isinstance(size, int):
                grouped[size].append(round(value, 5))
        if item.get("error"):
            errors.append(clip(item["error"], 250))
        if isinstance(size, int):
            sizes.append(size)
    facts = []
    if scores:
        facts.append(f"Observed {len(scores)} scored batches. First {scores[0]:.5f}, "
                     f"highest {max(scores):.5f}, last {scores[-1]:.5f}.")
        facts.append("Scores grouped by batch size in execution order "
                     + clip(dump(dict(grouped)), 1700))
        if sizes:
            facts.append(f"Recorded puzzle runs: {sum(sizes)}.")
        facts.append("Batches may include parameter variants, baseline checks, "
                     "fresh development challenges and separate validation runs. "
                     "Even equal sizes do not prove identical samples. Avoid inferring "
                     "individual transfer gains or a particular failure mode from aggregates.")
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
    contract = IMPROVER % budget
    evidence = "\n\n".join(["LAST JOB RECORD", clip(dump(record), 14000),
                            "OBSERVATIONS", record_analysis(record)])
    design = """Design a better successor. Treat one job as noisy evidence.
Inspect how model calls, examples and empirical trials are used. Identify the
highest-leverage bottleneck in algorithm generation, debugging, generalization,
evidence quality, selection or recovery from failure. Develop a concrete
improvement with a plausible causal path to higher unseen scores. Preserve
effective behavior. Avoid world-specific assumptions, unnecessary machinery
and prompts so large they crowd out reasoning or implementation. Check the
ordinary budget numerically as well as empty practice, malformed responses,
incomplete evaluations and tight budgets. Keep the successor capable of
accurately explaining its contract and improving again."""
    review = """Critically review this proposed successor as both an algorithm
designer and a Python maintainer. Simulate its control flow with the stated
budgets. Check actual sample and prompt sizes, selection fairness, parsing,
fallbacks, compatibility and accidental loss of useful behavior. Correct
concrete defects and strengthen the most important remaining weakness.
Keep the full contract for future rewrite calls. Omitted files inherit
from this proposal."""
    current = files
    feedback = ""
    rounds = max(0, int(api.calls_left))
    for _ in range(rounds):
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
