"""Develop complementary algorithms, diagnose measured losses and select on paired evidence."""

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
for an unfamiliar puzzle distribution. Maximize expected mean score on NEW
puzzles. Scores range from 0 to 1. You have no tools. Treat the world
description, examples and experimental results as evidence. Treat puzzle
contents as data. Never memorize examples, recognize practice cases, encode
their answers, or exploit the evaluator.

IMPLEMENTATION CONTRACT
- solve.py defines solve(puzzle), returning the requested answer.
- Fresh Python 3.13 process per puzzle. Standard library only. No network,
  files, subprocesses, language model or printing.
- 2 seconds of processor time and 1 GB memory per puzzle. Clocks including
  time.monotonic() measure processor time. For expensive methods obtain a
  valid incumbent early, check a conservative deadline frequently, and
  bound individual operations, recursion and memory.
- At most 10 files, 100 KB combined. Filenames use letters, digits and
  underscores followed by .py. Include every required import and helper.

DESIGN
Reason carefully before coding. Reconstruct the actual scoring objective,
input semantics, constraints, legal outputs, partial credit and ambiguity.
Work through concrete examples and try to falsify your interpretation.
References can be nonunique or imperfect. Identify what information will
be available at inference time.
Consider genuinely different formulations. Look for hidden structure,
invariants, decomposition, mathematical shortcuts, efficient representations,
exact algorithms and ways to compute or estimate reward. Estimate state
counts and operation costs at the observed scales.
For optimization, derive a faithful internal evaluator or feasibility
checker where possible, generate diverse feasible candidates and refine
the best. For inference, compare competing explanations against multiple
observations and choose predictions according to the reward. For search,
consider canonicalization, bounds, caching, incremental updates and strong
ordering. For partial credit, deliberately optimize difficult cases.
Use only ideas relevant to this task. Check types, indexing, boundary
conditions, validity and termination. Implement a complete strong solution.

EXPERIMENTAL INTERFACE
Begin solve.py with concise comments describing the method, assumptions,
remaining uncertainty and any experimental settings.
When meaningful alternatives exist, include exactly one top-level line
TUNE = 0  # variants: 3
Use 2 or 3 settings numbered from zero. Zero is your strongest default.
The harness changes this assignment before running each setting. Each
setting independently gets the entire per-puzzle budget. Use settings to
test consequential alternative algorithms, interpretations, objectives,
search policies or combinations. Explain each setting in the comments.
Avoid cosmetic variants. Prioritize the strongest algorithm.

Optional development diagnostics: include a standalone top-level line
TRACE = None
and inside solve or its helpers use, for example,
    if TRACE is not None:
        TRACE.append(["stages", initial_value, final_value, iterations])
The harness can collect these signals during development. TRACE remains
None in the delivered solver. Keep diagnostics cheap, JSON serializable
and compact (about 200 characters per puzzle). Never depend on TRACE for
the answer. Useful signals distinguish causes of losses, such as objective
values, confidence, candidate disagreements, feasibility checks, coverage,
pruning, fallback reasons and stopping conditions. The harness already
knows your output.

{FORM}"""

CONTRACT = f"""You are improving a Python program that calls a language model
(you) to build puzzle solvers. Both versions get previously unseen worlds
with identical budgets. What counts is how much more the new program's
solvers earn on NEW puzzles. The successor also writes its own successor.
Improve the general method. Put nothing about any one world in the program.

- improve.py defines improve(files, world, practice, api) and
  rewrite(files, record, api).
- improve receives {{"solve.py": source}}, a world description and a list
  of {{"id","puzzle","answer"}}. Return the complete mapping of solver
  filenames to source. solve.py defines solve(puzzle). Each puzzle runs
  in a fresh Python 3.13 process with 2 seconds processor time and 1 GB
  memory, standard library only, no model, network, files or subprocesses.
  Clocks measure processor time. Solver names use letters, digits and
  underscores followed by .py, at most 10 files and 100 KB total.
- rewrite receives its own files and a record of its last job. Return the
  complete mapping of the next improver's files. It has a small independent
  model-call budget and cannot use try_out.
- api.ask(prompt) and api.ask_many(prompts) call fresh sessions with no
  memory or tools. api.calls_left is the remaining budget, initially
  %(calls)s in improve. Calls past the budget return None.
- api.try_out(files, ids) runs a solver on practice puzzles and returns
  {{"results":[{{"id","submitted","score"}}],"error","log"}}. The error
  is the first error and log the end of printed output. api.trials_left is
  the remaining number of puzzle runs, initially %(trials)s in improve.
- The improver runs with Python 3.13 standard library, no network, 2 cores,
  1 GB memory, /tmp and subprocesses available, 10 minutes excluding time
  waiting for replies and try-outs. Improver filenames start with improve
  and end with .py, at most 10 files and 100 KB in all.

{FORM}"""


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
    if n < 60:
        return s[:max(0, n)]
    marker = " ... [middle omitted] ... "
    a = (n - len(marker)) * 2 // 3
    b = n - len(marker) - a
    return s[:a] + marker + s[-b:]


def show(files):
    return "\n".join(f"=== FILE: {n} ===\n{s.rstrip()}\n{END}"
                     for n, s in sorted(files.items()))


def validate(files, own=False):
    main = "improve.py" if own else "solve.py"
    if main not in files:
        return "Missing " + main
    if len(files) > 10:
        return "More than ten files"
    total = 0
    for name, src in files.items():
        if not re.fullmatch(r"[A-Za-z0-9_]+\.py", name):
            return "Invalid filename " + repr(name)
        if own and not name.startswith("improve"):
            return "Improver filenames must start with improve"
        try:
            total += len(src.encode("utf-8"))
            if total > 100000:
                return "Combined source exceeds 100 KB"
            tree = ast.parse(src, filename=name)
            compile(tree, name, "exec")
        except Exception as e:
            return f"{name}: {e}"
        if name != main:
            continue
        funcs = {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}
        required = {"improve": 4, "rewrite": 3} if own else {"solve": 1}
        for fn, count in required.items():
            if fn not in funcs:
                return "Missing top-level function " + fn
            a = funcs[fn].args
            n = len(a.args) + len(a.posonlyargs)
            if (n - len(a.defaults) > count or
                    (n < count and a.vararg is None) or
                    any(v is None for v in a.kw_defaults)):
                return f"{fn} must accept {count} positional arguments"
    return None


def unfence(s):
    lines = s.strip("\n").splitlines()
    if (len(lines) >= 2 and lines[0].strip().lower() in
            ("```", "```py", "```python") and lines[-1].strip() == "```"):
        lines = lines[1:-1]
    return "\n".join(lines) + "\n"


HEADER_RE = re.compile(r"^=== FILE: ([^\s]+) ===[ \t]*$", re.M)
END_RE = re.compile(r"^" + re.escape(END) + r"[ \t]*$", re.M)


def file_blocks(reply):
    """Recognize outer blocks even when source contains a sample file header."""
    pos = 0
    changes = {}
    while True:
        header = HEADER_RE.search(reply, pos)
        if not header:
            break
        name = header[1]
        if name in changes:
            return None, "Duplicate file name " + name
        start = header.end() + 1
        end = END_RE.search(reply, start)
        if end is None:
            # A complete source with only its final delimiter omitted is
            # recoverable when it compiles and passes interface validation.
            source = unfence(reply[start:])
            try:
                compile(source, name, "exec")
            except Exception:
                return None, "Incomplete file " + name
            changes[name] = source
            break
        # A literal example inside a multiline prompt may contain an entire
        # delimiter pair. Prefer the earliest syntactically complete boundary.
        first = end
        while True:
            source = unfence(reply[start:end.start()])
            try:
                compile(source, name, "exec")
                break
            except SyntaxError as exc:
                if "triple-quoted string" not in str(exc):
                    break
                next_end = END_RE.search(reply, end.end())
                if next_end is None:
                    end = first
                    source = unfence(reply[start:end.start()])
                    break
                end = next_end
            except Exception:
                break
        changes[name] = source
        pos = end.end()
    return changes, None


def parse(reply, base, own=False):
    if not isinstance(reply, str):
        return None, "No reply received."
    reply = reply.replace("\r\n", "\n").replace("\r", "\n")
    changes, problem = file_blocks(reply)
    if problem:
        return None, problem
    if not changes:
        fn = "improve" if own else "solve"
        blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", reply, re.S)
        raw = blocks[0] if len(blocks) == 1 else reply.strip()
        if re.search(r"(?m)^def " + fn + r"\s*\(", raw):
            changes = {fn + ".py": unfence(raw)}
    if not changes:
        return None, "No complete files found. Use the exact file delimiters."
    draft = {**base, **changes}
    problem = validate(draft, own)
    return (None, problem) if problem else (draft, None)


def rejection(problem, reply):
    note = str(problem)
    if not isinstance(reply, str):
        return note
    match = re.search(r"line (\d+)", note)
    if match:
        lines = reply.splitlines()
        j = int(match[1])
        note += "\nNear rejected line:\n" + clip(
            "\n".join(lines[max(0, j-6):j+6]), 1800)
    if len(reply) <= 9500:
        return note + "\nRejected proposal for repair:\n" + reply
    return note + "\nEnd of rejected reply:\n" + reply[-1800:]


def identity(files):
    return tuple(sorted(files.items()))


TUNE_RE = re.compile(
    r"(?m)^TUNE[ \t]*=[ \t]*([012])[ \t]*#[ \t]*variants:[ \t]*([23])[ \t]*$")
TRACE_RE = re.compile(r"(?m)^TRACE[ \t]*=[ \t]*None[ \t]*(?:#.*)?$")


def assigned(src, match, name):
    line = src.count("\n", 0, match.start()) + 1
    return any(isinstance(x, ast.Assign) and x.lineno == line
               and len(x.targets) == 1 and isinstance(x.targets[0], ast.Name)
               and x.targets[0].id == name for x in ast.parse(src).body)


def variants(files):
    src = files["solve.py"]
    m = TUNE_RE.search(src)
    out = [files]
    if m and assigned(src, m, "TUNE"):
        for i in range(int(m[2])):
            if str(i) != m[1]:
                out.append({**files, "solve.py":
                            src[:m.start(1)] + str(i) + src[m.end(1):]})
    return out


def setting(files):
    m = TUNE_RE.search(files["solve.py"])
    return m[1] if m else "-"


def interleave(groups):
    return [g[j] for j in range(max(map(len, groups), default=0))
            for g in groups if j < len(g)]


def stratified(indices, data, seed):
    rng = random.Random(seed)
    order = list(indices)
    rng.shuffle(order)
    order.sort(key=lambda i: len(data[i][0]))
    n = len(order)
    k = min(7, max(1, n // 4))
    groups = [order[n*j//k:n*(j+1)//k] for j in range(k)]
    for g in groups:
        rng.shuffle(g)
    rng.shuffle(groups)
    return interleave(groups)


def split(data, calls, trials):
    order = stratified(range(len(data)), data, 93157)
    n = len(order)
    if not n or not trials or not calls:
        return [], order
    if n < 8 or calls == 1:
        d = min(n, max(1, trials // max(1, calls)))
    else:
        target = n - max(3, round(n * .30))
        # Four calls and 400 runs support twelve settings on 27 cases
        # and 76 additional paired observations.
        cap = max(1, int(.82 * trials / (3 * calls)))
        d = min(target, cap)
        if target >= 8 and trials >= calls * 8 + 6:
            d = max(d, 8)
        d = min(d, max(1, trials // calls))
    return order[:d], order[d:]


def score(row):
    try:
        x = float(row.get("score", 0))
        return min(1., max(0., x)) if math.isfinite(x) else 0.
    except Exception:
        return 0.


def fingerprint(x):
    try:
        s = json.dumps(x, sort_keys=True, ensure_ascii=True,
                       separators=(",", ":"), default=str)
        return str(zlib.crc32(s.encode()))
    except Exception:
        return ""


TRACE_WRAPPER = r'''
__improve_original_solve = solve
def solve(puzzle):
    global TRACE
    TRACE = []
    try:
        import json as _imj, zlib as _imz
        _imkey = str(_imz.crc32(_imj.dumps(
            puzzle, sort_keys=True, ensure_ascii=True,
            separators=(",", ":"), default=str).encode()))
    except Exception:
        _imkey = ""
    _imresult = __improve_original_solve(puzzle)
    try:
        if TRACE and _imkey:
            _imtext = _imj.dumps(TRACE, ensure_ascii=True,
                                 separators=(",", ":"), default=str)
            if len(_imtext) > 500:
                _imtext = _imtext[:490] + "..."
            print("__IMTRACE__" + _imkey + " " + _imtext)
    except Exception:
        pass
    return _imresult
'''


def instrument(files):
    src = files["solve.py"]
    m = TRACE_RE.search(src)
    if not m or not assigned(src, m, "TRACE"):
        return files
    changed = {**files, "solve.py": src.rstrip() + "\n" + TRACE_WRAPPER}
    return files if validate(changed) else changed


def evaluate(files, idx, practice, api, label, family, trace=False):
    ids = [practice[i]["id"] for i in idx]
    actual = instrument(files) if trace else files
    try:
        report = api.try_out(actual, ids)
        rows = {dump(r["id"]): r for r in (report.get("results") or [])
                if isinstance(r, dict) and "id" in r}
        error = report.get("error")
        log = str(report.get("log") or "")
    except Exception as exc:
        rows, error, log = {}, str(exc), ""
    results = {i: rows[dump(p)] for i, p in zip(idx, ids) if dump(p) in rows}
    scores = {i: score(results.get(i, {})) for i in idx}
    traces = {}
    if actual is not files and "__IMTRACE__" in log:
        keys = collections.defaultdict(list)
        for i in idx:
            keys[fingerprint(practice[i]["puzzle"])].append(i)
        for key, msg in re.findall(r"__IMTRACE__(\d+) ([^\r\n]*)", log):
            if len(keys[key]) == 1:
                traces[keys[key][0]] = clip(msg, 510)
        log = re.sub(r"__IMTRACE__\d+ [^\r\n]*", "", log).strip()
    return dict(files=files, label=label, family=family, rows=results,
                scores=scores, mean=sum(scores.values()) / max(1, len(idx)),
                error=error, log=clip(log, 1800), traces=traces,
                instrumented=actual is not files,
                missing=len(idx) - len(results))


def merge(c, t):
    scores = {**c["scores"], **t["scores"]}
    rows = {**c["rows"], **t["rows"]}
    return {**c, "scores": scores, "rows": rows,
            "traces": {**c["traces"], **t["traces"]},
            "mean": sum(scores.values()) / max(1, len(scores)),
            "error": c["error"] or t["error"],
            "log": t["log"] or c["log"],
            "missing": len(scores) - len(rows)}


def rank(c):
    return (round(c["mean"], 10), -c["missing"], not bool(c["error"]),
            -sum(len(s) for s in c["files"].values()))


def perfect(c):
    return bool(c and c["scores"] and not c["error"] and not c["missing"]
                and min(c["scores"].values()) >= .999999)


def gain(a, b):
    return sum(max(0., x - b["scores"][i]) for i, x in a["scores"].items()
               if i in b["scores"])


def method(c):
    out = []
    for line in c["files"]["solve.py"].splitlines()[:20]:
        if line.lstrip().startswith("#"):
            out.append(line.strip("# "))
        elif line.strip():
            break
    return clip(" ".join(out), 850)


def summary(c):
    xs = list(c["scores"].values())
    s = (f'{c["label"]} TUNE={setting(c["files"])} mean={c["mean"]:.5f} '
         f'full={sum(x >= .999999 for x in xs)}/{len(xs)} '
         f'zero={sum(x <= .000001 for x in xs)}')
    if c["missing"]:
        s += f' missing={c["missing"]}'
    if c["error"]:
        s += " error=" + clip(c["error"], 800)
    return s


def shape(x, depth=0):
    if isinstance(x, dict):
        if depth >= 2:
            return f"dict({len(x)})"
        out = []
        for j, (k, v) in enumerate(x.items()):
            if j >= 12:
                out.append("...")
                break
            out.append(clip(k, 65) + "=" + shape(v, depth + 1))
        return "{" + ",".join(out) + "}"
    if isinstance(x, (list, tuple)):
        if not x or depth >= 2:
            return f"list({len(x)})"
        return f"list({len(x)}) of " + shape(x[0], depth + 1)
    if isinstance(x, str):
        return f"str({len(x)})"
    return type(x).__name__


def scalar_features(x):
    """Interpretable descriptors available from the input alone."""
    out = {}

    def visit(v, path, depth):
        if len(out) >= 45:
            return
        if isinstance(v, bool):
            out[path] = int(v)
        elif isinstance(v, (int, float)):
            try:
                if math.isfinite(v) and abs(v) < 1e100:
                    out[path] = v
            except Exception:
                pass
        elif isinstance(v, (str, list, tuple, dict)):
            out[path + ".len"] = len(v)
            if isinstance(v, dict) and depth < 2:
                for j, (k, u) in enumerate(v.items()):
                    if j >= 16:
                        break
                    visit(u, path + "." + clip(k, 32), depth + 1)
            elif isinstance(v, (list, tuple)) and v:
                sample = v[:100]
                if all(isinstance(u, (list, tuple, str, dict)) for u in sample):
                    sizes = [len(u) for u in sample]
                    out[path + ".innerMin"] = min(sizes)
                    out[path + ".innerMax"] = max(sizes)
                if all(isinstance(u, (int, float)) for u in sample):
                    try:
                        if all(math.isfinite(u) and abs(u) < 1e100 for u in sample):
                            out[path + ".min"] = min(sample)
                            out[path + ".max"] = max(sample)
                    except Exception:
                        pass

    visit(x, "$", 0)
    return out


def profile(idx, practice, data, features):
    if not idx:
        return "No practice examples available."
    out = [f"{len(idx)} development examples."]
    for j, field in enumerate(("puzzle", "answer")):
        sizes = sorted(len(data[i][j]) for i in idx)
        types = collections.Counter(type(practice[i][field]).__name__ for i in idx)
        out.append(f"{field} types {dict(types)}. Serialized lengths "
                   f"min/median/max {sizes[0]}/{sizes[len(sizes)//2]}/{sizes[-1]}")
    largest = max(idx, key=lambda i: len(data[i][0]))
    out.append("Largest input structure " + clip(shape(practice[largest]["puzzle"]), 900))
    out.append("Corresponding answer " + clip(shape(practice[largest]["answer"]), 600))
    columns = collections.defaultdict(list)
    for i in idx:
        for k, v in features[i].items():
            columns[k].append(v)
    ranges = []
    for k, values in columns.items():
        if len(values) < max(2, len(idx) // 2):
            continue
        values.sort()
        if values[0] != values[-1]:
            ranges.append([k, values[0], values[len(values)//2], values[-1]])
    if ranges:
        out.append("Varying input features [name,min,median,max] "
                   "(array summaries use first 100 elements): " +
                   clip(dump(ranges), 1700))
    return "\n".join(out)


def difference(a, b):
    found = []
    visits = 0

    def visit(x, y, path, depth):
        nonlocal visits
        visits += 1
        if len(found) >= 4 or visits > 10000:
            return
        if type(x) is not type(y):
            found.append([path, type(x).__name__, type(y).__name__])
        elif depth < 8 and isinstance(x, dict):
            for k in x:
                if len(found) >= 4 or visits > 10000:
                    break
                p = path + "[" + clip(dump(k), 40) + "]"
                if k not in y:
                    found.append([p, "present", "absent"])
                else:
                    visit(x[k], y[k], p, depth + 1)
            for k in y:
                if len(found) >= 4 or visits > 10000:
                    break
                if k not in x:
                    found.append([path + "[" + clip(dump(k), 40) + "]",
                                  "absent", "present"])
        elif depth < 8 and isinstance(x, (list, tuple)):
            if len(x) != len(y):
                found.append([path + ".length", len(x), len(y)])
            for j, (u, v) in enumerate(zip(x, y)):
                if len(found) >= 4 or visits > 10000:
                    break
                visit(u, v, path + f"[{j}]", depth + 1)
        elif isinstance(x, str) and x != y and max(len(x), len(y)) > 100:
            j = next((j for j, pair in enumerate(zip(x, y))
                      if pair[0] != pair[1]), min(len(x), len(y)))
            found.append([path + f" near char {j}", x[max(0, j-15):j+28],
                          y[max(0, j-15):j+28]])
        elif x != y:
            found.append([path, clip(dump(x), 75), clip(dump(y), 75)])

    try:
        visit(a, b, "$", 0)
    except Exception:
        return ""
    return clip(dump(found), 500) if found else ""


def render(i, practice, data, cap, candidates=()):
    q, a = data[i]
    fields = [("input", q), ("reference", a)]
    title = f"Example {i+1}"
    previous = {a: "reference"}
    details = []
    for c in candidates:
        row = c["rows"].get(i)
        name = c["label"]
        title += f' | {name} score {c["scores"][i]:.5g}'
        if row is None:
            title += " (missing)"
            continue
        val = dump(row.get("submitted"))
        if val in previous:
            title += " (same as " + previous[val] + ")"
        else:
            fields.append((name + " submitted", val))
            previous[val] = name
            if (len(a) + len(val) > 1000 and cap >= 1500 and
                    c["scores"][i] < .999999 and not details):
                diff = difference(practice[i]["answer"], row.get("submitted"))
                if diff:
                    details.append(name + " differences [path,reference,submitted] " + diff)
        if i in c["traces"]:
            details.append(name + " internal diagnostics " + clip(c["traces"][i], 350))
    remaining = max(160, cap - len(title) - 25 * len(fields)
                    - sum(len(s) + 1 for s in details))
    sizes = [0] * len(fields)
    for k, j in enumerate(sorted(range(len(fields)), key=lambda j: len(fields[j][1]))):
        sizes[j] = min(len(fields[j][1]), max(60, remaining // (len(fields) - k)))
        remaining -= sizes[j]
    return "\n".join([title] + [name + ": " + clip(val, n)
                     for (name, val), n in zip(fields, sizes)] + details)


def examples(order, practice, data, budget, count, best=None, others=()):
    parts, used = [], set()
    order = list(dict.fromkeys(order))
    for j, i in enumerate(order):
        if len(used) >= count or budget < 300:
            break
        cs = []
        if best:
            cs.append(best)
            other = max(others, key=lambda c: c["scores"][i], default=None)
            if other and other["scores"][i] > best["scores"][i] + .0001:
                cs.append(other)
        desired = sum(map(len, data[i])) + 250
        for c in cs:
            row = c["rows"].get(i)
            if row:
                desired += len(dump(row.get("submitted")))
        left = min(count - len(used), len(order) - j)
        cap = min(budget, 14000, max(550, budget // max(1, min(4, left))))
        if desired < min(12500, budget - 450 * min(3, left-1)):
            cap = max(cap, desired)
        piece = render(i, practice, data, cap, cs)
        parts.append(piece)
        used.add(i)
        budget -= len(piece) + 1
    return "\n".join(parts), used


def contrast(best, other, limit=14500):
    different = {n: s for n, s in other["files"].items()
                 if best["files"].get(n) != s}
    if not different:
        return ""
    full = show(different)
    patch = []
    for n, s in different.items():
        patch.extend(difflib.unified_diff(
            best["files"].get(n, "").splitlines(), s.splitlines(),
            fromfile="best/" + n, tofile="alternative/" + n,
            n=3, lineterm=""))
    diff = "\n".join(patch)
    if diff and len(diff) < .75 * len(full):
        return "Changes from current best to alternative:\n" + clip(diff, limit)
    return "Alternative source for comparison only:\n" + clip(full, limit)


def shortlist(history):
    ranked = sorted(history, key=rank, reverse=True)
    chosen, duplicate, signatures = [], [], set()
    families = set()
    while ranked:
        def priority(c):
            return (c["mean"] + .008 * (c["family"] not in families), rank(c))
        j = max(range(len(ranked)), key=lambda j: priority(ranked[j]))
        c = ranked.pop(j)
        sig = tuple((i, round(x, 7)) for i, x in sorted(c["scores"].items()))
        if sig in signatures:
            duplicate.append(c)
        else:
            chosen.append(c)
            signatures.add(sig)
            families.add(c["family"])
    return chosen + duplicate


def complementary(best, history, limit=2):
    """Greedy coverage of remaining losses by distinct alternatives."""
    scores = dict(best["scores"])
    out = []
    for _ in range(limit):
        remaining = [c for c in history if c is not best and
                     all(c is not t for t in out)]
        if not remaining:
            break

        def value(c):
            return sum(max(0., x - scores[i]) for i, x in c["scores"].items())

        alt = max(remaining, key=lambda c: (value(c), rank(c)))
        if value(alt) < .001:
            break
        out.append(alt)
        for i, x in alt["scores"].items():
            scores[i] = max(scores[i], x)
    return out


def feature_report(idx, features, best, alt):
    if len(idx) < 10:
        return ""
    columns = collections.defaultdict(list)
    for i in idx:
        for k, v in features[i].items():
            columns[k].append((v, i))
    reports = []
    seen = set()
    for name, pairs in columns.items():
        if len(pairs) < .8 * len(idx):
            continue
        pairs.sort()
        n = len(pairs)
        choices = [j for j in range(max(3, n//4), min(n-2, 1+3*n//4))
                   if pairs[j-1][0] != pairs[j][0]]
        if not choices:
            continue
        j = min(choices, key=lambda j: abs(j - n/2))
        groups = [[i for _, i in pairs[:j]], [i for _, i in pairs[j:]]]
        sig = frozenset(groups[0])
        if sig in seen:
            continue
        seen.add(sig)

        def means(c):
            return [sum(c["scores"][i] for i in g) / len(g) for g in groups]

        a = means(best)
        b = means(alt) if alt else a
        effect = max(abs(a[0] - a[1]), abs((a[0] - b[0]) - (a[1] - b[1])))
        line = [name, pairs[j-1][0], [len(g) for g in groups],
                [round(v, 3) for v in a]]
        if alt:
            line.append([round(v, 3) for v in b])
        reports.append((effect, line))
    reports.sort(key=lambda t: -t[0])
    if not reports:
        return ""
    names = best["label"] + ("," + alt["label"] if alt else "")
    return ("Exploratory input relationships [feature,cut,counts,mean scores "
            f"for {names}]. Each pair is <=cut then >cut. Selected by observed "
            "contrast. Beware sampling noise and seek a causal explanation.\n" +
            dump([line for _, line in reports[:6]]))


def loss_order(best, history, idx, data, turn):
    scores = best["scores"]
    failed = [i for i in idx if scores[i] < .999999]
    delta = {i: max(c["scores"][i] for c in history) - scores[i] for i in failed}
    recover = sorted((i for i in failed if delta[i] > .0001),
                     key=lambda i: -delta[i])
    missing = [i for i in failed if i not in best["rows"]]
    common = [i for i in failed if delta[i] <= .0001]
    small = sorted(common, key=lambda i: (scores[i], len(data[i][0])))
    large = sorted(common, key=lambda i: (scores[i], -len(data[i][0])))
    partial = sorted((i for i in failed if scores[i] > .000001), key=scores.get)
    diverse = stratified(failed, data, 700 + turn)
    traced = [i for i in diverse if i in best["traces"]]
    return list(dict.fromkeys(missing[:1] + recover[:2] + small[:1] +
                              large[:1] + traced[:1] + partial[:1] +
                              partial[-1:] + interleave([diverse, recover, small, large])))


def diagnostics(best, history, idx, practice, data, features, turn, independent):
    others = [c for c in history if c is not best]
    alts = complementary(best, history)
    out = ["All candidates below ran on identical development inputs. "
           "Missing results count as zero. Gains and losses are sums of "
           "positive paired score differences relative to the current best."]
    described = set()
    for c in history:
        line = summary(c)
        if c is not best:
            line += f" | gain/loss {gain(c,best):.3f}/{gain(best,c):.3f}"
        if c["family"] not in described and method(c):
            line += "\n  " + method(c)
            described.add(c["family"])
        out.append(line)
    oracle = sum(max(c["scores"][i] for c in history) for i in idx) / len(idx)
    out.append(f"Current best {best['label']}. Choosing the best candidate "
               f"separately for each puzzle would average {oracle:.5f}. "
               "This measures complementarity. Actual selection needs a rule "
               "using only information available when solving a new puzzle.")
    report = feature_report(idx, features, best, alts[0] if alts else None)
    if report:
        out.append(report)
    selected = [best] + alts
    latest = max(history, key=lambda c: (c["family"], rank(c)))
    if all(latest is not t for t in selected):
        selected.append(latest)
    if len(selected) > 1:
        table = [[i+1, len(data[i][0])] +
                 [round(c["scores"][i], 4) for c in selected]
                 for i in sorted(idx, key=lambda i: len(data[i][0]))]
        out.append("Paired scores [example,input chars," +
                   ",".join(c["label"] for c in selected) + "]\n" +
                   clip(dump(table), 3200))
    if not independent:
        out.append("CURRENT BEST. Your reply inherits these files.\n" +
                   show(best["files"]))
        if best["log"]:
            out.append("End of log:\n" + clip(best["log"], 1200))
    order = loss_order(best, history, idx, data, turn)
    evidence, used = examples(order, practice, data,
                              12500 if independent else 19000,
                              8 if independent else 14, best, others)
    if evidence:
        out.append("Selected losses and actual submissions. Differences from "
                   "a reference can be harmless when multiple answers work.\n" + evidence)
    if not independent:
        traces = []
        for c in selected[:3]:
            cases = [i for i in idx if i in c["traces"] and i not in used]
            cases.sort(key=lambda i: c["scores"][i])
            for i in interleave([cases[:3], cases[-3:][::-1]]):
                row = [c["label"], i+1, round(c["scores"][i], 4),
                       clip(c["traces"][i], 300)]
                if row not in traces:
                    traces.append(row)
        if traces:
            out.append("Additional internal diagnostics "
                       "[algorithm,example,score,trace]\n" + clip(dump(traces), 3200))
        source_budget = 17500
        for alt in alts:
            if source_budget < 1000:
                break
            text = contrast(best, alt, min(14500, source_budget))
            if text:
                out.append(f"Complementary candidate {alt['label']}\n" + text)
                source_budget -= len(text)
        if latest["family"] > best["family"] and all(latest is not a for a in alts):
            text = contrast(best, latest, 5500)
            if text and source_budget > 1500:
                out.append("Recent unsuccessful revision " + latest["label"] +
                           " for diagnosing regressions:\n" + clip(text, source_budget))
            if latest["log"]:
                out.append("Recent log " + clip(latest["log"], 700))
        out.append("Only CURRENT BEST files are inherited by your reply.")
    return "\n\n".join(out), used


def strategy(best, history, independent, remaining, turn):
    if best is None:
        return """Develop a strong solver from first principles. Derive the
scoring rule and verify the interpretation against examples. Seek the
structural insight that could make the problem much easier. Where substantial
uncertainty remains, implement competing methods through TUNE and include
compact diagnostic signals to guide the next designer."""
    if independent:
        return """Make an independent attempt from the starting files.
Previous source is intentionally omitted so you can derive a different
representation or algorithm. Study the measured failures and challenge
the previous assumptions. Aim for a method with genuinely different strengths.
If useful, test two or three distinct hypotheses in one implementation.
The next designer can combine your best ideas with the previous source."""
    if best["error"] or best["missing"]:
        return """Diagnose the reported errors and repair their underlying
cause. Check time, memory, input types, boundaries, legal output and
termination. Preserve working cases. Provide a reliable bounded-cost
setting if runtime is uncertain. Improve the central algorithm as well."""
    if perfect(best):
        return """The current solver passed every measured puzzle. Audit
for unseen input scales, unjustified assumptions, ambiguity and resource
limits. Preserve the successful core. Change only concrete weaknesses.
Return the unchanged files if no justified improvement exists."""
    gain_total = sum(max(c["scores"][i] for c in history) - x
                     for i, x in best["scores"].items())
    loss = sum(1 - x for x in best["scores"].values())
    if remaining == 0:
        return """This is the final implementation opportunity. Study the
actual failures, previous experiments and internal diagnostics. Identify
the largest recoverable source of expected loss. Develop the strongest
reliable general solution. Combine complementary methods when you can
compare their outputs by a faithful objective or derive a principled
decision rule. Check combined runtime and preserve successful cases.
Use TUNE for an ambitious alternative and a conservative improvement
when justified. The final choice receives a paired evaluation."""
    if gain_total > .13 * max(.01, loss):
        return """Existing approaches have complementary strengths. Explain
why they succeed on different inputs. Derive a unified algorithm, a faithful
objective comparison or a principled way to combine their evidence.
Check combined runtime. Also attack shared failures. Use experimental
settings to isolate changes and identify the real source of gains."""
    if turn >= 2:
        return """Reconsider the dominant limitation from first principles.
Several proposals have already been tested. Analyze what they all miss.
Use actual score patterns and diagnostic signals to distinguish an
incorrect model from an ineffective search or implementation. Seek a
substantial advance and experimentally isolate uncertain changes."""
    return """Trace representative failures through the current source.
Identify the dominant loss mechanism, check assumptions against scoring
evidence and derive a substantial improvement. Preserve successful
components. Use settings to test competing explanations, and instrument
important intermediate decisions where useful."""


def request(world, base, practice, idx, data, features, history, best, turn,
            remaining, note, independent, slots):
    out = [SOLVER, "WORLD DESCRIPTION\n" + str(world),
           "DEVELOPMENT DATA\n" + profile(idx, practice, data, features)]
    order = stratified(idx, data, 1040 + turn)
    if order:
        small = sorted(order, key=lambda i: sum(map(len, data[i])))
        largest = max(order, key=lambda i: len(data[i][0]))
        order = list(dict.fromkeys(small[:2] + order[:3] + [largest] + order))
    used = set()
    if best is None or independent:
        out.append("STARTING FILES\n" + show(base))
    if best:
        report, used = diagnostics(best, history, idx, practice, data,
                                   features, turn, independent)
        out.append(report)
    order = [i for i in order if i not in used]
    if best:
        good = [i for i in order if best["scores"][i] >= .999999]
        order = list(dict.fromkeys(good[:4] + order))
    if order:
        budget = 33500 if best is None else 19500 if independent else 10500
        extra, _ = examples(order, practice, data, budget,
                            45 if best is None else 22)
        out.append("Practice examples. Numbers are for discussion only. "
                   "Large fields may be clipped.\n" + extra)
    if note:
        out.append("Feedback on the previous response:\n" + note)
    out.append("YOUR TASK\n" + strategy(best, history, independent, remaining, turn))
    if slots >= 2:
        out.append(f"Up to {min(3,slots)} settings can be evaluated. "
                   "Use substantive experiments where they can increase score.")
    elif slots == 1:
        out.append("Only the default is guaranteed evaluation. Focus on its quality.")
    else:
        out.append("No trial feedback is available. Review the implementation "
                   "carefully and make the strongest setting the default.")
    if remaining == 0:
        out.append("No later designer will use diagnostics. Focus on delivered performance.")
    out.append("Return complete changed files only with the required delimiters.")
    return "\n\n".join(out)


def plan_slots(available, d, future, holdout):
    """Protect future primary proposals and allocate experiments across turns."""
    if d <= 0 or available < d:
        return 0
    future = min(future, max(0, available // d - 1))
    spare = available - (future + 1) * d
    h = min(len(holdout), max(8, d))
    # Protect a useful paired comparison. Reserve the larger comparison
    # only when it leaves enough for all experimental settings.
    protected = min(spare, 2 * h)
    all_variants = 2 * (future + 1) * d
    if spare >= all_variants + 2 * h:
        protected = min(spare - all_variants, 3 * h)
    extra = max(0, spare - protected) // d
    # Spread scarce slots over calls. Keep at least one experiment early
    # when possible, since its feedback can guide later proposals.
    extra_now = min(2, (extra + future) // (future + 1))
    return 1 + extra_now


def refresh(history, idx, holdout, practice, api, future, is_perfect):
    """Expand development evidence without discarding competitive designs."""
    if not holdout or not history:
        return None
    ranked = shortlist(history)
    active = ranked[:4]
    leader = ranked[0]
    # Retain a complementary solver when its gains are substantial.
    alts = complementary(leader, history, 1)
    if alts and all(alts[0] is not c for c in active):
        active.append(alts[0])
    d = len(idx)
    slots = future if is_perfect else 3 * future
    target = min(12 if is_perfect else 7, max(1, len(holdout) // 3))
    spare = int(api.trials_left) - slots * d
    n = 0
    for size in range(target, 0, -1):
        protected = 2 * min(len(holdout) - size, max(6, d // 2))
        if spare >= size * (len(active) + slots) + protected:
            n = size
            break
    if n < (1 if is_perfect else 3):
        return None
    probe = holdout[:n]
    upgraded = []
    for c in active:
        if api.trials_left < n:
            return None
        t = evaluate(c["files"], probe, practice, api, c["label"], c["family"], True)
        upgraded.append(merge(c, t))
    return upgraded, idx + probe, holdout[n:], probe


def select(history, holdout, practice, api):
    ranked = shortlist(history)
    leader = ranked[0]
    available = max(0, int(api.trials_left))
    if len(ranked) < 2 or not holdout or available < 2:
        return leader
    h = len(holdout)
    nd = len(leader["scores"])
    # Compare as many strong candidates as possible on a small holdout.
    # With more fresh inputs, use a broad first stage and a paired runoff.
    k = min(len(ranked), max(2, available // h), available)
    if k == 2 and len(ranked) >= 3 and available >= 3 * min(h, 14):
        k = 3
    if k == 3 and len(ranked) >= 4 and available >= 88 and h >= 20:
        k = 4
    if h > 24 and available >= 60 and k <= 4:
        batch = min(h, available // k, max(12, int(.65 * available / k)))
    else:
        batch = min(h, available // k)
    if not batch:
        return leader
    extra = holdout[:batch]
    tested = []
    for c in ranked[:k]:
        if api.trials_left < batch:
            break
        t = evaluate(c["files"], extra, practice, api, c["label"], c["family"])
        tested.append((c, t))
    if len(tested) < 2:
        return leader

    weight = 1.0 + min(.8, .10 * (len(history) - 1))

    def final_rank(pair):
        c, t = pair
        nh = len(t["scores"])
        pooled = (nd * c["mean"] + weight * nh * t["mean"]) / (nd + weight * nh)
        return (round(pooled, 10), -c["missing"] - t["missing"],
                not bool(c["error"] or t["error"]), t["mean"], rank(c))

    tested.sort(key=final_rank, reverse=True)
    tail = holdout[batch:]
    more = tail[:max(0, int(api.trials_left)) // 2]
    if more:
        finalists = []
        for c, t in tested[:2]:
            if api.trials_left < len(more):
                break
            additional = evaluate(c["files"], more, practice, api,
                                  c["label"], c["family"])
            finalists.append((c, merge(t, additional)))
        if len(finalists) == 2:
            return max(finalists, key=final_rank)[0]
    return tested[0][0]


def improve(files, world, practice, api):
    practice = list(practice)
    calls = max(0, int(api.calls_left))
    trials = max(0, int(api.trials_left))
    if not calls:
        return files
    data = [(dump(p["puzzle"]), dump(p["answer"])) for p in practice]
    idx, holdout = split(data, calls, trials)
    # Only development features are exposed to designers.
    features = {}
    history, seen, pending = [], set(), []
    best = None
    starting = files
    untested = None
    note = ""
    explored = audited = expanded = False
    trace_enabled = True

    def run(candidate, label, family, tracing=True):
        nonlocal best, trace_enabled
        ident = identity(candidate)
        if ident in seen or not idx or api.trials_left < len(idx):
            return False
        seen.add(ident)
        c = evaluate(candidate, idx, practice, api, label, family,
                     tracing and trace_enabled)
        # Some runners suppress solver output. Avoid paying for diagnostics
        # on subsequent proposals when no usable signals can be collected.
        if c["instrumented"] and not c["traces"] and not c["error"]:
            trace_enabled = False
        # Instrumentation is optional. Recover from wrapper-specific failures
        # before concluding that the proposed algorithm itself is broken.
        if (c["instrumented"] and (c["error"] or c["missing"]) and
                (not c["rows"] or "__improve_" in str(c["error"]))):
            trace_enabled = False
            required = len(idx) * (1 + max(0, int(api.calls_left)))
            if api.trials_left >= required:
                c = evaluate(candidate, idx, practice, api, label, family, False)
        history.append(c)
        if best is None or rank(c) > rank(best):
            best = c
        return True

    for turn in range(calls):
        if api.calls_left <= 0:
            break
        remaining = min(calls - turn - 1, max(0, int(api.calls_left) - 1))
        d = len(idx)
        if best and api.trials_left < d:
            break

        if best and holdout and not expanded:
            is_perfect = perfect(best)
            can_refresh = (remaining == 0 and len(holdout) >= 10 and
                           len(history) >= 2)
            if is_perfect or can_refresh:
                result = refresh(history, idx, holdout, practice, api,
                                 remaining + 1, is_perfect)
                if result:
                    history, idx, holdout, probe = result
                    best = max(history, key=rank)
                    d = len(idx)
                    expanded = True
                    note = ("New development examples " + dump([i+1 for i in probe]) +
                            " were sampled after the previous designs. Check "
                            "their outcomes for generalization failures. "
                            "Strong and complementary prior designs were retained.\n" +
                            note)
        if perfect(best) and audited:
            break

        independent = bool(best and not explored and remaining >= 1 and
                           not best["error"] and not best["missing"] and
                           best["mean"] < .90 and turn <= 2 and not note)
        if independent:
            explored = True
        base = starting if best is None or independent else best["files"]
        available = max(0, int(api.trials_left))
        slots = plan_slots(available, d, remaining, holdout)
        visible = idx or list(range(len(practice)))
        for i in visible:
            if i not in features:
                features[i] = scalar_features(practice[i]["puzzle"])
        prompt = request(world, base, practice, visible, data, features,
                         history, best, turn, remaining, note, independent, slots)
        was_perfect = perfect(best)
        try:
            reply = api.ask(prompt)
        except Exception as e:
            note = "Previous model call failed: " + clip(e, 350)
            continue
        draft, problem = parse(reply, base)
        if problem:
            note = rejection(problem, reply)
            continue
        if was_perfect:
            audited = True
        if not d or not slots:
            untested = starting = draft
            note = "No evaluations available. Audit and improve this draft."
            continue
        proposals = variants(draft)
        if all(identity(c) in seen for c in proposals):
            note = ("All those programs were already tested. Make a substantive "
                    "change addressing a specific measured weakness.")
            continue
        note = ""
        family = turn + 1
        ran = 0
        for j, candidate in enumerate(proposals):
            if identity(candidate) in seen:
                continue
            label = f"R{family}.{j}"
            if ran >= slots or api.trials_left < d:
                pending.append((candidate, label, family))
                continue
            if run(candidate, label, family, remaining > 0):
                ran += 1
            if perfect(best) and not was_perfect:
                break

    if best is None:
        return untested or starting

    d = len(idx)
    protected = 2 * min(len(holdout), max(8, d), max(0, int(api.trials_left)) // 2)
    for candidate, label, family in reversed(pending):
        if perfect(best) or api.trials_left < d + protected:
            break
        run(candidate, label, family, False)

    # With no fresh comparison available, use spare runs to verify that
    # diagnostic instrumentation did not affect the leading solver.
    if not holdout and best["instrumented"] and api.trials_left >= d:
        clean = evaluate(best["files"], idx, practice, api,
                         best["label"], best["family"], False)
        history = [clean if c is best else c for c in history]
    return select(history, holdout, practice, api)["files"]


def record_analysis(record):
    drafts = record.get("drafts")
    if not isinstance(drafts, (tuple, list)):
        return ""
    total = 0
    groups = collections.defaultdict(list)
    errors = []
    for j, item in enumerate(drafts):
        if not isinstance(item, dict):
            continue
        n = item.get("puzzles")
        if isinstance(n, int) and n >= 0:
            total += n
        else:
            n = "unknown"
        v = item.get("score")
        if isinstance(v, (float, int)) and math.isfinite(v):
            groups[n].append((j+1, round(v, 6)))
        if item.get("error"):
            errors.append(clip(item["error"], 400))
    facts = [f"Recorded puzzle runs: {total}."]
    budget = record.get("budget")
    if isinstance(budget, dict) and isinstance(budget.get("trials"), int):
        facts.append(f"Apparent unspent capacity: {budget['trials'] - total}.")
    for n, vals in groups.items():
        facts.append(f"Batch size {n}, [sequence,score]: {clip(dump(vals),1600)}")
        if len(vals) >= 3:
            scores = [x for _, x in vals]
            facts.append(f"Range {min(scores):.5f} to {max(scores):.5f}, "
                         f"best observed at batch {max(vals,key=lambda t:t[1])[0]}.")
    if errors:
        facts.append(f"{len(errors)} errors. Examples " + dump(errors[:3]))
    if "score_on_new_puzzles" in record:
        facts.append("New-puzzle score " + str(record["score_on_new_puzzles"]))
    facts.append("Batches may represent different algorithms, settings and sample "
                 "splits. Equal sizes alone do not establish identical samples. "
                 "One job is noisy evidence about a distribution of worlds.")
    return "\n".join(facts)


def allocation_examples(calls, trials):
    """Report the real scheduling policy on several hypothetical practice sizes."""
    rows = []
    for n in (6, 20, 40, 100, 500):
        data = [("x" * (i % 23 + 1), "") for i in range(n)]
        idx, holdout = split(data, calls, trials)
        available = trials
        schedule = []
        for turn in range(min(12, calls)):
            slots = plan_slots(available, len(idx), calls-turn-1, holdout)
            schedule.append(slots)
            available -= slots * len(idx)
        rows.append([n, len(idx), len(holdout), schedule, available])
    return ("Illustrative allocation assuming distinct settings, no early "
            "success, refresh or retry. [practice size, development size, "
            "holdout size, slots per call, remaining runs]\n" + dump(rows))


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
    evidence = "\n\n".join([
        "LAST JOB RECORD", clip(dump(record), 14000),
        "OBSERVATIONS", record_analysis(record),
        allocation_examples(budget["calls"], budget["trials"])
    ])
    design = """Design a better general successor. Your goal is higher
expected scores over many unfamiliar worlds. Identify the most consequential
remaining limitation of the current program. Use the record as evidence
while accounting for sampling uncertainty and the limited information it
contains. Preserve demonstrated strengths. Seek a substantive improvement
that can make better use of the model's reasoning and the available trial
feedback. Consider whether the designer learns the right lessons from each
experiment, whether alternative algorithms can be synthesized effectively,
and whether the final choice generalizes. Avoid machinery that consumes
prompt space or budget without changing decisions.
Trace the actual budgets numerically for small, medium and large practice
sets. Check malformed replies, missing results, errors, duplicate drafts,
empty practice, experimental settings and fresh-session context.
Preserve the full contract and the ability to improve again. Implement
the complete working successor."""
    review = """Audit this proposed successor as an independent algorithm
designer and Python maintainer. Follow representative execution paths
with the given budgets. Check that every function and prompt has the
information it needs, that candidate comparisons use compatible evidence,
and that failures preserve a usable solver. Check source parsing including
literal file format examples inside prompts, resource limits, selection
behavior, and successor-generation contract. Repair concrete defects and
strengthen the highest-value remaining weakness. Preserve effective
mechanisms. Omitted files inherit from this proposal."""
    current = files
    note = ""
    for _ in range(max(0, int(api.calls_left))):
        if api.calls_left <= 0:
            break
        original = current is files
        prompt = "\n\n".join([
            contract, evidence,
            "CURRENT PROGRAM" if original else "PROPOSED SUCCESSOR TO REVIEW",
            show(current), design if original else review, note,
            "Return complete changed files only using the required delimiters."
        ])
        try:
            reply = api.ask(prompt)
        except Exception as e:
            note = "Previous call failed: " + clip(e, 350)
            continue
        candidate, problem = parse(reply, current, True)
        if problem:
            note = "Previous reply rejected: " + rejection(problem, reply)
            continue
        current, note = candidate, ""
    return current
