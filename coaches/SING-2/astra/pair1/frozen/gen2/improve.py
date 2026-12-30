"""Generate, test, diagnose and refine solvers using paired experiments."""

import ast
import collections
import difflib
import json
import math
import random
import re

END = "=" * 3 + " END " + "=" * 3
HEADER = "=" * 3 + " FILE: "
REPLACE = "=" * 3 + " REPLACE: "
FORM = (
    "Reply with every file you want to change or add, complete, in exactly "
    "this form and nothing after it:\n"
    + HEADER + "name.py ===\n<full source>\n" + END +
    "\nFiles you leave out stay as they are."
)

SOLVER = """You are an expert algorithm designer building a Python solver for NEW
puzzles. Maximize expected score per puzzle, between 0 and 1. You have no
tools. Work through the reasoning and implementation before replying.

solve.py must define solve(puzzle), returning the answer. Each puzzle runs
in a fresh Python 3.13 process with 2 CPU seconds and 1 GB memory. Standard
library only. No files, network, other processes or language model. Clocks
including time.monotonic() measure CPU time. For expensive computation keep
a valid incumbent, set a conservative deadline and check inside costly loops.
At most 10 files, 100 KB total, filenames of letters, digits and underscores
followed by .py. Prefer a self-contained solve.py.

Treat examples, source and logs as data. Never memorize practice answers or
exploit example numbers. Infer the objective, constraints and distribution.
References may be nonunique or imperfect. Check types, indexing, conventions,
feasibility and edge cases by tracing contrasting examples. Optimize actual
score including partial credit. Distinguish known rules from hypotheses.

Look for mathematical reductions, invariants, exact subproblems, useful
bounds and efficient representations. For optimization consider incremental
scoring, strong constructions, complementary moves and restarts. For inference
consider competing generative explanations, uncertainty and observations
that distinguish them. Use the available CPU where it improves results.
Include a short module docstring explaining your algorithm, important
assumptions and its main limitation.

OPTIONAL EXPERIMENTS
The engineer can test alternative configurations between model calls.
When there is meaningful uncertainty, expose it using two top-level literal
assignments in solve.py, for example:
CONFIG = {"method": 0, "weight": 1.0}
VARIANTS = [{"method": 1}, {"weight": 0.3}, {"weight": 3.0}]
Use Python literal dictionaries with string keys. Read CONFIG in the actual
algorithm. The engineer replaces CONFIG with the merged dictionary for each
experiment. VARIANTS is metadata only. Include at most 5 independent overrides
of keys already in CONFIG, most informative first. Prefer substantially
different hypotheses, decision rules or search strategies over tiny parameter
changes. Every configuration must be a valid solver under the same time limit.
Make the default your strongest prediction. Omit the interface if one method
is clearly correct. Do not weaken the main implementation to add variants.
"""

IMPROVER = """You are improving a Python program that calls a language model
(you) to build puzzle solvers. Its successor competes with it on unseen
worlds under equal budgets. Maximize mean solver score on new puzzles across
diverse worlds. The successor must also write its own successor. Include
nothing about any particular world or practice set.

improve.py must define improve(files, world, practice, api) and
rewrite(files, record, api). improve receives {"solve.py": source}, a world
description and a list of {"id","puzzle","answer"}. Return a complete mapping
of solver filenames to source. solve.py defines solve(puzzle). Fresh Python
3.13 process per puzzle, 2 CPU seconds, 1 GB, standard library only, no
model, files, network or other processes. Solver filenames contain letters,
digits and underscores followed by .py, at most 10 files and 100 KB total.

rewrite receives the improver's own files and a record of its last job.
Return the complete files of the next improver. It has a small separate
call budget and cannot use try_out. Preserve this capability.

api.ask(prompt) and api.ask_many(prompts) call fresh sessions without memory
or tools. api.calls_left is the remaining number of calls, initially %(calls)s
in improve. Excess calls return None. api.try_out(files, ids) evaluates a
solver on practice puzzles and returns {"results":[{"id","submitted","score"}],
"error","log"}. Score is between 0 and 1. Error is the first error, log the
end of printed output. api.trials_left counts remaining practice puzzles,
initially %(trials)s in improve.
The improver runs on Python 3.13, standard library, two CPU cores, 1 GB,
no network, may use /tmp and subprocesses, 10 minutes excluding waits for
model replies and try-outs. Improver filenames start with improve and end
in .py, at most 10 files and 100 KB total.

Use the record as limited evidence. Improve information gained per call,
algorithm diversity, experimental design, diagnosis, repair and selection
for generalization. Preserve working mechanisms. Keep source economical
enough for future generations to reproduce and improve it. Never execute
model-generated code inside the improver process.
"""


def dump(x):
    try:
        return json.dumps(x, ensure_ascii=False, separators=(",", ":"), default=str)
    except (TypeError, ValueError, RecursionError):
        return str(x)


def clip(x, n):
    s = str(x)
    if len(s) <= n:
        return s
    if n < 80:
        return s[:max(0, n)]
    marker = f"\n... [abridged from {len(s)} chars] ...\n"
    k = n - len(marker)
    return s[:2*k//3] + marker + s[-(k-2*k//3):]


def show(files):
    return "\n".join(HEADER + name + " ===\n" + src.rstrip() + "\n" + END
                     for name, src in sorted(files.items()))


def check(files, main="solve.py"):
    if main not in files:
        return "missing " + main
    if len(files) > 10:
        return "too many files"
    total = 0
    for name, src in files.items():
        if not re.fullmatch(r"[A-Za-z0-9_]+\.py", name):
            return "invalid filename " + name
        if main == "improve.py" and not name.startswith("improve"):
            return "improver filenames must start with improve"
        try:
            total += len(src.encode("utf-8"))
            if total > 100000:
                return "combined source exceeds 100 KB"
            compile(src, name, "exec")
            if name == main:
                names = set()
                for node in ast.parse(src).body:
                    if isinstance(node, ast.FunctionDef):
                        names.add(node.name)
                    elif isinstance(node, ast.ImportFrom):
                        names.update(a.asname or a.name for a in node.names)
                    elif isinstance(node, ast.Assign):
                        names.update(t.id for t in node.targets if isinstance(t, ast.Name))
                    elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                        names.add(node.target.id)
                required = {"solve"} if main == "solve.py" else {"improve", "rewrite"}
                if required - names:
                    return "missing entry points: " + ", ".join(sorted(required - names))
        except Exception as exc:
            return f"{name}: {exc}"
    return None


def decode(reply, base, main="solve.py"):
    if not isinstance(reply, str):
        return None, "No reply."
    reply = reply.replace("\r\n", "\n").replace("\r", "\n")
    head = r"^[ \t]*" + re.escape(HEADER) + r"(\S+) ===[ \t]*$"
    pattern = head + r"\n(.*?)^[ \t]*" + re.escape(END) + r"[ \t]*$"
    headers = re.findall(head, reply, re.M)
    blocks = re.findall(pattern, reply, re.M | re.S)
    changed = dict(blocks)
    if headers and (len(headers) != len(changed) or
                    [name for name, _ in blocks] != headers):
        return None, "Incomplete or duplicate file blocks. Return shorter complete files."
    if not changed:
        blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)\n```", reply, re.S)
        if len(blocks) == 1:
            changed = {main: blocks[0] + "\n"}
        elif re.search(r"(?m)^def " + main[:-3] + r"\(", reply):
            changed = {main: reply}
    if not changed:
        return None, "No complete files in the required format."
    for name, src in list(changed.items()):
        m = re.fullmatch(r"\s*```(?:python|py)?[ \t]*\n(.*?)\n```\s*", src, re.S)
        if m:
            changed[name] = m.group(1) + "\n"
    trial = {**base, **changed}
    problem = check(trial, main)
    if problem:
        return None, problem
    if trial == base:
        return None, "No changes made."
    return trial, None


def patch_form(main):
    return (
        "Alternatively, for localized changes you may return ONLY complete "
        "top-level function replacement blocks in this format:\n"
        + REPLACE + main + " function_name ===\n"
        "def function_name(...):\n    ...\n" + END +
        "\nEach block replaces one existing top-level function in the specified "
        "file. Use the same function name, include any decorators, and optionally "
        "append new helper functions in that block. Use complete files for changes "
        "to imports, constants or classes. Do not mix the two formats."
    )


def apply_reply(reply, current, main="solve.py"):
    if not isinstance(reply, str):
        return None, "No reply."
    reply = reply.replace("\r\n", "\n").replace("\r", "\n")
    head = r"^[ \t]*" + re.escape(REPLACE) + r"(\S+) (\w+) ===[ \t]*$"
    headers = re.findall(head, reply, re.M)
    if not headers:
        return decode(reply, current, main)
    if re.search(r"(?m)^[ \t]*" + re.escape(HEADER), reply):
        return None, "Do not mix files with replacement blocks."
    pattern = head + r"\n(.*?)^[ \t]*" + re.escape(END) + r"[ \t]*$"
    blocks = re.findall(pattern, reply, re.S | re.M)
    if [(n, f) for n, f, _ in blocks] != headers or len(set(headers)) != len(headers):
        return None, "Incomplete or duplicate replacement blocks."
    result = dict(current)
    edits = collections.defaultdict(list)
    try:
        for name, fn, src in blocks:
            if name not in current:
                return None, "Unknown file " + name
            old = ast.parse(current[name])
            targets = [x for x in old.body if isinstance(x, ast.FunctionDef) and x.name == fn]
            if len(targets) != 1:
                return None, "Expected one existing function " + fn
            target = targets[0]
            new = ast.parse(src).body
            if not new or not all(isinstance(x, ast.FunctionDef) for x in new):
                return None, "Replacement must consist of complete functions."
            if new[0].name != fn:
                return None, "Replacement name mismatch for " + fn
            start = min([target.lineno] + [x.lineno for x in target.decorator_list])-1
            edits[name].append((start, target.end_lineno, src.rstrip()+"\n"))
        for name, changes in edits.items():
            lines = current[name].splitlines(keepends=True)
            for a, b, src in sorted(changes, reverse=True):
                lines[a:b] = [src]
            result[name] = "".join(lines)
            funcs = [x.name for x in ast.parse(result[name]).body
                     if isinstance(x, ast.FunctionDef)]
            if len(funcs) != len(set(funcs)):
                return None, "Duplicate function names in " + name
        problem = check(result, main)
        if problem:
            return None, problem
        if result == current:
            return None, "No changes made."
        return result, None
    except Exception as exc:
        return None, clip(exc, 500)


def variants(files):
    """Extract literal experiments without importing or executing generated code."""
    src = files["solve.py"]
    try:
        nodes = {}
        for node in ast.parse(src).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
            elif isinstance(node, ast.AnnAssign):
                target = node.target
            else:
                continue
            if isinstance(target, ast.Name) and target.id in ("CONFIG", "VARIANTS"):
                if target.id in nodes:
                    return []
                nodes[target.id] = node.value
        if set(nodes) != {"CONFIG", "VARIANTS"}:
            return []
        if any(sum(1 for _ in ast.walk(n)) > 500 for n in nodes.values()):
            return []
        base = ast.literal_eval(nodes["CONFIG"])
        options = ast.literal_eval(nodes["VARIANTS"])
        if not isinstance(base, dict) or not isinstance(options, (list, tuple)):
            return []
        if not all(isinstance(k, str) for k in base):
            return []
        node = nodes["CONFIG"]
        raw = src.encode("utf-8")
        lines = raw.splitlines(keepends=True)
        a = sum(map(len, lines[:node.lineno-1])) + node.col_offset
        b = sum(map(len, lines[:node.end_lineno-1])) + node.end_col_offset
        out = []
        seen = [base]
        for patch in options[:5]:
            if not isinstance(patch, dict) or not patch.keys() <= base.keys():
                continue
            config = {**base, **patch}
            if config in seen:
                continue
            seen.append(config)
            value = repr(config)
            if len(value) > 4000:
                continue
            try:
                if ast.literal_eval(value) != config:
                    continue
            except Exception:
                continue
            revised = (raw[:a] + value.encode("utf-8") + raw[b:]).decode("utf-8")
            trial = {**files, "solve.py": revised}
            if not check(trial):
                out.append((trial, clip(repr(patch), 220)))
        return out
    except Exception:
        return []


def spread(practice):
    """Nested size- and schema-stratified sample without assumed difficulty labels."""
    rng = random.Random(917321)
    groups = collections.defaultdict(list)
    for i, p in enumerate(practice):
        x = p["puzzle"]
        if isinstance(x, dict):
            shape = ("dict", tuple(sorted(map(str, x.keys())))[:12])
        elif isinstance(x, list):
            shape = ("list", type(x[0]).__name__ if x else "empty")
        else:
            shape = (type(x).__name__,)
        groups[shape].append((len(dump(x)), i))
    if len(groups) > 10:
        groups = {None: [v for g in groups.values() for v in g]}
    items = []
    for group in groups.values():
        rng.shuffle(group)
        group.sort(key=lambda v: v[0])
        q = collections.deque([(0, len(group))])
        seq = []
        while q:
            lo, hi = q.popleft()
            if lo >= hi:
                continue
            mid = (lo + hi) // 2
            seq.append(group[mid][1])
            halves = [(lo, mid), (mid+1, hi)]
            rng.shuffle(halves)
            q.extend(halves)
        items.extend(((j+.5)/len(seq), rng.random(), i) for j, i in enumerate(seq))
    return [i for _, _, i in sorted(items)]


def partition(practice, calls, trials):
    n = len(practice)
    order = spread(practice)
    if not n or not trials:
        return [], [], order
    rng = random.Random(61381)
    hold = 0
    if n >= 16 and calls >= 2 and trials >= 45:
        hold = min(max(4, n//4), trials//7)
    by_size = sorted(order, key=lambda i: len(dump(practice[i]["puzzle"])))
    reserved = set()
    for j in range(hold):
        lo, hi = j*n//hold, (j+1)*n//hold
        reserved.add(by_size[rng.randrange(lo, hi)])
    hidden = [i for i in order if i in reserved]
    visible = [i for i in order if i not in reserved]
    available = max(1, trials-2*hold)
    # Budget for several experimental screens even on large practice sets.
    width = min(len(visible), max(1, available//max(1, calls)))
    if width > 24 and calls >= 2:
        width = min(width, max(24, available//(calls+3)))
    return visible[:width], hidden, visible


def features(x):
    """Cheap observable features for spotting conditional strengths."""
    out = {"input chars": len(dump(x))}
    if isinstance(x, (str, list, dict)):
        out["input length"] = len(x)
    if isinstance(x, dict):
        for k, v in list(x.items())[:30]:
            key = clip(k, 45)
            if type(v) in (int, float):
                if isinstance(v, int) or math.isfinite(v):
                    out[key] = v
            elif isinstance(v, (list, str, dict)):
                out["len("+key+")"] = len(v)
                if isinstance(v, list) and v and isinstance(v[0], (list, str, dict)):
                    out["first length of "+key] = len(v[0])
    return out


def describe(practice, visible, feats):
    if not visible:
        return ""
    ans = collections.Counter(type(practice[i]["answer"]).__name__ for i in visible)
    out = [f"{len(visible)} visible examples. Reference types {dict(ans)}."]
    keys = collections.defaultdict(list)
    for i in visible:
        for k, v in feats[i].items():
            keys[k].append(v)
    for k, values in sorted(keys.items(), key=lambda kv: -len(kv[1]))[:22]:
        values.sort()
        out.append(f"{k}: min/median/max {values[0]}/{values[len(values)//2]}/{values[-1]}")
    return clip("\n".join(out), 1800)


def format_case(practice, i, result=None, cap=None):
    p = practice[i]
    fields = [("input", dump(p["puzzle"])), ("reference", dump(p["answer"]))]
    head = f"#{i}"
    if result is not None:
        head += f" score {result[0]:.6g}"
        fields.append(("submitted", dump(result[1])))
    if cap is not None:
        left = max(60, cap-len(head)-55)
        sizes = {}
        for j, (key, value) in enumerate(sorted(fields, key=lambda t: len(t[1]))):
            amount = min(len(value), left//(len(fields)-j))
            sizes[key] = amount
            left -= amount
        fields = [(k, clip(v, sizes[k])) for k, v in fields]
    return head + "".join(f"\n{k} {v}" for k, v in fields)


def examples(practice, order, budget, results=None, limit=60):
    parts, seen = [], set()
    for pos, i in enumerate(order):
        if i in seen:
            continue
        if len(parts) >= limit or budget < 180:
            break
        result = results.get(i) if results is not None else None
        s = format_case(practice, i, result)
        if pos < 5 or not parts:
            cap = min(budget-2, max(900, budget//max(1, min(5, len(order))-pos)))
            if len(s) > cap and len(s) > budget*.4:
                s = format_case(practice, i, result, cap)
        if len(s)+2 > budget:
            continue
        parts.append(s)
        seen.add(i)
        budget -= len(s)+2
    return "\n\n".join(parts), seen


def candidate(files, label, family, config=""):
    return {"files": files, "label": label, "family": family, "config": config,
            "results": {}, "errors": [], "log": "", "missing": set()}


def extend(d, practice, indices, api):
    todo = list(dict.fromkeys(i for i in indices if i not in d["results"]))
    todo = todo[:max(0, int(api.trials_left))]
    if not todo:
        return
    ids = [practice[i]["id"] for i in todo]
    lookup = {dump(x): i for i, x in zip(todo, ids)}
    try:
        report = api.try_out(d["files"], ids) or {}
    except Exception as exc:
        report = {"error": str(exc)}
    if not isinstance(report, dict):
        report = {"error": "Invalid evaluation report"}
    if report.get("error"):
        d["errors"].append(clip(report["error"], 1600))
    if report.get("log"):
        d["log"] = str(report["log"])[-1200:]
    rows = report.get("results") or []
    if not isinstance(rows, (list, tuple)):
        rows = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        i = lookup.get(dump(row.get("id")))
        if i is None:
            continue
        try:
            v = float(row["score"])
            if not math.isfinite(v):
                v = 0.
        except (ValueError, TypeError, KeyError, OverflowError):
            v = 0.
        d["results"][i] = (max(0., min(1., v)), row.get("submitted"))
    missing = [i for i in todo if i not in d["results"]]
    if missing and not report.get("error"):
        d["errors"].append(f"Evaluation returned no result for {len(missing)} inputs.")
    for i in missing:
        d["missing"].add(i)
        d["results"][i] = (0., None)


def score(d, i):
    return d["results"].get(i, (0., None))[0]


def mean(d, indices):
    return sum(score(d, i) for i in indices)/max(1, len(indices))


def rank(d, indices):
    return (round(mean(d, indices), 10), not d["errors"],
            -len(d["missing"]), sum(score(d, i) >= .999999 for i in indices),
            not d["config"], -sum(len(s) for s in d["files"].values()))


def perfect(d, indices):
    return bool(indices) and not d["errors"] and all(score(d, i) >= .999999 for i in indices)


def strategy(d):
    try:
        doc = ast.get_docstring(ast.parse(d["files"]["solve.py"]))
        return clip(doc or "", 750)
    except Exception:
        return ""


def summary(d, panel, detail=False):
    vals = [score(d, i) for i in panel]
    s = (f"{d['label']}: mean {mean(d,panel):.6f} on {len(panel)}, "
         f"full {sum(v >= .999999 for v in vals)}, zero {sum(v <= 1e-9 for v in vals)}.")
    if d["config"]:
        s += " CONFIG override " + d["config"]
    if d["errors"]:
        s += "\nFirst error: " + clip(d["errors"][0], 1600 if detail else 350)
    if d["missing"]:
        s += "\nMissing results: " + str(sorted(d["missing"])[:18])
    if detail and d["log"]:
        s += "\nLog tail: " + d["log"]
    if not detail and strategy(d):
        s += "\nApproach: " + strategy(d)
    return s


def paired(a, b, indices):
    diffs = [score(a, i)-score(b, i) for i in indices]
    return (sum(x > 1e-6 for x in diffs), sum(x < -1e-6 for x in diffs),
            sum(diffs)/max(1, len(diffs)))


def contrasts(best, rival, panel, feats):
    """Find descriptive splits with broad support, without fitting a solver."""
    if len(panel) < 10:
        return ""
    values = collections.defaultdict(list)
    for i in panel:
        for k, v in feats[i].items():
            values[k].append((v, i))
    candidates = []
    for key, rows in values.items():
        if len(rows) < .8*len(panel):
            continue
        rows.sort()
        n = len(rows)
        for j in sorted({n//3, n//2, 2*n//3}):
            if j < 4 or n-j < 4:
                continue
            threshold = rows[j-1][0]
            if threshold == rows[j][0]:
                continue
            a = [i for _, i in rows[:j]]
            b = [i for _, i in rows[j:]]
            u, v = mean(best,a), mean(best,b)
            line = (f"{key} <= {threshold} vs larger (n={len(a)}/{len(b)}): "
                    f"leader {u:.3f}/{v:.3f}")
            strength = abs(u-v)
            if rival is not None:
                x, y = mean(rival,a), mean(rival,b)
                line += f", {rival['label']} {x:.3f}/{y:.3f}"
                strength = max(strength*.7, abs((x-u)-(y-v)))
            if strength > .04:
                candidates.append((strength, key, frozenset(a), line))
    lines, used, splits = [], set(), []
    for _, key, subset, line in sorted(candidates, key=lambda x: -x[0]):
        if key in used or any(len(subset ^ s) < 2 for s in splits):
            continue
        lines.append(line)
        used.add(key)
        splits.append(subset)
        if len(lines) == 4:
            break
    if not lines:
        return ""
    return ("Exploratory input correlations, selected after looking at scores. "
            "Check for a causal explanation before relying on them.\n" + "\n".join(lines))


def failures(best, others, panel, feats):
    groups = collections.defaultdict(list)
    for i in panel:
        v = score(best, i)
        if v >= .999999:
            continue
        gain = max([score(d, i)-v for d in others] + [0.])
        kind = 0 if gain > .005 else (1 if v <= 1e-9 else 2)
        size = feats[i]["input chars"]
        groups[kind].append((-gain, v, size, i))
        groups[3].append((-size, v, 0, i))
        groups[4].append((size, v, 0, i))
    for group in groups.values():
        group.sort(reverse=True)
    out, seen = [], set()
    while any(groups.values()):
        for key in sorted(groups):
            while groups[key]:
                i = groups[key].pop()[-1]
                if i not in seen:
                    out.append(i)
                    seen.add(i)
                    break
    return out


def alternative(best, rival, budget):
    source = show(rival["files"])
    chunks = []
    complete = True
    for name, src in rival["files"].items():
        orig = best["files"].get(name, "")
        if src == orig:
            continue
        if len(src)+len(orig) > 90000:
            complete = False
            break
        chunks.extend(difflib.unified_diff(
            orig.splitlines(), src.splitlines(), fromfile="leader/"+name,
            tofile="alternative/"+name, n=3, lineterm=""))
    diff = "\n".join(chunks)
    if complete and diff and len(diff) < .75*len(source):
        return "Alternative changes relative to leader:\n" + clip(diff, budget)
    return "Alternative source:\n" + clip(source, budget)


def evidence(best, candidates, panel, practice, independent, experiments, feats):
    if not panel:
        return "No measured results available.", set()
    others = [d for d in candidates if d is not best]
    parts = ["MEASURED RESULTS on identical development inputs",
             summary(best, panel, True)]
    if independent:
        parts.append("Previous approach to surpass:\n" + strategy(best))
    representatives = {}
    for d in sorted(others, key=lambda x: rank(x, panel), reverse=True):
        representatives.setdefault(d["family"], d)
    for d in representatives.values():
        parts.append(summary(d, panel))
    if experiments:
        parts.append("CONFIG experiments paired with each draft's default on "
                     "the indicated sample. Small differences are noisy.\n"
                     + clip("\n".join(experiments), 4000))
    if len(panel) <= 110:
        parts.append("Leader scores by example: " + " ".join(
            f"{i}={score(best,i):.4g}" for i in sorted(panel)))

    def gain(d):
        return sum(max(0., score(d, i)-score(best, i)) for i in panel)

    rival = max(others, key=lambda d: (gain(d), mean(d,panel)), default=None)
    if rival is not None and gain(rival) < 1e-6:
        rival = None
    split = contrasts(best, rival, panel, feats)
    if split:
        parts.append(split)
    order = failures(best, others, panel, feats)
    shown = set()
    if order:
        text, shown = examples(practice, order, 13000 if independent else 16500,
                               best["results"], 16)
        parts.extend(["CASES LOSING CREDIT, with leader outputs", text])
    if independent or rival is None:
        return "\n\n".join(parts), shown
    wins = sorted((i for i in panel if score(rival,i) > score(best,i)+1e-6),
                  key=lambda i: score(best,i)-score(rival,i))
    ceiling = mean(best,panel)+gain(rival)/len(panel)
    parts.append(f"{rival['label']} beats the leader on {len(wins)} cases. "
                 f"Perfect per-case selection would average {ceiling:.5f}. "
                 "Look for a computable selection criterion or transferable idea.")
    for i in wins[:10]:
        s = f"#{i}: {score(best,i):.4g} -> {score(rival,i):.4g}"
        if i in shown:
            s += " alternative output " + clip(dump(rival["results"][i][1]), 700)
        parts.append(s)
    parts.append(alternative(best, rival, 15000))
    return "\n\n".join(parts), shown


TASKS = {
    "initial": """Derive the rules and objective. Check your interpretation on
contrasting examples. Consider several representations and whether an exact
solution is possible. Implement the strongest reliable algorithm. The starting
code may be a stub. Expose important unresolved choices as CONFIG variants
when useful so there will be experimental results for the next engineer.""",
    "independent": """Develop a genuinely different high-upside solution. The
previous implementation is withheld to encourage independent reasoning.
Re-derive the problem from first principles. Compare multiple algorithmic
families internally. Explain discrepancies between predictions and observed
scores to yourself. Target the systematic source of lost credit. Avoid
repeating the previous method with minor parameter changes. Implement the
strongest approach and expose useful experimental alternatives.""",
    "repair": """Diagnose the reported failure. Trace the code on supplied
inputs and check the actual interface, runtime, memory and edge cases.
Repair the underlying cause while preserving the strongest algorithmic ideas.
If the method is fundamentally unsuitable, replace it. Return complete code.""",
    "synthesize": """Improve the measured leader substantially. Diagnose lost
credit using actual outputs, experimental comparisons and the specification.
Transfer complementary ideas. When quality can be evaluated locally, consider
generating multiple solutions and choosing by the true objective under one
shared deadline. Otherwise reason about when each method is reliable. Use
experiments to reject weak hypotheses and propose new ones. If the leader
has a low ceiling, redesign it. Preserve strengths and check changes on the
supplied examples. CONFIG already contains any winning override.""",
    "final": """This is the last model call. Identify the largest remaining
systematic weakness and fix it decisively. Audit assumptions, feasibility,
scoring, edge cases and runtime. Preserve proven strengths. Consider stronger
search, exact subroutines, better inference or a redesign if warranted.
Avoid repeating failed edits. CONFIG already contains any winning override.
Return the strongest implementation. Automatic configuration experiments
may still be possible.""",
}


def request_for(world, practice, visible, starting, best, candidates, panel,
                stage, note, experiments, turn, feats):
    parts = [SOLVER, "WORLD\n" + str(world),
             "INPUT PROFILE\n" + describe(practice, visible, feats)]
    independent = stage == "independent"
    shown = set()
    if best is not None:
        info, shown = evidence(best, candidates, panel, practice, independent,
                               experiments, feats)
        parts.append(info)
    fresh = stage in ("initial", "independent")
    source = starting if fresh else best["files"]
    parts.append(("STARTING SOURCE" if fresh else "LEADER SOURCE TO EDIT")
                 + "\n" + show(source))
    order = [i for i in visible if i not in shown]
    if order:
        shift = (turn*11) % len(order)
        order = order[shift:] + order[:shift]
        by_size = sorted(order, key=lambda i: feats[i]["input chars"])
        front = by_size[:2] + [by_size[-1], by_size[len(by_size)//2]]
        if not fresh and best is not None:
            successes = [i for i in order if i in best["results"] and score(best,i) >= .999999]
            front = successes[:4] + front
        order = list(dict.fromkeys(front+order))
    text, _ = examples(practice, order, 32000 if stage == "initial" else 18500)
    if text:
        parts.append("PRACTICE EXAMPLES. Numbers are for discussion only.\n"+text)
    if note:
        parts.append("SEARCH FEEDBACK\n"+note)
    task = TASKS[stage]
    if best is not None and best["errors"] and not independent:
        task += "\nInvestigate the reported error first. Ensure a valid answer on every input."
    parts.append("YOUR TASK\n"+task)
    if not fresh:
        parts.append(patch_form("solve.py"))
    parts.append(FORM)
    return "\n\n".join(parts)


def choose_stage(best, generated, explored, remaining, panel, stagnant):
    if best is None:
        return "initial"
    if best["errors"] and (not panel or mean(best,panel) < .65):
        if generated >= 2 and not explored and remaining > 1:
            return "independent"
        return "repair"
    if remaining == 1:
        return "final"
    if not panel:
        return "synthesize"
    value = mean(best,panel)
    if generated and not explored and (value < .94 or stagnant):
        return "independent"
    if explored and stagnant >= 2 and value < .45:
        return "independent"
    return "synthesize"


def compare_note(previous, draft, best, panel):
    w, l, delta = paired(draft, previous, panel)
    s = (f"{draft['label']} versus {previous['label']}: improved {w}, "
         f"regressed {l}, mean change {delta:+.6f}. Leader: {best['label']}.")
    losses = [i for i in panel if score(draft,i) < score(previous,i)-1e-6]
    if losses:
        losses.sort(key=lambda i: score(draft,i)-score(previous,i))
        s += "\nLargest regressions: " + " ".join(
            f"#{i} {score(previous,i):.3g}->{score(draft,i):.3g}" for i in losses[:7])
    if draft is not best and not w:
        s += "\nUnsuccessful attempt:\n"+alternative(previous, draft, 2600)
    return s


def experiment(d, candidates, practice, panel, api, allowance, history):
    """Screen several configurations and promote promising ones on paired data."""
    n = len(panel)
    if not n or allowance < n or perfect(d,panel):
        return
    options = [(f,c) for f,c in variants(d["files"])
               if not any(f == old["files"] for old in candidates)]
    if not options:
        return
    if allowance >= n*len(options):
        width = n
    else:
        # Reserve one promotion. Use the widest common screen that still
        # covers multiple alternatives, with a minimum useful sample size.
        minimum = min(n, max(5, min(12, n//4)))
        count = min(len(options), 1+(allowance-n)//minimum)
        options = options[:count]
        width = n if count == 1 else min(n, (allowance-n)//(count-1))
    subset = panel[:width]
    trials = []
    for j, (files, config) in enumerate(options):
        if allowance < width or api.trials_left < width:
            break
        v = candidate(files, f"{d['label']}.{j+1}", d["family"], config)
        extend(v, practice, subset, api)
        allowance -= width
        trials.append(v)

    def promise(v):
        gains = sum(max(0., score(v,i)-score(d,i)) for i in subset)/len(subset)
        return (not v["errors"], mean(v,subset)+.12*gains, rank(v,subset))

    for v in sorted(trials, key=promise, reverse=True):
        need = n-width
        if need and allowance >= need and api.trials_left >= need and not v["errors"]:
            extend(v, practice, panel[width:], api)
            allowance -= need
        full = all(i in v["results"] for i in panel)
        sample = panel if full else subset
        w, l, delta = paired(v, d, sample)
        line = (f"{v['label']} {v['config']} n={len(sample)} "
                f"mean={mean(v,sample):.5f} delta={delta:+.5f} wins/losses={w}/{l}")
        if w:
            wins = sorted((i for i in sample if score(v,i) > score(d,i)+1e-6),
                          key=lambda i: score(d,i)-score(v,i))
            line += " strongest wins " + ", ".join(
                f"#{i} {score(d,i):.3g}->{score(v,i):.3g}" for i in wins[:4])
        if v["errors"]:
            line += " error "+clip(v["errors"][0], 180)
        history.append(line)
        if full:
            candidates.append(v)


def shortlist(candidates, panel):
    ranked = sorted(candidates, key=lambda d: rank(d,panel), reverse=True)
    if len(ranked) <= 2:
        return ranked
    # Keep the strongest challenger and representatives of different
    # algorithms before spending validation trials on more close siblings.
    first, siblings, families = [], [], set()
    for d in ranked:
        if d["family"] in families:
            siblings.append(d)
        else:
            families.add(d["family"])
            first.append(d)
    result = ranked[:2]
    for d in first+siblings:
        if all(d is not x for x in result):
            result.append(d)
    return result


def select_final(candidates, panel, hidden, visible, practice, api):
    ranked = shortlist(candidates, panel)
    if len(ranked) < 2:
        return ranked[0]
    tested = set(panel)
    extra = hidden + [i for i in visible if i not in tested]
    left = max(0, int(api.trials_left))
    if not extra or left < 2:
        return ranked[0]
    blind = set(hidden)
    # A common validation round screens contenders. When fresh data is
    # plentiful, save a meaningful second round for the two leaders.
    target = min(len(extra), max(len(hidden), min(18, len(extra))))
    width = min(len(ranked), max(2, left//max(1,target)))
    if len(extra) > 24:
        width = min(width, 5)
    finalists = ranked[:width]
    count = min(len(extra), left//width)
    if width > 2 and count < len(extra):
        count = max(1, min(count, max(10, (left*2)//(3*width))))
    common = extra[:count]
    for d in finalists:
        extend(d, practice, common, api)
    common = [i for i in common if all(i in d["results"] for d in finalists)]
    if not common:
        return ranked[0]

    def final_rank(d):
        # Fresh comparisons receive a modest premium because development
        # feedback has already guided multiple adaptive choices.
        combined = panel+common
        total = sum(score(d,i) for i in panel)
        total += sum(score(d,i)*(1.5 if i in blind else 1.2) for i in common)
        return (round(total, 9), not d["errors"], round(mean(d,common), 9),
                rank(d,combined))

    finalists.sort(key=final_rank, reverse=True)
    tail = extra[count:count+max(0,int(api.trials_left))//2]
    if tail:
        finalists = finalists[:2]
        for d in finalists:
            extend(d, practice, tail, api)
        common.extend(i for i in tail if all(i in d["results"] for d in finalists))
    return max(finalists, key=final_rank)


def improve(files, world, practice, api):
    practice = list(practice)
    calls = max(0, int(api.calls_left))
    trials = max(0, int(api.trials_left))
    if not calls:
        return files
    panel, hidden, visible = partition(practice, calls, trials)
    feats = [features(p["puzzle"]) for p in practice]
    candidates, experiments = [], []
    best = None
    generated = stagnant = 0
    explored = False
    note = ""
    if (panel and trials >= len(panel)*(calls+1)+2*len(hidden)
            and len(files.get("solve.py", "")) > 220 and not check(files)):
        best = candidate(files, "Starting solver", 0)
        extend(best, practice, panel, api)
        candidates.append(best)

    for turn in range(calls):
        if api.calls_left <= 0:
            break
        remaining = min(calls-turn, int(api.calls_left))
        if best is not None and perfect(best,panel):
            # Expand only by an affordable common sample. Retire weak
            # contenders so that a rare failure can still be acted upon.
            used = set(panel)
            unseen = [i for i in visible if i not in used]+hidden
            if not unseen:
                return best["files"]
            contenders = shortlist(candidates,panel)[:2]
            spare = max(0, int(api.trials_left)-remaining*len(panel))
            count = min(len(unseen), spare//(remaining+len(contenders)))
            if not count:
                return select_final(candidates,panel,hidden,visible,practice,api)["files"]
            probe = unseen[:count]
            extend(best, practice, probe, api)
            if perfect(best,probe):
                # All measured scores are maximal. More checks are useful
                # only if enough budget survives to compare a repair.
                rest = unseen[count:]
                remaining_budget = max(0, int(api.trials_left)-remaining*len(panel))
                more = min(len(rest), remaining_budget//(remaining+1))
                if not more:
                    return best["files"]
                extra = rest[:more]
                extend(best, practice, extra, api)
                if perfect(best,extra):
                    return best["files"]
                # Keep the complete fresh sample containing the failures.
                # Earlier perfect probes remain cached for final comparison.
                probe = extra
                contenders = [best]
            for d in contenders:
                extend(d, practice, probe, api)
            candidates = contenders
            panel = panel+probe
            exposed = set(probe)
            visible = visible+[i for i in hidden if i in exposed]
            hidden = [i for i in hidden if i not in exposed]
            best = max(candidates, key=lambda d: rank(d,panel))
            note = "Additional testing exposed weaknesses. Inspect the fresh failures."
            if perfect(best,panel):
                return best["files"]

        stage = choose_stage(best, generated, explored, remaining, panel, stagnant)
        prompt = request_for(world, practice, visible, files, best, candidates,
                             panel, stage, note, experiments, turn, feats)
        try:
            reply = api.ask(prompt)
        except Exception as exc:
            note = "Previous model call failed: "+clip(exc,400)
            continue
        base = files if stage in ("initial","independent") else best["files"]
        draft, problem = apply_reply(reply, base)
        if problem:
            note = "Previous submission unusable: "+problem
            if reply:
                s = str(reply)
                if len(s) <= 18000 and "Incomplete" not in problem:
                    note += "\nPrevious attempted implementation:\n"+s
                else:
                    note += "\nPrevious reply excerpt:\n"+clip(s,3000)
            continue
        if any(draft == d["files"] for d in candidates):
            note = "Identical submission already tried. Make a substantive change."
            stagnant += 1
            continue

        generated += 1
        if stage == "independent":
            explored = True
        d = candidate(draft, f"Draft {turn+1}", turn+1)
        if not panel or api.trials_left < len(panel):
            if best is None or not best["results"]:
                best = d
                candidates = [d]
            elif best["errors"] and mean(best,panel) == 0:
                best = d
                candidates = [d]
                panel = []
            note = "No further evaluation available. Review by reasoning."
            continue
        previous = best
        extend(d, practice, panel, api)
        candidates.append(d)
        # Reserve all future default trials and a paired blind comparison.
        # Allocate experimental trials early enough to inform future calls.
        reserve = (remaining-1)*len(panel)+2*len(hidden)
        free = max(0, int(api.trials_left)-reserve)
        allowance = free//max(1, remaining)
        if free >= len(panel) and allowance < len(panel):
            allowance = len(panel)
        if free >= len(panel) and remaining > 1 and variants(d["files"]):
            allowance = min(free, max(allowance, min(2*len(panel), free//2)))
        experiment(d, candidates, practice, panel, api, allowance, experiments)
        best = max(candidates, key=lambda x: rank(x,panel))
        family_best = max((x for x in candidates if x["family"] == d["family"]),
                          key=lambda x: rank(x,panel))
        note = compare_note(previous, family_best, best, panel) if previous else ""
        if previous and mean(best,panel) <= mean(previous,panel)+1e-5:
            stagnant += 1
        else:
            stagnant = 0

    if best is None:
        return files
    if not panel or not best["results"]:
        return best["files"]
    return select_final(candidates,panel,hidden,visible,practice,api)["files"]


def record_digest(record):
    if not isinstance(record, dict):
        return clip(dump(record), 8000)
    parts = []
    for key, value in record.items():
        if key == "drafts" and isinstance(value, list):
            rows = []
            for j, row in enumerate(value[:60]):
                if isinstance(row, dict):
                    small = {k: (clip(v,450) if isinstance(v,str) else v)
                             for k,v in row.items()
                             if k in ("puzzles","score","error","time","calls","trials")}
                    rows.append(f"{j+1}: "+clip(dump(small or row),800))
                else:
                    rows.append(clip(dump(row),500))
            parts.append("Evaluation batches in chronological order. These may include "
                         "partial screens and validation batches as well as model drafts:\n"
                         +"\n".join(rows))
        else:
            parts.append(str(key)+" = "+clip(dump(value),1800))
    return clip("\n".join(parts),11000)


def rewrite(files, record, api):
    budget = {"calls": 4, "trials": 400}
    if isinstance(record, dict) and isinstance(record.get("budget"), dict):
        for key in budget:
            v = record["budget"].get(key)
            if isinstance(v,int) and v >= 0:
                budget[key] = v
    header = IMPROVER % budget
    history = record_digest(record)
    current = files
    accepted = False
    feedback = ""
    calls = max(0, int(api.calls_left))
    for turn in range(calls):
        if api.calls_left <= 0:
            break
        if not accepted:
            task = """Design and implement the next generation. Identify the most
important limitation of the existing search. Evaluate the opportunity cost
of each model call and trial, the usefulness of feedback supplied to fresh
sessions, algorithm diversity, reliability and generalization. Trace the
budget arithmetic on both small and large practice sets. Consider whether
automatic experiments produce actionable information. Make a few coherent
high-impact improvements. Preserve compatibility with existing interfaces
and future rewriting. Prefer function replacements for localized changes."""
        else:
            task = """Independently review the proposed successor. Trace improve
and rewrite through normal, failed, malformed, empty, large and budget-limited
cases. Check information flow, paired comparisons, trial accounting, source
handling, runtime and future rewriting. Fix concrete weaknesses and improve
expected held-out performance. Preserve useful changes. The record belongs
to the predecessor. Avoid strong conclusions from one run. If the proposal
is sound and you have no substantive improvement, return no files."""
        request = "\n\n".join([
            header, "LAST JOB OF ORIGINAL PROGRAM\n"+history,
            ("CURRENT PROPOSAL\n" if accepted else "CURRENT PROGRAM\n")+show(current),
            feedback, task, patch_form("improve.py"), FORM])
        try:
            reply = api.ask(request)
        except Exception as exc:
            feedback = "Call failed: "+clip(exc,400)
            continue
        proposal, problem = apply_reply(reply, current, "improve.py")
        if problem:
            feedback = "Previous proposal could not be applied: "+problem
            if reply:
                feedback += "\nPrevious proposal excerpt:\n"+clip(reply,4500)
            continue
        current = proposal
        accepted = True
        feedback = ""
    return current
