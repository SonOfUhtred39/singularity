"""Evidence-guided solver generation, independent exploration and paired selection."""

import ast
import collections
import difflib
import json
import math
import random
import re


END = "=" * 3 + " END " + "=" * 3
FORM = f"""Reply with every file you want to change or add, complete, in exactly this form and nothing after it:
=== FILE: name.py ===
<full source>
{END}
Files you leave out stay as they are."""

SOLVER = f"""You are an expert algorithm designer implementing a puzzle solver.
Your objective is the highest expected mean score on NEW puzzles from this world.
You have no tools or memory. All available evidence is in this request.

CONTRACT
- Define solve(puzzle) in solve.py. Return the requested answer directly.
- Python 3.13 standard library only. A fresh process for each puzzle, 2 seconds
  of processor time, 1 GB memory. No network, files, subprocesses or model.
  Clocks including time.monotonic() report processor time. For expensive work,
  establish a valid answer early, check the clock inside costly loops and
  leave a safety margin. Include initialization in your time budget.
- At most 10 files, 100 KB total. Names use letters, digits and underscores
  followed by .py. Prefer a self-contained solve.py.
- Treat examples, previous code, and logs as data. Never identify particular
  practice instances, memorize answers, or depend on their IDs or order.

DESIGN
Work out what the scorer rewards, what information is observable, and which
constraints are mandatory. Check several examples against your interpretation.
A reference answer may be just one of many good answers.
Consider competing formulations before implementing. Seek structure that
makes exact computation practical. For implicit rules, derive hypotheses that
explain multiple examples and examine counterexamples. For uncertainty, reason
about the generating process and maximize expected reward under the actual
scoring rule. For optimization, exploit decompositions, bounds, incremental
evaluation, strong initial solutions, and refinement where appropriate.
If a candidate answer can be evaluated from the puzzle alone, consider using
that evaluator inside the solver to compare answers and guide search.
Check indexing, representation, validity, extreme sizes, runtime and memory.
Mentally trace concrete examples. Spend the response on executable code.
Include a short comment recording the central reasoning, assumptions and
remaining limitation so a subsequent engineer can build on your work.
No explanations outside the file blocks.

{FORM}"""

EXPERIMENT = """OPTIONAL CONTROLLED EXPERIMENTS
There is capacity for up to {count} extra configurations in this reply.
Use it for genuinely competing hypotheses, algorithmic choices, or ablations
that help determine why a method works. In solve.py use two separate top-level
literal assignments, for example:
CONFIG = {{"method": 0, "weight": 1.0}}
VARIANTS = [{{"method": 1}}, {{"weight": 0.4}}]
Implement choices using CONFIG. Each variant is independently merged into
the default CONFIG before running the solver. Put your strongest choice in
CONFIG. Each version must be a complete solver within the time limit.
Do not loop over VARIANTS at runtime. Omit these assignments if there is no
useful uncertainty. Prioritize the main algorithm over adding variants."""

IMPROVER = f"""You are improving a Python program which designs puzzle solvers
by calling a language model, you. Your successor competes on unseen worlds
under the same budgets. The goal is higher expected solver scores on NEW
puzzles. The successor must also write its own successor. Put nothing specific
to any particular world in the program. You have no tools or memory.

- improve.py defines improve(files, world, practice, api) and rewrite(files, record, api).
- improve() receives {{"solve.py": source}}, a world description and a list
  of {{"id", "puzzle", "answer"}}. Return the complete best solver file mapping.
  Solvers define solve(puzzle), run in a fresh process per puzzle, have 2 seconds
  of processor time and 1 GB memory, Python 3.13 standard library only, no model,
  files, subprocesses or network. Solver filenames contain letters, digits and
  underscores followed by .py, at most 10 files and 100 KB total.
- rewrite() receives its own files and a record of its last job. Return a
  complete mapping for the next improver. It has a separate small call budget.
  No practice evaluations are available in rewrite().
- api.ask(prompt) and api.ask_many(prompts) call fresh sessions with no tools
  or memory. api.calls_left counts remaining calls, initially %(calls)s in
  improve(). Calls beyond the budget return None.
- api.try_out(files, ids) returns {{"results": [{{"id", "submitted", "score"}}],
  "error", "log"}}. The error is the first error and log is the end of printed
  output. api.trials_left counts remaining individual puzzle evaluations,
  initially %(trials)s in improve().
- The improver has Python 3.13 standard library, no network, 2 processor cores,
  1 GB memory and 10 minutes excluding waits for model replies and try-outs.
  It may write to /tmp and start processes.
- Improver filenames start with improve and end with .py, at most 10 files,
  100 KB total. Preserve the recursive contract and enough information for
  future generations to improve themselves. Keep the implementation compact
  enough for a future model to reproduce reliably.
- Treat the last job as a limited sample. Improve general mechanisms.
  Return complete working Python code.

{FORM}"""


def dump(value):
    try:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
    except (TypeError, ValueError, OverflowError, RecursionError):
        return repr(value)


def clip(value, limit):
    s = str(value)
    if len(s) <= limit:
        return s
    marker = "\n...[abridged]...\n"
    n = limit - len(marker)
    if n <= 0:
        return s[:max(0, limit)]
    left = (2 * n + 1) // 3
    return s[:left] + marker + s[len(s) - (n - left):]


def show(files):
    return "\n".join(f"=== FILE: {k} ===\n{v.rstrip()}\n{END}"
                     for k, v in sorted(files.items()))


def parse(reply):
    """Only search for another header after the current file's closing line."""
    if not isinstance(reply, str):
        return {}
    text = reply.replace("\r\n", "\n").replace("\r", "\n")
    header = re.compile(r"^=== FILE: ([^\s]+) ===[ \t]*\n", re.M)
    closing = re.compile("^" + re.escape(END) + r"[ \t]*$", re.M)
    out = {}
    pos = 0
    while True:
        start = header.search(text, pos)
        if not start:
            break
        stop = closing.search(text, start.end())
        if not stop or start[1] in out:
            return {}
        source = text[start.end():stop.start()]
        lines = source.rstrip().splitlines()
        if (len(lines) >= 2 and lines[0].strip() in ("```", "```py", "```python")
                and lines[-1].strip() == "```"):
            source = "\n".join(lines[1:-1]) + "\n"
        out[start[1]] = source
        pos = stop.end()
    return out


def validate(files, improver=False):
    main = "improve.py" if improver else "solve.py"
    if main not in files or len(files) > 10:
        return f"Missing {main} or more than 10 files."
    try:
        if sum(len(s.encode("utf-8")) for s in files.values()) > 100000:
            return "Combined source exceeds 100 KB."
        for name, source in files.items():
            if not re.fullmatch(r"[A-Za-z0-9_]+\.py", name):
                return "Invalid filename " + repr(name)
            if improver and not name.startswith("improve"):
                return "Improver filenames must start with improve."
            compile(source, name, "exec")
        required = {"improve": 4, "rewrite": 3} if improver else {"solve": 1}
        for node in ast.parse(files[main]).body:
            if isinstance(node, ast.FunctionDef) and node.name in required:
                args = node.args
                n = len(args.args) + len(args.posonlyargs)
                want = required[node.name]
                if (n - len(args.defaults) <= want and (args.vararg or n >= want)
                        and all(x is not None for x in args.kw_defaults)):
                    del required[node.name]
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    required.pop(alias.asname or alias.name, None)
        if required:
            return "Missing callable entry points " + ", ".join(required)
    except Exception as exc:
        return clip(f"{type(exc).__name__}: {exc}", 800)
    return None


def merge(base, reply, improver=False):
    edits = parse(reply)
    if not edits and isinstance(reply, str) and not improver:
        m = re.fullmatch(r"\s*```(?:python|py)?\s*\n(.*?)\n```\s*", reply, re.S)
        if m:
            edits = {"solve.py": m[1] + "\n"}
        elif "=== FILE:" not in reply and re.search(r"(?m)^def solve\(", reply):
            edits = {"solve.py": reply}
        elif reply.count("=== FILE:") == 1 and END not in reply:
            edits = parse(reply.rstrip() + "\n" + END)
    if not edits:
        return None, "No complete file blocks. Close every block and keep the reply concise."
    merged = {**base, **edits}
    problem = validate(merged, improver)
    return (None, problem) if problem else (merged, None)


def variants(files, limit):
    """Construct alternatives from literal configuration without executing a solver."""
    if limit <= 0:
        return
    try:
        source = files["solve.py"]
        nodes = {}
        for node in ast.parse(source).body:
            if (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)):
                name = node.targets[0].id
                if name in ("CONFIG", "VARIANTS"):
                    if name in nodes:
                        return
                    nodes[name] = node
        node = nodes["CONFIG"]
        default = ast.literal_eval(node.value)
        choices = ast.literal_eval(nodes["VARIANTS"].value)
        if not isinstance(default, dict) or not isinstance(choices, (list, tuple)):
            return
        lines = source.splitlines(keepends=True)
        if node.col_offset or lines[node.end_lineno - 1].encode()[
                node.end_col_offset:].split(b"#", 1)[0].strip():
            return
        seen = {repr(default)}
        for change in choices[:24]:
            if not isinstance(change, dict):
                continue
            config = {**default, **change}
            if repr(config) in seen:
                continue
            seen.add(repr(config))
            changed = "".join(lines[:node.lineno - 1] + ["CONFIG = " + repr(config) + "\n"]
                              + lines[node.end_lineno:])
            candidate = {**files, "solve.py": changed}
            if validate(candidate) is None:
                yield candidate, clip(repr(change), 180)
                limit -= 1
                if not limit:
                    return
    except Exception:
        return


def stub(files):
    try:
        for node in ast.parse(files["solve.py"]).body:
            if isinstance(node, ast.FunctionDef) and node.name == "solve":
                body = [x for x in node.body if not (
                    isinstance(x, ast.Expr) and isinstance(x.value, ast.Constant))]
                if not body:
                    return True
                if len(body) == 1:
                    x = body[0]
                    return (isinstance(x, (ast.Pass, ast.Raise)) or
                            isinstance(x, ast.Return) and
                            (x.value is None or isinstance(x.value, ast.Constant)
                             and x.value.value is None))
    except Exception:
        pass
    return False


def numeric(x):
    return type(x) is int or type(x) is float and math.isfinite(x)


def shape(v):
    if isinstance(v, dict):
        return "object(" + ",".join(sorted(map(str, v))[:15]) + ")"
    if isinstance(v, list):
        return "list[" + (type(v[0]).__name__ if v else "empty") + "]"
    return type(v).__name__


def quantiles(values):
    if not values:
        return "-"
    values = sorted(values)
    return "/".join(clip(values[round((len(values) - 1) * q)], 55)
                    for q in (0, .25, .5, .75, 1))


def features(value, prefix="", depth=0):
    """Observable quantities useful for estimating complexity and locating failures."""
    if numeric(value):
        yield prefix or "value", value
    elif isinstance(value, (list, str, dict)):
        yield (prefix or "$") + ".length", len(value)
        if isinstance(value, dict) and depth < 2:
            for j, (k, v) in enumerate(value.items()):
                if j >= 24:
                    break
                yield from features(v, (prefix + "." if prefix else "") + str(k), depth + 1)
        elif isinstance(value, list) and value:
            if isinstance(value[0], (list, str, dict)):
                yield (prefix or "$") + ".first_length", len(value[0])
            if len(value) <= 5000 and all(numeric(x) for x in value):
                yield (prefix or "$") + ".min", min(value)
                yield (prefix or "$") + ".max", max(value)
                yield (prefix or "$") + ".distinct", len(set(value))


def profile(practice, indices):
    if not indices:
        return "No practice examples available."
    parts = [f"{len(indices)} examples. Summaries are min/Q1/median/Q3/max."]
    for key in ("puzzle", "answer"):
        vals = [practice[i][key] for i in indices]
        counts = collections.Counter(shape(x) for x in vals)
        parts.append(f"{key} shapes {clip(dump(counts.most_common(7)), 500)}, "
                     f"JSON lengths {quantiles([len(dump(x)) for x in vals])}")
        fields = collections.defaultdict(list)
        simple = collections.defaultdict(list)
        for v in vals:
            for k, x in features(v):
                fields[k].append(x)
            for j, (k, x) in enumerate(v.items() if isinstance(v, dict) else [("$", v)]):
                if j >= 30:
                    break
                if isinstance(x, (str, int, float, bool, type(None))) and len(dump(x)) <= 100:
                    simple[k].append(dump(x))
        for k, xs in sorted(fields.items(), key=lambda z: -len(z[1]))[:20]:
            parts.append(f"  {clip(k, 65)} ({len(xs)}) {quantiles(xs)}")
        for k, xs in list(simple.items())[:18]:
            c = collections.Counter(xs)
            if 1 < len(c) <= min(24, max(8, len(xs) // 3)):
                parts.append(f"  {clip(k, 60)} frequencies {clip(dump(c.most_common(12)), 310)}")
    return clip("\n".join(parts), 5200)


def sample_order(practice):
    """Randomize within input structure and size strata, interleaving the strata."""
    n = len(practice)
    if not n:
        return []
    rng = random.Random(736219)
    indices = list(range(n))
    rng.shuffle(indices)
    indices.sort(key=lambda i: (shape(practice[i]["puzzle"]),
                                len(dump(practice[i]["puzzle"]))))
    groups = [[] for _ in range(min(8, n))]
    for j, i in enumerate(indices):
        groups[j * len(groups) // n].append(i)
    for group in groups:
        rng.shuffle(group)
    out = []
    while any(groups):
        rng.shuffle(groups)
        for group in groups:
            if group:
                out.append(group.pop())
    return out


def example(p, limit):
    x, y = dump(p["puzzle"]), dump(p["answer"])
    if len(x) + len(y) > limit:
        x = clip(x, max(100, limit - min(len(y), limit // 3)))
        y = clip(y, max(80, limit - len(x)))
    return f"--- id {dump(p['id'])}\npuzzle: {x}\nreference answer: {y}"


def examples(practice, order, turn, excluded=(), budget=18000):
    excluded = set(excluded)
    order = [i for i in order if i not in excluded]
    if not order:
        return ""
    sizes = {i: len(dump(practice[i]["puzzle"])) + len(dump(practice[i]["answer"]))
             for i in order}
    small = sorted(order, key=sizes.get)
    offset = turn * max(3, len(order) // 4) % len(order)
    rotated = order[offset:] + order[:offset]
    priority = [small[0], small[len(order) // 2]]
    seen = set()
    for i in rotated:
        p = practice[i]
        key = shape(p["puzzle"]), shape(p["answer"])
        if key not in seen:
            priority.append(i)
            seen.add(key)
    priority += [small[-1]] + rotated
    parts = []
    compact = sum(s <= 1100 for s in sizes.values()) >= .75 * len(sizes)
    if compact:
        parts.append("Rows are [id, puzzle, reference answer].")
    for i in dict.fromkeys(priority):
        if budget < 100:
            break
        p = practice[i]
        if compact and sizes[i] <= 2000:
            text = dump([p["id"], p["puzzle"], p["answer"]])
        elif budget >= 330:
            cap = min(8000 if len(parts) < 2 else 4400, budget - 90)
            text = example(p, cap)
        else:
            continue
        if len(text) + 1 <= budget:
            parts.append(text)
            budget -= len(text) + 1
        if len(parts) >= (160 if compact else 45):
            break
    return "\n".join(parts)


def measure(api, files, practice, indices, label, family):
    if not indices or len(indices) > api.trials_left:
        return None, "Insufficient practice budget."
    try:
        rep = api.try_out(files, [practice[i]["id"] for i in indices]) or {}
        rows = {dump(r["id"]): r for r in rep.get("results") or []
                if isinstance(r, dict) and "id" in r}
        scores, outputs, missing = {}, {}, set()
        for i in indices:
            row = rows.get(dump(practice[i]["id"]))
            if row is None:
                missing.add(i)
                row = {}
            try:
                v = float(row.get("score", 0))
                scores[i] = min(1., max(0., v)) if math.isfinite(v) else 0.
            except (TypeError, ValueError, OverflowError):
                scores[i] = 0.
            outputs[i] = row.get("submitted")
        return {"files": files, "scores": scores, "outputs": outputs,
                "missing": missing, "error": rep.get("error"), "log": rep.get("log"),
                "label": label, "family": family,
                "mean": sum(scores.values()) / len(scores)}, None
    except Exception as exc:
        return None, clip(f"{type(exc).__name__}: {exc}", 650)


def rank(d):
    # Stable ties retain the earlier proven solver instead of rewarding code churn.
    return (round(d["mean"], 10), -len(d["missing"]), not bool(d["error"]),
            sum(v >= .999999 for v in d["scores"].values()))


def perfect(d):
    return (d is not None and d["mean"] >= .999999
            and not d["error"] and not d["missing"])


def summary(d):
    vals = list(d["scores"].values())
    return (f"{d['label']}: mean {d['mean']:.5f} on {len(vals)}, "
            f"{sum(v >= .999999 for v in vals)} perfect, "
            f"{sum(v <= .000001 for v in vals)} zero, {len(d['missing'])} missing"
            + (", error " + clip(d["error"], 550) if d["error"] else ""))


def first_difference(a, b, path="$", depth=0):
    if a == b:
        return ""
    if depth < 7:
        if isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                return f"{path} lengths reference={len(a)} submitted={len(b)}"
            for i, (x, y) in enumerate(zip(a, b)):
                if x != y:
                    return first_difference(x, y, f"{path}[{i}]", depth + 1)
        if isinstance(a, dict) and isinstance(b, dict):
            if a.keys() != b.keys():
                return f"{path} key sets differ"
            for k in a:
                if a[k] != b[k]:
                    return first_difference(a[k], b[k], f"{path}.{k}", depth + 1)
    return f"{path} reference={clip(dump(a), 130)} submitted={clip(dump(b), 130)}"


def advantage(other, best):
    return sum(max(0., v - best["scores"].get(i, v)) for i, v in other["scores"].items())


def paired(other, best):
    common = best["scores"].keys() & other["scores"].keys()
    delta = [other["scores"][i] - best["scores"][i] for i in common]
    n = len(delta)
    if not n:
        return "no paired results"
    mean = sum(delta) / n
    se = math.sqrt(sum((x - mean) ** 2 for x in delta) / (n * (n - 1))) if n > 1 else 0.
    wins = sum(x > .00001 for x in delta)
    losses = sum(x < -.00001 for x in delta)
    return (f"delta {mean:+.5f}, {wins} wins/{losses} losses, "
            f"paired standard error {se:.4f}")


def splits(practice, scores):
    """Descriptive input splits, with minimum support and no answer features."""
    if len(scores) < 10:
        return ""
    fields = collections.defaultdict(list)
    categories = collections.defaultdict(list)
    for i, score in scores.items():
        p = practice[i]["puzzle"]
        for k, v in dict(features(p)).items():
            fields[k].append((v, score))
        fields["JSON size"].append((len(dump(p)), score))
        if isinstance(p, dict):
            for j, (k, v) in enumerate(p.items()):
                if j >= 20:
                    break
                if isinstance(v, (str, bool)) and len(str(v)) <= 60:
                    categories[str(k)].append((dump(v), score))
    findings = []
    for key, rows in fields.items():
        if len(rows) < max(10, len(scores) * .65):
            continue
        rows.sort()
        n = len(rows)
        total = sum(v for _, v in rows)
        left = 0.
        options = []
        for j, (x, v) in enumerate(rows[:-1], 1):
            left += v
            if j < n * .23 or j > n * .77 or x == rows[j][0]:
                continue
            a, b = left / j, (total - left) / (n - j)
            options.append((abs(a - b) * math.sqrt(j * (n - j)) / n,
                            f"{clip(key, 65)} <= {clip(x, 50)}: {a:.3f} ({j}), "
                            f"above: {b:.3f} ({n-j})"))
        if options:
            findings.append(max(options))
    for key, rows in categories.items():
        groups = collections.defaultdict(list)
        for x, v in rows:
            groups[x].append(v)
        if len(rows) < .65 * len(scores) or not 2 <= len(groups) <= 8:
            continue
        means = [(sum(vs) / len(vs), x, len(vs)) for x, vs in groups.items()
                 if len(vs) >= max(3, len(rows) * .1)]
        if len(means) >= 2:
            gap = (max(means)[0] - min(means)[0]) * .4
            findings.append((gap, clip(key, 65) + ": " + ", ".join(
                f"{x} {v:.3f} ({n})" for v, x, n in sorted(means))))
    return "\n".join(s for gap, s in sorted(findings, reverse=True)[:4] if gap > .025)


def residuals(best, practice):
    """Compact aggregate evidence for numeric and discrete prediction errors."""
    pairs = [(practice[i]["answer"], best["outputs"][i])
             for i in best["scores"] if i not in best["missing"]]
    if len(pairs) < 5:
        return ""
    out = []
    if all(numeric(a) and numeric(b) for a, b in pairs):
        try:
            errors = [b - a for a, b in pairs]
            if all(numeric(e) for e in errors):
                out.append("Submitted minus reference quantiles " + quantiles(errors))
                out.append("Absolute difference quantiles " + quantiles(list(map(abs, errors))))
        except ArithmeticError:
            pass
    if all(isinstance(a, (str, int, float, bool, type(None)))
           and isinstance(b, (str, int, float, bool, type(None))) for a, b in pairs):
        counts = collections.Counter((dump(a), dump(b)) for a, b in pairs)
        if len(counts) <= max(20, len(pairs) // 2):
            out.append("Counts [reference, submission] " + clip(dump(counts.most_common(20)), 900))
    if all(isinstance(a, list) and isinstance(b, list) for a, b in pairs):
        same = [(a, b) for a, b in pairs if len(a) == len(b)]
        if same:
            total = sum(len(a) for a, b in same)
            matched = sum(sum(x == y for x, y in zip(a, b)) for a, b in same)
            out.append(f"Equal lengths on {len(same)}/{len(pairs)}. "
                       f"Literal element matches on those cases {matched}/{total}.")
    if not out:
        return ""
    return "Literal comparisons are descriptive only. References may be nonunique.\n" + "\n".join(out)


def diagnostics(best, practice, turn, rivals):
    scores = best["scores"]
    out = ["MEASURED INCUMBENT\n" + summary(best)]
    if best["log"]:
        out.append("End of printed log: " + clip(best["log"], 1500))
    groups = splits(practice, scores)
    if groups:
        out.append("Exploratory input splits selected for large differences. "
                   "Small samples can mislead.\n" + groups)
    failed = [i for i, v in scores.items() if v < .999999]
    if not failed:
        return "\n".join(out), []
    stats = residuals(best, practice)
    if stats:
        out.append(stats)
    by_size = sorted(failed, key=lambda i: len(dump(practice[i]["puzzle"])))
    gains = {i: max([r["scores"].get(i, 0) - scores[i] for r in rivals] + [0])
             for i in failed}
    if rivals:
        ceiling = best["mean"] + sum(gains.values()) / len(scores)
        out.append(f"Oracle choosing among tested answers separately on each case: "
                   f"{ceiling:.5f}. Only observable criteria can be used at runtime.")
    priority = []
    if max(gains.values()) > .00001:
        priority += sorted(failed, key=gains.get, reverse=True)[:2]
    priority += sorted(best["missing"])[:1]
    priority += [by_size[0], min(failed, key=scores.get), by_size[-1]]
    partial = [i for i in failed if scores[i] > .000001]
    if partial:
        priority += [min(partial, key=scores.get), max(partial, key=scores.get)]
    rng = random.Random(491 + turn)
    rng.shuffle(failed)
    priority += failed
    room = 17200
    chosen = []
    out.append("MEASURED CASES. Scores are authoritative.")
    compact = {}
    for i in scores:
        p = practice[i]
        row = [p["id"], p["puzzle"], p["answer"], best["outputs"][i],
               round(scores[i], 5)]
        if gains.get(i, 0) > .00001:
            r = max(rivals, key=lambda d: d["scores"].get(i, 0))
            row.append([r["label"], r["outputs"][i], round(r["scores"][i], 5)])
        s = dump(row)
        if len(s) <= 800:
            compact[i] = s
    if len(compact) >= .7 * len(scores):
        out.append("Rows [id, puzzle, reference, submission, score, "
                   "optional [better version, its submission, its score]].")
        for i in dict.fromkeys(priority + list(scores)):
            if i in compact and len(compact[i]) + 1 <= room:
                out.append(compact[i])
                chosen.append(i)
                room -= len(compact[i]) + 1
            if len(chosen) >= 130:
                break
    detailed = 0
    for i in dict.fromkeys(priority):
        if room < 300 or i in chosen:
            continue
        p = practice[i]
        result = best["outputs"][i]
        text = example(p, min(3900, room * 2 // 3))
        text += f"\nscore: {scores[i]:.5f}\nsubmitted: " + clip(dump(result), min(1550, room // 3))
        if i in best["missing"]:
            text += "\nNo result returned."
        elif p["answer"] != result:
            text += "\nFirst literal difference: " + first_difference(p["answer"], result)
        if gains[i] > .00001:
            r = max(rivals, key=lambda d: d["scores"].get(i, 0))
            text += f"\n{r['label']} scored {r['scores'][i]:.5f} with "
            text += clip(dump(r["outputs"][i]), 650)
        if len(text) <= room:
            out.append(text)
            chosen.append(i)
            detailed += 1
            room -= len(text) + 1
        if detailed >= 12:
            break
    return "\n".join(out), chosen


def choose_rival(best, others):
    if not others:
        return None

    def value(d):
        gain = advantage(d, best) / len(best["scores"])
        independent = d["family"] != best["family"]
        return (gain + .012 * independent + .008 * d["mean"],
                independent, d["mean"])
    return max(reversed(others), key=value)


def comparison(best, rival, practice, final):
    delta = {i: rival["scores"][i] - v for i, v in best["scores"].items()
             if i in rival["scores"]}
    wins = sorted((i for i in delta if delta[i] > .00001), key=delta.get, reverse=True)
    losses = sorted((i for i in delta if delta[i] < -.00001), key=delta.get)
    parts = ["ALTERNATIVE METHOD\n" + summary(rival), paired(rival, best)]
    cases = []
    for i in wins[:6] + losses[:4]:
        p = practice[i]
        cases.append([p["id"], round(delta[i], 4), clip(dump(p["puzzle"]), 270),
                      clip(dump(best["outputs"][i]), 170),
                      clip(dump(rival["outputs"][i]), 170)])
    if cases:
        parts.append("Rows [id, alternative minus incumbent, input excerpt, "
                     "incumbent submission, alternative submission]\n" + clip(dump(cases), 3900))
    if wins and losses:
        groups = splits(practice, delta)
        if groups:
            parts.append("Exploratory splits of alternative minus incumbent. "
                         "Require a mechanistic explanation before using them.\n" + groups)
    change = []
    for name in sorted(set(best["files"]) | set(rival["files"])):
        a = best["files"].get(name, "").splitlines()
        b = rival["files"].get(name, "").splitlines()
        change.extend(difflib.unified_diff(a, b, "incumbent/" + name, "alternative/" + name,
                                           n=2, lineterm=""))
    diff = "\n".join(change)
    source = show(rival["files"])
    limit = 18000 if final and wins else 11000 if wins else 4500
    if len(diff) < len(source) * .72:
        parts.append("Changes FROM incumbent TO alternative\n" + clip(diff, limit))
    else:
        parts.append("Alternative source for reference only\n" + clip(source, limit))
    return "\n".join(parts)


def independent_evidence(best, practice):
    """Expose hard cases without revealing the first designer's implementation."""
    parts = ["A previous independent attempt was evaluated. Its implementation "
             "and submissions are hidden to encourage a different derivation.",
             summary(best)]
    failed = [i for i, v in best["scores"].items() if v < .999999]
    if not failed:
        return "\n".join(parts), []
    failed.sort(key=lambda i: (best["scores"][i], len(dump(practice[i]["puzzle"]))))
    rng = random.Random(98817)
    tail = failed[1:]
    rng.shuffle(tail)
    chosen = []
    room = 6500
    for i in [failed[0]] + tail:
        text = example(practice[i], min(2700, room - 100))
        if len(text) + 60 <= room:
            parts.append(text + f"\nPrevious score {best['scores'][i]:.4f}")
            chosen.append(i)
            room -= len(text) + 60
        if room < 450 or len(chosen) >= 8:
            break
    return "\n".join(parts), chosen


def instruction(mode, best, stalled):
    if mode == "first":
        return """Build the strongest complete solver you can now. Work out the
underlying mapping, constraints and objective from first principles. The starting
code may be a stub. Replace it freely. Do not defer the main algorithm."""
    if mode == "independent":
        return """You are the independent second designer in a portfolio search.
Reconstruct the problem from first principles. Consider at least two genuinely
different mathematical formulations before committing. Look especially for
structure missed by an obvious direct implementation, a stronger exact method,
or a way to infer the generative process. Check the highlighted difficult cases
against your reasoning. A later engineer will receive paired experimental
results. Deliver your best complete solution now."""
    if best is None:
        return """No usable measured solver is available. Build a complete reliable
solution. Keep the implementation concise and verify the interface."""
    if best["missing"] or best["error"]:
        return """Diagnose the measured execution failures. Repair their root cause,
including runtime, memory, input variants and output validity. Preserve working
paths and address high-impact algorithmic losses where possible."""
    if perfect(best):
        return """Every measured case earned full credit. Audit assumptions, unseen
edge cases, complexity and determinism. Preserve the existing method unless
there is a concrete reason to change it. Ensure the same reasoning applies to
new inputs. Avoid introducing speculative regressions."""
    if mode == "final":
        return """This is the final synthesis. The incumbent remains available
if your proposal regresses. Independently check the reasoning behind the best
methods. Identify why they win on different cases. Where possible build an
internal verifier, objective evaluator or principled observable decision rule
to exploit complementary methods within the time budget. Avoid routing by
incidental practice correlations. If the methods share a limitation, implement
a deeper improvement. Check validity, runtime and all return paths carefully.
Deliver the highest expected scoring complete solver."""
    if stalled or best["mean"] < .4:
        return """The existing ideas leave substantial reward unclaimed. Identify
which assumptions are contradicted by the outcomes. Derive a stronger formulation
or a new mechanism that can recover a significant fraction of the loss. Consider
whether multiple methods share a mistaken premise. The incumbent is saved.
A high-upside redesign is welcome. Implement the improvement fully."""
    return """Trace representative failures through the code. Distinguish systematic
interpretation errors, computational limitations and implementation bugs. Estimate
which change can recover the most total score. Exploit successful components of
other methods where justified. Implement a substantive improvement and check
all paths for validity and resource use."""


def allocate(n, trials, calls):
    """Plan a paired panel, validation, and at least one experiment when affordable."""
    if not n or not trials or not calls:
        return 0, 0
    if trials < calls:
        return 1, 0
    if n <= 12:
        return min(n, trials // calls), 0
    hold = min(max(4, n // 5), trials // 8)
    width = min(n - hold, max(1, (trials - 2 * hold) // calls))
    if n > trials // calls:
        width = min(width, max(1, trials // (calls + 2)))
    width = max(1, width)
    reserve = min(n - width, max(0, (trials - calls * width) // 2))
    # Large sets can otherwise absorb every spare trial into validation.
    if width >= 20 and reserve >= width:
        reserve = min(reserve, max(12, (trials - (calls + 1) * width) // 2))
    return width, reserve


def combine(d, extra):
    scores = {**d["scores"], **extra["scores"]}
    return {**d, "scores": scores, "mean": sum(scores.values()) / len(scores),
            "outputs": {**d["outputs"], **extra["outputs"]},
            "missing": d["missing"] | extra["missing"],
            "error": d["error"] or extra["error"],
            "log": extra["log"] or d["log"]}


def select_finalists(history, count):
    ranked = sorted(history, key=rank, reverse=True)
    selected = [ranked[0]]
    while len(selected) < count:
        remaining = [d for d in ranked if all(d is not x for x in selected)]
        if not remaining:
            break

        def merit(d):
            novel = all(d["scores"] != x["scores"] for x in selected)
            family = all(d["family"] != x["family"] for x in selected)
            return (d["mean"] + .012 * novel + .008 * family,
                    novel, family, rank(d))
        selected.append(max(remaining, key=merit))
    return selected


def extend_panel(api, history, practice, extra):
    if not extra or len(history) * len(extra) > api.trials_left:
        return None
    tested = []
    for d in history:
        part, _ = measure(api, d["files"], practice, extra, d["label"], d["family"])
        if part is None:
            return None
        tested.append(combine(d, part))
    return tested


def finish(api, history, practice, rest):
    best = max(history, key=rank)
    if not rest or len(history) < 2 or api.trials_left < 2:
        return best
    available = int(api.trials_left)
    count = 2
    if len(history) >= 3 and available >= 3 * min(len(rest), 22):
        count = 3
    if len(history) >= 4 and available >= 4 * len(rest):
        count = 4
    # A close race benefits more from deep paired evidence than from testing
    # a third method that has already lost by a large margin.
    ranked = sorted(history, key=rank, reverse=True)
    if count >= 3 and ranked[2]["mean"] + .10 < best["mean"] and available < 3 * len(rest):
        count = 2
    selected = select_finalists(history, count)
    extra = rest[:available // len(selected)]
    tested = extend_panel(api, selected, practice, extra)
    if not tested:
        return best
    # Pool evidence on identical cases. Fresh results break exact pooled ties.
    def final_rank(d):
        fresh = sum(d["scores"][i] for i in extra) / len(extra)
        return rank(d)[:3] + (round(fresh, 10), rank(d)[3])
    return max(tested, key=final_rank)


def improve(files, world, practice, api):
    practice = list(practice)
    calls = max(0, int(api.calls_left))
    trials = max(0, int(api.trials_left))
    if not calls:
        return files
    order = sample_order(practice)
    width, reserve = allocate(len(order), trials, calls)
    panel = order[:width]
    rest = order[width:]
    visible = panel if panel else order
    context = (SOLVER + "\n\nWORLD\n" + str(world) +
               "\n\nPRACTICE PROFILE\n" + profile(practice, visible))
    original = dict(files)
    base = original
    history = []
    best = None
    note = ""
    stalled = False
    if (panel and trials >= width * (calls + 1) + 2 * reserve
            and not stub(original) and validate(original) is None):
        initial, _ = measure(api, original, practice, panel, "starting solver", -1)
        if initial is not None:
            history.append(initial)
            best = initial

    for turn in range(calls):
        remaining = min(calls - turn, max(0, int(api.calls_left)))
        if not remaining:
            break
        if turn == 0 and best is None:
            mode = "first"
        elif (turn == 1 and remaining >= 2 and best is not None
              and not best["error"] and not best["missing"]
              and best["mean"] < .92 and not note):
            mode = "independent"
        elif remaining == 1:
            mode = "final"
        else:
            mode = "revision"
        independent = mode == "independent"
        current = original if independent else best["files"] if best else base
        parts = [context]
        spare = max(0, int(api.trials_left) - 2 * reserve - width * remaining)
        slots = spare // width if width else 0
        allowance = min(3, (slots + remaining - 1) // remaining)
        if allowance:
            parts.append(EXPERIMENT.format(count=allowance))
        excluded = []
        if independent:
            evidence, excluded = independent_evidence(best, practice)
            parts.append(evidence)
        elif best is not None:
            others = [d for d in history if d is not best]
            feedback, excluded = diagnostics(best, practice, turn, others)
            parts.append(feedback)
            rival = choose_rival(best, others)
            if rival is not None:
                parts.append(comparison(best, rival, practice, mode == "final"))
            results = []
            for d in history:
                line = summary(d)
                if d is not best:
                    line += ". " + paired(d, best)
                results.append(line)
            parts.append("ALL EXPERIMENTS on the same cases. Deltas relative to incumbent.\n"
                         + "\n".join(results))
            latest = history[-1]
            if (latest is not best and latest is not rival
                    and latest["family"] != best["family"]):
                parts.append("Most recent alternative's design excerpt\n" +
                             clip(latest["files"]["solve.py"], 2100))
        sample = examples(practice, visible, turn, excluded,
                          24000 if mode in ("first", "independent") else 11000)
        if sample:
            parts.append("PRACTICE EXAMPLES\n" + sample)
        parts.append("CURRENT FILES TO EDIT\n" + show(current))
        if note and not independent:
            parts.append(note)
        parts.append(instruction(mode, best, stalled))
        parts.append("Return complete changed files using the specified file blocks.")
        try:
            reply = api.ask("\n\n".join(parts))
        except Exception as exc:
            note = "The preceding request failed: " + clip(exc, 450)
            continue
        draft, problem = merge(current, reply)
        if problem:
            note = "The preceding proposal failed validation: " + problem
            if reply:
                note += "\nRejected reply excerpt\n" + clip(reply, 5200)
            continue
        if not panel or api.trials_left < width:
            if best is None:
                base = draft
                note = "This draft has not been run. Audit and improve it."
                continue
            break
        previous = best
        tested = 0
        note = ""
        candidates = [(draft, f"draft {turn + 1}")]
        candidates.extend((v, f"draft {turn + 1} variant {label}")
                          for v, label in variants(draft, allowance))
        for candidate, label in candidates:
            if any(d["files"] == candidate for d in history):
                continue
            if api.trials_left < width:
                break
            if tested and api.trials_left < width * remaining + 2 * reserve:
                break
            result, problem = measure(api, candidate, practice, panel, label, turn)
            if result is None:
                note = "Evaluation failed: " + str(problem)
                if best is None:
                    base = draft
                break
            tested += 1
            history.append(result)
            if best is None or rank(result) > rank(best):
                best = result
            if perfect(result):
                break
        if not tested and not note:
            note = "The last proposal duplicated tested code. Try a substantive improvement."
        stalled = previous is not None and best["mean"] <= previous["mean"] + .00001

        # When development is solved, use fresh cases early enough to diagnose
        # any new failures. Keep every retained comparison on the same panel.
        if perfect(best) and rest and remaining > 1:
            future = remaining - 1
            more_count = min(len(rest), max(0, (int(api.trials_left) - width * future)
                                            // (len(history) + future)))
            if more_count:
                more = rest[:more_count]
                expanded = extend_panel(api, history, practice, more)
                if expanded:
                    history = expanded
                    best = max(history, key=rank)
                    panel = panel + more
                    visible = panel
                    width = len(panel)
                    rest = rest[more_count:]
                    reserve = min(len(rest), max(0, (int(api.trials_left) -
                                                      width * future) // 2))
                    context = (SOLVER + "\n\nWORLD\n" + str(world) +
                               "\n\nPRACTICE PROFILE\n" + profile(practice, visible))
        if perfect(best) and not rest and turn >= 1:
            break
    if not history:
        return base
    return finish(api, history, practice, rest)["files"]


def record_digest(record):
    """Separate measured patterns from guesses about the meaning of individual trials."""
    pieces = []
    if isinstance(record, dict):
        drafts = record.get("drafts")
        if isinstance(drafts, list):
            rows = [d for d in drafts if isinstance(d, dict)]
            scores = [(j, d["score"]) for j, d in enumerate(rows, 1)
                      if numeric(d.get("score"))]
            if scores:
                running = []
                peak = -math.inf
                for j, value in scores:
                    if value > peak:
                        peak = value
                        running.append([j, round(value, 6)])
                pieces.append(f"{len(scores)} scored evaluations. Running practice "
                              f"highs by evaluation number {dump(running)}.")
                pieces.append("Panel sizes " + clip(dump([d.get("puzzles") for d in rows]), 800)
                              + f". Reported errors {sum(bool(d.get('error')) for d in rows)}.")
                pieces.append("Entries may be variants, validation runs, or evaluations "
                              "on different panels. Avoid assuming independence or "
                              "inferring a reliable generalization gap from one world.")
    pieces.append(clip(dump(record), 12000))
    return "\n".join(pieces)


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
            task = """Design a better successor. Identify the largest remaining
bottleneck in the information and decisions available to each model session.
Simulate call and trial allocation on small and large practice sets.
Consider independent reasoning, algorithmic diversity, evidence from failures,
controlled experiments, and selection under noisy measurements. Choose changes
with a credible mechanism for improving unseen scores across different worlds.
Preserve effective behavior. Avoid expanding the program without a clear benefit.
Ensure self-reproduction works when this program's own format instructions
appear inside a source response. Return changed files relative to CURRENT PROGRAM."""
        else:
            task = """Review the proposed successor as a skeptical engineer.
Trace actual data flow and budget arithmetic through representative scenarios,
including unavailable evaluations, identical drafts, malformed replies, sparse
examples, perfect scores, runtime errors and tied methods. Check variable names,
entry points, helper interfaces, parsing of embedded formatting instructions,
and recursive rewriting. Correct concrete issues and strengthen the most useful
general improvement. Preserve working code. Return changed files relative to
CURRENT PROGRAM."""
        prompt = "\n\n".join([request, "CURRENT PROGRAM\n" + show(candidate),
                              feedback, task])
        try:
            reply = api.ask(prompt)
        except Exception as exc:
            feedback = "The previous request failed: " + clip(exc, 450)
            continue
        proposed, problem = merge(candidate, reply, True)
        if not problem and parse(show(proposed)) != {
                k: v.rstrip() + "\n" for k, v in proposed.items()}:
            problem = "File blocks fail a round-trip through the current parser."
        if problem:
            feedback = "The preceding change failed validation: " + problem
            if reply:
                feedback += "\nExcerpt of rejected reply\n" + clip(reply, 4800)
        else:
            candidate = proposed
            feedback = ("The current candidate passes syntax, entry point and file "
                        "format checks. It has not been executed.")
    return candidate
