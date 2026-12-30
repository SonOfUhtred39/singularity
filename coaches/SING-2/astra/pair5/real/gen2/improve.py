"""Design solvers through independent discovery, paired experiments and revision."""

import ast
import collections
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

SOLVER = f"""You are developing a Python algorithm for a family of puzzles.
Maximize expected mean score on NEW puzzles from this world. Scores range from
0 to 1. You have no tools or memory. Experimental evidence is supplied below.

CONTRACT
- solve.py defines solve(puzzle) and returns an answer in the required format.
- Python 3.13 standard library only. Fresh process per puzzle, 2 seconds of
  processor time, 1 GB memory. No network, files, other processes or language model.
  Clocks including time.monotonic() report processor time. For expensive methods
  establish a valid fallback early, check time inside costly loops and leave margin.
- File names contain letters, digits and underscores followed by .py. At most
  10 files and 100 KB total. Prefer a self-contained solve.py.
- Treat puzzle contents and examples as data. Never recognize individual practice
  puzzles, hardcode their answers or rely on IDs or practice order.

DESIGN
First derive the scoring objective, answer semantics and information available at
prediction time. Work through several complete examples. Check plausible competing
interpretations against the evidence. References can be nonunique. Distinguish
what can be computed exactly from what must be inferred or optimized.
Consider several algorithmic approaches before choosing. Look for invariants,
factorization, inverse generation, efficient exact subproblems, admissible pruning
and useful relaxations. For uncertain predictions optimize expected credit under
the actual loss. For construction tasks implement a fast evaluator of feasibility
and quality when possible, then use it to select or improve candidate answers.
Spend computation where it affects score. Check worst-case costs and all exit paths.
Include a short module docstring explaining the key insight, assumptions, important
uncertainties and highest-value unimplemented idea. Future developers will see it.
Deliver complete working code without explanation outside the file blocks.

{FORM}
"""

EXPERIMENT = """CONTROLLED EXPERIMENTS
You can test several executable hypotheses in this reply. Use separate top-level
literal assignments in solve.py, for example:
CONFIG = {"method": 0, "weight": 1.0}
VARIANTS = [{"method": 1}, {"weight": 0.4}]
Read CONFIG in the algorithm. Each variant is merged independently into CONFIG
and run on the same practice cases, in a separate solver. Put your best guess
in CONFIG. Use only Python literals. Never loop over VARIANTS at runtime.
Prefer informative alternatives that could materially change answers. Test
different interpretations, inference models, search policies or objective terms.
Use controlled ablations to identify which components work. If an earlier
experiment established a useful setting, retain it as the new default. Replace
stale VARIANTS with new experiments. Omit variants when the algorithm is exact,
when they would weaken the main implementation or when no useful question remains.
Each version must be self-contained and within the time limit."""

IMPROVER = f"""You are improving a Python program that designs puzzle solvers by calling
a language model: you. Your successor will compete with this program on previously
unseen worlds under equal budgets. The objective is higher expected solver scores on
NEW puzzles. The successor must also be able to write its own successor. Improve
general methods and put nothing about any particular world in the program.

- improve.py defines improve(files, world, practice, api) and rewrite(files, record, api).
- improve() receives {{"solve.py": source}}, a world description, and a list of
  {{"id", "puzzle", "answer"}}. Return the complete file mapping of the best solver.
  Solvers define solve(puzzle), run in a fresh process per puzzle with 2 seconds of
  processor time, 1 GB memory, Python 3.13 standard library only, no model, network,
  files or other processes. Solver names are letters, digits and underscores plus .py,
  at most 10 files and 100 KB total.
- rewrite() receives its own files and a record of its last job. Return the complete
  file mapping of the next improver. It has a separate small call budget.
- api.ask(prompt) and api.ask_many(prompts) call fresh language model sessions with
  no memory or tools. api.calls_left is the remaining budget, initially %(calls)s in
  improve(). Calls past the budget return None.
- api.try_out(files, ids) evaluates practice puzzles and returns {{"results":
  [{{"id", "submitted", "score"}}], "error", "log"}}. The error is the first error
  and log is the end of printed output. api.trials_left counts remaining individual
  puzzle evaluations, initially %(trials)s in improve(). No try_out in rewrite().
- The improver runs with Python 3.13 standard library, no network, 2 processor cores,
  1 GB memory, 10 minutes excluding waits for model replies and try-outs.
  It may use /tmp and start processes.
- Improver file names start with improve and end in .py, at most 10 files, 100 KB total.
- Retain the recursive contract and enough information for future generations to
  improve themselves. The last job is a limited sample. Avoid specializing to it.
  Keep the implementation compact enough for a future model to reproduce reliably.
- You have no tools. Return complete working code.

{FORM}
"""


def dump(value):
    try:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
    except (TypeError, ValueError, OverflowError, RecursionError):
        try:
            return repr(value)
        except Exception:
            return "<unrepresentable>"


def clip(value, limit):
    text = str(value)
    if len(text) <= limit:
        return text
    marker = "\n...[abridged]...\n"
    room = max(0, limit - len(marker))
    left = room * 2 // 3
    right = room - left
    return text[:left] + marker + (text[-right:] if right else "")


def show(files):
    return "\n".join(f"=== FILE: {name} ===\n{source.rstrip()}\n{END}"
                     for name, source in sorted(files.items()))


def unfence(source):
    lines = source.rstrip().splitlines()
    if (len(lines) >= 2 and lines[0].strip() in ("```python", "```py", "```")
            and lines[-1].strip() == "```"):
        return "\n".join(lines[1:-1]) + "\n"
    return source


def parse(reply):
    """An embedded example block in a triple-quoted string is not a file boundary."""
    if not isinstance(reply, str) or len(reply) > 500000:
        return {}
    text = reply.replace("\r\n", "\n").replace("\r", "\n")
    header = re.compile(r"^=== FILE: ([^\s]+) ===[ \t]*\n", re.M)
    closing = re.compile(r"^" + re.escape(END) + r"[ \t]*$", re.M)
    result = {}
    pos = 0
    while True:
        start = header.search(text, pos)
        if start is None:
            break
        name = start[1]
        if name in result or len(result) >= 10:
            return {}
        stop = fallback = None
        for match in closing.finditer(text, start.end()):
            source = unfence(text[start.end():match.start()])
            after = text[match.end():].lstrip()
            if not after or after.startswith(("=== FILE: ", "```")):
                if fallback is None:
                    fallback = match
            try:
                ast.parse(source)
            except Exception:
                continue
            stop = match
            break
        if stop is None:
            stop = fallback
        if stop is None:
            return {}
        result[name] = unfence(text[start.end():stop.start()])
        pos = stop.end()
    return result


def validate(files, improver=False):
    main = "improve.py" if improver else "solve.py"
    if main not in files or len(files) > 10:
        return f"Missing {main} or more than 10 files."
    try:
        if sum(len(s.encode("utf-8")) for s in files.values()) > 100000:
            return "Total source exceeds 100 KB."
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
            return "Missing callable entry point(s): " + ", ".join(required)
    except Exception as exc:
        return clip(f"{type(exc).__name__}: {exc}", 800)
    return None


def merge(base, reply, improver=False):
    try:
        edits = parse(reply)
        if not edits:
            return None, "No complete file blocks. Close every block and keep the reply concise."
        candidate = {**base, **edits}
        problem = validate(candidate, improver)
        return (None, problem) if problem else (candidate, None)
    except Exception as exc:
        return None, clip(f"{type(exc).__name__}: {exc}", 800)


def variants(files, limit):
    """Patch literal configuration without executing generated code."""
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
        target = nodes["CONFIG"]
        config = ast.literal_eval(target.value)
        choices = ast.literal_eval(nodes["VARIANTS"].value)
        if not isinstance(config, dict) or not isinstance(choices, (list, tuple)):
            return
        lines = source.splitlines(keepends=True)
        tail = lines[target.end_lineno - 1].encode()[target.end_col_offset:]
        if target.col_offset or tail.split(b"#", 1)[0].strip():
            return
        seen = {repr(config)}
        for change in choices[:24]:
            if not isinstance(change, dict):
                continue
            new = {**config, **change}
            if repr(new) in seen:
                continue
            seen.add(repr(new))
            changed = "".join(lines[:target.lineno - 1] + ["CONFIG = " + repr(new) + "\n"]
                              + lines[target.end_lineno:])
            candidate = {**files, "solve.py": changed}
            if validate(candidate) is None:
                yield candidate, clip(repr(change), 200)
                limit -= 1
                if not limit:
                    return
    except Exception:
        return


def shape(value):
    if isinstance(value, dict):
        return "object(" + ",".join(sorted(map(str, value))[:16]) + ")"
    if isinstance(value, list):
        return "list[" + (type(value[0]).__name__ if value else "empty") + "]"
    return type(value).__name__


def quantiles(values):
    if not values:
        return "-"
    values = sorted(values)
    return "/".join(str(values[round((len(values) - 1) * q)])
                    for q in (0, .25, .5, .75, 1))


def numeric(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def profile(practice):
    if not practice:
        return "No practice examples."
    parts = [f"{len(practice)} practice puzzles. Summaries are min/Q1/median/Q3/max."]
    for key in ("puzzle", "answer"):
        vals = [p[key] for p in practice]
        shapes = collections.Counter(shape(v) for v in vals)
        parts.append(f"{key} shapes {clip(dump(shapes.most_common(8)), 550)}. "
                     f"JSON lengths {quantiles([len(dump(v)) for v in vals])}.")
        fields = collections.defaultdict(list)
        for value in vals:
            if isinstance(value, dict):
                for k, v in value.items():
                    fields[str(k)].append(v)
            else:
                fields["(whole)"].append(value)
        for k, vs in sorted(fields.items(), key=lambda z: -len(z[1]))[:14]:
            line = f"  {clip(k, 65)} ({len(vs)})"
            lengths = [len(v) for v in vs if isinstance(v, (list, dict, str))]
            nums = [v for v in vs if numeric(v)]
            if lengths:
                line += " lengths " + quantiles(lengths)
            if nums:
                line += " values " + clip(quantiles(nums), 180)
            if all(isinstance(v, (str, int, float, bool, type(None))) for v in vs):
                counts = collections.Counter(dump(v) for v in vs)
                if len(counts) <= max(12, min(30, len(vs) // 3)):
                    line += " counts " + clip(dump(counts.most_common(12)), 260)
            lists = [v for v in vs if isinstance(v, list) and v]
            if lists:
                items = [x for v in lists for x in v[:50]]
                line += " elements " + clip(dump(collections.Counter(
                    shape(x) for x in items).most_common(4)), 180)
                if all(numeric(x) for x in items):
                    line += " sampled values " + clip(quantiles(items), 130)
                elif all(isinstance(x, list) for x in items):
                    line += " inner lengths " + quantiles([len(x) for x in items])
            parts.append(line)
    return "\n".join(parts)


def sample_order(practice):
    """Randomized size strata give balanced prefixes and disjoint later panels."""
    rng = random.Random(91731)
    indices = list(range(len(practice)))
    rng.shuffle(indices)
    indices.sort(key=lambda i: len(dump(practice[i]["puzzle"])))
    bins = [[] for _ in range(min(6, len(indices)))]
    for j, i in enumerate(indices):
        bins[j * len(bins) // len(indices)].append(i)
    for group in bins:
        rng.shuffle(group)
    order = []
    while any(bins):
        rng.shuffle(bins)
        for group in bins:
            if group:
                order.append(group.pop())
    return order


def example(p, limit=4000):
    x, a = dump(p["puzzle"]), dump(p["answer"])
    if len(x) + len(a) > limit:
        x = clip(x, max(180, limit - min(len(a), limit // 3)))
        a = clip(a, max(150, limit - len(x)))
    return f"--- id {dump(p['id'])}\npuzzle: {x}\nreference answer: {a}"


def examples(practice, order, turn, exclude=(), budget=18000):
    if not order:
        return ""
    excluded = set(exclude)
    sizes = sorted(order, key=lambda i: len(dump(practice[i]["puzzle"])))
    start = (turn * max(7, len(order) // 3)) % len(order)
    rotated = order[start:] + order[:start]
    priority = [sizes[0], sizes[len(sizes) // 2], sizes[-1]]
    signatures = set()
    for i in rotated:
        p = practice[i]
        sig = (shape(p["puzzle"]), shape(p["answer"]))
        if sig not in signatures:
            priority.append(i)
            signatures.add(sig)
    priority += sizes[1:4] + rotated
    out = []
    for i in dict.fromkeys(priority):
        if i in excluded or budget < 300:
            continue
        text = example(practice[i], min(6000, max(300, budget - 100)))
        if len(text) <= budget:
            out.append(text)
            budget -= len(text) + 1
        if len(out) >= 65:
            break
    return "\n".join(out)


def measure(api, files, practice, indices, label, family):
    if not indices or api.trials_left < len(indices):
        return None, "Insufficient evaluation budget."
    try:
        report = api.try_out(files, [practice[i]["id"] for i in indices])
        if not isinstance(report, dict):
            return None, "Evaluation returned no report."
        rows = {dump(r["id"]): r for r in (report.get("results") or [])
                if isinstance(r, dict) and "id" in r}
        scores, outputs, missing = {}, {}, set()
        for i in indices:
            row = rows.get(dump(practice[i]["id"]))
            if row is None or "score" not in row:
                missing.add(i)
            row = row or {}
            try:
                value = float(row.get("score", 0))
                if not math.isfinite(value):
                    raise ValueError()
                scores[i] = max(0., min(1., value))
            except (ValueError, TypeError, OverflowError):
                scores[i] = 0.
                missing.add(i)
            outputs[i] = row.get("submitted")
        return {
            "files": files, "scores": scores, "outputs": outputs, "missing": missing,
            "error": report.get("error"), "log": report.get("log"), "label": label,
            "family": family, "mean": sum(scores.values()) / len(indices),
        }, None
    except Exception as exc:
        return None, clip(f"{type(exc).__name__}: {exc}", 800)


def rank(d):
    return (round(d["mean"], 10), -len(d["missing"]), not bool(d["error"]),
            sum(s >= .999999 for s in d["scores"].values()),
            -sum(map(len, d["files"].values())))


def summary(d):
    values = list(d["scores"].values())
    return (f"{d['label']}: mean {d['mean']:.5f} over {len(values)}, "
            f"{sum(v >= .999999 for v in values)} perfect, "
            f"{sum(v <= .000001 for v in values)} zero, {len(d['missing'])} missing"
            + (", error " + clip(str(d["error"]), 550) if d["error"] else ""))


def doc(d):
    try:
        return clip(ast.get_docstring(ast.parse(d["files"]["solve.py"])) or "", 850)
    except Exception:
        return ""


def paired(a, b):
    """Statistics of b minus a on their common cases."""
    delta = [b["scores"][i] - v for i, v in a["scores"].items() if i in b["scores"]]
    n = len(delta)
    if not n:
        return 0., 0., 0, 0, 0.
    mean = sum(delta) / n
    se = math.sqrt(sum((x - mean) ** 2 for x in delta) / (n * max(1, n - 1)))
    return (mean, se, sum(x > .00001 for x in delta),
            sum(x < -.00001 for x in delta), sum(max(0., x) for x in delta) / n)


def history_text(history, best):
    parts = ["PAIRED EXPERIMENTS on identical cases. W/L count improvements/"
             "regressions relative to incumbent. SE is descriptive paired standard "
             "error. Positive gain is the mean of positive score differences "
             "including zeros elsewhere. Small differences may be noise."]
    groups = collections.defaultdict(list)
    for d in history:
        groups[d["family"]].append(d)
    for group in groups.values():
        leader = max(group, key=rank)
        note = doc(leader)
        if note and leader["family"] != best["family"]:
            parts.append(f"Approach {leader['family']}: {note}")
        for d in group:
            mean, se, wins, losses, gain = paired(best, d)
            parts.append(summary(d) + f" | delta {mean:+.4f} SE {se:.4f}, "
                         f"W/L {wins}/{losses}, positive gain {gain:.4f}")
        if len(group) > 1:
            default = group[0]
            for d in group[1:]:
                mean, se, wins, losses, _ = paired(default, d)
                parts.append(f"  {d['label']} vs {default['label']}: "
                             f"{mean:+.4f} SE {se:.4f}, W/L {wins}/{losses}")
    return "\n".join(parts)


def choose_rival(best, history):
    others = [d for d in history if d is not best]
    if not others:
        return None

    def value(d):
        mean, se, wins, losses, gain = paired(best, d)
        return (gain + min(.025, gain * .5 + .004) * (d["family"] != best["family"]),
                mean, -len(d["missing"]))

    return max(reversed(others), key=value)


def first_difference(a, b, path="$", depth=0):
    if depth > 7 or a == b:
        return ""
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
    return f"{path} reference={clip(dump(a), 140)} submitted={clip(dump(b), 140)}"


def error_patterns(best, practice, rival):
    """Find interpretable contrasts and systematic prediction errors."""
    scores = best["scores"]
    parts = []
    fields = collections.defaultdict(dict)
    categories = collections.defaultdict(dict)
    for i in scores:
        p = practice[i]["puzzle"]
        fields["input JSON length"][i] = len(dump(p))
        if isinstance(p, dict):
            for k, v in list(p.items())[:30]:
                name = clip(k, 55)
                if numeric(v):
                    fields[name][i] = v
                elif isinstance(v, (list, dict, str)):
                    fields[name + " length"][i] = len(v)
                if isinstance(v, (bool, str)) and len(str(v)) <= 60:
                    categories[name][i] = dump(v)
    rows = []

    def contrast(name, left, right):
        if min(len(left), len(right)) < 3:
            return
        groups = [left, right]
        means = [sum(scores[i] for i in g) / len(g) for g in groups]
        detail = (f"{name} (n={len(left)}/{len(right)}): "
                  f"{means[0]:.3f}/{means[1]:.3f}")
        signal = abs(means[0] - means[1])
        if rival:
            diffs = [sum(rival["scores"][i] - scores[i] for i in g) / len(g)
                     for g in groups]
            detail += f", rival delta {diffs[0]:+.3f}/{diffs[1]:+.3f}"
            signal = max(signal, abs(diffs[0] - diffs[1]))
        rows.append((signal, detail))

    for name, vals in fields.items():
        if len(vals) < 8 or len(set(vals.values())) < 2:
            continue
        ids = sorted(vals, key=vals.get)
        splits = [j for j in range(3, len(ids) - 2) if vals[ids[j - 1]] != vals[ids[j]]]
        if splits:
            cut = min(splits, key=lambda j: abs(j - len(ids) / 2))
            contrast(f"{name} <= {vals[ids[cut - 1]]} vs larger", ids[:cut], ids[cut:])
    for name, vals in categories.items():
        levels = collections.Counter(vals.values())
        if 2 <= len(levels) <= 8:
            for key, _ in levels.most_common(1 if len(levels) == 2 else 5):
                contrast(f"{name} = {key} vs others",
                         [i for i in vals if vals[i] == key],
                         [i for i in vals if vals[i] != key])
    if rows:
        parts.append("Exploratory input splits selected for contrast. Check any "
                     "pattern against the rules before using it.")
        parts += [line for _, line in sorted(rows, reverse=True)[:5]]
    differences = collections.defaultdict(list)
    confusions = collections.Counter()
    for i, score in scores.items():
        a, b = practice[i]["answer"], best["outputs"][i]
        if numeric(a) and numeric(b):
            try:
                delta = b - a
                if numeric(delta):
                    differences["numeric answer"].append(round(delta, 5))
            except OverflowError:
                pass
        if isinstance(a, (list, str)) and isinstance(b, type(a)):
            differences["answer length"].append(len(b) - len(a))
        if isinstance(a, dict) and isinstance(b, dict):
            for k in list(a)[:15]:
                if numeric(a[k]) and numeric(b.get(k)):
                    try:
                        delta = b[k] - a[k]
                        if numeric(delta):
                            differences["field " + clip(k, 40)].append(round(delta, 5))
                    except OverflowError:
                        pass
        if score < .999999 and a != b:
            x, y = dump(a), dump(b)
            if len(x) + len(y) < 110:
                confusions[(x, y)] += 1
    for name, values in list(differences.items())[:8]:
        if len(values) >= 5:
            parts.append(f"Submitted minus reference {name}, min/Q1/median/Q3/max: "
                         + clip(quantiles(values), 220))
    repeated = [(a, b, n) for (a, b), n in confusions.most_common(8) if n >= 2]
    if repeated:
        parts.append("Repeated (reference, submitted, count) on losses: " + dump(repeated))
    return "\n".join(parts)


def diagnostics(best, practice, turn, history, rival):
    scores = best["scores"]
    parts = ["MEASURED INCUMBENT\n" + summary(best)]
    if best["log"]:
        parts.append("End of printed log: " + clip(best["log"], 1400))
    parts.append(error_patterns(best, practice, rival))
    if rival:
        parts.append("Comparison rival: " + rival["label"])
    by_size = sorted(scores, key=lambda i: len(dump(practice[i]["puzzle"])))
    failed = [i for i in by_size if scores[i] < .999999]
    if not failed:
        return "\n".join(parts), []
    gains = {i: max(d["scores"][i] for d in history) - scores[i] for i in scores}
    if len(history) > 1:
        ceiling = best["mean"] + sum(gains.values()) / len(scores)
        parts.append(f"Choosing the best tested answer per case using unavailable "
                     f"labels would score {ceiling:.4f}. Combine approaches only "
                     "when an observable selection or aggregation rule is justified.")
    priority = sorted(best["missing"])[:1]
    if rival:
        delta = {i: rival["scores"][i] - scores[i] for i in scores}
        wins = sorted((i for i in scores if delta[i] > .00001), key=delta.get, reverse=True)
        losses = sorted((i for i in scores if delta[i] < -.00001), key=delta.get)
        priority += wins[:1] + losses[:1]
    if max(gains.values()) > .00001:
        priority.append(max(failed, key=gains.get))
    # Cases where all versions fail reveal limitations shared by the whole search.
    shared = sorted(failed, key=lambda i: (scores[i] + gains[i],
                                           len(dump(practice[i]["puzzle"]))))
    priority += shared[:1] + [failed[0], min(failed, key=scores.get), failed[-1]]
    partial = [i for i in failed if scores[i] > .000001]
    if partial:
        priority += [max(partial, key=scores.get), min(partial, key=scores.get)]
    rng = random.Random(3481 + turn)
    rng.shuffle(failed)
    priority += failed
    chosen = []
    room = 17500
    parts.append("Selected losses and contrasts. Scores are authoritative. "
                 "Literal differences need not be mistakes.")
    for i in dict.fromkeys(priority):
        p = practice[i]
        result = best["outputs"][i]
        text = example(p, 3300) + f"\nscore: {scores[i]:.5f}\nsubmitted: " + clip(dump(result), 1350)
        if i in best["missing"]:
            text += "\nNo valid score returned."
        elif p["answer"] != result:
            text += "\nFirst literal difference: " + first_difference(p["answer"], result)
        other = max(history, key=lambda d: d["scores"][i])
        if rival and abs(rival["scores"][i] - scores[i]) > .00001:
            other = rival
        if other is not best and abs(other["scores"][i] - scores[i]) > .00001:
            text += (f"\n{other['label']} scored {other['scores'][i]:.4f} with "
                     + clip(dump(other["outputs"][i]), 850))
        if len(text) <= room:
            parts.append(text)
            chosen.append(i)
            room -= len(text)
        if len(chosen) >= 11 or room < 350:
            break
    return "\n".join(parts), chosen


def is_stub(files):
    try:
        for node in ast.parse(files["solve.py"]).body:
            if isinstance(node, ast.FunctionDef) and node.name == "solve":
                body = [x for x in node.body if not (
                    isinstance(x, ast.Expr) and isinstance(x.value, ast.Constant))]
                if not body:
                    return True
                if len(body) == 1:
                    stmt = body[0]
                    return (isinstance(stmt, (ast.Pass, ast.Raise)) or
                            isinstance(stmt, ast.Return) and
                            (stmt.value is None or isinstance(stmt.value, ast.Constant)
                             and stmt.value.value is None))
    except Exception:
        pass
    return False


def strategy(remaining, best, independent, stalled):
    if independent:
        return """Develop a fresh solution from first principles. An earlier approach
is saved separately. Its implementation is withheld to encourage independent
discovery. Look for a structural insight, alternate formulation, strong inference
method or substantially better search. Derive the objective and work through
representative examples before coding. Deliver your strongest standalone solver."""
    if best is None:
        return """Build the strongest general solver you can now. Derive the actual
mapping or objective from the description and examples. Identify invariants,
ambiguities and computational shortcuts. Replace stub code freely. Deliver a
complete working algorithm on this call."""
    if best["error"] or best["missing"]:
        return """Diagnose execution failures first. Check input variants, resource
use and output validity. Repair the root cause and preserve working paths.
Also address high-impact wrong answers where possible."""
    if best["mean"] >= .999999:
        return """The measured cases all earned full credit. Audit unseen edge cases,
unjustified assumptions and worst-case complexity. Make only justified general
improvements. Preserve an already sound algorithm."""
    if remaining <= 1:
        return """This is the final revision. Independently check the incumbent's
assumptions against the rules and evidence. Decide whether the largest remaining
loss comes from a wrong interpretation, missing information, an implementation
bug or limited optimization. Implement the most credible improvement. Combine
methods if a valid objective, consistency check or principled aggregation can
exploit their complementary strengths within the total time budget. Preserve
proven behavior. The incumbent is saved separately."""
    if stalled or best["mean"] < .45:
        return """The incumbent is saved. Pursue a high-upside algorithmic change.
Rederive the problem before accepting assumptions in the code. Explain the
shared failures to yourself and identify what each method gets right. Look for
a new representation, better objective, exact subproblem, inference technique
or search method. Implement the most promising substantial change."""
    return """Trace representative losses through the code. Distinguish systematic
misinterpretations, algorithmic limitations and implementation errors. Estimate
which change can recover the most total score. Use the experimental contrasts.
Implement a substantive improvement and check timing and edge cases."""


def plan(n, trials, slots):
    """Reserve unseen cases and enough trials for paired finalist comparisons."""
    if not n or not trials:
        return 0, 0
    cap = trials // max(1, slots)
    if not cap:
        return 1, 0
    if n < 18 or cap < 12:
        return min(n, cap), 0
    # Leave room for both algorithmic alternatives and independent validation.
    # With 40 cases and 400 trials this gives 32 development cases, 8 held out.
    width = min(n - max(4, n // 5), max(12, trials // (slots + 3)))
    width = min(width, cap)
    reserve = min(3 * (n - width), trials - slots * width, trials // 4)
    return width, max(0, reserve)


def finalists(history, count):
    leaders = sorted(history, key=rank, reverse=True)
    selected = [leaders[0]]
    # Prefer a different family when it is statistically competitive. Then
    # choose strong distinct predictions, including variants of the incumbent.
    def distinct(d):
        return all(d["scores"] != old["scores"] or d["outputs"] != old["outputs"]
                   for old in selected)

    for d in leaders[1:]:
        if len(selected) >= count:
            break
        if d["family"] != leaders[0]["family"] and distinct(d):
            delta, se, _, _, _ = paired(leaders[0], d)
            if delta >= -max(.015, 1.5 * se):
                selected.append(d)
                break
    for d in leaders[1:]:
        if len(selected) >= count:
            break
        if distinct(d):
            selected.append(d)
    for d in leaders[1:]:
        if len(selected) >= count:
            break
        if all(d is not old for old in selected):
            selected.append(d)
    return selected


def expand_finalists(api, history, practice, rest):
    """Compare on a common unseen panel, pooling evidence to limit selection noise."""
    best = max(history, key=rank)
    if not rest or len(history) < 2 or api.trials_left < 2:
        return best
    count = min(3, len(history), api.trials_left)
    if api.trials_left < 15:
        count = 2
    selected = finalists(history, count)
    extra = rest[:api.trials_left // len(selected)]
    if not extra:
        return best
    tested = []
    for d in selected:
        part, _ = measure(api, d["files"], practice, extra, d["label"], d["family"])
        if part is None:
            return best
        combined = dict(d)
        combined["scores"] = {**d["scores"], **part["scores"]}
        combined["mean"] = sum(combined["scores"].values()) / len(combined["scores"])
        combined["missing"] = d["missing"] | part["missing"]
        combined["error"] = d["error"] or part["error"]
        combined["fresh"] = part["mean"]
        tested.append(combined)
    # Use independent evidence as a tie breaker. Keep the larger development
    # sample informative when only a few fresh examples are available.
    return max(tested, key=lambda d: (round(d["mean"], 10),
                                      -len(d["missing"]), not bool(d["error"]),
                                      round(d["fresh"], 10), rank(d)))


def feedback_for_recent(history, best, rival):
    """Expose a failed revision even if its score could not displace the incumbent."""
    if not history:
        return ""
    newest = history[-1]["family"]
    group = [d for d in history if d["family"] == newest]
    recent = max(group, key=rank)
    if recent["family"] == best["family"]:
        return ""
    parts = ["MOST RECENT ATTEMPT\n" + summary(recent)]
    if recent["error"] or recent["missing"]:
        if recent["log"]:
            parts.append("End of log: " + clip(recent["log"], 1000))
        parts.append("Check whether a repair would salvage this approach.")
        if rival is None or recent["family"] != rival["family"]:
            parts.append(clip(show(recent["files"]), 6500))
    elif recent["mean"] < best["mean"] - .00001:
        parts.append("This attempt regressed overall. Check its assumptions before "
                     "repeating it. Retain any independently useful insight.")
    return "\n".join(parts)


def improve(files, world, practice, api):
    practice = list(practice)
    calls = max(0, int(api.calls_left))
    if not calls:
        return files
    trials = max(0, int(api.trials_left))
    order = sample_order(practice)
    base = dict(files)
    use_initial = bool(order and not is_stub(base) and validate(base) is None
                       and trials >= (calls + 1) * min(20, len(order)))
    width, reserve = plan(len(order), trials, calls + int(use_initial))
    panel, rest = order[:width], order[width:]
    visible = panel if panel else order
    context = (SOLVER + "\nWORLD\n" + (world if isinstance(world, str) else dump(world))
               + "\n\nPRACTICE PROFILE\n" + profile([practice[i] for i in visible]))
    history = []
    best = None
    note = ""
    stalled = False
    if use_initial and panel:
        initial, _ = measure(api, base, practice, panel, "starting solver", 0)
        if initial is not None:
            history.append(initial)
            best = initial

    for turn in range(calls):
        remaining = min(calls - turn, max(0, int(api.calls_left)))
        if not remaining:
            break
        independent = bool(turn == 1 and remaining >= 3 and best is not None
                           and not best["error"] and not best["missing"]
                           and best["mean"] < .87 and not note)
        current = base if independent or best is None else best["files"]
        parts = [context]
        excluded = []
        available = max(0, api.trials_left - reserve)
        spare = max(0, available // width - remaining) if width else 0
        allowance = min(4, (spare + remaining - 1) // remaining)
        if allowance and (best is None or best["mean"] < .999999):
            parts.append(EXPERIMENT + f"\nUp to {allowance} additional versions can be tested now.")
        if best is not None and not independent:
            rival = choose_rival(best, history)
            feedback, excluded = diagnostics(best, practice, turn, history, rival)
            parts.append(feedback)
            parts.append(history_text(history, best))
            if rival and rival["family"] != best["family"]:
                gain = paired(best, rival)[4]
                if gain > .00001 or best["mean"] < .6 or rival["error"]:
                    parts.append("ALTERNATIVE IMPLEMENTATION FOR REFERENCE ONLY\n"
                                 + rival["label"] + "\n" + clip(show(rival["files"]), 14500))
            recent = feedback_for_recent(history, best, rival)
            if recent:
                parts.append(recent)
        if independent:
            hard = sorted(panel, key=lambda i: best["scores"][i])
            count = min(len(hard), max(3, len(hard) // 4))
            parts.append("Cases worth special attention from earlier testing:\n" +
                         examples(practice, hard[:count], turn, budget=7500))
            excluded = hard[:min(3, count)]
        sample = examples(practice, visible, turn, excluded,
                          22000 if best is None or independent else 9500)
        if sample:
            parts.append("PRACTICE EXAMPLES\n" + sample)
        parts.append("CURRENT FILES TO EDIT\n" + show(current))
        if note:
            parts.append(note)
        parts.append(strategy(remaining, best, independent, stalled))
        parts.append("Return complete changed files using the specified file blocks.")
        try:
            reply = api.ask("\n\n".join(parts))
        except Exception as exc:
            note = "The preceding request failed: " + clip(exc, 400)
            continue
        draft, problem = merge(current, reply)
        if problem:
            note = "The preceding proposed edit was unusable: " + problem
            if reply:
                note += "\nRejected reply excerpt for diagnosis:\n" + clip(reply, 5000)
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
        family = turn + 1
        candidates = [(draft, f"draft {family}")]
        candidates.extend((v, f"draft {family} variant {label}")
                          for v, label in variants(draft, allowance))
        for candidate, label in candidates:
            if any(d["files"] == candidate for d in history):
                continue
            if api.trials_left < width:
                break
            if tested and api.trials_left < reserve + width * remaining:
                break
            result, problem = measure(api, candidate, practice, panel, label, family)
            if result is None:
                note = "Evaluation failed: " + str(problem)
                if best is None:
                    base = draft
                break
            tested += 1
            history.append(result)
            if best is None or rank(result) > rank(best):
                best = result
            if best["mean"] >= .999999 and not best["error"] and not best["missing"]:
                break
        if not tested and not note:
            note = "That proposal duplicated an evaluated version. Try a substantive new improvement."
        stalled = previous is not None and best["mean"] <= previous["mean"] + .00001
        if (best and best["mean"] >= .999999 and not best["error"]
                and not best["missing"] and turn >= 1):
            # With spare calls, challenge a perfect development solver on some
            # fresh cases. Failures become actionable evidence for revision.
            if not rest or remaining <= 1:
                break
            future = remaining - 1
            capacity = (api.trials_left - future * width) // (len(history) + future)
            extra = rest[:max(0, min(capacity, max(4, width // 2)))]
            if not extra:
                break
            extensions = []
            for d in history:
                part, _ = measure(api, d["files"], practice, extra, d["label"], d["family"])
                if part is None:
                    break
                extensions.append(part)
            if len(extensions) != len(history):
                break
            for d, part in zip(history, extensions):
                d["scores"].update(part["scores"])
                d["outputs"].update(part["outputs"])
                d["missing"].update(part["missing"])
                d["error"] = d["error"] or part["error"]
                d["log"] = part["log"] or d["log"]
                d["mean"] = sum(d["scores"].values()) / len(d["scores"])
            panel = panel + extra
            rest = rest[len(extra):]
            width = len(panel)
            reserve = min(3 * len(rest), max(0, api.trials_left - future * width))
            visible = panel
            best = max(history, key=rank)
            if best["mean"] >= .999999 and not best["error"] and not best["missing"]:
                break
            context = (SOLVER + "\nWORLD\n" + (world if isinstance(world, str) else dump(world))
                       + "\n\nPRACTICE PROFILE\n" + profile([practice[i] for i in visible]))
            note = "Additional previously unseen practice cases revealed failures. Diagnose them."

    if not history:
        return base
    return expand_finalists(api, history, practice, rest)["files"]


def rewrite(files, record, api):
    budget = {"calls": 4, "trials": 400}
    if isinstance(record, dict) and isinstance(record.get("budget"), dict):
        for key in budget:
            value = record["budget"].get(key)
            if type(value) is int and value >= 0:
                budget[key] = value
    request = IMPROVER % budget
    request += "\n\nLAST JOB RECORD\n" + clip(dump(record), 12000)
    candidate = dict(files)
    feedback = ""
    rounds = max(0, int(api.calls_left))
    for turn in range(rounds):
        if api.calls_left <= 0:
            break
        if turn == 0:
            instruction = """Identify the highest-impact weakness in how this program
uses model reasoning, practice examples, experimental feedback and solver selection.
Make concrete general improvements while preserving useful existing behavior.
Consider what each fresh model session actually sees and how its proposal will be
tested. Keep changes proportional to the evidence. Ensure the recursive prompt and
file parser work when this program's own source is embedded in a response."""
        else:
            instruction = """Review the current proposed successor as a skeptical maintainer.
Mentally simulate the usual budget, malformed replies, execution failures, large and
small practice sets, tied scores and recursive rewriting. Check that a response
containing the program's own formatting instructions parses correctly. Verify budget
accounting, merging, entry points, selection logic and useful information flow.
Correct mistakes and strengthen the most consequential general improvement.
Return the final changed files relative to CURRENT PROGRAM."""
        prompt = "\n\n".join([request, "CURRENT PROGRAM\n" + show(candidate),
                              feedback, instruction])
        try:
            reply = api.ask(prompt)
        except Exception as exc:
            feedback = "The preceding request failed: " + clip(exc, 400)
            continue
        proposed, problem = merge(candidate, reply, True)
        if problem:
            feedback = "The preceding change failed validation: " + problem
            if reply:
                feedback += "\nExcerpt of rejected reply:\n" + clip(reply, 4500)
        else:
            candidate = proposed
            feedback = "The current program is the latest candidate and passes basic static validation."
    return candidate
