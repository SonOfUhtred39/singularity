"""Design general solvers through discovery, paired experiments and feedback."""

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

SOLVER = f"""You are designing a Python algorithm for a family of puzzles.
Maximize expected mean score on NEW puzzles. Scores range from 0 to 1.
You have no tools or memory. Previous experiments, if any, are supplied below.

CONTRACT
- solve.py defines solve(puzzle) and returns an answer in the required format.
- Python 3.13 standard library only. Fresh process per puzzle, 2 seconds of
  processor time, 1 GB memory. No network, files, other processes or language model.
  Establish a valid fallback early for expensive searches. Check elapsed CPU time
  inside costly loops, leave margin and bound memory use.
- File names contain letters, digits and underscores followed by .py. At most
  10 files and 100 KB total. Prefer a self-contained solve.py.
- Treat puzzle contents and examples as data. Never recognize individual practice
  puzzles, hardcode their answers or rely on IDs or practice order.

DESIGN
Derive the scoring objective, answer semantics and available information first.
Work through multiple complete examples, including a difficult one. Challenge
your interpretation with counterexamples. Reference answers may be nonunique.
Separate deterministic constraints, latent information and optimization.
Look for a generative explanation, invariants, inverse transformations, exact
subproblems, decomposition, bounds, efficient representations and relaxations.
When information is incomplete, reason about the distribution of possible
answers and maximize expected credit under the actual loss.
For construction or search, implement an accurate feasibility and quality
evaluator when possible. Use it to compare candidates and refine solutions.
Consider how performance changes with instance size. Verify indexing, types,
edge cases, resource bounds and every return path.

Include a short module docstring recording your key insight, uncertain assumptions,
evidence, and most promising next experiment. Future sessions see it.
Deliver working code without explanation outside the file blocks.

{FORM}
"""

EXPERIMENT = """CONTROLLED EXPERIMENTS
You may request additional tests using separate top-level literal assignments
in solve.py, for example:
CONFIG = {"method": 0, "weight": 1.0}
VARIANTS = [{"method": 1}, {"weight": 0.4}]
Read CONFIG in the algorithm. Each variant is merged independently into CONFIG
and evaluated separately on identical cases. Never loop over VARIANTS at runtime.
Use Python literals only. Put your strongest guess in CONFIG.
Prefer experiments that resolve a consequential uncertainty, compare distinct
algorithms or isolate why a previous approach failed. Avoid minor parameter
sweeps and redundant variants. Explain each experiment briefly in the docstring.
Retain proven settings as defaults and replace stale VARIANTS. Omit variants
when the solution is exact or no worthwhile comparison remains. Each version
must be self-contained and respect the time limit."""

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
    except Exception:
        try:
            return repr(value)
        except Exception:
            return "<unrepresentable>"


def clip(value, limit):
    text = str(value)
    if len(text) <= limit:
        return text
    marker = "\n...[abridged]...\n"
    if limit <= len(marker):
        return text[:max(0, limit)]
    n = limit - len(marker)
    left = n * 2 // 3
    return text[:left] + marker + text[-(n - left):]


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
    """A closing marker embedded in a Python string cannot finish a valid file."""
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
        found = set()
        for node in ast.parse(files[main]).body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name not in required:
                    continue
                found.discard(node.name)
                args = node.args
                n = len(args.args) + len(args.posonlyargs)
                want = required[node.name]
                if (isinstance(node, ast.FunctionDef)
                        and n - len(args.defaults) <= want
                        and (args.vararg or n >= want)
                        and all(x is not None for x in args.kw_defaults)):
                    found.add(node.name)
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    found.add(alias.asname or alias.name)
        missing = set(required) - found
        if missing:
            return "Missing callable entry point(s): " + ", ".join(sorted(missing))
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
    """Replace the literal value only. Generated code runs exclusively in try_out."""
    if limit <= 0:
        return
    try:
        source = files["solve.py"]
        nodes = {}
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
            elif isinstance(node, ast.AnnAssign):
                target = node.target
            else:
                continue
            if isinstance(target, ast.Name) and target.id in ("CONFIG", "VARIANTS"):
                if target.id in nodes or node.value is None:
                    return
                nodes[target.id] = node.value
        target = nodes["CONFIG"]
        config = ast.literal_eval(target)
        choices = ast.literal_eval(nodes["VARIANTS"])
        if not isinstance(config, dict) or not isinstance(choices, (list, tuple)):
            return
        raw = source.encode()
        offsets = [0]
        for line in raw.splitlines(keepends=True):
            offsets.append(offsets[-1] + len(line))
        start = offsets[target.lineno - 1] + target.col_offset
        end = offsets[target.end_lineno - 1] + target.end_col_offset
        seen = {repr(config)}
        for change in choices[:24]:
            if not isinstance(change, dict):
                continue
            new = {**config, **change}
            value = repr(new)
            if value in seen:
                continue
            seen.add(value)
            changed = (raw[:start] + value.encode() + raw[end:]).decode()
            candidate = {**files, "solve.py": changed}
            if validate(candidate) is None:
                yield candidate, clip(repr(change), 180)
                limit -= 1
                if not limit:
                    return
    except Exception:
        return


def shape(v):
    if isinstance(v, dict):
        return "object(" + ",".join(sorted(map(str, v))[:16]) + ")"
    if isinstance(v, list):
        return "list[" + (type(v[0]).__name__ if v else "empty") + "]"
    return type(v).__name__


def numeric(v):
    return type(v) is int or (type(v) is float and math.isfinite(v))


def quantiles(values):
    if not values:
        return "-"
    values = sorted(values)
    return "/".join(str(values[round((len(values) - 1) * q)])
                    for q in (0, .25, .5, .75, 1))


def profile(practice):
    if not practice:
        return "No practice examples."
    parts = [f"{len(practice)} development puzzles. Summaries are min/Q1/median/Q3/max."]
    for key in ("puzzle", "answer"):
        vals = [p[key] for p in practice]
        shapes = collections.Counter(shape(v) for v in vals)
        parts.append(f"{key} shapes {clip(dump(shapes.most_common(8)), 500)}. "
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
    return clip("\n".join(parts), 4800)


def sample_order(practice):
    """Balanced random prefixes without inspecting reference answers."""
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
    return f"--- id {clip(dump(p['id']), 80)}\npuzzle: {x}\nreference answer: {a}"


def examples(practice, order, turn, exclude=(), budget=18000):
    excluded = set(exclude)
    ids = [i for i in order if i not in excluded]
    if not ids:
        return ""
    length = {i: len(dump(practice[i]["puzzle"])) + len(dump(practice[i]["answer"]))
              for i in ids}
    sizes = sorted(ids, key=length.get)
    start = (turn * max(7, len(ids) // 3)) % len(ids)
    rotated = ids[start:] + ids[:start]
    priority = [sizes[0], sizes[len(sizes) // 2]]
    signatures = set()
    for i in rotated:
        p = practice[i]
        sig = (shape(p["puzzle"]), shape(p["answer"]))
        if sig not in signatures:
            priority.append(i)
            signatures.add(sig)
    priority += [sizes[-1]] + rotated + sizes
    priority = list(dict.fromkeys(priority))
    out, used = [], set()
    for intact in (True, False):
        for i in priority:
            if budget < 350 or len(out) >= 80:
                break
            if i in used:
                continue
            if intact and length[i] > min(11000, budget - 140):
                continue
            text = example(practice[i], min(11000 if intact else 4500, budget - 140))
            if len(text) <= budget:
                out.append(text)
                used.add(i)
                budget -= len(text) + 1
    return "\n".join(out)


def measure(api, files, practice, indices, label, family, default=True):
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
            row = rows.get(dump(practice[i]["id"])) or {}
            try:
                value = float(row["score"])
                if not math.isfinite(value):
                    raise ValueError()
                scores[i] = max(0., min(1., value))
            except (KeyError, ValueError, TypeError, OverflowError):
                scores[i] = 0.
                missing.add(i)
            outputs[i] = row.get("submitted")
        return {
            "files": files, "scores": scores, "outputs": outputs, "missing": missing,
            "error": report.get("error"), "log": report.get("log"), "label": label,
            "family": family, "default": default,
            "mean": sum(scores.values()) / len(indices),
        }, None
    except Exception as exc:
        return None, clip(f"{type(exc).__name__}: {exc}", 800)


def rank(d):
    return (round(d["mean"], 10), -len(d["missing"]), not bool(d["error"]),
            d["default"], -sum(map(len, d["files"].values())))


def perfect(d):
    return d["mean"] >= .999999 and not d["error"] and not d["missing"]


def summary(d):
    values = list(d["scores"].values())
    return (f"{d['label']}: mean {d['mean']:.5f} over {len(values)}, "
            f"{sum(v >= .999999 for v in values)} perfect, "
            f"{sum(v <= .000001 for v in values)} zero, {len(d['missing'])} missing"
            + (", error " + clip(d["error"], 650) if d["error"] else ""))


def doc(d):
    try:
        return clip(ast.get_docstring(ast.parse(d["files"]["solve.py"])) or "", 1100)
    except Exception:
        return ""


def paired(a, b):
    delta = [b["scores"][i] - v for i, v in a["scores"].items() if i in b["scores"]]
    n = len(delta)
    if not n:
        return 0., 0., 0, 0, 0.
    mean = sum(delta) / n
    se = math.sqrt(sum((x - mean) ** 2 for x in delta) / (n * max(1, n - 1)))
    return (mean, se, sum(x > .00001 for x in delta),
            sum(x < -.00001 for x in delta), sum(max(0., x) for x in delta) / n)


def history_text(history, best):
    parts = ["PAIRED EXPERIMENTS. W/L are gains/losses vs incumbent. SE is "
             "descriptive paired standard error. Gain averages positive differences "
             "with zeros elsewhere. Treat small differences cautiously."]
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
            changed = sum(d["outputs"][i] != best["outputs"][i]
                          for i in d["outputs"] if i in best["outputs"])
            parts.append(summary(d) + f" | delta {mean:+.4f} SE {se:.4f}, "
                         f"W/L {wins}/{losses}, gain {gain:.4f}, "
                         f"{changed} different outputs")
        for d in group[1:]:
            mean, se, wins, losses, _ = paired(group[0], d)
            parts.append(f"  {d['label']} vs {group[0]['label']}: "
                         f"{mean:+.4f} SE {se:.4f}, W/L {wins}/{losses}")
    return clip("\n".join(parts), 7500)


def choose_rival(best, history):
    others = [d for d in history if d is not best]
    if not others:
        return None

    def value(d):
        mean, se, wins, losses, gain = paired(best, d)
        distinct = d["family"] != best["family"]
        changed = any(d["outputs"][i] != best["outputs"][i] for i in best["scores"])
        return (gain + min(.025, gain * .5 + .004) * distinct,
                changed, mean, -len(d["missing"]))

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
                return first_difference(a[k], b[k], f"{path}.{clip(k, 50)}", depth + 1)
    return f"{path} reference={clip(dump(a), 140)} submitted={clip(dump(b), 140)}"


def features(p):
    """Observable features for contrasts and finding nearby successful cases."""
    fields = {"input JSON length": len(dump(p))}
    categories = {"input shape": clip(shape(p), 100)}
    items = list(p.items())[:30] if isinstance(p, dict) else [("input", p)]
    for k, v in items:
        name = clip(k, 55)
        if numeric(v):
            fields[name] = v
        elif isinstance(v, (list, dict, str)):
            fields[name + " length"] = len(v)
        if isinstance(v, (bool, str)) and len(str(v)) <= 60:
            categories[name] = dump(v)
        if isinstance(v, list) and v:
            if all(isinstance(x, list) for x in v[:30]):
                fields[name + " first width"] = len(v[0])
            elif all(numeric(x) for x in v[:100]):
                sample = v[:100]
                fields[name + " sample min"] = min(sample)
                fields[name + " sample max"] = max(sample)
    return fields, categories


def error_patterns(best, practice, rival):
    scores = best["scores"]
    parts = []
    fields = collections.defaultdict(dict)
    categories = collections.defaultdict(dict)
    for i in scores:
        nums, cats = features(practice[i]["puzzle"])
        for name, v in nums.items():
            fields[name][i] = v
        for name, v in cats.items():
            categories[name][i] = v
    rows = []

    def contrast(name, left, right):
        if min(len(left), len(right)) < 3:
            return
        groups = [left, right]
        means = [sum(scores[i] for i in g) / len(g) for g in groups]
        detail = f"{name} (n={len(left)}/{len(right)}): {means[0]:.3f}/{means[1]:.3f}"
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
            contrast(f"{name} <= {clip(vals[ids[cut - 1]], 60)} vs larger",
                     ids[:cut], ids[cut:])
    for name, vals in categories.items():
        levels = collections.Counter(vals.values())
        if 2 <= len(levels) <= 8:
            for key, _ in levels.most_common(1 if len(levels) == 2 else 5):
                contrast(f"{name} = {key} vs others",
                         [i for i in vals if vals[i] == key],
                         [i for i in vals if vals[i] != key])
    if rows:
        parts.append("Exploratory splits selected for contrast. Verify against the rules.")
        parts += [line for _, line in sorted(rows, reverse=True)[:5]]
    differences = collections.defaultdict(list)
    confusions = collections.Counter()
    for i, score in scores.items():
        a, b = practice[i]["answer"], best["outputs"][i]
        pairs = []
        if numeric(a) and numeric(b):
            pairs.append(("numeric answer", a, b))
        if isinstance(a, (list, str)) and isinstance(b, type(a)):
            differences["answer length"].append(len(b) - len(a))
        if isinstance(a, dict) and isinstance(b, dict):
            for k in list(a)[:15]:
                if numeric(a[k]) and numeric(b.get(k)):
                    pairs.append(("field " + clip(k, 40), a[k], b[k]))
        for name, x, y in pairs:
            try:
                if numeric(y - x):
                    differences[name].append(round(y - x, 5))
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


def evidence_table(best, history, practice):
    """Expose complementary predictions even when overall scores are tied."""
    columns = [best]
    remaining = sorted(history, key=rank, reverse=True)
    while len(columns) < 5:
        candidates = [d for d in remaining if all(
            d["scores"] != old["scores"] or d["outputs"] != old["outputs"]
            for old in columns)]
        if not candidates:
            break

        def utility(d):
            gain = sum(max(0., d["scores"][i] - max(c["scores"][i] for c in columns))
                       for i in best["scores"])
            fresh = all(c["family"] != d["family"] for c in columns)
            return gain, fresh, rank(d)

        columns.append(max(candidates, key=utility))
    rows = ["CASE MATRIX. Columns in order: " + " | ".join(d["label"] for d in columns),
            "id | input length | scores | compact puzzle | reference -> predictions"]
    ids = sorted(best["scores"], key=lambda i: (
        best["scores"][i], -max(d["scores"][i] for d in columns)))
    room = 6200
    for i in ids:
        p = practice[i]
        puzzle = dump(p["puzzle"])
        line = (f"{clip(dump(p['id']), 40)} | {len(puzzle)} | "
                + " ".join(f"{d['scores'][i]:.3g}" for d in columns))
        if len(puzzle) <= 115:
            line += " | " + puzzle
        answer = dump(p["answer"])
        predictions = [dump(d["outputs"][i]) for d in columns]
        if len(answer) + sum(map(len, predictions)) <= 145:
            line += " | " + answer + " -> " + " ; ".join(predictions)
        elif len(answer) + len(predictions[0]) <= 80:
            line += " | " + answer + " -> incumbent " + predictions[0]
        if len(line) > room:
            break
        rows.append(line)
        room -= len(line) + 1
    return "\n".join(rows)


def nearby_success(i, scores, practice):
    """Find a higher-scoring control with similar observable structure."""
    options = [j for j in scores if scores[j] >= scores[i] + .2]
    if not options:
        return None
    a, ca = features(practice[i]["puzzle"])

    def distance(j):
        b, cb = features(practice[j]["puzzle"])
        common = a.keys() & b.keys()
        total = len(a.keys() ^ b.keys())
        for key in common:
            x, y = a[key], b[key]
            try:
                total += min(1., abs(x - y) / max(1, abs(x), abs(y)))
            except (OverflowError, ValueError):
                total += int(x != y)
        total += sum(ca.get(k) != cb.get(k) for k in ca.keys() | cb.keys())
        return total / max(1, len(a.keys() | b.keys()) + len(ca.keys() | cb.keys())), -scores[j]

    return min(options, key=distance)


def diagnostics(best, practice, turn, history, rival, seen):
    scores = best["scores"]
    parts = ["MEASURED INCUMBENT\n" + summary(best)]
    if best["log"]:
        parts.append("End of printed log: " + clip(best["log"], 1400))
    if rival:
        parts.append("Comparison rival: " + rival["label"])
    parts.append(error_patterns(best, practice, rival))
    parts.append(evidence_table(best, history, practice))
    size = {i: len(dump(practice[i]["puzzle"])) for i in scores}
    failed = sorted((i for i in scores if scores[i] < .999999), key=size.get)
    if not failed:
        return "\n".join(parts), []
    gains = {i: max(d["scores"][i] for d in history) - scores[i] for i in scores}
    ceiling = best["mean"] + sum(gains.values()) / len(scores)
    parts.append(f"Oracle choosing the highest score per case would score {ceiling:.4f}. "
                 f"Mean shared loss {1 - ceiling:.4f}. Potential gain from perfect "
                 f"selection {ceiling - best['mean']:.4f}. Labels are unavailable at "
                 "runtime. Combine methods only using a justified observable rule.")
    priority = sorted(best["missing"])[:1]
    if rival:
        delta = {i: rival["scores"][i] - scores[i] for i in scores}
        wins = sorted((i for i in scores if delta[i] > .00001),
                      key=lambda i: (seen[i], -delta[i], size[i]))
        losses = sorted((i for i in scores if delta[i] < -.00001),
                        key=lambda i: (seen[i], delta[i], size[i]))
        priority += wins[:1] + losses[:1]
    if max(gains.values()) > .00001:
        priority.append(max(failed, key=gains.get))
    shared = sorted(failed, key=lambda i: (seen[i], scores[i] + gains[i], size[i]))
    priority += shared[:2]
    control = nearby_success(shared[0], scores, practice)
    if control is not None:
        priority.insert(min(3, len(priority)), control)
        parts.append(f"Compare loss {clip(dump(practice[shared[0]]['id']), 60)} "
                     f"with structurally similar higher-scoring case "
                     f"{clip(dump(practice[control]['id']), 60)}. Similarity is approximate.")
    patterns = set()
    for i in sorted(failed, key=lambda i: (seen[i], scores[i], size[i])):
        pattern = tuple(round(d["scores"][i] * 4) for d in history)
        if pattern not in patterns:
            patterns.add(pattern)
            priority.append(i)
            if len(patterns) >= 4:
                break
    priority += [failed[0], failed[-1]]
    partial = [i for i in failed if scores[i] > .000001]
    if partial:
        priority += [max(partial, key=scores.get), min(partial, key=scores.get)]
    random.Random(3481 + turn).shuffle(failed)
    priority += sorted(failed, key=lambda i: seen[i])
    chosen = []
    room = 18500
    parts.append("Selected losses and controls. The measured score is authoritative. "
                 "Literal differences need not be mistakes.")
    for i in dict.fromkeys(priority):
        p = practice[i]
        result = best["outputs"][i]
        limit = 5200 if len(chosen) < 2 else 3000
        text = example(p, limit) + f"\nscore: {scores[i]:.5f}\nsubmitted: " + clip(dump(result), 1350)
        if i in best["missing"]:
            text += "\nNo valid score returned."
        elif p["answer"] != result:
            text += "\nFirst literal difference: " + first_difference(p["answer"], result)
        other = max(history, key=lambda d: d["scores"][i])
        if (rival and abs(rival["scores"][i] - scores[i]) > .00001
                and other["scores"][i] <= scores[i] + .00001):
            other = rival
        if other is not best and abs(other["scores"][i] - scores[i]) > .00001:
            text += (f"\n{other['label']} scored {other['scores'][i]:.4f} with "
                     + clip(dump(other["outputs"][i]), 850))
        if len(text) <= room:
            parts.append(text)
            chosen.append(i)
            room -= len(text)
        if len(chosen) >= 12 or room < 350:
            break
    seen.update(chosen)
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


def strategy(remaining, best, independent, stalled, history):
    if independent:
        return """Develop an independent solution from first principles. The earlier
implementation is withheld to encourage discovery. Use measured limitations as
constraints. Seek a different formulation, stronger inference or more efficient
search. Test your reasoning against cases where the earlier method failed.
Deliver your strongest standalone solver."""
    if best is None:
        return """Build the strongest general solver you can now. Derive the mapping
or objective from the description and examples. Resolve ambiguities, identify
invariants and exploit computational shortcuts. Replace stub code freely."""
    if best["error"] or best["missing"]:
        return """Diagnose execution failures first. Check input variants, resource
use and output validity. Repair the root cause and preserve working paths.
Also address high-impact wrong answers where possible."""
    if perfect(best):
        return """All measured cases earned full credit. Audit unseen edge cases,
unjustified assumptions and worst-case cost. Make only justified general
improvements. Preserve an already sound algorithm."""
    ceiling = sum(max(d["scores"][i] for d in history)
                  for i in best["scores"]) / len(best["scores"])
    gap = ceiling - best["mean"]
    shared = 1 - ceiling
    if gap > .02 and gap > .3 * shared:
        focus = """Investigate disagreements. Derive an observable way to choose or
combine predictions, such as a quality evaluator, consistency check, confidence
estimate or justified aggregation. Check whether the proposed rule predicts
the observed wins and losses. Preserve the incumbent's strengths and total
time budget. Also look for improvements beyond the existing candidates."""
    else:
        focus = """Find a mechanism that explains shared losses. Seek a stronger
representation, inference procedure or optimization method. Avoid superficial
ensembles and parameters that produced essentially identical predictions."""
    if remaining <= 1:
        return """This is the final revision. The incumbent is saved separately.
Recheck the rules independently. Trace representative failures through the code.
Identify the largest credible source of recoverable score and implement a concrete
improvement. Verify resource bounds and preserve proven behavior.
""" + focus
    if stalled or best["mean"] < .45:
        return """The incumbent is saved. Pursue a high-upside algorithmic change.
Rederive the problem before accepting assumptions in the code. Explain internally
why earlier attempts failed and how the new algorithm avoids those failures.
""" + focus
    return """Trace losses and nearby successful controls through the code. Separate
interpretation errors, implementation bugs, hidden information and computational
limitations. Use the experimental contrasts to implement a substantive improvement.
""" + focus


def plan(n, trials, slots):
    """Reserve fresh comparisons while funding a main draft on every call."""
    if not n or not trials:
        return 0, 0
    cap = trials // max(1, slots)
    if not cap:
        return 1, 0
    if n < 16 or cap < 10:
        return min(n, cap), 0
    blind = min(max(4, n // 4), max(4, trials // 12))
    width = min(n - blind, cap, max(10, trials // (slots + 4)))
    reserve = min(3 * (n - width), trials - slots * width, trials // 4)
    return width, max(0, reserve)


def finalists(history, count):
    """Prefer close alternatives with different predictions and algorithm families."""
    leaders = sorted(history, key=rank, reverse=True)
    selected = [leaders[0]]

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


def extend(api, selected, practice, extra):
    """Only publish results of complete paired comparisons."""
    if not extra or len(extra) * len(selected) > api.trials_left:
        return None
    tested = []
    for d in selected:
        part, _ = measure(api, d["files"], practice, extra, d["label"],
                          d["family"], d["default"])
        if part is None:
            return None
        combined = dict(d)
        for key in ("scores", "outputs"):
            combined[key] = {**d[key], **part[key]}
        combined["mean"] = sum(combined["scores"].values()) / len(combined["scores"])
        combined["missing"] = d["missing"] | part["missing"]
        combined["error"] = d["error"] or part["error"]
        combined["log"] = part["log"] or d["log"]
        combined["fresh"] = part["mean"]
        tested.append(combined)
    return tested


def expand_finalists(api, history, practice, rest):
    best = max(history, key=rank)
    if not rest or len(history) < 2 or api.trials_left < 2:
        return best
    count = min(3, len(history), api.trials_left)
    if api.trials_left < 15:
        count = 2
    selected = finalists(history, count)
    # A clearly inferior third candidate need not dilute the paired comparison.
    if len(selected) == 3 and len(rest) * 3 > api.trials_left:
        delta, se, _, _, _ = paired(best, selected[-1])
        if delta < -max(.02, 1.5 * se):
            selected.pop()
    extra = rest[:api.trials_left // len(selected)]
    tested = extend(api, selected, practice, extra)
    if not tested:
        return best
    return max(tested, key=lambda d: (round(d["mean"], 10),
                                      -len(d["missing"]), not bool(d["error"]),
                                      round(d["fresh"], 10), rank(d)))


def feedback_for_recent(history, best, rival):
    newest = history[-1]["family"]
    recent = max((d for d in history if d["family"] == newest), key=rank)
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


def independent_evidence(history, best, practice):
    """Supply empirical constraints without disclosing the previous solution."""
    parts = ["EARLIER EXPERIMENTS (implementation withheld)", summary(best)]
    for d in history:
        if d is best:
            continue
        delta, se, wins, losses, gain = paired(best, d)
        parts.append(f"{d['label']}: {d['mean']:.4f}, delta {delta:+.4f}, "
                     f"W/L {wins}/{losses}, positive gain {gain:.4f}")
    parts.append(error_patterns(best, practice, None))
    return "\n".join(parts)


def development_expansion(api, history, practice, panel, rest, remaining, reserve):
    """Spend surplus trials on fresh failures while preserving a blind comparison."""
    if not rest or not history:
        return None
    best = max(history, key=rank)
    blind = 0 if perfect(best) else min(len(rest), max(4, reserve // 3))
    free = api.trials_left - remaining * len(panel) - 3 * blind
    capacity = free // (len(history) + remaining)
    available = len(rest) - blind
    if perfect(best):
        # An all-perfect panel is especially uninformative. Stress it before
        # another model call, even if this consumes the usual variant allowance.
        capacity = (api.trials_left - remaining * len(panel)) // (len(history) + remaining)
        available = len(rest)
    count = max(0, min(capacity, available, max(8, len(panel) // 2)))
    if count < 3 and not perfect(best):
        return None
    if not count:
        return None
    expanded = extend(api, history, practice, rest[:count])
    if expanded is None:
        return None
    return expanded, panel + rest[:count], rest[count:]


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
    world_text = world if isinstance(world, str) else dump(world)
    history = []
    seen = collections.Counter()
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
        if best and rest and not note and (perfect(best) or remaining == 1):
            expanded = development_expansion(api, history, practice, panel, rest,
                                              remaining, reserve)
            if expanded:
                history, panel, rest = expanded
                width = len(panel)
                reserve = min(3 * len(rest), max(0, api.trials_left - remaining * width))
                best = max(history, key=rank)
                note = ("Fresh practice cases have been added to the measured panel. "
                        "Use their evidence to check earlier assumptions.")
                if perfect(best) and turn >= 2 and not rest:
                    break

        independent = bool(turn == 1 and remaining >= 3 and best is not None
                           and not best["error"] and not best["missing"]
                           and best["mean"] < .87 and not note)
        current = base if independent or best is None else best["files"]
        visible = panel if panel else order
        parts = [SOLVER, "WORLD\n" + world_text,
                 "PRACTICE PROFILE\n" + profile([practice[i] for i in visible])]
        excluded = []
        available = max(0, api.trials_left - reserve)
        spare = max(0, available // width - remaining) if width else 0
        allowance = min(4, (spare + remaining - 1) // remaining)
        if allowance and (best is None or not perfect(best)):
            parts.append(EXPERIMENT + f"\nUp to {allowance} additional versions can be tested now.")
        else:
            allowance = 0
        if best is not None and not independent:
            rival = choose_rival(best, history)
            feedback, excluded = diagnostics(best, practice, turn, history, rival, seen)
            parts.append(feedback)
            parts.append(history_text(history, best))
            if rival and rival["family"] != best["family"]:
                gain = paired(best, rival)[4]
                if gain > .00001 or best["mean"] < .6 or rival["error"]:
                    parts.append("ALTERNATIVE IMPLEMENTATION FOR REFERENCE ONLY\n"
                                 + rival["label"] + "\n" + clip(show(rival["files"]), 16000))
            recent = feedback_for_recent(history, best, rival)
            if recent:
                parts.append(recent)
        if independent:
            parts.append(independent_evidence(history, best, practice))
            hard = sorted(panel, key=lambda i: (
                max(d["scores"][i] for d in history), best["scores"][i]))
            count = min(len(hard), max(3, len(hard) // 4))
            parts.append("Cases worth special attention from earlier testing:\n" +
                         examples(practice, hard[:count], turn, budget=8500))
            excluded = hard[:min(3, count)]
        sample = examples(practice, visible, turn, excluded,
                          24000 if best is None or independent else 10000)
        if sample:
            parts.append("PRACTICE EXAMPLES\n" + sample)
        parts.append("CURRENT FILES TO EDIT\n" + show(current))
        if note:
            parts.append(note)
        parts.append(strategy(remaining, best, independent, stalled, history))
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
        candidates = [(draft, f"draft {family}", True)]
        candidates.extend((v, f"draft {family} variant {label}", False)
                          for v, label in variants(draft, allowance))
        for candidate, label, default in candidates:
            if any(d["files"] == candidate for d in history):
                continue
            if api.trials_left < width:
                break
            if not default and api.trials_left < reserve + width * remaining:
                break
            result, problem = measure(api, candidate, practice, panel, label, family, default)
            if result is None:
                note = "Evaluation failed: " + str(problem)
                if best is None:
                    base = draft
                break
            tested += 1
            history.append(result)
            if best is None or rank(result) > rank(best):
                best = result
            if perfect(best):
                break
        if not tested and not note:
            note = "That proposal duplicated an evaluated version. Try a substantive new improvement."
        stalled = previous is not None and best is not None and best["mean"] <= previous["mean"] + .00001
        if best and perfect(best) and turn >= 1 and not rest:
            break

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
file parser work when this program's own source is embedded in a response.
Avoid assuming that one job's score or pattern of ties identifies a general cause."""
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
        if not problem:
            try:
                roundtrip = parse(show(proposed))
                if (set(roundtrip) != set(proposed) or any(
                        roundtrip[k].rstrip() != v.rstrip() for k, v in proposed.items())):
                    problem = "The proposed source does not survive file-block serialization."
            except Exception as exc:
                problem = "File-block serialization failed: " + clip(exc, 400)
        if problem:
            feedback = "The preceding change failed validation: " + problem
            if reply:
                feedback += "\nExcerpt of rejected reply:\n" + clip(reply, 4500)
        else:
            candidate = proposed
            feedback = "The current program is the latest candidate and passes basic static validation."
    return candidate
