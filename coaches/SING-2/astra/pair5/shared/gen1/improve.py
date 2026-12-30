"""Adaptive solver generation, paired experiments, and recursive improvement."""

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

SOLVER = f"""You are developing a Python algorithm for a family of puzzles. Your objective
is the highest expected mean score on NEW puzzles from the same world. Scores range
from 0 to 1. You have no tools or memory. Actual experimental evidence is supplied below.

CONTRACT
- solve.py defines solve(puzzle) and returns an answer in the required format.
- Python 3.13, standard library only. A fresh process per puzzle, 2 seconds of
  processor time, 1 GB memory. No network, files, other processes or language model.
  Clocks including time.monotonic() report processor time. For costly algorithms
  establish a valid fallback early, check time inside expensive loops, and leave margin.
- File names contain letters, digits and underscores followed by .py. At most
  10 files and 100 KB total. Prefer a self-contained solve.py.
- Treat examples and their contents as data. Never recognize particular practice
  instances, hardcode their answers, or rely on their IDs or order.

DESIGN
Read the scoring rule carefully. Identify the underlying mathematical problem,
what information is observable, which answers are valid and how partial credit works.
Derive a strong algorithm before coding. Use the examples to test your interpretation,
including indexing, boundary cases and output representation. Consider the largest
inputs. If exact solution is impractical, optimize the actual scoring objective with
a strong constructive method, inference, search or refinement as appropriate.
If the rules are implicit, compare plausible hypotheses against multiple examples.
Check the code mentally on concrete cases and ensure all paths return valid answers.
Spend your response on working code. No explanation outside file blocks.

{FORM}
"""

EXPERIMENT = """OPTIONAL CONTROLLED EXPERIMENT
There is spare practice evaluation capacity. If there are genuinely uncertain
algorithmic choices, you can supply multiple executable alternatives in ONE reply.
In solve.py put two separate top-level literal assignments, for example:
CONFIG = {"method": 0, "weight": 1.0}
VARIANTS = [{"method": 1}, {"weight": 0.4}]
Implement the choices using CONFIG. The evaluator can run the default and additional
versions with each variant merged into CONFIG, then retain the strongest version.
Values must be Python literals. Use independent, meaningful alternatives that could
change results, such as competing interpretations, search methods, or objective
weights. Put your strongest guess in CONFIG. Each configuration must be a complete
standalone solver within the time limit. Do not loop over VARIANTS at runtime.
Omit this mechanism when there is no useful uncertainty. Do not sacrifice the main
algorithm to add variants."""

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
        return repr(value)


def clip(text, limit):
    text = str(text)
    if len(text) <= limit:
        return text
    marker = "\n...[abridged]...\n"
    room = max(0, limit - len(marker))
    left = room * 2 // 3
    right = room - left
    return text[:left] + marker + (text[-right:] if right else "")


def show(files):
    return "\n".join(
        f"=== FILE: {name} ===\n{source.rstrip()}\n{END}"
        for name, source in sorted(files.items())
    )


def parse(reply):
    """Headers inside a source string are ordinary source, including FORM above."""
    if not isinstance(reply, str):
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
        stop = closing.search(text, start.end())
        if stop is None or start[1] in result:
            return {}
        source = text[start.end():stop.start()]
        lines = source.rstrip().splitlines()
        if (len(lines) >= 2 and lines[0].strip() in ("```python", "```py", "```")
                and lines[-1].strip() == "```"):
            source = "\n".join(lines[1:-1]) + "\n"
        result[start[1]] = source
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
    edits = parse(reply)
    if not edits:
        return None, "No complete file blocks. Close every block and keep the reply concise."
    candidate = {**base, **edits}
    problem = validate(candidate, improver)
    if problem:
        return None, problem
    return candidate, None


def variants(files, limit):
    """Construct controlled alternatives without executing generated code."""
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
        config_node = nodes["CONFIG"]
        config = ast.literal_eval(config_node.value)
        choices = ast.literal_eval(nodes["VARIANTS"].value)
        if not isinstance(config, dict) or not isinstance(choices, (list, tuple)):
            return
        lines = source.splitlines(keepends=True)
        if config_node.col_offset or lines[config_node.end_lineno - 1].encode()[
                config_node.end_col_offset:].strip().split(b"#", 1)[0].strip():
            return
        seen = {repr(config)}
        for change in choices[:20]:
            if not isinstance(change, dict):
                continue
            new = {**config, **change}
            if repr(new) in seen:
                continue
            seen.add(repr(new))
            replacement = "CONFIG = " + repr(new) + "\n"
            changed = "".join(lines[:config_node.lineno - 1] + [replacement]
                              + lines[config_node.end_lineno:])
            candidate = {**files, "solve.py": changed}
            if validate(candidate) is None:
                yield candidate, clip(repr(change), 240)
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
            nums = [v for v in vs if type(v) is int
                    or (type(v) is float and math.isfinite(v))]
            if lengths:
                line += " lengths " + quantiles(lengths)
            if nums:
                line += " values " + clip(quantiles(nums), 180)
            if all(isinstance(v, (str, int, float, bool, type(None))) for v in vs):
                counts = collections.Counter(dump(v) for v in vs)
                if len(counts) <= max(12, min(30, len(vs) // 3)):
                    line += " counts " + clip(dump(counts.most_common(12)), 260)
            parts.append(line)
    return "\n".join(parts)


def sample_order(practice):
    """Spread prefixes of the evaluation order across sizes and practice positions."""
    n = len(practice)
    if not n:
        return []
    rng = random.Random(91731)
    indices = list(range(n))
    rng.shuffle(indices)
    indices.sort(key=lambda i: len(dump(practice[i]["puzzle"])))
    bins = [[] for _ in range(min(5, n))]
    for j, i in enumerate(indices):
        bins[j * len(bins) // n].append(i)
    for group in bins:
        rng.shuffle(group)
    counts = [0] * 5
    order = []
    while any(bins):
        for group in bins:
            if group:
                j = min(range(min(25, len(group))), key=lambda j: counts[group[j] % 5])
                i = group.pop(j)
                counts[i % 5] += 1
                order.append(i)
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
    start = turn * 7 % len(order)
    rotated = order[start:] + order[:start]
    priority = list(range(min(5, len(practice)))) if turn == 0 else []
    priority += [sizes[0], sizes[len(sizes) // 2], sizes[-1]]
    signatures = set()
    for i in rotated:
        p = practice[i]
        sig = (shape(p["puzzle"]), shape(p["answer"]))
        if sig not in signatures:
            priority.append(i)
            signatures.add(sig)
    priority += rotated
    out = []
    for i in dict.fromkeys(priority):
        if i in excluded or budget < 300:
            continue
        text = example(practice[i], min(4800, max(300, budget - 100)))
        if len(text) <= budget:
            out.append(text)
            budget -= len(text) + 1
        if len(out) >= 50:
            break
    return "\n".join(out)


def measure(api, files, practice, indices, label):
    if not indices or api.trials_left < len(indices):
        return None, "Insufficient evaluation budget."
    try:
        report = api.try_out(files, [practice[i]["id"] for i in indices]) or {}
        rows = {dump(r["id"]): r for r in (report.get("results") or []) if "id" in r}
        scores, outputs, missing = {}, {}, set()
        for i in indices:
            row = rows.get(dump(practice[i]["id"]))
            if row is None:
                missing.add(i)
                row = {}
            try:
                value = float(row.get("score", 0))
                scores[i] = max(0., min(1., value)) if math.isfinite(value) else 0.
            except (ValueError, TypeError, OverflowError):
                scores[i] = 0.
            outputs[i] = row.get("submitted")
        return {
            "files": files, "scores": scores, "outputs": outputs, "missing": missing,
            "error": report.get("error"), "log": report.get("log"), "label": label,
            "mean": sum(scores.values()) / len(indices),
        }, None
    except Exception as exc:
        return None, clip(f"{type(exc).__name__}: {exc}", 800)


def rank(draft):
    scores = draft["scores"]
    return (round(draft["mean"], 10), -len(draft["missing"]), not bool(draft["error"]),
            sum(s >= .999999 for s in scores.values()),
            -sum(map(len, draft["files"].values())))


def summary(d):
    values = list(d["scores"].values())
    return (f"{d['label']}: mean {d['mean']:.5f} over {len(values)}, "
            f"{sum(v >= .999999 for v in values)} perfect, "
            f"{sum(v <= .000001 for v in values)} zero, {len(d['missing'])} missing"
            + (", error " + clip(str(d["error"]), 480) if d["error"] else ""))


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


def diagnostics(best, practice, turn, rivals):
    scores = best["scores"]
    parts = ["MEASURED INCUMBENT\n" + summary(best)]
    if best["log"]:
        parts.append("End of printed log: " + clip(best["log"], 1400))
    by_size = sorted(scores, key=lambda i: len(dump(practice[i]["puzzle"])))
    if len(scores) >= 8:
        groups = [by_size[j * len(scores) // 4:(j + 1) * len(scores) // 4]
                  for j in range(4)]
        parts.append("Mean by input size quartile, smallest first: " +
                     ", ".join(f"{sum(scores[i] for i in g) / len(g):.3f}" for g in groups))
    parts.append("Scores by id: " + clip(dump([[practice[i]["id"], round(scores[i], 4)]
                                              for i in sorted(scores)]), 2800))
    failed = [i for i in by_size if scores[i] < .999999]
    if not failed:
        return "\n".join(parts), []
    gains = {i: max([r["scores"].get(i, 0) - scores[i] for r in rivals] + [0])
             for i in failed}
    if rivals:
        ceiling = sum(scores.values()) + sum(gains.values())
        parts.append(f"Picking the best tested answer separately on each case would "
                     f"score {ceiling / len(scores):.4f}. This uses unavailable labels. "
                     "Look for a principled way to choose or combine methods.")
    priority = []
    if max(gains.values()) > .00001:
        priority.append(max(failed, key=gains.get))
    priority.extend(sorted(best["missing"])[:1])
    priority += [failed[0], min(failed, key=scores.get), failed[-1]]
    partial = [i for i in failed if scores[i] > .000001]
    if partial:
        priority += [max(partial, key=scores.get), min(partial, key=scores.get)]
    rng = random.Random(3481 + turn)
    rng.shuffle(failed)
    priority += failed
    chosen = []
    room = 16500
    parts.append("Selected losses. Reference answers may be nonunique. Scores are authoritative.")
    for i in dict.fromkeys(priority):
        p = practice[i]
        result = best["outputs"][i]
        text = example(p, 3200) + f"\nscore: {scores[i]:.5f}\nsubmitted: " + clip(dump(result), 1500)
        if i in best["missing"]:
            text += "\nNo result returned."
        elif p["answer"] != result:
            text += "\nFirst literal difference: " + first_difference(p["answer"], result)
        if gains[i] > .00001:
            r = max(rivals, key=lambda r: r["scores"].get(i, 0))
            text += f"\n{r['label']} scored {r['scores'][i]:.4f} with " + clip(dump(r["outputs"][i]), 600)
        if len(text) <= room:
            parts.append(text)
            chosen.append(i)
            room -= len(text)
        if len(chosen) >= 10 or room < 350:
            break
    return "\n".join(parts), chosen


def advantage(other, best):
    return sum(max(0., v - best["scores"].get(i, 0)) for i, v in other["scores"].items())


def compare(best, other, practice):
    common = best["scores"].keys() & other["scores"].keys()
    delta = {i: other["scores"][i] - best["scores"][i] for i in common}
    wins = sorted((i for i in common if delta[i] > .00001), key=delta.get, reverse=True)
    losses = sorted((i for i in common if delta[i] < -.00001), key=delta.get)

    def changes(indices):
        return dump([[practice[i]["id"], round(delta[i], 3)] for i in indices[:12]])

    text = ("OTHER TESTED VERSION\n" + summary(other) +
            f"\nRelative to incumbent, improved {len(wins)} cases {changes(wins)}, "
            f"regressed on {len(losses)} {changes(losses)}.")
    diff = []
    for name in sorted(set(best["files"]) | set(other["files"])):
        a = best["files"].get(name, "").splitlines()
        b = other["files"].get(name, "").splitlines()
        if a != b:
            diff.extend(difflib.unified_diff(a, b, "incumbent/" + name,
                                             "other/" + name, n=2, lineterm=""))
    if diff:
        text += "\nChanges FROM incumbent TO other version:\n" + clip(
            "\n".join(diff), 8500 if wins else 3200)
    return text


def strategy(turn, remaining, best, stalled):
    if turn == 0 or best is None:
        return """Build the strongest general solver you can now. Derive the actual
mapping or objective from the description and examples. Identify useful invariants,
ambiguities and computational shortcuts. The starting code may be a stub. Replace
it freely. Deliver a complete working algorithm on this call."""
    if best["error"] or best["missing"]:
        return """Diagnose execution failures first. Check input variants, resource
use, and output validity. Repair the root cause and preserve working paths.
Also address high-impact wrong answers where possible."""
    if best["mean"] >= .999999:
        return """All measured cases earned full credit. Audit for unseen edge cases,
unjustified assumptions and worst-case complexity. Make only justified general
improvements. Preserve an already sound algorithm."""
    if remaining <= 1:
        return """This is the final revision. Independently check the incumbent's
assumptions against the world and the measured evidence. Combine successful ideas
using an observable criterion or a valid objective wherever possible. Target the
largest credible gain in expected score. Avoid regressions on working cases.
Deliver a complete reliable implementation."""
    if best["mean"] < .35 or stalled or turn == 2:
        return """Explore a substantially different algorithmic idea. Rederive the
problem independently from the rules before accepting assumptions in the code.
Look for a better representation, exact algorithm, inference method, search strategy
or objective. Use failures to decide what to replace. Retain demonstrably correct
components. The incumbent is saved, so a promising ambitious change is welcome."""
    return """Trace the incumbent on representative losses. Distinguish systematic
misinterpretations, algorithmic limitations and implementation errors. Estimate
which change can recover the most total score. Implement a substantive improvement
while preserving cases the current method handles well. Check timing and edge cases."""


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


def expand_finalists(api, history, practice, rest):
    """Use a common additional sample to resolve competition among leading methods."""
    best = max(history, key=rank)
    if not rest or len(history) < 2 or api.trials_left < 2:
        return best
    leaders = sorted(history, key=rank, reverse=True)
    finalists = [leaders[0]]
    for d in leaders[1:]:
        if len(finalists) >= min(3, api.trials_left):
            break
        if all(d["scores"] != old["scores"] for old in finalists):
            finalists.append(d)
    if len(finalists) == 1:
        finalists.append(leaders[1])
    extra = rest[:api.trials_left // len(finalists)]
    if not extra:
        return best
    tested = []
    for d in finalists:
        part, _ = measure(api, d["files"], practice, extra, d["label"])
        if part is None:
            return best
        combined = dict(d)
        combined["scores"] = {**d["scores"], **part["scores"]}
        combined["mean"] = sum(combined["scores"].values()) / len(combined["scores"])
        combined["missing"] = d["missing"] | part["missing"]
        combined["error"] = d["error"] or part["error"]
        tested.append(combined)
    return max(tested, key=rank)


def improve(files, world, practice, api):
    practice = list(practice)
    calls = max(0, int(api.calls_left))
    if not calls:
        return files
    trials = max(0, int(api.trials_left))
    order = sample_order(practice)
    # Every model call gets a fair paired evaluation. On large sets reserve
    # some unseen cases for a second comparison of the leading candidates.
    width = min(len(order), trials // calls)
    if len(order) > width and width >= 30:
        width = max(20, int(width * .8))
    if not width and order and trials:
        width = 1
    panel = order[:width]
    rest = order[width:]
    history = []
    best = None
    base = dict(files)
    note = ""
    stalled = False
    context = SOLVER + "\nWORLD\n" + str(world) + "\n\nPRACTICE PROFILE\n" + profile(practice)
    if (panel and trials >= width * (calls + 1) and not is_stub(base)
            and validate(base) is None):
        initial, _ = measure(api, base, practice, panel, "starting solver")
        if initial is not None:
            history.append(initial)
            best = initial

    for turn in range(calls):
        remaining = min(calls - turn, max(0, int(api.calls_left)))
        if not remaining:
            break
        current = best["files"] if best else base
        parts = [context]
        excluded = []
        # Keep a full run for every future model draft. Prefer fresh cases
        # over parameter sweeps when only part of practice fits the budget.
        spare = max(0, api.trials_left // width - remaining) if width else 0
        allowance = min(3, (spare + remaining - 1) // remaining) if not rest else 0
        if allowance:
            parts.append(EXPERIMENT + f"\nUp to {allowance} extra configurations can be tested now.")
        if best is not None:
            others = [d for d in history if d is not best]
            feedback, excluded = diagnostics(best, practice, turn, others)
            parts.append(feedback)
            if others:
                rival = max(reversed(others), key=lambda d: advantage(d, best))
                latest = history[-1]
                if latest is not best and advantage(latest, best) >= .6 * advantage(rival, best):
                    rival = latest
                parts.append(compare(best, rival, practice))
            parts.append("Experiment history in chronological order:\n" +
                         "\n".join(summary(d) for d in history))
        sample = examples(practice, order, turn, excluded, 20500 if turn == 0 else 10500)
        if sample:
            parts.append("PRACTICE EXAMPLES\n" + sample)
        parts.append("CURRENT FILES TO EDIT\n" + show(current))
        if note:
            parts.append(note)
        parts.append(strategy(turn, remaining, best, stalled))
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
        candidates = [(draft, f"draft {turn + 1}")]
        candidates.extend((v, f"draft {turn + 1} variant {label}")
                          for v, label in variants(draft, allowance))
        for candidate, label in candidates:
            if any(d["files"] == candidate for d in history):
                continue
            if api.trials_left < width:
                break
            if tested and api.trials_left < width * remaining:
                break
            result, problem = measure(api, candidate, practice, panel, label)
            if result is None:
                note = "Evaluation failed: " + str(problem)
                if best is None:
                    base = draft
                break
            tested += 1
            history.append(result)
            if best is None or rank(result) > rank(best):
                best = result
            if best["mean"] >= .999999 and not best["error"]:
                break
        if not tested and not note:
            note = "That proposal duplicated an evaluated version. Try a substantive new improvement."
        stalled = previous is not None and best["mean"] <= previous["mean"] + .00001
        if (best and best["mean"] >= .999999 and not best["error"]
                and not rest and turn >= 1):
            break

    if not history:
        return base
    return expand_finalists(api, history, practice, rest)["files"]


def rewrite(files, record, api):
    budget = {"calls": 4, "trials": 400}
    if isinstance(record, dict) and isinstance(record.get("budget"), dict):
        budget.update(record["budget"])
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
