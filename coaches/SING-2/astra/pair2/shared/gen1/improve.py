"""Budget-aware algorithm search, paired evaluation and recursive improvement."""

import ast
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

SOLVER = f"""You are designing a Python algorithm for a new puzzle world.
Maximize expected mean score on NEW puzzles. Each earns between 0 and 1.
The practice examples are evidence about the rules and scoring. Never
memorize puzzles, identify practice instances, or exploit the evaluator.

- solve.py must define solve(puzzle) and return the answer.
- Each puzzle runs in a fresh Python 3.13 process with 2 seconds of processor
  time and 1 GB memory. Standard library only, no model, network, files, or
  other processes. Clocks including time.monotonic() measure processor time.
- For potentially expensive searches, obtain a valid answer early, check
  a deadline frequently, and allow a safety margin for returning the answer.
- At most 10 files, 100 KB combined. Filenames use letters, digits and
  underscores followed by .py. Include all imports and helpers.

Before writing code, reason carefully about the actual scoring rule, input
distribution, output contract and computational bottleneck. Work through
concrete examples. Derive useful structure beyond the obvious baseline.
Consider exact algorithms, exploiting constraints, decomposition, efficient
representations, incremental scoring, inference and approximation as applicable.
For optimization, try to evaluate candidate answers internally using the real
objective. For inference, test competing hypotheses against the evidence.
For search, spend the available time where it has the highest expected payoff.
Multiple valid answers may differ from the reference. Preserve validity and
partial credit. Check boundary cases, termination, indexing, types and scaling.
Do not let optional features displace the strongest core algorithm.

Begin solve.py with a short comment describing the algorithm and its main
assumption or limitation. This helps subsequent reviewers understand it.
If a meaningful algorithmic choice is uncertain, you may implement two or
three configurations controlled by exactly one top-level line like
TUNE = 0  # variants: 3
The evaluator can test different constant values starting at zero. Make zero
your strongest default, and ensure every configuration independently fits the
time limit. Skip this feature if the alternatives lack a good rationale.
Do not print diagnostics.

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


def dump(value):
    try:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                          default=str)
    except Exception:
        return str(value)


def clip(value, limit):
    s = str(value)
    if len(s) <= limit:
        return s
    if limit < 60:
        return s[:max(0, limit)]
    marker = " ... [middle omitted] ... "
    n = limit - len(marker)
    a = 2 * n // 3
    return s[:a] + marker + s[-(n - a):]


def show(files):
    return "\n".join(f"=== FILE: {name} ===\n{source.rstrip()}\n{END}"
                     for name, source in sorted(files.items()))


def parse_files(reply):
    if not isinstance(reply, str):
        return {}
    reply = reply.replace("\r\n", "\n").replace("\r", "\n")
    pattern = (r"^=== FILE: (\S+) ===[ \t]*\n(.*?)^"
               + re.escape(END) + r"[ \t]*$")
    out = {}
    for name, source in re.findall(pattern, reply, re.M | re.S):
        source = source.strip("\n")
        lines = source.splitlines()
        if (len(lines) >= 2 and lines[0].strip() in ("```python", "```py", "```")
                and lines[-1].strip() == "```"):
            source = "\n".join(lines[1:-1])
        out[name] = source + "\n"
    return out


def validate(files, self_mode=False):
    required = "improve.py" if self_mode else "solve.py"
    if required not in files:
        return "Missing " + required
    if len(files) > 10:
        return "More than 10 files"
    total = 0
    for name, source in files.items():
        if not re.fullmatch(r"[A-Za-z0-9_]+\.py", name):
            return f"Invalid filename {name!r}"
        if self_mode and not name.startswith("improve"):
            return f"Improver filename must start with improve: {name}"
        try:
            total += len(source.encode("utf-8"))
            tree = ast.parse(source, filename=name)
            compile(tree, name, "exec")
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
    if total > 100000:
        return "Combined source exceeds 100 KB"
    return None


def read_reply(reply, base, self_mode=False):
    changes = parse_files(reply)
    if not changes and isinstance(reply, str):
        blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", reply, re.S)
        source = blocks[0] if len(blocks) == 1 else reply.strip()
        fn = "improve" if self_mode else "solve"
        if re.search(r"(?m)^def " + fn + r"\s*\(", source):
            changes = {fn + ".py": source + "\n"}
    if not changes:
        return None, "No complete files found. Follow the file delimiters exactly."
    draft = {**base, **changes}
    problem = validate(draft, self_mode)
    if problem:
        return None, problem
    return draft, None


def key(files):
    return tuple(sorted(files.items()))


def variants(files):
    source = files["solve.py"]
    pattern = (r"(?m)^TUNE[ \t]*=[ \t]*([0-9]+)[ \t]*"
               r"#[ \t]*variants:[ \t]*([23])[ \t]*$")
    match = re.search(pattern, source)
    if not match:
        return []
    # Do not change an example inside a string or a commented-out block.
    line = source.count("\n", 0, match.start()) + 1
    tree = ast.parse(source)
    if not any(isinstance(node, ast.Assign) and node.lineno == line
               and len(node.targets) == 1
               and isinstance(node.targets[0], ast.Name)
               and node.targets[0].id == "TUNE" for node in tree.body):
        return []
    out = []
    for i in range(int(match[2])):
        if str(i) == match[1]:
            continue
        changed = source[:match.start(1)] + str(i) + source[match.end(1):]
        out.append({**files, "solve.py": changed})
    return out


def interleave(groups):
    return [g[j] for j in range(max(map(len, groups), default=0))
            for g in groups if j < len(g)]


def split_practice(practice, calls, trials):
    """Choose a shared development set and a genuinely unseen comparison set."""
    n = len(practice)
    rng = random.Random(314159)
    groups = [[] for _ in range(5)]
    for i in range(n):
        groups[i % 5].append(i)
    for g in groups:
        rng.shuffle(g)
    order = interleave(groups)
    if not n or not trials or not calls:
        return [], order
    if trials < calls:
        return order[:1], order[1:]
    # For ordinary-sized practice sets, reserve roughly a quarter for
    # selection. For large sets, leave room to compare at least two finalists.
    if n >= 15 and calls >= 2 and trials >= 3 * calls:
        target = n - max(3, round(n * .25))
        size = min(target, max(1, trials // (calls + 1)))
        size = min(size, max(1, (trials - 2) // calls))
    else:
        size = min(n, trials // calls)
    size = max(1, min(n, size))
    return order[:size], order[size:]


def display_order(indices, data, offset=0):
    groups = [[] for _ in range(5)]
    for i in indices:
        groups[i % 5].append(i)
    for g in groups:
        g.sort(key=lambda i: len(data[i][0]))
        if len(g) > 2:
            middle = len(g) // 2
            g[:] = [g[middle], g[0], g[-1]] + g[1:middle] + g[middle + 1:-1]
        if g:
            pos = offset % len(g)
            g[:] = g[pos:] + g[:pos]
    return interleave(groups)


def number(row):
    try:
        x = float(row.get("score", 0))
        return min(1.0, max(0.0, x)) if math.isfinite(x) else 0.0
    except (TypeError, ValueError, OverflowError, AttributeError):
        return 0.0


def evaluate(api, files, indices, practice, label):
    ids = [practice[i]["id"] for i in indices]
    try:
        report = api.try_out(files, ids)
        rows = {r["id"]: r for r in (report.get("results") or [])
                if isinstance(r, dict) and "id" in r}
        error = report.get("error")
        log = report.get("log")
    except Exception as exc:
        rows, error, log = {}, str(exc), ""
    by_index = {i: rows[practice[i]["id"]] for i in indices
                if practice[i]["id"] in rows}
    scores = {i: number(by_index.get(i, {})) for i in indices}
    return dict(files=files, rows=by_index, scores=scores, label=label,
                mean=sum(scores.values()) / max(1, len(indices)),
                error=error, log=log, missing=len(indices) - len(by_index))


def rank(c):
    return (round(c["mean"], 10), -c["missing"], not bool(c["error"]),
            -sum(map(len, c["files"].values())))


def gains(a, b):
    return sum(max(0.0, x - b["scores"].get(i, 0.0))
               for i, x in a["scores"].items())


def summary(c):
    scores = list(c["scores"].values())
    s = (f'{c["label"]}: mean {c["mean"]:.5f}, '
         f'{sum(x >= .999999 for x in scores)}/{len(scores)} full, '
         f'{sum(x <= .000001 for x in scores)} zero')
    if c["missing"]:
        s += f', {c["missing"]} missing'
    if c["error"]:
        s += ", first error " + clip(c["error"], 650)
    return s


def method(c):
    source = c["files"]["solve.py"]
    lines = []
    for line in source.splitlines()[:12]:
        if line.lstrip().startswith("#"):
            lines.append(line.strip("# "))
        elif line.strip():
            break
    return clip(" ".join(lines), 400)


def example(i, data, limit, primary=None, other=None):
    q, a = data[i]
    fields = [("puzzle", q), ("reference", a)]
    title = f"--- example {i + 1}, difficulty position {i % 5 + 1}"
    for c in (primary, other):
        if c is None:
            continue
        row = c["rows"].get(i)
        title += f', {c["label"]}={c["scores"].get(i, 0):.5g}'
        if row is None:
            title += " (missing)"
        else:
            fields.append((c["label"] + " submitted", dump(row.get("submitted"))))
    lengths = [0] * len(fields)
    available = max(300, limit - len(title) - 25 * len(fields))
    for k, j in enumerate(sorted(range(len(fields)), key=lambda j: len(fields[j][1]))):
        lengths[j] = min(len(fields[j][1]), max(65, available // (len(fields) - k)))
        available -= lengths[j]
    return title + "\n" + "\n".join(
        label + ": " + clip(value, length)
        for (label, value), length in zip(fields, lengths))


def examples(indices, data, budget, count, primary=None, other=None):
    """Prefer complete examples and retain room for contrasting evidence."""
    indices = list(dict.fromkeys(indices))[:count]
    parts = []
    for j, i in enumerate(indices):
        if budget < 320:
            break
        left = len(indices) - j
        cap = min(10000, max(450, budget // min(4, left)))
        full = len(data[i][0]) + len(data[i][1]) + 100
        if full <= min(9500, budget - 350 * min(3, left - 1)):
            cap = max(cap, full)
        cap = min(cap, budget)
        alt = other if (other and primary and
                        other["scores"].get(i, 0) > primary["scores"].get(i, 0) + .001) else None
        piece = example(i, data, cap, primary, alt)
        parts.append(piece)
        budget -= len(piece) + 1
    return "\n".join(parts)


def failure_order(best, indices, data, other=None, turn=0):
    scores = best["scores"]
    failed = [i for i in indices if scores[i] < .999999]
    groups = [[] for _ in range(5)]
    for i in failed:
        groups[i % 5].append(i)
    for g in groups:
        g.sort(key=lambda i: (scores[i], len(data[i][0])))
        if len(g) > 1 and turn > 1:
            k = (turn - 1) % len(g)
            g[:] = g[k:] + g[:k]
    selected = []
    if other:
        delta = lambda i: other["scores"][i] - scores[i]
        selected.extend(sorted((i for i in failed if delta(i) > .001),
                               key=delta, reverse=True)[:3])
    missing = [i for i in failed if i not in best["rows"]]
    selected.extend(missing[:1])
    partial = [i for i in failed if scores[i] > .000001]
    if partial:
        selected.extend([min(partial, key=scores.get), max(partial, key=scores.get)])
    selected.extend(interleave(groups))
    return list(dict.fromkeys(selected))


def alternative_source(best, other):
    different = {n: s for n, s in other["files"].items()
                 if best["files"].get(n) != s}
    if not different:
        return ""
    full = show(different)
    changes = []
    for name, source in different.items():
        changes.extend(difflib.unified_diff(
            best["files"].get(name, "").splitlines(), source.splitlines(),
            fromfile="best/" + name, tofile="alternative/" + name,
            n=3, lineterm=""))
    patch = "\n".join(changes)
    if patch and len(patch) < min(12000, len(full) * .7):
        return "Differences from current best to alternative:\n" + patch
    if len(full) <= 16500:
        return "Alternative source for comparison only:\n" + full
    return "Alternative source excerpts:\n" + clip(full, 8000)


def diagnostics(best, history, indices, data, turn):
    others = [c for c in history if c is not best]
    other = max(others, key=lambda c: gains(c, best), default=None)
    if other and gains(other, best) < .005:
        other = None
    parts = ["MEASURED RESULTS on identical practice inputs. Missing results count as zero."]
    for c in history[-12:]:
        line = summary(c)
        if c is not best:
            line += (f' | gained {gains(c, best):.3f}, lost {gains(best, c):.3f}'
                     " total points against best")
        idea = method(c)
        if idea:
            line += "\n  " + idea
        parts.append(line)
    parts.extend(["CURRENT BEST, the base for your reply: " + summary(best),
                  show(best["files"])])
    if best["log"]:
        parts.append("End of its printed log: " + clip(best["log"], 1300))
    buckets = []
    for level in range(5):
        values = [best["scores"][i] for i in indices if i % 5 == level]
        if values:
            buckets.append([level + 1, len(values), round(sum(values) / len(values), 4)])
    parts.append("Best [difficulty position,count,mean]: " + dump(buckets))
    table = [[i + 1, len(data[i][0]), round(best["scores"][i], 4)]
             for i in sorted(indices)]
    parts.append("Best [example number,input characters,score]: " + clip(dump(table), 3000))
    failed = failure_order(best, indices, data, other, turn)
    if failed:
        parts.append("Selected losses. Compare actual answers with references and scores.")
        parts.append(examples(failed, data, 17000, 10, best, other))
    if other:
        wins = [[i + 1, round(best["scores"][i], 4), round(other["scores"][i], 4)]
                for i in indices if other["scores"][i] > best["scores"][i] + .001]
        parts.append(f'Complementary candidate {other["label"]} wins on '
                     "[example,best,alternative]: " + clip(dump(wins), 1600))
        parts.append(alternative_source(best, other))
        parts.append("Omitted files inherit from CURRENT BEST, never the alternative.")
    return "\n\n".join(parts), set(failed[:10])


def strategy(best, history, remaining, independent):
    if independent:
        return """Develop an independent solution from first principles. Another
algorithm has already been tried. Its implementation is deliberately omitted
to encourage a genuinely different approach. Look for a deeper representation,
a stronger objective or a different computational strategy. Verify the new
method on examples and implement it fully. Do not assume the other algorithm
is right. You inherit only the starting files."""
    if best is None:
        return """Build the strongest general solver you can. Derive the actual
rules and scoring from the description and examples. Choose a high-payoff
algorithm and implement it fully. Do not settle for a weak baseline in
anticipation of later calls."""
    if best["error"] and (best["missing"] or best["mean"] < .2):
        return """Diagnose the runtime or output failure first. Trace concrete
failed inputs, fix the underlying defect and related edge cases. Check input
assumptions, types, recursion, termination, time limits and output validity.
Also improve the core algorithm wherever feasible."""
    if best["mean"] >= .999999:
        return """All development cases passed. Audit the implementation against
the true rules for unseen cases, ambiguity, scaling, and timeout risk. Preserve
its strengths. Make only changes justified by a concrete generalization risk."""
    if remaining == 0:
        return """This is the final proposal. Use the measured evidence to recover
the largest remaining losses. Trace the current code on representative failures.
Identify which assumptions or algorithmic limits actually cause them. Retain
proven strengths. Combine complementary algorithms when a principled choice,
validity test, or objective comparison is possible within the time budget.
Check for regressions, invalid answers and timeouts. Implement the strongest
reliable general solution in full."""
    if len(history) > 1 and max(gains(c, best) for c in history) > .1:
        return """The candidates have complementary successes. Understand why.
Look for a unified stronger method, a principled way to select between them,
or an internal candidate evaluator. Recover the lost points while preserving
the strongest candidate's successes. Keep the total computation within budget.
Use only general properties of the input and rules."""
    return """Perform a substantial algorithmic revision. Trace concrete losses,
check hidden assumptions, and identify the dominant recoverable source of
error. If progress has stalled, change the underlying approach. Seek structural
improvements before micro-optimizations. Preserve demonstrated strengths."""


def request_for(world, base, indices, data, history, best, turn, remaining,
                note, independent):
    parts = [SOLVER, "WORLD DESCRIPTION\n" + str(world)]
    order = display_order(indices, data, turn)
    if best is None or independent:
        parts.extend(["STARTING FILES", show(base)])
        budget, count = 29000, 22
        if independent and best:
            hint = method(best)
            if hint:
                parts.append("An approach already tried, to help diversify:\n" + hint)
    else:
        report, used = diagnostics(best, history, indices, data, turn)
        parts.append(report)
        order = [i for i in order if i not in used]
        # Mix known successes into the context to guard against regressions.
        good = [i for i in order if best["scores"][i] >= .999999]
        order = list(dict.fromkeys(good[:3] + order))
        budget, count = 10500, 10
    if order:
        parts.append("PRACTICE EXAMPLES. Original positions cycle through five "
                     "difficulty levels. Examples are reordered. Large values may "
                     "be marked as truncated. Example numbers are for analysis only.")
        parts.append(examples(order, data, budget, count))
    if note:
        parts.append("Feedback on the previous response:\n" + note)
    parts.append("YOUR TASK\n" + strategy(best, history, remaining, independent))
    parts.append("Return complete changed files only, using the required delimiters.")
    return "\n\n".join(parts)


def finalist_order(history):
    """Avoid spending a scarce comparison slot on identical behavior."""
    ranked = sorted(history, key=rank, reverse=True)
    distinct, redundant = [], []
    seen = set()
    for c in ranked:
        signature = tuple(round(x, 6) for x in c["scores"].values())
        if signature in seen:
            redundant.append(c)
        else:
            distinct.append(c)
            seen.add(signature)
    return distinct + redundant


def select(history, holdout, practice, api):
    candidates = finalist_order(history)
    best = candidates[0]
    if len(candidates) < 2 or not holdout or api.trials_left < 2:
        return best
    # Use all candidates if affordable. Otherwise prioritize decent coverage
    # of unseen inputs and promising, behaviorally distinct candidates.
    available = int(api.trials_left)
    k = min(len(candidates), max(2, available // len(holdout)))
    if k == 2 and len(candidates) >= 3 and available >= 3 * min(8, len(holdout)):
        k = 3
    k = min(k, available)
    extra = holdout[:available // k]
    if not extra:
        return best
    combined = []
    for c in candidates[:k]:
        if api.trials_left < len(extra):
            return best
        test = evaluate(api, c["files"], extra, practice, c["label"])
        scores = {**c["scores"], **test["scores"]}
        combined.append({**c, "scores": scores,
                         "mean": sum(scores.values()) / len(scores),
                         "missing": c["missing"] + test["missing"],
                         "error": c["error"] or test["error"],
                         "validation": test["mean"]})
    # Pool paired observations. On equal totals prefer the untouched sample.
    return max(combined, key=lambda c: (round(c["mean"], 10),
                                        -c["missing"], not bool(c["error"]),
                                        c["validation"], rank(c)[-1]))


def improve(files, world, practice, api):
    practice = list(practice)
    calls = max(0, int(api.calls_left))
    trials = max(0, int(api.trials_left))
    if not calls:
        return files
    indices, holdout = split_practice(practice, calls, trials)
    data = [(dump(p["puzzle"]), dump(p["answer"])) for p in practice]
    visible = indices if indices else list(range(len(practice)))
    history, seen = [], set()
    best = None
    starting = files
    untested = None
    note = ""
    explored = False
    pending = []
    for turn in range(calls):
        if api.calls_left <= 0:
            break
        remaining = min(calls - turn - 1, max(0, int(api.calls_left) - 1))
        # A fresh derivation is most valuable before successive revisions
        # anchor on a mediocre initial algorithm.
        independent = bool(best and not explored and remaining >= 1
                           and not best["error"] and best["mean"] < .83
                           and turn <= 2 and not note)
        if independent:
            explored = True
        base = starting if independent or best is None else best["files"]
        prompt = request_for(world, base, visible, data, history, best, turn,
                             remaining, note, independent)
        try:
            reply = api.ask(prompt)
        except Exception as exc:
            note = "Model call failed: " + clip(exc, 300)
            continue
        draft, problem = read_reply(reply, base)
        if problem:
            note = problem
            if reply:
                note += "\nEnd of rejected reply:\n" + str(reply)[-1400:]
            continue
        if key(draft) in seen:
            note = "That exact program was already tested. Make a substantive improvement."
            continue
        note = ""
        if not indices or api.trials_left < len(indices):
            if best is None:
                untested = starting = draft
                note = "No evaluation available. Review and improve the supplied draft."
            continue
        proposals = [draft] + variants(draft)
        for j, candidate in enumerate(proposals):
            if key(candidate) in seen:
                continue
            label = f"round {turn + 1}.{j + 1}"
            # Always preserve main model proposals and a paired final test.
            reserve = remaining * len(indices) + 2 * min(len(holdout), len(indices))
            if j and api.trials_left < reserve + len(indices):
                pending.append((candidate, label))
                continue
            if api.trials_left < len(indices):
                break
            seen.add(key(candidate))
            c = evaluate(api, candidate, indices, practice, label)
            history.append(c)
            if best is None or rank(c) > rank(best):
                best = c
            if best["mean"] >= .999999 and not best["error"]:
                break
        # With a hidden comparison set, one audit can still improve robustness.
        if best and best["mean"] >= .999999 and not best["error"]:
            if not holdout or turn >= 1:
                break

    if best is None:
        return untested or starting

    # Recover capacity saved by invalid replies or early stopping.
    for candidate, label in reversed(pending):
        if api.trials_left < len(indices) + 2 * min(len(holdout), len(indices)):
            break
        if key(candidate) in seen or best["mean"] >= .999999:
            continue
        seen.add(key(candidate))
        c = evaluate(api, candidate, indices, practice, label)
        history.append(c)
        if rank(c) > rank(best):
            best = c
    return select(history, holdout, practice, api)["files"]


def record_analysis(record):
    drafts = record.get("drafts") or []
    scores, errors, sizes = [], [], []
    if not isinstance(drafts, (list, tuple)):
        return ""
    for item in drafts:
        if not isinstance(item, dict):
            continue
        value = item.get("score")
        if isinstance(value, (int, float)) and math.isfinite(value):
            scores.append(value)
        if item.get("error"):
            errors.append(clip(item["error"], 250))
        if isinstance(item.get("puzzles"), int):
            sizes.append(item["puzzles"])
    facts = []
    if scores:
        facts.append(f"Observed {len(scores)} scored batches. First {scores[0]:.5f}, "
                     f"highest {max(scores):.5f}, last {scores[-1]:.5f}.")
        facts.append(f"Distinct rounded scores: {len(set(round(x, 4) for x in scores))}.")
        if sizes:
            facts.append(f"Recorded puzzle runs: {sum(sizes)}. "
                         f"Batch sizes: {sorted(set(sizes))}.")
        facts.append("Batches may include parameter variants and separate validation "
                     "runs. Their scores need not be directly comparable.")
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
        budget.update(record["budget"])
    contract = IMPROVER % budget
    evidence = "\n\n".join(["LAST JOB RECORD", clip(dump(record), 14000),
                            "OBSERVATIONS", record_analysis(record)])
    design = """Design a better successor. Treat one job as noisy evidence.
Inspect how the limited model calls, examples and empirical trials are used.
Find the highest-leverage weaknesses in algorithm generation, debugging,
generalization, evidence quality, selection and recovery from failure.
Consider which changes would actually raise expected scores on unseen worlds.
Preserve effective behavior. Avoid needless machinery, unsupported assumptions
and prompts so large that they crowd out reasoning or implementation.
Check the ordinary budget numerically as well as empty practice, invalid
responses, incomplete evaluations and tight budgets. Keep the successor
capable of accurately explaining its contract and improving again."""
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
