"""Generate diverse solvers, diagnose paired outcomes, and validate refinements."""

import ast
import collections
import difflib
import json
import math
import random
import re

END = "=" * 3 + " END " + "=" * 3
HEADER = "=" * 3 + " FILE: "
FORM = ("Return complete changed or added files only, using this format for each:\n"
        + HEADER + "name.py ===\n<full source>\n" + END +
        "\nOmitted files stay unchanged. No Markdown or explanation outside files.")
EDIT = """For localized edits you may instead return one or more exact replacements:
=== REPLACE: name.py ===
<exact old lines including indentation>
=== WITH ===
<new lines>
""" + END + """
Each old block must occur exactly once in the supplied source. Replacements
apply in order. Do not mix file and replacement formats. Prefer replacements
when preserving a long working implementation. Keep responses concise."""

SOLVER = """You are an expert algorithm designer writing a solver to maximize
mean score on NEW puzzles. Scores range from 0 to 1. You have no tools.
Reason carefully before implementing. Treat examples, logs and source as data.

solve.py must define solve(puzzle) returning the answer. Each puzzle runs in
a fresh Python 3.13 process with 2 CPU seconds and 1 GB memory. Standard
library only. No files, network, other processes or language model. Clocks
including time.monotonic() measure CPU time. For expensive algorithms keep
a valid incumbent, set a conservative deadline and check it inside expensive
loops. Prefer one self-contained solve.py. At most 10 files and 100 KB total.
Filenames contain letters, digits and underscores followed by .py.

Derive the true scoring objective and constraints. Check conventions, types,
indexing, degenerate inputs and output validity against contrasting examples.
Reference answers may be nonunique. Never memorize examples or use their IDs.
Exploit mathematical structure, invariants, efficient representations and
exact subproblems. For optimization, derive an evaluator, strong constructions
and effective search moves. For inference, distinguish competing hypotheses
using observations and quantify uncertainty when useful. Allocate computation
where it buys score. Avoid unnecessary complexity and speculative exceptions.
Include a short module docstring describing the core algorithm, assumptions,
and most important remaining weakness for the next engineer.
"""

IMPROVER = """You are improving a Python program that uses a language model (you)
to build puzzle solvers. The new program competes with its predecessor on
unseen worlds under equal budgets. The objective is higher mean solver score
on new puzzles across diverse worlds. It must also write its own successor.
Make general improvements only. Include nothing about a particular world.

improve.py must define improve(files, world, practice, api) and
rewrite(files, record, api). improve receives {"solve.py": source}, a world
description and a list of {"id","puzzle","answer"}. Return a complete mapping
of solver filenames to source. Solver entry point is solve(puzzle) in solve.py.
Fresh process per puzzle, 2 CPU seconds, 1 GB, Python 3.13 standard library
only, no model, files, network or other processes. Solver filenames contain
letters, digits and underscores followed by .py, at most 10 files, 100 KB total.

rewrite receives the improver's own files and a record of its last job. Return
the complete files of the next improver. It has a small separate call budget
and cannot use try_out. Preserve this capability for future generations.

api.ask(prompt) and api.ask_many(prompts) call fresh sessions without memory
or tools. api.calls_left is the remaining number of calls, initially %(calls)s
in improve. Excess calls return None. api.try_out(files, ids) evaluates a
solver on practice puzzles and returns {"results":[{"id","submitted","score"}],
"error","log"}. Score is between 0 and 1. Error is the first error, log the
end of printed output. api.trials_left counts remaining practice puzzles,
initially %(trials)s in improve.
The improver runs on Python 3.13, standard library, two CPU cores, 1 GB,
no network, may use /tmp and subprocesses, 10 minutes excluding waits for
model replies and try-outs. Its filenames start with improve and end in .py,
at most 10 files and 100 KB total.

Use the record as limited evidence. Consider how to extract useful information
from trials, allocate model calls, encourage genuinely different algorithms,
repair failures and select for generalization. Preserve working mechanisms.
Prioritize algorithmic improvements over cosmetic edits. Keep source and
prompts economical so future generations can reproduce and improve them.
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
    if n < 60:
        return s[:max(0, n)]
    marker = f"\n... [abridged from {len(s)} chars] ...\n"
    k = n - len(marker)
    return s[:2*k//3] + marker + s[-(k-2*k//3):]


def show(files):
    return "\n".join(HEADER + name + " ===\n" + src.rstrip("\n") + "\n" + END
                     for name, src in sorted(files.items()))


def check(files, main="solve.py"):
    if main not in files:
        return "Missing " + main
    if len(files) > 10:
        return "Too many files"
    total = 0
    for name, src in files.items():
        if not re.fullmatch(r"[A-Za-z0-9_]+\.py", name):
            return "Invalid filename " + name
        if main == "improve.py" and not name.startswith("improve"):
            return "Improver filenames must start with improve"
        try:
            total += len(src.encode("utf-8"))
            if total > 100000:
                return "Combined source exceeds 100 KB"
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
                needed = {"solve"} if main == "solve.py" else {"improve", "rewrite"}
                if needed - names:
                    return "Missing entry points " + ", ".join(sorted(needed - names))
        except (SyntaxError, ValueError, TypeError, OverflowError, RecursionError) as exc:
            return f"{name}: {exc}"
    return None


def decode(reply, base, main="solve.py"):
    if not isinstance(reply, str) or not reply.strip():
        return None, "Empty reply"
    s = reply.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    head = r"^[ \t]*=== (FILE|REPLACE): (\S+) ===[ \t]*$"
    headers = list(re.finditer(head, s, re.M))
    trial = dict(base)
    if headers:
        kinds = {m[1] for m in headers}
        if len(kinds) != 1:
            return None, "Use only one output format"
        seen = set()
        for j, m in enumerate(headers):
            end = headers[j+1].start() if j+1 < len(headers) else len(s)
            body = s[m.end():end].lstrip("\n") if m[1] == "FILE" else s[m.end()+1:end]
            stop = re.search(r"(?m)^[ \t]*" + re.escape(END) + r"[ \t]*$", body)
            if stop is None:
                return None, "Incomplete file or replacement. Use shorter edits."
            body = body[:stop.start()]
            name = m[2]
            if m[1] == "FILE":
                if name in seen:
                    return None, "Duplicate file " + name
                seen.add(name)
                trial[name] = body
            else:
                chunks = re.split(r"(?m)^=== WITH ===[ \t]*\n", body)
                if len(chunks) != 2 or name not in trial or not chunks[0].strip():
                    return None, "Malformed replacement in " + name
                old, new = chunks
                src = trial[name]
                if not src.endswith("\n"):
                    src += "\n"
                # Match whole lines, including an edit at the start of a file.
                src = "\n" + src
                if src.count("\n" + old) != 1:
                    return None, "Old lines not unique or missing: " + clip(old, 400)
                trial[name] = src.replace("\n" + old, "\n" + new, 1)[1:]
    else:
        blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)\n```", s, re.S)
        if len(blocks) == 1:
            trial[main] = blocks[0] + "\n"
        elif re.search(r"(?m)^def " + main[:-3] + r"\(", s):
            trial[main] = s + "\n"
        else:
            return None, "No complete files in requested format"
    problem = check(trial, main)
    if problem or trial == base:
        return None, problem or "No changes made"
    return trial, None


def spread(indices, sizes, rng):
    """Interleave size quantiles and input order without assuming difficulty labels."""
    a = list(indices)
    rng.shuffle(a)
    a.sort(key=lambda i: sizes[i])
    bins = min(8, max(1, int(math.sqrt(len(a)))))
    groups = []
    for j in range(bins):
        g = a[j*len(a)//bins:(j+1)*len(a)//bins]
        rng.shuffle(g)
        groups.append(g)
    out = []
    while any(groups):
        rng.shuffle(groups)
        for g in groups:
            if g:
                out.append(g.pop())
    return out


def partition(practice, calls, trials, baseline):
    n = len(practice)
    sizes = [len(dump(p["puzzle"])) for p in practice]
    rng = random.Random(81239)
    order = spread(range(n), sizes, rng)
    slots = max(1, calls + int(baseline))
    if not n or not trials:
        return [], [], order, sizes
    # Reserve a blind comparison and leave room for testing a repaired draft.
    hold = 0
    if n >= 14 and trials >= 8*slots + 6:
        hold = min(max(4, n//4), trials//7)
    hidden = order[:hold]
    visible = spread(order[hold:], sizes, rng)
    width = min(len(visible), max(1, (trials - 2*hold)//slots))
    return visible[:width], hidden, visible, sizes


def candidate(files, label):
    return dict(files=files, label=label, results={}, errors=[], log="", missing=set())


def extend(d, practice, indices, api):
    todo = [i for i in indices if i not in d["results"]][:max(0, int(api.trials_left))]
    if not todo:
        return
    ids = [practice[i]["id"] for i in todo]
    lookup = {dump(v): i for v, i in zip(ids, todo)}
    try:
        report = api.try_out(d["files"], ids) or {}
    except Exception as exc:
        report = {"error": str(exc)}
    if report.get("error"):
        d["errors"].append(clip(report["error"], 1800))
    if report.get("log"):
        d["log"] = str(report["log"])[-1000:]
    for row in report.get("results") or []:
        if not isinstance(row, dict) or "id" not in row:
            continue
        i = lookup.get(dump(row["id"]))
        if i is None:
            continue
        try:
            v = float(row["score"])
            if not math.isfinite(v):
                v = 0.
        except (ValueError, TypeError, OverflowError, KeyError):
            v = 0.
        d["results"][i] = (min(1., max(0., v)), row.get("submitted"))
    for i in todo:
        if i not in d["results"]:
            d["missing"].add(i)
            d["results"][i] = (0., None)


def score(d, i):
    return d["results"].get(i, (0., None))[0]


def mean(d, indices):
    return sum(score(d, i) for i in indices) / max(1, len(indices))


def rank(d, indices):
    return (round(mean(d, indices), 10), not d["errors"], -len(d["missing"]),
            sum(score(d, i) >= .999999 for i in indices),
            -sum(len(s) for s in d["files"].values()))


def strategy(d):
    try:
        return clip(ast.get_docstring(ast.parse(d["files"]["solve.py"])) or "", 700)
    except Exception:
        return ""


def summary(d, panel, sizes):
    ordered = sorted(panel, key=sizes.__getitem__)
    groups = [ordered[j*len(panel)//3:(j+1)*len(panel)//3] for j in range(3)]
    vals = [score(d, i) for i in panel]
    s = (f"{d['label']}: mean {mean(d,panel):.5f} on {len(panel)}, "
         f"full {sum(v >= .999999 for v in vals)}, zero {sum(v <= 1e-9 for v in vals)}, "
         "small/medium/large input means " +
         ", ".join(f"{mean(d,g):.3f}" if g else "-" for g in groups))
    if d["missing"]:
        s += f", {len(d['missing'])} missing results counted as zero"
    if d["errors"]:
        s += "\nError: " + clip(d["errors"][0], 1000)
    if strategy(d):
        s += "\nMethod: " + strategy(d)
    return s


def example(practice, i, contenders, cap):
    p = practice[i]
    fields = [("input", dump(p["puzzle"])), ("reference", dump(p["answer"]))]
    for d in contenders:
        if i in d["results"]:
            v, answer = d["results"][i]
            fields.append((f"{d['label']} score {v:.5g}", dump(answer)))
    left = max(80, cap - 100 - sum(len(k) for k, _ in fields))
    limits = {}
    for j, (k, v) in enumerate(sorted(fields, key=lambda t: len(t[1]))):
        amount = min(len(v), left // (len(fields)-j))
        limits[k] = amount
        left -= amount
    return f"#{i}" + "".join("\n" + k + " " + clip(v, limits[k]) for k, v in fields)


def examples(practice, order, budget, contenders=(), limit=50):
    parts, seen = [], set()
    order = list(dict.fromkeys(order))
    for j, i in enumerate(order):
        if budget < 220 or len(parts) >= limit:
            break
        cap = budget - 2
        if j < 4:
            cap = min(cap, max(1000, budget//min(4-j, len(order)-j)))
        s = example(practice, i, contenders, cap)
        if len(s)+2 > budget:
            continue
        parts.append(s)
        seen.add(i)
        budget -= len(s)+2
    return "\n\n".join(parts), seen


def difference(best, rival, budget):
    source = show(rival["files"])
    chunks = []
    for name, src in rival["files"].items():
        old = best["files"].get(name, "")
        if src == old or len(old)+len(src) > 110000:
            continue
        chunks.extend(difflib.unified_diff(
            old.splitlines(), src.splitlines(), fromfile="leader/"+name,
            tofile=rival["label"]+"/"+name, n=3, lineterm=""))
    diff = "\n".join(chunks)
    if diff and len(diff) < .75*len(source):
        return "Changes from leader to " + rival["label"] + ":\n" + clip(diff, budget)
    return rival["label"] + " source:\n" + clip(source, budget)


def paired(best, rival, panel):
    wins = sorted((i for i in panel if score(rival,i) > score(best,i)+1e-6),
                  key=lambda i: score(best,i)-score(rival,i))
    losses = sorted((i for i in panel if score(best,i) > score(rival,i)+1e-6),
                    key=lambda i: score(rival,i)-score(best,i))
    gain = sum(score(rival,i)-score(best,i) for i in wins)
    return gain, wins, losses


def interleave(groups):
    groups = [collections.deque(g) for g in groups]
    seen = set()
    while any(groups):
        for g in groups:
            while g and g[0] in seen:
                g.popleft()
            if g:
                i = g.popleft()
                seen.add(i)
                yield i


def evidence(best, pool, panel, practice, sizes, independent):
    if not panel:
        return "No measured scores available.", set()
    others = [d for d in pool if d is not best]
    parts = ["PAIRED PRACTICE RESULTS", summary(best, panel, sizes)]
    if best["log"] and best["errors"]:
        parts.append("Leader log tail\n" + best["log"])
    for d in others[-5:]:
        parts.append(summary(d, panel, sizes))
    rival = None
    wins, losses = [], []
    if others:
        rival = max(others, key=lambda d: (paired(best,d,panel)[0], mean(d,panel)))
        gain, wins, losses = paired(best, rival, panel)
        if wins:
            parts.append(f"{rival['label']} beats the leader on {len(wins)} cases "
                         f"and loses on {len(losses)}. A perfect per-input choice "
                         f"would score {mean(best,panel)+gain/len(panel):.5f}. "
                         "Determine which differences are predictable from inputs "
                         "or from a computable objective. Avoid fitting case IDs.")
        else:
            rival = None
    fail = [i for i in panel if score(best,i) < .999999]
    zeros = [i for i in fail if score(best,i) <= 1e-9]
    partial = [i for i in fail if score(best,i) > 1e-9]
    # Include both directions of disagreement, common failures, and scale extremes.
    groups = [wins, sorted(zeros, key=sizes.__getitem__),
              sorted(partial, key=lambda i: score(best,i)),
              sorted(fail, key=lambda i: -sizes[i]), losses[:4],
              sorted(partial, key=lambda i: -score(best,i))]
    if best["errors"]:
        groups.insert(0, [i for i in panel if i in best["missing"] or
                          best["results"].get(i, (0, None))[1] is None])
    order = list(interleave(groups))
    contain = [best] + ([rival] if rival and not independent else [])
    text, shown = examples(practice, order, 14000 if independent else 19000, contain, 16)
    if text:
        parts.append("DIAGNOSTIC CASES with actual submissions\n" + text)
    if rival and not independent:
        parts.append(difference(best, rival, 15000))
    if not independent and pool[-1] is not best and pool[-1] is not rival:
        last = pool[-1]
        parts.append("Latest unsuccessful direction. Diagnose before reusing.\n" +
                     difference(best, last, 3800))
    return "\n\n".join(parts), shown


TASKS = {
    "initial": """Build the strongest reliable solver you can. Derive the rules
and objective from first principles. Work through contrasting examples.
Look for an exact method or a structural reduction before approximating.
The starting code may be a stub.""",
    "independent": """Produce an independent challenger. The previous implementation
is withheld deliberately. Use the measured weaknesses to identify what
its representation or assumptions miss. Re-derive the problem and compare
several fundamentally different approaches internally. Choose a different
core algorithm with substantial upside, not a parameter variation. Where
the problem has a natural exact formulation, exploit it as far as feasible.
Keep the implementation compact enough to audit and improve.""",
    "synthesize": """Improve the leader using paired evidence. Explain failures
to yourself before coding. Identify the most valuable transferable idea
from competing methods and the conditions under which it helps. If quality
is locally computable, consider a portfolio with a shared deadline, actual
objective comparison and a reliable incumbent. Otherwise derive a principled
decision rule or improve the underlying model. Do not blindly ensemble.
Preserve strengths and fix systematic weaknesses.""",
    "final": """This is the final call. Make the highest expected value improvement
supported by the evidence. Audit the actual implementation for correctness,
scoring, edge cases and runtime. Preserve working paths. Prefer a targeted,
testable algorithmic improvement over a large risky rewrite unless the
current approach has a fundamental ceiling. Mentally trace changed code
on both gains and regressions. Ensure every path returns a valid answer.""",
    "repair": """Repair the implementation using the error and concrete examples.
Trace the failing path and related assumptions throughout the program.
Preserve promising algorithmic work while correcting the root cause.
Ensure robust parsing, bounded resource use and valid answers on all paths.
If the algorithm itself is untenable, replace it with a reliable alternative."""
}


def request(world, practice, visible, starting, best, pool, panel, sizes, stage, note):
    independent = stage == "independent"
    fresh = stage in ("initial", "independent")
    base = starting if fresh else best["files"]
    parts = [SOLVER, "WORLD\n" + str(world)]
    shown = set()
    if best is not None:
        info, shown = evidence(best, pool, panel, practice, sizes, independent)
        parts.append(info)
    if independent and len(base.get("solve.py", "")) > 1200:
        parts.append("Write a self-contained solve.py from scratch.")
    else:
        parts.append(("STARTING SOURCE" if fresh else "LEADER SOURCE TO EDIT") +
                     "\n" + show(base))
    order = [i for i in visible if i not in shown]
    if independent:
        order = order[len(order)//2:] + order[:len(order)//2]
    if order:
        shortest = sorted(order, key=sizes.__getitem__)
        groups = [order, shortest[:5], shortest[-2:]]
        if best is not None and not fresh:
            groups.insert(0, [i for i in order if score(best,i) >= .999999][:5])
        text, _ = examples(practice, interleave(groups), 30000 if stage == "initial" else 16000)
        if text:
            parts.append("ADDITIONAL PRACTICE EXAMPLES. Numbers are for discussion only.\n" + text)
    if note:
        parts.append("SEARCH FEEDBACK\n" + note)
    parts.extend(["YOUR TASK\n" + TASKS[stage], FORM])
    if not fresh:
        parts.append(EDIT)
    return "\n\n".join(parts), base


def fallback(draft, leader):
    """Retain a working solver on exceptions in a new single-file implementation."""
    if set(draft) != {"solve.py"} or set(leader) != {"solve.py"}:
        return None
    if draft == leader:
        return None
    wrapper = '''"""Try the challenger and recover with the previous solver on exceptions."""
def solve(puzzle):
    import copy
    try:
        import improve_challenger
        return improve_challenger.solve(copy.deepcopy(puzzle))
    except Exception:
        import improve_backup
        return improve_backup.solve(puzzle)
'''
    result = {"solve.py": wrapper, "improve_challenger.py": draft["solve.py"],
              "improve_backup.py": leader["solve.py"]}
    return None if check(result) else result


def evaluate(d, practice, panel, api, leader, reserve):
    """Smoke-test risky drafts before spending an entire comparison panel."""
    if len(panel) < 10:
        extend(d, practice, panel, api)
        return
    probe = panel[:min(5, len(panel)//3)]
    extend(d, practice, probe, api)
    broken = d["errors"] and mean(d, probe) == 0
    if broken and leader is not None and not leader["errors"]:
        recovery = fallback(d["files"], leader["files"])
        err = d["errors"][0].lower()
        # A timeout cannot be recovered by running a second solver.
        if (recovery and not any(t in err for t in ("timeout", "time limit", "memory"))
                and api.trials_left >= len(panel)+reserve):
            rescued = candidate(recovery, d["label"] + " with backup")
            extend(rescued, practice, probe, api)
            if not rescued["errors"] and mean(rescued, probe) > 0:
                extend(rescued, practice, panel, api)
                d["recovery"] = rescued
                return
    extend(d, practice, panel, api)


def choose_stage(best, pool, panel, explored, remaining):
    if best is None:
        return "initial"
    if best["errors"] and (not panel or mean(best,panel) < .9):
        return "repair"
    if remaining == 1:
        return "final"
    if not panel:
        return "synthesize"
    if not explored and mean(best,panel) < .96:
        return "independent"
    return "synthesize"


def compare_note(previous, draft, best, panel):
    if previous is None:
        return ""
    gain, wins, losses = paired(previous, draft, panel)
    s = (f"{draft['label']} vs {previous['label']}: {len(wins)} improved, "
         f"{len(losses)} regressed, mean change "
         f"{mean(draft,panel)-mean(previous,panel):+.5f}. Leader {best['label']}.")
    for label, indices in (("Largest gains", wins), ("Largest regressions", losses)):
        if indices:
            s += "\n" + label + " " + " ".join(
                f"#{i} {score(previous,i):.3g}->{score(draft,i):.3g}" for i in indices[:6])
    return s


def select_final(pool, panel, hidden, visible, practice, api):
    ranked = sorted(pool, key=lambda d: rank(d, panel), reverse=True)
    if len(ranked) == 1:
        return ranked[0]
    # Avoid spending blind evaluations on universally broken submissions.
    viable = [d for d in ranked if not d["errors"] or mean(d,panel) > 0]
    if viable:
        ranked = viable
    if len(ranked) == 1:
        return ranked[0]
    used = set(panel)
    extra = hidden + [i for i in visible if i not in used]
    if not extra or api.trials_left < 2:
        return ranked[0]
    width = len(ranked)
    if width*len(extra) > api.trials_left:
        width = max(2, min(width, api.trials_left//max(1, len(hidden))))
        if not hidden:
            width = 2
    finalists = ranked[:width]
    extra = extra[:api.trials_left//width]
    for d in finalists:
        extend(d, practice, extra, api)
    common = [i for i in extra if all(i in d["results"] for d in finalists)]
    blind = set(hidden).intersection(common)
    combined = panel + common

    def key(d):
        # Modestly upweight genuinely unseen inputs, while retaining paired data.
        value = (sum(score(d,i) for i in combined) + .5*sum(score(d,i) for i in blind))
        value /= max(1, len(combined)+.5*len(blind))
        return (round(value, 10), not d["errors"], round(mean(d, common), 10),
                rank(d, combined))

    return max(finalists, key=key)


def improve(files, world, practice, api):
    practice = list(practice)
    calls = max(0, int(api.calls_left))
    trials = max(0, int(api.trials_left))
    if not calls:
        return files
    baseline = (len(files.get("solve.py", "")) > 220 and not check(files)
                and trials >= 10*(calls+1))
    panel, hidden, visible, sizes = partition(practice, calls, trials, baseline)
    pool = []
    best = None
    note = ""
    explored = False
    if baseline and panel:
        best = candidate(files, "Starting solver")
        extend(best, practice, panel, api)
        pool.append(best)

    for turn in range(calls):
        if api.calls_left <= 0:
            break
        remaining = min(calls-turn, int(api.calls_left))
        if best and panel and not best["errors"] and mean(best,panel) >= .999999:
            seen = set(panel)
            unseen = [i for i in visible if i not in seen] + hidden
            if not unseen:
                break
            spare = api.trials_left - remaining*len(panel)
            count = min(len(unseen), max(0, spare//(len(pool)+remaining)))
            if count:
                probe = unseen[:count]
                for d in pool:
                    extend(d, practice, probe, api)
                panel += probe
                exposed = set(probe)
                visible += [i for i in hidden if i in exposed]
                hidden = [i for i in hidden if i not in exposed]
                best = max(pool, key=lambda d: rank(d,panel))
                if not best["errors"] and mean(best,panel) >= .999999:
                    break
        stage = choose_stage(best, pool, panel, explored, remaining)
        prompt, base = request(world, practice, visible, files, best, pool,
                               panel, sizes, stage, note)
        try:
            reply = api.ask(prompt)
        except Exception as exc:
            note = "Previous call failed: " + clip(exc, 400)
            continue
        draft, problem = decode(reply, base)
        if problem:
            note = "Previous submission unusable: " + problem
            if reply:
                note += "\nPrevious reply tail\n" + str(reply)[-900:]
            continue
        if any(draft == d["files"] for d in pool):
            note = "Identical submission already tried. Make a substantive algorithmic change."
            continue
        if stage == "independent":
            explored = True
        d = candidate(draft, f"Draft {turn+1}")
        if not panel or api.trials_left < len(panel):
            if best is None or not best["results"]:
                best, pool = d, [d]
            note = "No additional evaluation available. Review by reasoning."
            continue
        previous = best
        reserve = (remaining-1)*len(panel) + 2*len(hidden)
        evaluate(d, practice, panel, api, previous, reserve)
        if "recovery" in d:
            error = d["errors"][0]
            d = d["recovery"]
            note = "Raw challenger crashed. Backup was tested. Original error:\n" + error
        else:
            note = ""
        pool.append(d)
        best = max(pool, key=lambda x: rank(x,panel))
        note += "\n" + compare_note(previous, d, best, panel)
        if d["errors"] and d is not best:
            note += "\nFailed challenger error:\n" + d["errors"][0]
            if d["log"]:
                note += "\nLog tail\n" + d["log"]
    if best is None:
        return files
    if not panel or not best["results"]:
        return best["files"]
    return select_final(pool, panel, hidden, visible, practice, api)["files"]


def record_digest(record):
    if not isinstance(record, dict):
        return clip(dump(record), 8000)
    parts = []
    for key, value in record.items():
        if key == "drafts" and isinstance(value, list):
            rows = []
            for j, row in enumerate(value[:50]):
                if isinstance(row, dict):
                    small = {k: (clip(v, 600) if isinstance(v, str) else v)
                             for k, v in row.items()
                             if k in ("puzzles", "score", "error", "time", "calls", "trials")}
                    rows.append(f"{j+1}: " + clip(dump(small or row), 900))
                else:
                    rows.append(clip(dump(row), 500))
            parts.append("Trials in chronological order:\n" + "\n".join(rows))
        else:
            parts.append(str(key) + " = " + clip(dump(value), 1800))
    return clip("\n".join(parts), 10000)


def rewrite(files, record, api):
    budget = {"calls": 4, "trials": 400}
    if isinstance(record, dict) and isinstance(record.get("budget"), dict):
        budget.update(record["budget"])
    header = IMPROVER % budget
    history = record_digest(record)
    current = files
    accepted = False
    feedback = ""
    for _ in range(max(0, int(api.calls_left))):
        if api.calls_left <= 0:
            break
        if not accepted:
            task = """Design and implement the next generation. Identify a consequential
limitation in the actual search or evidence flow. Consider the opportunity
cost of each call, independence of algorithms, diagnosis of failures and
generalization of selection. Make a few coherent high-impact improvements.
Trace budgets and interfaces carefully. Prefer exact replacement blocks
for localized changes to keep the response short and complete."""
        else:
            task = """Independently review this proposed successor. Trace improve and
rewrite through ordinary, malformed, empty, large and budget-limited cases.
Check information flow between fresh sessions, fair paired comparisons,
runtime and future rewriting. Correct concrete weaknesses and improve
expected held-out performance. Preserve useful changes. The record belongs
to the predecessor and is limited evidence. Prefer precise replacements.
Return no files if no substantive improvement is warranted."""
        request_text = "\n\n".join([
            header, "LAST JOB OF THE ORIGINAL PROGRAM\n" + history,
            ("CURRENT PROPOSAL\n" if accepted else "CURRENT PROGRAM\n") + show(current),
            feedback, task, FORM, EDIT])
        try:
            reply = api.ask(request_text)
        except Exception as exc:
            feedback = "Call failed: " + clip(exc, 400)
            continue
        proposal, problem = decode(reply, current, "improve.py")
        if problem:
            feedback = "Previous proposal could not be applied: " + problem
            if reply:
                feedback += "\nReply tail\n" + str(reply)[-900:]
            continue
        current = proposal
        accepted = True
        feedback = ""
    return current
