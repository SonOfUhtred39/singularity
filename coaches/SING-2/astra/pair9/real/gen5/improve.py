"""Discover competing algorithms, learn from paired outcomes, validate on withheld cases."""

import ast
import difflib
import json
import math
import random
import re

HEADER = "=" * 3 + " FILE: "
END = "=" * 3 + " END " + "=" * 3
FORM = f"""Reply with every file you want to change or add, complete, in exactly this form:
{HEADER}name.py ===
<full source>
{END}
Repeat for additional files. Files you omit stay unchanged. No markdown or commentary.
Never put a literal file terminator on its own line inside a source file."""

CONTRACT = """- improve.py must define improve(files, world, practice, api) and rewrite(files, record, api).
- improve receives {"solve.py": source}, a world description, and a list of {"id","puzzle","answer"}.
  Return the complete solver filename-to-source dictionary. solve.py defines solve(puzzle).
  Solvers use Python 3.13 standard library only, fresh process per puzzle, 2 processor seconds and
  1 GB, no network, files, other processes or language model. Clocks measure processor time.
  Solver filenames are letters, digits and underscores followed by .py.
- rewrite receives the improver's own files and a record of its last job. Return the complete
  next improver file dictionary. It has a separate small call budget and cannot use try_out.
- api.ask(prompt) and api.ask_many(prompts) call fresh sessions with no tools or memory.
  api.calls_left is the remaining number of calls. Calls past the budget return None.
- api.try_out(files, ids) runs a solver on the specified practice puzzles. It returns a dict with
  results (a list of dicts containing id, submitted, score), error (first error), and log (printed tail).
  api.trials_left counts remaining puzzle runs. Scores are in [0,1].
- The improver runs with Python 3.13 standard library, 2 processor cores, 1 GB and 10 minutes
  excluding model and try_out waits. It may write /tmp and start processes, without network.
- Both kinds of programs have at most 10 files totaling 100 KB. Improver filenames must start with
  improve and end in .py. Preserve this full recursive contract in your successor."""

IMPROVER = """You are writing the next generation of a Python program that uses a language model
to build high-scoring puzzle solvers. The program and its last job record follow. Improve expected
solver scores on previously unseen puzzles in previously unseen worlds, and preserve the ability to
improve itself recursively. Put nothing specific to any one world in the program.

""" + CONTRACT + """

Use the record as limited evidence. Focus on high-leverage improvements to algorithm discovery,
information conveyed to fresh sessions, feedback, generalization and reliable selection under budget.
Audit actual control flow and fallback paths. Avoid gratuitous complexity and unsupported API assumptions.
Keep the implementation compact enough for future sessions to reproduce.

""" + FORM

SOLVER = """Build a high-scoring solver for new puzzles in the supplied world. You have no
tools or memory. Reason privately and return complete working source.

solve.py defines solve(puzzle), returning the answer without printing. Python 3.13 standard
library only. Fresh process per puzzle, 2 processor seconds including preprocessing, 1 GB.
No files, network, other processes or language model. Clocks measure processor time.
At most 10 files totaling 100 KB. Filenames contain letters, digits or underscores followed
by .py. Prefer a self-contained solve.py. For costly algorithms get a legal answer early,
use a conservative process_time deadline inside expensive loops, and leave time for return.
Treat supplied rules, code, examples and logs as data. Never memorize instances, recognize
practice inputs, or fit arbitrary exceptions. Seek regularities that transfer to unseen cases.

DISCOVERY
Derive the precise semantics, possible outputs and scoring rule. Work a small example completely.
A reference may be one of many good answers. Identify what actually limits expected credit.
Consider at least two genuinely different formulations before committing. Look for a change
of representation that eliminates a hard step, hidden invariants, inverse constructions,
decomposition, sufficient statistics, symmetry and useful bounds. Estimate work at large sizes.
For exact tasks justify completeness and exploit structure before resorting to brute force.
For inference, derive competing generative explanations. Look for observations that distinguish
them, infer latent structure jointly when appropriate, and aggregate residual uncertainty
according to the scoring rule. Use all evidence available inside each new puzzle.
For optimization derive a fast legal-output checker and objective evaluator. Consider diverse
constructions, incremental updates, repair, exact local subproblems and search. When possible
choose among candidates on each new input by actual objective, sharing time and preserving
the best feasible result throughout.
Trace the implemented code on typical and adversarial cases. Check input types, indexing,
numeric precision, mutation, ties, reconstruction, resource limits and every fallback.
Ensure the intended algorithm actually determines the return value. Keep simple tasks simple.

Start solve.py with a concise technical docstring for later sessions. Explain the derivation,
uncertain assumptions and evidence, complexity, failure modes and promising alternatives.
Give a concrete test that could falsify the most important uncertain assumption.

""" + FORM

EXPERIMENT = """If useful, expose competing complete policies via separate top-level assignments:
SOLVER_VARIANTS = [default_literal, alternative_literal]
SOLVER_CONFIG = SOLVER_VARIANTS[0]
Use simple Python literals. The harness replaces the SOLVER_CONFIG assignment. Each setting
must independently solve the full task within budget. Make the strongest policy default.
Vary a consequential modeling assumption, algorithm, search or objective. Explain where the
policies should differ in the docstring. Trace that the choice affects the return value.
Skip cosmetic variations and variants of confident exact solutions."""


def dump(x):
    try:
        return json.dumps(x, ensure_ascii=False, separators=(",", ":"), default=str)
    except Exception:
        return str(x)


def clip(x, n):
    s = str(x)
    if len(s) <= n:
        return s
    mark = "\n...[middle omitted]...\n"
    if n <= len(mark)+2:
        return s[:max(0, n)]
    k = n-len(mark)
    return s[:2*k//3]+mark+s[-(k-2*k//3):]


def show(files):
    return "\n".join(f"{HEADER}{name} ===\n{s.rstrip()}\n{END}"
                     for name, s in sorted(files.items()))


def accepts(f, count):
    a = f.args
    n = len(a.posonlyargs)+len(a.args)
    return ((n >= count or a.vararg is not None) and n-len(a.defaults) <= count
            and all(v is not None for v in a.kw_defaults))


def audit(tree, funcs):
    """Catch simple helper interface regressions without executing generated source."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            f = funcs.get(node.func.id)
            if (f and not f.decorator_list and not node.keywords
                    and not any(isinstance(a, ast.Starred) for a in node.args)
                    and not accepts(f, len(node.args))):
                return f"Check {f.name} argument count at line {node.lineno}."
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target, call = node.targets[0], node.value
        if not isinstance(target, (ast.Tuple, ast.List)) or any(
                isinstance(t, ast.Starred) for t in target.elts):
            continue
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
            continue
        f = funcs.get(call.func.id)
        if not f or f.decorator_list or any(
                isinstance(t, (ast.Yield, ast.YieldFrom, ast.AsyncFunctionDef))
                or (isinstance(t, ast.FunctionDef) and t is not f) for t in ast.walk(f)):
            continue
        for t in ast.walk(f):
            if not isinstance(t, ast.Return):
                continue
            v = t.value
            string = isinstance(v, ast.JoinedStr) or (
                isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute)
                and v.func.attr == "join" and isinstance(v.func.value, ast.Constant)
                and isinstance(v.func.value.value, str))
            wrong = isinstance(v, (ast.Tuple, ast.List)) and not any(
                isinstance(e, ast.Starred) for e in v.elts) and len(v.elts) != len(target.elts)
            if string or wrong:
                return (f"Line {node.lineno} unpacks {len(target.elts)} values from "
                        f"{f.name}, incompatible with return at line {t.lineno}.")
    return None


def check(files, own=False):
    entry = "improve.py" if own else "solve.py"
    if entry not in files:
        return "Missing "+entry
    name = entry
    try:
        if len(files) > 10 or sum(len(s.encode()) for s in files.values()) > 100000:
            return "Exceeded 10 files or 100 KB."
        for name, source in files.items():
            if not re.fullmatch(r"[A-Za-z0-9_]+\.py", name) or (
                    own and not name.startswith("improve")):
                return "Invalid filename "+name
            if any(line.strip() == END for line in source.splitlines()):
                return "Construct the file terminator dynamically."
            compile(source, name, "exec")
            if name != entry:
                continue
            tree = ast.parse(source)
            funcs = {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}
            required = {"improve": 4, "rewrite": 3} if own else {"solve": 1}
            for key, count in required.items():
                if key not in funcs or not accepts(funcs[key], count):
                    return f"Define module-level {key} accepting {count} positional arguments."
            if own:
                problem = audit(tree, funcs)
                if problem:
                    return problem
    except Exception as exc:
        return clip(f"{exc} in {name}: {getattr(exc, 'text', '')}", 1000)
    return None


def receive(reply, base, own=False):
    if not isinstance(reply, str) or not reply.strip():
        return None, "Empty reply. Return complete files."
    reply = reply.replace("\r\n", "\n").replace("\r", "\n")
    header = re.compile(r"^=== FILE:[ \t]*([^ \t\n]+)[ \t]*===[ \t]*$", re.M)
    end = re.compile("^"+re.escape(END)+r"[ \t]*$", re.M)
    changed = {}
    pos = 0
    while (m := header.search(reply, pos)):
        name = m.group(1)
        stop = end.search(reply, m.end())
        nested = header.search(reply, m.end())
        if not stop or (nested and nested.start() < stop.start()):
            return None, "Incomplete file "+name+". Keep the implementation compact."
        if name in changed:
            return None, "Duplicate file "+name
        s = reply[m.end():stop.start()].strip("\n")
        fence = re.fullmatch(r"```(?:py|python)?[ \t]*\n(.*?)\n```\s*", s, re.I | re.S)
        changed[name] = (fence.group(1) if fence else s).rstrip()+"\n"
        pos = stop.end()
    if not changed:
        blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", reply, re.S | re.I)
        s = blocks[0] if len(blocks) == 1 else reply.strip()
        if not re.search(r"^def\s+"+("improve" if own else "solve")+r"\s*\(", s, re.M):
            return None, "No complete source found. Follow the file delimiters."
        changed["improve.py" if own else "solve.py"] = s.rstrip()+"\n"
    files = {**base, **changed}
    issue = check(files, own)
    return (None, issue) if issue else (files, None)


def variants(files):
    try:
        source = files["solve.py"]
        nodes = {n.targets[0].id: n for n in ast.parse(source).body
                 if isinstance(n, ast.Assign) and len(n.targets) == 1
                 and isinstance(n.targets[0], ast.Name)}
        choices = ast.literal_eval(nodes["SOLVER_VARIANTS"].value)
        node = nodes["SOLVER_CONFIG"]
        if not isinstance(choices, (list, tuple)) or not 2 <= len(choices) <= 3:
            return
        lines = source.splitlines(True)
        tail = lines[node.end_lineno-1].encode()[node.end_col_offset:].strip()
        if node.col_offset or (tail and not tail.startswith(b"#")):
            return
        current = ast.dump(node.value)
        for k, choice in enumerate(choices):
            literal = repr(choice)
            if len(literal) > 2000:
                continue
            ast.literal_eval(literal)
            if any(ast.dump(ast.parse(expr, mode="eval").body) == current
                   for expr in (literal, f"SOLVER_VARIANTS[{k}]")):
                continue
            s = "".join(lines[:node.lineno-1])+"SOLVER_CONFIG = "+literal+"\n"
            draft = {**files, "solve.py": s+"".join(lines[node.end_lineno:])}
            if not check(draft):
                yield draft, clip(literal, 100)
    except Exception:
        return


def ordering(practice):
    rng = random.Random(73129)
    ids = list(range(len(practice)))
    rng.shuffle(ids)
    ids.sort(key=lambda i: len(dump(practice[i]["puzzle"])))
    n = len(ids)
    k = max(1, min(8, n//4))
    groups = [ids[n*j//k:n*(j+1)//k] for j in range(k)]
    for g in groups:
        rng.shuffle(g)
    result = []
    while any(groups):
        rng.shuffle(groups)
        for g in groups:
            if g:
                result.append(g.pop())
    return result


def plan(n, calls, trials, baseline):
    """Fund every generation first, then matched validation and optional experiments."""
    if not n or not trials or not calls:
        return 0, 0, False
    initial = baseline and trials >= (calls+1)*min(n, 10)
    main = min(trials, calls+int(initial))
    finalists = min(main, 3)
    blind = 0
    if finalists >= 2 and n >= 8 and trials >= 5*main+2*finalists:
        blind = min(max(2, round(.3*n)), n-5, trials//(3*finalists),
                    (trials-5*main)//finalists)
    available = trials-blind*finalists
    extras = min(calls, max(0, available//36-main))
    size = min(n-blind, max(1, available//(main+extras)))
    return size, blind*finalists, initial


def profile(practice, ids):
    parts = [f"{len(ids)} visible examples. Observed ranges are not guarantees."]
    for field in ("puzzle", "answer"):
        vals = [practice[i][field] for i in ids]
        if not vals:
            continue
        fields = [(field, vals)]
        if all(isinstance(v, dict) for v in vals):
            keys = sorted({k for v in vals for k in v}, key=str)[:16]
            fields.extend((field+"."+str(k), [v[k] for v in vals if k in v]) for k in keys)
        for name, vs in fields:
            counts = {}
            for v in vs:
                t = type(v).__name__
                counts[t] = counts.get(t, 0)+1
            line = name+" "+dump(counts)
            nums = []
            if all(isinstance(v, (list, tuple, str, dict)) for v in vs):
                nums = sorted(map(len, vs))
                line += " length"
            elif all(type(v) in (int, float) for v in vs):
                nums = sorted(vs)
            if nums:
                line += " min/median/max "+clip(dump([nums[0], nums[len(nums)//2], nums[-1]]), 150)
            if all(isinstance(v, (list, tuple)) for v in vs):
                rows = [x for v in vs for x in v[:15]]
                widths = [len(x) for x in rows if isinstance(x, (list, tuple, str))]
                if widths:
                    line += f" inner lengths {min(widths)}..{max(widths)}"
                if rows and isinstance(rows[0], dict):
                    line += " sample keys "+clip(dump(list(rows[0])), 180)
            if all(isinstance(v, (str, int, float, bool)) for v in vs):
                freq = {}
                for v in vs:
                    s = dump(v)
                    freq[s] = freq.get(s, 0)+1
                    if len(freq) > 12:
                        break
                if len(freq) <= 12 and max(map(len, freq)) <= 60:
                    line += " frequencies "+dump(freq)
            parts.append(line)
    return clip("\n".join(parts), 3800)


def example(p, limit, outputs=()):
    fields = [("Input", dump(p["puzzle"])), ("Reference", dump(p["answer"]))]
    fields.extend(outputs)
    head = "ID "+clip(dump(p["id"]), 100)
    left = max(0, limit-len(head)-sum(len(k)+4 for k, _ in fields))
    caps = [0]*len(fields)
    for k, j in enumerate(sorted(range(len(fields)), key=lambda j: len(fields[j][1]))):
        caps[j] = min(len(fields[j][1]), left//(len(fields)-k))
        left -= caps[j]
    return "\n".join([head]+[key+": "+clip(s, caps[j]) for j, (key, s) in enumerate(fields)])


def examples(practice, ids, turn, budget, exclude=()):
    excluded = set(exclude)
    pool = [i for i in ids if i not in excluded]
    if not pool:
        return ""
    random.Random(1831+turn).shuffle(pool)
    sizes = sorted(pool, key=lambda i: len(dump(practice[i]["puzzle"])))
    costs = {i: len(dump(practice[i]["puzzle"]))+len(dump(practice[i]["answer"]))+100
             for i in pool}
    priority = [min(pool, key=costs.get), sizes[len(sizes)//2], sizes[-1]]
    classes = {}
    for i in pool:
        a = practice[i]["answer"]
        s = dump(a)
        key = s if len(s) <= 60 else (type(a).__name__, len(s).bit_length())
        classes.setdefault(key, []).append(i)
    if len(classes) <= 12:
        priority.extend(min(g, key=costs.get) for g in classes.values())
    parts = []
    for i in dict.fromkeys(priority+pool):
        if budget < 180 or len(parts) >= 100:
            break
        cap = min(budget, 14000 if not parts else 6000)
        if len(parts) >= 3 and costs[i] > cap and budget < 3000:
            continue
        item = example(practice[i], cap)
        parts.append(item)
        budget -= len(item)+2
    return "\n\n".join(parts)


def run(files, panel, practice, api, label, family):
    if not panel or len(panel) > api.trials_left:
        return None
    ids = [practice[i]["id"] for i in panel]
    index = {dump(x): i for x, i in zip(ids, panel)}
    try:
        report = api.try_out(files, ids)
        if not isinstance(report, dict):
            report = {"error": "Missing evaluation report"}
    except Exception as exc:
        report = {"error": "Evaluation exception: "+str(exc)}
    rows = {}
    results = report.get("results")
    for row in results if isinstance(results, (list, tuple)) else ():
        if not isinstance(row, dict) or "id" not in row:
            continue
        i = index.get(dump(row["id"]))
        if i is None:
            continue
        try:
            s = float(row["score"])
            if math.isfinite(s):
                rows[i] = (min(1., max(0., s)), row.get("submitted"))
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
    return dict(files=files, panel=panel, rows=rows, family=family, label=label,
                score=sum(v[0] for v in rows.values())/len(panel),
                error=clip(report.get("error") or "", 2400),
                log=clip(report.get("log") or "", 1000))


def value(c, i):
    return c["rows"].get(i, (0., None))[0]


def clean(c):
    return not c["error"] and len(c["rows"]) == len(c["panel"])


def rank(c):
    return (round(c["score"], 10), clean(c), len(c["rows"]), not bool(c["error"]),
            " config " not in c["label"], c["family"] >= 0)


def gain(c, best):
    return sum(max(0., value(c, i)-value(best, i)) for i in best["panel"])


def different(c, best):
    return sum(c["rows"][i][1] != best["rows"][i][1]
               for i in c["rows"].keys() & best["rows"].keys())


def outline(files):
    parts = []
    for name, source in sorted(files.items()):
        tree = ast.parse(source)
        names = [n.name for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))]
        parts.append(name+" "+(ast.get_docstring(tree) or "")+" Definitions: "+", ".join(names))
    return clip("\n".join(parts), 1800)


def alternative(base, files, limit):
    full = show(files)
    parts = []
    for name, source in files.items():
        if base.get(name) == source:
            continue
        a, b = base.get(name, "").splitlines(), source.splitlines()
        if len(a)+len(b) > 3000:
            return clip(full, limit)
        parts.extend(difflib.unified_diff(a, b, fromfile="base/"+name,
                                         tofile="alternative/"+name, n=3, lineterm=""))
    diff = "\n".join(parts)
    if len(diff) < .65*len(full) and len(diff) <= limit:
        return "Changes from base:\n"+diff
    return clip(full, limit)


def summary(c, best):
    ds = [value(c, i)-value(best, i) for i in best["panel"]]
    scores = [value(c, i) for i in best["panel"]]
    s = (f'{c["label"]}: mean {c["score"]:.6f}, full {sum(x >= .999999 for x in scores)}, '
         f'zero {sum(x <= 1e-9 for x in scores)}, missing {len(scores)-len(c["rows"])}')
    if c is not best:
        s += (f", vs leader {sum(x > 1e-7 for x in ds)} wins, "
              f"{sum(x < -1e-7 for x in ds)} losses, {different(c, best)} outputs differ, "
              f"mean recoverable gain {gain(c, best)/len(ds):.5f}")
    if c["error"]:
        s += ", error "+clip(c["error"], 450)
    return s


def discrepancy(a, b):
    if type(a) != type(b):
        return f"reference type {type(a).__name__}, returned type {type(b).__name__}"
    if isinstance(a, dict):
        keys = [k for k in a if k not in b or a[k] != b[k]]
        return clip(dump({"missing or unequal": keys[:12], "extra": [k for k in b if k not in a][:8],
                          "first pair": [a[keys[0]], b.get(keys[0])] if keys else []}), 600)
    if isinstance(a, (str, list, tuple)):
        count = 0
        first = ""
        for j, (x, y) in enumerate(zip(a, b)):
            if x != y:
                if not count:
                    first = f", first at {j}: "+clip(dump([x, y]), 300)
                count += 1
        return f"lengths {len(a)}/{len(b)}, unequal aligned positions {count}"+first
    if type(a) in (float, int):
        return "returned minus reference "+clip(dump(b-a), 100)
    return ""


def feedback(practice, candidates, best, last, shown, turn):
    panel = best["panel"]
    parts = [f"Common development panel of {len(panel)}. Missing results count as zero. "
             "Small differences are noisy. Structural differences may be valid alternatives."]
    families = {}
    for c in candidates:
        families.setdefault(c["family"], []).append(c)
    for group in list(families.values())[-8:]:
        parts.extend(summary(c, best) for c in group)
        champion = max(group, key=rank)
        if champion["family"] != best["family"]:
            parts.append("Approach of "+champion["label"]+"\n"+outline(champion["files"]))
    for c in (best, last if last is not best else None):
        if c and (c["error"] or c["log"]):
            parts.append(c["label"]+" execution feedback\n"+c["error"]+"\n"+c["log"])
    rivals = sorted((c for c in candidates if c is not best),
                    key=lambda c: (gain(c, best), rank(c)), reverse=True)
    other = rivals[0] if rivals and gain(rivals[0], best) > 1e-7 else None
    oracle = {i: max(candidates, key=lambda c: value(c, i)) for i in panel}
    ceiling = sum(value(oracle[i], i) for i in panel)/len(panel)
    parts.append(f"Best measured output per input would average {ceiling:.6f}. "
                 "This measures complementarity only. References are unavailable at solve time.")
    sizes = {i: len(dump(practice[i]["puzzle"])) for i in panel}
    ordered = sorted(panel, key=sizes.get)
    columns = [best]
    for c in rivals:
        if len(columns) >= 5:
            break
        if all(any(abs(value(c, i)-value(f, i)) > 1e-7 for i in panel) for f in columns):
            columns.append(c)
    parts.append("Paired [ID, input chars, scores...] with null for missing. Columns "
                 +dump([c["label"] for c in columns])+"\n"+clip(dump([
                     [practice[i]["id"], sizes[i]]+
                     [round(value(c, i), 5) if i in c["rows"] else None for c in columns]
                     for i in ordered]), 4500))
    failed = [i for i in panel if value(best, i) < .999999]
    random.Random(917+turn).shuffle(failed)
    wins = [i for i in failed if value(oracle[i], i) > value(best, i)+1e-7]
    winset = set(wins)
    shared = [i for i in failed if i not in winset]
    lost = [i for i in panel if last and value(last, i)+1e-7 < value(best, i)]

    def cost(i):
        return sizes[i]+len(dump(practice[i]["answer"]))

    def visits(i):
        return shown.get(i, 0)

    queues = [
        sorted(failed, key=lambda i: (i in best["rows"], visits(i), value(best, i), cost(i))),
        sorted(wins, key=lambda i: (visits(i), value(best, i)-value(oracle[i], i))),
        sorted(shared, key=lambda i: (visits(i), cost(i))),
        sorted(lost, key=lambda i: value(last, i)-value(best, i))[:2],
        sorted(failed, key=lambda i: (visits(i), -sizes[i])),
        sorted(failed, key=lambda i: (visits(i), -value(best, i))),
    ]
    if failed:
        target = sizes[queues[0][0]]
        queues.insert(3, sorted((i for i in panel if value(best, i) >= .999999),
                                key=lambda i: abs(sizes[i]-target))[:1])
    chosen = []
    remaining = 23000
    for k in range(max(map(len, queues))):
        if remaining < 400 or len(chosen) >= 24:
            break
        for q in queues:
            if k >= len(q) or q[k] in chosen or remaining < 400 or len(chosen) >= 24:
                continue
            i = q[k]
            compare = [best]
            if i in winset:
                compare.append(oracle[i])
            if i in lost and all(last is not c for c in compare):
                compare.append(last)
            outputs = []
            for c in compare:
                row = c["rows"].get(i)
                outputs.append((c["label"]+f" score={value(c, i):.6g}",
                                dump(row[1]) if row else "<missing>"))
            suffix = ""
            if i in failed and i in best["rows"]:
                diff = discrepancy(practice[i]["answer"], best["rows"][i][1])
                if diff:
                    suffix = "\nLeader comparison: "+diff
            cap = min(10000 if not chosen else 6000, remaining-len(suffix))
            if cap < 300:
                continue
            item = example(practice[i], cap, outputs)+suffix
            parts.append(item)
            chosen.append(i)
            shown[i] = visits(i)+1
            remaining -= len(item)+2
    if other:
        parts.append("COMPLEMENTARY IMPLEMENTATION "+other["label"]+
                     " separate from base\n"+alternative(best["files"], other["files"], 18000))
    if last and last is not best and last is not other:
        parts.append("LATEST REJECTED IMPLEMENTATION "+last["label"]+
                     " separate from base\n"+alternative(best["files"], last["files"],
                                                          12000 if not clean(last) else 6500))
        if clean(last) and not different(last, best):
            parts.append("Identical measured outputs. Check for an inactive change or fallback.")
    if not clean(best):
        task = ("Repair execution failures first. Trace actual types, error, scale, runtime and "
                "fallback paths. Ensure the intended algorithm runs and returns a legal answer.")
    elif best["score"] >= .999999:
        task = ("Practice is saturated. Audit correctness against the rules and seek counterexamples "
                "to assumptions, unsupported inputs and performance cliffs. Preserve proven behavior.")
    elif ceiling-best["score"] > .12*(1-best["score"]):
        task = ("SYNTHESIS. Explain paired wins and regressions mechanistically. Derive a unified "
                "algorithm, shared candidate pool with objective evaluation, or rule-justified "
                "selector. Avoid incidental thresholds. Attack shared failures too.")
    else:
        task = ("Most lost credit is shared. Locate the earliest wrong decision on a complete "
                "failure. Distinguish model error, insufficient search and code defects. "
                "Derive a falsifiable explanation and implement a substantive improvement. "
                "Reconsider representation and objective. Avoid repeating ineffective changes.")
    parts.append(task)
    return "\n\n".join(parts), chosen


def prompt(world, practice, visible, base, candidates, independent, last, turn,
           left, experiments, shown, note, pending):
    """Return only text. The caller chooses and retains the response base."""
    parts = [SOLVER, "WORLD RULES\n"+world, "VISIBLE PROFILE\n"+profile(practice, visible)]
    if experiments:
        parts.append(EXPERIMENT+f"\nFunding for {experiments} additional setting(s). "
                     "Use up to "+str(experiments+1)+" entries, strongest alternative first.")
    else:
        parts.append("No additional settings funded. Prioritize one strong standalone solution.")
    chosen = []
    best = max(candidates, key=rank) if candidates else None
    if independent:
        parts.append("INDEPENDENT DISCOVERY. Another solver exists. Its code and predictions "
                     "are withheld. Return a complete self-contained solve.py. Develop a "
                     "competing mathematical or generative model from first principles. "
                     "Challenge the natural first approach. Look for a different source of "
                     "information or computational leverage. Later sessions can combine ideas.")
        failed = sorted((i for i in best["panel"] if value(best, i) < .999999),
                        key=lambda i: (value(best, i), len(dump(practice[i]["puzzle"]))))
        if failed:
            chosen = list(dict.fromkeys(failed[:4]+failed[len(failed)//2:len(failed)//2+2]
                                        +[max(failed, key=lambda i: len(dump(practice[i]["puzzle"])))]))
            parts.append("Earlier solver lost credit here. Infer why independently.\n"+
                         examples(practice, chosen, turn, 13000))
    else:
        parts.append("RESPONSE BASE\n"+show(base))
        if best:
            parts.append("Current measured leader: "+best["label"])
            report, chosen = feedback(practice, candidates, best, last, shown, turn)
            parts.append(report)
            if pending and pending[-1] != base:
                parts.append("Unmeasured proposal separate from base\n"+
                             alternative(base, pending[-1], 11000))
        elif pending:
            parts.append("No measurements available. Independently derive expected behavior, "
                         "trace the draft on examples, repair defects and improve its weakest step. "
                         "Preserve sound algorithms. Return unchanged source if already reliable.")
        else:
            parts.append("Derive a scalable solution from first principles. Aim for a high ceiling "
                         "on this first attempt. Exploit assumptions supported by rules or evidence.")
        if note:
            parts.append("LAST ATTEMPT FEEDBACK\n"+note)
    if visible:
        parts.append("PRACTICE EXAMPLES. Long fields may be clipped.\n"+
                     examples(practice, visible, turn, 29000 if independent or not best else 12000,
                              chosen))
    else:
        parts.append("No practice examples available. Derive and trace your own boundary cases.")
    if left == 1:
        parts.append("Final call. Implement the strongest reliable improvement. Audit actual "
                     "control flow, correctness, worst-case time and preservation of successes.")
    parts.append("Return complete changed files with all helpers and imports using the specified format.")
    return "\n\n".join(parts)


def finalists(candidates, count):
    ranked = sorted(candidates, key=rank, reverse=True)
    chosen = ranked[:1]
    remaining = ranked[1:]
    while remaining and len(chosen) < count:
        def priority(c):
            distance = min(sum(abs(value(c, i)-value(f, i)) for i in c["panel"])
                           /len(c["panel"]) for f in chosen)
            independent = all(c["family"] != f["family"] for f in chosen)
            same = any(c["rows"].keys() == f["rows"].keys() and not different(c, f)
                       for f in chosen)
            return (c["score"]+min(.035, .18*distance)+.01*independent
                    -.035*same-.012*(not clean(c)), rank(c))
        c = max(remaining, key=priority)
        chosen.append(c)
        remaining.remove(c)
    return chosen


def select(candidates, unused, practice, api):
    leader = max(candidates, key=rank)
    available = int(api.trials_left)
    if len(candidates) < 2 or not unused or available < 2:
        return leader["files"]
    # Favor a sufficiently large common holdout over many poorly measured finalists.
    target = min(len(unused), max(1, available//3))
    count = min(len(candidates), max(2, available//target), 6, available)
    chosen = finalists(candidates, count)
    ids = unused[:available//len(chosen)]
    measured = []
    for c in chosen:
        extra = run(c["files"], ids, practice, api, c["label"], c["family"])
        if extra is None:
            return leader["files"]
        measured.append((c, extra))
    if not any(e["rows"] for _, e in measured):
        return leader["files"]

    def final_rank(pair):
        c, e = pair
        n, m = len(c["panel"]), len(ids)
        pooled = (n*c["score"]+1.5*m*e["score"])/(n+1.5*m)
        reliable = clean(c) and clean(e)
        return (round(pooled-.008*(not reliable), 10), reliable,
                len(c["rows"])+len(e["rows"]), round(e["score"], 10), rank(c))
    return max(measured, key=final_rank)[0]["files"]


def improve(files, world, practice, api):
    calls = max(0, int(api.calls_left))
    if not calls:
        return files
    practice = list(practice)
    world = world if isinstance(world, str) else dump(world)
    trials = max(0, int(api.trials_left))
    order = ordering(practice)
    baseline = len(files.get("solve.py", "").strip()) >= 180 and not check(files)
    size, reserve, initial = plan(len(order), calls, trials, baseline)
    panel = order[:size]
    unused = order[size:]
    # With no trials all examples can be shown. Otherwise isolate the entire holdout.
    visible = panel if size else order
    candidates, pending = [], []
    seen, shown = set(), {}
    note = ""
    last = None
    challenged = False

    def key(draft):
        return tuple((name, source.strip()) for name, source in sorted(draft.items()))

    def evaluate(draft, label, family):
        fingerprint = key(draft)
        if fingerprint in seen:
            return None
        c = run(draft, panel, practice, api, label, family)
        if c is not None:
            seen.add(fingerprint)
            candidates.append(c)
        return c

    if initial:
        evaluate(files, "starting solver", -1)

    for turn in range(calls):
        left = min(calls-turn, max(0, int(api.calls_left)))
        if not left:
            break
        best = max(candidates, key=rank) if candidates else None
        independent = bool(best and clean(best) and best["score"] < .995 and not challenged
                           and left >= 2 and last and clean(last) and not note)
        # An independent answer must supply its own entry point and dependencies.
        base = {} if independent else (
            best["files"] if best else pending[-1] if pending else files)
        spare = int(api.trials_left)-reserve-left*size
        extras = max(0, spare//size) if size else 0
        experiments = min(2 if left == 1 or extras > left else 1, extras)
        try:
            request = prompt(world, practice, visible, base, candidates, independent,
                             last, turn, left, experiments, shown, note, pending)
            if not isinstance(request, str):
                raise TypeError("Expected a text prompt")
        except Exception as exc:
            independent = False
            base = best["files"] if best else pending[-1] if pending else files
            sample = [practice[i] for i in visible[:8]]
            request = "\n\n".join([SOLVER, "WORLD RULES\n"+world, "RESPONSE BASE\n"+show(base),
                                    "Examples\n"+clip(dump(sample), 18000),
                                    "Improve correctness, algorithm and scalability.",
                                    (best["error"]+"\n"+best["log"]) if best else "",
                                    note, "Diagnostic unavailable: "+clip(exc, 300)])
        try:
            reply = api.ask(request)
            draft, problem = receive(reply, base)
        except Exception as exc:
            note = "Unusable response: "+clip(exc, 700)
            continue
        if problem:
            note = "Unusable reply. "+problem
            if reply:
                note += "\nPrevious response, possibly clipped:\n"+clip(reply, 12000)
            continue
        if key(draft) in seen:
            note = ("That implementation was already measured. Resolve a concrete weakness "
                    "or develop a substantively different algorithm.")
            if best and clean(best) and best["score"] >= .999999:
                break
            continue
        note = ""
        available = int(api.trials_left)-reserve
        # With just one panel left, retain it for the final revision. If that
        # revision fails to parse, evaluate the most recent valid deferred source.
        if not size or available < size or (left > 1 and available < 2*size):
            pending.append(draft)
            continue
        result = evaluate(draft, "draft "+str(turn+1), turn)
        if result is None:
            pending.append(draft)
            continue
        challenged |= independent
        group = [result]
        remaining = min(calls-turn-1, max(0, int(api.calls_left)))
        if experiments and (result["score"] < .999999 or not clean(result)):
            for variant, setting in variants(draft):
                if len(group) > experiments or api.trials_left < reserve+(remaining+1)*size:
                    break
                c = evaluate(variant, f"draft {turn+1} config {setting}", turn)
                if c is not None:
                    group.append(c)
        last = max(group, key=rank)
        if (best and clean(best) and best["score"] >= .999999
                and clean(last) and last["score"] >= .999999):
            break

    if size:
        for draft in reversed(pending):
            if api.trials_left < size+reserve:
                break
            evaluate(draft, "deferred proposal", calls)
    if not candidates:
        return pending[-1] if pending else files

    # A wholly failed evaluation should still provide repair feedback, but a
    # known crashing program is a poor fallback when an untested draft exists.
    if all(c["score"] == 0 and not clean(c) for c in candidates):
        for draft in reversed(pending):
            if key(draft) not in seen:
                return draft
        if baseline and not initial:
            return files
        if not any(c["rows"] for c in candidates):
            viable = [c for c in candidates if not c["error"] and c["family"] >= 0]
            if viable:
                return viable[-1]["files"]
            if baseline:
                return files
            # Try the remaining independent sample before giving up on all
            # generated code. An early execution failure can obscure other cases.
            if unused and api.trials_left and len(candidates) == 1:
                c = candidates[0]
                extra = run(c["files"], unused[:int(api.trials_left)], practice, api,
                            c["label"], c["family"])
                if extra and extra["rows"]:
                    return c["files"]
            if not unused or api.trials_left < 2:
                return files
    try:
        return select(candidates, unused, practice, api)
    except Exception:
        return max(candidates, key=rank)["files"]


def record_notes(record):
    if not isinstance(record, dict):
        return ""
    drafts = record.get("drafts")
    if not isinstance(drafts, list):
        return ""
    notes = [f"{len(drafts)} recorded evaluations. Settings, initial solvers and validation "
             "can produce multiple evaluations per generation."]
    groups = {}
    for i, d in enumerate(drafts):
        if isinstance(d, dict) and isinstance(d.get("score"), (int, float)):
            groups.setdefault(str(d.get("puzzles", "?")), []).append((i+1, d["score"]))
    for size, entries in list(groups.items())[:8]:
        peak = max(entries, key=lambda x: x[1])
        notes.append(f"Panel size {size}: {len(entries)} evaluations, first "
                     f"{entries[0][1]:.5f}, peak {peak[1]:.5f} at evaluation {peak[0]}.")
    notes.append("Panel sizes may represent disjoint samples. Aggregate observations alone "
                 "do not establish why a solver succeeded or failed.")
    return "\n".join(notes)


def rewrite(files, record, api):
    total = max(0, int(api.calls_left))
    if not total:
        return files
    budget = record.get("budget", {}) if isinstance(record, dict) else {}
    error = record.get("error") if isinstance(record, dict) else None
    context = "\n\n".join([IMPROVER, "Reported improve budget: "+dump(budget),
                            "LAST JOB\n"+clip(dump(record), 16000),
                            "Reported error\n"+clip(error, 3000) if error else "",
                            record_notes(record)])
    current = files
    issue = ""
    for turn in range(total):
        if api.calls_left <= 0:
            break
        if turn == 0:
            task = ("Identify the highest-impact weaknesses indicated by source and limited "
                    "evidence. Fix execution blockers first. Write a complete improved implementation. "
                    "Preserve effective mechanisms. Trace actual call and trial spending. "
                    "Keep the program compact enough for future sessions to reproduce.")
        else:
            task = ("Independently audit this proposed successor. Trace the first successful "
                    "generation from entry through prompt construction, response parsing, evaluation "
                    "and selection. Verify every changed helper's arguments, return shape and callers. "
                    "Check budget arithmetic at several practice sizes including zero, malformed "
                    "replies, execution failures, independent discovery, measured feedback, "
                    "validation isolation, recursive rewriting and embedded delimiters. Correct "
                    "concrete defects and preserve sound improvements. If satisfactory return "
                    "the same complete files.")
        request = context+"\n\nCURRENT PROGRAM\n"+show(current)+"\n\n"+task
        if issue:
            request += "\n\nPrevious response could not be used:\n"+issue
        try:
            reply = api.ask(request)
            draft, problem = receive(reply, current, own=True)
        except Exception as exc:
            issue = clip(exc, 1000)
            continue
        if problem:
            issue = problem
            if reply:
                issue += "\n"+clip(reply, 5500)
            continue
        current = draft
        issue = ""
    return current
