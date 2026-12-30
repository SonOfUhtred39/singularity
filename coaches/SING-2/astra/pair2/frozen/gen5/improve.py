"""Develop general solvers through hypothesis testing and paired experiments."""

import ast
import collections
import difflib
import json
import math
import random
import re
import statistics
import zlib


END = "=" * 3 + " END " + "=" * 3
HEAD = "=" * 3 + " FILE: name.py " + "=" * 3
FORMAT = (
    "Return complete changed files without markdown, in this format:\n"
    + HEAD + "\n<full source>\n" + END +
    "\nOmitted files stay unchanged. Alternatively return ONLY a JSON object "
    'like {"edits":[["solve.py","unique exact old text","replacement"]]}. '
    "Edits apply sequentially. Use JSON escaping. For whole top-level "
    "function or class replacements you may instead return "
    '{"definitions":[["solve.py","function_name","def function_name(...):\\n    ..."]]}. '
    "Missing definitions are appended. Do not mix formats."
)

SOLVER = """Design an algorithm maximizing expected mean score on NEW
puzzles from an unfamiliar distribution. You have no tools. Treat the world,
examples, previous code and measurements as evidence. Never recognize
practice cases, store their answers, or exploit the evaluator.

IMPLEMENTATION
solve.py defines solve(puzzle) returning a JSON-serializable answer.
Fresh Python 3.13 process per puzzle, standard library only, 2 processor
seconds, 1 GB memory. No model, network, files, subprocesses or printing.
Use simple Python module names, at most ten files and 100 KB combined.
For expensive computations obtain a legal answer early, use process_time
with a safety margin, and bound work between deadline checks.

REASONING
Reconstruct the task, available information, legal answer space, distribution
of instances and actual reward. Work through concrete examples mentally.
Distinguish what produces reference answers from what maximizes reward.
Check for nonunique, noisy or suboptimal references, partial credit,
asymmetric costs and opportunities to trade precision against coverage.
Look for structure that changes the difficulty of the problem. Consider
alternate representations, exact subproblems, invariants, decomposition,
efficient encodings, latent explanations and sufficient statistics.
For optimization, implement a faithful fast objective and validity check
when possible. Generate diverse feasible candidates and improve them.
For inference distinguish the estimated mechanism from the decision rule
maximizing expected utility. For search estimate actual state counts, use
bounds, exploit symmetries and prioritize promising states. Use relevant
ideas only. Prefer an algorithmic insight over a generic heuristic.

EXPERIMENT DESIGN
Start solve.py with brief comments naming the method, uncertain assumptions,
and meaning of each setting. When useful include a top-level line exactly:
TUNE = 0  # variants: 3
Use 2 or 3 settings numbered from zero. Each runs independently and must
be a complete solver. Make the assigned setting your strongest bet.
Other settings should distinguish plausible hypotheses, representations,
decision rules or search algorithms. Avoid cosmetic parameter changes.
A useful experiment changes predictions on a meaningful fraction of cases.
If earlier variants rarely disagree, spend new settings on different ideas.

When later iterations remain, optionally define TRACE = None at module level.
Inside solve you may use
    if TRACE is not None:
        TRACE.update({"confidence": confidence, "branch": branch})
Use actual compact signals that explain failures, such as estimated reward,
feasibility, bounds, ambiguity, search coverage, fallback reasons, evidence
for competing explanations or disagreement among internal methods.
Numeric and categorical signals are analyzed against measured scores.
For tasks with meaningful exact reference matches you can additionally use
    if TRACE is not None:
        TRACE["alternatives"] = {"method_name": alternative_answer}
for a few compact alternative predictions already computed. The harness
compares these with references and reports potential recoveries. This is
diagnostic only, genuine scores require separate TUNE settings.
Keep the whole dictionary JSON serializable and under 700 characters.
Never depend on TRACE for the answer. It stays None in delivered code.

Before submitting mentally execute the program on a small concrete input.
Check shapes, mutation, indices, signs, variable scope, imports, termination,
empty cases, output types and every TUNE setting. Include all helpers.
"""

CONTRACT = """You are writing the successor of a Python program that calls
a language model to develop solvers for unfamiliar puzzle distributions.
Its successor will write its own successor. Maximize expected solver scores
on NEW puzzles across unseen worlds with equal budgets. Put nothing specific
to one world in the improver.

improve.py must define improve(files, world, practice, api) and
rewrite(files, record, api). Both return complete filename-to-source mappings.
improve receives {"solve.py": source}, a world description and a list of
{"id","puzzle","answer"}. Solvers define solve(puzzle) in solve.py, standard
library only, fresh Python 3.13 process per puzzle with 2 processor seconds
and 1 GB memory. No model, network, files or subprocesses for solvers.
Use simple Python module names, at most ten files and 100 KB combined.

api.ask(prompt) and api.ask_many(prompts) call fresh model sessions without
memory or tools. api.calls_left is the remaining call budget. Excess calls
return None. api.try_out(files, ids) runs practice puzzles and returns
{"results":[{"id","submitted","score"}],"error","log"}. The error is the
first error and log is the end of printed output. api.trials_left is the
remaining practice puzzle execution budget. rewrite receives its own files
and a record of the last job, has a small independent model budget, and
cannot use try_out.

The improver runs with Python 3.13 standard library, two cores, 1 GB memory,
no network, /tmp and subprocesses available, ten minutes excluding waiting
for replies and try-outs. Improver filenames begin with improve and end
with .py, at most ten files and 100 KB in total.
"""


def dump(x):
    try:
        return json.dumps(x, ensure_ascii=False, separators=(",", ":"),
                          default=str)
    except Exception:
        return str(x)


def canonical(x):
    try:
        return json.dumps(x, sort_keys=True, ensure_ascii=True,
                          separators=(",", ":"), default=str)
    except Exception:
        return dump(x)


def clip(x, n):
    s = str(x)
    if len(s) <= n:
        return s
    if n < 50:
        return s[:max(0, n)]
    mark = " ... [middle omitted] ... "
    a = (n-len(mark))*2//3
    return s[:a]+mark+s[-(n-len(mark)-a):]


def show(files):
    return "\n".join("=== FILE: "+n+" ===\n"+s.rstrip("\n")+"\n"+END
                     for n, s in sorted(files.items()))


def valid(files, own=False):
    main = "improve.py" if own else "solve.py"
    if main not in files or len(files) > 10:
        return "Missing "+main+" or too many files"
    total = 0
    for name, src in files.items():
        if not isinstance(name, str) or not isinstance(src, str):
            return "Invalid filename or source type"
        if not re.fullmatch(r"[A-Za-z0-9_]+\.py", name):
            return "Invalid filename "+name
        if own and not name.startswith("improve"):
            return "Improver names must start with improve"
        try:
            total += len(src.encode())
            if total > 100000:
                return "Combined sources exceed 100 KB"
            tree = ast.parse(src, name)
            compile(tree, name, "exec")
        except Exception as e:
            return name+" "+str(e)
        if name != main:
            continue
        funcs = {x.name: x for x in tree.body if isinstance(x, ast.FunctionDef)}
        required = {"improve": 4, "rewrite": 3} if own else {"solve": 1}
        for label, count in required.items():
            if label not in funcs:
                return "Missing top-level "+label
            a = funcs[label].args
            n = len(a.args)+len(a.posonlyargs)
            if (n-len(a.defaults) > count or (n < count and not a.vararg)
                    or any(v is None for v in a.kw_defaults)):
                return "Incorrect arguments for "+label
    return None


def unfence(s):
    ls = s.strip("\n").splitlines()
    if (len(ls) > 1 and ls[0].strip().lower() in
            ("```", "```python", "```py", "```json")
            and ls[-1].strip() == "```"):
        ls = ls[1:-1]
    return "\n".join(ls)+"\n"


def definition(src, label, new):
    kinds = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    items = [x for x in ast.parse(src).body
             if isinstance(x, kinds) and x.name == label]
    if len(items) > 1:
        raise ValueError("Ambiguous definition "+label)
    replacement = new.strip("\n")+"\n"
    if not items:
        return src.rstrip()+"\n\n\n"+replacement
    item = items[0]
    begin = min([item.lineno]+[x.lineno for x in item.decorator_list])-1
    lines = src.splitlines(True)
    return "".join(lines[:begin])+replacement+"".join(lines[item.end_lineno:])


HEADER = re.compile(r"^=== FILE: ([^\s]+) ===[ \t]*$", re.M)
ENDING = re.compile("^"+re.escape(END)+r"[ \t]*$", re.M)


def parse(reply, base, own=False):
    if not isinstance(reply, str) or not reply.strip():
        return None, "No reply"
    reply = reply.replace("\r\n", "\n").replace("\r", "\n")
    raw = unfence(reply.strip()).strip()
    draft = dict(base)
    try:
        if raw.startswith("{"):
            obj = json.loads(raw)
            modes = [k for k in ("edits", "definitions") if k in obj]
            if len(modes) != 1:
                raise ValueError("Use exactly one edit format")
            mode = modes[0]
            changes = obj[mode]
            if not isinstance(changes, list) or not changes:
                raise ValueError("Empty edit list")
            for j, item in enumerate(changes):
                if not isinstance(item, list) or len(item) != 3:
                    raise ValueError("Each edit requires three strings")
                name, old, new = item
                if not all(isinstance(t, str) for t in item):
                    raise ValueError("Edits require strings")
                if mode == "definitions":
                    draft[name] = definition(draft[name], old, new)
                elif not old or name not in draft or draft[name].count(old) != 1:
                    raise ValueError("Edit %d needs a unique match in %s: %s" %
                                     (j+1, name, clip(old, 450)))
                else:
                    draft[name] = draft[name].replace(old, new, 1)
        else:
            changes = {}
            pos = 0
            while True:
                h = HEADER.search(reply, pos)
                if not h:
                    break
                name = h[1]
                if name in changes:
                    raise ValueError("Duplicate file "+name)
                start = h.end()+1
                end = ENDING.search(reply, start)
                while end:
                    src = unfence(reply[start:end.start()])
                    try:
                        compile(src, name, "exec")
                        break
                    except SyntaxError as e:
                        if "triple-quoted string" not in str(e):
                            break
                        later = ENDING.search(reply, end.end())
                        if not later:
                            break
                        end = later
                changes[name] = unfence(reply[start:end.start()] if end
                                        else reply[start:])
                if not end:
                    break
                pos = end.end()
            if not changes:
                fn = "improve" if own else "solve"
                blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```",
                                    reply, re.S)
                src = blocks[0] if len(blocks) == 1 else raw
                if not re.search(r"(?m)^def "+fn+r"\s*\(", src):
                    raise ValueError("No complete files found")
                changes[fn+".py"] = unfence(src)
            draft.update(changes)
        problem = valid(draft, own)
        return (None, problem) if problem else (draft, None)
    except Exception as e:
        return None, clip(e, 750)


def rejection(problem, reply):
    s = "Previous proposal rejected. "+str(problem)
    if isinstance(reply, str):
        m = re.search(r"line (\d+)", str(problem))
        if m:
            j = int(m[1])
            s += "\nNear error\n"+clip("\n".join(
                reply.splitlines()[max(0, j-7):j+7]), 1600)
        s += "\nProposal for repair\n"+clip(reply, 16000)
    return s


TUNE = re.compile(
    r"(?m)^TUNE[ \t]*=[ \t]*([012])[ \t]*#[ \t]*variants:[ \t]*([23])[ \t]*$")
TRACE = re.compile(r"(?m)^TRACE[ \t]*=[ \t]*None[ \t]*(?:#.*)?$")


def assignment(src, pattern, name):
    m = pattern.search(src)
    if not m:
        return None
    line = src.count("\n", 0, m.start())+1
    for x in ast.parse(src).body:
        if (isinstance(x, ast.Assign) and x.lineno == line and
                len(x.targets) == 1 and isinstance(x.targets[0], ast.Name)
                and x.targets[0].id == name):
            return m
    return None


def variants(files):
    src = files["solve.py"]
    m = assignment(src, TUNE, "TUNE")
    out = [files]
    if m:
        for k in range(int(m[2])):
            if str(k) != m[1]:
                text = src[:m.start(1)]+str(k)+src[m.end(1):]
                out.append({**files, "solve.py": text})
    return out


def identity(files):
    return tuple(sorted(files.items()))


def fingerprint(p):
    try:
        return str(zlib.crc32(canonical(p).encode()))
    except Exception:
        return ""


WRAPPER = '''
__dev_original = solve
def solve(puzzle):
    global TRACE
    TRACE = {}
    import time as _time
    try:
        import json as _j, zlib as _z
        _k = str(_z.crc32(_j.dumps(puzzle,sort_keys=True,
            separators=(",",":"),ensure_ascii=True,default=str).encode()))
    except Exception:
        _k = ""
    _start = _time.process_time()
    _r = __dev_original(puzzle)
    try:
        if _k:
            _d = dict(TRACE) if isinstance(TRACE,dict) else {}
            _d["_ms"] = round((_time.process_time()-_start)*1000,2)
            _t = _j.dumps(_d,ensure_ascii=True,separators=(",",":"),default=str)
            if len(_t) > 1200:
                _d.pop("alternatives",None)
                _t = _j.dumps(_d,ensure_ascii=True,separators=(",",":"),default=str)
            if len(_t) <= 1200:
                print("__MEASURE__"+_k+" "+_t)
    except Exception:
        pass
    return _r
'''


def instrument(files):
    src = files["solve.py"]
    if not assignment(src, TRACE, "TRACE"):
        return files
    out = {**files, "solve.py": src.rstrip()+"\n"+WRAPPER}
    return files if valid(out) else out


def score(row):
    try:
        v = float(row.get("score", 0))
        return v if math.isfinite(v) else 0.
    except Exception:
        return 0.


def mean(xs):
    return sum(xs)/max(1, len(xs))


def rounded(x):
    return round(x, 5)


def interleave(groups):
    return [g[j] for j in range(max(map(len, groups), default=0))
            for g in groups if j < len(g)]


def ordered(indices, data, seed):
    rng = random.Random(seed)
    ids = list(indices)
    rng.shuffle(ids)
    ids.sort(key=lambda i: len(data[i][0]))
    n = len(ids)
    k = min(8, max(1, n//4))
    groups = [ids[n*j//k:n*(j+1)//k] for j in range(k)]
    for g in groups:
        rng.shuffle(g)
    rng.shuffle(groups)
    return interleave(groups)


def split(data, calls, trials):
    order = ordered(range(len(data)), data, 83923)
    n = len(order)
    if not n or calls <= 0 or trials <= 0:
        return [], order
    if n <= 9:
        size = min(n, max(1, trials//calls))
    else:
        size = min(max(7, round(.55*n)),
                   max(1, int(.64*trials/max(1, 3*calls))))
        size = min(size, n-3, max(1, trials//calls))
    return order[:size], order[size:]


def pilot(idx, data, seed):
    if len(idx) <= 6:
        return list(idx)
    sizes = sorted(idx, key=lambda i: len(data[i][0]))
    order = ordered(idx, data, seed)
    return list(dict.fromkeys([sizes[len(idx)//2], sizes[-1], sizes[0]]
                              + order))[:min(5, max(3, len(idx)//7))]


class Candidate:
    def __init__(self, files, label, family):
        self.files, self.label, self.family = files, label, family
        self.scores, self.rows, self.traces = {}, {}, {}
        self.errors, self.log = [], ""
        self.traced = False
        self.outputs = {}
        m = TUNE.search(files["solve.py"])
        self.setting = m[1] if m else "-"
        self.size = sum(len(s) for s in files.values())

    def avg(self, idx):
        return mean([self.scores.get(i, 0.) for i in idx])

    def rank(self, idx):
        return (round(self.avg(idx), 10),
                -sum(i not in self.rows for i in idx),
                -bool(self.errors), -self.size)

    def perfect(self, idx):
        return bool(idx and not self.errors and all(
            i in self.rows and abs(self.scores.get(i, 0.)-1.) < 1e-7
            for i in idx))

    def summary(self, idx):
        vals = [self.scores.get(i, 0.) for i in idx]
        s = (f"{self.label} TUNE={self.setting} mean={mean(vals):.5f} "
             f"n={len(vals)} full={sum(abs(v-1.) < 1e-7 for v in vals)} "
             f"zero={sum(abs(v) < 1e-7 for v in vals)}")
        missing = sum(i not in self.rows for i in idx)
        if missing:
            s += f" missing={missing}"
        if self.errors:
            s += " error="+clip(self.errors[0], 550)
        return s


def trial(c, idx, practice, api, trace=False):
    ids = list(dict.fromkeys(i for i in idx if i not in c.scores))
    if not ids:
        return True
    if len(ids) > api.trials_left:
        return False
    files = instrument(c.files) if trace else c.files
    try:
        report = api.try_out(files, [practice[i]["id"] for i in ids])
        rows = {canonical(r["id"]): r for r in report.get("results") or []
                if isinstance(r, dict) and "id" in r}
        error = report.get("error")
        log = str(report.get("log") or "")
    except Exception as e:
        rows, error, log = {}, str(e), ""
    if error:
        c.errors.append(str(error))
    if files is not c.files:
        c.traced = True
        lookup = collections.defaultdict(list)
        for i in ids:
            lookup[fingerprint(practice[i]["puzzle"])].append(i)
        for k, text in re.findall(r"__MEASURE__(\d+) ([^\r\n]*)", log):
            if len(lookup[k]) == 1:
                try:
                    value = json.loads(text)
                    if isinstance(value, dict):
                        c.traces[lookup[k][0]] = value
                except Exception:
                    pass
        log = re.sub(r"__MEASURE__\d+ [^\r\n]*", "", log).strip()
    if log:
        c.log = clip(log, 1300)
    for i in ids:
        row = rows.get(canonical(practice[i]["id"]))
        if row is not None:
            c.rows[i] = row
            c.outputs[i] = fingerprint(row.get("submitted"))
        c.scores[i] = score(row or {})
    return True


def method(c):
    out = []
    for line in c.files["solve.py"].splitlines()[:20]:
        if line.lstrip().startswith("#"):
            out.append(line.strip("# "))
        elif line.strip():
            break
    return clip(" ".join(out), 900)


def paired(a, b, idx):
    ds = [a.scores[i]-b.scores[i] for i in idx]
    se = statistics.stdev(ds)/math.sqrt(len(ds)) if len(ds) > 1 else 0.
    return (mean(ds), se, sum(v > 1e-7 for v in ds),
            sum(v < -1e-7 for v in ds), sum(max(0., v) for v in ds))


def disagreements(a, b, idx):
    comparable = [i for i in idx if i in a.outputs and i in b.outputs]
    return (sum(a.outputs[i] != b.outputs[i] for i in comparable),
            len(comparable))


def alternate(best, history, idx, count=2):
    ceiling = dict(best.scores)
    result = []
    for _ in range(count):
        def value(c):
            return sum(max(0., c.scores[i]-ceiling[i]) for i in idx)
        winner = max(history, key=lambda c: (value(c), c.rank(idx)))
        if value(winner) < .00001:
            break
        result.append(winner)
        for i in idx:
            ceiling[i] = max(ceiling[i], winner.scores[i])
    return result


def shortlist(history, idx):
    """Prioritize measured quality and diversity of observed predictions."""
    pool = sorted(history, key=lambda c: c.rank(idx), reverse=True)
    if not pool:
        return []
    result = [pool.pop(0)]
    families = {result[0].family}
    while pool:
        def priority(c):
            different = []
            for a in result:
                d, n = disagreements(c, a, idx)
                score_diff = mean([abs(c.scores[i]-a.scores[i]) for i in idx])
                different.append(max(d/max(1, n), min(1., score_diff)))
            novelty = min(different)
            bonus = .015*min(1., 4*novelty)
            if c.family not in families:
                bonus += .008
            if novelty < 1e-8:
                bonus -= .035
            return (c.avg(idx)+bonus, c.rank(idx))
        c = max(pool, key=priority)
        pool.remove(c)
        result.append(c)
        families.add(c.family)
    return result


def features(x):
    out = {}

    def walk(v, path, depth):
        if len(out) >= 55:
            return
        if isinstance(v, (int, float)):
            try:
                if math.isfinite(v) and abs(v) < 1e90:
                    out[path] = v
            except Exception:
                pass
        elif isinstance(v, (str, dict, list, tuple)):
            out[path+".len"] = len(v)
            if isinstance(v, dict) and depth < 2:
                for j, (k, u) in enumerate(v.items()):
                    if j >= 16:
                        break
                    walk(u, path+"."+clip(k, 32), depth+1)
            elif isinstance(v, (list, tuple)) and v:
                sample = v[:100]
                if all(isinstance(u, (str, list, tuple, dict)) for u in sample):
                    sizes = list(map(len, sample))
                    out[path+".innerMin"] = min(sizes)
                    out[path+".innerMax"] = max(sizes)
                if all(isinstance(u, (float, int)) for u in sample):
                    try:
                        if all(math.isfinite(u) and abs(u) < 1e90 for u in sample):
                            out[path+".min"] = min(sample)
                            out[path+".max"] = max(sample)
                            out[path+".unique"] = len(set(sample))
                            out[path+".mean"] = rounded(mean(sample))
                    except Exception:
                        pass
            elif isinstance(v, str) and len(v) > 3:
                out[path+".alphabet"] = len(set(v[:1000]))
    walk(x, "$", 0)
    return out


def associations(columns, idx, best, other=None):
    rows = []
    seen = set()
    for name, pairs in columns.items():
        n = len(pairs)
        if n < max(5, .4*len(idx)):
            continue
        groups = collections.defaultdict(list)
        for v, i in pairs:
            groups[dump(v)].append(i)
        if len(groups) < 2:
            continue
        if len(groups) <= 5:
            parts = [(clip(k, 45), g) for k, g in groups.items() if len(g) >= 2]
        elif all(isinstance(v, (int, float)) for v, i in pairs):
            pairs = sorted(pairs)
            cuts = [j for j in range(max(2, n//4), min(n-1, 1+3*n//4))
                    if pairs[j-1][0] != pairs[j][0]]
            if not cuts:
                continue
            j = min(cuts, key=lambda k: abs(k-n/2))
            parts = [("<="+str(pairs[j-1][0]), [i for _, i in pairs[:j]]),
                     (">", [i for _, i in pairs[j:]])]
        else:
            continue
        if len(parts) < 2:
            continue
        sig = frozenset(frozenset(ids) for _, ids in parts)
        if sig in seen:
            continue
        seen.add(sig)
        values = [best.avg(ids) for _, ids in parts]
        gaps = [best.avg(ids)-other.avg(ids) for _, ids in parts] if other else []
        effect = max(max(values)-min(values), max(gaps)-min(gaps) if gaps else 0.)
        detail = [[label, len(ids), rounded(best.avg(ids))] +
                  ([rounded(other.avg(ids))] if other else [])
                  for label, ids in parts]
        rows.append((effect*math.sqrt(min(len(g) for _, g in parts)), [name, detail]))
    rows.sort(key=lambda x: -x[0])
    return [x[1] for x in rows[:7]]


def profile(idx, data, practice, best=None, other=None):
    if not idx:
        return "No examples available."
    out = [f"{len(idx)} visible practice examples."]
    for j, key in enumerate(("puzzle", "answer")):
        lengths = sorted(len(data[i][j]) for i in idx)
        types = collections.Counter(type(practice[i][key]).__name__ for i in idx)
        out.append(f"{key} types {dict(types)}, serialized lengths "
                   f"{lengths[0]}/{lengths[len(idx)//2]}/{lengths[-1]} "
                   "(min/median/max)")
    cols = collections.defaultdict(list)
    for i in idx:
        for k, v in features(practice[i]["puzzle"]).items():
            cols[k].append((v, i))
    ranges = []
    for k, pairs in cols.items():
        values = sorted(v for v, _ in pairs)
        if len(values) >= .5*len(idx) and values[0] != values[-1]:
            ranges.append([k, values[0], values[len(values)//2], values[-1]])
    if ranges:
        out.append("Input features [name,min,median,max], arrays sampled "
                   "at first 100 elements\n"+clip(dump(ranges), 2200))
    refs = collections.Counter(data[i][1] for i in idx)
    if refs and max(map(len, refs)) <= 100 and len(refs) <= 20:
        out.append("Reference frequencies\n"+clip(dump(refs.most_common()), 1100))
    if best:
        a = associations(cols, idx, best, other)
        if a:
            out.append("Exploratory input splits [feature,[[group,n,mean "
                       +best.label+(",mean "+other.label if other else "")+
                       "]]]. Selected for large effects, beware noise.\n"+
                       clip(dump(a), 2200))
    return "\n".join(out)


def trace_report(c, idx, practice):
    cols = collections.defaultdict(list)
    alternatives = collections.defaultdict(list)
    for i in idx:
        for k, v in c.traces.get(i, {}).items():
            if k == "alternatives" and isinstance(v, dict):
                if i not in c.rows:
                    continue
                ref = canonical(practice[i]["answer"])
                main = canonical(c.rows[i].get("submitted"))
                for label, answer in list(v.items())[:10]:
                    pred = canonical(answer)
                    alternatives[clip(label, 48)].append(
                        (i, pred == ref, main == ref, pred != main))
            elif isinstance(v, (bool, str, int, float)):
                try:
                    if isinstance(v, (int, float)) and not math.isfinite(v):
                        continue
                    cols[clip(k, 45)].append((v, i))
                except Exception:
                    pass
    rows = associations(cols, idx, c)
    out = []
    if rows:
        out.append("Diagnostic groups [signal,[[value or split,n,mean reward]]]"
                   " for "+c.label+"\n"+clip(dump(rows), 1900))
    if alternatives:
        report = []
        for label, cases in alternatives.items():
            recover = [i+1 for i, a, b, d in cases if a and not b]
            lose = [i+1 for i, a, b, d in cases if b and not a]
            report.append([label, len(cases), sum(d for i, a, b, d in cases),
                           sum(a for i, a, b, d in cases), len(recover),
                           len(lose), recover[:6], lose[:6]])
        out.append("Unscored internal alternatives for "+c.label+
                   " [name,n,disagreements,exact matches,recoveries,losses,"
                   "recovered examples,lost examples]. Exact reference match "
                   "can differ from reward.\n"+clip(dump(report), 1900))
    cases = sorted((i for i in idx if i in c.traces), key=c.scores.get)
    if cases:
        out.append("Sample diagnostics [example,reward,signals] "+c.label+"\n"+
                   clip(dump([[i+1, rounded(c.scores[i]), c.traces[i]]
                              for i in dict.fromkeys(cases[:3]+cases[-2:])]), 1800))
    return "\n".join(out)


def difference(a, b):
    out = []
    visits = 0

    def walk(x, y, path, depth):
        nonlocal visits
        visits += 1
        if visits > 5000 or len(out) >= 4:
            return
        if type(x) != type(y):
            out.append([path, type(x).__name__, type(y).__name__])
        elif isinstance(x, dict) and depth < 8:
            for k in x:
                if visits > 5000 or len(out) >= 4:
                    break
                q = path+"["+clip(dump(k), 35)+"]"
                if k in y:
                    walk(x[k], y[k], q, depth+1)
                else:
                    out.append([q, "present", "absent"])
            for k in y:
                if visits > 5000 or len(out) >= 4:
                    break
                if k not in x:
                    out.append([path+"["+clip(dump(k), 35)+"]",
                                "absent", "present"])
        elif isinstance(x, (list, tuple)) and depth < 8:
            if len(x) != len(y):
                out.append([path+".length", len(x), len(y)])
            for j, (u, v) in enumerate(zip(x, y)):
                if visits > 5000 or len(out) >= 4:
                    break
                walk(u, v, path+f"[{j}]", depth+1)
        elif isinstance(x, str) and x != y and max(len(x), len(y)) > 90:
            j = next((j for j, z in enumerate(zip(x, y)) if z[0] != z[1]),
                     min(len(x), len(y)))
            out.append([path+f" near {j}", x[max(0,j-12):j+30],
                        y[max(0,j-12):j+30]])
        elif x != y:
            out.append([path, clip(dump(x), 70), clip(dump(y), 70)])
    try:
        walk(a, b, "$", 0)
    except Exception:
        return ""
    return clip(dump(out), 480) if out else ""


def render(i, data, practice, cs, cap):
    q, a = data[i]
    title = f"Example {i+1}"
    fields = [("input", q), ("reference", a)]
    prev = {a: "reference"}
    notes = []
    for c in cs:
        if i not in c.scores:
            continue
        title += f" | {c.label}={c.scores[i]:.5g}"
        if i not in c.rows:
            title += " missing"
            continue
        v = c.rows[i].get("submitted")
        text = dump(v)
        if text in prev:
            title += " (same as "+prev[text]+")"
        else:
            fields.append((c.label+" submitted", text))
            prev[text] = c.label
            if len(a)+len(text) > 1000 and cap >= 1500 and not notes:
                diff = difference(practice[i]["answer"], v)
                if diff:
                    notes.append("First differences [path,ref,submitted] "+diff)
        if i in c.traces and cap >= 1100:
            notes.append(c.label+" signals "+clip(dump(c.traces[i]), 350))
    left = cap-len(title)-sum(map(len, notes))-24*len(fields)
    sizes = {}
    for k, j in enumerate(sorted(range(len(fields)), key=lambda j: len(fields[j][1]))):
        sizes[j] = min(len(fields[j][1]), max(65, left//(len(fields)-k)))
        left -= sizes[j]
    return "\n".join([title]+[name+": "+clip(s, sizes[j])
                     for j, (name, s) in enumerate(fields)]+notes)


def examples(order, data, practice, budget, count, best=None, history=(),
             comparison=None):
    order = list(dict.fromkeys(order))
    out = []
    for j, i in enumerate(order):
        if len(out) >= count or budget < 280:
            break
        cs = []
        if best:
            cs.append(best)
            alt = max(history, key=lambda c: c.scores.get(i, -math.inf),
                      default=None)
            if alt and alt.scores[i] > best.scores[i]+.00001:
                cs.append(alt)
            elif (comparison and i in comparison.outputs and
                  comparison.outputs.get(i) != best.outputs.get(i)):
                cs.append(comparison)
        desired = sum(map(len, data[i]))+220
        for c in cs:
            if i in c.rows:
                desired += len(dump(c.rows[i].get("submitted")))+350
        left = min(len(order)-j, count-len(out))
        cap = min(budget, 16500, max(500, budget//min(4, left)))
        if desired < min(15500, budget-370*min(3, left-1)):
            cap = max(cap, desired)
        text = render(i, data, practice, cs, cap)
        out.append(text)
        budget -= len(text)+1
    return "\n".join(out)


def contrast(best, c, cap):
    changed = {n: s for n, s in c.files.items() if best.files.get(n) != s}
    full = show(changed)
    lines = []
    for n, src in changed.items():
        lines.extend(difflib.unified_diff(
            best.files.get(n, "").splitlines(), src.splitlines(),
            fromfile="incumbent/"+n, tofile="alternative/"+n, n=3, lineterm=""))
    patch = "\n".join(lines)
    if patch and len(patch) < .8*len(full):
        return "Diff from incumbent\n"+clip(patch, cap)
    return clip(full, cap)


def error_detail(c):
    if not c.errors:
        return ""
    error = c.errors[0]
    out = [clip(error, 1800)]
    for name, number in re.findall(r'File "([^"]+\.py)", line (\d+)', error)[-3:]:
        name = name.replace("\\", "/").rsplit("/", 1)[-1]
        if name in c.files:
            lines = c.files[name].splitlines()
            j = int(number)
            out.append("\n".join(f"{k+1}: {lines[k]}" for k in
                                 range(max(0, j-5), min(len(lines), j+4))))
    if c.log:
        out.append("Log "+clip(c.log, 800))
    return clip("\n".join(out), 3500)


def case_order(best, history, idx, data, turn, fresh):
    order = ordered(idx, data, 981+turn)
    small = sorted(order, key=lambda i: sum(map(len, data[i])))
    large = sorted(order, key=lambda i: -len(data[i][0]))
    if not best:
        return small[:2]+order[:3]+large[:1]+interleave([order, small, large])
    scores = best.scores
    delta = {i: max(c.scores[i] for c in history)-scores[i] for i in idx}
    lost = [i for i in order if scores[i] < .999999]
    if not lost and not best.perfect(idx):
        lost = sorted(order, key=scores.get)
    shared = [i for i in lost if delta[i] <= .00001]
    recover = sorted((i for i in lost if delta[i] > .00001),
                     key=lambda i: -delta[i])
    simple = sorted(shared, key=lambda i: (scores[i], len(data[i][0])))
    hard = sorted(shared, key=lambda i: (scores[i], -len(data[i][0])))
    partial = sorted((i for i in lost if scores[i] > .000001), key=scores.get)
    good = sorted(order, key=lambda i: -scores[i])
    missing = [i for i in lost if i not in best.rows]
    novel = sorted(fresh, key=scores.get)
    alt = alternate(best, history, idx, 1)
    reverse = (sorted((i for i in idx if scores[i] > alt[0].scores[i]+.00001),
                      key=lambda i: alt[0].scores[i]-scores[i]) if alt else [])
    disagreement = sorted(
        (i for i in lost if len({c.outputs.get(i) for c in history}) > 1),
        key=lambda i: (-len({c.outputs.get(i) for c in history}), scores[i]))
    return (missing[:1]+recover[:1]+simple[:1]+novel[:1]+good[:1]+
            hard[:1]+reverse[:1]+disagreement[:1]+partial[:1]+partial[-1:]+
            interleave([recover, simple, novel, disagreement, lost, good,
                        large, small]))


def evidence(best, history, idx, fresh, independent, data, practice):
    out = ["Paired results on identical inputs. Missing results count as zero. "
           "Delta, approximate paired standard error, wins, losses, total "
           "positive gain and output disagreements are relative to "+best.label+"."]
    families = set()
    for c in history:
        line = c.summary(idx)
        if c is not best:
            d, se, w, l, g = paired(c, best, idx)
            diff, comparable = disagreements(c, best, idx)
            line += (f" delta={d:+.5f} SE={se:.4f} W/L={w}/{l} "
                     f"gain={g:.4f} different={diff}/{comparable}")
        if fresh:
            line += f" fresh={c.avg(fresh):.5f}"
        if c.family not in families and method(c):
            line += "\n"+method(c)
            families.add(c.family)
        out.append(line)
    oracle = mean([max(c.scores[i] for c in history) for i in idx])
    out.append(f"Incumbent {best.label}. Per-example oracle mean {oracle:.5f}. "
               "This uses unavailable information. Derive any real selector "
               "from the puzzle or evidence computed by the solver.")
    for family in sorted(families):
        group = [c for c in history if c.family == family]
        if len(group) < 2:
            continue
        changed = sum(len({c.outputs.get(i) for c in group}) > 1 for i in idx)
        scored = sum(max(c.scores[i] for c in group) -
                     min(c.scores[i] for c in group) > 1e-7 for i in idx)
        out.append(f"Round {family} settings changed outputs on {changed}/{len(idx)} "
                   f"and scores on {scored}/{len(idx)}.")
    alts = alternate(best, history, idx)
    latest = max(history, key=lambda c: (c.family, c.rank(idx)))
    selected = list(dict.fromkeys([best]+alts+[latest]))
    table = [[i+1, len(data[i][0]), int(i in fresh)] +
             [round(c.scores[i], 4) for c in selected]
             for i in sorted(idx, key=lambda i: len(data[i][0]))]
    out.append("Paired [example,input chars,fresh flag,"+
               ",".join(c.label for c in selected)+"]\n"+clip(dump(table), 3800))
    for c in selected[:3]:
        report = trace_report(c, idx, practice)
        if report:
            out.append(report)
    if not independent:
        if best.errors:
            out.append(error_detail(best))
        elif best.log:
            out.append("Log "+clip(best.log, 900))
        budget = 18000
        for c in selected[1:]:
            if budget < 800:
                break
            text = contrast(best, c, min(budget, 14500 if c in alts else 6500))
            if text:
                out.append("Comparison only "+c.label+"\n"+text)
                budget -= len(text)
            if c.errors:
                out.append(error_detail(c))
    return "\n\n".join(out)


def strategy(best, history, idx, independent, remaining, repair):
    if repair:
        return """The inherited proposal failed an execution or format check.
Locate the precise cause using feedback and a concrete input. Repair all
occurrences, then improve the algorithm. A previous incumbent remains
eligible. Include a reliable setting avoiding the failed path when practical."""
    if best is None:
        return """Derive the strongest solver you can from first principles.
Look for a general mechanism explaining the examples. Test competing
hypotheses in distinct settings. Choose measurements that would tell a
later designer why your solver loses reward. Prioritize implementation
quality and the largest expected gains."""
    if best.errors or not best.rows:
        return """Trace the reported failure. Repair its cause, including
related paths, and preserve useful working behavior. Check time, memory,
variable scope and output validity. Include a robust fallback."""
    if best.perfect(idx):
        return """All measured cases passed. Audit generalization, hidden
assumptions, ambiguity and scale. Preserve successes. Change only concrete
weaknesses. You may return the incumbent unchanged."""
    if independent:
        return """Invent an independent solution from the starting files.
The earlier implementation is deliberately omitted. Challenge its central
assumption. Derive a different representation, inference method or algorithm.
Use measured behavior to locate weaknesses. Target shared failures and seek
complementary strengths. Make your method independently competitive."""
    opportunity = sum(max(c.scores[i] for c in history)-best.scores[i] for i in idx)
    loss = sum(max(0., 1-best.scores[i]) for i in idx)
    if remaining == 0:
        s = """Final implementation opportunity. Identify the dominant
recoverable source of expected loss on new inputs. Build a reliable,
substantial improvement. Preserve successful behavior where justified.
Include a conservative setting alongside an ambitious one when useful.
No later designer will inspect diagnostics."""
    else:
        s = """Act as an algorithm researcher debugging a measured system.
Explain the dominant failure modes using source, examples and diagnostic
signals. Test a prediction of your explanation against a successful control.
Derive and implement a substantial improvement. Use settings to isolate the
main uncertainty and collect discriminating evidence for the final designer."""
    if opportunity > .12*max(.01, loss):
        s += """
There is substantial complementary performance. Explain both directions
of disagreement. Can answers be verified, scored, ranked or combined at
solve time? Implement a principled selector or unified algorithm if so.
Budget combined runtime carefully. Attack shared failures too. Avoid fitting
arbitrary thresholds to a few development examples."""
    else:
        s += """
Most remaining loss is shared. Reconsider the formulation, missing
information, objective, estimator or search space. Repeated tuning of
essentially identical methods is unlikely to resolve shared errors."""
    if len(history) >= 2:
        changed = sum(len({c.outputs.get(i) for c in history}) > 1 for i in idx)
        if changed <= len(idx)*.2:
            s += """
Nearly all earlier methods return the same predictions. Find the common
assumption that constrains them. Explicitly design an alternative that
would change decisions on multiple observed failures for a general reason."""
    return s


def prompt(world, base, practice, data, idx, history, best, turn, remaining,
           independent, note, repair, slots, fresh):
    alts = alternate(best, history, idx, 1) if best else []
    other = alts[0] if alts else None
    parts = [SOLVER, FORMAT, "WORLD DESCRIPTION\n"+str(world),
             "DISTRIBUTION\n"+profile(idx, data, practice, best, other)]
    if best:
        parts.append(evidence(best, history, idx, fresh, independent,
                              data, practice))
    if repair and best and base != best.files:
        parts.append("Working incumbent for comparison\n"+clip(show(best.files), 18000))
    parts.append("FILES INHERITED BY YOUR REPLY\n"+show(base))
    order = case_order(best, history, idx, data, turn, fresh)
    text = examples(order, data, practice, 36000 if not best else 29000,
                    55 if not best else 32, best, history, other)
    if text:
        parts.append("EXAMPLES AND ACTUAL OUTPUTS\nExample numbers are only "
                     "for discussion. Large fields may be clipped. Differences "
                     "from a reference need not be errors.\n"+text)
    if note:
        parts.append("EXPERIMENT FEEDBACK\n"+note)
    parts.append("CURRENT TASK\n"+strategy(best, history, idx, independent,
                                           remaining, repair))
    if slots:
        parts.append(f"Up to {slots} settings can be evaluated. Put your "
                     "strongest design first. Each setting starts with a "
                     "small execution check.")
    else:
        parts.append("No trial feedback available. Audit the code carefully.")
    parts.append("Return complete changed files or one exact JSON edit object. "
                 "Avoid literal file delimiters inside source strings.")
    return "\n\n".join(parts)


def protected(available, d, future, h):
    primary = min(available, future*d)
    spare = max(0, available-primary-d)
    return primary+min(spare, 2*min(h, max(8, d)))


def capacity(available, d, future, h):
    if d <= 0 or available < d:
        return 0
    guard = protected(available, d, future, h)
    if available < d+guard:
        return 0
    free = available-guard-d
    return min(3, 1+(free//d+future)//(future+1))


def severe(c, ids):
    return bool((not c.rows) or
                (c.errors and all(c.scores.get(i, 0.) <= 1e-10 for i in ids)
                 and sum(i in c.rows and c.rows[i].get("submitted") is not None
                         for i in ids) <= len(ids)//3))


def experiment(drafts, idx, data, practice, api, family, slots, future,
               hold, trace, seen):
    sample = pilot(idx, data, 5600+family)
    full, failed, pending = [], [], []
    guard = protected(int(api.trials_left), len(idx), future, len(hold))
    for j, files in enumerate(drafts):
        key = identity(files)
        if key in seen:
            continue
        c = Candidate(files, f"R{family}.{j}", family)
        if len(full) >= slots or api.trials_left < len(idx)+guard:
            pending.append(c)
            continue
        seen.add(key)
        trial(c, sample, practice, api, trace)
        if severe(c, sample) and c.traced and api.trials_left >= len(idx)+guard:
            clean = Candidate(files, c.label, family)
            trial(clean, sample, practice, api)
            c = clean
            trace = False
        if severe(c, sample):
            if not c.errors:
                c.errors.append("No usable results from execution check")
            failed.append(c)
            continue
        if trial(c, idx, practice, api, trace):
            full.append(c)
        else:
            failed.append(c)
        if c.perfect(idx):
            break
    return full, failed, pending


def failures(failed, data, practice):
    if not failed:
        return ""
    out = ["Execution checks below are excluded from paired rankings."]
    signatures = set()
    for c in failed:
        out.append(c.summary(list(c.scores)))
        if c.errors:
            sig = c.errors[0].strip().splitlines()[-1:] or ["unknown"]
            if sig[0] not in signatures:
                out.append(error_detail(c))
                signatures.add(sig[0])
    c = failed[0]
    if c.scores:
        i = min(c.scores, key=lambda i: (i in c.rows, len(data[i][0])))
        out.append(render(i, data, practice, [c], 2600))
    return clip("\n".join(out), 6500)


def expand(history, idx, hold, practice, api, future, perfect, stage, trace):
    if not history or len(hold) < 4:
        return None
    ranked = shortlist(history, idx)
    active = ranked[:4]
    alt = alternate(ranked[0], history, idx, 1)
    if alt and alt[0] not in active:
        active.append(alt[0])
    target = min(16 if perfect else 8,
                 max(1, len(hold)//(3 if stage == 0 else 4)))
    for n in range(target, 0, -1):
        if n < 3 and not perfect:
            break
        h = len(hold)-n
        compare = 2*min(h, max(7, len(idx)//2))
        settings = (future+1 if perfect else 3*future)
        cost = n*len(active)+settings*(len(idx)+n)+compare
        if cost > api.trials_left:
            continue
        extra = hold[:n]
        for c in active:
            if not trial(c, extra, practice, api, trace):
                return None
        return active, idx+extra, hold[n:], extra
    return None


def select(history, idx, hold, practice, api):
    ranked = shortlist(history, idx)
    leader = ranked[0]
    available = int(api.trials_left)
    if not hold or available < 2 or len(ranked) == 1:
        for c in ranked[:3]:
            if c.traced and api.trials_left >= len(idx):
                clean = Candidate(c.files, c.label, c.family)
                trial(clean, idx, practice, api)
                history = [clean if x is c else x for x in history]
        return max(history, key=lambda c: c.rank(idx))
    h = len(hold)
    k = min(len(ranked), max(2, available//h), available, 7)
    if k == 2 and len(ranked) >= 3 and available >= 3*min(h, 16):
        k = 3
    if k == 3 and len(ranked) >= 4 and available >= 100 and h >= 22:
        k = 4
    batch = min(h, available//k)
    if h > 24 and available >= 65 and k <= 4:
        batch = min(batch, max(13, int(.68*available/k)))
    if not batch:
        return leader
    fresh = hold[:batch]
    tested = [c for c in ranked[:k] if trial(c, fresh, practice, api)]
    if len(tested) < 2:
        return leader
    weight = 1.+min(.9, .10*(len(history)-1))

    def final_rank(c):
        pooled = (len(idx)*c.avg(idx)+weight*len(fresh)*c.avg(fresh))
        pooled /= len(idx)+weight*len(fresh)
        return (round(pooled, 10), -sum(i not in c.rows for i in idx+fresh),
                -bool(c.errors), c.avg(fresh), c.rank(idx))

    tested.sort(key=final_rank, reverse=True)
    extra = hold[batch:batch+int(api.trials_left)//2]
    if extra:
        finalists = tested[:2]
        if all(trial(c, extra, practice, api) for c in finalists):
            fresh = fresh+extra
            tested = finalists
    # With spare budget, verify the uninstrumented delivery path on the
    # reused panel. Keep the clean independent comparison already obtained.
    tested.sort(key=final_rank, reverse=True)
    for j, c in enumerate(tested[:3]):
        if c.traced and api.trials_left >= len(idx):
            clean = Candidate(c.files, c.label, c.family)
            if trial(clean, idx, practice, api):
                for i in fresh:
                    clean.scores[i] = c.scores[i]
                    if i in c.rows:
                        clean.rows[i] = c.rows[i]
                        clean.outputs[i] = c.outputs.get(i)
                tested[j] = clean
    return max(tested, key=final_rank)


def improve(files, world, practice, api):
    practice = list(practice)
    calls = max(0, int(api.calls_left))
    trials = max(0, int(api.trials_left))
    if not calls:
        return files
    data = [(dump(p["puzzle"]), dump(p["answer"])) for p in practice]
    idx, hold = split(data, calls, trials)
    history, pending, failed_all = [], [], []
    seen = set()
    best = repair = None
    fallback = files
    note = ""
    independent_done = audited = False
    expansions = 0
    trace = True
    for turn in range(calls):
        if api.calls_left <= 0:
            break
        remaining = min(calls-turn-1, max(0, int(api.calls_left)-1))
        if best and api.trials_left < len(idx):
            break
        fresh = []
        if best and hold and repair is None:
            perfect = best.perfect(idx)
            should = (perfect or (turn >= 2 and expansions < 2 and
                                   len(history) >= 2 and len(hold) >= 8))
            if should:
                result = expand(history, idx, hold, practice, api,
                                remaining+1, perfect, expansions, trace)
                if result:
                    history, idx, hold, fresh = result
                    expansions += 1
                    best = max(history, key=lambda c: c.rank(idx))
        if best and best.perfect(idx) and audited:
            break
        independent = bool(best and not independent_done and remaining >= 1
                           and not best.errors and best.avg(idx) < .94
                           and repair is None and not note)
        if independent:
            independent_done = True
        base = (repair if repair is not None else files if independent else
                best.files if best else fallback)
        slots = capacity(int(api.trials_left), len(idx), remaining, len(hold))
        if idx and not slots and api.trials_left >= len(idx) and not best:
            # Under exceptionally small budgets, spend a remaining trial
            # opportunity on the current proposal.
            slots = 1
            remaining_for_trials = 0
        else:
            remaining_for_trials = remaining
        visible = idx or list(range(len(practice)))
        question = prompt(world, base, practice, data, visible, history, best,
                          turn, remaining, independent, note, repair is not None,
                          slots, fresh)
        try:
            reply = api.ask(question)
        except Exception as e:
            note = "Previous model call failed. "+clip(e, 500)
            continue
        draft, problem = parse(reply, base)
        if problem:
            note = rejection(problem, reply)
            repair = base
            continue
        if best and best.perfect(idx):
            audited = True
        if not idx or not slots:
            fallback = draft
            repair = None
            note = "No trials available. Review the inherited solver carefully."
            continue
        proposals = variants(draft)
        if all(identity(p) in seen for p in proposals):
            note = ("All settings have already been evaluated. Address a "
                    "specific measured weakness with a substantive change.")
            repair = None
            continue
        full, failed, deferred = experiment(
            proposals, idx, data, practice, api, turn+1, slots,
            remaining_for_trials, hold, trace and remaining > 0, seen)
        pending.extend(deferred)
        failed_all.extend(failed)
        note = failures(failed, data, practice)
        repair = None
        if full:
            history.extend(full)
            best = max(history, key=lambda c: c.rank(idx))
            fallback = best.files
            if any(c.traced and not c.traces and not c.errors for c in full):
                trace = False
            if failed and not best.errors:
                note += "\nRepair optional settings only if promising."
        elif failed:
            repair = failed[0].files
            if not best:
                fallback = repair
        else:
            note = "No new setting evaluated. Submit a distinct default."
    if not history:
        if not idx:
            return fallback
        recovered = set()
        for c in reversed(pending+failed_all):
            key = identity(c.files)
            if key in recovered:
                continue
            recovered.add(key)
            if trial(c, idx, practice, api):
                history.append(c)
        if not history:
            return fallback
    best = max(history, key=lambda c: c.rank(idx))
    reserve = 2*min(len(hold), max(8, len(idx)), int(api.trials_left)//2)
    for c in reversed(pending):
        if best.perfect(idx) or api.trials_left < len(idx)+reserve:
            break
        key = identity(c.files)
        if key in seen:
            continue
        seen.add(key)
        if trial(c, idx, practice, api):
            history.append(c)
            best = max(history, key=lambda a: a.rank(idx))
    return select(history, idx, hold, practice, api).files


def record_analysis(record):
    drafts = record.get("drafts")
    if not isinstance(drafts, (list, tuple)):
        return ""
    groups = collections.defaultdict(list)
    errors = collections.defaultdict(list)
    total = failed = 0
    for j, item in enumerate(drafts):
        if not isinstance(item, dict):
            continue
        n = item.get("puzzles")
        if isinstance(n, int) and n >= 0:
            total += n
        else:
            n = "unknown"
        v = item.get("score")
        if isinstance(v, (int, float)) and math.isfinite(v):
            groups[n].append([j+1, round(v, 6)])
        if item.get("error"):
            text = str(item["error"]).strip()
            sig = text.splitlines()[-1] if text else "unknown"
            errors[sig].append([j+1, n])
            if isinstance(n, int):
                failed += n
    out = [f"Recorded puzzle runs {total}. Runs in batches reporting errors "
           f"{failed}. Error batches can contain successful results."]
    budget = record.get("budget")
    if isinstance(budget, dict) and isinstance(budget.get("trials"), int):
        out.append(f"Apparent unused capacity {budget['trials']-total}.")
    for n, rows in groups.items():
        distinct = len({v for _, v in rows})
        out.append(f"Batch size {n}, {distinct} distinct reported means "
                   f"among {len(rows)} batches. [sequence,score] "+
                   clip(dump(rows), 1600))
    for sig, rows in list(errors.items())[:6]:
        out.append("Error signature "+clip(sig, 300)+" in "+dump(rows))
    if "score_on_new_puzzles" in record:
        out.append("New-puzzle score "+str(record["score_on_new_puzzles"]))
    out.append("Batches may be pilots, continuations, expansions or final "
               "comparisons. Equal batch sizes do not establish identical "
               "samples. Equal means do not prove equal outputs. This job "
               "is one noisy observation. Infer general mechanisms cautiously.")
    return "\n".join(out)


def schedule(calls, trials):
    rows = []
    for n in (5, 12, 24, 40, 100, 500):
        idx, hold = split([("x"*(i%17+1), "") for i in range(n)], calls, trials)
        d, h = len(idx), len(hold)
        remaining = trials
        settings = []
        for k in range(min(12, calls)):
            slots = capacity(remaining, d, calls-k-1, h)
            settings.append(slots)
            remaining -= d*slots
        rows.append([n, d, h, settings, remaining])
    return ("Illustrative [practice size,initial panel,unseen,settings by "
            "call,remaining trials] before expansion and final selection, "
            "assuming distinct successful settings\n"+dump(rows))


def static_review(files):
    """Check direct calls to module-level functions without executing code."""
    warnings = []
    for name, src in files.items():
        try:
            tree = ast.parse(src)
            defs = {x.name: x for x in tree.body if isinstance(x, ast.FunctionDef)
                    and not x.decorator_list}
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                    continue
                label = node.func.id
                if label not in defs or any(isinstance(a, ast.Starred)
                                            for a in node.args):
                    continue
                if any(k.arg is None for k in node.keywords):
                    continue
                a = defs[label].args
                positional = a.posonlyargs+a.args
                supplied = {k.arg for k in node.keywords}
                count = len(node.args)
                required = positional[:len(positional)-len(a.defaults)]
                missing = [x.arg for j, x in enumerate(required)
                           if j >= count and (j < len(a.posonlyargs)
                                              or x.arg not in supplied)]
                missing += [x.arg for x, default in zip(a.kwonlyargs, a.kw_defaults)
                            if default is None and x.arg not in supplied]
                allowed = {x.arg for x in a.args+a.kwonlyargs}
                duplicate = supplied & {x.arg for x in positional[
                    len(a.posonlyargs):count]}
                if (missing or duplicate or
                    (count > len(positional) and not a.vararg) or
                    (supplied-allowed and not a.kwarg)):
                    warnings.append((name, label, node.lineno))
        except Exception:
            pass
    return warnings[:20]


def rewrite(files, record, api):
    if not isinstance(record, dict):
        record = {"record": record}
    budget = {"calls": 4, "trials": 400}
    if isinstance(record.get("budget"), dict):
        for key in budget:
            v = record["budget"].get(key)
            if isinstance(v, int) and 0 <= v <= 1000000:
                budget[key] = v
    evidence_text = "\n\n".join([
        "IMPROVE BUDGET "+dump(budget),
        "LAST JOB RECORD\n"+clip(dump(record), 13500),
        "OBSERVATIONS\n"+record_analysis(record),
        schedule(budget["calls"], budget["trials"])
    ])
    design = """Design a substantially better general successor. Reason about
the bottleneck in the actual control flow and the evidence. Distinguish
algorithm invention from search over similar drafts, diagnostic information
from raw scores, and genuine improvement from selection noise. Identify one
or two high-leverage changes that affect decisions across distributions.
Consider what new experimental evidence could let a later designer derive
a fundamentally better algorithm. Preserve effective mechanisms.
Do not tailor behavior to the last world or its numerical scores. Check
small and large panels, API budgets, empty practice, syntax failures,
repeated drafts, missing rows and final selection. Preserve the entire
contract and recursive ability. Keep the program maintainable and small
enough to reproduce reliably. Prefer targeted edits or definition replacements
where practical. Construct literal file delimiters from pieces."""
    review = """Audit the proposed successor independently. Trace control
flow numerically for representative budgets, including branches triggered by
partial failures. Check signatures, types, state transitions, trial accounting,
prompt inheritance, paired comparisons and generalization. Repair concrete
problems. Strengthen the highest-impact remaining weakness without adding
unnecessary machinery. Preserve the full recursive contract. Omitted files
inherit from the proposal. Prefer targeted edits or definition replacements."""
    current = files
    accepted = files
    original_warnings = collections.Counter((n, f) for n, f, _ in static_review(files))
    note = ""
    for _ in range(max(0, int(api.calls_left))):
        if api.calls_left <= 0:
            break
        original = current is files
        question = "\n\n".join([
            CONTRACT, FORMAT.replace("solve.py", "improve.py"), evidence_text,
            "CURRENT PROGRAM" if original else "SUCCESSOR FOR REVIEW",
            show(current), design if original else review, note,
            "Return complete changed files or one exact JSON edit object only."
        ])
        try:
            reply = api.ask(question)
        except Exception as e:
            note = "Previous call failed. "+clip(e, 400)
            continue
        candidate, problem = parse(reply, current, True)
        if problem:
            note = rejection(problem, reply)
            continue
        warnings = static_review(candidate)
        new_warnings = collections.Counter((n, f) for n, f, _ in warnings)
        current = candidate
        if not (new_warnings-original_warnings):
            accepted = candidate
        note = ("Static checks suggest reviewing these direct calls "
                "[file,function,line].\n"+dump(warnings)) if warnings else ""
    return accepted
