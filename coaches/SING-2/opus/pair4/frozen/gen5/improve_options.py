"""Settles the open questions of a draft with spare try-outs instead of model calls.

A draft may hold options.py with two literal dictionaries: OPTIONS, the values the solver uses, and ALTERNATIVES,
other values worth trying. tune() changes one value at a time and keeps each change that raises the score.
Changes that alter no answer are recognised by running the solver locally, and cost no try-outs.
"""

import ast


def read_options(files):
    """(OPTIONS, ALTERNATIVES) of a draft, or None if it has no options.py of the agreed form."""
    try:
        found = {}
        for node in ast.parse(files["options.py"]).body:
            if (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)):
                found[node.targets[0].id] = ast.literal_eval(node.value)
            elif not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
                return None
        if set(found) != {"OPTIONS", "ALTERNATIVES"} or not all(isinstance(v, dict) for v in found.values()):
            return None
        return found["OPTIONS"], found["ALTERNATIVES"]
    except Exception:
        return None


def candidates(options, alternatives):
    """Pairs of name and value: the first alternative of every option, then the second ones, and so on."""
    lists = {name: list(values) for name, values in alternatives.items()
             if name in options and isinstance(values, (list, tuple))}
    for depth in range(max(map(len, lists.values()), default=0)):
        for name, values in lists.items():
            if depth < len(values):
                yield name, values[depth]


def tune(attempt, tested, evaluate, api, reserve, solved, local=None):
    """The attempt with the best option values found, leaving at least reserve trials unused.

    A change is tried on the unsolved puzzles first, and on the others only if it helps there. After a change was
    kept, the others get a second chance, since options may depend on each other.
    local(files, puzzles) gives fingerprints of the answers, or None if it cannot tell.
    """
    found = read_options(attempt["files"])
    if not found:
        return attempt
    options, alternatives = found
    notes, tried, current = [], {repr(options)}, None  # current: fingerprints of the attempt on its failed puzzles
    for _ in range(2):
        before_pass = attempt
        for name, value in candidates(options, alternatives):
            changed = {**options, name: value}
            if repr(changed) in tried:
                continue
            scores = attempt["scores"]
            failed = [p for p in tested if scores.get(p["id"], 0) < solved]
            passed = [p for p in tested if scores.get(p["id"], 0) >= solved]
            if not failed or api.trials_left - reserve < len(tested):
                break
            tried.add(repr(changed))
            files = {**attempt["files"],
                     "options.py": f"OPTIONS = {changed!r}\nALTERNATIVES = {alternatives!r}\n"}
            label = f"- {name} = {value!r} instead of {options[name]!r}: "
            if local:
                current = current or local(attempt["files"], failed)
                marks = local(files, failed) if current else None
                if not marks:
                    local = None  # too slow or out of time: go on with try-outs only
                elif marks == current:
                    notes.append(label + f"changes no answer on the {len(failed)} puzzles not solved until then")
                    continue
            part = evaluate(files, failed, api)
            before = sum(scores.get(p["id"], 0) for p in failed)
            after = sum(part["scores"].values())
            note = label + (f"{before:.2f} -> {after:.2f} points on the "
                            f"{len(failed)} puzzles not solved until then")
            if after > before + 1e-9:
                merged, reports = dict(part["scores"]), [part["report"]]
                if passed:
                    rest = evaluate(files, passed, api)
                    merged.update(rest["scores"])
                    reports.append(rest["report"])
                score = sum(merged.values()) / len(tested)
                note += f"; overall {attempt['score']:.3f} -> {score:.3f}"
                if score > attempt["score"] + 1e-9:
                    report = {"results": [r for one in reports for r in one["results"]],
                              "error": next((one.get("error") for one in reports if one.get("error")), None),
                              "log": "\n".join(str(one["log"]) for one in reports if one.get("log"))}
                    attempt = {"files": files, "score": score, "scores": merged, "report": report}
                    options, current = changed, None
                    note += ", kept"
            notes.append(note)
        if attempt is before_pass:
            break
    return {**attempt, "tuning": notes}
