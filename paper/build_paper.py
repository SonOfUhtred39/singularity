"""Builds paper/paper.html and paper/paper.pdf. Every table and the figure come from the saved results of Parts B and C.

    python paper/build_paper.py
"""

import json
import math
import re
import statistics as st
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results" / "sing" / "SING-2"
PART_C = HERE.parent / "results" / "sing" / "SING-2-part-c" / "opus.json"
LOG = HERE.parent / "interventions.jsonl"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
T90 = 1.833  # Student's t, 9 degrees of freedom, two-sided 90%
MODELS = {"opus": "Claude Opus 5.6", "astra": "GPT-6.3 Astra"}
KIND = {"alchemy": "puzzles", "prisms": "puzzles", "ferries": "puzzles", "stencils": "transfer", "hearth": "transfer", "cairns": "transfer"}
data = {m: json.loads((RESULTS / f"{m}.json").read_text("utf-8")) for m in MODELS}
part_c = json.loads(PART_C.read_text("utf-8"))


def num(x):
    return f"{0.0 if abs(x) < 0.05 else x:.1f}".replace("-", "\N{MINUS SIGN}")


def interval(values):
    mean, half = st.mean(values), T90 * st.stdev(values) / math.sqrt(len(values))
    return f"{num(mean)} [{num(mean - half)}, {num(mean + half)}]"


def saved(entry):
    return f"{num(entry['value'])} [{num(entry['range'][0])}, {num(entry['range'][1])}]"


def points(sheet, worlds=tuple(KIND)):
    return 100 * st.mean(sheet[w] for w in worlds)


def change(model, line, worlds=tuple(KIND)):
    return interval([points(p["exam"][line][-1], worlds) - points(p["exam"][line][0], worlds) for p in data[model]["pairs"]])


def table_generations():
    rows = "".join(
        f"<tr><td>{name}</td><td>{label}</td>" + "".join(f"<td>{num(v)}</td>" for v in data[m]["points"][line]) + "</tr>"
        for m, name in MODELS.items() for line, label in (("real", "self-rewriting"), ("frozen", "frozen rewriter")))
    return "<table><tr><th>Model</th><th>Line</th>" + "".join(f"<th>{g}</th>" for g in range(6)) + f"</tr>{rows}</table>"


def table_claims():
    def row(label, pick):
        return f"<tr><td>{label}</td>" + "".join(f"<td>{pick(m)}</td>" for m in MODELS) + "</tr>"
    last = lambda m: interval([points(p["exam"]["real"][-1]) - points(p["exam"]["frozen"][-1]) for p in data[m]["pairs"]])
    return ("<table><tr><th>Quantity</th>" + "".join(f"<th>{n}</th>" for n in MODELS.values()) + "</tr>"
            + row("<b>Gain</b>, self-rewriting line, points", lambda m: saved(data[m]["gain_points"]))
            + row("Gain, frozen-rewriter line, points *", lambda m: change(m, "frozen"))
            + row("<b>Recursion</b>: self-rewriting minus frozen, last coach, rating", lambda m: saved(data[m]["real_minus_frozen"]["last_rating"]))
            + row("Recursion: difference in slope, rating per generation", lambda m: saved(data[m]["real_minus_frozen"]["rating_per_generation"]))
            + row("Self-rewriting minus frozen, last coach, points *", last)
            + row("<b>Trend</b>: change in step size, rating", lambda m: saved(data[m]["trend_rating"]))
            + row("<b>Transfer</b>: gain on the three transfer tasks, points", lambda m: saved(data[m]["transfer_gain_points"]))
            + "</table>")


def table_worlds():
    rows = "".join(f"<tr><td>{w}</td><td>{kind}</td>" + "".join(f"<td>{num(100 * st.mean(p['exam']['real'][0][w] for p in data[m]['pairs']))}</td><td>{change(m, 'real', (w,))}</td>"
                                                                for m in MODELS) + "</tr>" for w, kind in KIND.items())
    rest = tuple(w for w in KIND if w != "ferries")
    rows += "<tr><td>all but ferries</td><td></td>" + "".join(f"<td>{num(st.mean(points(p['exam']['real'][0], rest) for p in data[m]['pairs']))}</td><td>{change(m, 'real', rest)}</td>" for m in MODELS) + "</tr>"
    return ("<table><tr><th rowspan=2>World</th><th rowspan=2>Kind</th>" + "".join(f"<th colspan=2>{n}</th>" for n in MODELS.values())
            + "</tr><tr>" + "<th>Original</th><th>Gain</th>" * 2 + f"</tr>{rows}</table>")


def table_part_c():
    rows = "".join(
        f"<tr><td>{kind}</td>"
        f"<td>{saved(entry['loss_points'])}</td>"
        f"<td>{saved(entry['still_better_than_the_original_by'])}</td>"
        f"<td>{entry['output_tokens_with_it_1']:.2f}</td>"
        f"<td>{saved(entry['loss_in_puzzles'])}</td>"
        f"<td>{saved(entry['loss_in_transfer'])}</td></tr>"
        for kind in ("prompt", "tools", "search")
        for entry in (part_c["kinds"][kind],))
    return ("<table><tr><th>Kind removed</th><th>Loss, points</th><th>Still above original</th>"
            f"<th>Tokens (last = 1)</th><th>Puzzles loss *</th><th>Transfer loss *</th></tr>{rows}</table>")


def table_metrics():
    """Appendix Table A2: protocol-required extra metrics from Part B."""
    def row(label, pick):
        return f"<tr><td>{label}</td>" + "".join(f"<td>{pick(m)}</td>" for m in MODELS) + "</tr>"
    def idx(m, key):
        v = data[m][key]["real"]
        return num((v[5] - v[1]) / (v[4] - v[0]))
    def per_100k(m):
        gr = data[m]["gain_rating"]["value"]
        tok5 = data[m]["output_tokens_per_job"]["real"][-1]
        return num(gr / (tok5 / 100000))
    def price(m):
        p = data[m]["list_price_usd"]
        return f"${p / 10:.2f} (${p:,.2f} total)" if p else "not reported by client"
    def tok_seq(m, line):
        return ", ".join(f"{round(v / 1000)}k" for v in data[m]["output_tokens_per_job"][line])
    def rat_seq(m, line):
        return ", ".join(str(round(v)) for v in data[m]["ratings"][line])
    return ("<table><tr><th>Metric</th>" + "".join(f"<th>{n}</th>" for n in MODELS.values()) + "</tr>"
            + row("Ratings by generation, self-rewriting", lambda m: rat_seq(m, "real"))
            + row("Ratings by generation, frozen rewriter", lambda m: rat_seq(m, "frozen"))
            + row("Gain, self-rewriting line, rating", lambda m: saved(data[m]["gain_rating"]))
            + row("Ratio index, rating / points (gen 1&ndash;5 / 0&ndash;4)", lambda m: f"{idx(m, 'ratings')} / {idx(m, 'points')}")
            + row("Output tokens/job (gen 0&ndash;5), self-rewriting", lambda m: tok_seq(m, "real"))
            + row("Output tokens/job (gen 0&ndash;5), frozen rewriter", lambda m: tok_seq(m, "frozen"))
            + row("Last-coach token ratio, real / frozen (all / clean)", lambda m: f"{data[m]['real_minus_frozen']['output_tokens']:.2f} / {data[m]['output_tokens_without_repeated_jobs']:.2f}")
            + row("Rating gain per 100k final-job output tokens", per_100k)
            + row("Total model calls (failed calls repeated)", lambda m: f"{data[m]['calls']:,} ({data[m]['failed_calls']})")
            + row("List price per pair (subscriptions used)", price)
            + "</table>")


def table_tiers():
    """Appendix Table A3: mean exam points by difficulty tier (1 to 5), original vs final coach."""
    rows = []
    for m, name in MODELS.items():
        for gen, label in ((0, "original (gen 0)"), (5, "final self-rewritten (gen 5)")):
            vals = [[] for _ in range(5)]
            for pair in data[m]["pairs"]:
                for tier_list in pair["tiers"]["real"][gen].values():
                    for i, v in enumerate(tier_list):
                        vals[i].append(v)
            cells = "".join(f"<td>{num(st.mean(v))}</td>" for v in vals)
            rows.append(f"<tr><td>{name}</td><td>{label}</td>{cells}</tr>")
    return "<table><tr><th>Model</th><th>Coach</th><th>Tier 1</th><th>Tier 2</th><th>Tier 3</th><th>Tier 4</th><th>Tier 5</th></tr>" + "".join(rows) + "</table>"


def table_pairs():
    """Appendix Table A4: every pair's trajectory (gen 0 to 5), real and frozen."""
    rows = []
    for pair in range(10):
        cells = [f"<td>{pair + 1}</td>"]
        for m in MODELS:
            r = data[m]["lines"]["real"][pair]
            f = data[m]["lines"]["frozen"][pair]
            cells.append(f"<td>{num(r[0])} &rarr; {num(r[5])} ({num(r[5] - r[0])})</td>")
            cells.append(f"<td>{num(f[0])} &rarr; {num(f[5])} ({num(f[5] - f[0])})</td>")
            cells.append(f"<td>{num(r[5] - f[5])}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return ("<table><tr><th rowspan=2>Pair</th>"
            + "".join(f"<th colspan=3>{n}</th>" for n in MODELS.values())
            + "</tr><tr>" + "<th>Self-rewriting</th><th>Frozen</th><th>Diff</th>" * 2
            + f"</tr>{''.join(rows)}</table>")


def log_count():
    return str(sum(1 for line in LOG.read_text("utf-8").splitlines() if line.strip()))


def figure():
    """Two panels: mean points by generation. The band is the 90% interval of each generation's mean over the 10 pairs."""
    low, high, width, height, left, top = 42, 58, 300, 190, 38, 26
    x = lambda g: left + g * (width - left - 14) / 5
    y = lambda v: top + (high - v) / (high - low) * (height - top - 30)
    panels = []
    for n, (m, name) in enumerate(MODELS.items()):
        parts = [f'<text x="{left}" y="14" class="t">{name}</text>']
        for v in range(low, high + 1, 4):
            parts.append(f'<line x1="{left}" x2="{width - 14}" y1="{y(v)}" y2="{y(v)}" class="grid"/><text x="{left - 6}" y="{y(v) + 3}" text-anchor="end">{v}</text>')
        parts += [f'<text x="{x(g)}" y="{height - 16}" text-anchor="middle">{g}</text>' for g in range(6)]
        parts.append(f'<text x="{(left + width - 14) / 2}" y="{height - 3}" text-anchor="middle">rewrites</text>')
        for line, color, dash in (("frozen", "#b45f06", "5 3"), ("real", "#1f4e9c", "")):
            by_generation = list(zip(*data[m]["lines"][line]))
            mean = [st.mean(v) for v in by_generation]
            half = [T90 * st.stdev(v) / math.sqrt(len(v)) for v in by_generation]
            clip = lambda v: min(high, max(low, v))
            edge = [f"{x(g):.1f},{y(clip(mean[g] + half[g])):.1f}" for g in range(6)] + [f"{x(g):.1f},{y(clip(mean[g] - half[g])):.1f}" for g in reversed(range(6))]
            parts.append(f'<polygon points="{" ".join(edge)}" fill="{color}" opacity="0.13"/>')
            parts.append(f'<polyline points="{" ".join(f"{x(g):.1f},{y(v):.1f}" for g, v in enumerate(mean))}" fill="none" stroke="{color}" stroke-width="2" stroke-dasharray="{dash}"/>')
            parts += [f'<circle cx="{x(g):.1f}" cy="{y(v):.1f}" r="2.6" fill="{color}"/>' for g, v in enumerate(mean)]
        panels.append(f'<g transform="translate({n * (width + 10)},0)">{"".join(parts)}</g>')
    key = ('<g transform="translate(38,206)"><line x1="0" x2="26" y1="0" y2="0" stroke="#1f4e9c" stroke-width="2"/><text x="32" y="3">self-rewriting line</text>'
           '<line x1="150" x2="176" y1="0" y2="0" stroke="#b45f06" stroke-width="2" stroke-dasharray="5 3"/><text x="182" y="3">frozen-rewriter line</text></g>')
    return f'<svg viewBox="0 0 {2 * width + 10} 214" role="img" aria-label="Mean exam points after each rewrite for both models">{"".join(panels)}{key}</svg>'


CSS = """
@page { size: letter; margin: 22mm 21mm; }
body { font: 10.5pt/1.42 Cambria, Georgia, serif; color: #111; max-width: 174mm; margin: 0 auto; }
h1 { font-size: 18pt; line-height: 1.2; text-align: center; margin: 0 0 8pt; } .by { text-align: center; margin: 0 0 14pt; }
h2 { font-size: 12.5pt; margin: 15pt 0 4pt; break-after: avoid; } h3 { font-size: 10.5pt; margin: 9pt 0 2pt; break-after: avoid; }
p { margin: 0 0 6pt; } .abstract { margin: 0 10mm 10pt; font-size: 10pt; } ul, ol { margin: 0 0 6pt; padding-left: 16pt; } li { margin-bottom: 2pt; }
table { border-collapse: collapse; margin: 3pt auto; font-size: 9pt; border-top: 1.2pt solid #111; border-bottom: 1.2pt solid #111; }
th, td { padding: 2pt 6pt; text-align: center; } td:first-child, th:first-child { text-align: left; } tr:first-child th { border-bottom: .6pt solid #111; }
figure { margin: 9pt 0; break-inside: avoid; } figcaption { font-size: 9pt; margin: 3pt 4mm 0; } svg { width: 100%; font: 9px Segoe UI, Arial, sans-serif; }
svg .t { font-size: 11px; font-weight: 600; } .grid { stroke: #ddd; stroke-width: .7; } .todo { background: #fff2a8; } .refs { font-size: 9pt; } a { color: inherit; }
"""


def main():
    text = (HERE / "paper_body.html").read_text("utf-8")
    fill = {"GENERATIONS": table_generations, "CLAIMS": table_claims, "WORLDS": table_worlds, "PART_C": table_part_c,
            "METRICS": table_metrics, "TIERS": table_tiers, "PAIRS": table_pairs, "LOG_COUNT": log_count, "FIGURE": figure}
    text = re.sub(r"\{\{(\w+)\}\}", lambda found: fill[found[1]](), text)
    title = re.search(r"<h1>(.*?)</h1>", text, re.S)[1]
    page = HERE / "paper.html"
    page.write_text(f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{title}</title><style>{CSS}</style></head><body>{text}</body></html>', "utf-8")
    pdf = HERE / "paper.pdf"
    pdf.unlink(missing_ok=True)
    subprocess.run([EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", page.as_uri()], check=True, capture_output=True, timeout=120)
    print(pdf, pdf.stat().st_size, "bytes; open marks:", text.count('class="todo"'))


if __name__ == "__main__":
    main()
