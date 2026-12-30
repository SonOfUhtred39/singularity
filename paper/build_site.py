"""Builds docs/ for GitHub Pages and renders docs/figure1.png (2400x1260 social card) from saved Part B & C JSON.

    python paper/build_site.py
"""

import json
import math
import shutil
import statistics as st
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DOCS = ROOT / "docs"
RESULTS = ROOT / "results" / "sing" / "SING-2"
PART_C = ROOT / "results" / "sing" / "SING-2-part-c" / "opus.json"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
T90 = 1.833113
REPO_URL = "https://github.com/SonOfUhtred39/singularity"
SITE_URL = "https://sonofuhtred39.github.io/singularity"

MODELS = {"opus": "Claude Opus 5.6", "astra": "GPT-6.3 Astra"}
data = {m: json.loads((RESULTS / f"{m}.json").read_text("utf-8")) for m in MODELS}
part_c = json.loads(PART_C.read_text("utf-8"))


def num(x: float) -> str:
    return f"{0.0 if abs(x) < 0.05 else x:.1f}".replace("-", "\N{MINUS SIGN}")


def figure_svg(width_panel: int = 330, height_panel: int = 215, font_scale: float = 1.0) -> str:
    """Two-panel twin comparison SVG directly from saved Part B JSON."""
    low, high, left, top = 42, 58, 42, 30
    gap = 24
    x = lambda g: left + g * (width_panel - left - 18) / 5
    y = lambda v: top + (high - v) / (high - low) * (height_panel - top - 36)
    panels = []
    summaries = {
        "opus": "Self-rewriting +6.1  |  Frozen +6.2",
        "astra": "Self-rewriting \u22121.0  |  Frozen +0.5",
    }
    for n, (m, name) in enumerate(MODELS.items()):
        parts = [
            f'<text x="{left}" y="15" class="pt">{name}</text>',
            f'<text x="{width_panel - 18}" y="15" text-anchor="end" class="ps">{summaries[m]}</text>',
        ]
        for v in range(low, high + 1, 4):
            parts.append(
                f'<line x1="{left}" x2="{width_panel - 18}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="grid"/>'
                f'<text x="{left - 7}" y="{y(v) + 3.5:.1f}" text-anchor="end" class="ax">{v}</text>'
            )
        for g in range(6):
            parts.append(f'<text x="{x(g):.1f}" y="{height_panel - 19}" text-anchor="middle" class="ax">{g}</text>')
        parts.append(f'<text x="{(left + width_panel - 18) / 2:.1f}" y="{height_panel - 4}" text-anchor="middle" class="axl">Rewrites</text>')
        for line, color, dash in (("frozen", "#d97706", "6 4"), ("real", "#1d4ed8", "")):
            by_gen = list(zip(*data[m]["lines"][line]))
            mean = [st.mean(v) for v in by_gen]
            half = [T90 * st.stdev(v) / math.sqrt(len(v)) for v in by_gen]
            clip = lambda v: min(high, max(low, v))
            edge = [f"{x(g):.1f},{y(clip(mean[g] + half[g])):.1f}" for g in range(6)] + [
                f"{x(g):.1f},{y(clip(mean[g] - half[g])):.1f}" for g in reversed(range(6))
            ]
            parts.append(f'<polygon points="{" ".join(edge)}" fill="{color}" opacity="0.14"/>')
            parts.append(
                f'<polyline points="{" ".join(f"{x(g):.1f},{y(v):.1f}" for g, v in enumerate(mean))}" '
                f'fill="none" stroke="{color}" stroke-width="2.6" stroke-dasharray="{dash}" stroke-linecap="round"/>'
            )
            parts += [f'<circle cx="{x(g):.1f}" cy="{y(v):.1f}" r="3.4" fill="{color}"/>' for g, v in enumerate(mean)]
        panels.append(f'<g transform="translate({n * (width_panel + gap)},0)">{"".join(parts)}</g>')
    total_w = 2 * width_panel + gap
    legend_y = height_panel + 16
    legend = (
        f'<g transform="translate({left},{legend_y})">'
        f'<line x1="0" x2="28" y1="0" y2="0" stroke="#1d4ed8" stroke-width="2.6"/>'
        f'<text x="35" y="4" class="leg">Self-rewriting line (each coach writes the next)</text>'
        f'<line x1="330" x2="358" y1="0" y2="0" stroke="#d97706" stroke-width="2.6" stroke-dasharray="6 4"/>'
        f'<text x="365" y="4" class="leg">Frozen-rewriter twin (original coach writes all 5)</text>'
        f'</g>'
    )
    return f'<svg viewBox="0 0 {total_w} {height_panel + 28}" role="img" aria-label="Mean exam points by rewrite for Claude Opus 5.6 and GPT-6.3 Astra">{"".join(panels)}{legend}</svg>'


def render_social_card(out_png: Path) -> None:
    """Renders a 1200x630 (@2x = 2400x1260) social chart card for X / LessWrong / Reddit / OpenGraph."""
    svg = figure_svg(width_panel=535, height_panel=290)
    k = part_c["kinds"]
    bars = []
    for label, key, tok_note in (
        ("Prompt removed", "prompt", "0.67\u00d7 final tokens (1.00\u00d7 original)"),
        ("Tools removed", "tools", "1.00\u00d7 final tokens (1.46\u00d7 original)"),
        ("Search removed", "search", "0.96\u00d7 final tokens (1.39\u00d7 original)"),
    ):
        val = k[key]["loss_points"]["value"]
        lo, hi = k[key]["loss_points"]["range"]
        bars.append(
            f'<div class="pill">'
            f'<div class="pk">{label}</div>'
            f'<div class="pv">{num(val)} pt loss <span class="pr">[{num(lo)}, {num(hi)}]</span></div>'
            f'<div class="ptok">{tok_note}</div>'
            f'</div>'
        )
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{ width: 1200px; height: 630px; overflow: hidden; background: #fafaf9; color: #111827; font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Arial, sans-serif; }}
.wrap {{ width: 1200px; height: 630px; padding: 28px 38px 22px; display: flex; flex-direction: column; justify-content: space-between; }}
.hdr {{ display: flex; justify-content: space-between; align-items: flex-end; border-bottom: 2px solid #e5e7eb; padding-bottom: 12px; }}
.h1 {{ font-size: 31px; font-weight: 800; letter-spacing: -0.02em; color: #0f172a; }}
.sub {{ font-size: 14.5px; color: #475569; margin-top: 4px; }}
.tag {{ font-size: 12.5px; font-weight: 700; color: #1d4ed8; background: #eff6ff; border: 1px solid #bfdbfe; padding: 5px 11px; border-radius: 999px; white-space: nowrap; }}
.chart {{ margin-top: 10px; }}
svg {{ width: 100%; display: block; }}
svg .pt {{ font-size: 16px; font-weight: 700; fill: #0f172a; }}
svg .ps {{ font-size: 13px; font-weight: 600; fill: #475569; }}
svg .ax {{ font-size: 12.5px; fill: #64748b; }}
svg .axl {{ font-size: 12.5px; font-weight: 600; fill: #475569; }}
svg .leg {{ font-size: 13px; font-weight: 500; fill: #334155; }}
svg .grid {{ stroke: #e2e8f0; stroke-width: 1; }}
.ab {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 11px 16px; }}
.abh {{ font-size: 12.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: #475569; margin-bottom: 8px; display: flex; justify-content: space-between; }}
.abn {{ font-weight: 500; text-transform: none; letter-spacing: 0; color: #64748b; }}
.pills {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }}
.pill {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 7px; padding: 8px 12px; }}
.pk {{ font-size: 12px; font-weight: 700; color: #334155; }}
.pv {{ font-size: 17px; font-weight: 800; color: #0f172a; margin-top: 2px; }}
.pr {{ font-size: 12.5px; font-weight: 500; color: #64748b; }}
.ptok {{ font-size: 11.5px; color: #475569; margin-top: 2px; }}
.ftr {{ display: flex; justify-content: space-between; font-size: 12.5px; color: #64748b; padding-top: 4px; }}
.ftr b {{ color: #334155; }}
</style></head><body>
<div class="wrap">
  <div class="hdr">
    <div>
      <div class="h1">Better Coaches, Not Better Coach-Makers</div>
      <div class="sub">10 paired lines &times; 5 rewrites &times; 6 hidden exam worlds (90% CIs) &middot; No selection &middot; Fixed claim rules</div>
    </div>
    <div class="tag">SING-2 &middot; Alder Technologies</div>
  </div>
  <div class="chart">{svg}</div>
  <div class="ab">
    <div class="abh">
      <span>Part C Ablation (Claude Opus 5.6 final coaches, 30 versions &times; 6 worlds)</span>
      <span class="abn">No single kind reached the 5-pt bar alone &middot; Overlapping ablations (sum 8.8 vs +6.1 gain)</span>
    </div>
    <div class="pills">{"".join(bars)}</div>
  </div>
  <div class="ftr">
    <span>Opus self-rewriting vs frozen: <b>&minus;0.2 pts [&minus;1.7, 1.4]</b> &middot; Astra: <b>&minus;1.5 pts [&minus;2.5, &minus;0.6]</b></span>
    <span><b>sonofuhtred39.github.io/singularity</b></span>
  </div>
</div>
</body></html>"""
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as f:
        f.write(html)
        tmp = Path(f.name)
    try:
        out_png.unlink(missing_ok=True)
        subprocess.run(
            [
                EDGE,
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--force-device-scale-factor=2",
                "--window-size=1200,630",
                f"--screenshot={out_png}",
                tmp.as_uri(),
            ],
            check=True,
            capture_output=True,
            timeout=60,
        )
    finally:
        tmp.unlink(missing_ok=True)


def build_index() -> str:
    opus_r = data["opus"]["points"]["real"]
    opus_f = data["opus"]["points"]["frozen"]
    astra_r = data["astra"]["points"]["real"]
    astra_f = data["astra"]["points"]["frozen"]
    gen_rows = "".join(
        f"<tr><td>{lbl}</td><td>{num(opus_r[i])}</td><td>{num(opus_f[i])}</td><td>{num(astra_r[i])}</td><td>{num(astra_f[i])}</td></tr>"
        for i, lbl in enumerate(("Original", "1st rewrite", "2nd", "3rd", "4th", "5th"))
    )
    k = part_c["kinds"]
    pc_rows = "".join(
        f"<tr><td><b>{lbl}</b></td><td>{num(k[key]['loss_points']['value'])}</td>"
        f"<td>{num(k[key]['loss_points']['range'][0])} to {num(k[key]['loss_points']['range'][1])}</td>"
        f"<td>+{num(k[key]['still_better_than_the_original_by']['value'])} ({num(k[key]['still_better_than_the_original_by']['range'][0])} to {num(k[key]['still_better_than_the_original_by']['range'][1])})</td>"
        f"<td>{k[key]['output_tokens_with_it_1']:.2f}&times;</td></tr>"
        for lbl, key in (("Prompt changes", "prompt"), ("Added tools", "tools"), ("Search changes", "search"))
    )
    svg = figure_svg(width_panel=340, height_panel=215)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Better Coaches, Not Better Coach-Makers — SING-2</title>
<meta name="description" content="What happened when Claude Opus 5.6 and GPT-6.3 Astra rewrote their own coding scaffold five times in a row, tested against frozen-rewriter twins on six hidden worlds.">
<meta property="og:title" content="Better Coaches, Not Better Coach-Makers">
<meta property="og:description" content="Claude Opus 5.6 gained +6.1 pts rewriting its scaffold, but its frozen-rewriter twin gained +6.2 pts. GPT-6.3 Astra gained -1.0. A controlled test of recursive self-improvement.">
<meta property="og:type" content="article">
<meta property="og:url" content="{SITE_URL}/">
<meta property="og:image" content="{SITE_URL}/figure1.png">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="Better Coaches, Not Better Coach-Makers">
<meta name="twitter:description" content="Claude gained +6.1 pts across 5 self-rewrites—and its frozen-rewriter twin gained +6.2 pts. Full results, ablations, code & 179 coaches.">
<meta name="twitter:image" content="{SITE_URL}/figure1.png">
<style>
:root {{ --fg: #18181b; --muted: #52525b; --border: #e4e4e7; --bg: #ffffff; --tint: #f8fafc; --accent: #1d4ed8; }}
body {{ font: 17px/1.62 Georgia, Cambria, "Times New Roman", serif; color: var(--fg); background: var(--bg); max-width: 740px; margin: 0 auto; padding: 36px 20px 72px; }}
h1 {{ font-size: 2.05rem; line-height: 1.18; margin: 0 0 8px; letter-spacing: -0.015em; }}
.deck {{ font-size: 1.12rem; color: var(--muted); font-style: italic; margin: 0 0 12px; }}
.meta {{ font: 14px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: var(--muted); margin: 0 0 18px; }}
.links {{ display: flex; flex-wrap: wrap; gap: 10px; margin: 0 0 26px; font: 14px/1.2 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
.links a {{ text-decoration: none; padding: 8px 13px; border-radius: 7px; border: 1px solid var(--border); color: var(--fg); font-weight: 600; background: var(--tint); }}
.links a.primary {{ background: var(--accent); border-color: var(--accent); color: #fff; }}
.links a:hover {{ border-color: var(--accent); }}
h2 {{ font-size: 1.38rem; margin: 30px 0 10px; line-height: 1.25; }}
p {{ margin: 0 0 14px; }}
ul {{ margin: 0 0 16px; padding-left: 22px; }}
li {{ margin-bottom: 7px; }}
.callout {{ background: var(--tint); border-left: 3.5px solid var(--accent); padding: 14px 18px; border-radius: 0 8px 8px 0; margin: 18px 0 22px; }}
figure {{ margin: 22px 0; }}
figcaption {{ font: 13.5px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: var(--muted); margin-top: 8px; }}
svg {{ width: 100%; display: block; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif; }}
svg .pt {{ font-size: 13px; font-weight: 700; fill: #0f172a; }}
svg .ps {{ font-size: 10.5px; font-weight: 600; fill: #52525b; }}
svg .ax {{ font-size: 10px; fill: #71717a; }}
svg .axl {{ font-size: 10.5px; font-weight: 600; fill: #52525b; }}
svg .leg {{ font-size: 10.5px; fill: #3f3f46; }}
svg .grid {{ stroke: #e4e4e7; stroke-width: 0.8; }}
table {{ width: 100%; border-collapse: collapse; margin: 16px 0 20px; font: 14.5px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; border-top: 2px solid var(--fg); border-bottom: 2px solid var(--fg); }}
th, td {{ padding: 7px 8px; text-align: right; border-bottom: 1px solid var(--border); }}
th:first-child, td:first-child {{ text-align: left; }}
th {{ font-weight: 700; border-bottom: 1.5px solid var(--fg); }}
tr:last-child td {{ border-bottom: none; }}
a {{ color: var(--accent); }}
footer {{ margin-top: 40px; padding-top: 16px; border-top: 1px solid var(--border); font: 13.5px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: var(--muted); }}
</style>
</head>
<body>
<h1>Better coaches, not better coach-makers</h1>
<p class="deck">What happened when two leading AI models rewrote their own improvement tool, five times in a row</p>
<p class="meta">Zach Rasmussen &middot; Alder Technologies &middot; December 30, 2026</p>

<div class="links">
  <a class="primary" href="paper.pdf">Read Full Paper (PDF)</a>
  <a href="paper.html">Paper (HTML)</a>
  <a href="{REPO_URL}">Code, Data &amp; 179 Coaches (GitHub)</a>
  <a href="{REPO_URL}/blob/main/sing/PROTOCOL.md">Locked Protocol</a>
</div>

<p>There is an old idea about AI: once a system can improve itself, each version builds a better next version, and progress runs away. We wanted to see whether today's best models show any sign of that loop. So we set up a controlled experiment, and AIs did most of the work.</p>

<div class="callout">
  <b>The short answer:</b> Claude Opus 5.6 improved its tool (+6.1 points across six hidden worlds). But the improved tools were not shown to be any better at making the next one: a control line where the <i>original</i> tool did all five rewrites gained +6.2 points. GPT-6.3 Astra showed no gain at all (&minus;1.0 points).
</div>

<h2>The setup</h2>
<p>Think of a coach and a player:</p>
<ul>
  <li>The <b>player</b> is a small Python program that solves puzzles from an invented world with hidden rules (2 seconds CPU per puzzle, no LLM, no network).</li>
  <li>The <b>coach</b> is a program that uses an AI model to build players. It gets solved example puzzles and four calls to the model.</li>
  <li>The coach can also <b>rewrite itself</b>. The new coach writes the one after it, and so on, five times, with nothing selected along the way.</li>
</ul>
<p>The AI model never changes. Only the coach does. Every coach then builds players for six secret worlds written by models that were not tested (Gemini Neon and Grok 4.7), and the coaches never see their exam scores.</p>
<p>The key is the paired control. Next to each line of coaches that rewrite themselves runs a twin line where the <b>original</b> coach does all the rewriting. If self-improvement feeds itself, the self-rewriting line should pull ahead. We ran 10 such pairs for each model, with the claim rules locked before the confirming test began.</p>

<h2>The results</h2>
<figure>{svg}<figcaption><b>Figure 1.</b> Mean exam points after each rewrite across 10 pairs and 6 hidden worlds, with 90% confidence bands. The dip in Astra at rewrite 4 reflects one line whose 4th coach raised a <code>ValueError</code> in every exam world before repairing itself at rewrite 5.</figcaption></figure>

<table>
  <tr><th>Coach</th><th>Claude, self-rewriting</th><th>Claude, frozen rewriter</th><th>GPT, self-rewriting</th><th>GPT, frozen rewriter</th></tr>
  {gen_rows}
</table>

<p><b>Does rewriting help?</b> For Claude, yes: <b>+6.1 points</b> (90% range 3.8 to 8.3). For GPT, no: <b>&minus;1.0</b> (&minus;2.1 to 0.1).</p>
<p><b>Do improved coaches make better coaches?</b> Not shown. Claude's self-rewriting lines ended <b>0.2 points below</b> their frozen twins (&minus;1.7 to 1.4). An advantage of about 2.5 points would have been found roughly 80% of the time, so a smaller one could still be hiding. GPT's self-rewriting lines ended <b>1.5 points below</b> their twins (&minus;2.5 to &minus;0.6).</p>
<p><b>Does it speed up?</b> No. Most of Claude's gain came from the first rewrite, and the steps got smaller after that (trend &minus;10.3 rating points, &minus;16.7 to &minus;4.0).</p>
<p><b>Does it carry over to other kinds of tasks?</b> Not clearly. Three of the six worlds were non-puzzle optimization tasks; on those alone, Claude gained 1.9 points (&minus;0.1 to 4.0).</p>

<h2>Why did Claude's coaches improve?</h2>
<p>The locked rules required an ablation study whenever a model gained 5+ points: take Claude's 10 final coaches and undo one kind of change at a time &mdash; <b>prompts</b> (what the model is told), <b>tools</b> (helper code and local analysis scripts), or <b>search</b> (how drafts are tried and picked) &mdash; then sit the exact same exam again. Two unmeasured models (Grok 4.7 and Gemini Neon) sorted the changes blind without seeing scores (97% agreement before discussion, &kappa; = 0.95), built and checked the 30 ablated versions, and locked them by hash before running (180 jobs, 0 errors).</p>

<table>
  <tr><th>What was undone</th><th>Points lost</th><th>90% range</th><th>Still above original</th><th>Output tokens (last = 1)</th></tr>
  {pc_rows}
</table>

<p>No single kind crossed the 5-point bar to count as "a cause" on its own. Because these three pieces overlap (their individual losses sum to 8.8 points against a 6.1-point gain, and minimal wording for kept tools/search stayed in the no-prompt versions), we cannot slice the gain into clean additive shares.</p>
<p>The token counts still give an important clue. On clean jobs without repeated calls, Claude's final coaches wrote <b>46% more output tokens</b> than the original (1.46&times;; 1.61&times; including repeated jobs). Undoing <b>prompt</b> changes brought output tokens back down to the original coach's level (0.67&times; of final, 1.00&times; of original) and cost 3.5 points. Undoing <b>tools</b> left output tokens unchanged relative to the final coach (1.00&times; &mdash; still 1.46&times; of original) while still costing 3.4 points. So the gain was not purely prompt-driven verbosity, though prompt and tool changes overlapped heavily on the single world (<i>ferries</i>) that drove most of the gain.</p>

<h2>What to keep in mind</h2>
<ul>
  <li><b>About half of Claude's gain came from one world.</b> Without <i>ferries</i> (+19.4 pts), Claude's gain is 3.4 points (1.5 to 5.3), below our 5-point bar.</li>
  <li><b>The three transfer tasks are narrow.</b> Eight earlier transfer tasks were rejected as too easy; the three accepted ones all reward better search within 2 seconds.</li>
  <li><b>Thin feedback.</b> Coaches never saw which puzzles failed or whether they beat their predecessor. That may explain why Opus heavily rewrote solver-building code and defensive checks in <code>rewrite()</code>, while keeping every original word of its rewriting instructions.</li>
  <li><b>AIs were deeply involved.</b> Claude Opus 5.6 wrote the original coach, harness, protocol, and initial draft while also being measured (a conflict of interest). Gemini Neon and Grok 4.7 wrote the hidden worlds and built/checked the ablations. Grok 4.7 independently recalculated both Part B and Part C from raw files and ran a harsh audit of the paper; Gemini Neon opened Part C and finalized the draft after Claude's safeguards began refusing further coordinator messages.</li>
  <li><b>Everything is logged.</b> All 168 interventions &mdash; including a dropped internet connection whose damaged work was redone from error logs before any score was opened &mdash; are published in <a href="{REPO_URL}/blob/main/interventions.jsonl"><code>interventions.jsonl</code></a>.</li>
</ul>

<footer>
  Full 10-page paper with Appendix A: <a href="paper.pdf">PDF</a> &middot; <a href="paper.html">HTML</a> &middot; <a href="{REPO_URL}">GitHub repository</a>. The six exam worlds remain private while follow-up tests use them; their SHA-256 hashes are published in <code>sing/PROTOCOL.md</code>.
</footer>
</body>
</html>"""


def main() -> None:
    DOCS.mkdir(exist_ok=True)
    (DOCS / ".nojekyll").write_text("", encoding="utf-8")
    render_social_card(DOCS / "figure1.png")
    (DOCS / "index.html").write_text(build_index(), encoding="utf-8")
    shutil.copy2(HERE / "paper.html", DOCS / "paper.html")
    shutil.copy2(HERE / "paper.pdf", DOCS / "paper.pdf")
    print("Built docs/:", sorted(p.name for p in DOCS.iterdir()))
    print("figure1.png size:", (DOCS / "figure1.png").stat().st_size, "bytes")


if __name__ == "__main__":
    main()
