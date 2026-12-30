<img src="assets/icon.svg" width="64" height="64" alt="">

# Better Coaches, Not Better Coach-Makers (SING-2)

**A controlled test of recursive self-improvement in LLM-written scaffolds.**

* **Web summary (GitHub Pages):** https://sonofuhtred39.github.io/singularity/
* **Paper:** [`paper/paper.pdf`](paper/paper.pdf) ([HTML](https://sonofuhtred39.github.io/singularity/paper.html), rebuilt from raw scores via [`paper/build_paper.py`](paper/build_paper.py))
* **Plain-English summary:** [`paper/post.md`](paper/post.md)
* **Locked protocol (with all dated changes):** [`sing/PROTOCOL.md`](sing/PROTOCOL.md)
* **Full intervention log:** [`interventions.jsonl`](interventions.jsonl)
* **Review & verification kit:** [`paper/review-kit/`](paper/review-kit/)

![Better Coaches, Not Better Coach-Makers](docs/figure1.png)

## Headline results

In SING-2 Part B, we ran **10 paired lines over 5 rewrites** for both **Claude Opus 5.6** and **GPT-6.3 Astra** (medium effort, no selection along the way), tested on **6 hidden worlds** written by unmeasured models (Gemini Neon and Grok 4.7). In each pair, a *self-rewriting* line lets each rewritten coach write its successor, while its *frozen-rewriter* twin keeps the original coach doing all the rewriting.

| Quantity (90% interval) | Claude Opus 5.6 | GPT-6.3 Astra |
|---|---:|---:|
| **Gain**, self-rewriting line (pts) | **6.1** [3.8, 8.3] | −1.0 [−2.1, 0.1] |
| Gain, frozen-rewriter twin (pts) | 6.2 [4.3, 8.2] | 0.5 [−0.3, 1.4] |
| **Recursion**: self-rewriting − frozen, last coach (pts) | −0.2 [−1.7, 1.4] | −1.5 [−2.5, −0.6] |
| **Recursion**: self-rewriting − frozen, last coach (rating) | −2.7 [−19.8, 14.4] | −16.7 [−27.8, −5.6] |
| **Trend**: change in step size (rating) | −10.3 [−16.7, −4.0] | 4.0 [−3.0, 11.0] |
| **Transfer**: gain on 3 non-puzzle tasks (pts) | 1.9 [−0.1, 4.0] | −0.9 [−1.9, 0.1] |

* **No evidence of recursion:** Opus improved its coach (+6.1 pts), mostly in the first rewrite, but its frozen twin gained just as much (+6.2 pts). Astra showed no gain and ended below its frozen twin.
* **Narrow gain + extra tokens:** One world (*ferries*) supplied 19.4 pts of Opus's gain (without it, 3.4 [1.5, 5.3]). On clean jobs, final Opus coaches used **1.46×** the original coach's output tokens (1.61× with repeated jobs).
* **Part C ablation (Opus 5.6, 30 locked versions, 180 jobs):** Removing one kind of change at a time found no single kind reaching the 5-point bar on its own — **prompt** loss `3.5 [1.0, 6.0]` (tokens `0.67×` of final, back to `1.00×` of original), **tools** loss `3.4 [1.5, 5.4]` (tokens `1.00×` of final), **search** loss `1.9 [−0.3, 4.1]` (tokens `0.96×` of final).

## Repository layout

| Path | Contents |
|---|---|
| `paper/` | Paper (`paper.pdf`, `paper.html`, `paper_body.html`, `build_paper.py`), plain-English post (`post.md`), and verification bundle (`review-kit/`) |
| `sing/` | SING-2 benchmark harness (`confirm.py`, `part_c.py`, `bench.py`, `box.py`, `worlds.py`), original coach (`seed/improve.py`), locked `PROTOCOL.md`, and Part A summary (`RESULTS.md`) |
| `harness/` | Sandboxed Docker runner, model clients, and logging CLI (`python -m harness note`) |
| `results/sing/` | Saved scores for Part A (`SING-2-draft-1/`), Part B (`SING-2/opus.json`, `astra.json`), and Part C (`SING-2-part-c/`, including all 30 locked ablation versions and blind reader classifications) |
| `coaches/SING-2/` | Every Part B rewritten coach (both models, all 10 pairs, real & frozen lines, generations 0–5), unified diffs (`diff.patch`), and error log (`failures.json`) |
| `interventions.jsonl` | Timestamped log of every human decision, outage, protocol update, and review |
| `tests/` | Unit tests (`python -m unittest discover tests`) |

**Held back:** The six hidden exam worlds and raw exam transcripts (`vault/` and `runs/`) are kept out of this public repository while follow-up tests use them. Their SHA-256 hashes are published in [`sing/PROTOCOL.md`](sing/PROTOCOL.md).

## Reproducing the paper and running tests

```bash
python -m unittest discover tests    # unit tests (no model calls)
python paper/build_paper.py          # regenerates paper/paper.html and paper/paper.pdf from saved JSON
```
