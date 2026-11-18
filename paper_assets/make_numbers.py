"""Write paper_assets/numbers.md: every headline number with the file and line it comes from (generated; never typed by hand).

    python paper_assets/make_numbers.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_assets as MA  # noqa: E402  (data loading only; does not regenerate anything on import)

ROOT = HERE.parent


def line_of(path, pattern):
    for i, l in enumerate((ROOT / path).read_text().splitlines(), 1):
        if re.search(pattern, l):
            return f"`{path}:{i}`"
    return f"`{path}` (line not found for /{pattern}/)"


def row_line(path, model, t, m):
    """Line of a table row: the model name appears only on its block's first row, so search from the block start."""
    lines = (ROOT / path).read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith(model))
    for i in range(start, len(lines)):
        if re.match(rf"^.* & {re.escape(MA.TNAME[t])} & {MA.MNAME[m]} &", lines[i]):
            return f"`{path}:{i + 1}`"


def main():
    T1, T1C, T2 = "paper_assets/table1_flips.tex", "paper_assets/table1_flips_correctness_appendix.tex", "paper_assets/table2_direction.tex"
    rows, cites = [], []
    for kind, tpath in (("allflips", T1), ("flips", T1C)):
        cells = [(model, t, m, s, MA.cell(model, t, s, m, kind)) for model in MA.C for t in MA.TASKS for m in MA.METHODS for s in "AB"]
        lo = min(cells, key=lambda x: x[4]["comp_median"]["est"]); hi = max(cells, key=lambda x: x[4]["comp_median"]["est"])
        med = float(np.median([x[4]["comp_median"]["est"] for x in cells]))
        _, tot = MA.counts(kind)
        tag = "AllFlips" if kind == "allflips" else "correct↔incorrect (appendix)"
        rows += [f"### Flips: {tag}", "",
                 "| Number | Value | Where (file:line) | Upstream source |", "|---|---|---|---|",
                 f"| Lowest compression median flip (of 60 cell × source) | {MA.p1(lo[4]['comp_median']['est'])}% ({lo[0]} {MA.TNAME[lo[1]]} {MA.MNAME[lo[2]]}, {'templates' if lo[3] == 'A' else 'few-shot'}) | {row_line(tpath, lo[0], lo[1], lo[2])} | checks JSON `tasks.{lo[1]}.cells[\"full|{lo[3]}|{lo[2]}|{kind}\"].comp_median` |",
                 f"| Highest compression median flip | {MA.p1(hi[4]['comp_median']['est'])}% ({hi[0]} {MA.TNAME[hi[1]]} {MA.MNAME[hi[2]]}, {'templates' if hi[3] == 'A' else 'few-shot'}) | {row_line(tpath, hi[0], hi[1], hi[2])} | same key |",
                 f"| Median of the 60 compression medians | {MA.p1(med)}% | computed from all rows of {tpath} | checks JSON, all `full|*|*|{kind}` cells |"]
        for model in MA.C:
            cs = [x for x in cells if x[0] == model]
            for s, name in (("A", "template"), ("B", "few-shot")):
                v = [x[4] for x in cs if x[3] == s]
                rows.append(f"| {model}: {name} noise, median of cell medians / median of cell maxima | {MA.p1(float(np.median([c['noise_median']['est'] for c in v])))}% / {MA.p1(float(np.median([c['noise_max']['est'] for c in v])))}% | columns 7–8 of {tpath} ({model} block) | checks JSON `noise_median`, `noise_max` |")
        cap = line_of(tpath, r"Beyond noise:")
        rows += [f"| Beyond noise (verdict, both sources, both models) | {tot['beyond']}/60 | {cap} (caption) | `paper_assets/counts.json` → `{kind}` |",
                 f"| Compression below the median template switch | {tot['below_A']}/30 | {cap} | `paper_assets/counts.json` |",
                 f"| Compression below the median exemplar switch | {tot['below_B']}/30 | {cap} | `paper_assets/counts.json` |", ""]
    hw = {model: (min(MA.FLOOR[model].values()), max(MA.FLOOR[model].values())) for model in MA.C}
    rows += ["### Hardware floor", "", "| Number | Value | Where | Upstream source |", "|---|---|---|---|"]
    for model, (a, b) in hw.items():
        ta = min(MA.FLOOR[model], key=MA.FLOOR[model].get); tb = max(MA.FLOOR[model], key=MA.FLOOR[model].get)
        rows.append(f"| {model} registered numeric floor (AllFlips P95, token-mean), range over benchmarks | {MA.p2(a)}–{MA.p2(b)}% ({MA.TNAME[ta]} – {MA.TNAME[tb]}) | {row_line(T1, model, ta, 'gptq')} and {row_line(T1, model, tb, 'gptq')} (column 6) | `{MA.UNITS[model]}` → `tasks.<task>.modes.token.floors.allflips` |")
    rows += ["", "### Direction (accuracy, Brier, NLL)", "", "| Number | Value | Where | Upstream source |", "|---|---|---|---|"]
    for model, short in (("Qwen2.5-7B", "results/amend4_checks.md"), ("Llama-3.1-8B", "results/amend5_checks.md")):
        pd_ = MA.C[model]["pooled_direction"]
        lines = (ROOT / T2).read_text().splitlines()
        start = next(i for i, l in enumerate(lines) if l.startswith(model))
        pl = next(i for i in range(start, len(lines)) if "Pooled (15 cells)" in lines[i]) + 1
        rl = next(i for i in range(start, len(lines)) if "Reference: base draw-to-draw" in lines[i]) + 1
        neg = sum(MA.C[model]["tasks"][t]["direction"][m]["correct"]["est"] < 0 for t in MA.TASKS for m in MA.METHODS)
        sig = sum(MA.C[model]["tasks"][t]["direction"][m]["correct"]["p_signflip_holm"] < 0.05 and MA.C[model]["tasks"][t]["direction"][m]["correct"]["est"] < 0 for t in MA.TASKS for m in MA.METHODS)
        ref = float(np.mean([MA.C[model]["tasks"][t]["base_ref"]["abs_correct"]["est"] for t in MA.TASKS]))
        rows += [f"| {model}: pooled Δaccuracy [95% CI] | {100 * pd_['correct']['est']:+.2f} pp [{100 * pd_['correct']['lo']:+.2f}, {100 * pd_['correct']['hi']:+.2f}] | `{T2}:{pl}`; {line_of(short, r'Pooled over the 15 cells')} | checks JSON `pooled_direction.correct` |",
                 f"| {model}: pooled ΔBrier / ΔNLL | {pd_['brier']['est']:+.4f} / {pd_['nll']['est']:+.4f} | `{T2}:{pl}` | `pooled_direction.brier`, `.nll` |",
                 f"| {model}: cells with lower accuracy after compression | {neg}/15 | rows of `{T2}` ({model} block) | `tasks.*.direction.*.correct.est` |",
                 f"| {model}: cells significant after Holm (sign-flip over draws) | {sig}/15 | column 8 of `{T2}`; {line_of(short, r'In one sentence')} | `p_signflip_holm` |",
                 f"| {model}: base draw-to-draw mean \\|Δacc\\| (reference) | {100 * ref:.2f} pp | `{T2}:{rl}` | `tasks.*.base_ref.abs_correct` (mean over benchmarks) |"]
    sources = "\n".join(f"- {k}: `{v}`" for k, v in MA.CHECKS.items())
    doc = ["# Numbers for the paper: where each headline number comes from", "",
           "Generated by `paper_assets/make_numbers.py` from the files below. Everything is EXPLORATORY (Amendments 4 and 5), from existing results only.",
           "**Definitions:** flips = AllFlips (any argmax change), token-mean scoring. Hardware floor = registered AllFlips 95th percentile. "
           "Noise = median and maximum of the 20 same-model draw pairs (never called a 95th percentile).", "",
           "Checks JSON:", sources, "",
           "**Mismatch with the counts in the request:** under AllFlips, compression is below the median exemplar switch in **27/30** cells, not 28/30. "
           "28/30 holds under correct↔incorrect flips. The difference is one cell: Llama ARC-E GPTQ few-shot (AllFlips: compression 6.57% vs noise median 6.52%; correct↔incorrect: 5.47% vs 5.60%). "
           "Beyond 0/60 and template 29/30 hold under both definitions.", ""] + rows + [""]
    (HERE / "numbers.md").write_text("\n".join(doc) + "\n")
    print("\n".join(doc))


if __name__ == "__main__":
    main()
