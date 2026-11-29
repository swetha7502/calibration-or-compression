"""POST HOC: results/v4/direction.md and results/v4/figures/direction.png from json/direction.json (+ direction_check.json)."""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import v4_lib as L  # noqa: E402

INK, MUTE, GRID = "#0b0b0b", "#6b6a65", "#e4e3de"
COL = {"gptq": "#2a78d6", "awq": "#eb6834", "bnb4": "#1baf7a", "gptq3": "#7a3fb8"}
MK = {"gptq": "o", "awq": "s", "bnb4": "D", "gptq3": "v"}
BENCH = ("mmlu", *L.CS)
FAMQ = {"mmlu": "MMLU both models"}
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTE, "xtick.color": MUTE, "ytick.color": INK, "font.family": "DejaVu Sans"})


def fam_of(b, q):
    if q == "gptq3":
        return "GPTQ-W3 commonsense (positive control, separate family)"
    return FAMQ.get(b, "commonsense both models")


def ci(s, d=3):
    return f"{s['est']:.{d}f} [{s['lo']:.{d}f}, {s['hi']:.{d}f}]"


def sgn(s, d=3):
    return f"{s['est']:+.{d}f} [{s['lo']:+.{d}f}, {s['hi']:+.{d}f}]"


def rows(J):
    R, T = J["results"], J["tests"]
    out = []
    for b in BENCH:
        for fam in L.FAMS:
            r = R[f"{fam}|{b}"]
            for q in (*L.W4, "gptq3"):
                if q not in r["methods"]:
                    continue
                m = r["methods"][q]; fn = fam_of(b, q); key = f"{fam}|{b}|{q}"
                t1, t2 = T[fn]["tests"]["T1"][key], T[fn]["tests"]["T2"][key]
                fx, dx = m["f"]["crossed"], m["f_minus_noise_original"]["crossed"]
                below = fx["hi"] < 0.5 and t1["p_maxT_two_sided"] < 0.05
                ci_lo, p_lo = dx["hi"] < 0, t2["p_maxT_two_sided"] < 0.05
                v1 = "below 0.5" if below else ("below 0.5 by CI only" if fx["hi"] < 0.5 else "below 0.5 by test only" if t1["p_maxT_two_sided"] < 0.05 else "not distinguishable from 0.5")
                v2 = "below noise" if ci_lo and p_lo else "below noise by test only" if p_lo else "below noise by CI only" if ci_lo else "not distinguishable from noise"
                out.append(dict(b=b, fam=fam, q=q, r=r, m=m, t1=t1, t2=t2, below=below, both=ci_lo and p_lo, v1=v1, v2=v2,
                                verdict=("net loss, beyond noise" if below and ci_lo and p_lo else f"{v1}; {v2}")))
    return out


def rng(xs, d=2):
    return f"{min(xs):.{d}f}–{max(xs):.{d}f}"


def report(J, C):
    rs = rows(J); R, T = J["results"], J["tests"]
    w4 = [x for x in rs if x["q"] in L.W4]
    mm, cs, w3 = [x for x in w4 if x["b"] == "mmlu"], [x for x in w4 if x["b"] != "mmlu"], [x for x in rs if x["q"] == "gptq3"]
    nb = [R[k]["noise"]["base"]["f_original_pooled"]["crossed"]["est"] for k in R]
    qq = [R[k]["noise"][q]["f_original_pooled"]["item"]["est"] for k in R for q in R[k]["methods"] if q in L.W4]
    ref_mm = {f: R[f"{f}|mmlu"]["noise"]["base"]["f_reference_oriented_pooled"]["crossed"] for f in L.FAMS}
    dref = [x["m"]["f_minus_noise_reference"]["crossed"] for x in mm]
    pf_m, pf_c = T["MMLU both models"]["p_floor_two_sided"], T["commonsense both models"]["p_floor_two_sided"]
    allpt = sum(x["m"]["f"]["crossed"]["est"] < 0.5 for x in w4)
    L1 = (f"1. **Is noise f ≈ 0.5?** Yes, for prompt-noise pairs taken in an arbitrary direction: pooled base-vs-base f is {rng(nb)} and quantized-vs-quantized {rng(qq)} "
          f"(their expected value is exactly 0.5 by construction). Exception: moving *away from the default MMLU prompt* (default template / published option order) is itself lossy: "
          f"f = {ref_mm['llama']['est']:.2f} Llama, {ref_mm['qwen']['est']:.2f} Qwen.")
    L2 = (f"2. **Is compression f clearly below 0.5 in every cell?** MMLU: yes, 6 of 6 (f {rng([x['m']['f']['item']['est'] for x in mm])}, crossed CI below 0.5 and max-T p at the floor {pf_m:.4f}). "
          f"Commonsense: no. The point estimate is below 0.5 in {sum(x['m']['f']['crossed']['est'] < 0.5 for x in cs)} of 30 W4 cells, but only {sum(x['below'] for x in cs)} of 30 are clearly below "
          f"(crossed CI below 0.5 and max-T p < 0.05; f {rng([x['m']['f']['item']['est'] for x in cs])}). The GPTQ-W3 control is clearly below in {sum(x['below'] for x in w3)} of 10 (f {rng([x['m']['f']['item']['est'] for x in w3])}).")
    L3 = (f"3. **Is compression f below noise f?** Against arbitrary-direction noise: MMLU max-T p < 0.05 in {sum(x['t2']['p_maxT_two_sided'] < 0.05 for x in mm)}/6, crossed CI below 0 in {sum(x['m']['f_minus_noise_original']['crossed']['hi'] < 0 for x in mm)}/6; "
          f"commonsense both in {sum(x['both'] for x in cs)}/30. Against moving away from the default MMLU prompt, the difference is {min(d['est'] for d in dref):+.3f} to {max(d['est'] for d in dref):+.3f} and the crossed CI includes 0 in "
          f"{sum(d['lo'] < 0 < d['hi'] for d in dref)}/6. So on MMLU, compression is as lossy as leaving the default prompt.")
    out = ["# Direction of answer changes: drops vs leapfrogs (v4, POST HOC)", "",
           "**POST HOC.** Requested 2026-11-29 after the v4 results were known. Exploratory, no confirmatory claim. CPU only, from the existing per-item logs; no new GPU runs.", "",
           L1, L2, L3, "",
           "## Definitions", "",
           "For a pair of runs A → B on the same items: drops = correct → incorrect, leapfrogs = incorrect → correct, volume = drops + leapfrogs, "
           "**f = leapfrogs / volume** (0.5 = balanced, below 0.5 = net loss). Nikolić et al., arXiv:2606.19558 (read from the abstract only).",
           "- **Compression f**: base → method on the same draw, pooled over draws (sum of leapfrogs / sum of volume). MMLU uses letter scoring (raw loglik) on all 11 draws "
           "(templates t0, t1, t3, t4, t5; few-shot f0–f2; option order t0, s1–s3). Commonsense uses token-mean scoring on 10 draws (templates t0–t4; few-shot f1–f5).",
           "- **Noise f (original method, = a7 in report.md)**: base → base across draws of the same source. Each pair is oriented in one fixed random direction (seed 20261119) and the pairs are pooled. "
           "A noise pair has no natural direction, so this f is 0.5 in expectation by construction. The table reproduces report.md a7 exactly in all 36 W4 cells (asserted in code).",
           "- **Noise f, reference-oriented (new, post hoc)**: every pair runs from a source's first draw to its other draws. On MMLU that first draw is the default template / published option order (t0); "
           "for few-shot it is f0 (MMLU) or f1 (commonsense), an arbitrary choice. This version tests whether *leaving the default prompt* is itself directional.",
           "- **CIs**: paired item bootstrap (B = 10,000) and crossed items × draws (draws resampled with replacement; noise draws within each source). The table shows crossed CIs; item-only CIs are in json/direction.json.",
           f"- **Tests** (v4 a1 framework): the units are per-draw values. A joint sign flip over draws feeds a Westfall-Young step-down max-T within a family: MMLU 6 cells over 11 draws (2^11 relabelings, two-sided floor {pf_m:.5f}, one-sided {pf_m / 2:.5f}); "
           f"commonsense 30 cells over 10 draws (floor {pf_c:.5f} two-sided, {pf_c / 2:.5f} one-sided); GPTQ-W3 is its own family of 10. T1: f_comp(d) − 0.5. T2: f_comp(d) − noise f of the base pairs involving d. "
           "The table shows two-sided max-T p (as in v4); one-sided p are in the json.",
           "- **Verdict**: *below 0.5* = crossed CI below 0.5 and T1 max-T p < 0.05; *below noise* = crossed CI of the difference below 0 and T2 max-T p < 0.05; *net loss, beyond noise* = both. "
           "When only the CI or only the test passes, the verdict says which.", "",
           "## Main table (crossed 95% CIs; noise = original method)", "",
           "| Benchmark | Model | Method | Compression f [CI] | Noise f [CI] | Difference [CI] | max-T p (T1 / T2) | Verdict |", "|---|---|---|---|---|---|---|---|"]
    for x in rs:
        nzc = x["r"]["noise"]["base"]["f_original_pooled"]["crossed"]
        out.append(f"| {L.NAME[x['b']]} | {x['fam'].capitalize()} | {L.NAME[x['q']]}{' (control)' if x['q'] == 'gptq3' else ''} | {ci(x['m']['f']['crossed'])} | {ci(nzc)} | "
                   f"{sgn(x['m']['f_minus_noise_original']['crossed'])} | {x['t1']['p_maxT_two_sided']:.4f} / {x['t2']['p_maxT_two_sided']:.4f} | {x['verdict']} |")
    out += ["", f"All {allpt} of 30 W4 point estimates are below 0.5. Noise f is the same within a model × benchmark (one set of base pairs).", "",
            "## MMLU: noise by source, and leaving the default prompt (post hoc)", "",
            "| Model | Source | Noise f, original (arbitrary direction) | Noise f, from the default draw | f per move from the default draw |", "|---|---|---|---|---|"]
    for f in L.FAMS:
        for s, v in R[f"{f}|mmlu"]["noise"]["base"]["by_source"].items():
            out.append(f"| {f.capitalize()} | {s} | {ci(v['f_original'], 2)} | {ci(v['f_reference_oriented'], 2)} | " + ", ".join(f"{k} {w:.2f}" for k, w in v["f_reference_per_draw"].items()) + " |")
    out += ["", "| Model | Method | Compression f | Noise f, from the default draw (pooled) | Difference [crossed CI] |", "|---|---|---|---|---|"]
    for x in mm:
        out.append(f"| {x['fam'].capitalize()} | {L.NAME[x['q']]} | {x['m']['f']['crossed']['est']:.3f} | {ci(ref_mm[x['fam']])} | {sgn(x['m']['f_minus_noise_reference']['crossed'])} |")
    out += ["", "On MMLU, the default template (t0) is also the most accurate one: t4 costs Llama about 9 pp and t5 costs Qwen about 6 pp. Shuffling the options away from the published order also costs Llama 3–4 pp. "
            "So the default-draw direction partly measures how good t0 and the published order are, not prompt noise as such. Both noise versions are reported; neither is preferred.", "",
            "## Quantized vs quantized across draws (noise pairs within each method; original orientation)", "",
            "| Benchmark | Model | " + " | ".join(L.NAME[q] for q in L.W4) + " |", "|---|---|---|---|---|"]
    for b in BENCH:
        for f in L.FAMS:
            r = R[f"{f}|{b}"]
            out.append(f"| {L.NAME[b]} | {f.capitalize()} | " + " | ".join(f"{r['noise'][q]['f_original_pooled']['item']['est']:.3f}" for q in L.W4) + " |")
    ok = C and C["all_match"]
    out += ["", "## Cross-check against the raw logs", "",
            f"{len(C['rows']) if C else 0} pairs were recounted from the raw lm-eval files with separate code (analysis/v4_direction_check.py; it shares only the run-directory lookup). "
            f"{'All match exactly' if ok else 'NOT ALL MATCH'}: drops, leapfrogs and n. On option-shift draws, an exact match needs ties broken in the original option order, as the pipeline does; breaking them in shown order changes 1–5 counts (both are in json/direction_check.json).", "",
            "| Pair | n | drops | leapfrogs | f | match |", "|---|---|---|---|---|---|"]
    for row in (C["rows"] if C else []):
        i = row["independent"]
        out.append(f"| {row['cell']} | {i['n']} | {i['drops']} | {i['leaps']} | {i['f']:.4f} | {'yes' if row['match'] else 'NO'} |")
    out += ["", "## Caveats", "",
            "- Everything here is post hoc. The direction question was asked after the v4 results were known.",
            "- Noise pairs have no direction. The original-method noise f is near 0.5 by construction, so 'compression f < noise f' mostly re-tests 'compression f < 0.5'. The reference-oriented version is a choice too, and it makes MMLU compression indistinguishable from leaving the default prompt.",
            "- On MMLU, max-T rejects in some cells where the crossed CI includes 0 (Qwen, T2). The sign flip uses per-draw units (11 draws); the crossed CI also resamples draws within each source. Quote both.",
            "- Commonsense benchmarks are small (OpenBookQA 500 items), so many cells are inconclusive rather than balanced.",
            "- Files: json/direction.json (all numbers, item-only and crossed CIs, one-sided p, per-draw f), json/direction_check.json, figures/direction.png / .pdf. Code: analysis/v4_direction.py, v4_direction_check.py, v4_direction_report.py."]
    (L.REP / "direction.md").write_text("\n".join(out) + "\n")
    print("wrote", L.REP / "direction.md")
    return rs


def figure(rs, J):
    R = J["results"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 9.6), sharey=True)
    for ax, fam in zip(axes, L.FAMS):
        y = 0; ticks, labels = [], []
        for b in BENCH:
            sel = [x for x in rs if x["fam"] == fam and x["b"] == b]
            nz = R[f"{fam}|{b}"]["noise"]["base"]["f_original_pooled"]["crossed"]
            top = y
            for x in sel:
                fx = x["m"]["f"]["crossed"]; c = COL[x["q"]]
                ax.plot([fx["lo"], fx["hi"]], [y, y], color=c, lw=2, solid_capstyle="round", zorder=3)
                ax.plot(fx["est"], y, MK[x["q"]], color=c, ms=7, mec="white", mew=1.2, zorder=4, mfc=c if x["below"] else "white")
                if not x["below"]:
                    ax.plot(fx["est"], y, MK[x["q"]], color=c, ms=7, mfc="white", mec=c, mew=1.6, zorder=5)
                ticks.append(y); labels.append(f"{L.NAME[b]} · {L.NAME[x['q']]}" if fam == "llama" else "")
                y -= 1
            mid = (top + y + 1) / 2
            ax.fill_betweenx([y + 0.55, top + 0.45], nz["lo"], nz["hi"], color="#b9b8b2", alpha=.35, lw=0, zorder=1)
            ax.plot([nz["est"]] * 2, [y + 0.55, top + 0.45], color=INK, lw=1.2, ls="--", zorder=2)
            if b == "mmlu":
                rf = R[f"{fam}|mmlu"]["noise"]["base"]["f_reference_oriented_pooled"]["crossed"]
                ax.plot([rf["est"]] * 2, [y + 0.55, top + 0.45], color=MUTE, lw=1.2, ls=":", zorder=2)
            ax.axhline(y + 0.5, color=GRID, lw=.8)
            y -= 0.6
        ax.axvline(0.5, color=INK, lw=1)
        ax.set_xlim(0, 0.75); ax.set_ylim(y + 0.3, 0.7)
        ax.set_title(L.NAME[fam], fontsize=10, color=INK, loc="left", fontweight="bold")
        ax.set_xlabel("f = leapfrogs / (drops + leapfrogs)   (0.5 = balanced; left = net loss)")
        ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
        if fam == "llama":
            ax.set_yticks(ticks); ax.set_yticklabels(labels)
    h = [Line2D([], [], color=COL[q], marker=MK[q], lw=2, ms=7, label=L.NAME[q] + (" (control)" if q == "gptq3" else "")) for q in (*L.W4, "gptq3")]
    h += [Line2D([], [], color="#888", marker="o", mfc="white", lw=0, ms=7, label="open = not clearly below 0.5"),
          Line2D([], [], color=INK, ls="--", label="prompt noise f (grey band = CI)"), Line2D([], [], color=MUTE, ls=":", label="MMLU: noise leaving the default prompt")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.55, 0.0))
    fig.suptitle("Compression mostly turns right answers into wrong ones; arbitrary prompt changes are balanced (f ≈ 0.5)", x=0.02, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.02, 0.945, "POST HOC. Compression f per cell with crossed (items × draws) 95% CI. Filled = CI below 0.5 and max-T p < 0.05.", fontsize=8.5, color=MUTE)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    L.FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(L.FIG / f"direction.{ext}", dpi=200)
    print("wrote", L.FIG / "direction.png")


def main():
    J, C = L.read("direction.json"), L.read("direction_check.json")
    rs = report(J, C)
    figure(rs, J)


if __name__ == "__main__":
    sys.exit(main())
