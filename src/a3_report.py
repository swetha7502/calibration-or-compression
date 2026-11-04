"""Amendment 3 (EXPLORATORY): tables and figures from the a3_{task}_{mode}.json files of src/a3_analysis.py.

    python src/a3_report.py --analysis DIR --out DIR

Writes tables.md (Tables A, B and the appendices), comparisons.csv (every comparison, every mode) and figures/figure{1,2,3}*.png.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TASKS = ("arc_easy", "boolq", "piqa", "openbookqa", "hellaswag")
METHODS = ("gptq", "awq", "bnb4")
MODES = ("raw", "token", "raw_corrected")
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
# Fixed slot per entity (validated reference order); the entity keeps its colour in every figure.
SOURCES = [("compression", "Compression", "#2a78d6"), ("N0", "N0 numeric", "#eb6834"), ("N1", "N1 exemplars", "#1baf7a"), ("N2", "N2 template", "#eda100"),
           ("N3", "N3 calib. seed", "#e87ba4"), ("n4_s1e-4", "N4 σ=1e-4", "#008300"), ("n4_s5e-4", "N4 σ=5e-4", "#6250d6")]
NOISE = [s for s in SOURCES if s[0] != "compression"]


def noise_key(src, m):
    return f"D|{src}|{m}" if src == "N3" else f"D|{src}|base"


def pct(x):
    return f"{100 * x:.2f}"


def rate_cell(d):
    return f"{pct(d['est'])}% [{pct(d['lo'])}, {pct(d['hi'])}]"


def val_cell(d):
    return f"{d['est']:.4f} [{d['lo']:.4f}, {d['hi']:.4f}]"


def ratio_txt(r):
    if r is None:
        return "n/a"
    return "∞" if math.isinf(r) else f"{r:.1f}×"


def find(res, role, m, dk, metric):
    for c in res["comparisons"]:
        if c["role"] == role and c["method"] == m and c["D"] == dk and c["metric"] == metric:
            return c
    return None


def table_noise(data, mode, metric, fmt, title, role="primary"):
    head = ["benchmark", "method", "compression", *[n[1] for n in NOISE]]
    rows = [f"### {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for t in TASKS:
        res = data.get((t, mode))
        if res is None:
            rows.append(f"| {t} | all | *missing* |" + " |" * len(NOISE))
            continue
        for m in METHODS:
            ck = f"C|{m}|ref"
            cells = [t, m, fmt(res["deltas"][ck][metric]) if ck in res["deltas"] else "*missing*"]
            for src, _, _ in NOISE:
                dk = noise_key(src, m)
                if src == "N3" and m == "bnb4":
                    cells.append("n/a (no calibration)")
                elif dk not in res["deltas"] or ck not in res["deltas"]:
                    cells.append("*missing*")
                else:
                    c = find(res, role, m, dk, metric)
                    cells.append(f"{fmt(res['deltas'][dk][metric])} **{c['label']}**")
            rows.append("| " + " | ".join(cells) + " |")
    return rows + [""]


def table_diff(data, mode, metric, role, title):
    rows = [f"### {title}", "", "| benchmark | method | noise source | noise measured on | C | D | ratio | C − D [95% CI] | label |", "|---|---|---|---|---|---|---|---|---|"]
    for t in TASKS:
        res = data.get((t, mode))
        if res is None:
            continue
        for c in res["comparisons"]:
            if c["role"] == role and c["metric"] == metric:
                _, src, on = c["D"].split("|")
                rows.append(f"| {t} | {c['method']} | {src} | {on} | {c['c']:.4f} | {c['d']:.4f} | {ratio_txt(c['ratio'])} | {c['diff']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}] | {c['label']} |")
    return rows + [""]


def tally(data, mode, role, metric):
    out = {}
    for t in TASKS:
        res = data.get((t, mode))
        for c in (res or {"comparisons": []})["comparisons"]:
            if c["role"] == role and c["metric"] == metric:
                src = c["D"].split("|")[1]
                out.setdefault(src, {"beyond": 0, "within": 0, "inconclusive": 0})[c["label"]] += 1
    return out


def tally_table(data):
    rows = ["### Label counts (benchmark × method cells)", "", "| mode | comparison | metric | noise source | beyond | within | inconclusive |", "|---|---|---|---|---|---|---|"]
    for mode in MODES:
        for role in ("primary", "same_model_noise", "c_seedmean", "c_in_n1a", "c_in_n1a_same_model", "c_in_n2alt", "c_in_n2alt_same_model", "n3_two_seeds"):
            for metric in ("flips", "allflips", "ece_db", "ece_l1", "brier", "nll"):
                for src, v in sorted(tally(data, mode, role, metric).items()):
                    rows.append(f"| {mode} | {role} | {metric} | {src} | {v['beyond']} | {v['within']} | {v['inconclusive']} |")
    return rows + [""]


def runs_table(data):
    rows = ["### Every run (raw scoring; 95% item-bootstrap CI for accuracy)", "", "| benchmark | run | status | acc | ECE debiased | ECE L1 | Brier | NLL |", "|---|---|---|---|---|---|---|---|"]
    for t in TASKS:
        res = data.get((t, "raw"))
        if res is None:
            continue
        for n in sorted(res["status"]):
            if n in res["runs"]:
                r = res["runs"][n]
                rows.append(f"| {t} | {n} | OK | {r['acc']['est']:.4f} [{r['acc']['lo']:.4f}, {r['acc']['hi']:.4f}] | {r['ece_l2db_sqrt']['est']:.4f} | {r['ece_em']['est']:.4f} | {r['brier']['est']:.4f} | {r['nll']['est']:.4f} |")
            else:
                rows.append(f"| {t} | {n} | {res['status'][n]} | | | | | |")
    return rows + [""]


def overlap_table(data):
    rows = ["### Overlap coefficient, compression-flipped vs noise-flipped items", "", "Expected = value under independence, max(|A|, |B|) / n.", "",
            "| benchmark | method | kind | noise source | on | n compression | n noise | overlap | expected |", "|---|---|---|---|---|---|---|---|---|"]
    for t in TASKS:
        res = data.get((t, "raw"))
        for o in (res or {}).get("overlap", []):
            _, src, on = o["D"].split("|")
            f = lambda x: "n/a" if x is None else f"{x:.3f}"  # noqa: E731
            rows.append(f"| {t} | {o['method']} | {o['kind']} | {src} | {on} | {o['n_c']} | {o['n_d']:.1f} | {f(o['overlap'])} | {f(o['expected'])} |")
    return rows + [""]


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def figure1(data, out):
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, sharey=True, facecolor=SURFACE)
    w = 0.115
    for ax, m in zip(axes, METHODS):
        style(ax)
        for j, (src, lab, col) in enumerate(SOURCES):
            xs, ys, er = [], [], [[], []]
            for i, t in enumerate(TASKS):
                res = data.get((t, "raw"))
                k = f"C|{m}|ref" if src == "compression" else noise_key(src, m)
                if res is None or k not in res["deltas"]:
                    continue
                d = res["deltas"][k]["flips"]
                xs.append(i + (j - 3) * w)
                ys.append(100 * d["est"])
                er[0].append(100 * max(d["est"] - d["lo"], 0))
                er[1].append(100 * max(d["hi"] - d["est"], 0))
            ax.bar(xs, ys, w * 0.86, color=col, label=lab, zorder=2)
            ax.errorbar(xs, ys, yerr=er, fmt="none", ecolor=INK, elinewidth=0.9, capsize=1.5, zorder=3)
        ax.set_title(f"{m.upper() if m != 'bnb4' else 'bnb4 (NF4)'}", loc="left", color=INK, fontsize=11)
        ax.set_ylabel("items flipped (%)", color=MUTED)
    axes[-1].set_xticks(range(len(TASKS)), TASKS, color=INK)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=7, frameon=False, labelcolor=INK, fontsize=9.5, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle("Figure 1. Correctness flips: compression vs each noise source (Qwen2.5-7B-Instruct, raw scoring, 95% CIs)", color=INK, fontsize=12.5, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / "figure1_flips_by_source.png", dpi=170, facecolor=SURFACE)
    plt.close(fig)


def figure2(data, out, m):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), sharex=True, facecolor=SURFACE)
    axes = axes.ravel()
    for ax, t in zip(axes, TASKS):
        style(ax)
        res = data.get((t, "raw"))
        if res is None:
            continue
        for src, lab, col in SOURCES:
            k = f"C|{m}|ref" if src == "compression" else noise_key(src, m)
            s = res["margin_bins"]["series"].get(f"{k}::flips")
            if s is None:
                continue
            x = [r["decile"] for r in s]
            ax.plot(x, [100 * r["rate"] for r in s], color=col, lw=2.6 if src == "compression" else 1.7, marker="o", ms=4, label=lab, zorder=3 if src == "compression" else 2)
        ax.set_title(t, loc="left", color=INK, fontsize=11)
        ax.set_xticks(range(1, 11))
    axes[0].set_ylabel("items flipped (%)", color=MUTED)
    axes[3].set_ylabel("items flipped (%)", color=MUTED)
    for ax in axes[2:5]:
        ax.set_xlabel("baseline top-margin decile (1 = least decided)", color=MUTED)
    h, l = axes[0].get_legend_handles_labels()
    axes[5].axis("off")
    axes[5].legend(h, l, loc="center", frameon=False, labelcolor=INK, fontsize=11)
    fig.suptitle(f"Figure 2. Flip rate by baseline top-margin decile ({m}; noise N0–N2, N4 on base; raw scoring)", color=INK, fontsize=12.5)
    fig.tight_layout()
    fig.savefig(out / f"figure2_margin_deciles_{m}.png", dpi=170, facecolor=SURFACE)
    plt.close(fig)


def figure3(data, out):
    rows = [(t, m) for t in TASKS for m in METHODS]
    M = np.full((len(rows), len(NOISE)), np.nan)
    E = np.full_like(M, np.nan)
    for i, (t, m) in enumerate(rows):
        res = data.get((t, "raw"))
        for o in (res or {}).get("overlap", []):
            if o["method"] == m and o["kind"] == "flips":
                for j, (src, _, _) in enumerate(NOISE):
                    if o["D"] == noise_key(src, m) and o["overlap"] is not None:
                        M[i, j], E[i, j] = o["overlap"], o["expected"]
    fig, ax = plt.subplots(figsize=(10, 9), facecolor=SURFACE)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#eaf2fb", "#2a78d6", "#123a6b"])
    cmap.set_bad("#efeeea")
    im = ax.imshow(M, vmin=0, vmax=1, cmap=cmap, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            txt = "n/a" if np.isnan(M[i, j]) else f"{M[i, j]:.2f}\n({E[i, j]:.2f})"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.5, color="white" if M[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(NOISE)), [n[1] for n in NOISE], color=INK)
    ax.set_yticks(range(len(rows)), [f"{t} · {m}" for t, m in rows], color=INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.03, label="overlap coefficient")
    ax.set_title("Figure 3. Overlap of compression-flipped and noise-flipped items\n(value; in brackets, value expected under independence)", color=INK, fontsize=12, loc="left")
    fig.tight_layout()
    fig.savefig(out / "figure3_overlap.png", dpi=170, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data = {}
    for t in TASKS:
        for mode in MODES:
            f = Path(a.analysis) / f"a3_{t}_{mode}.json"
            if f.exists():
                data[(t, mode)] = json.loads(f.read_text())
    out = Path(a.out)
    fig = out / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    L = ["## Table A. Flips: compression vs each noise source", "", "Each noise cell: rate [95% CI], then the label for compression relative to that source. Reference condition, raw scoring. N1 and N2 noise on base.", ""]
    L += table_noise(data, "raw", "flips", rate_cell, "A1. Flips (correctness changed)")
    L += table_noise(data, "raw", "allflips", rate_cell, "A2. AllFlips (predicted option changed)")
    L += ["## Table B. |ΔECE|: compression vs each noise source", ""]
    L += table_noise(data, "raw", "ece_db", val_cell, "B1. |ΔECE|, debiased (15 equal-mass bins)")
    L += table_noise(data, "raw", "ece_l1", val_cell, "B2. |ΔECE|, L1 (the registered primary estimator)")
    L += table_noise(data, "raw_corrected", "ece_db", val_cell, "B3. |ΔECE| debiased after post-hoc calibration correction")
    L += table_noise(data, "raw_corrected", "ece_l1", val_cell, "B4. |ΔECE| L1 after post-hoc calibration correction")
    L += ["## Appendix tables", ""]
    L += table_noise(data, "raw", "brier", val_cell, "Appendix 1. |ΔBrier|")
    L += table_noise(data, "raw", "nll", val_cell, "Appendix 2. |ΔNLL|")
    L += table_noise(data, "token", "flips", rate_cell, "Appendix 3. Flips, token-mean scoring (sensitivity)")
    L += table_noise(data, "token", "ece_db", val_cell, "Appendix 4. |ΔECE| debiased, token-mean scoring (sensitivity)")
    L += tally_table(data)
    for metric in ("flips", "ece_db"):
        L += table_diff(data, "raw", metric, "primary", f"Appendix: C − D, primary comparisons, {metric}")
        L += table_diff(data, "raw", metric, "same_model_noise", f"Appendix: C − D, noise on the same quantized model, {metric}")
        L += table_diff(data, "raw", metric, "c_in_n1a", f"Appendix: compression within N1 set A vs N1 noise on base, {metric}")
        L += table_diff(data, "raw", metric, "c_in_n2alt", f"Appendix: compression within the N2 alternative vs N2 noise on base, {metric}")
        L += table_diff(data, "raw", metric, "n3_two_seeds", f"Appendix: N3 with the two-seed version (k = 1, 2), {metric}")
    L += overlap_table(data)
    L += runs_table(data)
    (out / "tables.md").write_text("\n".join(L) + "\n")
    with open(out / "comparisons.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "mode", "role", "method", "C", "D", "metric", "c", "d", "ratio", "diff", "lo", "hi", "label"])
        for (t, mode), res in data.items():
            for c in res["comparisons"]:
                w.writerow([t, mode, c["role"], c["method"], c["C"], c["D"], c["metric"], c["c"], c["d"], c["ratio"], c["diff"], c["lo"], c["hi"], c["label"]])
    figure1(data, fig)
    for m in METHODS:
        figure2(data, fig, m)
    figure3(data, fig)
    print(f"wrote {out}/tables.md, comparisons.csv, figures/ from {len(data)} files")


if __name__ == "__main__":
    main()
