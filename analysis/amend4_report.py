"""Amendment 4: write results/amend4_report.md from the analysis and verification JSON (numbers are never typed by hand).

    python analysis/amend4_report.py --analysis DIR/amend4_analysis.json --verify DIR/amend4_verify.json \\
        --notes results/amend4_notes.json --out results/amend4_report.md
--notes: JSON written at the end of the run with failures, deviations, GPU-hours and the list of created files.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TASKS = ("arc_easy", "boolq", "piqa", "openbookqa", "hellaswag")
METHODS = ("gptq", "awq", "bnb4")
NUMERIC = Path("/var/tmp/smv5809/qnf/results/numeric_floor/numeric_floor.json")


def pct(x, d=2):
    return f"{100 * x:.{d}f}%"


def ci(c, k):
    return f"{pct(c[k]['est'])} [{pct(c[k]['lo'])}, {pct(c[k]['hi'])}]"


def numeric_context():
    out = {}
    for r in json.loads(NUMERIC.read_text()):
        if r["family"] == "qwen" and r["variant"] in ("base", "gptq_s0", "awq_s0", "bnb4_s0"):
            out[(r["task"], r["variant"].replace("_s0", ""))] = r["token"]["flips"]
    return out


def a3_labels():
    lab = {}
    f = ROOT / "results" / "comparisons.csv"
    if f.exists():
        for r in csv.DictReader(open(f)):
            if r["mode"] == "raw" and r["role"] == "primary" and r["metric"] == "flips" and r["D"].split("|")[1] in ("N1", "N2"):
                lab[(r["task"], r["method"], r["D"].split("|")[1])] = r["label"]
    return lab


def main():
    ap = argparse.ArgumentParser()
    for k in ("analysis", "verify", "notes", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    an, ver, notes = (json.loads(Path(x).read_text()) for x in (a.analysis, a.verify, a.notes))
    num, a3 = numeric_context(), a3_labels()
    mode = "token"
    cells = [(t, m, an[t][mode]["cells"]) for t in TASKS for m in METHODS]
    comp = [c[f"A|{m}"]["comp_per_draw"][d] for t, m, c in cells for d in c[f"A|{m}"]["comp_per_draw"]] + \
           [c[f"B|{m}"]["comp_per_draw"][d] for t, m, c in cells for d in c[f"B|{m}"]["comp_per_draw"]]
    medA = [c[f"A|{m}"]["noise_median"]["est"] for t, m, c in cells]
    p95A = [c[f"A|{m}"]["noise_p95"]["est"] for t, m, c in cells]
    medB = [c[f"B|{m}"]["noise_median"]["est"] for t, m, c in cells]
    p95B = [c[f"B|{m}"]["noise_p95"]["est"] for t, m, c in cells]
    cmed = [c[f"{s}|{m}"]["comp_median_flips"]["est"] for t, m, c in cells for s in "AB"]
    kA = sum(c[f"A|{m}"]["verdict"] == "BEYOND NOISE" for t, m, c in cells)
    kB = sum(c[f"B|{m}"]["verdict"] == "BEYOND NOISE" for t, m, c in cells)
    hw = [num[(t, v)]["mean"] for t in TASKS for v in ("base", "gptq", "awq", "bnb4") if (t, v) in num]
    hwmax = [num[(t, v)]["max"] for t in TASKS for v in ("base", "gptq", "awq", "bnb4") if (t, v) in num]
    L = ["# Amendment 4 results: multi-draw prompt-template and few-shot noise floors (EXPLORATORY)", "",
         f"Qwen2.5-7B-Instruct on h3godel. Pre-specified in `docs/amendment4.md` (SHA-256 `{notes['amendment_sha256']}`, written {notes['amendment_time']}). "
         "Token-mean scoring (primary). Exploratory: no confirmatory decision depends on it.", "",
         "## 1. Summary", "",
         f"Compression flips {pct(min(comp))}–{pct(max(comp))} of answers across all draws (median of the per-cell medians {pct(float(np.median(cmed)))}). "
         f"Hardware (batch-size) noise is {pct(float(np.mean(hw)))} on average (largest pair {pct(max(hwmax))}). "
         f"Prompt-template noise: median {pct(float(np.median(medA)))}, 95th percentile {pct(float(np.median(p95A)))} (medians over the 15 cells; per-cell range of the 95th percentile {pct(min(p95A))}–{pct(max(p95A))}). "
         f"Few-shot noise: median {pct(float(np.median(medB)))}, 95th percentile {pct(float(np.median(p95B)))} (range {pct(min(p95B))}–{pct(max(p95B))}). "
         f"**Compression is beyond prompt-template noise in {kA}/15 cells and beyond few-shot noise in {kB}/15 cells.**", "",
         "## 2. Main table (token-mean)", "",
         "Compression = median over 5 draws of flips base(d) vs quant(d), with 95% bootstrap CI. Noise = median / 95th percentile of the 20 pooled same-variant draw pairs, with 95% CI for the 95th percentile. "
         "Hardware = batch-size flips of base / this quantized variant in the main study (mean over batch pairs). Verdicts use Holm-adjusted p across 15 cells per source.", "",
         "| Benchmark | Method | Compression, templates (A) | Compression, few-shot (B) | Hardware noise (base / quant) | Template noise median / P95 [CI of P95] | Few-shot noise median / P95 [CI of P95] | Verdict A (p_Holm) | Verdict B (p_Holm) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for t, m, c in cells:
        A_, B_ = c[f"A|{m}"], c[f"B|{m}"]
        hwc = f"{pct(num[(t, 'base')]['mean'])} / {pct(num[(t, m)]['mean'])}" if (t, m) in num else "n/a"
        L.append(f"| {t} | {m} | {ci(A_, 'comp_median_flips')} | {ci(B_, 'comp_median_flips')} | {hwc} | "
                 f"{pct(A_['noise_median']['est'])} / {pct(A_['noise_p95']['est'])} [{pct(A_['noise_p95']['lo'])}, {pct(A_['noise_p95']['hi'])}] | "
                 f"{pct(B_['noise_median']['est'])} / {pct(B_['noise_p95']['est'])} [{pct(B_['noise_p95']['lo'])}, {pct(B_['noise_p95']['hi'])}] | "
                 f"{A_['verdict']} ({A_['p_holm']:.3g}) | {B_['verdict']} ({B_['p_holm']:.3g}) |")
    L += ["", "**Detail per cell** (compression − noise P95 = S, with 95% CI; flips breakdown = medians over draws; noise base-only and quant-only):", "",
          "| Benchmark | Method | Source | S [95% CI] | Drops / leapfrogs / AllFlips | Noise base med / P95 | Noise quant med / P95 | Compression per draw |", "|---|---|---|---|---|---|---|---|"]
    for t, m, c in cells:
        for s in "AB":
            x = c[f"{s}|{m}"]
            L.append(f"| {t} | {m} | {s} | {100 * x['S']['est']:+.2f} pp [{100 * x['S']['lo']:+.2f}, {100 * x['S']['hi']:+.2f}] | "
                     f"{pct(x['comp_median_n10']['est'])} / {pct(x['comp_median_n01']['est'])} / {pct(x['comp_median_allflips']['est'])} | "
                     f"{pct(x['noise_base_median']['est'])} / {pct(x['noise_base_p95']['est'])} | {pct(x['noise_quant_median']['est'])} / {pct(x['noise_quant_p95']['est'])} | "
                     + ", ".join(f"{d} {pct(v)}" for d, v in x["comp_per_draw"].items()) + " |")
    L += ["", "## 3. Secondary (descriptive; token-mean; 95% bootstrap CIs, no tests)", "",
          "Δ = quant − base on the same draw, median over 5 draws. Spread = range of the base model's value across the 5 draws.", "",
          "| Benchmark | Method | Source | Δ accuracy [CI] | Base accuracy spread [CI] | Δ Brier [CI] | Base Brier spread | Δ NLL [CI] | Base NLL spread |", "|---|---|---|---|---|---|---|---|---|"]
    f4 = lambda x, k: f"{x[k]['est']:+.4f} [{x[k]['lo']:+.4f}, {x[k]['hi']:+.4f}]"  # noqa: E731
    for t, m, c in cells:
        for s in "AB":
            x = c[f"{s}|{m}"]
            L.append(f"| {t} | {m} | {s} | {100 * x['dacc_median']['est']:+.2f} pp [{100 * x['dacc_median']['lo']:+.2f}, {100 * x['dacc_median']['hi']:+.2f}] | "
                     f"{100 * x['base_acc_range']['est']:.2f} pp [{100 * x['base_acc_range']['lo']:.2f}, {100 * x['base_acc_range']['hi']:.2f}] | "
                     f"{f4(x, 'dbrier_median')} | {x['base_brier_range']['est']:.4f} | {f4(x, 'dnll_median')} | {x['base_nll_range']['est']:.4f} |")
    L += ["", "## 4. Comparison with Amendment 3's single-draw verdicts", "",
          "Amendment 3: raw scoring, noise measured on base from ONE template change (N2) and ONE exemplar-set change (N1); labels beyond / within / inconclusive with a ±1 pp margin. "
          "Amendment 4: token-mean, 5 draws, noise = 95th percentile of 20 pooled same-variant pairs, Holm. Not tested against each other.", "",
          "| Benchmark | Method | A3 vs N2 (template) | A4 vs templates | A3 vs N1 (few-shot) | A4 vs few-shot |", "|---|---|---|---|---|---|"]
    for t, m, c in cells:
        L.append(f"| {t} | {m} | {a3.get((t, m, 'N2'), 'n/a')} | {c[f'A|{m}']['verdict']} | {a3.get((t, m, 'N1'), 'n/a')} | {c[f'B|{m}']['verdict']} |")
    L += ["## 4b. Reading the verdicts: what the noise is made of (computed, descriptive)", "",
          "Template and exemplar changes are not neutral: some prompts are better than others. Compression is small and one-directional.", "",
          "| Benchmark | Base accuracy across T0-T4 (min-max) | Base accuracy across F1-F5 (min-max) | Draws where quant accuracy < base accuracy (of 30: 3 methods x 10 draws) |", "|---|---|---|---|"]
    for t in TASKS:
        acc = an[t][mode]["accuracy"]
        ta = [acc[f"base|t{k}"] for k in range(5)]
        fa = [acc[f"base|f{k}"] for k in range(1, 6)]
        lower = sum(acc[f"{m}|{d}"] < acc[f"base|{d}"] for m in METHODS for d in [f"t{k}" for k in range(5)] + [f"f{k}" for k in range(1, 6)])
        L.append(f"| {t} | {pct(min(ta), 1)}-{pct(max(ta), 1)} (spread {100 * (max(ta) - min(ta)):.1f} pp) | {pct(min(fa), 1)}-{pct(max(fa), 1)} (spread {100 * (max(fa) - min(fa)):.1f} pp) | {lower} |")
    L += ["", "So \"within noise\" means: compression changes no more answers than switching between these 5 templates (or exemplar sets) does, and switching templates can move accuracy by several points. "
          "It does not mean compression is harmless: it lowers accuracy in most draws, while template and exemplar changes go both ways.", ""]
    raw_kA = sum(an[t]["raw"]["cells"][f"A|{m}"]["verdict"] == "BEYOND NOISE" for t in TASKS for m in METHODS)
    raw_kB = sum(an[t]["raw"]["cells"][f"B|{m}"]["verdict"] == "BEYOND NOISE" for t in TASKS for m in METHODS)
    L += ["", f"Raw-loglik scoring (secondary), same analysis: beyond template noise in {raw_kA}/15, beyond few-shot noise in {raw_kB}/15.", ""]
    L += ["## 5. Templates (arc_easy shown; all 25 in `docs/amendment4.md`)", ""]
    T = json.loads((ROOT / "scripts" / "amend4_tasks" / "templates.json").read_text())["arc_easy"]
    L += [f"- **T{k}**: `{x.replace(chr(10), chr(92) + 'n')}`" for k, x in enumerate(T)] + [""]
    L += ["Few-shot exemplar ids (train split) per draw, read back from each run's metadata:", "", "| Task | F1 | F2 | F3 | F4 | F5 | all distinct |", "|---|---|---|---|---|---|---|"]
    for t, e in ver["exemplars"].items():
        L.append(f"| {t} | " + " | ".join(", ".join(map(str, e["ids"][d])) for d in ("f1", "f2", "f3", "f4", "f5")) + f" | {e['all_distinct']} |")
    L += ["", "## 6. Verification", ""]
    for r in ver["flip_recompute"]:
        L.append(f"- {r['task']} {r['method']} source {r['source']} draw {r['draw']} ({r['mode']}): recomputed {pct(r['recomputed'], 3)}, analysis {pct(r['analysis'], 3)}: {'match' if r['match'] else '**MISMATCH**'}")
    L += [f"- Item alignment: " + "; ".join(f"{t} {v['n_runs']} runs × {v['n_items']} items, identical ids: {v['all_identical']}" for t, v in ver["alignment"].items()),
          f"- Checksums: {ver['checksums']['n_files']} pre-registration / amendment / frozen files recomputed; changed: {ver['checksums']['changed'] or 'none'}.", ""]
    L += ["## 7. Failures, deviations, GPU time, files", ""]
    L += [f"- **Failures:** {notes['failures'] or 'none'}", f"- **GPU time:** {notes['gpu_hours']}", "- **Deviations:**"] + [f"  - {d}" for d in notes["deviations"]]
    L += [f"- **Amendment:** `docs/amendment4.md`, SHA-256 `{notes['amendment_sha256']}`, written {notes['amendment_time']}; unchanged since: {notes['amendment_unchanged']}.",
          "- **Files created:**"] + [f"  - `{f}`" for f in notes["files"]]
    L += ["", "## 8. Caveats", "",
          "- One model (Qwen2.5-7B-Instruct), one GPU type.",
          "- 5 draws per source: the 95th percentile of 20 pair values is close to their maximum, and the draws are not a random sample of all reasonable prompts or exemplar sets. The template family (framing rewordings) is a small, hand-written subset of possible prompts.",
          "- Few-shot draws differ in prompt length; that is part of the noise source.",
          "- Draws are fixed, so bootstrap CIs cover item sampling only, not which templates or exemplars were drawn.",
          "- Reused cells (T0, T1, F1, F2) come from the main study and Amendment 3 on the same machine and settings; the driver-state check showed bit-identical reproduction.",
          "- Exploratory, after the Amendment 3 results were known.", ""]
    Path(a.out).write_text("\n".join(L) + "\n")
    print(Path(a.out).read_text())


if __name__ == "__main__":
    main()
