"""Write results/amend5_report.md (Llama replication + cross-model section) from the analysis, checks and verification JSON.

    python analysis/amend5_report.py --llama DIR5/amend5_analysis.json --qwen DIR4/amend4_analysis.json \\
        --llama_checks DIR5/checks_llama.json --qwen_checks DIR4/checks_qwen.json --verify DIR5/amend5_verify.json \\
        --notes results/amend5_notes.json --out results/amend5_report.md
"""
import argparse
import json
from pathlib import Path

import numpy as np

TASKS = ("arc_easy", "boolq", "piqa", "openbookqa", "hellaswag")
METHODS = ("gptq", "awq", "bnb4")
R = Path("/var/tmp/smv5809/qnf/results")
UNITS = {"qwen": R / "eval_quant/_prereg/units_qwen.json", "llama": R / "eval_quant_llama/_prereg/units_llama.json"}


def pct(x, d=2):
    return f"{100 * x:.{d}f}%"


def floor(fam):
    u = json.loads(UNITS[fam].read_text())["tasks"]
    return {t: u[t]["modes"]["token"]["floors"]["allflips"] for t in TASKS}


def cell(ch, t, s, m, kind="flips"):
    return ch["tasks"][t]["cells"][f"full|{s}|{m}|{kind}"]


def headline(an, ch):
    comp = [v for t in TASKS for m in METHODS for s in "AB" for v in an[t]["token"]["cells"][f"{s}|{m}"]["comp_per_draw"].values()]
    meds = [cell(ch, t, s, m)["comp_median"]["est"] for t in TASKS for m in METHODS for s in "AB"]
    out = {"comp_min": min(comp), "comp_max": max(comp), "comp_median": float(np.median(meds))}
    for s in "AB":
        cs = [cell(ch, t, s, m) for t in TASKS for m in METHODS]
        out[s] = {"noise_median": float(np.median([c["noise_median"]["est"] for c in cs])), "noise_max": float(np.median([c["noise_max"]["est"] for c in cs])),
                  "below": sum(c["comp_median"]["est"] < c["noise_median"]["est"] for c in cs), "beyond": sum(c["verdict"] == "BEYOND NOISE" for c in cs),
                  "within": sum(c["verdict"] == "WITHIN NOISE" for c in cs), "equiv": sum(c["equivalent"] for c in cs)}
    pdir = ch["pooled_direction"]
    out["dacc"] = pdir["correct"]
    out["sig"] = sum(ch["tasks"][t]["direction"][m]["correct"]["p_signflip_holm"] < 0.05 and ch["tasks"][t]["direction"][m]["correct"]["est"] < 0 for t in TASKS for m in METHODS)
    out["neg"] = sum(ch["tasks"][t]["direction"][m]["correct"]["est"] < 0 for t in TASKS for m in METHODS)
    out["ref_abs"] = float(np.mean([ch["tasks"][t]["base_ref"]["abs_correct"]["est"] for t in TASKS]))
    out["ref_signed"] = float(np.mean([ch["tasks"][t]["base_ref"]["signed_correct"]["est"] for t in TASKS]))
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("llama", "qwen", "llama_checks", "qwen_checks", "verify", "notes", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    L5, Q4, CL, CQ, V, N = (json.loads(Path(getattr(a, k)).read_text()) for k in ("llama", "qwen", "llama_checks", "qwen_checks", "verify", "notes"))
    hl, hq = headline(L5, CL), headline(Q4, CQ)
    fl, fq = floor("llama"), floor("qwen")
    out = ["# Amendment 5 results: Llama-3.1-8B-Instruct replication of Amendment 4 (EXPLORATORY)", "",
           f"Pre-specified in `docs/amendment5.md` (SHA-256 `{N['amendment_sha256']}`, written {N['amendment_time']}; unchanged since: {N['amendment_unchanged']}), "
           "after the Qwen results were known. Token-mean scoring (primary). Noise floors are given as the median and the **maximum** of the 20 same-variant draw pairs. "
           "The pre-registered verdict uses the 95th percentile as written in Amendment 4. Exploratory: no confirmatory decision depends on it.", "",
           "## 1. Summary (Llama)", "",
           f"Compression flips {pct(hl['comp_min'])}–{pct(hl['comp_max'])} of answers across draws (median of the per-cell medians {pct(hl['comp_median'])}). "
           f"The hardware (registered numeric) floor is {pct(min(fl.values()))}–{pct(max(fl.values()))} by benchmark. "
           f"Prompt-template noise: median {pct(hl['A']['noise_median'])}, maximum {pct(hl['A']['noise_max'])} (medians over 15 cells). "
           f"Few-shot noise: median {pct(hl['B']['noise_median'])}, maximum {pct(hl['B']['noise_max'])}. "
           f"Compression flips fewer answers than the median template switch in **{hl['A']['below']}/15** cells and than the median exemplar switch in **{hl['B']['below']}/15**. "
           f"Verdicts as written: beyond template noise in {hl['A']['beyond']}/15 and beyond few-shot noise in {hl['B']['beyond']}/15. "
           f"Equivalent to noise: {hl['A']['equiv']}/15 (templates), {hl['B']['equiv']}/15 (few-shot). "
           f"Compression changes accuracy by {100 * hl['dacc']['est']:+.2f} pp [{100 * hl['dacc']['lo']:+.2f}, {100 * hl['dacc']['hi']:+.2f}] pooled "
           f"(negative in {hl['neg']}/15 cells, significant after Holm in {hl['sig']}/15). Base-model draw-to-draw changes average {100 * hl['ref_signed']:+.2f} pp signed and {100 * hl['ref_abs']:.2f} pp in size.", "",
           "## 2. Main table (Llama, token-mean)", "",
           "| Benchmark | Method | Compression, templates [95% CI] | Compression, few-shot [95% CI] | Hardware floor (registered, AllFlips P95) | Template noise median / max | Few-shot noise median / max | Verdict A (p_Holm) | Verdict B (p_Holm) | Equivalent A / B |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for t in TASKS:
        for m in METHODS:
            ca, cb = cell(CL, t, "A", m), cell(CL, t, "B", m)
            ci = lambda c: f"{pct(c['comp_median']['est'])} [{pct(c['comp_median']['lo'])}, {pct(c['comp_median']['hi'])}]"  # noqa: E731
            out.append(f"| {t} | {m} | {ci(ca)} | {ci(cb)} | {pct(fl[t], 3)} | {pct(ca['noise_median']['est'])} / {pct(ca['noise_max']['est'])} | "
                       f"{pct(cb['noise_median']['est'])} / {pct(cb['noise_max']['est'])} | {ca['verdict']} ({ca['p_holm']:.3g}) | {cb['verdict']} ({cb['p_holm']:.3g}) | "
                       f"{'yes' if ca['equivalent'] else 'no'} / {'yes' if cb['equivalent'] else 'no'} |")
    out += ["", "Leave-one-out verdicts, AllFlips, the verdict audit, per-draw accuracy and the full direction table are in `results/amend5_checks.md` (same structure as `results/amend4_checks.md`).", "",
            "## 3. Secondary (Llama; descriptive; median over 5 draws, 95% bootstrap CIs)", "",
            "| Benchmark | Method | Source | Δ accuracy [CI] | Base accuracy spread | Δ Brier [CI] | Δ NLL [CI] |", "|---|---|---|---|---|---|---|"]
    for t in TASKS:
        for m in METHODS:
            for s in "AB":
                x = L5[t]["token"]["cells"][f"{s}|{m}"]
                out.append(f"| {t} | {m} | {s} | {100 * x['dacc_median']['est']:+.2f} pp [{100 * x['dacc_median']['lo']:+.2f}, {100 * x['dacc_median']['hi']:+.2f}] | "
                           f"{100 * x['base_acc_range']['est']:.2f} pp | {x['dbrier_median']['est']:+.4f} [{x['dbrier_median']['lo']:+.4f}, {x['dbrier_median']['hi']:+.4f}] | "
                           f"{x['dnll_median']['est']:+.4f} [{x['dnll_median']['lo']:+.4f}, {x['dnll_median']['hi']:+.4f}] |")
    out += ["", "## 4. Direction (Llama; Δ quant − base averaged over 10 draws; exact sign-flip test; Holm over 15 cells)", "",
            "| Benchmark | Method | Δ accuracy [95% CI] | p (Holm) | Δ Brier [95% CI] | Δ NLL [95% CI] |", "|---|---|---|---|---|---|"]
    for t in TASKS:
        for m in METHODS:
            d = CL["tasks"][t]["direction"][m]
            out.append(f"| {t} | {m} | {100 * d['correct']['est']:+.2f} pp [{100 * d['correct']['lo']:+.2f}, {100 * d['correct']['hi']:+.2f}] | {d['correct']['p_signflip_holm']:.3g} | "
                       f"{d['brier']['est']:+.4f} [{d['brier']['lo']:+.4f}, {d['brier']['hi']:+.4f}] | {d['nll']['est']:+.4f} [{d['nll']['lo']:+.4f}, {d['nll']['hi']:+.4f}] |")
    # cross-model
    out += ["", "## 5. Cross-model: Qwen2.5-7B-Instruct vs Llama-3.1-8B-Instruct (descriptive only; nothing tested)", "",
            "| Benchmark | Method | Compression median, templates (Q / L) | Template noise median / max (Q / L) | Compression median, few-shot (Q / L) | Few-shot noise median / max (Q / L) | Verdict A (Q / L) | Verdict B (Q / L) | Δ accuracy (Q / L) |",
            "|---|---|---|---|---|---|---|---|---|"]
    short = {"BEYOND NOISE": "beyond", "WITHIN NOISE": "within", "INCONCLUSIVE": "inconcl."}
    for t in TASKS:
        for m in METHODS:
            qa, la, qb, lb = cell(CQ, t, "A", m), cell(CL, t, "A", m), cell(CQ, t, "B", m), cell(CL, t, "B", m)
            dq, dl = CQ["tasks"][t]["direction"][m]["correct"]["est"], CL["tasks"][t]["direction"][m]["correct"]["est"]
            out.append(f"| {t} | {m} | {pct(qa['comp_median']['est'])} / {pct(la['comp_median']['est'])} | Q {pct(qa['noise_median']['est'])}/{pct(qa['noise_max']['est'])}, L {pct(la['noise_median']['est'])}/{pct(la['noise_max']['est'])} | "
                       f"{pct(qb['comp_median']['est'])} / {pct(lb['comp_median']['est'])} | Q {pct(qb['noise_median']['est'])}/{pct(qb['noise_max']['est'])}, L {pct(lb['noise_median']['est'])}/{pct(lb['noise_max']['est'])} | "
                       f"{short[qa['verdict']]} / {short[la['verdict']]} | {short[qb['verdict']]} / {short[lb['verdict']]} | {100 * dq:+.2f} / {100 * dl:+.2f} pp |")
    out += ["", "| Summary | Qwen | Llama |", "|---|---|---|",
            f"| Compression median flip (median over cells) | {pct(hq['comp_median'])} | {pct(hl['comp_median'])} |",
            f"| Template noise, median / max (median over cells) | {pct(hq['A']['noise_median'])} / {pct(hq['A']['noise_max'])} | {pct(hl['A']['noise_median'])} / {pct(hl['A']['noise_max'])} |",
            f"| Few-shot noise, median / max | {pct(hq['B']['noise_median'])} / {pct(hq['B']['noise_max'])} | {pct(hl['B']['noise_median'])} / {pct(hl['B']['noise_max'])} |",
            f"| Compression < median template switch (of 15) | {hq['A']['below']} | {hl['A']['below']} |",
            f"| Compression < median exemplar switch (of 15) | {hq['B']['below']} | {hl['B']['below']} |",
            f"| Verdict beyond template / few-shot noise (of 15) | {hq['A']['beyond']} / {hq['B']['beyond']} | {hl['A']['beyond']} / {hl['B']['beyond']} |",
            f"| Equivalent to noise, templates / few-shot (of 15) | {hq['A']['equiv']} / {hq['B']['equiv']} | {hl['A']['equiv']} / {hl['B']['equiv']} |",
            f"| Δ accuracy pooled [95% CI] | {100 * hq['dacc']['est']:+.2f} pp [{100 * hq['dacc']['lo']:+.2f}, {100 * hq['dacc']['hi']:+.2f}] | {100 * hl['dacc']['est']:+.2f} pp [{100 * hl['dacc']['lo']:+.2f}, {100 * hl['dacc']['hi']:+.2f}] |",
            f"| Cells with negative Δ accuracy / significant after Holm (of 15) | {hq['neg']} / {hq['sig']} | {hl['neg']} / {hl['sig']} |",
            f"| Hardware floor (registered, by benchmark) | {pct(min(fq.values()))}–{pct(max(fq.values()))} | {pct(min(fl.values()))}–{pct(max(fl.values()))} |", ""]
    out += [f"**Does the headline replicate?** Compression flips {pct(hl['comp_median'])} of answers on Llama vs {pct(hq['comp_median'])} on Qwen (median over cells). "
            f"That is fewer than a typical template switch in {hl['A']['below']}/15 cells on Llama ({hq['A']['below']}/15 on Qwen), and fewer than a typical exemplar switch in {hl['B']['below']}/15 ({hq['B']['below']}/15 on Qwen). "
            f"Compression changes accuracy by {100 * hl['dacc']['est']:+.2f} pp on Llama ({100 * hq['dacc']['est']:+.2f} pp on Qwen), negative in {hl['neg']}/15 cells ({hq['neg']}/15). "
            "Cross-model differences are descriptive only.", ""]
    # verification and admin
    out += ["## 6. Verification", ""] + [f"- {r['task']} {r['method']} source {r['source']} draw {r['draw']} ({r['mode']}): recomputed {pct(r['recomputed'], 3)}, analysis {pct(r['analysis'], 3)}: {'match' if r['match'] else '**MISMATCH**'}" for r in V["flip_recompute"]]
    out += ["- Item pairing: " + "; ".join(f"{t} {v['n_runs']} runs × {v['n_items']} items, identical ids {v['all_identical']}" for t, v in V["alignment"].items()),
            "- Exemplar ids in the Llama runs equal Qwen's draws: " + ", ".join(f"{t} {v['equal_to_qwen']}" for t, v in V["exemplars"].items()),
            f"- Checksums: {V['checksums']['n_files']} earlier pre-registration / amendment / frozen files recomputed; changed: {V['checksums']['changed'] or 'none'}.", "",
            "## 7. Failures, deviations, GPU time, files", "",
            f"- **Failures:** {N['failures']}", f"- **Half-batch fallbacks:** {N['fallbacks']}", f"- **GPU time:** {N['gpu_hours']}", "- **Deviations:**"] + [f"  - {d}" for d in N["deviations"]] + \
           ["- **Files created:**"] + [f"  - `{f}`" for f in N["files"]] + [f"- **Leftover tmux sessions:** {N['tmux']}", "",
            "## 8. Caveats", "",
            "- Two models, one GPU type. Five draws per noise source: the maximum of 20 pairs is a crude upper edge, and the draws are a hand-written family, not a sample of all reasonable prompts.",
            "- Bootstrap CIs cover item sampling only, not which templates or exemplars were drawn.",
            "- Exploratory, written after the Qwen results were known; same design, code and draws.",
            "- The registered hardware floor pools Llama base sdpa and eager attention cells, as registered; Qwen's pools sdpa only.", ""]
    Path(a.out).write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
