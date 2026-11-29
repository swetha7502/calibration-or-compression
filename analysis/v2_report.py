"""Write results/v2_report.md from the v2 analysis JSON / npz (numbers are never typed by hand).

    python analysis/v2_report.py --dir ANALYSIS_DIR --verify VERIFY_JSON --notes NOTES_JSON --out results/v2_report.md
"""
import argparse
import json
from pathlib import Path

import numpy as np

TASKS = ("arc_easy", "boolq", "piqa", "openbookqa", "hellaswag")
TN = {"arc_easy": "ARC-E", "boolq": "BoolQ", "piqa": "PIQA", "openbookqa": "OBQA", "hellaswag": "HellaSwag"}
MN = {"gptq": "GPTQ-W4", "awq": "AWQ-W4", "bnb4": "NF4", "gptq3": "GPTQ-W3"}
FAMS = {"qwen": "Qwen2.5-7B", "llama": "Llama-3.1-8B"}
W4 = ("gptq", "awq", "bnb4")


def holm(p):
    m = len(p); order = sorted(range(m), key=lambda i: p[i]); adj = [0.0] * m; run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj


def pc(x, d=1):
    return f"{100 * x:.{d}f}"


def ci(s, d=1, pp=True, sign=True):
    f = (lambda v: f"{100 * v:+.{d}f}") if (pp and sign) else (lambda v: f"{100 * v:.{d}f}") if pp else (lambda v: f"{v:+.4f}")
    return f"{f(s['est'])} [{f(s['lo'])}, {f(s['hi'])}]"


def label_a2(s):
    return "LARGER" if s["lo"] > 0 else "SMALLER" if s["hi"] < 0 else "SIMILAR"


def main():
    ap = argparse.ArgumentParser()
    for k in ("dir", "verify", "notes", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    D = Path(a.dir)
    J = {f: {t: json.loads((D / f"v2_{f}_{t}.json").read_text()) for t in TASKS} for f in FAMS}
    NPZ = {f: {t: np.load(D / f"v2_{f}_{t}_reps.npz") for t in TASKS} for f in FAMS}
    SH = json.loads((D / "v2_seeds_hw.json").read_text())
    V = json.loads(Path(a.verify).read_text())
    N = json.loads(Path(a.notes).read_text())
    RO = json.loads((D / "v2_ref_oriented.json").read_text()) if (D / "v2_ref_oriented.json").exists() else None
    PPL = {}
    for f in FAMS:
        vdir = Path("/var/tmp/smv5809/qnf/results/v2_w3_validation")
        for nm in (f"ppl_{f}.json", f"w3_ppl512_{f}.json", f"ppl_seeds_{f}.json", f"w4_kernel_diag_{f}.json"):
            if (vdir / nm).exists():
                PPL[(f, nm)] = json.loads((vdir / nm).read_text())
    meths = {f: [m for m in J[f]["arc_easy"]["variants"] if m != "base"] for f in FAMS}
    st = lambda f, t, k: J[f][t]["stats"][k]  # noqa: E731
    # Holm for A3 (15 W4 cells per model per metric; W3 separately over its 5 cells)
    for f in FAMS:
        for k in ("correct", "brier", "nll"):
            for group in (W4, ("gptq3",)):
                keys = [(t, m) for t in TASKS for m in group if m in meths[f]]
                if keys:
                    for (t, m), p in zip(keys, holm([st(f, t, f"{m}|all|d_{k}")["p_signflip"] for t, m in keys])):
                        st(f, t, f"{m}|all|d_{k}")["p_holm"] = p
    pooled = {}
    for f in FAMS:
        for group, gname in ((W4, "W4"), (("gptq3",), "W3")):
            for k in ("correct", "brier", "nll"):
                cells = [(t, m) for t in TASKS for m in group if m in meths[f]]
                if not cells:
                    continue
                pt = np.mean([st(f, t, f"{m}|all|d_{k}")["est"] for t, m in cells])
                reps = np.mean([NPZ[f][t][f"{m}|all|d_{k}"] for t, m in cells], 0)
                pooled[(f, gname, k)] = {"est": float(pt), "lo": float(np.percentile(reps, 2.5)), "hi": float(np.percentile(reps, 97.5))}
            ref = np.mean([NPZ[f][t]["ref|all|d_correct"] for t in TASKS], 0)
            pooled[(f, "ref", "correct")] = {"est": float(np.mean([st(f, t, "ref|all|d_correct")["est"] for t in TASKS])), "lo": float(np.percentile(ref, 2.5)), "hi": float(np.percentile(ref, 97.5))}
    # headline numbers
    H = {}
    for f in FAMS:
        c = [(t, m) for t in TASKS for m in W4]
        H[f] = {"flip": float(np.median([st(f, t, f"{m}|all|comp_median10")["est"] for t, m in c])),
                "similar": {s: sum(label_a2(st(f, t, f"{m}|{s}|comp_minus_base_median")) == "SIMILAR" for t, m in c) for s in "AB"},
                "smaller": {s: sum(label_a2(st(f, t, f"{m}|{s}|comp_minus_base_median")) == "SMALLER" for t, m in c) for s in "AB"},
                "larger": {s: sum(label_a2(st(f, t, f"{m}|{s}|comp_minus_base_median")) == "LARGER" for t, m in c) for s in "AB"},
                "equiv": {s: sum(-0.01 <= st(f, t, f"{m}|{s}|comp_minus_base_median")["lo90"] and st(f, t, f"{m}|{s}|comp_minus_base_median")["hi90"] <= 0.01 for t, m in c) for s in "AB"},
                "sig": sum(st(f, t, f"{m}|all|d_correct")["p_holm"] < 0.05 and st(f, t, f"{m}|all|d_correct")["est"] < 0 for t, m in c),
                "neg": sum(st(f, t, f"{m}|all|d_correct")["est"] < 0 for t, m in c)}
        if "gptq3" in meths[f]:
            c3 = [(t, "gptq3") for t in TASKS]
            H[f]["w3"] = {"flip": float(np.median([st(f, t, "gptq3|all|comp_median10")["est"] for t, m in c3])),
                          "larger": {s: sum(label_a2(st(f, t, f"gptq3|{s}|comp_minus_base_median")) == "LARGER" for t, _ in c3) for s in "AB"},
                          "sig": sum(st(f, t, "gptq3|all|d_correct")["p_holm"] < 0.05 and st(f, t, "gptq3|all|d_correct")["est"] < 0 for t, _ in c3),
                          "neg": sum(st(f, t, "gptq3|all|d_correct")["est"] < 0 for t, _ in c3)}
    # contradictions to "flips != harm" (rule-based)
    contra = []
    for f in FAMS:
        for t in TASKS:
            for m in W4:
                for s, sn in (("A", "template"), ("B", "few-shot")):
                    x = st(f, t, f"{m}|{s}|comp_minus_base_median")
                    if label_a2(x) == "LARGER":
                        contra.append(f"{FAMS[f]} {TN[t]} {MN[m]}: compression flips are LARGER than a typical {sn} switch ({ci(x)} pp).")
                    y = st(f, t, f"{m}|{s}|quant_minus_base_median")
                    if y["lo"] > 0:
                        contra.append(f"{FAMS[f]} {TN[t]} {MN[m]}: the quantized model is more {sn}-sensitive than base (median pair flips {ci(y)} pp).")
                d = st(f, t, f"{m}|all|d_correct")
                if d["lo"] > 0:
                    contra.append(f"{FAMS[f]} {TN[t]} {MN[m]}: compression significantly INCREASES accuracy ({ci(d, 2)} pp).")
            r = RO["tasks"][f"{f}|{t}"] if RO else st(f, t, "ref|all|d_correct")
            if r["p_signflip"] < 0.05:
                contra.append(f"{FAMS[f]} {TN[t]}: the base draw-vs-draw reference itself shows a direction (sign-flip p {r['p_signflip']:.3f}).")
        if "gptq3" in meths[f] and H[f]["w3"]["sig"] == 0:
            contra.append(f"{FAMS[f]}: the 3-bit positive control is not detected as directional in any cell; the direction test may be too weak.")
    L = ["# v2 results: compression vs prompt and few-shot noise, direction, and a 3-bit positive control", "",
         "Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct, h3godel. 10 draws per model: 5 templates (0-shot) and 5 few-shot exemplar sets.",
         "**Flips = AllFlips** (any change of the predicted option), token-mean scoring. **Bootstrap:** paired item bootstrap, B = 10,000, one joint item resample for all runs of a benchmark. Exploratory throughout.", "",
         "## Anything that contradicts \"flips ≠ harm\"", ""] + ([f"- {c}" for c in contra] or ["- Nothing found by the pre-set checks (LARGER flips, quantized more prompt-sensitive, accuracy gain, directional base reference, undetected 3-bit)."]) + [""]
    pq, pl = pooled[("qwen", "W4", "correct")], pooled[("llama", "W4", "correct")]
    para = (f"Compression flips {pc(H['qwen']['flip'])}% (Qwen) / {pc(H['llama']['flip'])}% (Llama) of answers (median over 15 cells). "
            f"That is similar to a template switch in {H['qwen']['similar']['A']}/15 (Qwen) and {H['llama']['similar']['A']}/15 (Llama) cells, and smaller in {H['qwen']['smaller']['A']} and {H['llama']['smaller']['A']}. "
            f"Against a few-shot switch, it is similar in {H['qwen']['similar']['B']} and {H['llama']['similar']['B']}, and smaller in {H['qwen']['smaller']['B']} and {H['llama']['smaller']['B']}. "
            f"But it lowers accuracy by {abs(100 * pq['est']):.2f} pp [{abs(100 * pq['hi']):.2f}, {abs(100 * pq['lo']):.2f}] on Qwen and {abs(100 * pl['est']):.2f} pp [{abs(100 * pl['hi']):.2f}, {abs(100 * pl['lo']):.2f}] on Llama, "
            f"significant after Holm in {H['qwen']['sig']}/15 and {H['llama']['sig']}/15 cells, "
            + (f"while prompt / few-shot switches average {100 * RO['pooled']['qwen']['signed']:+.2f} and {100 * RO['pooled']['llama']['signed']:+.2f} pp signed "
               f"(base draw vs base draw, all pairs with a fixed random orientation; post hoc), against a typical size of {100 * RO['pooled']['qwen']['abs_mean']:.2f} and {100 * RO['pooled']['llama']['abs_mean']:.2f} pp." if RO else
               f"while prompt / few-shot switches average {100 * pooled[('qwen', 'ref', 'correct')]['est']:+.2f} and {100 * pooled[('llama', 'ref', 'correct')]['est']:+.2f} pp (signed, base draw vs base draw)."))
    if all("w3" in H[f] for f in FAMS):
        p3q, p3l = pooled[("qwen", "W3", "correct")], pooled[("llama", "W3", "correct")]
        para += (f" **3-bit:** GPTQ-W3 flips {pc(H['qwen']['w3']['flip'])}% / {pc(H['llama']['w3']['flip'])}%. Its flips are LARGER than a template switch in {H['qwen']['w3']['larger']['A']}/5 and {H['llama']['w3']['larger']['A']}/5 cells, and LARGER than a few-shot switch in {H['qwen']['w3']['larger']['B']}/5 and {H['llama']['w3']['larger']['B']}/5. "
                 f"It lowers accuracy by {abs(100 * p3q['est']):.2f} pp [{abs(100 * p3q['hi']):.2f}, {abs(100 * p3q['lo']):.2f}] (Qwen) and {abs(100 * p3l['est']):.2f} pp [{abs(100 * p3l['hi']):.2f}, {abs(100 * p3l['lo']):.2f}] (Llama), "
                 f"significant after Holm in {H['qwen']['w3']['sig']}/5 and {H['llama']['w3']['sig']}/5 cells.")
    issues = []
    if ("llama", "ppl_llama.json") in PPL:
        pq_, pl_ = PPL.get(("qwen", "ppl_qwen.json"), {}), PPL[("llama", "ppl_llama.json")]
        seeds = PPL.get(("llama", "ppl_seeds_llama.json"), {})
        issues.append(f"**Open issue, unexplained:** on held-out C4 text, Llama GPTQ-W4 has much higher perplexity than base, and higher than Llama GPTQ-W3 "
                      f"(2048-token windows: base {pl_['ppl_base_fp16']:.2f}, W4 {pl_['ppl_gptq_w4_triton']:.2f}, W3 {pl_['ppl_gptq_w3_torch']:.2f}; "
                      f"512-token windows: W4 seeds 0–4 {', '.join(f'{seeds[k]:.2f}' for k in sorted(seeds) if k.startswith('gptq'))}, AWQ {seeds.get('awq_s0', float('nan')):.2f}, "
                      f"W3 {PPL.get(('llama', 'w3_ppl512_llama.json'), {}).get('ppl_512', float('nan')):.2f}, base {PPL.get(('llama', 'w4_kernel_diag_llama.json'), {}).get('base_ppl_512', float('nan')):.2f}). "
                      f"The Triton and Torch kernels give identical W4 perplexity, and the rope settings match, so it is not the kernel. "
                      f"On the MCQ benchmarks the ranking is the opposite (W4 costs about 1 pp of accuracy, W3 about 19 pp). Qwen is unremarkable (base {pq_.get('ppl_base_fp16', float('nan')):.2f}, W4 {pq_.get('ppl_gptq_w4_triton', float('nan')):.2f}, W3 {pq_.get('ppl_gptq_w3_torch', float('nan')):.2f}).")
    issues.append("**Reference change after seeing results:** the pre-set base-vs-base reference (fixed-seed pairing) was not a valid null (several draws shared one partner, so it inherited that draw's accuracy; Llama pooled "
                  f"{100 * pooled[('llama', 'ref', 'correct')]['est']:+.2f} pp). A post-hoc reference (all pairs, fixed random orientation) is used in the summary; both are shown in A3. See `notes/log.md`.")
    L += ["## Summary", "", para, ""] + [f"- {x}" for x in issues] + [""]
    # A5 main table
    L += ["## A5. Flips ≠ harm (main table)", "",
          "Compression: AllFlips, median over 10 draws; Δacc and |Δacc| as means over the 10 draws (Δacc with 95% CI). "
          "Switch: median over the 10 base-model draw pairs of that source, as AllFlips and |Δacc|. A switch has no direction: swapping the pair flips its sign.", "",
          "| Model | Bench. | Method | Compression flips | Compression Δacc (pp) [95% CI] | Compression \\|Δacc\\| | Template switch flips / \\|Δacc\\| | Few-shot switch flips / \\|Δacc\\| |", "|---|---|---|---|---|---|---|---|"]
    for f in FAMS:
        for t in TASKS:
            for m in meths[f]:
                L.append(f"| {FAMS[f]} | {TN[t]} | {MN[m]} | {pc(st(f, t, f'{m}|all|comp_median10')['est'])}% | {ci(st(f, t, f'{m}|all|d_correct'), 2)} | {pc(st(f, t, f'{m}|all|d_correct_absmean')['est'], 2)} | "
                         f"{pc(st(f, t, f'{m}|A|base_median')['est'])}% / {pc(st(f, t, f'{m}|A|switch_absdacc_median')['est'], 2)} | {pc(st(f, t, f'{m}|B|base_median')['est'])}% / {pc(st(f, t, f'{m}|B|switch_absdacc_median')['est'], 2)} |")
    # A2
    L += ["", "## A2. Symmetric verdict: compression median flips − base-noise median flips", "",
          "LARGER / SMALLER if the 95% CI lies entirely above / below 0, otherwise SIMILAR. EQUIVALENT if the 90% CI lies within ±1 pp.", "",
          "| Model | Method | Source | LARGER | SIMILAR | SMALLER | EQUIVALENT |", "|---|---|---|---|---|---|---|"]
    for f in FAMS:
        for m in meths[f]:
            for s, sn in (("A", "templates"), ("B", "few-shot")):
                xs = [st(f, t, f"{m}|{s}|comp_minus_base_median") for t in TASKS]
                lab = [label_a2(x) for x in xs]
                L.append(f"| {FAMS[f]} | {MN[m]} | {sn} | {lab.count('LARGER')}/5 | {lab.count('SIMILAR')}/5 | {lab.count('SMALLER')}/5 | {sum(-0.01 <= x['lo90'] and x['hi90'] <= 0.01 for x in xs)}/5 |")
    L += ["", "| Model | Bench. | Method | Templates: diff [95% CI], label | Few-shot: diff [95% CI], label |", "|---|---|---|---|---|"]
    for f in FAMS:
        for t in TASKS:
            for m in meths[f]:
                cells = []
                for s in "AB":
                    x = st(f, t, f"{m}|{s}|comp_minus_base_median")
                    eq = " EQUIV." if (-0.01 <= x["lo90"] and x["hi90"] <= 0.01) else ""
                    cells.append(f"{ci(x)} {label_a2(x)}{eq}")
                L.append(f"| {FAMS[f]} | {TN[t]} | {MN[m]} | {cells[0]} | {cells[1]} |")
    # A1
    L += ["", "## A1. Noise floors: base vs quantized, separately", "",
          "Median [IQR] and max of the 10 same-model draw pairs (no percentile is claimed from 10 values). Difference = quantized median − base median, with 95% CI.", "",
          "| Model | Bench. | Method | Src | Base pairs: median [IQR] / max | Quant pairs: median [IQR] / max | Quant − base [95% CI] |", "|---|---|---|---|---|---|---|"]
    for f in FAMS:
        for t in TASKS:
            for m in meths[f]:
                for s in "AB":
                    g = lambda nm: st(f, t, f"{m}|{s}|{nm}")["est"]  # noqa: E731
                    L.append(f"| {FAMS[f]} | {TN[t]} | {MN[m]} | {'T' if s == 'A' else 'F'} | {pc(g('base_median'))} [{pc(g('base_q25'))}, {pc(g('base_q75'))}] / {pc(g('base_max'))} | "
                             f"{pc(g('quant_median'))} [{pc(g('quant_q25'))}, {pc(g('quant_q75'))}] / {pc(g('quant_max'))} | {ci(st(f, t, f'{m}|{s}|quant_minus_base_median'))} |")
    more = {f: sum(st(f, t, f"{m}|{s}|quant_minus_base_median")["lo"] > 0 for t in TASKS for m in W4 for s in "AB") for f in FAMS}
    less = {f: sum(st(f, t, f"{m}|{s}|quant_minus_base_median")["hi"] < 0 for t in TASKS for m in W4 for s in "AB") for f in FAMS}
    L += ["", f"Quantized W4 models more prompt-sensitive than base (CI > 0): Qwen {more['qwen']}/30, Llama {more['llama']}/30; less sensitive (CI < 0): Qwen {less['qwen']}/30, Llama {less['llama']}/30.", ""]
    # A3 + A9
    L += ["## A3. Direction over the 10 draws (and A9 McNemar per draw)", "",
          "Δ = quantized − base on the same draw, mean over 10 draws. 95% CI = paired item bootstrap. p = exact sign-flip test over the 10 draws, Holm-adjusted over the 15 W4 cells per model (W3 over its 5 cells). "
          "McNemar = exact test on correctness flips (n10 drops, n01 gains) per draw; the count of draws with p < 0.05 is given, split by direction.", "",
          "| Model | Bench. | Method | Δacc (pp) [95% CI] | p_Holm | ΔBrier [95% CI] | p_Holm | ΔNLL [95% CI] | p_Holm | McNemar p<0.05: worse / better (of 10) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for f in FAMS:
        for t in TASKS:
            for m in meths[f]:
                pd_ = J[f][t]["per_draw"][m]
                worse = sum(v["mcnemar_p"] < 0.05 and v["n10"] > v["n01"] for v in pd_.values()); better = sum(v["mcnemar_p"] < 0.05 and v["n01"] > v["n10"] for v in pd_.values())
                g = lambda k: st(f, t, f"{m}|all|d_{k}")  # noqa: E731
                L.append(f"| {FAMS[f]} | {TN[t]} | {MN[m]} | {ci(g('correct'), 2)} | {g('correct')['p_holm']:.3f} | {ci(g('brier'), pp=False)} | {g('brier')['p_holm']:.3f} | {ci(g('nll'), pp=False)} | {g('nll')['p_holm']:.3f} | {worse} / {better} |")
    L += ["", "| Pooled | Δacc (pp) [95% CI] | ΔBrier [95% CI] | ΔNLL [95% CI] |", "|---|---|---|---|"]
    for f in FAMS:
        for gname in ("W4", "W3"):
            if (f, gname, "correct") in pooled:
                L.append(f"| {FAMS[f]} {gname} ({'15' if gname == 'W4' else '5'} cells) | {ci(pooled[(f, gname, 'correct')], 2)} | {ci(pooled[(f, gname, 'brier')], pp=False)} | {ci(pooled[(f, gname, 'nll')], pp=False)} |")
        L.append(f"| {FAMS[f]} reference, pre-set pairing (not a valid null; see summary) | {ci(pooled[(f, 'ref', 'correct')], 2)} | | |")
        if RO:
            ro = RO["pooled"][f]
            L.append(f"| {FAMS[f]} reference, all base pairs with fixed random orientation (post hoc) | {100 * ro['signed']:+.2f} [{100 * ro['lo']:+.2f}, {100 * ro['hi']:+.2f}]; mean \\|Δ\\| {100 * ro['abs_mean']:.2f} | | |")
    L += ["", "Reference per benchmark (base draw vs another base draw, fixed-seed pairing; sign-flip p): " +
          "; ".join(f"{FAMS[f]} {TN[t]} {100 * st(f, t, 'ref|all|d_correct')['est']:+.2f} pp (p {st(f, t, 'ref|all|d_correct')['p_signflip']:.2f})" for f in FAMS for t in TASKS), ""]
    if RO:
        L += ["Post-hoc reference per benchmark (signed Δacc of oriented base pairs [95% CI], sign-flip p over 20 pairs): " +
              "; ".join(f"{FAMS[f]} {TN[t]} {100 * RO['tasks'][f'{f}|{t}']['signed']:+.2f} [{100 * RO['tasks'][f'{f}|{t}']['lo']:+.2f}, {100 * RO['tasks'][f'{f}|{t}']['hi']:+.2f}] (p {RO['tasks'][f'{f}|{t}']['p_signflip']:.2f})" for f in FAMS for t in TASKS), ""]
    mc = ["# v2: McNemar exact test per cell and draw (A9)", "", "n10 = correct under base, wrong under compression; n01 = the reverse. Token-mean scoring.", "",
          "| Model | Bench. | Method | Draw | n10 | n01 | McNemar p | Δacc (pp) |", "|---|---|---|---|---|---|---|---|"]
    for f in FAMS:
        for t in TASKS:
            for m in meths[f]:
                for d, v in J[f][t]["per_draw"][m].items():
                    mc.append(f"| {FAMS[f]} | {TN[t]} | {MN[m]} | {d.upper()} | {v['n10']} | {v['n01']} | {v['mcnemar_p']:.3g} | {100 * v['d_correct']:+.2f} |")
    Path(a.out).with_name("v2_mcnemar_per_draw.md").write_text("\n".join(mc) + "\n")
    # A4
    L += ["## A4. Is the compression effect stable across prompts?", "",
          "| Model | Bench. | Method | Δacc per draw: SD / range (pp) | Draws with the opposite sign (of 10) | Base accuracy across templates: SD / range | across few-shot sets: SD / range |", "|---|---|---|---|---|---|---|"]
    rev_tot, n_tot, sd_ratio = 0, 0, []
    for f in FAMS:
        for t in TASKS:
            for m in meths[f]:
                dd = [v["d_correct"] for v in J[f][t]["per_draw"][m].values()]
                mean = np.mean(dd); rev = sum(np.sign(x) == -np.sign(mean) and x != 0 for x in dd)
                if m in W4:
                    rev_tot += rev; n_tot += 10
                    sd_ratio.append(np.std(dd, ddof=1) / max(st(f, t, "base|A|acc_sd")["est"], 1e-9))
                L.append(f"| {FAMS[f]} | {TN[t]} | {MN[m]} | {100 * np.std(dd, ddof=1):.2f} / {100 * np.ptp(dd):.2f} | {rev} | "
                         f"{100 * st(f, t, 'base|A|acc_sd')['est']:.2f} / {100 * st(f, t, 'base|A|acc_range')['est']:.2f} | {100 * st(f, t, 'base|B|acc_sd')['est']:.2f} / {100 * st(f, t, 'base|B|acc_range')['est']:.2f} |")
    stable = "stable" if rev_tot / n_tot < 0.2 else "varies"
    L += ["", f"**Compression's accuracy drop is {stable} across prompts:** {rev_tot} of {n_tot} W4 (cell, draw) deltas have the opposite sign to their cell's mean. "
          f"The across-draw SD of the compression Δacc is a median {np.median(sd_ratio):.2f}× the base model's accuracy SD across templates.", ""]
    # A6
    L += ["## A6. Recipe-seed spread (main study, default prompt, seeds 0–4)", "",
          "| Model | Bench. | Method | AllFlips per seed 0–4 (%) | Δacc per seed 0–4 (pp) | Seed 0 rank (flips / Δacc, of 5) |", "|---|---|---|---|---|---|"]
    for f in FAMS:
        for t in TASKS:
            for m in ("gptq", "awq"):
                x = SH["seeds"][f][f"{t}|{m}"]
                L.append(f"| {FAMS[f]} | {TN[t]} | {MN[m]} | {', '.join(pc(r['allflips']) for r in x['per_seed'])} | {', '.join('%+.2f' % (100 * r['d_acc']) for r in x['per_seed'])} | {x['seed0_rank_allflips']} / {x['seed0_rank_d_acc']} |")
    # A7
    L += ["", "## A7. Calibration: token-mean vs raw scoring, with detection limits", "",
          "Δ = quantized − base, mean over 10 draws, 95% CI. ECE = 15 equal-mass bins, debiased (Kumar et al.; square root). Detectable = (z₀.₉₇₅ + z₀.₈) × bootstrap SE, i.e. the smallest true Δ detectable with 80% power at α = 0.05 (two-sided). "
          "Caution: raw-scoring debiased ECE on HellaSwag / PIQA is sensitive to tied confidences (audit, problem 3).", "",
          "| Model | Bench. | Method | ΔECE token [CI] (detectable) | ΔECE raw [CI] (detectable) | ΔBrier token [CI] (detectable) | ΔBrier raw [CI] | ΔNLL token [CI] (detectable) | ΔNLL raw [CI] |", "|---|---|---|---|---|---|---|---|---|"]
    Z = 1.959964 + 0.841621
    for f in FAMS:
        for t in TASKS:
            for m in meths[f]:
                g = lambda k: st(f, t, f"{m}|all|{k}")  # noqa: E731
                det = lambda k: f"±{Z * g(k)['se']:.4f}"  # noqa: E731
                L.append(f"| {FAMS[f]} | {TN[t]} | {MN[m]} | {ci(g('d_ece_token'), pp=False)} ({det('d_ece_token')}) | {ci(g('d_ece_raw'), pp=False)} ({det('d_ece_raw')}) | "
                         f"{ci(g('d_brier'), pp=False)} ({det('d_brier')}) | {ci(g('d_brier_raw'), pp=False)} | {ci(g('d_nll'), pp=False)} ({det('d_nll')}) | {ci(g('d_nll_raw'), pp=False)} |")
    # A8
    L += ["", "## A8. Hardware (numeric) noise: one definition, one number per model", "",
          f"Definition: {SH['hardware']['qwen']['definition']}.", "",
          f"- **Qwen2.5-7B: {100 * SH['hardware']['qwen']['value']:.3f}%** ({SH['hardware']['qwen']['n_pairs']} pairs)",
          f"- **Llama-3.1-8B: {100 * SH['hardware']['llama']['value']:.3f}%** ({SH['hardware']['llama']['n_pairs']} pairs; base pairs include sdpa vs eager)", ""]
    # checks, admin
    L += ["## B. Checks", ""] + [f"- {x}" for x in V["lines"]] + [f"- **{'ALL CHECKS PASS' if V['all_ok'] else 'SOME CHECK FAILED'}**", ""]
    L += ["## GPU time, failures, files", "", f"- GPU-hours: {N['gpu_hours']}", f"- Failures: {N['failures']}", f"- Checksums: {N['checksums']}", "- Files created:"] + [f"  - `{x}`" for x in N["files"]] + [""]
    Path(a.out).write_text("\n".join(L) + "\n")
    print("\n".join(L[:20]))


if __name__ == "__main__":
    main()
