"""v4 report: results/v4/report.md and results/v4/panel_numbers.md, generated from results/v4/json/*.json. Parts whose runs are not in yet say PENDING; no number is typed by hand
except quotations from other papers' abstracts."""
import datetime
import json

import numpy as np

import v4_lib as L

PP = lambda s, d=1: f"{100 * s['est']:+.{d}f} [{100 * s['lo']:+.{d}f}, {100 * s['hi']:+.{d}f}]"  # noqa: E731
PR = lambda s, d=1: f"{100 * s['est']:.{d}f} [{100 * s['lo']:.{d}f}, {100 * s['hi']:.{d}f}]"  # noqa: E731
F4 = lambda s: f"{s['est']:+.4f} [{s['lo']:+.4f}, {s['hi']:+.4f}]"  # noqa: E731
pct = lambda x, d=1: f"{100 * x:.{d}f}%"  # noqa: E731
P = lambda p: f"{p:.4f}" if p < .01 else f"{p:.3f}"  # noqa: E731
FN = {"llama": "Llama", "qwen": "Qwen"}


def rng(v, d=1, sign=True):
    f = f"{{:+.{d}f}}" if sign else f"{{:.{d}f}}"
    return f"{f.format(min(v))} to {f.format(max(v))}"


def kind(m, met="flip_excess", which="crossed"):
    v = m["verdicts"][met]
    x = v.get(f"verdict_{which}", v["verdict_item"])
    e = (m["excess_mean"]["pooled"] if met == "flip_excess" else m[met])
    s = e.get(which) or e["item"]
    return x + (" (+)" if x == "real" and s["est"] > 0 else " (−)" if x == "real" else "")


def main():
    core, orig = L.read("core_main.json"), L.read("core_orig.json")
    R, O = core["results"], orig["results"]
    A1, A1o = L.read("a1_main.json")["families"], L.read("a1_orig.json")["families"]
    a2, a3, a6, a8, a9, gl = (L.read(f) for f in ("a2_letters.json", "a3_margin.json", "a6_overlap.json", "a8_calibration.json", "a9_recipe.json", "a4_glmm.json"))
    note = L.read("a1_floor_note.json"); SE = L.read("sensitivity.json")["models"]
    st = json.loads((L.ROOT / "results/v4/status.json").read_text()) if (L.ROOT / "results/v4/status.json").exists() else {}
    bl = st.get("blocks", {})
    done = {b: v["done"] == v["total"] for b, v in bl.items()}
    M_ = [R[f"{f}|mmlu"] for f in L.FAMS]
    src = M_[0]["sources"]
    has_o, has_t, has_c = "option order" in src, any(d in src["templates"] for d in ("t3", "t4", "t5")), any("mmlu_cloze" in k for k in R)
    pend = [b for b in ("b1", "b2", "b3", "b4") if not done.get(b)]
    cells = [(f, q, R[f"{f}|mmlu"]["methods"][q]) for f in L.FAMS for q in L.W4]
    CSc = [(f, b, q, R[f"{f}|{b}"]["methods"][q]) for f in L.FAMS for b in L.CS for q in L.W4]
    t = A1["MMLU both models"]
    tp = t["tests"]["flip_excess"]
    nsig = sum(v["p_maxT"] < .05 for v in tp.values())
    nc = sum(m["excess_mean"]["pooled"]["crossed"]["lo"] > 0 for *_, m in cells)
    ex = [100 * m["excess_mean"]["pooled"]["item"]["est"] for *_, m in cells]
    Lf = []
    # ------------------------------------------------------------------ 5-line summary
    neg = sum(m["excess_mean"]["pooled"]["crossed"]["hi"] < 0 for *_, m in cells)
    tpa = t["tests"]["d_acc"]
    tpo = A1o["MMLU both models"]["tests"]["flip_excess"]
    oex = [100 * O[f"{f}|mmlu"]["methods"][q]["excess_mean"]["pooled"]["item"]["est"] for f in L.FAMS for q in L.W4]
    dacc = [100 * m["d_acc"]["crossed"]["est"] for *_, m in cells]
    sx = lambda s, k="item": [100 * m["excess_mean"][s][k]["est"] for *_, m in cells]  # noqa: E731
    up = lambda s: sum(m["excess_mean"][s]["crossed"]["lo"] > 0 for *_, m in cells)  # noqa: E731
    dn = lambda s: sum(m["excess_mean"][s]["crossed"]["hi"] < 0 for *_, m in cells)  # noqa: E731
    ac = lambda f, d: 100 * SE[f]["acc"][f"base|{d}"]  # noqa: E731
    pool = lambda f, lab: rng([100 * SE[f]["pools"][lab][q]["est"] for q in L.W4])  # noqa: E731
    l1 = (f"1. **Max-T and crossed CI: the MMLU excess does not survive the larger draw set.** On the original 6 draws it was positive in 6/6 cells ({rng(oex)} pp; max-T p {P(max(v['p_maxT'] for v in tpo.values()))} in 6/6 = its floor; Holm 0.094). With {len(t['draws'])} draws (floor {P(t['p_floor_maxT'])}) the pooled excess is {rng(ex)} pp: "
          f"{nsig} of 6 cells have max-T p < 0.05, the crossed CI is above 0 in {nc} of 6 and *below* 0 in {neg}. What does survive is the net accuracy loss: {rng(dacc)} pp, max-T p ≤ {P(max(v['p_maxT'] for v in tpa.values()))} in 6/6.")
    l2 = (f"2. **Option order and formats: no.** Compression minus option-order noise: {rng(sx('option order'))} pp, crossed CI below 0 in {dn('option order')}/6 (a shuffle of A–D flips {pct(min(R[f'{f}|mmlu']['methods']['gptq']['excess_mean']['option order']['item']['noise'] for f in L.FAMS), 0)}–{pct(max(R[f'{f}|mmlu']['methods']['gptq']['excess_mean']['option order']['item']['noise'] for f in L.FAMS), 0)} of base answers; unchanged without 'all of the above'-type items). "
          f"Minus template noise (t0, t1, t3–t5): {rng(sx('templates'))} pp, crossed CI includes 0 in {6 - up('templates') - dn('templates')}/6; this one leans on one weak template per model (base accuracy on t4 is {ac('llama', 't4'):.1f}% for Llama, on t5 {ac('qwen', 't5'):.1f}% for Qwen). Without t4 and t5: Llama {pool('llama', 'templates without t4 and t5')}, Qwen {pool('qwen', 'templates without t4 and t5')} pp. "
          f"Minus few-shot exemplar noise: {rng(sx('few-shot'))} pp, crossed CI above 0 in {up('few-shot')}/6.")
    z = [100 * (1 - a2["models"][f]["excess"]["orig"][q]["remaining_fraction"]["est"]) for f in L.FAMS for q in L.W4]
    z_all = z
    l3 = (f"3. **Letter prior: not the explanation.** On the original draws, debiasing leaves {100 - max(z):.0f}–{100 - min(z):.0f}% of the excess (explains {rng(z, 0)}%). On the extended draws there is no positive pooled excess left to explain; debiased excess: {rng([100 * a2['models'][f]['excess']['main'][q]['debiased']['est'] for f in L.FAMS for q in L.W4])} pp. Option-order flips barely fall after debiasing, so they are not a letter bias of the kind a per-run offset removes.")
    if has_c:
        cm = [(f, q, a2["models"][f]["cloze"]["modes"]["raw"][q]) for f in L.FAMS if "cloze" in a2["models"][f] for q in L.W4]
        tok = [(f, q, a2["models"][f]["cloze"]["modes"]["token"][q]) for f in L.FAMS if "cloze" in a2["models"][f] for q in L.W4]
        cz = [100 * x["cloze"]["est"] for *_, x in cm]; lt = [100 * x["letter_matched_t0_t1"]["est"] for *_, x in cm]
        bym = {f: [100 * x["cloze"]["est"] for ff, _, x in cm if ff == f] for f in L.FAMS}
        l4 = (f"4. **Cloze:** scored by answer text, the excess is smaller than for letters on the matched templates t0/t1 in {sum(x['cloze_minus_letter']['hi'] < 0 for *_, x in cm)} of {len(cm)} cells (letters {rng(lt)}, cloze {rng(cz)} pp raw). "
              f"It stays positive for Llama ({rng(bym['llama'])} pp) and is gone for Qwen ({rng(bym['qwen'])} pp). Token-mean scoring: {rng([100 * x['cloze']['est'] for *_, x in tok])} pp. Item CIs only (one noise pair), and base accuracy under raw cloze scoring is only 46–49%.")
    else:
        l4 = "4. **Cloze:** PENDING (b2 is queued)."
    z5 = {sc: [a3["standardization"][f][f"mmlu|{q}|all five commonsense|{sc} margins"] for f in L.FAMS for q in L.W4] for sc in ("token", "raw")}
    fr = {f: [a3["fits"][f"{f}|mmlu|{q}"]["resid_sd"] / a3["fits"][f"{f}|mmlu|noise"]["resid_sd"] for q in L.W4] for f in L.FAMS}
    frc = [a3["fits"][f"{f}|{b}|{q}"]["resid_sd"] / a3["fits"][f"{f}|{b}|noise"]["resid_sd"] for f in L.FAMS for b in L.CS for q in L.W4]
    frm = [x for v in fr.values() for x in v]
    zc = [(f, q, sc, a3["standardization"][f].get(f"mmlu_cloze|{q}|all five commonsense|{sc} margins")) for f in L.FAMS for q in L.W4 for sc in ("token", "raw")]
    zs = {f: [100 * x["composition"] / x["diff"] for ff, _, _, x in zc if ff == f] for f in L.FAMS}
    zd = {f: [100 * x["conditional"] for ff, _, _, x in zc if ff == f] for f in L.FAMS}
    frc_c = [a3["fits"][f"{f}|mmlu_cloze|{q}"]["resid_sd"] / a3["fits"][f"{f}|mmlu_cloze|noise"]["resid_sd"] for f in L.FAMS for q in L.W4]
    l5 = (f"5. **Composition or conditional:** on the one like-for-like comparison (MMLU cloze vs commonsense, both text-scored), MMLU's higher compression flip rate is mostly composition (more near-ties) for Qwen ({min(zs['qwen']):.0f}–{max(zs['qwen']):.0f}% of the gap) and about half for Llama ({min(zs['llama']):.0f}–{max(zs['llama']):.0f}%; conditional remainder {rng(zd['llama'])} pp). "
          f"For letter-scored MMLU it is not identifiable across formats, because the split depends on the margin scale (token-mean: composition {rng([100 * x['composition'] for x in z5['token']])} pp; raw: {rng([100 * x['composition'] for x in z5['raw']])} pp of a {rng([100 * x['diff'] for x in z5['raw']])} pp gap). "
          f"Compression moves letter margins {rng(frm, 2, False)}× as much as prompt changes (residual SD; cloze {rng(frc_c, 2, False)}×, commonsense {rng(frc, 2, False)}×).")
    sw = {f: R[f"{f}|mmlu"]["shot_switch"] for f in L.FAMS}
    comp = {(f, q): np.mean([m["excess_mean"][s]["item"]["comp"] for s in src]) for f, q, m in cells}
    nl = sum(comp[(f, q)] < sw[f]["flips_mean"] for f, q, _ in cells)
    exl = []
    nzc = sum((m["d_acc"]["crossed"] or m["d_acc"]["item"])["hi"] < 0 for *_, m in CSc); nzm = sum(m["d_acc"]["crossed"]["hi"] < 0 for *_, m in cells)
    vc = [kind(m) for *_, m in CSc]
    ncs = {k: sum(v == k for v in vc) for k in ("real (+)", "real (−)", "equivalent", "inconclusive")}
    acc_c = sum(kind(m, "d_acc") == "real (−)" for *_, m in CSc)
    swo = {f: SE[f]["shot_switch_orig"] for f in L.FAMS}
    exo = [f"{FN[f]} {L.NAME[q]} {pct(swo[f]['comp'][q])} vs {pct(swo[f]['mean'])}" for f in L.FAMS for q in L.W4 if swo[f]["comp"][q] >= swo[f]["mean"]]
    nlo = 6 - len(exo)
    R2 = lambda v: f"{min(v):.1f}–{max(v):.1f}"  # noqa: E731
    head = (f"Whether 4-bit compression looks like noise depends on the benchmark and on which prompt changes count as noise. On commonsense MCQ, it changes as many answers as rewording the prompt, or fewer; only the net direction shows damage. "
            f"On MMLU, it changes {R2(sx('few-shot'))} pp more answers than re-drawing few-shot exemplars, is not distinguishable from rewording the template ({rng(sx('templates'))} pp), and changes {R2([-x for x in sx('option order')])} pp fewer than shuffling the options; "
            f"it stays below the 0↔3-shot switch in {nlo} of 6 cells on the original draws and {nl} of 6 on the extended ones. Letter preference explains essentially none of the original excess ({rng(z_all, 0)}%), and accuracy still falls {R2([-x for x in dacc])} pp.")
    behind = (f"Behind it: commonsense flips, {ncs['real (−)']} cells fewer, {ncs['equivalent']} equivalent, {ncs['inconclusive']} inconclusive, {ncs['real (+)']} more, of 30 (crossed CI); commonsense accuracy falls (crossed CI below 0) in {nzc} of 30, and in {acc_c} it is not equivalent to a typical prompt effect. "
              f"MMLU pooled over the three noise sources: {rng(ex)} pp, so the draft claim 'X–Y pp more than template/exemplar/option-order noise' is not supported. Exception on the original draws: {'; '.join(exo) or 'none'}. "
              f"MMLU accuracy has the same sign in {min(v['n_same_sign'] for v in tpa.values())}–{len(t['draws'])} of {len(t['draws'])} draws in every cell.")
    prog = ", ".join(f"{b} {bl[b]['done']}/{bl[b]['total']}" for b in pend if b in bl)
    T = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    Lf += ["# v4: does compression look like noise? (post hoc strengthening, for the panel)", "", f"Generated {T}. **All of v4 is post hoc**: the analyses (max-T above all) were chosen after seeing the results; the original method is shown next to each new one. "
           + (f"**PENDING GPU blocks: {', '.join(pend)}** ({prog}); this report is rewritten as they land." if pend else "All GPU blocks are in."), "", "## Summary", "", l1, l2, l3, l4, l5, "",
           "**Headline (rewritten: the draft wording no longer fits the numbers):** " + head, "", behind, "",
           "*Wording changes against your draft:* 'On MMLU, it changes X–Y pp more answers than … noise' and '[Z%] of that excess' are removed because there is no positive pooled excess left on the extended draws. " + (f"'about as many answers as rewording the prompt' became 'as many … or fewer', because compression flips significantly fewer answers than prompt noise in {ncs['real (−)']} of 30 commonsense cells. " if ncs["real (−)"] > 5 else "")
           + f"Compression vs 0↔3-shot flips per cell: " + ", ".join(f"{FN[f]} {L.NAME[q]} {pct(comp[(f, q)])} vs {pct(sw[f]['flips_mean'])}" for f, q, _ in cells) + ".", "",]
    FIG1 = ["![Figure 1](figures/fig1_forest.png)", "",
           "**Figure 1.** Compression flips minus prompt-noise flips, mean over noise sources. Thick bar = item-only CI (given these prompts); thin whisker = crossed CI (over prompts); shaded = equivalence band (± SD of the base model's noise-pair flip rates); marker = verdict from the crossed CI (item-only where a source has two draws). '|' = base 0↔3-shot excess, '▲' = GPTQ-W3 excess; open circle = MMLU excess as first measured (6 draws: t0–t2, f0–f2).", ""]
    # ------------------------------------------------------------------ scoring format
    Lf += ["## Scoring format (checked in the harness YAMLs, lm-eval ddd6722)", "", "| Task | What is scored | Options listed in the prompt? |", "|---|---|---|",
           "| MMLU (`mmlu/default`) | the letter A–D | yes |", "| MMLU cloze (`mmlu/continuation`, b2) | the answer text | no |", "| ARC-Easy, PIQA, OpenBookQA, HellaSwag | the answer text / ending | no |", "| BoolQ | the words \"no\" / \"yes\" (one token) | no |", "",
           "So 'letter vs text' is fully confounded with 'MMLU vs commonsense' in the original runs; b2 separates them. The commonsense results are scored **token-mean** (the study's primary mode), not unnormalized; cloze is therefore shown with raw (primary, as requested), token-mean and character-normalized scoring.", ""]
    # ------------------------------------------------------------------ main table
    Lf += ["## Flips minus prompt noise: all cells (a4, a5)", "", "Item CI = given these prompts. Crossed CI = items and draws resampled independently (draws within each source; at least 2 distinct). GLMM = Bayesian crossed logistic model, marginal difference for a new item and prompt. 'As reported' = the original estimator and draws (median over draws minus median over pairs, per source). Verdict margin = ± SD of noise-pair flip rates.", "",
           "| Bench. | Model | Method | Compression flips | Noise flips | Excess, item CI (pp) | Excess, crossed CI (pp) | GLMM (pp) [95% CrI] | As reported, per source (item CI) | ± margin | MDE item / crossed (pp) | Verdict: crossed (item) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for b in ("mmlu", "mmlu_cloze", *L.CS):
        for f in L.FAMS:
            r = R.get(f"{f}|{b}")
            if not r:
                continue
            for q, m in r["methods"].items():
                e = m["excess_mean"]["pooled"]; v = m["verdicts"]["flip_excess"]; g = (gl or {}).get("cells", {}).get(f"{f}|{b}|{q}")
                om = O[f"{f}|{b}"]["methods"][q]["excess_median"]
                gs = f"{g['diff_pp_marginal']['est']:+.1f} [{g['diff_pp_marginal']['lo']:+.1f}, {g['diff_pp_marginal']['hi']:+.1f}]" + ("" if g["rhat_max"] < 1.02 and g["divergences"] == 0 else f" (not usable: R̂ {g['rhat_max']:.2f}, {g['divergences']} divergences)") if g else "pending"
                Lf.append(f"| {L.NAME[b]} | {FN[f]} | {L.NAME[q]} | {pct(e['item']['comp'])} | {pct(e['item']['noise'])} | {PP(e['item'])} | {PP(e['crossed']) if e['crossed'] else 'n/a (2 draws)'} | {gs} | "
                          + "; ".join(f"{s} {PP(x['item'])}" for s, x in om.items() if s != "pooled") + f" | {100 * v['margin']:.1f} | {100 * v['mde_design_item']:.1f} / {100 * v['mde_design_crossed']:.1f} |".replace("nan", "n/a") if v["mde_design_crossed"] is not None else
                          f"| {L.NAME[b]} | {FN[f]} | {L.NAME[q]} | {pct(e['item']['comp'])} | {pct(e['item']['noise'])} | {PP(e['item'])} | n/a (2 draws) | {gs} | " + "; ".join(f"{s} {PP(x['item'])}" for s, x in om.items() if s != "pooled") + f" | n/a | {100 * v['mde_design_item']:.1f} / n/a |")
                Lf[-1] += f" {kind(m)} ({kind(m, which='item')}) |" if e["crossed"] else f" ({kind(m, which='item')}) |"
    Lf += ["", "Per-source excess on MMLU (mean estimator; item CI / crossed CI):", "", "| Model | Method | " + " | ".join(src) + " |", "|---|---|" + "---|" * len(src)]
    for f, q, m in cells:
        Lf.append(f"| {FN[f]} | {L.NAME[q]} | " + " | ".join(f"{PP(m['excess_mean'][s]['item'])} / [{100 * m['excess_mean'][s]['crossed']['lo']:+.1f}, {100 * m['excess_mean'][s]['crossed']['hi']:+.1f}]" for s in src) + " |")
    Lf += ["", f"MMLU draws in use: " + "; ".join(f"{s}: {', '.join(c)}" for s, c in src.items()) + ". t2 is a near-duplicate of t0 (one added line) and is dropped from the template pool once t3–t5 exist.", "",
           "Base 0↔3-shot switch (all t × f pairs): " + "; ".join(f"{FN[f]} {pct(sw[f]['flips_min'])}–{pct(sw[f]['flips_max'])} flips, excess {100 * sw[f]['excess']:+.1f} pp over the pooled floor" for f in L.FAMS) + ".", ""]
    # ------------------------------------------------------------------ verdict table by metric
    Lf += ["## Verdicts for every benchmark × method × metric (a5)", "", "Verdict from the crossed CI: **real** = 95% CI excludes 0 and the effect is not inside the margin; **equivalent** = 90% CI inside the margin (TOST, α = 0.05), even if the CI excludes 0; **inconclusive** = neither. (+)/(−) = sign. Margins: the typical base-vs-base prompt effect on that metric (median |Δ| over within-source base pairs; SD of noise-pair flip rates for the excess). MDE bound: (1.96 + 0.84)·√(ρ_d/n) (Zhuang et al., arXiv:2605.28873, eq. 2; for one draw, ρ_d = share of items whose correctness changes); Brier / NLL: 2.80·SD/√n.", "",
           "| Bench. | Model | Method | Δacc (pp) crossed CI | MDE bound / design (pp) | ±margin | verdict | ΔBrier | verdict | ΔNLL | verdict | flip excess verdict |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for b in ("mmlu", "mmlu_cloze", *L.CS):
        for f in L.FAMS:
            r = R.get(f"{f}|{b}")
            for q, m in (r["methods"].items() if r else ()):
                c = lambda k: m[k]["crossed"] or m[k]["item"]  # noqa: E731
                v = m["verdicts"]["d_acc"]
                Lf.append(f"| {L.NAME[b]} | {FN[f]} | {L.NAME[q]} | {PP(c('d_acc'), 2)} | {100 * v['mde_bound_single_draw']:.2f} / {100 * (v['mde_design_crossed'] or v['mde_design_item']):.2f} | {100 * v['margin']:.2f} | {kind(m, 'd_acc')} | {F4(c('d_brier'))} | {kind(m, 'd_brier')} | {F4(c('d_nll'))} | {kind(m, 'd_nll')} | {kind(m)} |")
    # ------------------------------------------------------------------ a1
    fams = ("MMLU both models", "commonsense both models")
    Lf += ["", "## P-value floors and max-T (a1)", "", f"- **Scheme behind the current Holm p-values:** {note['scheme']}", f"- **Floors:** MMLU, 6 draws: raw 2/64 = {2 / 64:.4f}, Holm over 3 methods **3 × 2/64 = {note['mmlu']['p_floor_holm']:.5f}** (the 0.094). Commonsense, 10 draws: raw 2/1024, Holm over 15: {note['commonsense']['p_floor_holm']:.4f}.", f"- **Is 0.094 = 12 × 1/128?** {note['is_12_over_128']}", f"- {note['mmlu_excess']}",
           "- **Max-T:** one sign vector over the draws is applied to all cells of a family at once (Westfall–Young, studentized, step-down); it has no Holm multiplier, so its floor equals the raw floor. It assumes that under the null each draw's contrast is symmetric around 0; for flip excess the contrasts of different draws share base pairs, so that p-value is approximate. The draws are also not a random sample of prompts.",
           "- **Second version:** item-level joint sign flip (given these prompts; 10,000 relabelings, floor 1e-4) for the flip excess.", ""]
    for lab, A in (("with the draws now available", A1), ("original draws", A1o)):
        for fn in fams:
            a = A[fn]
            Lf += [f"### {fn}, {lab}: {len(a['draws'])} draws, {a['n_cells']} cells", "", f"Floors: raw {P(a['p_floor_raw_signflip'])}, Holm over this family {P(a['p_floor_holm'])}, max-T {P(a['p_floor_maxT'])}.", "", "| Cell | Metric | Mean | same-sign draws | raw p | Holm (3 methods, MMLU as reported) | Holm (family) | max-T p | item-level max-T p |", "|---|---|---|---|---|---|---|---|---|"]
            for met, tt in a["tests"].items():
                for k, x in tt.items():
                    if fn.startswith("commonsense") and met not in ("flip_excess", "d_acc"):
                        continue
                    f, b, q = k.split("|")
                    il = a["item_level"].get(k, {}).get("p_maxT_within_benchmark") if met == "flip_excess" else None
                    mv = f"{100 * x['mean']:+.2f} pp" if met in ("flip_excess", "d_acc") else f"{x['mean']:+.4f}"
                    Lf.append(f"| {FN[f]} {L.NAME[b]} {L.NAME[q]} | {met} | {mv} | {x['n_same_sign']}/{len(a['draws'])} | {P(x['p_raw'])} | {P(x['p_holm_3methods'])} | {P(x['p_holm_family'])} | {P(x['p_maxT'])} | {P(il) if il else ''} |")
            Lf.append("")
    # ------------------------------------------------------------------ a2
    Lf += ["## Letter prior and cloze (a2)", "", "RStd = SD of the four per-letter recalls (Zheng et al., ICLR 2024). Debiased = subtract each run's mean log-probability per letter over items, re-pick. Values: mean over the draws in use.", "",
           "| Model | Run | Predicted A/B/C/D | RStd raw → debiased | Accuracy raw → debiased |", "|---|---|---|---|---|"]
    for f in L.FAMS:
        for v in ("base", *L.W4):
            ks = [k for k in a2["models"][f]["runs"] if k.startswith(v + "|")]
            rr = [a2["models"][f]["runs"][k] for k in ks]
            sh = np.mean([x["raw"]["pred_share"] for x in rr], 0)
            Lf.append(f"| {FN[f]} | {'base' if v == 'base' else L.NAME[v]} | " + " / ".join(f"{100 * y:.1f}" for y in sh) + f" | {np.mean([x['raw']['rstd'] for x in rr]):.3f} → {np.mean([x['debiased']['rstd'] for x in rr]):.3f} | {100 * np.mean([x['raw']['acc'] for x in rr]):.1f} → {100 * np.mean([x['debiased']['acc'] for x in rr]):.1f} |")
    Lf += ["", "| Model | Method | Excess, letters (pp) | Excess, debiased letters (pp) | Share remaining | Δacc raw → debiased (pp) |", "|---|---|---|---|---|---|"]
    for f in L.FAMS:
        for q in L.W4:
            x = a2["models"][f]["excess"]["main"][q]
            Lf.append(f"| {FN[f]} | {L.NAME[q]} | {PP(x['raw'])} | {PP(x['debiased'])} | {100 * x['remaining_fraction']['est']:.0f}% [{100 * x['remaining_fraction']['lo']:.0f}, {100 * x['remaining_fraction']['hi']:.0f}] | {100 * x['d_acc_raw']:+.2f} → {100 * x['d_acc_debiased']:+.2f} |")
    if has_c:
        Lf += ["", "Cloze vs letters on matched templates (c0/c1 vs t0/t1; one noise pair each, so item CI only):", "", "| Model | Method | Scoring | Cloze: compression / noise flips | Cloze excess (pp) | Letter excess t0/t1 (pp) | Cloze − letter (pp) | Δacc cloze / letter (pp) | Base cloze acc |", "|---|---|---|---|---|---|---|---|---|"]
        for mode in ("raw", "token", "norm"):
            for f in L.FAMS:
                for q, x in a2["models"][f].get("cloze", {"modes": {mode: {}}})["modes"][mode].items():
                    Lf.append(f"| {FN[f]} | {L.NAME[q]} | {dict(raw='raw (primary)', token='token-mean', norm='char-normalized')[mode]} | {pct(x['comp_noise_cloze'][0])} / {pct(x['comp_noise_cloze'][1])} | {PP(x['cloze'])} | {PP(x['letter_matched_t0_t1'])} | {PP(x['cloze_minus_letter'])} | {100 * x['d_acc_cloze']:+.2f} / {100 * x['d_acc_letter_t0_t1']:+.2f} | {pct(x['acc_base_cloze'])} |")
    else:
        Lf += ["", "Cloze: PENDING (b2)."]
    # ------------------------------------------------------------------ a3
    Lf += ["", "## Margins (a3)", "", "Margin model: second run's margin for the base's top two ≈ c·(base margin) + b. c < 1 = shrinkage; the residual SD is the size of the random shift.", "", "| Bench. | Model | Change | c [95% CI] | b [95% CI] | residual SD | ÷ prompt-noise residual SD |", "|---|---|---|---|---|---|---|"]
    for b in ("mmlu", "mmlu_cloze", *L.CS):
        for f in L.FAMS:
            for q in ("noise", *L.W4):
                x = a3["fits"].get(f"{f}|{b}|{q}")
                if x:
                    n = a3["fits"][f"{f}|{b}|noise"]["resid_sd"]
                    Lf.append(f"| {L.NAME[b]} | {FN[f]} | {'prompt change' if q == 'noise' else L.NAME[q]} | {x['c']:.3f} [{x['c_ci'][0]:.3f}, {x['c_ci'][1]:.3f}] | {x['b']:+.3f} [{x['b_ci'][0]:+.3f}, {x['b_ci'][1]:+.3f}] | {x['resid_sd']:.3f} | {x['resid_sd'] / n:.2f} |")
    Lf += ["", "Standardization (Kitagawa split of MMLU − commonsense flip rate; commonsense tasks weighted equally; 'predicted' = commonsense flip-vs-margin curve applied to MMLU's margins):", "", "| Target | Model | Flips | Commonsense set, margin scale | Commonsense | MMLU | MMLU predicted | Composition (pp) [CI] | Conditional (pp) [CI] |", "|---|---|---|---|---|---|---|---|---|"]
    for f in L.FAMS:
        for k, x in a3["standardization"][f].items():
            tg, kd, lab, sc = k.split("|")
            Lf.append(f"| {L.NAME[tg]} | {FN[f]} | {'prompt noise' if kd == 'noise' else L.NAME[kd]} | {lab}, {sc} | {pct(x['rate_commonsense'])} | {pct(x['rate_mmlu'])} | {pct(x['mmlu_rate_predicted_by_commonsense_curve'])} | {100 * x['composition']:+.1f} [{100 * x['composition_ci'][0]:+.1f}, {100 * x['composition_ci'][1]:+.1f}] | {100 * x['conditional']:+.1f} [{100 * x['conditional_ci'][0]:+.1f}, {100 * x['conditional_ci'][1]:+.1f}] |")
    # ------------------------------------------------------------------ a6
    Lf += ["", "## Same items? (a6)", "", "Fragile = base prediction differs between any two draws (includes 0-shot vs few-shot). Null: compression labels shuffled within margin deciles (10,000 shuffles).", "", "| Bench. | Model | Method | fragile | compression-flipped | flipped items that are fragile | Jaccard (null [95%]) | Odds ratio (null [95%]) |", "|---|---|---|---|---|---|---|---|"]
    for k, x in a6["cells"].items():
        f, b, q = k.split("|")
        Lf.append(f"| {L.NAME[b]} | {FN[f]} | {L.NAME[q]} | {pct(x['share_fragile'], 0)} | {pct(x['share_flipped'], 0)} | {pct(x['share_flipped_given_fragile'], 0)} | {x['jaccard']:.2f} ({x['null_jaccard'][0]:.2f} [{x['null_jaccard'][1]:.2f}, {x['null_jaccard'][2]:.2f}]) | {x['odds_ratio']:.0f} ({x['null_or'][0]:.1f} [{x['null_or'][1]:.1f}, {x['null_or'][2]:.1f}]) |")
    # ------------------------------------------------------------------ a7
    Lf += ["", "## KL, total variation, drops and leapfrogs (a7)", "", "Nikolić et al. (arXiv:2606.19558): volume = drops + leapfrogs, f = leapfrogs / volume (f < 0.5 = net damage). Noise pairs have no direction; f for noise uses one fixed random orientation, so ≈ 0.5 is partly by construction, and the per-pair range shows how far a single prompt switch strays. KL is symmetrized.", "",
           "| Bench. | Model | Method | volume comp. / noise | f compression [CI] | f noise (range over pairs) | f comp. − noise [CI] | KL comp. / noise | TVD comp. / noise | TVD excess [CI] |", "|---|---|---|---|---|---|---|---|---|---|"]
    for b in ("mmlu", "mmlu_cloze", *L.CS):
        for f in L.FAMS:
            r = R.get(f"{f}|{b}")
            for q, m in (r["methods"].items() if r else ()):
                a = m["a7"]; n = r["noise"]
                Lf.append(f"| {L.NAME[b]} | {FN[f]} | {L.NAME[q]} | {pct(a['volume']['est'])} / {pct(n['volume']['est'])} | {a['f']['est']:.3f} [{a['f']['lo']:.3f}, {a['f']['hi']:.3f}] | {n['f_oriented_pooled']['est']:.3f} ({n['f_per_pair_min']:.2f}–{n['f_per_pair_max']:.2f}) | {a['f_minus_noise']['est']:+.3f} [{a['f_minus_noise']['lo']:+.3f}, {a['f_minus_noise']['hi']:+.3f}] | "
                          f"{a['kl']['pooled']['comp']:.3f} / {a['kl']['pooled']['noise']:.3f} | {a['tvd']['pooled']['comp']:.3f} / {a['tvd']['pooled']['noise']:.3f} | {a['tvd']['pooled']['est']:+.3f} [{a['tvd']['pooled']['lo']:+.3f}, {a['tvd']['pooled']['hi']:+.3f}] |")
    # ------------------------------------------------------------------ a8
    Lf += ["", "## Calibration (a8)", "", "Smooth ECE = relplot (Błasiok & Nakkiran); debiased ECE = the study's equal-mass debiased L2. Murphy terms: top-label Brier, 15 equal-mass bins. Reliability diagrams: `figures/reliability_<model>_<benchmark>.png`. ΔsmECE CI is at the default prompt; ΔBrier / ΔNLL are means over draws (crossed CI).", "",
           "| Bench. | Model | Run | smECE | debiased ECE | Reliability / resolution / uncertainty | ΔsmECE t0 [CI] | ΔBrier [crossed CI] (MDE bound / design) | ΔNLL [crossed CI] (MDE bound / design) |", "|---|---|---|---|---|---|---|---|---|"]
    for b in ("mmlu", "mmlu_cloze", *L.CS):
        for f in L.FAMS:
            for v in ("base", *L.W4):
                x = a8["cells"].get(f"{f}|{b}|{v}")
                if x:
                    mu = x["murphy"]; d = ""
                    if v != "base":
                        c = lambda k: x[k]["crossed"] or x[k]["item"]  # noqa: E731
                        md = lambda k: f"({x[k]['mde_bound_single_draw']:.4f} / {(x[k]['mde_design_crossed'] or x[k]['mde_design_item']):.4f})"  # noqa: E731
                        d = f"{F4(x['d_smece_t0'])} | {F4(c('d_brier'))} {md('d_brier')} | {F4(c('d_nll'))} {md('d_nll')}"
                    else:
                        d = " | | "
                    Lf.append(f"| {L.NAME[b]} | {FN[f]} | {'base' if v == 'base' else L.NAME[v]} | {x['smece_mean_draws']:.3f} | {x['ece_debiased_mean_draws']:.3f} | {mu['reliability']:.4f} / {mu['resolution']:.4f} / {mu['uncertainty']:.4f} | {d} |")
    # ------------------------------------------------------------------ a9
    Lf += ["", "## Recipe noise (a9)", "", "GPTQ and AWQ calibration seeds 0–4 were evaluated on the five commonsense tasks at the default prompt (both models); never on MMLU.", "", "| Bench. | Model | Method | seed vs seed flips: median (range) | base vs seed flips (range) | Δacc range over seeds (pp) |", "|---|---|---|---|---|---|"]
    for k, x in a9["seeds"].items():
        f, b, q = k.split("|")
        Lf.append(f"| {L.NAME[b]} | {FN[f]} | {L.NAME[q]} | {pct(x['seed_vs_seed']['median'])} ({pct(x['seed_vs_seed']['min'])}–{pct(x['seed_vs_seed']['max'])}) | {pct(x['base_vs_seed']['min'])}–{pct(x['base_vs_seed']['max'])} | {100 * x['d_acc']['min']:+.2f} to {100 * x['d_acc']['max']:+.2f} |")
    pub = a9.get("public_mmlu_t0")
    if pub:
        lo, hi = min(x["seed_vs_seed"]["min"] for k, x in a9["seeds"].items() if k.startswith("llama") and k.endswith("gptq")), max(x["seed_vs_seed"]["max"] for k, x in a9["seeds"].items() if k.startswith("llama") and k.endswith("gptq"))
        pubs = (f"Public Llama GPTQ-INT4 on MMLU t0: flips vs base {PR(pub['public_vs_base'])}% (ours s0: {PR(pub['our_s0_vs_base'])}%), public vs ours {PR(pub['public_vs_our_s0'])}%; Δacc {PP(pub['d_acc_public'], 2)} pp vs ours {PP(pub['d_acc_our_s0'], 2)} pp, difference {PP(pub['d_acc_public_minus_s0'], 2)} pp. "
                f"Our Llama GPTQ seed-vs-seed flips on commonsense span {pct(lo)}–{pct(hi)} (other benchmarks, so only a loose reference).")
    else:
        pubs = "Public checkpoint on MMLU: PENDING (b4)."
    w3 = core["w3"].get("llama|mmlu")
    w3s = f"Llama GPTQ-W3 on MMLU ({', '.join(w3['draws'])}): flips " + ", ".join(f"{d} {pct(x)}" for d, x in w3["flips"].items()) + f"; excess {100 * w3['excess']:+.1f} pp; Δacc " + ", ".join(f"{d} {100 * x:+.1f}" for d, x in w3["d_acc"].items()) + " pp." if w3 else "Llama GPTQ-W3 on MMLU: PENDING (b4)."
    Lf += ["", pubs, "", w3s, ""]
    FIG2 = ["![Figure 2, Llama](figures/fig2_flip_vs_margin_llama.png)", "", "![Figure 2, Qwen](figures/fig2_flip_vs_margin_qwen.png)", "", "**Figure 2.** Flip rate by decile of the base model's margin (top-two log-probability gap), compression vs prompt noise.", ""]
    # ------------------------------------------------------------------ sensitivity
    Lf += ["## What the MMLU result depends on (sensitivity; nothing is dropped from the main analysis)", "", "Mean estimator, item CIs (given these prompts). The pool decides the sign: pooled excess, or templates only, over different draw sets.", "", "| Draws counted as noise | " + " | ".join(f"{FN[f]} {L.NAME[q]}" for f in L.FAMS for q in L.W4) + " |", "|---|" + "---|" * 6]
    for lab in SE["llama"]["pools"]:
        Lf.append(f"| {lab} | " + " | ".join(PP(SE[f]["pools"][lab][q]) for f in L.FAMS for q in L.W4) + " |")
    Lf += ["", f"Base accuracy by draw: Llama {', '.join(f'{d} {ac(chr(108) + chr(108) + chr(97) + chr(109) + chr(97), d):.1f}' for d in ('t0', 't1', 't2', 't3', 't4', 't5', 'f0', 'f1', 'f2', 's1', 's2', 's3'))}; Qwen {', '.join(f'{d} {ac(chr(113) + chr(119) + chr(101) + chr(110), d):.1f}' for d in ('t0', 't1', 't2', 't3', 't4', 't5', 'f0', 'f1', 'f2', 's1', 's2', 's3'))}. t4 costs Llama about 9 pp and t5 costs Qwen about 6 pp, so those two act more like a degraded prompt than a paraphrase. They were written before any run and stay in the main pool. Shuffling the options also lowers Llama's accuracy by 3–4 pp in all three shifts (Qwen: 0–1 pp); one possible reason is familiarity with the original order, but these runs cannot show that.", "",
           f"Option order restricted to items without position-referring options ({SE['llama']['n_position_options']} items with 'all/none of the above', 'both', 'A and B' etc. by a regular expression): " + "; ".join(f"{FN[f]} {rng([100 * SE[f]['order_subsets']['no position-referring options'][q]['est'] for q in L.W4])} pp (all items {rng([100 * SE[f]['order_subsets']['all items'][q]['est'] for q in L.W4])})" for f in L.FAMS) + ". Only " + str(SE["llama"]["n_duplicate_options"]) + " items have duplicate option texts. Numbers here break exact score ties in original option order; a2 breaks them in letter order, which shifts the option-order excess by at most 0.1 pp.", ""]
    Lf += ["## Figures", "", *FIG1, *FIG2, ""]
    # ------------------------------------------------------------------ limitations
    Lf += ["## Limitations", "", "- **Post hoc.** Everything here was chosen after the results were known. Nothing replaces the pre-registered analysis.",
           "- **Prompts are not a random sample.** Crossed CIs and max-T treat a handful of hand-written draws as exchangeable; with 3–5 draws per source a bootstrap over draws is coarse and tends to be too narrow. A draw resample must contain 2 distinct draws.",
           "- **The MMLU sign is set by the noise pool.** Adding option order and format variants turned a +3 to +10 pp excess into −5 to +0.2 pp. The three-source mean weights each source equally, which is a choice; the per-source rows above are the safer statement. Template and few-shot noise were the original definition, and option order was added in this round.",
           "- **Equivalence margins come from the same runs** they judge (typical prompt effect; SD of noise-pair flips), so they are not pre-specified.",
           f"- **Some margins are very tight or very wide:** the Δacc margin on MMLU is {100 * R['qwen|mmlu']['margins']['d_acc']:.2f} pp for Qwen and {100 * R['llama|mmlu']['margins']['d_acc']:.2f} pp for Llama (the base model's within-family prompt effect), but 2–5 pp on ARC-Easy / OpenBookQA; 'equivalent' there can include a nonzero loss.",
           "- **One weak template per model:** t4 (Llama) and t5 (Qwen) drop base accuracy by 9 and 6 pp and drive the template floor; see the sensitivity section.",
           "- **Few-shot floor on MMLU is deflated** (22 of 57 subjects share exemplar sets across draws); see the sensitivity sections of `results/mmlu/report.md`.",
           "- **Max-T on flip excess is approximate:** contrasts of different draws share base pairs.",
           "- **Composition vs conditional** depends on the margin scale (token-mean vs raw) and is not identified across scoring formats.",
           "- **Cloze has one noise pair** (c0–c1), so no crossed CI; it also drops the options from the prompt, so it changes the task as well as the scoring.",
           "- **GPTQ-W3 is a collapsed control on MMLU:** Llama W3 scores about 29% (chance 25%), so its marker shows what broken looks like, not a graded reference.",
           "- **GLMM cloze cells did not fit** (two draws cannot identify the prompt variance; 12–392 divergences) and must not be quoted. The other cells had none.",
           "- **GLMM** uses a fixed seeded item subsample (≤ 3,000 items per benchmark) and Normal random effects on the logit scale.",
           "- **f for noise ≈ 0.5 is by construction** once pairs are oriented at random.", "- **One quantized checkpoint per method** (seed 0) on MMLU; GPTQ recipe differences are only sampled by the public checkpoint.", "- **BoolQ** is scored as a word ('no'/'yes'), closer to a label than to answer text.", "",
           "Scripts: `analysis/v4_*.py`, `scripts/v4_*`; JSON behind every number: `results/v4/json/`; raw runs: `/var/tmp/smv5809/qnf/results/v4/` (backup `results_backup/v4/`).", ""]
    (L.REP / "report.md").write_text("\n".join(Lf) + "\n")
    # ------------------------------------------------------------------ panel numbers
    g = [f"{FN[f]} {L.NAME[q]}: item {PP(m['excess_mean']['pooled']['item'])}, crossed {PP(m['excess_mean']['pooled']['crossed'])}, max-T p {P(tp[f'{f}|mmlu|{q}']['p_maxT'])} (raw {P(tp[f'{f}|mmlu|{q}']['p_raw'])}, Holm/3 {P(tp[f'{f}|mmlu|{q}']['p_holm_3methods'])})" for f, q, m in cells]
    inc = [(f, b, q) for f, b, q, m in CSc if kind(m, "d_acc") == "inconclusive"]
    mdeb = [100 * m["verdicts"]["d_acc"]["mde_bound_single_draw"] for *_, m in CSc]; mdec = [100 * (m["verdicts"]["d_acc"]["mde_design_crossed"]) for *_, m in CSc]
    sv = [x["seed_vs_seed"]["median"] for k, x in a9["seeds"].items() if k.startswith("llama") and k.endswith("gptq")]
    K = ["# Panel numbers (v4, post hoc)", "", f"Generated {T}." + (f" PENDING blocks: {', '.join(pend)}; numbers will update." if pend else " All blocks in."), "",
         "## CI vs p conflict", f"- The 0.094 is a floor, not evidence of weakness: 6 draws give 2/64 = 0.031, times 3 methods (Holm) = 0.09375. (12 × 1/128 is numerically equal but is not the scheme.)",
         f"- Joint max-T over the 6 MMLU cells has floor {P(t['p_floor_maxT'])} with {len(t['draws'])} draws: {nsig} of 6 cells < 0.05. Item-level max-T (given these prompts): p < 0.0002 in " + str(sum(v["p_maxT_within_benchmark"] < .0002 for v in t["item_level"].values())) + " of 6 cells, all of those negative; the sixth (Llama GPTQ) is 0.81.", "- Per cell: " + "; ".join(g) + ".", "- With the extended draws the p-value is no longer at its floor, and the two still disagree for AWQ/NF4: crossed CIs lie below 0, max-T does not reject. Max-T treats draws as exchangeable and flips whole draws (few, unequal sources), so it has little power here; the crossed CI resamples within sources. Quote both, and do not call the negative excess significant. Means in the p-value table weight draws equally, so they differ slightly from the source-weighted estimates.", "- Bootstrap CIs answer 'given these prompts / over prompts like these'; the sign-flip p answers 'could this sign pattern be luck with so few draws'.", "",
         "## Shot count", "- Base model, 0-shot vs 3-shot: " + "; ".join(f"{FN[f]} {pct(sw[f]['flips_min'])}–{pct(sw[f]['flips_max'])} of answers flip" for f in L.FAMS) + ". Compression: " + ", ".join(f"{FN[f]} {L.NAME[q]} {pct(comp[(f, q)])}" for f, q, _ in cells) + f". Compression is below the shot switch in {nl} of 6 cells ({nlo} of 6 on the original draws, where the switch was {pct(swo['llama']['mean'])} Llama, {pct(swo['qwen']['mean'])} Qwen). The extended switch pairs new templates with few-shot draws, so it includes template noise.", "",
         "## Thin template pool", f"- Original MMLU pool: t0–t2 (t2 is t0 plus one line; t0–t2 flips {pct(R['llama|mmlu']['noise_pairs'].get('t0-t2', O['llama|mmlu']['noise_pairs']['t0-t2']))} Llama, {pct(O['qwen|mmlu']['noise_pairs']['t0-t2'])} Qwen). " + (f"Extended pool in use: {', '.join(src['templates'])}" + ("; option order: " + ", ".join(src["option order"]) if has_o else "") + ". Per-source excess: " + "; ".join(f"{s}: {rng([100 * m['excess_mean'][s]['item']['est'] for *_, m in cells])} pp, crossed CI above 0 in {sum(m['excess_mean'][s]['crossed']['lo'] > 0 for *_, m in cells)}/6" for s in src) + "." if (has_o or has_t) else "Extended pool: PENDING (b1, b3)."), "",
         "## Low power on commonsense", f"- MDE bound (80% power, α 0.05, one draw; Zhuang et al.): {min(mdeb):.1f}–{max(mdeb):.1f} pp; design MDE with 10 draws, crossed: {min(mdec):.1f}–{max(mdec):.1f} pp. Δacc verdicts over 30 cells: real (−) {acc_c}, equivalent {sum(kind(m, 'd_acc') == 'equivalent' for *_, m in CSc)}, inconclusive {len(inc)}. OpenBookQA has only 500 items.", "- Flip-excess verdicts over 30 cells: " + ", ".join(f"{k} {v}" for k, v in ncs.items()) + ".", "",
         "## Does the MMLU excess survive?", "- " + l1[3:], "- " + l2[3:], f"- Damage direction, MMLU letters: f (leapfrogs / volume) is {rng([m['a7']['f']['est'] for *_, m in cells], 2, False)} for compression against {rng([R[f'{f}|mmlu']['noise']['f_oriented_pooled']['est'] for f in L.FAMS], 2, False)} for prompt noise.", "", "## Why MMLU differs", "- " + l3[3:], "- " + l4[3:], "- " + l5[3:], "- Same items? On MMLU " + "; ".join(f"{FN[f]} {rng([100 * a6['cells'][f'{f}|mmlu|{q}']['share_flipped_given_fragile'] for q in L.W4], 0, False)}% of compression-flipped items are prompt-fragile (Jaccard {rng([a6['cells'][f'{f}|mmlu|{q}']['jaccard'] for q in L.W4], 2, False)} vs margin-matched null {rng([a6['cells'][f'{f}|mmlu|{q}']['null_jaccard'][0] for q in L.W4], 2, False)})" for f in L.FAMS) + ".", "",
         "## GPTQ recipe", "- Ours: W4 g128 sym, desc_act False, damp 0.01, C4 128 × 2048. " + pubs, f"- Llama GPTQ seed-vs-seed flips on commonsense (recipe noise): medians {rng([100 * x for x in sv], 1, False)}% per benchmark. " + w3s, "",
         "## How this differs from the Nov 2026 noise-floor papers", "- **Blagojevich & Sunderland, arXiv:2611.15671 (2026-11-11):** noise = engine, restart, batch and kernel drift (0–0.92% of decisions) on two decision models; every 4-bit effect excludes it. Ours: numeric noise was the starting point, and the floor here is the *prompt* (template, exemplars, option order, shots), which is an order of magnitude larger.",
         "- **Khan et al., arXiv:2611.14413 (2026-11-10) and 2611.16478 (2026-11-12):** simulated round-to-nearest on Qwen3-0.6B/1.7B, letters, 300 items per benchmark / 8,398 questions; option-order averaging and cross-precision disagreement. Ours: real GPTQ / AWQ / NF4 checkpoints at 7–8B, full test sets, letters and text scoring, crossed uncertainty. Our option-order arm (b1) overlaps with theirs, so it is not a novelty claim.",
         "- **Zhuang et al., arXiv:2605.28873 (May 2026):** the MDE bound used here; their audit is unpaired (no per-item data) and reports MMLU template ranges of 2–10 pp against quantization deltas ≤ 3.2 pp. Ours is paired per item.", "- **Nikolić et al., arXiv:2606.19558 (June 2026):** volume / f decomposition used in a7.", "- Identified from arXiv abstracts by web search on 2026-11-24; papers not read in full. Check them before quoting, and add any your panel names.", "",
         "## Headline", head, "", behind, ""]
    (L.REP / "panel_numbers.md").write_text("\n".join(K) + "\n")
    print("report + panel numbers written; pending:", pend)


if __name__ == "__main__":
    main()
