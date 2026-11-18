"""Write results/amend4_checks.md (or the Llama equivalent section) from checks_<family>.json. Numbers are never typed by hand.

    python analysis/amend4_checks_report.py --checks DIR/checks_qwen.json --verify DIR/checks_verify_qwen.json --out results/amend4_checks.md
"""
import argparse
import json
from pathlib import Path

import numpy as np

TASKS = ("arc_easy", "boolq", "piqa", "openbookqa", "hellaswag")
METHODS = ("gptq", "awq", "bnb4")
DRAWS = ("t0", "t1", "t2", "t3", "t4", "f1", "f2", "f3", "f4", "f5")
R = Path("/var/tmp/smv5809/qnf/results")
UNITS = {"qwen": R / "eval_quant/_prereg/units_qwen.json", "llama": R / "eval_quant_llama/_prereg/units_llama.json"}


def pct(x, d=2):
    return f"{100 * x:.{d}f}%"


def hardware(family):
    num = [r for r in json.loads((R / "numeric_floor/numeric_floor.json").read_text()) if r["family"] == family
           and r["variant"] in ("base", "gptq_s0", "awq_s0", "bnb4_s0")]
    units = json.loads(UNITS[family].read_text())["tasks"]
    rows = []
    for t in TASKS:
        v = [r for r in num if r["task"] == t]
        rows.append({"task": t, "flips_mean": float(np.mean([r["token"]["flips"]["mean"] for r in v])),
                     "flips_max": float(max(r["token"]["flips"]["max"] for r in v)),
                     "allflips_max": float(max(r["token"]["allflips"]["max"] for r in v)),
                     "registered_floor": units[t]["modes"]["token"]["floors"]["allflips"]})
    return rows


def labels(c, t, src, kind="flips", setname="full"):
    return [c["tasks"][t]["cells"][f"{setname}|{src}|{m}|{kind}"] for m in METHODS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", required=True)
    ap.add_argument("--verify", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="Amendment 4 checks (Qwen2.5-7B-Instruct)")
    a = ap.parse_args()
    c = json.loads(Path(a.checks).read_text())
    v = json.loads(Path(a.verify).read_text())
    fam = c["family"]
    L = [f"# {a.title}: validity checks and direction analysis (EXPLORATORY)", "",
         "From existing per-item logs only, with no new GPU runs. Token-mean scoring. The bootstrap is the Amendment 4 scheme (B = 10,000, seed 0, joint item resampling), so the full-set numbers reproduce the Amendment 4 analysis.", ""]
    # A1
    broken = []
    L += ["## A1. Template integrity", "", "Scored continuation token ids, computed as lm-eval does, compared item by item and option by option with T0. Base model run of each draw.", "",
          "| Benchmark | Options checked per draw | Differ from T0 (T1 / T2 / T3 / T4 / F1–F5) | Context not a token prefix (boundary merge) |", "|---|---|---|---|"]
    for t in TASKS:
        x = c["tasks"][t]["a1"]
        dif = " / ".join(str(x["differs"][d]) for d in ("t1", "t2", "t3", "t4")) + " / " + "+".join(str(x["differs"][d]) for d in DRAWS[5:])
        L.append(f"| {t} | {x['n_options']} | {dif} | {sum(x['boundary_not_prefix'].values())} |")
        broken += [f"{t}/{d}" for d in DRAWS if x["differs"][d]]
    L += ["", "**Base accuracy per draw** (chance = mean 1/number of options). Flag: within 5 pp of chance, or more than 8 pp below T0.", "",
          "| Benchmark | Chance | " + " | ".join(d.upper() for d in DRAWS) + " | Flags |", "|---|---|" + "---|" * len(DRAWS) + "---|"]
    flags = []
    for t in TASKS:
        acc, ch = c["tasks"][t]["base_accuracy"], c["tasks"][t]["chance"]
        fl = [d.upper() for d in DRAWS if acc[d] - ch < 0.05 or acc["t0"] - acc[d] > 0.08]
        flags += [f"{t}/{d}" for d in fl]
        L.append(f"| {t} | {pct(ch, 1)} | " + " | ".join(pct(acc[d], 1) for d in DRAWS) + f" | {', '.join(fl) or 'none'} |")
    gate = "PASS" if not broken else "FAIL"
    L += ["", f"**A1 gate: {gate}.** Continuation tokens identical across all templates and draws: {not broken}. Accuracy flags: {', '.join(flags) or 'none'}.", ""]
    # A3
    L += ["## A2–A5. Verdicts, robustness, equivalence, flip definition", "",
          "The noise floor is reported as the **maximum** of the 20 observed same-variant pairs (10 base and 10 quantized), not as a 95th percentile: with 5 draws, the \"95th percentile\" of 20 pair values is essentially their maximum. "
          "The pre-registered verdict (BEYOND / WITHIN / INCONCLUSIVE) still uses the 95th percentile as written.", ""]
    rows = ["| Benchmark | Method | Src | Compression median | Noise median / max | Comp < noise median | Verdict (as written) | S = comp − P95 [95% CI] | Equivalent to noise (90% CI of comp − median < Q3 − median) | AllFlips: comp / noise median, verdict |", "|---|---|---|---|---|---|---|---|---|---|"]
    cnt = {s: 0 for s in "AB"}; cntall = {s: 0 for s in "AB"}; eq = {s: 0 for s in "AB"}; beyond = {s: 0 for s in "AB"}
    audit = []
    for t in TASKS:
        for m in METHODS:
            for s in "AB":
                x = c["tasks"][t]["cells"][f"full|{s}|{m}|flips"]
                y = c["tasks"][t]["cells"][f"full|{s}|{m}|allflips"]
                below = x["comp_median"]["est"] < x["noise_median"]["est"]
                cnt[s] += below; cntall[s] += y["comp_median"]["est"] < y["noise_median"]["est"]; eq[s] += x["equivalent"]; beyond[s] += x["verdict"] == "BEYOND NOISE"
                rows.append(f"| {t} | {m} | {s} | {pct(x['comp_median']['est'])} | {pct(x['noise_median']['est'])} / {pct(x['noise_max']['est'])} | {'yes' if below else 'no'} | {x['verdict']} | "
                            f"{100 * x['S']['est']:+.2f} pp [{100 * x['S']['lo']:+.2f}, {100 * x['S']['hi']:+.2f}] | {'EQUIVALENT' if x['equivalent'] else 'not shown'} | "
                            f"{pct(y['comp_median']['est'])} / {pct(y['noise_median']['est'])}, {y['verdict']} |")
                if x["noise_median"]["est"] < x["comp_median"]["est"] <= x["noise_p95"]["est"]:
                    audit.append((t, m, s, x))
    L += [f"**A3, median-based counts (primary descriptive):** compression median < noise median in **{cnt['A']}/15 cells for templates** and **{cnt['B']}/15 for few-shot** "
          f"(AllFlips: {cntall['A']}/15 and {cntall['B']}/15). Verdicts as written: BEYOND in {beyond['A']}/15 (templates), {beyond['B']}/15 (few-shot). "
          f"Equivalent to noise: {eq['A']}/15 (templates), {eq['B']}/15 (few-shot).", ""] + rows + [""]
    L += ["**A4, verdict audit:** cells where compression lies between the noise median and the 95th percentile:", ""]
    if audit:
        for t, m, s, x in audit:
            L.append(f"- {t} {m} {'templates' if s == 'A' else 'few-shot'}: compression {pct(x['comp_median']['est'])}, noise median {pct(x['noise_median']['est'])}, P95 {pct(x['noise_p95']['est'])}; "
                     f"S 95% CI [{100 * x['S']['lo']:+.3f}, {100 * x['S']['hi']:+.3f}] pp, Holm p {x['p_holm']:.3g}. Under the written rule (WITHIN if compression ≤ median or CI upper ≤ 0): **{x['verdict']}**. "
                     f"Equivalence (90% CI of comp − median [{100 * x['D90']['lo']:+.2f}, {100 * x['D90']['hi']:+.2f}] pp vs Q3 − median {100 * (x['noise_q3']['est'] - x['noise_median']['est']):.2f} pp): **{'EQUIVALENT' if x['equivalent'] else 'not shown equivalent'}**.")
    else:
        L.append("- none")
    L += ["", "**A2, leave-one-out:** verdicts recomputed with each draw dropped (4 draws, 12 noise pairs per variant), with Holm over 15 cells each time.", "",
          "| Dropped draw | Verdicts changed vs full set (of 15) | BEYOND / WITHIN / INCONCLUSIVE | Comp < noise median (of 15) |", "|---|---|---|---|"]
    for s, conds in (("A", DRAWS[:5]), ("B", DRAWS[5:])):
        for d in conds:
            full = [c["tasks"][t]["cells"][f"full|{s}|{m}|flips"]["verdict"] for t in TASKS for m in METHODS]
            loo = [c["tasks"][t]["cells"][f"drop_{d}|{s}|{m}|flips"] for t in TASKS for m in METHODS]
            vv = [x["verdict"] for x in loo]
            L.append(f"| {d.upper()} | {sum(a != b for a, b in zip(full, vv))} | {vv.count('BEYOND NOISE')} / {vv.count('WITHIN NOISE')} / {vv.count('INCONCLUSIVE')} | "
                     f"{sum(x['comp_median']['est'] < x['noise_median']['est'] for x in loo)} |")
    L += ["", "**A5, flip definition:** in Amendment 4 both the compression flips and the noise flips were **correctness flips** (correct ↔ incorrect), the pre-specified Amendment 4 definition, so the two are like for like. "
          "They are not \"any change of the argmax\"; that version (AllFlips) is given in the table above for both. On BoolQ and PIQA (2 options) the two definitions coincide.", ""]
    # A6
    hw = hardware(fam)
    L += ["## A6. Hardware (batch-size) noise: which number", "",
          "- **The figure in the Amendment 4 report** is the mean over the 20 (benchmark × variant) combinations of the main study's batch-size grid, for base, GPTQ-s0, AWQ-s0 and NF4. "
          "For each combination it is the mean over its batch-size pairs of the **correctness-flip rate**, token-mean scoring (`results/numeric_floor`).",
          f"  - Value: **{pct(float(np.mean([r['flips_mean'] for r in hw])))}**, the mean of the five per-benchmark values in the first column below.",
          "- **The main study's definition** is the registered numeric floor: per benchmark, the 95th percentile of the pooled **AllFlips** rates over all configuration pairs of the same variant, token-mean (preregistration section 6.3).", "",
          "| Benchmark | Correctness flips, mean over pairs (A4 report) | Correctness flips, max pair | AllFlips, max pair | **Registered floor (AllFlips P95)** |", "|---|---|---|---|---|"]
    for r in hw:
        L.append(f"| {r['task']} | {pct(r['flips_mean'], 3)} | {pct(r['flips_max'], 3)} | {pct(r['allflips_max'], 3)} | **{pct(r['registered_floor'], 3)}** |")
    L += ["", f"**Recommendation:** use the registered floor (AllFlips P95, token-mean), {pct(min(r['registered_floor'] for r in hw))}–{pct(max(r['registered_floor'] for r in hw))} by benchmark, everywhere in the paper. It is the number the confirmatory tests used.", ""]
    # A7
    L += ["## A7. Direction of the compression effect", "",
          "Δ = quant − base on the same draw, averaged over all 10 draws (T0–T4, F1–F5). The 95% CI is a paired item bootstrap (B = 10,000). The sign-flip test is exact over the 10 per-draw deltas (2^10 sign patterns). Holm is over the 15 cells, per metric.", "",
          "| Benchmark | Method | Δ accuracy [95% CI] | sign-flip p (Holm) | Δ Brier [95% CI] | p (Holm) | Δ NLL [95% CI] | p (Holm) |", "|---|---|---|---|---|---|---|---|"]
    sig = 0
    for t in TASKS:
        for m in METHODS:
            d = c["tasks"][t]["direction"][m]
            sig += d["correct"]["p_signflip_holm"] < 0.05 and d["correct"]["est"] < 0
            L.append(f"| {t} | {m} | {100 * d['correct']['est']:+.2f} pp [{100 * d['correct']['lo']:+.2f}, {100 * d['correct']['hi']:+.2f}] | {d['correct']['p_signflip']:.3g} ({d['correct']['p_signflip_holm']:.3g}) | "
                     f"{d['brier']['est']:+.4f} [{d['brier']['lo']:+.4f}, {d['brier']['hi']:+.4f}] | {d['brier']['p_signflip_holm']:.3g} | {d['nll']['est']:+.4f} [{d['nll']['lo']:+.4f}, {d['nll']['hi']:+.4f}] | {d['nll']['p_signflip_holm']:.3g} |")
    pd_ = c["pooled_direction"]
    ref = {t: c["tasks"][t]["base_ref"] for t in TASKS}
    sref = float(np.mean([ref[t]["signed_correct"]["est"] for t in TASKS])); aref = float(np.mean([ref[t]["abs_correct"]["est"] for t in TASKS]))
    L += ["", f"**Pooled over the 15 cells:** Δ accuracy {100 * pd_['correct']['est']:+.2f} pp [{100 * pd_['correct']['lo']:+.2f}, {100 * pd_['correct']['hi']:+.2f}], "
          f"Δ Brier {pd_['brier']['est']:+.4f} [{pd_['brier']['lo']:+.4f}, {pd_['brier']['hi']:+.4f}], Δ NLL {pd_['nll']['est']:+.4f} [{pd_['nll']['lo']:+.4f}, {pd_['nll']['hi']:+.4f}].", "",
          "**Reference, base-model draw vs draw** (all within-source pairs, later minus earlier draw; the sign has no meaning): ", ""]
    for t in TASKS:
        L.append(f"- {t}: signed {100 * ref[t]['signed_correct']['est']:+.2f} pp [{100 * ref[t]['signed_correct']['lo']:+.2f}, {100 * ref[t]['signed_correct']['hi']:+.2f}], mean |Δ| {100 * ref[t]['abs_correct']['est']:.2f} pp")
    nsigned = sum((c['tasks'][t]['direction'][m]['correct']['est'] < 0) for t in TASKS for m in METHODS)
    L += ["", f"**In one sentence:** compression lowers accuracy by {abs(100 * pd_['correct']['est']):.2f} pp [{abs(100 * pd_['correct']['hi']):.2f}, {abs(100 * pd_['correct']['lo']):.2f}] on average (negative in {nsigned}/15 cells, significant after Holm in {sig}/15); "
          f"template/exemplar changes average {sref * 100:+.2f} pp signed but {aref * 100:.2f} pp in absolute size.", ""]
    L += ["Note: with 10 draws the exact sign-flip test cannot reach p below 2/1024 ≈ 0.002 (two-sided), so after Holm over 15 cells the smallest attainable adjusted p is about 0.029.", ""]
    # A8
    L += ["## A8. Independent re-computation (separate script)", ""] + [f"- {x}" for x in v["lines"]] + [f"", f"**A8: {'ALL MATCH' if v['all_ok'] else 'MISMATCH FOUND'}**", ""]
    Path(a.out).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
