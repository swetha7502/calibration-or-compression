# Amendment 5 checks (Llama-3.1-8B-Instruct): validity checks and direction analysis (EXPLORATORY)

From existing per-item logs only, with no new GPU runs. Token-mean scoring. The bootstrap is the Amendment 4 scheme (B = 10,000, seed 0, joint item resampling), so the full-set numbers reproduce the Amendment 4 analysis.

## A1. Template integrity

Scored continuation token ids, computed as lm-eval does, compared item by item and option by option with T0. Base model run of each draw.

| Benchmark | Options checked per draw | Differ from T0 (T1 / T2 / T3 / T4 / F1–F5) | Context not a token prefix (boundary merge) |
|---|---|---|---|
| arc_easy | 9501 | 0 / 0 / 0 / 0 / 0+0+0+0+0 | 0 |
| boolq | 6540 | 0 / 0 / 0 / 0 / 0+0+0+0+0 | 0 |
| piqa | 3676 | 0 / 0 / 0 / 0 / 0+0+0+0+0 | 0 |
| openbookqa | 2000 | 0 / 0 / 0 / 0 / 0+0+0+0+0 | 0 |
| hellaswag | 40168 | 0 / 0 / 0 / 0 / 0+0+0+0+0 | 0 |

**Base accuracy per draw** (chance = mean 1/number of options). Flag: within 5 pp of chance, or more than 8 pp below T0.

| Benchmark | Chance | T0 | T1 | T2 | T3 | T4 | F1 | F2 | F3 | F4 | F5 | Flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arc_easy | 25.0% | 77.9% | 73.9% | 74.7% | 78.4% | 80.2% | 84.8% | 84.7% | 85.2% | 84.8% | 85.0% | none |
| boolq | 50.0% | 85.4% | 86.0% | 83.6% | 86.3% | 83.9% | 87.1% | 86.9% | 86.6% | 86.5% | 88.1% | none |
| piqa | 50.0% | 80.9% | 81.4% | 81.1% | 81.0% | 80.7% | 81.6% | 82.1% | 82.7% | 83.1% | 82.9% | none |
| openbookqa | 25.0% | 46.2% | 47.6% | 44.0% | 45.6% | 46.4% | 46.6% | 43.6% | 48.2% | 46.4% | 49.2% | none |
| hellaswag | 25.0% | 78.8% | 78.4% | 78.3% | 78.9% | 77.0% | 77.5% | 79.6% | 79.5% | 79.5% | 79.7% | none |

**A1 gate: PASS.** Continuation tokens identical across all templates and draws: True. Accuracy flags: none.

## A2–A5. Verdicts, robustness, equivalence, flip definition

The noise floor is reported as the **maximum** of the 20 observed same-variant pairs (10 base and 10 quantized), not as a 95th percentile: with 5 draws, the "95th percentile" of 20 pair values is essentially their maximum. The pre-registered verdict (BEYOND / WITHIN / INCONCLUSIVE) still uses the 95th percentile as written.

**A3, median-based counts (primary descriptive):** compression median < noise median in **14/15 cells for templates** and **15/15 for few-shot** (AllFlips: 14/15 and 14/15). Verdicts as written: BEYOND in 0/15 (templates), 0/15 (few-shot). Equivalent to noise: 15/15 (templates), 15/15 (few-shot).

| Benchmark | Method | Src | Compression median | Noise median / max | Comp < noise median | Verdict (as written) | S = comp − P95 [95% CI] | Equivalent to noise (90% CI of comp − median < Q3 − median) | AllFlips: comp / noise median, verdict |
|---|---|---|---|---|---|---|---|---|---|
| arc_easy | gptq | A | 8.92% | 9.32% / 13.34% | yes | WITHIN NOISE | -4.22 pp [-5.56, -3.30] | EQUIVALENT | 10.56% / 11.15%, WITHIN NOISE |
| arc_easy | gptq | B | 5.47% | 5.60% / 6.73% | yes | WITHIN NOISE | -1.18 pp [-1.99, -0.55] | EQUIVALENT | 6.57% / 6.52%, WITHIN NOISE |
| arc_easy | awq | A | 5.60% | 9.03% / 11.78% | yes | WITHIN NOISE | -5.59 pp [-6.50, -4.37] | EQUIVALENT | 6.94% / 10.48%, WITHIN NOISE |
| arc_easy | awq | B | 3.91% | 5.01% / 6.06% | yes | WITHIN NOISE | -1.99 pp [-2.96, -1.47] | EQUIVALENT | 4.67% / 6.12%, WITHIN NOISE |
| arc_easy | bnb4 | A | 5.26% | 9.28% / 12.16% | yes | WITHIN NOISE | -5.94 pp [-7.26, -5.31] | EQUIVALENT | 6.40% / 10.80%, WITHIN NOISE |
| arc_easy | bnb4 | B | 3.70% | 5.26% / 6.31% | yes | WITHIN NOISE | -2.37 pp [-3.33, -1.99] | EQUIVALENT | 4.38% / 6.17%, WITHIN NOISE |
| boolq | gptq | A | 7.37% | 8.21% / 14.56% | yes | WITHIN NOISE | -6.55 pp [-7.65, -5.45] | EQUIVALENT | 7.37% / 8.21%, WITHIN NOISE |
| boolq | gptq | B | 5.02% | 5.76% / 10.00% | yes | WITHIN NOISE | -3.27 pp [-4.31, -2.53] | EQUIVALENT | 5.02% / 5.76%, WITHIN NOISE |
| boolq | awq | A | 4.43% | 8.29% / 12.75% | yes | WITHIN NOISE | -7.68 pp [-8.65, -6.54] | EQUIVALENT | 4.43% / 8.29%, WITHIN NOISE |
| boolq | awq | B | 4.43% | 5.49% / 7.49% | yes | WITHIN NOISE | -2.91 pp [-3.62, -2.24] | EQUIVALENT | 4.43% / 5.49%, WITHIN NOISE |
| boolq | bnb4 | A | 4.62% | 8.18% / 11.16% | yes | WITHIN NOISE | -6.22 pp [-7.19, -5.37] | EQUIVALENT | 4.62% / 8.18%, WITHIN NOISE |
| boolq | bnb4 | B | 3.64% | 5.55% / 8.26% | yes | WITHIN NOISE | -4.56 pp [-5.21, -3.65] | EQUIVALENT | 3.64% / 5.55%, WITHIN NOISE |
| piqa | gptq | A | 4.84% | 5.22% / 6.42% | yes | WITHIN NOISE | -1.32 pp [-2.40, -0.71] | EQUIVALENT | 4.84% / 5.22%, WITHIN NOISE |
| piqa | gptq | B | 4.30% | 4.57% / 5.98% | yes | WITHIN NOISE | -1.38 pp [-2.40, -0.82] | EQUIVALENT | 4.30% / 4.57%, WITHIN NOISE |
| piqa | awq | A | 3.86% | 5.06% / 6.20% | yes | WITHIN NOISE | -1.93 pp [-3.14, -1.42] | EQUIVALENT | 3.86% / 5.06%, WITHIN NOISE |
| piqa | awq | B | 3.05% | 4.65% / 7.07% | yes | WITHIN NOISE | -3.61 pp [-4.65, -2.79] | EQUIVALENT | 3.05% / 4.65%, WITHIN NOISE |
| piqa | bnb4 | A | 3.37% | 5.11% / 6.15% | yes | WITHIN NOISE | -2.72 pp [-3.77, -2.02] | EQUIVALENT | 3.37% / 5.11%, WITHIN NOISE |
| piqa | bnb4 | B | 2.99% | 4.73% / 6.80% | yes | WITHIN NOISE | -3.50 pp [-4.52, -2.66] | EQUIVALENT | 2.99% / 4.73%, WITHIN NOISE |
| openbookqa | gptq | A | 7.20% | 12.50% / 15.60% | yes | WITHIN NOISE | -8.21 pp [-11.05, -6.20] | EQUIVALENT | 10.80% / 17.90%, WITHIN NOISE |
| openbookqa | gptq | B | 6.60% | 9.00% / 11.20% | yes | WITHIN NOISE | -4.03 pp [-6.98, -2.84] | EQUIVALENT | 9.20% / 13.40%, WITHIN NOISE |
| openbookqa | awq | A | 6.40% | 13.10% / 16.60% | yes | WITHIN NOISE | -10.01 pp [-13.06, -8.01] | EQUIVALENT | 8.80% / 17.70%, WITHIN NOISE |
| openbookqa | awq | B | 4.80% | 8.40% / 11.00% | yes | WITHIN NOISE | -5.82 pp [-8.03, -4.46] | EQUIVALENT | 7.20% / 12.70%, WITHIN NOISE |
| openbookqa | bnb4 | A | 5.40% | 12.70% / 15.60% | yes | WITHIN NOISE | -10.01 pp [-13.01, -8.10] | EQUIVALENT | 8.00% / 17.80%, WITHIN NOISE |
| openbookqa | bnb4 | B | 4.20% | 8.90% / 10.80% | yes | WITHIN NOISE | -6.41 pp [-9.00, -5.06] | EQUIVALENT | 6.00% / 13.60%, WITHIN NOISE |
| hellaswag | gptq | A | 4.41% | 3.57% / 5.73% | no | WITHIN NOISE | -1.31 pp [-1.79, -1.01] | EQUIVALENT | 5.24% / 4.39%, WITHIN NOISE |
| hellaswag | gptq | B | 3.92% | 4.56% / 6.87% | yes | WITHIN NOISE | -2.92 pp [-3.40, -2.49] | EQUIVALENT | 4.53% / 5.48%, WITHIN NOISE |
| hellaswag | awq | A | 2.99% | 3.35% / 5.88% | yes | WITHIN NOISE | -2.87 pp [-3.25, -2.48] | EQUIVALENT | 3.64% / 4.06%, WITHIN NOISE |
| hellaswag | awq | B | 2.94% | 4.32% / 6.71% | yes | WITHIN NOISE | -3.57 pp [-4.04, -3.24] | EQUIVALENT | 3.54% / 5.22%, WITHIN NOISE |
| hellaswag | bnb4 | A | 3.24% | 3.34% / 5.73% | yes | WITHIN NOISE | -2.49 pp [-2.90, -2.09] | EQUIVALENT | 3.98% / 4.03%, WITHIN NOISE |
| hellaswag | bnb4 | B | 3.10% | 4.55% / 6.65% | yes | WITHIN NOISE | -3.31 pp [-3.86, -3.01] | EQUIVALENT | 3.66% / 5.44%, WITHIN NOISE |

**A4, verdict audit:** cells where compression lies between the noise median and the 95th percentile:

- hellaswag gptq templates: compression 4.41%, noise median 3.57%, P95 5.73%; S 95% CI [-1.792, -1.007] pp, Holm p 1. Under the written rule (WITHIN if compression ≤ median or CI upper ≤ 0): **WITHIN NOISE**. Equivalence (90% CI of comp − median [+0.52, +1.09] pp vs Q3 − median 1.97 pp): **EQUIVALENT**.

**A2, leave-one-out:** verdicts recomputed with each draw dropped (4 draws, 12 noise pairs per variant), with Holm over 15 cells each time.

| Dropped draw | Verdicts changed vs full set (of 15) | BEYOND / WITHIN / INCONCLUSIVE | Comp < noise median (of 15) |
|---|---|---|---|
| T0 | 0 | 0 / 15 / 0 | 15 |
| T1 | 0 | 0 / 15 / 0 | 12 |
| T2 | 0 | 0 / 15 / 0 | 15 |
| T3 | 0 | 0 / 15 / 0 | 15 |
| T4 | 2 | 1 / 13 / 1 | 10 |
| F1 | 0 | 0 / 15 / 0 | 14 |
| F2 | 0 | 0 / 15 / 0 | 14 |
| F3 | 0 | 0 / 15 / 0 | 15 |
| F4 | 0 | 0 / 15 / 0 | 14 |
| F5 | 0 | 0 / 15 / 0 | 15 |

**A5, flip definition:** in Amendment 4 both the compression flips and the noise flips were **correctness flips** (correct ↔ incorrect), the pre-specified Amendment 4 definition, so the two are like for like. They are not "any change of the argmax"; that version (AllFlips) is given in the table above for both. On BoolQ and PIQA (2 options) the two definitions coincide.

## A6. Hardware (batch-size) noise: which number

- **The figure in the Amendment 4 report** is the mean over the 20 (benchmark × variant) combinations of the main study's batch-size grid, for base, GPTQ-s0, AWQ-s0 and NF4. For each combination it is the mean over its batch-size pairs of the **correctness-flip rate**, token-mean scoring (`results/numeric_floor`).
  - Value: **0.08%**, the mean of the five per-benchmark values in the first column below.
- **The main study's definition** is the registered numeric floor: per benchmark, the 95th percentile of the pooled **AllFlips** rates over all configuration pairs of the same variant, token-mean (preregistration section 6.3).

| Benchmark | Correctness flips, mean over pairs (A4 report) | Correctness flips, max pair | AllFlips, max pair | **Registered floor (AllFlips P95)** |
|---|---|---|---|---|
| arc_easy | 0.073% | 0.210% | 0.253% | **0.200%** |
| boolq | 0.092% | 0.183% | 0.183% | **0.183%** |
| piqa | 0.080% | 0.218% | 0.218% | **0.163%** |
| openbookqa | 0.092% | 0.400% | 0.600% | **0.400%** |
| hellaswag | 0.060% | 0.100% | 0.110% | **0.100%** |

**Recommendation:** use the registered floor (AllFlips P95, token-mean), 0.10%–0.40% by benchmark, everywhere in the paper. It is the number the confirmatory tests used.

## A7. Direction of the compression effect

Δ = quant − base on the same draw, averaged over all 10 draws (T0–T4, F1–F5). The 95% CI is a paired item bootstrap (B = 10,000). The sign-flip test is exact over the 10 per-draw deltas (2^10 sign patterns). Holm is over the 15 cells, per metric.

| Benchmark | Method | Δ accuracy [95% CI] | sign-flip p (Holm) | Δ Brier [95% CI] | p (Holm) | Δ NLL [95% CI] | p (Holm) |
|---|---|---|---|---|---|---|---|
| arc_easy | gptq | -2.22 pp [-2.77, -1.68] | 0.00195 (0.0293) | +0.0233 [+0.0194, +0.0271] | 0.0293 | +0.0429 [+0.0356, +0.0505] | 0.0293 |
| arc_easy | awq | -1.30 pp [-1.74, -0.85] | 0.00391 (0.0293) | +0.0180 [+0.0152, +0.0209] | 0.0293 | +0.0325 [+0.0270, +0.0380] | 0.0293 |
| arc_easy | bnb4 | -0.79 pp [-1.20, -0.40] | 0.00586 (0.0352) | +0.0042 [+0.0016, +0.0068] | 0.0586 | +0.0053 [+0.0005, +0.0102] | 0.172 |
| boolq | gptq | -0.67 pp [-1.09, -0.23] | 0.0137 (0.0684) | +0.0060 [+0.0007, +0.0111] | 0.0293 | +0.0014 [-0.0082, +0.0105] | 1 |
| boolq | awq | -1.08 pp [-1.43, -0.73] | 0.00195 (0.0293) | +0.0143 [+0.0104, +0.0183] | 0.0293 | +0.0243 [+0.0174, +0.0312] | 0.0293 |
| boolq | bnb4 | -0.43 pp [-0.77, -0.08] | 0.0859 (0.344) | +0.0038 [-0.0001, +0.0076] | 0.352 | -0.0014 [-0.0084, +0.0055] | 1 |
| piqa | gptq | -0.88 pp [-1.39, -0.35] | 0.00195 (0.0293) | +0.0053 [+0.0032, +0.0073] | 0.0293 | +0.0056 [+0.0031, +0.0081] | 0.0293 |
| piqa | awq | -0.14 pp [-0.57, +0.28] | 0.318 (0.803) | +0.0045 [+0.0029, +0.0060] | 0.0293 | +0.0048 [+0.0029, +0.0067] | 0.0293 |
| piqa | bnb4 | -0.87 pp [-1.29, -0.44] | 0.00195 (0.0293) | +0.0036 [+0.0021, +0.0051] | 0.0293 | +0.0037 [+0.0020, +0.0055] | 0.0293 |
| openbookqa | gptq | -1.76 pp [-2.88, -0.68] | 0.00195 (0.0293) | +0.0199 [+0.0104, +0.0296] | 0.0293 | +0.0464 [+0.0252, +0.0681] | 0.0293 |
| openbookqa | awq | -0.50 pp [-1.40, +0.40] | 0.268 (0.803) | +0.0103 [+0.0038, +0.0166] | 0.0293 | +0.0202 [+0.0060, +0.0345] | 0.0293 |
| openbookqa | bnb4 | -0.16 pp [-0.98, +0.70] | 0.768 (0.803) | +0.0034 [-0.0030, +0.0099] | 0.352 | +0.0081 [-0.0076, +0.0238] | 0.973 |
| hellaswag | gptq | -1.87 pp [-2.11, -1.63] | 0.00195 (0.0293) | +0.0151 [+0.0145, +0.0157] | 0.0293 | +0.0242 [+0.0232, +0.0252] | 0.0293 |
| hellaswag | awq | -0.68 pp [-0.87, -0.49] | 0.00195 (0.0293) | +0.0074 [+0.0069, +0.0079] | 0.0293 | +0.0121 [+0.0113, +0.0129] | 0.0293 |
| hellaswag | bnb4 | -0.78 pp [-0.98, -0.58] | 0.00195 (0.0293) | +0.0075 [+0.0070, +0.0080] | 0.0293 | +0.0118 [+0.0110, +0.0127] | 0.0293 |

**Pooled over the 15 cells:** Δ accuracy -0.94 pp [-1.12, -0.77], Δ Brier +0.0098 [+0.0085, +0.0110], Δ NLL +0.0161 [+0.0136, +0.0188].

**Reference, base-model draw vs draw** (all within-source pairs, later minus earlier draw; the sign has no meaning): 

- arc_easy: signed +0.96 pp [+0.64, +1.27], mean |Δ| 1.75 pp
- boolq: signed -0.12 pp [-0.38, +0.15], mean |Δ| 1.13 pp
- piqa: signed +0.27 pp [-0.05, +0.59], mean |Δ| 0.54 pp
- openbookqa: signed +0.64 pp [-0.24, +1.54], mean |Δ| 2.10 pp
- hellaswag: signed +0.11 pp [-0.02, +0.24], mean |Δ| 0.87 pp

**In one sentence:** compression lowers accuracy by 0.94 pp [0.77, 1.12] on average (negative in 15/15 cells, significant after Holm in 10/15); template/exemplar changes average +0.37 pp signed but 1.28 pp in absolute size.

Note: with 10 draws the exact sign-flip test cannot reach p below 2/1024 ≈ 0.002 (two-sided), so after Holm over 15 cells the smallest attainable adjusted p is about 0.029.

## A8. Independent re-computation (separate script)

- A1 boolq: continuation token ids by an offset-based method identical across 10 draws: True (JSON reports 0 differing options)
- A7 boolq gptq Δcorrect: recomputed -0.006667 (sign-flip p 0.0137), checks JSON -0.006667 (p 0.0137): match
- A7 boolq gptq Δbrier: recomputed +0.006009 (sign-flip p 0.0039), checks JSON +0.006009 (p 0.0039): match
- A7 boolq gptq Δnll: recomputed +0.001378 (sign-flip p 0.7500), checks JSON +0.001378 (p 0.7500): match
- A4 boolq gptq source B: compression median 0.05015, noise median 0.05765, P95 0.08286, max 0.10000 vs checks JSON 0.05015 / 0.05765 / 0.08286 / 0.10000: match
- A4 boolq gptq source B: S 95% CI by direct index resampling [-0.04315, -0.02529] vs checks JSON [-0.04315, -0.02529]: match
- A1 piqa: continuation token ids by an offset-based method identical across 10 draws: True (JSON reports 0 differing options)
- A7 piqa bnb4 Δcorrect: recomputed -0.008651 (sign-flip p 0.0020), checks JSON -0.008651 (p 0.0020): match
- A7 piqa bnb4 Δbrier: recomputed +0.003573 (sign-flip p 0.0020), checks JSON +0.003573 (p 0.0020): match
- A7 piqa bnb4 Δnll: recomputed +0.003740 (sign-flip p 0.0020), checks JSON +0.003740 (p 0.0020): match
- A4 piqa bnb4 source B: compression median 0.02992, noise median 0.04733, P95 0.06491, max 0.06801 vs checks JSON 0.02992 / 0.04733 / 0.06491 / 0.06801: match
- A4 piqa bnb4 source B: S 95% CI by direct index resampling [-0.04521, -0.02663] vs checks JSON [-0.04521, -0.02663]: match

**A8: ALL MATCH**

