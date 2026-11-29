# Amendment 4 checks (Qwen2.5-7B-Instruct): validity checks and direction analysis (EXPLORATORY)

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
| arc_easy | 25.0% | 79.5% | 80.9% | 74.0% | 75.6% | 83.7% | 86.3% | 87.4% | 86.2% | 84.0% | 87.0% | none |
| boolq | 50.0% | 86.4% | 86.6% | 85.6% | 86.1% | 85.8% | 87.4% | 87.2% | 85.9% | 86.9% | 87.2% | none |
| piqa | 50.0% | 80.8% | 80.8% | 79.2% | 80.1% | 80.0% | 79.8% | 80.0% | 80.8% | 80.1% | 80.7% | none |
| openbookqa | 25.0% | 46.2% | 50.2% | 46.2% | 51.6% | 51.6% | 51.0% | 52.0% | 49.2% | 44.2% | 50.2% | none |
| hellaswag | 25.0% | 79.5% | 78.6% | 79.5% | 79.7% | 77.6% | 78.5% | 80.0% | 79.3% | 79.6% | 79.8% | none |

**A1 gate: PASS.** Continuation tokens identical across all templates and draws: True. Accuracy flags: none.

## A2–A5. Verdicts, robustness, equivalence, flip definition

The noise floor is reported as the **maximum** of the 20 observed same-variant pairs (10 base and 10 quantized), not as a 95th percentile: with 5 draws, the "95th percentile" of 20 pair values is essentially their maximum. The pre-registered verdict (BEYOND / WITHIN / INCONCLUSIVE) still uses the 95th percentile as written.

**A3, median-based counts (primary descriptive):** compression median < noise median in **15/15 cells for templates** and **13/15 for few-shot** (AllFlips: 15/15 and 13/15). Verdicts as written: BEYOND in 0/15 (templates), 0/15 (few-shot). Equivalent to noise: 15/15 (templates), 13/15 (few-shot).

| Benchmark | Method | Src | Compression median | Noise median / max | Comp < noise median | Verdict (as written) | S = comp − P95 [95% CI] | Equivalent to noise (90% CI of comp − median < Q3 − median) | AllFlips: comp / noise median, verdict |
|---|---|---|---|---|---|---|---|---|---|
| arc_easy | gptq | A | 7.58% | 11.78% / 14.73% | yes | WITHIN NOISE | -6.80 pp [-8.10, -5.76] | EQUIVALENT | 9.13% / 13.78%, WITHIN NOISE |
| arc_easy | gptq | B | 4.59% | 5.03% / 7.58% | yes | WITHIN NOISE | -2.47 pp [-3.46, -1.68] | EQUIVALENT | 5.64% / 5.74%, WITHIN NOISE |
| arc_easy | awq | A | 6.73% | 12.44% / 17.42% | yes | WITHIN NOISE | -8.93 pp [-10.32, -7.54] | EQUIVALENT | 7.91% / 14.58%, WITHIN NOISE |
| arc_easy | awq | B | 4.38% | 5.01% / 7.53% | yes | WITHIN NOISE | -2.60 pp [-3.52, -1.80] | EQUIVALENT | 5.22% / 5.74%, WITHIN NOISE |
| arc_easy | bnb4 | A | 6.44% | 12.31% / 16.29% | yes | WITHIN NOISE | -9.61 pp [-10.66, -8.16] | EQUIVALENT | 7.70% / 14.48%, WITHIN NOISE |
| arc_easy | bnb4 | B | 4.21% | 4.97% / 8.29% | yes | WITHIN NOISE | -3.16 pp [-4.31, -2.37] | EQUIVALENT | 4.84% / 5.98%, WITHIN NOISE |
| boolq | gptq | A | 4.19% | 5.17% / 7.74% | yes | WITHIN NOISE | -3.52 pp [-4.16, -2.42] | EQUIVALENT | 4.19% / 5.17%, WITHIN NOISE |
| boolq | gptq | B | 3.98% | 3.52% / 5.23% | no | WITHIN NOISE | -0.38 pp [-1.20, -0.08] | not shown | 3.98% / 3.52%, WITHIN NOISE |
| boolq | awq | A | 3.73% | 4.63% / 6.51% | yes | WITHIN NOISE | -2.72 pp [-3.50, -2.17] | EQUIVALENT | 3.73% / 4.63%, WITHIN NOISE |
| boolq | awq | B | 3.18% | 3.36% / 4.43% | yes | WITHIN NOISE | -1.02 pp [-1.60, -0.55] | EQUIVALENT | 3.18% / 3.36%, WITHIN NOISE |
| boolq | bnb4 | A | 3.76% | 4.94% / 6.85% | yes | WITHIN NOISE | -2.80 pp [-3.75, -2.35] | EQUIVALENT | 3.76% / 4.94%, WITHIN NOISE |
| boolq | bnb4 | B | 3.49% | 3.36% / 4.19% | no | WITHIN NOISE | -0.65 pp [-1.29, -0.21] | not shown | 3.49% / 3.36%, WITHIN NOISE |
| piqa | gptq | A | 5.82% | 7.70% / 8.76% | yes | WITHIN NOISE | -2.78 pp [-4.15, -2.29] | EQUIVALENT | 5.82% / 7.70%, WITHIN NOISE |
| piqa | gptq | B | 6.26% | 7.56% / 8.71% | yes | WITHIN NOISE | -2.29 pp [-3.70, -1.80] | EQUIVALENT | 6.26% / 7.56%, WITHIN NOISE |
| piqa | awq | A | 5.55% | 7.83% / 8.87% | yes | WITHIN NOISE | -3.27 pp [-4.47, -2.63] | EQUIVALENT | 5.55% / 7.83%, WITHIN NOISE |
| piqa | awq | B | 6.37% | 7.51% / 8.71% | yes | WITHIN NOISE | -2.34 pp [-3.48, -1.52] | EQUIVALENT | 6.37% / 7.51%, WITHIN NOISE |
| piqa | bnb4 | A | 4.52% | 7.75% / 8.98% | yes | WITHIN NOISE | -4.10 pp [-5.57, -3.70] | EQUIVALENT | 4.52% / 7.75%, WITHIN NOISE |
| piqa | bnb4 | B | 5.33% | 7.59% / 8.54% | yes | WITHIN NOISE | -3.11 pp [-4.14, -2.31] | EQUIVALENT | 5.33% / 7.59%, WITHIN NOISE |
| openbookqa | gptq | A | 6.80% | 16.60% / 20.40% | yes | WITHIN NOISE | -13.22 pp [-16.23, -10.45] | EQUIVALENT | 10.20% / 24.30%, WITHIN NOISE |
| openbookqa | gptq | B | 5.80% | 12.40% / 14.20% | yes | WITHIN NOISE | -8.21 pp [-11.00, -6.42] | EQUIVALENT | 9.00% / 18.30%, WITHIN NOISE |
| openbookqa | awq | A | 6.00% | 16.80% / 19.40% | yes | WITHIN NOISE | -13.40 pp [-16.20, -10.50] | EQUIVALENT | 10.00% / 24.60%, WITHIN NOISE |
| openbookqa | awq | B | 6.60% | 12.40% / 16.00% | yes | WITHIN NOISE | -8.26 pp [-11.49, -6.63] | EQUIVALENT | 10.20% / 18.00%, WITHIN NOISE |
| openbookqa | bnb4 | A | 6.20% | 16.80% / 21.00% | yes | WITHIN NOISE | -13.28 pp [-16.91, -10.91] | EQUIVALENT | 8.80% / 24.60%, WITHIN NOISE |
| openbookqa | bnb4 | B | 6.60% | 12.60% / 14.00% | yes | WITHIN NOISE | -7.40 pp [-10.46, -6.22] | EQUIVALENT | 10.40% / 18.50%, WITHIN NOISE |
| hellaswag | gptq | A | 3.57% | 6.04% / 8.64% | yes | WITHIN NOISE | -4.96 pp [-5.37, -4.41] | EQUIVALENT | 4.23% / 7.39%, WITHIN NOISE |
| hellaswag | gptq | B | 3.27% | 4.78% / 6.84% | yes | WITHIN NOISE | -3.51 pp [-3.94, -3.04] | EQUIVALENT | 3.78% / 5.60%, WITHIN NOISE |
| hellaswag | awq | A | 3.31% | 5.79% / 8.64% | yes | WITHIN NOISE | -5.08 pp [-5.64, -4.70] | EQUIVALENT | 3.87% / 7.00%, WITHIN NOISE |
| hellaswag | awq | B | 3.27% | 4.90% / 7.10% | yes | WITHIN NOISE | -3.60 pp [-4.16, -3.27] | EQUIVALENT | 3.79% / 5.66%, WITHIN NOISE |
| hellaswag | bnb4 | A | 3.22% | 6.02% / 8.97% | yes | WITHIN NOISE | -5.44 pp [-5.99, -4.99] | EQUIVALENT | 3.77% / 7.22%, WITHIN NOISE |
| hellaswag | bnb4 | B | 2.97% | 4.93% / 6.98% | yes | WITHIN NOISE | -3.85 pp [-4.31, -3.46] | EQUIVALENT | 3.44% / 5.74%, WITHIN NOISE |

**A4, verdict audit:** cells where compression lies between the noise median and the 95th percentile:

- boolq gptq few-shot: compression 3.98%, noise median 3.52%, P95 4.36%; S 95% CI [-1.196, -0.078] pp, Holm p 1. Under the written rule (WITHIN if compression ≤ median or CI upper ≤ 0): **WITHIN NOISE**. Equivalence (90% CI of comp − median [+0.03, +0.78] pp vs Q3 − median 0.67 pp): **not shown equivalent**.
- boolq bnb4 few-shot: compression 3.49%, noise median 3.36%, P95 4.13%; S 95% CI [-1.287, -0.211] pp, Holm p 1. Under the written rule (WITHIN if compression ≤ median or CI upper ≤ 0): **WITHIN NOISE**. Equivalence (90% CI of comp − median [-0.28, +0.44] pp vs Q3 − median 0.38 pp): **not shown equivalent**.

**A2, leave-one-out:** verdicts recomputed with each draw dropped (4 draws, 12 noise pairs per variant), with Holm over 15 cells each time.

| Dropped draw | Verdicts changed vs full set (of 15) | BEYOND / WITHIN / INCONCLUSIVE | Comp < noise median (of 15) |
|---|---|---|---|
| T0 | 0 | 0 / 15 / 0 | 15 |
| T1 | 0 | 0 / 15 / 0 | 15 |
| T2 | 0 | 0 / 15 / 0 | 15 |
| T3 | 0 | 0 / 15 / 0 | 15 |
| T4 | 0 | 0 / 15 / 0 | 15 |
| F1 | 0 | 0 / 15 / 0 | 13 |
| F2 | 0 | 0 / 15 / 0 | 13 |
| F3 | 2 | 0 / 13 / 2 | 12 |
| F4 | 1 | 0 / 14 / 1 | 13 |
| F5 | 0 | 0 / 15 / 0 | 13 |

**A5, flip definition:** in Amendment 4 both the compression flips and the noise flips were **correctness flips** (correct ↔ incorrect), the pre-specified Amendment 4 definition, so the two are like for like. They are not "any change of the argmax"; that version (AllFlips) is given in the table above for both. On BoolQ and PIQA (2 options) the two definitions coincide.

## A6. Hardware (batch-size) noise: which number

- **The figure in the Amendment 4 report** is the mean over the 20 (benchmark × variant) combinations of the main study's batch-size grid, for base, GPTQ-s0, AWQ-s0 and NF4. For each combination it is the mean over its batch-size pairs of the **correctness-flip rate**, token-mean scoring (`results/numeric_floor`).
  - Value: **0.06%**, the mean of the five per-benchmark values in the first column below.
- **The main study's definition** is the registered numeric floor: per benchmark, the 95th percentile of the pooled **AllFlips** rates over all configuration pairs of the same variant, token-mean (preregistration section 6.3).

| Benchmark | Correctness flips, mean over pairs (A4 report) | Correctness flips, max pair | AllFlips, max pair | **Registered floor (AllFlips P95)** |
|---|---|---|---|---|
| arc_easy | 0.121% | 0.210% | 0.253% | **0.240%** |
| boolq | 0.046% | 0.092% | 0.092% | **0.087%** |
| piqa | 0.082% | 0.163% | 0.163% | **0.163%** |
| openbookqa | 0.000% | 0.000% | 0.200% | **0.200%** |
| hellaswag | 0.043% | 0.080% | 0.100% | **0.080%** |

**Recommendation:** use the registered floor (AllFlips P95, token-mean), 0.08%–0.24% by benchmark, everywhere in the paper. It is the number the confirmatory tests used.

## A7. Direction of the compression effect

Δ = quant − base on the same draw, averaged over all 10 draws (T0–T4, F1–F5). The 95% CI is a paired item bootstrap (B = 10,000). The sign-flip test is exact over the 10 per-draw deltas (2^10 sign patterns). Holm is over the 15 cells, per metric.

| Benchmark | Method | Δ accuracy [95% CI] | sign-flip p (Holm) | Δ Brier [95% CI] | p (Holm) | Δ NLL [95% CI] | p (Holm) |
|---|---|---|---|---|---|---|---|
| arc_easy | gptq | -0.55 pp [-1.01, -0.09] | 0.0742 (0.371) | +0.0093 [+0.0056, +0.0131] | 0.135 | +0.0195 [+0.0113, +0.0280] | 0.109 |
| arc_easy | awq | -1.12 pp [-1.56, -0.69] | 0.00391 (0.043) | +0.0148 [+0.0115, +0.0180] | 0.0293 | +0.0275 [+0.0207, +0.0341] | 0.0469 |
| arc_easy | bnb4 | -1.07 pp [-1.48, -0.67] | 0.0332 (0.232) | +0.0143 [+0.0112, +0.0174] | 0.102 | +0.0312 [+0.0248, +0.0378] | 0.105 |
| boolq | gptq | -0.98 pp [-1.37, -0.59] | 0.00195 (0.0293) | +0.0179 [+0.0109, +0.0247] | 0.0293 | +0.0415 [+0.0032, +0.0804] | 0.205 |
| boolq | awq | -0.46 pp [-0.79, -0.11] | 0.0117 (0.105) | +0.0088 [+0.0028, +0.0147] | 0.0469 | -0.0289 [-0.0627, +0.0038] | 0.219 |
| boolq | bnb4 | -0.34 pp [-0.67, -0.01] | 0.041 (0.246) | +0.0046 [-0.0010, +0.0102] | 0.219 | -0.0791 [-0.1122, -0.0467] | 0.0469 |
| piqa | gptq | -0.29 pp [-0.83, +0.27] | 0.168 (0.672) | +0.0039 [+0.0010, +0.0068] | 0.0293 | +0.0046 [+0.0007, +0.0086] | 0.0469 |
| piqa | awq | -1.21 pp [-1.75, -0.69] | 0.00781 (0.0781) | +0.0087 [+0.0060, +0.0113] | 0.0293 | +0.0103 [+0.0066, +0.0140] | 0.0469 |
| piqa | bnb4 | -0.05 pp [-0.53, +0.43] | 0.793 (1) | +0.0040 [+0.0016, +0.0064] | 0.0469 | +0.0056 [+0.0023, +0.0088] | 0.0469 |
| openbookqa | gptq | -0.48 pp [-1.42, +0.48] | 0.23 (0.691) | +0.0164 [+0.0066, +0.0258] | 0.0293 | +0.0333 [+0.0088, +0.0584] | 0.0469 |
| openbookqa | awq | -1.14 pp [-2.14, -0.12] | 0.0156 (0.125) | +0.0202 [+0.0111, +0.0292] | 0.0293 | +0.0313 [+0.0107, +0.0518] | 0.105 |
| openbookqa | bnb4 | -0.24 pp [-1.14, +0.68] | 0.633 (1) | +0.0048 [-0.0030, +0.0126] | 0.268 | +0.0200 [+0.0011, +0.0389] | 0.205 |
| hellaswag | gptq | -1.15 pp [-1.35, -0.95] | 0.00195 (0.0293) | +0.0128 [+0.0122, +0.0134] | 0.0293 | +0.0209 [+0.0199, +0.0219] | 0.0293 |
| hellaswag | awq | -0.73 pp [-0.91, -0.56] | 0.00195 (0.0293) | +0.0064 [+0.0059, +0.0070] | 0.0293 | +0.0101 [+0.0092, +0.0111] | 0.0293 |
| hellaswag | bnb4 | -0.97 pp [-1.15, -0.80] | 0.00195 (0.0293) | +0.0091 [+0.0086, +0.0096] | 0.0293 | +0.0148 [+0.0139, +0.0156] | 0.0293 |

**Pooled over the 15 cells:** Δ accuracy -0.72 pp [-0.89, -0.54], Δ Brier +0.0104 [+0.0088, +0.0119], Δ NLL +0.0108 [+0.0051, +0.0164].

**Reference, base-model draw vs draw** (all within-source pairs, later minus earlier draw; the sign has no meaning): 

- arc_easy: signed +0.10 pp [-0.25, +0.45], mean |Δ| 3.22 pp
- boolq: signed -0.20 pp [-0.41, +0.02], mean |Δ| 0.57 pp
- piqa: signed -0.04 pp [-0.43, +0.34], mean |Δ| 0.67 pp
- openbookqa: signed +0.28 pp [-0.78, +1.32], mean |Δ| 3.36 pp
- hellaswag: signed -0.06 pp [-0.21, +0.09], mean |Δ| 0.85 pp

**In one sentence:** compression lowers accuracy by 0.72 pp [0.54, 0.89] on average (negative in 15/15 cells, significant after Holm in 5/15); template/exemplar changes average +0.02 pp signed but 1.73 pp in absolute size.

Note: with 10 draws the exact sign-flip test cannot reach p below 2/1024 ≈ 0.002 (two-sided), so after Holm over 15 cells the smallest attainable adjusted p is about 0.029.

## A8. Independent re-computation (separate script)

- A1 boolq: continuation token ids by an offset-based method identical across 10 draws: True (JSON reports 0 differing options)
- A7 boolq gptq Δcorrect: recomputed -0.009786 (sign-flip p 0.0020), checks JSON -0.009786 (p 0.0020): match
- A7 boolq gptq Δbrier: recomputed +0.017860 (sign-flip p 0.0020), checks JSON +0.017860 (p 0.0020): match
- A7 boolq gptq Δnll: recomputed +0.041462 (sign-flip p 0.0879), checks JSON +0.041462 (p 0.0879): match
- A4 boolq gptq source B: compression median 0.03976, noise median 0.03517, P95 0.04358, max 0.05229 vs checks JSON 0.03976 / 0.03517 / 0.04358 / 0.05229: match
- A4 boolq gptq source B: S 95% CI by direct index resampling [-0.01196, -0.00078] vs checks JSON [-0.01196, -0.00078]: match
- A1 piqa: continuation token ids by an offset-based method identical across 10 draws: True (JSON reports 0 differing options)
- A7 piqa bnb4 Δcorrect: recomputed -0.000544 (sign-flip p 0.7930), checks JSON -0.000544 (p 0.7930): match
- A7 piqa bnb4 Δbrier: recomputed +0.004012 (sign-flip p 0.0078), checks JSON +0.004012 (p 0.0078): match
- A7 piqa bnb4 Δnll: recomputed +0.005606 (sign-flip p 0.0059), checks JSON +0.005606 (p 0.0059): match
- A4 piqa bnb4 source B: compression median 0.05332, noise median 0.07590, P95 0.08439, max 0.08542 vs checks JSON 0.05332 / 0.07590 / 0.08439 / 0.08542: match
- A4 piqa bnb4 source B: S 95% CI by direct index resampling [-0.04140, -0.02312] vs checks JSON [-0.04140, -0.02312]: match

**A8: ALL MATCH**

