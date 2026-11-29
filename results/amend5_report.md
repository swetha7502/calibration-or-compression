# Amendment 5 results: Llama-3.1-8B-Instruct replication of Amendment 4 (EXPLORATORY)

Pre-specified in `docs/amendment5.md` (SHA-256 `6c659ac34285166be41dd796d9d21f1212e2a08c892ab3f1652f2adb5839b831`, written 2026-11-16 20:44:15 EST; unchanged since: True), after the Qwen results were known. Token-mean scoring (primary). Noise floors are given as the median and the **maximum** of the 20 same-variant draw pairs. The pre-registered verdict uses the 95th percentile as written in Amendment 4. Exploratory: no confirmatory decision depends on it.

## 1. Summary (Llama)

Compression flips 2.45%–10.86% of answers across draws (median of the per-cell medians 4.42%). The hardware (registered numeric) floor is 0.10%–0.40% by benchmark. Prompt-template noise: median 8.21%, maximum 11.78% (medians over 15 cells). Few-shot noise: median 5.26%, maximum 6.87%. Compression flips fewer answers than the median template switch in **14/15** cells and than the median exemplar switch in **15/15**. Verdicts as written: beyond template noise in 0/15 and beyond few-shot noise in 0/15. Equivalent to noise: 15/15 (templates), 15/15 (few-shot). Compression changes accuracy by -0.94 pp [-1.12, -0.77] pooled (negative in 15/15 cells, significant after Holm in 10/15). Base-model draw-to-draw changes average +0.37 pp signed and 1.28 pp in size.

## 2. Main table (Llama, token-mean)

| Benchmark | Method | Compression, templates [95% CI] | Compression, few-shot [95% CI] | Hardware floor (registered, AllFlips P95) | Template noise median / max | Few-shot noise median / max | Verdict A (p_Holm) | Verdict B (p_Holm) | Equivalent A / B |
|---|---|---|---|---|---|---|---|---|---|
| arc_easy | gptq | 8.92% [7.79%, 9.81%] | 5.47% [4.84%, 6.23%] | 0.200% | 9.32% / 13.34% | 5.60% / 6.73% | WITHIN NOISE (1) | WITHIN NOISE (1) | yes / yes |
| arc_easy | awq | 5.60% [5.05%, 6.61%] | 3.91% [3.24%, 4.46%] | 0.200% | 9.03% / 11.78% | 5.01% / 6.06% | WITHIN NOISE (1) | WITHIN NOISE (1) | yes / yes |
| arc_easy | bnb4 | 5.26% [4.55%, 5.85%] | 3.70% [3.16%, 4.21%] | 0.200% | 9.28% / 12.16% | 5.26% / 6.31% | WITHIN NOISE (1) | WITHIN NOISE (1) | yes / yes |
| boolq | gptq | 7.37% [6.67%, 8.07%] | 5.02% [4.34%, 5.50%] | 0.183% | 8.21% / 14.56% | 5.76% / 10.00% | WITHIN NOISE (1) | WITHIN NOISE (1) | yes / yes |
| boolq | awq | 4.43% [3.98%, 5.11%] | 4.43% [3.94%, 4.98%] | 0.183% | 8.29% / 12.75% | 5.49% / 7.49% | WITHIN NOISE (1) | WITHIN NOISE (1) | yes / yes |
| boolq | bnb4 | 4.62% [4.10%, 5.11%] | 3.64% [3.24%, 4.13%] | 0.183% | 8.18% / 11.16% | 5.55% / 8.26% | WITHIN NOISE (1) | WITHIN NOISE (1) | yes / yes |
| piqa | gptq | 4.84% [4.03%, 5.60%] | 4.30% [3.65%, 5.01%] | 0.163% | 5.22% / 6.42% | 4.57% / 5.98% | WITHIN NOISE (1) | WITHIN NOISE (1) | yes / yes |
| piqa | awq | 3.86% [3.05%, 4.52%] | 3.05% [2.45%, 3.59%] | 0.163% | 5.06% / 6.20% | 4.65% / 7.07% | WITHIN NOISE (1) | WITHIN NOISE (1) | yes / yes |
| piqa | bnb4 | 3.37% [2.67%, 4.13%] | 2.99% [2.45%, 3.59%] | 0.163% | 5.11% / 6.15% | 4.73% / 6.80% | WITHIN NOISE (1) | WITHIN NOISE (1) | yes / yes |
| openbookqa | gptq | 7.20% [5.60%, 9.00%] | 6.60% [4.80%, 8.00%] | 0.400% | 12.50% / 15.60% | 9.00% / 11.20% | WITHIN NOISE (1) | WITHIN NOISE (1) | yes / yes |
| openbookqa | awq | 6.40% [4.80%, 7.80%] | 4.80% [3.60%, 6.00%] | 0.400% | 13.10% / 16.60% | 8.40% / 11.00% | WITHIN NOISE (1) | WITHIN NOISE (1) | yes / yes |
| openbookqa | bnb4 | 5.40% [4.20%, 6.80%] | 4.20% [3.20%, 5.60%] | 0.400% | 12.70% / 15.60% | 8.90% / 10.80% | WITHIN NOISE (1) | WITHIN NOISE (1) | yes / yes |
| hellaswag | gptq | 4.41% [4.05%, 4.72%] | 3.92% [3.56%, 4.19%] | 0.100% | 3.57% / 5.73% | 4.56% / 6.87% | WITHIN NOISE (1) | WITHIN NOISE (1) | yes / yes |
| hellaswag | awq | 2.99% [2.77%, 3.28%] | 2.94% [2.70%, 3.18%] | 0.100% | 3.35% / 5.88% | 4.32% / 6.71% | WITHIN NOISE (1) | WITHIN NOISE (1) | yes / yes |
| hellaswag | bnb4 | 3.24% [2.98%, 3.51%] | 3.10% [2.81%, 3.38%] | 0.100% | 3.34% / 5.73% | 4.55% / 6.65% | WITHIN NOISE (1) | WITHIN NOISE (1) | yes / yes |

Leave-one-out verdicts, AllFlips, the verdict audit, per-draw accuracy and the full direction table are in `results/amend5_checks.md` (same structure as `results/amend4_checks.md`).

## 3. Secondary (Llama; descriptive; median over 5 draws, 95% bootstrap CIs)

| Benchmark | Method | Source | Δ accuracy [CI] | Base accuracy spread | Δ Brier [CI] | Δ NLL [CI] |
|---|---|---|---|---|---|---|
| arc_easy | gptq | A | -2.57 pp [-3.79, -1.73] | 6.31 pp | +0.0287 [+0.0224, +0.0358] | +0.0527 [+0.0384, +0.0670] |
| arc_easy | gptq | B | -1.26 pp [-2.02, -0.55] | 0.51 pp | +0.0103 [+0.0064, +0.0152] | +0.0157 [+0.0091, +0.0253] |
| arc_easy | awq | A | -1.26 pp [-2.10, -0.55] | 6.31 pp | +0.0200 [+0.0152, +0.0236] | +0.0356 [+0.0262, +0.0428] |
| arc_easy | awq | B | -0.84 pp [-1.68, -0.51] | 0.51 pp | +0.0197 [+0.0167, +0.0231] | +0.0367 [+0.0306, +0.0423] |
| arc_easy | bnb4 | A | -1.30 pp [-2.02, -0.55] | 6.31 pp | +0.0091 [+0.0044, +0.0124] | +0.0096 [+0.0014, +0.0172] |
| arc_easy | bnb4 | B | -0.55 pp [-0.93, +0.17] | 0.51 pp | +0.0011 [-0.0020, +0.0043] | +0.0016 [-0.0039, +0.0077] |
| boolq | gptq | A | -0.06 pp [-0.92, +0.46] | 2.72 pp | +0.0031 [-0.0033, +0.0105] | +0.0030 [-0.0068, +0.0162] |
| boolq | gptq | B | -0.89 pp [-1.44, -0.31] | 1.65 pp | +0.0064 [+0.0006, +0.0122] | -0.0028 [-0.0164, +0.0076] |
| boolq | awq | A | -1.19 pp [-1.65, -0.55] | 2.72 pp | +0.0142 [+0.0085, +0.0174] | +0.0130 [+0.0041, +0.0211] |
| boolq | awq | B | -1.07 pp [-1.62, -0.46] | 1.65 pp | +0.0140 [+0.0089, +0.0212] | +0.0361 [+0.0248, +0.0486] |
| boolq | bnb4 | A | -0.06 pp [-0.73, +0.46] | 2.72 pp | +0.0021 [-0.0028, +0.0073] | +0.0030 [-0.0051, +0.0105] |
| boolq | bnb4 | B | -0.92 pp [-1.28, -0.24] | 1.65 pp | +0.0073 [+0.0022, +0.0119] | -0.0017 [-0.0096, +0.0079] |
| piqa | gptq | A | -0.82 pp [-1.69, -0.22] | 0.71 pp | +0.0078 [+0.0050, +0.0107] | +0.0087 [+0.0054, +0.0123] |
| piqa | gptq | B | -0.76 pp [-1.47, -0.16] | 1.52 pp | +0.0027 [+0.0002, +0.0052] | +0.0019 [-0.0007, +0.0054] |
| piqa | awq | A | +0.05 pp [-0.54, +0.76] | 0.71 pp | +0.0036 [+0.0016, +0.0055] | +0.0035 [+0.0011, +0.0061] |
| piqa | awq | B | -0.54 pp [-0.98, +0.11] | 1.52 pp | +0.0056 [+0.0037, +0.0072] | +0.0060 [+0.0038, +0.0081] |
| piqa | bnb4 | A | -0.87 pp [-1.47, -0.22] | 0.71 pp | +0.0037 [+0.0016, +0.0056] | +0.0036 [+0.0013, +0.0059] |
| piqa | bnb4 | B | -0.87 pp [-1.52, -0.38] | 1.52 pp | +0.0042 [+0.0025, +0.0058] | +0.0043 [+0.0024, +0.0062] |
| openbookqa | gptq | A | -2.20 pp [-3.60, -0.60] | 3.60 pp | +0.0248 [+0.0104, +0.0390] | +0.0812 [+0.0450, +0.1158] |
| openbookqa | gptq | B | -1.40 pp [-2.80, +0.20] | 5.60 pp | +0.0095 [+0.0009, +0.0224] | +0.0219 [-0.0024, +0.0424] |
| openbookqa | awq | A | -1.00 pp [-2.80, +0.40] | 3.60 pp | +0.0088 [+0.0001, +0.0201] | +0.0286 [+0.0035, +0.0465] |
| openbookqa | awq | B | +0.20 pp [-1.20, +1.60] | 5.60 pp | +0.0088 [+0.0027, +0.0171] | +0.0158 [+0.0013, +0.0326] |
| openbookqa | bnb4 | A | -0.40 pp [-2.20, +0.60] | 3.60 pp | +0.0126 [+0.0007, +0.0204] | +0.0329 [+0.0057, +0.0512] |
| openbookqa | bnb4 | B | +0.60 pp [-0.40, +2.00] | 5.60 pp | -0.0049 [-0.0128, +0.0031] | -0.0125 [-0.0323, +0.0046] |
| hellaswag | gptq | A | -1.93 pp [-2.22, -1.60] | 1.88 pp | +0.0150 [+0.0143, +0.0157] | +0.0240 [+0.0228, +0.0252] |
| hellaswag | gptq | B | -1.74 pp [-2.11, -1.49] | 2.13 pp | +0.0144 [+0.0137, +0.0151] | +0.0230 [+0.0219, +0.0242] |
| hellaswag | awq | A | -0.56 pp [-0.84, -0.32] | 1.88 pp | +0.0058 [+0.0052, +0.0065] | +0.0097 [+0.0086, +0.0107] |
| hellaswag | awq | B | -0.83 pp [-1.07, -0.55] | 2.13 pp | +0.0097 [+0.0091, +0.0103] | +0.0160 [+0.0151, +0.0169] |
| hellaswag | bnb4 | A | -0.50 pp [-0.75, -0.22] | 1.88 pp | +0.0057 [+0.0051, +0.0063] | +0.0090 [+0.0080, +0.0099] |
| hellaswag | bnb4 | B | -1.07 pp [-1.32, -0.83] | 2.13 pp | +0.0104 [+0.0099, +0.0110] | +0.0170 [+0.0160, +0.0177] |

## 4. Direction (Llama; Δ quant − base averaged over 10 draws; exact sign-flip test; Holm over 15 cells)

| Benchmark | Method | Δ accuracy [95% CI] | p (Holm) | Δ Brier [95% CI] | Δ NLL [95% CI] |
|---|---|---|---|---|---|
| arc_easy | gptq | -2.22 pp [-2.77, -1.68] | 0.0293 | +0.0233 [+0.0194, +0.0271] | +0.0429 [+0.0356, +0.0505] |
| arc_easy | awq | -1.30 pp [-1.74, -0.85] | 0.0293 | +0.0180 [+0.0152, +0.0209] | +0.0325 [+0.0270, +0.0380] |
| arc_easy | bnb4 | -0.79 pp [-1.20, -0.40] | 0.0352 | +0.0042 [+0.0016, +0.0068] | +0.0053 [+0.0005, +0.0102] |
| boolq | gptq | -0.67 pp [-1.09, -0.23] | 0.0684 | +0.0060 [+0.0007, +0.0111] | +0.0014 [-0.0082, +0.0105] |
| boolq | awq | -1.08 pp [-1.43, -0.73] | 0.0293 | +0.0143 [+0.0104, +0.0183] | +0.0243 [+0.0174, +0.0312] |
| boolq | bnb4 | -0.43 pp [-0.77, -0.08] | 0.344 | +0.0038 [-0.0001, +0.0076] | -0.0014 [-0.0084, +0.0055] |
| piqa | gptq | -0.88 pp [-1.39, -0.35] | 0.0293 | +0.0053 [+0.0032, +0.0073] | +0.0056 [+0.0031, +0.0081] |
| piqa | awq | -0.14 pp [-0.57, +0.28] | 0.803 | +0.0045 [+0.0029, +0.0060] | +0.0048 [+0.0029, +0.0067] |
| piqa | bnb4 | -0.87 pp [-1.29, -0.44] | 0.0293 | +0.0036 [+0.0021, +0.0051] | +0.0037 [+0.0020, +0.0055] |
| openbookqa | gptq | -1.76 pp [-2.88, -0.68] | 0.0293 | +0.0199 [+0.0104, +0.0296] | +0.0464 [+0.0252, +0.0681] |
| openbookqa | awq | -0.50 pp [-1.40, +0.40] | 0.803 | +0.0103 [+0.0038, +0.0166] | +0.0202 [+0.0060, +0.0345] |
| openbookqa | bnb4 | -0.16 pp [-0.98, +0.70] | 0.803 | +0.0034 [-0.0030, +0.0099] | +0.0081 [-0.0076, +0.0238] |
| hellaswag | gptq | -1.87 pp [-2.11, -1.63] | 0.0293 | +0.0151 [+0.0145, +0.0157] | +0.0242 [+0.0232, +0.0252] |
| hellaswag | awq | -0.68 pp [-0.87, -0.49] | 0.0293 | +0.0074 [+0.0069, +0.0079] | +0.0121 [+0.0113, +0.0129] |
| hellaswag | bnb4 | -0.78 pp [-0.98, -0.58] | 0.0293 | +0.0075 [+0.0070, +0.0080] | +0.0118 [+0.0110, +0.0127] |

## 5. Cross-model: Qwen2.5-7B-Instruct vs Llama-3.1-8B-Instruct (descriptive only; nothing tested)

| Benchmark | Method | Compression median, templates (Q / L) | Template noise median / max (Q / L) | Compression median, few-shot (Q / L) | Few-shot noise median / max (Q / L) | Verdict A (Q / L) | Verdict B (Q / L) | Δ accuracy (Q / L) |
|---|---|---|---|---|---|---|---|---|
| arc_easy | gptq | 7.58% / 8.92% | Q 11.78%/14.73%, L 9.32%/13.34% | 4.59% / 5.47% | Q 5.03%/7.58%, L 5.60%/6.73% | within / within | within / within | -0.55 / -2.22 pp |
| arc_easy | awq | 6.73% / 5.60% | Q 12.44%/17.42%, L 9.03%/11.78% | 4.38% / 3.91% | Q 5.01%/7.53%, L 5.01%/6.06% | within / within | within / within | -1.12 / -1.30 pp |
| arc_easy | bnb4 | 6.44% / 5.26% | Q 12.31%/16.29%, L 9.28%/12.16% | 4.21% / 3.70% | Q 4.97%/8.29%, L 5.26%/6.31% | within / within | within / within | -1.07 / -0.79 pp |
| boolq | gptq | 4.19% / 7.37% | Q 5.17%/7.74%, L 8.21%/14.56% | 3.98% / 5.02% | Q 3.52%/5.23%, L 5.76%/10.00% | within / within | within / within | -0.98 / -0.67 pp |
| boolq | awq | 3.73% / 4.43% | Q 4.63%/6.51%, L 8.29%/12.75% | 3.18% / 4.43% | Q 3.36%/4.43%, L 5.49%/7.49% | within / within | within / within | -0.46 / -1.08 pp |
| boolq | bnb4 | 3.76% / 4.62% | Q 4.94%/6.85%, L 8.18%/11.16% | 3.49% / 3.64% | Q 3.36%/4.19%, L 5.55%/8.26% | within / within | within / within | -0.34 / -0.43 pp |
| piqa | gptq | 5.82% / 4.84% | Q 7.70%/8.76%, L 5.22%/6.42% | 6.26% / 4.30% | Q 7.56%/8.71%, L 4.57%/5.98% | within / within | within / within | -0.29 / -0.88 pp |
| piqa | awq | 5.55% / 3.86% | Q 7.83%/8.87%, L 5.06%/6.20% | 6.37% / 3.05% | Q 7.51%/8.71%, L 4.65%/7.07% | within / within | within / within | -1.21 / -0.14 pp |
| piqa | bnb4 | 4.52% / 3.37% | Q 7.75%/8.98%, L 5.11%/6.15% | 5.33% / 2.99% | Q 7.59%/8.54%, L 4.73%/6.80% | within / within | within / within | -0.05 / -0.87 pp |
| openbookqa | gptq | 6.80% / 7.20% | Q 16.60%/20.40%, L 12.50%/15.60% | 5.80% / 6.60% | Q 12.40%/14.20%, L 9.00%/11.20% | within / within | within / within | -0.48 / -1.76 pp |
| openbookqa | awq | 6.00% / 6.40% | Q 16.80%/19.40%, L 13.10%/16.60% | 6.60% / 4.80% | Q 12.40%/16.00%, L 8.40%/11.00% | within / within | within / within | -1.14 / -0.50 pp |
| openbookqa | bnb4 | 6.20% / 5.40% | Q 16.80%/21.00%, L 12.70%/15.60% | 6.60% / 4.20% | Q 12.60%/14.00%, L 8.90%/10.80% | within / within | within / within | -0.24 / -0.16 pp |
| hellaswag | gptq | 3.57% / 4.41% | Q 6.04%/8.64%, L 3.57%/5.73% | 3.27% / 3.92% | Q 4.78%/6.84%, L 4.56%/6.87% | within / within | within / within | -1.15 / -1.87 pp |
| hellaswag | awq | 3.31% / 2.99% | Q 5.79%/8.64%, L 3.35%/5.88% | 3.27% / 2.94% | Q 4.90%/7.10%, L 4.32%/6.71% | within / within | within / within | -0.73 / -0.68 pp |
| hellaswag | bnb4 | 3.22% / 3.24% | Q 6.02%/8.97%, L 3.34%/5.73% | 2.97% / 3.10% | Q 4.93%/6.98%, L 4.55%/6.65% | within / within | within / within | -0.97 / -0.78 pp |

| Summary | Qwen | Llama |
|---|---|---|
| Compression median flip (median over cells) | 4.55% | 4.42% |
| Template noise, median / max (median over cells) | 7.75% / 8.97% | 8.21% / 11.78% |
| Few-shot noise, median / max | 5.01% / 7.58% | 5.26% / 6.87% |
| Compression < median template switch (of 15) | 15 | 14 |
| Compression < median exemplar switch (of 15) | 13 | 15 |
| Verdict beyond template / few-shot noise (of 15) | 0 / 0 | 0 / 0 |
| Equivalent to noise, templates / few-shot (of 15) | 15 / 13 | 15 / 15 |
| Δ accuracy pooled [95% CI] | -0.72 pp [-0.89, -0.54] | -0.94 pp [-1.12, -0.77] |
| Cells with negative Δ accuracy / significant after Holm (of 15) | 15 / 5 | 15 / 10 |
| Hardware floor (registered, by benchmark) | 0.08%–0.24% | 0.10%–0.40% |

**Does the headline replicate?** Compression flips 4.42% of answers on Llama vs 4.55% on Qwen (median over cells). That is fewer than a typical template switch in 14/15 cells on Llama (15/15 on Qwen), and fewer than a typical exemplar switch in 15/15 (13/15 on Qwen). Compression changes accuracy by -0.94 pp on Llama (-0.72 pp on Qwen), negative in 15/15 cells (15/15). Cross-model differences are descriptive only.

## 6. Verification

- boolq bnb4 source A draw t0 (token): recomputed 4.281%, analysis 4.281%: match
- boolq bnb4 source A draw t0 (raw): recomputed 4.281%, analysis 4.281%: match
- boolq bnb4 source A draw t1 (token): recomputed 4.220%, analysis 4.220%: match
- boolq bnb4 source A draw t1 (raw): recomputed 4.220%, analysis 4.220%: match
- boolq bnb4 source A draw t2 (token): recomputed 5.352%, analysis 5.352%: match
- boolq bnb4 source A draw t2 (raw): recomputed 5.352%, analysis 5.352%: match
- boolq bnb4 source A draw t3 (token): recomputed 4.618%, analysis 4.618%: match
- boolq bnb4 source A draw t3 (raw): recomputed 4.618%, analysis 4.618%: match
- boolq bnb4 source A draw t4 (token): recomputed 4.740%, analysis 4.740%: match
- boolq bnb4 source A draw t4 (raw): recomputed 4.740%, analysis 4.740%: match
- openbookqa bnb4 source B draw f1 (token): recomputed 6.200%, analysis 6.200%: match
- openbookqa bnb4 source B draw f1 (raw): recomputed 5.800%, analysis 5.800%: match
- openbookqa bnb4 source B draw f2 (token): recomputed 4.200%, analysis 4.200%: match
- openbookqa bnb4 source B draw f2 (raw): recomputed 4.400%, analysis 4.400%: match
- openbookqa bnb4 source B draw f3 (token): recomputed 3.400%, analysis 3.400%: match
- openbookqa bnb4 source B draw f3 (raw): recomputed 3.400%, analysis 3.400%: match
- openbookqa bnb4 source B draw f4 (token): recomputed 3.800%, analysis 3.800%: match
- openbookqa bnb4 source B draw f4 (raw): recomputed 4.600%, analysis 4.600%: match
- openbookqa bnb4 source B draw f5 (token): recomputed 5.000%, analysis 5.000%: match
- openbookqa bnb4 source B draw f5 (raw): recomputed 6.800%, analysis 6.800%: match
- piqa bnb4 source A draw t0 (token): recomputed 3.373%, analysis 3.373%: match
- piqa bnb4 source A draw t0 (raw): recomputed 3.047%, analysis 3.047%: match
- piqa bnb4 source A draw t1 (token): recomputed 2.557%, analysis 2.557%: match
- piqa bnb4 source A draw t1 (raw): recomputed 1.687%, analysis 1.687%: match
- piqa bnb4 source A draw t2 (token): recomputed 4.298%, analysis 4.298%: match
- piqa bnb4 source A draw t2 (raw): recomputed 3.645%, analysis 3.645%: match
- piqa bnb4 source A draw t3 (token): recomputed 3.591%, analysis 3.591%: match
- piqa bnb4 source A draw t3 (raw): recomputed 3.210%, analysis 3.210%: match
- piqa bnb4 source A draw t4 (token): recomputed 2.612%, analysis 2.612%: match
- piqa bnb4 source A draw t4 (raw): recomputed 2.612%, analysis 2.612%: match
- Item pairing: arc_easy 40 runs × 2376 items, identical ids True; boolq 40 runs × 3270 items, identical ids True; piqa 40 runs × 1838 items, identical ids True; openbookqa 40 runs × 500 items, identical ids True; hellaswag 40 runs × 10042 items, identical ids True
- Exemplar ids in the Llama runs equal Qwen's draws: arc_easy True, boolq True, piqa True, openbookqa True, hellaswag True
- Checksums: 96 earlier pre-registration / amendment / frozen files recomputed; changed: {'docs/amend5_checksums_before.txt': 'CHANGED'}.

## 7. Failures, deviations, GPU time, files

- **Failures:** none (180/180 new cells completed on the first try)
- **Half-batch fallbacks:** none needed (no out-of-memory)
- **GPU time:** 27.2 GPU-h of evaluation for the 180 new Llama cells (sum of per-run load + eval; queue wall time 1679 min = 28.0 h); 0.33 h of sanity / determinism / allocator checks; Part A used no GPU. Projection was 29–30 h.
- **Deviations:**
  - Erratum in amendment5.md section 2: 20 reused + 180 new cells, not 40 + 160 (the design and the runs were 200 cells as specified).
  - The before-checksum list contained its own hash (glob artifact); the other 95 files are unchanged.
  - Driver state unchanged for the whole run (kernel module 595.91.07, userspace libcuda 595.112.07); every new cell ran with PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256, shown bit-identical with and without on two registered Llama cells.
  - No git command run (as instructed).
- **Files created:**
  - `docs/amend5_checksums_before.txt`
  - `docs/amendment5.md`
  - `docs/amendment5_hash.txt`
  - `docs/amendment5_deviations.md`
  - `scripts/amend5_env.sh`
  - `scripts/amend5_run_eval.py`
  - `scripts/amend5_queue.sh`
  - `scripts/amend5_prompt_check.py`
  - `analysis/amend4_checks.py`
  - `analysis/amend4_checks_report.py`
  - `analysis/amend4_checks_verify.py`
  - `analysis/amend5_analyze.py`
  - `analysis/amend5_verify.py`
  - `analysis/amend5_report.py`
  - `results/amend4_checks.md`
  - `results/amend5_checks.md`
  - `results/amend5_notes.json`
  - `results/amend5_report.md`
  - `/var/tmp/smv5809/qnf/results/amendment_4/_checks_partA/ (checks_qwen.json, checks_verify_qwen.json)`
  - `/var/tmp/smv5809/qnf/results/amendment_5/ (180 run dirs, _analysis/)`
  - `/var/tmp/smv5809/qnf/results/amendment_5_sanity/`
  - `/var/tmp/smv5809/qnf/results/amend5_prompt_check.json`
  - `results_backup/amend5/`
  - `logs/amend4_checks_*.log, logs/amend5_*.log`
- **Leftover tmux sessions:** a3post: 1 windows (created Tue Nov  3 21:34:40 2026); analysis: 1 windows (created Thu Nov  5 21:21:51 2026)

## 8. Caveats

- Two models, one GPU type. Five draws per noise source: the maximum of 20 pairs is a crude upper edge, and the draws are a hand-written family, not a sample of all reasonable prompts.
- Bootstrap CIs cover item sampling only, not which templates or exemplars were drawn.
- Exploratory, written after the Qwen results were known; same design, code and draws.
- The registered hardware floor pools Llama base sdpa and eager attention cells, as registered; Qwen's pools sdpa only.

