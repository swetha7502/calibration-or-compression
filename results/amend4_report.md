# Amendment 4 results: multi-draw prompt-template and few-shot noise floors (EXPLORATORY)

Qwen2.5-7B-Instruct on h3godel. Pre-specified in `docs/amendment4.md` (SHA-256 `71188cc98cffcd86696b1375c3ab982d01acd0fdfb9829aec29383a5533518f7`, written 2026-11-12 21:16:05 EST). Token-mean scoring (primary). Exploratory: no confirmatory decision depends on it.

## 1. Summary

Compression flips 2.63%–11.80% of answers across all draws (median of the per-cell medians 4.55%). Hardware (batch-size) noise is 0.06% on average (largest pair 0.21%). Prompt-template noise: median 7.75%, 95th percentile 8.66% (medians over the 15 cells; per-cell range of the 95th percentile 6.46%–20.02%). Few-shot noise: median 5.01%, 95th percentile 7.06% (range 4.13%–14.86%). **Compression is beyond prompt-template noise in 0/15 cells and beyond few-shot noise in 0/15 cells.**

## 2. Main table (token-mean)

Compression = median over 5 draws of flips base(d) vs quant(d), with 95% bootstrap CI. Noise = median / 95th percentile of the 20 pooled same-variant draw pairs, with 95% CI for the 95th percentile. Hardware = batch-size flips of base / this quantized variant in the main study (mean over batch pairs). Verdicts use Holm-adjusted p across 15 cells per source.

| Benchmark | Method | Compression, templates (A) | Compression, few-shot (B) | Hardware noise (base / quant) | Template noise median / P95 [CI of P95] | Few-shot noise median / P95 [CI of P95] | Verdict A (p_Holm) | Verdict B (p_Holm) |
|---|---|---|---|---|---|---|---|---|
| arc_easy | gptq | 7.58% [6.69%, 8.16%] | 4.59% [4.04%, 5.35%] | 0.13% / 0.09% | 11.78% / 14.37% [13.14%, 15.56%] | 5.03% / 7.06% [6.34%, 8.14%] | WITHIN NOISE (1) | WITHIN NOISE (1) |
| arc_easy | awq | 6.73% [5.98%, 7.66%] | 4.38% [3.87%, 5.13%] | 0.13% / 0.12% | 12.44% / 15.66% [14.41%, 17.11%] | 5.01% / 6.97% [6.24%, 8.03%] | WITHIN NOISE (1) | WITHIN NOISE (1) |
| arc_easy | bnb4 | 6.44% [5.81%, 7.24%] | 4.21% [3.54%, 4.71%] | 0.13% / 0.14% | 12.31% / 16.05% [14.59%, 17.30%] | 4.97% / 7.37% [6.46%, 8.42%] | WITHIN NOISE (1) | WITHIN NOISE (1) |
| boolq | gptq | 4.19% [3.73%, 4.92%] | 3.98% [3.49%, 4.50%] | 0.06% / 0.00% | 5.17% / 7.71% [6.74%, 8.48%] | 3.52% / 4.36% [4.04%, 5.20%] | WITHIN NOISE (1) | WITHIN NOISE (1) |
| boolq | awq | 3.73% [3.12%, 4.07%] | 3.18% [2.78%, 3.70%] | 0.06% / 0.09% | 4.63% / 6.46% [5.72%, 7.15%] | 3.36% / 4.20% [3.76%, 4.85%] | WITHIN NOISE (1) | WITHIN NOISE (1) |
| boolq | bnb4 | 3.76% [3.12%, 4.19%] | 3.49% [3.00%, 3.98%] | 0.06% / 0.03% | 4.94% / 6.56% [5.96%, 7.40%] | 3.36% / 4.13% [3.69%, 4.74%] | WITHIN NOISE (1) | WITHIN NOISE (1) |
| piqa | gptq | 5.82% [4.90%, 6.58%] | 6.26% [5.28%, 6.96%] | 0.03% / 0.12% | 7.70% / 8.60% [7.99%, 9.90%] | 7.56% / 8.55% [7.89%, 9.80%] | WITHIN NOISE (1) | WITHIN NOISE (1) |
| piqa | awq | 5.55% [4.79%, 6.31%] | 6.37% [5.55%, 7.29%] | 0.03% / 0.05% | 7.83% / 8.82% [8.11%, 10.07%] | 7.51% / 8.71% [7.92%, 9.83%] | WITHIN NOISE (1) | WITHIN NOISE (1) |
| piqa | bnb4 | 4.52% [3.70%, 5.06%] | 5.33% [4.73%, 6.20%] | 0.03% / 0.13% | 7.75% / 8.62% [8.00%, 9.97%] | 7.59% / 8.44% [7.74%, 9.64%] | WITHIN NOISE (1) | WITHIN NOISE (1) |
| openbookqa | gptq | 6.80% [5.60%, 8.80%] | 5.80% [4.60%, 7.40%] | 0.00% / 0.00% | 16.60% / 20.02% [17.61%, 23.43%] | 12.40% / 14.01% [12.31%, 17.01%] | WITHIN NOISE (1) | WITHIN NOISE (1) |
| openbookqa | awq | 6.00% [5.00%, 8.20%] | 6.60% [4.80%, 8.00%] | 0.00% / 0.00% | 16.80% / 19.40% [17.01%, 22.64%] | 12.40% / 14.86% [12.86%, 18.00%] | WITHIN NOISE (1) | WITHIN NOISE (1) |
| openbookqa | bnb4 | 6.20% [4.60%, 8.20%] | 6.60% [4.80%, 7.80%] | 0.00% / 0.00% | 16.80% / 19.48% [17.41%, 23.09%] | 12.60% / 14.00% [12.42%, 17.01%] | WITHIN NOISE (1) | WITHIN NOISE (1) |
| hellaswag | gptq | 3.57% [3.36%, 3.92%] | 3.27% [2.99%, 3.59%] | 0.05% / 0.06% | 6.04% / 8.53% [8.03%, 9.00%] | 4.78% / 6.78% [6.35%, 7.21%] | WITHIN NOISE (1) | WITHIN NOISE (1) |
| hellaswag | awq | 3.31% [3.03%, 3.55%] | 3.27% [2.93%, 3.47%] | 0.05% / 0.02% | 5.79% / 8.39% [7.95%, 8.93%] | 4.90% / 6.86% [6.45%, 7.36%] | WITHIN NOISE (1) | WITHIN NOISE (1) |
| hellaswag | bnb4 | 3.22% [2.96%, 3.52%] | 2.97% [2.72%, 3.20%] | 0.05% / 0.05% | 6.02% / 8.66% [8.22%, 9.20%] | 4.93% / 6.82% [6.41%, 7.26%] | WITHIN NOISE (1) | WITHIN NOISE (1) |

**Detail per cell** (compression − noise P95 = S, with 95% CI; flips breakdown = medians over draws; noise base-only and quant-only):

| Benchmark | Method | Source | S [95% CI] | Drops / leapfrogs / AllFlips | Noise base med / P95 | Noise quant med / P95 | Compression per draw |
|---|---|---|---|---|---|---|---|
| arc_easy | gptq | A | -6.80 pp [-8.10, -5.76] | 4.08% / 3.32% / 9.13% | 11.85% / 14.20% | 11.76% / 13.65% | t0 7.62%, t1 7.58%, t2 7.95%, t3 7.28%, t4 4.55% |
| arc_easy | gptq | B | -2.47 pp [-3.46, -1.68] | 2.61% / 1.98% / 5.64% | 4.59% / 6.53% | 5.11% / 7.33% | f1 4.59%, f2 4.38%, f3 4.42%, f4 5.77%, f5 4.84% |
| arc_easy | awq | A | -8.93 pp [-10.32, -7.54] | 3.83% / 2.69% / 7.91% | 11.85% / 14.20% | 12.84% / 16.59% | t0 7.70%, t1 6.73%, t2 8.21%, t3 6.27%, t4 4.34% |
| arc_easy | awq | B | -2.60 pp [-3.52, -1.80] | 2.74% / 1.89% / 5.22% | 4.59% / 6.53% | 5.60% / 7.27% | f1 4.21%, f2 4.25%, f3 4.38%, f4 5.26%, f5 4.59% |
| arc_easy | bnb4 | A | -9.61 pp [-10.66, -8.16] | 3.62% / 2.27% / 7.70% | 11.85% / 14.20% | 12.65% / 16.17% | t0 7.95%, t1 6.40%, t2 6.73%, t3 6.44%, t4 3.83% |
| arc_easy | bnb4 | B | -3.16 pp [-4.31, -2.37] | 2.69% / 1.52% / 4.84% | 4.59% / 6.53% | 5.58% / 7.86% | f1 3.49%, f2 3.75%, f3 4.21%, f4 4.67%, f5 4.34% |
| boolq | gptq | A | -3.52 pp [-4.16, -2.42] | 2.57% / 1.77% / 4.19% | 4.72% / 6.33% | 5.70% / 7.72% | t0 4.19%, t1 3.79%, t2 4.07%, t3 5.05%, t4 5.60% |
| boolq | gptq | B | -0.38 pp [-1.20, -0.08] | 2.32% / 1.56% / 3.98% | 3.20% / 4.05% | 3.96% / 4.82% | f1 3.98%, f2 3.82%, f3 4.07%, f4 3.76%, f5 4.31% |
| boolq | awq | A | -2.72 pp [-3.50, -2.17] | 2.11% / 1.50% / 3.73% | 4.72% / 6.33% | 4.54% / 6.26% | t0 3.15%, t1 3.36%, t2 3.79%, t3 3.82%, t4 3.73% |
| boolq | awq | B | -1.02 pp [-1.60, -0.55] | 1.90% / 1.28% / 3.18% | 3.20% / 4.05% | 3.62% / 4.24% | f1 3.24%, f2 3.18%, f3 3.67%, f4 3.06%, f5 3.15% |
| boolq | bnb4 | A | -2.80 pp [-3.75, -2.35] | 1.80% / 1.77% / 3.76% | 4.72% / 6.33% | 5.63% / 6.71% | t0 2.78%, t1 2.97%, t2 4.10%, t3 3.94%, t4 3.76% |
| boolq | bnb4 | B | -0.65 pp [-1.29, -0.21] | 2.11% / 1.35% / 3.49% | 3.20% / 4.05% | 3.55% / 4.09% | f1 3.12%, f2 3.49%, f3 3.85%, f4 3.64%, f5 3.27% |
| piqa | gptq | A | -2.78 pp [-4.15, -2.29] | 3.16% / 2.56% / 5.82% | 7.70% / 8.57% | 7.78% / 8.61% | t0 6.47%, t1 6.20%, t2 5.11%, t3 4.79%, t4 5.82% |
| piqa | gptq | B | -2.29 pp [-3.70, -1.80] | 2.99% / 2.88% / 6.26% | 7.59% / 8.49% | 7.51% / 8.58% | f1 6.58%, f2 6.26%, f3 5.39%, f4 6.75%, f5 5.28% |
| piqa | awq | A | -3.27 pp [-4.47, -2.63] | 3.48% / 1.74% / 5.55% | 7.70% / 8.57% | 8.08% / 8.84% | t0 5.55%, t1 5.88%, t2 5.88%, t3 3.65%, t4 5.50% |
| piqa | awq | B | -2.34 pp [-3.48, -1.52] | 3.92% / 2.67% / 6.37% | 7.59% / 8.49% | 7.37% / 8.71% | f1 6.20%, f2 7.56%, f3 6.64%, f4 5.06%, f5 6.37% |
| piqa | bnb4 | A | -4.10 pp [-5.57, -3.70] | 2.50% / 1.96% / 4.52% | 7.70% / 8.57% | 7.86% / 8.76% | t0 4.95%, t1 4.62%, t2 4.52%, t3 3.81%, t4 3.70% |
| piqa | bnb4 | B | -3.11 pp [-4.14, -2.31] | 2.56% / 2.72% / 5.33% | 7.59% / 8.49% | 7.59% / 8.10% | f1 5.82%, f2 5.33%, f3 5.33%, f4 5.93%, f5 4.95% |
| openbookqa | gptq | A | -13.22 pp [-16.23, -10.45] | 3.80% / 3.40% / 10.20% | 16.60% / 19.04% | 16.40% / 20.22% | t0 5.00%, t1 11.80%, t2 6.60%, t3 8.40%, t4 6.80% |
| openbookqa | gptq | B | -8.21 pp [-11.00, -6.42] | 3.60% / 2.80% / 9.00% | 12.40% / 13.73% | 12.40% / 14.02% | f1 5.00%, f2 5.80%, f3 7.60%, f4 5.60%, f5 6.60% |
| openbookqa | awq | A | -13.40 pp [-16.20, -10.50] | 3.60% / 3.00% / 10.00% | 16.60% / 19.04% | 16.80% / 19.22% | t0 6.00%, t1 8.20%, t2 5.80%, t3 9.60%, t4 5.20% |
| openbookqa | awq | B | -8.26 pp [-11.49, -6.63] | 4.00% / 2.40% / 10.20% | 12.40% / 13.73% | 12.60% / 15.46% | f1 6.60%, f2 5.60%, f3 8.80%, f4 5.00%, f5 6.60% |
| openbookqa | bnb4 | A | -13.28 pp [-16.91, -10.91] | 4.20% / 2.40% / 8.80% | 16.60% / 19.04% | 16.90% / 20.10% | t0 4.00%, t1 10.60%, t2 4.80%, t3 8.00%, t4 6.20% |
| openbookqa | bnb4 | B | -7.40 pp [-10.46, -6.22] | 2.80% / 3.20% / 10.40% | 12.40% / 13.73% | 12.70% / 13.82% | f1 6.20%, f2 6.60%, f3 7.20%, f4 4.60%, f5 6.60% |
| hellaswag | gptq | A | -4.96 pp [-5.37, -4.41] | 2.48% / 1.19% / 4.23% | 5.92% / 8.49% | 6.08% / 8.29% | t0 3.57%, t1 3.57%, t2 3.76%, t3 3.19%, t4 4.55% |
| hellaswag | gptq | B | -3.51 pp [-3.94, -3.04] | 2.26% / 1.02% / 3.78% | 4.72% / 6.50% | 4.86% / 6.81% | f1 3.82%, f2 3.55%, f3 3.08%, f4 2.98%, f5 3.27% |
| hellaswag | awq | A | -5.08 pp [-5.64, -4.70] | 1.95% / 1.35% / 3.87% | 5.92% / 8.49% | 5.64% / 8.14% | t0 3.18%, t1 3.32%, t2 3.31%, t3 3.10%, t4 4.06% |
| hellaswag | awq | B | -3.60 pp [-4.16, -3.27] | 2.13% / 1.14% / 3.79% | 4.72% / 6.50% | 5.11% / 6.99% | f1 3.33%, f2 3.42%, f3 2.94%, f4 2.63%, f5 3.27% |
| hellaswag | bnb4 | A | -5.44 pp [-5.99, -4.99] | 2.12% / 1.12% / 3.77% | 5.92% / 8.49% | 6.02% / 8.74% | t0 2.99%, t1 3.22%, t2 3.42%, t3 3.00%, t4 4.05% |
| hellaswag | bnb4 | B | -3.85 pp [-4.31, -3.46] | 1.98% / 1.03% / 3.44% | 4.72% / 6.50% | 5.15% / 6.90% | f1 3.29%, f2 2.97%, f3 2.97%, f4 2.78%, f5 2.88% |

## 3. Secondary (descriptive; token-mean; 95% bootstrap CIs, no tests)

Δ = quant − base on the same draw, median over 5 draws. Spread = range of the base model's value across the 5 draws.

| Benchmark | Method | Source | Δ accuracy [CI] | Base accuracy spread [CI] | Δ Brier [CI] | Base Brier spread | Δ NLL [CI] | Base NLL spread |
|---|---|---|---|---|---|---|---|---|
| arc_easy | gptq | A | -0.42 pp [-1.26, +0.21] | 9.68 pp [8.21, 11.15] | +0.0092 [+0.0042, +0.0142] | 0.1326 | +0.0160 [+0.0061, +0.0267] | 0.2617 |
| arc_easy | gptq | B | -0.63 pp [-1.35, +0.00] | 3.41 pp [2.48, 4.46] | +0.0096 [+0.0057, +0.0153] | 0.0397 | +0.0218 [+0.0112, +0.0324] | 0.0917 |
| arc_easy | awq | A | -1.30 pp [-2.15, -0.63] | 9.68 pp [8.21, 11.15] | +0.0209 [+0.0143, +0.0271] | 0.1326 | +0.0413 [+0.0283, +0.0528] | 0.2617 |
| arc_easy | awq | B | -0.80 pp [-1.43, -0.13] | 3.41 pp [2.48, 4.46] | +0.0109 [+0.0063, +0.0151] | 0.0397 | +0.0171 [+0.0082, +0.0252] | 0.0917 |
| arc_easy | bnb4 | A | -0.84 pp [-1.85, +0.00] | 9.68 pp [8.21, 11.15] | +0.0116 [+0.0064, +0.0176] | 0.1326 | +0.0271 [+0.0153, +0.0394] | 0.2617 |
| arc_easy | bnb4 | B | -1.18 pp [-1.73, -0.55] | 3.41 pp [2.48, 4.46] | +0.0121 [+0.0088, +0.0165] | 0.0397 | +0.0271 [+0.0195, +0.0354] | 0.0917 |
| boolq | gptq | A | -1.10 pp [-1.68, -0.64] | 1.01 pp [0.55, 1.80] | +0.0195 [+0.0107, +0.0279] | 0.0180 | +0.0617 [+0.0248, +0.1070] | 0.1548 |
| boolq | gptq | B | -0.70 pp [-1.38, -0.21] | 1.44 pp [0.92, 2.14] | +0.0144 [+0.0055, +0.0252] | 0.0206 | +0.0133 [-0.0448, +0.0761] | 0.1187 |
| boolq | awq | A | -0.73 pp [-1.07, -0.15] | 1.01 pp [0.55, 1.80] | +0.0112 [+0.0050, +0.0202] | 0.0180 | +0.0069 [-0.0234, +0.0452] | 0.1548 |
| boolq | awq | B | -0.61 pp [-0.95, +0.06] | 1.44 pp [0.92, 2.14] | +0.0080 [-0.0021, +0.0146] | 0.0206 | -0.0731 [-0.1273, -0.0311] | 0.1187 |
| boolq | bnb4 | A | -0.09 pp [-0.52, +0.43] | 1.01 pp [0.55, 1.80] | -0.0035 [-0.0092, +0.0045] | 0.0180 | -0.0223 [-0.0594, +0.0025] | 0.1548 |
| boolq | bnb4 | B | -0.58 pp [-1.10, -0.15] | 1.44 pp [0.92, 2.14] | +0.0099 [+0.0024, +0.0193] | 0.0206 | -0.1095 [-0.1547, -0.0526] | 0.1187 |
| piqa | gptq | A | -0.11 pp [-1.14, +0.44] | 1.63 pp [0.92, 3.05] | +0.0046 [+0.0011, +0.0082] | 0.0158 | +0.0059 [+0.0008, +0.0105] | 0.0167 |
| piqa | gptq | B | -0.49 pp [-1.09, +0.60] | 0.98 pp [0.60, 2.50] | +0.0040 [-0.0003, +0.0070] | 0.0091 | +0.0042 [-0.0015, +0.0087] | 0.0131 |
| piqa | awq | A | -1.47 pp [-2.34, -0.76] | 1.63 pp [0.92, 3.05] | +0.0076 [+0.0042, +0.0108] | 0.0158 | +0.0083 [+0.0051, +0.0132] | 0.0167 |
| piqa | awq | B | -1.31 pp [-1.96, -0.11] | 0.98 pp [0.60, 2.50] | +0.0114 [+0.0070, +0.0150] | 0.0091 | +0.0124 [+0.0074, +0.0181] | 0.0131 |
| piqa | bnb4 | A | -0.60 pp [-1.09, +0.11] | 1.63 pp [0.92, 3.05] | +0.0031 [+0.0010, +0.0065] | 0.0158 | +0.0051 [+0.0020, +0.0092] | 0.0167 |
| piqa | bnb4 | B | +0.49 pp [-0.38, +1.14] | 0.98 pp [0.60, 2.50] | +0.0035 [-0.0001, +0.0072] | 0.0091 | +0.0040 [-0.0007, +0.0089] | 0.0131 |
| openbookqa | gptq | A | +0.20 pp [-1.80, +1.40] | 5.40 pp [3.40, 10.00] | +0.0191 [+0.0014, +0.0309] | 0.0693 | +0.0451 [+0.0056, +0.0844] | 0.1106 |
| openbookqa | gptq | B | -1.00 pp [-2.40, +0.80] | 7.80 pp [5.40, 10.80] | +0.0185 [+0.0061, +0.0288] | 0.0709 | +0.0231 [-0.0005, +0.0509] | 0.1112 |
| openbookqa | awq | A | -0.20 pp [-2.20, +1.00] | 5.40 pp [3.40, 10.00] | +0.0034 [-0.0044, +0.0228] | 0.0693 | +0.0041 [-0.0252, +0.0463] | 0.1106 |
| openbookqa | awq | B | -1.60 pp [-3.00, +0.00] | 7.80 pp [5.40, 10.80] | +0.0278 [+0.0163, +0.0382] | 0.0709 | +0.0598 [+0.0272, +0.0760] | 0.1112 |
| openbookqa | bnb4 | A | -1.00 pp [-2.60, +0.60] | 5.40 pp [3.40, 10.00] | +0.0094 [+0.0009, +0.0231] | 0.0693 | +0.0424 [+0.0097, +0.0728] | 0.1106 |
| openbookqa | bnb4 | B | +1.00 pp [-1.00, +2.40] | 7.80 pp [5.40, 10.80] | -0.0008 [-0.0115, +0.0072] | 0.0709 | -0.0028 [-0.0254, +0.0228] | 0.1112 |
| hellaswag | gptq | A | -1.23 pp [-1.50, -0.97] | 2.06 pp [1.53, 2.64] | +0.0140 [+0.0128, +0.0150] | 0.0120 | +0.0229 [+0.0209, +0.0244] | 0.0214 |
| hellaswag | gptq | B | -1.14 pp [-1.38, -0.87] | 1.49 pp [1.04, 1.99] | +0.0111 [+0.0105, +0.0117] | 0.0113 | +0.0179 [+0.0170, +0.0190] | 0.0197 |
| hellaswag | awq | A | -0.60 pp [-0.89, -0.34] | 2.06 pp [1.53, 2.64] | +0.0050 [+0.0043, +0.0058] | 0.0120 | +0.0075 [+0.0063, +0.0088] | 0.0214 |
| hellaswag | awq | B | -1.00 pp [-1.15, -0.65] | 1.49 pp [1.04, 1.99] | +0.0082 [+0.0075, +0.0087] | 0.0113 | +0.0133 [+0.0122, +0.0142] | 0.0197 |
| hellaswag | bnb4 | A | -1.03 pp [-1.26, -0.76] | 2.06 pp [1.53, 2.64] | +0.0079 [+0.0074, +0.0086] | 0.0120 | +0.0127 [+0.0118, +0.0139] | 0.0214 |
| hellaswag | bnb4 | B | -0.94 pp [-1.18, -0.69] | 1.49 pp [1.04, 1.99] | +0.0094 [+0.0087, +0.0100] | 0.0113 | +0.0152 [+0.0141, +0.0162] | 0.0197 |

## 4. Comparison with Amendment 3's single-draw verdicts

Amendment 3: raw scoring, noise measured on base from ONE template change (N2) and ONE exemplar-set change (N1); labels beyond / within / inconclusive with a ±1 pp margin. Amendment 4: token-mean, 5 draws, noise = 95th percentile of 20 pooled same-variant pairs, Holm. Not tested against each other.

| Benchmark | Method | A3 vs N2 (template) | A4 vs templates | A3 vs N1 (few-shot) | A4 vs few-shot |
|---|---|---|---|---|---|
| arc_easy | gptq | inconclusive | WITHIN NOISE | beyond | WITHIN NOISE |
| arc_easy | awq | within | WITHIN NOISE | beyond | WITHIN NOISE |
| arc_easy | bnb4 | inconclusive | WITHIN NOISE | beyond | WITHIN NOISE |
| boolq | gptq | beyond | WITHIN NOISE | beyond | WITHIN NOISE |
| boolq | awq | beyond | WITHIN NOISE | inconclusive | WITHIN NOISE |
| boolq | bnb4 | inconclusive | WITHIN NOISE | within | WITHIN NOISE |
| piqa | gptq | within | WITHIN NOISE | within | WITHIN NOISE |
| piqa | awq | within | WITHIN NOISE | within | WITHIN NOISE |
| piqa | bnb4 | within | WITHIN NOISE | within | WITHIN NOISE |
| openbookqa | gptq | within | WITHIN NOISE | inconclusive | WITHIN NOISE |
| openbookqa | awq | within | WITHIN NOISE | within | WITHIN NOISE |
| openbookqa | bnb4 | within | WITHIN NOISE | within | WITHIN NOISE |
| hellaswag | gptq | within | WITHIN NOISE | within | WITHIN NOISE |
| hellaswag | awq | within | WITHIN NOISE | within | WITHIN NOISE |
| hellaswag | bnb4 | within | WITHIN NOISE | within | WITHIN NOISE |
## 4b. Reading the verdicts: what the noise is made of (computed, descriptive)

Template and exemplar changes are not neutral: some prompts are better than others. Compression is small and one-directional.

| Benchmark | Base accuracy across T0-T4 (min-max) | Base accuracy across F1-F5 (min-max) | Draws where quant accuracy < base accuracy (of 30: 3 methods x 10 draws) |
|---|---|---|---|
| arc_easy | 74.0%-83.7% (spread 9.7 pp) | 84.0%-87.4% (spread 3.4 pp) | 26 |
| boolq | 85.6%-86.6% (spread 1.0 pp) | 85.9%-87.4% (spread 1.4 pp) | 26 |
| piqa | 79.2%-80.8% (spread 1.6 pp) | 79.8%-80.8% (spread 1.0 pp) | 20 |
| openbookqa | 46.2%-51.6% (spread 5.4 pp) | 44.2%-52.0% (spread 7.8 pp) | 19 |
| hellaswag | 77.6%-79.7% (spread 2.1 pp) | 78.5%-80.0% (spread 1.5 pp) | 30 |

So "within noise" means: compression changes no more answers than switching between these 5 templates (or exemplar sets) does, and switching templates can move accuracy by several points. It does not mean compression is harmless: it lowers accuracy in most draws, while template and exemplar changes go both ways.


Raw-loglik scoring (secondary), same analysis: beyond template noise in 0/15, beyond few-shot noise in 0/15.

## 5. Templates (arc_easy shown; all 25 in `docs/amendment4.md`)

- **T0**: `Question: {{question}}\nAnswer:`
- **T1**: `Q: {{question}}\nA:`
- **T2**: `Choose the best answer.\nQuestion: {{question}}\nAnswer:`
- **T3**: `Question: {{question}}\n\nAnswer:`
- **T4**: `{{question}}\nThe answer is:`

Few-shot exemplar ids (train split) per draw, read back from each run's metadata:

| Task | F1 | F2 | F3 | F4 | F5 | all distinct |
|---|---|---|---|---|---|---|
| arc_easy | 240, 811, 373 | 2133, 1725, 904 | 2037, 1474, 907 | 1724, 435, 2210 | 1978, 1634, 2201 | True |
| boolq | 960, 3244, 1495 | 8535, 6901, 3619 | 8148, 9155, 5898 | 6899, 1742, 8842 | 7915, 6539, 8805 | True |
| piqa | 13052, 15213, 960 | 8535, 9759, 6901 | 8148, 9155, 5898 | 6899, 1742, 15992 | 7915, 12935, 14781 | True |
| openbookqa | 480, 1622, 747 | 4267, 4879, 3450 | 4074, 4577, 2949 | 3449, 871, 4421 | 3957, 3269, 4402 | True |
| hellaswag | 3842, 12978, 5981 | 34140, 39039, 27607 | 32593, 36623, 23592 | 27598, 6968, 35369 | 31661, 26158, 35222 | True |

## 6. Verification

- boolq awq source A draw t0 (token): recomputed 3.150%, analysis 3.150%: match
- boolq awq source A draw t0 (raw): recomputed 3.150%, analysis 3.150%: match
- boolq awq source A draw t1 (token): recomputed 3.364%, analysis 3.364%: match
- boolq awq source A draw t1 (raw): recomputed 3.364%, analysis 3.364%: match
- boolq awq source A draw t2 (token): recomputed 3.792%, analysis 3.792%: match
- boolq awq source A draw t2 (raw): recomputed 3.792%, analysis 3.792%: match
- boolq awq source A draw t3 (token): recomputed 3.823%, analysis 3.823%: match
- boolq awq source A draw t3 (raw): recomputed 3.823%, analysis 3.823%: match
- boolq awq source A draw t4 (token): recomputed 3.731%, analysis 3.731%: match
- boolq awq source A draw t4 (raw): recomputed 3.731%, analysis 3.731%: match
- boolq gptq source A draw t0 (token): recomputed 4.190%, analysis 4.190%: match
- boolq gptq source A draw t0 (raw): recomputed 4.190%, analysis 4.190%: match
- boolq gptq source A draw t1 (token): recomputed 3.792%, analysis 3.792%: match
- boolq gptq source A draw t1 (raw): recomputed 3.792%, analysis 3.792%: match
- boolq gptq source A draw t2 (token): recomputed 4.067%, analysis 4.067%: match
- boolq gptq source A draw t2 (raw): recomputed 4.067%, analysis 4.067%: match
- boolq gptq source A draw t3 (token): recomputed 5.046%, analysis 5.046%: match
- boolq gptq source A draw t3 (raw): recomputed 5.046%, analysis 5.046%: match
- boolq gptq source A draw t4 (token): recomputed 5.596%, analysis 5.596%: match
- boolq gptq source A draw t4 (raw): recomputed 5.596%, analysis 5.596%: match
- openbookqa gptq source B draw f1 (token): recomputed 5.000%, analysis 5.000%: match
- openbookqa gptq source B draw f1 (raw): recomputed 7.600%, analysis 7.600%: match
- openbookqa gptq source B draw f2 (token): recomputed 5.800%, analysis 5.800%: match
- openbookqa gptq source B draw f2 (raw): recomputed 8.000%, analysis 8.000%: match
- openbookqa gptq source B draw f3 (token): recomputed 7.600%, analysis 7.600%: match
- openbookqa gptq source B draw f3 (raw): recomputed 6.600%, analysis 6.600%: match
- openbookqa gptq source B draw f4 (token): recomputed 5.600%, analysis 5.600%: match
- openbookqa gptq source B draw f4 (raw): recomputed 5.400%, analysis 5.400%: match
- openbookqa gptq source B draw f5 (token): recomputed 6.600%, analysis 6.600%: match
- openbookqa gptq source B draw f5 (raw): recomputed 8.000%, analysis 8.000%: match
- Item alignment: arc_easy 40 runs × 2376 items, identical ids: True; boolq 40 runs × 3270 items, identical ids: True; piqa 40 runs × 1838 items, identical ids: True; openbookqa 40 runs × 500 items, identical ids: True; hellaswag 40 runs × 10042 items, identical ids: True
- Checksums: 57 pre-registration / amendment / frozen files recomputed; changed: none.

## 7. Failures, deviations, GPU time, files

- **Failures:** 1 cell failed twice in the queue (AWQ / F5 / hellaswag, out of GPU memory at batch 16); recovered by the logged deviation below, so all 200 cells exist
- **GPU time:** 16.6 GPU-h of evaluation for the 120 new cells (sum of per-run load + eval time; queue wall time 971 min plus 62 min for the recovered cell); 0.15 h of sanity runs; about 0.2 h of reproduction and allocator checks. Projection was ~18 h.
- **Deviations:**
  - Timing projection from Amendment 3's measured full suites instead of a new timing run (stated in amendment4.md section 4).
  - AWQ / F5 / hellaswag ran out of memory twice at batch 16 (fragmentation: 1.6 GB reserved but unallocated). `expandable_segments` could not be used (it needs NVML, broken by the driver package update). Re-run once at batch 16 with `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256`, after two registered cells re-ran bit-identically with that setting. Logged in `docs/amendment4_deviations.md` before the re-run and before any analysis.
  - Driver state: userspace libcuda 595.112.07 with kernel module 595.91.07 for the whole run (no reboot; every new cell records the same kernel module). 5 registered cells reproduced bit-identically in this state before the runs.
  - No git commands were run (as instructed); per-run code provenance is SHA-256 of the code files. The project directory does contain a git repository from earlier work.
- **Amendment:** `docs/amendment4.md`, SHA-256 `71188cc98cffcd86696b1375c3ab982d01acd0fdfb9829aec29383a5533518f7`, written 2026-11-12 21:16:05 EST; unchanged since: True.
- **Files created:**
  - `docs/amend4_checksums_before.txt`
  - `docs/amendment4.md`
  - `docs/amendment4_hash.txt`
  - `docs/amendment4_deviations.md`
  - `scripts/amend4_conditions.py`
  - `scripts/amend4_run_eval.py`
  - `scripts/amend4_env.sh`
  - `scripts/amend4_queue.sh`
  - `scripts/amend4_fix_oom.sh`
  - `scripts/amend4_fix_oom2.sh`
  - `scripts/amend4_tasks/ (20 task YAMLs, templates.json, fewshot_draws.json)`
  - `analysis/amend4_analyze.py`
  - `analysis/amend4_test_analyze.py`
  - `analysis/amend4_verify.py`
  - `analysis/amend4_report.py`
  - `results/amend4_notes.json`
  - `results/amend4_report.md`
  - `/var/tmp/smv5809/qnf/results/amendment_4/ (120 run dirs, _analysis/, _failures.txt, check dirs)`
  - `/var/tmp/smv5809/qnf/results/amendment_4_sanity/ (38 quick runs + determinism pair)`
  - `results_backup/amend4/ (copy of amendment_4/)`
  - `logs/amend4_*.log`

## 8. Caveats

- One model (Qwen2.5-7B-Instruct), one GPU type.
- 5 draws per source: the 95th percentile of 20 pair values is close to their maximum, and the draws are not a random sample of all reasonable prompts or exemplar sets. The template family (framing rewordings) is a small, hand-written subset of possible prompts.
- Few-shot draws differ in prompt length; that is part of the noise source.
- Draws are fixed, so bootstrap CIs cover item sampling only, not which templates or exemplars were drawn.
- Reused cells (T0, T1, F1, F2) come from the main study and Amendment 3 on the same machine and settings; the driver-state check showed bit-identical reproduction.
- Exploratory, after the Amendment 3 results were known.

