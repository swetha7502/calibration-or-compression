# v2 results: compression vs prompt and few-shot noise, direction, and a 3-bit positive control

Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct, h3godel. 10 draws per model: 5 templates (0-shot) and 5 few-shot exemplar sets.
**Flips = AllFlips** (any change of the predicted option), token-mean scoring. **Bootstrap:** paired item bootstrap, B = 10,000, one joint item resample for all runs of a benchmark. Exploratory throughout.

## Anything that contradicts "flips ≠ harm"

- Qwen2.5-7B ARC-E AWQ-W4: the quantized model is more few-shot-sensitive than base (median pair flips +1.0 [+0.1, +1.7] pp).
- Qwen2.5-7B ARC-E NF4: the quantized model is more few-shot-sensitive than base (median pair flips +1.0 [+0.3, +1.7] pp).
- Qwen2.5-7B BoolQ GPTQ-W4: the quantized model is more template-sensitive than base (median pair flips +1.0 [+0.4, +1.6] pp).
- Qwen2.5-7B BoolQ GPTQ-W4: compression flips are LARGER than a typical few-shot switch (+0.8 [+0.3, +1.3] pp).
- Qwen2.5-7B BoolQ GPTQ-W4: the quantized model is more few-shot-sensitive than base (median pair flips +0.8 [+0.2, +1.3] pp).
- Qwen2.5-7B BoolQ NF4: the quantized model is more template-sensitive than base (median pair flips +0.9 [+0.2, +1.5] pp).
- Qwen2.5-7B HellaSwag AWQ-W4: the quantized model is more few-shot-sensitive than base (median pair flips +0.4 [+0.0, +0.7] pp).
- Qwen2.5-7B HellaSwag NF4: the quantized model is more few-shot-sensitive than base (median pair flips +0.5 [+0.1, +0.8] pp).
- Llama-3.1-8B ARC-E GPTQ-W4: the quantized model is more template-sensitive than base (median pair flips +3.6 [+2.3, +4.5] pp).
- Llama-3.1-8B ARC-E GPTQ-W4: the quantized model is more few-shot-sensitive than base (median pair flips +1.5 [+0.7, +2.1] pp).
- Llama-3.1-8B ARC-E NF4: the quantized model is more template-sensitive than base (median pair flips +1.3 [+0.3, +2.1] pp).
- Llama-3.1-8B BoolQ GPTQ-W4: the quantized model is more template-sensitive than base (median pair flips +1.4 [+0.6, +2.3] pp).
- Llama-3.1-8B BoolQ GPTQ-W4: the quantized model is more few-shot-sensitive than base (median pair flips +1.3 [+0.7, +1.9] pp).
- Llama-3.1-8B BoolQ AWQ-W4: the quantized model is more template-sensitive than base (median pair flips +1.1 [+0.3, +1.8] pp).
- Llama-3.1-8B BoolQ NF4: the quantized model is more template-sensitive than base (median pair flips +1.1 [+0.4, +1.7] pp).
- Llama-3.1-8B BoolQ NF4: the quantized model is more few-shot-sensitive than base (median pair flips +0.8 [+0.2, +1.4] pp).
- Llama-3.1-8B HellaSwag GPTQ-W4: compression flips are LARGER than a typical template switch (+1.2 [+0.8, +1.6] pp).
- Llama-3.1-8B HellaSwag GPTQ-W4: the quantized model is more template-sensitive than base (median pair flips +0.5 [+0.1, +1.0] pp).
- Llama-3.1-8B HellaSwag NF4: the quantized model is more few-shot-sensitive than base (median pair flips +0.5 [+0.1, +0.8] pp).

## Summary

Compression flips 5.6% (Qwen) / 5.0% (Llama) of answers (median over 15 cells). That is similar to a template switch in 1/15 (Qwen) and 4/15 (Llama) cells, and smaller in 14 and 10. Against a few-shot switch, it is similar in 5 and 3, and smaller in 9 and 12. But it lowers accuracy by 0.72 pp [0.54, 0.89] on Qwen and 0.94 pp [0.77, 1.12] on Llama, significant after Holm in 5/15 and 10/15 cells, while prompt / few-shot switches average +0.19 and -0.13 pp signed (base draw vs base draw, all pairs with a fixed random orientation; post hoc), against a typical size of 1.73 and 1.28 pp. **3-bit:** GPTQ-W3 flips 12.2% / 29.6%. Its flips are LARGER than a template switch in 4/5 and 5/5 cells, and LARGER than a few-shot switch in 5/5 and 5/5. It lowers accuracy by 3.84 pp [3.40, 4.29] (Qwen) and 18.95 pp [18.29, 19.59] (Llama), significant after Holm in 5/5 and 5/5 cells.

- **Open issue, unexplained:** on held-out C4 text, Llama GPTQ-W4 has much higher perplexity than base, and higher than Llama GPTQ-W3 (2048-token windows: base 10.81, W4 17.25, W3 13.80; 512-token windows: W4 seeds 0–4 19.70, 16.77, 22.23, 19.29, 16.47, AWQ 14.49, W3 18.10, base 13.63). The Triton and Torch kernels give identical W4 perplexity, and the rope settings match, so it is not the kernel. On the MCQ benchmarks the ranking is the opposite (W4 costs about 1 pp of accuracy, W3 about 19 pp). Qwen is unremarkable (base 11.62, W4 11.89, W3 13.23).
- **Reference change after seeing results:** the pre-set base-vs-base reference (fixed-seed pairing) was not a valid null (several draws shared one partner, so it inherited that draw's accuracy; Llama pooled -0.61 pp). A post-hoc reference (all pairs, fixed random orientation) is used in the summary; both are shown in A3. See `notes/log.md`.

## A5. Flips ≠ harm (main table)

Compression: AllFlips, median over 10 draws; Δacc and |Δacc| as means over the 10 draws (Δacc with 95% CI). Switch: median over the 10 base-model draw pairs of that source, as AllFlips and |Δacc|. A switch has no direction: swapping the pair flips its sign.

| Model | Bench. | Method | Compression flips | Compression Δacc (pp) [95% CI] | Compression \|Δacc\| | Template switch flips / \|Δacc\| | Few-shot switch flips / \|Δacc\| |
|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | ARC-E | GPTQ-W4 | 6.5% | -0.55 [-1.01, -0.09] | 0.80 | 14.0% / 4.69 | 5.5% / 1.16 |
| Qwen2.5-7B | ARC-E | AWQ-W4 | 5.9% | -1.12 [-1.56, -0.69] | 1.12 | 14.0% / 4.69 | 5.5% / 1.16 |
| Qwen2.5-7B | ARC-E | NF4 | 5.6% | -1.07 [-1.48, -0.67] | 1.40 | 14.0% / 4.69 | 5.5% / 1.16 |
| Qwen2.5-7B | ARC-E | GPTQ-W3 | 14.9% | -4.98 [-5.83, -4.13] | 4.98 | 14.0% / 4.69 | 5.5% / 1.16 |
| Qwen2.5-7B | BoolQ | GPTQ-W4 | 4.1% | -0.98 [-1.37, -0.59] | 0.98 | 4.7% / 0.47 | 3.2% / 0.35 |
| Qwen2.5-7B | BoolQ | AWQ-W4 | 3.3% | -0.46 [-0.79, -0.11] | 0.55 | 4.7% / 0.47 | 3.2% / 0.35 |
| Qwen2.5-7B | BoolQ | NF4 | 3.6% | -0.34 [-0.67, -0.01] | 0.48 | 4.7% / 0.47 | 3.2% / 0.35 |
| Qwen2.5-7B | BoolQ | GPTQ-W3 | 10.9% | -3.71 [-4.45, -2.94] | 3.71 | 4.7% / 0.47 | 3.2% / 0.35 |
| Qwen2.5-7B | PIQA | GPTQ-W4 | 6.0% | -0.29 [-0.83, +0.27] | 0.52 | 7.7% / 0.79 | 7.6% / 0.65 |
| Qwen2.5-7B | PIQA | AWQ-W4 | 5.9% | -1.21 [-1.75, -0.69] | 1.27 | 7.7% / 0.79 | 7.6% / 0.65 |
| Qwen2.5-7B | PIQA | NF4 | 5.0% | -0.05 [-0.53, +0.43] | 0.48 | 7.7% / 0.79 | 7.6% / 0.65 |
| Qwen2.5-7B | PIQA | GPTQ-W3 | 12.2% | -2.75 [-3.68, -1.84] | 2.75 | 7.7% / 0.79 | 7.6% / 0.65 |
| Qwen2.5-7B | OBQA | GPTQ-W4 | 9.7% | -0.48 [-1.42, +0.48] | 0.96 | 24.5% / 4.00 | 17.8% / 2.30 |
| Qwen2.5-7B | OBQA | AWQ-W4 | 10.1% | -1.14 [-2.14, -0.12] | 1.18 | 24.5% / 4.00 | 17.8% / 2.30 |
| Qwen2.5-7B | OBQA | NF4 | 9.6% | -0.24 [-1.14, +0.68] | 1.24 | 24.5% / 4.00 | 17.8% / 2.30 |
| Qwen2.5-7B | OBQA | GPTQ-W3 | 21.3% | -3.00 [-4.56, -1.38] | 3.00 | 24.5% / 4.00 | 17.8% / 2.30 |
| Qwen2.5-7B | HellaSwag | GPTQ-W4 | 4.2% | -1.15 [-1.35, -0.95] | 1.15 | 7.2% / 0.96 | 5.5% / 0.57 |
| Qwen2.5-7B | HellaSwag | AWQ-W4 | 3.8% | -0.73 [-0.91, -0.56] | 0.73 | 7.2% / 0.96 | 5.5% / 0.57 |
| Qwen2.5-7B | HellaSwag | NF4 | 3.6% | -0.97 [-1.15, -0.80] | 0.97 | 7.2% / 0.96 | 5.5% / 0.57 |
| Qwen2.5-7B | HellaSwag | GPTQ-W3 | 9.9% | -4.79 [-5.16, -4.42] | 4.79 | 7.2% / 0.96 | 5.5% / 0.57 |
| Llama-3.1-8B | ARC-E | GPTQ-W4 | 7.6% | -2.22 [-2.77, -1.68] | 2.22 | 10.3% / 3.41 | 5.7% / 0.21 |
| Llama-3.1-8B | ARC-E | AWQ-W4 | 5.9% | -1.30 [-1.74, -0.85] | 1.35 | 10.3% / 3.41 | 5.7% / 0.21 |
| Llama-3.1-8B | ARC-E | NF4 | 5.3% | -0.79 [-1.20, -0.40] | 0.83 | 10.3% / 3.41 | 5.7% / 0.21 |
| Llama-3.1-8B | ARC-E | GPTQ-W3 | 29.6% | -19.28 [-20.55, -18.03] | 19.28 | 10.3% / 3.41 | 5.7% / 0.21 |
| Llama-3.1-8B | BoolQ | GPTQ-W4 | 6.1% | -0.67 [-1.09, -0.23] | 0.70 | 7.6% / 1.71 | 5.2% / 0.57 |
| Llama-3.1-8B | BoolQ | AWQ-W4 | 4.4% | -1.08 [-1.43, -0.73] | 1.08 | 7.6% / 1.71 | 5.2% / 0.57 |
| Llama-3.1-8B | BoolQ | NF4 | 4.0% | -0.43 [-0.77, -0.08] | 0.66 | 7.6% / 1.71 | 5.2% / 0.57 |
| Llama-3.1-8B | BoolQ | GPTQ-W3 | 36.0% | -25.81 [-26.91, -24.72] | 25.81 | 7.6% / 1.71 | 5.2% / 0.57 |
| Llama-3.1-8B | PIQA | GPTQ-W4 | 4.4% | -0.88 [-1.39, -0.35] | 0.88 | 5.0% / 0.30 | 4.6% / 0.68 |
| Llama-3.1-8B | PIQA | AWQ-W4 | 3.2% | -0.14 [-0.57, +0.28] | 0.36 | 5.0% / 0.30 | 4.6% / 0.68 |
| Llama-3.1-8B | PIQA | NF4 | 3.0% | -0.87 [-1.29, -0.44] | 0.87 | 5.0% / 0.30 | 4.6% / 0.68 |
| Llama-3.1-8B | PIQA | GPTQ-W3 | 19.5% | -12.59 [-13.95, -11.22] | 12.59 | 5.0% / 0.30 | 4.6% / 0.68 |
| Llama-3.1-8B | OBQA | GPTQ-W4 | 9.8% | -1.76 [-2.88, -0.68] | 1.76 | 17.6% / 1.50 | 13.3% / 2.70 |
| Llama-3.1-8B | OBQA | AWQ-W4 | 8.1% | -0.50 [-1.40, +0.40] | 1.02 | 17.6% / 1.50 | 13.3% / 2.70 |
| Llama-3.1-8B | OBQA | NF4 | 7.7% | -0.16 [-0.98, +0.70] | 1.00 | 17.6% / 1.50 | 13.3% / 2.70 |
| Llama-3.1-8B | OBQA | GPTQ-W3 | 30.3% | -10.68 [-13.04, -8.28] | 10.68 | 17.6% / 1.50 | 13.3% / 2.70 |
| Llama-3.1-8B | HellaSwag | GPTQ-W4 | 5.0% | -1.87 [-2.11, -1.63] | 1.87 | 4.0% / 0.56 | 5.2% / 0.18 |
| Llama-3.1-8B | HellaSwag | AWQ-W4 | 3.6% | -0.68 [-0.87, -0.49] | 0.68 | 4.0% / 0.56 | 5.2% / 0.18 |
| Llama-3.1-8B | HellaSwag | NF4 | 3.8% | -0.78 [-0.98, -0.58] | 0.78 | 4.0% / 0.56 | 5.2% / 0.18 |
| Llama-3.1-8B | HellaSwag | GPTQ-W3 | 28.8% | -26.39 [-27.07, -25.72] | 26.39 | 4.0% / 0.56 | 5.2% / 0.18 |

## A2. Symmetric verdict: compression median flips − base-noise median flips

LARGER / SMALLER if the 95% CI lies entirely above / below 0, otherwise SIMILAR. EQUIVALENT if the 90% CI lies within ±1 pp.

| Model | Method | Source | LARGER | SIMILAR | SMALLER | EQUIVALENT |
|---|---|---|---|---|---|---|
| Qwen2.5-7B | GPTQ-W4 | templates | 0/5 | 1/5 | 4/5 | 1/5 |
| Qwen2.5-7B | GPTQ-W4 | few-shot | 1/5 | 1/5 | 3/5 | 1/5 |
| Qwen2.5-7B | AWQ-W4 | templates | 0/5 | 0/5 | 5/5 | 0/5 |
| Qwen2.5-7B | AWQ-W4 | few-shot | 0/5 | 2/5 | 3/5 | 2/5 |
| Qwen2.5-7B | NF4 | templates | 0/5 | 0/5 | 5/5 | 0/5 |
| Qwen2.5-7B | NF4 | few-shot | 0/5 | 2/5 | 3/5 | 1/5 |
| Qwen2.5-7B | GPTQ-W3 | templates | 4/5 | 1/5 | 0/5 | 0/5 |
| Qwen2.5-7B | GPTQ-W3 | few-shot | 5/5 | 0/5 | 0/5 | 0/5 |
| Llama-3.1-8B | GPTQ-W4 | templates | 1/5 | 3/5 | 1/5 | 2/5 |
| Llama-3.1-8B | GPTQ-W4 | few-shot | 0/5 | 3/5 | 2/5 | 3/5 |
| Llama-3.1-8B | AWQ-W4 | templates | 0/5 | 0/5 | 5/5 | 1/5 |
| Llama-3.1-8B | AWQ-W4 | few-shot | 0/5 | 0/5 | 5/5 | 0/5 |
| Llama-3.1-8B | NF4 | templates | 0/5 | 1/5 | 4/5 | 1/5 |
| Llama-3.1-8B | NF4 | few-shot | 0/5 | 0/5 | 5/5 | 0/5 |
| Llama-3.1-8B | GPTQ-W3 | templates | 5/5 | 0/5 | 0/5 | 0/5 |
| Llama-3.1-8B | GPTQ-W3 | few-shot | 5/5 | 0/5 | 0/5 | 0/5 |

| Model | Bench. | Method | Templates: diff [95% CI], label | Few-shot: diff [95% CI], label |
|---|---|---|---|---|
| Qwen2.5-7B | ARC-E | GPTQ-W4 | -4.9 [-5.9, -4.0] SMALLER | +0.1 [-0.7, +0.9] SIMILAR EQUIV. |
| Qwen2.5-7B | ARC-E | AWQ-W4 | -6.1 [-7.1, -4.7] SMALLER | -0.3 [-0.9, +0.5] SIMILAR EQUIV. |
| Qwen2.5-7B | ARC-E | NF4 | -6.3 [-7.2, -5.1] SMALLER | -0.7 [-1.3, +0.1] SIMILAR |
| Qwen2.5-7B | ARC-E | GPTQ-W3 | +4.0 [+2.7, +5.2] LARGER | +7.2 [+6.0, +8.4] LARGER |
| Qwen2.5-7B | BoolQ | GPTQ-W4 | -0.5 [-1.0, +0.2] SIMILAR EQUIV. | +0.8 [+0.3, +1.3] LARGER |
| Qwen2.5-7B | BoolQ | AWQ-W4 | -1.0 [-1.7, -0.6] SMALLER | -0.0 [-0.4, +0.5] SIMILAR EQUIV. |
| Qwen2.5-7B | BoolQ | NF4 | -1.0 [-1.7, -0.5] SMALLER | +0.3 [-0.2, +0.8] SIMILAR EQUIV. |
| Qwen2.5-7B | BoolQ | GPTQ-W3 | +6.3 [+5.6, +7.5] LARGER | +7.1 [+6.4, +8.2] LARGER |
| Qwen2.5-7B | PIQA | GPTQ-W4 | -1.9 [-2.9, -1.1] SMALLER | -1.3 [-2.5, -0.7] SMALLER |
| Qwen2.5-7B | PIQA | AWQ-W4 | -2.1 [-3.1, -1.3] SMALLER | -1.2 [-2.2, -0.4] SMALLER |
| Qwen2.5-7B | PIQA | NF4 | -3.2 [-4.2, -2.5] SMALLER | -2.3 [-3.1, -1.4] SMALLER |
| Qwen2.5-7B | PIQA | GPTQ-W3 | +3.9 [+2.6, +5.0] LARGER | +4.6 [+3.6, +5.8] LARGER |
| Qwen2.5-7B | OBQA | GPTQ-W4 | -14.3 [-16.2, -9.9] SMALLER | -8.8 [-11.1, -6.4] SMALLER |
| Qwen2.5-7B | OBQA | AWQ-W4 | -14.5 [-16.8, -10.4] SMALLER | -7.6 [-10.5, -5.6] SMALLER |
| Qwen2.5-7B | OBQA | NF4 | -15.7 [-17.9, -11.7] SMALLER | -7.4 [-10.6, -5.9] SMALLER |
| Qwen2.5-7B | OBQA | GPTQ-W3 | -1.7 [-5.2, +1.9] SIMILAR | +2.4 [+0.2, +5.9] LARGER |
| Qwen2.5-7B | HellaSwag | GPTQ-W4 | -3.0 [-3.4, -2.5] SMALLER | -1.7 [-2.1, -1.3] SMALLER |
| Qwen2.5-7B | HellaSwag | AWQ-W4 | -3.3 [-3.7, -2.8] SMALLER | -1.7 [-2.2, -1.4] SMALLER |
| Qwen2.5-7B | HellaSwag | NF4 | -3.4 [-3.9, -2.9] SMALLER | -2.1 [-2.4, -1.7] SMALLER |
| Qwen2.5-7B | HellaSwag | GPTQ-W3 | +3.2 [+2.6, +3.8] LARGER | +3.7 [+3.2, +4.2] LARGER |
| Llama-3.1-8B | ARC-E | GPTQ-W4 | +0.2 [-1.0, +1.3] SIMILAR | +0.8 [-0.0, +1.5] SIMILAR |
| Llama-3.1-8B | ARC-E | AWQ-W4 | -3.4 [-4.1, -2.1] SMALLER | -1.1 [-1.9, -0.4] SMALLER |
| Llama-3.1-8B | ARC-E | NF4 | -3.9 [-4.8, -2.9] SMALLER | -1.4 [-2.1, -0.8] SMALLER |
| Llama-3.1-8B | ARC-E | GPTQ-W3 | +15.8 [+14.1, +17.5] LARGER | +27.2 [+25.3, +28.7] LARGER |
| Llama-3.1-8B | BoolQ | GPTQ-W4 | -0.2 [-1.1, +0.5] SIMILAR EQUIV. | -0.1 [-0.9, +0.4] SIMILAR EQUIV. |
| Llama-3.1-8B | BoolQ | AWQ-W4 | -3.1 [-3.9, -2.4] SMALLER | -0.7 [-1.3, -0.1] SMALLER |
| Llama-3.1-8B | BoolQ | NF4 | -3.0 [-3.8, -2.4] SMALLER | -1.5 [-2.1, -0.9] SMALLER |
| Llama-3.1-8B | BoolQ | GPTQ-W3 | +26.6 [+24.7, +27.8] LARGER | +35.6 [+34.0, +37.4] LARGER |
| Llama-3.1-8B | PIQA | GPTQ-W4 | -0.1 [-1.0, +0.7] SIMILAR EQUIV. | -0.3 [-1.1, +0.4] SIMILAR EQUIV. |
| Llama-3.1-8B | PIQA | AWQ-W4 | -1.1 [-2.0, -0.3] SMALLER | -1.5 [-2.4, -1.0] SMALLER |
| Llama-3.1-8B | PIQA | NF4 | -1.6 [-2.4, -0.7] SMALLER | -1.6 [-2.4, -1.0] SMALLER |
| Llama-3.1-8B | PIQA | GPTQ-W3 | +11.3 [+10.0, +12.9] LARGER | +17.0 [+15.3, +18.7] LARGER |
| Llama-3.1-8B | OBQA | GPTQ-W4 | -6.8 [-9.9, -4.2] SMALLER | -4.1 [-6.2, -1.8] SMALLER |
| Llama-3.1-8B | OBQA | AWQ-W4 | -8.8 [-11.4, -6.3] SMALLER | -6.1 [-7.8, -4.0] SMALLER |
| Llama-3.1-8B | OBQA | NF4 | -9.6 [-11.9, -7.0] SMALLER | -7.3 [-8.8, -4.4] SMALLER |
| Llama-3.1-8B | OBQA | GPTQ-W3 | +10.4 [+6.6, +13.4] LARGER | +20.9 [+16.9, +23.7] LARGER |
| Llama-3.1-8B | HellaSwag | GPTQ-W4 | +1.2 [+0.8, +1.6] LARGER | -0.6 [-1.0, -0.2] SMALLER EQUIV. |
| Llama-3.1-8B | HellaSwag | AWQ-W4 | -0.4 [-0.7, -0.0] SMALLER EQUIV. | -1.6 [-2.0, -1.3] SMALLER |
| Llama-3.1-8B | HellaSwag | NF4 | -0.0 [-0.4, +0.2] SIMILAR EQUIV. | -1.5 [-1.9, -1.1] SMALLER |
| Llama-3.1-8B | HellaSwag | GPTQ-W3 | +19.7 [+18.8, +20.5] LARGER | +35.0 [+34.0, +36.0] LARGER |

## A1. Noise floors: base vs quantized, separately

Median [IQR] and max of the 10 same-model draw pairs (no percentile is claimed from 10 values). Difference = quantized median − base median, with 95% CI.

| Model | Bench. | Method | Src | Base pairs: median [IQR] / max | Quant pairs: median [IQR] / max | Quant − base [95% CI] |
|---|---|---|---|---|---|---|
| Qwen2.5-7B | ARC-E | GPTQ-W4 | T | 14.0 [13.0, 14.9] / 16.5 | 13.8 [12.8, 14.5] / 16.8 | -0.2 [-1.2, +0.8] |
| Qwen2.5-7B | ARC-E | GPTQ-W4 | F | 5.5 [5.1, 6.4] / 7.6 | 6.0 [5.5, 7.6] / 8.6 | +0.5 [-0.3, +1.1] |
| Qwen2.5-7B | ARC-E | AWQ-W4 | T | 14.0 [13.0, 14.9] / 16.5 | 14.9 [13.3, 15.3] / 19.3 | +0.9 [-0.2, +1.7] |
| Qwen2.5-7B | ARC-E | AWQ-W4 | F | 5.5 [5.1, 6.4] / 7.6 | 6.5 [5.5, 7.3] / 8.4 | +1.0 [+0.1, +1.7] |
| Qwen2.5-7B | ARC-E | NF4 | T | 14.0 [13.0, 14.9] / 16.5 | 14.8 [14.0, 16.9] / 18.8 | +0.8 [-0.1, +1.8] |
| Qwen2.5-7B | ARC-E | NF4 | F | 5.5 [5.1, 6.4] / 7.6 | 6.5 [5.9, 7.4] / 9.5 | +1.0 [+0.3, +1.7] |
| Qwen2.5-7B | ARC-E | GPTQ-W3 | T | 14.0 [13.0, 14.9] / 16.5 | 16.7 [15.5, 17.6] / 18.5 | +2.7 [+1.3, +3.9] |
| Qwen2.5-7B | ARC-E | GPTQ-W3 | F | 5.5 [5.1, 6.4] / 7.6 | 9.6 [9.2, 10.7] / 11.4 | +4.1 [+3.2, +5.2] |
| Qwen2.5-7B | BoolQ | GPTQ-W4 | T | 4.7 [4.4, 5.0] / 6.5 | 5.7 [5.4, 6.1] / 7.7 | +1.0 [+0.4, +1.6] |
| Qwen2.5-7B | BoolQ | GPTQ-W4 | F | 3.2 [2.9, 3.4] / 4.2 | 4.0 [3.6, 4.3] / 5.2 | +0.8 [+0.2, +1.3] |
| Qwen2.5-7B | BoolQ | AWQ-W4 | T | 4.7 [4.4, 5.0] / 6.5 | 4.5 [4.4, 5.0] / 6.5 | -0.2 [-0.6, +0.5] |
| Qwen2.5-7B | BoolQ | AWQ-W4 | F | 3.2 [2.9, 3.4] / 4.2 | 3.6 [3.4, 3.9] / 4.4 | +0.4 [-0.1, +0.9] |
| Qwen2.5-7B | BoolQ | NF4 | T | 4.7 [4.4, 5.0] / 6.5 | 5.6 [4.8, 6.0] / 6.9 | +0.9 [+0.2, +1.5] |
| Qwen2.5-7B | BoolQ | NF4 | F | 3.2 [2.9, 3.4] / 4.2 | 3.5 [3.3, 3.9] / 4.1 | +0.4 [-0.1, +0.9] |
| Qwen2.5-7B | BoolQ | GPTQ-W3 | T | 4.7 [4.4, 5.0] / 6.5 | 10.6 [9.4, 11.0] / 13.0 | +5.8 [+5.0, +6.7] |
| Qwen2.5-7B | BoolQ | GPTQ-W3 | F | 3.2 [2.9, 3.4] / 4.2 | 6.4 [6.1, 6.7] / 7.3 | +3.2 [+2.5, +3.9] |
| Qwen2.5-7B | PIQA | GPTQ-W4 | T | 7.7 [7.5, 8.4] / 8.6 | 7.8 [7.1, 8.2] / 8.8 | +0.1 [-0.9, +0.8] |
| Qwen2.5-7B | PIQA | GPTQ-W4 | F | 7.6 [7.5, 8.1] / 8.5 | 7.5 [6.9, 8.2] / 8.7 | -0.1 [-1.0, +0.7] |
| Qwen2.5-7B | PIQA | AWQ-W4 | T | 7.7 [7.5, 8.4] / 8.6 | 8.1 [7.4, 8.6] / 8.9 | +0.4 [-0.5, +1.1] |
| Qwen2.5-7B | PIQA | AWQ-W4 | F | 7.6 [7.5, 8.1] / 8.5 | 7.4 [7.1, 7.8] / 8.7 | -0.2 [-1.1, +0.7] |
| Qwen2.5-7B | PIQA | NF4 | T | 7.7 [7.5, 8.4] / 8.6 | 7.9 [7.1, 8.2] / 9.0 | +0.2 [-0.8, +0.8] |
| Qwen2.5-7B | PIQA | NF4 | F | 7.6 [7.5, 8.1] / 8.5 | 7.6 [7.3, 7.8] / 8.3 | +0.0 [-0.9, +0.7] |
| Qwen2.5-7B | PIQA | GPTQ-W3 | T | 7.7 [7.5, 8.4] / 8.6 | 8.6 [7.7, 9.9] / 10.3 | +0.9 [-0.2, +2.1] |
| Qwen2.5-7B | PIQA | GPTQ-W3 | F | 7.6 [7.5, 8.1] / 8.5 | 10.2 [9.6, 10.5] / 11.5 | +2.6 [+1.3, +3.6] |
| Qwen2.5-7B | OBQA | GPTQ-W4 | T | 24.5 [19.1, 25.6] / 26.8 | 24.1 [21.4, 27.9] / 29.0 | -0.4 [-2.3, +2.9] |
| Qwen2.5-7B | OBQA | GPTQ-W4 | F | 17.8 [17.1, 18.6] / 22.4 | 18.5 [17.3, 19.4] / 22.2 | +0.7 [-1.5, +2.6] |
| Qwen2.5-7B | OBQA | AWQ-W4 | T | 24.5 [19.1, 25.6] / 26.8 | 25.2 [18.5, 26.6] / 28.4 | +0.7 [-1.8, +3.3] |
| Qwen2.5-7B | OBQA | AWQ-W4 | F | 17.8 [17.1, 18.6] / 22.4 | 18.5 [17.2, 20.1] / 23.8 | +0.7 [-1.5, +2.9] |
| Qwen2.5-7B | OBQA | NF4 | T | 24.5 [19.1, 25.6] / 26.8 | 25.1 [19.6, 26.1] / 28.2 | +0.6 [-1.7, +2.9] |
| Qwen2.5-7B | OBQA | NF4 | F | 17.8 [17.1, 18.6] / 22.4 | 19.0 [18.4, 19.3] / 21.6 | +1.2 [-0.9, +3.0] |
| Qwen2.5-7B | OBQA | GPTQ-W3 | T | 24.5 [19.1, 25.6] / 26.8 | 26.3 [23.0, 27.6] / 30.6 | +1.8 [-1.1, +5.4] |
| Qwen2.5-7B | OBQA | GPTQ-W3 | F | 17.8 [17.1, 18.6] / 22.4 | 21.8 [19.6, 22.6] / 23.2 | +4.0 [+0.8, +6.2] |
| Qwen2.5-7B | HellaSwag | GPTQ-W4 | T | 7.2 [5.3, 9.5] / 10.3 | 7.5 [5.3, 9.4] / 10.2 | +0.3 [-0.1, +0.7] |
| Qwen2.5-7B | HellaSwag | GPTQ-W4 | F | 5.5 [5.0, 7.3] / 7.6 | 5.7 [5.3, 7.5] / 8.2 | +0.2 [-0.1, +0.6] |
| Qwen2.5-7B | HellaSwag | AWQ-W4 | T | 7.2 [5.3, 9.5] / 10.3 | 6.8 [5.3, 9.4] / 10.2 | -0.4 [-0.8, +0.0] |
| Qwen2.5-7B | HellaSwag | AWQ-W4 | F | 5.5 [5.0, 7.3] / 7.6 | 5.9 [5.4, 7.7] / 8.4 | +0.4 [+0.0, +0.7] |
| Qwen2.5-7B | HellaSwag | NF4 | T | 7.2 [5.3, 9.5] / 10.3 | 7.2 [5.5, 10.0] / 10.7 | +0.0 [-0.4, +0.4] |
| Qwen2.5-7B | HellaSwag | NF4 | F | 5.5 [5.0, 7.3] / 7.6 | 6.0 [5.2, 7.5] / 8.2 | +0.5 [+0.1, +0.8] |
| Qwen2.5-7B | HellaSwag | GPTQ-W3 | T | 7.2 [5.3, 9.5] / 10.3 | 7.4 [5.6, 10.0] / 10.4 | +0.2 [-0.3, +0.8] |
| Qwen2.5-7B | HellaSwag | GPTQ-W3 | F | 5.5 [5.0, 7.3] / 7.6 | 6.9 [5.8, 8.8] / 10.3 | +1.4 [+0.9, +1.9] |
| Llama-3.1-8B | ARC-E | GPTQ-W4 | T | 10.3 [8.6, 11.6] / 12.8 | 14.0 [10.1, 14.5] / 15.4 | +3.6 [+2.3, +4.5] |
| Llama-3.1-8B | ARC-E | GPTQ-W4 | F | 5.7 [5.3, 6.3] / 6.8 | 7.3 [7.0, 7.5] / 7.8 | +1.5 [+0.7, +2.1] |
| Llama-3.1-8B | ARC-E | AWQ-W4 | T | 10.3 [8.6, 11.6] / 12.8 | 11.4 [8.2, 11.9] / 13.4 | +1.1 [-0.1, +1.9] |
| Llama-3.1-8B | ARC-E | AWQ-W4 | F | 5.7 [5.3, 6.3] / 6.8 | 6.3 [5.6, 6.8] / 7.1 | +0.5 [-0.2, +1.1] |
| Llama-3.1-8B | ARC-E | NF4 | T | 10.3 [8.6, 11.6] / 12.8 | 11.6 [8.5, 12.6] / 14.0 | +1.3 [+0.3, +2.1] |
| Llama-3.1-8B | ARC-E | NF4 | F | 5.7 [5.3, 6.3] / 6.8 | 6.5 [6.0, 6.7] / 7.3 | +0.8 [-0.0, +1.3] |
| Llama-3.1-8B | ARC-E | GPTQ-W3 | T | 10.3 [8.6, 11.6] / 12.8 | 20.6 [20.1, 20.9] / 24.8 | +10.3 [+8.9, +11.6] |
| Llama-3.1-8B | ARC-E | GPTQ-W3 | F | 5.7 [5.3, 6.3] / 6.8 | 23.7 [22.2, 24.7] / 26.0 | +17.9 [+16.3, +19.1] |
| Llama-3.1-8B | BoolQ | GPTQ-W4 | T | 7.6 [6.9, 9.9] / 11.2 | 9.0 [7.6, 12.0] / 14.6 | +1.4 [+0.6, +2.3] |
| Llama-3.1-8B | BoolQ | GPTQ-W4 | F | 5.2 [4.6, 5.6] / 7.3 | 6.4 [5.9, 7.0] / 10.0 | +1.3 [+0.7, +1.9] |
| Llama-3.1-8B | BoolQ | AWQ-W4 | T | 7.6 [6.9, 9.9] / 11.2 | 8.7 [7.5, 10.5] / 12.8 | +1.1 [+0.3, +1.8] |
| Llama-3.1-8B | BoolQ | AWQ-W4 | F | 5.2 [4.6, 5.6] / 7.3 | 5.7 [5.3, 6.7] / 7.5 | +0.6 [-0.1, +1.2] |
| Llama-3.1-8B | BoolQ | NF4 | T | 7.6 [6.9, 9.9] / 11.2 | 8.7 [6.7, 9.7] / 10.1 | +1.1 [+0.4, +1.7] |
| Llama-3.1-8B | BoolQ | NF4 | F | 5.2 [4.6, 5.6] / 7.3 | 6.0 [5.5, 6.5] / 8.3 | +0.8 [+0.2, +1.4] |
| Llama-3.1-8B | BoolQ | GPTQ-W3 | T | 7.6 [6.9, 9.9] / 11.2 | 25.4 [23.3, 26.7] / 29.2 | +17.9 [+16.5, +19.0] |
| Llama-3.1-8B | BoolQ | GPTQ-W3 | F | 5.2 [4.6, 5.6] / 7.3 | 40.0 [19.4, 70.2] / 85.7 | +34.8 [+33.1, +36.5] |
| Llama-3.1-8B | PIQA | GPTQ-W4 | T | 5.0 [3.8, 5.2] / 5.6 | 5.4 [4.7, 6.0] / 6.4 | +0.5 [-0.3, +1.4] |
| Llama-3.1-8B | PIQA | GPTQ-W4 | F | 4.6 [4.2, 5.4] / 6.0 | 4.6 [4.1, 5.2] / 5.6 | +0.0 [-0.8, +0.6] |
| Llama-3.1-8B | PIQA | AWQ-W4 | T | 5.0 [3.8, 5.2] / 5.6 | 5.3 [4.3, 5.5] / 6.2 | +0.3 [-0.5, +1.0] |
| Llama-3.1-8B | PIQA | AWQ-W4 | F | 4.6 [4.2, 5.4] / 6.0 | 4.8 [4.4, 5.9] / 7.1 | +0.2 [-0.5, +0.9] |
| Llama-3.1-8B | PIQA | NF4 | T | 5.0 [3.8, 5.2] / 5.6 | 5.7 [3.8, 5.9] / 6.1 | +0.7 [-0.1, +1.4] |
| Llama-3.1-8B | PIQA | NF4 | F | 4.6 [4.2, 5.4] / 6.0 | 4.9 [4.3, 6.1] / 6.8 | +0.3 [-0.5, +0.9] |
| Llama-3.1-8B | PIQA | GPTQ-W3 | T | 5.0 [3.8, 5.2] / 5.6 | 9.5 [8.9, 10.4] / 11.0 | +4.5 [+3.4, +5.7] |
| Llama-3.1-8B | PIQA | GPTQ-W3 | F | 4.6 [4.2, 5.4] / 6.0 | 12.5 [11.9, 13.5] / 14.4 | +7.9 [+6.6, +9.1] |
| Llama-3.1-8B | OBQA | GPTQ-W4 | T | 17.6 [14.1, 20.3] / 21.6 | 18.4 [15.1, 19.7] / 20.4 | +0.8 [-1.8, +2.7] |
| Llama-3.1-8B | OBQA | GPTQ-W4 | F | 13.3 [12.2, 14.1] / 14.6 | 13.5 [12.8, 14.3] / 16.2 | +0.2 [-1.5, +2.2] |
| Llama-3.1-8B | OBQA | AWQ-W4 | T | 17.6 [14.1, 20.3] / 21.6 | 18.4 [14.3, 20.5] / 22.4 | +0.8 [-1.6, +3.1] |
| Llama-3.1-8B | OBQA | AWQ-W4 | F | 13.3 [12.2, 14.1] / 14.6 | 12.4 [11.2, 13.4] / 15.6 | -0.9 [-2.5, +0.9] |
| Llama-3.1-8B | OBQA | NF4 | T | 17.6 [14.1, 20.3] / 21.6 | 18.2 [15.0, 19.9] / 21.2 | +0.6 [-1.6, +2.6] |
| Llama-3.1-8B | OBQA | NF4 | F | 13.3 [12.2, 14.1] / 14.6 | 13.9 [12.0, 15.9] / 17.2 | +0.6 [-1.2, +2.3] |
| Llama-3.1-8B | OBQA | GPTQ-W3 | T | 17.6 [14.1, 20.3] / 21.6 | 28.7 [23.1, 30.9] / 33.2 | +11.1 [+7.2, +14.3] |
| Llama-3.1-8B | OBQA | GPTQ-W3 | F | 13.3 [12.2, 14.1] / 14.6 | 27.6 [25.2, 28.1] / 29.8 | +14.3 [+10.8, +17.2] |
| Llama-3.1-8B | HellaSwag | GPTQ-W4 | T | 4.0 [3.5, 6.7] / 6.8 | 4.6 [4.2, 6.7] / 6.9 | +0.5 [+0.1, +1.0] |
| Llama-3.1-8B | HellaSwag | GPTQ-W4 | F | 5.2 [4.7, 6.9] / 7.5 | 5.5 [4.9, 7.5] / 8.2 | +0.4 [-0.0, +0.8] |
| Llama-3.1-8B | HellaSwag | AWQ-W4 | T | 4.0 [3.5, 6.7] / 6.8 | 4.2 [3.5, 6.8] / 7.1 | +0.2 [-0.2, +0.6] |
| Llama-3.1-8B | HellaSwag | AWQ-W4 | F | 5.2 [4.7, 6.9] / 7.5 | 5.3 [4.6, 7.3] / 7.8 | +0.1 [-0.2, +0.5] |
| Llama-3.1-8B | HellaSwag | NF4 | T | 4.0 [3.5, 6.7] / 6.8 | 4.0 [3.5, 6.2] / 6.3 | +0.0 [-0.3, +0.4] |
| Llama-3.1-8B | HellaSwag | NF4 | F | 5.2 [4.7, 6.9] / 7.5 | 5.7 [4.8, 7.2] / 7.8 | +0.5 [+0.1, +0.8] |
| Llama-3.1-8B | HellaSwag | GPTQ-W3 | T | 4.0 [3.5, 6.7] / 6.8 | 12.8 [9.9, 13.2] / 14.4 | +8.7 [+8.0, +9.3] |
| Llama-3.1-8B | HellaSwag | GPTQ-W3 | F | 5.2 [4.7, 6.9] / 7.5 | 18.3 [15.8, 20.0] / 26.8 | +13.2 [+12.5, +13.9] |

Quantized W4 models more prompt-sensitive than base (CI > 0): Qwen 7/30, Llama 10/30; less sensitive (CI < 0): Qwen 0/30, Llama 0/30.

## A3. Direction over the 10 draws (and A9 McNemar per draw)

Δ = quantized − base on the same draw, mean over 10 draws. 95% CI = paired item bootstrap. p = exact sign-flip test over the 10 draws, Holm-adjusted over the 15 W4 cells per model (W3 over its 5 cells). McNemar = exact test on correctness flips (n10 drops, n01 gains) per draw; the count of draws with p < 0.05 is given, split by direction.

| Model | Bench. | Method | Δacc (pp) [95% CI] | p_Holm | ΔBrier [95% CI] | p_Holm | ΔNLL [95% CI] | p_Holm | McNemar p<0.05: worse / better (of 10) |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | ARC-E | GPTQ-W4 | -0.55 [-1.01, -0.09] | 0.371 | +0.0093 [+0.0056, +0.0131] | 0.135 | +0.0195 [+0.0113, +0.0280] | 0.109 | 2 / 1 |
| Qwen2.5-7B | ARC-E | AWQ-W4 | -1.12 [-1.56, -0.69] | 0.043 | +0.0148 [+0.0115, +0.0180] | 0.029 | +0.0275 [+0.0207, +0.0341] | 0.047 | 5 / 0 |
| Qwen2.5-7B | ARC-E | NF4 | -1.07 [-1.48, -0.67] | 0.232 | +0.0143 [+0.0112, +0.0174] | 0.102 | +0.0312 [+0.0248, +0.0378] | 0.105 | 6 / 1 |
| Qwen2.5-7B | ARC-E | GPTQ-W3 | -4.98 [-5.83, -4.13] | 0.010 | +0.0688 [+0.0609, +0.0767] | 0.010 | +0.1309 [+0.1132, +0.1484] | 0.010 | 10 / 0 |
| Qwen2.5-7B | BoolQ | GPTQ-W4 | -0.98 [-1.37, -0.59] | 0.029 | +0.0179 [+0.0109, +0.0247] | 0.029 | +0.0415 [+0.0032, +0.0804] | 0.205 | 7 / 0 |
| Qwen2.5-7B | BoolQ | AWQ-W4 | -0.46 [-0.79, -0.11] | 0.105 | +0.0088 [+0.0028, +0.0147] | 0.047 | -0.0289 [-0.0627, +0.0038] | 0.219 | 5 / 0 |
| Qwen2.5-7B | BoolQ | NF4 | -0.34 [-0.67, -0.01] | 0.246 | +0.0046 [-0.0010, +0.0102] | 0.219 | -0.0791 [-0.1122, -0.0467] | 0.047 | 1 / 0 |
| Qwen2.5-7B | BoolQ | GPTQ-W3 | -3.71 [-4.45, -2.94] | 0.010 | +0.0527 [+0.0387, +0.0663] | 0.010 | -0.1103 [-0.1871, -0.0353] | 0.047 | 10 / 0 |
| Qwen2.5-7B | PIQA | GPTQ-W4 | -0.29 [-0.83, +0.27] | 0.672 | +0.0039 [+0.0010, +0.0068] | 0.029 | +0.0046 [+0.0007, +0.0086] | 0.047 | 1 / 0 |
| Qwen2.5-7B | PIQA | AWQ-W4 | -1.21 [-1.75, -0.69] | 0.078 | +0.0087 [+0.0060, +0.0113] | 0.029 | +0.0103 [+0.0066, +0.0140] | 0.047 | 7 / 0 |
| Qwen2.5-7B | PIQA | NF4 | -0.05 [-0.53, +0.43] | 1.000 | +0.0040 [+0.0016, +0.0064] | 0.047 | +0.0056 [+0.0023, +0.0088] | 0.047 | 0 / 0 |
| Qwen2.5-7B | PIQA | GPTQ-W3 | -2.75 [-3.68, -1.84] | 0.010 | +0.0246 [+0.0187, +0.0303] | 0.010 | +0.0288 [+0.0210, +0.0364] | 0.010 | 9 / 0 |
| Qwen2.5-7B | OBQA | GPTQ-W4 | -0.48 [-1.42, +0.48] | 0.691 | +0.0164 [+0.0066, +0.0258] | 0.029 | +0.0333 [+0.0088, +0.0584] | 0.047 | 0 / 0 |
| Qwen2.5-7B | OBQA | AWQ-W4 | -1.14 [-2.14, -0.12] | 0.125 | +0.0202 [+0.0111, +0.0292] | 0.029 | +0.0313 [+0.0107, +0.0518] | 0.105 | 1 / 0 |
| Qwen2.5-7B | OBQA | NF4 | -0.24 [-1.14, +0.68] | 1.000 | +0.0048 [-0.0030, +0.0126] | 0.268 | +0.0200 [+0.0011, +0.0389] | 0.205 | 0 / 0 |
| Qwen2.5-7B | OBQA | GPTQ-W3 | -3.00 [-4.56, -1.38] | 0.010 | +0.0538 [+0.0361, +0.0710] | 0.010 | +0.1212 [+0.0752, +0.1670] | 0.010 | 3 / 0 |
| Qwen2.5-7B | HellaSwag | GPTQ-W4 | -1.15 [-1.35, -0.95] | 0.029 | +0.0128 [+0.0122, +0.0134] | 0.029 | +0.0209 [+0.0199, +0.0219] | 0.029 | 10 / 0 |
| Qwen2.5-7B | HellaSwag | AWQ-W4 | -0.73 [-0.91, -0.56] | 0.029 | +0.0064 [+0.0059, +0.0070] | 0.029 | +0.0101 [+0.0092, +0.0111] | 0.029 | 9 / 0 |
| Qwen2.5-7B | HellaSwag | NF4 | -0.97 [-1.15, -0.80] | 0.029 | +0.0091 [+0.0086, +0.0096] | 0.029 | +0.0148 [+0.0139, +0.0156] | 0.029 | 10 / 0 |
| Qwen2.5-7B | HellaSwag | GPTQ-W3 | -4.79 [-5.16, -4.42] | 0.010 | +0.0421 [+0.0408, +0.0433] | 0.010 | +0.0686 [+0.0665, +0.0708] | 0.010 | 10 / 0 |
| Llama-3.1-8B | ARC-E | GPTQ-W4 | -2.22 [-2.77, -1.68] | 0.029 | +0.0233 [+0.0194, +0.0271] | 0.029 | +0.0429 [+0.0356, +0.0505] | 0.029 | 9 / 0 |
| Llama-3.1-8B | ARC-E | AWQ-W4 | -1.30 [-1.74, -0.85] | 0.029 | +0.0180 [+0.0152, +0.0209] | 0.029 | +0.0325 [+0.0270, +0.0380] | 0.029 | 8 / 0 |
| Llama-3.1-8B | ARC-E | NF4 | -0.79 [-1.20, -0.40] | 0.035 | +0.0042 [+0.0016, +0.0068] | 0.059 | +0.0053 [+0.0005, +0.0102] | 0.172 | 3 / 0 |
| Llama-3.1-8B | ARC-E | GPTQ-W3 | -19.28 [-20.55, -18.03] | 0.010 | +0.2071 [+0.1962, +0.2181] | 0.010 | +0.3920 [+0.3693, +0.4157] | 0.010 | 10 / 0 |
| Llama-3.1-8B | BoolQ | GPTQ-W4 | -0.67 [-1.09, -0.23] | 0.068 | +0.0060 [+0.0007, +0.0111] | 0.029 | +0.0014 [-0.0082, +0.0105] | 1.000 | 4 / 0 |
| Llama-3.1-8B | BoolQ | AWQ-W4 | -1.08 [-1.43, -0.73] | 0.029 | +0.0143 [+0.0104, +0.0183] | 0.029 | +0.0243 [+0.0174, +0.0312] | 0.029 | 7 / 0 |
| Llama-3.1-8B | BoolQ | NF4 | -0.43 [-0.77, -0.08] | 0.344 | +0.0038 [-0.0001, +0.0076] | 0.352 | -0.0014 [-0.0084, +0.0055] | 1.000 | 5 / 1 |
| Llama-3.1-8B | BoolQ | GPTQ-W3 | -25.81 [-26.91, -24.72] | 0.010 | +0.2804 [+0.2661, +0.2944] | 0.010 | +0.3378 [+0.3119, +0.3623] | 0.010 | 10 / 0 |
| Llama-3.1-8B | PIQA | GPTQ-W4 | -0.88 [-1.39, -0.35] | 0.029 | +0.0053 [+0.0032, +0.0073] | 0.029 | +0.0056 [+0.0031, +0.0081] | 0.029 | 3 / 0 |
| Llama-3.1-8B | PIQA | AWQ-W4 | -0.14 [-0.57, +0.28] | 0.803 | +0.0045 [+0.0029, +0.0060] | 0.029 | +0.0048 [+0.0029, +0.0067] | 0.029 | 0 / 0 |
| Llama-3.1-8B | PIQA | NF4 | -0.87 [-1.29, -0.44] | 0.029 | +0.0036 [+0.0021, +0.0051] | 0.029 | +0.0037 [+0.0020, +0.0055] | 0.029 | 5 / 0 |
| Llama-3.1-8B | PIQA | GPTQ-W3 | -12.59 [-13.95, -11.22] | 0.010 | +0.0789 [+0.0722, +0.0856] | 0.010 | +0.0880 [+0.0801, +0.0959] | 0.010 | 10 / 0 |
| Llama-3.1-8B | OBQA | GPTQ-W4 | -1.76 [-2.88, -0.68] | 0.029 | +0.0199 [+0.0104, +0.0296] | 0.029 | +0.0464 [+0.0252, +0.0681] | 0.029 | 1 / 0 |
| Llama-3.1-8B | OBQA | AWQ-W4 | -0.50 [-1.40, +0.40] | 0.803 | +0.0103 [+0.0038, +0.0166] | 0.029 | +0.0202 [+0.0060, +0.0345] | 0.029 | 1 / 0 |
| Llama-3.1-8B | OBQA | NF4 | -0.16 [-0.98, +0.70] | 0.803 | +0.0034 [-0.0030, +0.0099] | 0.352 | +0.0081 [-0.0076, +0.0238] | 0.973 | 1 / 0 |
| Llama-3.1-8B | OBQA | GPTQ-W3 | -10.68 [-13.04, -8.28] | 0.010 | +0.1330 [+0.1096, +0.1560] | 0.010 | +0.3033 [+0.2454, +0.3630] | 0.010 | 10 / 0 |
| Llama-3.1-8B | HellaSwag | GPTQ-W4 | -1.87 [-2.11, -1.63] | 0.029 | +0.0151 [+0.0145, +0.0157] | 0.029 | +0.0242 [+0.0232, +0.0252] | 0.029 | 10 / 0 |
| Llama-3.1-8B | HellaSwag | AWQ-W4 | -0.68 [-0.87, -0.49] | 0.029 | +0.0074 [+0.0069, +0.0079] | 0.029 | +0.0121 [+0.0113, +0.0129] | 0.029 | 10 / 0 |
| Llama-3.1-8B | HellaSwag | NF4 | -0.78 [-0.98, -0.58] | 0.029 | +0.0075 [+0.0070, +0.0080] | 0.029 | +0.0118 [+0.0110, +0.0127] | 0.029 | 9 / 0 |
| Llama-3.1-8B | HellaSwag | GPTQ-W3 | -26.39 [-27.07, -25.72] | 0.010 | +0.1754 [+0.1729, +0.1779] | 0.010 | +0.3037 [+0.2990, +0.3083] | 0.010 | 10 / 0 |

| Pooled | Δacc (pp) [95% CI] | ΔBrier [95% CI] | ΔNLL [95% CI] |
|---|---|---|---|
| Qwen2.5-7B W4 (15 cells) | -0.72 [-0.89, -0.54] | +0.0104 [+0.0088, +0.0119] | +0.0108 [+0.0051, +0.0164] |
| Qwen2.5-7B W3 (5 cells) | -3.84 [-4.29, -3.40] | +0.0484 [+0.0434, +0.0533] | +0.0478 [+0.0298, +0.0658] |
| Qwen2.5-7B reference, pre-set pairing (not a valid null; see summary) | -0.08 [-0.29, +0.13] | | |
| Qwen2.5-7B reference, all base pairs with fixed random orientation (post hoc) | +0.19 [+0.05, +0.33]; mean \|Δ\| 1.73 | | |
| Llama-3.1-8B W4 (15 cells) | -0.94 [-1.12, -0.77] | +0.0098 [+0.0085, +0.0110] | +0.0161 [+0.0136, +0.0188] |
| Llama-3.1-8B W3 (5 cells) | -18.95 [-19.59, -18.29] | +0.1749 [+0.1689, +0.1809] | +0.2850 [+0.2712, +0.2986] |
| Llama-3.1-8B reference, pre-set pairing (not a valid null; see summary) | -0.61 [-0.82, -0.42] | | |
| Llama-3.1-8B reference, all base pairs with fixed random orientation (post hoc) | -0.13 [-0.25, -0.01]; mean \|Δ\| 1.28 | | |

Reference per benchmark (base draw vs another base draw, fixed-seed pairing; sign-flip p): Qwen2.5-7B ARC-E -1.02 pp (p 0.49); Qwen2.5-7B BoolQ +0.03 pp (p 0.90); Qwen2.5-7B PIQA -0.41 pp (p 0.12); Qwen2.5-7B OBQA +0.70 pp (p 0.64); Qwen2.5-7B HellaSwag +0.30 pp (p 0.37); Llama-3.1-8B ARC-E -0.95 pp (p 0.29); Llama-3.1-8B BoolQ -0.28 pp (p 0.61); Llama-3.1-8B PIQA -0.18 pp (p 0.32); Llama-3.1-8B OBQA -1.76 pp (p 0.09); Llama-3.1-8B HellaSwag +0.10 pp (p 0.80)

Post-hoc reference per benchmark (signed Δacc of oriented base pairs [95% CI], sign-flip p over 20 pairs): Qwen2.5-7B ARC-E +0.38 [+0.16, +0.61] (p 0.69); Qwen2.5-7B BoolQ -0.03 [-0.15, +0.09] (p 0.86); Qwen2.5-7B PIQA -0.02 [-0.29, +0.25] (p 0.91); Qwen2.5-7B OBQA +0.56 [-0.02, +1.14] (p 0.56); Qwen2.5-7B HellaSwag +0.06 [-0.04, +0.15] (p 0.81); Llama-3.1-8B ARC-E -0.75 [-0.96, -0.55] (p 0.21); Llama-3.1-8B BoolQ -0.08 [-0.24, +0.07] (p 0.80); Llama-3.1-8B PIQA +0.08 [-0.10, +0.27] (p 0.61); Llama-3.1-8B OBQA -0.04 [-0.54, +0.48] (p 0.96); Llama-3.1-8B HellaSwag +0.13 [+0.05, +0.21] (p 0.65)

## A4. Is the compression effect stable across prompts?

| Model | Bench. | Method | Δacc per draw: SD / range (pp) | Draws with the opposite sign (of 10) | Base accuracy across templates: SD / range | across few-shot sets: SD / range |
|---|---|---|---|---|---|---|
| Qwen2.5-7B | ARC-E | GPTQ-W4 | 0.84 / 3.24 | 2 | 3.93 / 9.68 | 1.32 / 3.41 |
| Qwen2.5-7B | ARC-E | AWQ-W4 | 0.78 / 2.82 | 0 | 3.93 / 9.68 | 1.32 / 3.41 |
| Qwen2.5-7B | ARC-E | NF4 | 1.34 / 5.05 | 1 | 3.93 / 9.68 | 1.32 / 3.41 |
| Qwen2.5-7B | ARC-E | GPTQ-W3 | 1.45 / 5.30 | 0 | 3.93 / 9.68 | 1.32 / 3.41 |
| Qwen2.5-7B | BoolQ | GPTQ-W4 | 0.46 / 1.35 | 0 | 0.40 / 1.01 | 0.57 / 1.44 |
| Qwen2.5-7B | BoolQ | AWQ-W4 | 0.40 / 1.07 | 2 | 0.40 / 1.01 | 0.57 / 1.44 |
| Qwen2.5-7B | BoolQ | NF4 | 0.44 / 1.50 | 2 | 0.40 / 1.01 | 0.57 / 1.44 |
| Qwen2.5-7B | BoolQ | GPTQ-W3 | 2.09 / 5.99 | 0 | 0.40 / 1.01 | 0.57 / 1.44 |
| Qwen2.5-7B | PIQA | GPTQ-W4 | 0.61 / 1.96 | 3 | 0.67 / 1.63 | 0.44 / 0.98 |
| Qwen2.5-7B | PIQA | AWQ-W4 | 0.84 / 2.67 | 1 | 0.67 / 1.63 | 0.44 / 0.98 |
| Qwen2.5-7B | PIQA | NF4 | 0.58 / 1.63 | 3 | 0.67 / 1.63 | 0.44 / 0.98 |
| Qwen2.5-7B | PIQA | GPTQ-W3 | 0.76 / 2.39 | 0 | 0.67 / 1.63 | 0.44 / 0.98 |
| Qwen2.5-7B | OBQA | GPTQ-W4 | 1.12 / 3.20 | 4 | 2.76 / 5.40 | 3.04 / 7.80 |
| Qwen2.5-7B | OBQA | AWQ-W4 | 1.00 / 2.80 | 1 | 2.76 / 5.40 | 3.04 / 7.80 |
| Qwen2.5-7B | OBQA | NF4 | 1.45 / 4.00 | 4 | 2.76 / 5.40 | 3.04 / 7.80 |
| Qwen2.5-7B | OBQA | GPTQ-W3 | 1.92 / 6.00 | 0 | 2.76 / 5.40 | 3.04 / 7.80 |
| Qwen2.5-7B | HellaSwag | GPTQ-W4 | 0.21 / 0.73 | 0 | 0.87 / 2.06 | 0.58 / 1.49 |
| Qwen2.5-7B | HellaSwag | AWQ-W4 | 0.26 / 0.81 | 0 | 0.87 / 2.06 | 0.58 / 1.49 |
| Qwen2.5-7B | HellaSwag | NF4 | 0.15 / 0.46 | 0 | 0.87 / 2.06 | 0.58 / 1.49 |
| Qwen2.5-7B | HellaSwag | GPTQ-W3 | 0.65 / 2.07 | 0 | 0.87 / 2.06 | 0.58 / 1.49 |
| Llama-3.1-8B | ARC-E | GPTQ-W4 | 1.38 / 4.04 | 0 | 2.64 / 6.31 | 0.20 / 0.51 |
| Llama-3.1-8B | ARC-E | AWQ-W4 | 0.81 / 2.74 | 1 | 2.64 / 6.31 | 0.20 / 0.51 |
| Llama-3.1-8B | ARC-E | NF4 | 0.72 / 2.48 | 1 | 2.64 / 6.31 | 0.20 / 0.51 |
| Llama-3.1-8B | ARC-E | GPTQ-W3 | 5.27 / 13.05 | 0 | 2.64 / 6.31 | 0.20 / 0.51 |
| Llama-3.1-8B | BoolQ | GPTQ-W4 | 0.67 / 2.08 | 2 | 1.24 / 2.72 | 0.65 / 1.65 |
| Llama-3.1-8B | BoolQ | AWQ-W4 | 0.43 / 1.16 | 0 | 1.24 / 2.72 | 0.65 / 1.65 |
| Llama-3.1-8B | BoolQ | NF4 | 0.70 / 2.26 | 2 | 1.24 / 2.72 | 0.65 / 1.65 |
| Llama-3.1-8B | BoolQ | GPTQ-W3 | 7.79 / 27.77 | 0 | 1.24 / 2.72 | 0.65 / 1.65 |
| Llama-3.1-8B | PIQA | GPTQ-W4 | 0.31 / 0.98 | 0 | 0.26 / 0.71 | 0.62 / 1.52 |
| Llama-3.1-8B | PIQA | AWQ-W4 | 0.41 / 1.14 | 4 | 0.26 / 0.71 | 0.62 / 1.52 |
| Llama-3.1-8B | PIQA | NF4 | 0.30 / 0.98 | 0 | 0.26 / 0.71 | 0.62 / 1.52 |
| Llama-3.1-8B | PIQA | GPTQ-W3 | 3.10 / 6.75 | 0 | 0.26 / 0.71 | 0.62 / 1.52 |
| Llama-3.1-8B | OBQA | GPTQ-W4 | 1.07 / 3.80 | 0 | 1.31 / 3.60 | 2.13 / 5.60 |
| Llama-3.1-8B | OBQA | AWQ-W4 | 1.25 / 4.20 | 4 | 1.31 / 3.60 | 2.13 / 5.60 |
| Llama-3.1-8B | OBQA | NF4 | 1.39 / 4.80 | 5 | 1.31 / 3.60 | 2.13 / 5.60 |
| Llama-3.1-8B | OBQA | GPTQ-W3 | 4.00 / 12.40 | 0 | 1.31 / 3.60 | 2.13 / 5.60 |
| Llama-3.1-8B | HellaSwag | GPTQ-W4 | 0.21 / 0.81 | 0 | 0.75 / 1.88 | 0.91 / 2.13 |
| Llama-3.1-8B | HellaSwag | AWQ-W4 | 0.21 / 0.70 | 0 | 0.75 / 1.88 | 0.91 / 2.13 |
| Llama-3.1-8B | HellaSwag | NF4 | 0.34 / 1.00 | 0 | 0.75 / 1.88 | 0.91 / 2.13 |
| Llama-3.1-8B | HellaSwag | GPTQ-W3 | 9.59 / 27.30 | 0 | 0.75 / 1.88 | 0.91 / 2.13 |

**Compression's accuracy drop is stable across prompts:** 42 of 300 W4 (cell, draw) deltas have the opposite sign to their cell's mean. The across-draw SD of the compression Δacc is a median 0.52× the base model's accuracy SD across templates.

## A6. Recipe-seed spread (main study, default prompt, seeds 0–4)

| Model | Bench. | Method | AllFlips per seed 0–4 (%) | Δacc per seed 0–4 (pp) | Seed 0 rank (flips / Δacc, of 5) |
|---|---|---|---|---|---|
| Qwen2.5-7B | ARC-E | GPTQ-W4 | 9.3, 10.9, 9.9, 11.6, 11.1 | -0.97, -1.39, -1.26, -3.91, -2.74 | 1 / 5 |
| Qwen2.5-7B | ARC-E | AWQ-W4 | 9.8, 9.2, 9.8, 9.3, 9.5 | -1.89, -1.35, -2.57, -1.81, -2.48 | 5 / 3 |
| Qwen2.5-7B | BoolQ | GPTQ-W4 | 4.2, 4.2, 3.7, 4.5, 4.7 | -0.64, -0.21, -0.55, -1.47, -1.25 | 2 / 3 |
| Qwen2.5-7B | BoolQ | AWQ-W4 | 3.1, 3.6, 3.7, 3.6, 3.7 | -0.76, -0.52, -0.83, -0.89, -0.67 | 1 / 3 |
| Qwen2.5-7B | PIQA | GPTQ-W4 | 6.5, 6.6, 6.4, 6.4, 7.0 | -1.36, -1.14, -1.31, -1.63, -1.31 | 3 / 2 |
| Qwen2.5-7B | PIQA | AWQ-W4 | 5.5, 5.8, 5.9, 6.6, 6.0 | -2.18, -2.01, -1.63, -2.61, -2.07 | 1 / 2 |
| Qwen2.5-7B | OBQA | GPTQ-W4 | 7.4, 8.0, 9.0, 9.0, 9.4 | -0.60, +0.60, -0.20, -1.20, +0.20 | 1 / 2 |
| Qwen2.5-7B | OBQA | AWQ-W4 | 10.0, 9.8, 10.8, 9.0, 9.8 | +0.00, -0.80, +0.20, -1.80, -0.80 | 4 / 4 |
| Qwen2.5-7B | HellaSwag | GPTQ-W4 | 4.2, 4.1, 3.9, 4.1, 4.2 | -1.19, -0.93, -1.25, -1.06, -0.80 | 5 / 2 |
| Qwen2.5-7B | HellaSwag | AWQ-W4 | 3.8, 3.8, 3.8, 3.8, 3.7 | -0.85, -0.58, -0.73, -0.82, -0.54 | 5 / 1 |
| Llama-3.1-8B | ARC-E | GPTQ-W4 | 9.5, 10.9, 9.3, 9.0, 9.6 | -2.15, -4.76, -1.39, -1.81, -1.09 | 3 / 2 |
| Llama-3.1-8B | ARC-E | AWQ-W4 | 6.9, 7.3, 7.6, 6.9, 7.1 | -1.26, -2.27, -2.06, -1.35, -2.06 | 2 / 5 |
| Llama-3.1-8B | BoolQ | GPTQ-W4 | 7.5, 8.0, 5.7, 5.9, 7.4 | -0.43, -1.56, -0.86, -0.49, -0.40 | 4 / 4 |
| Llama-3.1-8B | BoolQ | AWQ-W4 | 4.4, 4.7, 4.4, 4.5, 4.3 | -1.19, -1.50, -1.41, -1.04, -0.83 | 3 / 3 |
| Llama-3.1-8B | PIQA | GPTQ-W4 | 4.8, 4.8, 4.4, 4.8, 4.8 | -0.82, -0.87, -1.03, -0.60, -0.65 | 4 / 3 |
| Llama-3.1-8B | PIQA | AWQ-W4 | 4.0, 4.3, 4.0, 3.8, 3.9 | +0.05, -0.05, -0.16, +0.05, -0.11 | 3 / 4 |
| Llama-3.1-8B | OBQA | GPTQ-W4 | 7.2, 9.8, 10.2, 9.4, 8.2 | -2.20, -2.20, -2.80, -1.40, -0.80 | 1 / 2 |
| Llama-3.1-8B | OBQA | AWQ-W4 | 8.4, 8.4, 7.6, 8.2, 8.4 | -0.80, -0.80, -0.60, -0.20, -0.20 | 3 / 1 |
| Llama-3.1-8B | HellaSwag | GPTQ-W4 | 5.2, 5.3, 4.9, 5.1, 5.1 | -1.98, -1.92, -1.74, -1.91, -1.72 | 4 / 1 |
| Llama-3.1-8B | HellaSwag | AWQ-W4 | 3.6, 3.9, 3.8, 3.9, 3.8 | -0.38, -0.60, -0.61, -0.49, -0.66 | 1 / 5 |

## A7. Calibration: token-mean vs raw scoring, with detection limits

Δ = quantized − base, mean over 10 draws, 95% CI. ECE = 15 equal-mass bins, debiased (Kumar et al.; square root). Detectable = (z₀.₉₇₅ + z₀.₈) × bootstrap SE, i.e. the smallest true Δ detectable with 80% power at α = 0.05 (two-sided). Caution: raw-scoring debiased ECE on HellaSwag / PIQA is sensitive to tied confidences (audit, problem 3).

| Model | Bench. | Method | ΔECE token [CI] (detectable) | ΔECE raw [CI] (detectable) | ΔBrier token [CI] (detectable) | ΔBrier raw [CI] | ΔNLL token [CI] (detectable) | ΔNLL raw [CI] |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | ARC-E | GPTQ-W4 | +0.0010 [-0.0052, +0.0082] (±0.0097) | +0.0089 [+0.0013, +0.0157] (±0.0103) | +0.0093 [+0.0056, +0.0131] (±0.0054) | +0.0100 [+0.0031, +0.0169] | +0.0195 [+0.0113, +0.0280] (±0.0119) | +0.0133 [-0.0172, +0.0440] |
| Qwen2.5-7B | ARC-E | AWQ-W4 | -0.0001 [-0.0061, +0.0068] (±0.0092) | +0.0052 [-0.0015, +0.0115] (±0.0093) | +0.0148 [+0.0115, +0.0180] (±0.0047) | +0.0147 [+0.0087, +0.0208] | +0.0275 [+0.0207, +0.0341] (±0.0097) | +0.0394 [+0.0117, +0.0683] |
| Qwen2.5-7B | ARC-E | NF4 | -0.0009 [-0.0061, +0.0063] (±0.0089) | +0.0059 [-0.0006, +0.0118] (±0.0089) | +0.0143 [+0.0112, +0.0174] (±0.0043) | +0.0157 [+0.0099, +0.0216] | +0.0312 [+0.0248, +0.0378] (±0.0092) | +0.0603 [+0.0333, +0.0879] |
| Qwen2.5-7B | ARC-E | GPTQ-W3 | -0.0029 [-0.0122, +0.0089] (±0.0150) | +0.0286 [+0.0175, +0.0402] (±0.0162) | +0.0688 [+0.0609, +0.0767] (±0.0113) | +0.0852 [+0.0713, +0.0992] | +0.1309 [+0.1132, +0.1484] (±0.0252) | +0.3010 [+0.2270, +0.3733] |
| Qwen2.5-7B | BoolQ | GPTQ-W4 | +0.0033 [-0.0032, +0.0096] (±0.0093) | +0.0033 [-0.0032, +0.0096] (±0.0093) | +0.0179 [+0.0109, +0.0247] (±0.0099) | +0.0179 [+0.0109, +0.0247] | +0.0415 [+0.0032, +0.0804] (±0.0553) | +0.0415 [+0.0032, +0.0804] |
| Qwen2.5-7B | BoolQ | AWQ-W4 | +0.0031 [-0.0027, +0.0092] (±0.0085) | +0.0031 [-0.0027, +0.0092] (±0.0085) | +0.0088 [+0.0028, +0.0147] (±0.0086) | +0.0088 [+0.0028, +0.0147] | -0.0289 [-0.0627, +0.0038] (±0.0480) | -0.0289 [-0.0627, +0.0038] |
| Qwen2.5-7B | BoolQ | NF4 | -0.0071 [-0.0126, -0.0013] (±0.0081) | -0.0071 [-0.0126, -0.0013] (±0.0081) | +0.0046 [-0.0010, +0.0102] (±0.0081) | +0.0046 [-0.0010, +0.0102] | -0.0791 [-0.1122, -0.0467] (±0.0472) | -0.0791 [-0.1122, -0.0467] |
| Qwen2.5-7B | BoolQ | GPTQ-W3 | +0.0101 [-0.0004, +0.0210] (±0.0151) | +0.0101 [-0.0004, +0.0210] (±0.0151) | +0.0527 [+0.0387, +0.0663] (±0.0198) | +0.0527 [+0.0387, +0.0663] | -0.1103 [-0.1871, -0.0353] (±0.1083) | -0.1103 [-0.1871, -0.0353] |
| Qwen2.5-7B | PIQA | GPTQ-W4 | +0.0003 [-0.0059, +0.0066] (±0.0089) | +0.0039 [-0.0034, +0.0104] (±0.0098) | +0.0039 [+0.0010, +0.0068] (±0.0042) | +0.0067 [-0.0020, +0.0152] | +0.0046 [+0.0007, +0.0086] (±0.0056) | +0.0466 [-0.0006, +0.0949] |
| Qwen2.5-7B | PIQA | AWQ-W4 | -0.0076 [-0.0134, -0.0010] (±0.0089) | +0.0101 [+0.0034, +0.0171] (±0.0098) | +0.0087 [+0.0060, +0.0113] (±0.0039) | +0.0172 [+0.0089, +0.0255] | +0.0103 [+0.0066, +0.0140] (±0.0054) | +0.0866 [+0.0403, +0.1349] |
| Qwen2.5-7B | PIQA | NF4 | +0.0037 [-0.0017, +0.0095] (±0.0080) | +0.0020 [-0.0043, +0.0082] (±0.0088) | +0.0040 [+0.0016, +0.0064] (±0.0034) | +0.0082 [+0.0006, +0.0157] | +0.0056 [+0.0023, +0.0088] (±0.0046) | +0.0570 [+0.0140, +0.0998] |
| Qwen2.5-7B | PIQA | GPTQ-W3 | -0.0135 [-0.0238, -0.0021] (±0.0154) | +0.0250 [+0.0145, +0.0355] (±0.0149) | +0.0246 [+0.0187, +0.0303] (±0.0083) | +0.0533 [+0.0379, +0.0689] | +0.0288 [+0.0210, +0.0364] (±0.0111) | +0.3475 [+0.2500, +0.4434] |
| Qwen2.5-7B | OBQA | GPTQ-W4 | -0.0016 [-0.0108, +0.0130] (±0.0169) | +0.0089 [-0.0006, +0.0196] (±0.0146) | +0.0164 [+0.0066, +0.0258] (±0.0138) | +0.0223 [+0.0083, +0.0362] | +0.0333 [+0.0088, +0.0584] (±0.0352) | +0.0420 [-0.0401, +0.1254] |
| Qwen2.5-7B | OBQA | AWQ-W4 | +0.0099 [-0.0020, +0.0218] (±0.0170) | +0.0065 [-0.0019, +0.0157] (±0.0125) | +0.0202 [+0.0111, +0.0292] (±0.0130) | +0.0145 [+0.0026, +0.0263] | +0.0313 [+0.0107, +0.0518] (±0.0292) | +0.1337 [+0.0550, +0.2142] |
| Qwen2.5-7B | OBQA | NF4 | -0.0048 [-0.0141, +0.0085] (±0.0162) | +0.0044 [-0.0033, +0.0134] (±0.0119) | +0.0048 [-0.0030, +0.0126] (±0.0112) | +0.0098 [-0.0013, +0.0208] | +0.0200 [+0.0011, +0.0389] (±0.0269) | +0.0646 [-0.0036, +0.1305] |
| Qwen2.5-7B | OBQA | GPTQ-W3 | +0.0217 [+0.0053, +0.0399] (±0.0248) | +0.0451 [+0.0279, +0.0602] (±0.0231) | +0.0538 [+0.0361, +0.0710] (±0.0251) | +0.0828 [+0.0572, +0.1082] | +0.1212 [+0.0752, +0.1670] (±0.0657) | +0.4413 [+0.2676, +0.6090] |
| Qwen2.5-7B | HellaSwag | GPTQ-W4 | -0.0036 [-0.0053, -0.0019] (±0.0024) | +0.0109 [+0.0086, +0.0134] (±0.0034) | +0.0128 [+0.0122, +0.0134] (±0.0009) | +0.0251 [+0.0220, +0.0283] | +0.0209 [+0.0199, +0.0219] (±0.0014) | +0.3643 [+0.3347, +0.3938] |
| Qwen2.5-7B | HellaSwag | AWQ-W4 | -0.0034 [-0.0049, -0.0019] (±0.0021) | +0.0065 [+0.0044, +0.0088] (±0.0032) | +0.0064 [+0.0059, +0.0070] (±0.0008) | +0.0150 [+0.0120, +0.0180] | +0.0101 [+0.0092, +0.0111] (±0.0013) | +0.2476 [+0.2198, +0.2764] |
| Qwen2.5-7B | HellaSwag | NF4 | -0.0041 [-0.0056, -0.0027] (±0.0021) | +0.0079 [+0.0059, +0.0102] (±0.0030) | +0.0091 [+0.0086, +0.0096] (±0.0008) | +0.0188 [+0.0159, +0.0215] | +0.0148 [+0.0139, +0.0156] (±0.0012) | +0.3133 [+0.2867, +0.3407] |
| Qwen2.5-7B | HellaSwag | GPTQ-W3 | -0.0270 [-0.0303, -0.0237] (±0.0047) | +0.0372 [+0.0328, +0.0419] (±0.0065) | +0.0421 [+0.0408, +0.0433] (±0.0018) | +0.0872 [+0.0806, +0.0938] | +0.0686 [+0.0665, +0.0708] (±0.0031) | +1.5612 [+1.4868, +1.6366] |
| Llama-3.1-8B | ARC-E | GPTQ-W4 | -0.0170 [-0.0232, -0.0096] (±0.0098) | +0.0161 [+0.0087, +0.0233] (±0.0104) | +0.0233 [+0.0194, +0.0271] (±0.0055) | +0.0291 [+0.0219, +0.0364] | +0.0429 [+0.0356, +0.0505] (±0.0107) | +0.1066 [+0.0832, +0.1304] |
| Llama-3.1-8B | ARC-E | AWQ-W4 | -0.0018 [-0.0073, +0.0040] (±0.0081) | +0.0081 [+0.0018, +0.0143] (±0.0089) | +0.0180 [+0.0152, +0.0209] (±0.0040) | +0.0232 [+0.0178, +0.0285] | +0.0325 [+0.0270, +0.0380] (±0.0079) | +0.0644 [+0.0485, +0.0807] |
| Llama-3.1-8B | ARC-E | NF4 | -0.0075 [-0.0122, -0.0018] (±0.0074) | +0.0063 [+0.0004, +0.0123] (±0.0085) | +0.0042 [+0.0016, +0.0068] (±0.0037) | +0.0110 [+0.0060, +0.0160] | +0.0053 [+0.0005, +0.0102] (±0.0069) | +0.0284 [+0.0130, +0.0436] |
| Llama-3.1-8B | ARC-E | GPTQ-W3 | -0.0862 [-0.0946, -0.0645] (±0.0215) | +0.1244 [+0.1102, +0.1373] (±0.0193) | +0.2071 [+0.1962, +0.2181] (±0.0157) | +0.3028 [+0.2835, +0.3220] | +0.3920 [+0.3693, +0.4157] (±0.0332) | +1.1093 [+1.0146, +1.2048] |
| Llama-3.1-8B | BoolQ | GPTQ-W4 | -0.0157 [-0.0210, -0.0075] (±0.0095) | -0.0157 [-0.0210, -0.0075] (±0.0095) | +0.0060 [+0.0007, +0.0111] (±0.0073) | +0.0060 [+0.0007, +0.0111] | +0.0014 [-0.0082, +0.0105] (±0.0132) | +0.0014 [-0.0082, +0.0105] |
| Llama-3.1-8B | BoolQ | AWQ-W4 | -0.0025 [-0.0076, +0.0036] (±0.0080) | -0.0025 [-0.0076, +0.0036] (±0.0080) | +0.0143 [+0.0104, +0.0183] (±0.0056) | +0.0143 [+0.0104, +0.0183] | +0.0243 [+0.0174, +0.0312] (±0.0099) | +0.0243 [+0.0174, +0.0312] |
| Llama-3.1-8B | BoolQ | NF4 | -0.0053 [-0.0107, +0.0006] (±0.0082) | -0.0053 [-0.0107, +0.0006] (±0.0082) | +0.0038 [-0.0001, +0.0076] (±0.0055) | +0.0038 [-0.0001, +0.0076] | -0.0014 [-0.0084, +0.0055] (±0.0099) | -0.0014 [-0.0084, +0.0055] |
| Llama-3.1-8B | BoolQ | GPTQ-W3 | +0.0591 [+0.0497, +0.0723] (±0.0162) | +0.0591 [+0.0497, +0.0723] (±0.0162) | +0.2804 [+0.2661, +0.2944] (±0.0203) | +0.2804 [+0.2661, +0.2944] | +0.3378 [+0.3119, +0.3623] (±0.0361) | +0.3378 [+0.3119, +0.3623] |
| Llama-3.1-8B | PIQA | GPTQ-W4 | -0.0073 [-0.0133, -0.0010] (±0.0089) | +0.0080 [+0.0016, +0.0135] (±0.0084) | +0.0053 [+0.0032, +0.0073] (±0.0030) | +0.0127 [+0.0057, +0.0200] | +0.0056 [+0.0031, +0.0081] (±0.0036) | +0.1024 [+0.0669, +0.1379] |
| Llama-3.1-8B | PIQA | AWQ-W4 | +0.0022 [-0.0028, +0.0066] (±0.0067) | +0.0020 [-0.0033, +0.0058] (±0.0065) | +0.0045 [+0.0029, +0.0060] (±0.0022) | +0.0061 [+0.0007, +0.0113] | +0.0048 [+0.0029, +0.0067] (±0.0027) | +0.0095 [-0.0150, +0.0338] |
| Llama-3.1-8B | PIQA | NF4 | -0.0049 [-0.0098, -0.0004] (±0.0067) | +0.0060 [+0.0010, +0.0102] (±0.0066) | +0.0036 [+0.0021, +0.0051] (±0.0021) | +0.0089 [+0.0040, +0.0140] | +0.0037 [+0.0020, +0.0055] (±0.0024) | +0.0548 [+0.0320, +0.0775] |
| Llama-3.1-8B | PIQA | GPTQ-W3 | -0.0747 [-0.0898, -0.0544] (±0.0250) | +0.0935 [+0.0787, +0.1066] (±0.0199) | +0.0789 [+0.0722, +0.0856] (±0.0095) | +0.1923 [+0.1700, +0.2152] | +0.0880 [+0.0801, +0.0959] (±0.0114) | +1.3478 [+1.1523, +1.5516] |
| Llama-3.1-8B | OBQA | GPTQ-W4 | +0.0243 [+0.0097, +0.0352] (±0.0183) | +0.0171 [+0.0061, +0.0269] (±0.0148) | +0.0199 [+0.0104, +0.0296] (±0.0136) | +0.0254 [+0.0109, +0.0402] | +0.0464 [+0.0252, +0.0681] (±0.0307) | +0.1751 [+0.1061, +0.2457] |
| Llama-3.1-8B | OBQA | AWQ-W4 | +0.0050 [-0.0063, +0.0145] (±0.0150) | +0.0049 [-0.0037, +0.0128] (±0.0119) | +0.0103 [+0.0038, +0.0166] (±0.0092) | +0.0107 [-0.0004, +0.0221] | +0.0202 [+0.0060, +0.0345] (±0.0204) | +0.0373 [-0.0136, +0.0892] |
| Llama-3.1-8B | OBQA | NF4 | +0.0020 [-0.0073, +0.0138] (±0.0149) | +0.0022 [-0.0058, +0.0093] (±0.0109) | +0.0034 [-0.0030, +0.0099] (±0.0092) | +0.0053 [-0.0050, +0.0153] | +0.0081 [-0.0076, +0.0238] (±0.0224) | +0.0698 [+0.0150, +0.1258] |
| Llama-3.1-8B | OBQA | GPTQ-W3 | +0.0780 [+0.0506, +0.0976] (±0.0340) | +0.1128 [+0.0869, +0.1336] (±0.0335) | +0.1330 [+0.1096, +0.1560] (±0.0332) | +0.2016 [+0.1654, +0.2383] | +0.3033 [+0.2454, +0.3630] (±0.0839) | +1.5964 [+1.3649, +1.8410] |
| Llama-3.1-8B | HellaSwag | GPTQ-W4 | -0.0133 [-0.0153, -0.0112] (±0.0029) | +0.0154 [+0.0126, +0.0182] (±0.0040) | +0.0151 [+0.0145, +0.0157] (±0.0009) | +0.0357 [+0.0320, +0.0396] | +0.0242 [+0.0232, +0.0252] (±0.0015) | +0.6702 [+0.6360, +0.7061] |
| Llama-3.1-8B | HellaSwag | AWQ-W4 | -0.0025 [-0.0040, -0.0009] (±0.0022) | +0.0083 [+0.0061, +0.0107] (±0.0033) | +0.0074 [+0.0069, +0.0079] (±0.0007) | +0.0194 [+0.0164, +0.0225] | +0.0121 [+0.0113, +0.0129] (±0.0011) | +0.3027 [+0.2776, +0.3276] |
| Llama-3.1-8B | HellaSwag | NF4 | -0.0035 [-0.0051, -0.0018] (±0.0024) | +0.0079 [+0.0056, +0.0100] (±0.0031) | +0.0075 [+0.0070, +0.0080] (±0.0007) | +0.0182 [+0.0154, +0.0211] | +0.0118 [+0.0110, +0.0127] (±0.0012) | +0.3038 [+0.2779, +0.3284] |
| Llama-3.1-8B | HellaSwag | GPTQ-W3 | -0.2031 [-0.2069, -0.1952] (±0.0083) | +0.1725 [+0.1648, +0.1798] (±0.0108) | +0.1754 [+0.1729, +0.1779] (±0.0036) | +0.3774 [+0.3651, +0.3894] | +0.3037 [+0.2990, +0.3083] (±0.0066) | +10.3884 [+10.1243, +10.6559] |

## A8. Hardware (numeric) noise: one definition, one number per model

Definition: mean AllFlips over all numeric-configuration pairs of the same variant (base, GPTQ-s0, AWQ-s0, NF4), token-mean, pooled over 5 benchmarks (pair-weighted).

- **Qwen2.5-7B: 0.080%** (100 pairs)
- **Llama-3.1-8B: 0.085%** (193 pairs; base pairs include sdpa vs eager)

## B. Checks

- B1 A2 qwen openbookqa awq source A: -14.500 [-16.800, -10.400] pp vs analysis -14.500 [-16.800, -10.400]: match
- B1 A3 qwen openbookqa awq: Δacc -1.140 pp [-2.140, -0.120], sign-flip p 0.0156 vs analysis -1.140 [-2.140, -0.120], p 0.0156: match
- B1 A4 qwen openbookqa awq: per-draw Δacc SD 0.998 pp, range 2.800 pp, opposite-sign draws 1 vs analysis per-draw values (SD 0.998, 1): match
- B1 A2 llama piqa gptq3 source B: +16.975 [+15.261, +18.716] pp vs analysis +16.975 [+15.261, +18.716]: match
- B1 A3 llama piqa gptq3: Δacc -12.590 pp [-13.950, -11.219], sign-flip p 0.0020 vs analysis -12.590 [-13.950, -11.219], p 0.0020: match
- B1 A4 llama piqa gptq3: per-draw Δacc SD 3.102 pp, range 6.746 pp, opposite-sign draws 0 vs analysis per-draw values (SD 3.102, 0): match
- B2 arc_easy: Qwen vs Llama base runs, all 10 draws: identical doc ids True, identical prompts + continuations + targets True, identical exemplar ids True; qwen W3 prompts = base: True; llama W3 prompts = base: True
- B2 boolq: Qwen vs Llama base runs, all 10 draws: identical doc ids True, identical prompts + continuations + targets True, identical exemplar ids True; qwen W3 prompts = base: True; llama W3 prompts = base: True
- B2 piqa: Qwen vs Llama base runs, all 10 draws: identical doc ids True, identical prompts + continuations + targets True, identical exemplar ids True; qwen W3 prompts = base: True; llama W3 prompts = base: True
- B2 openbookqa: Qwen vs Llama base runs, all 10 draws: identical doc ids True, identical prompts + continuations + targets True, identical exemplar ids True; qwen W3 prompts = base: True; llama W3 prompts = base: True
- B2 hellaswag: Qwen vs Llama base runs, all 10 draws: identical doc ids True, identical prompts + continuations + targets True, identical exemplar ids True; qwen W3 prompts = base: True; llama W3 prompts = base: True
- **ALL CHECKS PASS**

## GPU time, failures, files

- GPU-hours: 14.7 GPU-h evaluating the 100 W3 cells (sum of load + eval; queue wall time 15.1 h); 0.53 h quantizing W3 (2 models); about 0.6 h of validation (perplexity, kernel diagnostics, checkpoint perplexities) and 0.02 h for the bit-identity double run. Part A/B used no GPU.
- Failures: none (100/100 W3 cells first try). One aborted first launch of the W3 quantization (HF offline mode), fixed by using local snapshot paths; logged.
- Checksums: repo results/: 21 files checked, changed 0, missing 0; QNF results/: 3323 files checked, changed 0, missing 0 (all files existing before this task are byte-identical; new files were only added in new directories)
- Files created:
  - `notes/log.md`
  - `notes/checksums_before_repo_results.txt`
  - `notes/checksums_before_qnf_results.txt`
  - `notes/checksums_after_summary.txt`
  - `analysis/v2_analyze.py`
  - `analysis/v2_seeds_hw.py`
  - `analysis/v2_report.py`
  - `analysis/v2_verify.py`
  - `scripts/v2_quantize_w3.py`
  - `scripts/v2_quantize_w3.sh`
  - `scripts/v2_run_eval.py`
  - `scripts/v2_w3_queue.sh`
  - `scripts/v2_w3_validate.py`
  - `scripts/v2_w4_kernel_diag.py`
  - `scripts/v2_ppl_checkpoints.py`
  - `results/v2_report.md`
  - `results/v2_mcnemar_per_draw.md`
  - `results/v2_notes.json`
  - `/var/tmp/smv5809/qnf/checkpoints/gptq3_s0/ and .../llama3.1-8b/gptq3_s0/ (new W3 checkpoints)`
  - `/var/tmp/smv5809/qnf/results/v2_w3/ (100 run dirs), v2_w3_sanity/, v2_w3_validation/ (perplexity and kernel diagnostics), v2_analysis/ (final/, w4only/)`
  - `results_backup/w3/`
  - `logs/w3_*.log, logs/v2_analysis_*.log`

