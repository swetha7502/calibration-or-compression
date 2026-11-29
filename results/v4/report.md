# v4: does compression look like noise? (post hoc strengthening, for the panel)

Generated 2026-11-25 11:57. **All of v4 is post hoc**: the analyses (max-T above all) were chosen after seeing the results; the original method is shown next to each new one. All GPU blocks are in.

## Summary

1. **Max-T and crossed CI: the MMLU excess does not survive the larger draw set.** On the original 6 draws it was positive in 6/6 cells (+3.0 to +10.0 pp; max-T p 0.031 in 6/6 = its floor; Holm 0.094). With 11 draws (floor 0.0010) the pooled excess is -5.0 to +0.2 pp: 0 of 6 cells have max-T p < 0.05, the crossed CI is above 0 in 0 of 6 and *below* 0 in 4. What does survive is the net accuracy loss: -3.6 to -1.0 pp, max-T p ≤ 0.0020 in 6/6.
2. **Option order and formats: no.** Compression minus option-order noise: -14.3 to -6.4 pp, crossed CI below 0 in 6/6 (a shuffle of A–D flips 17%–26% of base answers; unchanged without 'all of the above'-type items). Minus template noise (t0, t1, t3–t5): -4.0 to +0.1 pp, crossed CI includes 0 in 6/6; this one leans on one weak template per model (base accuracy on t4 is 59.7% for Llama, on t5 65.6% for Qwen). Without t4 and t5: Llama +1.9 to +6.5, Qwen +0.2 to +2.5 pp. Minus few-shot exemplar noise: +3.2 to +10.0 pp, crossed CI above 0 in 6/6.
3. **Letter prior: not the explanation.** On the original draws, debiasing leaves 91–102% of the excess (explains -2 to +9%). On the extended draws there is no positive pooled excess left to explain; debiased excess: -4.4 to +1.3 pp. Option-order flips barely fall after debiasing, so they are not a letter bias of the kind a per-run offset removes.
4. **Cloze:** scored by answer text, the excess is smaller than for letters on the matched templates t0/t1 in 6 of 6 cells (letters +1.6 to +8.0, cloze -4.2 to +7.1 pp raw). It stays positive for Llama (+1.0 to +7.1 pp) and is gone for Qwen (-4.2 to -1.1 pp). Token-mean scoring: -2.5 to +5.4 pp. Item CIs only (one noise pair), and base accuracy under raw cloze scoring is only 46–49%.
5. **Composition or conditional:** on the one like-for-like comparison (MMLU cloze vs commonsense, both text-scored), MMLU's higher compression flip rate is mostly composition (more near-ties) for Qwen (80–99% of the gap) and about half for Llama (40–68%; conditional remainder +1.5 to +5.2 pp). For letter-scored MMLU it is not identifiable across formats, because the split depends on the margin scale (token-mean: composition -10.3 to -3.8 pp; raw: +2.5 to +10.3 pp of a +4.4 to +11.7 pp gap). Compression moves letter margins 0.50 to 0.76× as much as prompt changes (residual SD; cloze 0.64 to 1.70×, commonsense 0.37 to 0.93×).

**Headline (rewritten: the draft wording no longer fits the numbers):** Whether 4-bit compression looks like noise depends on the benchmark and on which prompt changes count as noise. On commonsense MCQ, it changes as many answers as rewording the prompt, or fewer; only the net direction shows damage. On MMLU, it changes 3.2–10.0 pp more answers than re-drawing few-shot exemplars, is not distinguishable from rewording the template (-4.0 to +0.1 pp), and changes 6.4–14.3 pp fewer than shuffling the options; it stays below the 0↔3-shot switch in 5 of 6 cells on the original draws and 6 of 6 on the extended ones. Letter preference explains essentially none of the original excess (-2 to +9%), and accuracy still falls 1.0–3.6 pp.

Behind it: commonsense flips, 21 cells fewer, 3 equivalent, 6 inconclusive, 0 more, of 30 (crossed CI); commonsense accuracy falls (crossed CI below 0) in 19 of 30, and in 17 it is not equivalent to a typical prompt effect. MMLU pooled over the three noise sources: -5.0 to +0.2 pp, so the draft claim 'X–Y pp more than template/exemplar/option-order noise' is not supported. Exception on the original draws: Llama GPTQ-W4 18.6% vs 17.8%. MMLU accuracy has the same sign in 10–11 of 11 draws in every cell.

*Wording changes against your draft:* 'On MMLU, it changes X–Y pp more answers than … noise' and '[Z%] of that excess' are removed because there is no positive pooled excess left on the extended draws. 'about as many answers as rewording the prompt' became 'as many … or fewer', because compression flips significantly fewer answers than prompt noise in 21 of 30 commonsense cells. Compression vs 0↔3-shot flips per cell: Llama GPTQ-W4 18.4% vs 21.4%, Llama AWQ-W4 13.9% vs 21.4%, Llama NF4 13.2% vs 21.4%, Qwen GPTQ-W4 11.5% vs 16.8%, Qwen AWQ-W4 10.1% vs 16.8%, Qwen NF4 10.4% vs 16.8%.

## Scoring format (checked in the harness YAMLs, lm-eval ddd6722)

| Task | What is scored | Options listed in the prompt? |
|---|---|---|
| MMLU (`mmlu/default`) | the letter A–D | yes |
| MMLU cloze (`mmlu/continuation`, b2) | the answer text | no |
| ARC-Easy, PIQA, OpenBookQA, HellaSwag | the answer text / ending | no |
| BoolQ | the words "no" / "yes" (one token) | no |

So 'letter vs text' is fully confounded with 'MMLU vs commonsense' in the original runs; b2 separates them. The commonsense results are scored **token-mean** (the study's primary mode), not unnormalized; cloze is therefore shown with raw (primary, as requested), token-mean and character-normalized scoring.

## Flips minus prompt noise: all cells (a4, a5)

Item CI = given these prompts. Crossed CI = items and draws resampled independently (draws within each source; at least 2 distinct). GLMM = Bayesian crossed logistic model, marginal difference for a new item and prompt. 'As reported' = the original estimator and draws (median over draws minus median over pairs, per source). Verdict margin = ± SD of noise-pair flip rates.

| Bench. | Model | Method | Compression flips | Noise flips | Excess, item CI (pp) | Excess, crossed CI (pp) | GLMM (pp) [95% CrI] | As reported, per source (item CI) | ± margin | MDE item / crossed (pp) | Verdict: crossed (item) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MMLU | Llama | GPTQ-W4 | 18.4% | 18.3% | +0.2 [-0.1, +0.5] | +0.2 [-2.0, +2.6] | -0.8 [-4.7, +3.4] | templates +7.6 [+7.1, +8.4]; few-shot +10.5 [+9.7, +11.0] | 3.0 | 0.5 / 3.6 | equivalent (equivalent) |
| MMLU | Llama | AWQ-W4 | 13.9% | 18.3% | -4.3 [-4.6, -4.1] | -4.3 [-6.2, -2.4] | -4.4 [-8.3, -0.5] | templates +3.4 [+2.9, +4.1]; few-shot +4.1 [+3.5, +4.5] | 3.0 | 0.4 / 2.9 | real (−) (real (−)) |
| MMLU | Llama | NF4 | 13.2% | 18.3% | -5.0 [-5.3, -4.7] | -5.0 [-6.8, -2.9] | -5.1 [-8.8, -1.2] | templates +2.4 [+1.9, +3.2]; few-shot +3.4 [+2.8, +3.9] | 3.0 | 0.4 / 3.0 | real (−) (real (−)) |
| MMLU | Qwen | GPTQ-W4 | 11.5% | 12.6% | -1.1 [-1.3, -0.8] | -1.1 [-2.6, +0.5] | -1.7 [-5.4, +1.9] | templates +3.2 [+2.7, +3.7]; few-shot +4.6 [+4.2, +5.1] | 2.7 | 0.4 / 2.4 | equivalent (equivalent) |
| MMLU | Qwen | AWQ-W4 | 10.1% | 12.6% | -2.5 [-2.7, -2.2] | -2.5 [-4.0, -0.8] | -2.8 [-6.2, +0.7] | templates +1.7 [+1.1, +2.1]; few-shot +4.1 [+3.7, +4.6] | 2.7 | 0.3 / 2.6 | real (−) (equivalent) |
| MMLU | Qwen | NF4 | 10.4% | 12.6% | -2.3 [-2.5, -2.0] | -2.3 [-3.4, -1.1] | -2.7 [-6.5, +1.2] | templates +1.4 [+0.9, +2.0]; few-shot +3.6 [+3.1, +4.1] | 2.7 | 0.3 / 1.7 | real (−) (equivalent) |
| MMLU cloze | Llama | GPTQ-W4 | 15.5% | 8.4% | +7.1 [+6.5, +7.6] | n/a (2 draws) | +7.3 [-2.0, +14.8] (not usable: R̂ 1.01, 75 divergences) | cloze templates +7.1 [+6.5, +7.6] | n/a | 0.8 / n/a | (real (+)) |
| MMLU cloze | Llama | AWQ-W4 | 9.7% | 8.4% | +1.2 [+0.8, +1.8] | n/a (2 draws) | +2.4 [-5.3, +8.3] (not usable: R̂ 1.04, 392 divergences) | cloze templates +1.2 [+0.8, +1.8] | n/a | 0.7 / n/a | (real (+)) |
| MMLU cloze | Llama | NF4 | 9.4% | 8.4% | +1.0 [+0.5, +1.5] | n/a (2 draws) | +1.5 [-10.6, +10.9] (not usable: R̂ 1.01, 91 divergences) | cloze templates +1.0 [+0.5, +1.5] | n/a | 0.7 / n/a | (real (+)) |
| MMLU cloze | Qwen | GPTQ-W4 | 13.6% | 14.7% | -1.1 [-1.7, -0.5] | n/a (2 draws) | -2.1 [-11.2, +5.3] (not usable: R̂ 1.02, 114 divergences) | cloze templates -1.1 [-1.7, -0.5] | n/a | 0.8 / n/a | (real (−)) |
| MMLU cloze | Qwen | AWQ-W4 | 12.3% | 14.7% | -2.4 [-3.0, -1.8] | n/a (2 draws) | -3.3 [-21.0, +13.4] (not usable: R̂ 1.01, 12 divergences) | cloze templates -2.4 [-3.0, -1.8] | n/a | 0.8 / n/a | (real (−)) |
| MMLU cloze | Qwen | NF4 | 10.5% | 14.7% | -4.2 [-4.8, -3.6] | n/a (2 draws) | -5.2 [-16.5, +3.1] (not usable: R̂ 1.02, 156 divergences) | cloze templates -4.2 [-4.8, -3.6] | n/a | 0.8 / n/a | (real (−)) |
| ARC-Easy | Llama | GPTQ-W4 | 8.5% | 7.8% | +0.7 [+0.2, +1.2] | +0.7 [-1.0, +2.6] | +0.7 [-1.0, +2.4] | templates +0.2 [-1.0, +1.3]; few-shot +0.8 [-0.0, +1.5] | 1.7 | 0.8 / 2.5 | inconclusive (equivalent) |
| ARC-Easy | Llama | AWQ-W4 | 6.1% | 7.8% | -1.7 [-2.1, -1.2] | -1.7 [-3.0, +0.1] | -1.2 [-2.7, +0.3] | templates -3.4 [-4.1, -2.1]; few-shot -1.1 [-1.9, -0.4] | 1.7 | 0.7 / 2.2 | inconclusive (real (−)) |
| ARC-Easy | Llama | NF4 | 5.5% | 7.8% | -2.3 [-2.8, -1.8] | -2.3 [-3.8, -0.3] | -1.7 [-3.0, -0.3] | templates -3.9 [-4.8, -2.9]; few-shot -1.4 [-2.1, -0.8] | 1.7 | 0.7 / 2.5 | real (−) (real (−)) |
| ARC-Easy | Qwen | GPTQ-W4 | 7.2% | 9.8% | -2.6 [-3.1, -2.1] | -2.6 [-4.2, -1.3] | -1.7 [-3.8, +0.4] | templates -4.9 [-5.9, -4.0]; few-shot +0.1 [-0.7, +0.9] | 1.4 | 0.7 / 2.0 | real (−) (real (−)) |
| ARC-Easy | Qwen | AWQ-W4 | 6.7% | 9.8% | -3.0 [-3.6, -2.5] | -3.0 [-4.6, -1.7] | -2.1 [-4.2, +0.1] | templates -6.1 [-7.1, -4.7]; few-shot -0.3 [-0.9, +0.5] | 1.4 | 0.8 / 2.1 | real (−) (real (−)) |
| ARC-Easy | Qwen | NF4 | 6.3% | 9.8% | -3.5 [-4.0, -3.0] | -3.5 [-5.1, -2.1] | -2.5 [-4.5, -0.3] | templates -6.3 [-7.2, -5.1]; few-shot -0.7 [-1.3, +0.1] | 1.4 | 0.7 / 2.1 | real (−) (real (−)) |
| BoolQ | Llama | GPTQ-W4 | 6.1% | 6.7% | -0.5 [-0.9, -0.1] | -0.5 [-1.9, +0.9] | -0.4 [-1.6, +0.9] | templates -0.2 [-1.1, +0.5]; few-shot -0.1 [-0.9, +0.4] | 1.7 | 0.6 / 1.9 | equivalent (equivalent) |
| BoolQ | Llama | AWQ-W4 | 4.6% | 6.7% | -2.1 [-2.5, -1.7] | -2.1 [-3.4, -0.8] | -1.5 [-2.5, -0.5] | templates -3.1 [-3.9, -2.4]; few-shot -0.7 [-1.3, -0.1] | 1.7 | 0.5 / 1.8 | real (−) (real (−)) |
| BoolQ | Llama | NF4 | 4.2% | 6.7% | -2.5 [-2.9, -2.1] | -2.5 [-3.8, -1.2] | -1.9 [-2.8, -0.9] | templates -3.0 [-3.8, -2.4]; few-shot -1.5 [-2.1, -0.9] | 1.7 | 0.5 / 1.8 | real (−) (real (−)) |
| BoolQ | Qwen | GPTQ-W4 | 4.3% | 4.0% | +0.3 [-0.1, +0.6] | +0.3 [-0.4, +1.0] | +0.2 [-0.4, +0.9] | templates -0.5 [-1.0, +0.2]; few-shot +0.8 [+0.3, +1.3] | 0.8 | 0.5 / 1.0 | inconclusive (equivalent) |
| BoolQ | Qwen | AWQ-W4 | 3.4% | 4.0% | -0.6 [-0.9, -0.2] | -0.6 [-1.3, +0.1] | -0.4 [-1.0, +0.2] | templates -1.0 [-1.7, -0.6]; few-shot -0.0 [-0.4, +0.5] | 0.8 | 0.5 / 1.0 | inconclusive (equivalent) |
| BoolQ | Qwen | NF4 | 3.5% | 4.0% | -0.5 [-0.8, -0.2] | -0.5 [-1.1, +0.2] | -0.3 [-0.9, +0.3] | templates -1.0 [-1.7, -0.5]; few-shot +0.3 [-0.2, +0.8] | 0.8 | 0.5 / 1.0 | inconclusive (equivalent) |
| PIQA | Llama | GPTQ-W4 | 4.5% | 4.6% | -0.1 [-0.6, +0.4] | -0.1 [-1.1, +1.2] | -0.0 [-0.6, +0.5] | templates -0.1 [-1.0, +0.7]; few-shot -0.3 [-1.1, +0.4] | 1.0 | 0.6 / 1.6 | equivalent (equivalent) |
| PIQA | Llama | AWQ-W4 | 3.3% | 4.6% | -1.3 [-1.8, -0.9] | -1.3 [-2.3, -0.0] | -0.9 [-1.5, -0.4] | templates -1.1 [-2.0, -0.3]; few-shot -1.5 [-2.4, -1.0] | 1.0 | 0.6 / 1.6 | real (−) (real (−)) |
| PIQA | Llama | NF4 | 3.2% | 4.6% | -1.4 [-1.9, -1.0] | -1.4 [-2.5, -0.1] | -1.0 [-1.6, -0.5] | templates -1.6 [-2.4, -0.7]; few-shot -1.6 [-2.4, -1.0] | 1.0 | 0.6 / 1.6 | real (−) (real (−)) |
| PIQA | Qwen | GPTQ-W4 | 5.9% | 7.6% | -1.8 [-2.3, -1.3] | -1.8 [-2.6, -0.9] | -1.3 [-1.7, -0.9] | templates -1.9 [-2.9, -1.1]; few-shot -1.3 [-2.5, -0.7] | 0.8 | 0.8 / 1.2 | real (−) (real (−)) |
| PIQA | Qwen | AWQ-W4 | 5.8% | 7.6% | -1.8 [-2.4, -1.3] | -1.8 [-2.8, -0.8] | -1.3 [-1.8, -0.8] | templates -2.1 [-3.1, -1.3]; few-shot -1.2 [-2.2, -0.4] | 0.8 | 0.8 / 1.4 | real (−) (real (−)) |
| PIQA | Qwen | NF4 | 4.9% | 7.6% | -2.7 [-3.2, -2.2] | -2.7 [-3.6, -1.9] | -2.0 [-2.5, -1.6] | templates -3.2 [-4.2, -2.5]; few-shot -2.3 [-3.1, -1.4] | 0.8 | 0.7 / 1.2 | real (−) (real (−)) |
| OpenBookQA | Llama | GPTQ-W4 | 10.0% | 15.1% | -5.2 [-6.6, -3.8] | -5.2 [-7.9, -2.0] | -4.1 [-5.9, -2.3] | templates -6.8 [-9.9, -4.2]; few-shot -4.1 [-6.2, -1.8] | 2.5 | 2.0 / 4.1 | real (−) (real (−)) |
| OpenBookQA | Llama | AWQ-W4 | 8.1% | 15.1% | -7.0 [-8.4, -5.7] | -7.0 [-9.7, -4.4] | -5.4 [-7.2, -3.8] | templates -8.8 [-11.4, -6.3]; few-shot -6.1 [-7.8, -4.0] | 2.5 | 1.9 / 3.6 | real (−) (real (−)) |
| OpenBookQA | Llama | NF4 | 7.5% | 15.1% | -7.6 [-9.0, -6.2] | -7.6 [-10.2, -4.9] | -6.0 [-7.8, -4.4] | templates -9.6 [-11.9, -7.0]; few-shot -7.3 [-8.8, -4.4] | 2.5 | 2.0 / 3.7 | real (−) (real (−)) |
| OpenBookQA | Qwen | GPTQ-W4 | 10.5% | 20.3% | -9.8 [-11.4, -8.2] | -9.8 [-13.0, -6.2] | -8.2 [-10.4, -6.0] | templates -14.3 [-16.2, -9.9]; few-shot -8.8 [-11.1, -6.4] | 2.9 | 2.3 / 4.7 | real (−) (real (−)) |
| OpenBookQA | Qwen | AWQ-W4 | 10.4% | 20.3% | -9.9 [-11.5, -8.3] | -9.9 [-13.0, -6.6] | -8.3 [-10.5, -6.2] | templates -14.5 [-16.8, -10.4]; few-shot -7.6 [-10.5, -5.6] | 2.9 | 2.3 / 4.5 | real (−) (real (−)) |
| OpenBookQA | Qwen | NF4 | 9.8% | 20.3% | -10.5 [-12.1, -8.9] | -10.5 [-13.8, -7.0] | -8.8 [-11.0, -6.7] | templates -15.7 [-17.9, -11.7]; few-shot -7.4 [-10.6, -5.9] | 2.9 | 2.3 / 4.7 | real (−) (real (−)) |
| HellaSwag | Llama | GPTQ-W4 | 4.9% | 5.1% | -0.2 [-0.4, +0.0] | -0.2 [-1.4, +1.1] | -0.2 [-1.0, +0.6] | templates +1.2 [+0.8, +1.6]; few-shot -0.6 [-1.0, -0.2] | 1.6 | 0.3 / 1.8 | equivalent (equivalent) |
| HellaSwag | Llama | AWQ-W4 | 3.6% | 5.1% | -1.5 [-1.7, -1.3] | -1.5 [-2.7, -0.2] | -1.1 [-1.8, -0.4] | templates -0.4 [-0.7, -0.0]; few-shot -1.6 [-2.0, -1.3] | 1.6 | 0.3 / 1.8 | real (−) (real (−)) |
| HellaSwag | Llama | NF4 | 3.8% | 5.1% | -1.3 [-1.5, -1.1] | -1.3 [-2.5, +0.0] | -1.0 [-1.7, -0.3] | templates -0.0 [-0.4, +0.2]; few-shot -1.5 [-1.9, -1.1] | 1.6 | 0.3 / 1.9 | inconclusive (equivalent) |
| HellaSwag | Qwen | GPTQ-W4 | 4.2% | 6.6% | -2.4 [-2.6, -2.2] | -2.4 [-3.6, -0.9] | -1.9 [-2.7, -1.1] | templates -3.0 [-3.4, -2.5]; few-shot -1.7 [-2.1, -1.3] | 1.9 | 0.3 / 2.0 | real (−) (real (−)) |
| HellaSwag | Qwen | AWQ-W4 | 3.9% | 6.6% | -2.7 [-2.9, -2.5] | -2.7 [-4.0, -1.2] | -1.9 [-2.7, -1.1] | templates -3.3 [-3.7, -2.8]; few-shot -1.7 [-2.2, -1.4] | 1.9 | 0.3 / 2.1 | real (−) (real (−)) |
| HellaSwag | Qwen | NF4 | 3.7% | 6.6% | -2.8 [-3.1, -2.6] | -2.8 [-4.2, -1.3] | -2.1 [-2.9, -1.3] | templates -3.4 [-3.9, -2.9]; few-shot -2.1 [-2.4, -1.7] | 1.9 | 0.3 / 2.1 | real (−) (real (−)) |

Per-source excess on MMLU (mean estimator; item CI / crossed CI):

| Model | Method | templates | few-shot | option order |
|---|---|---|---|---|
| Llama | GPTQ-W4 | +0.1 [-0.3, +0.5] / [-5.7, +6.8] | +10.0 [+9.4, +10.5] / [+9.2, +10.8] | -9.6 [-10.1, -9.1] / [-12.2, -7.7] |
| Llama | AWQ-W4 | -2.9 [-3.3, -2.5] / [-7.6, +2.3] | +3.8 [+3.3, +4.3] / [+2.9, +4.5] | -13.9 [-14.3, -13.4] / [-16.5, -12.0] |
| Llama | NF4 | -4.0 [-4.4, -3.6] / [-8.6, +2.1] | +3.2 [+2.7, +3.6] / [+2.3, +4.0] | -14.3 [-14.8, -13.8] / [-16.5, -13.0] |
| Qwen | GPTQ-W4 | -1.6 [-2.0, -1.3] / [-5.5, +2.7] | +4.7 [+4.3, +5.2] / [+4.0, +5.6] | -6.4 [-6.8, -6.0] / [-7.5, -4.8] |
| Qwen | AWQ-W4 | -4.0 [-4.3, -3.6] / [-8.0, +0.6] | +4.2 [+3.9, +4.7] / [+3.5, +5.1] | -7.7 [-8.1, -7.3] / [-8.8, -6.2] |
| Qwen | NF4 | -2.3 [-2.6, -1.9] / [-5.3, +0.5] | +3.6 [+3.2, +4.0] / [+2.8, +4.4] | -8.1 [-8.5, -7.7] / [-9.4, -6.4] |

MMLU draws in use: templates: t0, t1, t3, t4, t5; few-shot: f0, f1, f2; option order: t0, s1, s2, s3. t2 is a near-duplicate of t0 (one added line) and is dropped from the template pool once t3–t5 exist.

Base 0↔3-shot switch (all t × f pairs): Llama 16.5%–31.2% flips, excess +3.1 pp over the pooled floor; Qwen 12.9%–25.5% flips, excess +4.2 pp over the pooled floor.

## Verdicts for every benchmark × method × metric (a5)

Verdict from the crossed CI: **real** = 95% CI excludes 0 and the effect is not inside the margin; **equivalent** = 90% CI inside the margin (TOST, α = 0.05), even if the CI excludes 0; **inconclusive** = neither. (+)/(−) = sign. Margins: the typical base-vs-base prompt effect on that metric (median |Δ| over within-source base pairs; SD of noise-pair flip rates for the excess). MDE bound: (1.96 + 0.84)·√(ρ_d/n) (Zhuang et al., arXiv:2605.28873, eq. 2; for one draw, ρ_d = share of items whose correctness changes); Brier / NLL: 2.80·SD/√n.

| Bench. | Model | Method | Δacc (pp) crossed CI | MDE bound / design (pp) | ±margin | verdict | ΔBrier | verdict | ΔNLL | verdict | flip excess verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MMLU | Llama | GPTQ-W4 | -3.56 [-4.05, -3.09] | 0.87 / 0.69 | 1.72 | real (−) | +0.0467 [+0.0406, +0.0529] | real (+) | +0.0967 [+0.0808, +0.1119] | real (+) | equivalent |
| MMLU | Llama | AWQ-W4 | -2.20 [-2.62, -1.80] | 0.75 / 0.58 | 1.72 | real (−) | +0.0255 [+0.0216, +0.0297] | equivalent | +0.0412 [+0.0310, +0.0512] | real (+) | real (−) |
| MMLU | Llama | NF4 | -1.88 [-2.20, -1.58] | 0.73 / 0.45 | 1.72 | real (−) | +0.0187 [+0.0144, +0.0228] | equivalent | +0.0293 [+0.0156, +0.0414] | equivalent | real (−) |
| MMLU | Qwen | GPTQ-W4 | -1.36 [-1.71, -1.00] | 0.70 / 0.51 | 0.82 | real (−) | +0.0200 [+0.0141, +0.0256] | real (+) | +0.0165 [-0.0147, +0.0458] | equivalent | equivalent |
| MMLU | Qwen | AWQ-W4 | -1.03 [-1.38, -0.68] | 0.65 / 0.49 | 0.82 | real (−) | +0.0116 [+0.0071, +0.0160] | equivalent | -0.0213 [-0.0475, +0.0039] | equivalent | real (−) |
| MMLU | Qwen | NF4 | -1.12 [-1.78, -0.61] | 0.67 / 0.86 | 0.82 | real (−) | +0.0098 [+0.0016, +0.0211] | real (+) | -0.0786 [-0.1186, -0.0318] | real (−) | real (−) |
| MMLU cloze | Llama | GPTQ-W4 | -2.26 [-2.68, -1.83] | 0.72 / 0.61 | 0.03 | real (−) | +0.0278 [+0.0223, +0.0332] | real (+) | +0.2983 [+0.2704, +0.3268] | real (+) | real (+) |
| MMLU cloze | Llama | AWQ-W4 | -1.44 [-1.77, -1.10] | 0.58 / 0.48 | 0.03 | real (−) | +0.0162 [+0.0123, +0.0203] | real (+) | +0.1195 [+0.0994, +0.1402] | real (+) | real (+) |
| MMLU cloze | Llama | NF4 | -1.00 [-1.33, -0.67] | 0.57 / 0.47 | 0.03 | real (−) | +0.0097 [+0.0060, +0.0134] | real (+) | +0.0902 [+0.0709, +0.1099] | real (+) | real (+) |
| MMLU cloze | Qwen | GPTQ-W4 | -1.82 [-2.21, -1.44] | 0.69 / 0.55 | 1.18 | real (−) | +0.0225 [+0.0175, +0.0274] | real (+) | +0.0360 [+0.0080, +0.0636] | equivalent | real (−) |
| MMLU cloze | Qwen | AWQ-W4 | -1.28 [-1.63, -0.93] | 0.64 / 0.51 | 1.18 | real (−) | +0.0202 [+0.0156, +0.0249] | real (+) | +0.0382 [+0.0129, +0.0634] | equivalent | real (−) |
| MMLU cloze | Qwen | NF4 | -0.82 [-1.15, -0.49] | 0.60 / 0.47 | 1.18 | equivalent | +0.0119 [+0.0077, +0.0160] | real (+) | +0.1044 [+0.0810, +0.1273] | equivalent | real (−) |
| ARC-Easy | Llama | GPTQ-W4 | -2.22 [-3.08, -1.39] | 1.53 / 1.19 | 0.51 | real (−) | +0.0233 [+0.0153, +0.0317] | real (+) | +0.0429 [+0.0263, +0.0605] | real (+) | inconclusive |
| ARC-Easy | Llama | AWQ-W4 | -1.30 [-1.98, -0.60] | 1.28 / 0.99 | 0.51 | real (−) | +0.0180 [+0.0114, +0.0237] | real (+) | +0.0325 [+0.0195, +0.0437] | real (+) | inconclusive |
| ARC-Easy | Llama | NF4 | -0.79 [-1.34, -0.26] | 1.21 / 0.78 | 0.51 | real (−) | +0.0042 [+0.0009, +0.0075] | equivalent | +0.0053 [-0.0010, +0.0113] | equivalent | real (−) |
| ARC-Easy | Qwen | GPTQ-W4 | -0.55 [-1.28, +0.17] | 1.40 / 1.04 | 2.55 | equivalent | +0.0093 [+0.0009, +0.0174] | equivalent | +0.0195 [+0.0038, +0.0351] | equivalent | real (−) |
| ARC-Easy | Qwen | AWQ-W4 | -1.12 [-1.76, -0.50] | 1.36 / 0.90 | 2.55 | equivalent | +0.0148 [+0.0084, +0.0213] | equivalent | +0.0275 [+0.0144, +0.0406] | equivalent | real (−) |
| ARC-Easy | Qwen | NF4 | -1.07 [-1.99, -0.16] | 1.31 / 1.31 | 2.55 | equivalent | +0.0143 [+0.0037, +0.0243] | equivalent | +0.0312 [+0.0101, +0.0523] | equivalent | real (−) |
| BoolQ | Llama | GPTQ-W4 | -0.67 [-1.27, -0.07] | 1.21 / 0.84 | 0.95 | real (−) | +0.0060 [+0.0001, +0.0120] | equivalent | +0.0014 [-0.0095, +0.0119] | equivalent | equivalent |
| BoolQ | Llama | AWQ-W4 | -1.08 [-1.56, -0.62] | 1.05 / 0.67 | 0.95 | real (−) | +0.0143 [+0.0091, +0.0196] | real (+) | +0.0243 [+0.0151, +0.0337] | real (+) | real (−) |
| BoolQ | Llama | NF4 | -0.43 [-0.97, +0.13] | 1.00 / 0.78 | 0.95 | equivalent | +0.0038 [-0.0025, +0.0094] | equivalent | -0.0014 [-0.0130, +0.0088] | equivalent | real (−) |
| BoolQ | Qwen | GPTQ-W4 | -0.98 [-1.46, -0.49] | 1.01 / 0.70 | 0.43 | real (−) | +0.0179 [+0.0094, +0.0265] | real (+) | +0.0415 [-0.0132, +0.0942] | inconclusive | inconclusive |
| BoolQ | Qwen | AWQ-W4 | -0.46 [-0.89, -0.02] | 0.91 / 0.62 | 0.43 | real (−) | +0.0088 [+0.0019, +0.0159] | real (+) | -0.0289 [-0.0693, +0.0122] | inconclusive | inconclusive |
| BoolQ | Qwen | NF4 | -0.34 [-0.75, +0.05] | 0.92 / 0.57 | 0.43 | inconclusive | +0.0046 [-0.0016, +0.0110] | inconclusive | -0.0791 [-0.1309, -0.0293] | real (−) | inconclusive |
| PIQA | Llama | GPTQ-W4 | -0.88 [-1.46, -0.29] | 1.39 / 0.85 | 0.44 | real (−) | +0.0053 [+0.0030, +0.0076] | real (+) | +0.0056 [+0.0028, +0.0084] | real (+) | equivalent |
| PIQA | Llama | AWQ-W4 | -0.14 [-0.64, +0.36] | 1.18 / 0.71 | 0.44 | inconclusive | +0.0045 [+0.0028, +0.0061] | real (+) | +0.0048 [+0.0028, +0.0068] | real (+) | real (−) |
| PIQA | Llama | NF4 | -0.87 [-1.38, -0.38] | 1.16 / 0.71 | 0.44 | real (−) | +0.0036 [+0.0019, +0.0053] | real (+) | +0.0037 [+0.0018, +0.0058] | equivalent | real (−) |
| PIQA | Qwen | GPTQ-W4 | -0.29 [-1.00, +0.42] | 1.58 / 1.01 | 0.71 | inconclusive | +0.0039 [+0.0007, +0.0073] | real (+) | +0.0046 [+0.0003, +0.0091] | real (+) | real (−) |
| PIQA | Qwen | AWQ-W4 | -1.21 [-1.95, -0.49] | 1.58 / 1.05 | 0.71 | real (−) | +0.0087 [+0.0049, +0.0123] | real (+) | +0.0103 [+0.0054, +0.0153] | real (+) | real (−) |
| PIQA | Qwen | NF4 | -0.05 [-0.65, +0.54] | 1.45 / 0.85 | 0.71 | equivalent | +0.0040 [+0.0009, +0.0072] | real (+) | +0.0056 [+0.0014, +0.0099] | real (+) | real (−) |
| OpenBookQA | Llama | GPTQ-W4 | -1.76 [-3.14, -0.42] | 3.26 / 1.94 | 1.90 | real (−) | +0.0199 [+0.0086, +0.0317] | real (+) | +0.0464 [+0.0201, +0.0733] | real (+) | real (−) |
| OpenBookQA | Llama | AWQ-W4 | -0.50 [-1.72, +0.68] | 2.93 / 1.71 | 1.90 | equivalent | +0.0103 [+0.0029, +0.0180] | equivalent | +0.0202 [+0.0041, +0.0370] | equivalent | real (−) |
| OpenBookQA | Llama | NF4 | -0.16 [-1.34, +1.00] | 2.79 / 1.67 | 1.90 | equivalent | +0.0034 [-0.0046, +0.0116] | equivalent | +0.0081 [-0.0111, +0.0273] | equivalent | real (−) |
| OpenBookQA | Qwen | GPTQ-W4 | -0.48 [-1.80, +0.86] | 3.30 / 1.88 | 3.40 | equivalent | +0.0164 [+0.0048, +0.0280] | equivalent | +0.0333 [+0.0040, +0.0640] | real (+) | real (−) |
| OpenBookQA | Qwen | AWQ-W4 | -1.14 [-2.42, +0.14] | 3.25 / 1.83 | 3.40 | equivalent | +0.0202 [+0.0088, +0.0326] | equivalent | +0.0313 [+0.0053, +0.0578] | real (+) | real (−) |
| OpenBookQA | Qwen | NF4 | -0.24 [-1.58, +1.08] | 3.19 / 1.89 | 3.40 | equivalent | +0.0048 [-0.0053, +0.0154] | equivalent | +0.0200 [-0.0059, +0.0452] | equivalent | real (−) |
| HellaSwag | Llama | GPTQ-W4 | -1.87 [-2.16, -1.59] | 0.57 / 0.41 | 0.49 | real (−) | +0.0151 [+0.0141, +0.0162] | real (+) | +0.0242 [+0.0224, +0.0261] | real (+) | equivalent |
| HellaSwag | Llama | AWQ-W4 | -0.68 [-0.91, -0.45] | 0.48 / 0.32 | 0.49 | real (−) | +0.0074 [+0.0065, +0.0083] | real (+) | +0.0121 [+0.0106, +0.0136] | real (+) | real (−) |
| HellaSwag | Llama | NF4 | -0.78 [-1.01, -0.55] | 0.50 / 0.33 | 0.49 | real (−) | +0.0075 [+0.0063, +0.0086] | real (+) | +0.0118 [+0.0099, +0.0136] | real (+) | inconclusive |
| HellaSwag | Qwen | GPTQ-W4 | -1.15 [-1.39, -0.89] | 0.53 / 0.36 | 0.84 | real (−) | +0.0128 [+0.0116, +0.0141] | real (+) | +0.0209 [+0.0188, +0.0230] | real (+) | real (−) |
| HellaSwag | Qwen | AWQ-W4 | -0.73 [-0.97, -0.50] | 0.50 / 0.33 | 0.84 | real (−) | +0.0064 [+0.0055, +0.0073] | real (+) | +0.0101 [+0.0085, +0.0117] | real (+) | real (−) |
| HellaSwag | Qwen | NF4 | -0.97 [-1.19, -0.75] | 0.50 / 0.31 | 0.84 | real (−) | +0.0091 [+0.0078, +0.0105] | real (+) | +0.0148 [+0.0126, +0.0171] | real (+) | real (−) |

## P-value floors and max-T (a1)

- **Scheme behind the current Holm p-values:** analysis/v2_analyze.py sign_flip_p: exact two-sided sign flip of the per-draw mean differences over the draws (all 2^m sign vectors, |mean| >= observed), one test per method and metric; then Holm over the 3 methods within a model (MMLU) or over the 15 W4 cells of a model (commonsense, 10 draws).
- **Floors:** MMLU, 6 draws: raw 2/64 = 0.0312, Holm over 3 methods **3 × 2/64 = 0.09375** (the 0.094). Commonsense, 10 draws: raw 2/1024, Holm over 15: 0.0293.
- **Is 0.094 = 12 × 1/128?** Numerically equal (12 x 1/128 = 0.09375 = 3 x 2/64), but that is not the scheme: there are 2^6 = 64 relabelings (two-sided floor 2/64) and 3 Holm tests, not 12 tests with floor 1/128.
- The original MMLU report has NO p-value for flips minus noise (LARGER/SMALLER labels come from bootstrap CIs); only the direction metrics have p-values.
- **Max-T:** one sign vector over the draws is applied to all cells of a family at once (Westfall–Young, studentized, step-down); it has no Holm multiplier, so its floor equals the raw floor. It assumes that under the null each draw's contrast is symmetric around 0; for flip excess the contrasts of different draws share base pairs, so that p-value is approximate. The draws are also not a random sample of prompts.
- **Second version:** item-level joint sign flip (given these prompts; 10,000 relabelings, floor 1e-4) for the flip excess.

### MMLU both models, with the draws now available: 11 draws, 6 cells

Floors: raw 0.0010, Holm over this family 0.0059, max-T 0.0010.

| Cell | Metric | Mean | same-sign draws | raw p | Holm (3 methods, MMLU as reported) | Holm (family) | max-T p | item-level max-T p |
|---|---|---|---|---|---|---|---|---|
| Llama MMLU GPTQ-W4 | flip_excess | -0.29 pp | 6/11 | 0.903 | 0.903 | 0.903 | 0.903 | 0.812 |
| Llama MMLU AWQ-W4 | flip_excess | -4.54 pp | 8/11 | 0.069 | 0.139 | 0.347 | 0.131 | 0.0001 |
| Llama MMLU NF4 | flip_excess | -5.26 pp | 8/11 | 0.035 | 0.105 | 0.211 | 0.086 | 0.0001 |
| Qwen MMLU GPTQ-W4 | flip_excess | -1.32 pp | 7/11 | 0.348 | 0.348 | 0.695 | 0.433 | 0.0001 |
| Qwen MMLU AWQ-W4 | flip_excess | -2.89 pp | 8/11 | 0.082 | 0.246 | 0.347 | 0.160 | 0.0001 |
| Qwen MMLU NF4 | flip_excess | -2.50 pp | 7/11 | 0.132 | 0.264 | 0.396 | 0.217 | 0.0001 |
| Llama MMLU GPTQ-W4 | d_acc | -3.48 pp | 11/11 | 0.0010 | 0.0029 | 0.0059 | 0.0010 |  |
| Llama MMLU AWQ-W4 | d_acc | -2.25 pp | 11/11 | 0.0010 | 0.0029 | 0.0059 | 0.0020 |  |
| Llama MMLU NF4 | d_acc | -1.97 pp | 11/11 | 0.0010 | 0.0029 | 0.0059 | 0.0010 |  |
| Qwen MMLU GPTQ-W4 | d_acc | -1.43 pp | 11/11 | 0.0010 | 0.0029 | 0.0059 | 0.0020 |  |
| Qwen MMLU AWQ-W4 | d_acc | -1.03 pp | 10/11 | 0.0020 | 0.0029 | 0.0059 | 0.0020 |  |
| Qwen MMLU NF4 | d_acc | -1.22 pp | 11/11 | 0.0010 | 0.0029 | 0.0059 | 0.0020 |  |
| Llama MMLU GPTQ-W4 | d_brier | +0.0447 | 11/11 | 0.0010 | 0.0029 | 0.0059 | 0.0010 |  |
| Llama MMLU AWQ-W4 | d_brier | +0.0262 | 11/11 | 0.0010 | 0.0029 | 0.0059 | 0.0010 |  |
| Llama MMLU NF4 | d_brier | +0.0189 | 11/11 | 0.0010 | 0.0029 | 0.0059 | 0.0010 |  |
| Qwen MMLU GPTQ-W4 | d_brier | +0.0209 | 11/11 | 0.0010 | 0.0029 | 0.0059 | 0.0010 |  |
| Qwen MMLU AWQ-W4 | d_brier | +0.0119 | 9/11 | 0.0039 | 0.0078 | 0.0078 | 0.0039 |  |
| Qwen MMLU NF4 | d_brier | +0.0102 | 6/11 | 0.163 | 0.163 | 0.163 | 0.163 |  |
| Llama MMLU GPTQ-W4 | d_nll | +0.0909 | 11/11 | 0.0010 | 0.0029 | 0.0059 | 0.0010 |  |
| Llama MMLU AWQ-W4 | d_nll | +0.0418 | 11/11 | 0.0010 | 0.0029 | 0.0059 | 0.0010 |  |
| Llama MMLU NF4 | d_nll | +0.0284 | 10/11 | 0.0098 | 0.0098 | 0.039 | 0.027 |  |
| Qwen MMLU GPTQ-W4 | d_nll | +0.0239 | 6/11 | 0.295 | 0.590 | 0.590 | 0.496 |  |
| Qwen MMLU AWQ-W4 | d_nll | -0.0157 | 6/11 | 0.455 | 0.590 | 0.590 | 0.496 |  |
| Qwen MMLU NF4 | d_nll | -0.0861 | 7/11 | 0.057 | 0.170 | 0.170 | 0.147 |  |

### commonsense both models, with the draws now available: 10 draws, 30 cells

Floors: raw 0.0020, Holm over this family 0.059, max-T 0.0020.

| Cell | Metric | Mean | same-sign draws | raw p | Holm (3 methods, MMLU as reported) | Holm (family) | max-T p | item-level max-T p |
|---|---|---|---|---|---|---|---|---|
| Llama ARC-Easy GPTQ-W4 | flip_excess | +0.69 pp | 9/10 | 0.168 | 0.168 | 0.656 | 0.438 | 0.058 |
| Llama ARC-Easy AWQ-W4 | flip_excess | -1.67 pp | 9/10 | 0.0039 | 0.0078 | 0.059 | 0.014 | 0.0001 |
| Llama ARC-Easy NF4 | flip_excess | -2.31 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.012 | 0.0001 |
| Llama BoolQ GPTQ-W4 | flip_excess | -0.54 pp | 8/10 | 0.078 | 0.078 | 0.469 | 0.406 | 0.056 |
| Llama BoolQ AWQ-W4 | flip_excess | -2.11 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.014 | 0.0001 |
| Llama BoolQ NF4 | flip_excess | -2.52 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 | 0.0001 |
| Llama PIQA GPTQ-W4 | flip_excess | -0.10 pp | 6/10 | 0.742 | 0.742 | 1.000 | 0.758 | 0.998 |
| Llama PIQA AWQ-W4 | flip_excess | -1.31 pp | 8/10 | 0.012 | 0.023 | 0.105 | 0.039 | 0.0001 |
| Llama PIQA NF4 | flip_excess | -1.43 pp | 9/10 | 0.0039 | 0.012 | 0.059 | 0.014 | 0.0001 |
| Llama OpenBookQA GPTQ-W4 | flip_excess | -5.18 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0059 | 0.0001 |
| Llama OpenBookQA AWQ-W4 | flip_excess | -7.02 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 | 0.0001 |
| Llama OpenBookQA NF4 | flip_excess | -7.60 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 | 0.0001 |
| Llama HellaSwag GPTQ-W4 | flip_excess | -0.20 pp | 6/10 | 0.559 | 0.559 | 1.000 | 0.758 | 0.312 |
| Llama HellaSwag AWQ-W4 | flip_excess | -1.50 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0059 | 0.0001 |
| Llama HellaSwag NF4 | flip_excess | -1.33 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.025 | 0.0001 |
| Qwen ARC-Easy GPTQ-W4 | flip_excess | -2.64 pp | 7/10 | 0.031 | 0.031 | 0.250 | 0.160 | 0.0001 |
| Qwen ARC-Easy AWQ-W4 | flip_excess | -3.05 pp | 9/10 | 0.0039 | 0.012 | 0.059 | 0.086 | 0.0001 |
| Qwen ARC-Easy NF4 | flip_excess | -3.47 pp | 9/10 | 0.0039 | 0.012 | 0.059 | 0.049 | 0.0001 |
| Qwen BoolQ GPTQ-W4 | flip_excess | +0.30 pp | 8/10 | 0.164 | 0.188 | 0.656 | 0.438 | 0.407 |
| Qwen BoolQ AWQ-W4 | flip_excess | -0.55 pp | 7/10 | 0.033 | 0.100 | 0.250 | 0.160 | 0.0043 |
| Qwen BoolQ NF4 | flip_excess | -0.47 pp | 6/10 | 0.094 | 0.188 | 0.469 | 0.406 | 0.020 |
| Qwen PIQA GPTQ-W4 | flip_excess | -1.77 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 | 0.0001 |
| Qwen PIQA AWQ-W4 | flip_excess | -1.81 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0059 | 0.0001 |
| Qwen PIQA NF4 | flip_excess | -2.74 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 | 0.0001 |
| Qwen OpenBookQA GPTQ-W4 | flip_excess | -9.77 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 | 0.0001 |
| Qwen OpenBookQA AWQ-W4 | flip_excess | -9.91 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 | 0.0001 |
| Qwen OpenBookQA NF4 | flip_excess | -10.49 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 | 0.0001 |
| Qwen HellaSwag GPTQ-W4 | flip_excess | -2.39 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 | 0.0001 |
| Qwen HellaSwag AWQ-W4 | flip_excess | -2.69 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 | 0.0001 |
| Qwen HellaSwag NF4 | flip_excess | -2.83 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 | 0.0001 |
| Llama ARC-Easy GPTQ-W4 | d_acc | -2.22 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.020 |  |
| Llama ARC-Easy AWQ-W4 | d_acc | -1.30 pp | 9/10 | 0.0039 | 0.0078 | 0.070 | 0.020 |  |
| Llama ARC-Easy NF4 | d_acc | -0.79 pp | 9/10 | 0.0059 | 0.0078 | 0.094 | 0.102 |  |
| Llama BoolQ GPTQ-W4 | d_acc | -0.67 pp | 8/10 | 0.014 | 0.027 | 0.178 | 0.143 |  |
| Llama BoolQ AWQ-W4 | d_acc | -1.08 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 |  |
| Llama BoolQ NF4 | d_acc | -0.43 pp | 8/10 | 0.086 | 0.086 | 0.688 | 0.475 |  |
| Llama PIQA GPTQ-W4 | d_acc | -0.88 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 |  |
| Llama PIQA AWQ-W4 | d_acc | -0.14 pp | 6/10 | 0.318 | 0.318 | 1.000 | 0.766 |  |
| Llama PIQA NF4 | d_acc | -0.87 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 |  |
| Llama OpenBookQA GPTQ-W4 | d_acc | -1.76 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.016 |  |
| Llama OpenBookQA AWQ-W4 | d_acc | -0.50 pp | 6/10 | 0.268 | 0.535 | 1.000 | 0.732 |  |
| Llama OpenBookQA NF4 | d_acc | -0.16 pp | 5/10 | 0.768 | 0.768 | 1.000 | 0.939 |  |
| Llama HellaSwag GPTQ-W4 | d_acc | -1.87 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 |  |
| Llama HellaSwag AWQ-W4 | d_acc | -0.68 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 |  |
| Llama HellaSwag NF4 | d_acc | -0.78 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0039 |  |
| Qwen ARC-Easy GPTQ-W4 | d_acc | -0.55 pp | 8/10 | 0.074 | 0.074 | 0.668 | 0.463 |  |
| Qwen ARC-Easy AWQ-W4 | d_acc | -1.12 pp | 9/10 | 0.0039 | 0.012 | 0.070 | 0.027 |  |
| Qwen ARC-Easy NF4 | d_acc | -1.07 pp | 9/10 | 0.033 | 0.066 | 0.365 | 0.297 |  |
| Qwen BoolQ GPTQ-W4 | d_acc | -0.98 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0039 |  |
| Qwen BoolQ AWQ-W4 | d_acc | -0.46 pp | 8/10 | 0.012 | 0.023 | 0.164 | 0.102 |  |
| Qwen BoolQ NF4 | d_acc | -0.34 pp | 8/10 | 0.041 | 0.041 | 0.410 | 0.301 |  |
| Qwen PIQA GPTQ-W4 | d_acc | -0.29 pp | 6/10 | 0.168 | 0.336 | 1.000 | 0.617 |  |
| Qwen PIQA AWQ-W4 | d_acc | -1.21 pp | 8/10 | 0.0078 | 0.023 | 0.117 | 0.027 |  |
| Qwen PIQA NF4 | d_acc | -0.05 pp | 6/10 | 0.793 | 0.793 | 1.000 | 0.939 |  |
| Qwen OpenBookQA GPTQ-W4 | d_acc | -0.48 pp | 6/10 | 0.230 | 0.461 | 1.000 | 0.732 |  |
| Qwen OpenBookQA AWQ-W4 | d_acc | -1.14 pp | 8/10 | 0.016 | 0.047 | 0.188 | 0.102 |  |
| Qwen OpenBookQA NF4 | d_acc | -0.24 pp | 5/10 | 0.633 | 0.633 | 1.000 | 0.939 |  |
| Qwen HellaSwag GPTQ-W4 | d_acc | -1.15 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 |  |
| Qwen HellaSwag AWQ-W4 | d_acc | -0.73 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 |  |
| Qwen HellaSwag NF4 | d_acc | -0.97 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 |  |

### MMLU both models, original draws: 6 draws, 6 cells

Floors: raw 0.031, Holm over this family 0.188, max-T 0.031.

| Cell | Metric | Mean | same-sign draws | raw p | Holm (3 methods, MMLU as reported) | Holm (family) | max-T p | item-level max-T p |
|---|---|---|---|---|---|---|---|---|
| Llama MMLU GPTQ-W4 | flip_excess | +10.04 pp | 6/6 | 0.031 | 0.094 | 0.188 | 0.031 | 0.0001 |
| Llama MMLU AWQ-W4 | flip_excess | +4.83 pp | 6/6 | 0.031 | 0.094 | 0.188 | 0.031 | 0.0001 |
| Llama MMLU NF4 | flip_excess | +4.23 pp | 6/6 | 0.031 | 0.094 | 0.188 | 0.031 | 0.0001 |
| Qwen MMLU GPTQ-W4 | flip_excess | +4.38 pp | 6/6 | 0.031 | 0.094 | 0.188 | 0.031 | 0.0001 |
| Qwen MMLU AWQ-W4 | flip_excess | +3.33 pp | 6/6 | 0.031 | 0.094 | 0.188 | 0.031 | 0.0001 |
| Qwen MMLU NF4 | flip_excess | +3.01 pp | 6/6 | 0.031 | 0.094 | 0.188 | 0.031 | 0.0001 |
| Llama MMLU GPTQ-W4 | d_acc | -3.93 pp | 6/6 | 0.031 | 0.094 | 0.188 | 0.031 |  |
| Llama MMLU AWQ-W4 | d_acc | -2.21 pp | 6/6 | 0.031 | 0.094 | 0.188 | 0.031 |  |
| Llama MMLU NF4 | d_acc | -1.71 pp | 6/6 | 0.031 | 0.094 | 0.188 | 0.031 |  |
| Qwen MMLU GPTQ-W4 | d_acc | -1.10 pp | 6/6 | 0.031 | 0.094 | 0.188 | 0.031 |  |
| Qwen MMLU AWQ-W4 | d_acc | -0.97 pp | 6/6 | 0.031 | 0.094 | 0.188 | 0.031 |  |
| Qwen MMLU NF4 | d_acc | -0.69 pp | 6/6 | 0.031 | 0.094 | 0.188 | 0.031 |  |
| Llama MMLU GPTQ-W4 | d_brier | +0.0528 | 6/6 | 0.031 | 0.094 | 0.188 | 0.031 |  |
| Llama MMLU AWQ-W4 | d_brier | +0.0266 | 6/6 | 0.031 | 0.094 | 0.188 | 0.031 |  |
| Llama MMLU NF4 | d_brier | +0.0178 | 6/6 | 0.031 | 0.094 | 0.188 | 0.031 |  |
| Qwen MMLU GPTQ-W4 | d_brier | +0.0182 | 6/6 | 0.031 | 0.094 | 0.188 | 0.031 |  |
| Qwen MMLU AWQ-W4 | d_brier | +0.0119 | 4/6 | 0.125 | 0.250 | 0.250 | 0.156 |  |
| Qwen MMLU NF4 | d_brier | +0.0039 | 3/6 | 0.625 | 0.625 | 0.625 | 0.625 |  |
| Llama MMLU GPTQ-W4 | d_nll | +0.1079 | 6/6 | 0.031 | 0.094 | 0.188 | 0.031 |  |
| Llama MMLU AWQ-W4 | d_nll | +0.0490 | 6/6 | 0.031 | 0.094 | 0.188 | 0.031 |  |
| Llama MMLU NF4 | d_nll | +0.0285 | 6/6 | 0.031 | 0.094 | 0.188 | 0.031 |  |
| Qwen MMLU GPTQ-W4 | d_nll | +0.0086 | 4/6 | 0.969 | 1.000 | 1.000 | 1.000 |  |
| Qwen MMLU AWQ-W4 | d_nll | -0.0151 | 4/6 | 0.656 | 1.000 | 1.000 | 1.000 |  |
| Qwen MMLU NF4 | d_nll | -0.0741 | 3/6 | 0.250 | 0.750 | 0.750 | 0.594 |  |

### commonsense both models, original draws: 10 draws, 30 cells

Floors: raw 0.0020, Holm over this family 0.059, max-T 0.0020.

| Cell | Metric | Mean | same-sign draws | raw p | Holm (3 methods, MMLU as reported) | Holm (family) | max-T p | item-level max-T p |
|---|---|---|---|---|---|---|---|---|
| Llama ARC-Easy GPTQ-W4 | flip_excess | +0.69 pp | 9/10 | 0.168 | 0.168 | 0.656 | 0.438 | 0.058 |
| Llama ARC-Easy AWQ-W4 | flip_excess | -1.67 pp | 9/10 | 0.0039 | 0.0078 | 0.059 | 0.014 | 0.0001 |
| Llama ARC-Easy NF4 | flip_excess | -2.31 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.012 | 0.0001 |
| Llama BoolQ GPTQ-W4 | flip_excess | -0.54 pp | 8/10 | 0.078 | 0.078 | 0.469 | 0.406 | 0.056 |
| Llama BoolQ AWQ-W4 | flip_excess | -2.11 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.014 | 0.0001 |
| Llama BoolQ NF4 | flip_excess | -2.52 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 | 0.0001 |
| Llama PIQA GPTQ-W4 | flip_excess | -0.10 pp | 6/10 | 0.742 | 0.742 | 1.000 | 0.758 | 0.998 |
| Llama PIQA AWQ-W4 | flip_excess | -1.31 pp | 8/10 | 0.012 | 0.023 | 0.105 | 0.039 | 0.0001 |
| Llama PIQA NF4 | flip_excess | -1.43 pp | 9/10 | 0.0039 | 0.012 | 0.059 | 0.014 | 0.0001 |
| Llama OpenBookQA GPTQ-W4 | flip_excess | -5.18 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0059 | 0.0001 |
| Llama OpenBookQA AWQ-W4 | flip_excess | -7.02 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 | 0.0001 |
| Llama OpenBookQA NF4 | flip_excess | -7.60 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 | 0.0001 |
| Llama HellaSwag GPTQ-W4 | flip_excess | -0.20 pp | 6/10 | 0.559 | 0.559 | 1.000 | 0.758 | 0.312 |
| Llama HellaSwag AWQ-W4 | flip_excess | -1.50 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0059 | 0.0001 |
| Llama HellaSwag NF4 | flip_excess | -1.33 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.025 | 0.0001 |
| Qwen ARC-Easy GPTQ-W4 | flip_excess | -2.64 pp | 7/10 | 0.031 | 0.031 | 0.250 | 0.160 | 0.0001 |
| Qwen ARC-Easy AWQ-W4 | flip_excess | -3.05 pp | 9/10 | 0.0039 | 0.012 | 0.059 | 0.086 | 0.0001 |
| Qwen ARC-Easy NF4 | flip_excess | -3.47 pp | 9/10 | 0.0039 | 0.012 | 0.059 | 0.049 | 0.0001 |
| Qwen BoolQ GPTQ-W4 | flip_excess | +0.30 pp | 8/10 | 0.164 | 0.188 | 0.656 | 0.438 | 0.407 |
| Qwen BoolQ AWQ-W4 | flip_excess | -0.55 pp | 7/10 | 0.033 | 0.100 | 0.250 | 0.160 | 0.0043 |
| Qwen BoolQ NF4 | flip_excess | -0.47 pp | 6/10 | 0.094 | 0.188 | 0.469 | 0.406 | 0.020 |
| Qwen PIQA GPTQ-W4 | flip_excess | -1.77 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 | 0.0001 |
| Qwen PIQA AWQ-W4 | flip_excess | -1.81 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0059 | 0.0001 |
| Qwen PIQA NF4 | flip_excess | -2.74 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 | 0.0001 |
| Qwen OpenBookQA GPTQ-W4 | flip_excess | -9.77 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 | 0.0001 |
| Qwen OpenBookQA AWQ-W4 | flip_excess | -9.91 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 | 0.0001 |
| Qwen OpenBookQA NF4 | flip_excess | -10.49 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 | 0.0001 |
| Qwen HellaSwag GPTQ-W4 | flip_excess | -2.39 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 | 0.0001 |
| Qwen HellaSwag AWQ-W4 | flip_excess | -2.69 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 | 0.0001 |
| Qwen HellaSwag NF4 | flip_excess | -2.83 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 | 0.0001 |
| Llama ARC-Easy GPTQ-W4 | d_acc | -2.22 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.020 |  |
| Llama ARC-Easy AWQ-W4 | d_acc | -1.30 pp | 9/10 | 0.0039 | 0.0078 | 0.070 | 0.020 |  |
| Llama ARC-Easy NF4 | d_acc | -0.79 pp | 9/10 | 0.0059 | 0.0078 | 0.094 | 0.102 |  |
| Llama BoolQ GPTQ-W4 | d_acc | -0.67 pp | 8/10 | 0.014 | 0.027 | 0.178 | 0.143 |  |
| Llama BoolQ AWQ-W4 | d_acc | -1.08 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 |  |
| Llama BoolQ NF4 | d_acc | -0.43 pp | 8/10 | 0.086 | 0.086 | 0.688 | 0.475 |  |
| Llama PIQA GPTQ-W4 | d_acc | -0.88 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 |  |
| Llama PIQA AWQ-W4 | d_acc | -0.14 pp | 6/10 | 0.318 | 0.318 | 1.000 | 0.766 |  |
| Llama PIQA NF4 | d_acc | -0.87 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 |  |
| Llama OpenBookQA GPTQ-W4 | d_acc | -1.76 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.016 |  |
| Llama OpenBookQA AWQ-W4 | d_acc | -0.50 pp | 6/10 | 0.268 | 0.535 | 1.000 | 0.732 |  |
| Llama OpenBookQA NF4 | d_acc | -0.16 pp | 5/10 | 0.768 | 0.768 | 1.000 | 0.939 |  |
| Llama HellaSwag GPTQ-W4 | d_acc | -1.87 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 |  |
| Llama HellaSwag AWQ-W4 | d_acc | -0.68 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 |  |
| Llama HellaSwag NF4 | d_acc | -0.78 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0039 |  |
| Qwen ARC-Easy GPTQ-W4 | d_acc | -0.55 pp | 8/10 | 0.074 | 0.074 | 0.668 | 0.463 |  |
| Qwen ARC-Easy AWQ-W4 | d_acc | -1.12 pp | 9/10 | 0.0039 | 0.012 | 0.070 | 0.027 |  |
| Qwen ARC-Easy NF4 | d_acc | -1.07 pp | 9/10 | 0.033 | 0.066 | 0.365 | 0.297 |  |
| Qwen BoolQ GPTQ-W4 | d_acc | -0.98 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0039 |  |
| Qwen BoolQ AWQ-W4 | d_acc | -0.46 pp | 8/10 | 0.012 | 0.023 | 0.164 | 0.102 |  |
| Qwen BoolQ NF4 | d_acc | -0.34 pp | 8/10 | 0.041 | 0.041 | 0.410 | 0.301 |  |
| Qwen PIQA GPTQ-W4 | d_acc | -0.29 pp | 6/10 | 0.168 | 0.336 | 1.000 | 0.617 |  |
| Qwen PIQA AWQ-W4 | d_acc | -1.21 pp | 8/10 | 0.0078 | 0.023 | 0.117 | 0.027 |  |
| Qwen PIQA NF4 | d_acc | -0.05 pp | 6/10 | 0.793 | 0.793 | 1.000 | 0.939 |  |
| Qwen OpenBookQA GPTQ-W4 | d_acc | -0.48 pp | 6/10 | 0.230 | 0.461 | 1.000 | 0.732 |  |
| Qwen OpenBookQA AWQ-W4 | d_acc | -1.14 pp | 8/10 | 0.016 | 0.047 | 0.188 | 0.102 |  |
| Qwen OpenBookQA NF4 | d_acc | -0.24 pp | 5/10 | 0.633 | 0.633 | 1.000 | 0.939 |  |
| Qwen HellaSwag GPTQ-W4 | d_acc | -1.15 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 |  |
| Qwen HellaSwag AWQ-W4 | d_acc | -0.73 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 |  |
| Qwen HellaSwag NF4 | d_acc | -0.97 pp | 10/10 | 0.0020 | 0.0059 | 0.059 | 0.0020 |  |

## Letter prior and cloze (a2)

RStd = SD of the four per-letter recalls (Zheng et al., ICLR 2024). Debiased = subtract each run's mean log-probability per letter over items, re-pick. Values: mean over the draws in use.

| Model | Run | Predicted A/B/C/D | RStd raw → debiased | Accuracy raw → debiased |
|---|---|---|---|---|
| Llama | base | 19.5 / 29.2 / 26.7 / 24.6 | 0.052 → 0.034 | 66.5 → 66.7 |
| Llama | GPTQ-W4 | 20.3 / 29.3 / 27.2 / 23.3 | 0.050 → 0.036 | 62.9 → 63.1 |
| Llama | AWQ-W4 | 20.7 / 26.6 / 26.9 / 25.8 | 0.046 → 0.028 | 64.2 → 64.2 |
| Llama | NF4 | 20.1 / 26.8 / 29.6 / 23.6 | 0.056 → 0.041 | 64.5 → 64.6 |
| Qwen | base | 21.6 / 25.5 / 26.4 / 26.5 | 0.035 → 0.035 | 71.5 → 71.6 |
| Qwen | GPTQ-W4 | 22.2 / 25.0 / 28.1 / 24.7 | 0.041 → 0.047 | 70.2 → 70.3 |
| Qwen | AWQ-W4 | 22.6 / 25.0 / 26.0 / 26.4 | 0.028 → 0.033 | 70.5 → 70.5 |
| Qwen | NF4 | 22.8 / 24.1 / 26.5 / 26.6 | 0.037 → 0.035 | 70.4 → 70.6 |

| Model | Method | Excess, letters (pp) | Excess, debiased letters (pp) | Share remaining | Δacc raw → debiased (pp) |
|---|---|---|---|---|---|
| Llama | GPTQ-W4 | +0.2 [-0.1, +0.5] | +1.3 [+1.0, +1.6] | 685% [-4348, 5460] | -3.56 → -3.60 |
| Llama | AWQ-W4 | -4.3 [-4.6, -4.0] | -3.5 [-3.8, -3.2] | 81% [76, 85] | -2.26 → -2.44 |
| Llama | NF4 | -5.0 [-5.3, -4.7] | -4.4 [-4.6, -4.1] | 87% [83, 91] | -2.00 → -2.05 |
| Qwen | GPTQ-W4 | -1.1 [-1.3, -0.8] | -1.2 [-1.5, -1.0] | 114% [98, 134] | -1.41 → -1.22 |
| Qwen | AWQ-W4 | -2.5 [-2.7, -2.2] | -2.4 [-2.6, -2.1] | 97% [90, 104] | -1.02 → -1.08 |
| Qwen | NF4 | -2.2 [-2.5, -2.0] | -2.5 [-2.7, -2.2] | 110% [102, 118] | -1.18 → -0.97 |

Cloze vs letters on matched templates (c0/c1 vs t0/t1; one noise pair each, so item CI only):

| Model | Method | Scoring | Cloze: compression / noise flips | Cloze excess (pp) | Letter excess t0/t1 (pp) | Cloze − letter (pp) | Δacc cloze / letter (pp) | Base cloze acc |
|---|---|---|---|---|---|---|---|---|
| Llama | GPTQ-W4 | raw (primary) | 15.5% / 8.4% | +7.1 [+6.5, +7.7] | +8.0 [+7.4, +8.6] | -1.0 [-1.7, -0.1] | -2.26 / -3.91 | 46.3% |
| Llama | AWQ-W4 | raw (primary) | 9.7% / 8.4% | +1.2 [+0.8, +1.8] | +3.8 [+3.3, +4.4] | -2.6 [-3.3, -1.8] | -1.44 / -2.28 | 46.3% |
| Llama | NF4 | raw (primary) | 9.4% / 8.4% | +1.0 [+0.5, +1.5] | +3.4 [+2.8, +4.0] | -2.4 [-3.1, -1.6] | -1.00 / -2.28 | 46.3% |
| Qwen | GPTQ-W4 | raw (primary) | 13.6% / 14.7% | -1.1 [-1.7, -0.5] | +3.0 [+2.5, +3.5] | -4.1 [-4.9, -3.3] | -1.82 / -1.18 | 47.4% |
| Qwen | AWQ-W4 | raw (primary) | 12.3% / 14.7% | -2.4 [-3.0, -1.8] | +1.6 [+1.1, +2.0] | -4.0 [-4.7, -3.2] | -1.28 / -0.87 | 47.4% |
| Qwen | NF4 | raw (primary) | 10.5% / 14.7% | -4.2 [-4.8, -3.7] | +1.7 [+1.2, +2.2] | -5.9 [-6.7, -5.2] | -0.82 / -0.48 | 47.4% |
| Llama | GPTQ-W4 | token-mean | 13.9% / 8.5% | +5.4 [+4.9, +6.0] | +8.0 [+7.4, +8.6] | -2.6 [-3.4, -1.8] | -2.66 / -3.91 | 48.6% |
| Llama | AWQ-W4 | token-mean | 10.2% / 8.5% | +1.7 [+1.2, +2.3] | +3.8 [+3.3, +4.4] | -2.1 [-2.9, -1.3] | -1.39 / -2.28 | 48.6% |
| Llama | NF4 | token-mean | 9.5% / 8.5% | +1.0 [+0.5, +1.5] | +3.4 [+2.8, +4.0] | -2.4 [-3.1, -1.6] | -1.15 / -2.28 | 48.6% |
| Qwen | GPTQ-W4 | token-mean | 11.4% / 12.0% | -0.6 [-1.2, -0.1] | +3.0 [+2.5, +3.5] | -3.7 [-4.4, -3.0] | -0.85 / -1.18 | 50.0% |
| Qwen | AWQ-W4 | token-mean | 10.3% / 12.0% | -1.7 [-2.3, -1.2] | +1.6 [+1.1, +2.0] | -3.3 [-4.0, -2.6] | -1.01 / -0.87 | 50.0% |
| Qwen | NF4 | token-mean | 9.5% / 12.0% | -2.5 [-3.1, -2.0] | +1.7 [+1.2, +2.2] | -4.3 [-4.9, -3.5] | -1.01 / -0.48 | 50.0% |
| Llama | GPTQ-W4 | char-normalized | 13.5% / 8.7% | +4.8 [+4.3, +5.4] | +8.0 [+7.4, +8.6] | -3.2 [-4.0, -2.4] | -2.69 / -3.91 | 48.9% |
| Llama | AWQ-W4 | char-normalized | 9.8% / 8.7% | +1.1 [+0.6, +1.7] | +3.8 [+3.3, +4.4] | -2.7 [-3.5, -1.9] | -1.41 / -2.28 | 48.9% |
| Llama | NF4 | char-normalized | 9.6% / 8.7% | +0.9 [+0.4, +1.4] | +3.4 [+2.8, +4.0] | -2.4 [-3.2, -1.6] | -1.05 / -2.28 | 48.9% |
| Qwen | GPTQ-W4 | char-normalized | 11.2% / 12.4% | -1.2 [-1.8, -0.7] | +3.0 [+2.5, +3.5] | -4.2 [-5.0, -3.5] | -0.93 / -1.18 | 49.9% |
| Qwen | AWQ-W4 | char-normalized | 10.1% / 12.4% | -2.2 [-2.8, -1.7] | +1.6 [+1.1, +2.0] | -3.8 [-4.5, -3.1] | -0.74 / -0.87 | 49.9% |
| Qwen | NF4 | char-normalized | 9.5% / 12.4% | -2.9 [-3.4, -2.3] | +1.7 [+1.2, +2.2] | -4.6 [-5.3, -3.9] | -0.76 / -0.48 | 49.9% |

## Margins (a3)

Margin model: second run's margin for the base's top two ≈ c·(base margin) + b. c < 1 = shrinkage; the residual SD is the size of the random shift.

| Bench. | Model | Change | c [95% CI] | b [95% CI] | residual SD | ÷ prompt-noise residual SD |
|---|---|---|---|---|---|---|
| MMLU | Llama | prompt change | 0.934 [0.931, 0.937] | +0.104 [+0.093, +0.115] | 1.656 | 1.00 |
| MMLU | Llama | GPTQ-W4 | 0.930 [0.926, 0.934] | -0.062 [-0.075, -0.049] | 1.260 | 0.76 |
| MMLU | Llama | AWQ-W4 | 0.890 [0.887, 0.893] | -0.030 [-0.039, -0.022] | 0.860 | 0.52 |
| MMLU | Llama | NF4 | 0.913 [0.910, 0.916] | -0.106 [-0.115, -0.098] | 0.834 | 0.50 |
| MMLU | Qwen | prompt change | 0.934 [0.931, 0.939] | +0.331 [+0.296, +0.364] | 3.248 | 1.00 |
| MMLU | Qwen | GPTQ-W4 | 0.835 [0.832, 0.838] | +0.072 [+0.044, +0.101] | 2.135 | 0.66 |
| MMLU | Qwen | AWQ-W4 | 0.933 [0.930, 0.936] | -0.129 [-0.160, -0.104] | 1.939 | 0.60 |
| MMLU | Qwen | NF4 | 0.843 [0.840, 0.846] | -0.096 [-0.120, -0.073] | 1.829 | 0.56 |
| MMLU cloze | Llama | prompt change | 0.997 [0.996, 0.998] | -0.027 [-0.041, -0.016] | 1.324 | 1.00 |
| MMLU cloze | Llama | GPTQ-W4 | 1.018 [1.010, 1.031] | -0.358 [-0.420, -0.306] | 2.251 | 1.70 |
| MMLU cloze | Llama | AWQ-W4 | 1.009 [1.004, 1.017] | -0.193 [-0.230, -0.160] | 1.598 | 1.21 |
| MMLU cloze | Llama | NF4 | 1.007 [1.001, 1.013] | -0.164 [-0.194, -0.132] | 1.508 | 1.14 |
| MMLU cloze | Qwen | prompt change | 0.982 [0.977, 0.985] | -0.031 [-0.069, +0.010] | 3.028 | 1.00 |
| MMLU cloze | Qwen | GPTQ-W4 | 0.986 [0.980, 0.992] | -0.339 [-0.387, -0.292] | 2.267 | 0.75 |
| MMLU cloze | Qwen | AWQ-W4 | 0.985 [0.980, 0.990] | -0.172 [-0.212, -0.126] | 2.060 | 0.68 |
| MMLU cloze | Qwen | NF4 | 0.997 [0.991, 1.002] | -0.130 [-0.170, -0.085] | 1.946 | 0.64 |
| ARC-Easy | Llama | prompt change | 0.973 [0.968, 0.978] | +0.036 [+0.024, +0.047] | 0.752 | 1.00 |
| ARC-Easy | Llama | GPTQ-W4 | 0.986 [0.972, 1.000] | -0.006 [-0.026, +0.013] | 0.677 | 0.90 |
| ARC-Easy | Llama | AWQ-W4 | 0.943 [0.935, 0.952] | +0.015 [+0.002, +0.026] | 0.480 | 0.64 |
| ARC-Easy | Llama | NF4 | 0.993 [0.985, 1.002] | +0.007 [-0.007, +0.021] | 0.434 | 0.58 |
| ARC-Easy | Qwen | prompt change | 0.937 [0.931, 0.942] | +0.152 [+0.132, +0.171] | 1.596 | 1.00 |
| ARC-Easy | Qwen | GPTQ-W4 | 0.969 [0.961, 0.977] | +0.032 [+0.010, +0.057] | 0.923 | 0.58 |
| ARC-Easy | Qwen | AWQ-W4 | 0.930 [0.923, 0.937] | +0.021 [+0.004, +0.042] | 0.746 | 0.47 |
| ARC-Easy | Qwen | NF4 | 0.965 [0.958, 0.972] | +0.001 [-0.017, +0.020] | 0.743 | 0.47 |
| BoolQ | Llama | prompt change | 0.872 [0.864, 0.879] | +0.323 [+0.291, +0.360] | 1.293 | 1.00 |
| BoolQ | Llama | GPTQ-W4 | 0.868 [0.859, 0.876] | -0.013 [-0.041, +0.019] | 0.965 | 0.75 |
| BoolQ | Llama | AWQ-W4 | 0.948 [0.941, 0.954] | -0.071 [-0.096, -0.045] | 0.753 | 0.58 |
| BoolQ | Llama | NF4 | 0.931 [0.924, 0.938] | -0.034 [-0.057, -0.009] | 0.737 | 0.57 |
| BoolQ | Qwen | prompt change | 0.937 [0.931, 0.943] | +0.659 [+0.535, +0.756] | 3.752 | 1.00 |
| BoolQ | Qwen | GPTQ-W4 | 0.859 [0.851, 0.866] | +0.409 [+0.270, +0.563] | 3.478 | 0.93 |
| BoolQ | Qwen | AWQ-W4 | 0.927 [0.919, 0.933] | +0.189 [+0.038, +0.334] | 3.048 | 0.81 |
| BoolQ | Qwen | NF4 | 0.845 [0.838, 0.852] | +0.298 [+0.185, +0.418] | 2.975 | 0.79 |
| PIQA | Llama | prompt change | 0.957 [0.944, 0.965] | +0.012 [+0.007, +0.019] | 0.230 | 1.00 |
| PIQA | Llama | GPTQ-W4 | 0.980 [0.953, 1.008] | +0.004 [-0.009, +0.018] | 0.184 | 0.80 |
| PIQA | Llama | AWQ-W4 | 0.956 [0.947, 0.966] | +0.001 [-0.005, +0.006] | 0.123 | 0.54 |
| PIQA | Llama | NF4 | 0.972 [0.958, 0.987] | +0.005 [-0.003, +0.013] | 0.123 | 0.53 |
| PIQA | Qwen | prompt change | 0.918 [0.905, 0.931] | +0.030 [+0.018, +0.041] | 0.455 | 1.00 |
| PIQA | Qwen | GPTQ-W4 | 0.937 [0.899, 0.970] | +0.020 [-0.003, +0.050] | 0.299 | 0.66 |
| PIQA | Qwen | AWQ-W4 | 0.944 [0.922, 0.966] | +0.012 [-0.005, +0.029] | 0.296 | 0.65 |
| PIQA | Qwen | NF4 | 0.955 [0.940, 0.971] | +0.004 [-0.008, +0.015] | 0.259 | 0.57 |
| OpenBookQA | Llama | prompt change | 0.919 [0.889, 0.947] | +0.079 [+0.035, +0.133] | 1.080 | 1.00 |
| OpenBookQA | Llama | GPTQ-W4 | 0.988 [0.963, 1.016] | +0.026 [-0.005, +0.056] | 0.646 | 0.60 |
| OpenBookQA | Llama | AWQ-W4 | 0.953 [0.933, 0.976] | +0.036 [+0.007, +0.061] | 0.436 | 0.40 |
| OpenBookQA | Llama | NF4 | 0.978 [0.958, 0.992] | +0.004 [-0.015, +0.029] | 0.419 | 0.39 |
| OpenBookQA | Qwen | prompt change | 0.831 [0.795, 0.869] | +0.175 [+0.100, +0.247] | 1.833 | 1.00 |
| OpenBookQA | Qwen | GPTQ-W4 | 0.912 [0.892, 0.937] | +0.047 [+0.003, +0.085] | 0.856 | 0.47 |
| OpenBookQA | Qwen | AWQ-W4 | 0.932 [0.912, 0.953] | +0.040 [+0.003, +0.078] | 0.760 | 0.41 |
| OpenBookQA | Qwen | NF4 | 0.968 [0.950, 0.985] | -0.003 [-0.036, +0.025] | 0.683 | 0.37 |
| HellaSwag | Llama | prompt change | 0.988 [0.986, 0.989] | +0.005 [+0.004, +0.007] | 0.156 | 1.00 |
| HellaSwag | Llama | GPTQ-W4 | 0.983 [0.979, 0.987] | -0.015 [-0.017, -0.012] | 0.123 | 0.79 |
| HellaSwag | Llama | AWQ-W4 | 0.979 [0.976, 0.982] | -0.002 [-0.005, -0.000] | 0.095 | 0.61 |
| HellaSwag | Llama | NF4 | 0.981 [0.978, 0.984] | -0.005 [-0.008, -0.003] | 0.095 | 0.61 |
| HellaSwag | Qwen | prompt change | 0.977 [0.974, 0.980] | +0.014 [+0.011, +0.017] | 0.238 | 1.00 |
| HellaSwag | Qwen | GPTQ-W4 | 0.966 [0.962, 0.969] | -0.005 [-0.008, -0.002] | 0.129 | 0.54 |
| HellaSwag | Qwen | AWQ-W4 | 0.984 [0.981, 0.987] | -0.002 [-0.005, +0.000] | 0.123 | 0.52 |
| HellaSwag | Qwen | NF4 | 0.979 [0.976, 0.982] | -0.004 [-0.007, -0.002] | 0.115 | 0.48 |

Standardization (Kitagawa split of MMLU − commonsense flip rate; commonsense tasks weighted equally; 'predicted' = commonsense flip-vs-margin curve applied to MMLU's margins):

| Target | Model | Flips | Commonsense set, margin scale | Commonsense | MMLU | MMLU predicted | Composition (pp) [CI] | Conditional (pp) [CI] |
|---|---|---|---|---|---|---|---|---|
| MMLU | Llama | prompt noise | all five commonsense, token margins | 7.9% | 19.9% | 5.5% | -4.8 [-5.1, -4.5] | +16.9 [+16.5, +17.3] |
| MMLU cloze | Llama | prompt noise | all five commonsense, token margins | 7.9% | 8.5% | 11.3% | +3.3 [+3.1, +3.6] | -2.7 [-3.2, -2.1] |
| MMLU | Llama | prompt noise | all five commonsense, raw margins | 8.0% | 19.9% | 19.0% | +11.1 [+10.9, +11.5] | +0.8 [+0.3, +1.2] |
| MMLU cloze | Llama | prompt noise | all five commonsense, raw margins | 8.0% | 8.4% | 11.3% | +2.9 [+2.7, +3.3] | -2.5 [-3.0, -2.1] |
| MMLU | Llama | prompt noise | 4-option only (ARC-E, OBQA, HellaSwag), token margins | 9.3% | 19.9% | 6.4% | -6.0 [-6.3, -5.5] | +16.5 [+16.1, +17.1] |
| MMLU cloze | Llama | prompt noise | 4-option only (ARC-E, OBQA, HellaSwag), token margins | 9.3% | 8.5% | 13.3% | +3.5 [+3.2, +3.8] | -4.4 [-4.9, -3.7] |
| MMLU | Llama | prompt noise | 4-option only (ARC-E, OBQA, HellaSwag), raw margins | 9.8% | 19.9% | 21.2% | +11.2 [+10.6, +11.7] | -1.0 [-1.7, -0.1] |
| MMLU cloze | Llama | prompt noise | 4-option only (ARC-E, OBQA, HellaSwag), raw margins | 9.8% | 8.4% | 13.0% | +2.8 [+2.4, +3.2] | -4.1 [-4.8, -3.3] |
| MMLU | Llama | GPTQ-W4 | all five commonsense, token margins | 6.8% | 18.5% | 4.7% | -4.5 [-4.8, -4.3] | +16.2 [+15.8, +16.6] |
| MMLU cloze | Llama | GPTQ-W4 | all five commonsense, token margins | 6.8% | 13.9% | 10.1% | +4.0 [+3.8, +4.3] | +3.2 [+2.7, +3.6] |
| MMLU | Llama | GPTQ-W4 | all five commonsense, raw margins | 6.9% | 18.5% | 16.9% | +10.3 [+10.0, +10.7] | +1.3 [+0.8, +1.7] |
| MMLU cloze | Llama | GPTQ-W4 | all five commonsense, raw margins | 6.9% | 15.5% | 9.8% | +3.4 [+3.2, +3.8] | +5.2 [+4.7, +5.6] |
| MMLU | Llama | GPTQ-W4 | 4-option only (ARC-E, OBQA, HellaSwag), token margins | 7.8% | 18.5% | 5.2% | -5.5 [-5.9, -5.1] | +16.2 [+15.7, +16.8] |
| MMLU cloze | Llama | GPTQ-W4 | 4-option only (ARC-E, OBQA, HellaSwag), token margins | 7.8% | 13.9% | 11.7% | +4.1 [+3.8, +4.5] | +2.0 [+1.5, +2.5] |
| MMLU | Llama | GPTQ-W4 | 4-option only (ARC-E, OBQA, HellaSwag), raw margins | 8.1% | 18.5% | 18.3% | +10.2 [+9.7, +10.8] | +0.2 [-0.4, +0.9] |
| MMLU cloze | Llama | GPTQ-W4 | 4-option only (ARC-E, OBQA, HellaSwag), raw margins | 8.1% | 15.5% | 10.9% | +3.2 [+2.7, +3.8] | +4.2 [+3.6, +4.7] |
| MMLU | Llama | AWQ-W4 | all five commonsense, token margins | 5.1% | 14.3% | 3.5% | -3.9 [-4.2, -3.7] | +13.1 [+12.7, +13.3] |
| MMLU cloze | Llama | AWQ-W4 | all five commonsense, token margins | 5.1% | 10.2% | 8.0% | +3.3 [+3.1, +3.6] | +1.7 [+1.4, +2.1] |
| MMLU | Llama | AWQ-W4 | all five commonsense, raw margins | 5.4% | 14.3% | 14.4% | +9.0 [+8.7, +9.3] | -0.1 [-0.4, +0.2] |
| MMLU cloze | Llama | AWQ-W4 | all five commonsense, raw margins | 5.4% | 9.7% | 7.9% | +2.7 [+2.5, +3.0] | +1.6 [+1.2, +1.9] |
| MMLU | Llama | AWQ-W4 | 4-option only (ARC-E, OBQA, HellaSwag), token margins | 6.0% | 14.3% | 3.9% | -4.7 [-5.0, -4.2] | +13.0 [+12.7, +13.3] |
| MMLU cloze | Llama | AWQ-W4 | 4-option only (ARC-E, OBQA, HellaSwag), token margins | 6.0% | 10.2% | 9.4% | +3.5 [+3.3, +3.8] | +0.7 [+0.3, +1.3] |
| MMLU | Llama | AWQ-W4 | 4-option only (ARC-E, OBQA, HellaSwag), raw margins | 6.4% | 14.3% | 15.7% | +8.9 [+8.4, +9.5] | -1.1 [-1.6, -0.6] |
| MMLU cloze | Llama | AWQ-W4 | 4-option only (ARC-E, OBQA, HellaSwag), raw margins | 6.4% | 9.7% | 8.8% | +2.5 [+2.1, +2.9] | +0.8 [+0.3, +1.3] |
| MMLU | Llama | NF4 | all five commonsense, token margins | 4.8% | 13.6% | 3.2% | -3.8 [-4.1, -3.5] | +12.5 [+12.2, +12.8] |
| MMLU cloze | Llama | NF4 | all five commonsense, token margins | 4.8% | 9.5% | 7.6% | +3.2 [+3.0, +3.4] | +1.5 [+1.1, +1.9] |
| MMLU | Llama | NF4 | all five commonsense, raw margins | 4.8% | 13.6% | 13.2% | +8.5 [+8.2, +8.8] | +0.2 [-0.1, +0.6] |
| MMLU cloze | Llama | NF4 | all five commonsense, raw margins | 4.8% | 9.4% | 7.2% | +2.6 [+2.3, +2.9] | +2.0 [+1.6, +2.4] |
| MMLU | Llama | NF4 | 4-option only (ARC-E, OBQA, HellaSwag), token margins | 5.6% | 13.6% | 3.7% | -4.4 [-4.8, -4.0] | +12.4 [+12.0, +12.8] |
| MMLU cloze | Llama | NF4 | 4-option only (ARC-E, OBQA, HellaSwag), token margins | 5.6% | 9.5% | 8.9% | +3.4 [+3.1, +3.7] | +0.6 [+0.1, +0.9] |
| MMLU | Llama | NF4 | 4-option only (ARC-E, OBQA, HellaSwag), raw margins | 5.8% | 13.6% | 14.3% | +8.4 [+7.9, +8.8] | -0.6 [-1.0, -0.1] |
| MMLU cloze | Llama | NF4 | 4-option only (ARC-E, OBQA, HellaSwag), raw margins | 5.8% | 9.4% | 7.9% | +2.3 [+2.0, +2.8] | +1.3 [+0.9, +1.8] |
| MMLU | Qwen | prompt noise | all five commonsense, token margins | 9.7% | 14.5% | 4.7% | -11.0 [-11.4, -10.7] | +15.9 [+15.4, +16.4] |
| MMLU cloze | Qwen | prompt noise | all five commonsense, token margins | 9.7% | 12.0% | 14.1% | +4.5 [+4.2, +4.8] | -2.1 [-2.9, -1.5] |
| MMLU | Qwen | prompt noise | all five commonsense, raw margins | 10.0% | 14.5% | 14.0% | +4.1 [+3.8, +4.4] | +0.4 [+0.1, +0.9] |
| MMLU cloze | Qwen | prompt noise | all five commonsense, raw margins | 10.0% | 14.7% | 17.5% | +7.1 [+6.8, +7.5] | -2.4 [-2.9, -1.7] |
| MMLU | Qwen | prompt noise | 4-option only (ARC-E, OBQA, HellaSwag), token margins | 12.2% | 14.5% | 4.4% | -14.9 [-15.3, -14.4] | +17.2 [+16.6, +17.7] |
| MMLU cloze | Qwen | prompt noise | 4-option only (ARC-E, OBQA, HellaSwag), token margins | 12.2% | 12.0% | 16.6% | +4.2 [+3.9, +4.5] | -4.4 [-5.1, -3.7] |
| MMLU | Qwen | prompt noise | 4-option only (ARC-E, OBQA, HellaSwag), raw margins | 12.8% | 14.5% | 14.3% | +1.5 [+1.0, +1.9] | +0.3 [-0.4, +0.9] |
| MMLU cloze | Qwen | prompt noise | 4-option only (ARC-E, OBQA, HellaSwag), raw margins | 12.8% | 14.7% | 17.8% | +4.8 [+4.3, +5.3] | -2.9 [-3.6, -2.1] |
| MMLU | Qwen | GPTQ-W4 | all five commonsense, token margins | 6.4% | 12.1% | 3.1% | -10.3 [-10.6, -10.0] | +16.0 [+15.6, +16.4] |
| MMLU cloze | Qwen | GPTQ-W4 | all five commonsense, token margins | 6.4% | 11.4% | 9.8% | +4.0 [+3.7, +4.3] | +1.0 [+0.6, +1.4] |
| MMLU | Qwen | GPTQ-W4 | all five commonsense, raw margins | 7.0% | 12.1% | 9.6% | +3.0 [+2.7, +3.3] | +2.1 [+1.7, +2.4] |
| MMLU cloze | Qwen | GPTQ-W4 | all five commonsense, raw margins | 7.0% | 13.6% | 12.7% | +6.0 [+5.7, +6.4] | +0.6 [+0.2, +1.1] |
| MMLU | Qwen | GPTQ-W4 | 4-option only (ARC-E, OBQA, HellaSwag), token margins | 7.3% | 12.1% | 1.8% | -13.6 [-14.0, -13.2] | +18.3 [+17.9, +18.8] |
| MMLU cloze | Qwen | GPTQ-W4 | 4-option only (ARC-E, OBQA, HellaSwag), token margins | 7.3% | 11.4% | 11.0% | +3.9 [+3.6, +4.2] | +0.2 [-0.3, +0.7] |
| MMLU | Qwen | GPTQ-W4 | 4-option only (ARC-E, OBQA, HellaSwag), raw margins | 8.3% | 12.1% | 8.8% | +0.7 [+0.3, +1.1] | +3.1 [+2.7, +3.5] |
| MMLU cloze | Qwen | GPTQ-W4 | 4-option only (ARC-E, OBQA, HellaSwag), raw margins | 8.3% | 13.6% | 12.0% | +4.0 [+3.6, +4.5] | +1.3 [+0.8, +1.9] |
| MMLU | Qwen | AWQ-W4 | all five commonsense, token margins | 6.1% | 10.5% | 2.4% | -10.2 [-10.5, -9.9] | +14.7 [+14.3, +15.0] |
| MMLU cloze | Qwen | AWQ-W4 | all five commonsense, token margins | 6.1% | 10.3% | 9.5% | +3.8 [+3.6, +4.1] | +0.4 [+0.1, +0.8] |
| MMLU | Qwen | AWQ-W4 | all five commonsense, raw margins | 6.1% | 10.5% | 8.4% | +2.6 [+2.3, +2.9] | +1.8 [+1.5, +2.2] |
| MMLU cloze | Qwen | AWQ-W4 | all five commonsense, raw margins | 6.1% | 12.3% | 11.3% | +5.5 [+5.2, +5.8] | +0.7 [+0.3, +1.1] |
| MMLU | Qwen | AWQ-W4 | 4-option only (ARC-E, OBQA, HellaSwag), token margins | 7.0% | 10.5% | 1.7% | -13.0 [-13.4, -12.6] | +16.5 [+16.1, +17.0] |
| MMLU cloze | Qwen | AWQ-W4 | 4-option only (ARC-E, OBQA, HellaSwag), token margins | 7.0% | 10.3% | 10.7% | +3.8 [+3.5, +4.0] | -0.5 [-0.9, +0.0] |
| MMLU | Qwen | AWQ-W4 | 4-option only (ARC-E, OBQA, HellaSwag), raw margins | 7.1% | 10.5% | 7.5% | +0.5 [+0.2, +0.9] | +2.8 [+2.4, +3.2] |
| MMLU cloze | Qwen | AWQ-W4 | 4-option only (ARC-E, OBQA, HellaSwag), raw margins | 7.1% | 12.3% | 10.5% | +3.6 [+3.2, +4.1] | +1.5 [+1.0, +2.1] |
| MMLU | Qwen | NF4 | all five commonsense, token margins | 5.7% | 10.9% | 2.3% | -10.3 [-10.7, -10.1] | +15.6 [+15.2, +15.9] |
| MMLU cloze | Qwen | NF4 | all five commonsense, token margins | 5.7% | 9.5% | 8.9% | +3.6 [+3.3, +3.9] | +0.2 [-0.2, +0.7] |
| MMLU | Qwen | NF4 | all five commonsense, raw margins | 5.6% | 10.9% | 7.6% | +2.5 [+2.3, +2.8] | +2.8 [+2.5, +3.1] |
| MMLU cloze | Qwen | NF4 | all five commonsense, raw margins | 5.6% | 10.5% | 10.3% | +4.9 [+4.6, +5.1] | +0.1 [-0.3, +0.4] |
| MMLU | Qwen | NF4 | 4-option only (ARC-E, OBQA, HellaSwag), token margins | 6.6% | 10.9% | 1.6% | -13.2 [-13.7, -12.8] | +17.5 [+17.1, +18.0] |
| MMLU cloze | Qwen | NF4 | 4-option only (ARC-E, OBQA, HellaSwag), token margins | 6.6% | 9.5% | 10.3% | +3.6 [+3.4, +3.9] | -0.8 [-1.2, -0.3] |
| MMLU | Qwen | NF4 | 4-option only (ARC-E, OBQA, HellaSwag), raw margins | 6.5% | 10.9% | 6.8% | +0.5 [+0.2, +0.9] | +3.9 [+3.5, +4.3] |
| MMLU cloze | Qwen | NF4 | 4-option only (ARC-E, OBQA, HellaSwag), raw margins | 6.5% | 10.5% | 9.6% | +3.2 [+2.8, +3.6] | +0.8 [+0.4, +1.2] |

## Same items? (a6)

Fragile = base prediction differs between any two draws (includes 0-shot vs few-shot). Null: compression labels shuffled within margin deciles (10,000 shuffles).

| Bench. | Model | Method | fragile | compression-flipped | flipped items that are fragile | Jaccard (null [95%]) | Odds ratio (null [95%]) |
|---|---|---|---|---|---|---|---|
| ARC-Easy | Llama | GPTQ-W4 | 28% | 34% | 70% | 0.63 (0.30 [0.28, 0.32]) | 36 (2.7 [2.4, 3.2]) |
| ARC-Easy | Llama | AWQ-W4 | 28% | 28% | 79% | 0.65 (0.29 [0.28, 0.31]) | 43 (3.1 [2.7, 3.6]) |
| ARC-Easy | Llama | NF4 | 28% | 26% | 80% | 0.63 (0.28 [0.26, 0.30]) | 38 (3.0 [2.6, 3.5]) |
| BoolQ | Llama | GPTQ-W4 | 21% | 27% | 69% | 0.64 (0.50 [0.48, 0.52]) | 67 (19.6 [17.0, 22.7]) |
| BoolQ | Llama | AWQ-W4 | 21% | 22% | 76% | 0.64 (0.49 [0.47, 0.51]) | 54 (18.1 [15.8, 20.9]) |
| BoolQ | Llama | NF4 | 21% | 21% | 77% | 0.63 (0.48 [0.46, 0.50]) | 52 (17.7 [15.5, 20.4]) |
| PIQA | Llama | GPTQ-W4 | 15% | 18% | 74% | 0.68 (0.18 [0.15, 0.21]) | 133 (2.7 [2.1, 3.5]) |
| PIQA | Llama | AWQ-W4 | 15% | 15% | 76% | 0.62 (0.17 [0.14, 0.19]) | 73 (2.7 [2.0, 3.5]) |
| PIQA | Llama | NF4 | 15% | 15% | 77% | 0.63 (0.17 [0.14, 0.20]) | 82 (2.8 [2.1, 3.6]) |
| OpenBookQA | Llama | GPTQ-W4 | 42% | 44% | 83% | 0.75 (0.44 [0.40, 0.48]) | 48 (3.8 [2.9, 5.2]) |
| OpenBookQA | Llama | AWQ-W4 | 42% | 39% | 88% | 0.73 (0.40 [0.36, 0.44]) | 49 (3.3 [2.5, 4.5]) |
| OpenBookQA | Llama | NF4 | 42% | 39% | 84% | 0.69 (0.43 [0.39, 0.47]) | 33 (4.1 [3.0, 5.3]) |
| HellaSwag | Llama | GPTQ-W4 | 15% | 18% | 73% | 0.66 (0.41 [0.40, 0.43]) | 107 (16.3 [14.9, 17.8]) |
| HellaSwag | Llama | AWQ-W4 | 15% | 16% | 77% | 0.63 (0.40 [0.39, 0.41]) | 82 (15.6 [14.3, 17.1]) |
| HellaSwag | Llama | NF4 | 15% | 15% | 79% | 0.65 (0.40 [0.39, 0.42]) | 94 (16.3 [14.9, 17.8]) |
| MMLU | Llama | GPTQ-W4 | 55% | 61% | 83% | 0.77 (0.69 [0.68, 0.69]) | 37 (13.9 [13.2, 14.6]) |
| MMLU | Llama | AWQ-W4 | 55% | 57% | 84% | 0.74 (0.67 [0.67, 0.68]) | 25 (12.4 [11.8, 13.1]) |
| MMLU | Llama | NF4 | 55% | 54% | 86% | 0.75 (0.67 [0.67, 0.68]) | 27 (13.1 [12.4, 13.8]) |
| MMLU cloze | Llama | GPTQ-W4 | 8% | 23% | 28% | 0.26 (0.17 [0.16, 0.18]) | 15 (4.7 [4.3, 5.2]) |
| MMLU cloze | Llama | AWQ-W4 | 8% | 15% | 37% | 0.31 (0.19 [0.18, 0.21]) | 17 (5.9 [5.3, 6.6]) |
| MMLU cloze | Llama | NF4 | 8% | 15% | 38% | 0.32 (0.19 [0.18, 0.21]) | 18 (6.0 [5.4, 6.7]) |
| ARC-Easy | Qwen | GPTQ-W4 | 31% | 33% | 81% | 0.71 (0.34 [0.32, 0.36]) | 55 (3.3 [2.8, 3.8]) |
| ARC-Easy | Qwen | AWQ-W4 | 31% | 32% | 79% | 0.66 (0.33 [0.32, 0.35]) | 36 (3.3 [2.9, 3.9]) |
| ARC-Easy | Qwen | NF4 | 31% | 31% | 78% | 0.64 (0.33 [0.31, 0.35]) | 31 (3.3 [2.9, 3.8]) |
| BoolQ | Qwen | GPTQ-W4 | 14% | 18% | 66% | 0.60 (0.39 [0.37, 0.41]) | 83 (15.5 [13.4, 18.3]) |
| BoolQ | Qwen | AWQ-W4 | 14% | 15% | 72% | 0.62 (0.40 [0.37, 0.42]) | 87 (17.2 [14.5, 20.1]) |
| BoolQ | Qwen | NF4 | 14% | 16% | 70% | 0.62 (0.40 [0.38, 0.42]) | 89 (16.7 [14.4, 19.8]) |
| PIQA | Qwen | GPTQ-W4 | 23% | 25% | 79% | 0.71 (0.23 [0.20, 0.25]) | 87 (2.3 [1.9, 2.8]) |
| PIQA | Qwen | AWQ-W4 | 23% | 26% | 80% | 0.73 (0.23 [0.20, 0.25]) | 122 (2.3 [1.8, 2.8]) |
| PIQA | Qwen | NF4 | 23% | 24% | 83% | 0.73 (0.22 [0.20, 0.25]) | 105 (2.3 [1.9, 2.9]) |
| OpenBookQA | Qwen | GPTQ-W4 | 54% | 53% | 86% | 0.75 (0.49 [0.45, 0.53]) | 30 (3.1 [2.3, 4.1]) |
| OpenBookQA | Qwen | AWQ-W4 | 54% | 51% | 85% | 0.70 (0.49 [0.45, 0.52]) | 20 (3.1 [2.3, 4.3]) |
| OpenBookQA | Qwen | NF4 | 54% | 49% | 87% | 0.70 (0.47 [0.44, 0.51]) | 23 (3.0 [2.3, 4.2]) |
| HellaSwag | Qwen | GPTQ-W4 | 19% | 19% | 80% | 0.64 (0.41 [0.39, 0.42]) | 67 (12.3 [11.3, 13.4]) |
| HellaSwag | Qwen | AWQ-W4 | 19% | 18% | 81% | 0.65 (0.40 [0.39, 0.41]) | 71 (12.3 [11.3, 13.3]) |
| HellaSwag | Qwen | NF4 | 19% | 18% | 78% | 0.60 (0.40 [0.39, 0.41]) | 51 (12.2 [11.2, 13.3]) |
| MMLU | Qwen | GPTQ-W4 | 43% | 48% | 79% | 0.71 (0.59 [0.59, 0.60]) | 33 (11.1 [10.5, 11.7]) |
| MMLU | Qwen | AWQ-W4 | 43% | 44% | 85% | 0.75 (0.59 [0.59, 0.60]) | 48 (11.8 [11.2, 12.4]) |
| MMLU | Qwen | NF4 | 43% | 48% | 77% | 0.68 (0.58 [0.57, 0.58]) | 24 (9.5 [9.1, 10.0]) |
| MMLU cloze | Qwen | GPTQ-W4 | 15% | 21% | 47% | 0.39 (0.25 [0.24, 0.26]) | 14 (4.7 [4.3, 5.1]) |
| MMLU cloze | Qwen | AWQ-W4 | 15% | 20% | 49% | 0.40 (0.25 [0.23, 0.26]) | 15 (4.7 [4.4, 5.2]) |
| MMLU cloze | Qwen | NF4 | 15% | 17% | 50% | 0.37 (0.23 [0.22, 0.24]) | 13 (4.5 [4.1, 4.9]) |

## KL, total variation, drops and leapfrogs (a7)

Nikolić et al. (arXiv:2606.19558): volume = drops + leapfrogs, f = leapfrogs / volume (f < 0.5 = net damage). Noise pairs have no direction; f for noise uses one fixed random orientation, so ≈ 0.5 is partly by construction, and the per-pair range shows how far a single prompt switch strays. KL is symmetrized.

| Bench. | Model | Method | volume comp. / noise | f compression [CI] | f noise (range over pairs) | f comp. − noise [CI] | KL comp. / noise | TVD comp. / noise | TVD excess [CI] |
|---|---|---|---|---|---|---|---|---|---|
| MMLU | Llama | GPTQ-W4 | 13.5% / 14.4% | 0.371 [0.360, 0.382] | 0.536 (0.33–0.72) | -0.165 [-0.177, -0.152] | 0.135 / 0.161 | 0.141 / 0.140 | +0.001 [-0.001, +0.002] |
| MMLU | Llama | AWQ-W4 | 10.2% / 14.4% | 0.389 [0.377, 0.402] | 0.536 (0.33–0.72) | -0.147 [-0.159, -0.134] | 0.070 / 0.161 | 0.103 / 0.140 | -0.037 [-0.038, -0.036] |
| MMLU | Llama | NF4 | 9.6% / 14.4% | 0.398 [0.386, 0.410] | 0.536 (0.33–0.72) | -0.138 [-0.151, -0.125] | 0.063 / 0.161 | 0.098 / 0.140 | -0.042 [-0.043, -0.041] |
| MMLU | Qwen | GPTQ-W4 | 8.9% / 10.7% | 0.419 [0.406, 0.432] | 0.502 (0.33–0.68) | -0.082 [-0.096, -0.068] | 0.209 / 0.321 | 0.111 / 0.124 | -0.012 [-0.014, -0.011] |
| MMLU | Qwen | AWQ-W4 | 7.7% / 10.7% | 0.433 [0.418, 0.446] | 0.502 (0.33–0.68) | -0.069 [-0.084, -0.054] | 0.164 / 0.321 | 0.098 / 0.124 | -0.026 [-0.027, -0.024] |
| MMLU | Qwen | NF4 | 8.0% / 10.7% | 0.424 [0.411, 0.437] | 0.502 (0.33–0.68) | -0.078 [-0.091, -0.064] | 0.165 / 0.321 | 0.100 / 0.124 | -0.024 [-0.025, -0.022] |
| MMLU cloze | Llama | GPTQ-W4 | 9.2% / 5.4% | 0.377 [0.355, 0.399] | 0.497 (0.50–0.50) | -0.121 [-0.163, -0.078] | 0.201 / 0.071 | 0.138 / 0.078 | +0.060 [+0.057, +0.063] |
| MMLU cloze | Llama | AWQ-W4 | 6.1% / 5.4% | 0.382 [0.355, 0.408] | 0.497 (0.50–0.50) | -0.116 [-0.160, -0.072] | 0.095 / 0.071 | 0.091 / 0.078 | +0.013 [+0.011, +0.016] |
| MMLU cloze | Llama | NF4 | 5.8% / 5.4% | 0.414 [0.386, 0.442] | 0.497 (0.50–0.50) | -0.083 [-0.130, -0.037] | 0.083 / 0.071 | 0.086 / 0.078 | +0.008 [+0.006, +0.010] |
| MMLU cloze | Qwen | GPTQ-W4 | 8.5% / 9.4% | 0.393 [0.371, 0.415] | 0.563 (0.56–0.56) | -0.170 [-0.205, -0.134] | 0.188 / 0.259 | 0.121 / 0.136 | -0.015 [-0.018, -0.012] |
| MMLU cloze | Qwen | AWQ-W4 | 7.4% / 9.4% | 0.414 [0.391, 0.437] | 0.563 (0.56–0.56) | -0.149 [-0.188, -0.110] | 0.170 / 0.259 | 0.110 / 0.136 | -0.026 [-0.029, -0.023] |
| MMLU cloze | Qwen | NF4 | 6.4% / 9.4% | 0.436 [0.410, 0.462] | 0.563 (0.56–0.56) | -0.127 [-0.164, -0.089] | 0.122 / 0.259 | 0.095 / 0.136 | -0.041 [-0.044, -0.038] |
| ARC-Easy | Llama | GPTQ-W4 | 7.1% / 6.5% | 0.344 [0.309, 0.381] | 0.442 (0.20–0.75) | -0.098 [-0.135, -0.060] | 0.032 / 0.036 | 0.067 / 0.066 | +0.001 [-0.001, +0.002] |
| ARC-Easy | Llama | AWQ-W4 | 4.9% / 6.5% | 0.369 [0.327, 0.412] | 0.442 (0.20–0.75) | -0.074 [-0.117, -0.028] | 0.017 / 0.036 | 0.050 / 0.066 | -0.017 [-0.018, -0.015] |
| ARC-Easy | Llama | NF4 | 4.5% / 6.5% | 0.411 [0.368, 0.455] | 0.442 (0.20–0.75) | -0.031 [-0.078, +0.016] | 0.013 / 0.036 | 0.044 / 0.066 | -0.022 [-0.023, -0.020] |
| ARC-Easy | Qwen | GPTQ-W4 | 5.9% / 8.4% | 0.453 [0.414, 0.492] | 0.523 (0.20–0.83) | -0.070 [-0.112, -0.027] | 0.039 / 0.097 | 0.067 / 0.098 | -0.031 [-0.033, -0.028] |
| ARC-Easy | Qwen | AWQ-W4 | 5.6% / 8.4% | 0.400 [0.363, 0.438] | 0.523 (0.20–0.83) | -0.123 [-0.163, -0.082] | 0.031 / 0.097 | 0.060 / 0.098 | -0.038 [-0.040, -0.035] |
| ARC-Easy | Qwen | NF4 | 5.2% / 8.4% | 0.396 [0.359, 0.435] | 0.523 (0.20–0.83) | -0.126 [-0.167, -0.086] | 0.027 / 0.097 | 0.057 / 0.098 | -0.041 [-0.043, -0.039] |
| BoolQ | Llama | GPTQ-W4 | 6.1% / 6.7% | 0.446 [0.411, 0.481] | 0.494 (0.28–0.65) | -0.048 [-0.083, -0.012] | 0.044 / 0.060 | 0.065 / 0.072 | -0.007 [-0.009, -0.005] |
| BoolQ | Llama | AWQ-W4 | 4.6% / 6.7% | 0.382 [0.345, 0.419] | 0.494 (0.28–0.65) | -0.112 [-0.151, -0.073] | 0.026 / 0.060 | 0.049 / 0.072 | -0.023 [-0.025, -0.022] |
| BoolQ | Llama | NF4 | 4.2% / 6.7% | 0.448 [0.408, 0.490] | 0.494 (0.28–0.65) | -0.046 [-0.087, -0.003] | 0.023 / 0.060 | 0.045 / 0.072 | -0.027 [-0.029, -0.025] |
| BoolQ | Qwen | GPTQ-W4 | 4.3% / 4.0% | 0.385 [0.342, 0.430] | 0.496 (0.31–0.68) | -0.111 [-0.156, -0.065] | 0.144 / 0.131 | 0.043 / 0.041 | +0.003 [-0.000, +0.005] |
| BoolQ | Qwen | AWQ-W4 | 3.4% / 4.0% | 0.433 [0.385, 0.483] | 0.496 (0.31–0.68) | -0.063 [-0.114, -0.010] | 0.100 / 0.131 | 0.036 / 0.041 | -0.005 [-0.007, -0.002] |
| BoolQ | Qwen | NF4 | 3.5% / 4.0% | 0.451 [0.404, 0.498] | 0.496 (0.31–0.68) | -0.045 [-0.093, +0.005] | 0.096 / 0.131 | 0.036 / 0.041 | -0.004 [-0.007, -0.002] |
| PIQA | Llama | GPTQ-W4 | 4.5% / 4.6% | 0.403 [0.349, 0.460] | 0.509 (0.37–0.62) | -0.106 [-0.163, -0.046] | 0.003 / 0.004 | 0.023 / 0.024 | -0.001 [-0.002, -0.000] |
| PIQA | Llama | AWQ-W4 | 3.3% / 4.6% | 0.478 [0.415, 0.543] | 0.509 (0.37–0.62) | -0.030 [-0.097, +0.036] | 0.002 / 0.004 | 0.017 / 0.024 | -0.007 [-0.008, -0.007] |
| PIQA | Llama | NF4 | 3.2% / 4.6% | 0.364 [0.304, 0.429] | 0.509 (0.37–0.62) | -0.145 [-0.208, -0.077] | 0.001 / 0.004 | 0.016 / 0.024 | -0.008 [-0.009, -0.008] |
| PIQA | Qwen | GPTQ-W4 | 5.9% / 7.6% | 0.475 [0.429, 0.523] | 0.499 (0.39–0.57) | -0.024 [-0.071, +0.025] | 0.007 / 0.015 | 0.033 / 0.046 | -0.013 [-0.014, -0.012] |
| PIQA | Qwen | AWQ-W4 | 5.8% / 7.6% | 0.396 [0.352, 0.440] | 0.499 (0.39–0.57) | -0.103 [-0.151, -0.055] | 0.007 / 0.015 | 0.032 / 0.046 | -0.014 [-0.015, -0.013] |
| PIQA | Qwen | NF4 | 4.9% / 7.6% | 0.494 [0.446, 0.544] | 0.499 (0.39–0.57) | -0.004 [-0.056, +0.048] | 0.005 / 0.015 | 0.028 / 0.046 | -0.018 [-0.019, -0.016] |
| OpenBookQA | Llama | GPTQ-W4 | 6.8% / 10.3% | 0.370 [0.297, 0.447] | 0.498 (0.21–0.79) | -0.128 [-0.210, -0.042] | 0.033 / 0.084 | 0.074 / 0.111 | -0.037 [-0.042, -0.032] |
| OpenBookQA | Llama | AWQ-W4 | 5.5% / 10.3% | 0.454 [0.372, 0.537] | 0.498 (0.21–0.79) | -0.044 [-0.129, +0.041] | 0.016 / 0.084 | 0.053 / 0.111 | -0.058 [-0.063, -0.053] |
| OpenBookQA | Llama | NF4 | 5.0% / 10.3% | 0.484 [0.399, 0.569] | 0.498 (0.21–0.79) | -0.014 [-0.099, +0.071] | 0.016 / 0.084 | 0.052 / 0.111 | -0.059 [-0.064, -0.055] |
| OpenBookQA | Qwen | GPTQ-W4 | 6.9% / 13.7% | 0.465 [0.396, 0.535] | 0.520 (0.26–0.81) | -0.055 [-0.130, +0.021] | 0.053 / 0.212 | 0.087 / 0.166 | -0.079 [-0.086, -0.072] |
| OpenBookQA | Qwen | AWQ-W4 | 6.7% / 13.7% | 0.415 [0.344, 0.491] | 0.520 (0.26–0.81) | -0.105 [-0.178, -0.028] | 0.044 / 0.212 | 0.079 / 0.166 | -0.087 [-0.094, -0.080] |
| OpenBookQA | Qwen | NF4 | 6.5% / 13.7% | 0.481 [0.412, 0.553] | 0.520 (0.26–0.81) | -0.039 [-0.116, +0.039] | 0.035 / 0.212 | 0.070 / 0.166 | -0.096 [-0.103, -0.089] |
| HellaSwag | Llama | GPTQ-W4 | 4.1% / 4.3% | 0.275 [0.251, 0.300] | 0.515 (0.30–0.67) | -0.240 [-0.266, -0.213] | 0.003 / 0.004 | 0.026 / 0.029 | -0.003 [-0.003, -0.002] |
| HellaSwag | Llama | AWQ-W4 | 3.0% / 4.3% | 0.386 [0.357, 0.416] | 0.515 (0.30–0.67) | -0.128 [-0.159, -0.097] | 0.002 / 0.004 | 0.020 / 0.029 | -0.008 [-0.009, -0.008] |
| HellaSwag | Llama | NF4 | 3.2% / 4.3% | 0.377 [0.347, 0.407] | 0.515 (0.30–0.67) | -0.138 [-0.169, -0.106] | 0.002 / 0.004 | 0.020 / 0.029 | -0.009 [-0.009, -0.008] |
| HellaSwag | Qwen | GPTQ-W4 | 3.5% / 5.5% | 0.338 [0.312, 0.364] | 0.505 (0.38–0.62) | -0.167 [-0.194, -0.140] | 0.003 / 0.009 | 0.026 / 0.043 | -0.016 [-0.017, -0.016] |
| HellaSwag | Qwen | AWQ-W4 | 3.3% / 5.5% | 0.387 [0.361, 0.414] | 0.505 (0.38–0.62) | -0.118 [-0.146, -0.090] | 0.003 / 0.009 | 0.024 / 0.043 | -0.018 [-0.019, -0.018] |
| HellaSwag | Qwen | NF4 | 3.2% / 5.5% | 0.347 [0.321, 0.372] | 0.505 (0.38–0.62) | -0.159 [-0.185, -0.132] | 0.002 / 0.009 | 0.023 / 0.043 | -0.019 [-0.020, -0.019] |

## Calibration (a8)

Smooth ECE = relplot (Błasiok & Nakkiran); debiased ECE = the study's equal-mass debiased L2. Murphy terms: top-label Brier, 15 equal-mass bins. Reliability diagrams: `figures/reliability_<model>_<benchmark>.png`. ΔsmECE CI is at the default prompt; ΔBrier / ΔNLL are means over draws (crossed CI).

| Bench. | Model | Run | smECE | debiased ECE | Reliability / resolution / uncertainty | ΔsmECE t0 [CI] | ΔBrier [crossed CI] (MDE bound / design) | ΔNLL [crossed CI] (MDE bound / design) |
|---|---|---|---|---|---|---|---|---|
| MMLU | Llama | base | 0.076 | 0.087 | 0.0085 / 0.0557 / 0.2229 |  | |  |
| MMLU | Llama | GPTQ-W4 | 0.099 | 0.109 | 0.0125 / 0.0548 / 0.2332 | +0.0422 [+0.0366, +0.0482] | +0.0467 [+0.0406, +0.0529] (0.0072 / 0.0089) | +0.0967 [+0.0808, +0.1119] (0.0148 / 0.0222) |
| MMLU | Llama | AWQ-W4 | 0.078 | 0.090 | 0.0090 / 0.0552 / 0.2295 | +0.0026 [-0.0016, +0.0078] | +0.0255 [+0.0216, +0.0297] (0.0053 / 0.0058) | +0.0412 [+0.0310, +0.0512] (0.0105 / 0.0145) |
| MMLU | Llama | NF4 | 0.069 | 0.077 | 0.0066 / 0.0562 / 0.2288 | -0.0046 [-0.0092, +0.0004] | +0.0187 [+0.0144, +0.0228] (0.0050 / 0.0059) | +0.0293 [+0.0156, +0.0414] (0.0100 / 0.0183) |
| MMLU | Qwen | base | 0.229 | 0.240 | 0.0584 / 0.0450 / 0.2030 |  | |  |
| MMLU | Qwen | GPTQ-W4 | 0.226 | 0.239 | 0.0579 / 0.0417 / 0.2088 | -0.0052 [-0.0109, +0.0006] | +0.0200 [+0.0141, +0.0256] (0.0092 / 0.0083) | +0.0165 [-0.0147, +0.0458] (0.0276 / 0.0434) |
| MMLU | Qwen | AWQ-W4 | 0.226 | 0.239 | 0.0577 / 0.0452 / 0.2075 | -0.0229 [-0.0284, -0.0176] | +0.0116 [+0.0071, +0.0160] (0.0083 / 0.0064) | -0.0213 [-0.0475, +0.0039] (0.0245 / 0.0372) |
| MMLU | Qwen | NF4 | 0.216 | 0.232 | 0.0541 / 0.0437 / 0.2075 | -0.0281 [-0.0337, -0.0228] | +0.0098 [+0.0016, +0.0211] (0.0083 / 0.0144) | -0.0786 [-0.1186, -0.0318] (0.0249 / 0.0631) |
| MMLU cloze | Llama | base | 0.392 | 0.415 | 0.1726 / 0.0091 / 0.2486 |  | |  |
| MMLU cloze | Llama | GPTQ-W4 | 0.398 | 0.424 | 0.1800 / 0.0079 / 0.2464 | +0.0042 [-0.0011, +0.0097] | +0.0278 [+0.0223, +0.0332] (0.0085 / 0.0078) | +0.2983 [+0.2704, +0.3268] (0.0421 / 0.0400) |
| MMLU cloze | Llama | AWQ-W4 | 0.399 | 0.421 | 0.1776 / 0.0094 / 0.2473 | +0.0085 [+0.0036, +0.0129] | +0.0162 [+0.0123, +0.0203] (0.0063 / 0.0057) | +0.1195 [+0.0994, +0.1402] (0.0309 / 0.0293) |
| MMLU cloze | Llama | NF4 | 0.393 | 0.417 | 0.1744 / 0.0088 / 0.2477 | +0.0020 [-0.0026, +0.0063] | +0.0097 [+0.0060, +0.0134] (0.0059 / 0.0053) | +0.0902 [+0.0709, +0.1099] (0.0292 / 0.0280) |
| MMLU cloze | Qwen | base | 0.407 | 0.418 | 0.1747 / 0.0112 / 0.2495 |  | |  |
| MMLU cloze | Qwen | GPTQ-W4 | 0.414 | 0.427 | 0.1822 / 0.0115 / 0.2485 | +0.0023 [-0.0030, +0.0085] | +0.0225 [+0.0175, +0.0274] (0.0083 / 0.0071) | +0.0360 [+0.0080, +0.0636] (0.0432 / 0.0394) |
| MMLU cloze | Qwen | AWQ-W4 | 0.416 | 0.428 | 0.1835 / 0.0106 / 0.2488 | +0.0110 [+0.0061, +0.0171] | +0.0202 [+0.0156, +0.0249] (0.0078 / 0.0067) | +0.0382 [+0.0129, +0.0634] (0.0391 / 0.0359) |
| MMLU cloze | Qwen | NF4 | 0.411 | 0.423 | 0.1793 / 0.0108 / 0.2492 | -0.0001 [-0.0053, +0.0061] | +0.0119 [+0.0077, +0.0160] (0.0069 / 0.0059) | +0.1044 [+0.0810, +0.1273] (0.0368 / 0.0334) |
| ARC-Easy | Llama | base | 0.135 | 0.157 | 0.0259 / 0.0213 / 0.1523 |  | |  |
| ARC-Easy | Llama | GPTQ-W4 | 0.121 | 0.140 | 0.0209 / 0.0205 / 0.1645 | -0.0088 [-0.0195, +0.0034] | +0.0233 [+0.0153, +0.0317] (0.0082 / 0.0118) | +0.0429 [+0.0263, +0.0605] (0.0160 / 0.0246) |
| ARC-Easy | Llama | AWQ-W4 | 0.133 | 0.156 | 0.0254 / 0.0212 / 0.1602 | +0.0018 [-0.0069, +0.0096] | +0.0180 [+0.0114, +0.0237] (0.0061 / 0.0089) | +0.0325 [+0.0195, +0.0437] (0.0117 / 0.0175) |
| ARC-Easy | Llama | NF4 | 0.128 | 0.150 | 0.0237 / 0.0228 / 0.1569 | -0.0076 [-0.0185, +0.0010] | +0.0042 [+0.0009, +0.0075] (0.0054 / 0.0047) | +0.0053 [-0.0010, +0.0113] (0.0104 / 0.0088) |
| ARC-Easy | Qwen | base | 0.063 | 0.078 | 0.0070 / 0.0248 / 0.1426 |  | |  |
| ARC-Easy | Qwen | GPTQ-W4 | 0.064 | 0.079 | 0.0072 / 0.0246 / 0.1463 | +0.0123 [+0.0001, +0.0243] | +0.0093 [+0.0009, +0.0174] (0.0091 / 0.0118) | +0.0195 [+0.0038, +0.0351] (0.0193 / 0.0225) |
| ARC-Easy | Qwen | AWQ-W4 | 0.062 | 0.078 | 0.0069 / 0.0251 / 0.1492 | +0.0005 [-0.0101, +0.0118] | +0.0148 [+0.0084, +0.0213] (0.0082 / 0.0092) | +0.0275 [+0.0144, +0.0406] (0.0162 / 0.0187) |
| ARC-Easy | Qwen | NF4 | 0.062 | 0.077 | 0.0070 / 0.0258 / 0.1493 | -0.0031 [-0.0143, +0.0072] | +0.0143 [+0.0037, +0.0243] (0.0077 / 0.0148) | +0.0312 [+0.0101, +0.0523] (0.0161 / 0.0305) |
| BoolQ | Llama | base | 0.038 | 0.039 | 0.0022 / 0.0183 / 0.1199 |  | |  |
| BoolQ | Llama | GPTQ-W4 | 0.026 | 0.023 | 0.0011 / 0.0190 / 0.1247 | -0.0058 [-0.0104, +0.0023] | +0.0060 [+0.0001, +0.0120] (0.0102 / 0.0085) | +0.0014 [-0.0095, +0.0119] (0.0176 / 0.0154) |
| BoolQ | Llama | AWQ-W4 | 0.038 | 0.036 | 0.0020 / 0.0185 / 0.1275 | +0.0005 [-0.0052, +0.0068] | +0.0143 [+0.0091, +0.0196] (0.0082 / 0.0075) | +0.0243 [+0.0151, +0.0337] (0.0139 / 0.0132) |
| BoolQ | Llama | NF4 | 0.032 | 0.034 | 0.0017 / 0.0192 / 0.1230 | +0.0004 [-0.0042, +0.0072] | +0.0038 [-0.0025, +0.0094] (0.0075 / 0.0084) | -0.0014 [-0.0130, +0.0088] (0.0128 / 0.0156) |
| BoolQ | Qwen | base | 0.144 | 0.150 | 0.0230 / 0.0159 / 0.1167 |  | |  |
| BoolQ | Qwen | GPTQ-W4 | 0.150 | 0.153 | 0.0240 / 0.0150 / 0.1237 | +0.0001 [-0.0111, +0.0118] | +0.0179 [+0.0094, +0.0265] (0.0157 / 0.0123) | +0.0415 [-0.0132, +0.0942] (0.0755 / 0.0763) |
| BoolQ | Qwen | AWQ-W4 | 0.148 | 0.153 | 0.0240 / 0.0162 / 0.1200 | +0.0083 [-0.0026, +0.0182] | +0.0088 [+0.0019, +0.0159] (0.0138 / 0.0101) | -0.0289 [-0.0693, +0.0122] (0.0657 / 0.0584) |
| BoolQ | Qwen | NF4 | 0.141 | 0.143 | 0.0210 / 0.0143 / 0.1192 | -0.0114 [-0.0198, -0.0024] | +0.0046 [-0.0016, +0.0110] (0.0136 / 0.0091) | -0.0791 [-0.1309, -0.0293] (0.0641 / 0.0737) |
| PIQA | Llama | base | 0.184 | 0.202 | 0.0422 / 0.0053 / 0.1492 |  | |  |
| PIQA | Llama | GPTQ-W4 | 0.175 | 0.195 | 0.0394 / 0.0052 / 0.1546 | -0.0084 [-0.0186, +0.0011] | +0.0053 [+0.0030, +0.0076] (0.0041 / 0.0033) | +0.0056 [+0.0028, +0.0084] (0.0050 / 0.0040) |
| PIQA | Llama | AWQ-W4 | 0.186 | 0.205 | 0.0431 / 0.0048 / 0.1501 | +0.0039 [-0.0050, +0.0125] | +0.0045 [+0.0028, +0.0061] (0.0030 / 0.0023) | +0.0048 [+0.0028, +0.0068] (0.0037 / 0.0029) |
| PIQA | Llama | NF4 | 0.177 | 0.198 | 0.0403 / 0.0070 / 0.1546 | -0.0071 [-0.0158, +0.0000] | +0.0036 [+0.0019, +0.0053] (0.0028 / 0.0024) | +0.0037 [+0.0018, +0.0058] (0.0033 / 0.0028) |
| PIQA | Qwen | base | 0.135 | 0.170 | 0.0301 / 0.0059 / 0.1585 |  | |  |
| PIQA | Qwen | GPTQ-W4 | 0.136 | 0.170 | 0.0302 / 0.0058 / 0.1603 | -0.0041 [-0.0159, +0.0036] | +0.0039 [+0.0007, +0.0073] (0.0062 / 0.0047) | +0.0046 [+0.0003, +0.0091] (0.0086 / 0.0063) |
| PIQA | Qwen | AWQ-W4 | 0.129 | 0.162 | 0.0276 / 0.0061 / 0.1657 | -0.0132 [-0.0226, -0.0046] | +0.0087 [+0.0049, +0.0123] (0.0061 / 0.0053) | +0.0103 [+0.0054, +0.0153] (0.0085 / 0.0071) |
| PIQA | Qwen | NF4 | 0.139 | 0.173 | 0.0314 / 0.0054 / 0.1588 | -0.0014 [-0.0105, +0.0074] | +0.0040 [+0.0009, +0.0072] (0.0054 / 0.0045) | +0.0056 [+0.0014, +0.0099] (0.0074 / 0.0061) |
| OpenBookQA | Llama | base | 0.184 | 0.198 | 0.0465 / 0.0241 / 0.2484 |  | |  |
| OpenBookQA | Llama | GPTQ-W4 | 0.207 | 0.222 | 0.0567 / 0.0242 / 0.2468 | +0.0237 [+0.0001, +0.0475] | +0.0199 [+0.0086, +0.0317] (0.0205 / 0.0164) | +0.0464 [+0.0201, +0.0733] (0.0476 / 0.0382) |
| OpenBookQA | Llama | AWQ-W4 | 0.188 | 0.203 | 0.0486 / 0.0219 / 0.2480 | +0.0059 [-0.0153, +0.0343] | +0.0103 [+0.0029, +0.0180] (0.0140 / 0.0107) | +0.0202 [+0.0041, +0.0370] (0.0307 / 0.0235) |
| OpenBookQA | Llama | NF4 | 0.184 | 0.200 | 0.0475 / 0.0243 / 0.2481 | -0.0009 [-0.0187, +0.0212] | +0.0034 [-0.0046, +0.0116] (0.0141 / 0.0116) | +0.0081 [-0.0111, +0.0273] (0.0329 / 0.0277) |
| OpenBookQA | Qwen | base | 0.210 | 0.220 | 0.0558 / 0.0324 / 0.2493 |  | |  |
| OpenBookQA | Qwen | GPTQ-W4 | 0.207 | 0.218 | 0.0554 / 0.0255 / 0.2493 | +0.0082 [-0.0102, +0.0306] | +0.0164 [+0.0048, +0.0280] (0.0250 / 0.0166) | +0.0333 [+0.0040, +0.0640] (0.0633 / 0.0432) |
| OpenBookQA | Qwen | AWQ-W4 | 0.217 | 0.230 | 0.0603 / 0.0289 / 0.2492 | -0.0045 [-0.0245, +0.0176] | +0.0202 [+0.0088, +0.0326] (0.0231 / 0.0167) | +0.0313 [+0.0053, +0.0578] (0.0538 / 0.0373) |
| OpenBookQA | Qwen | NF4 | 0.209 | 0.215 | 0.0542 / 0.0313 / 0.2494 | -0.0036 [-0.0191, +0.0128] | +0.0048 [-0.0053, +0.0154] (0.0206 / 0.0148) | +0.0200 [-0.0059, +0.0452] (0.0510 / 0.0368) |
| HellaSwag | Llama | base | 0.307 | 0.315 | 0.0994 / 0.0242 / 0.1674 |  | |  |
| HellaSwag | Llama | GPTQ-W4 | 0.294 | 0.302 | 0.0913 / 0.0235 / 0.1778 | -0.0140 [-0.0183, -0.0102] | +0.0151 [+0.0141, +0.0162] (0.0011 / 0.0016) | +0.0242 [+0.0224, +0.0261] (0.0018 / 0.0026) |
| HellaSwag | Llama | AWQ-W4 | 0.305 | 0.312 | 0.0979 / 0.0240 / 0.1713 | -0.0003 [-0.0032, +0.0033] | +0.0074 [+0.0065, +0.0083] (0.0008 / 0.0013) | +0.0121 [+0.0106, +0.0136] (0.0014 / 0.0021) |
| HellaSwag | Llama | NF4 | 0.304 | 0.311 | 0.0972 / 0.0242 / 0.1718 | -0.0016 [-0.0049, +0.0021] | +0.0075 [+0.0063, +0.0086] (0.0008 / 0.0016) | +0.0118 [+0.0099, +0.0136] (0.0014 / 0.0027) |
| HellaSwag | Qwen | base | 0.283 | 0.291 | 0.0852 / 0.0245 / 0.1646 |  | |  |
| HellaSwag | Qwen | GPTQ-W4 | 0.279 | 0.288 | 0.0831 / 0.0245 / 0.1712 | -0.0056 [-0.0093, -0.0021] | +0.0128 [+0.0116, +0.0141] (0.0011 / 0.0018) | +0.0209 [+0.0188, +0.0230] (0.0018 / 0.0030) |
| HellaSwag | Qwen | AWQ-W4 | 0.279 | 0.288 | 0.0832 / 0.0251 / 0.1689 | -0.0043 [-0.0084, -0.0007] | +0.0064 [+0.0055, +0.0073] (0.0010 / 0.0013) | +0.0101 [+0.0085, +0.0117] (0.0017 / 0.0022) |
| HellaSwag | Qwen | NF4 | 0.278 | 0.287 | 0.0829 / 0.0252 / 0.1702 | -0.0044 [-0.0076, -0.0015] | +0.0091 [+0.0078, +0.0105] (0.0010 / 0.0019) | +0.0148 [+0.0126, +0.0171] (0.0016 / 0.0032) |

## Recipe noise (a9)

GPTQ and AWQ calibration seeds 0–4 were evaluated on the five commonsense tasks at the default prompt (both models); never on MMLU.

| Bench. | Model | Method | seed vs seed flips: median (range) | base vs seed flips (range) | Δacc range over seeds (pp) |
|---|---|---|---|---|---|
| ARC-Easy | Qwen | GPTQ-W4 | 10.8% (10.0%–11.6%) | 9.3%–11.6% | -3.91 to -0.97 |
| ARC-Easy | Qwen | AWQ-W4 | 4.8% (3.9%–5.1%) | 9.2%–9.8% | -2.57 to -1.35 |
| BoolQ | Qwen | GPTQ-W4 | 4.7% (4.2%–5.1%) | 3.7%–4.7% | -1.47 to -0.21 |
| BoolQ | Qwen | AWQ-W4 | 1.7% (1.3%–1.9%) | 3.1%–3.7% | -0.89 to -0.52 |
| PIQA | Qwen | GPTQ-W4 | 6.9% (6.6%–7.6%) | 6.4%–7.0% | -1.63 to -1.14 |
| PIQA | Qwen | AWQ-W4 | 3.0% (2.6%–3.4%) | 5.5%–6.6% | -2.61 to -1.63 |
| OpenBookQA | Qwen | GPTQ-W4 | 8.3% (7.0%–8.8%) | 7.4%–9.4% | -1.20 to +0.60 |
| OpenBookQA | Qwen | AWQ-W4 | 4.9% (3.6%–5.8%) | 9.0%–10.8% | -1.80 to +0.20 |
| HellaSwag | Qwen | GPTQ-W4 | 4.1% (3.7%–4.3%) | 3.9%–4.2% | -1.25 to -0.80 |
| HellaSwag | Qwen | AWQ-W4 | 1.9% (1.6%–2.3%) | 3.7%–3.8% | -0.85 to -0.54 |
| ARC-Easy | Llama | GPTQ-W4 | 10.0% (8.2%–11.5%) | 9.0%–10.9% | -4.76 to -1.09 |
| ARC-Easy | Llama | AWQ-W4 | 2.8% (2.4%–3.3%) | 6.9%–7.6% | -2.27 to -1.26 |
| BoolQ | Llama | GPTQ-W4 | 6.1% (5.6%–7.1%) | 5.7%–8.0% | -1.56 to -0.40 |
| BoolQ | Llama | AWQ-W4 | 2.1% (1.8%–2.5%) | 4.3%–4.7% | -1.50 to -0.83 |
| PIQA | Llama | GPTQ-W4 | 4.7% (4.3%–5.2%) | 4.4%–4.8% | -1.03 to -0.60 |
| PIQA | Llama | AWQ-W4 | 1.6% (1.1%–2.1%) | 3.8%–4.3% | -0.16 to +0.05 |
| OpenBookQA | Llama | GPTQ-W4 | 8.7% (7.6%–10.2%) | 7.2%–10.2% | -2.80 to -0.80 |
| OpenBookQA | Llama | AWQ-W4 | 3.0% (2.6%–4.4%) | 7.6%–8.4% | -0.80 to -0.20 |
| HellaSwag | Llama | GPTQ-W4 | 4.7% (4.4%–4.9%) | 4.9%–5.3% | -1.98 to -1.72 |
| HellaSwag | Llama | AWQ-W4 | 1.5% (1.4%–1.7%) | 3.6%–3.9% | -0.66 to -0.38 |

Public Llama GPTQ-INT4 on MMLU t0: flips vs base 14.6 [14.0, 15.2]% (ours s0: 17.7 [17.1, 18.4]%), public vs ours 21.4 [20.7, 22.0]%; Δacc -3.07 [-3.60, -2.54] pp vs ours -4.42 [-5.01, -3.81] pp, difference +1.35 [+0.69, +1.97] pp. Our Llama GPTQ seed-vs-seed flips on commonsense span 4.3%–11.5% (other benchmarks, so only a loose reference).

Llama GPTQ-W3 on MMLU (t0, t1): flips t0 72.5%, t1 72.5%; excess +54.3 pp; Δacc t0 -39.1, t1 -37.4 pp.

## What the MMLU result depends on (sensitivity; nothing is dropped from the main analysis)

Mean estimator, item CIs (given these prompts). The pool decides the sign: pooled excess, or templates only, over different draw sets.

| Draws counted as noise | Llama GPTQ-W4 | Llama AWQ-W4 | Llama NF4 | Qwen GPTQ-W4 | Qwen AWQ-W4 | Qwen NF4 |
|---|---|---|---|---|---|---|
| all three sources (main) | +0.2 [-0.1, +0.5] | -4.3 [-4.6, -4.0] | -5.0 [-5.3, -4.7] | -1.1 [-1.3, -0.8] | -2.5 [-2.7, -2.2] | -2.3 [-2.5, -2.0] |
| without templates | +0.2 [-0.2, +0.6] | -5.0 [-5.4, -4.7] | -5.6 [-5.9, -5.2] | -0.8 [-1.1, -0.5] | -1.7 [-2.0, -1.4] | -2.3 [-2.5, -2.0] |
| without few-shot | -4.7 [-5.1, -4.4] | -8.4 [-8.7, -8.0] | -9.1 [-9.5, -8.8] | -4.0 [-4.3, -3.7] | -5.8 [-6.1, -5.5] | -5.2 [-5.5, -4.9] |
| without option order | +5.0 [+4.7, +5.4] | +0.4 [+0.1, +0.8] | -0.4 [-0.7, -0.1] | +1.6 [+1.3, +1.9] | +0.1 [-0.1, +0.4] | +0.7 [+0.4, +1.0] |
| templates t0, t1, t3, t4, t5 | +0.1 [-0.3, +0.5] | -2.9 [-3.3, -2.5] | -4.0 [-4.4, -3.5] | -1.6 [-2.0, -1.3] | -4.0 [-4.3, -3.6] | -2.3 [-2.6, -1.9] |
| templates without t0 | -1.5 [-2.0, -1.1] | -4.3 [-4.7, -3.8] | -5.3 [-5.8, -4.9] | -2.4 [-2.9, -2.1] | -5.1 [-5.5, -4.7] | -3.1 [-3.5, -2.7] |
| templates without t1 | -1.4 [-1.8, -1.0] | -4.2 [-4.6, -3.7] | -5.5 [-5.9, -5.0] | -2.2 [-2.6, -1.8] | -4.7 [-5.0, -4.3] | -2.5 [-2.9, -2.1] |
| templates without t3 | -0.7 [-1.1, -0.3] | -3.3 [-3.7, -2.8] | -4.7 [-5.1, -4.2] | -3.0 [-3.4, -2.6] | -5.1 [-5.4, -4.7] | -2.7 [-3.1, -2.3] |
| templates without t4 | +4.6 [+4.2, +5.1] | +0.6 [+0.2, +1.1] | -0.3 [-0.7, +0.1] | -1.8 [-2.2, -1.4] | -4.3 [-4.7, -3.9] | -2.4 [-2.8, -2.1] |
| templates without t5 | -0.4 [-0.8, +0.1] | -3.5 [-4.0, -3.1] | -4.0 [-4.4, -3.6] | +1.3 [+0.9, +1.7] | -0.6 [-1.0, -0.3] | -0.6 [-0.9, -0.2] |
| templates without t4 and t5 | +6.5 [+6.0, +7.1] | +2.1 [+1.7, +2.6] | +1.9 [+1.5, +2.4] | +2.5 [+2.1, +2.9] | +0.4 [-0.0, +0.8] | +0.2 [-0.2, +0.6] |
| templates t0-t2 (as reported) | +10.1 [+9.5, +10.6] | +5.9 [+5.4, +6.3] | +5.3 [+4.8, +5.8] | +4.0 [+3.6, +4.4] | +2.4 [+2.0, +2.8] | +2.4 [+2.0, +2.8] |
| templates t0, t1 (no near-duplicate) | +8.0 [+7.4, +8.6] | +3.8 [+3.3, +4.4] | +3.4 [+2.8, +4.0] | +3.0 [+2.5, +3.5] | +1.6 [+1.1, +2.0] | +1.7 [+1.2, +2.2] |

Base accuracy by draw: Llama t0 68.4, t1 67.7, t2 68.5, t3 68.5, t4 59.7, t5 66.0, f0 67.6, f1 68.5, f2 67.8, s1 65.2, s2 64.0, s3 65.4; Qwen t0 71.8, t1 71.7, t2 71.6, t3 70.9, t4 70.2, t5 65.6, f0 74.3, f1 74.3, f2 74.3, s1 71.0, s2 70.6, s3 72.2. t4 costs Llama about 9 pp and t5 costs Qwen about 6 pp, so those two act more like a degraded prompt than a paraphrase. They were written before any run and stay in the main pool. Shuffling the options also lowers Llama's accuracy by 3–4 pp in all three shifts (Qwen: 0–1 pp); one possible reason is familiarity with the original order, but these runs cannot show that.

Option order restricted to items without position-referring options (1143 items with 'all/none of the above', 'both', 'A and B' etc. by a regular expression): Llama -14.5 to -9.8 pp (all items -14.3 to -9.6); Qwen -8.1 to -6.2 pp (all items -8.1 to -6.4). Only 9 items have duplicate option texts. Numbers here break exact score ties in original option order; a2 breaks them in letter order, which shifts the option-order excess by at most 0.1 pp.

## Figures

![Figure 1](figures/fig1_forest.png)

**Figure 1.** Compression flips minus prompt-noise flips, mean over noise sources. Thick bar = item-only CI (given these prompts); thin whisker = crossed CI (over prompts); shaded = equivalence band (± SD of the base model's noise-pair flip rates); marker = verdict from the crossed CI (item-only where a source has two draws). '|' = base 0↔3-shot excess, '▲' = GPTQ-W3 excess; open circle = MMLU excess as first measured (6 draws: t0–t2, f0–f2).

![Figure 2, Llama](figures/fig2_flip_vs_margin_llama.png)

![Figure 2, Qwen](figures/fig2_flip_vs_margin_qwen.png)

**Figure 2.** Flip rate by decile of the base model's margin (top-two log-probability gap), compression vs prompt noise.


## Limitations

- **Post hoc.** Everything here was chosen after the results were known. Nothing replaces the pre-registered analysis.
- **Prompts are not a random sample.** Crossed CIs and max-T treat a handful of hand-written draws as exchangeable; with 3–5 draws per source a bootstrap over draws is coarse and tends to be too narrow. A draw resample must contain 2 distinct draws.
- **The MMLU sign is set by the noise pool.** Adding option order and format variants turned a +3 to +10 pp excess into −5 to +0.2 pp. The three-source mean weights each source equally, which is a choice; the per-source rows above are the safer statement. Template and few-shot noise were the original definition, and option order was added in this round.
- **Equivalence margins come from the same runs** they judge (typical prompt effect; SD of noise-pair flips), so they are not pre-specified.
- **Some margins are very tight or very wide:** the Δacc margin on MMLU is 0.82 pp for Qwen and 1.72 pp for Llama (the base model's within-family prompt effect), but 2–5 pp on ARC-Easy / OpenBookQA; 'equivalent' there can include a nonzero loss.
- **One weak template per model:** t4 (Llama) and t5 (Qwen) drop base accuracy by 9 and 6 pp and drive the template floor; see the sensitivity section.
- **Few-shot floor on MMLU is deflated** (22 of 57 subjects share exemplar sets across draws); see the sensitivity sections of `results/mmlu/report.md`.
- **Max-T on flip excess is approximate:** contrasts of different draws share base pairs.
- **Composition vs conditional** depends on the margin scale (token-mean vs raw) and is not identified across scoring formats.
- **Cloze has one noise pair** (c0–c1), so no crossed CI; it also drops the options from the prompt, so it changes the task as well as the scoring.
- **GPTQ-W3 is a collapsed control on MMLU:** Llama W3 scores about 29% (chance 25%), so its marker shows what broken looks like, not a graded reference.
- **GLMM cloze cells did not fit** (two draws cannot identify the prompt variance; 12–392 divergences) and must not be quoted. The other cells had none.
- **GLMM** uses a fixed seeded item subsample (≤ 3,000 items per benchmark) and Normal random effects on the logit scale.
- **f for noise ≈ 0.5 is by construction** once pairs are oriented at random.
- **One quantized checkpoint per method** (seed 0) on MMLU; GPTQ recipe differences are only sampled by the public checkpoint.
- **BoolQ** is scored as a word ('no'/'yes'), closer to a label than to answer text.

Scripts: `analysis/v4_*.py`, `scripts/v4_*`; JSON behind every number: `results/v4/json/`; raw runs: `/var/tmp/smv5809/qnf/results/v4/` (backup `results_backup/v4/`).

