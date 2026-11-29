# Panel numbers (v4, post hoc)

Generated 2026-11-25 11:57. All blocks in.

## CI vs p conflict
- The 0.094 is a floor, not evidence of weakness: 6 draws give 2/64 = 0.031, times 3 methods (Holm) = 0.09375. (12 × 1/128 is numerically equal but is not the scheme.)
- Joint max-T over the 6 MMLU cells has floor 0.0010 with 11 draws: 0 of 6 cells < 0.05. Item-level max-T (given these prompts): p < 0.0002 in 5 of 6 cells, all of those negative; the sixth (Llama GPTQ) is 0.81.
- Per cell: Llama GPTQ-W4: item +0.2 [-0.1, +0.5], crossed +0.2 [-2.0, +2.6], max-T p 0.903 (raw 0.903, Holm/3 0.903); Llama AWQ-W4: item -4.3 [-4.6, -4.1], crossed -4.3 [-6.2, -2.4], max-T p 0.131 (raw 0.069, Holm/3 0.139); Llama NF4: item -5.0 [-5.3, -4.7], crossed -5.0 [-6.8, -2.9], max-T p 0.086 (raw 0.035, Holm/3 0.105); Qwen GPTQ-W4: item -1.1 [-1.3, -0.8], crossed -1.1 [-2.6, +0.5], max-T p 0.433 (raw 0.348, Holm/3 0.348); Qwen AWQ-W4: item -2.5 [-2.7, -2.2], crossed -2.5 [-4.0, -0.8], max-T p 0.160 (raw 0.082, Holm/3 0.246); Qwen NF4: item -2.3 [-2.5, -2.0], crossed -2.3 [-3.4, -1.1], max-T p 0.217 (raw 0.132, Holm/3 0.264).
- With the extended draws the p-value is no longer at its floor, and the two still disagree for AWQ/NF4: crossed CIs lie below 0, max-T does not reject. Max-T treats draws as exchangeable and flips whole draws (few, unequal sources), so it has little power here; the crossed CI resamples within sources. Quote both, and do not call the negative excess significant. Means in the p-value table weight draws equally, so they differ slightly from the source-weighted estimates.
- Bootstrap CIs answer 'given these prompts / over prompts like these'; the sign-flip p answers 'could this sign pattern be luck with so few draws'.

## Shot count
- Base model, 0-shot vs 3-shot: Llama 16.5%–31.2% of answers flip; Qwen 12.9%–25.5% of answers flip. Compression: Llama GPTQ-W4 18.4%, Llama AWQ-W4 13.9%, Llama NF4 13.2%, Qwen GPTQ-W4 11.5%, Qwen AWQ-W4 10.1%, Qwen NF4 10.4%. Compression is below the shot switch in 6 of 6 cells (5 of 6 on the original draws, where the switch was 17.8% Llama, 13.4% Qwen). The extended switch pairs new templates with few-shot draws, so it includes template noise.

## Thin template pool
- Original MMLU pool: t0–t2 (t2 is t0 plus one line; t0–t2 flips 3.6% Llama, 4.3% Qwen). Extended pool in use: t0, t1, t3, t4, t5; option order: t0, s1, s2, s3. Per-source excess: templates: -4.0 to +0.1 pp, crossed CI above 0 in 0/6; few-shot: +3.2 to +10.0 pp, crossed CI above 0 in 6/6; option order: -14.3 to -6.4 pp, crossed CI above 0 in 0/6.

## Low power on commonsense
- MDE bound (80% power, α 0.05, one draw; Zhuang et al.): 0.5–3.3 pp; design MDE with 10 draws, crossed: 0.3–1.9 pp. Δacc verdicts over 30 cells: real (−) 17, equivalent 10, inconclusive 3. OpenBookQA has only 500 items.
- Flip-excess verdicts over 30 cells: real (+) 0, real (−) 21, equivalent 3, inconclusive 6.

## Does the MMLU excess survive?
- **Max-T and crossed CI: the MMLU excess does not survive the larger draw set.** On the original 6 draws it was positive in 6/6 cells (+3.0 to +10.0 pp; max-T p 0.031 in 6/6 = its floor; Holm 0.094). With 11 draws (floor 0.0010) the pooled excess is -5.0 to +0.2 pp: 0 of 6 cells have max-T p < 0.05, the crossed CI is above 0 in 0 of 6 and *below* 0 in 4. What does survive is the net accuracy loss: -3.6 to -1.0 pp, max-T p ≤ 0.0020 in 6/6.
- **Option order and formats: no.** Compression minus option-order noise: -14.3 to -6.4 pp, crossed CI below 0 in 6/6 (a shuffle of A–D flips 17%–26% of base answers; unchanged without 'all of the above'-type items). Minus template noise (t0, t1, t3–t5): -4.0 to +0.1 pp, crossed CI includes 0 in 6/6; this one leans on one weak template per model (base accuracy on t4 is 59.7% for Llama, on t5 65.6% for Qwen). Without t4 and t5: Llama +1.9 to +6.5, Qwen +0.2 to +2.5 pp. Minus few-shot exemplar noise: +3.2 to +10.0 pp, crossed CI above 0 in 6/6.
- Damage direction, MMLU letters: f (leapfrogs / volume) is 0.37 to 0.43 for compression against 0.50 to 0.54 for prompt noise.

## Why MMLU differs
- **Letter prior: not the explanation.** On the original draws, debiasing leaves 91–102% of the excess (explains -2 to +9%). On the extended draws there is no positive pooled excess left to explain; debiased excess: -4.4 to +1.3 pp. Option-order flips barely fall after debiasing, so they are not a letter bias of the kind a per-run offset removes.
- **Cloze:** scored by answer text, the excess is smaller than for letters on the matched templates t0/t1 in 6 of 6 cells (letters +1.6 to +8.0, cloze -4.2 to +7.1 pp raw). It stays positive for Llama (+1.0 to +7.1 pp) and is gone for Qwen (-4.2 to -1.1 pp). Token-mean scoring: -2.5 to +5.4 pp. Item CIs only (one noise pair), and base accuracy under raw cloze scoring is only 46–49%.
- **Composition or conditional:** on the one like-for-like comparison (MMLU cloze vs commonsense, both text-scored), MMLU's higher compression flip rate is mostly composition (more near-ties) for Qwen (80–99% of the gap) and about half for Llama (40–68%; conditional remainder +1.5 to +5.2 pp). For letter-scored MMLU it is not identifiable across formats, because the split depends on the margin scale (token-mean: composition -10.3 to -3.8 pp; raw: +2.5 to +10.3 pp of a +4.4 to +11.7 pp gap). Compression moves letter margins 0.50 to 0.76× as much as prompt changes (residual SD; cloze 0.64 to 1.70×, commonsense 0.37 to 0.93×).
- Same items? On MMLU Llama 83 to 86% of compression-flipped items are prompt-fragile (Jaccard 0.74 to 0.77 vs margin-matched null 0.67 to 0.69); Qwen 77 to 85% of compression-flipped items are prompt-fragile (Jaccard 0.68 to 0.75 vs margin-matched null 0.58 to 0.59).

## GPTQ recipe
- Ours: W4 g128 sym, desc_act False, damp 0.01, C4 128 × 2048. Public Llama GPTQ-INT4 on MMLU t0: flips vs base 14.6 [14.0, 15.2]% (ours s0: 17.7 [17.1, 18.4]%), public vs ours 21.4 [20.7, 22.0]%; Δacc -3.07 [-3.60, -2.54] pp vs ours -4.42 [-5.01, -3.81] pp, difference +1.35 [+0.69, +1.97] pp. Our Llama GPTQ seed-vs-seed flips on commonsense span 4.3%–11.5% (other benchmarks, so only a loose reference).
- Llama GPTQ seed-vs-seed flips on commonsense (recipe noise): medians 4.7 to 10.0% per benchmark. Llama GPTQ-W3 on MMLU (t0, t1): flips t0 72.5%, t1 72.5%; excess +54.3 pp; Δacc t0 -39.1, t1 -37.4 pp.

## How this differs from the Nov 2026 noise-floor papers
- **Blagojevich & Sunderland, arXiv:2611.15671 (2026-11-11):** noise = engine, restart, batch and kernel drift (0–0.92% of decisions) on two decision models; every 4-bit effect excludes it. Ours: numeric noise was the starting point, and the floor here is the *prompt* (template, exemplars, option order, shots), which is an order of magnitude larger.
- **Khan et al., arXiv:2611.14413 (2026-11-10) and 2611.16478 (2026-11-12):** simulated round-to-nearest on Qwen3-0.6B/1.7B, letters, 300 items per benchmark / 8,398 questions; option-order averaging and cross-precision disagreement. Ours: real GPTQ / AWQ / NF4 checkpoints at 7–8B, full test sets, letters and text scoring, crossed uncertainty. Our option-order arm (b1) overlaps with theirs, so it is not a novelty claim.
- **Zhuang et al., arXiv:2605.28873 (May 2026):** the MDE bound used here; their audit is unpaired (no per-item data) and reports MMLU template ranges of 2–10 pp against quantization deltas ≤ 3.2 pp. Ours is paired per item.
- **Nikolić et al., arXiv:2606.19558 (June 2026):** volume / f decomposition used in a7.
- Identified from arXiv abstracts by web search on 2026-11-24; papers not read in full. Check them before quoting, and add any your panel names.

## Headline
Whether 4-bit compression looks like noise depends on the benchmark and on which prompt changes count as noise. On commonsense MCQ, it changes as many answers as rewording the prompt, or fewer; only the net direction shows damage. On MMLU, it changes 3.2–10.0 pp more answers than re-drawing few-shot exemplars, is not distinguishable from rewording the template (-4.0 to +0.1 pp), and changes 6.4–14.3 pp fewer than shuffling the options; it stays below the 0↔3-shot switch in 5 of 6 cells on the original draws and 6 of 6 on the extended ones. Letter preference explains essentially none of the original excess (-2 to +9%), and accuracy still falls 1.0–3.6 pp.

Behind it: commonsense flips, 21 cells fewer, 3 equivalent, 6 inconclusive, 0 more, of 30 (crossed CI); commonsense accuracy falls (crossed CI below 0) in 19 of 30, and in 17 it is not equivalent to a typical prompt effect. MMLU pooled over the three noise sources: -5.0 to +0.2 pp, so the draft claim 'X–Y pp more than template/exemplar/option-order noise' is not supported. Exception on the original draws: Llama GPTQ-W4 18.6% vs 17.8%. MMLU accuracy has the same sign in 10–11 of 11 draws in every cell.

