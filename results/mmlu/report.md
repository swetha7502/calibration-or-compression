# MMLU: compression vs prompt / few-shot noise (EXPLORATORY)

MMLU test set (57 subjects), compared only within itself. Draws: templates t0–t2 (0-shot) and few-shot sets f0–f2 (3 of the 5 dev examples per subject, default template). Flips = AllFlips; single-token options, so token-mean = unnormalized scoring. Paired item bootstrap, B = 10,000.

## Read this first

- **Compression vs base-model prompt noise on MMLU (main sections; method × source cells): LARGER 12, SIMILAR 0, SMALLER 0.** On the other five benchmarks W4 compression was mostly SMALLER than or SIMILAR to prompt noise (`results/v2_report.md`); the two are not pooled. The MMLU floors rest on 3 templates and 3 few-shot sets per source (3 draw pairs), against 5 and 5 (10 pairs) there, and the templates differ.
- **Direction p-values cannot reach 0.05 here by design.** The exact sign-flip test over 6 draws has a smallest two-sided p of 2/64 = 0.031, so the smallest Holm-adjusted p is 0.094 with 3 methods (0.062 with 2; 0.75 in a 3-draw section). Read the bootstrap CIs; a p_Holm at that minimum means all 6 draws moved the same way.
- **The few-shot noise floor is deflated:** in 22 of 57 subjects two of the three few-shot sets contain the same exemplars (4 pairs are identical in order too, so they contribute exactly zero noise), because the setup check was too weak. The sensitivity sections use only the 35 subjects with three different sets (post hoc).
- **The noise floors are within one prompt family (post hoc check, added by hand 2026-11-23 after the automatic run; `results/mmlu/cross_source_check.txt`).** Switching the base model between 0-shot and 3-shot (t vs f draws, not part of the floors) flips 16.2–20.2% of answers on Llama and 12.8–13.9% on Qwen. That is more than Qwen's compression flips (8.7–10.1%) and AWQ / NF4 on Llama (13.3 / 12.6%), and about the same as GPTQ on Llama (18.6%). It also moves Qwen accuracy by +2.5 to +2.7 pp, more than any Qwen compression loss. The oriented reference (mean |Δacc|) is within-family too. "LARGER" therefore means larger than changing the template or the exemplars, not larger than changing the number of shots.
- **The template floor rests mostly on t1:** t2 is t0 plus one instruction line; base t0 vs t2 flips only 3.6% (Llama) / 4.3% (Qwen), against 7.3–10.3% for pairs with t1.
- **Driver:** 45 runs used NVIDIA kernel module 595.91.07. Qwen AWQ f0–f2 ran out of memory there and were rerun at batch 4 on 595.112.07 (host reboot 2026-11-23) with `expandable_segments`.
  - Control, finished cell rerun on the new driver and allocator: qwen/awq/t0/full: bit-identical (14042 items)
  - Control, finished cell rerun on the new driver and allocator: qwen/base/f0/full: bit-identical (14042 items)

## llama (full) — items: full (n = 14042); draws: t0, t1, t2, f0, f1, f2

| Method | Compression flips (median of 6 draws) | vs templates noise: diff (pp) [95% CI], label | vs few-shot noise: diff (pp) [95% CI], label | Base / quant pair flips (templates; few-shot) | Δacc (pp) [95% CI], p_Holm | ΔBrier [CI] | ΔNLL [CI] | ΔECE debiased [CI] |
|---|---|---|---|---|---|---|---|---|
| GPTQ-W4 s0 | 18.6% | +7.6 [+7.1, +8.4] LARGER | +10.5 [+9.7, +11.0] LARGER | 10.1/11.6%; 8.9/13.1% | -3.93 [-4.33, -3.52], 0.094 | +0.0528 [+0.0488, +0.0568] | +0.1079 [+0.0998, +0.1160] | +0.0340 [+0.0290, +0.0385] |
| AWQ-W4 s0 | 13.3% | +3.4 [+2.9, +4.1] LARGER | +4.1 [+3.5, +4.5] LARGER | 10.1/13.2%; 8.9/10.5% | -2.21 [-2.55, -1.88], 0.094 | +0.0266 [+0.0236, +0.0295] | +0.0490 [+0.0433, +0.0548] | +0.0055 [+0.0016, +0.0095] |
| NF4 | 12.6% | +2.4 [+1.9, +3.2] LARGER | +3.4 [+2.8, +3.9] LARGER | 10.1/12.7%; 8.9/9.9% | -1.71 [-2.03, -1.39], 0.094 | +0.0178 [+0.0150, +0.0205] | +0.0285 [+0.0232, +0.0337] | -0.0112 [-0.0147, -0.0071] |

Reference (base draw vs base draw, all pairs, fixed random orientation): signed +0.03 pp [-0.18, +0.24], mean |Δacc| 0.57 pp.

Per draw (drops / leapfrogs / all-flips, %):

- GPTQ-W4 s0: t0 8.8/4.4/17.7; t1 8.5/5.1/18.8; t2 8.8/4.4/17.7; f0 8.4/5.0/18.5; f1 9.4/5.1/19.3; f2 8.9/5.1/19.5
- AWQ-W4 s0: t0 6.2/3.8/13.5; t1 6.1/3.8/14.7; t2 6.2/3.8/13.4; f0 5.5/3.6/12.7; f1 5.9/3.7/13.0; f2 5.8/3.6/13.1
- NF4: t0 5.8/3.6/12.6; t1 6.3/4.0/14.7; t2 5.7/3.6/12.5; f0 4.9/3.8/12.1; f1 5.2/3.9/12.2; f2 5.1/4.0/12.6

Accuracy per run: base|t0 68.4%, base|t1 67.7%, base|t2 68.5%, base|f0 67.6%, base|f1 68.5%, base|f2 67.8%, gptq|t0 64.0%, gptq|t1 64.3%, gptq|t2 64.2%, gptq|f0 64.3%, gptq|f1 64.2%, gptq|f2 64.0%, awq|t0 66.1%, awq|t1 65.5%, awq|t2 66.0%, awq|f0 65.7%, awq|f1 66.3%, awq|f2 65.6%, bnb4|t0 66.2%, bnb4|t1 65.4%, bnb4|t2 66.4%, bnb4|f0 66.5%, bnb4|f1 67.2%, bnb4|f2 66.6%

<details><summary>Per-subject breakdown (EXPLORATORY): compression all-flips median / Δacc mean over the draws</summary>

| Subject | n | GPTQ-W4 s0 | AWQ-W4 s0 | NF4 |
|---|---|---|---|---|
| abstract_algebra | 100 | 32.5% / -1.7 pp | 22.5% / -0.3 pp | 23.5% / +2.2 pp |
| anatomy | 135 | 17.0% / -1.9 pp | 11.9% / -2.2 pp | 11.5% / -3.2 pp |
| astronomy | 152 | 12.2% / -2.7 pp | 8.6% / -2.4 pp | 10.9% / -2.1 pp |
| business_ethics | 100 | 16.0% / -1.5 pp | 9.5% / +0.8 pp | 11.0% / -0.8 pp |
| clinical_knowledge | 265 | 14.7% / -4.2 pp | 9.4% / -1.8 pp | 9.4% / -1.5 pp |
| college_biology | 144 | 18.4% / -7.3 pp | 10.8% / -0.2 pp | 9.0% / -3.8 pp |
| college_chemistry | 100 | 27.5% / -3.5 pp | 20.5% / +0.0 pp | 18.0% / +0.7 pp |
| college_computer_science | 100 | 19.0% / -1.8 pp | 16.5% / -3.7 pp | 15.5% / -3.0 pp |
| college_mathematics | 100 | 31.5% / +1.3 pp | 24.0% / -2.3 pp | 26.5% / +1.8 pp |
| college_medicine | 173 | 15.3% / -3.1 pp | 11.6% / +0.9 pp | 10.4% / +0.0 pp |
| college_physics | 102 | 18.6% / -0.5 pp | 17.2% / +1.0 pp | 18.6% / -0.3 pp |
| computer_security | 100 | 13.0% / +0.7 pp | 7.5% / -2.0 pp | 8.5% / +0.5 pp |
| conceptual_physics | 235 | 18.3% / -3.7 pp | 13.4% / -3.2 pp | 13.2% / -0.9 pp |
| econometrics | 114 | 31.1% / -3.1 pp | 16.2% / -5.6 pp | 17.5% / -4.8 pp |
| electrical_engineering | 145 | 21.0% / -3.9 pp | 14.5% / -2.1 pp | 15.9% / -1.7 pp |
| elementary_mathematics | 378 | 23.7% / -4.8 pp | 19.2% / -1.6 pp | 18.9% / -2.1 pp |
| formal_logic | 126 | 27.8% / -9.0 pp | 25.8% / -5.4 pp | 19.4% / -4.9 pp |
| global_facts | 100 | 23.5% / +2.3 pp | 19.5% / +2.5 pp | 19.0% / -0.3 pp |
| high_school_biology | 310 | 15.8% / -4.6 pp | 10.5% / -3.2 pp | 9.4% / -2.8 pp |
| high_school_chemistry | 203 | 22.2% / -8.8 pp | 16.3% / -5.4 pp | 14.3% / -4.7 pp |
| high_school_computer_science | 100 | 18.5% / -7.7 pp | 10.5% / -2.0 pp | 11.5% / -3.7 pp |
| high_school_european_history | 165 | 9.7% / -1.3 pp | 8.2% / -1.9 pp | 7.9% / -1.3 pp |
| high_school_geography | 198 | 10.9% / -1.3 pp | 7.6% / +1.9 pp | 6.6% / +1.0 pp |
| high_school_government_and_politics | 193 | 11.7% / -5.5 pp | 4.7% / -1.0 pp | 7.8% / -2.5 pp |
| high_school_macroeconomics | 390 | 19.6% / -4.9 pp | 12.6% / -1.7 pp | 11.2% / -0.9 pp |
| high_school_mathematics | 270 | 29.8% / -3.6 pp | 24.8% / -2.0 pp | 20.9% / +0.2 pp |
| high_school_microeconomics | 238 | 18.1% / -8.6 pp | 11.8% / -4.5 pp | 11.8% / -4.7 pp |
| high_school_physics | 151 | 24.2% / -5.7 pp | 21.9% / -1.1 pp | 18.5% / -2.3 pp |
| high_school_psychology | 545 | 7.8% / -2.5 pp | 6.7% / -1.6 pp | 6.6% / -2.2 pp |
| high_school_statistics | 216 | 28.2% / -6.2 pp | 16.9% / -2.2 pp | 17.1% / -0.1 pp |
| high_school_us_history | 204 | 11.8% / -3.0 pp | 8.1% / -2.2 pp | 7.6% / -1.8 pp |
| high_school_world_history | 237 | 8.4% / -2.3 pp | 6.3% / -2.4 pp | 6.5% / -1.3 pp |
| human_aging | 223 | 16.4% / -4.6 pp | 13.0% / -2.7 pp | 10.8% / -1.4 pp |
| human_sexuality | 131 | 13.0% / -3.2 pp | 9.5% / -2.4 pp | 10.7% / -0.1 pp |
| international_law | 121 | 9.9% / -2.2 pp | 5.4% / -2.1 pp | 5.8% / -2.3 pp |
| jurisprudence | 108 | 12.0% / +2.0 pp | 8.3% / -0.5 pp | 8.3% / -2.2 pp |
| logical_fallacies | 163 | 12.3% / -5.5 pp | 8.9% / -4.4 pp | 8.9% / +0.3 pp |
| machine_learning | 112 | 28.6% / -5.1 pp | 16.5% / -3.0 pp | 19.6% / -0.7 pp |
| management | 103 | 8.3% / +1.6 pp | 7.3% / -0.8 pp | 4.9% / -3.2 pp |
| marketing | 234 | 6.8% / -1.3 pp | 4.7% / -0.9 pp | 4.7% / -2.1 pp |
| medical_genetics | 100 | 16.0% / -5.7 pp | 8.5% / +0.0 pp | 8.0% / +0.0 pp |
| miscellaneous | 783 | 10.1% / -2.7 pp | 7.7% / -1.8 pp | 6.6% / -0.9 pp |
| moral_disputes | 346 | 12.4% / -5.5 pp | 9.5% / -1.4 pp | 7.8% / -0.8 pp |
| moral_scenarios | 895 | 38.7% / -10.7 pp | 29.8% / -9.2 pp | 26.1% / -4.4 pp |
| nutrition | 306 | 14.1% / -4.4 pp | 9.3% / -1.6 pp | 8.7% / -1.7 pp |
| philosophy | 311 | 15.9% / -2.3 pp | 10.8% / -2.1 pp | 9.8% / -2.1 pp |
| prehistory | 324 | 13.1% / -2.2 pp | 12.2% / -1.7 pp | 10.2% / -3.1 pp |
| professional_accounting | 282 | 22.7% / -3.1 pp | 14.5% / -1.4 pp | 15.2% / -0.8 pp |
| professional_law | 1534 | 25.1% / -2.6 pp | 18.3% / -1.4 pp | 17.9% / -1.7 pp |
| professional_medicine | 272 | 18.9% / -8.5 pp | 13.4% / -1.8 pp | 10.1% / -2.4 pp |
| professional_psychology | 612 | 16.6% / -5.0 pp | 11.0% / -2.2 pp | 10.2% / -1.1 pp |
| public_relations | 110 | 11.8% / -2.6 pp | 10.0% / -2.3 pp | 11.4% / -3.8 pp |
| security_studies | 245 | 15.1% / -3.2 pp | 10.2% / -1.1 pp | 7.8% / -0.2 pp |
| sociology | 201 | 7.0% / -0.6 pp | 5.5% / +1.3 pp | 7.0% / -0.2 pp |
| us_foreign_policy | 100 | 8.0% / -0.7 pp | 8.5% / -0.8 pp | 7.0% / -1.0 pp |
| virology | 166 | 13.6% / +0.9 pp | 7.8% / +0.1 pp | 9.0% / +0.7 pp |
| world_religions | 171 | 7.3% / -1.8 pp | 5.8% / -1.8 pp | 3.8% / -1.6 pp |

</details>

## llama (full set, restricted to the subsample ids) — items: full (n = 2850); draws: t0, t1, t2, f0, f1, f2

| Method | Compression flips (median of 6 draws) | vs templates noise: diff (pp) [95% CI], label | vs few-shot noise: diff (pp) [95% CI], label | Base / quant pair flips (templates; few-shot) | Δacc (pp) [95% CI], p_Holm | ΔBrier [CI] | ΔNLL [CI] | ΔECE debiased [CI] |
|---|---|---|---|---|---|---|---|---|
| GPTQ-W4 s0 | 17.2% | +7.5 [+6.2, +9.1] LARGER | +8.8 [+7.7, +10.2] LARGER | 8.6/11.3%; 8.5/12.6% | -4.19 [-5.06, -3.35], 0.094 | +0.0596 [+0.0510, +0.0682] | +0.1206 [+0.1037, +0.1378] | +0.0366 [+0.0244, +0.0446] |
| AWQ-W4 s0 | 12.2% | +3.1 [+1.9, +4.5] LARGER | +3.9 [+2.8, +5.1] LARGER | 8.6/11.2%; 8.5/9.6% | -1.77 [-2.51, -1.06], 0.094 | +0.0219 [+0.0156, +0.0283] | +0.0362 [+0.0239, +0.0485] | -0.0011 [-0.0101, +0.0087] |
| NF4 | 11.5% | +2.7 [+1.4, +4.0] LARGER | +3.1 [+2.1, +4.3] LARGER | 8.6/11.0%; 8.5/8.9% | -1.39 [-2.09, -0.70], 0.094 | +0.0190 [+0.0132, +0.0247] | +0.0294 [+0.0184, +0.0403] | -0.0117 [-0.0186, -0.0001] |

Reference (base draw vs base draw, all pairs, fixed random orientation): signed -0.07 pp [-0.50, +0.36], mean |Δacc| 0.46 pp.

Per draw (drops / leapfrogs / all-flips, %):

- GPTQ-W4 s0: t0 7.7/4.4/16.2; t1 8.2/4.7/18.0; t2 7.6/4.2/15.9; f0 8.7/3.6/17.2; f1 9.0/3.9/17.3; f2 8.7/4.1/18.0
- AWQ-W4 s0: t0 4.9/3.4/11.5; t1 5.2/4.0/13.1; t2 5.3/3.3/11.7; f0 5.8/3.4/12.8; f1 5.5/3.8/12.4; f2 5.3/3.4/12.0
- NF4: t0 4.7/3.3/10.7; t1 4.9/3.6/12.2; t2 4.8/3.2/11.3; f0 4.7/3.4/11.5; f1 4.8/3.4/11.5; f2 5.1/3.7/12.1

Accuracy per run: base|t0 69.5%, base|t1 69.1%, base|t2 69.8%, base|f0 70.1%, base|f1 70.4%, base|f2 69.7%, gptq|t0 66.2%, gptq|t1 65.6%, gptq|t2 66.4%, gptq|f0 65.0%, gptq|f1 65.2%, gptq|f2 65.1%, awq|t0 68.0%, awq|t1 67.9%, awq|t2 67.8%, awq|f0 67.7%, awq|f1 68.7%, awq|f2 67.9%, bnb4|t0 68.1%, bnb4|t1 67.8%, bnb4|t2 68.2%, bnb4|f0 68.8%, bnb4|f1 69.0%, bnb4|f2 68.4%

<details><summary>Per-subject breakdown (EXPLORATORY): compression all-flips median / Δacc mean over the draws</summary>

| Subject | n | GPTQ-W4 s0 | AWQ-W4 s0 | NF4 |
|---|---|---|---|---|
| abstract_algebra | 50 | 28.0% / -1.0 pp | 21.0% / +2.7 pp | 21.0% / -1.3 pp |
| anatomy | 50 | 17.0% / -2.7 pp | 14.0% / +0.0 pp | 13.0% / -3.3 pp |
| astronomy | 50 | 12.0% / -5.3 pp | 8.0% / -0.3 pp | 6.0% / -2.3 pp |
| business_ethics | 50 | 13.0% / +2.7 pp | 9.0% / +5.7 pp | 10.0% / +1.7 pp |
| clinical_knowledge | 50 | 15.0% / -7.0 pp | 8.0% / -2.0 pp | 8.0% / +1.0 pp |
| college_biology | 50 | 16.0% / -6.0 pp | 10.0% / +0.0 pp | 8.0% / -6.3 pp |
| college_chemistry | 50 | 31.0% / -5.7 pp | 22.0% / -0.3 pp | 17.0% / -2.3 pp |
| college_computer_science | 50 | 19.0% / -0.7 pp | 12.0% / -2.3 pp | 17.0% / -1.7 pp |
| college_mathematics | 50 | 34.0% / +2.3 pp | 24.0% / -2.0 pp | 28.0% / +2.3 pp |
| college_medicine | 50 | 13.0% / -4.0 pp | 12.0% / -3.0 pp | 12.0% / -2.3 pp |
| college_physics | 50 | 16.0% / -3.3 pp | 20.0% / +3.0 pp | 23.0% / -2.3 pp |
| computer_security | 50 | 7.0% / +0.3 pp | 6.0% / -2.0 pp | 6.0% / +2.7 pp |
| conceptual_physics | 50 | 20.0% / +3.7 pp | 15.0% / -2.0 pp | 12.0% / -1.3 pp |
| econometrics | 50 | 30.0% / -11.0 pp | 18.0% / -7.0 pp | 14.0% / -3.7 pp |
| electrical_engineering | 50 | 21.0% / -3.7 pp | 10.0% / -0.0 pp | 14.0% / +1.0 pp |
| elementary_mathematics | 50 | 20.0% / -10.3 pp | 20.0% / -9.0 pp | 16.0% / -2.3 pp |
| formal_logic | 50 | 33.0% / -7.7 pp | 26.0% / -2.7 pp | 20.0% / +1.7 pp |
| global_facts | 50 | 27.0% / +4.3 pp | 17.0% / +2.7 pp | 18.0% / +0.0 pp |
| high_school_biology | 50 | 13.0% / -3.0 pp | 10.0% / -5.0 pp | 9.0% / -5.7 pp |
| high_school_chemistry | 50 | 24.0% / -13.3 pp | 17.0% / -7.3 pp | 16.0% / -8.0 pp |
| high_school_computer_science | 50 | 14.0% / -2.7 pp | 9.0% / -0.7 pp | 8.0% / +1.0 pp |
| high_school_european_history | 50 | 8.0% / -1.7 pp | 7.0% / +2.3 pp | 12.0% / -1.3 pp |
| high_school_geography | 50 | 11.0% / -6.3 pp | 6.0% / +0.7 pp | 8.0% / -0.7 pp |
| high_school_government_and_politics | 50 | 10.0% / -6.7 pp | 4.0% / -2.3 pp | 6.0% / -1.7 pp |
| high_school_macroeconomics | 50 | 26.0% / -10.3 pp | 15.0% / -0.7 pp | 14.0% / -1.7 pp |
| high_school_mathematics | 50 | 29.0% / -1.0 pp | 19.0% / -0.3 pp | 24.0% / +0.7 pp |
| high_school_microeconomics | 50 | 20.0% / -11.3 pp | 12.0% / -5.7 pp | 10.0% / -4.7 pp |
| high_school_physics | 50 | 17.0% / -1.0 pp | 20.0% / -2.0 pp | 13.0% / +0.7 pp |
| high_school_psychology | 50 | 11.0% / -6.7 pp | 12.0% / -5.7 pp | 11.0% / -7.3 pp |
| high_school_statistics | 50 | 26.0% / -11.7 pp | 20.0% / -3.0 pp | 10.0% / +0.7 pp |
| high_school_us_history | 50 | 9.0% / -2.0 pp | 2.0% / +0.0 pp | 7.0% / -0.3 pp |
| high_school_world_history | 50 | 9.0% / -4.3 pp | 8.0% / -2.3 pp | 9.0% / -1.3 pp |
| human_aging | 50 | 15.0% / -3.3 pp | 9.0% / -0.7 pp | 10.0% / -2.7 pp |
| human_sexuality | 50 | 16.0% / -8.0 pp | 12.0% / -1.3 pp | 11.0% / +2.0 pp |
| international_law | 50 | 6.0% / -3.7 pp | 4.0% / -2.3 pp | 5.0% / -4.3 pp |
| jurisprudence | 50 | 11.0% / +3.3 pp | 7.0% / +2.0 pp | 4.0% / -1.0 pp |
| logical_fallacies | 50 | 11.0% / -2.3 pp | 9.0% / -7.0 pp | 9.0% / +4.0 pp |
| machine_learning | 50 | 29.0% / -2.7 pp | 20.0% / -2.7 pp | 15.0% / +2.3 pp |
| management | 50 | 8.0% / -0.7 pp | 10.0% / -4.3 pp | 4.0% / -3.0 pp |
| marketing | 50 | 9.0% / -6.0 pp | 3.0% / -2.0 pp | 7.0% / -5.0 pp |
| medical_genetics | 50 | 16.0% / -3.0 pp | 8.0% / -1.0 pp | 8.0% / -1.0 pp |
| miscellaneous | 50 | 12.0% / -2.7 pp | 7.0% / +3.0 pp | 4.0% / -3.0 pp |
| moral_disputes | 50 | 16.0% / -9.3 pp | 8.0% / -1.7 pp | 8.0% / -0.3 pp |
| moral_scenarios | 50 | 40.0% / -9.0 pp | 29.0% / -8.7 pp | 22.0% / -3.7 pp |
| nutrition | 50 | 17.0% / -6.0 pp | 10.0% / -3.3 pp | 8.0% / -0.7 pp |
| philosophy | 50 | 18.0% / -9.7 pp | 9.0% / -3.0 pp | 9.0% / -1.3 pp |
| prehistory | 50 | 9.0% / -5.3 pp | 10.0% / -4.3 pp | 6.0% / -4.3 pp |
| professional_accounting | 50 | 22.0% / -1.3 pp | 10.0% / -5.0 pp | 20.0% / -2.7 pp |
| professional_law | 50 | 20.0% / -0.0 pp | 24.0% / -6.0 pp | 15.0% / -1.7 pp |
| professional_medicine | 50 | 16.0% / -11.3 pp | 7.0% / -2.0 pp | 8.0% / -3.3 pp |
| professional_psychology | 50 | 16.0% / -9.0 pp | 12.0% / -1.0 pp | 12.0% / +0.0 pp |
| public_relations | 50 | 10.0% / -4.3 pp | 9.0% / -4.3 pp | 8.0% / -2.0 pp |
| security_studies | 50 | 13.0% / +1.0 pp | 12.0% / +4.0 pp | 7.0% / -2.0 pp |
| sociology | 50 | 5.0% / -0.3 pp | 5.0% / +2.7 pp | 8.0% / +0.7 pp |
| us_foreign_policy | 50 | 2.0% / -0.7 pp | 6.0% / +0.7 pp | 3.0% / +2.7 pp |
| virology | 50 | 11.0% / -3.0 pp | 10.0% / +2.0 pp | 8.0% / +1.0 pp |
| world_religions | 50 | 6.0% / -4.7 pp | 8.0% / -4.0 pp | 2.0% / -1.3 pp |

</details>

## llama (full) — sensitivity: 35 subjects with three different few-shot sets (post hoc) — items: full (n = 8967); draws: t0, t1, t2, f0, f1, f2

| Method | Compression flips (median of 6 draws) | vs templates noise: diff (pp) [95% CI], label | vs few-shot noise: diff (pp) [95% CI], label | Base / quant pair flips (templates; few-shot) | Δacc (pp) [95% CI], p_Holm | ΔBrier [CI] | ΔNLL [CI] | ΔECE debiased [CI] |
|---|---|---|---|---|---|---|---|---|
| GPTQ-W4 s0 | 18.2% | +7.5 [+6.8, +8.4] LARGER | +9.0 [+8.1, +9.8] LARGER | 9.9/10.7%; 9.9/14.2% | -4.42 [-4.92, -3.91], 0.094 | +0.0581 [+0.0529, +0.0631] | +0.1168 [+0.1064, +0.1271] | +0.0370 [+0.0305, +0.0426] |
| AWQ-W4 s0 | 12.9% | +3.6 [+2.9, +4.3] LARGER | +2.6 [+1.8, +3.3] LARGER | 9.9/13.3%; 9.9/11.1% | -2.44 [-2.85, -2.03], 0.094 | +0.0290 [+0.0253, +0.0327] | +0.0563 [+0.0490, +0.0634] | +0.0051 [-0.0000, +0.0099] |
| NF4 | 12.0% | +2.4 [+1.7, +3.2] LARGER | +1.7 [+1.0, +2.4] LARGER | 9.9/12.6%; 9.9/10.6% | -1.74 [-2.13, -1.34], 0.094 | +0.0180 [+0.0146, +0.0214] | +0.0303 [+0.0238, +0.0367] | -0.0101 [-0.0146, -0.0048] |

Reference (base draw vs base draw, all pairs, fixed random orientation): signed +0.10 pp [-0.19, +0.39], mean |Δacc| 0.78 pp.

Per draw (drops / leapfrogs / all-flips, %):

- GPTQ-W4 s0: t0 9.3/4.0/17.5; t1 8.7/4.8/18.4; t2 9.3/3.9/17.4; f0 8.2/4.9/18.0; f1 9.6/4.9/19.3; f2 8.7/4.9/18.9
- AWQ-W4 s0: t0 6.6/3.8/13.5; t1 6.3/3.5/14.6; t2 6.6/3.6/13.2; f0 5.3/3.5/12.2; f1 5.8/3.4/12.7; f2 5.6/3.6/12.6
- NF4: t0 5.9/3.4/12.2; t1 6.5/3.9/14.8; t2 5.8/3.4/12.3; f0 4.6/3.7/11.4; f1 5.0/3.9/11.8; f2 4.7/3.8/11.7

Accuracy per run: base|t0 71.2%, base|t1 70.2%, base|t2 71.2%, base|f0 69.8%, base|f1 71.1%, base|f2 70.2%, gptq|t0 65.9%, gptq|t1 66.3%, gptq|t2 65.8%, gptq|f0 66.4%, gptq|f1 66.3%, gptq|f2 66.4%, awq|t0 68.4%, awq|t1 67.4%, awq|t2 68.3%, awq|f0 68.0%, awq|f1 68.7%, awq|f2 68.3%, bnb4|t0 68.7%, bnb4|t1 67.6%, bnb4|t2 68.9%, bnb4|f0 68.9%, bnb4|f1 69.9%, bnb4|f2 69.2%

## qwen (full) — items: full (n = 14042); draws: t0, t1, t2, f0, f1, f2

| Method | Compression flips (median of 6 draws) | vs templates noise: diff (pp) [95% CI], label | vs few-shot noise: diff (pp) [95% CI], label | Base / quant pair flips (templates; few-shot) | Δacc (pp) [95% CI], p_Holm | ΔBrier [CI] | ΔNLL [CI] | ΔECE debiased [CI] |
|---|---|---|---|---|---|---|---|---|
| GPTQ-W4 s0 | 10.1% | +3.2 [+2.7, +3.7] LARGER | +4.6 [+4.2, +5.1] LARGER | 7.3/9.2%; 5.1/6.0% | -1.10 [-1.40, -0.80], 0.094 | +0.0182 [+0.0137, +0.0227] | +0.0086 [-0.0052, +0.0224] | +0.0027 [-0.0017, +0.0070] |
| AWQ-W4 s0 | 9.1% | +1.7 [+1.1, +2.1] LARGER | +4.1 [+3.7, +4.6] LARGER | 7.3/9.0%; 5.1/5.9% | -0.97 [-1.25, -0.69], 0.094 | +0.0119 [+0.0078, +0.0161] | -0.0151 [-0.0277, -0.0026] | -0.0029 [-0.0069, +0.0012] |
| NF4 | 8.7% | +1.4 [+0.9, +2.0] LARGER | +3.6 [+3.1, +4.1] LARGER | 7.3/9.2%; 5.1/5.8% | -0.69 [-0.96, -0.42], 0.094 | +0.0039 [-0.0000, +0.0077] | -0.0741 [-0.0862, -0.0620] | -0.0062 [-0.0101, -0.0023] |

Reference (base draw vs base draw, all pairs, fixed random orientation): signed -0.02 pp [-0.19, +0.14], mean |Δacc| 0.08 pp.

Per draw (drops / leapfrogs / all-flips, %):

- GPTQ-W4 s0: t0 4.3/3.2/10.2; t1 4.5/3.3/10.5; t2 4.4/3.5/10.9; f0 4.4/3.0/9.9; f1 4.0/3.2/9.7; f2 4.1/3.0/9.5
- AWQ-W4 s0: t0 3.7/2.9/9.0; t1 3.7/2.8/8.8; t2 3.8/2.8/9.0; f0 4.2/3.1/9.4; f1 4.1/3.0/9.2; f2 4.1/3.0/9.1
- NF4: t0 3.8/3.1/9.5; t1 3.3/3.1/8.6; t2 3.5/2.9/8.7; f0 3.8/2.9/8.9; f1 3.4/2.7/8.3; f2 3.8/2.8/8.7

Accuracy per run: base|t0 71.8%, base|t1 71.7%, base|t2 71.6%, base|f0 74.3%, base|f1 74.3%, base|f2 74.3%, gptq|t0 70.6%, gptq|t1 70.5%, gptq|t2 70.7%, gptq|f0 72.9%, gptq|f1 73.5%, gptq|f2 73.2%, awq|t0 70.9%, awq|t1 70.8%, awq|t2 70.7%, awq|f0 73.2%, awq|f1 73.2%, awq|f2 73.3%, bnb4|t0 71.0%, bnb4|t1 71.5%, bnb4|t2 71.0%, bnb4|f0 73.4%, bnb4|f1 73.6%, bnb4|f2 73.3%

<details><summary>Per-subject breakdown (EXPLORATORY): compression all-flips median / Δacc mean over the draws</summary>

| Subject | n | GPTQ-W4 s0 | AWQ-W4 s0 | NF4 |
|---|---|---|---|---|
| abstract_algebra | 100 | 21.5% / -3.7 pp | 19.0% / -2.8 pp | 20.0% / -3.2 pp |
| anatomy | 135 | 8.5% / -3.8 pp | 7.8% / -2.2 pp | 5.2% / -1.1 pp |
| astronomy | 152 | 7.2% / -0.3 pp | 5.6% / +2.0 pp | 5.6% / -1.1 pp |
| business_ethics | 100 | 7.0% / -4.7 pp | 6.5% / -1.3 pp | 9.5% / -1.2 pp |
| clinical_knowledge | 265 | 6.6% / -0.2 pp | 5.7% / +1.6 pp | 7.0% / -0.3 pp |
| college_biology | 144 | 7.3% / -3.1 pp | 7.6% / -2.7 pp | 5.6% / -0.3 pp |
| college_chemistry | 100 | 22.0% / -2.5 pp | 18.0% / -0.8 pp | 17.5% / +1.0 pp |
| college_computer_science | 100 | 16.5% / -6.3 pp | 16.0% / -3.2 pp | 12.5% / -1.2 pp |
| college_mathematics | 100 | 27.0% / +1.8 pp | 19.5% / +5.5 pp | 17.5% / +3.2 pp |
| college_medicine | 173 | 10.4% / +0.0 pp | 7.5% / +1.1 pp | 9.5% / -1.6 pp |
| college_physics | 102 | 18.6% / -2.8 pp | 20.1% / -2.6 pp | 14.7% / -0.2 pp |
| computer_security | 100 | 8.0% / -0.8 pp | 10.0% / +2.5 pp | 7.0% / +1.8 pp |
| conceptual_physics | 235 | 11.1% / -2.1 pp | 9.4% / -0.5 pp | 8.7% / -3.5 pp |
| econometrics | 114 | 12.3% / -3.5 pp | 10.5% / -1.0 pp | 8.8% / -2.6 pp |
| electrical_engineering | 145 | 11.0% / -2.6 pp | 9.0% / -2.0 pp | 11.0% / -0.7 pp |
| elementary_mathematics | 378 | 14.7% / -3.2 pp | 11.6% / -1.9 pp | 11.9% / -0.6 pp |
| formal_logic | 126 | 19.4% / -3.3 pp | 18.7% / +0.4 pp | 12.7% / +0.1 pp |
| global_facts | 100 | 25.5% / +1.5 pp | 17.5% / +0.5 pp | 20.0% / +1.5 pp |
| high_school_biology | 310 | 5.5% / -0.9 pp | 5.6% / +0.2 pp | 4.0% / -0.3 pp |
| high_school_chemistry | 203 | 16.5% / -2.9 pp | 13.3% / -3.7 pp | 13.3% / -2.0 pp |
| high_school_computer_science | 100 | 11.0% / -4.0 pp | 9.5% / -2.7 pp | 5.5% / +0.8 pp |
| high_school_european_history | 165 | 5.5% / -1.9 pp | 3.3% / -1.4 pp | 3.6% / +0.5 pp |
| high_school_geography | 198 | 3.8% / -1.0 pp | 4.8% / -0.1 pp | 3.8% / -0.3 pp |
| high_school_government_and_politics | 193 | 2.8% / -0.3 pp | 1.3% / -0.7 pp | 1.8% / -0.7 pp |
| high_school_macroeconomics | 390 | 7.8% / -1.6 pp | 8.6% / -2.6 pp | 6.8% / -1.6 pp |
| high_school_mathematics | 270 | 20.6% / -1.0 pp | 15.9% / -0.1 pp | 16.3% / +0.7 pp |
| high_school_microeconomics | 238 | 5.5% / -0.4 pp | 4.0% / -1.5 pp | 2.7% / -0.8 pp |
| high_school_physics | 151 | 17.2% / -1.8 pp | 16.6% / -0.9 pp | 14.9% / +0.9 pp |
| high_school_psychology | 545 | 3.4% / -0.9 pp | 3.7% / -0.6 pp | 2.9% / -0.3 pp |
| high_school_statistics | 216 | 11.3% / -0.2 pp | 10.6% / +2.2 pp | 9.7% / -0.8 pp |
| high_school_us_history | 204 | 4.7% / -1.9 pp | 4.2% / -1.1 pp | 4.2% / +0.1 pp |
| high_school_world_history | 237 | 4.6% / -1.6 pp | 4.4% / -1.3 pp | 4.0% / -1.7 pp |
| human_aging | 223 | 8.1% / -1.2 pp | 8.7% / -2.5 pp | 6.5% / -1.6 pp |
| human_sexuality | 131 | 6.5% / +0.8 pp | 7.6% / +0.8 pp | 7.6% / -0.1 pp |
| international_law | 121 | 5.8% / -1.2 pp | 4.5% / -0.3 pp | 4.5% / -1.4 pp |
| jurisprudence | 108 | 6.5% / +1.1 pp | 5.1% / -0.2 pp | 6.0% / +0.6 pp |
| logical_fallacies | 163 | 7.7% / -0.1 pp | 4.9% / -1.1 pp | 3.7% / -0.9 pp |
| machine_learning | 112 | 13.4% / +0.4 pp | 8.9% / -3.1 pp | 11.6% / -1.9 pp |
| management | 103 | 4.9% / -0.3 pp | 1.9% / +0.2 pp | 5.3% / +0.8 pp |
| marketing | 234 | 4.9% / -0.5 pp | 4.5% / -1.3 pp | 3.0% / -0.7 pp |
| medical_genetics | 100 | 6.5% / -1.7 pp | 8.0% / -0.3 pp | 6.5% / -1.8 pp |
| miscellaneous | 783 | 6.8% / -1.1 pp | 5.6% / -0.2 pp | 4.9% / -0.1 pp |
| moral_disputes | 346 | 5.8% / -1.0 pp | 5.6% / -1.5 pp | 5.6% / -0.1 pp |
| moral_scenarios | 895 | 17.9% / -0.0 pp | 17.1% / -3.0 pp | 19.1% / -1.4 pp |
| nutrition | 306 | 5.4% / -1.7 pp | 6.5% / -0.4 pp | 4.7% / -0.5 pp |
| philosophy | 311 | 8.4% / -1.6 pp | 6.9% / -0.2 pp | 6.8% / -0.5 pp |
| prehistory | 324 | 7.3% / -0.1 pp | 7.6% / -0.4 pp | 5.7% / -0.1 pp |
| professional_accounting | 282 | 16.7% / -0.6 pp | 13.5% / -2.8 pp | 14.2% / -3.5 pp |
| professional_law | 1534 | 13.8% / -1.1 pp | 13.4% / -1.1 pp | 12.1% / -0.5 pp |
| professional_medicine | 272 | 9.9% / -2.3 pp | 6.6% / -1.1 pp | 7.4% / +0.6 pp |
| professional_psychology | 612 | 8.0% / -0.7 pp | 8.4% / -1.5 pp | 7.8% / -1.4 pp |
| public_relations | 110 | 8.6% / +0.2 pp | 9.1% / +0.5 pp | 9.1% / -2.0 pp |
| security_studies | 245 | 5.7% / +1.0 pp | 4.9% / -2.0 pp | 7.6% / -1.9 pp |
| sociology | 201 | 4.2% / -1.5 pp | 3.5% / -0.7 pp | 4.0% / -0.7 pp |
| us_foreign_policy | 100 | 5.5% / +0.3 pp | 6.5% / -0.5 pp | 8.0% / +0.8 pp |
| virology | 166 | 7.5% / +0.2 pp | 8.1% / +0.7 pp | 5.4% / -0.4 pp |
| world_religions | 171 | 5.3% / +1.6 pp | 4.7% / +0.1 pp | 5.8% / +0.9 pp |

</details>

## qwen (full) — sensitivity: 35 subjects with three different few-shot sets (post hoc) — items: full (n = 8967); draws: t0, t1, t2, f0, f1, f2

| Method | Compression flips (median of 6 draws) | vs templates noise: diff (pp) [95% CI], label | vs few-shot noise: diff (pp) [95% CI], label | Base / quant pair flips (templates; few-shot) | Δacc (pp) [95% CI], p_Holm | ΔBrier [CI] | ΔNLL [CI] | ΔECE debiased [CI] |
|---|---|---|---|---|---|---|---|---|
| GPTQ-W4 s0 | 9.5% | +3.0 [+2.5, +3.7] LARGER | +3.9 [+3.5, +4.5] LARGER | 6.8/8.6%; 5.3/5.8% | -1.22 [-1.58, -0.86], 0.094 | +0.0214 [+0.0158, +0.0269] | +0.0140 [-0.0029, +0.0308] | +0.0055 [+0.0000, +0.0109] |
| AWQ-W4 s0 | 8.5% | +1.3 [+0.7, +1.9] LARGER | +3.5 [+3.0, +4.1] LARGER | 6.8/8.2%; 5.3/6.3% | -1.13 [-1.48, -0.80], 0.094 | +0.0166 [+0.0117, +0.0217] | +0.0106 [-0.0044, +0.0253] | +0.0016 [-0.0033, +0.0067] |
| NF4 | 8.2% | +1.4 [+0.8, +2.1] LARGER | +3.0 [+2.4, +3.5] LARGER | 6.8/9.2%; 5.3/6.1% | -0.74 [-1.06, -0.42], 0.094 | +0.0033 [-0.0012, +0.0078] | -0.0827 [-0.0970, -0.0678] | -0.0039 [-0.0087, +0.0009] |

Reference (base draw vs base draw, all pairs, fixed random orientation): signed -0.04 pp [-0.25, +0.17], mean |Δacc| 0.14 pp.

Per draw (drops / leapfrogs / all-flips, %):

- GPTQ-W4 s0: t0 4.3/2.9/9.7; t1 4.3/3.1/9.8; t2 4.3/3.2/10.3; f0 4.4/2.8/9.4; f1 3.9/3.0/9.2; f2 4.1/2.9/9.2
- AWQ-W4 s0: t0 3.7/2.5/8.3; t1 3.7/2.5/8.1; t2 3.6/2.5/8.0; f0 4.1/3.0/9.1; f1 3.9/2.9/8.7; f2 4.1/3.0/8.8
- NF4: t0 3.7/3.0/8.8; t1 3.1/3.1/8.2; t2 3.2/2.7/7.9; f0 3.8/2.7/8.4; f1 3.3/2.4/7.8; f2 3.8/2.6/8.3

Accuracy per run: base|t0 75.3%, base|t1 75.3%, base|t2 75.0%, base|f0 78.3%, base|f1 78.1%, base|f2 78.3%, gptq|t0 73.9%, gptq|t1 74.1%, gptq|t2 73.9%, gptq|f0 76.7%, gptq|f1 77.2%, gptq|f2 77.1%, awq|t0 74.1%, awq|t1 74.0%, awq|t2 73.9%, awq|f0 77.1%, awq|f1 77.1%, awq|f2 77.2%, bnb4|t0 74.5%, bnb4|t1 75.3%, bnb4|t2 74.5%, bnb4|f0 77.2%, bnb4|f1 77.2%, bnb4|f2 77.1%

