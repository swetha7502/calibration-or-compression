# Do compression effects exceed harmless evaluation noise? Results report

Generated 2026-11-05. Registered study: Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct. Amendment 3: Qwen2.5-7B-Instruct only.
**Confirmatory** = registered analysis (`docs/preregistration.md`, commit `5013c30`). **Exploratory** = amendments 1–3, with no confirmatory decisions.

## Summary

Compressing a 7B model to 4 bits flips 2.4–7.2% of items, far more than numeric noise from batch size (under 0.1% on average) and more than small random weight noise (0.15–2.8%). But it does not stand out against choices a researcher makes routinely. Swapping one set of three few-shot examples for another, or rewording the prompt, flipped 2.4–17.6% of items. Compression was within that noise in about two thirds of comparisons (9 of 15 for exemplars, 10 of 15 for templates) and beyond it in only a few (4 and 2). For GPTQ, quantizing again with a different calibration sample flips about as many items as quantizing at all. One difference remains: compression lowers accuracy slightly but consistently (14 of 15 cases, about 1 point), while exemplar swaps show no such direction. For calibration we mostly cannot say: the registered test was inconclusive in 28 of 30 units, and most exploratory comparisons were inconclusive too. These prompt results rest on one exemplar pair and one alternative template per task, on one model.

## Confirmatory results (registered; both models, token-mean scoring)

All decisions reproduce byte for byte from the registered code. Full tables: `results/supporting/registered_decision.md`.

| Hypothesis | Units | Outcome |
|---|---|---|
| H1: AllFlips above the numeric floor | 30 | **REAL in 30 of 30.** AllFlips 2.8–10.6%; floors 0.08–0.40% |
| H2/H3: ΔECE real or equivalent (±0.01) | 30 | **INCONCLUSIVE 28, EQUIVALENT 2, REAL 0.** The two equivalent units are bnb4 on hellaswag, one per model |
| H4.1: seed-to-seed AllFlips above the floor | 20 | **Above floor in 20 of 20** (1.5–10.8%) |
| H4.2: seed-to-seed \|ΔECE\| above the floor | 20 | Above floor in 11, not shown in 9 |
| H4.3: recipe noise vs method difference | 20 | Inconclusive in 18. RECIPE < METHOD in 2 (Llama hellaswag, GPTQ and AWQ) |

- **Plainly:** quantization changes predictions by far more than numeric noise. Whether it changes calibration by a meaningful amount (≥ 0.01 ECE) is unresolved, mainly because the intervals are wide.
- **Not blind for Qwen:** the superseded h3gauss Qwen results were seen before the re-run (Amendment 1). Llama stayed blind.

## Exploratory results on finished runs (amendments 1–2 and 3 section 8)

**Welch–Satterthwaite sensitivity (post hoc).** With Welch df, the seed-mean token ΔECE CI excludes 0 in 4 of 20 GPTQ/AWQ units, against 2 of 20 under the registered t(4). It changes no registered decision. Table: `results/supporting/welch_satterthwaite.md`.

**Numeric noise floor: small, not exactly zero.** Largest config-to-config values per benchmark and variant, raw scoring (`results/supporting/numeric_floor.md`):

| Source | Model | Flips, max pair | \|ΔECE\| debiased, max | Predictions changed / items |
|---|---|---|---|---|
| Batch size, base | Qwen | 0.17% | 0.0011 | 19 / 18026 |
| Batch size, quantized | Qwen | 0.27% | 0.0027 | 72 / 54078 |
| GPTQ kernel, Triton vs ExLlamaV2 | Qwen | 1.00% (5 of 500, openbookqa) | 0.0037 | 75 / 18026 |
| ExLlamaV2 repeats | Qwen | 0.00% | 0.00001 | 0 / 18026 |
| Batch size and attention, base | Llama | 0.40% | 0.0021 | 36 / 18026 |
| Batch size, quantized | Llama | 0.40% | 0.0022 | 57 / 54078 |

- The typical loglik shift across configs is about 1% of an item's decision gap or less (median ratio ≤ 0.012 for batch size, ≤ 0.029 for kernels), so only near-ties can flip.
- "~0" holds for batch size. A kernel change is several times larger, though still well below compression.
- No dtype contrast exists: the study is fp16 only.

**Post-hoc calibration correction (formerly arm T; raw scoring).** Does quantization ΔECE survive temperature scaling? (`results/supporting/posthoc_calibration_correction_*.md`)

| Model | Mean \|ΔECE\| before → after | CI excludes 0, before → after | Mean CI width before → after | Mean ECE before → after |
|---|---|---|---|---|
| Qwen | 0.0072 → 0.0049 | 6 → 0 of 15 | 0.019 → 0.029 | 0.261 → 0.062 |
| Llama | 0.0081 → 0.0061 | 7 → 0 of 15 | 0.019 → 0.027 | 0.239 → 0.069 |

- **No quantization ΔECE stays distinguishable from 0 after correction, but read this with care.** Point estimates shrink by only about a quarter to a third, and the CIs get about 50% wider, so part of the change is lost precision.
- **The correction is capped on two tasks.** T hit its pre-specified upper bound of 20 in every run of openbookqa and hellaswag, for both models, so those two are under-corrected and every run there got the same T. Six of the 13 "before" exclusions are hellaswag. The bound was not changed.
- Accuracy and flips are unchanged, as asserted in the code.

## Exploratory results: Amendment 3 (Qwen2.5-7B-Instruct, raw scoring)

Labels compare compression with one noise source. **beyond** = 95% CI of (compression − noise) above 0. **within** = CI below 0, or inside ±margin. **inconclusive** = otherwise. Unadjusted across several hundred comparisons.

**Label counts, flips, reference condition (15 benchmark × method cells; N3 has 10):**

| Noise source | beyond | within | inconclusive |
|---|---|---|---|
| N0 numeric (batch size) | 15 | 0 | 0 |
| N4 weight noise σ = 1e-4 | 15 | 0 | 0 |
| N4 weight noise σ = 5e-4 | 15 | 0 | 0 |
| N1 few-shot exemplars | 4 | 9 | 2 |
| N2 prompt template | 2 | 10 | 3 |
| N3 calibration seed: GPTQ | 0 | 1 | 4 |
| N3 calibration seed: AWQ | 5 | 0 | 0 |

**What the results show:**
- **Prompt choices match or exceed compression.** N1 and N2 are "beyond" mainly on arc_easy (N1) and boolq. On piqa, openbookqa and hellaswag, compression is almost always within them.
- **This holds under robustness checks.** With compression also measured in 3-shot (set A), N1 gives 1 beyond, 9 within, 5 inconclusive. Within the alternative template, N2 gives 2, 11, 2. With noise measured on the quantized model itself, N1 gives 3, 9, 3 and N2 gives 1, 10, 4. Token-mean scoring gives the same picture (N1 4, 9, 2; N2 2, 11, 2).
- **GPTQ seed noise is about as large as GPTQ itself** (for example 7.98% vs 7.15% on arc_easy), while AWQ's seed noise is about half of its compression effect. The rough size of this was known before filing, so N3 is post hoc. The two-seed version gives identical label counts.
- **Calibration is mostly unresolved.** For debiased |ΔECE|, 14 of 15 cells are inconclusive against N1 and 12 of 15 against N2. Only hellaswag, the largest task, gives much resolution: there, compression exceeds N0, N3 and N4.
- **After correction,** every debiased |ΔECE| comparison is inconclusive except two labeled within (Table B3). This adds no evidence of a difference.

**Direction, which flip counts hide (descriptive; not a pre-specified comparison).** Accuracy falls after compression in 14 of 15 cells (mean drop about 1 point; the exception is boolq bnb4, +0.5) and 12 of 15 within 3-shot set A. Drops exceed leapfrogs in those same 14 cells. N1's A/B labels have no direction to compare. So "as many flips as noise" does not mean "harmless": compression flips lean net negative.

**Where flips happen (Figure 2).** Most flips are items the base model barely decided: for GPTQ, 83–99% fall in the lowest three margin deciles, and none in the top decile. N1 and N2 mostly behave the same way, except on openbookqa, where they spread into confident items (about half in the lowest three deciles).

**Same items? (Figure 3.)** Overlap with compression-flipped items is far above chance for every source, but much of that is shared fragility, since all of them act on near-ties. Mean overlap (chance): N3 0.52 (0.05), N4 σ = 5e-4 0.46 (0.05), N2 0.41 (0.09), N1 0.24 (0.07). N0 and N4 σ = 1e-4 flip few items, so their values are noisy (0–1).

### Cautions

1. **N1 and N2 are single draws:** one exemplar pair and one alternative template per task. The CIs cover item sampling only, not which draw we got. Other draws could be larger or smaller.
2. **openbookqa N2 is not pure noise.** The alternative adds framing to a prompt that has none, and accuracy rises 6.0 points (0.348 → 0.408), with leapfrogs at twice the rate of drops. On the other tasks N2 moves base accuracy by under 1 point.
3. **Scale.** Amendment 3 uses raw scoring as specified, while the registered primary is token-mean. Raw scoring is poorly suited to long options (hellaswag accuracy 0.62 raw vs 0.80 token-mean; ECE about 0.35), and the sign of ΔECE can differ: hellaswag GPTQ seed-mean is +0.0097 raw and −0.0047 token-mean.
4. **ΔECE intervals are skewed.** Bootstrapped absolute differences are biased upward near 0, and the debiased estimator is floored at 0, so some point estimates sit near or even below the CI's lower end. Trust the labels more than the point estimates.
5. **"Beyond" is about the CI, not size.** With no multiplicity correction, about 2.5% of true nulls get the label.
6. **N4 σ is an absolute value, about 0.6% and 3% of weight RMS (0.0165).** It was not scaled to quantization error, which we did not measure, so 15 of 15 "beyond" says little by itself.
7. **Scope:** one model, one GPU type, no chat template.

N5 (item bootstrap, B = 10,000, seed 0, joint across runs) supplies all CIs here; it is not a comparator.

### Figures

![Figure 1](figures/figure1_flips_by_source.png)

![Figure 2, GPTQ](figures/figure2_margin_deciles_gptq.png)

AWQ and bnb4 versions: `figures/figure2_margin_deciles_awq.png`, `figures/figure2_margin_deciles_bnb4.png`.

![Figure 3](figures/figure3_overlap.png)

## What failed, was skipped, dropped or deviated

**Failed cells:** none in Amendment 3 (70 condition cells and 5 check cells, 0 OOM, 0 crash, 0 non-finite, 0 sync failures, 9.9 GPU-hours for the 70). Registered: boolq OOM at bs16 and bs32 on the base models, expected and registered.

**Dropped for budget:** nothing. All conditions ran, including full hellaswag.

| Item | What happened | Effect |
|---|---|---|
| boolq reference | bs4, not bs16: base bs16 is out of memory | All boolq conditions use bs4. Filed in Amendment 3 |
| N3 | Used existing seeds 1–4 instead of 2 new re-quantizations | No new quantization. Two-seed version also reported. Filed |
| bnb 8-bit | None in the main study; bnb4 (NF4) used | Filed |
| "Compression within N2 default" | Identical to the reference, so not a separate check | Replaced by compression within the N2 alternative. Filed |
| ECE | Debiased as specified; registered primary is L1 | Both reported |
| Margins | Brier 0.01 and NLL 0.02 had no registered basis | Set at filing, before results |
| First queue launch | Stopped at its own safety check (`pgrep` matched the shell's command text) | Nothing ran; relaunched minutes later |
| Figures | matplotlib not in the eval env | Separate pinned env `envs/report`; evaluation env untouched |
| **Analysis delay** | Two bugs in my chain script: a tmux prefix match made it wait on itself for ~38 h, then a bare `wait` hung ~2 h | **The report missed Thursday 18:00.** No effect on data or parameters. Fixed in `f18603a` and `1c29816` |
| Analysis code timing | Written after filing, before any Amendment 3 result existed. Tested on a synthetic tree built on registered reference cells (B = 200), which showed arc_easy and openbookqa compression and N3 flips | Disclosed; code not changed after results |
| Correction bound | T hit 20 on openbookqa and hellaswag | Amendment 2's bound kept; reported as a limitation |

Every Amendment 3 run used commit `afc784d`, clean. Before the runs, re-running registered cells with the modified `run_eval.py` gave bit-identical output for all 4 model types. Flip rates for GPTQ, N1 and N2 were independently recomputed from raw logliks and matched on all 5 tasks. `docs/preregistration.md` and `src/prereg_analysis.py` are byte-identical to `5013c30`.

---

## Table A. Flips: compression vs each noise source

Each noise cell: rate [95% CI], then the label for compression relative to that source. Reference condition, raw scoring. N1 and N2 noise on base.

### A1. Flips (correctness changed)

| benchmark | method | compression | N0 numeric | N1 exemplars | N2 template | N3 calib. seed | N4 σ=1e-4 | N4 σ=5e-4 |
|---|---|---|---|---|---|---|---|---|
| arc_easy | gptq | 7.15% [6.10, 8.21] | 0.08% [0.02, 0.17] **beyond** | 4.80% [3.96, 5.64] **beyond** | 8.08% [6.99, 9.22] **inconclusive** | 7.98% [7.14, 8.84] **inconclusive** | 0.63% [0.34, 0.97] **beyond** | 2.78% [2.15, 3.45] **beyond** |
| arc_easy | awq | 6.65% [5.68, 7.66] | 0.08% [0.02, 0.17] **beyond** | 4.80% [3.96, 5.64] **beyond** | 8.08% [6.99, 9.22] **within** | 3.20% [2.67, 3.75] **beyond** | 0.63% [0.34, 0.97] **beyond** | 2.78% [2.15, 3.45] **beyond** |
| arc_easy | bnb4 | 6.86% [5.85, 7.87] | 0.08% [0.02, 0.17] **beyond** | 4.80% [3.96, 5.64] **beyond** | 8.08% [6.99, 9.22] **inconclusive** | n/a (no calibration) | 0.63% [0.34, 0.97] **beyond** | 2.78% [2.15, 3.45] **beyond** |
| boolq | gptq | 4.19% [3.52, 4.89] | 0.06% [0.00, 0.15] **beyond** | 2.84% [2.29, 3.43] **beyond** | 2.42% [1.90, 2.97] **beyond** | 4.66% [4.12, 5.23] **inconclusive** | 0.15% [0.03, 0.31] **beyond** | 1.01% [0.67, 1.38] **beyond** |
| boolq | awq | 3.15% [2.57, 3.79] | 0.06% [0.00, 0.15] **beyond** | 2.84% [2.29, 3.43] **inconclusive** | 2.42% [1.90, 2.97] **beyond** | 1.64% [1.32, 2.00] **beyond** | 0.15% [0.03, 0.31] **beyond** | 1.01% [0.67, 1.38] **beyond** |
| boolq | bnb4 | 2.78% [2.23, 3.36] | 0.06% [0.00, 0.15] **beyond** | 2.84% [2.29, 3.43] **within** | 2.42% [1.90, 2.97] **inconclusive** | n/a (no calibration) | 0.15% [0.03, 0.31] **beyond** | 1.01% [0.67, 1.38] **beyond** |
| piqa | gptq | 6.15% [5.06, 7.29] | 0.00% [0.00, 0.00] **beyond** | 8.38% [7.13, 9.63] **within** | 8.43% [7.18, 9.74] **within** | 6.66% [5.78, 7.59] **inconclusive** | 0.22% [0.05, 0.44] **beyond** | 2.12% [1.47, 2.78] **beyond** |
| piqa | awq | 5.98% [4.90, 7.07] | 0.00% [0.00, 0.00] **beyond** | 8.38% [7.13, 9.63] **within** | 8.43% [7.18, 9.74] **within** | 3.03% [2.43, 3.66] **beyond** | 0.22% [0.05, 0.44] **beyond** | 2.12% [1.47, 2.78] **beyond** |
| piqa | bnb4 | 5.17% [4.19, 6.20] | 0.00% [0.00, 0.00] **beyond** | 8.38% [7.13, 9.63] **within** | 8.43% [7.18, 9.74] **within** | n/a (no calibration) | 0.22% [0.05, 0.44] **beyond** | 2.12% [1.47, 2.78] **beyond** |
| openbookqa | gptq | 7.00% [4.80, 9.20] | 0.00% [0.00, 0.00] **beyond** | 10.00% [7.40, 12.60] **inconclusive** | 17.60% [14.40, 21.00] **within** | 7.05% [5.35, 8.90] **inconclusive** | 0.20% [0.00, 0.60] **beyond** | 2.60% [1.20, 4.00] **beyond** |
| openbookqa | awq | 5.40% [3.40, 7.40] | 0.00% [0.00, 0.00] **beyond** | 10.00% [7.40, 12.60] **within** | 17.60% [14.40, 21.00] **within** | 2.80% [1.75, 3.95] **beyond** | 0.20% [0.00, 0.60] **beyond** | 2.60% [1.20, 4.00] **beyond** |
| openbookqa | bnb4 | 4.60% [2.80, 6.40] | 0.00% [0.00, 0.00] **beyond** | 10.00% [7.40, 12.60] **within** | 17.60% [14.40, 21.00] **within** | n/a (no calibration) | 0.20% [0.00, 0.60] **beyond** | 2.60% [1.20, 4.00] **beyond** |
| hellaswag | gptq | 3.01% [2.67, 3.35] | 0.05% [0.02, 0.08] **beyond** | 5.56% [5.12, 6.01] **within** | 5.02% [4.59, 5.45] **within** | 2.90% [2.65, 3.16] **within** | 0.21% [0.13, 0.30] **beyond** | 1.15% [0.94, 1.35] **beyond** |
| hellaswag | awq | 2.84% [2.52, 3.17] | 0.05% [0.02, 0.08] **beyond** | 5.56% [5.12, 6.01] **within** | 5.02% [4.59, 5.45] **within** | 1.31% [1.14, 1.48] **beyond** | 0.21% [0.13, 0.30] **beyond** | 1.15% [0.94, 1.35] **beyond** |
| hellaswag | bnb4 | 2.45% [2.16, 2.75] | 0.05% [0.02, 0.08] **beyond** | 5.56% [5.12, 6.01] **within** | 5.02% [4.59, 5.45] **within** | n/a (no calibration) | 0.21% [0.13, 0.30] **beyond** | 1.15% [0.94, 1.35] **beyond** |

### A2. AllFlips (predicted option changed)

| benchmark | method | compression | N0 numeric | N1 exemplars | N2 template | N3 calib. seed | N4 σ=1e-4 | N4 σ=5e-4 |
|---|---|---|---|---|---|---|---|---|
| arc_easy | gptq | 9.18% [8.00, 10.35] | 0.11% [0.02, 0.22] **beyond** | 5.93% [5.01, 6.90] **beyond** | 9.72% [8.54, 10.94] **inconclusive** | 9.90% [8.98, 10.87] **inconclusive** | 1.01% [0.63, 1.43] **beyond** | 3.54% [2.82, 4.29] **beyond** |
| arc_easy | awq | 8.46% [7.37, 9.60] | 0.11% [0.02, 0.22] **beyond** | 5.93% [5.01, 6.90] **beyond** | 9.72% [8.54, 10.94] **inconclusive** | 4.15% [3.54, 4.78] **beyond** | 1.01% [0.63, 1.43] **beyond** | 3.54% [2.82, 4.29] **beyond** |
| arc_easy | bnb4 | 8.50% [7.37, 9.64] | 0.11% [0.02, 0.22] **beyond** | 5.93% [5.01, 6.90] **beyond** | 9.72% [8.54, 10.94] **inconclusive** | n/a (no calibration) | 1.01% [0.63, 1.43] **beyond** | 3.54% [2.82, 4.29] **beyond** |
| boolq | gptq | 4.19% [3.52, 4.89] | 0.06% [0.00, 0.15] **beyond** | 2.84% [2.29, 3.43] **beyond** | 2.42% [1.90, 2.97] **beyond** | 4.66% [4.12, 5.23] **inconclusive** | 0.15% [0.03, 0.31] **beyond** | 1.01% [0.67, 1.38] **beyond** |
| boolq | awq | 3.15% [2.57, 3.79] | 0.06% [0.00, 0.15] **beyond** | 2.84% [2.29, 3.43] **inconclusive** | 2.42% [1.90, 2.97] **beyond** | 1.64% [1.32, 2.00] **beyond** | 0.15% [0.03, 0.31] **beyond** | 1.01% [0.67, 1.38] **beyond** |
| boolq | bnb4 | 2.78% [2.23, 3.36] | 0.06% [0.00, 0.15] **beyond** | 2.84% [2.29, 3.43] **within** | 2.42% [1.90, 2.97] **inconclusive** | n/a (no calibration) | 0.15% [0.03, 0.31] **beyond** | 1.01% [0.67, 1.38] **beyond** |
| piqa | gptq | 6.15% [5.06, 7.29] | 0.00% [0.00, 0.00] **beyond** | 8.38% [7.13, 9.63] **within** | 8.43% [7.18, 9.74] **within** | 6.66% [5.78, 7.59] **inconclusive** | 0.22% [0.05, 0.44] **beyond** | 2.12% [1.47, 2.78] **beyond** |
| piqa | awq | 5.98% [4.90, 7.07] | 0.00% [0.00, 0.00] **beyond** | 8.38% [7.13, 9.63] **within** | 8.43% [7.18, 9.74] **within** | 3.03% [2.43, 3.66] **beyond** | 0.22% [0.05, 0.44] **beyond** | 2.12% [1.47, 2.78] **beyond** |
| piqa | bnb4 | 5.17% [4.19, 6.20] | 0.00% [0.00, 0.00] **beyond** | 8.38% [7.13, 9.63] **within** | 8.43% [7.18, 9.74] **within** | n/a (no calibration) | 0.22% [0.05, 0.44] **beyond** | 2.12% [1.47, 2.78] **beyond** |
| openbookqa | gptq | 12.20% [9.40, 15.20] | 0.00% [0.00, 0.00] **beyond** | 15.80% [12.60, 19.00] **inconclusive** | 31.00% [27.00, 35.20] **within** | 12.65% [10.45, 15.00] **inconclusive** | 0.40% [0.00, 1.00] **beyond** | 3.80% [2.20, 5.60] **beyond** |
| openbookqa | awq | 10.80% [8.20, 13.60] | 0.00% [0.00, 0.00] **beyond** | 15.80% [12.60, 19.00] **within** | 31.00% [27.00, 35.20] **within** | 5.05% [3.70, 6.55] **beyond** | 0.40% [0.00, 1.00] **beyond** | 3.80% [2.20, 5.60] **beyond** |
| openbookqa | bnb4 | 10.00% [7.40, 12.80] | 0.00% [0.00, 0.00] **beyond** | 15.80% [12.60, 19.00] **within** | 31.00% [27.00, 35.20] **within** | n/a (no calibration) | 0.40% [0.00, 1.00] **beyond** | 3.80% [2.20, 5.60] **beyond** |
| hellaswag | gptq | 3.87% [3.50, 4.25] | 0.06% [0.03, 0.10] **beyond** | 7.17% [6.67, 7.67] **within** | 6.55% [6.07, 7.03] **within** | 3.86% [3.57, 4.16] **within** | 0.25% [0.16, 0.35] **beyond** | 1.43% [1.20, 1.66] **beyond** |
| hellaswag | awq | 3.60% [3.25, 3.97] | 0.06% [0.03, 0.10] **beyond** | 7.17% [6.67, 7.67] **within** | 6.55% [6.07, 7.03] **within** | 1.77% [1.56, 1.97] **beyond** | 0.25% [0.16, 0.35] **beyond** | 1.43% [1.20, 1.66] **beyond** |
| hellaswag | bnb4 | 3.30% [2.96, 3.64] | 0.06% [0.03, 0.10] **beyond** | 7.17% [6.67, 7.67] **within** | 6.55% [6.07, 7.03] **within** | n/a (no calibration) | 0.25% [0.16, 0.35] **beyond** | 1.43% [1.20, 1.66] **beyond** |

## Table B. |ΔECE|: compression vs each noise source

### B1. |ΔECE|, debiased (15 equal-mass bins)

| benchmark | method | compression | N0 numeric | N1 exemplars | N2 template | N3 calib. seed | N4 σ=1e-4 | N4 σ=5e-4 |
|---|---|---|---|---|---|---|---|---|
| arc_easy | gptq | 0.0050 [0.0004, 0.0224] | 0.0006 [0.0002, 0.0018] **inconclusive** | 0.0112 [0.0007, 0.0280] **inconclusive** | 0.0198 [0.0020, 0.0360] **inconclusive** | 0.0036 [0.0026, 0.0158] **inconclusive** | 0.0003 [0.0001, 0.0056] **inconclusive** | 0.0037 [0.0002, 0.0129] **inconclusive** |
| arc_easy | awq | 0.0026 [0.0003, 0.0196] | 0.0006 [0.0002, 0.0018] **inconclusive** | 0.0112 [0.0007, 0.0280] **inconclusive** | 0.0198 [0.0020, 0.0360] **inconclusive** | 0.0024 [0.0020, 0.0124] **inconclusive** | 0.0003 [0.0001, 0.0056] **inconclusive** | 0.0037 [0.0002, 0.0129] **inconclusive** |
| arc_easy | bnb4 | 0.0077 [0.0004, 0.0240] | 0.0006 [0.0002, 0.0018] **inconclusive** | 0.0112 [0.0007, 0.0280] **inconclusive** | 0.0198 [0.0020, 0.0360] **inconclusive** | n/a (no calibration) | 0.0003 [0.0001, 0.0056] **inconclusive** | 0.0037 [0.0002, 0.0129] **inconclusive** |
| boolq | gptq | 0.0030 [0.0002, 0.0157] | 0.0007 [0.0000, 0.0028] **inconclusive** | 0.0052 [0.0002, 0.0161] **inconclusive** | 0.0028 [0.0002, 0.0134] **inconclusive** | 0.0081 [0.0037, 0.0151] **inconclusive** | 0.0018 [0.0001, 0.0044] **inconclusive** | 0.0025 [0.0002, 0.0112] **inconclusive** |
| boolq | awq | 0.0115 [0.0009, 0.0240] | 0.0007 [0.0000, 0.0028] **inconclusive** | 0.0052 [0.0002, 0.0161] **inconclusive** | 0.0028 [0.0002, 0.0134] **inconclusive** | 0.0022 [0.0015, 0.0084] **inconclusive** | 0.0018 [0.0001, 0.0044] **inconclusive** | 0.0025 [0.0002, 0.0112] **inconclusive** |
| boolq | bnb4 | 0.0098 [0.0007, 0.0218] | 0.0007 [0.0000, 0.0028] **inconclusive** | 0.0052 [0.0002, 0.0161] **inconclusive** | 0.0028 [0.0002, 0.0134] **inconclusive** | n/a (no calibration) | 0.0018 [0.0001, 0.0044] **inconclusive** | 0.0025 [0.0002, 0.0112] **inconclusive** |
| piqa | gptq | 0.0041 [0.0003, 0.0193] | 0.0005 [0.0002, 0.0017] **inconclusive** | 0.0154 [0.0010, 0.0320] **inconclusive** | 0.0050 [0.0003, 0.0231] **inconclusive** | 0.0036 [0.0027, 0.0142] **inconclusive** | 0.0004 [0.0001, 0.0049] **inconclusive** | 0.0005 [0.0001, 0.0088] **inconclusive** |
| piqa | awq | 0.0159 [0.0023, 0.0307] | 0.0005 [0.0002, 0.0017] **beyond** | 0.0154 [0.0010, 0.0320] **inconclusive** | 0.0050 [0.0003, 0.0231] **inconclusive** | 0.0033 [0.0021, 0.0107] **inconclusive** | 0.0004 [0.0001, 0.0049] **inconclusive** | 0.0005 [0.0001, 0.0088] **inconclusive** |
| piqa | bnb4 | 0.0058 [0.0003, 0.0198] | 0.0005 [0.0002, 0.0017] **inconclusive** | 0.0154 [0.0010, 0.0320] **inconclusive** | 0.0050 [0.0003, 0.0231] **inconclusive** | n/a (no calibration) | 0.0004 [0.0001, 0.0049] **inconclusive** | 0.0005 [0.0001, 0.0088] **inconclusive** |
| openbookqa | gptq | 0.0143 [0.0008, 0.0336] | 0.0003 [0.0001, 0.0028] **inconclusive** | 0.0060 [0.0005, 0.0353] **inconclusive** | 0.0202 [0.0011, 0.0586] **inconclusive** | 0.0130 [0.0046, 0.0315] **inconclusive** | 0.0024 [0.0001, 0.0074] **inconclusive** | 0.0052 [0.0002, 0.0164] **inconclusive** |
| openbookqa | awq | 0.0044 [0.0003, 0.0249] | 0.0003 [0.0001, 0.0028] **inconclusive** | 0.0060 [0.0005, 0.0353] **inconclusive** | 0.0202 [0.0011, 0.0586] **inconclusive** | 0.0063 [0.0036, 0.0185] **inconclusive** | 0.0024 [0.0001, 0.0074] **inconclusive** | 0.0052 [0.0002, 0.0164] **inconclusive** |
| openbookqa | bnb4 | 0.0154 [0.0008, 0.0322] | 0.0003 [0.0001, 0.0028] **inconclusive** | 0.0060 [0.0005, 0.0353] **inconclusive** | 0.0202 [0.0011, 0.0586] **inconclusive** | n/a (no calibration) | 0.0024 [0.0001, 0.0074] **inconclusive** | 0.0052 [0.0002, 0.0164] **inconclusive** |
| hellaswag | gptq | 0.0097 [0.0062, 0.0143] | 0.0002 [0.0001, 0.0005] **beyond** | 0.0104 [0.0048, 0.0163] **within** | 0.0017 [0.0001, 0.0076] **beyond** | 0.0015 [0.0007, 0.0048] **beyond** | 0.0004 [0.0000, 0.0013] **beyond** | 0.0005 [0.0000, 0.0027] **beyond** |
| hellaswag | awq | 0.0053 [0.0016, 0.0097] | 0.0002 [0.0001, 0.0005] **beyond** | 0.0104 [0.0048, 0.0163] **inconclusive** | 0.0017 [0.0001, 0.0076] **within** | 0.0007 [0.0004, 0.0028] **beyond** | 0.0004 [0.0000, 0.0013] **beyond** | 0.0005 [0.0000, 0.0027] **beyond** |
| hellaswag | bnb4 | 0.0059 [0.0025, 0.0098] | 0.0002 [0.0001, 0.0005] **beyond** | 0.0104 [0.0048, 0.0163] **inconclusive** | 0.0017 [0.0001, 0.0076] **within** | n/a (no calibration) | 0.0004 [0.0000, 0.0013] **beyond** | 0.0005 [0.0000, 0.0027] **beyond** |

### B2. |ΔECE|, L1 (the registered primary estimator)

| benchmark | method | compression | N0 numeric | N1 exemplars | N2 template | N3 calib. seed | N4 σ=1e-4 | N4 σ=5e-4 |
|---|---|---|---|---|---|---|---|---|
| arc_easy | gptq | 0.0035 [0.0002, 0.0149] | 0.0004 [0.0001, 0.0013] **inconclusive** | 0.0070 [0.0005, 0.0163] **inconclusive** | 0.0069 [0.0003, 0.0188] **inconclusive** | 0.0042 [0.0022, 0.0134] **inconclusive** | 0.0004 [0.0001, 0.0039] **inconclusive** | 0.0047 [0.0003, 0.0118] **inconclusive** |
| arc_easy | awq | 0.0042 [0.0002, 0.0159] | 0.0004 [0.0001, 0.0013] **inconclusive** | 0.0070 [0.0005, 0.0163] **inconclusive** | 0.0069 [0.0003, 0.0188] **inconclusive** | 0.0019 [0.0015, 0.0073] **inconclusive** | 0.0004 [0.0001, 0.0039] **inconclusive** | 0.0047 [0.0003, 0.0118] **inconclusive** |
| arc_easy | bnb4 | 0.0093 [0.0007, 0.0208] | 0.0004 [0.0001, 0.0013] **beyond** | 0.0070 [0.0005, 0.0163] **inconclusive** | 0.0069 [0.0003, 0.0188] **inconclusive** | n/a (no calibration) | 0.0004 [0.0001, 0.0039] **inconclusive** | 0.0047 [0.0003, 0.0118] **inconclusive** |
| boolq | gptq | 0.0047 [0.0003, 0.0119] | 0.0006 [0.0000, 0.0016] **inconclusive** | 0.0025 [0.0001, 0.0083] **within** | 0.0034 [0.0002, 0.0088] **inconclusive** | 0.0038 [0.0022, 0.0079] **within** | 0.0010 [0.0001, 0.0024] **inconclusive** | 0.0030 [0.0002, 0.0067] **inconclusive** |
| boolq | awq | 0.0074 [0.0012, 0.0138] | 0.0006 [0.0000, 0.0016] **beyond** | 0.0025 [0.0001, 0.0083] **inconclusive** | 0.0034 [0.0002, 0.0088] **inconclusive** | 0.0013 [0.0009, 0.0044] **inconclusive** | 0.0010 [0.0001, 0.0024] **beyond** | 0.0030 [0.0002, 0.0067] **inconclusive** |
| boolq | bnb4 | 0.0062 [0.0007, 0.0122] | 0.0006 [0.0000, 0.0016] **beyond** | 0.0025 [0.0001, 0.0083] **within** | 0.0034 [0.0002, 0.0088] **within** | n/a (no calibration) | 0.0010 [0.0001, 0.0024] **inconclusive** | 0.0030 [0.0002, 0.0067] **within** |
| piqa | gptq | 0.0085 [0.0005, 0.0193] | 0.0001 [0.0000, 0.0011] **beyond** | 0.0090 [0.0005, 0.0219] **inconclusive** | 0.0056 [0.0003, 0.0195] **inconclusive** | 0.0042 [0.0025, 0.0116] **inconclusive** | 0.0007 [0.0000, 0.0033] **inconclusive** | 0.0009 [0.0001, 0.0075] **inconclusive** |
| piqa | awq | 0.0157 [0.0040, 0.0263] | 0.0001 [0.0000, 0.0011] **beyond** | 0.0090 [0.0005, 0.0219] **inconclusive** | 0.0056 [0.0003, 0.0195] **inconclusive** | 0.0044 [0.0024, 0.0087] **inconclusive** | 0.0007 [0.0000, 0.0033] **beyond** | 0.0009 [0.0001, 0.0075] **beyond** |
| piqa | bnb4 | 0.0094 [0.0008, 0.0194] | 0.0001 [0.0000, 0.0011] **beyond** | 0.0090 [0.0005, 0.0219] **inconclusive** | 0.0056 [0.0003, 0.0195] **inconclusive** | n/a (no calibration) | 0.0007 [0.0000, 0.0033] **inconclusive** | 0.0009 [0.0001, 0.0075] **inconclusive** |
| openbookqa | gptq | 0.0126 [0.0007, 0.0367] | 0.0001 [0.0000, 0.0002] **beyond** | 0.0073 [0.0005, 0.0369] **inconclusive** | 0.0217 [0.0011, 0.0608] **inconclusive** | 0.0195 [0.0056, 0.0369] **inconclusive** | 0.0021 [0.0000, 0.0065] **inconclusive** | 0.0055 [0.0003, 0.0205] **inconclusive** |
| openbookqa | awq | 0.0012 [0.0003, 0.0254] | 0.0001 [0.0000, 0.0002] **beyond** | 0.0073 [0.0005, 0.0369] **inconclusive** | 0.0217 [0.0011, 0.0608] **inconclusive** | 0.0112 [0.0058, 0.0218] **inconclusive** | 0.0021 [0.0000, 0.0065] **inconclusive** | 0.0055 [0.0003, 0.0205] **inconclusive** |
| openbookqa | bnb4 | 0.0075 [0.0004, 0.0287] | 0.0001 [0.0000, 0.0002] **beyond** | 0.0073 [0.0005, 0.0369] **inconclusive** | 0.0217 [0.0011, 0.0608] **inconclusive** | n/a (no calibration) | 0.0021 [0.0000, 0.0065] **inconclusive** | 0.0055 [0.0003, 0.0205] **inconclusive** |
| hellaswag | gptq | 0.0115 [0.0078, 0.0151] | 0.0002 [0.0001, 0.0005] **beyond** | 0.0121 [0.0074, 0.0171] **within** | 0.0029 [0.0002, 0.0076] **beyond** | 0.0022 [0.0010, 0.0050] **beyond** | 0.0002 [0.0000, 0.0011] **beyond** | 0.0001 [0.0000, 0.0026] **beyond** |
| hellaswag | awq | 0.0073 [0.0036, 0.0110] | 0.0002 [0.0001, 0.0005] **beyond** | 0.0121 [0.0074, 0.0171] **inconclusive** | 0.0029 [0.0002, 0.0076] **within** | 0.0010 [0.0004, 0.0029] **beyond** | 0.0002 [0.0000, 0.0011] **beyond** | 0.0001 [0.0000, 0.0026] **beyond** |
| hellaswag | bnb4 | 0.0075 [0.0042, 0.0108] | 0.0002 [0.0001, 0.0005] **beyond** | 0.0121 [0.0074, 0.0171] **inconclusive** | 0.0029 [0.0002, 0.0076] **within** | n/a (no calibration) | 0.0002 [0.0000, 0.0011] **beyond** | 0.0001 [0.0000, 0.0026] **beyond** |

### B3. |ΔECE| debiased after post-hoc calibration correction

| benchmark | method | compression | N0 numeric | N1 exemplars | N2 template | N3 calib. seed | N4 σ=1e-4 | N4 σ=5e-4 |
|---|---|---|---|---|---|---|---|---|
| arc_easy | gptq | 0.0134 [0.0005, 0.0271] | 0.0009 [0.0004, 0.0035] **inconclusive** | 0.0058 [0.0003, 0.0225] **inconclusive** | 0.0317 [0.0081, 0.0458] **inconclusive** | 0.0135 [0.0038, 0.0259] **inconclusive** | 0.0013 [0.0001, 0.0094] **inconclusive** | 0.0021 [0.0002, 0.0150] **inconclusive** |
| arc_easy | awq | 0.0018 [0.0003, 0.0197] | 0.0009 [0.0004, 0.0035] **inconclusive** | 0.0058 [0.0003, 0.0225] **inconclusive** | 0.0317 [0.0081, 0.0458] **inconclusive** | 0.0037 [0.0021, 0.0115] **inconclusive** | 0.0013 [0.0001, 0.0094] **inconclusive** | 0.0021 [0.0002, 0.0150] **inconclusive** |
| arc_easy | bnb4 | 0.0067 [0.0004, 0.0243] | 0.0009 [0.0004, 0.0035] **inconclusive** | 0.0058 [0.0003, 0.0225] **inconclusive** | 0.0317 [0.0081, 0.0458] **inconclusive** | n/a (no calibration) | 0.0013 [0.0001, 0.0094] **inconclusive** | 0.0021 [0.0002, 0.0150] **inconclusive** |
| boolq | gptq | 0.0028 [0.0004, 0.0285] | 0.0007 [0.0000, 0.0072] **inconclusive** | 0.0065 [0.0003, 0.0270] **inconclusive** | 0.0148 [0.0003, 0.0301] **inconclusive** | 0.0128 [0.0039, 0.0245] **inconclusive** | 0.0057 [0.0000, 0.0130] **inconclusive** | 0.0066 [0.0003, 0.0261] **inconclusive** |
| boolq | awq | 0.0036 [0.0004, 0.0284] | 0.0007 [0.0000, 0.0072] **inconclusive** | 0.0065 [0.0003, 0.0270] **inconclusive** | 0.0148 [0.0003, 0.0301] **inconclusive** | 0.0083 [0.0026, 0.0203] **inconclusive** | 0.0057 [0.0000, 0.0130] **inconclusive** | 0.0066 [0.0003, 0.0261] **inconclusive** |
| boolq | bnb4 | 0.0040 [0.0004, 0.0333] | 0.0007 [0.0000, 0.0072] **inconclusive** | 0.0065 [0.0003, 0.0270] **inconclusive** | 0.0148 [0.0003, 0.0301] **inconclusive** | n/a (no calibration) | 0.0057 [0.0000, 0.0130] **inconclusive** | 0.0066 [0.0003, 0.0261] **inconclusive** |
| piqa | gptq | 0.0119 [0.0006, 0.0236] | 0.0001 [0.0002, 0.0019] **inconclusive** | 0.0014 [0.0002, 0.0165] **inconclusive** | 0.0011 [0.0002, 0.0171] **inconclusive** | 0.0079 [0.0026, 0.0163] **inconclusive** | 0.0002 [0.0001, 0.0048] **inconclusive** | 0.0009 [0.0001, 0.0101] **inconclusive** |
| piqa | awq | 0.0062 [0.0003, 0.0187] | 0.0001 [0.0002, 0.0019] **inconclusive** | 0.0014 [0.0002, 0.0165] **inconclusive** | 0.0011 [0.0002, 0.0171] **inconclusive** | 0.0021 [0.0013, 0.0095] **inconclusive** | 0.0002 [0.0001, 0.0048] **inconclusive** | 0.0009 [0.0001, 0.0101] **inconclusive** |
| piqa | bnb4 | 0.0026 [0.0002, 0.0149] | 0.0001 [0.0002, 0.0019] **inconclusive** | 0.0014 [0.0002, 0.0165] **inconclusive** | 0.0011 [0.0002, 0.0171] **inconclusive** | n/a (no calibration) | 0.0002 [0.0001, 0.0048] **inconclusive** | 0.0009 [0.0001, 0.0101] **inconclusive** |
| openbookqa | gptq | 0.0258 [0.0009, 0.0773] | 0.0060 [0.0000, 0.0128] **inconclusive** | 0.0251 [0.0011, 0.0763] **inconclusive** | 0.0204 [0.0011, 0.0869] **inconclusive** | 0.0220 [0.0081, 0.0649] **inconclusive** | 0.0211 [0.0003, 0.0365] **inconclusive** | 0.0113 [0.0008, 0.0653] **inconclusive** |
| openbookqa | awq | 0.0721 [0.0010, 0.0872] | 0.0060 [0.0000, 0.0128] **inconclusive** | 0.0251 [0.0011, 0.0763] **inconclusive** | 0.0204 [0.0011, 0.0869] **inconclusive** | 0.0424 [0.0077, 0.0640] **inconclusive** | 0.0211 [0.0003, 0.0365] **inconclusive** | 0.0113 [0.0008, 0.0653] **inconclusive** |
| openbookqa | bnb4 | 0.0033 [0.0009, 0.0729] | 0.0060 [0.0000, 0.0128] **inconclusive** | 0.0251 [0.0011, 0.0763] **inconclusive** | 0.0204 [0.0011, 0.0869] **inconclusive** | n/a (no calibration) | 0.0211 [0.0003, 0.0365] **inconclusive** | 0.0113 [0.0008, 0.0653] **inconclusive** |
| hellaswag | gptq | 0.0015 [0.0002, 0.0115] | 0.0003 [0.0002, 0.0015] **inconclusive** | 0.0046 [0.0002, 0.0142] **inconclusive** | 0.0054 [0.0003, 0.0163] **inconclusive** | 0.0040 [0.0016, 0.0106] **within** | 0.0003 [0.0000, 0.0037] **inconclusive** | 0.0001 [0.0001, 0.0072] **within** |
| hellaswag | awq | 0.0055 [0.0003, 0.0152] | 0.0003 [0.0002, 0.0015] **inconclusive** | 0.0046 [0.0002, 0.0142] **inconclusive** | 0.0054 [0.0003, 0.0163] **inconclusive** | 0.0022 [0.0011, 0.0084] **inconclusive** | 0.0003 [0.0000, 0.0037] **inconclusive** | 0.0001 [0.0001, 0.0072] **inconclusive** |
| hellaswag | bnb4 | 0.0039 [0.0002, 0.0126] | 0.0003 [0.0002, 0.0015] **inconclusive** | 0.0046 [0.0002, 0.0142] **inconclusive** | 0.0054 [0.0003, 0.0163] **inconclusive** | n/a (no calibration) | 0.0003 [0.0000, 0.0037] **inconclusive** | 0.0001 [0.0001, 0.0072] **inconclusive** |

### B4. |ΔECE| L1 after post-hoc calibration correction

| benchmark | method | compression | N0 numeric | N1 exemplars | N2 template | N3 calib. seed | N4 σ=1e-4 | N4 σ=5e-4 |
|---|---|---|---|---|---|---|---|---|
| arc_easy | gptq | 0.0053 [0.0003, 0.0183] | 0.0004 [0.0002, 0.0024] **inconclusive** | 0.0023 [0.0002, 0.0127] **inconclusive** | 0.0187 [0.0041, 0.0303] **inconclusive** | 0.0070 [0.0033, 0.0195] **inconclusive** | 0.0004 [0.0001, 0.0083] **inconclusive** | 0.0008 [0.0001, 0.0111] **inconclusive** |
| arc_easy | awq | 0.0012 [0.0002, 0.0152] | 0.0004 [0.0002, 0.0024] **inconclusive** | 0.0023 [0.0002, 0.0127] **inconclusive** | 0.0187 [0.0041, 0.0303] **inconclusive** | 0.0030 [0.0018, 0.0096] **within** | 0.0004 [0.0001, 0.0083] **inconclusive** | 0.0008 [0.0001, 0.0111] **inconclusive** |
| arc_easy | bnb4 | 0.0082 [0.0003, 0.0195] | 0.0004 [0.0002, 0.0024] **inconclusive** | 0.0023 [0.0002, 0.0127] **inconclusive** | 0.0187 [0.0041, 0.0303] **inconclusive** | n/a (no calibration) | 0.0004 [0.0001, 0.0083] **inconclusive** | 0.0008 [0.0001, 0.0111] **inconclusive** |
| boolq | gptq | 0.0018 [0.0003, 0.0167] | 0.0000 [0.0000, 0.0033] **inconclusive** | 0.0022 [0.0002, 0.0127] **inconclusive** | 0.0062 [0.0002, 0.0149] **inconclusive** | 0.0079 [0.0021, 0.0155] **within** | 0.0019 [0.0001, 0.0066] **inconclusive** | 0.0009 [0.0002, 0.0123] **inconclusive** |
| boolq | awq | 0.0018 [0.0002, 0.0135] | 0.0000 [0.0000, 0.0033] **inconclusive** | 0.0022 [0.0002, 0.0127] **inconclusive** | 0.0062 [0.0002, 0.0149] **inconclusive** | 0.0015 [0.0014, 0.0094] **within** | 0.0019 [0.0001, 0.0066] **inconclusive** | 0.0009 [0.0002, 0.0123] **inconclusive** |
| boolq | bnb4 | 0.0006 [0.0002, 0.0153] | 0.0000 [0.0000, 0.0033] **inconclusive** | 0.0022 [0.0002, 0.0127] **inconclusive** | 0.0062 [0.0002, 0.0149] **inconclusive** | n/a (no calibration) | 0.0019 [0.0001, 0.0066] **inconclusive** | 0.0009 [0.0002, 0.0123] **inconclusive** |
| piqa | gptq | 0.0066 [0.0004, 0.0213] | 0.0000 [0.0000, 0.0018] **inconclusive** | 0.0034 [0.0002, 0.0179] **inconclusive** | 0.0002 [0.0002, 0.0170] **inconclusive** | 0.0079 [0.0028, 0.0158] **inconclusive** | 0.0001 [0.0000, 0.0042] **inconclusive** | 0.0025 [0.0001, 0.0108] **inconclusive** |
| piqa | awq | 0.0011 [0.0002, 0.0149] | 0.0000 [0.0000, 0.0018] **inconclusive** | 0.0034 [0.0002, 0.0179] **inconclusive** | 0.0002 [0.0002, 0.0170] **inconclusive** | 0.0025 [0.0016, 0.0096] **within** | 0.0001 [0.0000, 0.0042] **inconclusive** | 0.0025 [0.0001, 0.0108] **inconclusive** |
| piqa | bnb4 | 0.0007 [0.0002, 0.0132] | 0.0000 [0.0000, 0.0018] **inconclusive** | 0.0034 [0.0002, 0.0179] **inconclusive** | 0.0002 [0.0002, 0.0170] **inconclusive** | n/a (no calibration) | 0.0001 [0.0000, 0.0042] **inconclusive** | 0.0025 [0.0001, 0.0108] **inconclusive** |
| openbookqa | gptq | 0.0172 [0.0007, 0.0460] | 0.0027 [0.0000, 0.0080] **inconclusive** | 0.0215 [0.0009, 0.0575] **inconclusive** | 0.0087 [0.0008, 0.0549] **inconclusive** | 0.0076 [0.0054, 0.0357] **inconclusive** | 0.0140 [0.0001, 0.0218] **inconclusive** | 0.0098 [0.0005, 0.0406] **inconclusive** |
| openbookqa | awq | 0.0335 [0.0007, 0.0487] | 0.0027 [0.0000, 0.0080] **inconclusive** | 0.0215 [0.0009, 0.0575] **inconclusive** | 0.0087 [0.0008, 0.0549] **inconclusive** | 0.0151 [0.0048, 0.0328] **inconclusive** | 0.0140 [0.0001, 0.0218] **inconclusive** | 0.0098 [0.0005, 0.0406] **inconclusive** |
| openbookqa | bnb4 | 0.0127 [0.0006, 0.0436] | 0.0027 [0.0000, 0.0080] **inconclusive** | 0.0215 [0.0009, 0.0575] **inconclusive** | 0.0087 [0.0008, 0.0549] **inconclusive** | n/a (no calibration) | 0.0140 [0.0001, 0.0218] **inconclusive** | 0.0098 [0.0005, 0.0406] **inconclusive** |
| hellaswag | gptq | 0.0004 [0.0001, 0.0079] | 0.0007 [0.0001, 0.0012] **within** | 0.0085 [0.0003, 0.0135] **inconclusive** | 0.0077 [0.0003, 0.0138] **inconclusive** | 0.0029 [0.0011, 0.0066] **within** | 0.0011 [0.0000, 0.0028] **within** | 0.0000 [0.0001, 0.0054] **within** |
| hellaswag | awq | 0.0048 [0.0002, 0.0124] | 0.0007 [0.0001, 0.0012] **inconclusive** | 0.0085 [0.0003, 0.0135] **inconclusive** | 0.0077 [0.0003, 0.0138] **within** | 0.0020 [0.0008, 0.0074] **within** | 0.0011 [0.0000, 0.0028] **inconclusive** | 0.0000 [0.0001, 0.0054] **inconclusive** |
| hellaswag | bnb4 | 0.0011 [0.0001, 0.0086] | 0.0007 [0.0001, 0.0012] **within** | 0.0085 [0.0003, 0.0135] **inconclusive** | 0.0077 [0.0003, 0.0138] **inconclusive** | n/a (no calibration) | 0.0011 [0.0000, 0.0028] **within** | 0.0000 [0.0001, 0.0054] **within** |

## Appendix tables

### Appendix 1. |ΔBrier|

| benchmark | method | compression | N0 numeric | N1 exemplars | N2 template | N3 calib. seed | N4 σ=1e-4 | N4 σ=5e-4 |
|---|---|---|---|---|---|---|---|---|
| arc_easy | gptq | 0.0077 [0.0004, 0.0210] | 0.0001 [0.0000, 0.0002] **beyond** | 0.0147 [0.0034, 0.0267] **inconclusive** | 0.0117 [0.0007, 0.0272] **inconclusive** | 0.0097 [0.0061, 0.0206] **inconclusive** | 0.0001 [0.0000, 0.0014] **inconclusive** | 0.0067 [0.0016, 0.0117] **inconclusive** |
| arc_easy | awq | 0.0109 [0.0009, 0.0232] | 0.0001 [0.0000, 0.0002] **beyond** | 0.0147 [0.0034, 0.0267] **inconclusive** | 0.0117 [0.0007, 0.0272] **inconclusive** | 0.0047 [0.0031, 0.0077] **inconclusive** | 0.0001 [0.0000, 0.0014] **beyond** | 0.0067 [0.0016, 0.0117] **inconclusive** |
| arc_easy | bnb4 | 0.0311 [0.0184, 0.0440] | 0.0001 [0.0000, 0.0002] **beyond** | 0.0147 [0.0034, 0.0267] **inconclusive** | 0.0117 [0.0007, 0.0272] **inconclusive** | n/a (no calibration) | 0.0001 [0.0000, 0.0014] **beyond** | 0.0067 [0.0016, 0.0117] **beyond** |
| boolq | gptq | 0.0151 [0.0045, 0.0257] | 0.0000 [0.0000, 0.0002] **beyond** | 0.0013 [0.0001, 0.0101] **inconclusive** | 0.0022 [0.0001, 0.0093] **inconclusive** | 0.0078 [0.0049, 0.0131] **inconclusive** | 0.0014 [0.0006, 0.0023] **beyond** | 0.0032 [0.0002, 0.0073] **inconclusive** |
| boolq | awq | 0.0146 [0.0050, 0.0241] | 0.0000 [0.0000, 0.0002] **beyond** | 0.0013 [0.0001, 0.0101] **inconclusive** | 0.0022 [0.0001, 0.0093] **inconclusive** | 0.0024 [0.0015, 0.0065] **beyond** | 0.0014 [0.0006, 0.0023] **beyond** | 0.0032 [0.0002, 0.0073] **beyond** |
| boolq | bnb4 | 0.0035 [0.0002, 0.0122] | 0.0000 [0.0000, 0.0002] **beyond** | 0.0013 [0.0001, 0.0101] **within** | 0.0022 [0.0001, 0.0093] **within** | n/a (no calibration) | 0.0014 [0.0006, 0.0023] **inconclusive** | 0.0032 [0.0002, 0.0073] **within** |
| piqa | gptq | 0.0055 [0.0003, 0.0209] | 0.0002 [0.0001, 0.0004] **beyond** | 0.0001 [0.0003, 0.0210] **inconclusive** | 0.0083 [0.0005, 0.0287] **inconclusive** | 0.0067 [0.0038, 0.0156] **inconclusive** | 0.0006 [0.0000, 0.0018] **inconclusive** | 0.0017 [0.0001, 0.0078] **inconclusive** |
| piqa | awq | 0.0203 [0.0048, 0.0361] | 0.0002 [0.0001, 0.0004] **beyond** | 0.0001 [0.0003, 0.0210] **inconclusive** | 0.0083 [0.0005, 0.0287] **inconclusive** | 0.0049 [0.0022, 0.0113] **inconclusive** | 0.0006 [0.0000, 0.0018] **beyond** | 0.0017 [0.0001, 0.0078] **beyond** |
| piqa | bnb4 | 0.0158 [0.0023, 0.0297] | 0.0002 [0.0001, 0.0004] **beyond** | 0.0001 [0.0003, 0.0210] **inconclusive** | 0.0083 [0.0005, 0.0287] **inconclusive** | n/a (no calibration) | 0.0006 [0.0000, 0.0018] **beyond** | 0.0017 [0.0001, 0.0078] **inconclusive** |
| openbookqa | gptq | 0.0147 [0.0009, 0.0364] | 0.0001 [0.0000, 0.0003] **beyond** | 0.0176 [0.0009, 0.0528] **inconclusive** | 0.0518 [0.0053, 0.1072] **inconclusive** | 0.0184 [0.0054, 0.0357] **inconclusive** | 0.0006 [0.0000, 0.0019] **beyond** | 0.0022 [0.0002, 0.0110] **inconclusive** |
| openbookqa | awq | 0.0028 [0.0003, 0.0258] | 0.0001 [0.0000, 0.0003] **beyond** | 0.0176 [0.0009, 0.0528] **inconclusive** | 0.0518 [0.0053, 0.1072] **inconclusive** | 0.0060 [0.0032, 0.0146] **inconclusive** | 0.0006 [0.0000, 0.0019] **inconclusive** | 0.0022 [0.0002, 0.0110] **inconclusive** |
| openbookqa | bnb4 | 0.0151 [0.0010, 0.0352] | 0.0001 [0.0000, 0.0003] **beyond** | 0.0176 [0.0009, 0.0528] **inconclusive** | 0.0518 [0.0053, 0.1072] **inconclusive** | n/a (no calibration) | 0.0006 [0.0000, 0.0019] **beyond** | 0.0022 [0.0002, 0.0110] **inconclusive** |
| hellaswag | gptq | 0.0248 [0.0202, 0.0295] | 0.0000 [0.0000, 0.0001] **beyond** | 0.0294 [0.0219, 0.0369] **inconclusive** | 0.0069 [0.0007, 0.0140] **beyond** | 0.0030 [0.0012, 0.0067] **beyond** | 0.0004 [0.0000, 0.0007] **beyond** | 0.0015 [0.0001, 0.0033] **beyond** |
| hellaswag | awq | 0.0156 [0.0110, 0.0202] | 0.0000 [0.0000, 0.0001] **beyond** | 0.0294 [0.0219, 0.0369] **within** | 0.0069 [0.0007, 0.0140] **beyond** | 0.0010 [0.0006, 0.0028] **beyond** | 0.0004 [0.0000, 0.0007] **beyond** | 0.0015 [0.0001, 0.0033] **beyond** |
| hellaswag | bnb4 | 0.0176 [0.0134, 0.0217] | 0.0000 [0.0000, 0.0001] **beyond** | 0.0294 [0.0219, 0.0369] **within** | 0.0069 [0.0007, 0.0140] **beyond** | n/a (no calibration) | 0.0004 [0.0000, 0.0007] **beyond** | 0.0015 [0.0001, 0.0033] **beyond** |

### Appendix 2. |ΔNLL|

| benchmark | method | compression | N0 numeric | N1 exemplars | N2 template | N3 calib. seed | N4 σ=1e-4 | N4 σ=5e-4 |
|---|---|---|---|---|---|---|---|---|
| arc_easy | gptq | 0.0570 [0.0090, 0.1075] | 0.0002 [0.0001, 0.0006] **beyond** | 0.1135 [0.0686, 0.1577] **inconclusive** | 0.0246 [0.0013, 0.0831] **inconclusive** | 0.0594 [0.0331, 0.0976] **inconclusive** | 0.0024 [0.0001, 0.0058] **beyond** | 0.0116 [0.0006, 0.0288] **inconclusive** |
| arc_easy | awq | 0.0080 [0.0008, 0.0563] | 0.0002 [0.0001, 0.0006] **beyond** | 0.1135 [0.0686, 0.1577] **within** | 0.0246 [0.0013, 0.0831] **inconclusive** | 0.0169 [0.0114, 0.0267] **inconclusive** | 0.0024 [0.0001, 0.0058] **inconclusive** | 0.0116 [0.0006, 0.0288] **inconclusive** |
| arc_easy | bnb4 | 0.0423 [0.0034, 0.0883] | 0.0002 [0.0001, 0.0006] **beyond** | 0.1135 [0.0686, 0.1577] **within** | 0.0246 [0.0013, 0.0831] **inconclusive** | n/a (no calibration) | 0.0024 [0.0001, 0.0058] **beyond** | 0.0116 [0.0006, 0.0288] **inconclusive** |
| boolq | gptq | 0.0617 [0.0171, 0.1065] | 0.0001 [0.0000, 0.0006] **beyond** | 0.0316 [0.0018, 0.0782] **inconclusive** | 0.0499 [0.0172, 0.0836] **inconclusive** | 0.1186 [0.0801, 0.1604] **within** | 0.0068 [0.0039, 0.0097] **beyond** | 0.0060 [0.0004, 0.0213] **beyond** |
| boolq | awq | 0.0811 [0.0368, 0.1248] | 0.0001 [0.0000, 0.0006] **beyond** | 0.0316 [0.0018, 0.0782] **inconclusive** | 0.0499 [0.0172, 0.0836] **inconclusive** | 0.0202 [0.0131, 0.0299] **beyond** | 0.0068 [0.0039, 0.0097] **beyond** | 0.0060 [0.0004, 0.0213] **beyond** |
| boolq | bnb4 | 0.0043 [0.0006, 0.0469] | 0.0001 [0.0000, 0.0006] **beyond** | 0.0316 [0.0018, 0.0782] **inconclusive** | 0.0499 [0.0172, 0.0836] **inconclusive** | n/a (no calibration) | 0.0068 [0.0039, 0.0097] **inconclusive** | 0.0060 [0.0004, 0.0213] **inconclusive** |
| piqa | gptq | 0.0339 [0.0019, 0.1142] | 0.0004 [0.0002, 0.0013] **beyond** | 0.0878 [0.0100, 0.1773] **inconclusive** | 0.1300 [0.0232, 0.2383] **inconclusive** | 0.0702 [0.0402, 0.1229] **inconclusive** | 0.0015 [0.0001, 0.0072] **inconclusive** | 0.0111 [0.0006, 0.0380] **inconclusive** |
| piqa | awq | 0.0756 [0.0063, 0.1624] | 0.0004 [0.0002, 0.0013] **beyond** | 0.0878 [0.0100, 0.1773] **inconclusive** | 0.1300 [0.0232, 0.2383] **inconclusive** | 0.0173 [0.0109, 0.0471] **inconclusive** | 0.0015 [0.0001, 0.0072] **beyond** | 0.0111 [0.0006, 0.0380] **inconclusive** |
| piqa | bnb4 | 0.1049 [0.0273, 0.1812] | 0.0004 [0.0002, 0.0013] **beyond** | 0.0878 [0.0100, 0.1773] **inconclusive** | 0.1300 [0.0232, 0.2383] **inconclusive** | n/a (no calibration) | 0.0015 [0.0001, 0.0072] **beyond** | 0.0111 [0.0006, 0.0380] **beyond** |
| openbookqa | gptq | 0.0914 [0.0074, 0.1956] | 0.0006 [0.0003, 0.0015] **beyond** | 0.0094 [0.0028, 0.1918] **inconclusive** | 0.6915 [0.3626, 1.0193] **within** | 0.0565 [0.0273, 0.1473] **inconclusive** | 0.0020 [0.0001, 0.0083] **beyond** | 0.0094 [0.0007, 0.0480] **inconclusive** |
| openbookqa | awq | 0.0388 [0.0023, 0.1435] | 0.0006 [0.0003, 0.0015] **beyond** | 0.0094 [0.0028, 0.1918] **inconclusive** | 0.6915 [0.3626, 1.0193] **within** | 0.0126 [0.0084, 0.0495] **inconclusive** | 0.0020 [0.0001, 0.0083] **inconclusive** | 0.0094 [0.0007, 0.0480] **inconclusive** |
| openbookqa | bnb4 | 0.1084 [0.0183, 0.1992] | 0.0006 [0.0003, 0.0015] **beyond** | 0.0094 [0.0028, 0.1918] **inconclusive** | 0.6915 [0.3626, 1.0193] **within** | n/a (no calibration) | 0.0020 [0.0001, 0.0083] **beyond** | 0.0094 [0.0007, 0.0480] **inconclusive** |
| hellaswag | gptq | 0.3698 [0.3364, 0.4033] | 0.0002 [0.0001, 0.0006] **beyond** | 0.6333 [0.5659, 0.7011] **within** | 0.7087 [0.6436, 0.7732] **within** | 0.0293 [0.0171, 0.0468] **beyond** | 0.0026 [0.0005, 0.0048] **beyond** | 0.0204 [0.0097, 0.0312] **beyond** |
| hellaswag | awq | 0.2590 [0.2273, 0.2910] | 0.0002 [0.0001, 0.0006] **beyond** | 0.6333 [0.5659, 0.7011] **within** | 0.7087 [0.6436, 0.7732] **within** | 0.0187 [0.0146, 0.0274] **beyond** | 0.0026 [0.0005, 0.0048] **beyond** | 0.0204 [0.0097, 0.0312] **beyond** |
| hellaswag | bnb4 | 0.3258 [0.2953, 0.3569] | 0.0002 [0.0001, 0.0006] **beyond** | 0.6333 [0.5659, 0.7011] **within** | 0.7087 [0.6436, 0.7732] **within** | n/a (no calibration) | 0.0026 [0.0005, 0.0048] **beyond** | 0.0204 [0.0097, 0.0312] **beyond** |

### Appendix 3. Flips, token-mean scoring (sensitivity)

| benchmark | method | compression | N0 numeric | N1 exemplars | N2 template | N3 calib. seed | N4 σ=1e-4 | N4 σ=5e-4 |
|---|---|---|---|---|---|---|---|---|
| arc_easy | gptq | 7.62% [6.57, 8.67] | 0.13% [0.04, 0.25] **beyond** | 4.42% [3.62, 5.26] **beyond** | 9.13% [8.00, 10.31] **within** | 8.30% [7.49, 9.16] **inconclusive** | 0.46% [0.21, 0.76] **beyond** | 2.78% [2.15, 3.45] **beyond** |
| arc_easy | awq | 7.70% [6.65, 8.80] | 0.13% [0.04, 0.25] **beyond** | 4.42% [3.62, 5.26] **beyond** | 9.13% [8.00, 10.31] **within** | 3.92% [3.32, 4.57] **beyond** | 0.46% [0.21, 0.76] **beyond** | 2.78% [2.15, 3.45] **beyond** |
| arc_easy | bnb4 | 7.95% [6.90, 9.05] | 0.13% [0.04, 0.25] **beyond** | 4.42% [3.62, 5.26] **beyond** | 9.13% [8.00, 10.31] **inconclusive** | n/a (no calibration) | 0.46% [0.21, 0.76] **beyond** | 2.78% [2.15, 3.45] **beyond** |
| boolq | gptq | 4.19% [3.52, 4.89] | 0.06% [0.00, 0.15] **beyond** | 2.84% [2.29, 3.43] **beyond** | 2.42% [1.90, 2.97] **beyond** | 4.66% [4.12, 5.23] **inconclusive** | 0.15% [0.03, 0.31] **beyond** | 1.01% [0.67, 1.38] **beyond** |
| boolq | awq | 3.15% [2.57, 3.79] | 0.06% [0.00, 0.15] **beyond** | 2.84% [2.29, 3.43] **inconclusive** | 2.42% [1.90, 2.97] **beyond** | 1.64% [1.32, 2.00] **beyond** | 0.15% [0.03, 0.31] **beyond** | 1.01% [0.67, 1.38] **beyond** |
| boolq | bnb4 | 2.78% [2.23, 3.36] | 0.06% [0.00, 0.15] **beyond** | 2.84% [2.29, 3.43] **within** | 2.42% [1.90, 2.97] **inconclusive** | n/a (no calibration) | 0.15% [0.03, 0.31] **beyond** | 1.01% [0.67, 1.38] **beyond** |
| piqa | gptq | 6.47% [5.39, 7.62] | 0.03% [0.00, 0.08] **beyond** | 7.78% [6.58, 9.03] **inconclusive** | 8.54% [7.24, 9.85] **within** | 6.84% [5.98, 7.73] **inconclusive** | 0.27% [0.05, 0.54] **beyond** | 1.80% [1.20, 2.45] **beyond** |
| piqa | awq | 5.55% [4.52, 6.58] | 0.03% [0.00, 0.08] **beyond** | 7.78% [6.58, 9.03] **within** | 8.54% [7.24, 9.85] **within** | 2.82% [2.27, 3.41] **beyond** | 0.27% [0.05, 0.54] **beyond** | 1.80% [1.20, 2.45] **beyond** |
| piqa | bnb4 | 4.95% [3.97, 5.98] | 0.03% [0.00, 0.08] **beyond** | 7.78% [6.58, 9.03] **within** | 8.54% [7.24, 9.85] **within** | n/a (no calibration) | 0.27% [0.05, 0.54] **beyond** | 1.80% [1.20, 2.45] **beyond** |
| openbookqa | gptq | 5.00% [3.20, 7.00] | 0.00% [0.00, 0.00] **beyond** | 10.20% [7.60, 12.80] **within** | 16.80% [13.60, 20.00] **within** | 5.15% [3.70, 6.70] **inconclusive** | 0.60% [0.00, 1.40] **beyond** | 2.00% [0.80, 3.20] **beyond** |
| openbookqa | awq | 6.00% [4.00, 8.20] | 0.00% [0.00, 0.00] **beyond** | 10.20% [7.60, 12.80] **within** | 16.80% [13.60, 20.00] **within** | 2.70% [1.75, 3.80] **beyond** | 0.60% [0.00, 1.40] **beyond** | 2.00% [0.80, 3.20] **beyond** |
| openbookqa | bnb4 | 4.00% [2.40, 5.80] | 0.00% [0.00, 0.00] **beyond** | 10.20% [7.60, 12.80] **within** | 16.80% [13.60, 20.00] **within** | n/a (no calibration) | 0.60% [0.00, 1.40] **beyond** | 2.00% [0.80, 3.20] **beyond** |
| hellaswag | gptq | 3.57% [3.23, 3.94] | 0.05% [0.02, 0.08] **beyond** | 6.51% [6.02, 7.00] **within** | 6.22% [5.76, 6.70] **within** | 3.48% [3.21, 3.77] **within** | 0.11% [0.05, 0.18] **beyond** | 0.99% [0.80, 1.19] **beyond** |
| hellaswag | awq | 3.18% [2.84, 3.53] | 0.05% [0.02, 0.08] **beyond** | 6.51% [6.02, 7.00] **within** | 6.22% [5.76, 6.70] **within** | 1.70% [1.50, 1.91] **beyond** | 0.11% [0.05, 0.18] **beyond** | 0.99% [0.80, 1.19] **beyond** |
| hellaswag | bnb4 | 2.99% [2.66, 3.33] | 0.05% [0.02, 0.08] **beyond** | 6.51% [6.02, 7.00] **within** | 6.22% [5.76, 6.70] **within** | n/a (no calibration) | 0.11% [0.05, 0.18] **beyond** | 0.99% [0.80, 1.19] **beyond** |

### Appendix 4. |ΔECE| debiased, token-mean scoring (sensitivity)

| benchmark | method | compression | N0 numeric | N1 exemplars | N2 template | N3 calib. seed | N4 σ=1e-4 | N4 σ=5e-4 |
|---|---|---|---|---|---|---|---|---|
| arc_easy | gptq | 0.0155 [0.0012, 0.0316] | 0.0010 [0.0004, 0.0030] **inconclusive** | 0.0195 [0.0037, 0.0325] **inconclusive** | 0.0030 [0.0003, 0.0214] **inconclusive** | 0.0136 [0.0046, 0.0259] **inconclusive** | 0.0020 [0.0001, 0.0077] **inconclusive** | 0.0006 [0.0002, 0.0144] **inconclusive** |
| arc_easy | awq | 0.0033 [0.0003, 0.0218] | 0.0010 [0.0004, 0.0030] **inconclusive** | 0.0195 [0.0037, 0.0325] **inconclusive** | 0.0030 [0.0003, 0.0214] **inconclusive** | 0.0055 [0.0031, 0.0144] **inconclusive** | 0.0020 [0.0001, 0.0077] **inconclusive** | 0.0006 [0.0002, 0.0144] **inconclusive** |
| arc_easy | bnb4 | 0.0036 [0.0003, 0.0216] | 0.0010 [0.0004, 0.0030] **inconclusive** | 0.0195 [0.0037, 0.0325] **inconclusive** | 0.0030 [0.0003, 0.0214] **inconclusive** | n/a (no calibration) | 0.0020 [0.0001, 0.0077] **inconclusive** | 0.0006 [0.0002, 0.0144] **inconclusive** |
| boolq | gptq | 0.0030 [0.0002, 0.0157] | 0.0007 [0.0000, 0.0028] **inconclusive** | 0.0052 [0.0002, 0.0161] **inconclusive** | 0.0028 [0.0002, 0.0134] **inconclusive** | 0.0081 [0.0037, 0.0151] **inconclusive** | 0.0018 [0.0001, 0.0044] **inconclusive** | 0.0025 [0.0002, 0.0112] **inconclusive** |
| boolq | awq | 0.0115 [0.0009, 0.0240] | 0.0007 [0.0000, 0.0028] **inconclusive** | 0.0052 [0.0002, 0.0161] **inconclusive** | 0.0028 [0.0002, 0.0134] **inconclusive** | 0.0022 [0.0015, 0.0084] **inconclusive** | 0.0018 [0.0001, 0.0044] **inconclusive** | 0.0025 [0.0002, 0.0112] **inconclusive** |
| boolq | bnb4 | 0.0098 [0.0007, 0.0218] | 0.0007 [0.0000, 0.0028] **inconclusive** | 0.0052 [0.0002, 0.0161] **inconclusive** | 0.0028 [0.0002, 0.0134] **inconclusive** | n/a (no calibration) | 0.0018 [0.0001, 0.0044] **inconclusive** | 0.0025 [0.0002, 0.0112] **inconclusive** |
| piqa | gptq | 0.0101 [0.0005, 0.0243] | 0.0010 [0.0002, 0.0018] **inconclusive** | 0.0024 [0.0003, 0.0204] **inconclusive** | 0.0073 [0.0004, 0.0234] **inconclusive** | 0.0040 [0.0027, 0.0146] **inconclusive** | 0.0016 [0.0001, 0.0059] **inconclusive** | 0.0001 [0.0001, 0.0098] **inconclusive** |
| piqa | awq | 0.0196 [0.0052, 0.0332] | 0.0010 [0.0002, 0.0018] **beyond** | 0.0024 [0.0003, 0.0204] **inconclusive** | 0.0073 [0.0004, 0.0234] **inconclusive** | 0.0029 [0.0017, 0.0106] **beyond** | 0.0016 [0.0001, 0.0059] **beyond** | 0.0001 [0.0001, 0.0098] **beyond** |
| piqa | bnb4 | 0.0062 [0.0003, 0.0200] | 0.0010 [0.0002, 0.0018] **inconclusive** | 0.0024 [0.0003, 0.0204] **inconclusive** | 0.0073 [0.0004, 0.0234] **inconclusive** | n/a (no calibration) | 0.0016 [0.0001, 0.0059] **inconclusive** | 0.0001 [0.0001, 0.0098] **inconclusive** |
| openbookqa | gptq | 0.0090 [0.0005, 0.0326] | 0.0012 [0.0002, 0.0048] **inconclusive** | 0.0041 [0.0006, 0.0432] **inconclusive** | 0.0107 [0.0007, 0.0513] **inconclusive** | 0.0084 [0.0039, 0.0231] **inconclusive** | 0.0019 [0.0002, 0.0128] **inconclusive** | 0.0003 [0.0003, 0.0241] **inconclusive** |
| openbookqa | awq | 0.0183 [0.0006, 0.0396] | 0.0012 [0.0002, 0.0048] **inconclusive** | 0.0041 [0.0006, 0.0432] **inconclusive** | 0.0107 [0.0007, 0.0513] **inconclusive** | 0.0117 [0.0035, 0.0256] **inconclusive** | 0.0019 [0.0002, 0.0128] **inconclusive** | 0.0003 [0.0003, 0.0241] **inconclusive** |
| openbookqa | bnb4 | 0.0014 [0.0004, 0.0285] | 0.0012 [0.0002, 0.0048] **inconclusive** | 0.0041 [0.0006, 0.0432] **inconclusive** | 0.0107 [0.0007, 0.0513] **inconclusive** | n/a (no calibration) | 0.0019 [0.0002, 0.0128] **inconclusive** | 0.0003 [0.0003, 0.0241] **inconclusive** |
| hellaswag | gptq | 0.0068 [0.0037, 0.0097] | 0.0001 [0.0000, 0.0003] **beyond** | 0.0078 [0.0036, 0.0121] **within** | 0.0250 [0.0208, 0.0290] **within** | 0.0016 [0.0008, 0.0039] **beyond** | 0.0001 [0.0000, 0.0007] **beyond** | 0.0014 [0.0001, 0.0029] **beyond** |
| hellaswag | awq | 0.0051 [0.0023, 0.0078] | 0.0001 [0.0000, 0.0003] **beyond** | 0.0078 [0.0036, 0.0121] **within** | 0.0250 [0.0208, 0.0290] **within** | 0.0014 [0.0006, 0.0030] **beyond** | 0.0001 [0.0000, 0.0007] **beyond** | 0.0014 [0.0001, 0.0029] **beyond** |
| hellaswag | bnb4 | 0.0050 [0.0023, 0.0076] | 0.0001 [0.0000, 0.0003] **beyond** | 0.0078 [0.0036, 0.0121] **within** | 0.0250 [0.0208, 0.0290] **within** | n/a (no calibration) | 0.0001 [0.0000, 0.0007] **beyond** | 0.0014 [0.0001, 0.0029] **beyond** |

### Label counts (benchmark × method cells)

| mode | comparison | metric | noise source | beyond | within | inconclusive |
|---|---|---|---|---|---|---|
| raw | primary | flips | N0 | 15 | 0 | 0 |
| raw | primary | flips | N1 | 4 | 9 | 2 |
| raw | primary | flips | N2 | 2 | 10 | 3 |
| raw | primary | flips | N3 | 5 | 1 | 4 |
| raw | primary | flips | n4_s1e-4 | 15 | 0 | 0 |
| raw | primary | flips | n4_s5e-4 | 15 | 0 | 0 |
| raw | primary | allflips | N0 | 15 | 0 | 0 |
| raw | primary | allflips | N1 | 4 | 9 | 2 |
| raw | primary | allflips | N2 | 2 | 9 | 4 |
| raw | primary | allflips | N3 | 5 | 1 | 4 |
| raw | primary | allflips | n4_s1e-4 | 15 | 0 | 0 |
| raw | primary | allflips | n4_s5e-4 | 15 | 0 | 0 |
| raw | primary | ece_db | N0 | 4 | 0 | 11 |
| raw | primary | ece_db | N1 | 0 | 1 | 14 |
| raw | primary | ece_db | N2 | 1 | 2 | 12 |
| raw | primary | ece_db | N3 | 2 | 0 | 8 |
| raw | primary | ece_db | n4_s1e-4 | 3 | 0 | 12 |
| raw | primary | ece_db | n4_s5e-4 | 3 | 0 | 12 |
| raw | primary | ece_l1 | N0 | 12 | 0 | 3 |
| raw | primary | ece_l1 | N1 | 0 | 3 | 12 |
| raw | primary | ece_l1 | N2 | 1 | 3 | 11 |
| raw | primary | ece_l1 | N3 | 2 | 1 | 7 |
| raw | primary | ece_l1 | n4_s1e-4 | 5 | 0 | 10 |
| raw | primary | ece_l1 | n4_s5e-4 | 4 | 1 | 10 |
| raw | primary | brier | N0 | 15 | 0 | 0 |
| raw | primary | brier | N1 | 0 | 3 | 12 |
| raw | primary | brier | N2 | 3 | 1 | 11 |
| raw | primary | brier | N3 | 3 | 0 | 7 |
| raw | primary | brier | n4_s1e-4 | 11 | 0 | 4 |
| raw | primary | brier | n4_s5e-4 | 6 | 1 | 8 |
| raw | primary | nll | N0 | 15 | 0 | 0 |
| raw | primary | nll | N1 | 0 | 5 | 10 |
| raw | primary | nll | N2 | 0 | 6 | 9 |
| raw | primary | nll | N3 | 3 | 1 | 6 |
| raw | primary | nll | n4_s1e-4 | 11 | 0 | 4 |
| raw | primary | nll | n4_s5e-4 | 6 | 0 | 9 |
| raw | same_model_noise | flips | N1 | 3 | 9 | 3 |
| raw | same_model_noise | flips | N2 | 1 | 10 | 4 |
| raw | same_model_noise | allflips | N1 | 3 | 9 | 3 |
| raw | same_model_noise | allflips | N2 | 1 | 11 | 3 |
| raw | same_model_noise | ece_db | N1 | 0 | 1 | 14 |
| raw | same_model_noise | ece_db | N2 | 1 | 2 | 12 |
| raw | same_model_noise | ece_l1 | N1 | 0 | 3 | 12 |
| raw | same_model_noise | ece_l1 | N2 | 2 | 3 | 10 |
| raw | same_model_noise | brier | N1 | 1 | 2 | 12 |
| raw | same_model_noise | brier | N2 | 4 | 1 | 10 |
| raw | same_model_noise | nll | N1 | 1 | 5 | 9 |
| raw | same_model_noise | nll | N2 | 0 | 7 | 8 |
| raw | c_seedmean | flips | N0 | 10 | 0 | 0 |
| raw | c_seedmean | flips | N1 | 3 | 6 | 1 |
| raw | c_seedmean | flips | N2 | 2 | 7 | 1 |
| raw | c_seedmean | flips | N3 | 5 | 3 | 2 |
| raw | c_seedmean | flips | n4_s1e-4 | 10 | 0 | 0 |
| raw | c_seedmean | flips | n4_s5e-4 | 10 | 0 | 0 |
| raw | c_seedmean | allflips | N0 | 10 | 0 | 0 |
| raw | c_seedmean | allflips | N1 | 3 | 6 | 1 |
| raw | c_seedmean | allflips | N2 | 2 | 7 | 1 |
| raw | c_seedmean | allflips | N3 | 5 | 3 | 2 |
| raw | c_seedmean | allflips | n4_s1e-4 | 10 | 0 | 0 |
| raw | c_seedmean | allflips | n4_s5e-4 | 10 | 0 | 0 |
| raw | c_seedmean | ece_db | N0 | 10 | 0 | 0 |
| raw | c_seedmean | ece_db | N1 | 0 | 2 | 8 |
| raw | c_seedmean | ece_db | N2 | 1 | 2 | 7 |
| raw | c_seedmean | ece_db | N3 | 2 | 2 | 6 |
| raw | c_seedmean | ece_db | n4_s1e-4 | 5 | 0 | 5 |
| raw | c_seedmean | ece_db | n4_s5e-4 | 3 | 0 | 7 |
| raw | c_seedmean | ece_l1 | N0 | 10 | 0 | 0 |
| raw | c_seedmean | ece_l1 | N1 | 0 | 2 | 8 |
| raw | c_seedmean | ece_l1 | N2 | 1 | 3 | 6 |
| raw | c_seedmean | ece_l1 | N3 | 2 | 2 | 6 |
| raw | c_seedmean | ece_l1 | n4_s1e-4 | 9 | 0 | 1 |
| raw | c_seedmean | ece_l1 | n4_s5e-4 | 3 | 2 | 5 |
| raw | c_seedmean | brier | N0 | 10 | 0 | 0 |
| raw | c_seedmean | brier | N1 | 2 | 1 | 7 |
| raw | c_seedmean | brier | N2 | 4 | 0 | 6 |
| raw | c_seedmean | brier | N3 | 4 | 0 | 6 |
| raw | c_seedmean | brier | n4_s1e-4 | 10 | 0 | 0 |
| raw | c_seedmean | brier | n4_s5e-4 | 7 | 0 | 3 |
| raw | c_seedmean | nll | N0 | 10 | 0 | 0 |
| raw | c_seedmean | nll | N1 | 0 | 4 | 6 |
| raw | c_seedmean | nll | N2 | 0 | 4 | 6 |
| raw | c_seedmean | nll | N3 | 3 | 1 | 6 |
| raw | c_seedmean | nll | n4_s1e-4 | 10 | 0 | 0 |
| raw | c_seedmean | nll | n4_s5e-4 | 7 | 0 | 3 |
| raw | c_in_n1a | flips | N1 | 1 | 9 | 5 |
| raw | c_in_n1a | allflips | N1 | 1 | 9 | 5 |
| raw | c_in_n1a | ece_db | N1 | 0 | 1 | 14 |
| raw | c_in_n1a | ece_l1 | N1 | 1 | 5 | 9 |
| raw | c_in_n1a | brier | N1 | 1 | 1 | 13 |
| raw | c_in_n1a | nll | N1 | 1 | 6 | 8 |
| raw | c_in_n1a_same_model | flips | N1 | 0 | 10 | 5 |
| raw | c_in_n1a_same_model | allflips | N1 | 0 | 10 | 5 |
| raw | c_in_n1a_same_model | ece_db | N1 | 0 | 3 | 12 |
| raw | c_in_n1a_same_model | ece_l1 | N1 | 1 | 5 | 9 |
| raw | c_in_n1a_same_model | brier | N1 | 1 | 2 | 12 |
| raw | c_in_n1a_same_model | nll | N1 | 0 | 6 | 9 |
| raw | c_in_n2alt | flips | N2 | 2 | 11 | 2 |
| raw | c_in_n2alt | allflips | N2 | 2 | 11 | 2 |
| raw | c_in_n2alt | ece_db | N2 | 0 | 2 | 13 |
| raw | c_in_n2alt | ece_l1 | N2 | 1 | 3 | 11 |
| raw | c_in_n2alt | brier | N2 | 3 | 1 | 11 |
| raw | c_in_n2alt | nll | N2 | 0 | 6 | 9 |
| raw | c_in_n2alt_same_model | flips | N2 | 3 | 11 | 1 |
| raw | c_in_n2alt_same_model | allflips | N2 | 3 | 11 | 1 |
| raw | c_in_n2alt_same_model | ece_db | N2 | 1 | 2 | 12 |
| raw | c_in_n2alt_same_model | ece_l1 | N2 | 1 | 3 | 11 |
| raw | c_in_n2alt_same_model | brier | N2 | 3 | 1 | 11 |
| raw | c_in_n2alt_same_model | nll | N2 | 1 | 8 | 6 |
| raw | n3_two_seeds | flips | N3k12 | 5 | 1 | 4 |
| raw | n3_two_seeds | allflips | N3k12 | 5 | 1 | 4 |
| raw | n3_two_seeds | ece_db | N3k12 | 2 | 0 | 8 |
| raw | n3_two_seeds | ece_l1 | N3k12 | 2 | 1 | 7 |
| raw | n3_two_seeds | brier | N3k12 | 3 | 0 | 7 |
| raw | n3_two_seeds | nll | N3k12 | 3 | 1 | 6 |
| token | primary | flips | N0 | 15 | 0 | 0 |
| token | primary | flips | N1 | 4 | 9 | 2 |
| token | primary | flips | N2 | 2 | 11 | 2 |
| token | primary | flips | N3 | 5 | 1 | 4 |
| token | primary | flips | n4_s1e-4 | 15 | 0 | 0 |
| token | primary | flips | n4_s5e-4 | 15 | 0 | 0 |
| token | primary | allflips | N0 | 15 | 0 | 0 |
| token | primary | allflips | N1 | 4 | 9 | 2 |
| token | primary | allflips | N2 | 2 | 12 | 1 |
| token | primary | allflips | N3 | 5 | 2 | 3 |
| token | primary | allflips | n4_s1e-4 | 15 | 0 | 0 |
| token | primary | allflips | n4_s5e-4 | 15 | 0 | 0 |
| token | primary | ece_db | N0 | 4 | 0 | 11 |
| token | primary | ece_db | N1 | 0 | 3 | 12 |
| token | primary | ece_db | N2 | 0 | 3 | 12 |
| token | primary | ece_db | N3 | 3 | 0 | 7 |
| token | primary | ece_db | n4_s1e-4 | 4 | 0 | 11 |
| token | primary | ece_db | n4_s5e-4 | 4 | 0 | 11 |
| token | primary | ece_l1 | N0 | 7 | 0 | 8 |
| token | primary | ece_l1 | N1 | 0 | 3 | 12 |
| token | primary | ece_l1 | N2 | 0 | 4 | 11 |
| token | primary | ece_l1 | N3 | 1 | 3 | 6 |
| token | primary | ece_l1 | n4_s1e-4 | 5 | 0 | 10 |
| token | primary | ece_l1 | n4_s5e-4 | 1 | 3 | 11 |
| token | primary | brier | N0 | 15 | 0 | 0 |
| token | primary | brier | N1 | 4 | 3 | 8 |
| token | primary | brier | N2 | 3 | 3 | 9 |
| token | primary | brier | N3 | 5 | 1 | 4 |
| token | primary | brier | n4_s1e-4 | 11 | 0 | 4 |
| token | primary | brier | n4_s5e-4 | 9 | 2 | 4 |
| token | primary | nll | N0 | 15 | 0 | 0 |
| token | primary | nll | N1 | 3 | 5 | 7 |
| token | primary | nll | N2 | 2 | 5 | 8 |
| token | primary | nll | N3 | 4 | 3 | 3 |
| token | primary | nll | n4_s1e-4 | 12 | 0 | 3 |
| token | primary | nll | n4_s5e-4 | 9 | 3 | 3 |
| token | same_model_noise | flips | N1 | 3 | 9 | 3 |
| token | same_model_noise | flips | N2 | 1 | 11 | 3 |
| token | same_model_noise | allflips | N1 | 3 | 9 | 3 |
| token | same_model_noise | allflips | N2 | 1 | 12 | 2 |
| token | same_model_noise | ece_db | N1 | 0 | 3 | 12 |
| token | same_model_noise | ece_db | N2 | 0 | 3 | 12 |
| token | same_model_noise | ece_l1 | N1 | 0 | 3 | 12 |
| token | same_model_noise | ece_l1 | N2 | 0 | 5 | 10 |
| token | same_model_noise | brier | N1 | 3 | 5 | 7 |
| token | same_model_noise | brier | N2 | 2 | 4 | 9 |
| token | same_model_noise | nll | N1 | 4 | 5 | 6 |
| token | same_model_noise | nll | N2 | 1 | 7 | 7 |
| token | c_seedmean | flips | N0 | 10 | 0 | 0 |
| token | c_seedmean | flips | N1 | 3 | 5 | 2 |
| token | c_seedmean | flips | N2 | 2 | 7 | 1 |
| token | c_seedmean | flips | N3 | 5 | 4 | 1 |
| token | c_seedmean | flips | n4_s1e-4 | 10 | 0 | 0 |
| token | c_seedmean | flips | n4_s5e-4 | 10 | 0 | 0 |
| token | c_seedmean | allflips | N0 | 10 | 0 | 0 |
| token | c_seedmean | allflips | N1 | 3 | 5 | 2 |
| token | c_seedmean | allflips | N2 | 2 | 7 | 1 |
| token | c_seedmean | allflips | N3 | 5 | 4 | 1 |
| token | c_seedmean | allflips | n4_s1e-4 | 10 | 0 | 0 |
| token | c_seedmean | allflips | n4_s5e-4 | 10 | 0 | 0 |
| token | c_seedmean | ece_db | N0 | 10 | 0 | 0 |
| token | c_seedmean | ece_db | N1 | 0 | 3 | 7 |
| token | c_seedmean | ece_db | N2 | 0 | 3 | 7 |
| token | c_seedmean | ece_db | N3 | 1 | 2 | 7 |
| token | c_seedmean | ece_db | n4_s1e-4 | 7 | 0 | 3 |
| token | c_seedmean | ece_db | n4_s5e-4 | 2 | 0 | 8 |
| token | c_seedmean | ece_l1 | N0 | 10 | 0 | 0 |
| token | c_seedmean | ece_l1 | N1 | 0 | 2 | 8 |
| token | c_seedmean | ece_l1 | N2 | 0 | 3 | 7 |
| token | c_seedmean | ece_l1 | N3 | 0 | 4 | 6 |
| token | c_seedmean | ece_l1 | n4_s1e-4 | 6 | 0 | 4 |
| token | c_seedmean | ece_l1 | n4_s5e-4 | 1 | 2 | 7 |
| token | c_seedmean | brier | N0 | 10 | 0 | 0 |
| token | c_seedmean | brier | N1 | 4 | 3 | 3 |
| token | c_seedmean | brier | N2 | 3 | 2 | 5 |
| token | c_seedmean | brier | N3 | 6 | 2 | 2 |
| token | c_seedmean | brier | n4_s1e-4 | 10 | 0 | 0 |
| token | c_seedmean | brier | n4_s5e-4 | 8 | 0 | 2 |
| token | c_seedmean | nll | N0 | 10 | 0 | 0 |
| token | c_seedmean | nll | N1 | 2 | 4 | 4 |
| token | c_seedmean | nll | N2 | 1 | 3 | 6 |
| token | c_seedmean | nll | N3 | 5 | 3 | 2 |
| token | c_seedmean | nll | n4_s1e-4 | 10 | 0 | 0 |
| token | c_seedmean | nll | n4_s5e-4 | 8 | 0 | 2 |
| token | c_in_n1a | flips | N1 | 1 | 9 | 5 |
| token | c_in_n1a | allflips | N1 | 1 | 9 | 5 |
| token | c_in_n1a | ece_db | N1 | 0 | 2 | 13 |
| token | c_in_n1a | ece_l1 | N1 | 1 | 4 | 10 |
| token | c_in_n1a | brier | N1 | 3 | 4 | 8 |
| token | c_in_n1a | nll | N1 | 3 | 5 | 7 |
| token | c_in_n1a_same_model | flips | N1 | 0 | 11 | 4 |
| token | c_in_n1a_same_model | allflips | N1 | 0 | 11 | 4 |
| token | c_in_n1a_same_model | ece_db | N1 | 0 | 3 | 12 |
| token | c_in_n1a_same_model | ece_l1 | N1 | 1 | 4 | 10 |
| token | c_in_n1a_same_model | brier | N1 | 2 | 5 | 8 |
| token | c_in_n1a_same_model | nll | N1 | 2 | 3 | 10 |
| token | c_in_n2alt | flips | N2 | 2 | 12 | 1 |
| token | c_in_n2alt | allflips | N2 | 2 | 12 | 1 |
| token | c_in_n2alt | ece_db | N2 | 0 | 3 | 12 |
| token | c_in_n2alt | ece_l1 | N2 | 0 | 5 | 10 |
| token | c_in_n2alt | brier | N2 | 2 | 4 | 9 |
| token | c_in_n2alt | nll | N2 | 1 | 6 | 8 |
| token | c_in_n2alt_same_model | flips | N2 | 3 | 11 | 1 |
| token | c_in_n2alt_same_model | allflips | N2 | 3 | 12 | 0 |
| token | c_in_n2alt_same_model | ece_db | N2 | 0 | 3 | 12 |
| token | c_in_n2alt_same_model | ece_l1 | N2 | 0 | 5 | 10 |
| token | c_in_n2alt_same_model | brier | N2 | 1 | 4 | 10 |
| token | c_in_n2alt_same_model | nll | N2 | 2 | 7 | 6 |
| token | n3_two_seeds | flips | N3k12 | 5 | 1 | 4 |
| token | n3_two_seeds | allflips | N3k12 | 5 | 1 | 4 |
| token | n3_two_seeds | ece_db | N3k12 | 2 | 0 | 8 |
| token | n3_two_seeds | ece_l1 | N3k12 | 0 | 3 | 7 |
| token | n3_two_seeds | brier | N3k12 | 6 | 1 | 3 |
| token | n3_two_seeds | nll | N3k12 | 5 | 3 | 2 |
| raw_corrected | primary | flips | N0 | 15 | 0 | 0 |
| raw_corrected | primary | flips | N1 | 4 | 9 | 2 |
| raw_corrected | primary | flips | N2 | 2 | 10 | 3 |
| raw_corrected | primary | flips | N3 | 5 | 1 | 4 |
| raw_corrected | primary | flips | n4_s1e-4 | 15 | 0 | 0 |
| raw_corrected | primary | flips | n4_s5e-4 | 15 | 0 | 0 |
| raw_corrected | primary | allflips | N0 | 15 | 0 | 0 |
| raw_corrected | primary | allflips | N1 | 4 | 9 | 2 |
| raw_corrected | primary | allflips | N2 | 2 | 9 | 4 |
| raw_corrected | primary | allflips | N3 | 5 | 1 | 4 |
| raw_corrected | primary | allflips | n4_s1e-4 | 15 | 0 | 0 |
| raw_corrected | primary | allflips | n4_s5e-4 | 15 | 0 | 0 |
| raw_corrected | primary | ece_db | N0 | 0 | 0 | 15 |
| raw_corrected | primary | ece_db | N1 | 0 | 0 | 15 |
| raw_corrected | primary | ece_db | N2 | 0 | 0 | 15 |
| raw_corrected | primary | ece_db | N3 | 0 | 1 | 9 |
| raw_corrected | primary | ece_db | n4_s1e-4 | 0 | 0 | 15 |
| raw_corrected | primary | ece_db | n4_s5e-4 | 0 | 1 | 14 |
| raw_corrected | primary | ece_l1 | N0 | 0 | 2 | 13 |
| raw_corrected | primary | ece_l1 | N1 | 0 | 0 | 15 |
| raw_corrected | primary | ece_l1 | N2 | 0 | 1 | 14 |
| raw_corrected | primary | ece_l1 | N3 | 0 | 6 | 4 |
| raw_corrected | primary | ece_l1 | n4_s1e-4 | 0 | 2 | 13 |
| raw_corrected | primary | ece_l1 | n4_s5e-4 | 0 | 2 | 13 |
| raw_corrected | primary | brier | N0 | 15 | 0 | 0 |
| raw_corrected | primary | brier | N1 | 3 | 9 | 3 |
| raw_corrected | primary | brier | N2 | 6 | 6 | 3 |
| raw_corrected | primary | brier | N3 | 5 | 3 | 2 |
| raw_corrected | primary | brier | n4_s1e-4 | 12 | 2 | 1 |
| raw_corrected | primary | brier | n4_s5e-4 | 10 | 4 | 1 |
| raw_corrected | primary | nll | N0 | 15 | 0 | 0 |
| raw_corrected | primary | nll | N1 | 2 | 12 | 1 |
| raw_corrected | primary | nll | N2 | 3 | 11 | 1 |
| raw_corrected | primary | nll | N3 | 4 | 5 | 1 |
| raw_corrected | primary | nll | n4_s1e-4 | 12 | 3 | 0 |
| raw_corrected | primary | nll | n4_s5e-4 | 10 | 4 | 1 |
| raw_corrected | same_model_noise | flips | N1 | 3 | 9 | 3 |
| raw_corrected | same_model_noise | flips | N2 | 1 | 10 | 4 |
| raw_corrected | same_model_noise | allflips | N1 | 3 | 9 | 3 |
| raw_corrected | same_model_noise | allflips | N2 | 1 | 11 | 3 |
| raw_corrected | same_model_noise | ece_db | N1 | 0 | 2 | 13 |
| raw_corrected | same_model_noise | ece_db | N2 | 0 | 0 | 15 |
| raw_corrected | same_model_noise | ece_l1 | N1 | 0 | 3 | 12 |
| raw_corrected | same_model_noise | ece_l1 | N2 | 0 | 0 | 15 |
| raw_corrected | same_model_noise | brier | N1 | 3 | 10 | 2 |
| raw_corrected | same_model_noise | brier | N2 | 6 | 6 | 3 |
| raw_corrected | same_model_noise | nll | N1 | 2 | 13 | 0 |
| raw_corrected | same_model_noise | nll | N2 | 4 | 6 | 5 |
| raw_corrected | c_seedmean | flips | N0 | 10 | 0 | 0 |
| raw_corrected | c_seedmean | flips | N1 | 3 | 6 | 1 |
| raw_corrected | c_seedmean | flips | N2 | 2 | 7 | 1 |
| raw_corrected | c_seedmean | flips | N3 | 5 | 3 | 2 |
| raw_corrected | c_seedmean | flips | n4_s1e-4 | 10 | 0 | 0 |
| raw_corrected | c_seedmean | flips | n4_s5e-4 | 10 | 0 | 0 |
| raw_corrected | c_seedmean | allflips | N0 | 10 | 0 | 0 |
| raw_corrected | c_seedmean | allflips | N1 | 3 | 6 | 1 |
| raw_corrected | c_seedmean | allflips | N2 | 2 | 7 | 1 |
| raw_corrected | c_seedmean | allflips | N3 | 5 | 3 | 2 |
| raw_corrected | c_seedmean | allflips | n4_s1e-4 | 10 | 0 | 0 |
| raw_corrected | c_seedmean | allflips | n4_s5e-4 | 10 | 0 | 0 |
| raw_corrected | c_seedmean | ece_db | N0 | 9 | 0 | 1 |
| raw_corrected | c_seedmean | ece_db | N1 | 0 | 0 | 10 |
| raw_corrected | c_seedmean | ece_db | N2 | 0 | 0 | 10 |
| raw_corrected | c_seedmean | ece_db | N3 | 0 | 3 | 7 |
| raw_corrected | c_seedmean | ece_db | n4_s1e-4 | 1 | 1 | 8 |
| raw_corrected | c_seedmean | ece_db | n4_s5e-4 | 0 | 2 | 8 |
| raw_corrected | c_seedmean | ece_l1 | N0 | 9 | 0 | 1 |
| raw_corrected | c_seedmean | ece_l1 | N1 | 0 | 3 | 7 |
| raw_corrected | c_seedmean | ece_l1 | N2 | 0 | 5 | 5 |
| raw_corrected | c_seedmean | ece_l1 | N3 | 0 | 7 | 3 |
| raw_corrected | c_seedmean | ece_l1 | n4_s1e-4 | 1 | 5 | 4 |
| raw_corrected | c_seedmean | ece_l1 | n4_s5e-4 | 0 | 7 | 3 |
| raw_corrected | c_seedmean | brier | N0 | 10 | 0 | 0 |
| raw_corrected | c_seedmean | brier | N1 | 2 | 8 | 0 |
| raw_corrected | c_seedmean | brier | N2 | 5 | 3 | 2 |
| raw_corrected | c_seedmean | brier | N3 | 7 | 3 | 0 |
| raw_corrected | c_seedmean | brier | n4_s1e-4 | 10 | 0 | 0 |
| raw_corrected | c_seedmean | brier | n4_s5e-4 | 8 | 1 | 1 |
| raw_corrected | c_seedmean | nll | N0 | 10 | 0 | 0 |
| raw_corrected | c_seedmean | nll | N1 | 1 | 8 | 1 |
| raw_corrected | c_seedmean | nll | N2 | 2 | 8 | 0 |
| raw_corrected | c_seedmean | nll | N3 | 4 | 5 | 1 |
| raw_corrected | c_seedmean | nll | n4_s1e-4 | 10 | 0 | 0 |
| raw_corrected | c_seedmean | nll | n4_s5e-4 | 8 | 1 | 1 |
| raw_corrected | c_in_n1a | flips | N1 | 1 | 9 | 5 |
| raw_corrected | c_in_n1a | allflips | N1 | 1 | 9 | 5 |
| raw_corrected | c_in_n1a | ece_db | N1 | 0 | 1 | 14 |
| raw_corrected | c_in_n1a | ece_l1 | N1 | 0 | 6 | 9 |
| raw_corrected | c_in_n1a | brier | N1 | 3 | 11 | 1 |
| raw_corrected | c_in_n1a | nll | N1 | 3 | 9 | 3 |
| raw_corrected | c_in_n1a_same_model | flips | N1 | 0 | 10 | 5 |
| raw_corrected | c_in_n1a_same_model | allflips | N1 | 0 | 10 | 5 |
| raw_corrected | c_in_n1a_same_model | ece_db | N1 | 0 | 2 | 13 |
| raw_corrected | c_in_n1a_same_model | ece_l1 | N1 | 0 | 7 | 8 |
| raw_corrected | c_in_n1a_same_model | brier | N1 | 2 | 10 | 3 |
| raw_corrected | c_in_n1a_same_model | nll | N1 | 2 | 12 | 1 |
| raw_corrected | c_in_n2alt | flips | N2 | 2 | 11 | 2 |
| raw_corrected | c_in_n2alt | allflips | N2 | 2 | 11 | 2 |
| raw_corrected | c_in_n2alt | ece_db | N2 | 0 | 0 | 15 |
| raw_corrected | c_in_n2alt | ece_l1 | N2 | 0 | 0 | 15 |
| raw_corrected | c_in_n2alt | brier | N2 | 5 | 6 | 4 |
| raw_corrected | c_in_n2alt | nll | N2 | 4 | 6 | 5 |
| raw_corrected | c_in_n2alt_same_model | flips | N2 | 3 | 11 | 1 |
| raw_corrected | c_in_n2alt_same_model | allflips | N2 | 3 | 11 | 1 |
| raw_corrected | c_in_n2alt_same_model | ece_db | N2 | 0 | 1 | 14 |
| raw_corrected | c_in_n2alt_same_model | ece_l1 | N2 | 0 | 1 | 14 |
| raw_corrected | c_in_n2alt_same_model | brier | N2 | 7 | 2 | 6 |
| raw_corrected | c_in_n2alt_same_model | nll | N2 | 4 | 6 | 5 |
| raw_corrected | n3_two_seeds | flips | N3k12 | 5 | 1 | 4 |
| raw_corrected | n3_two_seeds | allflips | N3k12 | 5 | 1 | 4 |
| raw_corrected | n3_two_seeds | ece_db | N3k12 | 0 | 1 | 9 |
| raw_corrected | n3_two_seeds | ece_l1 | N3k12 | 0 | 6 | 4 |
| raw_corrected | n3_two_seeds | brier | N3k12 | 5 | 4 | 1 |
| raw_corrected | n3_two_seeds | nll | N3k12 | 4 | 5 | 1 |

### Appendix: C − D, primary comparisons, flips

| benchmark | method | noise source | noise measured on | C | D | ratio | C − D [95% CI] | label |
|---|---|---|---|---|---|---|---|---|
| arc_easy | gptq | N0 | base | 0.0715 | 0.0008 | 85.0× | +0.0707 [+0.0604, +0.0812] | beyond |
| arc_easy | gptq | N1 | base | 0.0715 | 0.0480 | 1.5× | +0.0236 [+0.0105, +0.0362] | beyond |
| arc_easy | gptq | N2 | base | 0.0715 | 0.0808 | 0.9× | -0.0093 [-0.0223, +0.0034] | inconclusive |
| arc_easy | gptq | n4_s1e-4 | base | 0.0715 | 0.0063 | 11.3× | +0.0652 [+0.0551, +0.0758] | beyond |
| arc_easy | gptq | n4_s5e-4 | base | 0.0715 | 0.0278 | 2.6× | +0.0438 [+0.0328, +0.0551] | beyond |
| arc_easy | gptq | N3 | gptq | 0.0715 | 0.0798 | 0.9× | -0.0082 [-0.0166, +0.0004] | inconclusive |
| arc_easy | awq | N0 | base | 0.0665 | 0.0008 | 79.0× | +0.0657 [+0.0560, +0.0760] | beyond |
| arc_easy | awq | N1 | base | 0.0665 | 0.0480 | 1.4× | +0.0185 [+0.0059, +0.0311] | beyond |
| arc_easy | awq | N2 | base | 0.0665 | 0.0808 | 0.8× | -0.0143 [-0.0269, -0.0017] | within |
| arc_easy | awq | n4_s1e-4 | base | 0.0665 | 0.0063 | 10.5× | +0.0602 [+0.0505, +0.0703] | beyond |
| arc_easy | awq | n4_s5e-4 | base | 0.0665 | 0.0278 | 2.4× | +0.0387 [+0.0286, +0.0492] | beyond |
| arc_easy | awq | N3 | awq | 0.0665 | 0.0320 | 2.1× | +0.0345 [+0.0256, +0.0440] | beyond |
| arc_easy | bnb4 | N0 | base | 0.0686 | 0.0008 | 81.5× | +0.0678 [+0.0577, +0.0779] | beyond |
| arc_easy | bnb4 | N1 | base | 0.0686 | 0.0480 | 1.4× | +0.0206 [+0.0080, +0.0328] | beyond |
| arc_easy | bnb4 | N2 | base | 0.0686 | 0.0808 | 0.8× | -0.0122 [-0.0248, +0.0004] | inconclusive |
| arc_easy | bnb4 | n4_s1e-4 | base | 0.0686 | 0.0063 | 10.9× | +0.0623 [+0.0522, +0.0724] | beyond |
| arc_easy | bnb4 | n4_s5e-4 | base | 0.0686 | 0.0278 | 2.5× | +0.0408 [+0.0299, +0.0518] | beyond |
| boolq | gptq | N0 | base | 0.0419 | 0.0006 | 68.5× | +0.0413 [+0.0346, +0.0483] | beyond |
| boolq | gptq | N1 | base | 0.0419 | 0.0284 | 1.5× | +0.0135 [+0.0052, +0.0214] | beyond |
| boolq | gptq | N2 | base | 0.0419 | 0.0242 | 1.7× | +0.0177 [+0.0107, +0.0248] | beyond |
| boolq | gptq | n4_s1e-4 | base | 0.0419 | 0.0015 | 27.4× | +0.0404 [+0.0336, +0.0474] | beyond |
| boolq | gptq | n4_s5e-4 | base | 0.0419 | 0.0101 | 4.2× | +0.0318 [+0.0251, +0.0388] | beyond |
| boolq | gptq | N3 | gptq | 0.0419 | 0.0466 | 0.9× | -0.0047 [-0.0102, +0.0007] | inconclusive |
| boolq | awq | N0 | base | 0.0315 | 0.0006 | 51.5× | +0.0309 [+0.0251, +0.0373] | beyond |
| boolq | awq | N1 | base | 0.0315 | 0.0284 | 1.1× | +0.0031 [-0.0046, +0.0107] | inconclusive |
| boolq | awq | N2 | base | 0.0315 | 0.0242 | 1.3× | +0.0073 [+0.0003, +0.0144] | beyond |
| boolq | awq | n4_s1e-4 | base | 0.0315 | 0.0015 | 20.6× | +0.0300 [+0.0242, +0.0364] | beyond |
| boolq | awq | n4_s5e-4 | base | 0.0315 | 0.0101 | 3.1× | +0.0214 [+0.0153, +0.0278] | beyond |
| boolq | awq | N3 | awq | 0.0315 | 0.0164 | 1.9× | +0.0151 [+0.0090, +0.0212] | beyond |
| boolq | bnb4 | N0 | base | 0.0278 | 0.0006 | 45.5× | +0.0272 [+0.0217, +0.0330] | beyond |
| boolq | bnb4 | N1 | base | 0.0278 | 0.0284 | 1.0× | -0.0006 [-0.0083, +0.0067] | within |
| boolq | bnb4 | N2 | base | 0.0278 | 0.0242 | 1.2× | +0.0037 [-0.0028, +0.0101] | inconclusive |
| boolq | bnb4 | n4_s1e-4 | base | 0.0278 | 0.0015 | 18.2× | +0.0263 [+0.0211, +0.0321] | beyond |
| boolq | bnb4 | n4_s5e-4 | base | 0.0278 | 0.0101 | 2.8× | +0.0177 [+0.0125, +0.0232] | beyond |
| piqa | gptq | N0 | base | 0.0615 | 0.0000 | ∞ | +0.0615 [+0.0506, +0.0729] | beyond |
| piqa | gptq | N1 | base | 0.0615 | 0.0838 | 0.7× | -0.0223 [-0.0375, -0.0071] | within |
| piqa | gptq | N2 | base | 0.0615 | 0.0843 | 0.7× | -0.0229 [-0.0375, -0.0087] | within |
| piqa | gptq | n4_s1e-4 | base | 0.0615 | 0.0022 | 28.2× | +0.0593 [+0.0484, +0.0707] | beyond |
| piqa | gptq | n4_s5e-4 | base | 0.0615 | 0.0212 | 2.9× | +0.0403 [+0.0288, +0.0522] | beyond |
| piqa | gptq | N3 | gptq | 0.0615 | 0.0666 | 0.9× | -0.0052 [-0.0136, +0.0035] | inconclusive |
| piqa | awq | N0 | base | 0.0598 | 0.0000 | ∞ | +0.0598 [+0.0490, +0.0707] | beyond |
| piqa | awq | N1 | base | 0.0598 | 0.0838 | 0.7× | -0.0239 [-0.0392, -0.0087] | within |
| piqa | awq | N2 | base | 0.0598 | 0.0843 | 0.7× | -0.0245 [-0.0386, -0.0109] | within |
| piqa | awq | n4_s1e-4 | base | 0.0598 | 0.0022 | 27.5× | +0.0577 [+0.0468, +0.0691] | beyond |
| piqa | awq | n4_s5e-4 | base | 0.0598 | 0.0212 | 2.8× | +0.0386 [+0.0277, +0.0501] | beyond |
| piqa | awq | N3 | awq | 0.0598 | 0.0303 | 2.0× | +0.0295 [+0.0201, +0.0396] | beyond |
| piqa | bnb4 | N0 | base | 0.0517 | 0.0000 | ∞ | +0.0517 [+0.0419, +0.0620] | beyond |
| piqa | bnb4 | N1 | base | 0.0517 | 0.0838 | 0.6× | -0.0321 [-0.0468, -0.0174] | within |
| piqa | bnb4 | N2 | base | 0.0517 | 0.0843 | 0.6× | -0.0326 [-0.0462, -0.0190] | within |
| piqa | bnb4 | n4_s1e-4 | base | 0.0517 | 0.0022 | 23.8× | +0.0495 [+0.0397, +0.0598] | beyond |
| piqa | bnb4 | n4_s5e-4 | base | 0.0517 | 0.0212 | 2.4× | +0.0305 [+0.0207, +0.0408] | beyond |
| openbookqa | gptq | N0 | base | 0.0700 | 0.0000 | ∞ | +0.0700 [+0.0480, +0.0920] | beyond |
| openbookqa | gptq | N1 | base | 0.0700 | 0.1000 | 0.7× | -0.0300 [-0.0640, +0.0040] | inconclusive |
| openbookqa | gptq | N2 | base | 0.0700 | 0.1760 | 0.4× | -0.1060 [-0.1420, -0.0700] | within |
| openbookqa | gptq | n4_s1e-4 | base | 0.0700 | 0.0020 | 35.0× | +0.0680 [+0.0460, +0.0900] | beyond |
| openbookqa | gptq | n4_s5e-4 | base | 0.0700 | 0.0260 | 2.7× | +0.0440 [+0.0220, +0.0660] | beyond |
| openbookqa | gptq | N3 | gptq | 0.0700 | 0.0705 | 1.0× | -0.0005 [-0.0150, +0.0145] | inconclusive |
| openbookqa | awq | N0 | base | 0.0540 | 0.0000 | ∞ | +0.0540 [+0.0340, +0.0740] | beyond |
| openbookqa | awq | N1 | base | 0.0540 | 0.1000 | 0.5× | -0.0460 [-0.0780, -0.0140] | within |
| openbookqa | awq | N2 | base | 0.0540 | 0.1760 | 0.3× | -0.1220 [-0.1580, -0.0860] | within |
| openbookqa | awq | n4_s1e-4 | base | 0.0540 | 0.0020 | 27.0× | +0.0520 [+0.0320, +0.0720] | beyond |
| openbookqa | awq | n4_s5e-4 | base | 0.0540 | 0.0260 | 2.1× | +0.0280 [+0.0080, +0.0480] | beyond |
| openbookqa | awq | N3 | awq | 0.0540 | 0.0280 | 1.9× | +0.0260 [+0.0085, +0.0445] | beyond |
| openbookqa | bnb4 | N0 | base | 0.0460 | 0.0000 | ∞ | +0.0460 [+0.0280, +0.0640] | beyond |
| openbookqa | bnb4 | N1 | base | 0.0460 | 0.1000 | 0.5× | -0.0540 [-0.0860, -0.0240] | within |
| openbookqa | bnb4 | N2 | base | 0.0460 | 0.1760 | 0.3× | -0.1300 [-0.1660, -0.0960] | within |
| openbookqa | bnb4 | n4_s1e-4 | base | 0.0460 | 0.0020 | 23.0× | +0.0440 [+0.0260, +0.0640] | beyond |
| openbookqa | bnb4 | n4_s5e-4 | base | 0.0460 | 0.0260 | 1.8× | +0.0200 [+0.0020, +0.0400] | beyond |
| hellaswag | gptq | N0 | base | 0.0301 | 0.0005 | 62.5× | +0.0296 [+0.0262, +0.0329] | beyond |
| hellaswag | gptq | N1 | base | 0.0301 | 0.0556 | 0.5× | -0.0255 [-0.0305, -0.0206] | within |
| hellaswag | gptq | N2 | base | 0.0301 | 0.0502 | 0.6× | -0.0201 [-0.0247, -0.0154] | within |
| hellaswag | gptq | n4_s1e-4 | base | 0.0301 | 0.0021 | 14.4× | +0.0280 [+0.0246, +0.0314] | beyond |
| hellaswag | gptq | n4_s5e-4 | base | 0.0301 | 0.0115 | 2.6× | +0.0186 [+0.0152, +0.0221] | beyond |
| hellaswag | gptq | N3 | gptq | 0.0301 | 0.0290 | 1.0× | +0.0011 [-0.0015, +0.0037] | within |
| hellaswag | awq | N0 | base | 0.0284 | 0.0005 | 59.0× | +0.0279 [+0.0247, +0.0312] | beyond |
| hellaswag | awq | N1 | base | 0.0284 | 0.0556 | 0.5× | -0.0272 [-0.0320, -0.0225] | within |
| hellaswag | awq | N2 | base | 0.0284 | 0.0502 | 0.6× | -0.0218 [-0.0265, -0.0172] | within |
| hellaswag | awq | n4_s1e-4 | base | 0.0284 | 0.0021 | 13.6× | +0.0263 [+0.0231, +0.0296] | beyond |
| hellaswag | awq | n4_s5e-4 | base | 0.0284 | 0.0115 | 2.5× | +0.0169 [+0.0136, +0.0204] | beyond |
| hellaswag | awq | N3 | awq | 0.0284 | 0.0131 | 2.2× | +0.0153 [+0.0123, +0.0183] | beyond |
| hellaswag | bnb4 | N0 | base | 0.0245 | 0.0005 | 50.9× | +0.0240 [+0.0211, +0.0270] | beyond |
| hellaswag | bnb4 | N1 | base | 0.0245 | 0.0556 | 0.4× | -0.0311 [-0.0358, -0.0264] | within |
| hellaswag | bnb4 | N2 | base | 0.0245 | 0.0502 | 0.5× | -0.0257 [-0.0303, -0.0211] | within |
| hellaswag | bnb4 | n4_s1e-4 | base | 0.0245 | 0.0021 | 11.7× | +0.0224 [+0.0194, +0.0254] | beyond |
| hellaswag | bnb4 | n4_s5e-4 | base | 0.0245 | 0.0115 | 2.1× | +0.0130 [+0.0099, +0.0162] | beyond |

### Appendix: C − D, noise on the same quantized model, flips

| benchmark | method | noise source | noise measured on | C | D | ratio | C − D [95% CI] | label |
|---|---|---|---|---|---|---|---|---|
| arc_easy | gptq | N1 | gptq | 0.0715 | 0.0497 | 1.4× | +0.0219 [+0.0097, +0.0349] | beyond |
| arc_easy | gptq | N2 | gptq | 0.0715 | 0.0808 | 0.9× | -0.0093 [-0.0210, +0.0025] | inconclusive |
| arc_easy | awq | N1 | awq | 0.0665 | 0.0421 | 1.6× | +0.0244 [+0.0126, +0.0366] | beyond |
| arc_easy | awq | N2 | awq | 0.0665 | 0.0791 | 0.8× | -0.0126 [-0.0248, +0.0000] | inconclusive |
| arc_easy | bnb4 | N1 | bnb4 | 0.0686 | 0.0539 | 1.3× | +0.0147 [+0.0017, +0.0278] | beyond |
| arc_easy | bnb4 | N2 | bnb4 | 0.0686 | 0.0985 | 0.7× | -0.0299 [-0.0425, -0.0177] | within |
| boolq | gptq | N1 | gptq | 0.0419 | 0.0349 | 1.2× | +0.0070 [-0.0015, +0.0156] | inconclusive |
| boolq | gptq | N2 | gptq | 0.0419 | 0.0281 | 1.5× | +0.0138 [+0.0064, +0.0211] | beyond |
| boolq | awq | N1 | awq | 0.0315 | 0.0297 | 1.1× | +0.0018 [-0.0058, +0.0098] | within |
| boolq | awq | N2 | awq | 0.0315 | 0.0263 | 1.2× | +0.0052 [-0.0018, +0.0122] | inconclusive |
| boolq | bnb4 | N1 | bnb4 | 0.0278 | 0.0309 | 0.9× | -0.0031 [-0.0110, +0.0049] | inconclusive |
| boolq | bnb4 | N2 | bnb4 | 0.0278 | 0.0229 | 1.2× | +0.0049 [-0.0012, +0.0113] | inconclusive |
| piqa | gptq | N1 | gptq | 0.0615 | 0.0767 | 0.8× | -0.0152 [-0.0299, -0.0005] | within |
| piqa | gptq | N2 | gptq | 0.0615 | 0.0854 | 0.7× | -0.0239 [-0.0381, -0.0098] | within |
| piqa | awq | N1 | awq | 0.0598 | 0.0854 | 0.7× | -0.0256 [-0.0408, -0.0109] | within |
| piqa | awq | N2 | awq | 0.0598 | 0.0843 | 0.7× | -0.0245 [-0.0386, -0.0103] | within |
| piqa | bnb4 | N1 | bnb4 | 0.0517 | 0.0740 | 0.7× | -0.0223 [-0.0365, -0.0082] | within |
| piqa | bnb4 | N2 | bnb4 | 0.0517 | 0.0822 | 0.6× | -0.0305 [-0.0441, -0.0169] | within |
| openbookqa | gptq | N1 | gptq | 0.0700 | 0.1000 | 0.7× | -0.0300 [-0.0620, +0.0020] | inconclusive |
| openbookqa | gptq | N2 | gptq | 0.0700 | 0.1920 | 0.4× | -0.1220 [-0.1580, -0.0860] | within |
| openbookqa | awq | N1 | awq | 0.0540 | 0.1120 | 0.5× | -0.0580 [-0.0900, -0.0240] | within |
| openbookqa | awq | N2 | awq | 0.0540 | 0.1820 | 0.3× | -0.1280 [-0.1640, -0.0920] | within |
| openbookqa | bnb4 | N1 | bnb4 | 0.0460 | 0.1080 | 0.4× | -0.0620 [-0.0940, -0.0300] | within |
| openbookqa | bnb4 | N2 | bnb4 | 0.0460 | 0.1620 | 0.3× | -0.1160 [-0.1520, -0.0820] | within |
| hellaswag | gptq | N1 | gptq | 0.0301 | 0.0576 | 0.5× | -0.0275 [-0.0325, -0.0224] | within |
| hellaswag | gptq | N2 | gptq | 0.0301 | 0.0498 | 0.6× | -0.0197 [-0.0244, -0.0150] | within |
| hellaswag | awq | N1 | awq | 0.0284 | 0.0567 | 0.5× | -0.0283 [-0.0331, -0.0234] | within |
| hellaswag | awq | N2 | awq | 0.0284 | 0.0484 | 0.6× | -0.0200 [-0.0246, -0.0155] | within |
| hellaswag | bnb4 | N1 | bnb4 | 0.0245 | 0.0560 | 0.4× | -0.0315 [-0.0363, -0.0266] | within |
| hellaswag | bnb4 | N2 | bnb4 | 0.0245 | 0.0545 | 0.4× | -0.0300 [-0.0347, -0.0253] | within |

### Appendix: compression within N1 set A vs N1 noise on base, flips

| benchmark | method | noise source | noise measured on | C | D | ratio | C − D [95% CI] | label |
|---|---|---|---|---|---|---|---|---|
| arc_easy | gptq | N1 | base | 0.0530 | 0.0480 | 1.1× | +0.0051 [-0.0046, +0.0147] | inconclusive |
| arc_easy | awq | N1 | base | 0.0417 | 0.0480 | 0.9× | -0.0063 [-0.0156, +0.0029] | inconclusive |
| arc_easy | bnb4 | N1 | base | 0.0434 | 0.0480 | 0.9× | -0.0046 [-0.0143, +0.0051] | inconclusive |
| boolq | gptq | N1 | base | 0.0398 | 0.0284 | 1.4× | +0.0113 [+0.0043, +0.0183] | beyond |
| boolq | awq | N1 | base | 0.0324 | 0.0284 | 1.1× | +0.0040 [-0.0031, +0.0107] | inconclusive |
| boolq | bnb4 | N1 | base | 0.0312 | 0.0284 | 1.1× | +0.0028 [-0.0040, +0.0092] | within |
| piqa | gptq | N1 | base | 0.0669 | 0.0838 | 0.8× | -0.0169 [-0.0305, -0.0033] | within |
| piqa | awq | N1 | base | 0.0522 | 0.0838 | 0.6× | -0.0316 [-0.0452, -0.0180] | within |
| piqa | bnb4 | N1 | base | 0.0577 | 0.0838 | 0.7× | -0.0261 [-0.0397, -0.0125] | within |
| openbookqa | gptq | N1 | base | 0.0760 | 0.1000 | 0.8× | -0.0240 [-0.0540, +0.0060] | inconclusive |
| openbookqa | awq | N1 | base | 0.0560 | 0.1000 | 0.6× | -0.0440 [-0.0740, -0.0140] | within |
| openbookqa | bnb4 | N1 | base | 0.0420 | 0.1000 | 0.4× | -0.0580 [-0.0880, -0.0300] | within |
| hellaswag | gptq | N1 | base | 0.0314 | 0.0556 | 0.6× | -0.0242 [-0.0292, -0.0191] | within |
| hellaswag | awq | N1 | base | 0.0291 | 0.0556 | 0.5× | -0.0265 [-0.0314, -0.0216] | within |
| hellaswag | bnb4 | N1 | base | 0.0289 | 0.0556 | 0.5× | -0.0267 [-0.0317, -0.0218] | within |

### Appendix: compression within the N2 alternative vs N2 noise on base, flips

| benchmark | method | noise source | noise measured on | C | D | ratio | C − D [95% CI] | label |
|---|---|---|---|---|---|---|---|---|
| arc_easy | gptq | N2 | base | 0.0614 | 0.0808 | 0.8× | -0.0194 [-0.0311, -0.0076] | within |
| arc_easy | awq | N2 | base | 0.0648 | 0.0808 | 0.8× | -0.0160 [-0.0278, -0.0042] | within |
| arc_easy | bnb4 | N2 | base | 0.0551 | 0.0808 | 0.7× | -0.0257 [-0.0383, -0.0130] | within |
| boolq | gptq | N2 | base | 0.0379 | 0.0242 | 1.6× | +0.0138 [+0.0061, +0.0211] | beyond |
| boolq | awq | N2 | base | 0.0336 | 0.0242 | 1.4× | +0.0095 [+0.0024, +0.0165] | beyond |
| boolq | bnb4 | N2 | base | 0.0297 | 0.0242 | 1.2× | +0.0055 [-0.0006, +0.0116] | inconclusive |
| piqa | gptq | N2 | base | 0.0767 | 0.0843 | 0.9× | -0.0076 [-0.0223, +0.0065] | inconclusive |
| piqa | awq | N2 | base | 0.0631 | 0.0843 | 0.7× | -0.0212 [-0.0354, -0.0071] | within |
| piqa | bnb4 | N2 | base | 0.0528 | 0.0843 | 0.6× | -0.0316 [-0.0452, -0.0185] | within |
| openbookqa | gptq | N2 | base | 0.1060 | 0.1760 | 0.6× | -0.0700 [-0.1060, -0.0340] | within |
| openbookqa | awq | N2 | base | 0.0800 | 0.1760 | 0.5× | -0.0960 [-0.1320, -0.0600] | within |
| openbookqa | bnb4 | N2 | base | 0.0800 | 0.1760 | 0.5× | -0.0960 [-0.1320, -0.0600] | within |
| hellaswag | gptq | N2 | base | 0.0327 | 0.0502 | 0.7× | -0.0175 [-0.0221, -0.0126] | within |
| hellaswag | awq | N2 | base | 0.0314 | 0.0502 | 0.6× | -0.0188 [-0.0233, -0.0142] | within |
| hellaswag | bnb4 | N2 | base | 0.0306 | 0.0502 | 0.6× | -0.0196 [-0.0243, -0.0148] | within |

### Appendix: N3 with the two-seed version (k = 1, 2), flips

| benchmark | method | noise source | noise measured on | C | D | ratio | C − D [95% CI] | label |
|---|---|---|---|---|---|---|---|---|
| arc_easy | gptq | N3k12 | gptq | 0.0715 | 0.0772 | 0.9× | -0.0057 [-0.0147, +0.0034] | inconclusive |
| arc_easy | awq | N3k12 | awq | 0.0665 | 0.0339 | 2.0× | +0.0326 [+0.0234, +0.0423] | beyond |
| boolq | gptq | N3k12 | gptq | 0.0419 | 0.0476 | 0.9× | -0.0057 [-0.0115, +0.0002] | inconclusive |
| boolq | awq | N3k12 | awq | 0.0315 | 0.0180 | 1.7× | +0.0135 [+0.0072, +0.0197] | beyond |
| piqa | gptq | N3k12 | gptq | 0.0615 | 0.0661 | 0.9× | -0.0046 [-0.0141, +0.0049] | inconclusive |
| piqa | awq | N3k12 | awq | 0.0598 | 0.0313 | 1.9× | +0.0286 [+0.0188, +0.0386] | beyond |
| openbookqa | gptq | N3k12 | gptq | 0.0700 | 0.0750 | 0.9× | -0.0050 [-0.0230, +0.0130] | inconclusive |
| openbookqa | awq | N3k12 | awq | 0.0540 | 0.0290 | 1.9× | +0.0250 [+0.0060, +0.0440] | beyond |
| hellaswag | gptq | N3k12 | gptq | 0.0301 | 0.0276 | 1.1× | +0.0025 [-0.0002, +0.0053] | within |
| hellaswag | awq | N3k12 | awq | 0.0284 | 0.0134 | 2.1× | +0.0149 [+0.0119, +0.0181] | beyond |

### Appendix: C − D, primary comparisons, ece_db

| benchmark | method | noise source | noise measured on | C | D | ratio | C − D [95% CI] | label |
|---|---|---|---|---|---|---|---|---|
| arc_easy | gptq | N0 | base | 0.0050 | 0.0006 | 7.8× | +0.0044 [-0.0006, +0.0218] | inconclusive |
| arc_easy | gptq | N1 | base | 0.0050 | 0.0112 | 0.4× | -0.0062 [-0.0228, +0.0144] | inconclusive |
| arc_easy | gptq | N2 | base | 0.0050 | 0.0198 | 0.3× | -0.0148 [-0.0286, +0.0083] | inconclusive |
| arc_easy | gptq | n4_s1e-4 | base | 0.0050 | 0.0003 | 15.1× | +0.0047 [-0.0027, +0.0207] | inconclusive |
| arc_easy | gptq | n4_s5e-4 | base | 0.0050 | 0.0037 | 1.4× | +0.0014 [-0.0078, +0.0179] | inconclusive |
| arc_easy | gptq | N3 | gptq | 0.0050 | 0.0036 | 1.4× | +0.0014 [-0.0102, +0.0137] | inconclusive |
| arc_easy | awq | N0 | base | 0.0026 | 0.0006 | 4.1× | +0.0020 [-0.0006, +0.0188] | inconclusive |
| arc_easy | awq | N1 | base | 0.0026 | 0.0112 | 0.2× | -0.0086 [-0.0231, +0.0117] | inconclusive |
| arc_easy | awq | N2 | base | 0.0026 | 0.0198 | 0.1× | -0.0172 [-0.0292, +0.0070] | inconclusive |
| arc_easy | awq | n4_s1e-4 | base | 0.0026 | 0.0003 | 7.9× | +0.0023 [-0.0030, +0.0179] | inconclusive |
| arc_easy | awq | n4_s5e-4 | base | 0.0026 | 0.0037 | 0.7× | -0.0011 [-0.0083, +0.0150] | inconclusive |
| arc_easy | awq | N3 | awq | 0.0026 | 0.0024 | 1.1× | +0.0002 [-0.0071, +0.0127] | inconclusive |
| arc_easy | bnb4 | N0 | base | 0.0077 | 0.0006 | 12.0× | +0.0071 [-0.0004, +0.0232] | inconclusive |
| arc_easy | bnb4 | N1 | base | 0.0077 | 0.0112 | 0.7× | -0.0035 [-0.0219, +0.0160] | inconclusive |
| arc_easy | bnb4 | N2 | base | 0.0077 | 0.0198 | 0.4× | -0.0121 [-0.0272, +0.0091] | inconclusive |
| arc_easy | bnb4 | n4_s1e-4 | base | 0.0077 | 0.0003 | 23.2× | +0.0074 [-0.0028, +0.0227] | inconclusive |
| arc_easy | bnb4 | n4_s5e-4 | base | 0.0077 | 0.0037 | 2.1× | +0.0040 [-0.0070, +0.0196] | inconclusive |
| boolq | gptq | N0 | base | 0.0030 | 0.0007 | 4.6× | +0.0024 [-0.0013, +0.0146] | inconclusive |
| boolq | gptq | N1 | base | 0.0030 | 0.0052 | 0.6× | -0.0022 [-0.0124, +0.0119] | inconclusive |
| boolq | gptq | N2 | base | 0.0030 | 0.0028 | 1.1× | +0.0002 [-0.0086, +0.0108] | inconclusive |
| boolq | gptq | n4_s1e-4 | base | 0.0030 | 0.0018 | 1.7× | +0.0012 [-0.0023, +0.0141] | inconclusive |
| boolq | gptq | n4_s5e-4 | base | 0.0030 | 0.0025 | 1.2× | +0.0005 [-0.0076, +0.0116] | inconclusive |
| boolq | gptq | N3 | gptq | 0.0030 | 0.0081 | 0.4× | -0.0051 [-0.0106, +0.0063] | inconclusive |
| boolq | awq | N0 | base | 0.0115 | 0.0007 | 17.7× | +0.0109 [-0.0003, +0.0231] | inconclusive |
| boolq | awq | N1 | base | 0.0115 | 0.0052 | 2.2× | +0.0063 [-0.0092, +0.0199] | inconclusive |
| boolq | awq | N2 | base | 0.0115 | 0.0028 | 4.1× | +0.0087 [-0.0091, +0.0210] | inconclusive |
| boolq | awq | n4_s1e-4 | base | 0.0115 | 0.0018 | 6.3× | +0.0097 [-0.0011, +0.0227] | inconclusive |
| boolq | awq | n4_s5e-4 | base | 0.0115 | 0.0025 | 4.7× | +0.0091 [-0.0069, +0.0216] | inconclusive |
| boolq | awq | N3 | awq | 0.0115 | 0.0022 | 5.2× | +0.0093 [-0.0039, +0.0194] | inconclusive |
| boolq | bnb4 | N0 | base | 0.0098 | 0.0007 | 15.0× | +0.0091 [-0.0003, +0.0208] | inconclusive |
| boolq | bnb4 | N1 | base | 0.0098 | 0.0052 | 1.9× | +0.0046 [-0.0094, +0.0179] | inconclusive |
| boolq | bnb4 | N2 | base | 0.0098 | 0.0028 | 3.5× | +0.0070 [-0.0061, +0.0172] | inconclusive |
| boolq | bnb4 | n4_s1e-4 | base | 0.0098 | 0.0018 | 5.3× | +0.0080 [-0.0007, +0.0201] | inconclusive |
| boolq | bnb4 | n4_s5e-4 | base | 0.0098 | 0.0025 | 4.0× | +0.0073 [-0.0043, +0.0172] | inconclusive |
| piqa | gptq | N0 | base | 0.0041 | 0.0005 | 9.1× | +0.0037 [-0.0005, +0.0186] | inconclusive |
| piqa | gptq | N1 | base | 0.0041 | 0.0154 | 0.3× | -0.0113 [-0.0272, +0.0110] | inconclusive |
| piqa | gptq | N2 | base | 0.0041 | 0.0050 | 0.8× | -0.0009 [-0.0189, +0.0148] | inconclusive |
| piqa | gptq | n4_s1e-4 | base | 0.0041 | 0.0004 | 10.4× | +0.0037 [-0.0025, +0.0179] | inconclusive |
| piqa | gptq | n4_s5e-4 | base | 0.0041 | 0.0005 | 8.3× | +0.0036 [-0.0052, +0.0165] | inconclusive |
| piqa | gptq | N3 | gptq | 0.0041 | 0.0036 | 1.1× | +0.0005 [-0.0085, +0.0106] | inconclusive |
| piqa | awq | N0 | base | 0.0159 | 0.0005 | 35.0× | +0.0154 [+0.0014, +0.0300] | beyond |
| piqa | awq | N1 | base | 0.0159 | 0.0154 | 1.0× | +0.0004 [-0.0212, +0.0223] | inconclusive |
| piqa | awq | N2 | base | 0.0159 | 0.0050 | 3.2× | +0.0109 [-0.0154, +0.0262] | inconclusive |
| piqa | awq | n4_s1e-4 | base | 0.0159 | 0.0004 | 40.2× | +0.0155 [-0.0001, +0.0294] | inconclusive |
| piqa | awq | n4_s5e-4 | base | 0.0159 | 0.0005 | 32.1× | +0.0154 [-0.0016, +0.0277] | inconclusive |
| piqa | awq | N3 | awq | 0.0159 | 0.0033 | 4.8× | +0.0126 [-0.0044, +0.0246] | inconclusive |
| piqa | bnb4 | N0 | base | 0.0058 | 0.0005 | 12.9× | +0.0054 [-0.0005, +0.0191] | inconclusive |
| piqa | bnb4 | N1 | base | 0.0058 | 0.0154 | 0.4× | -0.0096 [-0.0266, +0.0116] | inconclusive |
| piqa | bnb4 | N2 | base | 0.0058 | 0.0050 | 1.2× | +0.0009 [-0.0193, +0.0153] | inconclusive |
| piqa | bnb4 | n4_s1e-4 | base | 0.0058 | 0.0004 | 14.8× | +0.0055 [-0.0023, +0.0183] | inconclusive |
| piqa | bnb4 | n4_s5e-4 | base | 0.0058 | 0.0005 | 11.8× | +0.0054 [-0.0050, +0.0168] | inconclusive |
| openbookqa | gptq | N0 | base | 0.0143 | 0.0003 | 45.9× | +0.0140 [-0.0004, +0.0326] | inconclusive |
| openbookqa | gptq | N1 | base | 0.0143 | 0.0060 | 2.4× | +0.0084 [-0.0258, +0.0268] | inconclusive |
| openbookqa | gptq | N2 | base | 0.0143 | 0.0202 | 0.7× | -0.0059 [-0.0514, +0.0243] | inconclusive |
| openbookqa | gptq | n4_s1e-4 | base | 0.0143 | 0.0024 | 5.9× | +0.0119 [-0.0025, +0.0313] | inconclusive |
| openbookqa | gptq | n4_s5e-4 | base | 0.0143 | 0.0052 | 2.8× | +0.0091 [-0.0080, +0.0278] | inconclusive |
| openbookqa | gptq | N3 | gptq | 0.0143 | 0.0130 | 1.1× | +0.0013 [-0.0149, +0.0119] | inconclusive |
| openbookqa | awq | N0 | base | 0.0044 | 0.0003 | 14.2× | +0.0041 [-0.0009, +0.0240] | inconclusive |
| openbookqa | awq | N1 | base | 0.0044 | 0.0060 | 0.7× | -0.0015 [-0.0287, +0.0185] | inconclusive |
| openbookqa | awq | N2 | base | 0.0044 | 0.0202 | 0.2× | -0.0158 [-0.0528, +0.0157] | inconclusive |
| openbookqa | awq | n4_s1e-4 | base | 0.0044 | 0.0024 | 1.8× | +0.0020 [-0.0037, +0.0226] | inconclusive |
| openbookqa | awq | n4_s5e-4 | base | 0.0044 | 0.0052 | 0.9× | -0.0008 [-0.0109, +0.0198] | inconclusive |
| openbookqa | awq | N3 | awq | 0.0044 | 0.0063 | 0.7× | -0.0018 [-0.0113, +0.0137] | inconclusive |
| openbookqa | bnb4 | N0 | base | 0.0154 | 0.0003 | 49.3× | +0.0151 [-0.0004, +0.0312] | inconclusive |
| openbookqa | bnb4 | N1 | base | 0.0154 | 0.0060 | 2.6× | +0.0094 [-0.0251, +0.0258] | inconclusive |
| openbookqa | bnb4 | N2 | base | 0.0154 | 0.0202 | 0.8× | -0.0049 [-0.0508, +0.0229] | inconclusive |
| openbookqa | bnb4 | n4_s1e-4 | base | 0.0154 | 0.0024 | 6.4× | +0.0130 [-0.0025, +0.0301] | inconclusive |
| openbookqa | bnb4 | n4_s5e-4 | base | 0.0154 | 0.0052 | 3.0× | +0.0102 [-0.0076, +0.0268] | inconclusive |
| hellaswag | gptq | N0 | base | 0.0097 | 0.0002 | 47.1× | +0.0095 [+0.0060, +0.0141] | beyond |
| hellaswag | gptq | N1 | base | 0.0097 | 0.0104 | 0.9× | -0.0008 [-0.0071, +0.0065] | within |
| hellaswag | gptq | N2 | base | 0.0097 | 0.0017 | 5.7× | +0.0080 [+0.0021, +0.0123] | beyond |
| hellaswag | gptq | n4_s1e-4 | base | 0.0097 | 0.0004 | 24.5× | +0.0093 [+0.0057, +0.0139] | beyond |
| hellaswag | gptq | n4_s5e-4 | base | 0.0097 | 0.0005 | 17.7× | +0.0091 [+0.0051, +0.0134] | beyond |
| hellaswag | gptq | N3 | gptq | 0.0097 | 0.0015 | 6.3× | +0.0081 [+0.0042, +0.0114] | beyond |
| hellaswag | awq | N0 | base | 0.0053 | 0.0002 | 25.7× | +0.0051 [+0.0013, +0.0095] | beyond |
| hellaswag | awq | N1 | base | 0.0053 | 0.0104 | 0.5× | -0.0051 [-0.0116, +0.0019] | inconclusive |
| hellaswag | awq | N2 | base | 0.0053 | 0.0017 | 3.1× | +0.0036 [-0.0025, +0.0076] | within |
| hellaswag | awq | n4_s1e-4 | base | 0.0053 | 0.0004 | 13.4× | +0.0049 [+0.0010, +0.0092] | beyond |
| hellaswag | awq | n4_s5e-4 | base | 0.0053 | 0.0005 | 9.7× | +0.0048 [+0.0006, +0.0088] | beyond |
| hellaswag | awq | N3 | awq | 0.0053 | 0.0007 | 7.8× | +0.0046 [+0.0005, +0.0082] | beyond |
| hellaswag | bnb4 | N0 | base | 0.0059 | 0.0002 | 28.6× | +0.0057 [+0.0023, +0.0096] | beyond |
| hellaswag | bnb4 | N1 | base | 0.0059 | 0.0104 | 0.6× | -0.0045 [-0.0109, +0.0022] | inconclusive |
| hellaswag | bnb4 | N2 | base | 0.0059 | 0.0017 | 3.5× | +0.0042 [-0.0018, +0.0079] | within |
| hellaswag | bnb4 | n4_s1e-4 | base | 0.0059 | 0.0004 | 14.9× | +0.0055 [+0.0020, +0.0094] | beyond |
| hellaswag | bnb4 | n4_s5e-4 | base | 0.0059 | 0.0005 | 10.7× | +0.0053 [+0.0013, +0.0090] | beyond |

### Appendix: C − D, noise on the same quantized model, ece_db

| benchmark | method | noise source | noise measured on | C | D | ratio | C − D [95% CI] | label |
|---|---|---|---|---|---|---|---|---|
| arc_easy | gptq | N1 | gptq | 0.0050 | 0.0053 | 1.0× | -0.0002 [-0.0177, +0.0170] | inconclusive |
| arc_easy | gptq | N2 | gptq | 0.0050 | 0.0145 | 0.3× | -0.0095 [-0.0268, +0.0171] | inconclusive |
| arc_easy | awq | N1 | awq | 0.0026 | 0.0200 | 0.1× | -0.0174 [-0.0297, +0.0073] | inconclusive |
| arc_easy | awq | N2 | awq | 0.0026 | 0.0068 | 0.4× | -0.0042 [-0.0186, +0.0151] | inconclusive |
| arc_easy | bnb4 | N1 | bnb4 | 0.0077 | 0.0011 | 7.0× | +0.0066 [-0.0133, +0.0192] | inconclusive |
| arc_easy | bnb4 | N2 | bnb4 | 0.0077 | 0.0155 | 0.5× | -0.0078 [-0.0293, +0.0183] | inconclusive |
| boolq | gptq | N1 | gptq | 0.0030 | 0.0002 | 13.0× | +0.0028 [-0.0109, +0.0122] | inconclusive |
| boolq | gptq | N2 | gptq | 0.0030 | 0.0000 | 104.1× | +0.0030 [-0.0087, +0.0123] | inconclusive |
| boolq | awq | N1 | awq | 0.0115 | 0.0027 | 4.2× | +0.0088 [-0.0083, +0.0203] | inconclusive |
| boolq | awq | N2 | awq | 0.0115 | 0.0148 | 0.8× | -0.0032 [-0.0149, +0.0102] | inconclusive |
| boolq | bnb4 | N1 | bnb4 | 0.0098 | 0.0139 | 0.7× | -0.0041 [-0.0187, +0.0125] | inconclusive |
| boolq | bnb4 | N2 | bnb4 | 0.0098 | 0.0054 | 1.8× | +0.0044 [-0.0074, +0.0153] | inconclusive |
| piqa | gptq | N1 | gptq | 0.0041 | 0.0053 | 0.8× | -0.0012 [-0.0177, +0.0143] | inconclusive |
| piqa | gptq | N2 | gptq | 0.0041 | 0.0049 | 0.8× | -0.0008 [-0.0170, +0.0146] | inconclusive |
| piqa | awq | N1 | awq | 0.0159 | 0.0168 | 0.9× | -0.0010 [-0.0214, +0.0211] | inconclusive |
| piqa | awq | N2 | awq | 0.0159 | 0.0072 | 2.2× | +0.0086 [-0.0096, +0.0226] | inconclusive |
| piqa | bnb4 | N1 | bnb4 | 0.0058 | 0.0102 | 0.6× | -0.0043 [-0.0242, +0.0121] | inconclusive |
| piqa | bnb4 | N2 | bnb4 | 0.0058 | 0.0031 | 1.9× | +0.0028 [-0.0133, +0.0137] | inconclusive |
| openbookqa | gptq | N1 | gptq | 0.0143 | 0.0046 | 3.1× | +0.0098 [-0.0213, +0.0268] | inconclusive |
| openbookqa | gptq | N2 | gptq | 0.0143 | 0.0363 | 0.4× | -0.0220 [-0.0572, +0.0119] | inconclusive |
| openbookqa | awq | N1 | awq | 0.0044 | 0.0059 | 0.7× | -0.0015 [-0.0284, +0.0182] | inconclusive |
| openbookqa | awq | N2 | awq | 0.0044 | 0.0287 | 0.2× | -0.0242 [-0.0592, +0.0078] | inconclusive |
| openbookqa | bnb4 | N1 | bnb4 | 0.0154 | 0.0190 | 0.8× | -0.0036 [-0.0337, +0.0227] | inconclusive |
| openbookqa | bnb4 | N2 | bnb4 | 0.0154 | 0.0207 | 0.7× | -0.0054 [-0.0410, +0.0200] | inconclusive |
| hellaswag | gptq | N1 | gptq | 0.0097 | 0.0140 | 0.7× | -0.0043 [-0.0109, +0.0029] | inconclusive |
| hellaswag | gptq | N2 | gptq | 0.0097 | 0.0014 | 7.1× | +0.0083 [+0.0013, +0.0129] | beyond |
| hellaswag | awq | N1 | awq | 0.0053 | 0.0122 | 0.4× | -0.0069 [-0.0138, +0.0004] | inconclusive |
| hellaswag | awq | N2 | awq | 0.0053 | 0.0006 | 8.4× | +0.0047 [-0.0026, +0.0083] | within |
| hellaswag | bnb4 | N1 | bnb4 | 0.0059 | 0.0172 | 0.3× | -0.0113 [-0.0179, -0.0048] | within |
| hellaswag | bnb4 | N2 | bnb4 | 0.0059 | 0.0026 | 2.3× | +0.0033 [-0.0038, +0.0084] | within |

### Appendix: compression within N1 set A vs N1 noise on base, ece_db

| benchmark | method | noise source | noise measured on | C | D | ratio | C − D [95% CI] | label |
|---|---|---|---|---|---|---|---|---|
| arc_easy | gptq | N1 | base | 0.0118 | 0.0112 | 1.0× | +0.0006 [-0.0235, +0.0227] | inconclusive |
| arc_easy | awq | N1 | base | 0.0146 | 0.0112 | 1.3× | +0.0034 [-0.0226, +0.0230] | inconclusive |
| arc_easy | bnb4 | N1 | base | 0.0017 | 0.0112 | 0.1× | -0.0096 [-0.0235, +0.0105] | inconclusive |
| boolq | gptq | N1 | base | 0.0103 | 0.0052 | 2.0× | +0.0050 [-0.0080, +0.0175] | inconclusive |
| boolq | awq | N1 | base | 0.0067 | 0.0052 | 1.3× | +0.0015 [-0.0099, +0.0130] | inconclusive |
| boolq | bnb4 | N1 | base | 0.0036 | 0.0052 | 0.7× | -0.0016 [-0.0129, +0.0120] | inconclusive |
| piqa | gptq | N1 | base | 0.0143 | 0.0154 | 0.9× | -0.0011 [-0.0170, +0.0166] | inconclusive |
| piqa | awq | N1 | base | 0.0129 | 0.0154 | 0.8× | -0.0026 [-0.0189, +0.0136] | inconclusive |
| piqa | bnb4 | N1 | base | 0.0170 | 0.0154 | 1.1× | +0.0015 [-0.0132, +0.0195] | inconclusive |
| openbookqa | gptq | N1 | base | 0.0069 | 0.0060 | 1.2× | +0.0009 [-0.0284, +0.0260] | inconclusive |
| openbookqa | awq | N1 | base | 0.0122 | 0.0060 | 2.0× | +0.0062 [-0.0271, +0.0285] | inconclusive |
| openbookqa | bnb4 | N1 | base | 0.0068 | 0.0060 | 1.1× | +0.0009 [-0.0282, +0.0192] | inconclusive |
| hellaswag | gptq | N1 | base | 0.0135 | 0.0104 | 1.3× | +0.0031 [-0.0046, +0.0106] | inconclusive |
| hellaswag | awq | N1 | base | 0.0095 | 0.0104 | 0.9× | -0.0009 [-0.0086, +0.0069] | within |
| hellaswag | bnb4 | N1 | base | 0.0141 | 0.0104 | 1.4× | +0.0037 [-0.0038, +0.0113] | inconclusive |

### Appendix: compression within the N2 alternative vs N2 noise on base, ece_db

| benchmark | method | noise source | noise measured on | C | D | ratio | C − D [95% CI] | label |
|---|---|---|---|---|---|---|---|---|
| arc_easy | gptq | N2 | base | 0.0003 | 0.0198 | 0.0× | -0.0195 [-0.0306, +0.0102] | inconclusive |
| arc_easy | awq | N2 | base | 0.0103 | 0.0198 | 0.5× | -0.0095 [-0.0247, +0.0087] | inconclusive |
| arc_easy | bnb4 | N2 | base | 0.0035 | 0.0198 | 0.2× | -0.0163 [-0.0314, +0.0117] | inconclusive |
| boolq | gptq | N2 | base | 0.0002 | 0.0028 | 0.1× | -0.0026 [-0.0102, +0.0104] | inconclusive |
| boolq | awq | N2 | base | 0.0004 | 0.0028 | 0.1× | -0.0024 [-0.0102, +0.0099] | inconclusive |
| boolq | bnb4 | N2 | base | 0.0016 | 0.0028 | 0.6× | -0.0012 [-0.0105, +0.0099] | inconclusive |
| piqa | gptq | N2 | base | 0.0139 | 0.0050 | 2.8× | +0.0090 [-0.0106, +0.0228] | inconclusive |
| piqa | awq | N2 | base | 0.0136 | 0.0050 | 2.7× | +0.0086 [-0.0100, +0.0229] | inconclusive |
| piqa | bnb4 | N2 | base | 0.0077 | 0.0050 | 1.6× | +0.0028 [-0.0136, +0.0155] | inconclusive |
| openbookqa | gptq | N2 | base | 0.0018 | 0.0202 | 0.1× | -0.0185 [-0.0491, +0.0216] | inconclusive |
| openbookqa | awq | N2 | base | 0.0040 | 0.0202 | 0.2× | -0.0162 [-0.0508, +0.0216] | inconclusive |
| openbookqa | bnb4 | N2 | base | 0.0149 | 0.0202 | 0.7× | -0.0054 [-0.0402, +0.0242] | inconclusive |
| hellaswag | gptq | N2 | base | 0.0094 | 0.0017 | 5.5× | +0.0077 [-0.0006, +0.0125] | inconclusive |
| hellaswag | awq | N2 | base | 0.0042 | 0.0017 | 2.5× | +0.0025 [-0.0054, +0.0071] | within |
| hellaswag | bnb4 | N2 | base | 0.0068 | 0.0017 | 4.0× | +0.0050 [-0.0026, +0.0096] | within |

### Appendix: N3 with the two-seed version (k = 1, 2), ece_db

| benchmark | method | noise source | noise measured on | C | D | ratio | C − D [95% CI] | label |
|---|---|---|---|---|---|---|---|---|
| arc_easy | gptq | N3k12 | gptq | 0.0050 | 0.0037 | 1.3× | +0.0013 [-0.0106, +0.0131] | inconclusive |
| arc_easy | awq | N3k12 | awq | 0.0026 | 0.0009 | 2.8× | +0.0017 [-0.0074, +0.0138] | inconclusive |
| boolq | gptq | N3k12 | gptq | 0.0030 | 0.0069 | 0.4× | -0.0039 [-0.0107, +0.0078] | inconclusive |
| boolq | awq | N3k12 | awq | 0.0115 | 0.0033 | 3.5× | +0.0082 [-0.0046, +0.0187] | inconclusive |
| piqa | gptq | N3k12 | gptq | 0.0041 | 0.0049 | 0.8× | -0.0008 [-0.0105, +0.0096] | inconclusive |
| piqa | awq | N3k12 | awq | 0.0159 | 0.0055 | 2.9× | +0.0104 [-0.0051, +0.0237] | inconclusive |
| openbookqa | gptq | N3k12 | gptq | 0.0143 | 0.0138 | 1.0× | +0.0006 [-0.0179, +0.0125] | inconclusive |
| openbookqa | awq | N3k12 | awq | 0.0044 | 0.0042 | 1.1× | +0.0002 [-0.0120, +0.0153] | inconclusive |
| hellaswag | gptq | N3k12 | gptq | 0.0097 | 0.0013 | 7.7× | +0.0084 [+0.0041, +0.0118] | beyond |
| hellaswag | awq | N3k12 | awq | 0.0053 | 0.0005 | 9.9× | +0.0048 [+0.0004, +0.0084] | beyond |

### Overlap coefficient, compression-flipped vs noise-flipped items

Expected = value under independence, max(|A|, |B|) / n.

| benchmark | method | kind | noise source | on | n compression | n noise | overlap | expected |
|---|---|---|---|---|---|---|---|---|
| arc_easy | gptq | flips | N0 | base | 170 | 4.0 | 1.000 | 0.072 |
| arc_easy | gptq | flips | N1 | base | 170 | 114.0 | 0.202 | 0.072 |
| arc_easy | gptq | flips | N2 | base | 170 | 192.0 | 0.353 | 0.081 |
| arc_easy | gptq | flips | n4_s1e-4 | base | 170 | 15.0 | 0.467 | 0.072 |
| arc_easy | gptq | flips | n4_s5e-4 | base | 170 | 66.0 | 0.394 | 0.072 |
| arc_easy | gptq | flips | N1 | gptq | 170 | 118.0 | 0.212 | 0.072 |
| arc_easy | gptq | flips | N2 | gptq | 170 | 192.0 | 0.453 | 0.081 |
| arc_easy | gptq | flips | N3 | gptq | 170 | 189.5 | 0.532 | 0.080 |
| arc_easy | gptq | allflips | N0 | base | 218 | 5.0 | 1.000 | 0.092 |
| arc_easy | gptq | allflips | N1 | base | 218 | 141.0 | 0.305 | 0.092 |
| arc_easy | gptq | allflips | N2 | base | 218 | 231.0 | 0.390 | 0.097 |
| arc_easy | gptq | allflips | n4_s1e-4 | base | 218 | 24.0 | 0.542 | 0.092 |
| arc_easy | gptq | allflips | n4_s5e-4 | base | 218 | 84.0 | 0.476 | 0.092 |
| arc_easy | gptq | allflips | N1 | gptq | 218 | 139.0 | 0.273 | 0.092 |
| arc_easy | gptq | allflips | N2 | gptq | 218 | 234.0 | 0.468 | 0.098 |
| arc_easy | gptq | allflips | N3 | gptq | 218 | 235.2 | 0.557 | 0.099 |
| arc_easy | awq | flips | N0 | base | 158 | 4.0 | 0.750 | 0.066 |
| arc_easy | awq | flips | N1 | base | 158 | 114.0 | 0.158 | 0.066 |
| arc_easy | awq | flips | N2 | base | 158 | 192.0 | 0.399 | 0.081 |
| arc_easy | awq | flips | n4_s1e-4 | base | 158 | 15.0 | 0.733 | 0.066 |
| arc_easy | awq | flips | n4_s5e-4 | base | 158 | 66.0 | 0.439 | 0.066 |
| arc_easy | awq | flips | N1 | awq | 158 | 100.0 | 0.230 | 0.066 |
| arc_easy | awq | flips | N2 | awq | 158 | 188.0 | 0.405 | 0.079 |
| arc_easy | awq | flips | N3 | awq | 158 | 76.0 | 0.507 | 0.066 |
| arc_easy | awq | allflips | N0 | base | 201 | 5.0 | 0.600 | 0.085 |
| arc_easy | awq | allflips | N1 | base | 201 | 141.0 | 0.206 | 0.085 |
| arc_easy | awq | allflips | N2 | base | 201 | 231.0 | 0.418 | 0.097 |
| arc_easy | awq | allflips | n4_s1e-4 | base | 201 | 24.0 | 0.708 | 0.085 |
| arc_easy | awq | allflips | n4_s5e-4 | base | 201 | 84.0 | 0.476 | 0.085 |
| arc_easy | awq | allflips | N1 | awq | 201 | 127.0 | 0.315 | 0.085 |
| arc_easy | awq | allflips | N2 | awq | 201 | 244.0 | 0.488 | 0.103 |
| arc_easy | awq | allflips | N3 | awq | 201 | 98.5 | 0.569 | 0.085 |
| arc_easy | bnb4 | flips | N0 | base | 163 | 4.0 | 0.250 | 0.069 |
| arc_easy | bnb4 | flips | N1 | base | 163 | 114.0 | 0.184 | 0.069 |
| arc_easy | bnb4 | flips | N2 | base | 163 | 192.0 | 0.344 | 0.081 |
| arc_easy | bnb4 | flips | n4_s1e-4 | base | 163 | 15.0 | 0.533 | 0.069 |
| arc_easy | bnb4 | flips | n4_s5e-4 | base | 163 | 66.0 | 0.409 | 0.069 |
| arc_easy | bnb4 | flips | N1 | bnb4 | 163 | 128.0 | 0.164 | 0.069 |
| arc_easy | bnb4 | flips | N2 | bnb4 | 163 | 234.0 | 0.491 | 0.098 |
| arc_easy | bnb4 | allflips | N0 | base | 202 | 5.0 | 0.400 | 0.085 |
| arc_easy | bnb4 | allflips | N1 | base | 202 | 141.0 | 0.270 | 0.085 |
| arc_easy | bnb4 | allflips | N2 | base | 202 | 231.0 | 0.356 | 0.097 |
| arc_easy | bnb4 | allflips | n4_s1e-4 | base | 202 | 24.0 | 0.625 | 0.085 |
| arc_easy | bnb4 | allflips | n4_s5e-4 | base | 202 | 84.0 | 0.452 | 0.085 |
| arc_easy | bnb4 | allflips | N1 | bnb4 | 202 | 154.0 | 0.214 | 0.085 |
| arc_easy | bnb4 | allflips | N2 | bnb4 | 202 | 294.0 | 0.564 | 0.124 |
| boolq | gptq | flips | N0 | base | 137 | 2.0 | 0.500 | 0.042 |
| boolq | gptq | flips | N1 | base | 137 | 93.0 | 0.237 | 0.042 |
| boolq | gptq | flips | N2 | base | 137 | 79.0 | 0.506 | 0.042 |
| boolq | gptq | flips | n4_s1e-4 | base | 137 | 5.0 | 0.400 | 0.042 |
| boolq | gptq | flips | n4_s5e-4 | base | 137 | 33.0 | 0.455 | 0.042 |
| boolq | gptq | flips | N1 | gptq | 137 | 114.0 | 0.193 | 0.042 |
| boolq | gptq | flips | N2 | gptq | 137 | 92.0 | 0.413 | 0.042 |
| boolq | gptq | flips | N3 | gptq | 137 | 152.5 | 0.546 | 0.047 |
| boolq | gptq | allflips | N0 | base | 137 | 2.0 | 0.500 | 0.042 |
| boolq | gptq | allflips | N1 | base | 137 | 93.0 | 0.237 | 0.042 |
| boolq | gptq | allflips | N2 | base | 137 | 79.0 | 0.506 | 0.042 |
| boolq | gptq | allflips | n4_s1e-4 | base | 137 | 5.0 | 0.400 | 0.042 |
| boolq | gptq | allflips | n4_s5e-4 | base | 137 | 33.0 | 0.455 | 0.042 |
| boolq | gptq | allflips | N1 | gptq | 137 | 114.0 | 0.193 | 0.042 |
| boolq | gptq | allflips | N2 | gptq | 137 | 92.0 | 0.413 | 0.042 |
| boolq | gptq | allflips | N3 | gptq | 137 | 152.5 | 0.546 | 0.047 |
| boolq | awq | flips | N0 | base | 103 | 2.0 | 0.500 | 0.031 |
| boolq | awq | flips | N1 | base | 103 | 93.0 | 0.151 | 0.031 |
| boolq | awq | flips | N2 | base | 103 | 79.0 | 0.304 | 0.031 |
| boolq | awq | flips | n4_s1e-4 | base | 103 | 5.0 | 0.400 | 0.031 |
| boolq | awq | flips | n4_s5e-4 | base | 103 | 33.0 | 0.394 | 0.031 |
| boolq | awq | flips | N1 | awq | 103 | 97.0 | 0.186 | 0.031 |
| boolq | awq | flips | N2 | awq | 103 | 86.0 | 0.314 | 0.031 |
| boolq | awq | flips | N3 | awq | 103 | 53.8 | 0.348 | 0.031 |
| boolq | awq | allflips | N0 | base | 103 | 2.0 | 0.500 | 0.031 |
| boolq | awq | allflips | N1 | base | 103 | 93.0 | 0.151 | 0.031 |
| boolq | awq | allflips | N2 | base | 103 | 79.0 | 0.304 | 0.031 |
| boolq | awq | allflips | n4_s1e-4 | base | 103 | 5.0 | 0.400 | 0.031 |
| boolq | awq | allflips | n4_s5e-4 | base | 103 | 33.0 | 0.394 | 0.031 |
| boolq | awq | allflips | N1 | awq | 103 | 97.0 | 0.186 | 0.031 |
| boolq | awq | allflips | N2 | awq | 103 | 86.0 | 0.314 | 0.031 |
| boolq | awq | allflips | N3 | awq | 103 | 53.8 | 0.348 | 0.031 |
| boolq | bnb4 | flips | N0 | base | 91 | 2.0 | 1.000 | 0.028 |
| boolq | bnb4 | flips | N1 | base | 91 | 93.0 | 0.121 | 0.028 |
| boolq | bnb4 | flips | N2 | base | 91 | 79.0 | 0.354 | 0.028 |
| boolq | bnb4 | flips | n4_s1e-4 | base | 91 | 5.0 | 1.000 | 0.028 |
| boolq | bnb4 | flips | n4_s5e-4 | base | 91 | 33.0 | 0.606 | 0.028 |
| boolq | bnb4 | flips | N1 | bnb4 | 91 | 101.0 | 0.110 | 0.031 |
| boolq | bnb4 | flips | N2 | bnb4 | 91 | 75.0 | 0.400 | 0.028 |
| boolq | bnb4 | allflips | N0 | base | 91 | 2.0 | 1.000 | 0.028 |
| boolq | bnb4 | allflips | N1 | base | 91 | 93.0 | 0.121 | 0.028 |
| boolq | bnb4 | allflips | N2 | base | 91 | 79.0 | 0.354 | 0.028 |
| boolq | bnb4 | allflips | n4_s1e-4 | base | 91 | 5.0 | 1.000 | 0.028 |
| boolq | bnb4 | allflips | n4_s5e-4 | base | 91 | 33.0 | 0.606 | 0.028 |
| boolq | bnb4 | allflips | N1 | bnb4 | 91 | 101.0 | 0.110 | 0.031 |
| boolq | bnb4 | allflips | N2 | bnb4 | 91 | 75.0 | 0.400 | 0.028 |
| piqa | gptq | flips | N0 | base | 113 | 0.0 | n/a | n/a |
| piqa | gptq | flips | N1 | base | 113 | 154.0 | 0.310 | 0.084 |
| piqa | gptq | flips | N2 | base | 113 | 155.0 | 0.398 | 0.084 |
| piqa | gptq | flips | n4_s1e-4 | base | 113 | 4.0 | 0.750 | 0.061 |
| piqa | gptq | flips | n4_s5e-4 | base | 113 | 39.0 | 0.333 | 0.061 |
| piqa | gptq | flips | N1 | gptq | 113 | 141.0 | 0.283 | 0.077 |
| piqa | gptq | flips | N2 | gptq | 113 | 157.0 | 0.398 | 0.085 |
| piqa | gptq | flips | N3 | gptq | 113 | 122.5 | 0.564 | 0.067 |
| piqa | gptq | allflips | N0 | base | 113 | 0.0 | n/a | n/a |
| piqa | gptq | allflips | N1 | base | 113 | 154.0 | 0.310 | 0.084 |
| piqa | gptq | allflips | N2 | base | 113 | 155.0 | 0.398 | 0.084 |
| piqa | gptq | allflips | n4_s1e-4 | base | 113 | 4.0 | 0.750 | 0.061 |
| piqa | gptq | allflips | n4_s5e-4 | base | 113 | 39.0 | 0.333 | 0.061 |
| piqa | gptq | allflips | N1 | gptq | 113 | 141.0 | 0.283 | 0.077 |
| piqa | gptq | allflips | N2 | gptq | 113 | 157.0 | 0.398 | 0.085 |
| piqa | gptq | allflips | N3 | gptq | 113 | 122.5 | 0.564 | 0.067 |
| piqa | awq | flips | N0 | base | 110 | 0.0 | n/a | n/a |
| piqa | awq | flips | N1 | base | 110 | 154.0 | 0.273 | 0.084 |
| piqa | awq | flips | N2 | base | 110 | 155.0 | 0.409 | 0.084 |
| piqa | awq | flips | n4_s1e-4 | base | 110 | 4.0 | 0.250 | 0.060 |
| piqa | awq | flips | n4_s5e-4 | base | 110 | 39.0 | 0.487 | 0.060 |
| piqa | awq | flips | N1 | awq | 110 | 157.0 | 0.300 | 0.085 |
| piqa | awq | flips | N2 | awq | 110 | 155.0 | 0.400 | 0.084 |
| piqa | awq | flips | N3 | awq | 110 | 55.8 | 0.530 | 0.060 |
| piqa | awq | allflips | N0 | base | 110 | 0.0 | n/a | n/a |
| piqa | awq | allflips | N1 | base | 110 | 154.0 | 0.273 | 0.084 |
| piqa | awq | allflips | N2 | base | 110 | 155.0 | 0.409 | 0.084 |
| piqa | awq | allflips | n4_s1e-4 | base | 110 | 4.0 | 0.250 | 0.060 |
| piqa | awq | allflips | n4_s5e-4 | base | 110 | 39.0 | 0.487 | 0.060 |
| piqa | awq | allflips | N1 | awq | 110 | 157.0 | 0.300 | 0.085 |
| piqa | awq | allflips | N2 | awq | 110 | 155.0 | 0.400 | 0.084 |
| piqa | awq | allflips | N3 | awq | 110 | 55.8 | 0.530 | 0.060 |
| piqa | bnb4 | flips | N0 | base | 95 | 0.0 | n/a | n/a |
| piqa | bnb4 | flips | N1 | base | 95 | 154.0 | 0.326 | 0.084 |
| piqa | bnb4 | flips | N2 | base | 95 | 155.0 | 0.463 | 0.084 |
| piqa | bnb4 | flips | n4_s1e-4 | base | 95 | 4.0 | 0.500 | 0.052 |
| piqa | bnb4 | flips | n4_s5e-4 | base | 95 | 39.0 | 0.538 | 0.052 |
| piqa | bnb4 | flips | N1 | bnb4 | 95 | 136.0 | 0.274 | 0.074 |
| piqa | bnb4 | flips | N2 | bnb4 | 95 | 151.0 | 0.442 | 0.082 |
| piqa | bnb4 | allflips | N0 | base | 95 | 0.0 | n/a | n/a |
| piqa | bnb4 | allflips | N1 | base | 95 | 154.0 | 0.326 | 0.084 |
| piqa | bnb4 | allflips | N2 | base | 95 | 155.0 | 0.463 | 0.084 |
| piqa | bnb4 | allflips | n4_s1e-4 | base | 95 | 4.0 | 0.500 | 0.052 |
| piqa | bnb4 | allflips | n4_s5e-4 | base | 95 | 39.0 | 0.538 | 0.052 |
| piqa | bnb4 | allflips | N1 | bnb4 | 95 | 136.0 | 0.274 | 0.074 |
| piqa | bnb4 | allflips | N2 | bnb4 | 95 | 151.0 | 0.442 | 0.082 |
| openbookqa | gptq | flips | N0 | base | 35 | 0.0 | n/a | n/a |
| openbookqa | gptq | flips | N1 | base | 35 | 50.0 | 0.143 | 0.100 |
| openbookqa | gptq | flips | N2 | base | 35 | 88.0 | 0.429 | 0.176 |
| openbookqa | gptq | flips | n4_s1e-4 | base | 35 | 1.0 | 1.000 | 0.070 |
| openbookqa | gptq | flips | n4_s5e-4 | base | 35 | 13.0 | 0.615 | 0.070 |
| openbookqa | gptq | flips | N1 | gptq | 35 | 50.0 | 0.229 | 0.100 |
| openbookqa | gptq | flips | N2 | gptq | 35 | 96.0 | 0.571 | 0.192 |
| openbookqa | gptq | flips | N3 | gptq | 35 | 35.2 | 0.632 | 0.073 |
| openbookqa | gptq | allflips | N0 | base | 61 | 0.0 | n/a | n/a |
| openbookqa | gptq | allflips | N1 | base | 61 | 79.0 | 0.295 | 0.158 |
| openbookqa | gptq | allflips | N2 | base | 61 | 155.0 | 0.541 | 0.310 |
| openbookqa | gptq | allflips | n4_s1e-4 | base | 61 | 2.0 | 0.500 | 0.122 |
| openbookqa | gptq | allflips | n4_s5e-4 | base | 61 | 19.0 | 0.526 | 0.122 |
| openbookqa | gptq | allflips | N1 | gptq | 61 | 79.0 | 0.328 | 0.158 |
| openbookqa | gptq | allflips | N2 | gptq | 61 | 156.0 | 0.557 | 0.312 |
| openbookqa | gptq | allflips | N3 | gptq | 61 | 63.2 | 0.596 | 0.127 |
| openbookqa | awq | flips | N0 | base | 27 | 0.0 | n/a | n/a |
| openbookqa | awq | flips | N1 | base | 27 | 50.0 | 0.185 | 0.100 |
| openbookqa | awq | flips | N2 | base | 27 | 88.0 | 0.444 | 0.176 |
| openbookqa | awq | flips | n4_s1e-4 | base | 27 | 1.0 | 0.000 | 0.054 |
| openbookqa | awq | flips | n4_s5e-4 | base | 27 | 13.0 | 0.462 | 0.054 |
| openbookqa | awq | flips | N1 | awq | 27 | 56.0 | 0.185 | 0.112 |
| openbookqa | awq | flips | N2 | awq | 27 | 91.0 | 0.481 | 0.182 |
| openbookqa | awq | flips | N3 | awq | 27 | 14.0 | 0.519 | 0.054 |
| openbookqa | awq | allflips | N0 | base | 54 | 0.0 | n/a | n/a |
| openbookqa | awq | allflips | N1 | base | 54 | 79.0 | 0.259 | 0.158 |
| openbookqa | awq | allflips | N2 | base | 54 | 155.0 | 0.537 | 0.310 |
| openbookqa | awq | allflips | n4_s1e-4 | base | 54 | 2.0 | 0.500 | 0.108 |
| openbookqa | awq | allflips | n4_s5e-4 | base | 54 | 19.0 | 0.526 | 0.108 |
| openbookqa | awq | allflips | N1 | awq | 54 | 82.0 | 0.296 | 0.164 |
| openbookqa | awq | allflips | N2 | awq | 54 | 144.0 | 0.500 | 0.288 |
| openbookqa | awq | allflips | N3 | awq | 54 | 25.2 | 0.562 | 0.108 |
| openbookqa | bnb4 | flips | N0 | base | 23 | 0.0 | n/a | n/a |
| openbookqa | bnb4 | flips | N1 | base | 23 | 50.0 | 0.174 | 0.100 |
| openbookqa | bnb4 | flips | N2 | base | 23 | 88.0 | 0.565 | 0.176 |
| openbookqa | bnb4 | flips | n4_s1e-4 | base | 23 | 1.0 | 0.000 | 0.046 |
| openbookqa | bnb4 | flips | n4_s5e-4 | base | 23 | 13.0 | 0.462 | 0.046 |
| openbookqa | bnb4 | flips | N1 | bnb4 | 23 | 54.0 | 0.087 | 0.108 |
| openbookqa | bnb4 | flips | N2 | bnb4 | 23 | 81.0 | 0.391 | 0.162 |
| openbookqa | bnb4 | allflips | N0 | base | 50 | 0.0 | n/a | n/a |
| openbookqa | bnb4 | allflips | N1 | base | 50 | 79.0 | 0.280 | 0.158 |
| openbookqa | bnb4 | allflips | N2 | base | 50 | 155.0 | 0.540 | 0.310 |
| openbookqa | bnb4 | allflips | n4_s1e-4 | base | 50 | 2.0 | 0.500 | 0.100 |
| openbookqa | bnb4 | allflips | n4_s5e-4 | base | 50 | 19.0 | 0.526 | 0.100 |
| openbookqa | bnb4 | allflips | N1 | bnb4 | 50 | 83.0 | 0.200 | 0.166 |
| openbookqa | bnb4 | allflips | N2 | bnb4 | 50 | 157.0 | 0.600 | 0.314 |
| hellaswag | gptq | flips | N0 | base | 302 | 9.0 | 0.667 | 0.030 |
| hellaswag | gptq | flips | N1 | base | 302 | 558.0 | 0.358 | 0.056 |
| hellaswag | gptq | flips | N2 | base | 302 | 504.0 | 0.417 | 0.050 |
| hellaswag | gptq | flips | n4_s1e-4 | base | 302 | 21.0 | 0.429 | 0.030 |
| hellaswag | gptq | flips | n4_s5e-4 | base | 302 | 115.0 | 0.461 | 0.030 |
| hellaswag | gptq | flips | N1 | gptq | 302 | 578.0 | 0.368 | 0.058 |
| hellaswag | gptq | flips | N2 | gptq | 302 | 500.0 | 0.374 | 0.050 |
| hellaswag | gptq | flips | N3 | gptq | 302 | 291.2 | 0.527 | 0.030 |
| hellaswag | gptq | allflips | N0 | base | 389 | 12.0 | 0.583 | 0.039 |
| hellaswag | gptq | allflips | N1 | base | 389 | 720.0 | 0.357 | 0.072 |
| hellaswag | gptq | allflips | N2 | base | 389 | 658.0 | 0.414 | 0.066 |
| hellaswag | gptq | allflips | n4_s1e-4 | base | 389 | 25.0 | 0.400 | 0.039 |
| hellaswag | gptq | allflips | n4_s5e-4 | base | 389 | 144.0 | 0.500 | 0.039 |
| hellaswag | gptq | allflips | N1 | gptq | 389 | 760.0 | 0.368 | 0.076 |
| hellaswag | gptq | allflips | N2 | gptq | 389 | 667.0 | 0.414 | 0.066 |
| hellaswag | gptq | allflips | N3 | gptq | 389 | 387.5 | 0.521 | 0.039 |
| hellaswag | awq | flips | N0 | base | 285 | 9.0 | 0.667 | 0.028 |
| hellaswag | awq | flips | N1 | base | 285 | 558.0 | 0.411 | 0.056 |
| hellaswag | awq | flips | N2 | base | 285 | 504.0 | 0.414 | 0.050 |
| hellaswag | awq | flips | n4_s1e-4 | base | 285 | 21.0 | 0.667 | 0.028 |
| hellaswag | awq | flips | n4_s5e-4 | base | 285 | 115.0 | 0.443 | 0.028 |
| hellaswag | awq | flips | N1 | awq | 285 | 569.0 | 0.414 | 0.057 |
| hellaswag | awq | flips | N2 | awq | 285 | 486.0 | 0.418 | 0.048 |
| hellaswag | awq | flips | N3 | awq | 285 | 131.5 | 0.504 | 0.028 |
| hellaswag | awq | allflips | N0 | base | 362 | 12.0 | 0.500 | 0.036 |
| hellaswag | awq | allflips | N1 | base | 362 | 720.0 | 0.406 | 0.072 |
| hellaswag | awq | allflips | N2 | base | 362 | 658.0 | 0.450 | 0.066 |
| hellaswag | awq | allflips | n4_s1e-4 | base | 362 | 25.0 | 0.560 | 0.036 |
| hellaswag | awq | allflips | n4_s5e-4 | base | 362 | 144.0 | 0.451 | 0.036 |
| hellaswag | awq | allflips | N1 | awq | 362 | 732.0 | 0.420 | 0.073 |
| hellaswag | awq | allflips | N2 | awq | 362 | 626.0 | 0.412 | 0.062 |
| hellaswag | awq | allflips | N3 | awq | 362 | 177.2 | 0.493 | 0.036 |
| hellaswag | bnb4 | flips | N0 | base | 246 | 9.0 | 0.778 | 0.024 |
| hellaswag | bnb4 | flips | N1 | base | 246 | 558.0 | 0.407 | 0.056 |
| hellaswag | bnb4 | flips | N2 | base | 246 | 504.0 | 0.415 | 0.050 |
| hellaswag | bnb4 | flips | n4_s1e-4 | base | 246 | 21.0 | 0.524 | 0.024 |
| hellaswag | bnb4 | flips | n4_s5e-4 | base | 246 | 115.0 | 0.383 | 0.024 |
| hellaswag | bnb4 | flips | N1 | bnb4 | 246 | 562.0 | 0.337 | 0.056 |
| hellaswag | bnb4 | flips | N2 | bnb4 | 246 | 547.0 | 0.394 | 0.054 |
| hellaswag | bnb4 | allflips | N0 | base | 331 | 12.0 | 0.667 | 0.033 |
| hellaswag | bnb4 | allflips | N1 | base | 331 | 720.0 | 0.420 | 0.072 |
| hellaswag | bnb4 | allflips | N2 | base | 331 | 658.0 | 0.429 | 0.066 |
| hellaswag | bnb4 | allflips | n4_s1e-4 | base | 331 | 25.0 | 0.520 | 0.033 |
| hellaswag | bnb4 | allflips | n4_s5e-4 | base | 331 | 144.0 | 0.403 | 0.033 |
| hellaswag | bnb4 | allflips | N1 | bnb4 | 331 | 724.0 | 0.378 | 0.072 |
| hellaswag | bnb4 | allflips | N2 | bnb4 | 331 | 710.0 | 0.429 | 0.071 |

### Every run (raw scoring; 95% item-bootstrap CI for accuracy)

| benchmark | run | status | acc | ECE debiased | ECE L1 | Brier | NLL |
|---|---|---|---|---|---|---|---|
| arc_easy | awq_s0 | OK | 0.8114 [0.7955, 0.8270] | 0.1295 | 0.1145 | 0.3070 | 1.0358 |
| arc_easy | awq_s0@n1_a | OK | 0.8603 [0.8464, 0.8737] | 0.1435 | 0.1030 | 0.2421 | 0.9547 |
| arc_easy | awq_s0@n1_b | OK | 0.8662 [0.8523, 0.8796] | 0.1235 | 0.0943 | 0.2219 | 0.8334 |
| arc_easy | awq_s0@n2_alt | OK | 0.8199 [0.8039, 0.8354] | 0.1364 | 0.1167 | 0.2980 | 1.0713 |
| arc_easy | awq_s1 | OK | 0.8131 [0.7976, 0.8287] | 0.1300 | 0.1151 | 0.2974 | 1.0198 |
| arc_easy | awq_s2 | OK | 0.8077 [0.7917, 0.8237] | 0.1281 | 0.1142 | 0.3108 | 1.0408 |
| arc_easy | awq_s3 | OK | 0.8110 [0.7950, 0.8266] | 0.1221 | 0.1098 | 0.3046 | 1.0155 |
| arc_easy | awq_s4 | OK | 0.8089 [0.7929, 0.8245] | 0.1291 | 0.1166 | 0.3100 | 1.0621 |
| arc_easy | base | OK | 0.8182 [0.8026, 0.8333] | 0.1269 | 0.1103 | 0.2961 | 1.0438 |
| arc_easy | base@n1_a | OK | 0.8649 [0.8510, 0.8788] | 0.1289 | 0.0953 | 0.2265 | 0.9328 |
| arc_easy | base@n1_b | OK | 0.8758 [0.8624, 0.8893] | 0.1177 | 0.0883 | 0.2117 | 0.8193 |
| arc_easy | base@n2_alt | OK | 0.8274 [0.8114, 0.8422] | 0.1467 | 0.1171 | 0.2844 | 1.0192 |
| arc_easy | base@n4_s1e-4 | OK | 0.8186 [0.8030, 0.8338] | 0.1266 | 0.1099 | 0.2960 | 1.0414 |
| arc_easy | base@n4_s5e-4 | OK | 0.8123 [0.7963, 0.8279] | 0.1306 | 0.1150 | 0.3028 | 1.0554 |
| arc_easy | base_bs1 | OK | 0.8173 [0.8013, 0.8325] | 0.1280 | 0.1112 | 0.2962 | 1.0441 |
| arc_easy | base_bs32 | OK | 0.8182 [0.8026, 0.8333] | 0.1279 | 0.1103 | 0.2962 | 1.0440 |
| arc_easy | base_bs4 | OK | 0.8182 [0.8022, 0.8333] | 0.1273 | 0.1103 | 0.2963 | 1.0442 |
| arc_easy | bnb4 | OK | 0.7976 [0.7811, 0.8136] | 0.1346 | 0.1195 | 0.3272 | 1.0861 |
| arc_easy | bnb4@n1_a | OK | 0.8603 [0.8460, 0.8742] | 0.1306 | 0.0991 | 0.2371 | 0.9763 |
| arc_easy | bnb4@n1_b | OK | 0.8628 [0.8489, 0.8767] | 0.1317 | 0.0976 | 0.2284 | 0.8946 |
| arc_easy | bnb4@n2_alt | OK | 0.8152 [0.7997, 0.8308] | 0.1502 | 0.1251 | 0.2994 | 1.0903 |
| arc_easy | gptq_s0 | OK | 0.8098 [0.7938, 0.8253] | 0.1319 | 0.1138 | 0.3038 | 0.9868 |
| arc_easy | gptq_s0@n1_a | OK | 0.8565 [0.8422, 0.8708] | 0.1407 | 0.1030 | 0.2463 | 0.9507 |
| arc_easy | gptq_s0@n1_b | OK | 0.8666 [0.8531, 0.8801] | 0.1354 | 0.0963 | 0.2314 | 0.8998 |
| arc_easy | gptq_s0@n2_alt | OK | 0.8165 [0.8005, 0.8321] | 0.1464 | 0.1225 | 0.3046 | 1.0662 |
| arc_easy | gptq_s1 | OK | 0.8098 [0.7938, 0.8258] | 0.1344 | 0.1157 | 0.3051 | 1.0064 |
| arc_easy | gptq_s2 | OK | 0.8077 [0.7912, 0.8237] | 0.1269 | 0.1144 | 0.3053 | 1.0156 |
| arc_easy | gptq_s3 | OK | 0.7967 [0.7803, 0.8127] | 0.1372 | 0.1235 | 0.3291 | 1.1084 |
| arc_easy | gptq_s4 | OK | 0.8064 [0.7904, 0.8220] | 0.1337 | 0.1181 | 0.3145 | 1.0546 |
| boolq | awq_s0 | OK | 0.8560 [0.8437, 0.8679] | 0.1620 | 0.1276 | 0.2649 | 1.1382 |
| boolq | awq_s0@n1_a | OK | 0.8664 [0.8547, 0.8777] | 0.1515 | 0.1189 | 0.2474 | 1.3288 |
| boolq | awq_s0@n1_b | OK | 0.8654 [0.8535, 0.8765] | 0.1542 | 0.1201 | 0.2495 | 1.3482 |
| boolq | awq_s0@n2_alt | OK | 0.8627 [0.8508, 0.8743] | 0.1472 | 0.1195 | 0.2589 | 1.0141 |
| boolq | awq_s1 | OK | 0.8584 [0.8465, 0.8703] | 0.1567 | 0.1250 | 0.2628 | 1.1199 |
| boolq | awq_s2 | OK | 0.8554 [0.8431, 0.8673] | 0.1634 | 0.1284 | 0.2665 | 1.1110 |
| boolq | awq_s3 | OK | 0.8547 [0.8425, 0.8667] | 0.1636 | 0.1291 | 0.2700 | 1.1478 |
| boolq | awq_s4 | OK | 0.8569 [0.8450, 0.8688] | 0.1613 | 0.1279 | 0.2659 | 1.1640 |
| boolq | base | OK | 0.8636 [0.8517, 0.8752] | 0.1505 | 0.1202 | 0.2503 | 1.0571 |
| boolq | base@n1_a | OK | 0.8737 [0.8624, 0.8850] | 0.1448 | 0.1145 | 0.2381 | 1.4019 |
| boolq | base@n1_b | OK | 0.8716 [0.8599, 0.8826] | 0.1500 | 0.1169 | 0.2394 | 1.4336 |
| boolq | base@n2_alt | OK | 0.8657 [0.8541, 0.8774] | 0.1477 | 0.1168 | 0.2481 | 1.0072 |
| boolq | base@n4_s1e-4 | OK | 0.8645 [0.8526, 0.8761] | 0.1486 | 0.1192 | 0.2489 | 1.0504 |
| boolq | base@n4_s5e-4 | OK | 0.8657 [0.8538, 0.8774] | 0.1480 | 0.1172 | 0.2471 | 1.0511 |
| boolq | base_bs1 | OK | 0.8642 [0.8523, 0.8758] | 0.1498 | 0.1196 | 0.2503 | 1.0570 |
| boolq | bnb4 | OK | 0.8688 [0.8575, 0.8801] | 0.1407 | 0.1140 | 0.2468 | 1.0614 |
| boolq | bnb4@n1_a | OK | 0.8688 [0.8572, 0.8801] | 0.1412 | 0.1151 | 0.2461 | 1.2682 |
| boolq | bnb4@n1_b | OK | 0.8618 [0.8498, 0.8734] | 0.1550 | 0.1255 | 0.2587 | 1.3951 |
| boolq | bnb4@n2_alt | OK | 0.8636 [0.8520, 0.8752] | 0.1460 | 0.1175 | 0.2484 | 0.9849 |
| boolq | gptq_s0 | OK | 0.8572 [0.8450, 0.8691] | 0.1474 | 0.1249 | 0.2653 | 1.1188 |
| boolq | gptq_s0@n1_a | OK | 0.8602 [0.8480, 0.8719] | 0.1550 | 0.1262 | 0.2621 | 1.4846 |
| boolq | gptq_s0@n1_b | OK | 0.8645 [0.8526, 0.8758] | 0.1553 | 0.1229 | 0.2537 | 1.4468 |
| boolq | gptq_s0@n2_alt | OK | 0.8547 [0.8425, 0.8670] | 0.1474 | 0.1256 | 0.2637 | 1.1119 |
| boolq | gptq_s1 | OK | 0.8615 [0.8492, 0.8734] | 0.1416 | 0.1172 | 0.2509 | 0.9431 |
| boolq | gptq_s2 | OK | 0.8581 [0.8462, 0.8700] | 0.1554 | 0.1223 | 0.2630 | 0.9985 |
| boolq | gptq_s3 | OK | 0.8489 [0.8364, 0.8612] | 0.1549 | 0.1269 | 0.2711 | 0.9841 |
| boolq | gptq_s4 | OK | 0.8511 [0.8385, 0.8630] | 0.1584 | 0.1277 | 0.2738 | 1.0751 |
| piqa | awq_s0 | OK | 0.7775 [0.7584, 0.7965] | 0.1960 | 0.1846 | 0.3938 | 2.4568 |
| piqa | awq_s0@n1_a | OK | 0.7927 [0.7748, 0.8112] | 0.1758 | 0.1674 | 0.3671 | 2.1713 |
| piqa | awq_s0@n1_b | OK | 0.7769 [0.7579, 0.7960] | 0.1926 | 0.1799 | 0.3929 | 2.2633 |
| piqa | awq_s0@n2_alt | OK | 0.7802 [0.7617, 0.7992] | 0.1888 | 0.1784 | 0.3855 | 2.4085 |
| piqa | awq_s1 | OK | 0.7758 [0.7568, 0.7949] | 0.1996 | 0.1883 | 0.3986 | 2.4550 |
| piqa | awq_s2 | OK | 0.7862 [0.7671, 0.8047] | 0.1886 | 0.1760 | 0.3890 | 2.4454 |
| piqa | awq_s3 | OK | 0.7769 [0.7579, 0.7960] | 0.1952 | 0.1843 | 0.3980 | 2.4879 |
| piqa | awq_s4 | OK | 0.7824 [0.7633, 0.8014] | 0.1975 | 0.1798 | 0.3996 | 2.4815 |
| piqa | base | OK | 0.7949 [0.7764, 0.8134] | 0.1802 | 0.1690 | 0.3735 | 2.3811 |
| piqa | base@n1_a | OK | 0.7884 [0.7699, 0.8069] | 0.1887 | 0.1738 | 0.3648 | 2.1233 |
| piqa | base@n1_b | OK | 0.7960 [0.7780, 0.8145] | 0.1732 | 0.1648 | 0.3650 | 2.2111 |
| piqa | base@n2_alt | OK | 0.7954 [0.7769, 0.8139] | 0.1752 | 0.1634 | 0.3651 | 2.2511 |
| piqa | base@n4_s1e-4 | OK | 0.7949 [0.7764, 0.8134] | 0.1798 | 0.1682 | 0.3729 | 2.3796 |
| piqa | base@n4_s5e-4 | OK | 0.7954 [0.7769, 0.8139] | 0.1797 | 0.1681 | 0.3752 | 2.3700 |
| piqa | base_bs1 | OK | 0.7949 [0.7764, 0.8134] | 0.1799 | 0.1691 | 0.3733 | 2.3805 |
| piqa | base_bs32 | OK | 0.7949 [0.7764, 0.8134] | 0.1806 | 0.1690 | 0.3731 | 2.3804 |
| piqa | base_bs4 | OK | 0.7949 [0.7764, 0.8134] | 0.1806 | 0.1691 | 0.3733 | 2.3810 |
| piqa | bnb4 | OK | 0.7835 [0.7650, 0.8025] | 0.1860 | 0.1784 | 0.3893 | 2.4860 |
| piqa | bnb4@n1_a | OK | 0.7971 [0.7791, 0.8150] | 0.1717 | 0.1623 | 0.3603 | 2.0667 |
| piqa | bnb4@n1_b | OK | 0.7851 [0.7661, 0.8041] | 0.1819 | 0.1747 | 0.3781 | 2.2799 |
| piqa | bnb4@n2_alt | OK | 0.7851 [0.7661, 0.8041] | 0.1829 | 0.1734 | 0.3805 | 2.2633 |
| piqa | gptq_s0 | OK | 0.7813 [0.7628, 0.8003] | 0.1843 | 0.1775 | 0.3790 | 2.3472 |
| piqa | gptq_s0@n1_a | OK | 0.7954 [0.7769, 0.8139] | 0.1743 | 0.1661 | 0.3591 | 2.1022 |
| piqa | gptq_s0@n1_b | OK | 0.7894 [0.7709, 0.8079] | 0.1796 | 0.1698 | 0.3711 | 2.2473 |
| piqa | gptq_s0@n2_alt | OK | 0.7818 [0.7633, 0.8009] | 0.1891 | 0.1770 | 0.3847 | 2.2955 |
| piqa | gptq_s1 | OK | 0.7884 [0.7699, 0.8069] | 0.1816 | 0.1727 | 0.3772 | 2.3131 |
| piqa | gptq_s2 | OK | 0.7911 [0.7726, 0.8096] | 0.1772 | 0.1706 | 0.3729 | 2.3682 |
| piqa | gptq_s3 | OK | 0.7840 [0.7655, 0.8025] | 0.1855 | 0.1783 | 0.3876 | 2.4425 |
| piqa | gptq_s4 | OK | 0.7824 [0.7639, 0.8014] | 0.1877 | 0.1820 | 0.3893 | 2.4778 |
| openbookqa | awq_s0 | OK | 0.3460 [0.3040, 0.3880] | 0.4995 | 0.4864 | 1.0757 | 4.8291 |
| openbookqa | awq_s0@n1_a | OK | 0.3980 [0.3560, 0.4420] | 0.4700 | 0.4564 | 1.0336 | 4.7268 |
| openbookqa | awq_s0@n1_b | OK | 0.4020 [0.3600, 0.4460] | 0.4641 | 0.4489 | 1.0086 | 4.6947 |
| openbookqa | awq_s0@n2_alt | OK | 0.4240 [0.3820, 0.4680] | 0.4708 | 0.4521 | 1.0183 | 5.5511 |
| openbookqa | awq_s1 | OK | 0.3560 [0.3140, 0.3980] | 0.4915 | 0.4726 | 1.0667 | 4.8163 |
| openbookqa | awq_s2 | OK | 0.3420 [0.3020, 0.3840] | 0.4990 | 0.4900 | 1.0780 | 4.8363 |
| openbookqa | awq_s3 | OK | 0.3460 [0.3060, 0.3880] | 0.5043 | 0.4826 | 1.0759 | 4.8295 |
| openbookqa | awq_s4 | OK | 0.3640 [0.3220, 0.4060] | 0.4876 | 0.4629 | 1.0634 | 4.7990 |
| openbookqa | base | OK | 0.3480 [0.3080, 0.3900] | 0.4950 | 0.4852 | 1.0785 | 4.7903 |
| openbookqa | base@n1_a | OK | 0.4020 [0.3600, 0.4460] | 0.4579 | 0.4467 | 1.0076 | 4.5695 |
| openbookqa | base@n1_b | OK | 0.4140 [0.3720, 0.4560] | 0.4519 | 0.4394 | 0.9899 | 4.5789 |
| openbookqa | base@n2_alt | OK | 0.4080 [0.3660, 0.4520] | 0.4748 | 0.4635 | 1.0267 | 5.4817 |
| openbookqa | base@n4_s1e-4 | OK | 0.3460 [0.3060, 0.3880] | 0.4974 | 0.4873 | 1.0791 | 4.7922 |
| openbookqa | base@n4_s5e-4 | OK | 0.3420 [0.3020, 0.3840] | 0.5002 | 0.4908 | 1.0807 | 4.7808 |
| openbookqa | base_bs1 | OK | 0.3480 [0.3080, 0.3900] | 0.4951 | 0.4852 | 1.0784 | 4.7892 |
| openbookqa | base_bs32 | OK | 0.3480 [0.3080, 0.3900] | 0.4956 | 0.4852 | 1.0785 | 4.7899 |
| openbookqa | base_bs4 | OK | 0.3480 [0.3080, 0.3900] | 0.4952 | 0.4853 | 1.0784 | 4.7892 |
| openbookqa | bnb4 | OK | 0.3380 [0.2980, 0.3800] | 0.5104 | 0.4927 | 1.0936 | 4.8987 |
| openbookqa | bnb4@n1_a | OK | 0.3880 [0.3460, 0.4320] | 0.4647 | 0.4573 | 1.0164 | 4.5389 |
| openbookqa | bnb4@n1_b | OK | 0.4160 [0.3720, 0.4600] | 0.4457 | 0.4339 | 0.9853 | 4.5085 |
| openbookqa | bnb4@n2_alt | OK | 0.3840 [0.3420, 0.4260] | 0.4897 | 0.4801 | 1.0551 | 5.5448 |
| openbookqa | gptq_s0 | OK | 0.3380 [0.2960, 0.3800] | 0.5094 | 0.4979 | 1.0932 | 4.8816 |
| openbookqa | gptq_s0@n1_a | OK | 0.3940 [0.3520, 0.4360] | 0.4647 | 0.4477 | 1.0302 | 4.6145 |
| openbookqa | gptq_s0@n1_b | OK | 0.3940 [0.3520, 0.4360] | 0.4693 | 0.4536 | 1.0176 | 4.5468 |
| openbookqa | gptq_s0@n2_alt | OK | 0.3940 [0.3520, 0.4380] | 0.4730 | 0.4644 | 1.0392 | 5.3635 |
| openbookqa | gptq_s1 | OK | 0.3620 [0.3200, 0.4040] | 0.4911 | 0.4710 | 1.0736 | 4.7704 |
| openbookqa | gptq_s2 | OK | 0.3560 [0.3160, 0.3980] | 0.5001 | 0.4770 | 1.0757 | 4.8037 |
| openbookqa | gptq_s3 | OK | 0.3500 [0.3100, 0.3920] | 0.4948 | 0.4810 | 1.0767 | 4.8899 |
| openbookqa | gptq_s4 | OK | 0.3500 [0.3100, 0.3920] | 0.4994 | 0.4846 | 1.0731 | 4.8528 |
| hellaswag | awq_s0 | OK | 0.6141 [0.6046, 0.6236] | 0.3818 | 0.3587 | 0.7337 | 8.1998 |
| hellaswag | awq_s0@n1_a | OK | 0.6014 [0.5918, 0.6110] | 0.3882 | 0.3687 | 0.7539 | 8.7636 |
| hellaswag | awq_s0@n1_b | OK | 0.6180 [0.6085, 0.6273] | 0.3760 | 0.3535 | 0.7242 | 8.0773 |
| hellaswag | awq_s0@n2_alt | OK | 0.6141 [0.6047, 0.6237] | 0.3825 | 0.3588 | 0.7360 | 8.7744 |
| hellaswag | awq_s1 | OK | 0.6147 [0.6052, 0.6241] | 0.3808 | 0.3574 | 0.7326 | 8.1893 |
| hellaswag | awq_s2 | OK | 0.6139 [0.6044, 0.6233] | 0.3819 | 0.3576 | 0.7340 | 8.2313 |
| hellaswag | awq_s3 | OK | 0.6145 [0.6050, 0.6240] | 0.3810 | 0.3574 | 0.7336 | 8.2315 |
| hellaswag | awq_s4 | OK | 0.6139 [0.6044, 0.6234] | 0.3810 | 0.3582 | 0.7313 | 8.2010 |
| hellaswag | base | OK | 0.6202 [0.6106, 0.6298] | 0.3765 | 0.3513 | 0.7181 | 7.9407 |
| hellaswag | base@n1_a | OK | 0.6129 [0.6035, 0.6225] | 0.3787 | 0.3572 | 0.7359 | 8.4579 |
| hellaswag | base@n1_b | OK | 0.6273 [0.6178, 0.6364] | 0.3683 | 0.3451 | 0.7065 | 7.8246 |
| hellaswag | base@n2_alt | OK | 0.6184 [0.6090, 0.6279] | 0.3782 | 0.3542 | 0.7250 | 8.6494 |
| hellaswag | base@n4_s1e-4 | OK | 0.6201 [0.6106, 0.6296] | 0.3769 | 0.3515 | 0.7184 | 7.9433 |
| hellaswag | base@n4_s5e-4 | OK | 0.6201 [0.6106, 0.6296] | 0.3771 | 0.3515 | 0.7195 | 7.9611 |
| hellaswag | base_bs1 | OK | 0.6204 [0.6109, 0.6299] | 0.3762 | 0.3511 | 0.7181 | 7.9407 |
| hellaswag | base_bs32 | OK | 0.6202 [0.6106, 0.6297] | 0.3766 | 0.3513 | 0.7180 | 7.9408 |
| hellaswag | base_bs4 | OK | 0.6201 [0.6105, 0.6296] | 0.3766 | 0.3514 | 0.7180 | 7.9411 |
| hellaswag | bnb4 | OK | 0.6126 [0.6030, 0.6221] | 0.3824 | 0.3589 | 0.7356 | 8.2665 |
| hellaswag | bnb4@n1_a | OK | 0.5984 [0.5889, 0.6079] | 0.3928 | 0.3720 | 0.7636 | 8.8175 |
| hellaswag | bnb4@n1_b | OK | 0.6169 [0.6074, 0.6263] | 0.3756 | 0.3534 | 0.7245 | 8.0728 |
| hellaswag | bnb4@n2_alt | OK | 0.6113 [0.6018, 0.6209] | 0.3850 | 0.3619 | 0.7428 | 8.9923 |
| hellaswag | gptq_s0 | OK | 0.6088 [0.5994, 0.6184] | 0.3862 | 0.3628 | 0.7428 | 8.3106 |
| hellaswag | gptq_s0@n1_a | OK | 0.5979 [0.5884, 0.6075] | 0.3923 | 0.3721 | 0.7622 | 8.8395 |
| hellaswag | gptq_s0@n1_b | OK | 0.6158 [0.6064, 0.6252] | 0.3782 | 0.3556 | 0.7300 | 8.1853 |
| hellaswag | gptq_s0@n2_alt | OK | 0.6061 [0.5965, 0.6157] | 0.3876 | 0.3659 | 0.7501 | 9.0167 |
| hellaswag | gptq_s1 | OK | 0.6107 [0.6012, 0.6203] | 0.3839 | 0.3605 | 0.7387 | 8.2872 |
| hellaswag | gptq_s2 | OK | 0.6095 [0.6000, 0.6191] | 0.3860 | 0.3625 | 0.7421 | 8.3415 |
| hellaswag | gptq_s3 | OK | 0.6105 [0.6010, 0.6202] | 0.3855 | 0.3611 | 0.7403 | 8.2656 |
| hellaswag | gptq_s4 | OK | 0.6132 [0.6037, 0.6227] | 0.3833 | 0.3582 | 0.7384 | 8.2924 |

