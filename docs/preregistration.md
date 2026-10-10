# Pre-registration: quantization effects on predictions and calibration, against a numeric noise floor

Status: REGISTERED 2026-10-10. The commit that adds this file is the registration time point. The eval scripts (`scripts/eval_quant_{qwen,llama}.sh`) and the decision step (`scripts/prereg_decide.sh`)
refuse to run until this file is committed, and every report records its commit hash. The analysis code is
frozen at the registration commit (§10).

## 1. Scope

| Item | Value |
|---|---|
| Models | Qwen/Qwen2.5-7B-Instruct, meta-llama/Llama-3.1-8B-Instruct (model commits recorded per run) |
| Hardware | 1 × Quadro RTX 6000 (Turing, sm_75, 24 GB), driver 595.58.03. The only hardware in the study. |
| Numerics | fp16 only (no native bf16 on sm_75). Attention: sdpa. `torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`. |
| Methods | GPTQ W4, group 128, symmetric, Triton kernel. AWQ W4, group 128, asymmetric; transformers dequantizes it to dense fp16. bitsandbytes NF4 (bnb4), fp16 compute, quantized on load. |
| Calibration seeds | GPTQ and AWQ: 5 seeds {0, 1, 2, 3, 4} per model. bnb4 has no calibration (one checkpoint). |
| Tasks | arc_easy (2376 items), boolq (3270), piqa (1838), openbookqa (500), hellaswag (10042) |
| Prompts | zero-shot (num_fewshot = 0), no chat template, the harness's default prompts and answer options for each task, unchanged |
| Harness | lm-evaluation-harness 0.4.13 @ `ddd67220430a2470529f25fd5c05a576ca1057a0` |
| Eval stack | torch 2.14.1+cu130, transformers 5.19.0, accelerate 1.15.0, bitsandbytes 0.50.2, gptqmodel 7.5.0, compressed-tensors 0.19.0, numpy 2.2.6, datasets 5.1.0, scipy (for t quantiles), pinned in `pyproject.toml` + `uv.lock` |
| Quantization stack | separate env (`envs/quant`): torch 2.14.0, transformers 5.17.0, gptqmodel 7.5.0, llmcompressor 0.14.0, compressed-tensors 0.19.0. It only produces checkpoints. |

## 2. Disclosure of data seen before registration

1. **Base-model noise-floor data (used only to set the noise floors, §6.3).**
   - overnight_1 (2026-10-08): Qwen2.5-7B fp16 sdpa, batch {32, 16, 4, 1} × 5 tasks.
   - overnight_2 (2026-10-09): Llama-3.1-8B fp16, batch {32, 16, 4, 1} × attention {sdpa, eager} × 5 tasks.
   - In both, boolq ran out of memory at bs ≥ 16.
   - Earlier pilots: Qwen2.5-7B arc_easy batch/attention grid; Qwen2.5-1.5B; Llama sdpa-vs-eager on arc_easy.
   - These runs also show each base model's own accuracy and calibration. They contain no quantized-model results.
2. **Quantized-model data seen.**
   - 20-item arc_easy load tests (bs1, sdpa) of each checkpoint against the base model on the same 20 items: accuracy, mean KL and flips. They were used only to confirm that each checkpoint loads and is not degenerate.
   - So far, seen for Qwen2.5-7B seeds 0–2. The load tests for the other checkpoints (Qwen seeds 3–4, all Llama seeds) may be seen before registration and are covered by this disclosure.
   - Smoke tests on Qwen2.5-1.5B (≤ 20 items).
   - No full-task result from any quantized 7B/8B model has been produced or seen.
3. **Design decisions informed by this data.**
   - The noise-floor magnitudes (|ΔECE| between batch sizes ≲ 0.002) informed the ECE SESOI.
   - The finding that raw-loglik calibration on long options mostly measures option length informed the choice of token-mean scoring.
   - Neither used quantized-model results.
4. **Code testing.** The analysis code (§10) was tested end to end only on base-model data: copies of base cells stood in for "quantized" runs. No quantized data was used.

## 3. Hypotheses

The unit is model × method × task: 2 models × 3 methods (GPTQ, AWQ, bnb4) × 5 tasks = 30 units for H1–H3. H4 has 2 models × 2 calibrated methods (GPTQ, AWQ) × 5 tasks = 20 units.

- **H1 (flips).** Quantization changes predictions beyond numeric noise: the AllFlips rate between base and quantized model in the primary cell exceeds the AllFlips noise floor (§6.3).
  - *Expected to be REAL* for essentially every unit: 4-bit weights perturb logits far more than batch-size arithmetic does. H1 mainly calibrates the scale of the other results.
- **H2 (calibration difference).** ΔECE = ECE(quant) − ECE(base) ≠ 0, beyond the noise floor, and |ΔECE| ≥ SESOI_ECE.
  - *Informative*: does quantization change calibration by a practically relevant amount?
- **H3 (calibration equivalence).** ΔECE lies within ±SESOI_ECE (Holm-adjusted TOST).
- **H4 (recipe noise; confirmatory, three Holm families of 20 units: H4.1, H4.2, H4.3).** For GPTQ and AWQ, compare models quantized with different calibration seeds, at the primary cell over all seed pairs:
  - H4.1: their mean AllFlips rate exceeds the AllFlips noise floor;
  - H4.2: their mean |ΔECE| exceeds the ECE noise floor;
  - H4.3: their mean |ΔECE| differs from the between-method difference |seed-mean ΔECE(GPTQ) − seed-mean ΔECE(AWQ)| of the same model × task.
  - *Informative*: is the choice of calibration sample itself a noise source comparable to the method choice?
- **E2 (exploratory, kernel non-determinism).** The within-config spread of the non-deterministic ExLlamaV2 GPTQ kernel (3 repeats), compared with the compression effect (base vs GPTQ-Triton) and the Triton-vs-ExLlamaV2 difference. Qwen2.5-7B only.

## 4. Design

### 4.1 Primary comparison
- **Cell:** batch 16, sdpa, fp16; boolq at batch 4 (bs ≥ 16 runs out of memory on both models).
- **Comparison:** base vs each quantized model on identical items, paired per item.
- **Method effect (GPTQ, AWQ):** the mean of the per-seed effects over the 5 calibration seeds; every seed's own effect is reported too.
- **bnb4:** a single run.
- **Base cells:** the overnight_1 / overnight_2 runs with the same configuration (same eval stack; the stack change was verified bit-identical).

### 4.2 Exact grid (each model)
| Block | Models | Batch sizes | Repeats | Purpose |
|---|---|---|---|---|
| A | gptq_s0 (Triton), awq_s0, bnb4 | 32, 16, 4, 1 (boolq: 4, 1) | 1 | primary cell + each quantized model's own batch-size floor |
| B | gptq_s1–s4, awq_s1–s4 | 16 (boolq: 4) | 1 | seed-mean effect (H1–H3), H4 |
| C | gptq_s0 with ExLlamaV2 (Qwen only) | 16 (boolq: 4) | 3 | E2 |

- All runs are fp16 and sdpa, on all 5 tasks. Triton is the GPTQ kernel outside block C.
- Triton, dense fp16 and bnb4 are deterministic (bit-identical repeats verified), so blocks A and B use one run per cell.
- Scripts: `scripts/eval_quant_qwen.sh`, `scripts/eval_quant_llama.sh` (shared body `scripts/eval_quant_model.sh`).

### 4.3 Checkpoint recipes
- **GPTQ** (GPTQModel 7.5.0).
  - 4-bit, group 128, symmetric, desc_act=False. Damping 0.01, true-sequential, act_group_aware=False, static_groups=False.
  - The RTN fallback is disabled (fallback=None).
  - Calibration: 128 × 2048 tokens, fp16, sdpa attention. Saved in GPTQ format.
- **AWQ** (llm-compressor 0.14.0).
  - AWQModifier (duo-scaling, n_grid 20) + QuantizationModifier with scheme W4A16_ASYM (int4, int8 zero-points, group 128); lm_head not quantized.
  - Calibration: 128 × 512 tokens (the first 512 tokens of each calibration sample), in fp32 with eager attention. llm-compressor forces eager attention, and fp16 with eager attention overflows on Qwen2.5.
  - Saved as compressed-tensors with fp16 scales.
- **bnb4**: NF4, fp16 compute, no double quantization, uint8 storage, quantized on load.
- **Calibration data: C4 en train shard 00000, classic GPTQ sampling per seed** (sha256 of the token ids, first 16 hex):

| Seed | Qwen | Llama (same documents and text, re-tokenized; documents substituted) |
|---|---|---|
| 0 | `056aedb55123b9e3` | `2be3aa1288f1b2ee` (8 substituted) |
| 1 | `9f4be91693cf46a4` | `878c2cc5969f8891` (6) |
| 2 | `bbac6c18859a0135` | `8a5a6340685062b4` (7) |
| 3 | `7217d01a3f62ba7d` | `ec618e9db2046b18` (4) |
| 4 | `fa68ac1f186a4e91` | `828b970c324a6c70` (4) |

  - Llama documents with fewer than 2049 Llama tokens are replaced by the next document in that seed's shuffled order (logged per sample).
  - Sample IDs are in the calibration files and in each checkpoint's `recipe.json`.
- **Validation (a checkpoint is excluded if it fails).**
  - The quantization log has no NaN/inf.
  - AWQ smoothed = resolved = 3 × layers, with 0 skipped.
  - GPTQ quantized 7 × layers modules, each with a finite loss, all calibration tokens, and no fallback.
  - The 20-item load test passes: no non-finite logliks, the expected kernel is loaded, and the logliks are not bit-identical to the base model.

## 5. Outcomes and scoring

- **Scoring.**
  - Each option's score is its loglik; a softmax over the options gives probabilities.
  - The prediction is the argmax, with ties going to the first index as in lm-eval.
  - **Token-mean scoring** (loglik / number of continuation tokens, tokenized as lm-eval does) is primary.
  - Raw (summed loglik) scoring is secondary.
- **Primary metrics.**
  1. **AllFlips rate:** the fraction of items whose prediction differs between base and quant. Reported with drops (n10: base right, quant wrong) and leapfrogs (n01: base wrong, quant right) per seed.
  2. **ECE:** top-label, L1, 15 equal-mass bins.
- **Secondary metrics (exploratory; BH-FDR, q = 0.05, within each metric's family of 30 units):**
  - token-mean: debiased L2 calibration error (Kumar et al. 2019, square root), multiclass Brier, NLL, ACE (Nixon et al. 2019; option positions present in ≥ 15 items), accuracy, mean KL(base ‖ quant);
  - raw scoring: all of the above plus ECE and AllFlips.

## 6. Analysis

### 6.1 Effect estimates and tests
- **Joint resampling.** For each model × task × scoring mode, one paired item bootstrap (B = 10 000 replicates, RNG seed 0) resamples the items once per replicate. The same resample is applied to every run of that task: base, all seeds, bnb4.
- **GPTQ / AWQ (seed mean).**
  - The effect is the mean over the k = 5 seeds of the per-seed effect: a metric difference quant − base, or a rate.
  - SE² = Var_boot(seed-mean) + s²_between-seed / k, where Var_boot is the bootstrap variance of the seed mean and s² is the sample variance of the 5 per-seed point estimates.
  - CIs and p-values come from Student's t with k − 1 = 4 df.
  - Every seed's own effect is reported.
  - If a seed's checkpoint is excluded, k shrinks and df = k − 1; with k = 1, the bnb4 rule applies.
- **Display of rate CIs:** CIs of rates (AllFlips, KL) are shown truncated at 0 in the tables, since a t interval can
  extend below 0. The tests and the raw CIs in `decision.json` are not truncated.
- **bnb4 (single run):** item bootstrap only, with percentile CIs. One-sided tail p = (count + 1)/(B + 1); two-sided p = 2 × min(tail), capped at 1.
- **Tests.**
  - ΔECE and other differences: two-sided H₀ Δ = 0.
  - AllFlips rate and KL: one-sided H₀ rate ≤ floor.
  - Equivalence (H3): TOST against ±SESOI, with p_TOST = max of the two one-sided p-values.
  - Accuracy: for bnb4, exact McNemar (n10 vs n01). For GPTQ/AWQ, the seed-mean t-test; the McNemar test for each seed is reported too.
- **H4:** item bootstrap with the seeds held fixed.
  - H4.1 / H4.2: the one-sided bootstrap p-values of the seed-pair mean statistic against the floor.
  - H4.3: the two-sided bootstrap p-value of D = mean |ΔECE|(seed pairs) − |method difference|. The replicates of D recompute both terms on each resample.

### 6.2 Multiplicity
- **Holm** within each confirmatory family:
  - H1, the AllFlips one-sided tests: 30 units;
  - H2, the two-sided ΔECE tests: 30 units;
  - H3, the TOST p-values for ΔECE: 30 units;
  - H4.1, seed-pair AllFlips vs the floor: 20 units;
  - H4.2, seed-pair |ΔECE| vs the floor: 20 units;
  - H4.3, seed-pair |ΔECE| vs the between-method difference: 20 units.
- **Benjamini–Hochberg (q = 0.05)** within each secondary metric × scoring-mode family of 30 units.

### 6.3 Numeric noise floor
- **What is pooled:** for each metric X, task and model, every pair of configurations *of the same model variant*: the base model, gptq_s0, awq_s0 and bnb4. The pairs vary batch size {32, 16, 4, 1} (boolq {4, 1}), and for the Llama base also attention {sdpa, eager}.
- **Value per pair:** |X(c₁) − X(c₂)|. For AllFlips and KL, the AllFlips rate and the mean KL(c₁ ‖ c₂) between the two configurations.
- **Floor:** the 95th percentile (linear interpolation) of the pooled values, computed separately for each scoring mode.
- **Exclusions:** excluded cells (§7) don't contribute.
- A base-vs-quant difference never enters a floor.

### 6.4 Decision rules (per unit and primary metric)
- **H1 REAL:** Holm-adjusted one-sided p < 0.05 **and** rate > floor **and** rate ≥ floor + 1 pp. Otherwise INCONCLUSIVE.
- **H2 REAL:** Holm-adjusted p < 0.05 **and** |ΔECE| > floor **and** |ΔECE| ≥ SESOI_ECE.
- **H3 EQUIVALENT:** Holm-adjusted p_TOST < 0.05. For the seed-mean effect this is equivalent to the 1 − 2α_Holm CI lying inside ±SESOI_ECE.
- **H2/H3 classification:** REAL if H2 holds, else EQUIVALENT if H3 holds, else INCONCLUSIVE.
- **H4.1 / H4.2:** ABOVE FLOOR if Holm-adjusted p < 0.05 and the statistic > floor.
- **H4.3:** RECIPE > METHOD or RECIPE < METHOD, by the sign of D, if the Holm-adjusted p < 0.05; otherwise INCONCLUSIVE.
- **Reporting:** every unit for every hypothesis, whatever its classification.

### 6.5 Smallest effect sizes of interest (SESOI)
- **ECE:** 0.01 (1 percentage point). The observed noise floor is about 0.002.
- **AllFlips:** floor + 1 percentage point, using that task, model and scoring mode's AllFlips floor.
- **Accuracy (secondary):** max(MDE, 1 pp), where MDE = (z₀.₉₇₅ + z₀.₈) · √(ρ_d / m), with ρ_d = 0.05 (assumed discordance rate) and m = items in the task.

| Task | m | MDE | SESOI (accuracy) | Accuracy status |
|---|---|---|---|---|
| arc_easy | 2376 | 1.29 pp | 1.29 pp | exploratory (MDE > 1 pp) |
| boolq | 3270 | 1.10 pp | 1.10 pp | exploratory (MDE > 1 pp) |
| piqa | 1838 | 1.46 pp | 1.46 pp | exploratory (MDE > 1 pp) |
| openbookqa | 500 | 2.80 pp | 2.80 pp | exploratory (MDE > 1 pp) |
| hellaswag | 10042 | 0.63 pp | 1.00 pp | confirmatory-grade |

### 6.6 Exploratory analyses
- **E2 (Qwen):** for the 3 ExLlamaV2 repeats, the within-config spread: the range of each metric, maximum AllFlips, mean KL and max |Δ loglik|. It is compared with base vs GPTQ-Triton and with Triton vs ExLlamaV2. Descriptive.
- **Descriptive reports:** per-cell base-vs-quant reports at every batch size (`analyze.py`, labeled descriptive) are produced as well, but are not part of the confirmatory analysis.

## 7. Exclusions
- **FAILED_CONFIG:** a run with more than 1% non-finite option logliks is excluded as a whole. Among the remaining runs of a task, items with any non-finite loglik are dropped from all runs jointly, and the count is reported.
- **Out-of-memory cells (FAILED_OOM):** no data. Expected for boolq at bs ≥ 16.
- **Checkpoints failing validation (§4.3)** are excluded. A re-quantization uses the same recipe and seed and is recorded in the deviations log.
- Every exclusion is reported with its reason, and k is reported per unit.

## 8. Reporting
- **Primary:** all units of H1–H4 with point estimates, per-seed values, SEs, CIs, raw and Holm-adjusted p-values, floors, SESOIs and classifications.
- **Secondary:** all metrics with BH q-values, labeled exploratory.
- **Provenance:** every run directory records its harness commit, package versions, GPU, driver, executed kernel classes and wall-clock (`metadata.json`). Every checkpoint has a `recipe.json` and `validation.json`. Per-item outputs (`samples_*.jsonl`) are kept.

## 9. Analysis code
The analysis runs in two steps:
- `src/prereg_analysis.py units`, run per model at the end of each eval script: floors, effects, bootstrap, t-based seed-mean inference, TOST and H4 statistics.
- `src/prereg_analysis.py decide`, run by `scripts/prereg_decide.sh`: the Holm families (H1, H2, H3: 30 units each;
  H4.1, H4.2, H4.3: 20 each) and BH families across both models, and the classification tables (`decision.md` /
  `decision.json`).

The code uses `src/metrics.py` for per-item scoring and the calibration metrics. It is frozen at the registration commit; any later change is a deviation (§10).

## 10. Deviations log
Any change after registration is recorded here with its date, what changed, why, and whether results had been seen.

| Date | Deviation | Reason | Results seen before the change? |
|---|---|---|---|
| | | | |
