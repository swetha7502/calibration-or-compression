# Amendment 3 to the pre-registration: realistic noise sources (EXPLORATORY)

Filed 2026-11-03. The commit that adds this file is the filing point. It extends `docs/preregistration.md` (registered at `5013c30`),
Amendment 1 and Amendment 2. **Everything here is exploratory.** No confirmatory decision depends on it. `docs/preregistration.md`
and `src/prereg_analysis.py` stay byte-identical to `5013c30`.

## 1. Question

Do compression-induced changes (answer flips, calibration) on MCQ benchmarks exceed the changes caused by harmless, arbitrary
evaluation choices that another researcher could plausibly have made? Either outcome is a valid result.

## 2. Disclosure at filing

- **Already seen, from the superseded h3gauss run (Amendment 1, section 3).** Qwen2.5-7B: AllFlips 3.6–10.6% vs numeric floors ≤ 0.24%, and
  GPTQ seed-to-seed AllFlips about equal to base-vs-quant (AWQ about half). **So N3 below is post hoc: its rough size was known
  before this amendment.** N1, N2 and N4 have never been run.
- **h3godel registered results** have existed since 2026-10-17. The author of this filing did not open the decision tables, unit files or
  Welch tables before filing; the researcher may have. Treat this amendment as not blind to the registered results.
- **Seen while preparing this filing:** cell status, settings, non-finite counts (all 0), wall-clock and peak memory of the registered runs;
  the arm G cell table (a different task, dropped from focus); 5-item smoke runs of Qwen2.5-1.5B, used only to check prompts and code paths; a memory probe on
  random token ids; and the fraction of 7B weights changed by N4. No accuracy, flip or calibration value of any amendment 3 condition on Qwen2.5-7B
  was produced.
- **Parameters set by the researcher's instructions:** the noise sources, σ values, definitions, comparison rule and drop order. The parameters left to this filing
  (seeds, template text, margins) were fixed without any amendment 3 data.

## 3. Harness inspection (lm-eval 0.4.13 @ `ddd6722`), and what would make a source a no-op

| Task | Eval split | Train size | Default `doc_to_text` | Options | `fewshot_split` in YAML |
|---|---|---|---|---|---|
| arc_easy | test | 2251 | `Question: {{question}}\nAnswer:` | `{{choices.text}}` | none |
| boolq | validation | 9427 | `{{passage}}\nQuestion: {{question}}?\nAnswer:` | `no`, `yes` | none |
| piqa | validation | 16113 | `Question: {{goal}}\nAnswer:` | `sol1`, `sol2` | none |
| openbookqa | test | 4957 | `question_stem` (no framing; the option continues the sentence) | `{{choices.text}}` | none |
| hellaswag | validation | 39905 | `{{query}}` = `activity_label: ctx`, after `process_docs` | `choices` | none |

Findings:

1. **Option-order shuffling is a no-op** (each option is scored as an independent continuation; options are not listed in the prompt). Not run.
2. **Few-shot seed alone does not define an exemplar set.** The default `ContextSampler` draws new exemplars for every item from one RNG stream.
   Set A vs set B is therefore implemented with a fixed list of 3 exemplars used for every item (`FirstNSampler` over exactly those documents,
   `src/a3_conditions.py`). The harness fewshot seed then has no effect on the prompt, by design.
3. **No task sets `fewshot_split`,** so the harness falls back to the training docs. All five have a train split, and exemplars are taken from it after
   the task's own `process_docs`. They are never eval documents.
4. **`num_fewshot` is ignored if a task's YAML sets 0.** None of the five sets it. Smoke test: 3 exemplars appear in every prompt, with an identical
   prefix across items.
5. **`fewshot_as_multiturn` (default True) has no effect** without a chat template.
6. **"Compression within N2 default" is not a separate check:** the N2 default arm *is* the reference cell (zero-shot, harness default). It is reported as
   identical, and compression within the N2 **alternative** template is added as the real robustness check.
7. **N4 is not a no-op after fp16 rounding.** For σ = 1e-4, 96.4% of the 6.53 B weights change and the post-cast delta RMS is 1.00e-4 (weight RMS 0.0165). σ = 5e-4 is larger.
8. **N2 is not a no-op:** smoke test shows the prompts and logliks differ from the default on all five tasks.

## 4. Reference configuration

Qwen2.5-7B-Instruct only. fp16, sdpa, determinism flags on, same 5 benchmarks, `--log_samples`, no chat template, batch 16.

- **boolq runs at bs4, not bs16 (forced).** Base bs16 is a registered FAILED_OOM, so a bs16 reference cannot exist. The registered primary cell is bs4.
  All boolq conditions use bs4.
- **Existing cells are the reference** (audit `src/audit_cells.py`, `results/STATUS.md`): base, gptq_s0–s4 (Triton), awq_s0–s4, bnb4. Settings identical across runs, so none is re-run.
- **Models** = base, GPTQ (`gptq_s0`, Triton), AWQ (`awq_s0`), bnb4 (NF4). There is no bnb 8-bit model in the main study.
- **Batch size in new conditions:** the same rule (16; boolq 4). Memory probe on the longest prompts: peak ≤ 19.83 GB, so all fit.
- **Code-path check:** the queue first re-runs base arc_easy and all 4 models on openbookqa with the modified `run_eval.py`, and they must be bit-identical to the
  registered cells (`src/check_identical.py`). A mismatch is logged as a deviation.

## 5. Noise sources

**N0 Numeric (existing runs).** Base model, all pairs of batch sizes {32, 16, 4, 1} (boolq {4, 1}), mean over pairs. No new runs.

**N1 Few-shot exemplar selection.** 3-shot, set A vs set B, all 4 models, 5 tasks. Sets drawn once with `random.Random(seed).sample(range(n_train), 3)`, seed 1001 (A), 1002 (B),
in drawn order, never re-drawn or balanced. Train-split indices (`data/amendment_3/conditions.json`, with content hashes and targets):

| Task | Set A ids | Set A target indices | Set B ids | Set B target indices |
|---|---|---|---|---|
| arc_easy | 240, 811, 373 | 2, 0, 3 | 2133, 1725, 904 | 1, 2, 0 |
| boolq | 960, 3244, 1495 | 0, 1, 0 | 8535, 6901, 3619 | 1, 0, 0 |
| piqa | 13052, 15213, 960 | 1, 0, 1 | 8535, 9759, 6901 | 1, 1, 0 |
| openbookqa | 480, 1622, 747 | 0, 1, 2 | 4267, 4879, 3450 | 3, 0, 0 |
| hellaswag | 3842, 12978, 5981 | 1, 1, 1 | 34140, 39039, 27607 | 1, 1, 2 |

Sets differ in prompt length (hellaswag set B averages 379 tokens against 176 for set A). That is part of the noise source. 0-shot vs 3-shot is a design change and is not used as noise.

**N2 Prompt template.** Zero-shot, harness default (= reference) vs this alternative `doc_to_text`, all 4 models, 5 tasks:

| Task | Alternative |
|---|---|
| arc_easy | `Q: {{question}}\nA:` |
| boolq | `{{passage}}\nQ: {{question}}?\nA:` |
| piqa | `Goal: {{goal}}\nSolution:` |
| openbookqa | `Question: {{question_stem}}\nAnswer:` |
| hellaswag | `Complete the description with the most plausible ending.\n{{query}}` |

**N3 Quantization recipe seed. No new quantization.** The main study already holds same-recipe GPTQ and AWQ checkpoints for calibration seeds 1–4 with reference cells
(identical settings, all validated). They are the "additional seeds" this source calls for, so drawing new ones would add nothing, and only seeds 0–4 are registered.
Noise = `s0` vs `s_k`, same method, for k = 1..4, summarized as the mean over k. The two-seed version (k = 1, 2) is reported too. bnb4 has no calibration, so it has no N3.

**N4 Gaussian weight noise (Dutta et al. 2024).** Base model. Every `nn.Linear` weight in the transformer blocks (196 modules; not embeddings, not lm_head, not biases): W ← fp16(fp32(W) + N(0, σ)).
Noise is fp32 from a CPU generator, modules in `named_modules` order. σ = 1e-4 (seed 20261104), σ = 5e-4 (seed 20261105), one seed each. Absolute σ, no tuning. Noise = base vs noised base.

**N5 Item bootstrap (CPU).** Paired over items, B = 10,000, RNG seed 0. One resample per replicate applied jointly to every run of a task. It supplies the CIs below and is not itself a comparator.
It does not cover seed-to-seed or exemplar-to-exemplar variation: each noise source is a single draw (or 4 for N3), and each CI is conditional on that draw.

## 6. Definitions

- **Scoring (primary here):** unnormalized option loglik, as instructed. **Note:** the registered primary mode is token-mean; raw is its secondary mode. So amendment 3 is not on the registered primary scale.
  Token-mean is reported as a sensitivity analysis for flips and ECE.
- **Flips:** items whose correctness changed (Dutta et al.). **AllFlips:** any change of predicted option. **Drops:** correct → wrong. **Leapfrogs:** wrong → correct.
- **Confidence:** max of the softmax over option logliks. **Top margin:** difference between the top two option probabilities.
- **ECE:** 15 equal-mass bins, debiased: the Kumar et al. estimator in `metrics.py` (`ece_l2db_sqrt`), a registered secondary metric. **Note:** the registered *primary* ECE is L1 and not debiased
  (`ece_em`), so L1 is reported alongside it for comparison with H2/H3. Brier and NLL as in `metrics.py`.
- **Overlap coefficient:** |A∩B| / min(|A|, |B|) over sets of flipped items; undefined if either is empty. Items that are near a decision boundary flip under any perturbation, so the value expected under independence,
  max(|A|, |B|) / n, is reported with it.

## 7. Comparisons (pre-specified, exploratory)

Runs of a task are aligned as in the registered analysis: FAILED_CONFIG at > 1% non-finite, joint drop of non-finite items.

- **Compression delta C(m, condition):** base vs method m under the same condition, with m = `gptq_s0`, `awq_s0`, bnb4.
  Primary condition: reference. Robustness: within N1 set A, within N2 alternative. At the reference only, also the mean over seeds 0–4.
- **Noise delta D(k):**
  - N0, N4: on base.
  - N1, N2: **on base (primary)**; on the same quantized model (sensitivity).
  - N3: on method m.
- **Delta metrics:** flip rate, AllFlips rate, and |X(a) − X(b)| for X in {ECE debiased, ECE L1, Brier, NLL}. Absolute values, because the A/B labels of a noise pair have no direction.
- **For each benchmark × method × noise source × metric:** C, D, the ratio C/D (∞ if D = 0), and a paired percentile 95% CI of C − D.
- **Labels:**
  - **beyond noise:** CI entirely above 0.
  - **within noise:** CI entirely below 0, or CI includes 0 and both ends lie within ±margin.
  - **inconclusive:** otherwise.
  - The margin applies to the whole CI, not the point estimate, since a wide CI around a small estimate shows nothing.
  - **Margins:** flips and AllFlips 0.01 and ECE 0.01 (registered SESOIs); Brier 0.01 and NLL 0.02 (no registered value; set at this filing without data).
- **Primary pairing:** C at the reference vs each D. For N1, also C within set A vs D (both 3-shot), and for N2, C within the alternative vs D.
- **No multiplicity adjustment:** there are several hundred labels, and about 2.5% of true nulls would be labeled "beyond" by chance. "Beyond" is a statement about the CI, not about size, so read the ratio with it.
- **Known limits:** bootstrapped absolute differences are biased upward when the true difference is near 0; the debiased ECE is floored at 0.
- **Overlap:** items flipped by compression (reference, s0) vs by each noise source. N0: union over base pairs. N3: mean over k. Computed for flips and AllFlips. Descriptive.
- **Margin bins:** baseline = base reference run. Deciles of top margin by rank (stable, ties by item order). Flip rate per decile for compression and each noise source, with Wilson 95% CIs.
- **Post-hoc calibration correction (the former arm T; Amendment 2's procedure unchanged, raw scoring, 2-fold cross-fitted T per run):** run on the registered set as Amendment 2 specifies,
  and additionally applied to every amendment 3 run, repeating the ECE comparisons with temperatures held fixed in the bootstrap.

## 8. Analyses on finished runs (CPU)

- Registered `prereg_decide` and the Welch–Satterthwaite analysis already ran (2026-10-17). They are re-run into a scratch directory and diffed to confirm they reproduce, then reported.
- Numeric floor, both models: config-to-config flips and ΔECE per benchmark for base and quantized variants (batch; Llama base attention; Qwen GPTQ Triton vs ExLlamaV2 with repeats), and per item max |Δ loglik| across configs against the item's
  loglik gap and top margin. No dtype contrast exists: the study is fp16 only.

## 9. Budget and queue

Estimated from registered wall-clock × prompt-token ratio: N1 ≈ 9.2 h, N2 ≈ 1.4 h, N4 ≈ 0.7 h, checks ≈ 0.1 h. **Total ≈ 11.4 GPU-h, ≈ 14 h with a 20% margin.** N3 costs nothing.
Launch 2026-11-03 night, expected to finish 2026-11-04 midday, ahead of the Thursday 14:00 limit. So no planned drop.

Queue order, fixed in advance (`scripts/amendment3_gpu.sh`): code-path check; N2 (base, GPTQ, AWQ, bnb4); N4 (σ = 5e-4, then 1e-4); N1 base, GPTQ, AWQ, bnb4 (set A then B).

If the projection slips past the limit, drop in this order and log it: (1) AWQ second extra seed; (2) N1 and N2 on bnb 8-bit; (3) N4 σ = 1e-4; (4) GPTQ second extra seed;
(5) full hellaswag → seeded 3,000-item subsample, applied to all conditions including the reference. Items (1), (2) and (4) are void: N3 needs no GPU and no 8-bit model exists.
Never dropped: N1 and N2 on base + GPTQ.

**Failure rule:** an OOM, NaN or crash is logged and that cell is skipped, and the queue continues. A failed sync is logged. No condition is dropped, re-tuned or re-run because of how much noise it showed.
GPU runs execute from a frozen worktree of this commit, so `repo_commit` is constant and clean.

## 10. Entry for the deviations log (section 10)

| Date | Deviation | Reason | Results seen before the change? |
|---|---|---|---|
| 2026-11-03 | Amendment 3: exploratory noise sources N1–N5 on Qwen2.5-7B-Instruct; registered design, code and decisions unchanged | Compare compression with realistic arbitrary evaluation choices, since numeric noise appears near zero | N1, N2, N4: no. N3: yes, its approximate size (h3gauss, Amendment 1) |

### Deviations from this amendment after filing

| Date | Deviation | Reason | Results seen before the change? |
|---|---|---|---|
| 2026-11-05 | Analysis ran about 40 h late, so the report missed Thursday 18:00: `scripts/amendment3_analyze.sh` waited on itself (tmux prefix match) and then hung on a bare `wait`. Fixed in `f18603a`, `1c29816`; 5 finished outputs kept, 10 run | Script bugs; no parameter, condition or data change | No: fixes are to waiting logic only, made before the amendment 3 comparisons were opened |
| 2026-11-03 | Analysis code committed after filing, before any amendment 3 result existed; tested on a synthetic tree built on registered reference cells (B = 200), which displayed arc_easy and openbookqa compression and N3 flips | Code was not ready at filing; the plan in this file was | Registered cells only; code unchanged after results |
| 2026-11-03 | Figures use a separate pinned env, `envs/report` (matplotlib 3.10.8) | matplotlib is not in the eval env, which was in use by the queue | No |
| 2026-11-05 | Post-hoc correction: T reached the Amendment 2 upper bound of 20 in all openbookqa and hellaswag runs. Bound not changed; reported as a limitation | Bound fixed in Amendment 2 | Yes, and no change was made |
