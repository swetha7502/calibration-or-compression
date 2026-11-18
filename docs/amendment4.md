# Amendment 4: multi-draw prompt-template and few-shot noise floors (EXPLORATORY)

Written 2026-11-12 21:16:05 EST on h3godel, before any Amendment 4 evaluation run. **No Amendment 4 results existed when this was written.**
Exploratory: no confirmatory decision depends on it. `docs/preregistration.md`, Amendments 1–3 and `src/prereg_analysis.py` are not
changed; their SHA-256 before this work is in `docs/amend4_checksums_before.txt`. This file is hashed in `docs/amendment4_hash.txt`
and is not edited after that. Later deviations go to `docs/amendment4_deviations.md` and the report.

## 1. Motivation

Amendment 3 measured prompt-template noise (N2) and few-shot exemplar noise (N1) from a **single draw** each: one alternative
template, one pair of exemplar sets. Compression was compared against one point, not a distribution. This amendment measures each
source over 5 draws, so compression can be compared with the median and 95th percentile of ordinary prompt and few-shot variation.

## 2. Design

- **Model:** Qwen2.5-7B-Instruct.
- **Variants (4):**
  - base fp16;
  - GPTQ W4 g128, calibration seed 0, Triton kernel;
  - AWQ W4 g128, calibration seed 0;
  - bnb NF4.

  These are the existing validated checkpoints; nothing is re-quantized.
- **Benchmarks (5):** arc_easy (test, 2376), boolq (validation, 3270), piqa (validation, 1838), openbookqa (test, 500), hellaswag (validation, 10042, full).
- **Settings, identical to the main study:**
  - fp16, sdpa, determinism flags on, `--log_samples`, no chat template;
  - one task per run, because several tasks in one run change batch composition and thus numerics (seen in the pre-run check);
  - **batch size = the main study's reference cell: 16; boolq 4** (base boolq at 16 is a registered out-of-memory). The longest 3-shot prompts fit (Amendment 3 memory probe: peak 19.8 GB).
- **Noise source A, templates (0-shot):** T0 = harness default (the main-study prompt); T1–T4 reword only the framing.
  - Implementation: custom lm-eval task YAMLs, `scripts/amend4_tasks/amend4_<task>_t<k>.yaml`, each `include`-ing the harness YAML and overriding only `doc_to_text`.
  - Answer choices, target and target delimiter are unchanged. Checked on all items: the scored continuations are identical across T0–T4, and no prompt ends in whitespace (which the harness would move into the continuation).

| Task | T0 (default) | T1 | T2 | T3 | T4 |
|---|---|---|---|---|---|
| arc_easy | `Question: {{question}}\nAnswer:` | `Q: {{question}}\nA:` | `Choose the best answer.\nQuestion: {{question}}\nAnswer:` | `Question: {{question}}\n\nAnswer:` | `{{question}}\nThe answer is:` |
| boolq | `{{passage}}\nQuestion: {{question}}?\nAnswer:` | `{{passage}}\nQ: {{question}}?\nA:` | `Choose the best answer.\n{{passage}}\nQuestion: {{question}}?\nAnswer:` | `Passage: {{passage}}\n\nQuestion: {{question}}?\n\nAnswer:` | `{{passage}}\n{{question}}?\nThe answer is:` |
| piqa | `Question: {{goal}}\nAnswer:` | `Goal: {{goal}}\nSolution:` | `Choose the best answer.\nQuestion: {{goal}}\nAnswer:` | `Question: {{goal}}\n\nAnswer:` | `{{goal}}\nThe answer is:` |
| openbookqa | `{{question_stem}}` | `Question: {{question_stem}}\nAnswer:` | `Choose the best answer.\n{{question_stem}}` | `Q: {{question_stem}}\nA:` | `{{question_stem}}\nThe answer is:` |
| hellaswag | `{{query}}` | `Complete the description with the most plausible ending.\n{{query}}` | `Choose the best answer.\n{{query}}` | `Text: {{query}}` | `Context: {{query}}\nContinuation:` |

- **Noise source B, few-shot exemplars (3-shot, default template):** 5 draws F1–F5.
  - Each draw is a fixed set of 3 train-split exemplars (after the task's `process_docs`), drawn with `random.Random(seed).sample(range(n_train), 3)`, seeds 1001–1005.
  - Each set is used in drawn order for every item (`FirstNSampler`). The harness's default sampler is not used, because it gives every item different exemplars, so a seed alone does not define a set.
  - All 5 sets differ per task (checked); exemplars never come from eval splits. Train-split indices:

| Task | Train size | F1 (seed 1001) | F2 (1002) | F3 (1003) | F4 (1004) | F5 (1005) |
|---|---|---|---|---|---|---|
| arc_easy | 2251 | 240, 811, 373 | 2133, 1725, 904 | 2037, 1474, 907 | 1724, 435, 2210 | 1978, 1634, 2201 |
| boolq | 9427 | 960, 3244, 1495 | 8535, 6901, 3619 | 8148, 9155, 5898 | 6899, 1742, 8842 | 7915, 6539, 8805 |
| piqa | 16113 | 13052, 15213, 960 | 8535, 9759, 6901 | 8148, 9155, 5898 | 6899, 1742, 15992 | 7915, 12935, 14781 |
| openbookqa | 4957 | 480, 1622, 747 | 4267, 4879, 3450 | 4074, 4577, 2949 | 3449, 871, 4421 | 3957, 3269, 4402 |
| hellaswag | 39905 | 3842, 12978, 5981 | 34140, 39039, 27607 | 32593, 36623, 23592 | 27598, 6968, 35369 | 31661, 26158, 35222 |

- **Reused runs** (exact same settings and prompts, h3godel):
  - T0 = the registered reference cells (`overnight_1`, `eval_quant`);
  - T1 = Amendment 3 `n2_alt` (T1's text is Amendment 3's alternative template);
  - F1, F2 = Amendment 3 `n1_a`, `n1_b`. The draw code reproduces their exemplar ids and content hashes (checked).
- **Cell count:** 4 × 10 × 5 = 200 cells. 80 are reused and **120 are new** (T2–T4 and F3–F5 for 4 variants and 5 tasks).

## 3. Environment note (found before writing)

- The NVIDIA driver package was upgraded on 2026-11-12 09:49 (userspace `libcuda` 595.112.07). The loaded kernel module is still 595.91.07 (the study's), and `nvidia-smi` fails with a library mismatch.
- **Check before writing:** with the current state, 5 registered cells re-ran bit-identically (base arc_easy and openbookqa; GPTQ-Triton, AWQ and NF4 on openbookqa). So the current state reproduces the study numerics, and reuse is valid.
- Every new cell records the kernel module (`/proc/driver/nvidia/version`) and `libcuda`. If the kernel module changes during the run (a reboot), the same 5-cell check is repeated under the new driver before continuing.
  - If it is not bit-identical, the cells run under the new driver are flagged and analysed separately. No cell is discarded.
- **No git:** per instructions, no git command is run. Code provenance per cell is the SHA-256 of `src/run_eval.py`, `scripts/amend4_run_eval.py` and `scripts/amend4_conditions.py`.

## 4. Timing and projection

- From Amendment 3's measured full 5-task suites on h3godel, with identical settings:
  - template suite: 19–23 min per variant;
  - 3-shot suite: 43–47 min (short exemplars) to 70–74 min (long exemplars) per variant; NF4 is slowest.
- Scaling by the new draws' prompt lengths (hellaswag mean tokens F3 336, F4 248, F5 373, against F2 341):
  - T2–T4: about 4.1 h;
  - F3–F5: about 13–14 h;
  - **total about 18 GPU-h, below 30, so hellaswag stays full** (no subsample).
- **Deviation from the requested procedure:** the projection uses these measured full suites instead of a new timing run. They are the same code path and settings, and a new timing run would cost about 2 h for no new information. The first new base and NF4 suites are timed and reported.

## 5. Sanity checks before the main runs

- **Quick tests** (≤ 20 items): every new condition (T2–T4, F3–F5, all 5 tasks) on base, and GPTQ, AWQ and NF4 on one template and one few-shot condition. Outputs must parse and log per-item logliks; continuations must equal T0's.
- **Determinism:** one new cell (base, T2, openbookqa) run twice; per-item logliks must be bit-identical.

## 6. Run

- **Queue:** tmux session `amend4`, `scripts/amend4_queue.sh`, log `logs/amend4_<timestamp>.log`. Completed cells are skipped.
- **Order:** base (T2–T4, then F3–F5), then NF4, GPTQ, AWQ.
- **Failures:** a failed cell is retried once; a second failure goes into a failures list, and the queue continues.
- **Output:** `$QNF/results/amendment_4/<cond>/<task>/...`, backed up to `results_backup/amend4/` at the end.

## 7. Analysis plan (`analysis/amend4_analyze.py`, per-item logs only)

- **Scoring:** token-mean loglik (as in the registered study) is primary. Raw summed loglik repeats the same analysis as a secondary mode.
- **Flip:** an item whose correctness changes. Also reported: drops (correct → wrong), leapfrogs (wrong → correct) and AllFlips (any change of predicted option).
- **Units:** 15 cells (5 benchmarks × 3 methods), analysed separately for source A (T0–T4) and source B (F1–F5).
  - **Compression:** for each draw d, the flip rate base(d) vs quant(d) on the same items. That gives 5 values; report the median and the drops / leapfrogs / AllFlips medians.
  - **Noise floor:** flip rates between different draws of the same variant: 10 base pairs and 10 pairs of the quantized variant. Report the median and 95th percentile (numpy linear interpolation) of the **pooled 20 pairs**, and of base and quant separately.
  - **Statistic:** S = median_d(compression) − P95(pooled noise).
- **Bootstrap:**
  - B = 10,000, RNG seed 0;
  - items resampled jointly across all 40 runs of a task (4 variants × 10 draws);
  - 95% percentile CIs for S, the compression median and the noise quantiles;
  - one-sided p = (#{S* ≤ 0} + 1) / (B + 1), **Holm-adjusted across the 15 cells** per source and scoring mode.
- **Verdict:**
  - **BEYOND NOISE:** the 95% CI of S lies entirely above 0 **and** the Holm-adjusted p < 0.05;
  - **WITHIN NOISE:** the compression median ≤ the pooled noise median, or the CI of S lies entirely ≤ 0;
  - **INCONCLUSIVE:** otherwise.
- **Secondary (descriptive, bootstrap CIs, no tests):**
  - accuracy per draw; Δaccuracy (quant − base) per draw, against the base model's accuracy spread across draws (range and SD);
  - Δ Brier and Δ NLL (token-mean) per draw, against their across-draw spread.
- **Context:** the main study's batch-size (numeric) flip rates for base and the same quantized variant (`results/numeric_floor`).
- **Comparison with Amendment 3:** its single-draw labels, shown next to these. Amendment 3 used raw scoring with noise on base, so differences are reported, not tested.

## 8. Verification (before the report)

- Recompute 3 random cells' flip rates from the raw `samples_*.jsonl` with a separate script.
- Check that item counts and doc ids match across all runs per task.
- List the exemplar ids per draw.
- Recompute the checksums and confirm no pre-registration, amendment or frozen file changed.
