# Audit report: quant-noise-floor

Audited 2026-11-06 on h3godel. Read-only: no code or results were changed and no long job was run. I added two things: this report and `audit_recompute_metrics.py`, the standalone recomputation you asked for.

## Summary

**Overall verdict: the numbers are computed correctly, but the study on disk is not the study your brief describes.**
All 375 runs are from h3godel, the files are complete, and accuracy, flips and KL re-derive exactly from the raw logs. What you need to decide is the design gap: there is no bf16, no batch 64, and no eager attention for Qwen, so "numeric-configuration noise" here mostly means batch size. Fix that in the paper's wording, or run more cells.

**Top 5 problems, ranked by how badly they could corrupt conclusions:**

1. **The numeric noise floor is narrower than the brief says (design gap).** No dtype contrast exists, batch 64 was never run on MCQ tasks, and Qwen has no eager cells. A claim of "numeric-configuration noise" would overreach. See sections 1 and 8.
2. **Every loglik is rounded to fp16 (real, size unknown).** With `softmax_dtype=None` the harness does log-softmax and the sum in fp16. All logliks in all 335 fp16 task files sit exactly on the fp16 grid. This creates exact ties (up to 14 per run), which go to option 0, and "bit-identical" only means identical after rounding. Ties are about as common as numeric flips, so **part of the numeric floor may be rounding.** Needs a GPU check (command 1).
3. **ECE depends on how ties are ordered inside bins (estimator artifact).** Tied confidences at a bin edge are ordered by floating-point dust. Changing that order moves L1 ECE by up to 0.0005 on Llama BoolQ (the registered floor there is 0.0010) and raw debiased ECE by up to 0.0032 on Qwen PIQA. That is **larger than the raw debiased numeric floor in `results/REPORT.md` (about 0.0005)**, so those N0 ΔECE values are partly artifact. Token-mean L1 ECE, the registered primary, was unaffected on the non-BoolQ tasks tested.
4. **Scoring and recipe differ from your brief.** The registered primary is token-mean, not unnormalized, and the sign of ΔECE can differ between them (Qwen HellaSwag GPTQ: +0.0097 raw, −0.0047 token-mean). AWQ used 128 × 512 tokens in fp32 with eager attention, not 128 × 2048 fp16, so GPTQ and AWQ are not like for like.
5. **The "dropped" temperature arm is still in the results.** You told me to run it on 11-03, and your brief now says it is dropped. It sits in `results/REPORT.md` (Tables B3 and B4), and `src/a3_analysis.py:286` depends on it. Arm G (the Yuan-style replication) still exists too. Nothing registered depends on either.

**No section found corrupted data.** Section results: 1 PASS, 2 PASS, 3 PASS, 4 PASS with limits, 5 PASS, 6 FAIL on two items versus your brief, 7 PASS with one weakness, 8 FAIL on two planned items, 9 PASS, 10 two open risks.

## 1. Inventory: PASS (with planned-grid gaps)

- **Code:** `src/` (15 Python files), `scripts/` (bash per experiment), `tests/`, `envs/quant`, `envs/report`, `docs/`.
- **Raw results:** `/var/tmp/smv5809/qnf/results`. 375 runs with `metadata.json`, of which 357 are MCQ.
- **Logs:** `logs/`, with `~/qnf_nfs/h3godel` as the mirror (`_sync.log`: 0 SYNC FAILED).

| Directory | Runs | What it is |
|---|---|---|
| `overnight_1` | 18 + 2 OOM | Qwen base grid |
| `overnight_2` | 36 + 4 OOM | Llama base grid |
| `eval_quant` | 109 | Qwen quantized |
| `eval_quant_llama` | 94 | Llama quantized |
| `determinism_h3godel` | 3 | Rerun check |
| `_loadtests` | 22 | 20-item load tests |
| `amendment_3` | 75 | Exploratory noise sources (Qwen) |
| `arm_g`, `arm_g_pilot` | 16, 2 | Generation arm, not MCQ |

| Dimension | Your brief | On disk |
|---|---|---|
| Batch size | 1, 4, 16, 64 | **1, 4, 16, 32.** BoolQ only 1, 4 (16 and 32 out of memory). **No MCQ batch 64** |
| dtype | bf16, fp16 where admissible | **fp16 only** |
| Attention | sdpa, eager | Llama base both. **Qwen sdpa only.** All quantized models sdpa only |
| Methods | GPTQ, AWQ, NF4, optional 8-bit | GPTQ, AWQ, NF4. **No 8-bit** (code path exists, never run) |
| Calibration seeds | 1, 2, 3 | **0–4** (a superset) |
| Quantized grid | Full grid implied | Seed 0 and NF4 across batch sizes; seeds 1–4 at the primary cell only |
| HellaSwag | Full or 3,000 subsample | Full, 10,042 items |

All 242 cells the registered analysis reads exist (Qwen 112, Llama 130; `src/audit_cells.py`).

## 2. Hardware and machine integrity: PASS

- All 375 `metadata.json` files: hostname `h3godel`, Quadro RTX 6000, driver 595.91.07, CUDA runtime 13.0, torch 2.14.1, transformers 5.19.0.
- The 357 MCQ runs also record lm-eval 0.4.13 at `ddd6722`, gptqmodel 7.5.0, compressed-tensors 0.19.0 and bitsandbytes 0.50.2. The 18 generation runs have no harness commit, which is correct since they don't use the harness.
- All 20 checkpoints: `recipe.json` says h3godel, with gptqmodel 7.5.0 and llmcompressor 0.14.0.
- **h3gauss data exists only in `results_backup/`** (204 runs, all marked h3gauss). No script or analysis reads it. Grep finds only comments, and analysis paths point at `/var/tmp/smv5809/qnf/results`.
- **One caveat:** the Qwen h3gauss results were seen before the rerun (Amendment 1, section 3), so Qwen is not blind.

## 3. Turing compatibility: PASS (one logging gap)

- **bf16: no cell exists, and nothing fell back silently.** The CLI rejects it (`src/run_eval.py:63`). `executed_linears` shows fp16 weights in all runs.
- **GPTQ kernel:** explicit, never AUTO (`src/run_eval.py:51`), and a mismatch aborts (`src/run_eval.py:140`). Actual classes: `TritonV2Linear` in 102 runs and `ExllamaV2Linear` in 15. No Marlin.
- **AWQ** runs as dense fp16 on dequantized weights (`Linear:float16`), so it does not exercise an int4 kernel. Disclosed in CLAUDE.md.
- **Attention (short check today):** `sdpa` really runs the memory-efficient kernel `fmha_cutlassF_..._sm75`, not FlashAttention. `eager` runs a separate softmax. GPTQ with sdpa also resolves to sdpa and uses that kernel.
- **Logging gap:** `metadata.json` records the *requested* attention (`src/run_eval.py:265`), not the effective setting or the SDPA backend. My check of the AWQ load crashed in my own print statement, so **AWQ and NF4 effective attention are UNCLEAR.** They load through the same path as base.

| Cell | Admissible? | Handling |
|---|---|---|
| bf16 | No | Rejected explicitly |
| Marlin | No | Never selected |
| FlashAttention-2 | No | Not used |
| Qwen 7B + fp16 + eager | Invalid (overflow) | Excluded by omission from scripts; `metrics.py` would mark FAILED_CONFIG. **Evidence is from h3gauss only** (command 3) |
| BoolQ, batch ≥ 16, 7B/8B | Out of memory | Explicit `FAILED_OOM.json`, 6 markers |

## 4. Determinism controls: PASS, with limits

- `CUBLAS_WORKSPACE_CONFIG` and `use_deterministic_algorithms(True)` come before CUDA work: `src/run_eval.py:13,29`, `src/run_gen.py:28,45`, `src/check_gptq_kernels.py:16,24`. All 357 MCQ runs record them as on.
- **`src/quantize.py:51` uses `warn_only=True`,** so a non-deterministic op during quantization warns instead of failing. Recorded in `recipe.json`. Checkpoints are therefore not guaranteed reproducible.
- `envs/quant/check_kernels.py` sets neither flag, but it produces no results.
- Seeds fixed: `src/run_eval.py:332`, seed 1234 passed to the harness.
- **Reruns:** the 3 Qwen ARC-Easy reruns, the registered cell and the `amendment_3/ref_repro` cell are identical; I compared logged loglik hex directly (one hash across all 5). OpenBookQA reruns for 4 model types are identical too.
- **Limits:** the 3-run check covers one task and one model; there is no Llama rerun on h3godel; and all comparisons are on fp16-rounded logliks (problem 2).
- ExLlamaV2 repeats are identical on BoolQ and PIQA but not on the other three, as expected for that kernel.

## 5. Grid correctness: PASS

- Batch size is an explicit integer to both HFLM and `simple_evaluate` (`src/run_eval.py:340,355`). No `auto` anywhere. `results.json` agrees with metadata in 357 of 357 runs.
- **Cells really differ.** Hashing every run's logliks finds only 7 groups of identical runs: the deliberate reruns and the ExLlamaV2 repeats. No two batch or attention cells are identical.
- Directory names match metadata in all runs (batch, dtype, attention, run ID, `run_dir`): 0 mismatches.
- No duplicates or overwritten cells found.

## 6. Quantization recipes: FAIL on two items versus your brief

| Check | Result |
|---|---|
| GPTQModel / llm-compressor, not AutoGPTQ/AutoAWQ | **PASS** (only a comment mentions AutoAWQ defaults, `src/quantize.py:19`) |
| 4-bit, group size 128 | **PASS** for GPTQ (`config.json`); AWQ `W4A16_ASYM`, group 128, per `recipe.json` |
| 128 × 2048 C4 | **GPTQ PASS. AWQ FAIL:** 128 × 512, the first 512 tokens (`src/quantize.py:134`). A registered choice |
| Seeds 1, 2, 3 | Superset: 0–4 |
| AWQ fp16 only | **FAIL:** calibrates in fp32 with forced eager attention (`src/quantize.py:132`), then saves fp16 (`:158`). Deliberate: fp16 gave NaN and silently skipped smoothing, so "fp16 only" is not achievable here |
| NF4 compute dtype explicit | **PASS** (`src/run_eval.py:126`) |
| Traceable to recipe and seed | **PASS:** 20 of 20 have `recipe.json`, `validation.json` (valid) and calibration hashes. NF4 is quantized on load, with its config in metadata |

## 7. Metric correctness: PASS, with one estimator weakness

`audit_recompute_metrics.py` reads `samples_*.jsonl` and imports no project code. It compares 10 cells: all 5 benchmarks × both models, base vs GPTQ seed 0 at the primary cell. In `samples` the item IDs, prompt hashes and target hashes line up exactly before pairing.

Base model, unnormalized scoring:

| Model | Benchmark | Items | Acc: mine / harness | ECE L1: mine / pipeline | ECE debiased: mine / pipeline | ACE: mine / pipeline | Brier: mine / pipeline | NLL: mine / pipeline |
|---|---|---|---|---|---|---|---|---|
| qwen | arc_easy | 2376 | 0.81818 / 0.81818 | 0.11027 / 0.11027 | 0.12691 / 0.12691 | 0.05846 / 0.05846 | 0.29611 / 0.29611 | 1.04379 / 1.04379 |
| qwen | boolq | 3270 | 0.86361 / 0.86361 | 0.12020 / 0.12020 | 0.15046 / 0.15046 | 0.11174 / 0.11174 | 0.25029 / 0.25029 | 1.05714 / 1.05714 |
| qwen | piqa | 1838 | 0.79489 / 0.79489 | 0.16899 / 0.16899 | 0.18016 / 0.18016 | 0.17133 / 0.17133 | 0.37347 / 0.37347 | 2.38113 / 2.38113 |
| qwen | openbookqa | 500 | 0.34800 / 0.34800 | 0.48524 / 0.48524 | 0.49503 / 0.49503 | 0.25307 / 0.25307 | 1.07852 / 1.07852 | 4.79026 / 4.79026 |
| qwen | hellaswag | 10042 | 0.62020 / 0.62020 | 0.35134 / 0.35134 | 0.37664 / 0.37652 | 0.17262 / 0.17262 | 0.71805 / 0.71805 | 7.94072 / 7.94072 |
| llama | arc_easy | 2376 | 0.82323 / 0.82323 | 0.08316 / 0.08316 | 0.09113 / 0.09113 | 0.04736 / 0.04736 | 0.28365 / 0.28365 | 0.79077 / 0.79077 |
| llama | boolq | 3270 | 0.85443 / 0.85443 | 0.02926 / 0.02878 | 0.02710 / 0.02686 | 0.02958 / 0.02958 | 0.21199 / 0.21199 | 0.34956 / 0.34956 |
| llama | piqa | 1838 | 0.80196 / 0.80196 | 0.15438 / 0.15438 | 0.15966 / 0.15966 | 0.15643 / 0.15643 | 0.35438 / 0.35438 | 1.79579 / 1.79579 |
| llama | openbookqa | 500 | 0.35600 / 0.35600 | 0.45614 / 0.45614 | 0.47824 / 0.47824 | 0.24082 / 0.24082 | 1.05807 / 1.05807 | 4.49064 / 4.49064 |
| llama | hellaswag | 10042 | 0.59769 / 0.59769 | 0.37196 / 0.37196 | 0.39449 / 0.39440 | 0.18455 / 0.18455 | 0.76289 / 0.76289 | 8.40947 / 8.40947 |

Base vs GPTQ seed 0, unnormalized scoring:

| Model | Benchmark | Drops: mine / pipeline | Leapfrogs: mine / pipeline | AllFlips: mine / pipeline | KL to base: mine / pipeline | Leapfrogs − drops = net accuracy change |
|---|---|---|---|---|---|---|
| qwen | arc_easy | 95 / 95 | 75 / 75 | 218 / 218 | 0.16059 / 0.16059 | yes |
| qwen | boolq | 79 / 79 | 58 / 58 | 137 / 137 | 0.11752 / 0.11752 | yes |
| qwen | piqa | 69 / 69 | 44 / 44 | 113 / 113 | 0.12304 / 0.12304 | yes |
| qwen | openbookqa | 20 / 20 | 15 / 15 | 61 / 61 | 0.09688 / 0.09688 | yes |
| qwen | hellaswag | 208 / 208 | 94 / 94 | 389 / 389 | 0.06739 / 0.06739 | yes |
| llama | arc_easy | 107 / 107 | 67 / 67 | 214 / 214 | 0.11176 / 0.11176 | yes |
| llama | boolq | 130 / 130 | 116 / 116 | 246 / 246 | 0.04320 / 0.04320 | yes |
| llama | piqa | 55 / 55 | 24 / 24 | 79 / 79 | 0.05336 / 0.05336 | yes |
| llama | openbookqa | 22 / 22 | 14 / 14 | 59 / 59 | 0.08228 / 0.08228 | yes |
| llama | hellaswag | 267 / 267 | 95 / 95 | 467 / 467 | 0.08915 / 0.08915 | yes |

Length-normalized accuracy from raw logs (BoolQ has no acc_norm in the harness):

| Model | Benchmark | acc_norm: mine / harness |
|---|---|---|
| qwen | arc_easy | 0.81145 / 0.81145 |
| qwen | piqa | 0.80413 / 0.80413 |
| qwen | openbookqa | 0.48000 / 0.48000 |
| qwen | hellaswag | 0.80492 / 0.80492 |
| llama | arc_easy | 0.79840 / 0.79840 |
| llama | piqa | 0.81393 / 0.81393 |
| llama | openbookqa | 0.44800 / 0.44800 |
| llama | hellaswag | 0.79486 / 0.79486 |

Largest difference across both scoring modes and both runs of every cell: accuracy 0e+00, drops/leapfrogs/flips/AllFlips 0e+00, Brier 3e-16, NLL 9e-16, KL 2e-16. **ECE L1 0.000476, debiased 0.000286, ACE 0.000544.**

- **The ECE/ACE gaps are not arithmetic errors.** Same formula, but tied confidences fall on different sides of bin edges. The pipeline's log-softmax route (`src/metrics.py:125`) adds rounding noise to ties, and the stable sort (`:185`) then orders them by that noise.
- **Effect of tie order (300 random orders):**

| Cell | Scoring | L1 ECE range | Debiased range |
|---|---|---|---|
| Llama BoolQ | raw = token | 0.00048 | 0.00111 |
| Qwen BoolQ | raw = token | 0 | 0.00021 |
| Qwen PIQA | raw | 0 | **0.00323** |
| Qwen PIQA | token | 0 | 0 |
| Qwen HellaSwag | raw | 0 | 0.00057 |
| Qwen HellaSwag | token | 0 | 0 |
| Qwen ARC-Easy | both | 0 | 0 |

  L1 is usually immune because it does not depend on binning when all bins err in the same direction.
- **Length normalization:** the pipeline's calibration robustness mode is token-mean, not character-normalized. Character-normalized is accuracy and flips only (`src/metrics.py:8`). So your "length-normalized as robustness" is met for accuracy; for calibration it is met by token-mean.
- **ECE is never pooled across benchmarks:** all metrics are computed per task.

## 8. Statistics code: PASS on what exists, FAIL on two planned items

| Check | Result |
|---|---|
| Paired bootstrap, joint across runs, B = 10,000 | **PASS** (`src/prereg_analysis.py:232,444`; stored units show B = 10000, seed 0) |
| McNemar | **PASS,** exact (`src/metrics.py:164`). No sign-flip permutation test, which your brief allowed as an alternative |
| Compression deltas on matched cells only | **PASS** (same batch, primary cell) |
| Noise floor for base and quantized | **PASS,** pooled (`src/prereg_analysis.py:200`). BoolQ has only 4 pairs on Qwen and 9 on Llama, so its "95th percentile" is close to a maximum |
| Dtype effect reported separately | **FAIL:** no dtype contrast exists |
| Holm per primary family, BH for secondary | **PASS** (`src/prereg_analysis.py:341-347`) |
| Decision rule | **Differs in form:** code uses Holm-adjusted p < 0.05, not "CI excludes 0", then \|Δ\| > floor and ≥ SESOI (`:357`). Stricter than your wording. TOST **PASS** (`:360`) |
| Seed-mean inference | Registered t(4) on the total SE is conservative; a Welch check is reported as exploratory |
| Pilot data excluded | **PASS with a note:** pilots are in separate directories. The h3gauss base data informed the SESOI, as disclosed in preregistration section 2 |

The test suite passed (70 tests) before this audit and was not changed.

## 9. Data hygiene: PASS

- **HellaSwag:** full 10,042 items, so no subsample IDs are needed.
- **Chat template:** off in all 357 MCQ runs. Zero-shot in 317; 40 are the deliberate 3-shot Amendment 3 runs. Arm G uses a chat template by design.
- **Prompts and tasks:** one harness commit. Across every default-prompt run, each task has exactly **one** hash of (doc, prompt, target).
- **Files:** 0 empty, short or truncated files; 0 non-finite logliks. Line counts match `n_samples` and known task sizes everywhere.
- **OOM:** 6 markers, all logged and expected. None silent. No cell logged as crashed.
- **UNCLEAR:** dataset revisions are not pinned in the task YAMLs (arm G pins its own). Identical hashes across runs show they all saw the same data, but a fresh machine could get different data.

## 10. Bugs and risks

| Risk | Result |
|---|---|
| Log-prob sign | **OK:** accuracy matches the harness, NLL positive |
| Off-by-one in continuation tokens | **OK:** accuracy matches; token lengths matched by a separate calculation |
| Padding side | **OK:** right padding with a causal mask (`huggingface.py:1484`), so real positions are unaffected |
| BOS | **OK:** Llama adds it, Qwen has none, consistent across runs |
| Tokenizer mismatch base vs quantized | **Files differ, tokens don't.** Every checkpoint `tokenizer.json` hash differs from base (re-saved), but ids were identical on 800 docs per task for `gptq_s0` and `awq_s0`, both models, about 15,000 strings each. Other seeds have the same file hash as these. Llama `pad_token` differs between checkpoints; harmless with right padding |
| Cached results | **OK:** no cache flags set (`src/run_eval.py`), and `run_config` skips only completed cells |
| fp16 rounding, ties | **Open:** problem 2 |
| Tie order in ECE | **Open:** problem 3. Fix would be tie-aware binning, which changes `metrics.py`, used by frozen code, so it would need to be a logged exploratory analysis |
| Hard-coded paths | `/var/tmp/smv5809/qnf` in `src/audit_cells.py:18`, `src/explore_numeric_floor.py:25`, `scripts/common.sh`. Fine on h3godel, breaks elsewhere |
| `docs/design.md` | Starts with a placeholder ("paste design here") though CLAUDE.md points to it as the design doc |
| `results/REPORT.md` | Written by me. Accurate as computed, but its N0 debiased ΔECE values carry problem 3, and temperature content conflicts with this brief |

## Commands for you to run (long or GPU jobs)

Set up first:

```bash
cd ~/projects/quant-noise-floor
export UV_PROJECT_ENVIRONMENT=/var/tmp/smv5809/qnf/venv UV_CACHE_DIR=/var/tmp/smv5809/qnf/uv_cache HF_HOME=/var/tmp/smv5809/qnf/hf_home
A=/var/tmp/smv5809/qnf/results/audit
```

1. **How much does fp16 rounding matter?** About 3 minutes per cell. Repeat with `--batch_size 1` and with the GPTQ checkpoint, then compare flips and ties with the existing cells.

```bash
uv run --frozen python src/run_eval.py --model Qwen/Qwen2.5-7B-Instruct --method fp --batch_size 16 --dtype float16 --attn_impl sdpa --tasks arc_easy --run_id 1 --softmax_dtype float32 --results_root $A/softmax32
uv run --frozen python src/run_eval.py --model /var/tmp/smv5809/qnf/checkpoints/gptq_s0 --method prequant --gptq_kernel triton --model_label qwen2.5-7b-gptq_s0 --batch_size 16 --dtype float16 --attn_impl sdpa --tasks arc_easy --run_id 1 --softmax_dtype float32 --results_root $A/softmax32
```

   fp32 softmax uses more memory; large batches may run out, and BoolQ may need `--batch_size 1`.

2. **Batch 64, to match the brief.** Likely to run out of memory (batch 32 peaks at 18.8–20 GB); a `FAILED_OOM.json` is an acceptable result.

```bash
uv run --frozen python src/run_eval.py --model Qwen/Qwen2.5-7B-Instruct --method fp --batch_size 64 --dtype float16 --attn_impl sdpa --tasks arc_easy --run_id 1 --results_root $A/bs64
```

3. **Confirm Qwen + eager overflow on h3godel.** About 3 minutes.

```bash
uv run --frozen python src/run_eval.py --model Qwen/Qwen2.5-7B-Instruct --method fp --batch_size 16 --dtype float16 --attn_impl eager --tasks arc_easy --run_id 1 --results_root $A/eager
```

4. **Rerun check on Llama and on a quantized model.** About 2 minutes each. Run each 3 times with `--run_id 1`, `2`, `3`, then use `src/check_identical.py`.

```bash
uv run --frozen python src/run_eval.py --model meta-llama/Llama-3.1-8B-Instruct --method fp --batch_size 16 --dtype float16 --attn_impl sdpa --tasks arc_easy --run_id 1 --results_root $A/rerun
```

**Needs your decision, not a command:** whether the paper narrows its claim to batch size (and Llama attention), or you add cells; which scoring is primary; and whether the temperature content stays in `results/REPORT.md`.
