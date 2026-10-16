# Amendment 1 to the pre-registration

Filed 2026-10-15. It amends `docs/preregistration.md`, registered 2026-10-10 at commit `5013c30`. This text is
also entered into the deviations log (section 10).

## 1. Reason for the amendment

- The registered compute host, **h3gauss**, failed and is permanently unavailable.
- All data on its local disk are lost: quantized checkpoints, calibration files, Python environments, model caches and the working copies of all results.
- The copies of the results backed up to network storage survived.
- The whole study will be re-run on a second host, **h3godel**, with the same GPU model.

## 2. New environment

| | h3gauss (registered) | h3godel (amended) |
|---|---|---|
| GPU | Quadro RTX 6000, sm_75, 24 GB | Quadro RTX 6000, sm_75, 24 GB (same model) |
| NVIDIA driver | 595.58.03 | **595.91.07** |
| CUDA runtime (torch wheel) | 13.0 | 13.0 (same wheel) |
| CUDA toolkit (nvcc; used only to JIT-compile GPTQModel kernels) | 13.2 | **13.4** (fixed for the whole study) |
| OS / kernel | Ubuntu 22.04, Linux 5.15.0-186 | Ubuntu 22.04.5, **Linux 5.15.0-198** |
| glibc / gcc / Python | 2.35 / 11.4.0 / 3.11.17 | 2.35 / 11.4.0 / 3.11.17 (same) |
| Eval stack | torch 2.14.1 (CUDA runtime 13.0), transformers 5.19.0, accelerate 1.15.0, bitsandbytes 0.50.2, lm-eval 0.4.13, gptqmodel 7.5.0, compressed-tensors 0.19.0, numpy 2.2.6, datasets 5.1.0, tokenizers 0.23.2, safetensors 0.8.0, huggingface_hub 1.33.0, triton 3.8.0 | **installed and verified identical** (2026-10-15): torch 2.14.1 (CUDA runtime 13.0), transformers 5.19.0, accelerate 1.15.0, bitsandbytes 0.50.2, lm-eval 0.4.13, gptqmodel 7.5.0, compressed-tensors 0.19.0, numpy 2.2.6, datasets 5.1.0, tokenizers 0.23.2, safetensors 0.8.0, huggingface_hub 1.33.0, triton 3.8.0 |
| Quantization stack | torch 2.14.0 (CUDA runtime 13.0), transformers 5.17.0, accelerate 1.15.0, gptqmodel 7.5.0, llmcompressor 0.14.0, compressed-tensors 0.19.0, numpy 2.2.6, datasets 5.0.1, tokenizers 0.23.2, safetensors 0.8.0, triton 3.8.0 | **installed and verified identical** (2026-10-15): torch 2.14.0 (CUDA runtime 13.0), transformers 5.17.0, accelerate 1.15.0, gptqmodel 7.5.0, llmcompressor 0.14.0, compressed-tensors 0.19.0, numpy 2.2.6, datasets 5.0.1, tokenizers 0.23.2, safetensors 0.8.0, triton 3.8.0 |
| Harness | lm-evaluation-harness 0.4.13 @ `ddd67220430a2470529f25fd5c05a576ca1057a0` | same |
| Repository | `5013c30` (registration) | runs from a commit whose `docs/preregistration.md` and `src/prereg_analysis.py` are byte-identical to `5013c30` |

- **Package versions on h3godel (verified 2026-10-15):** both environments were rebuilt from the registered lock files with `uv sync --frozen` (`scripts/setup_envs.sh`; log `logs/setup_envs_20261015_211804.log`).
  - `uv sync --frozen --check` passed for both: every installed package equals its lock entry.
  - Every version listed in the table matches what the registered h3gauss runs recorded, as do Python 3.11.17, the torch CUDA runtime 13.0 and the lm-eval commit `ddd67220430a2470529f25fd5c05a576ca1057a0`. Result: ALL MATCH, no mismatch.
  - Machine-readable reports: `~/qnf_nfs/h3godel/env_eval_h3godel.json` and `env_quant_h3godel.json` (sha256-verified copies on network storage).
  - Every run's `metadata.json` also records the versions it actually used.
- **CUDA toolkit fixed:** CUDA toolkit 13.4 (nvcc V13.4.92, `/usr/local/cuda-13.4`) is used for every JIT-compiled kernel throughout the amended study. It is recorded in each script log's header and will not be changed. A change would be a further deviation.

## 3. Superseded results and disclosure

- **Superseded:** every run made on h3gauss is superseded and excluded from the confirmatory analysis. That covers:
  - the base noise-floor grids overnight_1 (Qwen2.5-7B) and overnight_2 (Llama-3.1-8B);
  - the Qwen2.5-7B quantized evaluation (109 runs) and its pre-registered units file;
  - all checkpoints and 20-item load tests.
- **Re-run on h3godel:** all of these will be re-run with the registered design. That includes the noise floors, which are re-derived from h3godel's own base and quantized batch-size cells.
- **Disclosure, Qwen2.5-7B: full quantized results were produced and seen.** The h3gauss evaluation finished on 2026-10-11, and the researchers saw its unit-level results (`units_qwen.json`). Summary of what was seen (token-mean scoring, primary cell):
  - AllFlips rates between base and quantized model: 3.6–10.6%, against numeric floors ≤ 0.24%.
  - Seed-mean ΔECE: |ΔECE| ≤ 0.014, with 95% CIs about ±0.01–0.03.
  - For GPTQ, seed-to-seed AllFlips rates about equal to the base-vs-quant rates. For AWQ, about half.
  - ExLlamaV2 repeats changed no prediction at bs16.

  The Qwen confirmatory analysis on h3godel is therefore not blind to the expected direction of the results. The hypotheses, analysis code and decision rules are unchanged and were fixed before these results existed. The h3gauss Qwen results will be reported as a disclosed, superseded run (descriptive only), alongside the h3godel results.
- **Disclosure, Llama-3.1-8B:** all 10 checkpoints were quantized on h3gauss, validated and load-tested on 20 arc_easy items. The load-test results were seen (accuracy and KL vs base, as already covered by section 2.2 of the registration). No full-task quantized Llama result was produced on h3gauss: the evaluation never ran. The Llama confirmatory analysis stays blind.
- **Calibration sets:** they are regenerated deterministically on h3godel and must reproduce the registered sha256 hashes in section 4.3 exactly.
  - The registration records the first 16 hex characters of each hash. The full hashes were only in the calibration files, which were lost with h3gauss, so the check compares these registered prefixes.
  - A mismatch stops quantization (section 4.3 of this amendment), and how to proceed would need its own amendment.
  - The full sha256 of every regenerated set is now written to the quantization log and the network mirror, so full hashes are on record for the rest of the study.

## 4. Procedural changes (infrastructure only; no effect on design, data or analysis)

1. **Outputs mirrored to network storage as each unit completes.**
   - Outputs are still written to local disk.
   - Each unit is copied to network storage as soon as it is complete (`~/qnf_nfs/h3godel/`, same relative paths): every calibration set, validated checkpoint with its quantization log, load test, evaluation cell, analysis report, per-model `units_*.json`, and the decision tables.
   - Each copy is verified file by file with sha256, and the checksum manifest and a sync log are kept.
   - A failed or unverifiable copy is logged and fails the job.
   - Previously, results were only copied at the end of each job, and checkpoints and calibration sets never were. That's why they were lost with h3gauss.
2. **Host-local kernel caches.**
   - The GPTQModel JIT-extension cache, the PyTorch extension cache and the Triton cache now live in host-local directories keyed by hostname.
   - The shared caches holding h3gauss builds are not used. All kernels are rebuilt on h3godel with CUDA toolkit 13.4.
3. **Calibration hard stop.**
   - Each regenerated calibration set is checked against its registered sha256 prefix (section 4.3) before quantization.
   - Any mismatch, or a set without a registered entry, stops the quantization job, and nothing is quantized with that set.
   - The full sha256 of each set is logged.

## 5. Unchanged

Everything else in the registration is unchanged:
- models, methods and quantization recipes, calibration seeds and data;
- the evaluation grid, tasks, prompts, scoring modes and metrics;
- hypotheses H1–H4 and E2, the noise-floor definition, the SESOIs (including the accuracy MDE table);
- the tests, the Holm and BH families, the decision rules, exclusions and reporting;
- the confirmatory analysis code (`src/prereg_analysis.py`, byte-identical to `5013c30`).

## 6. Added exploratory analysis (added after the Qwen h3gauss results were seen)

- **What it is:** a sensitivity analysis of the seed-mean ΔECE intervals (H2/H3, GPTQ and AWQ) using Welch–Satterthwaite degrees of freedom instead of t(k − 1).
  - With v_b = bootstrap variance of the seed mean (item sampling, from thousands of items, so ν_b is treated as ∞) and v_s = s²_between-seed / k:

    SE² = v_b + v_s (unchanged), ν = (v_b + v_s)² / (v_s² / (k − 1)) = (k − 1)(1 + v_b / v_s)².

  - CIs and p-values then use t(ν) instead of t(k − 1).
- **Why:** the registered method applies t(4) to the whole SE, including the item-sampling part, which makes the intervals conservative.
- **Status: exploratory only.**
  - It was conceived after the Qwen h3gauss results were seen.
  - It doesn't replace or change the registered confirmatory analysis or its decisions.
  - It is reported side by side with the registered results and clearly labeled exploratory and post hoc.
  - No REAL / EQUIVALENT classification is derived from it.

## 7. Entries for the deviations log (section 10)

| Date | Deviation | Reason | Results seen before the change? |
|---|---|---|---|
| 2026-10-15 | Compute host h3gauss → h3godel (same GPU model; driver 595.58.03 → 595.91.07, nvcc 13.2 → 13.4, kernel 5.15.0-186 → 198); full re-run of all runs | h3gauss failed; local data lost | Qwen: yes, full quantized results (disclosed, superseded). Llama: load tests only. |
| 2026-10-15 | Procedural: per-unit checksum-verified network mirror of all outputs; host-local kernel caches (rebuilt on h3godel, CUDA toolkit 13.4 fixed for the study); hard stop on calibration-hash mismatch, with full calibration sha256 now logged; environments rebuilt from the registered lock files (all versions verified identical) | Protect against further host loss; no h3gauss-built binaries; guarantee the registered calibration data | Not applicable (infrastructure only; no data or analysis changes) |
| 2026-10-15 | Added exploratory Welch–Satterthwaite sensitivity analysis for the seed-mean ΔECE CIs | t(k − 1) on the total SE is conservative | Yes: added after the Qwen h3gauss results were seen. Exploratory only. |
