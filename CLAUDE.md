# quant-noise-floor

Calibration-aware noise floor for evaluating quantized LLMs. Design: `docs/design.md`.

## HARD RULES

- Never use `--batch_size auto` (or `batch_size="auto"` in code). Batch size is always an explicit integer.
- Always set `CUBLAS_WORKSPACE_CONFIG=:4096:8` and `torch.use_deterministic_algorithms(True)`
  (before any CUDA work).
- Always run lm-eval with `--log_samples` (`log_samples=True` in `simple_evaluate`); never discard per-item outputs.
- Pin all package versions (`pyproject.toml` exact pins + `uv.lock`; lm-eval pinned to a git commit).
  Record harness commit, GPU, driver, CUDA, torch, transformers versions in a `metadata.json` for every run.
- Output dirs named by config: `results/{model}/{method}/bs{B}_{dtype}_{attn}/run{k}/`.
  For GPTQ checkpoints `{method}` is `prequant_{kernel}` (e.g. `prequant_exllamav2`).
- GPTQ kernel is ALWAYS explicit (`--gptq_kernel triton|exllamav2`), never AUTO (GPTQModel's AUTO picks
  Marlin on sm_75). **Triton is the primary GPTQ kernel** (deterministic, error = dense fp16). The kernel is a grid
  factor for GPTQ models: {triton, exllamav2}. **ExLlamaV2 configs get 3 repeats (run1-3)**: its within-config
  non-determinism is a noise source we measure, not a bug. All other configs: one run (determinism verified).
  analyze.py groups run dirs by config and reports repeats as a within-config spread table.
  **Marlin does not work on Turing**: gptqmodel 7.5.0's validator accepts sm_75, but the CUDA source is guarded
  by `__CUDA_ARCH__ >= 800` and the JIT build fails.
  **ExLlamaV2 is NOT deterministic** (src/check_gptq_kernels.py, 2026-10-08): for M <= 16 rows, 10 identical calls
  give 10 different outputs, and two identical 20-item evals (Qwen2.5-1.5B-GPTQ-Int4, bs1) differ on 19/20 items
  (max |Δ| 0.125). Its error is 3-17x a dense fp16 matmul. Triton and torch are deterministic and match dense fp16.
  Hence the 3 repeats for ExLlamaV2 configs. `metadata.json` records
  `gptq_kernel` and `quant_linear_classes` (the classes actually in the loaded model); a mismatch aborts the run.

## WORKING RULE: who runs what

- Claude writes code and runs scripts; the user runs the long jobs.
- Claude may only run quick tests: `--limit` ≤ 20, the smallest model (Qwen/Qwen2.5-1.5B-Instruct),
  under ~2 minutes. Never launch full evals or quantization jobs.
- Every experiment gets a shell script in `scripts/` (e.g. `scripts/pilot_arc_easy.sh`) that:
  sets HF_HOME, CUBLAS_WORKSPACE_CONFIG and the other env vars; loops over the configs;
  logs to `logs/{script_name}_{timestamp}.log`; skips configs whose results already exist
  (resume after a crash); copies results to `results_backup/` when done.
- Top of each script: a comment with the exact launch command and the expected runtime.
  The user launches long jobs in tmux, so the launch command is a `tmux new -d -s ...` line (not nohup).
- After writing a script, tell the user only: what it runs, how long it should take,
  and which file to send back when it's done.

## Hardware (final): Quadro RTX 6000 only, fp16 only

- GPU: Quadro RTX 6000 (Turing, sm_75, 24 GB). **This is the study hardware; results from it are the real
  results.** No other GPU is coming. Pre-Ampere: no native bf16, no flash SDPA, so **fp16 only** (`run_eval.py`
  no longer accepts bfloat16). (Run dirs from before 2026-10-08 still say `dev_only: true` in metadata.json;
  ignore that field.)
- Known-invalid configs (do not use; analyze.py excludes them as FAILED_CONFIG at > 1% non-finite logliks):
  - **Qwen2.5-7B + fp16 + eager = invalid on Turing (overflow).** ~95% of logliks non-finite, acc at chance,
    at every batch size. sdpa is fine.
- Memory: Qwen2.5-7B fp16, arc_easy: **max batch 32 (bs32 peaks at 18.8 GB)**. boolq (long passages): **OOM at
  bs16 and bs32** (log_softmax over full logits; bs4 peaks at 18.4 GB), so boolq on 7B max bs4. piqa/obqa/hellaswag fit bs32
  (peak 20.1 GB on piqa).
- Llama-3.1-8B + fp16 + eager is VALID (0 non-finite; 1 flip vs sdpa on arc_easy), unlike Qwen2.5-7B.
- Quantized formats in the eval env (`metadata.json` `executed_linears` records what actually ran):
  GPTQ -> GPTQModel QuantLinear kernel (`--gptq_kernel`); bnb4 (`--method bnb4`) -> bitsandbytes NF4 Linear4bit,
  fp16 compute, quantized on load, deterministic; compressed-tensors (llm-compressor AWQ) -> transformers
  DEQUANTIZES int4 to dense fp16 Linear (no W4A16 kernel in transformers 5.19), deterministic.
  **AWQ therefore runs as dense fp16 on dequantized weights**: its results reflect the quantized weight values,
  not an int4 kernel's arithmetic (unlike GPTQ, where the kernel is a grid factor).
- Quantization: `scripts/quantize_qwen.sh` (quant env) -> `$QNF/checkpoints/{gptq,awq}_s{seed}/` + recipe.json;
  calibration sets `$QNF/calib/` (C4 shard 00000, 128 x 2048, sample IDs logged; same set for GPTQ and AWQ per seed).
  Recipes (confirmed 2026-10-09): GPTQ W4 g128 sym desc_act=False, overriding GPTQModel 7.5 defaults to classic
  GPTQ: damp 0.01 (default 0.05), act_group_aware=False (default True). AWQ W4A16_ASYM g128 (zero-points, standard
  AWQ), duo_scaling, n_grid 20, lm_head not quantized. `SMOKE=1` = 1.5B, 8 x 512 tokens, separate dirs.
  **AWQ calibrates in FP32**: llm-compressor forces EAGER attention during calibration (not configurable), and
  Qwen2.5 + fp16 + eager overflows to NaN from layer 0. In fp16 every AWQ smoothing was silently skipped
  (= plain RTN; smoke test 2026-10-09). The model is cast to fp16 before saving.
  **Calibration numerics: GPTQ = fp16 + sdpa; AWQ = fp32 + eager (eager forced by llm-compressor).**
  recipe.json records calibration_dtype and calibration_attention. GPTQ RTN fallback is DISABLED (fallback=None;
  GPTQModel 7.5 default is RTN for modules seeing < 0.5% of calibration tokens); check_quant.py fails on any
  fallback module or any module that did not see all n_samples x seqlen tokens.
  **Calibration length: GPTQ 128 x 2048 tokens; AWQ 128 x 512 = the first 512 tokens of the same samples**
  (standard AWQ / AutoAWQ defaults). recipe.json records max_seq_len; check_quant.py requires 512 for AWQ and
  the full 2048 for GPTQ. Cost (scaled from the 1.5B smoke run): AWQ fp32 ~0.6-1.1 h, GPTQ ~0.7-1 h per 7B
  checkpoint.
- Llama-3.1-8B quantization (scripts/quantize_llama.sh -> $QNF/checkpoints/llama3.1-8b/): same recipes; the SAME
  calibration sets as Qwen per seed, re-tokenized (make_calib.py --align_to: same C4 docs + text, windows start
  within 2 chars of Qwen's). Docs with < 2049 Llama tokens are substituted from the seed's shuffled order:
  120-122/128 docs identical to Qwen's per seed (2026-10-10). Shared body: scripts/quantize_model.sh.
- **5 calibration seeds {0..4}** for GPTQ and AWQ, both models (decided 2026-10-10). Calibration sets for all seeds
  are built in $QNF/calib/. quantize_{qwen,llama}.sh skip validated checkpoints, so re-running adds seeds 3-4.
- Pre-registered study: docs/preregistration.md, REGISTERED at commit 5013c30 (2026-10-10). Changing it or
  src/prereg_analysis.py after that is a deviation: record it in the pre-registration's deviations log (section 10).
  eval_quant_{qwen,llama}.sh (shared body eval_quant_model.sh) and prereg_decide.sh refuse to run before it is
  committed. Confirmatory analysis code: src/prereg_analysis.py (units per model, decide across models). It is
  frozen at the registration commit, and later changes go in the pre-registration's deviations log.
- **Amendment 2 (2026-10-22): EXPLORATORY arms**, reported separately, no confirmatory decisions.
  Arm G: GSM8K-500 generation (src/run_gen.py, explore_gen.py; scripts pilot_arm_g.sh -> arm_g.sh). It logs every
  generated token id; uses a fresh explicit GenerationConfig (never the checkpoint's: Qwen ships top_k=20, top_p=0.8,
  rep. penalty 1.05); fixed item order data/arm_g/gsm8k500_ids.json (sha-checked); fp16/sdpa/determinism flags.
  Arm T: post-hoc temperature scaling of the registered MCQ outputs (src/explore_temp_scaling.py, scripts/arm_t.sh,
  CPU only, after the registered evals); asserts predictions/flips unchanged. GPU scripts never run concurrently.
- Quantization must fail loudly (quantize_qwen.sh): src/check_quant.py on each checkpoint's own log
  (`$CKPT/logs/`) rejects any NaN/inf log line, any "Skipping smooth_layer", AWQ smoothed != resolved != 3 x
  layers, GPTQ modules != 7 x layers or a non-finite loss. Invalid checkpoints are moved to `*.FAILED_<ts>/`.
  Only checkpoints with validation.json count as done. Load test: src/loadtest_check.py compares each
  checkpoint with the base model on the same 20 items (acc, mean KL, flips) and fails if bit-identical to base.
- **Scoring modes (analyze.py): token-mean (loglik / continuation tokens) is the PRIMARY mode for calibration
  on all tasks; raw loglik is the robustness check**; length-normalized (acc_norm) = accuracy + flips only.
  Raw-loglik calibration on long, variable-length options mostly measures option length (hellaswag raw acc 0.62
  vs token-mean 0.80).
- Multiplicity: McNemar p-values are Holm-adjusted per task x scoring mode (`p_holm`, family = all pairs in one
  analyze.py report). Noise-floor reports are labeled DESCRIPTIVE (analyze.py --label default); confirmatory,
  pre-registered comparisons pass their own label. Bootstrap CIs are not multiplicity-adjusted.
- Out of memory: run_eval.py writes `FAILED_OOM.json` in the run dir and exits 3; common.sh logs FAILED_OOM and
  continues (skipped on resume unless RETRY_OOM=1); analyze.py lists it as FAILED_OOM.
- Local-disk data root: `/var/tmp/smv5809/qnf` (`HF_HOME` = `.../hf_home`, results = `.../results`).
  `/home` is NFS; `/tmp` is wiped at boot. `/var/tmp` persists, but only on that host (h3gauss's was lost, 2026-10-15).
- **Outputs are mirrored to NFS as each unit completes** (common.sh `sync_unit`): every calibration set, validated
  checkpoint (+ its quantization log), load test, eval cell, analysis report, `_prereg/units_*.json` and
  `prereg_decision/` is rsynced to `~/qnf_nfs/<hostname>/<same relative path>` and sha256-verified file by file
  (manifests in `_manifests/`, log in `_sync.log`). A failed sync is `!! SYNC FAILED` and fails the script.
  `results_backup/` in the repo = archive of the superseded h3gauss runs; not written any more.
- **Kernel caches are host-local, keyed by hostname**: `$QNF/kernel_cache/<host>/` via GPTQMODEL_TORCH_EXTENSIONS_DIR,
  GPTQMODEL_CACHE_DIR, TORCH_EXTENSIONS_DIR, TRITON_CACHE_DIR, TRITON_HOME (common.sh). Never use the NFS
  `~/.cache/gptqmodel` or `~/.triton` (h3gauss builds). CUDA toolkit for JIT kernels: 13.4 on h3godel, fixed.
- **Calibration hard stop**: quantize_model.sh verifies every calibration set against
  `scripts/calib_registered_sha256.tsv` (= preregistration 4.3) and exits 2 on any mismatch, before quantizing.
- Eval env: `uv` (`~/.local/bin/uv`). The venv lives on LOCAL disk, not in the repo (NFS makes lm-eval's
  task-YAML scan hang for minutes). Always export before any uv/python command:
      export UV_PROJECT_ENVIRONMENT=/var/tmp/smv5809/qnf/venv UV_CACHE_DIR=/var/tmp/smv5809/qnf/uv_cache \
             HF_HOME=/var/tmp/smv5809/qnf/hf_home
  then `uv run --frozen ...`.
  **Single eval stack:** the eval env also has gptqmodel 7.5.0 (GPTQ inference kernels) and compressed-tensors
  0.19.0 (llm-compressor checkpoints), so fp and quantized models are evaluated with the same torch/transformers.
  gptqmodel pins numpy==2.2.6 (verified bit-identical to the numpy 2.4.6 stack on 20 items; 7B recheck:
  scripts/recheck_baseline.sh).
  Quantization tools (llmcompressor, gptqmodel quantization) run in a SEPARATE env that only PRODUCES checkpoints:
      cd envs/quant && export UV_PROJECT_ENVIRONMENT=/var/tmp/smv5809/qnf/venv-quant \
             UV_CACHE_DIR=/var/tmp/smv5809/qnf/uv_cache HF_HOME=/var/tmp/smv5809/qnf/hf_home
  then `uv run --frozen ...` (pins in `envs/quant/pyproject.toml` + `envs/quant/uv.lock`; torch 2.14.0 /
  transformers 5.17.0 there, because llmcompressor caps them). GPTQModel JIT-compiles its CUDA kernels on first use:
  needs `CUDA_HOME=/usr/local/cuda` (nvcc 13.2) and `TORCH_CUDA_ARCH_LIST=7.5`.

## Commands

    uv run --frozen python src/run_eval.py --model Qwen/Qwen2.5-1.5B-Instruct --method fp \
        --batch_size 1 --dtype float16 --attn_impl sdpa --tasks arc_easy --run_id 1
    uv run --frozen python src/check_identical.py RUN_DIR [RUN_DIR ...]
    uv run --frozen python src/analyze.py RUN_DIR [RUN_DIR ...] --out DIR    # CPU only; ~1 min for 5 runs
    uv run --frozen python -m unittest discover -s tests
