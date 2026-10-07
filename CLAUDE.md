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

## Machine / paths (current dev box)

- GPU: Quadro RTX 6000 (Turing, sm_75). **Pre-Ampere: no native bf16, no flash SDPA.**
  All results from this machine are DEV-ONLY (`metadata.json` has `dev_only: true` + GPU name).
  Default dtype is fp16 here; do not run bf16 on this box.
- Local-disk data root: `/var/tmp/smv5809/qnf` (`HF_HOME` = `.../hf_home`, results = `.../results`).
  `/home` is NFS; `/tmp` is wiped at boot. `/var/tmp` persists.
- Eval env: `uv` (`~/.local/bin/uv`). The venv lives on LOCAL disk, not in the repo (NFS makes lm-eval's
  task-YAML scan hang for minutes). Always export before any uv/python command:
      export UV_PROJECT_ENVIRONMENT=/var/tmp/smv5809/qnf/venv UV_CACHE_DIR=/var/tmp/smv5809/qnf/uv_cache \
             HF_HOME=/var/tmp/smv5809/qnf/hf_home
  then `uv run --frozen ...`.
  Quantization tools (gptqmodel, llmcompressor) get their own separate env later — don't add them here.

## Commands

    uv run --frozen python src/run_eval.py --model Qwen/Qwen2.5-1.5B-Instruct --method fp \
        --batch_size 1 --dtype float16 --attn_impl sdpa --tasks arc_easy --run_id 1
    uv run --frozen python src/check_identical.py RUN_DIR [RUN_DIR ...]
