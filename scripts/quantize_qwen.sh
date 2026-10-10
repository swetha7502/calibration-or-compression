#!/bin/bash
# Quantize Qwen2.5-7B-Instruct: GPTQ W4 g128 sym (GPTQModel) and AWQ W4A16_ASYM g128 (llm-compressor),
#   3 calibration seeds each.
#   Calibration: 128 x 2048-token C4 samples per seed {0,1,2} (src/make_calib.py; sample IDs logged in the JSON).
#   GPTQ uses the full 128 x 2048; AWQ the first 512 tokens of the same samples (128 x 512, standard AWQ). Quantization runs in the QUANT env (envs/quant).
#   Checkpoints: $QNF/checkpoints/{gptq,awq}_s{seed}/ with recipe.json (recipe, seed, calibration sha + sample IDs,
#   library versions, GPU, wall-clock), written last = checkpoint complete.
#   After each checkpoint: a 20-item arc_easy load test in the EVAL env (GPTQ with --gptq_kernel triton),
#   PASS = loads, expected kernel classes, 0 non-finite logliks. Results in $QNF/results/_loadtests/.
#   A failing seed/method is logged and the next one still runs.
#
# Smoke test first (~5-10 min): Qwen2.5-1.5B-Instruct, 8 x 512-token samples, 1 seed, separate dirs
#           (checkpoints_smoke/, calib_smoke/):
#           SMOKE=1 scripts/quantize_qwen.sh
# Launch:   normally via scripts/overnight_2.sh; alone:
#           tmux new -d -s quant 'cd ~/projects/quant-noise-floor && scripts/quantize_qwen.sh'
# Runtime:  ~4-6.5 h (scaled from the 1.5B smoke run, 2026-10-09; 7B layers ~5x the 1.5B ones):
#           AWQ  ~0.6-1.1 h per checkpoint: 128 x 512 = 16x the smoke tokens (fp32 grid search, ~2.2e16 FLOP;
#                smoke: 49 s of smoothing at ~5.7 TFLOP/s fp32), x3.
#           GPTQ ~0.7-1 h per checkpoint (128 x 2048: fp16 forwards ~4.4 s x 320 + per-module solve ~10-13x smoke), x3.
#           Load tests ~1 min each.
#           Each checkpoint's log: $QNF/checkpoints/logs/{method}_s{seed}.log; invalid ones -> *.FAILED_<ts>/.
# Resume:   re-run the same command; validated checkpoints (validation.json) and finished load tests are skipped.
# Body:     scripts/quantize_model.sh (shared with quantize_llama.sh).
# Output:   logs/quantize_qwen_<timestamp>.log

source "$(dirname "$0")/common.sh"

if [[ -n "${SMOKE:-}" ]]; then
  MODEL=Qwen/Qwen2.5-1.5B-Instruct; N_SAMPLES=8; SEQLEN=512; SEEDS=(0)
  CKPT="$QNF/checkpoints_smoke"; CALIB="$QNF/calib_smoke"; LABEL_PREFIX=qwen2.5-1.5b-smoke
else
  MODEL=Qwen/Qwen2.5-7B-Instruct; N_SAMPLES=128; SEQLEN=2048; SEEDS=(0 1 2)
  CKPT="$QNF/checkpoints"; CALIB="$QNF/calib"; LABEL_PREFIX=qwen2.5-7b
fi
source "$(dirname "$0")/quantize_model.sh"
