#!/bin/bash
# Quantize Llama-3.1-8B-Instruct with the SAME recipes as Qwen2.5-7B (src/quantize.py), seeds {0,1,2,3,4}:
#   GPTQ W4 g128 sym desc_act=False, 128 x 2048 tokens, fp16 + sdpa calibration, RTN fallback disabled (GPTQModel);
#   AWQ W4A16_ASYM g128, 128 x 512 tokens (first 512 of each sample), fp32 + eager calibration (llm-compressor).
#   Calibration: the SAME sets as Qwen per seed -- same C4 documents and text, re-tokenized for Llama
#   (src/make_calib.py --align_to the Qwen set; built 2026-10-10 in $QNF/calib/c4_llama3.1-8b_n128_l2048_s{seed}.json;
#   seeds 3-4 added 2026-10-10 for the 5-seed design -- existing validated checkpoints are skipped, so a re-run
#   only adds seeds 3-4).
#   A Qwen document with < 2049 Llama tokens is replaced by the next document of the seed's shuffled order
#   (logged per sample as "substituted_for").
#   Each checkpoint: src/check_quant.py (fail loudly: NaN/inf, skipped smoothings, AWQ 3 x 32 = 96 smoothed,
#   GPTQ 7 x 32 = 224 modules, all tokens per module, no fallback) and a 20-item load test vs the base model
#   in the eval env (GPTQ kernel triton). Invalid checkpoints -> *.FAILED_<ts>/.
#   Checkpoints: $QNF/checkpoints/llama3.1-8b/{gptq,awq}_s{seed}/ (+ recipe.json, validation.json, logs/).
#
# Launch:   tmux new -d -s qllama 'cd ~/projects/quant-noise-floor && scripts/quantize_llama.sh'
# Runtime:  ~5-5.5 h for all 5 seeds (~2-2.2 h when seeds 0-2 already exist), scaled from the Qwen2.5-7B run
#           (2026-10-09: GPTQ 16.8 min, AWQ 42.4 min per checkpoint).
#           Llama-3.1-8B has ~1.07x Qwen's quantized-layer parameters (32 layers x 4096 hidden vs 28 x 3584):
#           GPTQ ~16-20 min, AWQ ~45 min, per seed; + load tests ~1 min each.
# Resume:   re-run the same command; validated checkpoints and finished load tests are skipped.
# Output:   logs/quantize_llama_<timestamp>.log
# Body:     scripts/quantize_model.sh (shared with quantize_qwen.sh).

source "$(dirname "$0")/common.sh"

MODEL=meta-llama/Llama-3.1-8B-Instruct; N_SAMPLES=128; SEQLEN=2048; SEEDS=(0 1 2 3 4)
CKPT="$QNF/checkpoints/llama3.1-8b"; CALIB="$QNF/calib"; LABEL_PREFIX=llama3.1-8b
CALIB_ALIGN_TO="$QNF/calib/c4_qwen2.5-7b_n128_l2048_s{seed}.json"
CALIB_ALIGN_TOKENIZER=Qwen/Qwen2.5-7B-Instruct      # builds a missing Qwen reference set (verified like any other)
source "$(dirname "$0")/quantize_model.sh"
