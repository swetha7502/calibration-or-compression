#!/bin/bash
# Evaluate the quantized Llama-3.1-8B-Instruct models against the fp16 base (docs/preregistration.md). DO NOT RUN
# before the pre-registration is committed (the script refuses to start otherwise), nor before
# scripts/quantize_llama.sh has produced and validated all 10 checkpoints (seeds 0-4).
#
# Runs (fp16, sdpa, 5 tasks, zero-shot; boolq only at bs {4,1}: bs >= 16 runs out of memory on 8B):
#   A) gptq_s0 (triton), awq_s0, bnb4      bs {32,16,4,1} (boolq {4,1})
#   B) gptq_s1..s4, awq_s1..s4              bs16 (boolq bs4)
#   (no ExLlamaV2 block: E2 is Qwen-only)
# Base (fp16): the overnight_2 sdpa runs; the eager runs also enter the numeric floor (base_attns sdpa,eager).
# Afterwards: descriptive analyze.py reports + src/prereg_analysis.py units -> results/eval_quant_llama/_prereg/units_llama.json.
#
# Launch:   tmux new -d -s evall 'cd ~/projects/quant-noise-floor && scripts/eval_quant_llama.sh'
# Runtime:  ~11-13.5 h (estimate). Base fp16 sdpa grid ~112 min (half of overnight_2's 232 min); assumed 1.2-1.6x
#           for GPTQ-triton and bnb4, 1.0x for AWQ.  A) ~6.4-7.8 h  B) ~3-3.5 h  loads ~0.3-0.8 h
#           analyze.py reports ~0.6 h; prereg units ~0.6 h (B=10000).
# Resume:   re-run the same command; finished cells and FAILED_OOM cells are skipped.
# Output:   logs/eval_quant_llama_<timestamp>.log; send back that log.
# Body:     scripts/eval_quant_model.sh (shared with eval_quant_qwen.sh).

source "$(dirname "$0")/common.sh"

FAMILY=llama
BASE_MODEL=meta-llama/Llama-3.1-8B-Instruct; BASE_LABEL=meta-llama__Llama-3.1-8B-Instruct
BASE_ROOT=$QNF/results/overnight_2; BASE_ATTNS=sdpa,eager
CK=$QNF/checkpoints/llama3.1-8b; PREFIX=llama3.1-8b; EVAL=$QNF/results/eval_quant_llama
source "$(dirname "$0")/eval_quant_model.sh"
