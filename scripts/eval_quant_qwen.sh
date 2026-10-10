#!/bin/bash
# Evaluate the quantized Qwen2.5-7B-Instruct models against the fp16 base (docs/preregistration.md). DO NOT RUN
# before the pre-registration is committed: the script refuses to start unless docs/preregistration.md is committed
# (its commit hash goes into the log and every report).
#
# Runs (fp16, sdpa, 5 tasks, zero-shot; boolq only at bs {4,1}: bs >= 16 runs out of memory on 7B):
#   A) gptq_s0 (triton), awq_s0, bnb4      bs {32,16,4,1} (boolq {4,1})   -> primary cell + own batch-size floor
#   B) gptq_s1..s4, awq_s1..s4              bs16 (boolq bs4)               -> seed-mean effect (H1-H3), recipe noise (H4)
#   C) gptq_s0 with the exllamav2 kernel    bs16 (boolq bs4), 3 repeats    -> E2
#   GPTQ kernel = triton except C. AWQ runs as dense fp16 on dequantized weights (transformers).
# Base (fp16): the overnight_1 runs (same stack); RERUN_BASE=1 re-runs them into this script's results root.
# Afterwards: descriptive analyze.py reports (matched cells, seeds, kernel) + src/prereg_analysis.py units
#   -> results/eval_quant/_prereg/units_qwen.json. The cross-model decision step: scripts/prereg_decide.sh.
#
# Launch:   tmux new -d -s evalq 'cd ~/projects/quant-noise-floor && scripts/eval_quant_qwen.sh'
# Runtime:  ~12-15 h (estimate; quantized 7B throughput not measured). Base fp16 grid = 102 min (overnight_1);
#           assumed 1.2-1.6x base for GPTQ-triton and bnb4, 1.0x for AWQ (dense fp16).
#           A) ~5.8-7.1 h   B) 8 models x the bs16 cell (base 18.5 min): ~2.7-3.2 h   C) ~1-1.3 h
#           model loads (109 cells x 10-30 s) ~0.3-0.9 h; analyze.py reports ~0.7 h; prereg units ~0.6 h (B=10000;
#           measured 100 s at B=500 on base data).
# Resume:   re-run the same command; finished cells and FAILED_OOM cells are skipped.
# Output:   logs/eval_quant_qwen_<timestamp>.log; send back that log.
# Body:     scripts/eval_quant_model.sh (shared with eval_quant_llama.sh).

source "$(dirname "$0")/common.sh"

FAMILY=qwen
BASE_MODEL=Qwen/Qwen2.5-7B-Instruct; BASE_LABEL=Qwen__Qwen2.5-7B-Instruct
BASE_ROOT=$QNF/results/overnight_1; BASE_ATTNS=sdpa
CK=$QNF/checkpoints; PREFIX=qwen2.5-7b; EVAL=$QNF/results/eval_quant
EXLLAMA=1
source "$(dirname "$0")/eval_quant_model.sh"
