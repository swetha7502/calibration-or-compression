#!/bin/bash
# Does eager attention survive fp16 for Llama? (Qwen2.5-7B + fp16 + eager overflows on this GPU.)
#   Llama-3.1-8B-Instruct, arc_easy, fp16, bs16: sdpa vs eager, 1 run each.
#   Then: NaN/inf summary, check_identical (sdpa vs eager), analyze.py (eager listed as FAILED_CONFIG if > 1% non-finite).
#
# Needs: HF access to the gated meta-llama repo (accept the license on huggingface.co, then
#        `HF_HOME=/var/tmp/smv5809/qnf/hf_home hf auth login`). The script stops at the prefetch otherwise.
# Launch:   tmux new -d -s llama 'cd ~/projects/quant-noise-floor && scripts/check_llama_eager.sh'
# Runtime:  ~5 min (2 runs x ~2 min at bs16, like Qwen2.5-7B) + ~1 min analysis.
#           First launch also downloads ~16 GB of weights (~5-15 min).
# Resume:   re-run the same command; finished configs are skipped.
# Output:   logs/check_llama_eager_<timestamp>.log; results/_checks/check_llama_eager/; results/_analysis/check_llama_eager/

source "$(dirname "$0")/common.sh"

MODEL=meta-llama/Llama-3.1-8B-Instruct
METHOD=fp
DTYPE=float16
TASKS=arc_easy
BS=16

prefetch_model $MODEL

run_config $MODEL $METHOD $BS $DTYPE sdpa $TASKS 1
run_config $MODEL $METHOD $BS $DTYPE eager $TASKS 1
SDPA=$(run_dir $MODEL $METHOD $BS fp16 sdpa 1)
EAGER=$(run_dir $MODEL $METHOD $BS fp16 eager 1)

summarize_runs "$SDPA" "$EAGER"
run_check sdpa_vs_eager "$SDPA" "$EAGER"

ANA="$QNF_RESULTS/_analysis/$SCRIPT_NAME${LIMIT:+_limit$LIMIT}"
echo "== analyze -> $ANA"
"$UV" run --frozen python src/analyze.py "$SDPA" "$EAGER" --task $TASKS --out "$ANA" \
  || echo "!! analyze.py failed"

backup_results
finish
