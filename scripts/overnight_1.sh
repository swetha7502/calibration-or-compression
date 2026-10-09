#!/bin/bash
# Overnight batch 1: runs these in sequence; a failing step is logged and the next step still runs.
#   a) scripts/recheck_baseline.sh   Qwen2.5-7B bs16 sdpa arc_easy on the new eval stack vs old run1 (~2 min)
#   b) scripts/check_llama_eager.sh  Llama-3.1-8B fp16 bs16 sdpa vs eager (~5 min; needs `hf auth login`
#                                    with Llama access; first launch downloads ~16 GB, ~5-15 min)
#   c+d) scripts/tasks5_7b.sh        Qwen2.5-7B fp16 sdpa, bs {32,16,4,1} x {arc_easy, boolq, piqa, openbookqa,
#                                    hellaswag}, one run per cell, OOM -> FAILED_OOM; then analyze.py per task
#                                    (~1.5-2.5 h + ~10 min analysis)
# Each step also writes its own log (logs/<step>_<timestamp>.log); this log collects everything.
#
# Launch:   tmux new -d -s overnight 'cd ~/projects/quant-noise-floor && scripts/overnight_1.sh'
# Runtime:  ~2-3 h total (estimate; step c dominates), + ~5-15 min if the Llama weights are not downloaded yet.
# Resume:   re-run the same command; every step skips work that is already finished.
# Send back: logs/overnight_1_<timestamp>.log

source "$(dirname "$0")/common.sh"

STEPS=(recheck_baseline check_llama_eager tasks5_7b)
declare -A STATUS
for step in "${STEPS[@]}"; do
  echo
  echo "==================== step $step  $(date '+%F %T')"
  t0=$SECONDS
  if bash "$REPO/scripts/$step.sh"; then STATUS[$step]="OK"; else STATUS[$step]="FAILED (exit $?)"; fi
  STATUS[$step]+="  $(( (SECONDS - t0) / 60 )) min"
  echo "==================== step $step: ${STATUS[$step]}"
done

echo
echo "== overnight_1 summary"
for step in "${STEPS[@]}"; do echo "   $step: ${STATUS[$step]}"; done
N_FAILED=0; for step in "${STEPS[@]}"; do [[ ${STATUS[$step]} == OK* ]] || N_FAILED=$((N_FAILED + 1)); done
finish
