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

# Cells are run by the step scripts (child processes), so this script's own counters stay 0; each step writes
# its counts to STEP_COUNTS_FILE (common.sh:finish) and they are summed here.
STEPS=(recheck_baseline check_llama_eager tasks5_7b)
declare -A STATUS
N_STEPS_FAILED=0
for step in "${STEPS[@]}"; do
  echo
  echo "==================== step $step  $(date '+%F %T')"
  t0=$SECONDS
  export STEP_COUNTS_FILE; STEP_COUNTS_FILE=$(mktemp)
  if bash "$REPO/scripts/$step.sh"; then STATUS[$step]="OK"; else STATUS[$step]="FAILED (exit $?)"; N_STEPS_FAILED=$((N_STEPS_FAILED + 1)); fi
  read -r d s o f < "$STEP_COUNTS_FILE" || { d=0; s=0; o=0; f=0; STATUS[$step]+=" (no counts: step died before finish)"; }
  rm -f "$STEP_COUNTS_FILE"
  N_DONE=$((N_DONE + d)); N_SKIPPED=$((N_SKIPPED + s)); N_OOM=$((N_OOM + o)); N_FAILED=$((N_FAILED + f))
  STATUS[$step]+="  $(( (SECONDS - t0) / 60 )) min  cells: done=$d skipped=$s failed_oom=$o failed=$f"
  echo "==================== step $step: ${STATUS[$step]}"
done
unset STEP_COUNTS_FILE

echo
echo "== overnight_1 summary"
for step in "${STEPS[@]}"; do echo "   $step: ${STATUS[$step]}"; done
echo "== steps failed: $N_STEPS_FAILED of ${#STEPS[@]}; cell totals below"
finish
[[ $N_STEPS_FAILED -eq 0 ]]
