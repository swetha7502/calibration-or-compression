#!/bin/bash
# Overnight batch 2: runs these in sequence; a failing step is logged and the next step still runs.
#   a) scripts/llama_grid.sh     Llama-3.1-8B-Instruct fp16, bs {32,16,4,1} x attn {sdpa,eager} x 5 tasks,
#                                OOM-tolerant, then analyze.py per task                                 (~4 h)
#   b) scripts/quantize_qwen.sh  Qwen2.5-7B GPTQ (128 x 2048) + AWQ W4A16_ASYM (128 x 512) x calibration seeds
#                                {0,1,2} (quant env), each validated (check_quant.py) and load-tested vs the
#                                base model on 20 items (GPTQ: triton kernel)                          (~4-6.5 h)
# Each step also writes its own log (logs/<step>_<timestamp>.log); this log collects everything.
# Recommended before the first launch: SMOKE=1 scripts/quantize_qwen.sh  (~5-10 min, 1.5B model, tiny calibration)
#
# Launch:   tmux new -d -s overnight2 'cd ~/projects/quant-noise-floor && scripts/overnight_2.sh'
# Runtime:  ~8-10.5 h total (Llama grid ~4 h, done first; quantization ~4-6.5 h, scaled from the smoke run).
#           Every step resumes, so it can be stopped and re-launched at any point.
# Resume:   re-run the same command; every step skips work that is already finished.
# Send back: logs/overnight_2_<timestamp>.log

source "$(dirname "$0")/common.sh"

# Cells are run by the step scripts (child processes), so this script's own counters stay 0; each step writes
# its counts to STEP_COUNTS_FILE (common.sh:finish) and they are summed here.
STEPS=(llama_grid quantize_qwen)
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
echo "== overnight_2 summary"
for step in "${STEPS[@]}"; do echo "   $step: ${STATUS[$step]}"; done
echo "== steps failed: $N_STEPS_FAILED of ${#STEPS[@]}; cell totals below"
finish
[[ $N_STEPS_FAILED -eq 0 ]]
