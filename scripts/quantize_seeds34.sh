#!/bin/bash
# Add calibration seeds 3-4 (5-seed design, docs/preregistration.md): runs in sequence, continuing if one fails,
#   a) scripts/quantize_llama.sh   Llama-3.1-8B GPTQ + AWQ; validated seeds 0-2 are skipped -> seeds 3-4  (~2.2 h)
#   b) scripts/quantize_qwen.sh    Qwen2.5-7B   GPTQ + AWQ; validated seeds 0-2 are skipped -> seeds 3-4  (~2 h)
# Each new checkpoint is validated (check_quant.py) and load-tested vs the base model (20 items), as before.
# Calibration sets for seeds 3-4 already exist in $QNF/calib/ (built 2026-10-10).
# Refuses to start while another quantization/eval job is running (one GPU).
#
# Launch:   tmux new -d -s seeds34 'cd ~/projects/quant-noise-floor && scripts/quantize_seeds34.sh'
# Runtime:  ~4-4.5 h (measured per checkpoint on Qwen: GPTQ ~17 min, AWQ ~42 min; Llama ~1.07x).
# Resume:   re-run the same command; validated checkpoints are skipped.
# Send back: logs/quantize_seeds34_<timestamp>.log

if pgrep -f "scripts/(quantize_llama|quantize_qwen|eval_quant_(qwen|llama))\.sh|src/quantize\.py|src/run_eval\.py" > /dev/null; then
  echo "!! another quantization/eval job is running (GPU busy); launch this after it finishes"; exit 2
fi
source "$(dirname "$0")/common.sh"

# Cells are counted by the step scripts (child processes); common.sh:finish writes them to STEP_COUNTS_FILE.
STEPS=(quantize_llama quantize_qwen)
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
  STATUS[$step]+="  $(( (SECONDS - t0) / 60 )) min  checkpoints: new=$d skipped=$s failed=$f"
  echo "==================== step $step: ${STATUS[$step]}"
done
unset STEP_COUNTS_FILE

echo
echo "== quantize_seeds34 summary"
for step in "${STEPS[@]}"; do echo "   $step: ${STATUS[$step]}"; done
echo "== steps failed: $N_STEPS_FAILED of ${#STEPS[@]}"
finish
[[ $N_STEPS_FAILED -eq 0 ]]
