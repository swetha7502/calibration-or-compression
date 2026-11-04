#!/bin/bash
# POST-HOC CALIBRATION CORRECTION (formerly arm T; amendment 2, EXPLORATORY, post hoc): temperature scaling of the registered MCQ outputs -- NO new GPU runs.
# Needs the registered evaluations to have finished (results/eval_quant*/ and the base grids). CPU only.
# Per model: src/explore_temp_scaling.py over exactly the registered run set (prereg_analysis.load_task).
#
# Launch:   scripts/arm_t.sh        (after scripts/full_study_h3godel.sh has completed)
# Runtime:  ~10-30 min CPU (B = 2000 bootstrap replicates per dECE; hellaswag dominates).
# Output:   results/posthoc_calibration_correction/posthoc_calibration_correction_{qwen,llama}.{md,json} (+ NFS mirror); logs/arm_t_<timestamp>.log

source "$(dirname "$0")/common.sh"
OUT="$QNF/results/posthoc_calibration_correction"
run_family() {  # FAMILY BASE_ROOT BASE_LABEL BASE_ATTNS EVAL PREFIX
  [[ -d $5 ]] || { echo "!! $1: registered eval results $5 missing (run the registered pipeline first)"; N_FAILED=$((N_FAILED + 1)); return; }
  "$UV" run --frozen python src/explore_temp_scaling.py --family $1 --base_root "$2" --base_label $3 --base_attns $4 \
    --eval_root "$5" --prefix $6 --out "$OUT" || { echo "!! explore_temp_scaling failed: $1"; N_FAILED=$((N_FAILED + 1)); }
}
run_family qwen "$QNF/results/overnight_1" Qwen__Qwen2.5-7B-Instruct sdpa "$QNF/results/eval_quant" qwen2.5-7b
run_family llama "$QNF/results/overnight_2" meta-llama__Llama-3.1-8B-Instruct sdpa,eager "$QNF/results/eval_quant_llama" llama3.1-8b
[[ -d $OUT ]] && sync_unit "$OUT"
finish
