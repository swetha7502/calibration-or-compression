#!/bin/bash
# AMENDMENT 3 (EXPLORATORY, docs/amendment_3.md), GPU part. Qwen2.5-7B-Instruct, fp16, sdpa, bs16 (boolq bs4), no chat template.
# Order: code-path check; N2 alternative template (4 models); N4 weight noise; N1 sets A and B (4 models). Failed cells are logged, skipped.
#
# Launch:   via scripts/amendment3_queue.sh (from the frozen worktree)
# Runtime:  ~11.4 GPU-h estimated (~14 h with margin)
# Output:   $QNF/results/amendment_3/{cond}/{task}/{label}/{method}/bs{B}_fp16_sdpa/run1 (+ NFS mirror)

source "$(dirname "$0")/common.sh"
A3=$QNF/results/amendment_3
CK=$QNF/checkpoints
BASE=Qwen/Qwen2.5-7B-Instruct
TASK_LIST=(openbookqa piqa arc_easy boolq hellaswag)
bs_for() { [[ $1 == boolq ]] && echo 4 || echo 16; }

if pgrep -f "src/(quantize|run_eval|run_gen)\.py" > /dev/null; then echo "!! another GPU job is running"; exit 2; fi
git diff --quiet 5013c30 -- docs/preregistration.md src/prereg_analysis.py || { echo "!! registered files changed"; exit 2; }

# cond_cell COND TASK MODEL_KEY [extra run_eval args]
cond_cell() {
  local cond=$1 t=$2 key=$3; shift 3
  export QNF_RESULTS="$A3/$cond/$t" EVAL_EXTRA="$*"
  local b; b=$(bs_for "$t")
  case $key in
    base) run_config $BASE fp "$b" float16 sdpa "$t" 1 ;;
    bnb4) run_config $BASE bnb4 "$b" float16 sdpa "$t" 1 ;;
    gptq) run_config "$CK/gptq_s0" prequant "$b" float16 sdpa "$t" 1 triton qwen2.5-7b-gptq_s0 ;;
    awq)  run_config "$CK/awq_s0" prequant "$b" float16 sdpa "$t" 1 "" qwen2.5-7b-awq_s0 ;;
  esac
  export EVAL_EXTRA=""
}

echo "== code-path check: modified run_eval.py must reproduce registered cells bit for bit"
cond_cell ref_repro arc_easy base
for m in base gptq awq bnb4; do cond_cell ref_repro openbookqa $m; done
R=$QNF/results; Q=Qwen__Qwen2.5-7B-Instruct; P=fp/bs16_fp16_sdpa/run1
export QNF_RESULTS=$A3
run_check repro_base_arc $R/overnight_1/arc_easy/$Q/$P $A3/ref_repro/arc_easy/$Q/$P
run_check repro_base_obqa $R/overnight_1/openbookqa/$Q/$P $A3/ref_repro/openbookqa/$Q/$P
run_check repro_gptq_obqa $R/eval_quant/openbookqa/qwen2.5-7b-gptq_s0/prequant_triton/bs16_fp16_sdpa/run1 $A3/ref_repro/openbookqa/qwen2.5-7b-gptq_s0/prequant_triton/bs16_fp16_sdpa/run1
run_check repro_awq_obqa $R/eval_quant/openbookqa/qwen2.5-7b-awq_s0/prequant/bs16_fp16_sdpa/run1 $A3/ref_repro/openbookqa/qwen2.5-7b-awq_s0/prequant/bs16_fp16_sdpa/run1
run_check repro_bnb4_obqa $R/eval_quant/openbookqa/$Q/bnb4/bs16_fp16_sdpa/run1 $A3/ref_repro/openbookqa/$Q/bnb4/bs16_fp16_sdpa/run1

for m in base gptq awq bnb4; do for t in "${TASK_LIST[@]}"; do cond_cell n2_alt "$t" $m --condition n2_alt; done; done
for c in n4_s5e-4 n4_s1e-4; do for t in "${TASK_LIST[@]}"; do cond_cell "$c" "$t" base --weight_noise "$c"; done; done
for m in base gptq awq bnb4; do for s in n1_a n1_b; do for t in "${TASK_LIST[@]}"; do cond_cell "$s" "$t" $m --condition "$s"; done; done; done

export QNF_RESULTS="$QNF/results"
sync_unit "$A3"
finish
