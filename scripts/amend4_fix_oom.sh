#!/bin/bash
# AMENDMENT 4 deviation (docs/amendment4_deviations.md): re-run AWQ / F5 / hellaswag with expandable_segments after an equivalence check.
# Launch:   tmux new -d -s amend4 'cd ~/projects/quant-noise-floor && scripts/amend4_fix_oom.sh'
# Runtime:  ~1 h
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/amend4_env.sh
LOG="logs/amend4_fixoom_$(date +%Y%m%d_%H%M%S).log"; exec > >(tee -a "$LOG") 2>&1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=$QNF/results; Q=Qwen__Qwen2.5-7B-Instruct; E=$A4/_expandable_check; ok=1
echo "== equivalence check with $PYTORCH_CUDA_ALLOC_CONF $(date '+%F %T')"
$PY src/run_eval.py $(model_args base) --batch_size 16 --dtype float16 --attn_impl sdpa --tasks arc_easy --run_id 1 --results_root $E/arc_easy > /dev/null 2>&1
$PY src/check_identical.py $R/overnight_1/arc_easy/$Q/fp/bs16_fp16_sdpa/run1 $E/arc_easy/$Q/fp/bs16_fp16_sdpa/run1 | tail -1 | tee /dev/stderr | grep -q True || ok=0
$PY src/run_eval.py $(model_args awq) --batch_size 16 --dtype float16 --attn_impl sdpa --tasks openbookqa --run_id 1 --results_root $E/openbookqa > /dev/null 2>&1
$PY src/check_identical.py $R/eval_quant/openbookqa/qwen2.5-7b-awq_s0/prequant/bs16_fp16_sdpa/run1 $E/openbookqa/qwen2.5-7b-awq_s0/prequant/bs16_fp16_sdpa/run1 | tail -1 | tee /dev/stderr | grep -q True || ok=0
if [[ $ok != 1 ]]; then echo "!! expandable_segments changes outputs: cell left missing"; exit 1; fi
D=$A4/f5/hellaswag/qwen2.5-7b-awq_s0/prequant/bs16_fp16_sdpa/run1
mv "$D/FAILED_OOM.json" "$A4/_failed_oom_awq_f5_hellaswag_bs16.json"
echo "-- START awq f5 hellaswag bs16 (expandable_segments) $(date +%T)"
$PY scripts/amend4_run_eval.py $(model_args awq) --batch_size 16 --task hellaswag --condition f5 --results_root $A4/f5/hellaswag --overwrite 2>&1 | grep -E '^\{"run_dir|Error|OutOfMemory' | cut -c1-250
[[ -f $D/metadata.json ]] && echo "-- DONE awq f5 hellaswag" || echo "!! FAILED again: cell stays missing"
rsync -a "$A4/" results_backup/amend4/ && echo "== backup updated"
