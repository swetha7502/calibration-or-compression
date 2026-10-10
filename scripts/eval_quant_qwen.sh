#!/bin/bash
# Evaluate the quantized Qwen2.5-7B-Instruct models against the fp16 base. DO NOT RUN before the pre-registration
# is committed: the script refuses to start unless docs/preregistration.md exists and is committed (its commit
# hash is logged), so the analysis plan is fixed before any quantized result exists.
#
# Runs (fp16 compute, sdpa, 5 tasks; boolq only at bs {4,1}: bs >= 16 runs out of memory on 7B):
#   A) gptq_s0 (triton), awq_s0, bnb4      bs {32,16,4,1} x arc_easy/piqa/openbookqa/hellaswag + boolq bs {4,1}
#   B) gptq_s1, gptq_s2, awq_s1, awq_s2     bs16 (boolq bs4)
#   C) gptq_s0 with the exllamav2 kernel    bs16 (boolq bs4), 3 repeats (non-deterministic kernel)
#   GPTQ kernel = triton everywhere except C. AWQ runs as dense fp16 on dequantized weights (transformers).
# Base (fp16, unquantized): reuses the overnight_1 runs (results/overnight_1/{task}/Qwen__Qwen2.5-7B-Instruct/,
#   same configs; the current eval stack reproduced them bit-for-bit, recheck_baseline 2026-10-08).
#   RERUN_BASE=1 re-runs the base grid on the current stack into this script's results root instead (+~1.7 h).
# Analyses per task (analyze.py; token-mean primary, raw robustness, Holm-adjusted McNemar per task x mode):
#   matched_bs{B}  base vs gptq_s0 / awq_s0 / bnb4 on the same batch-size cell      (--pairs ref)
#   seeds_bs16     base, gptq_s0..2, awq_s0..2 at bs16 (boolq bs4): base vs each seed + seed-to-seed spread (all pairs)
#   kernel_bs16    base, gptq_s0 triton, gptq_s0 exllamav2 x3: kernel effect + ExLlamaV2 within-config spread
# Results: results/eval_quant/{task}/{label}/{method}/bs{B}_fp16_sdpa/run{k}/; analyses in results/eval_quant/_analysis/.
#
# Launch:   tmux new -d -s evalq 'cd ~/projects/quant-noise-floor && scripts/eval_quant_qwen.sh'
# Runtime:  ~10-12 h (estimate). Base fp16 grid on 7B = 102 min (overnight_1). Quantized speed at 7B is not measured:
#           assumed 1.2-1.6x base for GPTQ-triton and bnb4, 1.0x for AWQ (dense fp16); 1.5B 20-item runs gave
#           1.0-1.7x but are overhead-dominated.  A) ~6-7.5 h  B) ~1.4-1.6 h  C) ~1-1.3 h  model loads ~0.3-0.6 h
#           analyses ~0.5-0.8 h.  bs1 hellaswag dominates (34 min per model on base).
# Resume:   re-run the same command; finished cells and FAILED_OOM cells are skipped.
# Output:   logs/eval_quant_qwen_<timestamp>.log; send back that log.

source "$(dirname "$0")/common.sh"

PREREG=docs/preregistration.md
if [[ ! -f $PREREG ]] || ! git ls-files --error-unmatch $PREREG > /dev/null 2>&1 || ! git diff --quiet HEAD -- $PREREG; then
  echo "!! $PREREG missing, uncommitted or modified: commit the pre-registration before running this script."
  exit 2
fi
echo "== pre-registration: $PREREG at commit $(git log -1 --format=%h -- $PREREG) ($(git log -1 --format=%cI -- $PREREG))"

BASE_MODEL=Qwen/Qwen2.5-7B-Instruct
CK=$QNF/checkpoints
TASK_LIST=(arc_easy boolq piqa openbookqa hellaswag)
GRID_BS=(32 16 4 1)
BASE_ROOT=$QNF/results/overnight_1
EVAL=$QNF/results/eval_quant${LIMIT:+_limit$LIMIT}
for s in 0 1 2; do for m in gptq awq; do
  [[ -f $CK/${m}_s$s/validation.json ]] || { echo "!! $CK/${m}_s$s is not a validated checkpoint"; exit 2; }
done; done

batches_for() {  # task, list of batch sizes -> the ones that fit (boolq: bs <= 4 on 7B)
  local t=$1; shift
  for b in "$@"; do [[ $t == boolq && $b -gt 4 ]] || echo $b; done
}
bs16_for() { [[ $1 == boolq ]] && echo 4 || echo 16; }

# cell TASK METHOD BS RUN [KERNEL] [LABEL] [MODEL] — one run_eval into $EVAL/$TASK
cell() {
  local t=$1 meth=$2 bs=$3 k=$4 kern=${5:-} label=${6:-} model=${7:-$BASE_MODEL}
  export QNF_RESULTS="$EVAL/$t"
  run_config "$model" "$meth" "$bs" float16 sdpa "$t" "$k" "$kern" "$label"
}
# rdir TASK METHOD BS RUN [KERNEL] [LABEL] — result dir of a cell (base cells come from $BASE_ROOT unless RERUN_BASE)
rdir() {
  local t=$1 meth=$2 bs=$3 k=$4 kern=${5:-} label=${6:-}
  if [[ $meth == fp && -z "${RERUN_BASE:-}" ]]; then QNF_RESULTS="$BASE_ROOT/$t" run_dir $BASE_MODEL fp $bs fp16 sdpa 1
  else QNF_RESULTS="$EVAL/$t" run_dir $BASE_MODEL "$meth" "$bs" fp16 sdpa "$k" "$kern" "$label"; fi
}

for t in "${TASK_LIST[@]}"; do      # base cells must exist (or be re-run)
  for bs in $(batches_for $t "${GRID_BS[@]}"); do
    if [[ -n "${RERUN_BASE:-}" ]]; then cell $t fp $bs 1
    elif [[ ! -f $(rdir $t fp $bs 1)/metadata.json ]]; then echo "!! missing base cell $(rdir $t fp $bs 1)"; exit 2; fi
  done
done

# A) full batch-size grid: gptq_s0 (triton), awq_s0, bnb4. Largest batch first (OOM shows early).
for bs in "${GRID_BS[@]}"; do
  for t in "${TASK_LIST[@]}"; do
    [[ -z $(batches_for $t $bs) ]] && continue
    cell $t prequant $bs 1 triton qwen2.5-7b-gptq_s0 "$CK/gptq_s0"
    cell $t prequant $bs 1 ""     qwen2.5-7b-awq_s0  "$CK/awq_s0"
    cell $t bnb4     $bs 1
  done
done
# B) other calibration seeds at bs16 (boolq bs4)
for t in "${TASK_LIST[@]}"; do
  b=$(bs16_for $t)
  for s in 1 2; do
    cell $t prequant $b 1 triton qwen2.5-7b-gptq_s$s "$CK/gptq_s$s"
    cell $t prequant $b 1 ""     qwen2.5-7b-awq_s$s  "$CK/awq_s$s"
  done
done
# C) ExLlamaV2 kernel, 3 repeats
for t in "${TASK_LIST[@]}"; do
  b=$(bs16_for $t)
  for k in 1 2 3; do cell $t prequant $b $k exllamav2 qwen2.5-7b-gptq_s0 "$CK/gptq_s0"; done
done

# Summary + analyses
ANA=$EVAL/_analysis
LBL="BASE vs QUANTIZED: analyze per the pre-registration ($PREREG @ $(git log -1 --format=%h -- $PREREG))"
present() { for d in "$@"; do [[ -f $d/metadata.json || -f $d/FAILED_OOM.json ]] && echo "$d"; done; }
analyze() {  # name task pairs dirs...
  local name=$1 t=$2 pairs=$3; shift 3
  local ds; mapfile -t ds < <(present "$@")
  [[ ${#ds[@]} -ge 2 ]] || { echo "!! $t/$name: fewer than 2 runs, skipped"; return; }
  echo "== analyze $t/$name (${#ds[@]} runs)"
  "$UV" run --frozen python src/analyze.py "${ds[@]}" --task $t --pairs $pairs --label "$LBL" \
    --out "$ANA/$t/$name" > /dev/null || echo "!! analyze.py failed: $t/$name"
}
for t in "${TASK_LIST[@]}"; do
  echo "== task $t"
  ALL=()
  for bs in $(batches_for $t "${GRID_BS[@]}"); do
    ALL+=("$(rdir $t prequant $bs 1 triton qwen2.5-7b-gptq_s0)" "$(rdir $t prequant $bs 1 "" qwen2.5-7b-awq_s0)" "$(rdir $t bnb4 $bs 1)")
  done
  summarize_runs "${ALL[@]}"
  for bs in $(batches_for $t "${GRID_BS[@]}"); do
    analyze matched_bs$bs $t ref "$(rdir $t fp $bs 1)" "$(rdir $t prequant $bs 1 triton qwen2.5-7b-gptq_s0)" \
      "$(rdir $t prequant $bs 1 "" qwen2.5-7b-awq_s0)" "$(rdir $t bnb4 $bs 1)"
  done
  b=$(bs16_for $t)
  SEEDS=("$(rdir $t fp $b 1)")
  for s in 0 1 2; do SEEDS+=("$(rdir $t prequant $b 1 triton qwen2.5-7b-gptq_s$s)"); done
  for s in 0 1 2; do SEEDS+=("$(rdir $t prequant $b 1 "" qwen2.5-7b-awq_s$s)"); done
  analyze seeds_bs$b $t all "${SEEDS[@]}"
  analyze kernel_bs$b $t all "$(rdir $t fp $b 1)" "$(rdir $t prequant $b 1 triton qwen2.5-7b-gptq_s0)" \
    "$(rdir $t prequant $b 1 exllamav2 qwen2.5-7b-gptq_s0)" "$(rdir $t prequant $b 2 exllamav2 qwen2.5-7b-gptq_s0)" \
    "$(rdir $t prequant $b 3 exllamav2 qwen2.5-7b-gptq_s0)"
done

export QNF_RESULTS="$QNF/results"
backup_results
finish
