# Shared body of eval_quant_qwen.sh / eval_quant_llama.sh. Source it after common.sh with these set:
#   FAMILY BASE_MODEL BASE_LABEL BASE_ROOT BASE_ATTNS CK PREFIX EVAL [EXLLAMA=1: block C]
# Blocks: A) seed 0 (gptq-triton, awq) + bnb4 on the batch grid {32,16,4,1} (boolq {4,1}); B) seeds 1-4 at the
# primary cell bs16 (boolq bs4); C) gptq_s0 ExLlamaV2 x3 (only if EXLLAMA). Then descriptive analyze.py reports and
# the pre-registered units (src/prereg_analysis.py units).

PREREG=docs/preregistration.md
if [[ ! -f $PREREG ]] || ! git ls-files --error-unmatch $PREREG > /dev/null 2>&1 || ! git diff --quiet HEAD -- $PREREG; then
  echo "!! $PREREG missing, uncommitted or modified: commit the pre-registration before running this script."
  exit 2
fi
echo "== pre-registration: $PREREG at commit $(git log -1 --format=%h -- $PREREG) ($(git log -1 --format=%cI -- $PREREG))"

TASK_LIST=(arc_easy boolq piqa openbookqa hellaswag)
GRID_BS=(32 16 4 1)
SEEDS=(0 1 2 3 4)
EVAL=$EVAL${LIMIT:+_limit$LIMIT}
for s in "${SEEDS[@]}"; do for m in gptq awq; do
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
    cell $t prequant $bs 1 triton $PREFIX-gptq_s0 "$CK/gptq_s0"
    cell $t prequant $bs 1 ""     $PREFIX-awq_s0  "$CK/awq_s0"
    cell $t bnb4     $bs 1
  done
done
# B) calibration seeds 1-4 at the primary cell bs16 (boolq bs4)
for t in "${TASK_LIST[@]}"; do
  b=$(bs16_for $t)
  for s in "${SEEDS[@]:1}"; do
    cell $t prequant $b 1 triton $PREFIX-gptq_s$s "$CK/gptq_s$s"
    cell $t prequant $b 1 ""     $PREFIX-awq_s$s  "$CK/awq_s$s"
  done
done
# C) ExLlamaV2 kernel, 3 repeats (E2; Qwen only)
if [[ -n "${EXLLAMA:-}" ]]; then
  for t in "${TASK_LIST[@]}"; do
    b=$(bs16_for $t)
    for k in 1 2 3; do cell $t prequant $b $k exllamav2 $PREFIX-gptq_s0 "$CK/gptq_s0"; done
  done
fi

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
  [[ -d $ANA/$t/$name ]] && sync_unit "$ANA/$t/$name"
}
for t in "${TASK_LIST[@]}"; do
  echo "== task $t"
  ALL=()
  for bs in $(batches_for $t "${GRID_BS[@]}"); do
    ALL+=("$(rdir $t prequant $bs 1 triton $PREFIX-gptq_s0)" "$(rdir $t prequant $bs 1 "" $PREFIX-awq_s0)" "$(rdir $t bnb4 $bs 1)")
  done
  summarize_runs "${ALL[@]}"
  for bs in $(batches_for $t "${GRID_BS[@]}"); do
    analyze matched_bs$bs $t ref "$(rdir $t fp $bs 1)" "$(rdir $t prequant $bs 1 triton $PREFIX-gptq_s0)" \
      "$(rdir $t prequant $bs 1 "" $PREFIX-awq_s0)" "$(rdir $t bnb4 $bs 1)"
  done
  b=$(bs16_for $t)
  SDIRS=("$(rdir $t fp $b 1)")
  for s in "${SEEDS[@]}"; do SDIRS+=("$(rdir $t prequant $b 1 triton $PREFIX-gptq_s$s)"); done
  for s in "${SEEDS[@]}"; do SDIRS+=("$(rdir $t prequant $b 1 "" $PREFIX-awq_s$s)"); done
  analyze seeds_bs$b $t all "${SDIRS[@]}"
  [[ -n "${EXLLAMA:-}" ]] && analyze kernel_bs$b $t all "$(rdir $t fp $b 1)" "$(rdir $t prequant $b 1 triton $PREFIX-gptq_s0)" \
    "$(rdir $t prequant $b 1 exllamav2 $PREFIX-gptq_s0)" "$(rdir $t prequant $b 2 exllamav2 $PREFIX-gptq_s0)" \
    "$(rdir $t prequant $b 3 exllamav2 $PREFIX-gptq_s0)"
done

# Pre-registered analysis, this model's units (floors, seed-mean effects, tests); decide step = scripts/prereg_decide.sh
echo "== prereg_analysis units ($FAMILY)"
mkdir -p "$EVAL/_prereg"
# with RERUN_BASE the base cells live in $EVAL (same layout); the eager base cells (Llama floor) are not re-run then
UNITS_BASE=$BASE_ROOT; [[ -n "${RERUN_BASE:-}" ]] && UNITS_BASE=$EVAL
"$UV" run --frozen python src/prereg_analysis.py units --family $FAMILY --base_root "$UNITS_BASE" \
  --base_label "$BASE_LABEL" --base_attns "$BASE_ATTNS" --eval_root "$EVAL" --prefix $PREFIX \
  --seeds "$(IFS=,; echo "${SEEDS[*]}")" --out "$EVAL/_prereg/units_$FAMILY.json" || echo "!! prereg_analysis units failed"
[[ -f $EVAL/_prereg/units_$FAMILY.json ]] && sync_unit "$EVAL/_prereg/units_$FAMILY.json"

export QNF_RESULTS="$QNF/results"
backup_results
finish
