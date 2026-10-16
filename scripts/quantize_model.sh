# Shared body of quantize_qwen.sh / quantize_llama.sh. Source it after common.sh with these set:
#   MODEL N_SAMPLES SEQLEN SEEDS CKPT CALIB LABEL_PREFIX
#   [CALIB_ALIGN_TO: reference calib path with {seed}; CALIB_ALIGN_TOKENIZER: builds the reference if missing]
# Every calibration set must reproduce its registered sha256 (scripts/calib_registered_sha256.tsv): HARD STOP
# otherwise. Each calibration set, validated checkpoint, quantization log and load test is synced to the NFS
# mirror (common.sh sync_unit, checksum-verified) as soon as it is complete.
# Per seed: calibration set -> GPTQ + AWQ (quant env, src/quantize.py) -> src/check_quant.py (fail loudly; invalid
# checkpoints moved to *.FAILED_<ts>/) -> 20-item load test in the eval env vs the base model (src/loadtest_check.py).

METHODS=(gptq awq)
LOADTEST_ROOT="$QNF/results/_loadtests"
mkdir -p "$CKPT" "$CALIB" "$QNF/tmp"
N_LOAD_FAIL=0

# quant_py ARGS... — python in the quant env (its own uv project in envs/quant).
quant_py() {
  (cd "$REPO/envs/quant" && UV_PROJECT_ENVIRONMENT="$QNF/venv-quant" CUDA_HOME=/usr/local/cuda \
     TORCH_CUDA_ARCH_LIST=7.5 PATH="/usr/local/cuda/bin:$PATH" TMPDIR="$QNF/tmp" \
     "$UV" run --frozen python "$@")
}

prefetch_model $MODEL

# Base model on the same 20 load-test items (fp16, sdpa, bs1), so a do-nothing or broken quantization is visible.
BASE_LT="$LOADTEST_ROOT/${LABEL_PREFIX}-base/fp/bs1_fp16_sdpa_limit20/run1"
if [[ ! -f $BASE_LT/metadata.json ]]; then
  echo "-- load test base model  $(date +%T)"
  "$UV" run --frozen python src/run_eval.py --model $MODEL --model_label "${LABEL_PREFIX}-base" --method fp \
    --batch_size 1 --dtype float16 --attn_impl sdpa --tasks arc_easy --run_id 1 --limit 20 \
    --results_root "$LOADTEST_ROOT" $([[ -d $BASE_LT ]] && echo --overwrite) > /dev/null 2> "$QNF/tmp/loadtest_base.err" \
    || echo "!! base-model load test failed (stderr: $QNF/tmp/loadtest_base.err)"
fi
[[ -f $BASE_LT/metadata.json ]] && sync_unit "$BASE_LT"

REG_SHA="$REPO/scripts/calib_registered_sha256.tsv"
# verify_calib FILE — HARD STOP (exit 2) unless FILE reproduces its registered sha256 (docs/preregistration.md 4.3).
# Smoke sets (SMOKE=1) are not registered and only logged.
verify_calib() {
  local f=$1 name want got
  name=$(basename "$f")
  want=$(awk -v n="$name" '$1 == n {print $2}' "$REG_SHA")
  if [[ -z $want ]]; then
    [[ -n "${SMOKE:-}" ]] && { echo "-- calib $name: smoke set (not registered), not checked"; return 0; }
    echo "!! HARD STOP: $name has no registered sha256 in $REG_SHA"; exit 2
  fi
  # The registration (4.3) records 16-hex prefixes; the full hash is logged so it can be recorded from now on.
  full=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['tokens_sha256'])" "$f") \
    || { echo "!! HARD STOP: cannot read tokens_sha256 from $f"; exit 2; }
  got=${full:0:16}
  if [[ $got != "$want" ]]; then
    echo "!! HARD STOP: calibration $name has sha256 $full (prefix $got), registered prefix $want (docs/preregistration.md 4.3); nothing is quantized with it"
    exit 2
  fi
  echo "== calib $name reproduces the registered sha256 prefix $want (full sha256 $full)"
}

# mark_invalid DIR REASON — move an invalid checkpoint aside (kept for inspection; resume re-quantizes).
mark_invalid() {
  local dest="$1.FAILED_$(date +%Y%m%d_%H%M%S)"
  [[ -d $1 ]] && mv "$1" "$dest" && echo "$2" > "$dest/FAILED_REASON.txt"
  echo "!! INVALID checkpoint $(basename "$1"): $2  (moved to $dest)"
}

for seed in "${SEEDS[@]}"; do
  calib="$CALIB/c4_${LABEL_PREFIX}_n${N_SAMPLES}_l${SEQLEN}_s${seed}.json"
  if [[ -n "${CALIB_ALIGN_TO:-}" ]]; then        # the alignment reference (Qwen set) must exist and be the registered one
    ref="${CALIB_ALIGN_TO//\{seed\}/$seed}"
    if [[ ! -f $ref ]]; then
      echo "-- calib (alignment reference) seed $seed  $(date +%T)"
      quant_py ../../src/make_calib.py --seed $seed --n_samples $N_SAMPLES --seqlen $SEQLEN --tokenizer "$CALIB_ALIGN_TOKENIZER" \
        --out "$ref.tmp" && mv "$ref.tmp" "$ref" || { echo "!! calibration reference seed $seed failed"; N_FAILED=$((N_FAILED + 1)); continue; }
    fi
    verify_calib "$ref"
    sync_unit "$ref"
  fi
  if [[ ! -f $calib ]]; then
    echo "-- calib seed $seed  $(date +%T)"
    if [[ -n "${CALIB_ALIGN_TO:-}" ]]; then        # same documents/text as another model's set, re-tokenized
      calib_args=(--align_to "${CALIB_ALIGN_TO//\{seed\}/$seed}")
    else
      calib_args=(--seed $seed --n_samples $N_SAMPLES --seqlen $SEQLEN)
    fi
    quant_py ../../src/make_calib.py "${calib_args[@]}" --tokenizer $MODEL --out "$calib.tmp" \
      && mv "$calib.tmp" "$calib" || { echo "!! calibration seed $seed failed"; N_FAILED=$((N_FAILED + 1)); continue; }
  fi
  verify_calib "$calib"                          # hard stop on mismatch (also for files that already existed)
  sync_unit "$calib"
  for method in "${METHODS[@]}"; do
    out="$CKPT/${method}_s${seed}"
    qlog="$CKPT/logs/${method}_s${seed}.log"
    tag="$method seed $seed"
    mkdir -p "$CKPT/logs"
    if [[ -f $out/validation.json ]]; then
      echo "-- SKIP  quantize $tag (validated: $out)"; N_SKIPPED=$((N_SKIPPED + 1))
      sync_unit "$out"; [[ -f $qlog ]] && sync_unit "$qlog"      # idempotent: re-verifies the NFS copy
    else
      valid=
      if [[ -f $out/recipe.json ]]; then       # finished earlier but never validated: validate from its log
        echo "-- validate existing $tag"
        if "$UV" run --frozen python src/check_quant.py --method $method --log "$qlog" --ckpt "$out"; then
          valid=1
        else
          mark_invalid "$out" "existing checkpoint failed check_quant.py (log: $qlog); re-quantizing"
        fi
      fi
      if [[ -z $valid ]]; then
        [[ -d $out ]] && mark_invalid "$out" "partial checkpoint (no recipe.json) from an interrupted run"
        echo "-- START quantize $tag  $(date +%T)"
        t0=$SECONDS
        quant_py ../../src/quantize.py --method $method --seed $seed --model $MODEL --calib "$calib" --out "$out" 2>&1 | tee "$qlog"
        rc=${PIPESTATUS[0]}
        rm -rf "$CKPT/.offload_${method}_s${seed}"
        if [[ $rc -ne 0 ]]; then
          echo "!! FAILED quantize $tag  (exit $rc)  $(( (SECONDS - t0) / 60 )) min"; N_FAILED=$((N_FAILED + 1))
          mark_invalid "$out" "quantize.py exit $rc (see $qlog)"; sync_unit "$qlog"; continue
        fi
        echo "-- DONE  quantize $tag  $(( (SECONDS - t0) / 60 )) min"
        # Fail loudly: NaN/inf in the log, skipped AWQ smoothings, wrong smoothed/quantized module counts.
        if ! "$UV" run --frozen python src/check_quant.py --method $method --log "$qlog" --ckpt "$out"; then
          N_FAILED=$((N_FAILED + 1)); mark_invalid "$out" "check_quant.py failed (see $qlog)"; sync_unit "$qlog"; continue
        fi
      fi
      N_DONE=$((N_DONE + 1))
      sync_unit "$out"                           # validated checkpoint (incl. recipe.json + validation.json)
      [[ -f $qlog ]] && sync_unit "$qlog"
    fi

    # load test in the EVAL env + comparison with the base model on the same 20 items
    label="${LABEL_PREFIX}-${method}_s${seed}"
    kernel_args=(); kdir=prequant
    [[ $method == gptq ]] && { kernel_args=(--gptq_kernel triton); kdir=prequant_triton; }
    lt="$LOADTEST_ROOT/$label/$kdir/bs1_fp16_sdpa_limit20/run1"
    if [[ ! -f $lt/metadata.json ]]; then
      echo "-- load test $tag  $(date +%T)"
      "$UV" run --frozen python src/run_eval.py --model "$out" --model_label "$label" --method prequant \
        "${kernel_args[@]}" --batch_size 1 --dtype float16 --attn_impl sdpa --tasks arc_easy --run_id 1 \
        --limit 20 --results_root "$LOADTEST_ROOT" $([[ -d $lt ]] && echo --overwrite) > /dev/null 2> "$QNF/tmp/loadtest_$label.err"
    fi
    [[ -f $lt/metadata.json ]] && sync_unit "$lt"
    "$UV" run --frozen python src/loadtest_check.py --method $method --quant "$lt" --base "$BASE_LT" \
      || N_LOAD_FAIL=$((N_LOAD_FAIL + 1))
  done
done

echo "== checkpoints:"
for d in "$CKPT"/*_s*; do
  [[ -f $d/validation.json ]] && python3 -c "import json,sys; r=json.load(open(sys.argv[1])); s=r['recipe'].get('awq_smoothing'); print(f\"  {sys.argv[2]}: {r['wallclock_quantize_s']/60:.1f} min, peak {r['peak_gpu_mem_gb']} GB, calib {r['recipe'].get('calibration_dtype')}/{r['recipe'].get('calibration_attention', '')[:5]}, calib sha {r['calibration']['tokens_sha256'][:12]}\" + (f\", AWQ smoothed {s['smoothed']}/{s['expected']}\" if s else ''))" "$d/recipe.json" "$(basename $d)"
done
ls -d "$CKPT"/*.FAILED_* 2>/dev/null | sed 's/^/  !! invalid (moved aside): /'
[[ $N_LOAD_FAIL -gt 0 ]] && echo "!! $N_LOAD_FAIL load test(s) failed (stderr in $QNF/tmp/loadtest_*.err)"
N_FAILED=$((N_FAILED + N_LOAD_FAIL))
backup_results
finish
