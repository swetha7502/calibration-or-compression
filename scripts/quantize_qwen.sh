#!/bin/bash
# Quantize Qwen2.5-7B-Instruct: GPTQ W4 g128 sym (GPTQModel) and AWQ W4A16_ASYM g128 (llm-compressor),
#   3 calibration seeds each.
#   Calibration: 128 x 2048-token C4 samples per seed {0,1,2} (src/make_calib.py; sample IDs logged in the JSON).
#   GPTQ uses the full 128 x 2048; AWQ the first 512 tokens of the same samples (128 x 512, standard AWQ). Quantization runs in the QUANT env (envs/quant).
#   Checkpoints: $QNF/checkpoints/{gptq,awq}_s{seed}/ with recipe.json (recipe, seed, calibration sha + sample IDs,
#   library versions, GPU, wall-clock), written last = checkpoint complete.
#   After each checkpoint: a 20-item arc_easy load test in the EVAL env (GPTQ with --gptq_kernel triton),
#   PASS = loads, expected kernel classes, 0 non-finite logliks. Results in $QNF/results/_loadtests/.
#   A failing seed/method is logged and the next one still runs.
#
# Smoke test first (~5-10 min): Qwen2.5-1.5B-Instruct, 8 x 512-token samples, 1 seed, separate dirs
#           (checkpoints_smoke/, calib_smoke/):
#           SMOKE=1 scripts/quantize_qwen.sh
# Launch:   normally via scripts/overnight_2.sh; alone:
#           tmux new -d -s quant 'cd ~/projects/quant-noise-floor && scripts/quantize_qwen.sh'
# Runtime:  ~4-6.5 h (scaled from the 1.5B smoke run, 2026-10-09; 7B layers ~5x the 1.5B ones):
#           AWQ  ~0.6-1.1 h per checkpoint: 128 x 512 = 16x the smoke tokens (fp32 grid search, ~2.2e16 FLOP;
#                smoke: 49 s of smoothing at ~5.7 TFLOP/s fp32), x3.
#           GPTQ ~0.7-1 h per checkpoint (128 x 2048: fp16 forwards ~4.4 s x 320 + per-module solve ~10-13x smoke), x3.
#           Load tests ~1 min each.
#           Each checkpoint's log: $QNF/checkpoints/logs/{method}_s{seed}.log; invalid ones -> *.FAILED_<ts>/.
# Resume:   re-run the same command; complete checkpoints (recipe.json) and finished load tests are skipped.
# Output:   logs/quantize_qwen_<timestamp>.log

source "$(dirname "$0")/common.sh"

if [[ -n "${SMOKE:-}" ]]; then
  MODEL=Qwen/Qwen2.5-1.5B-Instruct; N_SAMPLES=8; SEQLEN=512; SEEDS=(0)
  CKPT="$QNF/checkpoints_smoke"; CALIB="$QNF/calib_smoke"; LABEL_PREFIX=qwen2.5-1.5b-smoke
else
  MODEL=Qwen/Qwen2.5-7B-Instruct; N_SAMPLES=128; SEQLEN=2048; SEEDS=(0 1 2)
  CKPT="$QNF/checkpoints"; CALIB="$QNF/calib"; LABEL_PREFIX=qwen2.5-7b
fi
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

# mark_invalid DIR REASON — move an invalid checkpoint aside (kept for inspection; resume re-quantizes).
mark_invalid() {
  local dest="$1.FAILED_$(date +%Y%m%d_%H%M%S)"
  [[ -d $1 ]] && mv "$1" "$dest" && echo "$2" > "$dest/FAILED_REASON.txt"
  echo "!! INVALID checkpoint $(basename "$1"): $2  (moved to $dest)"
}

for seed in "${SEEDS[@]}"; do
  calib="$CALIB/c4_${LABEL_PREFIX}_n${N_SAMPLES}_l${SEQLEN}_s${seed}.json"
  if [[ ! -f $calib ]]; then
    echo "-- calib seed $seed  $(date +%T)"
    quant_py ../../src/make_calib.py --seed $seed --tokenizer $MODEL --n_samples $N_SAMPLES --seqlen $SEQLEN \
      --out "$calib.tmp" && mv "$calib.tmp" "$calib" || { echo "!! calibration seed $seed failed"; N_FAILED=$((N_FAILED + 1)); continue; }
  fi
  for method in "${METHODS[@]}"; do
    out="$CKPT/${method}_s${seed}"
    qlog="$CKPT/logs/${method}_s${seed}.log"
    tag="$method seed $seed"
    mkdir -p "$CKPT/logs"
    if [[ -f $out/validation.json ]]; then
      echo "-- SKIP  quantize $tag (validated: $out)"; N_SKIPPED=$((N_SKIPPED + 1))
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
          mark_invalid "$out" "quantize.py exit $rc (see $qlog)"; continue
        fi
        echo "-- DONE  quantize $tag  $(( (SECONDS - t0) / 60 )) min"
        # Fail loudly: NaN/inf in the log, skipped AWQ smoothings, wrong smoothed/quantized module counts.
        if ! "$UV" run --frozen python src/check_quant.py --method $method --log "$qlog" --ckpt "$out"; then
          N_FAILED=$((N_FAILED + 1)); mark_invalid "$out" "check_quant.py failed (see $qlog)"; continue
        fi
      fi
      N_DONE=$((N_DONE + 1))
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
