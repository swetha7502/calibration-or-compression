#!/bin/bash
# Quantize Qwen2.5-7B-Instruct: GPTQ W4 g128 sym (GPTQModel) and AWQ W4A16_ASYM g128 (llm-compressor),
#   3 calibration seeds each.
#   Calibration: 128 x 2048-token C4 samples per seed {0,1,2} (src/make_calib.py; sample IDs logged in the JSON;
#   the same set feeds GPTQ and AWQ for a seed). Quantization runs in the QUANT env (envs/quant).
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
# Runtime:  ~3-5 h (estimate, nothing measured on this GPU yet: GPTQ ~20-40 min and AWQ ~30-60 min per
#           checkpoint on 7B; 6 checkpoints; load tests ~1 min each). The smoke run gives the first real numbers.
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

for seed in "${SEEDS[@]}"; do
  calib="$CALIB/c4_${LABEL_PREFIX}_n${N_SAMPLES}_l${SEQLEN}_s${seed}.json"
  if [[ ! -f $calib ]]; then
    echo "-- calib seed $seed  $(date +%T)"
    quant_py ../../src/make_calib.py --seed $seed --tokenizer $MODEL --n_samples $N_SAMPLES --seqlen $SEQLEN \
      --out "$calib.tmp" && mv "$calib.tmp" "$calib" || { echo "!! calibration seed $seed failed"; N_FAILED=$((N_FAILED + 1)); continue; }
  fi
  for method in "${METHODS[@]}"; do
    out="$CKPT/${method}_s${seed}"
    tag="$method seed $seed"
    if [[ -f $out/recipe.json ]]; then
      echo "-- SKIP  quantize $tag (complete: $out)"; N_SKIPPED=$((N_SKIPPED + 1))
    else
      echo "-- START quantize $tag  $(date +%T)"
      t0=$SECONDS
      if quant_py ../../src/quantize.py --method $method --seed $seed --model $MODEL --calib "$calib" --out "$out"; then
        echo "-- DONE  quantize $tag  $(( (SECONDS - t0) / 60 )) min"; N_DONE=$((N_DONE + 1))
      else
        echo "!! FAILED quantize $tag  (exit $?)  $(( (SECONDS - t0) / 60 )) min"; N_FAILED=$((N_FAILED + 1)); continue
      fi
      rm -rf "$CKPT/.offload_${method}_s${seed}"
    fi

    # load test in the EVAL env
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
    "$UV" run --frozen python - "$lt" "$method" <<'EOF' || N_LOAD_FAIL=$((N_LOAD_FAIL + 1))
import json, sys
from pathlib import Path
d, method = Path(sys.argv[1]), sys.argv[2]
if not (d / "metadata.json").exists():
    print(f"  !! LOAD TEST FAILED {method}: no results ({d})"); sys.exit(1)
m = json.loads((d / "metadata.json").read_text())
acc = json.loads((d / "results.json").read_text())["results"]["arc_easy"]["acc,none"]
nf = sum(m["n_nonfinite_logliks"].values())
# gptq: the requested kernel's QuantLinear class must be present (run_eval.py aborts on mismatch);
# awq (compressed-tensors): transformers dequantizes int4 to dense fp16 Linear, so check quant_method instead.
expect = {"gptq": m["quant_method"] == "gptq" and m["quant_linear_classes"] == ["TritonV2Linear"],
          "awq": m["quant_method"] == "compressed-tensors"}[method]
ok = nf == 0 and expect
print(f"  {'PASS' if ok else '!! LOAD TEST FAILED'} {method}: quant_method={m['quant_method']} "
      f"kernel_classes={m['quant_linear_classes']} executed={m.get('executed_linears')} nonfinite={nf} acc@20={acc:.2f}")
sys.exit(0 if ok else 1)
EOF
  done
done

echo "== checkpoints:"
for d in "$CKPT"/*_s*; do
  [[ -f $d/recipe.json ]] && python3 -c "import json,sys; r=json.load(open(sys.argv[1])); print(f\"  {sys.argv[2]}: {r['wallclock_quantize_s']/60:.1f} min, peak {r['peak_gpu_mem_gb']} GB, calib sha {r['calibration']['tokens_sha256'][:12]}\")" "$d/recipe.json" "$(basename $d)"
done
[[ $N_LOAD_FAIL -gt 0 ]] && echo "!! $N_LOAD_FAIL load test(s) failed (stderr in $QNF/tmp/loadtest_*.err)"
N_FAILED=$((N_FAILED + N_LOAD_FAIL))
backup_results
finish
