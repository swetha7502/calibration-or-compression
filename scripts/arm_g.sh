#!/bin/bash
# ARM G (amendment 2, EXPLORATORY): GSM8K-500 generation, Qwen2.5-7B-Instruct, fp16, sdpa, determinism flags on.
#   batch size {64, 16, 1} x decoding {greedy; T=0.7 seeds 1, 2, 3} = 12 cells, max_new_tokens 1024, full generations
#   + token ids logged (src/run_gen.py). Then src/explore_gen.py: accuracy, flips, greedy first-divergence index,
#   across-batch vs across-seed spread.
#   G2 (optional, ARM_G2=1): Qwen2.5-1.5B-Instruct, fp16 vs fp32, greedy, bs {64, 1} = 4 cells, + its own analysis.
# Never concurrent with another GPU job (refuses to start). Each cell is synced to the NFS mirror when complete.
#
# Launch:   tmux new -d -s armg 'cd ~/projects/quant-noise-floor && scripts/arm_g.sh'
#           (with G2: tmux new -d -s armg 'cd ~/projects/quant-noise-floor && ARM_G2=1 scripts/arm_g.sh')
# Runtime:  from the pilot's projection (scripts/pilot_arm_g.sh) -- run the pilot first.
# Resume:   re-run the same command; finished cells (metadata.json) and FAILED_OOM cells are skipped.
# Output:   logs/arm_g_<timestamp>.log (send back); results/arm_g/ (+ NFS mirror); analysis results/arm_g/_analysis/

if pgrep -f "src/(quantize|run_eval|run_gen)\.py|scripts/full_study_h3godel\.sh" > /dev/null; then
  echo "!! another GPU job is running; launch arm G after it finishes"; exit 2
fi
source "$(dirname "$0")/common.sh"
ROOT="$QNF/results/arm_g"

gen_cell() {  # MODEL DTYPE BS DECODING SEED
  local model=$1 dtype=$2 bs=$3 dec=$4 seed=$5 meth ds d tag
  meth=$([[ $dec == greedy ]] && echo fp_greedy || echo "fp_t0.7_s$seed")
  ds=$([[ $dtype == float16 ]] && echo fp16 || echo fp32)
  d="$ROOT/${model//\//__}/$meth/bs${bs}_${ds}_sdpa/run1"; tag="${model##*/} $dtype bs$bs $meth"
  CELLS+=("$d")
  if [[ -f $d/metadata.json ]]; then echo "-- SKIP  $tag (exists)"; N_SKIPPED=$((N_SKIPPED + 1)); sync_unit "$d"; return; fi
  if [[ -f $d/FAILED_OOM.json && -z "${RETRY_OOM:-}" ]]; then echo "-- SKIP  $tag (FAILED_OOM earlier)"; N_OOM=$((N_OOM + 1)); return; fi
  echo "-- START $tag  $(date +%T)"
  local t0=$SECONDS
  "$UV" run --frozen python src/run_gen.py --model $model --dtype $dtype --batch_size $bs --decoding $dec \
    --temperature 0.7 --seed $seed --max_new_tokens 1024 --results_root "$ROOT" $([[ -d $d ]] && echo --overwrite)
  local rc=$?
  if [[ $rc -eq 0 ]]; then echo "-- DONE  $tag  $(( (SECONDS - t0) / 60 )) min"; N_DONE=$((N_DONE + 1)); sync_unit "$d"
  elif [[ $rc -eq 3 ]]; then echo "!! FAILED_OOM $tag"; N_OOM=$((N_OOM + 1)); sync_unit "$d"
  else echo "!! FAILED $tag (exit $rc)"; N_FAILED=$((N_FAILED + 1)); fi
}
analyze_cells() {  # NAME
  local ds=(); for d in "${CELLS[@]}"; do [[ -f $d/metadata.json ]] && ds+=("$d"); done
  [[ ${#ds[@]} -ge 2 ]] || { echo "!! $1: fewer than 2 finished cells, no analysis"; return; }
  "$UV" run --frozen python src/explore_gen.py "${ds[@]}" --out "$ROOT/_analysis/$1" || echo "!! explore_gen failed: $1"
  [[ -d $ROOT/_analysis/$1 ]] && sync_unit "$ROOT/_analysis/$1"
}

MODEL=Qwen/Qwen2.5-7B-Instruct
prefetch_model $MODEL
CELLS=()
for bs in 64 16 1; do                       # largest batch first: OOM shows early
  gen_cell $MODEL float16 $bs greedy 0
  for s in 1 2 3; do gen_cell $MODEL float16 $bs sample $s; done
done
analyze_cells qwen2.5-7b_fp16

if [[ -n "${ARM_G2:-}" ]]; then
  M2=Qwen/Qwen2.5-1.5B-Instruct
  prefetch_model $M2
  CELLS=()
  for dt in float16 float32; do for bs in 64 1; do gen_cell $M2 $dt $bs greedy 0; done; done
  analyze_cells g2_qwen2.5-1.5b_fp16_vs_fp32
fi

backup_results
finish
