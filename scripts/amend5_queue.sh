#!/bin/bash
# AMENDMENT 5 (EXPLORATORY, docs/amendment5.md): Llama-3.1-8B-Instruct, the 160 new cells (T0 = registered cells), one task per run. Resumable: completed cells are skipped.
# Order: base, NF4, GPTQ, AWQ; per variant T1-T4 then F1-F5. A failed cell is retried once, then listed in failures and skipped.
# If the loaded NVIDIA kernel module changes during the run, the 5-cell reproduction check is repeated (amendment 4, section 3).
#
# Launch:   tmux new -d -s amend5 'cd ~/projects/quant-noise-floor && scripts/amend5_queue.sh'
# Runtime:  see docs/amendment5.md (projection)
# Output:   $QNF/results/amendment_5/; logs/amend5_<ts>.log; failures in $QNF/results/amendment_5/_failures.txt;
#           backup to results_backup/amend5/ at the end
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/amend5_env.sh; A4=$A5
LOG="logs/amend5_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
FAIL="$A4/_failures.txt"; mkdir -p "$A4"; touch "$FAIL"
TASKS=(openbookqa piqa arc_easy boolq hellaswag)
DRV0=$(head -1 /proc/driver/nvidia/version)
echo "== amend5 queue started $(date '+%F %T') host=$(hostname) log=$LOG"
echo "== kernel module: $DRV0"
if pgrep -f "src/[r]un_eval.py|scripts/[a]mend4_run_eval.py|src/[q]uantize.py|src/[r]un_gen.py" > /dev/null; then echo "!! another GPU job is running"; exit 2; fi
N_DONE=0; N_SKIP=0; N_FAIL=0; T_START=$SECONDS

repro_check() {   # (Qwen env for the registered Qwen cells) rerun 5 registered cells under the current driver and compare bit for bit
  local d="$A4/_repro_$(date +%Y%m%d_%H%M%S)" R=$QNF/results Q=Qwen__Qwen2.5-7B-Instruct ok=1
  (source scripts/amend4_env.sh
   unset PYTORCH_CUDA_ALLOC_CONF
  echo "== driver changed -> reproduction check in $d"
  for t in arc_easy openbookqa; do $PY src/run_eval.py $(model_args base) --batch_size 16 --dtype float16 --attn_impl sdpa --tasks $t --run_id 1 --results_root $d/$t > /dev/null 2>&1
    $PY src/check_identical.py $R/overnight_1/$t/$Q/fp/bs16_fp16_sdpa/run1 $d/$t/$Q/fp/bs16_fp16_sdpa/run1 | tail -1 | grep -q True || ok=0; done
  for m in gptq awq bnb4; do $PY src/run_eval.py $(model_args $m) --batch_size 16 --dtype float16 --attn_impl sdpa --tasks openbookqa --run_id 1 --results_root $d/openbookqa > /dev/null 2>&1; done
  for p in qwen2.5-7b-gptq_s0/prequant_triton qwen2.5-7b-awq_s0/prequant $Q/bnb4; do
    $PY src/check_identical.py $R/eval_quant/openbookqa/$p/bs16_fp16_sdpa/run1 $d/openbookqa/$p/bs16_fp16_sdpa/run1 | tail -1 | grep -q True || ok=0; done
  echo "$ok" > "$d/ok"); ok=$(cat "$d/ok")
  echo "== reproduction under new driver: $([[ $ok == 1 ]] && echo BIT-IDENTICAL || echo DIFFERENT -- cells after this point are flagged)"
  echo "$(date '+%F %T') driver change: $(head -1 /proc/driver/nvidia/version) repro=$ok" >> "$A4/_driver_changes.txt"
}

cell() {  # cell MODEL_KEY COND TASK
  local m=$1 c=$2 t=$3 b; b=$(bs_for "$t")
  local root="$A4/$c/$t" args; args=$(model_args "$m")
  local label; label=$(echo "$args" | sed -n 's/.*--model_label \([^ ]*\).*/\1/p'); [[ -z $label ]] && label=meta-llama__Llama-3.1-8B-Instruct
  local meth; meth=$(echo "$args" | sed -n 's/.*--method \([^ ]*\).*/\1/p'); [[ $m == gptq ]] && meth=prequant_triton
  local dir="$root/$label/$meth/bs${b}_fp16_sdpa/run1"
  if [[ -f $dir/metadata.json || -f ${dir/bs${b}_/bs$((b / 2))_}/metadata.json ]]; then N_SKIP=$((N_SKIP + 1)); echo "-- SKIP $m $c $t"; return; fi
  [[ $(head -1 /proc/driver/nvidia/version) != "$DRV0" ]] && { repro_check; DRV0=$(head -1 /proc/driver/nvidia/version); }
  local try t0
  for try in 1 2; do
    t0=$SECONDS; echo "-- START $m $c $t bs$b try$try $(date +%T)"
    if $PY scripts/amend5_run_eval.py $args --batch_size "$b" --task "$t" --condition "$c" --results_root "$root" --overwrite \
         2>&1 | grep -E '^\{"run_dir|Error|Traceback|OutOfMemory' | cut -c1-300 && [[ -f $dir/metadata.json ]]; then
      echo "-- DONE  $m $c $t $((SECONDS - t0))s"; N_DONE=$((N_DONE + 1)); return
    fi
    echo "!! FAILED $m $c $t try$try ($((SECONDS - t0))s)"
  done
  if [[ -f $dir/FAILED_OOM.json ]]; then     # pre-specified fallback (amendment5.md section 3): half batch, flagged
    local hb=$((b / 2)) hdir=${dir/bs${b}_/bs$((b / 2))_}
    echo "-- START $m $c $t FALLBACK bs$hb $(date +%T)"
    $PY scripts/amend5_run_eval.py $args --batch_size "$hb" --task "$t" --condition "$c" --results_root "$root" --overwrite \
         2>&1 | grep -E '^\{"run_dir|Error|Traceback|OutOfMemory' | cut -c1-300
    if [[ -f $hdir/metadata.json ]]; then echo "-- DONE  $m $c $t FALLBACK bs$hb"; echo "$(date '+%F %T') $m $c $t fallback_bs$hb OK" >> "$A4/_fallbacks.txt"; N_DONE=$((N_DONE + 1)); return; fi
  fi
  echo "$(date '+%F %T') $m $c $t" >> "$FAIL"; N_FAIL=$((N_FAIL + 1))
}

for m in base bnb4 gptq awq; do
  for c in t1 t2 t3 t4 f1 f2 f3 f4 f5; do for t in "${TASKS[@]}"; do cell $m $c $t; done; done
  echo "== variant $m finished $(date '+%F %T'), elapsed $(( (SECONDS - T_START) / 60 )) min"
done
mkdir -p results_backup/amend5 && rsync -a "$A4/" results_backup/amend5/ && echo "== backup to results_backup/amend5 done"
echo "== amend5 queue finished $(date '+%F %T') done=$N_DONE skipped=$N_SKIP failed=$N_FAIL elapsed=$(( (SECONDS - T_START) / 60 )) min"
echo "== failures:"; cat "$FAIL"
