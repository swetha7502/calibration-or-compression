#!/bin/bash
# v2 positive control: GPTQ W3 (Torch kernel) on the 10 draws x 5 benchmarks, Qwen first, then Llama. Resumable (finished cells skip).
# Same settings as Amendments 4-5: fp16, sdpa, determinism flags, batch 16 (BoolQ 4), --log_samples, no chat template, one task per run,
# PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256. A failed cell is retried once; then logged in _failures.txt and skipped.
# Launch:  tmux new -d -s w3 'cd ~/projects/quant-noise-floor && scripts/v2_w3_queue.sh'
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/amend4_env.sh
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
OUT=$QNF/results/v2_w3; mkdir -p "$OUT"; FAIL=$OUT/_failures.txt; touch "$FAIL"
LOG="logs/w3_$(date +%Y%m%d_%H%M%S).log"; exec > >(tee -a "$LOG") 2>&1
echo "== w3 queue started $(date '+%F %T') kernel module: $(head -1 /proc/driver/nvidia/version | cut -c40-80)"
if pgrep -f "src/[r]un_eval.py|scripts/[a]mend[45]_run_eval.py|scripts/[v]2_run_eval.py|src/[q]uantize.py|scripts/[v]2_quantize" > /dev/null; then echo "!! another GPU job is running"; exit 2; fi
ND=0; NF=0
for spec in "qwen $CK/gptq3_s0 qwen2.5-7b-gptq3_s0" "llama $CK/llama3.1-8b/gptq3_s0 llama3.1-8b-gptq3_s0"; do
  read -r FAMN CKPT LABEL <<< "$spec"
  for c in t0 t1 t2 t3 t4 f1 f2 f3 f4 f5; do for t in openbookqa piqa arc_easy boolq hellaswag; do
    b=$(bs_for $t); root=$OUT/$FAMN/$c/$t; dir=$root/$LABEL/prequant_torch/bs${b}_fp16_sdpa/run1
    [[ -f $dir/metadata.json ]] && { echo "-- SKIP $FAMN $c $t"; continue; }
    ok=0
    for try in 1 2; do
      t0=$SECONDS; echo "-- START $FAMN $c $t bs$b try$try $(date +%T)"
      $PY scripts/v2_run_eval.py --model $CKPT --method prequant --gptq_kernel torch --model_label $LABEL --batch_size $b --task $t --condition $c \
          --results_root $root --overwrite 2>&1 | grep -E '^\{"run_dir|Error|Traceback|OutOfMemory' | cut -c1-260
      [[ -f $dir/metadata.json ]] && { echo "-- DONE  $FAMN $c $t $((SECONDS - t0))s"; ND=$((ND + 1)); ok=1; break; }
      echo "!! FAILED $FAMN $c $t try$try"
    done
    [[ $ok == 1 ]] || { echo "$(date '+%F %T') $FAMN $c $t" >> "$FAIL"; NF=$((NF + 1)); }
  done; done
  echo "== $FAMN finished $(date '+%F %T')"
done
mkdir -p results_backup/w3 && rsync -a "$OUT/" results_backup/w3/ && echo "== backup to results_backup/w3 done"
echo "== w3 queue finished $(date '+%F %T') done=$ND failed=$NF"; cat "$FAIL"
