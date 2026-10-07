#!/bin/bash
# Pilot (dev-only, Quadro RTX 6000): Qwen2.5-1.5B-Instruct, arc_easy, fp16, sdpa.
#   3 runs at batch 1 -> check bit-identical; 1 run at batch 16 -> compare to batch 1 run1.
#
# Launch:   cd ~/projects/quant-noise-floor && nohup scripts/pilot_arc_easy.sh > /dev/null 2>&1 &
# Runtime:  ~15 min total (each batch-1 run ~4 min incl. startup; batch 16 ~1-2 min).
# Resume:   re-run the same command; finished configs are skipped.
# Smoke:    LIMIT=5 scripts/pilot_arc_easy.sh   (writes *_limit5 dirs, ~1.5 min)
# Output:   logs/pilot_arc_easy_<timestamp>.log; check reports in results/_checks/pilot_arc_easy/

source "$(dirname "$0")/common.sh"

MODEL=Qwen/Qwen2.5-1.5B-Instruct
METHOD=fp
DTYPE=float16
ATTN=sdpa
TASKS=arc_easy

for k in 1 2 3; do
  run_config $MODEL $METHOD 1 $DTYPE $ATTN $TASKS $k
done
run_config $MODEL $METHOD 16 $DTYPE $ATTN $TASKS 1

D=$(run_dir $MODEL $METHOD 1 fp16 $ATTN X); B1=${D%/runX}
D=$(run_dir $MODEL $METHOD 16 fp16 $ATTN X); B16=${D%/runX}
run_check bs1_x3 "$B1/run1" "$B1/run2" "$B1/run3"
run_check bs1_vs_bs16 "$B1/run1" "$B16/run1"

echo "== wall-clock (s) per run:"
for f in "$B1"/run*/metadata.json "$B16"/run*/metadata.json; do
  [[ -f $f ]] && "$UV" run --frozen python -c "import json,sys; m=json.load(open(sys.argv[1])); \
print(f\"  {m['run_dir'].split('/fp/')[1]}: eval={m['wallclock_eval_s']} total={m['wallclock_total_s']} nonfinite={m['n_nonfinite_logliks']}\")" "$f"
done

backup_results
finish
