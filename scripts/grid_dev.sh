#!/bin/bash
# Dev grid (Quadro RTX 6000): Qwen2.5-7B-Instruct, arc_easy, fp16.
#   batch {1,4,16,32} x attn {sdpa,eager}, 1 run each, + a repeat of bs16/sdpa (determinism check).
#   Then: NaN/inf summary per run, check_identical (repeat; and bs1/sdpa vs all), analyze.py on all 8 configs
#   (runs with > 1% non-finite logliks are excluded there as FAILED_CONFIG).
#   Result (2026-10-07): all 4 eager runs FAILED (fp16 overflow, ~95% non-finite); sdpa fine. See CLAUDE.md.
#
# Launch:   tmux new -d -s grid 'cd ~/projects/quant-noise-floor && scripts/grid_dev.sh'
# Runtime:  ~1-1.5 h (estimate; nothing 7B has run on this box yet). First launch also downloads ~15 GB
#           of weights (~5-15 min). Per run: bs1 ~10-15 min, bs4 ~5, bs16/32 ~3, + ~1 min load each;
#           analysis at the end ~5 min (CPU). Runs go big batch -> small, so OOM/NaN problems show up early.
# Resume:   re-run the same command; finished configs are skipped.
# Output:   logs/grid_dev_<timestamp>.log; checks in results/_checks/grid_dev/; analysis in results/_analysis/grid_dev/

source "$(dirname "$0")/common.sh"

MODEL=Qwen/Qwen2.5-7B-Instruct
METHOD=fp
DTYPE=float16
TASKS=arc_easy
BATCHES=(32 16 4 1)
ATTNS=(sdpa eager)

prefetch_model $MODEL

DIRS=()
for attn in "${ATTNS[@]}"; do
  for bs in "${BATCHES[@]}"; do
    run_config $MODEL $METHOD $bs $DTYPE $attn $TASKS 1
    DIRS+=("$(run_dir $MODEL $METHOD $bs fp16 $attn 1)")
  done
done
run_config $MODEL $METHOD 16 $DTYPE sdpa $TASKS 2     # determinism repeat
REPEAT=$(run_dir $MODEL $METHOD 16 fp16 sdpa 2)

summarize_runs "${DIRS[@]}" "$REPEAT"

REF=$(run_dir $MODEL $METHOD 1 fp16 sdpa 1)
OTHERS=(); for d in "${DIRS[@]}"; do [[ $d != "$REF" ]] && OTHERS+=("$d"); done
run_check bs16_sdpa_repeat "$(run_dir $MODEL $METHOD 16 fp16 sdpa 1)" "$REPEAT"
run_check vs_bs1_sdpa "$REF" "${OTHERS[@]}"

# Analysis over the 8 configs (the repeat is excluded: it duplicates bs16/sdpa if deterministic).
ANA="$QNF_RESULTS/_analysis/$SCRIPT_NAME${LIMIT:+_limit$LIMIT}"
echo "== analyze -> $ANA"
"$UV" run --frozen python src/analyze.py "$REF" "${OTHERS[@]}" --task $TASKS --out "$ANA" \
  || echo "!! analyze.py failed"

backup_results
finish
