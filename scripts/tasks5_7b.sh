#!/bin/bash
# Qwen2.5-7B-Instruct, fp16, sdpa, batch {32,16,4,1} x 5 tasks (arc_easy, boolq, piqa, openbookqa, full hellaswag).
#   One run per cell (sdpa fp16 is deterministic). One run_eval process per (batch, task), so an out-of-memory
#   cell costs only that cell: it is recorded as FAILED_OOM (FAILED_OOM.json) and the script continues.
#   Then: run summary + analyze.py per task (FAILED_OOM / FAILED_CONFIG cells are listed and excluded there).
#   Results root: results/overnight_1/{task}/{model}/fp/bs{B}_fp16_sdpa/run1/ (separate from the arc_easy-only
#   grid_dev dirs, which have the same config names).
#
# Launch:   normally via scripts/overnight_1.sh; alone:
#           tmux new -d -s tasks5 'cd ~/projects/quant-noise-floor && scripts/tasks5_7b.sh'
# Runtime:  ~1.5-2.5 h (estimate: the 5 tasks are ~9.7x arc_easy in text volume; the 4 arc_easy batch sizes
#           took ~11 min on 7B). bs1 is about half of it, hellaswag ~half. Analysis ~10 min (CPU).
# Resume:   re-run the same command; finished cells and FAILED_OOM cells are skipped (RETRY_OOM=1 retries OOM).
# Output:   logs/tasks5_7b_<timestamp>.log; results/overnight_1/_analysis/{task}/analysis.{txt,json}

source "$(dirname "$0")/common.sh"

MODEL=Qwen/Qwen2.5-7B-Instruct
TASK_LIST=(arc_easy boolq piqa openbookqa hellaswag)
BATCHES=(32 16 4 1)            # largest first: OOM problems show up early
BASE="$QNF/results/overnight_1${LIMIT:+_limit$LIMIT}"

prefetch_model $MODEL

for bs in "${BATCHES[@]}"; do
  for task in "${TASK_LIST[@]}"; do
    export QNF_RESULTS="$BASE/$task"           # run_eval.py and run_dir() both read it
    run_config $MODEL fp $bs float16 sdpa $task 1
  done
done

for task in "${TASK_LIST[@]}"; do
  export QNF_RESULTS="$BASE/$task"
  DIRS=(); for bs in "${BATCHES[@]}"; do DIRS+=("$(run_dir $MODEL fp $bs fp16 sdpa 1)"); done
  echo "== task $task"
  summarize_runs "${DIRS[@]}"
  USABLE=(); for d in "${DIRS[@]}"; do [[ -f $d/metadata.json || -f $d/FAILED_OOM.json ]] && USABLE+=("$d"); done
  if [[ ${#USABLE[@]} -eq 0 ]]; then echo "!! $task: no runs to analyze"; continue; fi
  echo "== analyze $task -> $BASE/_analysis/$task"
  "$UV" run --frozen python src/analyze.py "${USABLE[@]}" --task $task --out "$BASE/_analysis/$task" \
    || echo "!! analyze.py failed for $task"
  [[ -d $BASE/_analysis/$task ]] && sync_unit "$BASE/_analysis/$task"
done

export QNF_RESULTS="$QNF/results"              # back up the whole results tree
backup_results
finish
