#!/bin/bash
# Llama-3.1-8B-Instruct base grid: fp16, batch {32,16,4,1} x attn {sdpa,eager} x 5 tasks
#   (arc_easy, boolq, piqa, openbookqa, full hellaswag). One run per cell (fp16 sdpa/eager are deterministic).
#   One run_eval process per (batch, attn, task); out of memory -> FAILED_OOM, the script continues.
#   Then: run summary + analyze.py per task over all 8 configs (FAILED_OOM / FAILED_CONFIG listed and excluded).
#   Results root: results/overnight_2/{task}/meta-llama__Llama-3.1-8B-Instruct/fp/bs{B}_fp16_{attn}/run1/
#
# Needs: HF login with Llama access (done 2026-10-08).
# Launch:   normally via scripts/overnight_2.sh; alone:
#           tmux new -d -s llama 'cd ~/projects/quant-noise-floor && scripts/llama_grid.sh'
# Runtime:  ~4 h (estimate: Qwen2.5-7B took 111 min for one attn across the 5 tasks; Llama-3.1-8B ran arc_easy
#           bs16 at about the same speed, eager ~5% slower; x2 attn) + ~20 min analysis (8 configs, 3 modes).
# Resume:   re-run the same command; finished cells and FAILED_OOM cells are skipped (RETRY_OOM=1 retries OOM).
# Output:   logs/llama_grid_<timestamp>.log; results/overnight_2/_analysis/{task}/analysis.{txt,json}

source "$(dirname "$0")/common.sh"

MODEL=meta-llama/Llama-3.1-8B-Instruct
TASK_LIST=(arc_easy boolq piqa openbookqa hellaswag)
BATCHES=(32 16 4 1)            # largest first: OOM problems show up early
ATTNS=(sdpa eager)
BASE="$QNF/results/overnight_2${LIMIT:+_limit$LIMIT}"

prefetch_model $MODEL

for bs in "${BATCHES[@]}"; do
  for attn in "${ATTNS[@]}"; do
    for task in "${TASK_LIST[@]}"; do
      export QNF_RESULTS="$BASE/$task"         # run_eval.py and run_dir() both read it
      run_config $MODEL fp $bs float16 $attn $task 1
    done
  done
done

for task in "${TASK_LIST[@]}"; do
  export QNF_RESULTS="$BASE/$task"
  DIRS=()
  for attn in "${ATTNS[@]}"; do for bs in "${BATCHES[@]}"; do DIRS+=("$(run_dir $MODEL fp $bs fp16 $attn 1)"); done; done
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
