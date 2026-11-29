#!/bin/bash
# v4 GPU queue: b1 option shifts, b2 cloze, b3 format templates, b4 public GPTQ / W3 (67 MMLU runs, batch 4). Resumable.
# Launch:   tmux new -d -s v4 'cd ~/projects/quant-noise-floor && scripts/v4_run_all.sh'        (~14-18 h; deadline 2026-11-27 09:00 ET)
# Progress: cat results/v4/status.json ; tmux attach -t v4 ; log logs/v4_<ts>.log ; decisions in notes/log.md
# Stop:     tmux kill-session -t v4   (the running cell is discarded, finished cells are kept; relaunch resumes and retries failures)
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/amend4_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG="logs/v4_$(date +%Y%m%d_%H%M%S).log"; exec > >(tee -a "$LOG") 2>&1
echo "== v4 started $(date '+%F %T %Z') host=$(hostname)"
if pgrep -f "src/[r]un_eval.py|scripts/[a]mend[45]_run_eval.py|scripts/[v][24]_run_eval.py|scripts/[m]mlu_run_eval.py|src/[q]uantize.py" > /dev/null; then echo "!! another GPU job is running"; exit 2; fi
$PY scripts/v4_smoke_check.py || { echo "!! smoke check failed"; exit 1; }
$PY -u scripts/v4_scheduler.py
mkdir -p results_backup/v4 && rsync -a $QNF/results/v4/ results_backup/v4/ --exclude _cache && echo "== backup to results_backup/v4 done"
echo "== v4 finished $(date '+%F %T %Z')"
