#!/bin/bash
# MMLU launcher: sanity checks, then the scheduler (timing run, per-model full/sub decision, 48 runs, analysis). Resumable.
# Launch:   tmux new -d -s mmlu 'cd ~/projects/quant-noise-floor && scripts/mmlu_run_all.sh'
# Progress: cat results/mmlu/status.json ; tmux attach -t mmlu ; log: logs/mmlu_<ts>.log ; decisions: notes/log.md
# Stop safely: tmux kill-session -t mmlu  (the running cell is discarded; completed cells are kept; relaunch resumes)
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/amend4_env.sh
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
LOG="logs/mmlu_$(date +%Y%m%d_%H%M%S).log"; exec > >(tee -a "$LOG") 2>&1
echo "== mmlu launcher started $(date '+%F %T %Z') host=$(hostname) kernel module: $(head -1 /proc/driver/nvidia/version | cut -c40-80)"
if pgrep -f "src/[r]un_eval.py|scripts/[a]mend[45]_run_eval.py|scripts/[v]2_run_eval.py|scripts/[m]mlu_run_eval.py|src/[q]uantize.py" > /dev/null; then echo "!! another GPU job is running"; exit 2; fi
echo "- $(date '+%F %T') — [mmlu launcher] started (log $LOG); running sanity checks" >> notes/log.md
if ! $PY scripts/mmlu_sanity.py; then echo "- $(date '+%F %T') — [mmlu launcher] SANITY FAILED, aborted" >> notes/log.md; exit 1; fi
echo "- $(date '+%F %T') — [mmlu launcher] sanity checks passed; starting the scheduler" >> notes/log.md
$PY -u scripts/mmlu_scheduler.py
echo "== mmlu launcher finished $(date '+%F %T %Z')"
mkdir -p results_backup/mmlu && rsync -a $QNF/results/mmlu/ results_backup/mmlu/ && echo "== backup to results_backup/mmlu done"
