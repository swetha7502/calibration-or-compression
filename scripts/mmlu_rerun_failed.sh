#!/bin/bash
# MMLU: rerun qwen/awq/f0-f2 (batch 4, expandable_segments) with driver controls, then the full analysis. Resumable.
# Launch:  tmux new -d -s mmlu 'cd ~/projects/quant-noise-floor && scripts/mmlu_rerun_failed.sh'     (~2.3 h + ~30 min analysis)
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/amend4_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG="logs/mmlu_rerun_$(date +%Y%m%d_%H%M%S).log"; exec > >(tee -a "$LOG") 2>&1
if pgrep -f "src/[r]un_eval.py|scripts/[m]mlu_run_eval.py|scripts/[v]2_run_eval.py|src/[q]uantize.py" > /dev/null; then echo "!! another GPU job is running"; exit 2; fi
$PY -u scripts/mmlu_rerun_failed.py
mkdir -p results_backup/mmlu && rsync -a $QNF/results/mmlu/ results_backup/mmlu/ && echo "== backup to results_backup/mmlu done"
echo "== mmlu rerun finished $(date '+%F %T %Z')"
