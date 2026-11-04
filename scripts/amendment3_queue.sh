#!/bin/bash
# AMENDMENT 3 queue: GPU cells, then the CPU analysis if its script exists in the main checkout. Survives this session (tmux).
#
# Launch:   tmux new -d -s a3 'cd /var/tmp/smv5809/qnf/a3_worktree && scripts/amendment3_queue.sh'
# Runtime:  ~11.4 GPU-h estimated (~14 h with margin)
# Output:   logs/amendment3_gpu_<ts>.log; send back results/REPORT.md when done

cd "$(dirname "$0")/.."
bash scripts/amendment3_gpu.sh
echo "== amendment3_gpu exit $?  $(date '+%F %T')"
