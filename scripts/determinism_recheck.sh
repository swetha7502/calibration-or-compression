#!/bin/bash
# Determinism recheck on this host (amendment 1): 3 identical runs of one base cell -- Qwen2.5-7B-Instruct, arc_easy,
# bs16, sdpa, fp16 (the primary cell's configuration) -- must give bit-identical option logliks (check_identical.py
# exit 0). Anything else is a failure: the script exits non-zero.
#
# Launch:   normally as stage 1 of scripts/full_study_h3godel.sh; alone:
#           tmux new -d -s determ 'cd ~/projects/quant-noise-floor && scripts/determinism_recheck.sh'
# Runtime:  ~6 min (3 x ~2 min) + ~15 GB model download on first use.
# Output:   logs/determinism_recheck_<timestamp>.log; results/determinism_<host>/ (+ NFS mirror)

source "$(dirname "$0")/common.sh"

MODEL=Qwen/Qwen2.5-7B-Instruct; TASK=arc_easy; BS=16
export QNF_RESULTS="$QNF/results/determinism_$HOST"
prefetch_model $MODEL
for k in 1 2 3; do run_config $MODEL fp $BS float16 sdpa $TASK $k; done

DIRS=(); for k in 1 2 3; do DIRS+=("$(run_dir $MODEL fp $BS fp16 sdpa $k)"); done
REPORT="$QNF_RESULTS/_checks/bs${BS}_sdpa_x3.txt"
mkdir -p "$(dirname "$REPORT")"
echo "== check_identical (3 runs, must be bit-identical)"
"$UV" run --frozen python src/check_identical.py "${DIRS[@]}" | tee "$REPORT"
if [[ ${PIPESTATUS[0]} -eq 0 ]]; then
  echo "== DETERMINISM OK: 3 runs bit-identical on $HOST"
else
  echo "!! DETERMINISM FAILED on $HOST: the 3 identical runs are not bit-identical (report: $REPORT)"
  N_FAILED=$((N_FAILED + 1))
fi
sync_unit "$REPORT"

export QNF_RESULTS="$QNF/results"
backup_results
finish
