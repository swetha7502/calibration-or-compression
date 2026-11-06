#!/bin/bash
# AMENDMENT 3 (EXPLORATORY), CPU part: waits for the GPU queue (tmux a3), then the 15 task x mode analyses, tables and figures.
#
# Launch:   tmux new -d -s a3post 'cd ~/projects/quant-noise-floor && scripts/amendment3_analyze.sh'
# Runtime:  ~20-60 min CPU after the GPU queue ends
# Output:   $QNF/results/amendment_3/_analysis/, results/tables.md, comparisons.csv and figures/ (+ NFS mirror)

source "$(dirname "$0")/common.sh"
while tmux has-session -t =a3 2>/dev/null; do sleep 60; done   # "=": exact name; plain -t prefix-matches a3post itself
echo "== GPU queue ended $(date '+%F %T')"
OUT=$QNF/results/amendment_3/_analysis
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
job() {
  [[ -f $OUT/a3_$1_$2.json ]] && { echo "-- SKIP $1 $2 (exists)"; return; }
  "$UV" run --frozen python src/a3_analysis.py --task "$1" --mode "$2" --out "$OUT" || echo "!! a3_analysis failed: $1 $2"
}
pids=()   # wait on these only: a bare `wait` also waits for the logging tee from common.sh, which never exits
for t in hellaswag boolq arc_easy piqa openbookqa; do for m in raw raw_corrected token; do
  job "$t" "$m" &
  pids+=($!)
  (( ${#pids[@]} == 5 )) && { wait "${pids[@]}"; pids=(); }
done; done
[[ ${#pids[@]} -gt 0 ]] && wait "${pids[@]}"
"$QNF/venv-report/bin/python" src/a3_report.py --analysis "$OUT" --out "$REPO/results" || echo "!! a3_report failed"
sync_unit "$OUT"
finish
