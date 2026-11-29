#!/bin/bash
# v4 analyses (CPU only). Usage: scripts/v4_analysis.sh [noglmm]   Reruns everything from the item cache; ~8 min + GLMM (cached per cell, ~2 min each).
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/amend4_env.sh
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
VP="${VP:-nice taskset -c 2-15 $QNF/venv-v4/bin/python}"   # override: VP=~/qnf-venv/bin/python scripts/v4_analysis.sh
fail=0
step() { echo "== $(date '+%T') $*"; $VP "analysis/$1" "${@:2}" 2>&1 | grep -v "PyTorch was not found"; [[ ${PIPESTATUS[0]} == 0 ]] || { echo "!! FAILED $1"; echo "- $(date '+%F %T') — [v4 analysis] step $1 FAILED" >> notes/log.md; fail=1; }; }
step v4_core.py; step v4_a2_letters.py; step v4_a3_margin.py; step v4_a6_overlap.py; step v4_a8_calibration.py; step v4_a9_recipe.py
step v4_sensitivity.py; step v4_direction.py; step v4_direction_report.py; step v4_figures.py; step v4_report.py
if [[ ${1:-} != noglmm ]]; then step v4_a4_glmm.py; step v4_report.py; fi
echo "- $(date '+%F %T') — [v4 analysis] finished (fail=$fail, mode ${1:-full})" >> notes/log.md
exit $fail
