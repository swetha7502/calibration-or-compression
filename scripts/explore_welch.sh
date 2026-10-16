#!/bin/bash
# EXPLORATORY, POST HOC (amendment 1, section 6): Welch-Satterthwaite sensitivity analysis of the seed-mean dECE CIs,
# from the registered units files. CPU only, ~seconds. Not confirmatory; the registered decisions are prereg_decide.sh's.
#
# Launch:   normally as the last stage of scripts/full_study_h3godel.sh; alone: scripts/explore_welch.sh
# Output:   results/exploratory_welch/welch_satterthwaite.{md,json} (+ NFS mirror); logs/explore_welch_<timestamp>.log

source "$(dirname "$0")/common.sh"
U1=$QNF/results/eval_quant/_prereg/units_qwen.json; U2=$QNF/results/eval_quant_llama/_prereg/units_llama.json
for u in $U1 $U2; do [[ -f $u ]] || { echo "!! missing $u"; exit 2; }; done
OUT=$QNF/results/exploratory_welch
"$UV" run --frozen python src/explore_welch.py $U1 $U2 --out $OUT || { echo "!! explore_welch.py failed"; exit 1; }
sync_unit "$OUT"
backup_results
finish
