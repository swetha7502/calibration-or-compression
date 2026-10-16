#!/bin/bash
# Pre-registered decision step (docs/preregistration.md): Holm families across both models (H1-H3: 30 units each;
# H4), BH-FDR for secondary metrics, REAL / EQUIVALENT / INCONCLUSIVE tables.
# Needs: results/eval_quant/_prereg/units_qwen.json and results/eval_quant_llama/_prereg/units_llama.json
#        (written at the end of eval_quant_qwen.sh / eval_quant_llama.sh). CPU only, ~1 min.
#
# Launch:   scripts/prereg_decide.sh
# Output:   results/prereg_decision/decision.{md,json}; logs/prereg_decide_<timestamp>.log

source "$(dirname "$0")/common.sh"
PREREG=docs/preregistration.md
git ls-files --error-unmatch $PREREG > /dev/null 2>&1 && git diff --quiet HEAD -- $PREREG \
  || { echo "!! $PREREG missing, uncommitted or modified"; exit 2; }
echo "== pre-registration: $PREREG at commit $(git log -1 --format=%h -- $PREREG)"
U1=$QNF/results/eval_quant/_prereg/units_qwen.json; U2=$QNF/results/eval_quant_llama/_prereg/units_llama.json
for u in $U1 $U2; do [[ -f $u ]] || { echo "!! missing $u"; exit 2; }; done
"$UV" run --frozen python src/prereg_analysis.py decide $U1 $U2 --out $QNF/results/prereg_decision
[[ -d $QNF/results/prereg_decision ]] && sync_unit "$QNF/results/prereg_decision"
backup_results
finish
