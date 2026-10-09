#!/bin/bash
# Recheck the fp16 baseline after the eval-env change (added gptqmodel 7.5.0 + compressed-tensors 0.19.0,
# numpy 2.4.6 -> 2.2.6; torch/transformers/lm-eval unchanged). One run of Qwen2.5-7B bs16 sdpa fp16 arc_easy
# (run3), then check_identical against bs16_fp16_sdpa/run1 from the old stack (grid_dev, 2026-10-07).
# Expected: BIT-IDENTICAL. (Quick check already done: Qwen2.5-1.5B bs1, 20 items: 20/20 bit-identical.)
#
# Launch:   tmux new -d -s recheck 'cd ~/projects/quant-noise-floor && scripts/recheck_baseline.sh'
# Runtime:  ~2 min (one 7B run at bs16: ~90 s eval + load).
# Resume:   re-run the same command; a finished run3 is skipped.
# Output:   logs/recheck_baseline_<timestamp>.log; results/_checks/recheck_baseline/old_vs_new_stack.{txt,json}

source "$(dirname "$0")/common.sh"

MODEL=Qwen/Qwen2.5-7B-Instruct
OLD=$(run_dir $MODEL fp 16 fp16 sdpa 1)
NEW=$(run_dir $MODEL fp 16 fp16 sdpa 3)
[[ -f $OLD/metadata.json ]] || { echo "!! reference run missing: $OLD"; exit 1; }

run_config $MODEL fp 16 float16 sdpa arc_easy 3
summarize_runs "$OLD" "$NEW"
run_check old_vs_new_stack "$OLD" "$NEW"

echo "== stack versions (old -> new):"
"$UV" run --frozen python - "$OLD" "$NEW" <<'EOF'
import json, sys
a, b = (json.load(open(f"{d}/metadata.json")) for d in sys.argv[1:])
va, vb = a["versions"], b["versions"]
for k in sorted(set(va) | set(vb)):
    print(f"  {k:20s} {va.get(k)!s:12s} -> {vb.get(k)}{'' if va.get(k) == vb.get(k) else '   (changed)'}")
EOF

backup_results
finish
