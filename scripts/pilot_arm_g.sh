#!/bin/bash
# Arm G PILOT (amendment 2, exploratory): one bs1 greedy cell of Qwen2.5-7B-Instruct (fp16, sdpa, determinism flags on)
# on the first 50 items of the fixed GSM8K-500 order, max_new_tokens 1024. Reports wall-clock, generated tokens,
# truncations, items with NaN/inf logits, and a projected GPU-hour total for the full arm G (12 cells) and G2.
# Optional PROBE_BS64=1: also time one bs64 greedy batch (the first 64 items) to replace the batched-cell assumption
# with a measurement. Pilot outputs are separate (results/arm_g_pilot/) and are NOT arm G data.
# Refuses to start while another GPU job (registered pipeline, evals, quantization, generation) is running.
#
# Launch:   tmux new -d -s pilotg 'cd ~/projects/quant-noise-floor && scripts/pilot_arm_g.sh'
#           (with the probe: tmux new -d -s pilotg 'cd ~/projects/quant-noise-floor && PROBE_BS64=1 scripts/pilot_arm_g.sh')
# Runtime:  ~10-30 min (50 sequential bs1 generations of up to 1024 tokens on 7B fp16, ~20-40 tok/s) + ~15 GB model
#           download on first use; the bs64 probe adds ~5-15 min.
# Output:   logs/pilot_arm_g_<timestamp>.log (send this back); results/arm_g_pilot/ (+ NFS mirror)

if pgrep -f "src/(quantize|run_eval|run_gen)\.py|scripts/full_study_h3godel\.sh" > /dev/null; then
  echo "!! another GPU job is running; launch the pilot after it finishes"; exit 2
fi
source "$(dirname "$0")/common.sh"
MODEL=Qwen/Qwen2.5-7B-Instruct
ROOT="$QNF/results/arm_g_pilot"
prefetch_model $MODEL

pilot_cell() {  # BS LIMIT
  local d="$ROOT/${MODEL//\//__}/fp_greedy/bs$1_fp16_sdpa_limit$2/run1"
  if [[ -f $d/metadata.json ]]; then echo "-- SKIP pilot bs$1 limit$2 (exists)"; N_SKIPPED=$((N_SKIPPED + 1)); else
    echo "-- START pilot bs$1 limit$2  $(date +%T)"
    "$UV" run --frozen python src/run_gen.py --model $MODEL --dtype float16 --batch_size $1 --decoding greedy \
      --max_new_tokens 1024 --limit $2 --results_root "$ROOT" $([[ -d $d ]] && echo --overwrite)
    local rc=$?
    [[ $rc -eq 3 ]] && { echo "!! FAILED_OOM pilot bs$1"; N_OOM=$((N_OOM + 1)); return; }
    [[ $rc -ne 0 ]] && { echo "!! FAILED pilot bs$1 (exit $rc)"; N_FAILED=$((N_FAILED + 1)); return; }
    N_DONE=$((N_DONE + 1))
  fi
  sync_unit "$d"
}
pilot_cell 1 50
[[ -n "${PROBE_BS64:-}" ]] && pilot_cell 64 64

echo "== pilot report and projection"
"$UV" run --frozen python - "$ROOT/${MODEL//\//__}/fp_greedy" <<'EOF'
import json, sys
from pathlib import Path
import numpy as np
root = Path(sys.argv[1])
m1 = json.loads((root / "bs1_fp16_sdpa_limit50/run1/metadata.json").read_text())
lens = np.array([r["n_gen_tokens"] for r in map(json.loads, open(root / "bs1_fp16_sdpa_limit50/run1/generations.jsonl"))])
tau1 = m1["wallclock_gen_s"] / m1["n_gen_tokens"]                    # s per generated token at bs1
print(f"  pilot bs1 greedy, 50 items: gen {m1['wallclock_gen_s']:.0f} s, load {m1['wallclock_load_s']:.0f} s, "
      f"{m1['n_gen_tokens']} tokens ({m1['tokens_per_s']} tok/s), mean/median/max length {lens.mean():.0f}/{np.median(lens):.0f}/{lens.max()}, "
      f"truncated at 1024: {m1['n_truncated']}, items with NaN/inf logits: {m1['n_nonfinite_items']}, "
      f"acc (boxed) {m1['acc_boxed']:.3f}, peak mem {m1['peak_gpu_mem_gb']} GB")
rng = np.random.default_rng(0)
def e_max(b):  # expected longest generation in a batch of b items (a batch runs until its longest item stops)
    return float(np.mean([rng.choice(lens, size=b).max() for _ in range(2000)]))
probe = root / "bs64_fp16_sdpa_limit64/run1/metadata.json"
if probe.exists():
    m64 = json.loads(probe.read_text())
    step64 = m64["wallclock_gen_s"] / max(e_max(64), 1)
    alpha = max(step64 / tau1 - 1, 0) / 64                             # measured per-step slowdown per extra row
    src = f"measured bs64 batch ({m64['wallclock_gen_s']:.0f} s for 64 items, NaN/inf items {m64['n_nonfinite_items']})"
else:
    alpha = 1 / 32                                                     # ASSUMPTION: per-step time grows ~ (1 + b/32)
    src = "ASSUMPTION per-step time(b) = per-step time(1) x (1 + b/32) (decode memory-bound); run PROBE_BS64=1 to measure"
def cell_hours(b, n=500, tau=tau1):
    if b == 1:
        return n * lens.mean() * tau / 3600
    return (n / b) * e_max(b) * tau * (1 + alpha * b) / 3600
h = {b: cell_hours(b) for b in (1, 16, 64)}
total_g = 4 * sum(h.values())                                          # 4 decodings (greedy + 3 seeds) per batch size
print(f"  projection basis: bs1 measured; bs16/bs64: {src}")
for b in (1, 16, 64):
    print(f"    7B one cell bs{b}: {h[b]:.2f} h   x4 decodings = {4 * h[b]:.2f} h")
print(f"  ARM G total (12 cells, 7B fp16): ~{total_g:.1f} GPU-h (+ ~1 min model load per cell)")
# G2: 1.5B (~1/4 the per-token cost of 7B at bs1 on this GPU, assumed); fp32 ~2x fp16; greedy, bs {1, 64}, 2 dtypes
g2 = sum(cell_hours(b, tau=tau1 * 0.25 * f) for b in (1, 64) for f in (1.0, 2.0))
print(f"  G2 (optional, 1.5B fp16 vs fp32, greedy, bs 1/64): ~{g2:.1f} GPU-h (ASSUMED 1.5B = 0.25x 7B per token, fp32 = 2x fp16)")
EOF
backup_results
finish
