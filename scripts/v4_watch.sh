#!/bin/bash
# Reruns the v4 analyses when a GPU block (b1-b4) completes and once after the queue ends. Time limit 70 h; exits when the v4 tmux session is gone and the last analysis is done.
# Launch: tmux new -d -s v4an 'cd ~/projects/quant-noise-floor && scripts/v4_watch.sh'
set -uo pipefail
cd "$(dirname "$0")/.."
LOG="logs/v4_analysis_$(date +%Y%m%d_%H%M%S).log"; exec > >(tee -a "$LOG") 2>&1
end=$((SECONDS + 70*3600)); last="none"
sig() { python3 -c "import json;s=json.load(open('results/v4/status.json'));print(' '.join(b for b,v in s['blocks'].items() if v['done']==v['total']) or 'start')"; }
while (( SECONDS < end )); do
  if tmux has-session -t =v4 2>/dev/null; then alive=1; else alive=0; fi
  s=$(sig)
  if [[ "$s" != "$last" || $alive == 0 ]]; then echo "== $(date '+%F %T') blocks done: $s (queue alive=$alive)"; if [[ $last == none ]] && [[ $s == start ]]; then scripts/v4_analysis.sh noglmm; else scripts/v4_analysis.sh; fi; last="$s"; fi
  if [[ $alive == 0 ]]; then break; fi
  sleep 120
done
echo "- $(date '+%F %T') — [v4 watch] ended" >> notes/log.md
