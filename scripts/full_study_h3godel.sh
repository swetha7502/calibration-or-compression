#!/bin/bash
# FULL STUDY on h3godel (amendment 1, docs/amendment_1.md): one pipeline, stages in order, STOPS AT THE FIRST FAILURE
# (a stage exits non-zero, or its output contains "SYNC FAILED" or "HARD STOP"). Stages:
#   1  determinism   scripts/determinism_recheck.sh   3 identical Qwen2.5-7B arc_easy bs16 runs, bit-identical  (~0.2 h)
#   2a base_qwen     scripts/tasks5_7b.sh             Qwen2.5-7B fp16 sdpa base grid, 5 tasks                   (~1.9 h)
#   2b base_llama    scripts/llama_grid.sh            Llama-3.1-8B fp16 sdpa+eager base grid, 5 tasks           (~3.9 h)
#   3a quant_qwen    scripts/quantize_qwen.sh         10 checkpoints, calibration hash checks on              (~4.9 h)
#   3b quant_llama   scripts/quantize_llama.sh        10 checkpoints, calibration hash checks on              (~5.0 h)
#   4a eval_qwen     scripts/eval_quant_qwen.sh       quantized grid + seeds + ExLlamaV2 + prereg units         (~12.8 h)
#   4b eval_llama    scripts/eval_quant_llama.sh      quantized grid + seeds + prereg units                     (~11.8 h)
#   5a decide        scripts/prereg_decide.sh         registered Holm/BH decision tables                        (~1 min)
#   5b welch         scripts/explore_welch.sh         EXPLORATORY Welch-Satterthwaite (amendment 1, section 6)  (~1 min)
# Each stage keeps its own log (logs/<stage script>_<ts>.log) and resumes where it stopped (finished units skip).
# Preflight (seconds) checks host, driver, CUDA toolkit, registered files, environments, gated model access, other GPU
# jobs and disk space before any GPU work.
#
# Launch:   tmux new -d -s study 'cd ~/projects/quant-noise-floor && scripts/full_study_h3godel.sh'
# Runtime:  ~41 h GPU (measured on h3gauss, same GPU model) + ~30 GB of model downloads at the first stages.
# Resume:   re-run the same command: completed stages finish quickly (their units are skipped).
# Output:   logs/full_study_h3godel_<ts>.log; status table $QNF/results/study_status_<host>.md (+ NFS mirror)

source "$(dirname "$0")/common.sh"
STATUS_MD="$QNF/results/study_status_$HOST.md"
mkdir -p "$QNF/results" "$QNF/tmp"

# ------------------------------------------------------------------ preflight
pf_fail=0
pf() { if eval "$2"; then echo "   ok   $1"; else echo "!! PREFLIGHT FAILED: $1"; pf_fail=1; fi; }
echo "== preflight"
pf "host is h3godel (amendment 1)" '[[ $HOST == h3godel ]]'
pf "driver 595.91.07" '[[ $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1) == 595.91.07 ]]'
pf "CUDA toolkit 13.4 (fixed)" '/usr/local/cuda/bin/nvcc --version | grep -q "release 13.4"'
pf "registered files byte-identical to 5013c30" 'git diff --quiet 5013c30 -- docs/preregistration.md src/prereg_analysis.py'
pf "amendment committed (docs/amendment_1.md)" 'git ls-files --error-unmatch docs/amendment_1.md > /dev/null 2>&1'
pf "clean tree for src/ scripts/ docs/" 'git diff --quiet HEAD -- src scripts docs && [[ -z $(git status --porcelain -- src scripts docs) ]]'
pf "eval env matches uv.lock" '"$UV" sync --frozen --check > /dev/null 2>&1'
pf "quant env matches envs/quant/uv.lock" '(cd envs/quant && UV_PROJECT_ENVIRONMENT=$QNF/venv-quant "$UV" sync --frozen --check > /dev/null 2>&1)'
pf "Hugging Face access to Qwen/Qwen2.5-7B-Instruct and gated meta-llama/Llama-3.1-8B-Instruct" \
   '"$UV" run --frozen python -c "from huggingface_hub import hf_hub_download as h; [h(r, \"config.json\") for r in (\"Qwen/Qwen2.5-7B-Instruct\", \"meta-llama/Llama-3.1-8B-Instruct\")]" > /dev/null 2>&1'
pf "no other quantization/eval/generation job running" '! pgrep -f "src/(quantize|run_eval|run_gen)\.py|scripts/(arm_g|pilot_arm_g)\.sh" > /dev/null'
pf "local disk >= 300 GB free" '[[ $(df --output=avail -BG /var/tmp | tail -1 | tr -dc 0-9) -ge 300 ]]'
pf "NFS mirror >= 200 GB free" '[[ $(df --output=avail -BG "$NFS_ROOT" | tail -1 | tr -dc 0-9) -ge 200 ]]'
if [[ $pf_fail -ne 0 ]]; then echo "!! preflight failed: nothing was run"; exit 2; fi

# ------------------------------------------------------------------ stages
STAGES=(determinism:determinism_recheck base_qwen:tasks5_7b base_llama:llama_grid quant_qwen:quantize_qwen
        quant_llama:quantize_llama eval_qwen:eval_quant_qwen eval_llama:eval_quant_llama decide:prereg_decide
        welch:explore_welch)
declare -A RES DUR CNT
write_status() {
  local st n s                                   # must not clobber the stage loop's variables
  { echo "# Full study on $HOST -- status $(date '+%F %T')"; echo
    echo "| stage | script | result | duration | units done / skipped / OOM / failed |"; echo "|---|---|---|---|---|"
    for st in "${STAGES[@]}"; do n=${st%%:*}; s=${st#*:}
      echo "| $n | $s.sh | ${RES[$n]:-not run} | ${DUR[$n]:-} | ${CNT[$n]:-} |"; done; } > "$STATUS_MD"
  sync_unit "$STATUS_MD" > /dev/null
}
for st in "${STAGES[@]}"; do
  n=${st%%:*}; s=${st#*:}
  echo; echo "==================== stage $n ($s.sh)  $(date '+%F %T')"
  RES[$n]="running"; write_status
  cap="$QNF/tmp/study_$n.out"; t0=$SECONDS
  export STEP_COUNTS_FILE; STEP_COUNTS_FILE=$(mktemp)
  bash "$REPO/scripts/$s.sh" 2>&1 | tee "$cap"; rc=${PIPESTATUS[0]}
  read -r d sk o f < "$STEP_COUNTS_FILE" 2>/dev/null && CNT[$n]="$d / $sk / $o / $f"; rm -f "$STEP_COUNTS_FILE"; unset STEP_COUNTS_FILE
  DUR[$n]="$(( (SECONDS - t0) / 3600 ))h$(( (SECONDS - t0) % 3600 / 60 ))m"
  why=""
  [[ $rc -ne 0 ]] && why="exit $rc"
  grep -q "SYNC FAILED" "$cap" && why="${why:+$why; }SYNC FAILED"
  grep -q "HARD STOP" "$cap" && why="${why:+$why; }HARD STOP"
  if [[ -n $why ]]; then
    RES[$n]="**FAILED** ($why)"; write_status
    stage_log=$(ls -t "$REPO"/logs/${s}_*.log 2>/dev/null | head -1)
    echo; echo "!! PIPELINE STOPPED at stage $n ($s.sh): $why"
    echo "== error lines:"; tr '\r' '\n' < "$cap" | grep -E "^!!|HARD STOP|SYNC FAILED|Traceback|Error" | tail -15
    echo "== last 20 lines of ${stage_log:-$cap}:"; tr '\r' '\n' < "${stage_log:-$cap}" | tail -20
    cat "$STATUS_MD"
    N_FAILED=$((N_FAILED + 1)); finish; exit 1
  fi
  RES[$n]="OK"; write_status
  echo "==================== stage $n: OK  ${DUR[$n]}  units ${CNT[$n]:-n/a}"
done
echo; echo "== FULL STUDY COMPLETE on $HOST"; cat "$STATUS_MD"
finish
