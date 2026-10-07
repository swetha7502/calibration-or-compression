# Shared setup for experiment scripts. Source it; don't run it.
# Sets env vars, opens the log, and defines run_config / run_check / backup_results.

set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
QNF=/var/tmp/smv5809/qnf                       # local-disk data root

export HF_HOME="$QNF/hf_home"
export QNF_RESULTS="$QNF/results"
export UV_PROJECT_ENVIRONMENT="$QNF/venv"       # venv on local disk (NFS makes lm-eval startup hang)
export UV_CACHE_DIR="$QNF/uv_cache"
export CUBLAS_WORKSPACE_CONFIG=:4096:8          # run_eval.py also sets this + use_deterministic_algorithms
export PYTHONHASHSEED=0
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_PROGRESS_BARS=1

UV="$HOME/.local/bin/uv"
SCRIPT_NAME="$(basename "$0" .sh)"
mkdir -p "$REPO/logs"
LOG="$REPO/logs/${SCRIPT_NAME}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
cd "$REPO"

LIMIT="${LIMIT:-}"          # smoke tests only, e.g. LIMIT=5; adds _limit{N} to run dirs
N_DONE=0; N_SKIPPED=0; N_FAILED=0

echo "== $SCRIPT_NAME  started $(date '+%F %T')  host=$(hostname)  log=$LOG"
echo "== repo commit $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src scripts || echo ' (DIRTY src/scripts)')"
nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv,noheader

# Mirror of run_eval.py:run_dir_for() — keep in sync.
run_dir() {  # model method bs dtype_short attn run_id
  local d="$QNF_RESULTS/${1//\//__}/$2/bs$3_$4_$5"
  [[ -n "$LIMIT" ]] && d+="_limit$LIMIT"
  echo "$d/run$6"
}

declare -A DTYPE_SHORT=([float16]=fp16 [bfloat16]=bf16 [float32]=fp32)

# run_config MODEL METHOD BATCH DTYPE ATTN TASKS RUN_ID
# Skips if metadata.json exists (written last => run completed). Re-runs partial dirs with --overwrite.
run_config() {
  local model=$1 method=$2 bs=$3 dtype=$4 attn=$5 tasks=$6 k=$7
  local dir; dir=$(run_dir "$model" "$method" "$bs" "${DTYPE_SHORT[$dtype]}" "$attn" "$k")
  local tag="$method bs$bs $dtype $attn run$k"
  if [[ -f "$dir/metadata.json" ]]; then
    echo "-- SKIP  $tag (exists: $dir)"; N_SKIPPED=$((N_SKIPPED + 1)); return 0
  fi
  local extra=()
  [[ -d "$dir" ]] && { echo "-- partial dir found, overwriting: $dir"; extra+=(--overwrite); }
  [[ -n "$LIMIT" ]] && extra+=(--limit "$LIMIT")
  echo "-- START $tag  $(date +%T)"
  local t0=$SECONDS
  if "$UV" run --frozen python src/run_eval.py --model "$model" --method "$method" --batch_size "$bs" \
       --dtype "$dtype" --attn_impl "$attn" --tasks "$tasks" --run_id "$k" "${extra[@]}"; then
    echo "-- DONE  $tag  $((SECONDS - t0))s"; N_DONE=$((N_DONE + 1))
  else
    echo "-- FAILED $tag  (exit $?)"; N_FAILED=$((N_FAILED + 1))
  fi
}

# run_check NAME REF_DIR OTHER_DIR... — writes report to $QNF_RESULTS/_checks/$SCRIPT_NAME/NAME.{txt,json}
run_check() {
  local name=$1; shift
  local out="$QNF_RESULTS/_checks/$SCRIPT_NAME${LIMIT:+_limit$LIMIT}"
  mkdir -p "$out"
  echo "== check: $name"
  "$UV" run --frozen python src/check_identical.py "$@" | tee "$out/$name.txt"
  "$UV" run --frozen python src/check_identical.py --json "$@" > "$out/$name.json"
  return 0  # non-identical is a result, not an error
}

# backup_results — rsync local-disk results to results_backup/ in the repo (NFS = different disk).
backup_results() {
  mkdir -p "$REPO/results_backup"
  rsync -a "$QNF_RESULTS/" "$REPO/results_backup/" && echo "== backed up results to $REPO/results_backup/"
}

finish() {
  echo "== $SCRIPT_NAME finished $(date '+%F %T')  done=$N_DONE skipped=$N_SKIPPED failed=$N_FAILED"
  echo "== log: $LOG"
  [[ $N_FAILED -eq 0 ]]
}
