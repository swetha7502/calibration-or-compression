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

# Host-local GPU kernel caches, keyed by hostname (never the NFS ~/.cache/gptqmodel or ~/.triton: they hold h3gauss
# builds; kernels are rebuilt per host). GPTQModel: GPTQMODEL_TORCH_EXTENSIONS_DIR = root of its torch.ops JIT
# extensions (gptqmodel/utils/cpp.py), GPTQMODEL_CACHE_DIR = its other caches; torch and Triton: their own vars.
HOST=$(hostname -s)
KC="$QNF/kernel_cache/$HOST"
export GPTQMODEL_TORCH_EXTENSIONS_DIR="$KC/gptqmodel_torch_extensions" GPTQMODEL_CACHE_DIR="$KC/gptqmodel"
export TORCH_EXTENSIONS_DIR="$KC/torch_extensions" TRITON_CACHE_DIR="$KC/triton_cache" TRITON_HOME="$KC/triton_home"
mkdir -p "$GPTQMODEL_TORCH_EXTENSIONS_DIR" "$GPTQMODEL_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$TRITON_HOME"

# NFS mirror of the outputs written under $QNF (checkpoints, calibration sets, load tests, results, _prereg/,
# prereg_decision/), per host. Each unit is synced as soon as it completes (sync_unit) and checksum-verified.
# results_backup/ in the repo is the archive of the h3gauss runs (superseded) and is no longer written.
NFS_ROOT="${QNF_NFS:-$HOME/qnf_nfs/$HOST}"
SYNC_LOG="$NFS_ROOT/_sync.log"
mkdir -p "$NFS_ROOT/_manifests" && touch "$SYNC_LOG" || { echo "!! NFS mirror $NFS_ROOT not writable"; exit 2; }
N_SYNC_FAIL=0

UV="$HOME/.local/bin/uv"
SCRIPT_NAME="$(basename "$0" .sh)"
mkdir -p "$REPO/logs"
LOG="$REPO/logs/${SCRIPT_NAME}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
cd "$REPO"

LIMIT="${LIMIT:-}"          # smoke tests only, e.g. LIMIT=5; adds _limit{N} to run dirs
N_DONE=0; N_SKIPPED=0; N_FAILED=0; N_OOM=0

echo "== $SCRIPT_NAME  started $(date '+%F %T')  host=$(hostname)  log=$LOG"
echo "== repo commit $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src scripts || echo ' (DIRTY src/scripts)')"
nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv,noheader
echo "== host $HOST  CUDA toolkit: $(/usr/local/cuda/bin/nvcc --version 2>/dev/null | grep -o 'release [0-9.]*')  NFS mirror: $NFS_ROOT  kernel caches: $KC"

# Mirror of run_eval.py:run_dir_for() — keep in sync.
run_dir() {  # model method bs dtype_short attn run_id [gptq_kernel] [model_label]
  local label=${8:-${1//\//__}}
  local d="$QNF_RESULTS/$label/$2${7:+_$7}/bs$3_$4_$5"
  [[ -n "$LIMIT" ]] && d+="_limit$LIMIT"
  echo "$d/run$6"
}

declare -A DTYPE_SHORT=([float16]=fp16 [bfloat16]=bf16 [float32]=fp32)

# run_config MODEL METHOD BATCH DTYPE ATTN TASKS RUN_ID [GPTQ_KERNEL] [MODEL_LABEL]
# MODEL_LABEL names the results dir instead of the model path (use it for local checkpoints).
# GPTQ_KERNEL (exllamav2|triton) is required for prequant GPTQ checkpoints, never AUTO.
# Skips if metadata.json exists (written last => run completed). Re-runs partial dirs with --overwrite.
# Out of memory: run_eval.py writes FAILED_OOM.json and exits 3 -> counted as FAILED_OOM, the script continues.
# A cell already marked FAILED_OOM is skipped on resume (OOM is deterministic); RETRY_OOM=1 retries it.
run_config() {
  local model=$1 method=$2 bs=$3 dtype=$4 attn=$5 tasks=$6 k=$7 kernel=${8:-} label=${9:-}
  local dir; dir=$(run_dir "$model" "$method" "$bs" "${DTYPE_SHORT[$dtype]}" "$attn" "$k" "$kernel" "$label")
  local tag="${label:+$label }$method${kernel:+_$kernel} bs$bs $dtype $attn $tasks run$k"
  if [[ -f "$dir/metadata.json" ]]; then
    echo "-- SKIP  $tag (exists: $dir)"; N_SKIPPED=$((N_SKIPPED + 1)); return 0
  fi
  if [[ -f "$dir/FAILED_OOM.json" && -z "${RETRY_OOM:-}" ]]; then
    echo "-- SKIP  $tag (FAILED_OOM earlier: $dir; RETRY_OOM=1 to retry)"; N_OOM=$((N_OOM + 1)); return 0
  fi
  local extra=()
  [[ -d "$dir" ]] && { echo "-- partial dir found, overwriting: $dir"; extra+=(--overwrite); }
  [[ -n "$LIMIT" ]] && extra+=(--limit "$LIMIT")
  [[ -n "$kernel" ]] && extra+=(--gptq_kernel "$kernel")
  [[ -n "$label" ]] && extra+=(--model_label "$label")
  [[ -n "${EVAL_EXTRA:-}" ]] && read -ra _ee <<< "$EVAL_EXTRA" && extra+=("${_ee[@]}")   # amendment 3 conditions
  echo "-- START $tag  $(date +%T)"
  local t0=$SECONDS
  "$UV" run --frozen python src/run_eval.py --model "$model" --method "$method" --batch_size "$bs" \
       --dtype "$dtype" --attn_impl "$attn" --tasks "$tasks" --run_id "$k" "${extra[@]}"
  local rc=$?
  if [[ $rc -eq 0 ]]; then
    echo "-- DONE  $tag  $((SECONDS - t0))s"; N_DONE=$((N_DONE + 1))
    sync_unit "$dir"
  elif [[ $rc -eq 3 ]]; then
    echo "!! FAILED_OOM $tag  $((SECONDS - t0))s  (marker: $dir/FAILED_OOM.json)"; N_OOM=$((N_OOM + 1))
    sync_unit "$dir"
  else
    echo "-- FAILED $tag  (exit $rc)"; N_FAILED=$((N_FAILED + 1))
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

# sync_unit PATH — copy one completed unit (file or dir under $QNF) to the same relative path under $NFS_ROOT and
# verify it: sha256 of every source file must equal the NFS copy's (one retry with rsync --checksum). Logs
# "SYNC OK <rel> files=N manifest=<sha16>" to stdout and $SYNC_LOG, keeps the per-file sums in
# $NFS_ROOT/_manifests/<rel>.sha256. Failure: "!! SYNC FAILED", counted in N_SYNC_FAIL (script exits non-zero).
_sums() {  # DIR FILELIST -> sha256sum lines for FILELIST relative to DIR
  (cd "$1" && printf '%s' "$2" | xargs -r -d '\n' sha256sum 2>&1)
}
sync_unit() {
  local src=${1%/} t0=$SECONDS rel dst files a b attempt
  case $src in "$QNF"/*) ;; *) echo "!! SYNC FAILED $src: not under $QNF"; N_SYNC_FAIL=$((N_SYNC_FAIL + 1)); return 1;; esac
  [[ -e $src ]] || { echo "!! SYNC FAILED $src: missing"; N_SYNC_FAIL=$((N_SYNC_FAIL + 1)); return 1; }
  rel=${src#"$QNF"/}; dst="$NFS_ROOT/$rel"
  for attempt in 1 2; do
    local ck=(); [[ $attempt -eq 2 ]] && ck=(--checksum)
    if [[ -d $src ]]; then
      mkdir -p "$dst" && rsync -a "${ck[@]}" --exclude '.offload_*' "$src/" "$dst/"
      files=$(cd "$src" && find . -type f ! -path '*/.offload_*' | LC_ALL=C sort)
      a=$(_sums "$src" "$files"); b=$(_sums "$dst" "$files")
    else
      mkdir -p "$(dirname "$dst")" && rsync -a "${ck[@]}" "$src" "$dst"
      files=$(basename "$src")
      a=$(_sums "$(dirname "$src")" "$files"); b=$(_sums "$(dirname "$dst")" "$files")
    fi
    [[ "$a" == "$b" ]] && break
  done
  if [[ "$a" == "$b" ]]; then
    local n=0 m; [[ -n $files ]] && n=$(printf '%s\n' "$files" | wc -l)
    m=$(printf '%s\n' "$a" | sha256sum | cut -c1-16)
    mkdir -p "$(dirname "$NFS_ROOT/_manifests/$rel")" && printf '%s\n' "$a" > "$NFS_ROOT/_manifests/$rel.sha256"
    echo "== SYNC OK $rel  files=$n  manifest=$m  $((SECONDS - t0))s"
    echo "$(date '+%F %T') $HOST SYNC OK $rel files=$n manifest=$m" >> "$SYNC_LOG"
  else
    local bad; bad=$(diff <(printf '%s\n' "$a") <(printf '%s\n' "$b") | grep -c '^<')
    echo "!! SYNC FAILED $rel: $bad file(s) differ between $QNF and $NFS_ROOT after 2 attempts"
    echo "$(date '+%F %T') $HOST SYNC FAILED $rel ($bad files differ)" >> "$SYNC_LOG"
    N_SYNC_FAIL=$((N_SYNC_FAIL + 1)); return 1
  fi
}

# backup_results — catch-all at the end of a script: sync + verify the whole local results tree to the NFS mirror
# (individual cells, checkpoints and analyses are already synced as they complete).
backup_results() {
  [[ -d $QNF/results ]] && sync_unit "$QNF/results"
}

# prefetch_model MODEL — download weights before timing anything (download time would land in wallclock_load_s).
prefetch_model() {
  echo "== prefetch $1  $(date +%T)"
  "$UV" run --frozen python -c "import sys; from huggingface_hub import snapshot_download as s; print(s(sys.argv[1]))" "$1" \
    || { echo "!! prefetch of $1 failed"; exit 1; }
}

# summarize_runs RUN_DIR... — one line per run (time, peak mem, accuracy, non-finite logliks).
# Prints '!! NONFINITE' for any run with NaN/inf logliks and sets N_NONFINITE.
N_NONFINITE=0
summarize_runs() {
  echo "== run summary"
  local out
  out=$("$UV" run --frozen python - "$@" <<'EOF'
import json, sys
from pathlib import Path
bad = 0
for d in map(Path, sys.argv[1:]):
    f = d / "metadata.json"
    if not f.exists():
        oom = d / "FAILED_OOM.json"
        print(f"  !! FAILED_OOM  {'/'.join(d.parts[-2:])}" if oom.exists() else f"  MISSING  {d}"); continue
    m = json.loads(f.read_text())
    res = json.loads((d / "results.json").read_text())["results"]
    acc = " ".join(f"{t}:acc={r.get('acc,none', float('nan')):.4f}" for t, r in res.items())
    nf = sum(m["n_nonfinite_logliks"].values())
    bad += nf > 0
    print(f"  {'!! NONFINITE ' if nf else ''}{'/'.join(d.parts[-2:])}: eval={m['wallclock_eval_s']}s "
          f"load={m['wallclock_load_s']}s peak_mem={m['peak_gpu_mem_gb']}GB {acc} nonfinite={m['n_nonfinite_logliks']}")
print(f"N_NONFINITE={bad}")
EOF
)
  echo "$out" | grep -v '^N_NONFINITE='
  N_NONFINITE=$(echo "$out" | sed -n 's/^N_NONFINITE=//p')
  [[ ${N_NONFINITE:-0} -gt 0 ]] && echo "!! $N_NONFINITE run(s) have NaN/inf logliks; analyze.py drops those items from ALL runs"
  return 0
}

finish() {
  echo "== $SCRIPT_NAME finished $(date '+%F %T')  done=$N_DONE skipped=$N_SKIPPED failed_oom=$N_OOM failed=$N_FAILED sync_failed=$N_SYNC_FAIL"
  [[ $N_SYNC_FAIL -gt 0 ]] && echo "!! $N_SYNC_FAIL NFS sync(s) FAILED: see $SYNC_LOG; the local copies under $QNF are the only good ones"
  N_FAILED=$((N_FAILED + N_SYNC_FAIL))      # a failed sync fails the script (and counts as failed for wrapper totals)
  # When run as a step of a wrapper script (overnight_*.sh), hand the cell counts back to it.
  [[ -n "${STEP_COUNTS_FILE:-}" ]] && echo "$N_DONE $N_SKIPPED $N_OOM $N_FAILED" > "$STEP_COUNTS_FILE"
  echo "== log: $LOG"
  [[ $N_FAILED -eq 0 ]]
}
