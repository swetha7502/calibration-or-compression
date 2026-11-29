#!/bin/bash
# Pack the raw per-item run outputs ($QNF/results, local disk on h3godel) into results/raw_compressed/ for GitHub.
# Launch: scripts/pack_raw_results.sh        (CPU only; ~20-60 min for ~19 GB)
# One tar per top-level results directory, compressed with zstd -19 --long=31 (runs on the same draw share prompts,
# so long-range matching compresses ~30x), split into 45 MB parts (GitHub rejects files > 100 MB, warns > 50 MB).
# v4/_cache/*.npz (item cache for every v4 analysis) is copied as is.
# Restore:  cat results/raw_compressed/NAME.tar.zst.part* | zstd -d --long=31 | tar xf - -C /path/to/qnf/results
set -euo pipefail
cd "$(dirname "$0")/.."
SRC=/var/tmp/smv5809/qnf/results
OUT=results/raw_compressed
mkdir -p "$OUT/v4_cache"
LOG=logs/pack_raw_results_$(date +%Y%m%d_%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
echo "== $(date '+%F %T') packing $SRC -> $OUT"
cp -p "$SRC"/v4/_cache/*.npz "$OUT/v4_cache/"
for e in "$SRC"/*; do
  n=$(basename "$e")
  if [[ -f $e ]]; then cp -p "$e" "$OUT/$n"; continue; fi
  if ls "$OUT/$n.tar.zst.part"* >/dev/null 2>&1; then echo "skip $n (exists)"; continue; fi
  echo "== $(date '+%T') $n ($(du -sh "$e" | cut -f1))"
  tar cf - -C "$SRC" --exclude="v4/_cache" "$n" | nice zstd -19 --long=31 -T12 -q -c | split -b 45m -d -a 3 - "$OUT/$n.tar.zst.part.tmp."
  for p in "$OUT/$n.tar.zst.part.tmp."*; do mv "$p" "${p/.part.tmp./.part}"; done
done
( cd "$OUT" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS )
echo "== $(date '+%F %T') done: $(du -sh "$OUT" | cut -f1)"
