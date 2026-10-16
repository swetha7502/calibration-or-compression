#!/bin/bash
# Rebuild both Python environments on this host from the lock files (no GPU; network + CPU only) and check the
# installed versions against the ones the registered (h3gauss) runs recorded.
#   eval env  : uv.lock            -> $QNF/venv        (torch 2.14.1, transformers 5.19.0, lm-eval @ ddd67220, ...)
#   quant env : envs/quant/uv.lock -> $QNF/venv-quant  (torch 2.14.0, transformers 5.17.0, llmcompressor 0.14.0, ...)
# Checks: `uv sync --frozen --check` (every installed package == its lock entry), the registered versions listed
# below, lm-eval's git commit, torch's CUDA runtime and the Python version. CUDA is not initialized (no GPU use).
# Report: $QNF/env_report_<host>.json (synced to the NFS mirror) + this log. Exit 2 on any mismatch.
#
# Launch:   scripts/setup_envs.sh        (or in tmux: tmux new -d -s envs 'cd ~/projects/quant-noise-floor && scripts/setup_envs.sh')
# Runtime:  ~5-15 min (downloads ~6 GB of wheels the first time; torch twice: 2.14.1 and 2.14.0).
# Output:   logs/setup_envs_<timestamp>.log

source "$(dirname "$0")/common.sh"
N_MISMATCH=0

sync_env() {  # NAME PROJECT_DIR VENV
  local name=$1 dir=$2 venv=$3
  echo "== uv sync --frozen: $name  ($dir -> $venv)  $(date +%T)"
  (cd "$dir" && UV_PROJECT_ENVIRONMENT="$venv" "$UV" sync --frozen) || { echo "!! uv sync failed: $name"; exit 2; }
  if (cd "$dir" && UV_PROJECT_ENVIRONMENT="$venv" "$UV" sync --frozen --check) > /dev/null 2>&1; then
    echo "== $name: every installed package matches its lock entry (uv sync --frozen --check)"
  else
    echo "!! $name: environment differs from the lock file:"; (cd "$dir" && UV_PROJECT_ENVIRONMENT="$venv" "$UV" sync --frozen --check 2>&1 | tail -20)
    N_MISMATCH=$((N_MISMATCH + 1))
  fi
}
sync_env eval "$REPO" "$QNF/venv"
sync_env quant "$REPO/envs/quant" "$QNF/venv-quant"

# report_env NAME VENV EXPECTED_JSON -> prints the comparison, writes $QNF/env_<name>_<host>.json, exit 1 on mismatch
report_env() {
  "$2/bin/python" - "$1" "$3" "$QNF/env_${1}_${HOST}.json" <<'EOF'
import json, platform, sys
from importlib import metadata
name, expected, out = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3]
got = {}
for pkg in expected["packages"]:
    try:
        got[pkg] = metadata.version(pkg)
    except metadata.PackageNotFoundError:
        got[pkg] = None
info = {"python": platform.python_version(), "packages": got}
if "lm_eval_commit" in expected:
    d = json.loads(metadata.distribution("lm_eval").read_text("direct_url.json") or "{}")
    info["lm_eval_commit"] = d.get("vcs_info", {}).get("commit_id")
import torch  # no CUDA initialization: version strings only
info["torch_cuda_runtime"] = torch.version.cuda
bad = []
for k, v in expected["packages"].items():
    flag = "" if got[k] == v else "   <-- MISMATCH"
    if flag: bad.append(k)
    print(f"  {name:5s} {k:20s} registered {v:10s} installed {got[k]}{flag}")
for k in ("python", "lm_eval_commit", "torch_cuda_runtime"):
    if k in expected:
        flag = "" if info[k] == expected[k] else "   <-- MISMATCH"
        if flag: bad.append(k)
        print(f"  {name:5s} {k:20s} registered {str(expected[k])[:12]:10s} installed {str(info[k])[:40]}{flag}")
info |= {"expected": expected, "mismatches": bad}
json.dump(info, open(out, "w"), indent=2)
print(f"  {name}: {'ALL MATCH' if not bad else 'MISMATCHES: ' + ', '.join(bad)}")
sys.exit(1 if bad else 0)
EOF
}
# Registered: eval env = versions recorded in the h3gauss run metadata.json (e.g. eval_quant Qwen runs, 2026-10-10);
# quant env = docs/preregistration.md section 1 + the h3gauss recipe.json versions.
EVAL_EXPECTED='{"python": "3.11.17", "torch_cuda_runtime": "13.0",
 "lm_eval_commit": "ddd67220430a2470529f25fd5c05a576ca1057a0",
 "packages": {"torch": "2.14.1", "transformers": "5.19.0", "accelerate": "1.15.0", "bitsandbytes": "0.50.2",
  "lm_eval": "0.4.13", "datasets": "5.1.0", "numpy": "2.2.6", "tokenizers": "0.23.2", "safetensors": "0.8.0",
  "huggingface_hub": "1.33.0", "gptqmodel": "7.5.0", "compressed-tensors": "0.19.0", "triton": "3.8.0"}}'
QUANT_EXPECTED='{"python": "3.11.17", "torch_cuda_runtime": "13.0",
 "packages": {"torch": "2.14.0", "transformers": "5.17.0", "accelerate": "1.15.0", "gptqmodel": "7.5.0",
  "llmcompressor": "0.14.0", "compressed-tensors": "0.19.0", "numpy": "2.2.6", "datasets": "5.0.1",
  "safetensors": "0.8.0", "tokenizers": "0.23.2", "triton": "3.8.0"}}'
echo "== installed vs registered"
report_env eval "$QNF/venv" "$EVAL_EXPECTED" || N_MISMATCH=$((N_MISMATCH + 1))
report_env quant "$QNF/venv-quant" "$QUANT_EXPECTED" || N_MISMATCH=$((N_MISMATCH + 1))
sync_unit "$QNF/env_eval_${HOST}.json"; sync_unit "$QNF/env_quant_${HOST}.json"

echo "== environment check: $([[ $N_MISMATCH -eq 0 ]] && echo 'ALL MATCH' || echo "$N_MISMATCH MISMATCH(ES)")"
N_FAILED=$((N_FAILED + N_MISMATCH))
finish
