#!/bin/bash
# GPTQ W3 positive control: quantize Qwen2.5-7B then Llama-3.1-8B (seed 0, same calibration), validate with src/check_quant.py.
# Launch:  tmux new -d -s w3q 'cd ~/projects/quant-noise-floor && scripts/v2_quantize_w3.sh'      (~40-60 min)
set -uo pipefail
cd "$(dirname "$0")/.."
QNF=/var/tmp/smv5809/qnf; KC=$QNF/kernel_cache/$(hostname -s)
export HF_HOME=$QNF/hf_home CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export GPTQMODEL_TORCH_EXTENSIONS_DIR=$KC/gptqmodel_torch_extensions GPTQMODEL_CACHE_DIR=$KC/gptqmodel TORCH_EXTENSIONS_DIR=$KC/torch_extensions TRITON_CACHE_DIR=$KC/triton_cache TRITON_HOME=$KC/triton_home
LOG=logs/w3_quantize_$(date +%Y%m%d_%H%M%S).log; exec > >(tee -a "$LOG") 2>&1
for spec in "/var/tmp/smv5809/qnf/hf_home/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 qwen2.5-7b $QNF/checkpoints/gptq3_s0" "/var/tmp/smv5809/qnf/hf_home/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659 llama3.1-8b $QNF/checkpoints/llama3.1-8b/gptq3_s0"; do
  read -r MODEL TAG OUT <<< "$spec"
  CAL=$QNF/calib/c4_${TAG}_n128_l2048_s0.json
  want=$(grep "c4_${TAG}_n128_l2048_s0.json" scripts/calib_registered_sha256.tsv | cut -f2)
  got=$(python3 -c "import json;print(json.load(open('$CAL'))['tokens_sha256'][:16])")
  [[ $want == "$got" ]] || { echo "!! calibration hash mismatch for $CAL ($got vs $want)"; exit 2; }
  echo "== $TAG: calibration $CAL tokens_sha256 prefix $got (registered)"
  if [[ -f $OUT/recipe.json ]]; then echo "-- $OUT exists, skipping quantization"; else
    mkdir -p "$OUT"; QLOG="$OUT/quantize.log"
    (cd envs/quant && UV_PROJECT_ENVIRONMENT=$QNF/venv-quant UV_CACHE_DIR=$QNF/uv_cache CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=7.5 \
       PATH="/usr/local/cuda/bin:$PATH" TMPDIR=$QNF/tmp ~/.local/bin/uv run --frozen python ../../scripts/v2_quantize_w3.py --seed 0 --model $MODEL --calib $CAL --out $OUT) 2>&1 | tee "$QLOG" | grep -vE "^\s*$" | tail -5
  fi
  UV_PROJECT_ENVIRONMENT=$QNF/venv ~/.local/bin/uv run --frozen python src/check_quant.py --method gptq --log "$OUT/quantize.log" --ckpt "$OUT" && echo "== $TAG W3 check_quant: VALID"
  python3 -c "import json;q=json.load(open('$OUT/config.json'))['quantization_config'];print('== $TAG config bits',q.get('bits'),'group',q.get('group_size'),'sym',q.get('sym'),'desc_act',q.get('desc_act'))"
done
echo "== W3 QUANTIZATION DONE $(date '+%F %T')"
