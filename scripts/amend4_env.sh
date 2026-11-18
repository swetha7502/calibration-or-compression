# Amendment 4: shared environment (sourced). Same variables as scripts/common.sh, without any git command.
QNF=/var/tmp/smv5809/qnf
export HF_HOME="$QNF/hf_home" UV_PROJECT_ENVIRONMENT="$QNF/venv" UV_CACHE_DIR="$QNF/uv_cache"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
KC="$QNF/kernel_cache/$(hostname -s)"
export GPTQMODEL_TORCH_EXTENSIONS_DIR="$KC/gptqmodel_torch_extensions" GPTQMODEL_CACHE_DIR="$KC/gptqmodel"
export TORCH_EXTENSIONS_DIR="$KC/torch_extensions" TRITON_CACHE_DIR="$KC/triton_cache" TRITON_HOME="$KC/triton_home"
PY="$QNF/venv/bin/python"
A4="$QNF/results/amendment_4"
CK="$QNF/checkpoints"
bs_for() { [[ $1 == boolq ]] && echo 4 || echo 16; }
# model_args KEY -> run arguments for one variant
model_args() {
  case $1 in
    base) echo "--model Qwen/Qwen2.5-7B-Instruct --method fp" ;;
    bnb4) echo "--model Qwen/Qwen2.5-7B-Instruct --method bnb4" ;;
    gptq) echo "--model $CK/gptq_s0 --method prequant --gptq_kernel triton --model_label qwen2.5-7b-gptq_s0" ;;
    awq)  echo "--model $CK/awq_s0 --method prequant --model_label qwen2.5-7b-awq_s0" ;;
  esac
}
