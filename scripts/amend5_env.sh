# Amendment 5 (Llama-3.1-8B-Instruct): shared environment (sourced). Same as scripts/amend4_env.sh plus the allocator setting.
source "$(dirname "${BASH_SOURCE[0]}")/amend4_env.sh"
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256     # fixes the fragmentation OOM seen in Amendment 4; checked bit-identical
A5="$QNF/results/amendment_5"
CKL="$QNF/checkpoints/llama3.1-8b"
model_args() {
  case $1 in
    base) echo "--model meta-llama/Llama-3.1-8B-Instruct --method fp" ;;
    bnb4) echo "--model meta-llama/Llama-3.1-8B-Instruct --method bnb4" ;;
    gptq) echo "--model $CKL/gptq_s0 --method prequant --gptq_kernel triton --model_label llama3.1-8b-gptq_s0" ;;
    awq)  echo "--model $CKL/awq_s0 --method prequant --model_label llama3.1-8b-awq_s0" ;;
  esac
}
