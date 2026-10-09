# Design

(placeholder — paste design here)

## Notes: hardware and numerics constraints (2026-10-08)

- **Hardware is final: one Quadro RTX 6000 (Turing, sm_75, 24 GB). fp16 only.** Results from this card are
  the study's results; there is no "dev" vs "real" hardware split. No native bf16 and no flash attention, so
  every config (FP baseline and quantized) is fp16 with sdpa attention.
- **Attention implementation is a validity condition, not only a noise source.** Qwen2.5-7B-Instruct in fp16
  with eager attention overflows on this GPU: ~95% of option logliks are non-finite and accuracy drops to
  chance, at every batch size. sdpa is fine. Any config with > 1% non-finite logliks is a FAILED_CONFIG and is
  excluded from the noise floor as a whole run (no partial item-dropping). Whether eager survives fp16 for
  Llama-3.1-8B is being checked (`scripts/check_llama_eager.sh`).
- **Batch size is a real noise source in fp16.** Repeats at a fixed batch size are bit-identical (determinism
  holds). Changing the batch size changes almost all logliks slightly (max |Δ| ≈ 0.3 for 7B) and flips a few
  answers (≤ 5 of 2376 on arc_easy for 7B). One run per config is enough, since repeats add nothing.
- **Batch limit:** Qwen2.5-7B fp16 fits up to bs32 on arc_easy (peak 18.8 GB).
- **Quantized-model kernels must run on sm_75.** GPTQ inference kernels are restricted to those that support
  Turing (see the kernel check in the quantization-env notes).
