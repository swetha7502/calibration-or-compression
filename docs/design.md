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

## Notes: scoring and quantization recipes (2026-10-09)

- **Scoring modes.** Each option's score feeds a softmax over the options.
  - **Token-mean (primary for calibration, all tasks):** the continuation's loglik divided by its token count.
    Token counts are recomputed with the model's tokenizer exactly as lm-eval splits context and continuation.
  - **Raw loglik (robustness check):** the sum of the continuation's token logliks, i.e. lm-eval `acc`.
  - **Length-normalized (acc_norm):** used for accuracy and flips only. Dividing by character length makes the
    softmax nearly uniform.
  - Why token-mean: raw-loglik calibration on long, variable-length options mostly measures option length.
    On Qwen2.5-7B, hellaswag accuracy is 0.62 raw vs 0.80 token-mean, and openbookqa ECE is 0.49 raw vs 0.22.
    Batch-size noise is negligible under both modes. boolq answers are single tokens, so the two modes are
    identical there.
- **Tests.** Exact McNemar for accuracy and flips. Paired item bootstrap (B = 10 000) for calibration deltas.
- **Quantization recipes.**
  - GPTQ (GPTQModel): W4, group 128, symmetric, desc_act=False, classic GPTQ (damp 0.01, no group-aware
    reordering).
  - AWQ (llm-compressor): W4A16_ASYM, group 128, with zero-points as in standard AWQ.
  - Calibration: 3 seeds, each 128 × 2048-token C4 samples. GPTQ and AWQ share the set for a given seed.
  - AWQ checkpoints (compressed-tensors format) are dequantized by transformers and run as dense fp16, so
    their results reflect the quantized weights, not int4 kernel arithmetic. GPTQ runs through an int4
    kernel: Triton is primary (deterministic), and ExLlamaV2 (non-deterministic, 3 repeats) is a grid factor.
