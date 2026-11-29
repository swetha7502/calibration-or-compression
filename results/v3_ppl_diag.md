# Llama-3.1-8B GPTQ-W4 perplexity anomaly: diagnosis

Diagnostic only: no checkpoint, result or benchmark was changed or re-run. Held-out text = 16 C4 windows of 2,048 Llama tokens, from documents not in the seed-0 calibration set (the windows used by the earlier check).
"No BOS" = the windows as they are, which is how the earlier check (and GPTQ calibration) fed them. "BOS" = `<|begin_of_text|>` prepended, which is how lm-eval feeds every Llama benchmark prompt. Both variants score the same text tokens.

## Conclusion

**Most likely cause:** the anomaly comes from the perplexity check feeding Llama text **without a BOS token**. It is not a broken checkpoint, an fp16 overflow, a kernel bug or a config difference.
- Llama-3 uses the first token as an attention sink. Our GPTQ checkpoints were calibrated on random C4 windows that never start with BOS (0 of 128), with act-order off and damping 0.01, and they behave erratically when the first token is an ordinary word.
  - Without BOS, the five W4 seeds range 13.05–20.65 (base 10.81).
  - With BOS they are tight at 11.81–12.00 (base 11.12, i.e. +6–8%), close to AWQ (11.66) and to the public hugging-quants GPTQ-INT4 (11.64).
- The same artifact explains the reversed W3 ranking. W3 looks good without BOS (13.80) but is badly damaged with BOS (33.92), which matches its ~19 pp benchmark accuracy loss.
- **Are the Llama GPTQ-W4 benchmark results trustworthy as they are? Yes.** Every benchmark prompt starts with BOS, the condition under which W4 behaves normally.
  - W4's benchmark flips are not concentrated on long inputs, and they track AWQ's (step 6).
  - Caveat: under BOS, our W4 is 1.5–3.1% worse in perplexity than the public checkpoint (act-order on, damping 0.1). That is a mildly weaker recipe, not an error.
- **Recommended wording:** "The earlier perplexity check omitted the BOS token; with BOS, as in all benchmark prompts, Llama GPTQ-W4 is within 6–8% of base perplexity." The open issue in `results/v2_report.md` is resolved by this file. That report was not edited, per the no-changes rule.

## 1. Perplexity by context length, without and with BOS

| Model | No BOS: 128 / 512 / 1024 / 2048 | BOS: 128 / 512 / 1024 / 2048 |
|---|---|---|
| Base fp16 | 22.06 / 13.63 / 11.60 / 10.81 | 21.06 / 14.19 / 12.22 / 11.12 |
| GPTQ-W4 s0 | 29.37 / 19.70 / 17.97 / 17.25 | 23.18 / 15.19 / 13.06 / 11.88 |
| GPTQ-W4 s1 | 25.91 / 16.77 / 14.38 / 13.27 | 23.49 / 15.42 / 13.18 / 11.98 |
| GPTQ-W4 s2 | 32.92 / 22.23 / 20.98 / 20.65 | 23.14 / 15.22 / 12.99 / 11.81 |
| GPTQ-W4 s3 | 28.84 / 19.29 / 17.60 / 17.77 | 23.07 / 15.32 / 13.06 / 11.86 |
| GPTQ-W4 s4 | 25.92 / 16.47 / 14.03 / 13.05 | 23.31 / 15.56 / 13.26 / 12.00 |
| GPTQ-W3 s0 | 29.01 / 18.10 / 15.31 / 13.80 | 46.94 / 39.77 / 36.99 / 33.92 |
| AWQ-W4 s0 | 23.16 / 14.49 / 12.34 / 11.39 | 22.27 / 14.97 / 12.82 / 11.66 |
| Public hugging-quants GPTQ-INT4 (reference) | 22.68 / 14.79 / 12.62 / 11.54 | 21.82 / 14.74 / 12.75 / 11.64 |

**Per-position mean loss** (nats; 16 windows; positions are text-token indices):

| Model | pos 1–7 | 8–63 | 64–255 | 256–1023 | 1024–2046 |
|---|---|---|---|---|---|
| base, nobos | 6.938 | 3.024 | 2.557 | 2.342 | 2.309 |
| gptq_s0, nobos | 6.734 | 3.291 | 2.943 | 2.812 | 2.806 |
| gptq3_s0, nobos | 6.104 | 3.379 | 2.856 | 2.618 | 2.521 |
| base, bos | 5.086 | 3.070 | 2.624 | 2.408 | 2.315 |
| gptq_s0, bos | 5.081 | 3.188 | 2.689 | 2.472 | 2.381 |
| gptq3_s0, bos | 5.417 | 3.807 | 3.609 | 3.579 | 3.438 |

**Is the gap length-dependent?** No, not in the benchmark condition. With BOS, the W4 − base loss gap is small at every position (0.066 nats at positions 1024–2046). Without BOS it is large at every position (0.497 nats there): the missing first token damages the whole window, not just long contexts.

## 2. Overflow / NaN check (5 windows, 2,048 tokens, every decoder layer output)

| Model | Max \|hidden\| any layer | at position 0 | at positions > 0 | Non-finite values | Relative error vs base, last layer (all positions / excluding position 0) |
|---|---|---|---|---|---|
| base, nobos | 384 | 384 | 50 | 0 | – |
| base, bos | 324 | 324 | 50 | 0 | – |
| gptq_s0, nobos | 372 | 372 | 50 | 0 | 0.212 / 0.212 |
| gptq_s0, bos | 294 | 294 | 51 | 0 | 0.258 / 0.258 |
| gptq3_s0, nobos | 308 | 308 | 48 | 0 | 0.452 / 0.452 |
| gptq3_s0, bos | 225 | 225 | 50 | 0 | 0.793 / 0.793 |

- **No inf or NaN anywhere.** The largest activation, about 380 (the attention-sink token at position 0), is far below the fp16 limit (65,504), so this is not an fp16 overflow.
- **fp32 re-run: not possible on this GPU.** Base in fp32 ran out of memory at 2,048 tokens, and GPTQModel's Torch kernel accepts only fp16/bf16 (`ValueError: <class 'gptqmodel.nn_modules.qlinear.torch.TorchLinear'> only supports `[torch.float16, torch.bfloat16]` dty`). Overflow is ruled out by the activation check above instead.

## 3. Quantize configuration: W4 vs W3

`recipe.json` and `quantize_config.json` differ **only in `bits`** (4 vs 3).
- Identical: group size 128, `desc_act` false, symmetric, `true_sequential`, damping 0.01 (auto-increment 0.01), `act_group_aware` false, no fallback, fp16 + sdpa calibration, the same 128 C4 samples × 2,048 tokens (identical sample ids), the same dataset and shard, gptqmodel 7.5.0.
- Cosmetic difference: the base model is recorded as the hub id for W4 and as the local snapshot path of the same commit (0e9e39f) for W3.
- Neither calibration set contains a BOS token.

## 4. Per-layer quantization error (GPTQ loss, from `quant_log.csv`)

- **W4 seed 0 has a lower GPTQ loss than W3 in every one of the 224 modules.** The ratio W3 / W4 runs from 4.02 to 5.94 (median 4.72), as expected for one fewer bit.
- No outlier layer. The largest W4 losses are the late-layer `mlp.gate_proj` modules (layers 24–31), the same in all five W4 seeds and in W3.
- Hidden-state error vs base on real text (section 2) agrees: at the last layer, W4 0.26 vs W3 0.79 with BOS.

## 5. Public reference checkpoint

- **Checkpoint:** hugging-quants/Meta-Llama-3.1-8B-Instruct-GPTQ-INT4 (commit f184d2b; 4-bit, g128, `desc_act` true, damping 0.1). Downloaded, then evaluated with the same windows and code on the Triton kernel (TritonV2Linear).
- **Perplexity at 2,048 tokens:** 11.54 without BOS, 11.64 with BOS. It is robust to the missing BOS, unlike our checkpoints.
- **One compatibility step:** gptqmodel 7.5 rejects its obsolete `is_marlin_format` config key, so it was loaded from a copy with symlinked weights and that key replaced by `format: gptq`. The downloaded files are unchanged.

## 6. Benchmark flips by input-length quartile (Llama, AllFlips vs base, pooled over the 10 draws)

| Benchmark | GPTQ-W4: Q1 / Q2 / Q3 / Q4 (shortest → longest) | AWQ-W4 | GPTQ-W3 |
|---|---|---|---|
| arc_easy | 7.8% / 7.6% / 9.2% / 9.2% | 5.6% / 5.6% / 6.2% / 7.0% | 27.7% / 29.9% / 31.1% / 29.2% |
| boolq | 6.6% / 6.1% / 6.4% / 5.5% | 5.0% / 4.5% / 4.3% / 4.5% | 36.4% / 37.0% / 38.8% / 41.3% |
| piqa | 5.8% / 5.4% / 3.5% / 3.3% | 4.7% / 3.5% / 2.4% / 2.5% | 18.8% / 21.6% / 17.2% / 19.1% |
| openbookqa | 8.2% / 11.2% / 10.5% / 10.0% | 6.7% / 9.1% / 7.6% / 9.0% | 27.5% / 28.6% / 31.4% / 33.5% |
| hellaswag | 7.2% / 4.4% / 3.7% / 4.5% | 5.5% / 3.2% / 2.6% / 3.2% | 30.0% / 30.3% / 32.0% / 35.0% |

W4 flips are **not concentrated on the longest inputs**. On BoolQ (the long passages) the longest quartile has the lowest W4 flip rate. W4's profile across quartiles follows AWQ's, about 1–2 pp higher throughout.

## Files

- `scripts/v3_ppl_diag.py`, `scripts/v3_ref_ppl.py`, `scripts/v3_flip_length.py`, `scripts/v3_write_report.py`
- Raw outputs: `/var/tmp/smv5809/qnf/results/v3_ppl_diag/` (`v3_ppl_diag.json`, `ref_hugging_quants.json`, `flip_length.json`, `ref_ckpt/` symlink copy)
- Public checkpoint: downloaded into the local Hugging Face cache (5.4 GB).
- Steps are logged in `notes/log.md`.

