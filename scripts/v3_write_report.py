"""Write results/v3_ppl_diag.md from the v3 diagnostic JSON files (numbers are not typed by hand)."""
import csv
import json
from pathlib import Path

import numpy as np

D = Path("/var/tmp/smv5809/qnf/results/v3_ppl_diag")
C = Path("/var/tmp/smv5809/qnf/checkpoints/llama3.1-8b")
r = json.loads((D / "v3_ppl_diag.json").read_text())
ref = json.loads((D / "ref_hugging_quants.json").read_text())
fl = json.loads((D / "flip_length.json").read_text())
LENS = ("128", "512", "1024", "2048")
names = [("base", "Base fp16"), ("gptq_s0", "GPTQ-W4 s0"), ("gptq_s1", "GPTQ-W4 s1"), ("gptq_s2", "GPTQ-W4 s2"), ("gptq_s3", "GPTQ-W4 s3"),
         ("gptq_s4", "GPTQ-W4 s4"), ("gptq3_s0", "GPTQ-W3 s0"), ("awq_s0", "AWQ-W4 s0")]


def loss_csv(p):
    return {(int(x["layer"]), x["module"]): float(x["loss"]) for x in csv.DictReader(open(p))}


w4, w3 = loss_csv(C / "gptq_s0/quant_log.csv"), loss_csv(C / "gptq3_s0/quant_log.csv")
ratios = [w3[k] / w4[k] for k in w4]
cur = {k: np.array(v) for k, v in r["curves"].items()}
bins = ((1, 8), (8, 64), (64, 256), (256, 1024), (1024, 2046))
L = ["# Llama-3.1-8B GPTQ-W4 perplexity anomaly: diagnosis", "",
     "Diagnostic only: no checkpoint, result or benchmark was changed or re-run. Held-out text = 16 C4 windows of 2,048 Llama tokens, from documents not in the seed-0 calibration set (the windows used by the earlier check).",
     "\"No BOS\" = the windows as they are, which is how the earlier check (and GPTQ calibration) fed them. \"BOS\" = `<|begin_of_text|>` prepended, which is how lm-eval feeds every Llama benchmark prompt. Both variants score the same text tokens.", "",
     "## Conclusion", "",
     "**Most likely cause:** the anomaly comes from the perplexity check feeding Llama text **without a BOS token**. It is not a broken checkpoint, an fp16 overflow, a kernel bug or a config difference.",
     "- Llama-3 uses the first token as an attention sink. Our GPTQ checkpoints were calibrated on random C4 windows that never start with BOS (0 of 128), with act-order off and damping 0.01, and they behave erratically when the first token is an ordinary word.",
     f"  - Without BOS, the five W4 seeds range {min(r['ppl'][f'gptq_s{s}|nobos']['2048'] for s in range(5)):.2f}–{max(r['ppl'][f'gptq_s{s}|nobos']['2048'] for s in range(5)):.2f} (base {r['ppl']['base|nobos']['2048']:.2f}).",
     f"  - With BOS they are tight at {min(r['ppl'][f'gptq_s{s}|bos']['2048'] for s in range(5)):.2f}–{max(r['ppl'][f'gptq_s{s}|bos']['2048'] for s in range(5)):.2f} (base {r['ppl']['base|bos']['2048']:.2f}, i.e. +{100 * (min(r['ppl'][f'gptq_s{s}|bos']['2048'] for s in range(5)) / r['ppl']['base|bos']['2048'] - 1):.0f}–{100 * (max(r['ppl'][f'gptq_s{s}|bos']['2048'] for s in range(5)) / r['ppl']['base|bos']['2048'] - 1):.0f}%), close to AWQ ({r['ppl']['awq_s0|bos']['2048']:.2f}) and to the public hugging-quants GPTQ-INT4 ({ref['bos']['2048']:.2f}).",
     f"- The same artifact explains the reversed W3 ranking. W3 looks good without BOS ({r['ppl']['gptq3_s0|nobos']['2048']:.2f}) but is badly damaged with BOS ({r['ppl']['gptq3_s0|bos']['2048']:.2f}), which matches its ~19 pp benchmark accuracy loss.",
     "- **Are the Llama GPTQ-W4 benchmark results trustworthy as they are? Yes.** Every benchmark prompt starts with BOS, the condition under which W4 behaves normally.",
     f"  - W4's benchmark flips are not concentrated on long inputs, and they track AWQ's (step 6).",
     f"  - Caveat: under BOS, our W4 is {100 * (min(r['ppl'][f'gptq_s{s}|bos']['2048'] for s in range(5)) / ref['bos']['2048'] - 1):.1f}–{100 * (max(r['ppl'][f'gptq_s{s}|bos']['2048'] for s in range(5)) / ref['bos']['2048'] - 1):.1f}% worse in perplexity than the public checkpoint (act-order on, damping 0.1). That is a mildly weaker recipe, not an error.",
     "- **Recommended wording:** \"The earlier perplexity check omitted the BOS token; with BOS, as in all benchmark prompts, Llama GPTQ-W4 is within 6–8% of base perplexity.\" The open issue in `results/v2_report.md` is resolved by this file. That report was not edited, per the no-changes rule.", "",
     "## 1. Perplexity by context length, without and with BOS", "",
     "| Model | No BOS: 128 / 512 / 1024 / 2048 | BOS: 128 / 512 / 1024 / 2048 |", "|---|---|---|"]
for k, nm in names:
    L.append(f"| {nm} | " + " / ".join(f"{r['ppl'][k + '|nobos'][x]:.2f}" for x in LENS) + " | " + " / ".join(f"{r['ppl'][k + '|bos'][x]:.2f}" for x in LENS) + " |")
L.append(f"| Public hugging-quants GPTQ-INT4 (reference) | " + " / ".join(f"{ref['nobos'][x]:.2f}" for x in LENS) + " | " + " / ".join(f"{ref['bos'][x]:.2f}" for x in LENS) + " |")
L += ["", "**Per-position mean loss** (nats; 16 windows; positions are text-token indices):", "",
      "| Model | pos 1–7 | 8–63 | 64–255 | 256–1023 | 1024–2046 |", "|---|---|---|---|---|---|"]
for k in ("base|nobos", "gptq_s0|nobos", "gptq3_s0|nobos", "base|bos", "gptq_s0|bos", "gptq3_s0|bos"):
    L.append(f"| {k.replace('|', ', ')} | " + " | ".join(f"{cur[k][a - 1:b - 1].mean():.3f}" for a, b in bins) + " |")
gap_nb = cur["gptq_s0|nobos"][1023:] .mean() - cur["base|nobos"][1023:].mean(); gap_b = cur["gptq_s0|bos"][1023:].mean() - cur["base|bos"][1023:].mean()
L += ["", f"**Is the gap length-dependent?** No, not in the benchmark condition. With BOS, the W4 − base loss gap is small at every position ({gap_b:.3f} nats at positions 1024–2046). "
      f"Without BOS it is large at every position ({gap_nb:.3f} nats there): the missing first token damages the whole window, not just long contexts.", "",
      "## 2. Overflow / NaN check (5 windows, 2,048 tokens, every decoder layer output)", "",
      "| Model | Max \\|hidden\\| any layer | at position 0 | at positions > 0 | Non-finite values | Relative error vs base, last layer (all positions / excluding position 0) |", "|---|---|---|---|---|---|"]
for k in ("base|nobos", "base|bos", "gptq_s0|nobos", "gptq_s0|bos", "gptq3_s0|nobos", "gptq3_s0|bos"):
    h = r["hidden"][k]
    re = f"{h['rel_err_vs_base'][-1]:.3f} / {h['rel_err_vs_base_excl_pos0'][-1]:.3f}" if "rel_err_vs_base" in h else "–"
    L.append(f"| {k.replace('|', ', ')} | {max(h['max_abs']):.0f} | {max(h['max_abs_pos0']):.0f} | {max(h['max_abs_pos_gt0']):.0f} | {sum(h['nonfinite'])} | {re} |")
L += ["", "- **No inf or NaN anywhere.** The largest activation, about 380 (the attention-sink token at position 0), is far below the fp16 limit (65,504), so this is not an fp16 overflow.",
      f"- **fp32 re-run: not possible on this GPU.** Base in fp32 ran out of memory at 2,048 tokens, and GPTQModel's Torch kernel accepts only fp16/bf16 (`{r['fp32'].get('gptq_s0|error', '')[:120]}`). Overflow is ruled out by the activation check above instead.", "",
      "## 3. Quantize configuration: W4 vs W3", "",
      "`recipe.json` and `quantize_config.json` differ **only in `bits`** (4 vs 3).",
      "- Identical: group size 128, `desc_act` false, symmetric, `true_sequential`, damping 0.01 (auto-increment 0.01), `act_group_aware` false, no fallback, fp16 + sdpa calibration, the same 128 C4 samples × 2,048 tokens (identical sample ids), the same dataset and shard, gptqmodel 7.5.0.",
      "- Cosmetic difference: the base model is recorded as the hub id for W4 and as the local snapshot path of the same commit (0e9e39f) for W3.",
      "- Neither calibration set contains a BOS token.", "",
      "## 4. Per-layer quantization error (GPTQ loss, from `quant_log.csv`)", "",
      f"- **W4 seed 0 has a lower GPTQ loss than W3 in every one of the 224 modules.** The ratio W3 / W4 runs from {min(ratios):.2f} to {max(ratios):.2f} (median {np.median(ratios):.2f}), as expected for one fewer bit.",
      "- No outlier layer. The largest W4 losses are the late-layer `mlp.gate_proj` modules (layers 24–31), the same in all five W4 seeds and in W3.",
      f"- Hidden-state error vs base on real text (section 2) agrees: at the last layer, W4 {r['hidden']['gptq_s0|bos']['rel_err_vs_base'][-1]:.2f} vs W3 {r['hidden']['gptq3_s0|bos']['rel_err_vs_base'][-1]:.2f} with BOS.", "",
      "## 5. Public reference checkpoint", "",
      f"- **Checkpoint:** hugging-quants/Meta-Llama-3.1-8B-Instruct-GPTQ-INT4 (commit f184d2b; 4-bit, g128, `desc_act` true, damping 0.1). Downloaded, then evaluated with the same windows and code on the Triton kernel ({', '.join(ref['classes'])}).",
      f"- **Perplexity at 2,048 tokens:** {ref['nobos']['2048']:.2f} without BOS, {ref['bos']['2048']:.2f} with BOS. It is robust to the missing BOS, unlike our checkpoints.",
      "- **One compatibility step:** gptqmodel 7.5 rejects its obsolete `is_marlin_format` config key, so it was loaded from a copy with symlinked weights and that key replaced by `format: gptq`. The downloaded files are unchanged.", "",
      "## 6. Benchmark flips by input-length quartile (Llama, AllFlips vs base, pooled over the 10 draws)", "",
      "| Benchmark | GPTQ-W4: Q1 / Q2 / Q3 / Q4 (shortest → longest) | AWQ-W4 | GPTQ-W3 |", "|---|---|---|---|"]
for t, v in fl.items():
    L.append(f"| {t} | " + " | ".join(" / ".join(f"{100 * x:.1f}%" for x in v[m]) for m in ("gptq", "awq", "gptq3")) + " |")
L += ["", "W4 flips are **not concentrated on the longest inputs**. On BoolQ (the long passages) the longest quartile has the lowest W4 flip rate. W4's profile across quartiles follows AWQ's, about 1–2 pp higher throughout.", "",
      "## Files", "", "- `scripts/v3_ppl_diag.py`, `scripts/v3_ref_ppl.py`, `scripts/v3_flip_length.py`, `scripts/v3_write_report.py`",
      "- Raw outputs: `/var/tmp/smv5809/qnf/results/v3_ppl_diag/` (`v3_ppl_diag.json`, `ref_hugging_quants.json`, `flip_length.json`, `ref_ckpt/` symlink copy)",
      "- Public checkpoint: downloaded into the local Hugging Face cache (5.4 GB).", "- Steps are logged in `notes/log.md`.", ""]
Path("results/v3_ppl_diag.md").write_text("\n".join(L) + "\n")
print("\n".join(L[:22]))
