# Amendment 5: Llama-3.1-8B-Instruct replication of Amendment 4 (EXPLORATORY)

Written 2026-11-16 20:44:15 EST on h3godel, before any Llama run of this amendment. **No Amendment 5 result existed when this was written.** It was
written **after** the Qwen Amendment 4 results and the Part A checks (`results/amend4_report.md`, `results/amend4_checks.md`) were known.
Exploratory: no confirmatory decision depends on it. Earlier pre-registration, amendment and frozen files are not changed; their SHA-256
values are in `docs/amend5_checksums_before.txt`. This file is hashed in `docs/amendment5_hash.txt` and not edited afterwards. Deviations
go to `docs/amendment5_deviations.md` before acting on them.

## 1. Purpose

Does the Amendment 4 result (`docs/amendment4.md`, SHA-256 `71188cc98cffcd86696b1375c3ab982d01acd0fdfb9829aec29383a5533518f7`) replicate on a second model?
- Compression flips fewer answers than switching between ordinary prompt templates or few-shot exemplar sets.
- But compression lowers accuracy consistently.

## 2. Design: Amendment 4 applied unchanged

- **Model:** meta-llama/Llama-3.1-8B-Instruct (commit `0e9e39f249a16976918f6564b8830bc894c89659`, as in the main study).
- **Variants:** base fp16; GPTQ W4 g128 seed 0 (Triton); AWQ W4 g128 seed 0; bnb NF4. These are the existing validated checkpoints in `$QNF/checkpoints/llama3.1-8b/`.
- **Benchmarks and items:** the same 5 benchmarks and the same item sets as Qwen Amendment 4. HellaSwag is the full validation set (10,042 items), not subsampled.
- **Settings:** fp16; sdpa; determinism flags on; `--log_samples`; no chat template; one task per run.
- **Batch size:** the main study's reference cell, 16; BoolQ 4.
- **Templates T0–T4:** byte-identical text to Qwen's, the same YAML files `scripts/amend4_tasks/amend4_<task>_t<k>.yaml`:

| Task | T0 (default) | T1 | T2 | T3 | T4 |
|---|---|---|---|---|---|
| arc_easy | `Question: {{question}}\nAnswer:` | `Q: {{question}}\nA:` | `Choose the best answer.\nQuestion: {{question}}\nAnswer:` | `Question: {{question}}\n\nAnswer:` | `{{question}}\nThe answer is:` |
| boolq | `{{passage}}\nQuestion: {{question}}?\nAnswer:` | `{{passage}}\nQ: {{question}}?\nA:` | `Choose the best answer.\n{{passage}}\nQuestion: {{question}}?\nAnswer:` | `Passage: {{passage}}\n\nQuestion: {{question}}?\n\nAnswer:` | `{{passage}}\n{{question}}?\nThe answer is:` |
| piqa | `Question: {{goal}}\nAnswer:` | `Goal: {{goal}}\nSolution:` | `Choose the best answer.\nQuestion: {{goal}}\nAnswer:` | `Question: {{goal}}\n\nAnswer:` | `{{goal}}\nThe answer is:` |
| openbookqa | `{{question_stem}}` | `Question: {{question_stem}}\nAnswer:` | `Choose the best answer.\n{{question_stem}}` | `Q: {{question_stem}}\nA:` | `{{question_stem}}\nThe answer is:` |
| hellaswag | `{{query}}` | `Complete the description with the most plausible ending.\n{{query}}` | `Choose the best answer.\n{{query}}` | `Text: {{query}}` | `Context: {{query}}\nContinuation:` |

- **Few-shot draws F1–F5:** the same train-split exemplar ids as Qwen (`scripts/amend4_tasks/fewshot_draws.json`, seeds 1001–1005), used in drawn order for every item, 3-shot with the default template:

| Task | F1 | F2 | F3 | F4 | F5 |
|---|---|---|---|---|---|
| arc_easy | 240, 811, 373 | 2133, 1725, 904 | 2037, 1474, 907 | 1724, 435, 2210 | 1978, 1634, 2201 |
| boolq | 960, 3244, 1495 | 8535, 6901, 3619 | 8148, 9155, 5898 | 6899, 1742, 8842 | 7915, 6539, 8805 |
| piqa | 13052, 15213, 960 | 8535, 9759, 6901 | 8148, 9155, 5898 | 6899, 1742, 15992 | 7915, 12935, 14781 |
| openbookqa | 480, 1622, 747 | 4267, 4879, 3450 | 4074, 4577, 2949 | 3449, 871, 4421 | 3957, 3269, 4402 |
| hellaswag | 3842, 12978, 5981 | 34140, 39039, 27607 | 32593, 36623, 23592 | 27598, 6968, 35369 | 31661, 26158, 35222 |

- **Reuse:** only T0, from the main study's registered Llama reference cells (`overnight_2` base sdpa, `eval_quant_llama`). Llama has no Amendment 3 runs, so T1–T4 and F1–F5 are new.
  - That is 200 cells in all: 40 reused and **160 new**.
- **Pre-run check (CPU, Llama tokenizer, every item and option):**
  - the scored continuation token ids are identical to T0's in all 10 conditions (0 differing);
  - no context is a non-prefix at the token boundary (`scripts/amend5_prompt_check.py`).

## 3. Environment and allocator

- **Driver state:** userspace `libcuda` 595.112.07 with kernel module 595.91.07, the same as during Amendment 4, with no reboot since. Every cell records both.
- **If the kernel module changes during the run,** the 5 registered Qwen cells are re-run and must be bit-identical (as in Amendment 4) before continuing; otherwise later cells are flagged.
- **Allocator:** all new cells run with `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256`, the setting that fixed the Amendment 4 fragmentation OOM.
  - Before the main runs, one registered Llama cell is re-run with this setting and must be bit-identical to the registered cell, which ran without it. That checks equivalence with and without the setting, and validates reusing T0.
  - If it is not bit-identical, the T0 cells are re-run with the setting as part of this amendment.
- **Memory probe** (random tokens, longest shapes, batch 16, BoolQ 4): base 19.95 GB, AWQ 20.12 GB at HellaSwag F5. Real runs peaked about 2.4 GB above the probe on Qwen, so OOM is possible.
- **Pre-specified fallback:** a cell that runs out of memory twice is run once more at half the batch size (8; BoolQ 2) and flagged. Batch size changes logits only at the numeric-noise level, which is measured in the main study.

## 4. Projection

- **Basis:** Amendment 4 and Amendment 3 measured Qwen suites with the same settings, adding up to 25.7 GPU-h for the same 160-cell set.
- **Scaling:** Llama runs 1.07× slower on the reference suites. Its prompts are similar in length or up to 10% longer (HellaSwag F5 mean 412 tokens against Qwen's 373).
- **Projection: about 29–30 GPU-h.** HellaSwag stays full, as this amendment requires the Qwen item set.

## 5. Run

- **Queue:** tmux session `amend5`, `scripts/amend5_queue.sh`, resumable.
- **Order:** base (T1–T4, F1–F5), then NF4, GPTQ, AWQ.
- **Failures:** a failed cell is retried once, then logged and skipped. The OOM fallback in section 3 applies.
- **Output:** log `logs/amend5_<ts>.log`; results in `$QNF/results/amendment_5/`; backup to `results_backup/amend5/`.

## 6. Analysis

- **Primary:** the identical Amendment 4 code path (`analysis/amend4_analyze.py`, imported unchanged; `analysis/amend5_analyze.py` changes only the run paths).
  - Token-mean scoring primary, raw secondary. Correctness flips.
  - 15 cells per source; compression median over 5 draws; noise from 20 pooled same-variant pairs.
  - S = compression median − P95, bootstrap B = 10,000 (seed 0, joint item resampling), Holm over 15 cells, verdict rule as in Amendment 4.
- **The Part A additions, applied identically** (`analysis/amend4_checks.py --family llama`):
  - noise floor reported as the **maximum** of the 20 pairs;
  - median-based counts (compression median < noise median);
  - equivalence label: the 90% CI of (compression median − noise median) lies entirely below (Q3 − median) of the noise pairs;
  - AllFlips version;
  - leave-one-out verdicts;
  - direction: Δ accuracy, Brier and NLL (quant − base) averaged over the 10 draws, with a paired item bootstrap CI, an exact sign-flip test over draws, Holm over 15 cells, and a pooled estimate with CI;
  - base draw-to-draw reference.
- **Hardware-noise reference:** the main study's Llama registered numeric floor, AllFlips P95 token-mean per benchmark (the definition recommended in A6). The Llama base grid pools sdpa and eager attention, as registered. The Amendment 4-style mean correctness-flip rate is also shown.
- **Cross-model:** a side-by-side Qwen vs Llama table. Differences between models are descriptive only; nothing is tested.

## 7. Verification

- Recompute 3 random cells from the raw logs with a separate script.
- Check item pairing.
- Confirm the exemplar ids recorded in the Llama runs equal Qwen's draws.
- Recompute the checksums.
