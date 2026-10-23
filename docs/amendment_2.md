# Amendment 2 to the pre-registration: two EXPLORATORY arms (G and T)

Filed 2026-10-22. The commit that adds this file is the filing point. It amends `docs/preregistration.md`
(registered 2026-10-10, commit `5013c30`) together with Amendment 1 (`docs/amendment_1.md`, commit `30c5bad`).

## 1. Summary

- **What it adds:** two arms, both **exploratory only**.
  - **Arm G:** generative GSM8K, batch size × decoding.
  - **Arm T:** temperature scaling of the registered MCQ outputs.
- **What stays unchanged:** nothing in the registered study changes. The hypotheses H1–H4, E2, the confirmatory analysis code, the decision rules and the run plan are the same, and `docs/preregistration.md` and `src/prereg_analysis.py` stay byte-identical to `5013c30`.
- **How the arms are reported:** separately, labeled exploratory, with no confirmatory decision rule and no multiplicity adjustment across the arms. Their results do not feed into any registered decision.
- **Timing:** filed before the registered pipeline (`scripts/full_study_h3godel.sh`) has run on h3godel.
- **GPU use:** the arms never share the GPU with the registered pipeline. Each GPU script refuses to start while another GPU job runs.

## 2. Disclosure (state at filing)

- **Arm G:** no GSM8K generation from any study model has been produced or seen. The code was tested only with a smoke run of Qwen2.5-1.5B-Instruct on 4 items capped at 64 new tokens (it checks that the pipeline runs). That output isn't arm G data.
- **Arm T:**
  - Temperature scaling has not been applied to any study data. The code was tested only on synthetic data with a known temperature and on a synthetic results tree.
  - Arm T will use the registered MCQ outputs from h3godel. Their h3gauss predecessors (Qwen) were seen, as disclosed in Amendment 1, including uncalibrated ECE / ΔECE. So arm T is post hoc with respect to the Qwen calibration results.
- **Analysis plans fixed before any arm data exists:** arm G uses `src/explore_gen.py` and arm T uses `src/explore_temp_scaling.py`, both committed with this file.

## 3. Arm G: generative replication (conceptual) of Yuan et al.

**Reference:** Yuan et al., "Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference", NeurIPS 2025, arXiv:2506.09501.
- **What Yuan et al. show:** with greedy decoding in bf16, changing the batch size, GPU count or GPU type changes the outputs of DeepSeek-R1-Distill-Qwen-7B. They report up to 9% accuracy variation and up to 9,000 tokens of difference in response length.
- **Differences in arm G:**
  - an instruct model, not a reasoning model;
  - fp16, not bf16 (no bf16 on sm_75);
  - a single GPU, so only the batch size varies;
  - 1024-token generations instead of very long reasoning traces.

  So arm G tests the *batch-size* mechanism in our setting. It does not reproduce their numbers.

**Model and numerics.**
- Qwen/Qwen2.5-7B-Instruct (ungated), expected commit `a09a35458c702b33eeacc393d103063234e8bc28`; each run records the commit it actually loaded.
- fp16, sdpa attention, on h3godel (Amendment 1 environment).
- `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `torch.use_deterministic_algorithms(True)`, cuDNN benchmark off, TF32 off.
- Explicit integer batch size (never `auto`).

**Items.** GSM8K test, 500-item seeded subsample.
- **Source:** dataset `openai/gsm8k`, config `main`, split `test` (1319 items), revision `740312add88f781978c0658806c59bc2815b9866`.
- **Sampler:** `numpy.random.default_rng(20261022).choice(1319, 500, replace=False)`, sorted.
- **File:** `data/arm_g/gsm8k500_ids.json`. The sha256 over `[id, question, answer]` is `f97e10092640ef62…`, and the runner refuses to run if it isn't reproduced.
- **Processing order:** sorted ids. Batches are consecutive chunks of B items in that order (no length sorting), left-padded.
- **Item ids (0-based test indices):**

```
1, 2, 5, 6, 8, 9, 10, 11, 12, 13, 14, 17, 19, 21, 22, 23, 25, 27, 28, 33, 34, 35, 40, 41, 43, 44, 46, 47, 51,
53, 55, 56, 58, 59, 62, 65, 66, 67, 69, 71, 73, 74, 75, 77, 79, 87, 88, 90, 92, 94, 100, 102, 103, 105, 106,
107, 108, 109, 111, 112, 116, 117, 118, 122, 125, 127, 130, 131, 134, 135, 136, 137, 143, 144, 146, 147, 153,
154, 162, 166, 167, 168, 169, 172, 175, 176, 177, 178, 180, 187, 189, 191, 192, 193, 199, 200, 207, 209, 211,
212, 214, 216, 218, 219, 223, 226, 229, 230, 231, 232, 235, 236, 237, 239, 240, 246, 248, 249, 250, 252, 257,
266, 267, 268, 272, 281, 286, 290, 293, 297, 300, 303, 304, 305, 310, 313, 317, 321, 323, 324, 331, 332, 335,
336, 337, 338, 339, 345, 348, 349, 350, 356, 358, 363, 368, 371, 372, 374, 376, 377, 382, 386, 394, 396, 404,
405, 415, 416, 423, 424, 425, 429, 430, 431, 433, 434, 436, 439, 440, 449, 450, 451, 453, 462, 467, 468, 469,
479, 486, 487, 490, 496, 502, 503, 504, 505, 507, 521, 525, 528, 530, 532, 533, 534, 540, 541, 544, 548, 550,
551, 552, 553, 556, 557, 558, 564, 565, 566, 570, 575, 579, 581, 582, 583, 586, 590, 592, 594, 595, 598, 599,
600, 603, 606, 607, 609, 611, 614, 615, 620, 621, 624, 628, 630, 631, 634, 637, 643, 647, 648, 649, 650, 652,
653, 658, 659, 662, 663, 665, 667, 668, 669, 670, 678, 679, 681, 684, 685, 686, 696, 697, 700, 701, 702, 711,
713, 720, 721, 722, 724, 733, 734, 740, 741, 743, 744, 748, 750, 755, 756, 757, 761, 762, 765, 771, 775, 778,
784, 785, 788, 789, 794, 795, 797, 800, 803, 806, 812, 816, 817, 820, 826, 828, 831, 834, 835, 840, 841, 842,
843, 844, 847, 848, 849, 852, 855, 857, 858, 860, 861, 864, 868, 870, 872, 878, 881, 884, 893, 895, 898, 902,
904, 907, 908, 910, 913, 914, 916, 923, 924, 925, 928, 929, 930, 931, 933, 934, 935, 939, 942, 944, 946, 947,
949, 953, 960, 962, 964, 967, 968, 969, 973, 974, 979, 986, 990, 992, 993, 994, 999, 1000, 1001, 1003, 1005,
1007, 1009, 1012, 1014, 1015, 1016, 1017, 1019, 1020, 1022, 1023, 1027, 1028, 1034, 1036, 1037, 1038, 1039,
1044, 1052, 1054, 1068, 1069, 1073, 1074, 1075, 1076, 1079, 1081, 1085, 1088, 1090, 1091, 1092, 1093, 1094,
1096, 1099, 1103, 1107, 1110, 1115, 1117, 1118, 1119, 1126, 1128, 1130, 1131, 1139, 1144, 1145, 1147, 1150,
1153, 1155, 1157, 1158, 1162, 1163, 1165, 1167, 1169, 1170, 1172, 1183, 1184, 1185, 1186, 1190, 1191, 1192,
1196, 1200, 1201, 1204, 1206, 1207, 1213, 1223, 1224, 1228, 1230, 1231, 1235, 1238, 1241, 1244, 1246, 1248,
1250, 1255, 1257, 1266, 1267, 1268, 1269, 1270, 1271, 1272, 1273, 1275, 1277, 1278, 1282, 1283, 1284, 1285,
1288, 1300, 1301, 1303, 1304, 1305, 1311, 1312
```

**Prompt (fixed).**
- **Format:** zero-shot (no exemplars). The model's chat template (sha256 `cd8e9439f0570856…`, Qwen2.5 template) with its default system prompt ("You are Qwen, created by Alibaba Cloud. You are a helpful assistant."). One user turn:

  `{question}` + `"\nPlease reason step by step, and put your final answer within \boxed{}."`

  `add_generation_prompt=True`.
- **Answers:**
  - primary: the content of the last `\boxed{...}`;
  - secondary: the last number in the text;
  - both compared numerically with the gold `#### x` value.

**Decoding (fixed).**
- **Generation config:** a fresh `GenerationConfig`; the checkpoint's `generation_config` (`top_k=20, top_p=0.8, repetition_penalty=1.05`) is **not** used. `max_new_tokens` 1024, `repetition_penalty` 1.0, `top_k` 0, `top_p` 1.0. Generation stops at `<|im_end|>` (151645) or `<|endoftext|>` (151643).
- **Greedy:** `do_sample=False`.
- **Sampled:** `do_sample=True`, temperature 0.7. The torch seed (1, 2 or 3) is set once at the start of the cell.

**Grid.** 12 cells: batch size {1, 16, 64} × {greedy; T = 0.7 with seeds 1, 2, 3}, one run each.
- **Optional sub-arm G2 (precision):** Qwen2.5-1.5B-Instruct (commit `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`), fp16 vs fp32, greedy, batch size {1, 64}: 4 cells.

**Logged per item.** Prompt token count, all generated token ids, full text, extracted answers, correctness, stop reason (EOS or the 1024 limit), the number of generation steps with NaN/inf logits, and batch position. Each cell also writes a `metadata.json` (environment, versions, generation config, template hash, item hash, wall-clock).

**Analyses** (`src/explore_gen.py`; exploratory, unadjusted p-values, no decision rule):
1. Accuracy per cell, primary (boxed) with a Wilson 95% CI, plus the secondary accuracy, mean/median length, truncations and non-finite items.
2. Per-item answer flips between every pair of cells: n10/n01 with exact McNemar, and the number of items whose extracted answer changed.
3. For greedy pairs, the index of the first generated token that differs, per item. A strict prefix counts as diverging at the shorter length. Reported: the number of token-identical generations, and the median and IQR of the divergence index among diverged items.
4. For sampled cells: the spread across batch sizes at a fixed seed vs the spread across seeds at a fixed batch size. Both use the accuracy range and the mean pairwise flip rate.
   - **Interpretation caveat:** at T > 0, a different batch size also consumes the sampling RNG differently. The across-batch comparison therefore mixes numerical and RNG-stream effects, and the across-seed spread is the reference for it.
5. G2: the same analyses for fp16 vs fp32 at equal batch size, and across batch sizes within each precision.

**Pilot (before launching arm G).** `scripts/pilot_arm_g.sh` runs one bs1 greedy cell of the 7B model on the first 50 items, with max_new_tokens 1024. It reports:
- wall-clock and tokens per second;
- the length distribution and truncations;
- **the items with NaN/inf logits in fp16**;
- a projected GPU-hour total for arm G and G2.

The bs1 projection is measured. For bs16/bs64 the projection uses the measured length distribution (a batch runs until its longest item stops) with an assumed per-step cost, unless the optional `PROBE_BS64=1` measures one bs64 batch.

**Go / no-go:**
- If any pilot item has non-finite logits, arm G is not launched, and the result is reported as a finding.
- Otherwise the researcher decides on launch from the projection.

The pilot's outputs (`results/arm_g_pilot/`) are not arm G data. A rough estimate before the pilot is ~7–10 GPU-hours for arm G, dominated by the four bs1 cells, and ~1–2 GPU-hours for G2.

## 4. Arm T: temperature scaling of the registered MCQ outputs (post hoc, no new GPU runs)

- **Runs:** exactly the registered MCQ run set of each model, through `src/prereg_analysis.load_task` (imported, not modified), with its exclusions and joint non-finite item drop. This covers both models, all tasks, and every configuration: base batch × attention cells, GPTQ/AWQ seeds and batch cells, and bnb4 batch cells.
- **Scores:** the **unnormalized** (summed) option logliks from the `--log_samples` outputs. p_T = softmax(loglik / T).
- **Fit:** one T per model × benchmark × configuration (i.e. per run), minimizing mean NLL of the target over T ∈ [0.05, 20] by a bounded search on log T.
- **Cross-fitting:** 2 folds over items, from a seeded split: `default_rng(20261022 + task index)`, the same split for every run of a task, so comparisons stay paired. Each item is scaled with the T fitted on the other fold.
- **Reported:** before and after scaling, for each run:
  - ECE (15 equal-mass bins, L1) and debiased L2 calibration error (Kumar et al., square root);
  - Brier and NLL;
  - the two fitted temperatures.
- **Does quantization ΔECE survive scaling:** ΔECE = ECE(quant) − ECE(base) at the primary cell (bs16, boolq bs4), per seed and as the seed mean over GPTQ/AWQ seeds (bnb4: single run). It's given before and after scaling with a paired item bootstrap (B = 2000, temperatures held fixed, so the uncertainty of T is not propagated), and whether each 95% CI excludes 0.
- **Invariants:** T > 0 preserves every argmax, so accuracy and all flips are unchanged by construction. The code **asserts** identical predictions per run and identical flip counts per pair, and stops if either fails.

## 5. Order and commands

1. Registered pipeline (unchanged): `tmux new -d -s study 'cd ~/projects/quant-noise-floor && scripts/full_study_h3godel.sh'`
2. Arm G pilot: `tmux new -d -s pilotg 'cd ~/projects/quant-noise-floor && scripts/pilot_arm_g.sh'` (optionally with `PROBE_BS64=1`). This may run before or after step 1, but not during it.
3. Arm G, after reviewing the pilot: `tmux new -d -s armg 'cd ~/projects/quant-noise-floor && scripts/arm_g.sh'` (with G2: `ARM_G2=1 scripts/arm_g.sh`).
4. Arm T, after step 1 has completed: `scripts/arm_t.sh` (CPU only).

Each GPU script refuses to start while another GPU job runs. Every completed unit is synced to the checksum-verified network mirror (Amendment 1).

## 6. Entry for the deviations log (section 10)

| Date | Deviation | Reason | Results seen before the change? |
|---|---|---|---|
| 2026-10-22 | Amendment 2: exploratory arms G (generative GSM8K, batch size × decoding; optional G2 precision) and T (post-hoc temperature scaling of the registered MCQ outputs) added; registered design, code and decisions unchanged | Extend the noise-floor question to generation (Yuan et al. 2025) and test whether quantization ΔECE survives recalibration | Arm G: no. Arm T: the superseded Qwen h3gauss calibration results (Amendment 1); no scaled results. |
