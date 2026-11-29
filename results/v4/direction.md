# Direction of answer changes: drops vs leapfrogs (v4, POST HOC)

**POST HOC.** Requested 2026-11-29 after the v4 results were known. Exploratory, no confirmatory claim. CPU only, from the existing per-item logs; no new GPU runs.

1. **Is noise f ≈ 0.5?** Yes, for prompt-noise pairs taken in an arbitrary direction: pooled base-vs-base f is 0.44–0.54 and quantized-vs-quantized 0.45–0.54 (their expected value is exactly 0.5 by construction). Exception: moving *away from the default MMLU prompt* (default template / published option order) is itself lossy: f = 0.41 Llama, 0.44 Qwen.
2. **Is compression f clearly below 0.5 in every cell?** MMLU: yes, 6 of 6 (f 0.37–0.43, crossed CI below 0.5 and max-T p at the floor 0.0010). Commonsense: no. The point estimate is below 0.5 in 30 of 30 W4 cells, but only 15 of 30 are clearly below (crossed CI below 0.5 and max-T p < 0.05; f 0.27–0.49). The GPTQ-W3 control is clearly below in 10 of 10 (f 0.04–0.39).
3. **Is compression f below noise f?** Against arbitrary-direction noise: MMLU max-T p < 0.05 in 6/6, crossed CI below 0 in 3/6; commonsense both in 9/30. Against moving away from the default MMLU prompt, the difference is -0.038 to -0.007 and the crossed CI includes 0 in 6/6. So on MMLU, compression is as lossy as leaving the default prompt.

## Definitions

For a pair of runs A → B on the same items: drops = correct → incorrect, leapfrogs = incorrect → correct, volume = drops + leapfrogs, **f = leapfrogs / volume** (0.5 = balanced, below 0.5 = net loss). Nikolić et al., arXiv:2606.19558 (read from the abstract only).
- **Compression f**: base → method on the same draw, pooled over draws (sum of leapfrogs / sum of volume). MMLU uses letter scoring (raw loglik) on all 11 draws (templates t0, t1, t3, t4, t5; few-shot f0–f2; option order t0, s1–s3). Commonsense uses token-mean scoring on 10 draws (templates t0–t4; few-shot f1–f5).
- **Noise f (original method, = a7 in report.md)**: base → base across draws of the same source. Each pair is oriented in one fixed random direction (seed 20261119) and the pairs are pooled. A noise pair has no natural direction, so this f is 0.5 in expectation by construction. The table reproduces report.md a7 exactly in all 36 W4 cells (asserted in code).
- **Noise f, reference-oriented (new, post hoc)**: every pair runs from a source's first draw to its other draws. On MMLU that first draw is the default template / published option order (t0); for few-shot it is f0 (MMLU) or f1 (commonsense), an arbitrary choice. This version tests whether *leaving the default prompt* is itself directional.
- **CIs**: paired item bootstrap (B = 10,000) and crossed items × draws (draws resampled with replacement; noise draws within each source). The table shows crossed CIs; item-only CIs are in json/direction.json.
- **Tests** (v4 a1 framework): the units are per-draw values. A joint sign flip over draws feeds a Westfall-Young step-down max-T within a family: MMLU 6 cells over 11 draws (2^11 relabelings, two-sided floor 0.00098, one-sided 0.00049); commonsense 30 cells over 10 draws (floor 0.00195 two-sided, 0.00098 one-sided); GPTQ-W3 is its own family of 10. T1: f_comp(d) − 0.5. T2: f_comp(d) − noise f of the base pairs involving d. The table shows two-sided max-T p (as in v4); one-sided p are in the json.
- **Verdict**: *below 0.5* = crossed CI below 0.5 and T1 max-T p < 0.05; *below noise* = crossed CI of the difference below 0 and T2 max-T p < 0.05; *net loss, beyond noise* = both. When only the CI or only the test passes, the verdict says which.

## Main table (crossed 95% CIs; noise = original method)

| Benchmark | Model | Method | Compression f [CI] | Noise f [CI] | Difference [CI] | max-T p (T1 / T2) | Verdict |
|---|---|---|---|---|---|---|---|
| MMLU | Llama | GPTQ-W4 | 0.371 [0.354, 0.388] | 0.536 [0.451, 0.627] | -0.165 [-0.260, -0.078] | 0.0010 / 0.0010 | net loss, beyond noise |
| MMLU | Llama | AWQ-W4 | 0.389 [0.371, 0.409] | 0.536 [0.451, 0.627] | -0.147 [-0.241, -0.059] | 0.0010 / 0.0010 | net loss, beyond noise |
| MMLU | Llama | NF4 | 0.398 [0.377, 0.419] | 0.536 [0.451, 0.627] | -0.138 [-0.234, -0.050] | 0.0010 / 0.0010 | net loss, beyond noise |
| MMLU | Qwen | GPTQ-W4 | 0.419 [0.399, 0.439] | 0.502 [0.402, 0.589] | -0.082 [-0.172, +0.018] | 0.0010 / 0.0010 | below 0.5; below noise by test only |
| MMLU | Qwen | AWQ-W4 | 0.433 [0.402, 0.465] | 0.502 [0.402, 0.589] | -0.069 [-0.162, +0.033] | 0.0020 / 0.0039 | below 0.5; below noise by test only |
| MMLU | Qwen | NF4 | 0.424 [0.394, 0.458] | 0.502 [0.402, 0.589] | -0.078 [-0.168, +0.025] | 0.0020 / 0.0039 | below 0.5; below noise by test only |
| ARC-Easy | Llama | GPTQ-W4 | 0.344 [0.293, 0.401] | 0.442 [0.334, 0.582] | -0.098 [-0.247, +0.027] | 0.0020 / 0.0020 | below 0.5; below noise by test only |
| ARC-Easy | Llama | AWQ-W4 | 0.369 [0.299, 0.439] | 0.442 [0.334, 0.582] | -0.074 [-0.229, +0.058] | 0.0098 / 0.2734 | below 0.5; not distinguishable from noise |
| ARC-Easy | Llama | NF4 | 0.411 [0.346, 0.480] | 0.442 [0.334, 0.582] | -0.031 [-0.184, +0.100] | 0.1113 / 0.8145 | below 0.5 by CI only; not distinguishable from noise |
| ARC-Easy | Llama | GPTQ-W3 (control) | 0.128 [0.098, 0.164] | 0.442 [0.334, 0.582] | -0.314 [-0.458, -0.200] | 0.0020 / 0.0020 | net loss, beyond noise |
| ARC-Easy | Qwen | GPTQ-W4 | 0.453 [0.392, 0.515] | 0.523 [0.369, 0.673] | -0.070 [-0.230, +0.095] | 0.3105 / 0.2715 | not distinguishable from 0.5; not distinguishable from noise |
| ARC-Easy | Qwen | AWQ-W4 | 0.400 [0.347, 0.455] | 0.523 [0.369, 0.673] | -0.123 [-0.284, +0.038] | 0.0098 / 0.0020 | below 0.5; below noise by test only |
| ARC-Easy | Qwen | NF4 | 0.396 [0.318, 0.485] | 0.523 [0.369, 0.673] | -0.126 [-0.296, +0.049] | 0.1406 / 0.1113 | below 0.5 by CI only; not distinguishable from noise |
| ARC-Easy | Qwen | GPTQ-W3 (control) | 0.311 [0.271, 0.352] | 0.523 [0.369, 0.673] | -0.212 [-0.367, -0.052] | 0.0020 / 0.0020 | net loss, beyond noise |
| BoolQ | Llama | GPTQ-W4 | 0.446 [0.392, 0.498] | 0.494 [0.419, 0.581] | -0.048 [-0.150, +0.044] | 0.1289 / 0.5059 | below 0.5 by CI only; not distinguishable from noise |
| BoolQ | Llama | AWQ-W4 | 0.382 [0.333, 0.432] | 0.494 [0.419, 0.581] | -0.112 [-0.212, -0.022] | 0.0020 / 0.0078 | net loss, beyond noise |
| BoolQ | Llama | NF4 | 0.448 [0.379, 0.518] | 0.494 [0.419, 0.581] | -0.046 [-0.156, +0.057] | 0.3516 / 0.8145 | not distinguishable from 0.5; not distinguishable from noise |
| BoolQ | Llama | GPTQ-W3 (control) | 0.164 [0.139, 0.189] | 0.494 [0.419, 0.581] | -0.330 [-0.419, -0.251] | 0.0020 / 0.0020 | net loss, beyond noise |
| BoolQ | Qwen | GPTQ-W4 | 0.385 [0.330, 0.444] | 0.496 [0.420, 0.567] | -0.111 [-0.199, -0.017] | 0.0039 / 0.0020 | net loss, beyond noise |
| BoolQ | Qwen | AWQ-W4 | 0.433 [0.370, 0.500] | 0.496 [0.420, 0.567] | -0.063 [-0.157, +0.036] | 0.1113 / 0.1035 | not distinguishable from 0.5; not distinguishable from noise |
| BoolQ | Qwen | NF4 | 0.451 [0.387, 0.517] | 0.496 [0.420, 0.567] | -0.045 [-0.139, +0.053] | 0.3555 / 0.7598 | not distinguishable from 0.5; not distinguishable from noise |
| BoolQ | Qwen | GPTQ-W3 (control) | 0.336 [0.281, 0.393] | 0.496 [0.420, 0.567] | -0.160 [-0.248, -0.067] | 0.0020 / 0.0020 | net loss, beyond noise |
| PIQA | Llama | GPTQ-W4 | 0.403 [0.340, 0.469] | 0.509 [0.444, 0.580] | -0.106 [-0.201, -0.014] | 0.0020 / 0.0020 | net loss, beyond noise |
| PIQA | Llama | AWQ-W4 | 0.478 [0.398, 0.560] | 0.509 [0.444, 0.580] | -0.030 [-0.137, +0.073] | 0.8574 / 0.8145 | not distinguishable from 0.5; not distinguishable from noise |
| PIQA | Llama | NF4 | 0.364 [0.292, 0.441] | 0.509 [0.444, 0.580] | -0.145 [-0.247, -0.047] | 0.0020 / 0.0020 | net loss, beyond noise |
| PIQA | Llama | GPTQ-W3 (control) | 0.171 [0.140, 0.208] | 0.509 [0.444, 0.580] | -0.337 [-0.414, -0.266] | 0.0020 / 0.0020 | net loss, beyond noise |
| PIQA | Qwen | GPTQ-W4 | 0.475 [0.415, 0.536] | 0.499 [0.449, 0.548] | -0.024 [-0.102, +0.052] | 0.5977 / 0.8145 | not distinguishable from 0.5; not distinguishable from noise |
| PIQA | Qwen | AWQ-W4 | 0.396 [0.330, 0.463] | 0.499 [0.449, 0.548] | -0.103 [-0.187, -0.018] | 0.0410 / 0.0449 | net loss, beyond noise |
| PIQA | Qwen | NF4 | 0.494 [0.426, 0.561] | 0.499 [0.449, 0.548] | -0.004 [-0.088, +0.078] | 0.9082 / 0.8711 | not distinguishable from 0.5; not distinguishable from noise |
| PIQA | Qwen | GPTQ-W3 (control) | 0.383 [0.337, 0.429] | 0.499 [0.449, 0.548] | -0.115 [-0.183, -0.047] | 0.0020 / 0.0020 | net loss, beyond noise |
| OpenBookQA | Llama | GPTQ-W4 | 0.370 [0.274, 0.472] | 0.498 [0.392, 0.598] | -0.128 [-0.272, +0.017] | 0.0098 / 0.1055 | below 0.5; not distinguishable from noise |
| OpenBookQA | Llama | AWQ-W4 | 0.454 [0.341, 0.574] | 0.498 [0.392, 0.598] | -0.044 [-0.195, +0.112] | 0.8574 / 0.8711 | not distinguishable from 0.5; not distinguishable from noise |
| OpenBookQA | Llama | NF4 | 0.484 [0.359, 0.617] | 0.498 [0.392, 0.598] | -0.014 [-0.178, +0.153] | 0.9883 / 0.9902 | not distinguishable from 0.5; not distinguishable from noise |
| OpenBookQA | Llama | GPTQ-W3 (control) | 0.230 [0.164, 0.303] | 0.498 [0.392, 0.598] | -0.268 [-0.388, -0.141] | 0.0020 / 0.0020 | net loss, beyond noise |
| OpenBookQA | Qwen | GPTQ-W4 | 0.465 [0.364, 0.560] | 0.520 [0.411, 0.640] | -0.055 [-0.215, +0.092] | 0.6738 / 0.6953 | not distinguishable from 0.5; not distinguishable from noise |
| OpenBookQA | Qwen | AWQ-W4 | 0.415 [0.320, 0.515] | 0.520 [0.411, 0.640] | -0.105 [-0.254, +0.043] | 0.1113 / 0.1465 | not distinguishable from 0.5; not distinguishable from noise |
| OpenBookQA | Qwen | NF4 | 0.481 [0.378, 0.596] | 0.520 [0.411, 0.640] | -0.039 [-0.197, +0.121] | 0.9883 / 0.8438 | not distinguishable from 0.5; not distinguishable from noise |
| OpenBookQA | Qwen | GPTQ-W3 (control) | 0.389 [0.316, 0.468] | 0.520 [0.411, 0.640] | -0.131 [-0.271, +0.005] | 0.0020 / 0.0039 | below 0.5; below noise by test only |
| HellaSwag | Llama | GPTQ-W4 | 0.275 [0.244, 0.305] | 0.515 [0.433, 0.599] | -0.240 [-0.331, -0.153] | 0.0020 / 0.0020 | net loss, beyond noise |
| HellaSwag | Llama | AWQ-W4 | 0.386 [0.347, 0.425] | 0.515 [0.433, 0.599] | -0.128 [-0.224, -0.036] | 0.0020 / 0.0508 | below 0.5; below noise by CI only |
| HellaSwag | Llama | NF4 | 0.377 [0.329, 0.423] | 0.515 [0.433, 0.599] | -0.138 [-0.237, -0.043] | 0.0039 / 0.0586 | below 0.5; below noise by CI only |
| HellaSwag | Llama | GPTQ-W3 (control) | 0.043 [0.033, 0.057] | 0.515 [0.433, 0.599] | -0.471 [-0.557, -0.389] | 0.0020 / 0.0020 | net loss, beyond noise |
| HellaSwag | Qwen | GPTQ-W4 | 0.338 [0.300, 0.377] | 0.505 [0.447, 0.563] | -0.167 [-0.236, -0.100] | 0.0020 / 0.0020 | net loss, beyond noise |
| HellaSwag | Qwen | AWQ-W4 | 0.387 [0.348, 0.427] | 0.505 [0.447, 0.563] | -0.118 [-0.187, -0.049] | 0.0020 / 0.0059 | net loss, beyond noise |
| HellaSwag | Qwen | NF4 | 0.347 [0.315, 0.378] | 0.505 [0.447, 0.563] | -0.159 [-0.224, -0.094] | 0.0020 / 0.0020 | net loss, beyond noise |
| HellaSwag | Qwen | GPTQ-W3 (control) | 0.214 [0.186, 0.245] | 0.505 [0.447, 0.563] | -0.291 [-0.355, -0.226] | 0.0020 / 0.0020 | net loss, beyond noise |

All 36 of 30 W4 point estimates are below 0.5. Noise f is the same within a model × benchmark (one set of base pairs).

## MMLU: noise by source, and leaving the default prompt (post hoc)

| Model | Source | Noise f, original (arbitrary direction) | Noise f, from the default draw | f per move from the default draw |
|---|---|---|---|---|
| Llama | templates | 0.56 [0.55, 0.56] | 0.38 [0.36, 0.39] | t0->t1 0.45, t0->t3 0.51, t0->t4 0.28, t0->t5 0.40 |
| Llama | few-shot | 0.54 [0.52, 0.56] | 0.54 [0.51, 0.57] | f0->f1 0.57, f0->f2 0.51 |
| Llama | option order | 0.51 [0.50, 0.51] | 0.41 [0.39, 0.42] | t0->s1 0.41, t0->s2 0.40, t0->s3 0.42 |
| Qwen | templates | 0.51 [0.50, 0.51] | 0.39 [0.37, 0.41] | t0->t1 0.50, t0->t3 0.44, t0->t4 0.40, t0->t5 0.33 |
| Qwen | few-shot | 0.50 [0.47, 0.52] | 0.50 [0.46, 0.54] | f0->f1 0.50, f0->f2 0.51 |
| Qwen | option order | 0.49 [0.49, 0.50] | 0.48 [0.46, 0.50] | t0->s1 0.47, t0->s2 0.46, t0->s3 0.52 |

| Model | Method | Compression f | Noise f, from the default draw (pooled) | Difference [crossed CI] |
|---|---|---|---|---|
| Llama | GPTQ-W4 | 0.371 | 0.409 [0.366, 0.453] | -0.038 [-0.086, +0.007] |
| Llama | AWQ-W4 | 0.389 | 0.409 [0.366, 0.453] | -0.020 [-0.067, +0.027] |
| Llama | NF4 | 0.398 | 0.409 [0.366, 0.453] | -0.011 [-0.061, +0.035] |
| Qwen | GPTQ-W4 | 0.419 | 0.439 [0.398, 0.488] | -0.020 [-0.073, +0.026] |
| Qwen | AWQ-W4 | 0.433 | 0.439 [0.398, 0.488] | -0.007 [-0.066, +0.046] |
| Qwen | NF4 | 0.424 | 0.439 [0.398, 0.488] | -0.015 [-0.074, +0.039] |

On MMLU, the default template (t0) is also the most accurate one: t4 costs Llama about 9 pp and t5 costs Qwen about 6 pp. Shuffling the options away from the published order also costs Llama 3–4 pp. So the default-draw direction partly measures how good t0 and the published order are, not prompt noise as such. Both noise versions are reported; neither is preferred.

## Quantized vs quantized across draws (noise pairs within each method; original orientation)

| Benchmark | Model | GPTQ-W4 | AWQ-W4 | NF4 |
|---|---|---|---|---|
| MMLU | Llama | 0.527 | 0.539 | 0.529 |
| MMLU | Qwen | 0.495 | 0.498 | 0.509 |
| ARC-Easy | Llama | 0.450 | 0.455 | 0.467 |
| ARC-Easy | Qwen | 0.503 | 0.510 | 0.506 |
| BoolQ | Llama | 0.492 | 0.502 | 0.492 |
| BoolQ | Qwen | 0.489 | 0.497 | 0.478 |
| PIQA | Llama | 0.512 | 0.527 | 0.511 |
| PIQA | Qwen | 0.495 | 0.477 | 0.488 |
| OpenBookQA | Llama | 0.510 | 0.503 | 0.481 |
| OpenBookQA | Qwen | 0.509 | 0.517 | 0.529 |
| HellaSwag | Llama | 0.512 | 0.504 | 0.515 |
| HellaSwag | Qwen | 0.499 | 0.507 | 0.497 |

## Cross-check against the raw logs

9 pairs were recounted from the raw lm-eval files with separate code (analysis/v4_direction_check.py; it shares only the run-directory lookup). All match exactly: drops, leapfrogs and n. On option-shift draws, an exact match needs ties broken in the original option order, as the pipeline does; breaking them in shown order changes 1–5 counts (both are in json/direction_check.json).

| Pair | n | drops | leapfrogs | f | match |
|---|---|---|---|---|---|
| llama mmlu base:t0 -> gptq:t0 | 14042 | 1239 | 619 | 0.3332 | yes |
| llama mmlu base:s2 -> gptq:s2 | 14042 | 1043 | 609 | 0.3686 | yes |
| llama mmlu base:t0 -> base:s2 | 14042 | 1787 | 1167 | 0.3951 | yes |
| llama mmlu base:t0 -> base:t4 | 14042 | 1988 | 766 | 0.2781 | yes |
| qwen mmlu base:f1 -> bnb4:f1 | 14042 | 481 | 382 | 0.4426 | yes |
| qwen mmlu awq:t1 -> awq:t3 | 14042 | 793 | 523 | 0.3974 | yes |
| qwen arc_easy base:t0 -> awq:t0 | 2376 | 114 | 69 | 0.3770 | yes |
| qwen arc_easy base:t1 -> base:t3 | 2376 | 215 | 90 | 0.2951 | yes |
| llama hellaswag base:f2 -> gptq3:f2 | 10042 | 4410 | 131 | 0.0288 | yes |

## Caveats

- Everything here is post hoc. The direction question was asked after the v4 results were known.
- Noise pairs have no direction. The original-method noise f is near 0.5 by construction, so 'compression f < noise f' mostly re-tests 'compression f < 0.5'. The reference-oriented version is a choice too, and it makes MMLU compression indistinguishable from leaving the default prompt.
- On MMLU, max-T rejects in some cells where the crossed CI includes 0 (Qwen, T2). The sign flip uses per-draw units (11 draws); the crossed CI also resamples draws within each source. Quote both.
- Commonsense benchmarks are small (OpenBookQA 500 items), so many cells are inconclusive rather than balanced.
- Files: json/direction.json (all numbers, item-only and crossed CIs, one-sided p, per-draw f), json/direction_check.json, figures/direction.png / .pdf. Code: analysis/v4_direction.py, v4_direction_check.py, v4_direction_report.py.
