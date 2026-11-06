# Pre-registered analysis -- decision tables

Units files: /var/tmp/smv5809/qnf/results/eval_quant/_prereg/units_qwen.json, /var/tmp/smv5809/qnf/results/eval_quant_llama/_prereg/units_llama.json. Holm families: H1 m=30, H2 m=30, H3 m=30, H4.1 m=20, H4.2 m=20, H4.3 m=20; secondary BH-FDR q=0.05 per metric family (token:ece_l2db_sqrt m=30, token:brier m=30, token:nll m=30, token:ace m=30, token:acc m=30, token:kl m=30, raw:ece_em m=30, raw:ece_l2db_sqrt m=30, raw:brier m=30, raw:nll m=30, raw:ace m=30, raw:acc m=30, raw:allflips m=30, raw:kl m=30).
Effects: gptq/awq = mean over seeds (t, k-1 df, SE^2 = Var_boot + s^2/k); bnb4 = single run (item bootstrap). Rate CIs (AllFlips, KL) are displayed truncated at 0.

## H1 -- AllFlips rate vs numeric floor (token-mean; one-sided; REAL needs Holm p<0.05, rate > floor, rate >= floor + 1 pp)

| model | task | method | AllFlips rate | 95% CI | per-seed | n10/n01 per seed | floor | SESOI | p | p_holm | decision |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen | arc_easy | gptq | 0.1056 | [0.0881, 0.1231] | 0.0934, 0.1086, 0.0989, 0.1157, 0.1111 | 102/79 118/85 110/80 158/65 137/72 | 0.0024 | 0.0124 | 4.08e-05 | 9.79e-04 | REAL |
| qwen | arc_easy | awq | 0.0952 | [0.0797, 0.1107] | 0.0981, 0.0922, 0.0976, 0.0934, 0.0947 | 114/69 102/70 125/64 107/64 118/59 | 0.0024 | 0.0124 | 3.83e-05 | 9.57e-04 | REAL |
| qwen | arc_easy | bnb4 | 0.0955 | [0.0842, 0.1073] | 0.0955 | 135/54 | 0.0024 | 0.0124 | 1.00e-04 | 0.0021 | REAL |
| qwen | boolq | gptq | 0.0426 | [0.0338, 0.0515] | 0.0419, 0.0419, 0.0367, 0.0453, 0.0474 | 79/58 72/65 69/51 98/50 98/57 | 8.72e-04 | 0.0109 | 9.78e-05 | 0.0021 | REAL |
| qwen | boolq | awq | 0.0355 | [0.0268, 0.0441] | 0.0315, 0.0364, 0.0370, 0.0358, 0.0367 | 64/39 68/51 74/47 73/44 71/49 | 8.72e-04 | 0.0109 | 1.87e-04 | 0.0021 | REAL |
| qwen | boolq | bnb4 | 0.0278 | [0.0223, 0.0336] | 0.0278 | 37/54 | 8.72e-04 | 0.0109 | 1.00e-04 | 0.0021 | REAL |
| qwen | piqa | gptq | 0.0657 | [0.0536, 0.0779] | 0.0647, 0.0658, 0.0642, 0.0642, 0.0696 | 72/47 71/50 71/47 74/44 76/52 | 0.0016 | 0.0116 | 6.28e-05 | 0.0014 | REAL |
| qwen | piqa | awq | 0.0597 | [0.0453, 0.0742] | 0.0555, 0.0582, 0.0588, 0.0664, 0.0598 | 71/31 72/35 69/39 85/37 74/36 | 0.0016 | 0.0116 | 1.83e-04 | 0.0021 | REAL |
| qwen | piqa | bnb4 | 0.0495 | [0.0397, 0.0598] | 0.0495 | 52/39 | 0.0016 | 0.0116 | 1.00e-04 | 0.0021 | REAL |
| qwen | openbookqa | gptq | 0.0856 | [0.0565, 0.1147] | 0.0740, 0.0800, 0.0900, 0.0900, 0.0940 | 14/11 11/14 15/14 17/11 13/14 | 0.0020 | 0.0120 | 6.67e-04 | 0.0027 | REAL |
| qwen | openbookqa | awq | 0.0988 | [0.0650, 0.1326] | 0.1000, 0.0980, 0.1080, 0.0900, 0.0980 | 15/15 16/12 16/17 17/8 18/14 | 0.0020 | 0.0120 | 6.81e-04 | 0.0027 | REAL |
| qwen | openbookqa | bnb4 | 0.0760 | [0.0540, 0.1000] | 0.0760 | 9/11 | 0.0020 | 0.0120 | 1.00e-04 | 0.0021 | REAL |
| qwen | hellaswag | gptq | 0.0409 | [0.0365, 0.0453] | 0.0418, 0.0406, 0.0394, 0.0409, 0.0416 | 239/120 216/123 225/99 225/119 212/132 | 7.97e-04 | 0.0108 | 7.05e-06 | 2.04e-04 | REAL |
| qwen | hellaswag | awq | 0.0377 | [0.0330, 0.0424] | 0.0382, 0.0378, 0.0378, 0.0376, 0.0369 | 202/117 188/130 191/118 200/118 177/123 | 7.97e-04 | 0.0108 | 1.32e-05 | 3.69e-04 | REAL |
| qwen | hellaswag | bnb4 | 0.0363 | [0.0328, 0.0400] | 0.0363 | 197/103 | 7.97e-04 | 0.0108 | 1.00e-04 | 0.0021 | REAL |
| llama | arc_easy | gptq | 0.0964 | [0.0810, 0.1118] | 0.0947, 0.1086, 0.0930, 0.0901, 0.0955 | 119/68 161/48 110/77 108/65 108/82 | 0.0020 | 0.0120 | 3.50e-05 | 9.09e-04 | REAL |
| llama | arc_easy | awq | 0.0715 | [0.0575, 0.0854] | 0.0694, 0.0728, 0.0758, 0.0686, 0.0707 | 81/51 97/43 99/50 83/51 94/45 | 0.0020 | 0.0120 | 7.88e-05 | 0.0017 | REAL |
| llama | arc_easy | bnb4 | 0.0640 | [0.0543, 0.0741] | 0.0640 | 80/45 | 0.0020 | 0.0120 | 1.00e-04 | 0.0021 | REAL |
| llama | boolq | gptq | 0.0692 | [0.0533, 0.0851] | 0.0752, 0.0798, 0.0575, 0.0593, 0.0743 | 130/116 156/105 108/80 105/89 128/115 | 0.0018 | 0.0118 | 1.49e-04 | 0.0021 | REAL |
| llama | boolq | awq | 0.0445 | [0.0354, 0.0536] | 0.0443, 0.0468, 0.0440, 0.0446, 0.0425 | 92/53 101/52 95/49 90/56 83/56 | 0.0018 | 0.0118 | 1.01e-04 | 0.0021 | REAL |
| llama | boolq | bnb4 | 0.0428 | [0.0361, 0.0498] | 0.0428 | 71/69 | 0.0018 | 0.0118 | 1.00e-04 | 0.0021 | REAL |
| llama | piqa | gptq | 0.0473 | [0.0366, 0.0581] | 0.0484, 0.0479, 0.0441, 0.0484, 0.0479 | 52/37 52/36 50/31 50/39 50/38 | 0.0016 | 0.0116 | 1.47e-04 | 0.0021 | REAL |
| llama | piqa | awq | 0.0398 | [0.0279, 0.0518] | 0.0397, 0.0430, 0.0397, 0.0375, 0.0392 | 36/37 40/39 38/35 34/35 37/35 | 0.0016 | 0.0116 | 4.43e-04 | 0.0022 | REAL |
| llama | piqa | bnb4 | 0.0337 | [0.0256, 0.0424] | 0.0337 | 39/23 | 0.0016 | 0.0116 | 1.00e-04 | 0.0021 | REAL |
| llama | openbookqa | gptq | 0.0896 | [0.0585, 0.1207] | 0.0720, 0.0980, 0.1020, 0.0940, 0.0820 | 19/8 26/15 27/13 19/12 19/15 | 0.0040 | 0.0140 | 7.85e-04 | 0.0027 | REAL |
| llama | openbookqa | awq | 0.0820 | [0.0507, 0.1133] | 0.0840, 0.0840, 0.0760, 0.0820, 0.0840 | 18/14 18/14 16/13 16/15 16/15 | 0.0040 | 0.0140 | 0.0011 | 0.0027 | REAL |
| llama | openbookqa | bnb4 | 0.0740 | [0.0520, 0.0980] | 0.0740 | 14/13 | 0.0040 | 0.0140 | 1.00e-04 | 0.0021 | REAL |
| llama | hellaswag | gptq | 0.0512 | [0.0460, 0.0564] | 0.0524, 0.0526, 0.0490, 0.0515, 0.0506 | 321/122 318/125 289/114 310/118 300/127 | 9.96e-04 | 0.0110 | 5.87e-06 | 1.76e-04 | REAL |
| llama | hellaswag | awq | 0.0381 | [0.0330, 0.0431] | 0.0364, 0.0390, 0.0380, 0.0386, 0.0381 | 167/129 188/128 184/123 183/134 183/117 | 9.96e-04 | 0.0110 | 1.66e-05 | 4.48e-04 | REAL |
| llama | hellaswag | bnb4 | 0.0398 | [0.0360, 0.0438] | 0.0398 | 193/140 | 9.96e-04 | 0.0110 | 1.00e-04 | 0.0021 | REAL |

## H2 / H3 -- dECE (token-mean, 15 equal-mass bins). REAL: Holm p<0.05 & |d| > floor & |d| >= 0.01. EQUIVALENT: Holm-adjusted TOST p<0.05 (+-0.01)

| model | task | method | dECE | 95% CI | 90% CI | per-seed | sd seeds | floor | p | p_holm H2 | p_tost | p_holm H3 | decision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen | arc_easy | gptq | 0.0051 | [-0.0115, 0.0217] | [-0.0077, 0.0179] | 0.0124, 0.0080, 0.0072, 1.52e-04, -0.0022 | 0.0060 | 0.0021 | 0.4422 | 1.0000 | 0.2295 | 1.0000 | INCONCLUSIVE |
| qwen | arc_easy | awq | 0.0025 | [-0.0153, 0.0203] | [-0.0111, 0.0162] | -3.51e-04, 0.0024, 0.0101, 0.0062, -0.0057 | 0.0060 | 0.0021 | 0.7131 | 1.0000 | 0.1544 | 1.0000 | INCONCLUSIVE |
| qwen | arc_easy | bnb4 | -0.0020 | [-0.0140, 0.0155] | [-0.0117, 0.0130] | -0.0020 | n/a | 0.0021 | 0.9573 | 1.0000 | 0.1041 | 1.0000 | INCONCLUSIVE |
| qwen | boolq | gptq | 0.0036 | [-0.0059, 0.0130] | [-0.0037, 0.0109] | 0.0047, -0.0030, 0.0021, 0.0067, 0.0075 | 0.0042 | 9.19e-04 | 0.3504 | 1.0000 | 0.0665 | 1.0000 | INCONCLUSIVE |
| qwen | boolq | awq | 0.0074 | [-0.0015, 0.0163] | [5.34e-04, 0.0143] | 0.0074, 0.0048, 0.0082, 0.0089, 0.0077 | 0.0016 | 9.19e-04 | 0.0831 | 1.0000 | 0.2318 | 1.0000 | INCONCLUSIVE |
| qwen | boolq | bnb4 | -0.0062 | [-0.0122, -1.85e-04] | [-0.0112, -0.0011] | -0.0062 | n/a | 9.19e-04 | 0.0418 | 1.0000 | 0.1096 | 1.0000 | INCONCLUSIVE |
| qwen | piqa | gptq | -0.0046 | [-0.0213, 0.0121] | [-0.0174, 0.0082] | -0.0046, -0.0034, -3.26e-04, -0.0066, -0.0081 | 0.0030 | 0.0011 | 0.4865 | 1.0000 | 0.2100 | 1.0000 | INCONCLUSIVE |
| qwen | piqa | awq | -0.0139 | [-0.0341, 0.0064] | [-0.0294, 0.0017] | -0.0164, -0.0127, -0.0035, -0.0210, -0.0156 | 0.0065 | 0.0011 | 0.1300 | 1.0000 | 0.6875 | 1.0000 | INCONCLUSIVE |
| qwen | piqa | bnb4 | 4.73e-04 | [-0.0141, 0.0127] | [-0.0117, 0.0106] | 4.73e-04 | n/a | 0.0011 | 0.9363 | 1.0000 | 0.0794 | 1.0000 | INCONCLUSIVE |
| qwen | openbookqa | gptq | 0.0047 | [-0.0233, 0.0328] | [-0.0168, 0.0263] | 0.0078, -0.0057, 0.0013, 0.0147, 0.0055 | 0.0076 | 0.0040 | 0.6638 | 1.0000 | 0.3148 | 1.0000 | INCONCLUSIVE |
| qwen | openbookqa | awq | 0.0023 | [-0.0277, 0.0323] | [-0.0207, 0.0253] | 0.0015, 7.08e-04, -0.0040, 0.0113, 0.0019 | 0.0056 | 0.0040 | 0.8430 | 1.0000 | 0.2572 | 1.0000 | INCONCLUSIVE |
| qwen | openbookqa | bnb4 | 0.0014 | [-0.0271, 0.0215] | [-0.0225, 0.0173] | 0.0014 | n/a | 0.0040 | 0.8223 | 1.0000 | 0.2564 | 1.0000 | INCONCLUSIVE |
| qwen | hellaswag | gptq | -0.0047 | [-0.0090, -4.38e-04] | [-0.0080, -0.0014] | -0.0056, -0.0036, -0.0060, -0.0053, -0.0032 | 0.0013 | 3.95e-04 | 0.0377 | 1.0000 | 0.0137 | 0.3574 | INCONCLUSIVE |
| qwen | hellaswag | awq | -0.0030 | [-0.0076, 0.0017] | [-0.0066, 6.49e-04] | -0.0043, -0.0017, -0.0034, -0.0040, -0.0013 | 0.0014 | 3.95e-04 | 0.1555 | 1.0000 | 0.0070 | 0.1891 | INCONCLUSIVE |
| qwen | hellaswag | bnb4 | -0.0044 | [-0.0079, -0.0011] | [-0.0073, -0.0016] | -0.0044 | n/a | 3.95e-04 | 0.0116 | 0.3364 | 7.00e-04 | 0.0203 | EQUIVALENT |
| llama | arc_easy | gptq | -0.0052 | [-0.0242, 0.0138] | [-0.0198, 0.0094] | -0.0098, -0.0134, -0.0126, 0.0029, 0.0068 | 0.0094 | 0.0013 | 0.4883 | 1.0000 | 0.2619 | 1.0000 | INCONCLUSIVE |
| llama | arc_easy | awq | 0.0029 | [-0.0130, 0.0188] | [-0.0093, 0.0151] | 0.0062, -6.59e-04, 0.0032, 0.0032, 0.0027 | 0.0024 | 0.0013 | 0.6387 | 1.0000 | 0.1417 | 1.0000 | INCONCLUSIVE |
| llama | arc_easy | bnb4 | -0.0077 | [-0.0187, 0.0040] | [-0.0167, 0.0022] | -0.0077 | n/a | 0.0013 | 0.2136 | 1.0000 | 0.3040 | 1.0000 | INCONCLUSIVE |
| llama | boolq | gptq | 0.0050 | [-0.0090, 0.0191] | [-0.0058, 0.0158] | -0.0070, 0.0128, 0.0051, 0.0125, 0.0018 | 0.0082 | 9.97e-04 | 0.3771 | 1.0000 | 0.1913 | 1.0000 | INCONCLUSIVE |
| llama | boolq | awq | 0.0024 | [-0.0071, 0.0119] | [-0.0049, 0.0097] | 0.0012, 0.0020, 0.0025, 0.0038, 0.0024 | 9.53e-04 | 9.97e-04 | 0.5188 | 1.0000 | 0.0449 | 1.0000 | INCONCLUSIVE |
| llama | boolq | bnb4 | 0.0023 | [-0.0060, 0.0109] | [-0.0047, 0.0093] | 0.0023 | n/a | 9.97e-04 | 0.6289 | 1.0000 | 0.0387 | 0.9674 | INCONCLUSIVE |
| llama | piqa | gptq | -0.0016 | [-0.0150, 0.0119] | [-0.0119, 0.0087] | -0.0015, -0.0031, -0.0052, 0.0032, -0.0014 | 0.0031 | 0.0016 | 0.7617 | 1.0000 | 0.0782 | 1.0000 | INCONCLUSIVE |
| llama | piqa | awq | 0.0026 | [-0.0098, 0.0150] | [-0.0069, 0.0121] | 0.0030, 0.0028, 0.0027, 0.0030, 0.0015 | 6.25e-04 | 0.0016 | 0.5907 | 1.0000 | 0.0860 | 1.0000 | INCONCLUSIVE |
| llama | piqa | bnb4 | -0.0061 | [-0.0141, 0.0043] | [-0.0127, 0.0027] | -0.0061 | n/a | 0.0016 | 0.2790 | 1.0000 | 0.1418 | 1.0000 | INCONCLUSIVE |
| llama | openbookqa | gptq | 0.0269 | [-0.0032, 0.0570] | [0.0038, 0.0500] | 0.0252, 0.0215, 0.0329, 0.0321, 0.0227 | 0.0053 | 0.0035 | 0.0683 | 1.0000 | 0.9027 | 1.0000 | INCONCLUSIVE |
| llama | openbookqa | awq | 0.0203 | [-0.0151, 0.0557] | [-0.0068, 0.0475] | 0.0209, 0.0246, 0.0316, 0.0102, 0.0145 | 0.0084 | 0.0035 | 0.1857 | 1.0000 | 0.7687 | 1.0000 | INCONCLUSIVE |
| llama | openbookqa | bnb4 | 0.0187 | [-0.0187, 0.0368] | [-0.0144, 0.0319] | 0.0187 | n/a | 0.0035 | 0.5649 | 1.0000 | 0.4392 | 1.0000 | INCONCLUSIVE |
| llama | hellaswag | gptq | -0.0125 | [-0.0178, -0.0073] | [-0.0166, -0.0085] | -0.0140, -0.0131, -0.0123, -0.0141, -0.0092 | 0.0020 | 3.73e-04 | 0.0027 | 0.0800 | 0.8756 | 1.0000 | INCONCLUSIVE |
| llama | hellaswag | awq | -0.0021 | [-0.0068, 0.0025] | [-0.0057, 0.0014] | -3.45e-04, -0.0026, -0.0030, -0.0018, -0.0029 | 0.0011 | 3.73e-04 | 0.2720 | 1.0000 | 0.0046 | 0.1283 | INCONCLUSIVE |
| llama | hellaswag | bnb4 | -0.0016 | [-0.0053, 0.0019] | [-0.0047, 0.0014] | -0.0016 | n/a | 3.73e-04 | 0.3754 | 1.0000 | 1.00e-04 | 0.0030 | EQUIVALENT |

## H4 -- recipe (calibration-seed) noise, all seed pairs at the primary cell (Holm per H4.1 / H4.2 / H4.3 family)

| model | task | method | seed-pair AllFlips | floor | p_holm H4.1 | seed-pair abs dECE | ECE floor | p_holm H4.2 | abs method diff (seed-mean dECE) | recipe - method | 95% CI | p_holm H4.3 | decision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen | arc_easy | gptq | 0.1082 [0.0997, 0.1170] | 0.0024 | 0.0020 | 0.0074 | 0.0021 | 0.0220 | 0.0026 | 0.0048 | [-0.0044, 0.0119] | 1.0000 | flips ABOVE_FLOOR; dECE ABOVE_FLOOR; inconclusive |
| qwen | arc_easy | awq | 0.0458 [0.0399, 0.0520] | 0.0024 | 0.0020 | 0.0076 | 0.0021 | 0.0220 | 0.0026 | 0.0050 | [-0.0052, 0.0098] | 1.0000 | flips ABOVE_FLOOR; dECE ABOVE_FLOOR; inconclusive |
| qwen | boolq | gptq | 0.0472 [0.0422, 0.0525] | 8.72e-04 | 0.0020 | 0.0051 | 9.19e-04 | 0.0068 | 0.0038 | 0.0013 | [-0.0044, 0.0074] | 1.0000 | flips ABOVE_FLOOR; dECE ABOVE_FLOOR; inconclusive |
| qwen | boolq | awq | 0.0166 [0.0136, 0.0198] | 8.72e-04 | 0.0020 | 0.0018 | 9.19e-04 | 0.0834 | 0.0038 | -0.0020 | [-0.0070, 0.0030] | 1.0000 | flips ABOVE_FLOOR; dECE not shown; inconclusive |
| qwen | piqa | gptq | 0.0695 [0.0616, 0.0774] | 0.0016 | 0.0020 | 0.0037 | 0.0011 | 0.0096 | 0.0092 | -0.0055 | [-0.0132, 0.0079] | 1.0000 | flips ABOVE_FLOOR; dECE ABOVE_FLOOR; inconclusive |
| qwen | piqa | awq | 0.0298 [0.0245, 0.0356] | 0.0016 | 0.0020 | 0.0077 | 0.0011 | 0.0096 | 0.0092 | -0.0015 | [-0.0127, 0.0085] | 1.0000 | flips ABOVE_FLOOR; dECE ABOVE_FLOOR; inconclusive |
| qwen | openbookqa | gptq | 0.0810 [0.0646, 0.0980] | 0.0020 | 0.0020 | 0.0095 | 0.0040 | 0.0834 | 0.0024 | 0.0070 | [-0.0106, 0.0172] | 1.0000 | flips ABOVE_FLOOR; dECE not shown; inconclusive |
| qwen | openbookqa | awq | 0.0480 [0.0352, 0.0618] | 0.0020 | 0.0020 | 0.0063 | 0.0040 | 0.0834 | 0.0024 | 0.0039 | [-0.0117, 0.0156] | 1.0000 | flips ABOVE_FLOOR; dECE not shown; inconclusive |
| qwen | hellaswag | gptq | 0.0407 [0.0380, 0.0434] | 7.97e-04 | 0.0020 | 0.0015 | 3.95e-04 | 0.0182 | 0.0018 | -2.46e-04 | [-0.0030, 0.0027] | 1.0000 | flips ABOVE_FLOOR; dECE ABOVE_FLOOR; inconclusive |
| qwen | hellaswag | awq | 0.0193 [0.0174, 0.0212] | 7.97e-04 | 0.0020 | 0.0017 | 3.95e-04 | 0.0096 | 0.0018 | -1.38e-04 | [-0.0030, 0.0023] | 1.0000 | flips ABOVE_FLOOR; dECE ABOVE_FLOOR; inconclusive |
| llama | arc_easy | gptq | 0.0992 [0.0912, 0.1074] | 0.0020 | 0.0020 | 0.0112 | 0.0013 | 0.0020 | 0.0081 | 0.0031 | [-0.0072, 0.0145] | 1.0000 | flips ABOVE_FLOOR; dECE ABOVE_FLOOR; inconclusive |
| llama | arc_easy | awq | 0.0284 [0.0238, 0.0331] | 0.0020 | 0.0020 | 0.0028 | 0.0013 | 0.0707 | 0.0081 | -0.0053 | [-0.0140, 0.0049] | 1.0000 | flips ABOVE_FLOOR; dECE not shown; inconclusive |
| llama | boolq | gptq | 0.0618 [0.0563, 0.0676] | 0.0018 | 0.0020 | 0.0101 | 9.97e-04 | 0.0020 | 0.0026 | 0.0074 | [-7.27e-04, 0.0111] | 1.0000 | flips ABOVE_FLOOR; dECE ABOVE_FLOOR; inconclusive |
| llama | boolq | awq | 0.0212 [0.0177, 0.0247] | 0.0018 | 0.0020 | 0.0011 | 9.97e-04 | 0.0834 | 0.0026 | -0.0015 | [-0.0061, 0.0049] | 1.0000 | flips ABOVE_FLOOR; dECE not shown; inconclusive |
| llama | piqa | gptq | 0.0470 [0.0404, 0.0538] | 0.0016 | 0.0020 | 0.0037 | 0.0016 | 0.0630 | 0.0042 | -4.78e-04 | [-0.0094, 0.0075] | 1.0000 | flips ABOVE_FLOOR; dECE not shown; inconclusive |
| llama | piqa | awq | 0.0155 [0.0116, 0.0195] | 0.0016 | 0.0020 | 6.76e-04 | 0.0016 | 0.1419 | 0.0042 | -0.0035 | [-0.0120, 0.0030] | 1.0000 | flips ABOVE_FLOOR; dECE not shown; inconclusive |
| llama | openbookqa | gptq | 0.0880 [0.0714, 0.1054] | 0.0040 | 0.0020 | 0.0064 | 0.0035 | 0.0696 | 0.0065 | -1.07e-04 | [-0.0169, 0.0168] | 1.0000 | flips ABOVE_FLOOR; dECE not shown; inconclusive |
| llama | openbookqa | awq | 0.0316 [0.0212, 0.0428] | 0.0040 | 0.0020 | 0.0106 | 0.0035 | 0.0834 | 0.0065 | 0.0041 | [-0.0194, 0.0140] | 1.0000 | flips ABOVE_FLOOR; dECE not shown; inconclusive |
| llama | hellaswag | gptq | 0.0466 [0.0437, 0.0496] | 9.96e-04 | 0.0020 | 0.0023 | 3.73e-04 | 0.0020 | 0.0104 | -0.0081 | [-0.0111, -0.0041] | 0.0040 | flips ABOVE_FLOOR; dECE ABOVE_FLOOR; RECIPE<METHOD |
| llama | hellaswag | awq | 0.0151 [0.0134, 0.0168] | 9.96e-04 | 0.0020 | 0.0013 | 3.73e-04 | 0.0216 | 0.0104 | -0.0091 | [-0.0121, -0.0056] | 0.0040 | flips ABOVE_FLOOR; dECE ABOVE_FLOOR; RECIPE<METHOD |

## Secondary (exploratory; BH-FDR per metric family)

| model | task | method | mode | metric | delta / rate | 95% CI | floor | p | q_BH | note |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen | arc_easy | gptq | token | ece_l2db_sqrt | 0.0046 | [-0.0175, 0.0267] |  | 0.5945 | 0.8244 |  |
| qwen | arc_easy | awq | token | ece_l2db_sqrt | 0.0036 | [-0.0187, 0.0259] |  | 0.6748 | 0.8244 |  |
| qwen | arc_easy | bnb4 | token | ece_l2db_sqrt | -0.0036 | [-0.0207, 0.0154] |  | 0.7559 | 0.8399 |  |
| qwen | boolq | gptq | token | ece_l2db_sqrt | 0.0011 | [-0.0157, 0.0179] |  | 0.8660 | 0.9235 |  |
| qwen | boolq | awq | token | ece_l2db_sqrt | 0.0109 | [-0.0061, 0.0280] |  | 0.1500 | 0.4216 |  |
| qwen | boolq | bnb4 | token | ece_l2db_sqrt | -0.0098 | [-0.0218, 0.0021] |  | 0.1046 | 0.4216 |  |
| qwen | piqa | gptq | token | ece_l2db_sqrt | -0.0120 | [-0.0296, 0.0055] |  | 0.1294 | 0.4216 |  |
| qwen | piqa | awq | token | ece_l2db_sqrt | -0.0179 | [-0.0367, 9.22e-04] |  | 0.0576 | 0.3454 |  |
| qwen | piqa | bnb4 | token | ece_l2db_sqrt | -0.0062 | [-0.0200, 0.0078] |  | 0.3850 | 0.8043 |  |
| qwen | openbookqa | gptq | token | ece_l2db_sqrt | 0.0063 | [-0.0221, 0.0347] |  | 0.5726 | 0.8244 |  |
| qwen | openbookqa | awq | token | ece_l2db_sqrt | 0.0090 | [-0.0229, 0.0409] |  | 0.4778 | 0.8043 |  |
| qwen | openbookqa | bnb4 | token | ece_l2db_sqrt | -0.0014 | [-0.0276, 0.0198] |  | 0.7333 | 0.8399 |  |
| qwen | hellaswag | gptq | token | ece_l2db_sqrt | -0.0055 | [-0.0091, -0.0020] |  | 0.0126 | 0.1261 |  |
| qwen | hellaswag | awq | token | ece_l2db_sqrt | -0.0040 | [-0.0077, -2.95e-04] |  | 0.0401 | 0.3006 |  |
| qwen | hellaswag | bnb4 | token | ece_l2db_sqrt | -0.0050 | [-0.0076, -0.0023] |  | 2.00e-04 | 0.0060 |  |
| llama | arc_easy | gptq | token | ece_l2db_sqrt | -0.0075 | [-0.0286, 0.0137] |  | 0.3833 | 0.8043 |  |
| llama | arc_easy | awq | token | ece_l2db_sqrt | -6.68e-04 | [-0.0188, 0.0175] |  | 0.9235 | 0.9235 |  |
| llama | arc_easy | bnb4 | token | ece_l2db_sqrt | -0.0090 | [-0.0214, 0.0057] |  | 0.2578 | 0.6444 |  |
| llama | boolq | gptq | token | ece_l2db_sqrt | 0.0075 | [-0.0160, 0.0310] |  | 0.4239 | 0.8043 |  |
| llama | boolq | awq | token | ece_l2db_sqrt | 0.0030 | [-0.0136, 0.0196] |  | 0.6421 | 0.8244 |  |
| llama | boolq | bnb4 | token | ece_l2db_sqrt | 0.0065 | [-0.0088, 0.0182] |  | 0.4826 | 0.8043 |  |
| llama | piqa | gptq | token | ece_l2db_sqrt | -0.0024 | [-0.0173, 0.0125] |  | 0.6813 | 0.8244 |  |
| llama | piqa | awq | token | ece_l2db_sqrt | 0.0022 | [-0.0119, 0.0164] |  | 0.6870 | 0.8244 |  |
| llama | piqa | bnb4 | token | ece_l2db_sqrt | -0.0034 | [-0.0136, 0.0059] |  | 0.4364 | 0.8043 |  |
| llama | openbookqa | gptq | token | ece_l2db_sqrt | 0.0254 | [-0.0056, 0.0565] |  | 0.0852 | 0.4216 |  |
| llama | openbookqa | awq | token | ece_l2db_sqrt | 0.0059 | [-0.0258, 0.0375] |  | 0.6325 | 0.8244 |  |
| llama | openbookqa | bnb4 | token | ece_l2db_sqrt | 0.0053 | [-0.0235, 0.0274] |  | 0.9211 | 0.9235 |  |
| llama | hellaswag | gptq | token | ece_l2db_sqrt | -0.0124 | [-0.0169, -0.0078] |  | 0.0016 | 0.0247 |  |
| llama | hellaswag | awq | token | ece_l2db_sqrt | -0.0027 | [-0.0064, 0.0011] |  | 0.1234 | 0.4216 |  |
| llama | hellaswag | bnb4 | token | ece_l2db_sqrt | -0.0020 | [-0.0049, 7.48e-04] |  | 0.1546 | 0.4216 |  |
| qwen | arc_easy | gptq | token | brier | 0.0347 | [0.0150, 0.0544] |  | 0.0081 | 0.0174 |  |
| qwen | arc_easy | awq | token | brier | 0.0307 | [0.0169, 0.0445] |  | 0.0035 | 0.0095 |  |
| qwen | arc_easy | bnb4 | token | brier | 0.0438 | [0.0365, 0.0516] |  | 2.00e-04 | 6.67e-04 |  |
| qwen | boolq | gptq | token | brier | 0.0145 | [-0.0013, 0.0304] |  | 0.0636 | 0.0908 |  |
| qwen | boolq | awq | token | brier | 0.0157 | [0.0023, 0.0292] |  | 0.0312 | 0.0520 |  |
| qwen | boolq | bnb4 | token | brier | -0.0035 | [-0.0121, 0.0051] |  | 0.4090 | 0.4924 |  |
| qwen | piqa | gptq | token | brier | 0.0054 | [-8.44e-04, 0.0116] |  | 0.0744 | 0.1014 |  |
| qwen | piqa | awq | token | brier | 0.0089 | [0.0019, 0.0159] |  | 0.0240 | 0.0450 |  |
| qwen | piqa | bnb4 | token | brier | 0.0057 | [7.10e-04, 0.0105] |  | 0.0222 | 0.0444 |  |
| qwen | openbookqa | gptq | token | brier | 0.0034 | [-0.0113, 0.0182] |  | 0.5529 | 0.6143 |  |
| qwen | openbookqa | awq | token | brier | 1.55e-04 | [-0.0175, 0.0178] |  | 0.9817 | 0.9817 |  |
| qwen | openbookqa | bnb4 | token | brier | 0.0042 | [-0.0056, 0.0139] |  | 0.4104 | 0.4924 |  |
| qwen | hellaswag | gptq | token | brier | 0.0098 | [0.0081, 0.0116] |  | 1.05e-04 | 6.67e-04 |  |
| qwen | hellaswag | awq | token | brier | 0.0066 | [0.0056, 0.0076] |  | 5.89e-05 | 5.89e-04 |  |
| qwen | hellaswag | bnb4 | token | brier | 0.0088 | [0.0081, 0.0094] |  | 2.00e-04 | 6.67e-04 |  |
| llama | arc_easy | gptq | token | brier | 0.0312 | [0.0062, 0.0563] |  | 0.0257 | 0.0454 |  |
| llama | arc_easy | awq | token | brier | 0.0243 | [0.0152, 0.0334] |  | 0.0018 | 0.0053 |  |
| llama | arc_easy | bnb4 | token | brier | 0.0107 | [0.0064, 0.0150] |  | 2.00e-04 | 6.67e-04 |  |
| llama | boolq | gptq | token | brier | 0.0076 | [-0.0028, 0.0179] |  | 0.1123 | 0.1465 |  |
| llama | boolq | awq | token | brier | 0.0157 | [0.0082, 0.0232] |  | 0.0044 | 0.0102 |  |
| llama | boolq | bnb4 | token | brier | 0.0021 | [-0.0032, 0.0072] |  | 0.4440 | 0.5123 |  |
| llama | piqa | gptq | token | brier | 0.0093 | [0.0048, 0.0137] |  | 0.0044 | 0.0102 |  |
| llama | piqa | awq | token | brier | 0.0039 | [3.72e-04, 0.0074] |  | 0.0372 | 0.0588 |  |
| llama | piqa | bnb4 | token | brier | 0.0041 | [0.0019, 0.0063] |  | 2.00e-04 | 6.67e-04 |  |
| llama | openbookqa | gptq | token | brier | 0.0167 | [-1.03e-04, 0.0334] |  | 0.0509 | 0.0763 |  |
| llama | openbookqa | awq | token | brier | 0.0022 | [-0.0089, 0.0133] |  | 0.6108 | 0.6544 |  |
| llama | openbookqa | bnb4 | token | brier | 4.56e-04 | [-0.0080, 0.0087] |  | 0.9109 | 0.9423 |  |
| llama | hellaswag | gptq | token | brier | 0.0148 | [0.0130, 0.0166] |  | 2.24e-05 | 5.89e-04 |  |
| llama | hellaswag | awq | token | brier | 0.0061 | [0.0052, 0.0070] |  | 5.37e-05 | 5.89e-04 |  |
| llama | hellaswag | bnb4 | token | brier | 0.0058 | [0.0051, 0.0064] |  | 2.00e-04 | 6.67e-04 |  |
| qwen | arc_easy | gptq | token | nll | 0.0706 | [0.0266, 0.1145] |  | 0.0112 | 0.0240 |  |
| qwen | arc_easy | awq | token | nll | 0.0595 | [0.0308, 0.0882] |  | 0.0045 | 0.0135 |  |
| qwen | arc_easy | bnb4 | token | nll | 0.0848 | [0.0697, 0.1008] |  | 2.00e-04 | 7.50e-04 |  |
| qwen | boolq | gptq | token | nll | -0.0332 | [-0.1334, 0.0670] |  | 0.4096 | 0.4915 |  |
| qwen | boolq | awq | token | nll | 0.0791 | [0.0150, 0.1431] |  | 0.0267 | 0.0500 |  |
| qwen | boolq | bnb4 | token | nll | 0.0043 | [-0.0358, 0.0444] |  | 0.8477 | 0.8769 |  |
| qwen | piqa | gptq | token | nll | 0.0057 | [-0.0033, 0.0146] |  | 0.1548 | 0.2019 |  |
| qwen | piqa | awq | token | nll | 0.0081 | [-0.0017, 0.0179] |  | 0.0824 | 0.1179 |  |
| qwen | piqa | bnb4 | token | nll | 0.0069 | [3.66e-04, 0.0134] |  | 0.0372 | 0.0620 |  |
| qwen | openbookqa | gptq | token | nll | 0.0016 | [-0.0348, 0.0379] |  | 0.9112 | 0.9112 |  |
| qwen | openbookqa | awq | token | nll | -0.0065 | [-0.0462, 0.0332] |  | 0.6728 | 0.7209 |  |
| qwen | openbookqa | bnb4 | token | nll | 0.0349 | [0.0065, 0.0639] |  | 0.0178 | 0.0356 |  |
| qwen | hellaswag | gptq | token | nll | 0.0158 | [0.0127, 0.0189] |  | 1.43e-04 | 7.50e-04 |  |
| qwen | hellaswag | awq | token | nll | 0.0105 | [0.0088, 0.0122] |  | 6.88e-05 | 6.88e-04 |  |
| qwen | hellaswag | bnb4 | token | nll | 0.0142 | [0.0132, 0.0153] |  | 2.00e-04 | 7.50e-04 |  |
| llama | arc_easy | gptq | token | nll | 0.0636 | [0.0051, 0.1221] |  | 0.0393 | 0.0620 |  |
| llama | arc_easy | awq | token | nll | 0.0424 | [0.0244, 0.0605] |  | 0.0028 | 0.0095 |  |
| llama | arc_easy | bnb4 | token | nll | 0.0122 | [0.0034, 0.0209] |  | 0.0060 | 0.0150 |  |
| llama | boolq | gptq | token | nll | 0.0140 | [-0.0029, 0.0308] |  | 0.0825 | 0.1179 |  |
| llama | boolq | awq | token | nll | 0.0215 | [0.0098, 0.0331] |  | 0.0070 | 0.0161 |  |
| llama | boolq | bnb4 | token | nll | 0.0030 | [-0.0050, 0.0109] |  | 0.4644 | 0.5358 |  |
| llama | piqa | gptq | token | nll | 0.0104 | [0.0051, 0.0157] |  | 0.0054 | 0.0148 |  |
| llama | piqa | awq | token | nll | 0.0035 | [-9.89e-04, 0.0080] |  | 0.0963 | 0.1313 |  |
| llama | piqa | bnb4 | token | nll | 0.0045 | [0.0020, 0.0070] |  | 2.00e-04 | 7.50e-04 |  |
| llama | openbookqa | gptq | token | nll | 0.0458 | [0.0060, 0.0856] |  | 0.0330 | 0.0582 |  |
| llama | openbookqa | awq | token | nll | 0.0093 | [-0.0177, 0.0363] |  | 0.3934 | 0.4915 |  |
| llama | openbookqa | bnb4 | token | nll | 0.0073 | [-0.0147, 0.0302] |  | 0.5139 | 0.5711 |  |
| llama | hellaswag | gptq | token | nll | 0.0238 | [0.0208, 0.0269] |  | 2.61e-05 | 6.88e-04 |  |
| llama | hellaswag | awq | token | nll | 0.0101 | [0.0086, 0.0116] |  | 5.23e-05 | 6.88e-04 |  |
| llama | hellaswag | bnb4 | token | nll | 0.0090 | [0.0079, 0.0100] |  | 2.00e-04 | 7.50e-04 |  |
| qwen | arc_easy | gptq | token | ace | 0.0033 | [-0.0036, 0.0101] |  | 0.2597 | 0.7084 |  |
| qwen | arc_easy | awq | token | ace | 0.0028 | [-0.0046, 0.0103] |  | 0.3511 | 0.7619 |  |
| qwen | arc_easy | bnb4 | token | ace | -3.18e-04 | [-0.0051, 0.0058] |  | 0.9169 | 0.9777 |  |
| qwen | boolq | gptq | token | ace | 0.0111 | [-0.0053, 0.0274] |  | 0.1329 | 0.4983 |  |
| qwen | boolq | awq | token | ace | 0.0085 | [-0.0016, 0.0186] |  | 0.0791 | 0.4738 |  |
| qwen | boolq | bnb4 | token | ace | -0.0013 | [-0.0093, 0.0076] |  | 0.7537 | 0.9343 |  |
| qwen | piqa | gptq | token | ace | -1.42e-04 | [-0.0174, 0.0171] |  | 0.9829 | 0.9829 |  |
| qwen | piqa | awq | token | ace | -0.0066 | [-0.0268, 0.0135] |  | 0.4127 | 0.7619 |  |
| qwen | piqa | bnb4 | token | ace | 8.33e-04 | [-0.0123, 0.0158] |  | 0.8097 | 0.9343 |  |
| qwen | openbookqa | gptq | token | ace | 0.0010 | [-0.0129, 0.0150] |  | 0.8460 | 0.9400 |  |
| qwen | openbookqa | awq | token | ace | 0.0015 | [-0.0134, 0.0164] |  | 0.7913 | 0.9343 |  |
| qwen | openbookqa | bnb4 | token | ace | 0.0067 | [-0.0112, 0.0118] |  | 0.9451 | 0.9777 |  |
| qwen | hellaswag | gptq | token | ace | -0.0021 | [-0.0040, -2.59e-04] |  | 0.0341 | 0.4360 |  |
| qwen | hellaswag | awq | token | ace | -0.0016 | [-0.0035, 3.09e-04] |  | 0.0810 | 0.4738 |  |
| qwen | hellaswag | bnb4 | token | ace | -0.0020 | [-0.0030, -5.60e-05] |  | 0.0436 | 0.4360 |  |
| llama | arc_easy | gptq | token | ace | -0.0024 | [-0.0095, 0.0047] |  | 0.3966 | 0.7619 |  |
| llama | arc_easy | awq | token | ace | 6.24e-04 | [-0.0055, 0.0067] |  | 0.7907 | 0.9343 |  |
| llama | arc_easy | bnb4 | token | ace | -8.31e-04 | [-0.0057, 0.0032] |  | 0.5763 | 0.8645 |  |
| llama | boolq | gptq | token | ace | 0.0081 | [-0.0086, 0.0248] |  | 0.2498 | 0.7084 |  |
| llama | boolq | awq | token | ace | 0.0065 | [-0.0052, 0.0181] |  | 0.1985 | 0.6615 |  |
| llama | boolq | bnb4 | token | ace | 0.0015 | [-0.0055, 0.0105] |  | 0.5619 | 0.8645 |  |
| llama | piqa | gptq | token | ace | -0.0117 | [-0.0267, 0.0032] |  | 0.0948 | 0.4738 |  |
| llama | piqa | awq | token | ace | -0.0035 | [-0.0188, 0.0119] |  | 0.5659 | 0.8645 |  |
| llama | piqa | bnb4 | token | ace | -0.0075 | [-0.0178, 0.0056] |  | 0.3216 | 0.7619 |  |
| llama | openbookqa | gptq | token | ace | 0.0097 | [-0.0039, 0.0232] |  | 0.1185 | 0.4983 |  |
| llama | openbookqa | awq | token | ace | 0.0055 | [-0.0092, 0.0202] |  | 0.3597 | 0.7619 |  |
| llama | openbookqa | bnb4 | token | ace | 0.0071 | [-0.0091, 0.0135] |  | 0.7245 | 0.9343 |  |
| llama | hellaswag | gptq | token | ace | -0.0050 | [-0.0070, -0.0030] |  | 0.0024 | 0.0725 |  |
| llama | hellaswag | awq | token | ace | -5.75e-04 | [-0.0024, 0.0013] |  | 0.4318 | 0.7619 |  |
| llama | hellaswag | bnb4 | token | ace | -3.03e-04 | [-0.0018, 0.0011] |  | 0.6267 | 0.8953 |  |
| qwen | arc_easy | gptq | token | acc | -0.0205 | [-0.0405, -5.81e-04] |  | 0.0461 | 0.0947 | SESOI 0.0129 (MDE 0.0129); exploratory (MDE > 1 pp) |
| qwen | arc_easy | awq | token | acc | -0.0202 | [-0.0356, -0.0049] |  | 0.0217 | 0.0687 | SESOI 0.0129 (MDE 0.0129); exploratory (MDE > 1 pp) |
| qwen | arc_easy | bnb4 | token | acc | -0.0341 | [-0.0459, -0.0227] |  | 3.43e-09 | 1.03e-07 | SESOI 0.0129 (MDE 0.0129); exploratory (MDE > 1 pp); >= SESOI |
| qwen | boolq | gptq | token | acc | -0.0083 | [-0.0182, 0.0016] |  | 0.0815 | 0.1359 | SESOI 0.0110 (MDE 0.0110); exploratory (MDE > 1 pp) |
| qwen | boolq | awq | token | acc | -0.0073 | [-0.0159, 0.0012] |  | 0.0749 | 0.1322 | SESOI 0.0110 (MDE 0.0110); exploratory (MDE > 1 pp) |
| qwen | boolq | bnb4 | token | acc | 0.0052 | [-6.12e-04, 0.0110] |  | 0.0929 | 0.1468 | SESOI 0.0110 (MDE 0.0110); exploratory (MDE > 1 pp) |
| qwen | piqa | gptq | token | acc | -0.0135 | [-0.0262, -7.42e-04] |  | 0.0425 | 0.0947 | SESOI 0.0146 (MDE 0.0146); exploratory (MDE > 1 pp) |
| qwen | piqa | awq | token | acc | -0.0210 | [-0.0357, -0.0063] |  | 0.0167 | 0.0626 | SESOI 0.0146 (MDE 0.0146); exploratory (MDE > 1 pp) |
| qwen | piqa | bnb4 | token | acc | -0.0071 | [-0.0169, 0.0033] |  | 0.2082 | 0.2715 | SESOI 0.0146 (MDE 0.0146); exploratory (MDE > 1 pp) |
| qwen | openbookqa | gptq | token | acc | -0.0024 | [-0.0265, 0.0217] |  | 0.7961 | 0.9153 | SESOI 0.0280 (MDE 0.0280); exploratory (MDE > 1 pp) |
| qwen | openbookqa | awq | token | acc | -0.0064 | [-0.0349, 0.0221] |  | 0.5667 | 0.7084 | SESOI 0.0280 (MDE 0.0280); exploratory (MDE > 1 pp) |
| qwen | openbookqa | bnb4 | token | acc | 0.0040 | [-0.0140, 0.0220] |  | 0.8238 | 0.9153 | SESOI 0.0280 (MDE 0.0280); exploratory (MDE > 1 pp) |
| qwen | hellaswag | gptq | token | acc | -0.0104 | [-0.0150, -0.0058] |  | 0.0032 | 0.0194 | SESOI 0.0100 (MDE 0.0063); confirmatory-grade; >= SESOI |
| qwen | hellaswag | awq | token | acc | -0.0070 | [-0.0117, -0.0023] |  | 0.0141 | 0.0605 | SESOI 0.0100 (MDE 0.0063); confirmatory-grade |
| qwen | hellaswag | bnb4 | token | acc | -0.0094 | [-0.0127, -0.0060] |  | 6.22e-08 | 9.33e-07 | SESOI 0.0100 (MDE 0.0063); confirmatory-grade |
| llama | arc_easy | gptq | token | acc | -0.0224 | [-0.0444, -4.21e-04] |  | 0.0474 | 0.0947 | SESOI 0.0129 (MDE 0.0129); exploratory (MDE > 1 pp) |
| llama | arc_easy | awq | token | acc | -0.0180 | [-0.0319, -0.0041] |  | 0.0229 | 0.0687 | SESOI 0.0129 (MDE 0.0129); exploratory (MDE > 1 pp) |
| llama | arc_easy | bnb4 | token | acc | -0.0147 | [-0.0240, -0.0055] |  | 0.0022 | 0.0167 | SESOI 0.0129 (MDE 0.0129); exploratory (MDE > 1 pp); >= SESOI |
| llama | boolq | gptq | token | acc | -0.0075 | [-0.0194, 0.0044] |  | 0.1568 | 0.2138 | SESOI 0.0110 (MDE 0.0110); exploratory (MDE > 1 pp) |
| llama | boolq | awq | token | acc | -0.0119 | [-0.0218, -0.0021] |  | 0.0283 | 0.0764 | SESOI 0.0110 (MDE 0.0110); exploratory (MDE > 1 pp) |
| llama | boolq | bnb4 | token | acc | -6.12e-04 | [-0.0076, 0.0067] |  | 0.9327 | 0.9648 | SESOI 0.0110 (MDE 0.0110); exploratory (MDE > 1 pp) |
| llama | piqa | gptq | token | acc | -0.0079 | [-0.0190, 0.0031] |  | 0.1177 | 0.1765 | SESOI 0.0146 (MDE 0.0146); exploratory (MDE > 1 pp) |
| llama | piqa | awq | token | acc | -4.35e-04 | [-0.0124, 0.0116] |  | 0.9247 | 0.9648 | SESOI 0.0146 (MDE 0.0146); exploratory (MDE > 1 pp) |
| llama | piqa | bnb4 | token | acc | -0.0087 | [-0.0174, -5.44e-04] |  | 0.0559 | 0.1048 | SESOI 0.0146 (MDE 0.0146); exploratory (MDE > 1 pp) |
| llama | openbookqa | gptq | token | acc | -0.0188 | [-0.0463, 0.0087] |  | 0.1306 | 0.1866 | SESOI 0.0280 (MDE 0.0280); exploratory (MDE > 1 pp) |
| llama | openbookqa | awq | token | acc | -0.0052 | [-0.0340, 0.0236] |  | 0.6423 | 0.7707 | SESOI 0.0280 (MDE 0.0280); exploratory (MDE > 1 pp) |
| llama | openbookqa | bnb4 | token | acc | -0.0020 | [-0.0220, 0.0180] |  | 1.0000 | 1.0000 | SESOI 0.0280 (MDE 0.0280); exploratory (MDE > 1 pp) |
| llama | hellaswag | gptq | token | acc | -0.0186 | [-0.0233, -0.0138] |  | 4.20e-04 | 0.0042 | SESOI 0.0100 (MDE 0.0063); confirmatory-grade; >= SESOI |
| llama | hellaswag | awq | token | acc | -0.0055 | [-0.0101, -8.35e-04] |  | 0.0306 | 0.0764 | SESOI 0.0100 (MDE 0.0063); confirmatory-grade |
| llama | hellaswag | bnb4 | token | acc | -0.0053 | [-0.0090, -0.0017] |  | 0.0043 | 0.0215 | SESOI 0.0100 (MDE 0.0063); confirmatory-grade |
| qwen | arc_easy | gptq | token | kl | 0.0678 | [0.0523, 0.0834] | 9.97e-06 | 1.33e-04 | 1.82e-04 |  |
| qwen | arc_easy | awq | token | kl | 0.0507 | [0.0429, 0.0585] | 9.97e-06 | 2.74e-05 | 1.03e-04 |  |
| qwen | arc_easy | bnb4 | token | kl | 0.0499 | [0.0448, 0.0556] | 9.97e-06 | 1.00e-04 | 1.43e-04 |  |
| qwen | boolq | gptq | token | kl | 0.1079 | [0.0814, 0.1345] | 1.48e-05 | 1.76e-04 | 2.20e-04 |  |
| qwen | boolq | awq | token | kl | 0.0981 | [0.0724, 0.1239] | 1.48e-05 | 2.26e-04 | 2.60e-04 |  |
| qwen | boolq | bnb4 | token | kl | 0.0807 | [0.0627, 0.1012] | 1.48e-05 | 1.00e-04 | 1.43e-04 |  |
| qwen | piqa | gptq | token | kl | 0.0102 | [0.0087, 0.0116] | 2.37e-06 | 1.83e-05 | 8.20e-05 |  |
| qwen | piqa | awq | token | kl | 0.0088 | [0.0071, 0.0106] | 2.37e-06 | 7.56e-05 | 1.43e-04 |  |
| qwen | piqa | bnb4 | token | kl | 0.0078 | [0.0068, 0.0089] | 2.37e-06 | 1.00e-04 | 1.43e-04 |  |
| qwen | openbookqa | gptq | token | kl | 0.0284 | [0.0203, 0.0364] | 5.04e-06 | 3.10e-04 | 3.10e-04 |  |
| qwen | openbookqa | awq | token | kl | 0.0239 | [0.0172, 0.0306] | 5.04e-06 | 2.94e-04 | 3.09e-04 |  |
| qwen | openbookqa | bnb4 | token | kl | 0.0197 | [0.0149, 0.0259] | 5.04e-06 | 1.00e-04 | 1.43e-04 |  |
| qwen | hellaswag | gptq | token | kl | 0.0025 | [0.0024, 0.0026] | 8.33e-07 | 2.39e-07 | 3.58e-06 |  |
| qwen | hellaswag | awq | token | kl | 0.0023 | [0.0022, 0.0024] | 8.33e-07 | 1.98e-07 | 3.58e-06 |  |
| qwen | hellaswag | bnb4 | token | kl | 0.0020 | [0.0020, 0.0021] | 8.33e-07 | 1.00e-04 | 1.43e-04 |  |
| llama | arc_easy | gptq | token | kl | 0.0444 | [0.0319, 0.0569] | 3.51e-06 | 2.98e-04 | 3.09e-04 |  |
| llama | arc_easy | awq | token | kl | 0.0206 | [0.0177, 0.0235] | 3.51e-06 | 1.91e-05 | 8.20e-05 |  |
| llama | arc_easy | bnb4 | token | kl | 0.0162 | [0.0148, 0.0178] | 3.51e-06 | 1.00e-04 | 1.43e-04 |  |
| llama | boolq | gptq | token | kl | 0.0444 | [0.0338, 0.0550] | 3.76e-06 | 1.58e-04 | 2.06e-04 |  |
| llama | boolq | awq | token | kl | 0.0205 | [0.0181, 0.0228] | 3.76e-06 | 9.01e-06 | 5.41e-05 |  |
| llama | boolq | bnb4 | token | kl | 0.0201 | [0.0180, 0.0227] | 3.76e-06 | 1.00e-04 | 1.43e-04 |  |
| llama | piqa | gptq | token | kl | 0.0037 | [0.0031, 0.0043] | 7.53e-07 | 3.59e-05 | 1.20e-04 |  |
| llama | piqa | awq | token | kl | 0.0020 | [0.0016, 0.0024] | 7.53e-07 | 9.21e-05 | 1.43e-04 |  |
| llama | piqa | bnb4 | token | kl | 0.0016 | [0.0014, 0.0019] | 7.53e-07 | 1.00e-04 | 1.43e-04 |  |
| llama | openbookqa | gptq | token | kl | 0.0251 | [0.0184, 0.0318] | 2.75e-06 | 2.41e-04 | 2.68e-04 |  |
| llama | openbookqa | awq | token | kl | 0.0119 | [0.0089, 0.0150] | 2.75e-06 | 2.08e-04 | 2.50e-04 |  |
| llama | openbookqa | bnb4 | token | kl | 0.0100 | [0.0087, 0.0115] | 2.75e-06 | 1.00e-04 | 1.43e-04 |  |
| llama | hellaswag | gptq | token | kl | 0.0030 | [0.0027, 0.0033] | 6.99e-07 | 5.79e-06 | 4.34e-05 |  |
| llama | hellaswag | awq | token | kl | 0.0017 | [0.0017, 0.0018] | 6.99e-07 | 3.80e-07 | 3.80e-06 |  |
| llama | hellaswag | bnb4 | token | kl | 0.0017 | [0.0017, 0.0018] | 6.99e-07 | 1.00e-04 | 1.43e-04 |  |
| qwen | arc_easy | gptq | raw | ece_em | 0.0068 | [-0.0064, 0.0201] |  | 0.2254 | 0.3757 |  |
| qwen | arc_easy | awq | raw | ece_em | 0.0038 | [-0.0104, 0.0180] |  | 0.5019 | 0.6486 |  |
| qwen | arc_easy | bnb4 | raw | ece_em | 0.0093 | [-0.0019, 0.0208] |  | 0.1028 | 0.2056 |  |
| qwen | boolq | gptq | raw | ece_em | 0.0036 | [-0.0059, 0.0130] |  | 0.3504 | 0.5256 |  |
| qwen | boolq | awq | raw | ece_em | 0.0074 | [-0.0015, 0.0163] |  | 0.0831 | 0.2056 |  |
| qwen | boolq | bnb4 | raw | ece_em | -0.0062 | [-0.0122, -1.85e-04] |  | 0.0418 | 0.1567 |  |
| qwen | piqa | gptq | raw | ece_em | 0.0072 | [-0.0059, 0.0204] |  | 0.2027 | 0.3578 |  |
| qwen | piqa | awq | raw | ece_em | 0.0136 | [-0.0016, 0.0288] |  | 0.0674 | 0.2023 |  |
| qwen | piqa | bnb4 | raw | ece_em | 0.0094 | [-0.0011, 0.0194] |  | 0.0806 | 0.2056 |  |
| qwen | openbookqa | gptq | raw | ece_em | -0.0029 | [-0.0294, 0.0235] |  | 0.7730 | 0.7996 |  |
| qwen | openbookqa | awq | raw | ece_em | -0.0063 | [-0.0372, 0.0245] |  | 0.5989 | 0.6965 |  |
| qwen | openbookqa | bnb4 | raw | ece_em | 0.0075 | [-0.0139, 0.0286] |  | 0.5025 | 0.6486 |  |
| qwen | hellaswag | gptq | raw | ece_em | 0.0097 | [0.0051, 0.0143] |  | 0.0042 | 0.0314 |  |
| qwen | hellaswag | awq | raw | ece_em | 0.0065 | [0.0018, 0.0113] |  | 0.0190 | 0.0948 |  |
| qwen | hellaswag | bnb4 | raw | ece_em | 0.0075 | [0.0042, 0.0108] |  | 2.00e-04 | 0.0030 |  |
| llama | arc_easy | gptq | raw | ece_em | 0.0153 | [-0.0015, 0.0320] |  | 0.0645 | 0.2023 |  |
| llama | arc_easy | awq | raw | ece_em | 0.0104 | [-0.0026, 0.0233] |  | 0.0910 | 0.2056 |  |
| llama | arc_easy | bnb4 | raw | ece_em | 0.0110 | [0.0014, 0.0201] |  | 0.0260 | 0.1114 |  |
| llama | boolq | gptq | raw | ece_em | 0.0050 | [-0.0090, 0.0191] |  | 0.3771 | 0.5387 |  |
| llama | boolq | awq | raw | ece_em | 0.0024 | [-0.0071, 0.0119] |  | 0.5188 | 0.6486 |  |
| llama | boolq | bnb4 | raw | ece_em | 0.0023 | [-0.0060, 0.0109] |  | 0.6289 | 0.6988 |  |
| llama | piqa | gptq | raw | ece_em | 0.0092 | [-0.0029, 0.0212] |  | 0.1024 | 0.2056 |  |
| llama | piqa | awq | raw | ece_em | 0.0021 | [-0.0084, 0.0127] |  | 0.6036 | 0.6965 |  |
| llama | piqa | bnb4 | raw | ece_em | 0.0058 | [-0.0033, 0.0128] |  | 0.2624 | 0.4143 |  |
| llama | openbookqa | gptq | raw | ece_em | 0.0187 | [-0.0114, 0.0489] |  | 0.1591 | 0.2984 |  |
| llama | openbookqa | awq | raw | ece_em | -0.0044 | [-0.0330, 0.0242] |  | 0.6918 | 0.7412 |  |
| llama | openbookqa | bnb4 | raw | ece_em | -0.0022 | [-0.0197, 0.0210] |  | 0.9909 | 0.9909 |  |
| llama | hellaswag | gptq | raw | ece_em | 0.0158 | [0.0102, 0.0214] |  | 0.0014 | 0.0145 |  |
| llama | hellaswag | awq | raw | ece_em | 0.0082 | [0.0037, 0.0126] |  | 0.0069 | 0.0415 |  |
| llama | hellaswag | bnb4 | raw | ece_em | 0.0082 | [0.0049, 0.0116] |  | 2.00e-04 | 0.0030 |  |
| qwen | arc_easy | gptq | raw | ece_l2db_sqrt | 0.0059 | [-0.0129, 0.0247] |  | 0.4316 | 0.6166 |  |
| qwen | arc_easy | awq | raw | ece_l2db_sqrt | 8.64e-04 | [-0.0195, 0.0212] |  | 0.9118 | 0.9118 |  |
| qwen | arc_easy | bnb4 | raw | ece_l2db_sqrt | 0.0077 | [-0.0090, 0.0240] |  | 0.3640 | 0.5747 |  |
| qwen | boolq | gptq | raw | ece_l2db_sqrt | 0.0011 | [-0.0157, 0.0179] |  | 0.8660 | 0.9118 |  |
| qwen | boolq | awq | raw | ece_l2db_sqrt | 0.0109 | [-0.0061, 0.0280] |  | 0.1500 | 0.4000 |  |
| qwen | boolq | bnb4 | raw | ece_l2db_sqrt | -0.0098 | [-0.0218, 0.0021] |  | 0.1046 | 0.3486 |  |
| qwen | piqa | gptq | raw | ece_l2db_sqrt | 0.0031 | [-0.0132, 0.0194] |  | 0.6258 | 0.7526 |  |
| qwen | piqa | awq | raw | ece_l2db_sqrt | 0.0152 | [-0.0038, 0.0343] |  | 0.0909 | 0.3407 |  |
| qwen | piqa | bnb4 | raw | ece_l2db_sqrt | 0.0058 | [-0.0058, 0.0198] |  | 0.2978 | 0.5583 |  |
| qwen | openbookqa | gptq | raw | ece_l2db_sqrt | 0.0039 | [-0.0185, 0.0264] |  | 0.6524 | 0.7526 |  |
| qwen | openbookqa | awq | raw | ece_l2db_sqrt | 0.0014 | [-0.0241, 0.0268] |  | 0.8886 | 0.9118 |  |
| qwen | openbookqa | bnb4 | raw | ece_l2db_sqrt | 0.0154 | [-0.0067, 0.0322] |  | 0.1896 | 0.4062 |  |
| qwen | hellaswag | gptq | raw | ece_l2db_sqrt | 0.0085 | [0.0036, 0.0133] |  | 0.0083 | 0.0622 |  |
| qwen | hellaswag | awq | raw | ece_l2db_sqrt | 0.0048 | [-5.68e-04, 0.0101] |  | 0.0681 | 0.2918 |  |
| qwen | hellaswag | bnb4 | raw | ece_l2db_sqrt | 0.0059 | [0.0025, 0.0098] |  | 0.0016 | 0.0287 |  |
| llama | arc_easy | gptq | raw | ece_l2db_sqrt | 0.0123 | [-0.0075, 0.0321] |  | 0.1600 | 0.4000 |  |
| llama | arc_easy | awq | raw | ece_l2db_sqrt | 0.0081 | [-0.0083, 0.0246] |  | 0.2431 | 0.4862 |  |
| llama | arc_easy | bnb4 | raw | ece_l2db_sqrt | 0.0089 | [-0.0037, 0.0233] |  | 0.1590 | 0.4000 |  |
| llama | boolq | gptq | raw | ece_l2db_sqrt | 0.0075 | [-0.0160, 0.0310] |  | 0.4239 | 0.6166 |  |
| llama | boolq | awq | raw | ece_l2db_sqrt | 0.0030 | [-0.0136, 0.0196] |  | 0.6421 | 0.7526 |  |
| llama | boolq | bnb4 | raw | ece_l2db_sqrt | 0.0065 | [-0.0088, 0.0182] |  | 0.4826 | 0.6580 |  |
| llama | piqa | gptq | raw | ece_l2db_sqrt | 0.0081 | [-0.0057, 0.0219] |  | 0.1783 | 0.4062 |  |
| llama | piqa | awq | raw | ece_l2db_sqrt | 0.0033 | [-0.0094, 0.0160] |  | 0.5084 | 0.6631 |  |
| llama | piqa | bnb4 | raw | ece_l2db_sqrt | 0.0033 | [-0.0080, 0.0126] |  | 0.6773 | 0.7526 |  |
| llama | openbookqa | gptq | raw | ece_l2db_sqrt | 0.0259 | [0.0031, 0.0486] |  | 0.0345 | 0.1724 |  |
| llama | openbookqa | awq | raw | ece_l2db_sqrt | 0.0086 | [-0.0135, 0.0306] |  | 0.3422 | 0.5704 |  |
| llama | openbookqa | bnb4 | raw | ece_l2db_sqrt | 0.0057 | [-0.0077, 0.0238] |  | 0.3368 | 0.5704 |  |
| llama | hellaswag | gptq | raw | ece_l2db_sqrt | 0.0131 | [0.0075, 0.0187] |  | 0.0029 | 0.0287 |  |
| llama | hellaswag | awq | raw | ece_l2db_sqrt | 0.0069 | [0.0022, 0.0116] |  | 0.0150 | 0.0900 |  |
| llama | hellaswag | bnb4 | raw | ece_l2db_sqrt | 0.0059 | [0.0024, 0.0095] |  | 0.0022 | 0.0287 |  |
| qwen | arc_easy | gptq | raw | brier | 0.0155 | [-0.0040, 0.0350] |  | 0.0922 | 0.1536 |  |
| qwen | arc_easy | awq | raw | brier | 0.0099 | [-0.0078, 0.0275] |  | 0.1965 | 0.2779 |  |
| qwen | arc_easy | bnb4 | raw | brier | 0.0311 | [0.0184, 0.0440] |  | 2.00e-04 | 0.0020 |  |
| qwen | boolq | gptq | raw | brier | 0.0145 | [-0.0013, 0.0304] |  | 0.0636 | 0.1122 |  |
| qwen | boolq | awq | raw | brier | 0.0157 | [0.0023, 0.0292] |  | 0.0312 | 0.0668 |  |
| qwen | boolq | bnb4 | raw | brier | -0.0035 | [-0.0121, 0.0051] |  | 0.4090 | 0.4544 |  |
| qwen | piqa | gptq | raw | brier | 0.0077 | [-0.0115, 0.0270] |  | 0.3269 | 0.3772 |  |
| qwen | piqa | awq | raw | brier | 0.0223 | [9.96e-04, 0.0437] |  | 0.0439 | 0.0822 |  |
| qwen | piqa | bnb4 | raw | brier | 0.0158 | [0.0019, 0.0297] |  | 0.0234 | 0.0600 |  |
| qwen | openbookqa | gptq | raw | brier | -4.94e-05 | [-0.0241, 0.0240] |  | 0.9957 | 0.9957 |  |
| qwen | openbookqa | awq | raw | brier | -0.0066 | [-0.0361, 0.0230] |  | 0.5708 | 0.5905 |  |
| qwen | openbookqa | bnb4 | raw | brier | 0.0151 | [-0.0056, 0.0352] |  | 0.1494 | 0.2241 |  |
| qwen | hellaswag | gptq | raw | brier | 0.0224 | [0.0167, 0.0281] |  | 3.90e-04 | 0.0020 |  |
| qwen | hellaswag | awq | raw | brier | 0.0150 | [0.0087, 0.0212] |  | 0.0026 | 0.0099 |  |
| qwen | hellaswag | bnb4 | raw | brier | 0.0176 | [0.0134, 0.0217] |  | 2.00e-04 | 0.0020 |  |
| llama | arc_easy | gptq | raw | brier | 0.0318 | [0.0062, 0.0573] |  | 0.0260 | 0.0600 |  |
| llama | arc_easy | awq | raw | brier | 0.0285 | [0.0154, 0.0416] |  | 0.0038 | 0.0127 |  |
| llama | arc_easy | bnb4 | raw | brier | 0.0144 | [0.0065, 0.0224] |  | 4.00e-04 | 0.0020 |  |
| llama | boolq | gptq | raw | brier | 0.0076 | [-0.0028, 0.0179] |  | 0.1123 | 0.1773 |  |
| llama | boolq | awq | raw | brier | 0.0157 | [0.0082, 0.0232] |  | 0.0044 | 0.0132 |  |
| llama | boolq | bnb4 | raw | brier | 0.0021 | [-0.0032, 0.0072] |  | 0.4440 | 0.4757 |  |
| llama | piqa | gptq | raw | brier | 0.0164 | [0.0033, 0.0295] |  | 0.0256 | 0.0600 |  |
| llama | piqa | awq | raw | brier | 0.0063 | [-0.0055, 0.0181] |  | 0.2131 | 0.2779 |  |
| llama | piqa | bnb4 | raw | brier | 0.0047 | [-0.0036, 0.0130] |  | 0.2622 | 0.3277 |  |
| llama | openbookqa | gptq | raw | brier | 0.0293 | [0.0027, 0.0559] |  | 0.0378 | 0.0756 |  |
| llama | openbookqa | awq | raw | brier | 0.0132 | [-0.0112, 0.0376] |  | 0.2063 | 0.2779 |  |
| llama | openbookqa | bnb4 | raw | brier | 0.0079 | [-0.0063, 0.0222] |  | 0.2742 | 0.3290 |  |
| llama | hellaswag | gptq | raw | brier | 0.0321 | [0.0245, 0.0396] |  | 2.97e-04 | 0.0020 |  |
| llama | hellaswag | awq | raw | brier | 0.0161 | [0.0105, 0.0217] |  | 0.0014 | 0.0058 |  |
| llama | hellaswag | bnb4 | raw | brier | 0.0136 | [0.0095, 0.0177] |  | 2.00e-04 | 0.0020 |  |
| qwen | arc_easy | gptq | raw | nll | -0.0094 | [-0.0928, 0.0739] |  | 0.7690 | 0.8545 |  |
| qwen | arc_easy | awq | raw | nll | -0.0090 | [-0.0765, 0.0585] |  | 0.7306 | 0.8430 |  |
| qwen | arc_easy | bnb4 | raw | nll | 0.0423 | [-0.0048, 0.0883] |  | 0.0848 | 0.1339 |  |
| qwen | boolq | gptq | raw | nll | -0.0332 | [-0.1334, 0.0670] |  | 0.4096 | 0.5342 |  |
| qwen | boolq | awq | raw | nll | 0.0791 | [0.0150, 0.1431] |  | 0.0267 | 0.0500 |  |
| qwen | boolq | bnb4 | raw | nll | 0.0043 | [-0.0358, 0.0444] |  | 0.8477 | 0.8568 |  |
| qwen | piqa | gptq | raw | nll | 0.0086 | [-0.1159, 0.1332] |  | 0.8568 | 0.8568 |  |
| qwen | piqa | awq | raw | nll | 0.0842 | [-0.0293, 0.1976] |  | 0.1085 | 0.1627 |  |
| qwen | piqa | bnb4 | raw | nll | 0.1049 | [0.0273, 0.1812] |  | 0.0080 | 0.0185 |  |
| qwen | openbookqa | gptq | raw | nll | 0.0494 | [-0.0703, 0.1692] |  | 0.3156 | 0.4303 |  |
| qwen | openbookqa | awq | raw | nll | 0.0318 | [-0.1033, 0.1669] |  | 0.5492 | 0.6591 |  |
| qwen | openbookqa | bnb4 | raw | nll | 0.1084 | [0.0149, 0.1992] |  | 0.0202 | 0.0433 |  |
| qwen | hellaswag | gptq | raw | nll | 0.3587 | [0.3088, 0.4087] |  | 3.73e-05 | 4.78e-04 |  |
| qwen | hellaswag | awq | raw | nll | 0.2698 | [0.2202, 0.3195] |  | 1.13e-04 | 8.45e-04 |  |
| qwen | hellaswag | bnb4 | raw | nll | 0.3258 | [0.2953, 0.3569] |  | 2.00e-04 | 8.57e-04 |  |
| llama | arc_easy | gptq | raw | nll | 0.1139 | [0.0531, 0.1747] |  | 0.0065 | 0.0174 |  |
| llama | arc_easy | awq | raw | nll | 0.0691 | [0.0367, 0.1014] |  | 0.0041 | 0.0122 |  |
| llama | arc_easy | bnb4 | raw | nll | 0.0374 | [0.0167, 0.0578] |  | 8.00e-04 | 0.0030 |  |
| llama | boolq | gptq | raw | nll | 0.0140 | [-0.0029, 0.0308] |  | 0.0825 | 0.1339 |  |
| llama | boolq | awq | raw | nll | 0.0215 | [0.0098, 0.0331] |  | 0.0070 | 0.0174 |  |
| llama | boolq | bnb4 | raw | nll | 0.0030 | [-0.0050, 0.0109] |  | 0.4644 | 0.5804 |  |
| llama | piqa | gptq | raw | nll | 0.1443 | [0.0785, 0.2101] |  | 0.0037 | 0.0122 |  |
| llama | piqa | awq | raw | nll | 0.0036 | [-0.0431, 0.0503] |  | 0.8426 | 0.8568 |  |
| llama | piqa | bnb4 | raw | nll | 0.0582 | [0.0263, 0.0900] |  | 2.00e-04 | 8.57e-04 |  |
| llama | openbookqa | gptq | raw | nll | 0.1429 | [0.0343, 0.2515] |  | 0.0217 | 0.0434 |  |
| llama | openbookqa | awq | raw | nll | 0.0520 | [-0.0399, 0.1440] |  | 0.1914 | 0.2735 |  |
| llama | openbookqa | bnb4 | raw | nll | 0.0642 | [6.68e-04, 0.1288] |  | 0.0478 | 0.0843 |  |
| llama | hellaswag | gptq | raw | nll | 0.5960 | [0.5159, 0.6761] |  | 3.25e-05 | 4.78e-04 |  |
| llama | hellaswag | awq | raw | nll | 0.2680 | [0.2283, 0.3077] |  | 4.78e-05 | 4.78e-04 |  |
| llama | hellaswag | bnb4 | raw | nll | 0.2333 | [0.2037, 0.2625] |  | 2.00e-04 | 8.57e-04 |  |
| qwen | arc_easy | gptq | raw | ace | 0.0013 | [-0.0055, 0.0080] |  | 0.6261 | 0.8074 |  |
| qwen | arc_easy | awq | raw | ace | -7.73e-05 | [-0.0060, 0.0058] |  | 0.9728 | 0.9728 |  |
| qwen | arc_easy | bnb4 | raw | ace | 0.0017 | [-0.0015, 0.0079] |  | 0.1876 | 0.4488 |  |
| qwen | boolq | gptq | raw | ace | 0.0111 | [-0.0053, 0.0274] |  | 0.1329 | 0.3987 |  |
| qwen | boolq | awq | raw | ace | 0.0085 | [-0.0016, 0.0186] |  | 0.0791 | 0.2966 |  |
| qwen | boolq | bnb4 | raw | ace | -0.0013 | [-0.0093, 0.0076] |  | 0.7537 | 0.8697 |  |
| qwen | piqa | gptq | raw | ace | -9.80e-04 | [-0.0157, 0.0138] |  | 0.8627 | 0.9243 |  |
| qwen | piqa | awq | raw | ace | 0.0093 | [-0.0059, 0.0244] |  | 0.1649 | 0.4488 |  |
| qwen | piqa | bnb4 | raw | ace | 0.0027 | [-0.0050, 0.0171] |  | 0.2970 | 0.5063 |  |
| qwen | openbookqa | gptq | raw | ace | -0.0011 | [-0.0130, 0.0107] |  | 0.8043 | 0.8937 |  |
| qwen | openbookqa | awq | raw | ace | -0.0041 | [-0.0178, 0.0097] |  | 0.4554 | 0.6506 |  |
| qwen | openbookqa | bnb4 | raw | ace | 0.0073 | [-0.0043, 0.0160] |  | 0.2520 | 0.4725 |  |
| qwen | hellaswag | gptq | raw | ace | 0.0060 | [0.0041, 0.0079] |  | 8.95e-04 | 0.0067 |  |
| qwen | hellaswag | awq | raw | ace | 0.0043 | [0.0020, 0.0066] |  | 0.0066 | 0.0328 |  |
| qwen | hellaswag | bnb4 | raw | ace | 0.0047 | [0.0031, 0.0061] |  | 2.00e-04 | 0.0030 |  |
| llama | arc_easy | gptq | raw | ace | 0.0051 | [-0.0015, 0.0117] |  | 0.0989 | 0.3296 |  |
| llama | arc_easy | awq | raw | ace | 0.0039 | [-7.19e-04, 0.0085] |  | 0.0791 | 0.2966 |  |
| llama | arc_easy | bnb4 | raw | ace | 0.0021 | [-0.0024, 0.0054] |  | 0.4522 | 0.6506 |  |
| llama | boolq | gptq | raw | ace | 0.0081 | [-0.0086, 0.0248] |  | 0.2498 | 0.4725 |  |
| llama | boolq | awq | raw | ace | 0.0065 | [-0.0052, 0.0181] |  | 0.1985 | 0.4488 |  |
| llama | boolq | bnb4 | raw | ace | 0.0015 | [-0.0055, 0.0105] |  | 0.5619 | 0.7663 |  |
| llama | piqa | gptq | raw | ace | 0.0042 | [-0.0086, 0.0171] |  | 0.4113 | 0.6494 |  |
| llama | piqa | awq | raw | ace | 0.0019 | [-0.0100, 0.0137] |  | 0.6837 | 0.8205 |  |
| llama | piqa | bnb4 | raw | ace | -0.0028 | [-0.0093, 0.0105] |  | 0.9149 | 0.9465 |  |
| llama | openbookqa | gptq | raw | ace | 0.0068 | [-0.0059, 0.0195] |  | 0.2095 | 0.4488 |  |
| llama | openbookqa | awq | raw | ace | 0.0053 | [-0.0072, 0.0177] |  | 0.3038 | 0.5063 |  |
| llama | openbookqa | bnb4 | raw | ace | 8.93e-04 | [-0.0065, 0.0104] |  | 0.6459 | 0.8074 |  |
| llama | hellaswag | gptq | raw | ace | 0.0082 | [0.0059, 0.0105] |  | 6.00e-04 | 0.0060 |  |
| llama | hellaswag | awq | raw | ace | 0.0039 | [0.0020, 0.0058] |  | 0.0048 | 0.0289 |  |
| llama | hellaswag | bnb4 | raw | ace | 0.0030 | [0.0016, 0.0045] |  | 2.00e-04 | 0.0030 |  |
| qwen | arc_easy | gptq | raw | acc | -0.0121 | [-0.0256, 0.0014] |  | 0.0675 | 0.1266 | SESOI 0.0129 (MDE 0.0129); exploratory (MDE > 1 pp) |
| qwen | arc_easy | awq | raw | acc | -0.0077 | [-0.0211, 0.0056] |  | 0.1833 | 0.2499 | SESOI 0.0129 (MDE 0.0129); exploratory (MDE > 1 pp) |
| qwen | arc_easy | bnb4 | raw | acc | -0.0206 | [-0.0311, -0.0101] |  | 1.53e-04 | 0.0015 | SESOI 0.0129 (MDE 0.0129); exploratory (MDE > 1 pp); >= SESOI |
| qwen | boolq | gptq | raw | acc | -0.0083 | [-0.0182, 0.0016] |  | 0.0815 | 0.1359 | SESOI 0.0110 (MDE 0.0110); exploratory (MDE > 1 pp) |
| qwen | boolq | awq | raw | acc | -0.0073 | [-0.0159, 0.0012] |  | 0.0749 | 0.1322 | SESOI 0.0110 (MDE 0.0110); exploratory (MDE > 1 pp) |
| qwen | boolq | bnb4 | raw | acc | 0.0052 | [-6.12e-04, 0.0110] |  | 0.0929 | 0.1468 | SESOI 0.0110 (MDE 0.0110); exploratory (MDE > 1 pp) |
| qwen | piqa | gptq | raw | acc | -0.0095 | [-0.0223, 0.0034] |  | 0.1101 | 0.1651 | SESOI 0.0146 (MDE 0.0146); exploratory (MDE > 1 pp) |
| qwen | piqa | awq | raw | acc | -0.0151 | [-0.0300, -2.97e-04] |  | 0.0473 | 0.0945 | SESOI 0.0146 (MDE 0.0146); exploratory (MDE > 1 pp) |
| qwen | piqa | bnb4 | raw | acc | -0.0114 | [-0.0218, -0.0011] |  | 0.0396 | 0.0914 | SESOI 0.0146 (MDE 0.0146); exploratory (MDE > 1 pp) |
| qwen | openbookqa | gptq | raw | acc | 0.0032 | [-0.0211, 0.0275] |  | 0.7334 | 0.8149 | SESOI 0.0280 (MDE 0.0280); exploratory (MDE > 1 pp) |
| qwen | openbookqa | awq | raw | acc | 0.0028 | [-0.0248, 0.0304] |  | 0.7918 | 0.8484 | SESOI 0.0280 (MDE 0.0280); exploratory (MDE > 1 pp) |
| qwen | openbookqa | bnb4 | raw | acc | -0.0100 | [-0.0280, 0.0080] |  | 0.4049 | 0.4858 | SESOI 0.0280 (MDE 0.0280); exploratory (MDE > 1 pp) |
| qwen | hellaswag | gptq | raw | acc | -0.0096 | [-0.0139, -0.0054] |  | 0.0032 | 0.0161 | SESOI 0.0100 (MDE 0.0063); confirmatory-grade |
| qwen | hellaswag | awq | raw | acc | -0.0060 | [-0.0102, -0.0017] |  | 0.0179 | 0.0597 | SESOI 0.0100 (MDE 0.0063); confirmatory-grade |
| qwen | hellaswag | bnb4 | raw | acc | -0.0076 | [-0.0106, -0.0045] |  | 1.45e-06 | 4.34e-05 | SESOI 0.0100 (MDE 0.0063); confirmatory-grade |
| llama | arc_easy | gptq | raw | acc | -0.0213 | [-0.0415, -0.0011] |  | 0.0427 | 0.0916 | SESOI 0.0129 (MDE 0.0129); exploratory (MDE > 1 pp) |
| llama | arc_easy | awq | raw | acc | -0.0224 | [-0.0359, -0.0089] |  | 0.0100 | 0.0374 | SESOI 0.0129 (MDE 0.0129); exploratory (MDE > 1 pp); >= SESOI |
| llama | arc_easy | bnb4 | raw | acc | -0.0177 | [-0.0269, -0.0084] |  | 2.04e-04 | 0.0015 | SESOI 0.0129 (MDE 0.0129); exploratory (MDE > 1 pp); >= SESOI |
| llama | boolq | gptq | raw | acc | -0.0075 | [-0.0194, 0.0044] |  | 0.1568 | 0.2240 | SESOI 0.0110 (MDE 0.0110); exploratory (MDE > 1 pp) |
| llama | boolq | awq | raw | acc | -0.0119 | [-0.0218, -0.0021] |  | 0.0283 | 0.0771 | SESOI 0.0110 (MDE 0.0110); exploratory (MDE > 1 pp) |
| llama | boolq | bnb4 | raw | acc | -6.12e-04 | [-0.0076, 0.0067] |  | 0.9327 | 0.9327 | SESOI 0.0110 (MDE 0.0110); exploratory (MDE > 1 pp) |
| llama | piqa | gptq | raw | acc | -0.0132 | [-0.0244, -0.0019] |  | 0.0313 | 0.0783 | SESOI 0.0146 (MDE 0.0146); exploratory (MDE > 1 pp) |
| llama | piqa | awq | raw | acc | -0.0046 | [-0.0151, 0.0059] |  | 0.2941 | 0.3677 | SESOI 0.0146 (MDE 0.0146); exploratory (MDE > 1 pp) |
| llama | piqa | bnb4 | raw | acc | -0.0098 | [-0.0180, -0.0022] |  | 0.0222 | 0.0667 | SESOI 0.0146 (MDE 0.0146); exploratory (MDE > 1 pp) |
| llama | openbookqa | gptq | raw | acc | -0.0132 | [-0.0412, 0.0148] |  | 0.2600 | 0.3392 | SESOI 0.0280 (MDE 0.0280); exploratory (MDE > 1 pp) |
| llama | openbookqa | awq | raw | acc | -0.0068 | [-0.0331, 0.0195] |  | 0.5129 | 0.5918 | SESOI 0.0280 (MDE 0.0280); exploratory (MDE > 1 pp) |
| llama | openbookqa | bnb4 | raw | acc | 0.0040 | [-0.0160, 0.0240] |  | 0.8450 | 0.8742 | SESOI 0.0280 (MDE 0.0280); exploratory (MDE > 1 pp) |
| llama | hellaswag | gptq | raw | acc | -0.0157 | [-0.0213, -0.0101] |  | 0.0015 | 0.0090 | SESOI 0.0100 (MDE 0.0063); confirmatory-grade; >= SESOI |
| llama | hellaswag | awq | raw | acc | -0.0082 | [-0.0123, -0.0041] |  | 0.0053 | 0.0229 | SESOI 0.0100 (MDE 0.0063); confirmatory-grade |
| llama | hellaswag | bnb4 | raw | acc | -0.0073 | [-0.0104, -0.0042] |  | 3.97e-06 | 5.95e-05 | SESOI 0.0100 (MDE 0.0063); confirmatory-grade |
| qwen | arc_easy | gptq | raw | allflips | 0.0938 | [0.0771, 0.1104] | 0.0021 | 5.31e-05 | 1.44e-04 |  |
| qwen | arc_easy | awq | raw | allflips | 0.0825 | [0.0685, 0.0965] | 0.0021 | 4.52e-05 | 1.44e-04 |  |
| qwen | arc_easy | bnb4 | raw | allflips | 0.0850 | [0.0737, 0.0964] | 0.0021 | 1.00e-04 | 1.44e-04 |  |
| qwen | boolq | gptq | raw | allflips | 0.0426 | [0.0338, 0.0515] | 8.72e-04 | 9.78e-05 | 1.44e-04 |  |
| qwen | boolq | awq | raw | allflips | 0.0355 | [0.0268, 0.0441] | 8.72e-04 | 1.87e-04 | 2.34e-04 |  |
| qwen | boolq | bnb4 | raw | allflips | 0.0278 | [0.0223, 0.0336] | 8.72e-04 | 1.00e-04 | 1.44e-04 |  |
| qwen | piqa | gptq | raw | allflips | 0.0593 | [0.0476, 0.0710] | 0.0026 | 8.73e-05 | 1.44e-04 |  |
| qwen | piqa | awq | raw | allflips | 0.0584 | [0.0449, 0.0720] | 0.0026 | 1.68e-04 | 2.19e-04 |  |
| qwen | piqa | bnb4 | raw | allflips | 0.0517 | [0.0419, 0.0620] | 0.0026 | 1.00e-04 | 1.44e-04 |  |
| qwen | openbookqa | gptq | raw | allflips | 0.1132 | [0.0827, 0.1437] | 0.0020 | 2.69e-04 | 3.11e-04 |  |
| qwen | openbookqa | awq | raw | allflips | 0.1088 | [0.0733, 0.1443] | 0.0020 | 5.61e-04 | 6.01e-04 |  |
| qwen | openbookqa | bnb4 | raw | allflips | 0.1000 | [0.0740, 0.1280] | 0.0020 | 1.00e-04 | 1.44e-04 |  |
| qwen | hellaswag | gptq | raw | allflips | 0.0383 | [0.0339, 0.0427] | 0.0011 | 9.51e-06 | 1.34e-04 |  |
| qwen | hellaswag | awq | raw | allflips | 0.0363 | [0.0316, 0.0411] | 0.0011 | 1.57e-05 | 1.34e-04 |  |
| qwen | hellaswag | bnb4 | raw | allflips | 0.0330 | [0.0296, 0.0364] | 0.0011 | 1.00e-04 | 1.44e-04 |  |
| llama | arc_easy | gptq | raw | allflips | 0.0907 | [0.0755, 0.1060] | 0.0025 | 4.42e-05 | 1.44e-04 |  |
| llama | arc_easy | awq | raw | allflips | 0.0699 | [0.0560, 0.0837] | 0.0025 | 8.72e-05 | 1.44e-04 |  |
| llama | arc_easy | bnb4 | raw | allflips | 0.0657 | [0.0560, 0.0758] | 0.0025 | 1.00e-04 | 1.44e-04 |  |
| llama | boolq | gptq | raw | allflips | 0.0692 | [0.0533, 0.0851] | 0.0018 | 1.49e-04 | 2.03e-04 |  |
| llama | boolq | awq | raw | allflips | 0.0445 | [0.0354, 0.0536] | 0.0018 | 1.01e-04 | 1.44e-04 |  |
| llama | boolq | bnb4 | raw | allflips | 0.0428 | [0.0361, 0.0498] | 0.0018 | 1.00e-04 | 1.44e-04 |  |
| llama | piqa | gptq | raw | allflips | 0.0417 | [0.0313, 0.0521] | 0.0016 | 2.16e-04 | 2.59e-04 |  |
| llama | piqa | awq | raw | allflips | 0.0296 | [0.0194, 0.0398] | 0.0016 | 8.13e-04 | 8.13e-04 |  |
| llama | piqa | bnb4 | raw | allflips | 0.0305 | [0.0229, 0.0386] | 0.0016 | 1.00e-04 | 1.44e-04 |  |
| llama | openbookqa | gptq | raw | allflips | 0.1180 | [0.0853, 0.1507] | 0.0040 | 3.19e-04 | 3.55e-04 |  |
| llama | openbookqa | awq | raw | allflips | 0.0948 | [0.0620, 0.1276] | 0.0040 | 7.71e-04 | 7.97e-04 |  |
| llama | openbookqa | bnb4 | raw | allflips | 0.0800 | [0.0560, 0.1040] | 0.0040 | 1.00e-04 | 1.44e-04 |  |
| llama | hellaswag | gptq | raw | allflips | 0.0455 | [0.0397, 0.0513] | 8.96e-04 | 1.41e-05 | 1.34e-04 |  |
| llama | hellaswag | awq | raw | allflips | 0.0343 | [0.0297, 0.0389] | 8.96e-04 | 1.79e-05 | 1.34e-04 |  |
| llama | hellaswag | bnb4 | raw | allflips | 0.0315 | [0.0281, 0.0349] | 8.96e-04 | 1.00e-04 | 1.44e-04 |  |
| qwen | arc_easy | gptq | raw | kl | 0.1729 | [0.1376, 0.2081] | 3.45e-05 | 8.43e-05 | 1.58e-04 |  |
| qwen | arc_easy | awq | raw | kl | 0.1375 | [0.1118, 0.1632] | 3.45e-05 | 5.99e-05 | 1.58e-04 |  |
| qwen | arc_easy | bnb4 | raw | kl | 0.1386 | [0.1189, 0.1604] | 3.45e-05 | 1.00e-04 | 1.58e-04 |  |
| qwen | boolq | gptq | raw | kl | 0.1079 | [0.0814, 0.1345] | 1.48e-05 | 1.76e-04 | 2.11e-04 |  |
| qwen | boolq | awq | raw | kl | 0.0981 | [0.0724, 0.1239] | 1.48e-05 | 2.26e-04 | 2.60e-04 |  |
| qwen | boolq | bnb4 | raw | kl | 0.0807 | [0.0627, 0.1012] | 1.48e-05 | 1.00e-04 | 1.58e-04 |  |
| qwen | piqa | gptq | raw | kl | 0.1254 | [0.0980, 0.1528] | 5.81e-05 | 1.11e-04 | 1.67e-04 |  |
| qwen | piqa | awq | raw | kl | 0.1252 | [0.0895, 0.1609] | 5.81e-05 | 3.12e-04 | 3.34e-04 |  |
| qwen | piqa | bnb4 | raw | kl | 0.0979 | [0.0772, 0.1213] | 5.81e-05 | 1.00e-04 | 1.58e-04 |  |
| qwen | openbookqa | gptq | raw | kl | 0.0911 | [0.0702, 0.1121] | 1.90e-05 | 1.35e-04 | 1.93e-04 |  |
| qwen | openbookqa | awq | raw | kl | 0.0735 | [0.0515, 0.0955] | 1.90e-05 | 3.76e-04 | 3.76e-04 |  |
| qwen | openbookqa | bnb4 | raw | kl | 0.0773 | [0.0599, 0.0974] | 1.90e-05 | 1.00e-04 | 1.58e-04 |  |
| qwen | hellaswag | gptq | raw | kl | 0.0637 | [0.0556, 0.0718] | 2.37e-05 | 1.31e-05 | 1.19e-04 |  |
| qwen | hellaswag | awq | raw | kl | 0.0577 | [0.0500, 0.0654] | 2.37e-05 | 1.59e-05 | 1.19e-04 |  |
| qwen | hellaswag | bnb4 | raw | kl | 0.0505 | [0.0455, 0.0558] | 2.37e-05 | 1.00e-04 | 1.58e-04 |  |
| llama | arc_easy | gptq | raw | kl | 0.1190 | [0.0978, 0.1402] | 1.23e-05 | 4.91e-05 | 1.58e-04 |  |
| llama | arc_easy | awq | raw | kl | 0.0600 | [0.0501, 0.0698] | 1.23e-05 | 3.61e-05 | 1.58e-04 |  |
| llama | arc_easy | bnb4 | raw | kl | 0.0475 | [0.0428, 0.0525] | 1.23e-05 | 1.00e-04 | 1.58e-04 |  |
| llama | boolq | gptq | raw | kl | 0.0444 | [0.0338, 0.0550] | 3.76e-06 | 1.58e-04 | 2.08e-04 |  |
| llama | boolq | awq | raw | kl | 0.0205 | [0.0181, 0.0228] | 3.76e-06 | 9.01e-06 | 1.19e-04 |  |
| llama | boolq | bnb4 | raw | kl | 0.0201 | [0.0180, 0.0227] | 3.76e-06 | 1.00e-04 | 1.58e-04 |  |
| llama | piqa | gptq | raw | kl | 0.0555 | [0.0421, 0.0690] | 2.61e-05 | 1.66e-04 | 2.08e-04 |  |
| llama | piqa | awq | raw | kl | 0.0302 | [0.0212, 0.0392] | 2.61e-05 | 3.75e-04 | 3.76e-04 |  |
| llama | piqa | bnb4 | raw | kl | 0.0246 | [0.0198, 0.0301] | 2.61e-05 | 1.00e-04 | 1.58e-04 |  |
| llama | openbookqa | gptq | raw | kl | 0.0853 | [0.0647, 0.1059] | 1.31e-05 | 1.63e-04 | 2.08e-04 |  |
| llama | openbookqa | awq | raw | kl | 0.0445 | [0.0323, 0.0567] | 1.31e-05 | 2.67e-04 | 2.96e-04 |  |
| llama | openbookqa | bnb4 | raw | kl | 0.0356 | [0.0299, 0.0420] | 1.31e-05 | 1.00e-04 | 1.58e-04 |  |
| llama | hellaswag | gptq | raw | kl | 0.0878 | [0.0736, 0.1021] | 2.04e-05 | 3.46e-05 | 1.58e-04 |  |
| llama | hellaswag | awq | raw | kl | 0.0483 | [0.0422, 0.0544] | 2.04e-05 | 1.27e-05 | 1.19e-04 |  |
| llama | hellaswag | bnb4 | raw | kl | 0.0455 | [0.0412, 0.0500] | 2.04e-05 | 1.00e-04 | 1.58e-04 |  |
