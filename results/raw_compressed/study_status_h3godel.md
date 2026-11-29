# Full study on h3godel -- status 2026-10-17 14:24:28

| stage | script | result | duration | units done / skipped / OOM / failed |
|---|---|---|---|---|
| determinism | determinism_recheck.sh | OK | 0h7m | 3 / 0 / 0 / 0 |
| base_qwen | tasks5_7b.sh | OK | 1h53m | 18 / 0 / 2 / 0 |
| base_llama | llama_grid.sh | OK | 3h47m | 36 / 0 / 4 / 0 |
| quant_qwen | quantize_qwen.sh | OK | 5h18m | 10 / 0 / 0 / 0 |
| quant_llama | quantize_llama.sh | OK | 5h31m | 10 / 0 / 0 / 0 |
| eval_qwen | eval_quant_qwen.sh | OK | 12h22m | 109 / 0 / 0 / 0 |
| eval_llama | eval_quant_llama.sh | OK | 11h41m | 94 / 0 / 0 / 0 |
| decide | prereg_decide.sh | OK | 0h0m | 0 / 0 / 0 / 0 |
| welch | explore_welch.sh | OK | 0h0m | 0 / 0 / 0 / 0 |
