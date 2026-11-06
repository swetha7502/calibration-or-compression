# Status (STEP 0), checked 2026-11-03 21:10 EST on h3godel

**Nothing is running.** GPU idle (desktop processes only), no tmux job other than this session, no eval/quantization process.

## Arm G (+G2): FINISHED (recorded only; dropped from focus)
- `logs/arm_g_20261023_111251.log`: 16 cells done, 0 failed, 0 sync failures, finished 2026-10-23 19:48.
- 12 cells Qwen2.5-7B + 4 cells G2 (Qwen2.5-1.5B fp16/fp32). Reports: `$QNF/results/arm_g/_analysis/`.

## Main study (`full_study_h3godel.sh`): FINISHED, 2026-10-17 14:24
| stage | result | duration | done / skipped / OOM / failed |
|---|---|---|---|
| determinism | OK | 0h7m | 3 / 0 / 0 / 0 |
| base_qwen | OK | 1h53m | 18 / 0 / 2 / 0 |
| base_llama | OK | 3h47m | 36 / 0 / 4 / 0 |
| quant_qwen | OK | 5h18m | 10 / 0 / 0 / 0 |
| quant_llama | OK | 5h31m | 10 / 0 / 0 / 0 |
| eval_qwen | OK | 12h22m | 109 / 0 / 0 / 0 |
| eval_llama | OK | 11h41m | 94 / 0 / 0 / 0 |
| decide (registered) | OK | <1 min | |
| welch (exploratory) | OK | <1 min | |

- **Cells (audit: `src/audit_cells.py`, `results/_audit_cells.json`):** every cell the registered analysis reads is present:
  Qwen 112/112 OK, Llama 130/130 OK. None missing, none failed.
- **Failed cells, all expected and registered (§7):** boolq FAILED_OOM at bs16 and bs32: Qwen base sdpa (2),
  Llama base sdpa + eager (4). The registered grid for boolq is {4, 1}, so these are not missing data.
- **Not run:** arm T (amendment 2). It is CPU only and is run in STEP 1.
- **Main study needs no launch or resume.** Amendment 3 GPU work has the GPU to itself.

## Reference cells for amendment 3 (Qwen2.5-7B-Instruct)
Base, gptq_s0-s4 (Triton), awq_s0-s4, bnb4 at bs16/fp16/sdpa: all exist on 4 of 5 tasks. Settings compared across the 12 runs of
each task: harness commit, package versions, GPU, driver, CUDA, cuDNN, batch, dtype, attention, softmax dtype, limit, few-shot,
chat template, seed, determinism flags, repo commit (a784460, clean), host, and the task config. **No differences**, 0 non-finite logliks.
hellaswag's config differs only in a memory address inside a function repr, which the audit masks.

**One exception: boolq.** bs16 does not exist for base (FAILED_OOM, a real memory limit), so a byte-identical bs16 cell cannot be
produced. The boolq reference is bs4, the registered primary cell. Handled in amendment 3.

## Integrity
- `docs/preregistration.md` and `src/prereg_analysis.py` byte-identical to 5013c30: verified.
- Eval env matches `uv.lock` (`uv sync --frozen --check`).

## Timing
Now: Tue 2026-11-03 21:10. Deadlines: Thu 11-05 14:00 (GPU), Thu 18:00 (report).

## Update 2026-11-03 21:35
- Amendment 3 filed (commit afc784d) before any of its runs. GPU queue running in tmux `a3` from a frozen worktree of that commit; analysis chain waiting in tmux `a3post`.
- Code-path check passed: base, GPTQ, AWQ and bnb4 cells re-run with the modified `run_eval.py` are bit-identical to the registered cells.
- Registered `decide` and Welch outputs reproduce byte for byte.

## Update 2026-11-05 23:50: DONE
- Amendment 3 GPU queue finished 2026-11-04 07:38: 75 cells, 0 failed. Analysis finished 2026-11-05 23:27, after two script bugs delayed it (see REPORT.md).
- Report: `results/REPORT.md`, `results/figures/`, `results/tables.md`, `results/comparisons.csv`, `results/supporting/`.
- Idle tmux sessions `a3post` and `analysis` are stuck wait loops doing no work; safe to close.
