# Calibration or compression? A calibration-aware noise floor for quantized LLMs

Does 4-bit weight quantization (GPTQ-W4, AWQ-W4, bitsandbytes NF4; GPTQ-W3 as a positive control) change a model's
answers and calibration more than numeric, prompt, few-shot, option-order and recipe noise does?
Models: Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct. Benchmarks: ARC-Easy, BoolQ, PIQA, OpenBookQA, HellaSwag and MMLU.
Hardware: one Quadro RTX 6000 (Turing), fp16, lm-eval 0.4.13 at commit ddd6722. Design: `docs/design.md`.
Pre-registration: `docs/preregistration.md` (registered at commit 5013c30). Project rules: `CLAUDE.md`.

## Repository layout

| Path | What it holds |
|---|---|
| `src/` | eval runner (`run_eval.py`), metrics, registered analysis (`analyze.py`, `prereg_analysis.py`, frozen at 5013c30) |
| `scripts/` | one shell or Python driver per experiment (quantization, evals, schedulers, packing) |
| `analysis/` | post-registration analyses: `v2_*`, `mmlu_*`, `v4_*` (all v4 analyses are post hoc) |
| `data/` | prompt templates, option shifts, item lists (`data/mmlu/`, `data/arm_g/`, `data/amendment_3/`) |
| `docs/` | design, pre-registration, amendments 1–5 and their deviation logs |
| `results/` | every report, JSON table and figure (see below) |
| `results/raw_compressed/` | raw per-item run outputs (lm-eval samples + logliks + metadata), compressed |
| `paper_assets/` | paper tables (.tex), figures (.pdf) and the code that makes them |
| `notes/log.md` | running log of every step and decision |
| `logs/` | job logs (one > 50 MB log is committed as `.gz`) |
| `envs/` | separate pinned environments: `quant/` (checkpoint production), `report/` |
| `tests/` | unit tests (`python -m unittest discover -s tests`) |

## Where each report lives

| Report | File |
|---|---|
| Registered study (confirmatory) + amendment 3 | `results/REPORT.md`, `results/tables.md`, `results/supporting/` |
| Amendments 4 and 5 | `results/amend4_report.md`, `results/amend5_report.md` (+ `_checks.md`) |
| v2 (seeds, W3 control, per-draw McNemar) | `results/v2_report.md`, `results/v2_mcnemar_per_draw.md` |
| v3 perplexity diagnosis | `results/v3_ppl_diag.md` |
| MMLU (original 6 draws) | `results/mmlu/report.md` (its "LARGER 12/12" holds only against the t0–t2 / f0–f2 noise pools) |
| **v4 (latest; option order, cloze, formats, max-T, crossed CIs)** | `results/v4/report.md`, `results/v4/panel_numbers.md`, `results/v4/figures/` |
| v4 direction (drops vs leapfrogs) | `results/v4/direction.md`, `results/v4/figures/direction.png` |
| Machine-readable v4 numbers | `results/v4/json/*.json` |

## Rerunning the analyses without a GPU

**1. Environment** (Python 3.11):

    python3.11 -m venv ~/qnf-venv && ~/qnf-venv/bin/pip install -r requirements.txt

`requirements.txt` is the frozen CPU analysis environment used for every `analysis/v4_*` script. The GPU eval
environment is `pyproject.toml` + `uv.lock` (`uv sync --frozen`). Only `src/analyze.py` and the older v2/MMLU
analyses need it, and they run on CPU too.

**2. Reports and figures from the committed JSON** (no raw data needed, seconds):

    cd analysis
    ~/qnf-venv/bin/python v4_report.py            # results/v4/report.md + panel_numbers.md
    ~/qnf-venv/bin/python v4_figures.py           # results/v4/figures/
    ~/qnf-venv/bin/python v4_direction_report.py  # results/v4/direction.md + figures/direction.png

**3. Full recomputation from the raw per-item outputs.** The code expects the data root at `/var/tmp/smv5809/qnf`.
Use that path (any user can create it under `/var/tmp`); the v4 item cache checks the run paths it was built from.

    Q=/var/tmp/smv5809/qnf; mkdir -p $Q/results/v4/_cache
    cd results/raw_compressed && sha256sum -c SHA256SUMS
    for n in $(ls *.tar.zst.part000 | sed 's/.part000//'); do cat $n.part* | zstd -d --long=31 | tar xf - -C $Q/results; done
    cp v4_cache/*.npz $Q/results/v4/_cache/
    cd ../.. && VP=~/qnf-venv/bin/python scripts/v4_analysis.sh noglmm

`scripts/v4_analysis.sh` reruns every v4 analysis in about 8 minutes (add the GLMM step without `noglmm`, ~2 min per cell).
`analysis/v4_direction.py` and `analysis/v4_direction_check.py` recompute the direction analysis and its cross-check.
The registered analysis: `python src/analyze.py RUN_DIR [RUN_DIR ...] --out DIR` and `scripts/prereg_decide.sh`.
`zstd` ≥ 1.4 is needed (`--long=31` uses a 2 GB window, so it needs about 2 GB of RAM).

`results/raw_compressed/h3gauss_superseded/` holds the superseded first-host runs (archive only; nothing current
depends on them). Restore them the same way into a separate directory.
