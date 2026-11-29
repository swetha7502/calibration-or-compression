# Push status (2026-11-29)

**The push FAILED: no GitHub credentials on h3godel.** Everything is committed locally on `main`, but github.com/swetha7502/calibration-or-compression is still at `ea33d7c` ("first commit lol").

## Error

    $ git push origin main
    fatal: could not read Username for 'https://github.com': No such device or address

There is no credential helper, `~/.git-credentials`, `gh` CLI or `GH_TOKEN`/`GITHUB_TOKEN` on this host.
SSH gives `git@github.com: Permission denied (publickey)`, so no key is registered either. Git LFS is not installed.
LFS is not needed, because no file is over 50 MB.

## How to finish the push

Option A, from any shell on h3godel (for example over SSH):

    cd ~/projects/quant-noise-floor
    git push origin main        # username swetha7502; password = a GitHub personal access token with "repo" (contents: write) scope

Option B, from any other machine. `~/calibration-or-compression_main.bundle` (487 MB, verified with `git bundle verify`) is in the NFS home directory. It holds every commit after `ea33d7c`:

    git clone https://github.com/swetha7502/calibration-or-compression.git && cd calibration-or-compression
    git pull /path/to/calibration-or-compression_main.bundle main     # fast-forward, no force needed
    git push origin main

A single push of about 0.5 GB is under GitHub's 2 GB push limit. Every file is under 50 MB (the largest is 47.2 MB).

## What the commits contain (610 MB of files in the tree)

| Folder | Files | Size |
|---|---|---|
| results/raw_compressed (raw per-item outputs, zstd, 45 MB parts, SHA256SUMS) | 59 | 472 MB |
| logs (one 57 MB log as .gz) | 63 | 125 MB |
| results (reports, JSON, figures; v4 + direction) | 73 | 7.9 MB |
| envs, root files (README, requirements.txt, uv.lock, pyproject, CLAUDE.md, results.zip) | 38 | 3.5 MB |
| analysis, scripts, src, tests, data, docs, notes, paper_assets | 187 | 2.0 MB |

## Left out (gitignored), and why

- `results_backup/` (17 GB). Its h3godel parts (amend4, amend5, mmlu, v4, w3) duplicate `/var/tmp/smv5809/qnf/results`, which is in `results/raw_compressed/`. Its h3gauss parts (superseded runs) are packed in `results/raw_compressed/h3gauss_superseded/`.
- Uncompressed `samples_*.jsonl` / `logliks_*.jsonl` (19 GB). They are in the compressed archives instead; all 38 archives were checked against their source (same file count and bytes).
- `logs/full_study_h3godel_20261015_213938.log` (56.7 MB). It is committed as `.gz` (4.1 MB).
- Model weights and checkpoints, `.venv/` (6.1 GB), HF caches. `v3_ppl_diag/ref_ckpt` is archived as symlinks only, so no weights are included.
- Secrets: none found. A grep for hf_/ghp_/github_pat_/sk- tokens, AWS keys, api_key, password, email addresses and .env/token/key files found nothing to remove.
- `.vscode/`: not present in the project.
