"""Rerun the 3 OOM-failed MMLU runs (qwen/awq/f0,f1,f2) at batch 4 with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, bracketed by
reproduction controls because the GPU driver changed (595.91.07 -> 595.112.07) after the other 45 runs. Uses scripts/mmlu_scheduler.py's
run() and bookkeeping (imported, not modified). Controls go to results/mmlu_repro/, never into results/mmlu/.
Order: control qwen/awq/t0 -> f0, f1, f2 -> control qwen/base/f0 -> compare -> full analysis (analysis/mmlu_analyze.py).
A run that still fails at batch 4 is run at batch 2 and logged as a deviation.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mmlu_scheduler as S  # noqa: E402

REPRO = S.QNF / "results" / "mmlu_repro"
KEYS = [("qwen", "awq", d, "full") for d in ("f0", "f1", "f2")]


def kernel_module():
    return Path("/proc/driver/nvidia/version").read_text().splitlines()[0]


def compare(model, cond, draw):
    """Control rerun vs the original run: loglik hex and predictions over all subject files."""
    a, b = S.run_dir(model, cond, draw, "full"), S.run_dir(model, cond, draw, "full", REPRO)
    n = diff = pred = 0
    mx = 0.0
    for f in sorted(a.glob("logliks_*.jsonl")):
        for x, y in zip(map(json.loads, open(f)), map(json.loads, open(b / f.name)), strict=True):
            assert x["doc_id"] == y["doc_id"]
            n += 1
            diff += x["lls_hex"] != y["lls_hex"]
            pred += x["lls"].index(max(x["lls"])) != y["lls"].index(max(y["lls"]))
            mx = max(mx, *(abs(p - q) for p, q in zip(x["lls"], y["lls"])))
    return {"cell": f"{model}/{cond}/{draw}/full", "items": n, "items_with_any_loglik_difference": diff, "prediction_changes": pred,
            "max_abs_loglik_difference": mx, "bit_identical": diff == 0}


def control(model, cond, draw, out):
    S.log(f"[rerun] control start {model}/{cond}/{draw} (new driver + expandable_segments), into results/mmlu_repro")
    if S.done(model, cond, draw, "full", REPRO) is None and S.run(model, cond, draw, "full", REPRO) is None:
        out.append({"cell": f"{model}/{cond}/{draw}/full", "error": "control run failed twice"})
    else:
        out.append(compare(model, cond, draw))
    S.log(f"[rerun] control result: {out[-1]}")
    (S.REPO_OUT / "repro_controls.json").write_text(json.dumps({"kernel_module": kernel_module(), "original_kernel_module": "595.91.07 (launcher log header; not in metadata)",
                                                              "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"), "controls": out}, indent=1))


def main():
    state = json.loads((S.OUT / "_scheduler_state.json").read_text())
    timer, T = S.Timer(state), state["timing"]["T_s"]
    S.log(f"[rerun] started; {kernel_module()[:100]}; PYTORCH_CUDA_ALLOC_CONF={os.environ.get('PYTORCH_CUDA_ALLOC_CONF')}")
    controls = []
    control("qwen", "awq", "t0", controls)
    for m, c, d, i in KEYS:
        key = f"{m}/{c}/{d}/{i}"
        if S.done(m, c, d, i):
            S.log(f"[rerun] {key} already complete, skipping")
        else:
            rd = S.run_dir(m, c, d, i)
            if (rd / "FAILED_OOM.json").exists():     # the runner empties the run dir: keep the original marker
                keep = S.OUT / "_failed_markers"; keep.mkdir(exist_ok=True)
                if not (keep / f"{m}_{c}_{d}_{i}_FAILED_OOM.json").exists():
                    shutil.copy2(rd / "FAILED_OOM.json", keep / f"{m}_{c}_{d}_{i}_FAILED_OOM.json")
            S.log(f"[rerun] run start {key}")
            r = S.run(m, c, d, i)
            if r is None:
                S.log(f"[rerun] DEVIATION: {key} still fails at batch 4; running it at batch 2")
                S.BATCH = 2
                r = S.run(m, c, d, i)
                rd = S.run_dir(m, c, d, i)
                S.BATCH = 4
            if r is None:
                S.log(f"[rerun] {key} FAILED at batch 4 and 2; still missing")
                continue
            (rd / "rerun_info.json").write_text(json.dumps({"kernel_module": kernel_module(), "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
                                                           "reason": "OOM in the original launcher run; see notes/log.md 2026-11-23"}, indent=1))
            timer.add(m, c, i, r)
            S.log(f"[rerun] run done {key}: {r['wall'] / 60:.1f} min, peak {r['peak_gb']} GB, {rd.parent.name}")
        state["failed"] = [k for k in state["failed"] if k != key]
        if key not in state["done"]:
            state["done"].append(key)
        S.write_status(state, timer, T)
    control("qwen", "base", "f0", controls)
    for f in ("report.md",):         # keep the 2026-11-21 report that omits Qwen AWQ
        old = S.REPO_OUT / "report_20261121_without_qwen_awq.md"
        if (S.REPO_OUT / f).exists() and not old.exists():
            shutil.copy2(S.REPO_OUT / f, old)
    p = subprocess.run([sys.executable, str(S.ROOT / "analysis/mmlu_analyze.py")], capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    S.log(f"[rerun] full analysis exit {p.returncode}: {p.stdout[-200:]} {p.stderr[-400:] if p.returncode else ''}")
    S.log(f"[rerun] finished: {len(state['done'])} done, failed {state['failed']}")


if __name__ == "__main__":
    main()
