"""STEP 0 audit (amendment 3): every registered cell of both models -> OK / FAILED_OOM / MISSING, and whether the
reference cells (bs16 fp16 sdpa, boolq bs4) have identical settings across base and every quantized model.

    python src/audit_cells.py --out results/_audit_cells.json
"""

import argparse
import hashlib
import json
import re
import sys
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prereg_analysis as P  # noqa: E402

R = Path("/var/tmp/smv5809/qnf/results")
FAMILIES = {
    "qwen": Namespace(base_root=R / "overnight_1", base_label="Qwen__Qwen2.5-7B-Instruct", base_attns=["sdpa"],
                      eval_root=R / "eval_quant", prefix="qwen2.5-7b", seeds=[0, 1, 2, 3, 4]),
    "llama": Namespace(base_root=R / "overnight_2", base_label="meta-llama__Llama-3.1-8B-Instruct",
                       base_attns=["sdpa", "eager"], eval_root=R / "eval_quant_llama", prefix="llama3.1-8b",
                       seeds=[0, 1, 2, 3, 4]),
}
SETTINGS = ("harness_commit", "versions", "gpu_name", "gpu_driver", "cuda_runtime_torch", "cudnn", "batch_size", "dtype",
            "attn_impl", "softmax_dtype", "limit", "num_fewshot", "apply_chat_template", "seed", "determinism", "repo_commit",
            "repo_dirty", "hostname")


def status(d):
    if (d / "FAILED_OOM.json").exists():
        return "FAILED_OOM"
    return "OK" if (d / "metadata.json").exists() else "MISSING"


def task_config_hash(d, task):
    cfg = json.loads((d / "results.json").read_text())["configs"][task]
    # hellaswag's process_docs serializes as a function repr that holds a per-process memory address: masked here.
    text = re.sub(r"0x[0-9a-f]+", "0xADDR", json.dumps(cfg, sort_keys=True))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {}
    for fam, ns in FAMILIES.items():
        cells, ref = {}, {}
        for task in P.TASKS:
            runs, _, primary, base_primary = P.layout(ns, task)
            cells[task] = {n: status(d) for n, d in runs.items()}
            names = [base_primary, *[n for m in primary.values() for n in m.values()]]
            metas = {n: json.loads((runs[n] / "metadata.json").read_text()) for n in names}
            r0 = metas[base_primary]
            diffs = {n: [k for k in SETTINGS if m.get(k) != r0.get(k)] for n, m in metas.items()}
            hashes = {n: task_config_hash(runs[n], task) for n in names}
            ref[task] = {"cell": base_primary, "n_runs": len(names), "setting_diffs": {n: d for n, d in diffs.items() if d},
                         "task_config_hashes": sorted(set(hashes.values())),
                         "nonfinite": sum(sum(m["n_nonfinite_logliks"].values()) for m in metas.values()),
                         "model_commit_base": r0.get("model_commit")}
        out[fam] = {"cells": cells, "reference": ref}
        tot = [s for t in cells.values() for s in t.values()]
        print(fam, {k: tot.count(k) for k in sorted(set(tot))})
        for t, c in cells.items():
            bad = {n: s for n, s in c.items() if s != "OK"}
            print(" ", t, len(c), "cells; not OK:", bad or "none")
        print(json.dumps(ref, indent=1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
