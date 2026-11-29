"""Step 6: are Llama GPTQ-W4 flips concentrated on the longest inputs? AllFlips vs base by input-length quartile (prompt tokens of the
item under each draw; quartiles within each benchmark x draw), for GPTQ-W4 s0, AWQ-W4 s0 and GPTQ-W3, pooled over the 10 draws.
Token-mean scoring. Existing runs only (CPU).

    python scripts/v3_flip_length.py --out FILE.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis")); sys.path.insert(0, str(ROOT / "src"))
import metrics as M  # noqa: E402
import v2_analyze as V2  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct", local_files_only=True)
    res = {}
    for t in V2.TASKS:
        agg = {m: np.zeros((4, 2)) for m in ("gptq", "awq", "gptq3")}
        for d in V2.DRAWS:
            pb, nb = V2.run_path("llama", "base", d, t)
            rows = sorted((json.loads(l) for l in open(pb / f"samples_{nb}.jsonl")), key=lambda s: s["doc_id"])
            L = np.array([len(x) for x in tok([s["arguments"][0][0] for s in rows])["input_ids"]])
            q = np.minimum((np.argsort(np.argsort(L, kind="stable"), kind="stable") * 4) // len(L), 3)
            base = M.per_item(M.load_run(pb, nb, with_tokens=True), "token")
            for m in agg:
                p, n = V2.run_path("llama", m, d, t)
                it = M.per_item(M.load_run(p, n, with_tokens=True), "token")
                f = it["pred"] != base["pred"]
                for k in range(4):
                    agg[m][k] += (f[q == k].sum(), (q == k).sum())
        res[t] = {m: [float(x[0] / x[1]) for x in v] for m, v in agg.items()}
        print(t, {m: [round(100 * x, 2) for x in v] for m, v in res[t].items()}, flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
