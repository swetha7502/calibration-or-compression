"""A6 recipe-seed spread and A8 hardware noise, from existing main-study runs (default prompt T0, reference cell bs16 / boolq bs4).

    python analysis/v2_seeds_hw.py --out DIR

A6: for GPTQ and AWQ seeds 0-4: AllFlips(base, quant_seed) and delta accuracy (token-mean), the seed-to-seed range, and seed 0's rank.
A8: ONE definition, one number per model = mean AllFlips over all numeric-configuration pairs (batch size; Llama base also attention)
of the same variant (base, GPTQ-s0, AWQ-s0, NF4), token-mean, pooled over benchmarks and variants (weighted by number of pairs).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import metrics as M  # noqa: E402

R = Path("/var/tmp/smv5809/qnf/results")
TASKS = ("arc_easy", "boolq", "piqa", "openbookqa", "hellaswag")
CFG = {"qwen": ("overnight_1", "eval_quant", "Qwen__Qwen2.5-7B-Instruct", "qwen2.5-7b"),
       "llama": ("overnight_2", "eval_quant_llama", "meta-llama__Llama-3.1-8B-Instruct", "llama3.1-8b")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"seeds": {}, "hardware": {}}
    for fam, (bd, qd, lab, pre) in CFG.items():
        res["seeds"][fam] = {}
        for t in TASKS:
            b = 4 if t == "boolq" else 16
            cfg = f"bs{b}_fp16_sdpa/run1"
            base = M.per_item(M.load_run(R / bd / t / lab / "fp" / cfg, t, with_tokens=True), "token")
            for meth, sub in (("gptq", "prequant_triton"), ("awq", "prequant")):
                rows = []
                for s in range(5):
                    q = M.per_item(M.load_run(R / qd / t / f"{pre}-{meth}_s{s}" / sub / cfg, t, with_tokens=True), "token")
                    assert np.array_equal(q["target"], base["target"])
                    rows.append({"seed": s, "allflips": float((q["pred"] != base["pred"]).mean()), "d_acc": float(q["correct"].mean() - base["correct"].mean())})
                fl = [r["allflips"] for r in rows]; da = [r["d_acc"] for r in rows]
                res["seeds"][fam][f"{t}|{meth}"] = {"per_seed": rows, "allflips_range": [min(fl), max(fl)], "d_acc_range": [min(da), max(da)],
                                                     "seed0_rank_allflips": int(sorted(fl).index(fl[0]) + 1), "seed0_rank_d_acc": int(sorted(da).index(da[0]) + 1)}
        num = [r for r in json.loads((R / "numeric_floor/numeric_floor.json").read_text())
               if r["family"] == fam and r["variant"] in ("base", "gptq_s0", "awq_s0", "bnb4_s0")]
        w = np.array([r["n_pairs"] for r in num], float)
        m = np.array([r["token"]["allflips"]["mean"] for r in num])
        res["hardware"][fam] = {"definition": "mean AllFlips over all numeric-configuration pairs of the same variant (base, GPTQ-s0, AWQ-s0, NF4), token-mean, pooled over 5 benchmarks (pair-weighted)",
                                "value": float((w * m).sum() / w.sum()), "n_pairs": int(w.sum()),
                                "per_task": {t: float(sum(r["n_pairs"] * r["token"]["allflips"]["mean"] for r in num if r["task"] == t) / sum(r["n_pairs"] for r in num if r["task"] == t)) for t in TASKS}}
        print(f"A8 hardware noise {fam}: {100 * res['hardware'][fam]['value']:.3f}% (mean AllFlips over {res['hardware'][fam]['n_pairs']} numeric-config pairs, token-mean)")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "v2_seeds_hw.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
