"""Numeric noise floor (amendment 3, section 8; EXPLORATORY, descriptive). Both models, existing runs only.

    python src/explore_numeric_floor.py --out DIR

Per task x model variant (base, gptq_s0, awq_s0, bnb4): all pairs of configs of that variant (batch; Llama base also attention) and, for Qwen
gptq_s0, Triton vs ExLlamaV2 (3 repeats). Reports flips, AllFlips, |dECE| (debiased L2 and L1) per scoring mode (raw, token), mean and max over pairs.
Per item (raw): max |d loglik| over configs and options, against the item's loglik gap (top1 - top2) and top margin (probabilities) in the
variant's primary cell. Items with shift >= gap are counted.
"""

import argparse
import json
import sys
from argparse import Namespace
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402
import prereg_analysis as P  # noqa: E402
from a3_analysis import top_margin  # noqa: E402

R = Path("/var/tmp/smv5809/qnf/results")
FAMILIES = {
    "qwen": Namespace(base_root=R / "overnight_1", base_label="Qwen__Qwen2.5-7B-Instruct", base_attns=["sdpa"],
                      eval_root=R / "eval_quant", prefix="qwen2.5-7b", seeds=[0, 1, 2, 3, 4]),
    "llama": Namespace(base_root=R / "overnight_2", base_label="meta-llama__Llama-3.1-8B-Instruct",
                       base_attns=["sdpa", "eager"], eval_root=R / "eval_quant_llama", prefix="llama3.1-8b",
                       seeds=[0, 1, 2, 3, 4]),
}


def pair_row(ia, ib):
    pit = M.pair_items(ia, ib)
    idx = np.arange(len(ia["target"]))[None]
    a, b = (M.run_metrics(x, idx, 15, [], ("ece_em", "ece_l2db_sqrt")) for x in (ia, ib))
    n = len(ia["target"])
    return {"flips": float(pit["flips"].sum()) / n, "allflips": float(pit["allflips"].sum()) / n,
            "d_ece_db": abs(float(a["ece_l2db_sqrt"][0] - b["ece_l2db_sqrt"][0])),
            "d_ece_l1": abs(float(a["ece_em"][0] - b["ece_em"][0]))}


def per_item_shift(runs, ref):
    """max |d loglik| per item over configs and options vs the reference run's loglik gap and top margin."""
    ll = np.stack([r["lls"] for r in runs])
    shift = np.nanmax(np.where(runs[0]["mask"], ll.max(0) - ll.min(0), 0.0), axis=1)
    s = np.sort(np.where(ref["mask"], ref["lls"], -np.inf), axis=1)
    gap = s[:, -1] - s[:, -2]
    it = M.per_item(ref, "raw")
    margin = top_margin(it["p"], it["mask"])
    preds = np.stack([M.per_item(r, "raw")["pred"] for r in runs])
    changed = (preds != preds[0]).any(0)
    return {"n": int(len(gap)), "shift_median": float(np.median(shift)), "shift_p99": float(np.percentile(shift, 99)), "shift_max": float(shift.max()),
            "gap_median": float(np.median(gap)), "margin_median": float(np.median(margin)),
            "ratio_median": float(np.median(shift / np.maximum(gap, 1e-12))),
            "n_shift_ge_gap": int((shift >= gap).sum()), "n_pred_changed": int(changed.sum())}


def summarize(rows):
    return {k: {"mean": float(np.mean([r[k] for r in rows])), "max": float(np.max([r[k] for r in rows]))} for k in rows[0]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = []
    for fam, ns in FAMILIES.items():
        for task in P.TASKS:
            data, status, groups, primary, base_primary, dropped, _ = P.load_task(ns, task)
            sets = {g: ns_ for g, ns_ in groups.items() if len(ns_) >= 2}
            extra = {}
            if fam == "qwen":
                b = P.primary_bs(task)
                ex = [M.load_run(ns.eval_root / task / "qwen2.5-7b-gptq_s0" / "prequant_exllamav2" / f"bs{b}_fp16_sdpa" / f"run{k}", task, with_tokens=True)
                      for k in (1, 2, 3)]
                tri = data[f"gptq_s0_bs{b}"]
                extra = {"gptq_s0 Triton vs ExLlamaV2 (3 repeats)": [tri, *ex], "gptq_s0 ExLlamaV2 repeats": ex}
            for name, runs in [*[(g, [data[n] for n in v]) for g, v in sets.items()], *extra.items()]:
                rec = {"family": fam, "task": task, "variant": name, "n_configs": len(runs), "n_pairs": len(runs) * (len(runs) - 1) // 2}
                for mode in ("raw", "token"):
                    its = [M.per_item(r, mode) for r in runs]
                    rec[mode] = summarize([pair_row(x, y) for x, y in combinations(its, 2)])
                ref = runs[0]
                rec["per_item"] = per_item_shift(runs, ref)
                out.append(rec)
            print(fam, task, "done", flush=True)
    d = Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    (d / "numeric_floor.json").write_text(json.dumps(out, indent=1))
    L = ["# Numeric noise floor (EXPLORATORY, descriptive; amendment 3, section 8)", "",
         "Config-to-config differences of ONE model variant (batch size; Llama base also attention; Qwen GPTQ also kernel). Rates are fractions of items. No dtype contrast exists: fp16 only.", "",
         "| model | task | variant | configs | raw flips mean / max | raw AllFlips mean / max | raw |dECE debiased| mean / max | raw |dECE L1| mean / max | token AllFlips max | token |dECE L1| max |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in out:
        w, t = r["raw"], r["token"]
        L.append(f"| {r['family']} | {r['task']} | {r['variant']} | {r['n_configs']} | {w['flips']['mean']:.5f} / {w['flips']['max']:.5f} | {w['allflips']['mean']:.5f} / {w['allflips']['max']:.5f} | "
                 f"{w['d_ece_db']['mean']:.5f} / {w['d_ece_db']['max']:.5f} | {w['d_ece_l1']['mean']:.5f} / {w['d_ece_l1']['max']:.5f} | {t['allflips']['max']:.5f} | {t['d_ece_l1']['max']:.5f} |")
    L += ["", "## Per item: largest loglik shift across configs vs the decision gap (raw)", "",
          "shift = max over options of (max - min loglik across configs). gap = top1 - top2 loglik in the first config. margin = top1 - top2 probability.", "",
          "| model | task | variant | items | shift median / p99 / max | gap median | margin median | median shift/gap | items shift >= gap | items whose prediction changed |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in out:
        p = r["per_item"]
        L.append(f"| {r['family']} | {r['task']} | {r['variant']} | {p['n']} | {p['shift_median']:.4f} / {p['shift_p99']:.4f} / {p['shift_max']:.4f} | {p['gap_median']:.3f} | {p['margin_median']:.3f} | "
                 f"{p['ratio_median']:.4f} | {p['n_shift_ge_gap']} | {p['n_pred_changed']} |")
    (d / "numeric_floor.md").write_text("\n".join(L) + "\n")
    print("wrote", d)


if __name__ == "__main__":
    main()
