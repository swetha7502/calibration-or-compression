"""Arm G analysis (amendment 2, EXPLORATORY): accuracy, answer flips and generation divergence across GSM8K cells.

    python src/explore_gen.py RUN_DIR [RUN_DIR ...] --out DIR

Each RUN_DIR is a cell written by src/run_gen.py (generations.jsonl + metadata.json). All cells must cover the same
item ids. Reported (exploratory; unadjusted p-values, no decision rule):
  per cell      accuracy (primary: last \\boxed{}; secondary: last number) with Wilson 95% CI, mean / median generated
                tokens, truncated items (hit max_new_tokens), items with non-finite logits
  per pair      answer flips: n10 (correct in a only) / n01 (correct in b only) + exact McNemar p; items whose
                extracted answer changed; items with token-identical generations
  greedy pairs  first divergence: the index of the first generated token that differs (a strict prefix diverges at
                the shorter length); among diverged items: median / IQR of that index, share whose answer changed
  sampled       for each batch size, spread across seeds (accuracy range + mean pairwise flip rate); for each seed,
                spread across batch sizes; both summarized side by side. Note: a different batch size also consumes
                the sampling RNG differently, so at T > 0 the across-batch comparison mixes numerics and RNG streams.
"""

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import mcnemar_exact  # noqa: E402


def wilson(k, n, z=1.959964):
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def first_divergence(a, b):
    """Index of the first differing token; None if identical; a strict prefix diverges at len(shorter)."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def load_cell(d):
    d = Path(d)
    m = json.loads((d / "metadata.json").read_text())
    rows = {r["id"]: r for r in map(json.loads, open(d / "generations.jsonl"))}
    dec = "greedy" if m["decoding"] == "greedy" else f"T{m['generation_config'].get('temperature')}_s{m['seed']}"
    name = f"{m['model'].split('/')[-1]}|{m['dtype']}|bs{m['batch_size']}|{dec}"
    return {"name": name, "dir": str(d), "meta": m, "rows": rows, "bs": m["batch_size"], "dtype": m["dtype"],
            "decoding": m["decoding"], "seed": m["seed"], "model": m["model"]}


def norm_answer(r):
    from run_gen import _to_float  # same normalization as the runner
    v = _to_float(r["pred_boxed"])
    return None if v is None else round(v, 6)


def cell_stats(c, ids):
    rs = [c["rows"][i] for i in ids]
    k = sum(r["correct_boxed"] for r in rs)
    n = len(rs)
    toks = [r["n_gen_tokens"] for r in rs]
    return {"cell": c["name"], "n": n, "acc_boxed": k / n, "acc_boxed_ci95": wilson(k, n),
            "acc_flex": sum(r["correct_flex"] for r in rs) / n, "mean_gen_tokens": float(np.mean(toks)),
            "median_gen_tokens": float(np.median(toks)), "n_truncated": sum(r["stop"] == "max_new_tokens" for r in rs),
            "n_nonfinite_items": sum(r["nonfinite_steps"] > 0 for r in rs)}


def pair_stats(a, b, ids):
    n10 = sum(a["rows"][i]["correct_boxed"] and not b["rows"][i]["correct_boxed"] for i in ids)
    n01 = sum(b["rows"][i]["correct_boxed"] and not a["rows"][i]["correct_boxed"] for i in ids)
    ans_changed = sum(norm_answer(a["rows"][i]) != norm_answer(b["rows"][i]) for i in ids)
    div = {i: first_divergence(a["rows"][i]["gen_ids"], b["rows"][i]["gen_ids"]) for i in ids}
    diverged = [i for i in ids if div[i] is not None]
    out = {"a": a["name"], "b": b["name"], "n10": n10, "n01": n01, "flips": n10 + n01,
           "flip_rate": (n10 + n01) / len(ids), "mcnemar_p": mcnemar_exact(n10, n01), "answer_changed": ans_changed,
           "identical_generations": len(ids) - len(diverged)}
    if a["decoding"] == "greedy" and b["decoding"] == "greedy":
        idx = np.array([div[i] for i in diverged]) if diverged else np.array([])
        out |= {"greedy_pair": True, "n_diverged": len(diverged),
                "first_divergence_median": float(np.median(idx)) if len(idx) else None,
                "first_divergence_q25_q75": [float(np.percentile(idx, 25)), float(np.percentile(idx, 75))] if len(idx) else None,
                "diverged_answer_changed": sum(norm_answer(a["rows"][i]) != norm_answer(b["rows"][i]) for i in diverged)}
    return out


def sampled_spread(cells, ids, pairs_by_names):
    s = [c for c in cells if c["decoding"] == "sample"]
    out = {"across_seeds_at_fixed_bs": [], "across_bs_at_fixed_seed": []}
    for key, label, other in (("bs", "across_seeds_at_fixed_bs", "seed"), ("seed", "across_bs_at_fixed_seed", "bs")):
        for v in sorted({c[key] for c in s}):
            grp = sorted([c for c in s if c[key] == v], key=lambda c: c[other])
            if len(grp) < 2:
                continue
            accs = [sum(c["rows"][i]["correct_boxed"] for i in ids) / len(ids) for c in grp]
            fr = [pairs_by_names[tuple(sorted((x["name"], y["name"])))]["flip_rate"] for x, y in itertools.combinations(grp, 2)]
            out[label].append({key: v, f"{other}s": [c[other] for c in grp], "accs": accs,
                               "acc_range": max(accs) - min(accs), "acc_sd": float(np.std(accs, ddof=1)),
                               "mean_pairwise_flip_rate": float(np.mean(fr))})
    for label in ("across_seeds_at_fixed_bs", "across_bs_at_fixed_seed"):
        g = out[label]
        out[f"{label}_summary"] = ({"mean_acc_range": float(np.mean([x["acc_range"] for x in g])),
                                    "mean_pairwise_flip_rate": float(np.mean([x["mean_pairwise_flip_rate"] for x in g]))}
                                   if g else None)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    cells = [load_cell(d) for d in a.run_dirs]
    ids = sorted(set.intersection(*[set(c["rows"]) for c in cells]))
    if any(len(c["rows"]) != len(ids) for c in cells):
        sys.exit("cells cover different item sets; refusing to compare")
    per_cell = [cell_stats(c, ids) for c in cells]
    pairs = [pair_stats(x, y, ids) for x, y in itertools.combinations(cells, 2)]
    by_names = {tuple(sorted((q["a"], q["b"]))): q for q in pairs}
    spread = sampled_spread(cells, ids, by_names)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "arm_g.json").write_text(json.dumps({"n_items": len(ids), "cells": per_cell, "pairs": pairs,
                                                "sampled_spread": spread}, indent=1, default=float))
    L = ["# Arm G (EXPLORATORY, amendment 2) -- GSM8K generation: batch size, decoding, precision", "",
         f"{len(ids)} items. Unadjusted; no decision rule.", "", "## Cells", "",
         "| cell | acc (boxed) [95% CI] | acc (last number) | mean / median tokens | truncated | non-finite items |",
         "|---|---|---|---|---|---|"]
    for s in per_cell:
        lo, hi = s["acc_boxed_ci95"]
        L.append(f"| {s['cell']} | {s['acc_boxed']:.3f} [{lo:.3f}, {hi:.3f}] | {s['acc_flex']:.3f} | "
                 f"{s['mean_gen_tokens']:.0f} / {s['median_gen_tokens']:.0f} | {s['n_truncated']} | {s['n_nonfinite_items']} |")
    L += ["", "## Greedy pairs: first divergence", "",
          "| a | b | identical generations | diverged | first divergence median [IQR] | diverged with answer change | flips n10/n01 (McNemar p) |",
          "|---|---|---|---|---|---|---|"]
    for q in pairs:
        if q.get("greedy_pair"):
            iqr = q["first_divergence_q25_q75"]
            med = f"{q['first_divergence_median']:.0f} [{iqr[0]:.0f}, {iqr[1]:.0f}]" if iqr else "n/a"
            L.append(f"| {q['a']} | {q['b']} | {q['identical_generations']} | {q['n_diverged']} | {med} | "
                     f"{q['diverged_answer_changed']} | {q['n10']}/{q['n01']} ({q['mcnemar_p']:.3g}) |")
    L += ["", "## All pairs: answer flips", "", "| a | b | flips (n10/n01) | flip rate | McNemar p | answer changed |",
          "|---|---|---|---|---|---|"]
    for q in pairs:
        L.append(f"| {q['a']} | {q['b']} | {q['flips']} ({q['n10']}/{q['n01']}) | {q['flip_rate']:.3f} | "
                 f"{q['mcnemar_p']:.3g} | {q['answer_changed']} |")
    L += ["", "## Sampled cells: across-batch-size vs across-seed spread", ""]
    for label in ("across_seeds_at_fixed_bs", "across_bs_at_fixed_seed"):
        sm = spread[f"{label}_summary"]
        if sm:
            L.append(f"- {label.replace('_', ' ')}: mean accuracy range {sm['mean_acc_range']:.3f}, "
                     f"mean pairwise flip rate {sm['mean_pairwise_flip_rate']:.3f}")
            for g in spread[label]:
                k = "bs" if "bs" in g and label.startswith("across_seeds") else "seed"
                L.append(f"  - {k}={g[k]}: accs {', '.join(f'{x:.3f}' for x in g['accs'])}; range {g['acc_range']:.3f}; "
                         f"pairwise flip rate {g['mean_pairwise_flip_rate']:.3f}")
    (out / "arm_g.md").write_text("\n".join(L) + "\n")
    print(f"wrote {out}/arm_g.{{md,json}}  ({len(cells)} cells, {len(ids)} items)")


if __name__ == "__main__":
    main()
