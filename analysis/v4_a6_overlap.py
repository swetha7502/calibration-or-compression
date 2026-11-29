"""v4 a6: item overlap (POST HOC). Prompt-fragile = the base prediction differs between any two base draws (all draws of the benchmark, so for commonsense / MMLU this
includes 0-shot vs few-shot pairs). Compression-flipped = base vs quantized prediction differs in at least one draw. Null: compression labels shuffled within
deciles of the item's mean base margin, 10,000 shuffles (drawn exactly: overlap per decile is hypergeometric)."""
import numpy as np

import v4_a3_margin as A3
import v4_lib as L


def main():
    res = {"label": L.POSTHOC, "cells": {}}
    for D in L.all_data():
        mode = "raw" if D.bench.startswith("mmlu") else "token"
        it = D.items(mode)
        draws = sorted({d for c in D.sources().values() for d in c})
        P = np.stack([it[("base", d)]["pred"] for d in draws])
        frag = (P != P[0]).any(0)
        mg = np.mean([m for d, (m, _) in A3.margins(D, mode).items() if d in draws], 0)
        dec = np.clip(np.searchsorted(np.quantile(mg, np.linspace(0, 1, 11))[1:-1], mg, side="right"), 0, 9)
        for q in D.methods():
            fl = np.any([it[("base", d)]["pred"] != it[(q, d)]["pred"] for d in draws if D.has(q, d)], 0)
            def stat(a, nf, ng):  # a = both; nf = fragile; ng = flipped
                b, c = nf - a, ng - a
                d = D.n - a - b - c
                return a / np.maximum(a + b + c, 1), ((a + .5) * (d + .5)) / ((b + .5) * (c + .5))
            a = int((frag & fl).sum()); j, o = stat(a, int(frag.sum()), int(fl.sum()))
            rng = np.random.default_rng(17); tot = np.zeros(10_000)
            for k in range(10):
                s = dec == k
                tot += rng.hypergeometric(int(frag[s].sum()), int((~frag[s]).sum()), int(fl[s].sum()), size=10_000) if fl[s].sum() else 0
            jn, on = stat(tot, int(frag.sum()), int(fl.sum()))
            res["cells"][f"{D.fam}|{D.bench}|{q}"] = {"n": D.n, "n_draws": len(draws), "share_fragile": float(frag.mean()), "share_flipped": float(fl.mean()), "share_flipped_given_fragile": float(a / max(fl.sum(), 1)),
                                                      "jaccard": float(j), "odds_ratio": float(o), "null_jaccard": [float(x) for x in np.percentile(jn, [50, 2.5, 97.5])],
                                                      "null_or": [float(x) for x in np.percentile(on, [50, 2.5, 97.5])], "p_jaccard_ge": float((1 + (jn >= j).sum()) / 10_001)}
    L.dump("a6_overlap.json", res)


if __name__ == "__main__":
    main()
