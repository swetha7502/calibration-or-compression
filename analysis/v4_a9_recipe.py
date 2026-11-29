"""v4 a9: recipe noise (POST HOC). GPTQ / AWQ calibration seeds 0-4 were evaluated on the five commonsense tasks (default prompt t0, main-study reference cells), both
models; not on MMLU. Seed-vs-seed AllFlips (10 pairs) next to base-vs-seed flips. After b4: the public Llama GPTQ-INT4 checkpoint on MMLU t0."""
import itertools

import numpy as np

import v2_seeds_hw as S2
import v4_lib as L
from v4_lib import M


def main():
    res = {"label": L.POSTHOC, "seeds": {}, "note": "the seeds were never run on MMLU, so the public checkpoint (MMLU t0) can only be compared with GPTQ seed 0 on MMLU and, loosely, with the commonsense seed ranges"}
    for fam, (bd, qd, lab, pre) in S2.CFG.items():
        for t in S2.TASKS:
            cfg = f"bs{4 if t == 'boolq' else 16}_fp16_sdpa/run1"
            base = M.per_item(M.load_run(S2.R / bd / t / lab / "fp" / cfg, t, with_tokens=True), "token")
            for meth, sub in (("gptq", "prequant_triton"), ("awq", "prequant")):
                q = [M.per_item(M.load_run(S2.R / qd / t / f"{pre}-{meth}_s{s}" / sub / cfg, t, with_tokens=True), "token") for s in range(5)]
                ss = [float((q[a]["pred"] != q[b]["pred"]).mean()) for a, b in itertools.combinations(range(5), 2)]
                bs = [float((base["pred"] != x["pred"]).mean()) for x in q]
                da = [float(x["correct"].mean() - base["correct"].mean()) for x in q]
                res["seeds"][f"{fam}|{t}|{meth}"] = {"n": len(base["pred"]), "seed_vs_seed": {"median": float(np.median(ss)), "min": min(ss), "max": max(ss)},
                                                     "base_vs_seed": {"per_seed": bs, "min": min(bs), "max": max(bs)}, "d_acc": {"per_seed": da, "min": min(da), "max": max(da)},
                                                     "seed_vs_seed_dacc_absmean": float(np.mean([abs(da[a] - da[b]) for a, b in itertools.combinations(range(5), 2)]))}
    D = L.Data("llama", "mmlu"); it = D.items("raw")
    if D.has("public", "t0"):
        b, g, p = it[("base", "t0")], it[("gptq", "t0")], it[("public", "t0")]
        fl = lambda x, y: float((x["pred"] != y["pred"]).mean())  # noqa: E731
        ag = np.stack([(b["pred"] != p["pred"]), (b["pred"] != g["pred"]), (g["pred"] != p["pred"]), p["correct"] - b["correct"], g["correct"] - b["correct"], p["correct"] - g["correct"]], 1).astype(float)
        bt = L.item_boot(ag, B=2000)
        nm = ("public_vs_base", "our_s0_vs_base", "public_vs_our_s0", "d_acc_public", "d_acc_our_s0", "d_acc_public_minus_s0")
        res["public_mmlu_t0"] = {k: L.summ(ag[:, i].mean(), bt[:, i]) for i, k in enumerate(nm)}
        res["public_mmlu_t0"]["recipe"] = "hugging-quants f184d2b: 4-bit g128 sym, desc_act True, damp 0.1 (ours: desc_act False, damp 0.01)"
    L.dump("a9_recipe.json", res)


if __name__ == "__main__":
    main()
