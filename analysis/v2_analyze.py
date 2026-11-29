"""v2 analysis of the prompt / few-shot draws (Qwen + Llama; W4 methods and, when present, GPTQ W3). From per-item logs only.

    python analysis/v2_analyze.py --family qwen|llama --task TASK --out DIR [--B 10000]

Flips = AllFlips (any argmax change); token-mean scoring (raw scoring only where stated, A7). One joint item resample per bootstrap
replicate for every run of the task (count weights W, seed 0). Draws: T0-T4 (templates, 0-shot), F1-F5 (3 fixed exemplars).
A1 base vs quant noise floors; A2 symmetric verdict (compression median - base-noise median); A3 direction over 10 draws; A4 stability;
A5 flips vs harm; A7 calibration (debiased equal-mass ECE, Brier, NLL; token and raw) with detection limits; A9 McNemar per draw.
A6 (recipe seeds) and A8 (hardware) are in analysis/v2_seeds_hw.py.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import amend4_analyze as A4  # noqa: E402  (paths only)
import amend5_analyze as A5  # noqa: E402  (paths only)
import metrics as M  # noqa: E402

R = Path("/var/tmp/smv5809/qnf/results")
TASKS = A4.TASKS
SRC = {"A": ("t0", "t1", "t2", "t3", "t4"), "B": ("f1", "f2", "f3", "f4", "f5")}
DRAWS = SRC["A"] + SRC["B"]
W4 = ("gptq", "awq", "bnb4")
FAM = {"qwen": {"path": A4.run_path, "prefix": "qwen2.5-7b"}, "llama": {"path": A5.run_path, "prefix": "llama3.1-8b"}}
Z80 = 1.959964 + 0.841621   # z_0.975 + z_0.80: detectable effect = Z80 x SE


def w3_path(fam, d, task):
    b = A4.bs(task)
    name = task if d in ("t0",) or d.startswith("f") else f"amend4_{task}_{d}"
    return R / "v2_w3" / fam / d / task / f"{FAM[fam]['prefix']}-gptq3_s0" / "prequant_torch" / f"bs{b}_fp16_sdpa" / "run1", name


def run_path(fam, v, d, task):
    return w3_path(fam, d, task) if v == "gptq3" else FAM[fam]["path"](v, d, task)


def variants(fam, task):
    v = ["base", *W4]
    if all((w3_path(fam, d, task)[0] / "metadata.json").exists() for d in DRAWS):
        v.append("gptq3")
    return v


def load(fam, task, vs, mode):
    keys, runs = [], []
    for v in vs:
        for d in DRAWS:
            p, name = run_path(fam, v, d, task)
            keys.append((v, d))
            runs.append(M.load_run(p, name, with_tokens=(mode == "token")))
    ok, failed = M.split_failed(runs)
    if failed:
        raise SystemExit(f"{fam}/{task}: FAILED_CONFIG runs {[keys[i] for i, *_ in failed]}")
    aligned, dropped = M.align(runs)
    return {k: M.per_item(r, mode) for k, r in zip(keys, aligned)}, len(dropped)


def cyc(conds):
    """Reference pairing for base vs base: each draw d -> one other draw of the same source, chosen with a fixed seed and NOT a
    permutation. (Any bijective pairing, e.g. cyclic, makes the signed mean exactly 0 by telescoping, so it cannot serve as a null.)"""
    rng = np.random.default_rng(20261118 + (0 if conds[0].startswith("t") else 1))
    return [(d, str(rng.choice([c for c in conds if c != d]))) for d in conds]


def vectors(items, vs):
    """Linear per-item vectors: every statistic except ECE is a mean of one of these."""
    names, cols = [], []

    def add(nm, x):
        names.append(nm); cols.append(np.asarray(x, np.float64))
    for v in vs:
        for s, conds in SRC.items():
            for a, b in itertools.combinations(conds, 2):
                p = M.pair_items(items[(v, a)], items[(v, b)])
                add(("pair", v, a, b), p["allflips"])
                add(("pair_dacc", v, a, b), items[(v, b)]["correct"] - items[(v, a)]["correct"])
    for q in vs[1:]:
        for d in DRAWS:
            add(("comp", q, d), M.pair_items(items[("base", d)], items[(q, d)])["allflips"])
            for k in ("correct", "brier", "nll"):
                add(("delta", q, d, k), items[(q, d)][k] - items[("base", d)][k])
    for s, conds in SRC.items():          # base vs base reference (each draw vs the next draw of the same source)
        for a, b in cyc(conds):
            for k in ("correct", "brier", "nll"):
                add(("refdelta", a, b, k), items[("base", b)][k] - items[("base", a)][k])
    for v in vs:
        for d in DRAWS:
            add(("acc", v, d), items[(v, d)]["correct"])
    return names, np.stack(cols, 1)


def stats(mean, ece, vs):
    """mean: {name: (reps,)}; ece: {(mode, v, d): (reps,)} -> {stat: (reps,)}"""
    out = {}
    for q in vs[1:]:
        for s, conds in SRC.items():
            prs = list(itertools.combinations(conds, 2))
            bp = np.stack([mean[("pair", "base", a, b)] for a, b in prs], 1)
            qp = np.stack([mean[("pair", q, a, b)] for a, b in prs], 1)
            comp = np.stack([mean[("comp", q, d)] for d in conds], 1)
            cm, bm, qm = np.median(comp, 1), np.median(bp, 1), np.median(qp, 1)
            out[(q, s, "comp_median")] = cm
            for nm, x in (("base", bp), ("quant", qp)):
                out[(q, s, f"{nm}_median")] = np.median(x, 1)
                out[(q, s, f"{nm}_q25")] = np.percentile(x, 25, axis=1)
                out[(q, s, f"{nm}_q75")] = np.percentile(x, 75, axis=1)
                out[(q, s, f"{nm}_max")] = x.max(1)
            out[(q, s, "quant_minus_base_median")] = qm - bm
            out[(q, s, "comp_minus_base_median")] = cm - bm
            base_absdacc = np.abs(np.stack([mean[("pair_dacc", "base", a, b)] for a, b in prs], 1))
            out[(q, s, "switch_absdacc_median")] = np.median(base_absdacc, 1)
        for k in ("correct", "brier", "nll"):
            dd = np.stack([mean[("delta", q, d, k)] for d in DRAWS], 1)
            out[(q, "all", f"d_{k}")] = dd.mean(1)
            if k == "correct":
                out[(q, "all", "d_correct_sd")] = dd.std(1, ddof=1)
                out[(q, "all", "d_correct_absmean")] = np.abs(dd).mean(1)
        out[(q, "all", "comp_median10")] = np.median(np.stack([mean[("comp", q, d)] for d in DRAWS], 1), 1)
        for mode in ("token", "raw"):
            de = np.stack([ece[(mode, q, d)] - ece[(mode, "base", d)] for d in DRAWS], 1)
            out[(q, "all", f"d_ece_{mode}")] = de.mean(1)
    for k in ("correct", "brier", "nll"):
        out[("ref", "all", f"d_{k}")] = np.stack([mean[("refdelta", a, b, k)] for s in SRC.values() for a, b in cyc(s)], 1).mean(1)
    for s, conds in SRC.items():
        acc = np.stack([mean[("acc", "base", d)] for d in conds], 1)
        out[("base", s, "acc_sd")] = acc.std(1, ddof=1)
        out[("base", s, "acc_range")] = np.ptp(acc, 1)
    return out


def raw_delta_brier_nll(items_raw, vs, idx_chunks):
    """Raw-scoring Brier / NLL deltas (mean over 10 draws) per replicate, for A7."""
    out = {}
    for q in vs[1:]:
        for k in ("brier", "nll"):
            x = np.stack([items_raw[(q, d)][k] - items_raw[("base", d)][k] for d in DRAWS], 1).mean(1)
            out[(q, k)] = [x[idx].mean(1) for idx in idx_chunks]
    return out


def sign_flip_p(x):
    x = np.asarray(x, float)
    signs = np.array(list(itertools.product((1, -1), repeat=len(x))))
    return float(np.mean(np.abs((signs * x).mean(1)) >= abs(x.mean()) - 1e-15))


def summ(p, r, lo=2.5, hi=97.5):
    return {"est": float(p), "lo": float(np.percentile(r, lo)), "hi": float(np.percentile(r, hi)), "se": float(np.std(r, ddof=1))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", required=True, choices=FAM)
    ap.add_argument("--task", required=True, choices=TASKS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    vs = variants(a.family, a.task)
    items, nd = load(a.family, a.task, vs, "token")
    items_raw, _ = load(a.family, a.task, vs, "raw")
    n = len(items[("base", "t0")]["target"])
    names, X = vectors(items, vs)

    def ece_of(idx):
        return {(mode, v, d): M.run_metrics(it[(v, d)], idx, 15, [], ("ece_l2db_sqrt",))["ece_l2db_sqrt"]
                for mode, it in (("token", items), ("raw", items_raw)) for v in vs for d in DRAWS}

    full = np.arange(n)[None]
    point = stats({nm: X.mean(0)[i:i + 1] for i, nm in enumerate(names)}, ece_of(full), vs)
    rng = np.random.default_rng(a.seed)
    reps = {k: [] for k in point}
    idx_chunks = []
    for s0 in range(0, a.B, 250):
        c = min(250, a.B - s0)
        idx = rng.integers(0, n, size=(c, n))
        idx_chunks.append(idx)
        W = np.zeros((c, n))
        np.add.at(W, (np.repeat(np.arange(c), n), idx.ravel()), 1.0)
        mm = W @ X / n
        st = stats({nm: mm[:, i] for i, nm in enumerate(names)}, ece_of(idx), vs)
        for k, v in st.items():
            reps[k].append(v)
    reps = {k: np.concatenate(v) for k, v in reps.items()}
    rawbn = raw_delta_brier_nll(items_raw, vs, idx_chunks)
    res = {"family": a.family, "task": a.task, "n_items": n, "dropped_nonfinite": nd, "variants": vs, "B": a.B, "seed": a.seed, "stats": {}}
    for k in point:
        res["stats"]["|".join(k)] = summ(point[k][0], reps[k]) | {"lo90": float(np.percentile(reps[k], 5)), "hi90": float(np.percentile(reps[k], 95))}
    for q in vs[1:]:
        for k in ("brier", "nll"):
            pt = float(np.mean([items_raw[(q, d)][k].mean() - items_raw[("base", d)][k].mean() for d in DRAWS]))
            res["stats"][f"{q}|all|d_{k}_raw"] = summ(pt, np.concatenate(rawbn[(q, k)]))
    # per-draw quantities (A3 sign-flip, A4, A5, A9)
    res["per_draw"] = {}
    for q in vs[1:]:
        pd_ = {}
        for d in DRAWS:
            b, x = items[("base", d)], items[(q, d)]
            n10 = int(((b["correct"] == 1) & (x["correct"] == 0)).sum()); n01 = int(((b["correct"] == 0) & (x["correct"] == 1)).sum())
            pd_[d] = {"allflips": float(M.pair_items(b, x)["allflips"].mean()), "d_correct": float(x["correct"].mean() - b["correct"].mean()),
                      "d_brier": float(x["brier"].mean() - b["brier"].mean()), "d_nll": float(x["nll"].mean() - b["nll"].mean()),
                      "n10": n10, "n01": n01, "mcnemar_p": M.mcnemar_exact(n10, n01)}
        res["per_draw"][q] = pd_
        for k in ("correct", "brier", "nll"):
            res["stats"][f"{q}|all|d_{k}"]["p_signflip"] = sign_flip_p([pd_[d][f"d_{k}"] for d in DRAWS])
    ref = {k: [float(items[("base", b)][k].mean() - items[("base", a2)][k].mean()) for s in SRC.values() for a2, b in cyc(s)] for k in ("correct", "brier", "nll")}
    for k, v in ref.items():
        res["stats"][f"ref|all|d_{k}"]["p_signflip"] = sign_flip_p(v)
        res["stats"][f"ref|all|d_{k}"]["per_pair"] = v
    res["base_acc"] = {d: float(items[("base", d)]["correct"].mean()) for d in DRAWS}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"v2_{a.family}_{a.task}.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(out / f"v2_{a.family}_{a.task}_reps.npz", **{"|".join(k): v.astype(np.float32) for k, v in reps.items()
                                                                     if k[2] in ("d_correct", "d_brier", "d_nll") or k[0] == "ref"})
    print(f"wrote {out}/v2_{a.family}_{a.task}.json variants={vs} n={n}")


if __name__ == "__main__":
    main()
