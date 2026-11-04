"""Amendment 3 (EXPLORATORY; docs/amendment_3.md section 7): compression delta vs each noise source, one task x scoring mode per call.

    python src/a3_analysis.py --task arc_easy --mode raw --out DIR [--B 10000]

Modes: raw (primary: unnormalized option logliks), token (sensitivity: token-mean), raw_corrected (raw after post-hoc calibration
correction: amendment 2's 2-fold cross-fitted temperature, held fixed in the bootstrap).
Run names: base, gptq_s{k}, awq_s{k}, bnb4, base_bs{B}; with a condition: base@n1_a, gptq_s0@n2_alt, base@n4_s1e-4, ...
A delta is a list of run pairs. Its value on a resample is the mean over its pairs of a rate (flips, allflips, drops, leapfrogs) or of
|X(a) - X(b)| for X in ece_db, ece_l1, brier, nll. Item resamples are drawn once per replicate and shared by all runs and deltas, so
C - D keeps the pairing.
"""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402

TASKS = ("arc_easy", "boolq", "piqa", "openbookqa", "hellaswag")
METHODS = {"gptq": "gptq_s0", "awq": "awq_s0", "bnb4": "bnb4"}
RATES = {"flips": "flips", "allflips": "allflips", "drops": "n10", "leapfrogs": "n01"}
LEVELS = {"ece_db": "ece_l2db_sqrt", "ece_l1": "ece_em", "brier": "brier", "nll": "nll"}
MARGINS = {"flips": 0.01, "allflips": 0.01, "ece_db": 0.01, "ece_l1": 0.01, "brier": 0.01, "nll": 0.02}
COMPARED = tuple(MARGINS)
RUN_METRICS = ("acc", "ece_l2db_sqrt", "ece_em", "brier", "nll")
Q7B = "Qwen__Qwen2.5-7B-Instruct"
N4 = ("n4_s1e-4", "n4_s5e-4")


def primary_bs(task):
    return 4 if task == "boolq" else 16


def grid_for(task):
    return (4, 1) if task == "boolq" else (32, 16, 4, 1)


def run_paths(root, task):
    """-> {run name: dir} for one task. Reference cells are the registered ones; conditions live in amendment_3/."""
    root, b = Path(root), primary_bs(task)
    cfg = f"bs{b}_fp16_sdpa/run1"
    p = {"base": root / "overnight_1" / task / Q7B / "fp" / cfg, "bnb4": root / "eval_quant" / task / Q7B / "bnb4" / cfg}
    for s in range(5):
        p[f"gptq_s{s}"] = root / "eval_quant" / task / f"qwen2.5-7b-gptq_s{s}" / "prequant_triton" / cfg
        p[f"awq_s{s}"] = root / "eval_quant" / task / f"qwen2.5-7b-awq_s{s}" / "prequant" / cfg
    for x in grid_for(task):
        if x != b:
            p[f"base_bs{x}"] = root / "overnight_1" / task / Q7B / "fp" / f"bs{x}_fp16_sdpa/run1"
    tails = {"base": f"{Q7B}/fp/{cfg}", "gptq_s0": f"qwen2.5-7b-gptq_s0/prequant_triton/{cfg}",
             "awq_s0": f"qwen2.5-7b-awq_s0/prequant/{cfg}", "bnb4": f"{Q7B}/bnb4/{cfg}"}
    for c in ("n1_a", "n1_b", "n2_alt"):
        for name, tail in tails.items():
            p[f"{name}@{c}"] = root / "amendment_3" / c / task / tail
    for c in N4:
        p[f"base@{c}"] = root / "amendment_3" / c / task / tails["base"]
    return p


def build_deltas(task):
    """-> {delta key: [(run a, run b), ...]}. C|m|cond = compression, D|source|on = noise."""
    b = primary_bs(task)
    names = ["base" if x == b else f"base_bs{x}" for x in grid_for(task)]
    d = {"D|N0|base": list(combinations(names, 2)),
         "D|N1|base": [("base@n1_a", "base@n1_b")], "D|N2|base": [("base", "base@n2_alt")]}
    for c in N4:
        d[f"D|{c}|base"] = [("base", f"base@{c}")]
    for m, q in METHODS.items():
        d[f"C|{m}|ref"] = [("base", q)]
        d[f"C|{m}|n1_a"] = [("base@n1_a", f"{q}@n1_a")]
        d[f"C|{m}|n2_alt"] = [("base@n2_alt", f"{q}@n2_alt")]
        d[f"D|N1|{m}"] = [(f"{q}@n1_a", f"{q}@n1_b")]
        d[f"D|N2|{m}"] = [(q, f"{q}@n2_alt")]
        if m != "bnb4":
            d[f"C|{m}|seedmean"] = [("base", f"{m}_s{s}") for s in range(5)]
            d[f"D|N3|{m}"] = [(q, f"{m}_s{s}") for s in range(1, 5)]
            d[f"D|N3k12|{m}"] = [(q, f"{m}_s{s}") for s in (1, 2)]
    return d


def build_comparisons():
    """-> [(role, method, compression key, noise key)]; role 'primary' = reference C vs noise measured on base (N3 on m)."""
    out = []
    for m in METHODS:
        ref = f"C|{m}|ref"
        noise = ["D|N0|base", "D|N1|base", "D|N2|base", *[f"D|{c}|base" for c in N4]]
        if m != "bnb4":
            noise.append(f"D|N3|{m}")
        out += [("primary", m, ref, k) for k in noise]
        if m != "bnb4":
            out.append(("n3_two_seeds", m, ref, f"D|N3k12|{m}"))
            out += [("c_seedmean", m, f"C|{m}|seedmean", k) for k in noise]
        out += [("same_model_noise", m, ref, f"D|N1|{m}"), ("same_model_noise", m, ref, f"D|N2|{m}"),
                ("c_in_n1a", m, f"C|{m}|n1_a", "D|N1|base"), ("c_in_n1a_same_model", m, f"C|{m}|n1_a", f"D|N1|{m}"),
                ("c_in_n2alt", m, f"C|{m}|n2_alt", "D|N2|base"), ("c_in_n2alt_same_model", m, f"C|{m}|n2_alt", f"D|N2|{m}")]
    return out


def label(lo, hi, margin):
    """beyond: CI above 0. within: CI below 0, or CI includes 0 with both ends inside +-margin. Otherwise inconclusive."""
    if lo > 0:
        return "beyond"
    if hi < 0 or (abs(lo) <= margin and abs(hi) <= margin):
        return "within"
    return "inconclusive"


def ratio(c, d):
    if d == 0:
        return None if c == 0 else float("inf")
    return c / d


def overlap(a, b):
    """-> (overlap coefficient or None, value expected under independence or None) for boolean flip indicators."""
    na, nb = int(a.sum()), int(b.sum())
    if min(na, nb) == 0:
        return None, None
    return float((a & b).sum()) / min(na, nb), max(na, nb) / len(a)


def decile_bins(x):
    """Decile (0..9) of each element by rank; stable, so ties go by item order."""
    order = np.argsort(x, kind="stable")
    rank = np.empty(len(x), dtype=np.int64)
    rank[order] = np.arange(len(x))
    return rank * 10 // len(x)


def top_margin(p, mask):
    """Difference between the top two option probabilities."""
    s = np.sort(np.where(mask, p, -np.inf), axis=1)
    return s[:, -1] - s[:, -2]


def wilson(k, n, z=1.959964):
    if n == 0:
        return None, None
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return float(max(0.0, c - h)), float(min(1.0, c + h))


def bootstrap(items, deltas, comparisons, B=10_000, seed=0, chunk=250, n_bins=15):
    """items: {name: metrics.per_item dict}; deltas, comparisons as above, restricted to available runs.
    -> {"deltas": {key: {metric: {est, lo, hi}}}, "comparisons": [...], "runs": {name: {metric: {est, lo, hi}}}}."""
    n = len(next(iter(items.values()))["target"])
    pits = {pr: M.pair_items(items[pr[0]], items[pr[1]]) for prs in deltas.values() for pr in prs}
    ms = (*RATES, *LEVELS)

    def evaluate(idx):
        lv = {k: M.run_metrics(it, idx, n_bins, [], RUN_METRICS) for k, it in items.items()}
        out = {}
        for key, prs in deltas.items():
            v = {m: np.mean([pits[pr][c][idx].mean(-1) for pr in prs], axis=0) for m, c in RATES.items()}
            v.update({m: np.mean([np.abs(lv[a][c] - lv[b][c]) for a, b in prs], axis=0) for m, c in LEVELS.items()})
            out[key] = v
        return lv, out

    p_lv, p_d = evaluate(np.arange(n)[None])
    rng = np.random.default_rng(seed)
    reps = {k: {m: [] for m in ms} for k in deltas}
    run_reps = {k: {m: [] for m in RUN_METRICS} for k in items}
    for start in range(0, B, chunk):
        idx = rng.integers(0, n, size=(min(chunk, B - start), n))
        lv, d = evaluate(idx)
        for k in deltas:
            for m in ms:
                reps[k][m].append(d[k][m])
        for k in items:
            for m in RUN_METRICS:
                run_reps[k][m].append(lv[k][m])
    reps = {k: {m: np.concatenate(v) for m, v in r.items()} for k, r in reps.items()}

    def summ(point, r):
        lo, hi = np.percentile(r, [2.5, 97.5])
        return {"est": float(point[0]), "lo": float(lo), "hi": float(hi)}

    out_d = {k: {m: summ(p_d[k][m], reps[k][m]) for m in ms} for k in deltas}
    out_r = {k: {m: summ(p_lv[k][m], np.concatenate(run_reps[k][m])) for m in RUN_METRICS} for k in items}
    comps = []
    for role, meth, ck, dk in comparisons:
        for m in COMPARED:
            diff = reps[ck][m] - reps[dk][m]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            c, dd = float(p_d[ck][m][0]), float(p_d[dk][m][0])
            comps.append({"role": role, "method": meth, "C": ck, "D": dk, "metric": m, "c": c, "d": dd, "ratio": ratio(c, dd),
                          "diff": c - dd, "lo": float(lo), "hi": float(hi), "label": label(float(lo), float(hi), MARGINS[m])})
    return {"deltas": out_d, "comparisons": comps, "runs": out_r}


def flip_sets(items, prs, kind):
    return [(items[a]["correct"] != items[b]["correct"]) if kind == "flips" else (items[a]["pred"] != items[b]["pred"])
            for a, b in prs]


def overlaps(items, deltas):
    """Compression (reference) vs each noise source. N0: union over its pairs; N3: mean over seeds."""
    out = []
    for m in METHODS:
        if f"C|{m}|ref" not in deltas:
            continue
        for kind in ("flips", "allflips"):
            c = flip_sets(items, deltas[f"C|{m}|ref"], kind)[0]
            for k, prs in deltas.items():
                src = k.split("|")
                if src[0] != "D" or src[2] not in ("base", m) or src[1] == "N3k12":
                    continue
                fs = flip_sets(items, prs, kind)
                if src[1] == "N0":
                    fs = [np.logical_or.reduce(fs)]
                vals = [overlap(c, f) for f in fs]
                co = [v[0] for v in vals if v[0] is not None]
                ex = [v[1] for v in vals if v[1] is not None]
                out.append({"method": m, "kind": kind, "D": k, "n_c": int(c.sum()), "n_d": float(np.mean([f.sum() for f in fs])),
                            "overlap": float(np.mean(co)) if co else None, "expected": float(np.mean(ex)) if ex else None})
    return out


def margin_bins(items, deltas):
    """Flip rate by decile of the base reference run's top margin, for compression and each noise source."""
    base = items["base"]
    bins = decile_bins(top_margin(base["p"], base["mask"]))
    edges = [float(top_margin(base["p"], base["mask"])[bins == k].max()) for k in range(10)]
    out = {"upper_edges": edges, "series": {}}
    for k, prs in deltas.items():
        if not (k.startswith("D|") or k.endswith("|ref")):
            continue
        for kind in ("flips", "allflips"):
            fs = flip_sets(items, prs, kind)
            rows = []
            for d in range(10):
                sel = bins == d
                cnt = float(np.mean([f[sel].sum() for f in fs]))
                lo, hi = wilson(cnt, int(sel.sum()))
                rows.append({"decile": d + 1, "n": int(sel.sum()), "rate": cnt / int(sel.sum()), "lo": lo, "hi": hi})
            out["series"][f"{k}::{kind}"] = rows
    return out


def available(deltas, comparisons, have):
    d = {k: prs for k, prs in deltas.items() if all(a in have and b in have for a, b in prs)}
    return d, [c for c in comparisons if c[2] in d and c[3] in d], sorted(set(deltas) - set(d))


def load_runs(paths, with_tokens):
    status, loaded = {}, {}
    for n, d in paths.items():
        if (d / "FAILED_OOM.json").exists():
            status[n] = "FAILED_OOM"
        elif not (d / "metadata.json").exists():
            status[n] = "MISSING"
        else:
            loaded[n] = None
    return status, loaded


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=TASKS)
    ap.add_argument("--mode", required=True, choices=("raw", "token", "raw_corrected"))
    ap.add_argument("--root", default="/var/tmp/smv5809/qnf/results")
    ap.add_argument("--B", type=int, default=10_000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    paths = run_paths(a.root, a.task)
    status, loaded = load_runs(paths, a.mode == "token")
    for n in loaded:
        loaded[n] = M.load_run(paths[n], a.task, with_tokens=a.mode == "token")
    names = list(loaded)
    ok, failed = M.split_failed([loaded[n] for n in names])
    for k, bad, tot in failed:
        status[names[k]] = f"FAILED_CONFIG ({bad}/{tot} non-finite)"
    keep = [names[k] for k in ok]
    aligned, dropped = M.align([loaded[n] for n in keep])
    data = dict(zip(keep, aligned))
    status.update({n: "OK" for n in keep})
    temps = {}
    if a.mode == "raw_corrected":
        import explore_temp_scaling as T
        folds = T.folds_for(len(aligned[0]["target"]), TASKS.index(a.task))
        scaled = {}
        for n, r in data.items():
            scaled[n], temps[n] = T.cross_fit(r, folds)
            T.check_invariance(M.per_item(r, "raw"), M.per_item(scaled[n], "raw"), f"{a.task}/{n}")
        data = scaled
    mode = "token" if a.mode == "token" else "raw"
    items = {n: M.per_item(r, mode) for n, r in data.items()}
    deltas, comps, skipped = available(build_deltas(a.task), build_comparisons(), set(items))
    res = bootstrap(items, deltas, comps, B=a.B)
    res.update({"task": a.task, "mode": a.mode, "B": a.B, "n_items": len(aligned[0]["target"]), "dropped_nonfinite": len(dropped),
                "status": status, "skipped_deltas": skipped, "temperatures": temps, "pairs": {k: v for k, v in deltas.items()}})
    if a.mode == "raw":
        res["overlap"] = overlaps(items, deltas)
        res["margin_bins"] = margin_bins(items, deltas)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"a3_{a.task}_{a.mode}.json").write_text(json.dumps(res, indent=1))
    print(f"wrote {out}/a3_{a.task}_{a.mode}.json  runs={len(items)} deltas={len(deltas)} skipped={len(skipped)}")


if __name__ == "__main__":
    main()
