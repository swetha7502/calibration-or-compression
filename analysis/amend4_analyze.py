"""Amendment 4 (EXPLORATORY; docs/amendment4.md section 7): compression vs multi-draw template (A) and few-shot (B) noise.

    python analysis/amend4_analyze.py --out DIR [--B 10000] [--tasks ...]

Per task: 40 runs (4 variants x 10 draws), aligned on doc ids (joint drop of non-finite items, FAILED_CONFIG at > 1%, as in the
registered analysis). Scoring modes: token (primary), raw. Bootstrap: one joint item resample per replicate for all 40 runs, implemented as
count weights W (replicates x items); every reported rate is W @ indicator / n.
"""
import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import metrics as M  # noqa: E402  (imported, not modified)

R = Path("/var/tmp/smv5809/qnf/results")
TASKS = ("arc_easy", "boolq", "piqa", "openbookqa", "hellaswag")
VARIANTS = ("base", "gptq", "awq", "bnb4")
METHODS = ("gptq", "awq", "bnb4")
SOURCES = {"A": ("t0", "t1", "t2", "t3", "t4"), "B": ("f1", "f2", "f3", "f4", "f5")}
KINDS = ("flips", "n10", "n01", "allflips")
Q = "Qwen__Qwen2.5-7B-Instruct"


def bs(task):
    return 4 if task == "boolq" else 16


def tail(v, task, gptq_dir="prequant_triton"):
    c = f"bs{bs(task)}_fp16_sdpa/run1"
    return {"base": f"{Q}/fp/{c}", "bnb4": f"{Q}/bnb4/{c}", "gptq": f"qwen2.5-7b-gptq_s0/{gptq_dir}/{c}",
            "awq": f"qwen2.5-7b-awq_s0/prequant/{c}"}[v]


def run_path(v, cond, task, root=R):
    """-> (run dir, task name inside the files). T0 = registered cells, T1/F1/F2 = amendment 3, others = amendment 4."""
    if cond == "t0":
        return (root / ("overnight_1" if v == "base" else "eval_quant") / task / tail(v, task)), task
    a3 = {"t1": "n2_alt", "f1": "n1_a", "f2": "n1_b"}
    if cond in a3:
        return root / "amendment_3" / a3[cond] / task / tail(v, task), task
    name = f"amend4_{task}_{cond}" if cond.startswith("t") else task
    return root / "amendment_4" / cond / task / tail(v, task), name


def holm(p):
    return M.holm(list(p))


def verdict(lo, hi, p_holm, comp_med, noise_med):
    if lo > 0 and p_holm < 0.05:
        return "BEYOND NOISE"
    if comp_med <= noise_med or hi <= 0:
        return "WITHIN NOISE"
    return "INCONCLUSIVE"


def build_vectors(items, n):
    """Indicator / per-item vectors needed by every statistic. -> (names, X (n x k))."""
    names, cols = [], []
    for src, conds in SOURCES.items():
        for m in METHODS:
            for d in conds:
                p = M.pair_items(items[("base", d)], items[(m, d)])
                for k in KINDS:
                    names.append(("comp", src, m, d, k)); cols.append(p[k])
        for v in VARIANTS:
            for d1, d2 in combinations(conds, 2):
                p = M.pair_items(items[(v, d1)], items[(v, d2)])
                names.append(("noise", src, v, d1, d2)); cols.append(p["flips"])
    for (v, d), it in items.items():
        for k in ("correct", "brier", "nll"):
            names.append(("run", v, d, k)); cols.append(it[k])
    return names, np.stack(cols, 1).astype(np.float64)


def summarize(means, names):
    """means: (reps, k) column means. -> dict of statistic arrays (reps,) per source x method."""
    ix = {nm: i for i, nm in enumerate(names)}
    col = lambda nm: means[:, ix[nm]]  # noqa: E731
    out = {}
    for src, conds in SOURCES.items():
        noise_v = {v: np.stack([col(("noise", src, v, a, b)) for a, b in combinations(conds, 2)], 1) for v in VARIANTS}
        for m in METHODS:
            comp = {k: np.stack([col(("comp", src, m, d, k)) for d in conds], 1) for k in KINDS}
            pooled = np.concatenate([noise_v["base"], noise_v[m]], 1)
            acc_d = np.stack([col(("run", m, d, "correct")) - col(("run", "base", d, "correct")) for d in conds], 1)
            base_acc = np.stack([col(("run", "base", d, "correct")) for d in conds], 1)
            r = {f"comp_median_{k}": np.median(v, 1) for k, v in comp.items()}
            r.update({"comp_min": comp["flips"].min(1), "comp_max": comp["flips"].max(1),
                      "noise_median": np.median(pooled, 1), "noise_p95": np.percentile(pooled, 95, axis=1),
                      "noise_base_median": np.median(noise_v["base"], 1), "noise_base_p95": np.percentile(noise_v["base"], 95, axis=1),
                      "noise_quant_median": np.median(noise_v[m], 1), "noise_quant_p95": np.percentile(noise_v[m], 95, axis=1),
                      "dacc_median": np.median(acc_d, 1), "base_acc_range": np.ptp(base_acc, 1), "base_acc_sd": base_acc.std(1, ddof=1)})
            for k in ("brier", "nll"):
                dk = np.stack([col(("run", m, d, k)) - col(("run", "base", d, k)) for d in conds], 1)
                bk = np.stack([col(("run", "base", d, k)) for d in conds], 1)
                r[f"d{k}_median"] = np.median(dk, 1)
                r[f"base_{k}_range"] = np.ptp(bk, 1)
            r["S"] = r["comp_median_flips"] - r["noise_p95"]
            out[(src, m)] = r
    return out


def analyze_task(task, mode, B, seed, root=R, chunk=250):
    loaded, status, files = {}, {}, {}
    for v in VARIANTS:
        for conds in SOURCES.values():
            for d in conds:
                p, name = run_path(v, d, task, root)
                files[(v, d)] = str(p)
                if (p / "metadata.json").exists():
                    loaded[(v, d)] = M.load_run(p, name, with_tokens=(mode == "token"))
                else:
                    status[(v, d)] = "FAILED_OOM" if (p / "FAILED_OOM.json").exists() else "MISSING"
    keys = list(loaded)
    ok, failed = M.split_failed([loaded[k] for k in keys])
    for i, bad, tot in failed:
        status[keys[i]] = f"FAILED_CONFIG ({bad}/{tot})"
    if len(ok) != 40:
        raise SystemExit(f"{task}: only {len(ok)} of 40 runs usable: {status}")
    aligned, dropped = M.align([loaded[k] for k in keys])
    items = {k: M.per_item(r, mode) for k, r in zip(keys, aligned)}
    n = len(aligned[0]["target"])
    names, X = build_vectors(items, n)
    point = summarize(X.mean(0, keepdims=True), names)
    rng = np.random.default_rng(seed)
    reps = None
    for s in range(0, B, chunk):
        c = min(chunk, B - s)
        idx = rng.integers(0, n, size=(c, n))
        W = np.zeros((c, n))
        np.add.at(W, (np.repeat(np.arange(c), n), idx.ravel()), 1.0)
        part = summarize(W @ X / n, names)
        reps = part if reps is None else {k: {s2: np.concatenate([reps[k][s2], v]) for s2, v in d.items()} for k, d in part.items()}
    cells = {}
    for (src, m), r in point.items():
        b = reps[(src, m)]
        cells[f"{src}|{m}"] = {k: {"est": float(v[0]), "lo": float(np.percentile(b[k], 2.5)), "hi": float(np.percentile(b[k], 97.5))}
                               for k, v in r.items()}
        cells[f"{src}|{m}"]["p_one_sided"] = float((np.sum(b["S"] <= 0) + 1) / (len(b["S"]) + 1))
        comp_each = [float(M.pair_items(items[("base", d)], items[(m, d)])["flips"].mean()) for d in SOURCES[src]]
        cells[f"{src}|{m}"]["comp_per_draw"] = dict(zip(SOURCES[src], comp_each))
    acc = {f"{v}|{d}": float(items[(v, d)]["correct"].mean()) for (v, d) in items}
    return {"task": task, "mode": mode, "n_items": n, "dropped_nonfinite": len(dropped), "B": B, "seed": seed,
            "status": {f"{k[0]}|{k[1]}": s for k, s in status.items()}, "files": {f"{k[0]}|{k[1]}": f for k, f in files.items()},
            "accuracy": acc, "cells": cells}


def add_holm_and_verdicts(results):
    for mode in ("token", "raw"):
        for src in SOURCES:
            keys = [(t, f"{src}|{m}") for t in results for m in METHODS if mode in results[t]]
            ph = holm([results[t][mode]["cells"][c]["p_one_sided"] for t, c in keys])
            for (t, c), p in zip(keys, ph):
                cell = results[t][mode]["cells"][c]
                cell["p_holm"] = p
                cell["verdict"] = verdict(cell["S"]["lo"], cell["S"]["hi"], p, cell["comp_median_flips"]["est"], cell["noise_median"]["est"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tasks", default=",".join(TASKS))
    a = ap.parse_args()
    res = {}
    for t in a.tasks.split(","):
        res[t] = {}
        for mode in ("token", "raw"):
            res[t][mode] = analyze_task(t, mode, a.B, a.seed)
            print(f"{t} {mode}: n={res[t][mode]['n_items']} done", flush=True)
    add_holm_and_verdicts(res)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "amend4_analysis.json").write_text(json.dumps(res, indent=1))
    print("wrote", Path(a.out) / "amend4_analysis.json")


if __name__ == "__main__":
    main()
