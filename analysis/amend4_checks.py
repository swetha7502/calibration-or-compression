"""Validity checks and direction analysis for the multi-draw noise floors (EXPLORATORY). Part A of the Amendment 5 task; reused
unchanged for Llama (Amendment 5) through --family.

    python analysis/amend4_checks.py --family qwen --out DIR [--B 10000]

A1 continuation-token identity across T0-T4 (and F1-F5) + base accuracy per draw; A2 leave-one-out verdicts; A3 median-based
counts and noise max; A4 verdict audit + equivalence label; A5 flips vs AllFlips; A7 signed direction of compression.
Token-mean scoring. Bootstrap = the Amendment 4 scheme (seed 0, B = 10,000, chunks of 250, count weights W, one joint item resample
for all 40 runs of a task), so the full-set statistics reproduce Amendment 4's.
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
import amend4_analyze as A  # noqa: E402  (imported, not modified)
import metrics as M  # noqa: E402

TASKS, VARIANTS, METHODS = A.TASKS, A.VARIANTS, A.METHODS
SOURCES = A.SOURCES
ALL_DRAWS = SOURCES["A"] + SOURCES["B"]
CHANCE_K = {"boolq": 2, "piqa": 2, "openbookqa": 4, "hellaswag": 4}
FAMILY = {"qwen": {"tokenizer": "Qwen/Qwen2.5-7B-Instruct", "run_path": A.run_path}}


def register_family(name, tokenizer, run_path):
    FAMILY[name] = {"tokenizer": tokenizer, "run_path": run_path}


# ------------------------------------------------------------------ A1
def cont_token_ids(tok, ctx, cont):
    """Continuation token ids exactly as lm-eval's causal _encode_pair: trailing whitespace of the context moves to the
    continuation; whole = enc(ctx + cont); continuation = whole[len(enc(ctx)):]. Also returns whether enc(ctx) is a prefix of whole."""
    n = len(ctx) - len(ctx.rstrip())
    if n:
        ctx, cont = ctx[:-n], ctx[-n:] + cont
    whole = tok(ctx + cont)["input_ids"]
    c = tok(ctx)["input_ids"]
    return tuple(whole[len(c):]), whole[:len(c)] == c


def read_args(run_dir, name):
    rows = sorted((json.loads(line) for line in open(run_dir / f"samples_{name}.jsonl")), key=lambda s: s["doc_id"])
    return [s["doc_id"] for s in rows], [[(a[0], a[1]) for a in s["arguments"]] for s in rows]


def a1_tokens(family, task, variant="base"):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(FAMILY[family]["tokenizer"], local_files_only=True)
    ids, per = None, {}
    for d in ALL_DRAWS:
        p, name = FAMILY[family]["run_path"](variant, d, task)
        di, args = read_args(p, name)
        ids = ids or di
        assert di == ids, f"{task}/{d}: doc ids differ"
        per[d] = [[cont_token_ids(tok, c, x) for c, x in item] for item in args]
    ref = per["t0"]
    out = {"n_items": len(ids), "n_options": sum(len(x) for x in ref), "differs": {}, "boundary_not_prefix": {}}
    for d in ALL_DRAWS:
        out["differs"][d] = sum(a[0] != b[0] for x, y in zip(per[d], ref) for a, b in zip(x, y))
        out["boundary_not_prefix"][d] = sum(not a[1] for x in per[d] for a in x)
    return out


# ------------------------------------------------------------------ data + vectors
def load(family, task, mode="token"):
    rp = FAMILY[family]["run_path"]
    keys, runs = [], []
    for v in VARIANTS:
        for d in ALL_DRAWS:
            p, name = rp(v, d, task)
            keys.append((v, d))
            runs.append(M.load_run(p, name, with_tokens=(mode == "token")))
    ok, failed = M.split_failed(runs)
    assert not failed and len(ok) == 40, f"{task}: failed runs {failed}"
    aligned, dropped = M.align(runs)
    return {k: M.per_item(r, mode) for k, r in zip(keys, aligned)}, len(dropped)


def vectors(items):
    names, cols = [], []
    for v in VARIANTS:
        for d1, d2 in itertools.combinations(ALL_DRAWS, 2):
            if (d1 in SOURCES["A"]) != (d2 in SOURCES["A"]):
                continue
            p = M.pair_items(items[(v, d1)], items[(v, d2)])
            for k in ("flips", "allflips"):
                names.append(("noise", v, d1, d2, k)); cols.append(p[k])
    for m in METHODS:
        for d in ALL_DRAWS:
            p = M.pair_items(items[("base", d)], items[(m, d)])
            for k in ("flips", "allflips", "n10", "n01"):
                names.append(("comp", m, d, k)); cols.append(p[k])
    for (v, d), it in items.items():
        for k in ("correct", "brier", "nll"):
            names.append(("run", v, d, k)); cols.append(it[k])
    return names, np.stack(cols, 1).astype(np.float64)


def cell_stats(col, m, conds, kind="flips"):
    """Statistics of one cell on the subset `conds` of one source's draws (reps,) arrays."""
    pairs = list(itertools.combinations(conds, 2))
    nb = np.stack([col(("noise", "base", a, b, kind)) for a, b in pairs], 1)
    nq = np.stack([col(("noise", m, a, b, kind)) for a, b in pairs], 1)
    pooled = np.concatenate([nb, nq], 1)
    comp = np.stack([col(("comp", m, d, kind)) for d in conds], 1)
    cm, med = np.median(comp, 1), np.median(pooled, 1)
    return {"comp_median": cm, "noise_median": med, "noise_p95": np.percentile(pooled, 95, axis=1), "noise_max": pooled.max(1),
            "noise_q3": np.percentile(pooled, 75, axis=1), "S": cm - np.percentile(pooled, 95, axis=1), "D": cm - med}


def direction_stats(col, m):
    out = {}
    for k in ("correct", "brier", "nll"):
        dd = np.stack([col(("run", m, d, k)) - col(("run", "base", d, k)) for d in ALL_DRAWS], 1)
        out[f"d_{k}"] = dd.mean(1)
    return out


def base_draw_reference(col):
    out = {}
    for k in ("correct", "brier", "nll"):
        diffs = [col(("run", "base", b, k)) - col(("run", "base", a, k))
                 for src in SOURCES.values() for a, b in itertools.combinations(src, 2)]
        x = np.stack(diffs, 1)
        out[f"signed_{k}"] = x.mean(1)
        out[f"abs_{k}"] = np.abs(x).mean(1)
    return out


def loo_sets():
    sets = {"full": dict(SOURCES)}
    for src, conds in SOURCES.items():
        for d in conds:
            s = dict(SOURCES)
            s[src] = tuple(c for c in conds if c != d)
            sets[f"drop_{d}"] = s
    return sets


def evaluate(means, names):
    ix = {nm: i for i, nm in enumerate(names)}
    col = lambda nm: means[:, ix[nm]]  # noqa: E731
    out = {}
    for setname, srcs in loo_sets().items():
        for src, conds in srcs.items():
            for m in METHODS:
                for kind in ("flips", "allflips") if setname == "full" else ("flips",):
                    out[(setname, src, m, kind)] = cell_stats(col, m, conds, kind)
    for m in METHODS:
        out[("direction", m)] = direction_stats(col, m)
    out[("base_ref",)] = base_draw_reference(col)
    return out


def bootstrap_task(items, B, seed, chunk=250):
    n = len(next(iter(items.values()))["target"])
    names, X = vectors(items)
    point = evaluate(X.mean(0, keepdims=True), names)
    rng = np.random.default_rng(seed)
    reps = {k: {s: [] for s in v} for k, v in point.items()}
    for s0 in range(0, B, chunk):
        c = min(chunk, B - s0)
        idx = rng.integers(0, n, size=(c, n))
        W = np.zeros((c, n))
        np.add.at(W, (np.repeat(np.arange(c), n), idx.ravel()), 1.0)
        part = evaluate(W @ X / n, names)
        for k, v in part.items():
            for s, arr in v.items():
                reps[k][s].append(arr)
    reps = {k: {s: np.concatenate(a) for s, a in v.items()} for k, v in reps.items()}
    per_draw = {m: {k: [float(items[(m, d)][k].mean() - items[("base", d)][k].mean()) for d in ALL_DRAWS]
                    for k in ("correct", "brier", "nll")} for m in METHODS}
    return point, reps, per_draw, n


def sign_flip_p(x):
    """Exact two-sided sign-flip permutation p for mean(x) = 0 over all 2^len(x) sign patterns."""
    x = np.asarray(x, float)
    signs = np.array(list(itertools.product((1, -1), repeat=len(x))))
    stats = np.abs((signs * x).mean(1))
    return float(np.mean(stats >= abs(x.mean()) - 1e-15))


def summ(p, r, lo=2.5, hi=97.5):
    return {"est": float(p[0]), "lo": float(np.percentile(r, lo)), "hi": float(np.percentile(r, hi))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", default="qwen")
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.family == "llama":
        import amend5_analyze
        register_family("llama", "meta-llama/Llama-3.1-8B-Instruct", amend5_analyze.run_path)
    res = {"family": a.family, "B": a.B, "seed": a.seed, "tasks": {}}
    pooled_reps = {m: [] for m in ("correct", "brier", "nll")}
    pooled_pt = {m: [] for m in ("correct", "brier", "nll")}
    for task in TASKS:
        t = {"a1": a1_tokens(a.family, task)}
        items, ndrop = load(a.family, task)
        t["dropped_nonfinite"] = ndrop
        t["chance"] = float(np.mean([1 / int(x.sum()) for x in items[("base", "t0")]["mask"]]))
        t["base_accuracy"] = {d: float(items[("base", d)]["correct"].mean()) for d in ALL_DRAWS}
        point, reps, per_draw, n = bootstrap_task(items, a.B, a.seed)
        t["n_items"] = n
        cells = {}
        for (setname, src, m, kind), st in ((k, v) for k, v in point.items() if k[0] not in ("direction", "base_ref")):
            r = reps[(setname, src, m, kind)]
            c = {s: summ(st[s], r[s]) for s in st}
            c["S"]["p_one_sided"] = float((np.sum(r["S"] <= 0) + 1) / (len(r["S"]) + 1))
            c["D90"] = {"lo": float(np.percentile(r["D"], 5)), "hi": float(np.percentile(r["D"], 95))}
            cells[f"{setname}|{src}|{m}|{kind}"] = c
        t["cells"] = cells
        t["direction"] = {}
        for m in METHODS:
            st, r = point[("direction", m)], reps[("direction", m)]
            t["direction"][m] = {k: summ(st[f"d_{k}"], r[f"d_{k}"]) | {"per_draw": per_draw[m][k], "p_signflip": sign_flip_p(per_draw[m][k])}
                                 for k in ("correct", "brier", "nll")}
            for k in pooled_reps:
                pooled_reps[k].append(r[f"d_{k}"])
                pooled_pt[k].append(st[f"d_{k}"][0])
        st, r = point[("base_ref",)], reps[("base_ref",)]
        t["base_ref"] = {s: summ(st[s], r[s]) for s in st}
        res["tasks"][task] = t
        print(task, "done", flush=True)
    res["pooled_direction"] = {k: {"est": float(np.mean(pooled_pt[k])), "lo": float(np.percentile(np.mean(pooled_reps[k], 0), 2.5)),
                                   "hi": float(np.percentile(np.mean(pooled_reps[k], 0), 97.5))} for k in pooled_reps}
    # Holm over the 15 cells: verdict p-values per (set, source, kind); sign-flip p per metric
    for setname in loo_sets():
        for src in SOURCES:
            for kind in ("flips", "allflips"):
                keys = [(t, f"{setname}|{src}|{m}|{kind}") for t in TASKS for m in METHODS if f"{setname}|{src}|{m}|{kind}" in res["tasks"][t]["cells"]]
                if not keys:
                    continue
                ph = A.holm([res["tasks"][t]["cells"][k]["S"]["p_one_sided"] for t, k in keys])
                for (t, k), p in zip(keys, ph):
                    c = res["tasks"][t]["cells"][k]
                    c["p_holm"] = p
                    c["verdict"] = A.verdict(c["S"]["lo"], c["S"]["hi"], p, c["comp_median"]["est"], c["noise_median"]["est"])
                    c["equivalent"] = c["D90"]["hi"] < (c["noise_q3"]["est"] - c["noise_median"]["est"])
    for k in ("correct", "brier", "nll"):
        keys = [(t, m) for t in TASKS for m in METHODS]
        ph = A.holm([res["tasks"][t]["direction"][m][k]["p_signflip"] for t, m in keys])
        for (t, m), p in zip(keys, ph):
            res["tasks"][t]["direction"][m][k]["p_signflip_holm"] = p
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"checks_{a.family}.json").write_text(json.dumps(res, indent=1))
    print("wrote", Path(a.out) / f"checks_{a.family}.json")


if __name__ == "__main__":
    main()
