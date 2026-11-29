"""v4 a1 (p-value floors, max-T), a4 (item-only and crossed bootstrap), a5 (MDE, TOST verdicts), a7 (KL / TVD, drops-leapfrogs decomposition).
POST HOC. Reuses the original item-resampling stream, so the 'median, as reported' item-only numbers reproduce v2 / MMLU reports."""
import itertools
import sys

import numpy as np

import v4_lib as L
from v4_lib import M

Z80 = 1.959964 + 0.841621
METRICS = ("flip_excess", "d_acc", "d_brier", "d_nll")


def columns(D, srcs, methods):
    """All linear per-item columns used here, as {name: column index} and X (n x k)."""
    it = D.items("raw" if D.bench.startswith("mmlu") else "token")
    draws = sorted({d for c in srcs.values() for d in c})
    cols, names = [], {}

    def add(nm, x):
        if nm not in names:
            names[nm] = len(cols); cols.append(np.asarray(x, np.float64))
    for c in srcs.values():
        for a, b in itertools.combinations(c, 2):
            A, Bb = it[("base", a)], it[("base", b)]
            p = M.pair_items(A, Bb)
            add(("noise", a, b), p["allflips"]); add(("ndrop", a, b), p["n10"]); add(("nleap", a, b), p["n01"])
            kl = (p["kl"] + M.pair_items(Bb, A)["kl"]) / 2
            add(("nkl", a, b), kl); add(("ntvd", a, b), 0.5 * np.abs(A["p"] - Bb["p"]).sum(1))
            for k in ("correct", "brier", "nll"):
                add(("nd", a, b, k), Bb[k] - A[k])
    for q in methods:
        for d in draws:
            if not D.has(q, d):
                continue
            A, Bb = it[("base", d)], it[(q, d)]
            p = M.pair_items(A, Bb)
            add(("comp", q, d), p["allflips"]); add(("drop", q, d), p["n10"]); add(("leap", q, d), p["n01"])
            add(("kl", q, d), (p["kl"] + M.pair_items(Bb, A)["kl"]) / 2); add(("tvd", q, d), 0.5 * np.abs(A["p"] - Bb["p"]).sum(1))
            for k in ("correct", "brier", "nll"):
                add(("delta", q, d, k), Bb[k] - A[k])
    return names, np.stack(cols, 1), draws


def est(Mn, names, q, srcs, how, kc="comp", kn="noise", draws_idx=None):
    """Compression minus noise per source and pooled (equal weight per source). Mn: (R, k) column means.
    draws_idx: {source: (R, m) resampled draw positions} for the crossed bootstrap (None = all draws once)."""
    R = len(Mn)
    out = {}
    agg = (lambda x: np.nanmedian(x, 1)) if how == "median" else (lambda x: np.nanmean(x, 1))
    for s, c in srcs.items():
        comp = np.stack([Mn[:, names[(kc, q, d)]] for d in c], 1)
        m = len(c)
        pr = np.full((m, m, R), np.nan)
        for i, j in itertools.combinations(range(m), 2):
            pr[i, j] = pr[j, i] = Mn[:, names[(kn, c[i], c[j])]]
        if draws_idx is None:
            noise = np.stack([pr[i, j] for i, j in itertools.combinations(range(m), 2)], 1)
        else:
            ix = draws_idx[s]
            comp = np.take_along_axis(comp, ix, 1)
            rr = np.arange(R)
            noise = np.stack([pr[ix[:, i], ix[:, j], rr] for i, j in itertools.combinations(range(m), 2)], 1)
        out[s] = (agg(comp) - agg(noise), agg(comp), agg(noise))
    out["pooled"] = tuple(np.mean([out[s][i] for s in srcs], 0) for i in range(3))
    return out


def draw_index(srcs, R, seed):
    """Resampled draw positions per source, at least 2 distinct draws (otherwise no noise pair exists)."""
    rng = np.random.default_rng(seed)
    ix = {}
    for s, c in srcs.items():
        m = len(c)
        a = rng.integers(0, m, size=(R, m))
        bad = (a == a[:, :1]).all(1)
        while bad.any():
            a[bad] = rng.integers(0, m, size=(int(bad.sum()), m)); bad = (a == a[:, :1]).all(1)
        ix[s] = a
    return ix


def per_draw_contrast(X, names, q, srcs, draws):
    """Unit contrasts for the draw-level tests: compression flips at draw d minus the mean base-base flip rate of the noise pairs that involve d."""
    mu = X.mean(0)
    e = []
    for d in draws:
        prs = [names[k] for k in names if k[0] == "noise" and d in k[1:] and any(set(k[1:]) <= set(c) for c in srcs.values())]
        e.append(mu[names[("comp", q, d)]] - np.mean(mu[prs]))
    return np.array(e)


def verdict(lo, hi, lo90, hi90, margin):
    eq = -margin < lo90 and hi90 < margin
    nz = lo > 0 or hi < 0
    return ("equivalent" if eq else "real" if nz else "inconclusive"), bool(nz)


def analyse(D, which):
    srcs = D.sources(which)
    methods = [q for q in D.methods() if all(D.has(q, d) for c in srcs.values() for d in c)]
    names, X, draws = columns(D, srcs, methods)
    n, R = len(X), L.B
    Mb = L.item_boot(X)
    P = X.mean(0)[None]
    ix = draw_index(srcs, R, 20261124)
    single = all(len(c) < 3 for c in srcs.values())         # 2 draws per source: draws cannot be resampled
    rng = np.random.default_rng(7)
    rd = {s: rng.integers(0, len(c), size=(R, len(c))) for s, c in srcs.items()}
    out = {"family": D.fam, "bench": D.bench, "pool": which, "n": n, "dropped": D.dropped, "sources": srcs, "draws": draws, "methods": {}}
    nz = [k for k in names if k[0] == "nd" and any(set(k[1:3]) <= set(c) for c in srcs.values())]
    margins = {f"d_{m}": float(np.median([abs(P[0, names[k]]) for k in nz if k[3] == kk])) for m, kk in (("acc", "correct"), ("brier", "brier"), ("nll", "nll"))}
    margins["flip_excess"] = float(np.mean([np.std([P[0, names[("noise", a, b)]] for a, b in itertools.combinations(c, 2)], ddof=1) if len(c) > 2 else np.nan for c in srcs.values()]))
    out["margins"] = margins
    out["noise_pairs"] = {f"{k[1]}-{k[2]}": float(P[0, names[k]]) for k in names if k[0] == "noise"}
    # noise-side a7
    prs = [k[1:] for k in names if k[0] == "noise"]
    orng = np.random.default_rng(20261119)
    ori = [1 if orng.random() < 0.5 else -1 for _ in prs]
    fs = [(P[0, names[("nleap", *p)]] if o > 0 else P[0, names[("ndrop", *p)]]) / max(P[0, names[("ndrop", *p)]] + P[0, names[("nleap", *p)]], 1e-12) for p, o in zip(prs, ori)]
    nvol = lambda Mn: np.mean([Mn[:, names[("ndrop", *p)]] + Mn[:, names[("nleap", *p)]] for p in prs], 0)  # noqa: E731
    fnb = lambda Mn: np.sum([Mn[:, names[("nleap" if o > 0 else "ndrop", *p)]] for p, o in zip(prs, ori)], 0) / np.sum([Mn[:, names[("ndrop", *p)]] + Mn[:, names[("nleap", *p)]] for p in prs], 0)  # noqa: E731
    out["noise"] = {"volume": L.summ(nvol(P)[0], nvol(Mb)), "f_oriented_pooled": L.summ(fnb(P)[0], fnb(Mb)), "f_per_pair_min": float(min(fs)), "f_per_pair_max": float(max(fs)),
                    "f_abs_dev_mean": float(np.mean([abs(x - 0.5) for x in fs])),
                    "kl": {}, "tvd": {}}
    for nm, k in (("kl", "nkl"), ("tvd", "ntvd")):
        for s, c in srcs.items():
            g = lambda Mn: np.mean([Mn[:, names[(k, a, b)]] for a, b in itertools.combinations(c, 2)], 0)  # noqa: E731
            out["noise"][nm][s] = L.summ(g(P)[0], g(Mb))
    item_E = []
    for q in methods:
        r = {}
        # ---------------- flips minus noise: original (median) and mean estimators, item-only and crossed
        for how in ("median", "mean"):
            p0, b0 = est(P, names, q, srcs, how), est(Mb, names, q, srcs, how)
            xb = None if single else est(Mb, names, q, srcs, how, draws_idx=ix)
            r[f"excess_{how}"] = {s: {"item": L.summ(p0[s][0][0], b0[s][0], {"comp": float(p0[s][1][0]), "noise": float(p0[s][2][0])}),
                                      "crossed": None if single else L.summ(p0[s][0][0], xb[s][0])} for s in p0}
        # ---------------- direction: mean over draws, item-only and crossed
        for m, kk in (("acc", "correct"), ("brier", "brier"), ("nll", "nll")):
            g = {s: np.stack([Mb[:, names[("delta", q, d, kk)]] for d in c], 1) for s, c in srcs.items()}
            g0 = {s: np.stack([P[:, names[("delta", q, d, kk)]] for d in c], 1) for s, c in srcs.items()}
            uniq = np.stack([Mb[:, names[("delta", q, d, kk)]] for d in draws], 1).mean(1)       # each draw once (as reported)
            pt = float(np.mean([P[0, names[("delta", q, d, kk)]] for d in draws]))
            cx = None if single else np.mean([np.take_along_axis(g[s], rd[s], 1).mean(1) for s in srcs], 0)
            r[f"d_{m}"] = {"item": L.summ(pt, uniq), "crossed": None if cx is None else L.summ(float(np.mean([g0[s].mean() for s in srcs])), cx),
                           "per_draw": {d: float(P[0, names[("delta", q, d, kk)]]) for d in draws}}
        # ---------------- MDE (Zhuang et al. 2605.28873 bound) and verdicts
        rho = float(np.mean([P[0, names[("drop", q, d)]] + P[0, names[("leap", q, d)]] for d in draws]))
        sd = {m: float(np.mean([X[:, names[("delta", q, d, kk)]].std(ddof=1) for d in draws])) for m, kk in (("acc", "correct"), ("brier", "brier"), ("nll", "nll"))}
        mde = {"d_acc": Z80 * np.sqrt(rho / n), "d_brier": Z80 * sd["brier"] / np.sqrt(n), "d_nll": Z80 * sd["nll"] / np.sqrt(n)}
        r["disagreement_rate"] = rho
        r["verdicts"] = {}
        for m in METRICS:
            e = r["excess_mean"]["pooled"] if m == "flip_excess" else r[m]
            it_, cr = e["item"], e["crossed"]
            mg = margins[m]
            v = {"margin": mg, "mde_bound_single_draw": float(mde[m]) if m in mde else None, "mde_design_item": Z80 * it_["se"], "mde_design_crossed": None if cr is None else Z80 * cr["se"]}
            v["verdict_item"], v["nonzero_item"] = verdict(it_["lo"], it_["hi"], it_["lo90"], it_["hi90"], mg)
            if cr is not None:
                v["verdict_crossed"], v["nonzero_crossed"] = verdict(cr["lo"], cr["hi"], cr["lo90"], cr["hi90"], mg)
            r["verdicts"][m] = v
        # ---------------- a7 compression side
        vol = lambda Mn: np.mean([Mn[:, names[("drop", q, d)]] + Mn[:, names[("leap", q, d)]] for d in draws], 0)  # noqa: E731
        f = lambda Mn: np.sum([Mn[:, names[("leap", q, d)]] for d in draws], 0) / np.sum([Mn[:, names[("drop", q, d)]] + Mn[:, names[("leap", q, d)]] for d in draws], 0)  # noqa: E731
        r["a7"] = {"volume": L.summ(vol(P)[0], vol(Mb)), "f": L.summ(f(P)[0], f(Mb)), "f_minus_noise": L.summ(f(P)[0] - fnb(P)[0], f(Mb) - fnb(Mb)), "kl": {}, "tvd": {}}
        for nm, kn in (("kl", "nkl"), ("tvd", "ntvd")):
            p0, b0 = est(P, names, q, srcs, "mean", nm, kn), est(Mb, names, q, srcs, "mean", nm, kn)
            r["a7"][nm] = {s: L.summ(p0[s][0][0], b0[s][0], {"comp": float(p0[s][1][0]), "noise": float(p0[s][2][0]),
                                                           "comp_lo": float(np.percentile(b0[s][1], 2.5)), "comp_hi": float(np.percentile(b0[s][1], 97.5)),
                                                           "noise_lo": float(np.percentile(b0[s][2], 2.5)), "noise_hi": float(np.percentile(b0[s][2], 97.5))}) for s in p0}
        # ---------------- units for the permutation tests
        r["units_excess"] = per_draw_contrast(X, names, q, srcs, draws).tolist()
        e = np.mean([np.mean([X[:, names[("comp", q, d)]] for d in c], 0) - np.mean([X[:, names[("noise", a, b)]] for a, b in itertools.combinations(c, 2)], 0) for c in srcs.values()], 0)
        item_E.append(e)
        out["methods"][q] = r
    if D.bench != "mmlu_cloze" and which == "main":                # 0-shot <-> 3-shot switch of the base model (reference marker)
        it = D.items("raw" if D.bench == "mmlu" else "token")
        t = [d for d in draws if d[0] == "t"]; fsd = [d for d in draws if d[0] == "f"]
        rate = [float((it[("base", a)]["pred"] != it[("base", b)]["pred"]).mean()) for a in t for b in fsd]
        nref = np.mean([np.mean([P[0, names[("noise", a, b)]] for a, b in itertools.combinations(srcs[s], 2)]) for s in srcs])
        out["shot_switch"] = {"flips_min": min(rate), "flips_max": max(rate), "flips_mean": float(np.mean(rate)), "noise_pooled": float(nref), "excess": float(np.mean(rate) - nref)}
    return out, np.stack(item_E, 1) if item_E else None, methods


def w3_excess(D):
    """GPTQ-W3 reference (commonsense: 10 draws, mean estimator; MMLU: b4 draws t0/t1)."""
    it = D.items("raw" if D.bench.startswith("mmlu") else "token")
    ds = [d for v, d in D.keys if v == "gptq3"]
    if not ds:
        return None
    if D.bench in L.CS:
        srcs = D.sources()
        ex = [np.mean([M.pair_items(it[("base", d)], it[("gptq3", d)])["allflips"].mean() for d in c]) -
              np.mean([(it[("base", a)]["pred"] != it[("base", b)]["pred"]).mean() for a, b in itertools.combinations(c, 2)]) for c in srcs.values()]
        return {"excess": float(np.mean(ex)), "draws": ds}
    comp = [float((it[("base", d)]["pred"] != it[("gptq3", d)]["pred"]).mean()) for d in ds]
    srcs = D.sources()
    nz = np.mean([np.mean([(it[("base", a)]["pred"] != it[("base", b)]["pred"]).mean() for a, b in itertools.combinations(c, 2)]) for c in srcs.values()])
    return {"excess": float(np.mean(comp) - nz), "flips": dict(zip(ds, comp)), "draws": ds,
            "d_acc": {d: float(it[("gptq3", d)]["correct"].mean() - it[("base", d)]["correct"].mean()) for d in ds}}


def tests(cells, itemE, which):
    """a1. cells: {(fam, bench, q): result}. Families of tests: commonsense per model (15), commonsense both (30), MMLU (6), cloze (6)."""
    fams = {"commonsense llama": [k for k in cells if k[1] in L.CS and k[0] == "llama"], "commonsense qwen": [k for k in cells if k[1] in L.CS and k[0] == "qwen"],
            "commonsense both models": [k for k in cells if k[1] in L.CS], "MMLU both models": [k for k in cells if k[1] == "mmlu"],
            "MMLU llama": [k for k in cells if k[1] == "mmlu" and k[0] == "llama"], "MMLU qwen": [k for k in cells if k[1] == "mmlu" and k[0] == "qwen"]}
    res = {}
    for fn, ks in fams.items():
        if not ks:
            continue
        ds = [tuple(cells[k]["draws"]) for k in ks]
        m = len(ds[0])
        if len(set(ds)) > 1:
            m_ = sorted(set.intersection(*map(set, ds))); m = len(m_)
        else:
            m_ = list(ds[0])
        res[fn] = {"draws": m_, "n_cells": len(ks), "p_floor_raw_signflip": 2 / 2 ** m if m <= 12 else 1e-4,
                   "p_floor_holm": min(1.0, len(ks) * 2 / 2 ** m), "p_floor_maxT": 2 / 2 ** m if m <= 12 else 1e-4, "tests": {}}
        for met in METRICS:
            E = []
            for k in ks:
                r = cells[k]["methods"][k[2]]
                u = dict(zip(cells[k]["draws"], r["units_excess"])) if met == "flip_excess" else r[met]["per_draw"]
                E.append([u[d] for d in m_])
            E = np.array(E).T
            sg = L.sign_matrix(m)
            praw_mean = [float(np.mean(np.abs(sg @ E[:, j] / m) >= abs(E[:, j].mean()) - 1e-15)) for j in range(E.shape[1])]   # original statistic
            raw_t, adj, fl = L.maxt(E)
            hol = L.holm(praw_mean)
            hol3 = {}
            for fam, b in {(k[0], k[1]) for k in ks}:                         # Holm over the 3 methods, as in the MMLU report
                sel = [j for j, k in enumerate(ks) if k[:2] == (fam, b)]
                for j, p in zip(sel, L.holm([praw_mean[j] for j in sel])):
                    hol3[j] = p
            res[fn]["tests"][met] = {"|".join(k): {"mean": float(E[:, j].mean()), "n_same_sign": int(max((E[:, j] > 0).sum(), (E[:, j] < 0).sum())), "p_raw": praw_mean[j],
                                                   "p_holm_family": hol[j], "p_holm_3methods": hol3[j], "p_raw_studentized": raw_t[j], "p_maxT": adj[j]} for j, k in enumerate(ks)}
        # item-level joint sign flip for the flip excess (conditional on these prompts); cells of one benchmark share the items
        res[fn]["item_level"] = {}
        for b in sorted({k[1] for k in ks}):
            sel = [k for k in ks if k[1] == b]
            mats = [itemE[(k[0], b)][:, itemE["order"][(k[0], b)].index(k[2])] for k in sel]
            if len({len(x) for x in mats}) > 1:
                continue
            Ei = np.stack(mats, 1); n = len(Ei); rng = np.random.default_rng(11); T = []
            sc = np.sqrt((Ei ** 2).sum(0))
            for _ in range(40):
                s = rng.choice([1.0, -1.0], size=(250, n)); T.append(np.abs(s @ Ei) / sc)
            T = np.concatenate(T); t0 = np.abs(Ei.sum(0)) / sc; R = len(T)
            for j, k in enumerate(sel):
                res[fn]["item_level"]["|".join(k)] = {"t": float(t0[j]), "p_raw": float((1 + (T[:, j] >= t0[j]).sum()) / (R + 1)),
                                                      "p_maxT_within_benchmark": float((1 + (T.max(1) >= t0[j]).sum()) / (R + 1)), "floor": 1 / (R + 1)}
    return {"pool": which, "label": L.POSTHOC, "families": res}


def main():
    for which in ("orig", "main"):
        cells, itemE, allres, w3 = {}, {"order": {}}, {}, {}
        for D in L.all_data():
            r, E, meth = analyse(D, which)
            allres[f"{D.fam}|{D.bench}"] = r
            itemE[(D.fam, D.bench)] = E; itemE["order"][(D.fam, D.bench)] = meth
            for q in meth:
                cells[(D.fam, D.bench, q)] = r
            w = w3_excess(D) if which == "main" else None
            if w:
                w3[f"{D.fam}|{D.bench}"] = w
            print(which, D.fam, D.bench, "ok", flush=True)
        L.dump(f"core_{which}.json", {"label": L.POSTHOC, "pool": which, "results": allres, "w3": w3})
        L.dump(f"a1_{which}.json", tests(cells, itemE, which))
    # the original family for the MMLU report (6 draws), spelled out
    L.dump("a1_floor_note.json", {"scheme": "analysis/v2_analyze.py sign_flip_p: exact two-sided sign flip of the per-draw mean differences over the draws (all 2^m sign vectors, |mean| >= observed), one test per method and metric; "
                                  "then Holm over the 3 methods within a model (MMLU) or over the 15 W4 cells of a model (commonsense, 10 draws).",
                                  "mmlu": {"draws": 6, "relabelings": 64, "p_floor_raw": 2 / 64, "holm_factor": 3, "p_floor_holm": 3 * 2 / 64},
                                  "commonsense": {"draws": 10, "relabelings": 1024, "p_floor_raw": 2 / 1024, "holm_factor": 15, "p_floor_holm": 15 * 2 / 1024},
                                  "is_12_over_128": "Numerically equal (12 x 1/128 = 0.09375 = 3 x 2/64), but that is not the scheme: there are 2^6 = 64 relabelings (two-sided floor 2/64) and 3 Holm tests, not 12 tests with floor 1/128.",
                                  "mmlu_excess": "The original MMLU report has NO p-value for flips minus noise (LARGER/SMALLER labels come from bootstrap CIs); only the direction metrics have p-values."})


if __name__ == "__main__":
    sys.exit(main())
