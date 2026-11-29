"""v4 direction analysis: drops vs leapfrogs (Nikolić et al., arXiv:2606.19558). POST HOC (requested 2026-11-29, after seeing results).

For a pair of runs A -> B on the same items: drops = correct -> incorrect, leapfrogs = incorrect -> correct,
volume = drops + leapfrogs, f = leapfrogs / volume (0.5 = balanced, < 0.5 = net loss).

Compression pairs: base -> W4 method (and GPTQ-W3 on commonsense, positive control), same draw; f pooled over draws
(sum of leapfrogs / sum of volume), exactly as a7 in analysis/v4_core.py.
Noise pairs: base -> base across draws of the same source (and q -> q). A noise pair has no natural direction, so
  ORIGINAL METHOD (a7): one fixed random orientation per pair (seed 20261119, same pairs and order as v4_core.py), pooled
  over pairs. Reproduces core_main.json a7 exactly (asserted). Its expectation over orientations is exactly 0.5.
  REFERENCE-ORIENTED (new, post hoc): pairs from the first draw of each source (t0 for templates and option order:
  the default template / published option order; f0 MMLU or f1 commonsense for few-shot, an arbitrary choice) to every
  other draw of that source. Shows whether moving away from the default prompt is itself directional.
CIs: paired item bootstrap (B = 10,000, same stream as v4) and crossed items x draws (draws resampled with replacement:
  compression over all unique draws, noise within each source, >= 2 distinct draws per source).
Tests (v4 a1 framework): per-draw units, joint sign flip over draws, Westfall-Young step-down max-T within a family
  (MMLU both models: 6 cells, 11 draws; commonsense both models: 30 cells, 10 draws). Two-sided (as in v4) and one-sided.
  T1: f_comp(d) - 0.5.  T2: f_comp(d) - f_noise(d), f_noise(d) = original-method noise f over the base pairs involving d.
MMLU = letter scoring (raw loglik), main pool (11 draws). Commonsense = token-mean scoring, 10 draws.
"""
import itertools
import json
import sys

import numpy as np

import v4_lib as L

ORI_SEED, XSEED = 20261119, 20261129
BENCH = ("mmlu", *L.CS)


def corr(it, v, d):
    return it[(v, d)]["correct"].astype(bool)


def ratio(num, den):
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def one_sided_maxt(E, sgn):
    """Step-down max-T, one-sided (H1: mean < 0). E: units x cells. -> raw p, adjusted p."""
    m, k = E.shape
    st = lambda X: -X.mean(-2) / np.maximum(X.std(-2, ddof=1) / np.sqrt(m), 1e-12)  # noqa: E731
    T = st(sgn[:, :, None] * E[None]); t0 = st(E[None])[0]; tol = 1e-9 * np.maximum(1, np.abs(t0))
    raw = (T >= t0 - tol).mean(0)
    order = np.argsort(-t0, kind="stable"); adj = np.zeros(k); run = 0.0
    for r, j in enumerate(order):
        run = max(run, float((T[:, order[r:]].max(1) >= t0[j] - tol[j]).mean())); adj[j] = run
    return raw.tolist(), adj.tolist()


def analyse(D):
    srcs = D.sources("main")
    it = D.items("raw" if D.bench == "mmlu" else "token")
    draws = sorted({d for c in srcs.values() for d in c})
    methods = [q for q in (*L.W4, "gptq3") if all(D.has(q, d) for d in draws)]
    prs = [(a, b) for c in srcs.values() for a, b in itertools.combinations(c, 2)]
    orng = np.random.default_rng(ORI_SEED)
    ori = {p: (1 if orng.random() < 0.5 else -1) for p in prs}          # same draws as v4_core.py (one per pair, same order)
    cols, nm = [], {}

    def add(key, x):
        nm[key] = len(cols); cols.append(x.astype(np.float64))

    def addpair(tag, ca, cb):
        add((tag, "drop"), ca & ~cb); add((tag, "leap"), ~ca & cb)
    for v in ("base", *methods):
        for a, b in prs:
            addpair(("noise", v, a, b), corr(it, v, a), corr(it, v, b))
    for q in methods:
        for d in draws:
            addpair(("comp", q, d), corr(it, "base", d), corr(it, q, d))
    X = np.stack(cols, 1)
    P = X.mean(0)[None]
    Mb = L.item_boot(X)
    R = len(Mb)
    col = lambda Mn, tag, k: Mn[:, nm[(tag, k)]]  # noqa: E731
    vol = lambda Mn, tag: col(Mn, tag, "drop") + col(Mn, tag, "leap")  # noqa: E731
    chosen = lambda Mn, v, p: col(Mn, ("noise", v, *p), "leap" if ori[p] > 0 else "drop")  # noqa: E731

    def f_comp(Mn, q, W=None):
        lp = np.stack([col(Mn, ("comp", q, d), "leap") for d in draws], 1); vo = np.stack([vol(Mn, ("comp", q, d)) for d in draws], 1)
        W = np.ones_like(lp) if W is None else W
        return ratio((W * lp).sum(1), (W * vo).sum(1))

    def f_noise(Mn, v, pairs):
        return ratio(np.sum([chosen(Mn, v, p) for p in pairs], 0), np.sum([vol(Mn, ("noise", v, *p)) for p in pairs], 0))

    def f_ref(Mn, v, ss):
        num = np.sum([col(Mn, ("noise", v, srcs[s][0], d), "leap") for s in ss for d in srcs[s][1:]], 0)
        return ratio(num, np.sum([vol(Mn, ("noise", v, srcs[s][0], d)) for s in ss for d in srcs[s][1:]], 0))

    # ---- crossed resampling indices (shared by every cell of this model x benchmark)
    rng = np.random.default_rng(XSEED)
    m = len(draws)
    Wc = np.stack([np.bincount(r, minlength=m) for r in rng.integers(0, m, size=(R, m))]).astype(float)
    ix = {}
    for s, c in srcs.items():
        a = rng.integers(0, len(c), size=(R, len(c))); bad = (a == a[:, :1]).all(1)
        while bad.any():
            a[bad] = rng.integers(0, len(c), size=(int(bad.sum()), len(c))); bad = (a == a[:, :1]).all(1)
        ix[s] = a
    ixr = {s: rng.integers(1, len(c), size=(R, len(c) - 1)) for s, c in srcs.items()}

    def f_noise_x(v):
        num = np.zeros(R); den = np.zeros(R); rr = np.arange(R)
        for s, c in srcs.items():
            k = len(c); CH = np.zeros((R, k, k)); VO = np.zeros((R, k, k))
            for i, j in itertools.combinations(range(k), 2):
                p = (c[i], c[j]); CH[:, i, j] = CH[:, j, i] = chosen(Mb, v, p); VO[:, i, j] = VO[:, j, i] = vol(Mb, ("noise", v, *p))
            for i, j in itertools.combinations(range(k), 2):
                num += CH[rr, ix[s][:, i], ix[s][:, j]]; den += VO[rr, ix[s][:, i], ix[s][:, j]]
        return ratio(num, den)

    def f_ref_x(v):
        num = np.zeros(R); den = np.zeros(R); rr = np.arange(R)
        for s, c in srcs.items():
            LP = np.stack([np.zeros(R)] + [col(Mb, ("noise", v, c[0], d), "leap") for d in c[1:]], 1)
            VO = np.stack([np.zeros(R)] + [vol(Mb, ("noise", v, c[0], d)) for d in c[1:]], 1)
            for j in range(ixr[s].shape[1]):
                num += LP[rr, ixr[s][:, j]]; den += VO[rr, ixr[s][:, j]]
        return ratio(num, den)

    def summ(pt, item, crossed=None):
        out = {"item": L.summ(pt, item)}
        if crossed is not None:
            out["crossed"] = L.summ(pt, crossed)
        return out

    res = {"family": D.fam, "bench": D.bench, "label": L.POSTHOC, "n": int(D.n), "draws": draws, "sources": srcs,
           "orientation_original": {f"{a}-{b}": ori[(a, b)] for a, b in prs}, "noise": {}, "methods": {}}
    fn_x_base = f_noise_x("base"); fr_x_base = f_ref_x("base")
    for v in ("base", *methods):
        nz = {"volume_mean_pair": L.summ(np.mean([vol(P, ("noise", v, *p)) for p in prs]), np.mean([vol(Mb, ("noise", v, *p)) for p in prs], 0)),
              "f_original_pooled": summ(f_noise(P, v, prs)[0], f_noise(Mb, v, prs), fn_x_base if v == "base" else f_noise_x(v)),
              "f_reference_oriented_pooled": summ(f_ref(P, v, list(srcs))[0], f_ref(Mb, v, list(srcs)), fr_x_base if v == "base" else f_ref_x(v)),
              "by_source": {}}
        for s, c in srcs.items():
            sp = list(itertools.combinations(c, 2))
            per = {f"{a}->{b}" if ori[(a, b)] > 0 else f"{b}->{a}": float(f_noise(P, v, [(a, b)])[0]) for a, b in sp}
            nz["by_source"][s] = {"f_original": L.summ(f_noise(P, v, sp)[0], f_noise(Mb, v, sp)), "f_reference_oriented": L.summ(f_ref(P, v, [s])[0], f_ref(Mb, v, [s])),
                                  "f_reference_per_draw": {f"{c[0]}->{d}": float(ratio(P[0, nm[(("noise", v, c[0], d), "leap")]], vol(P, ("noise", v, c[0], d))[0])) for d in c[1:]},
                                  "f_original_per_pair": per, "volume_mean_pair": float(np.mean([vol(P, ("noise", v, *p))[0] for p in sp]))}
        res["noise"][v] = nz
    fnb_P, fnb_B = f_noise(P, "base", prs)[0], f_noise(Mb, "base", prs)
    frb_P, frb_B = f_ref(P, "base", list(srcs))[0], f_ref(Mb, "base", list(srcs))
    for q in methods:
        fc_P, fc_B, fc_X = f_comp(P, q)[0], f_comp(Mb, q), f_comp(Mb, q, Wc)
        r = {"volume": L.summ(np.mean([vol(P, ("comp", q, d))[0] for d in draws]), np.mean([vol(Mb, ("comp", q, d)) for d in draws], 0)),
             "drops_mean": float(np.mean([P[0, nm[(("comp", q, d), "drop")]] for d in draws])), "leaps_mean": float(np.mean([P[0, nm[(("comp", q, d), "leap")]] for d in draws])),
             "f": summ(fc_P, fc_B, fc_X),
             "f_minus_noise_original": summ(fc_P - fnb_P, fc_B - fnb_B, fc_X - fn_x_base),
             "f_minus_noise_reference": summ(fc_P - frb_P, fc_B - frb_B, fc_X - fr_x_base),
             "f_per_draw": {d: float(f_comp(P, q, np.array([[1.0 * (e == d) for e in draws]]))[0]) for d in draws}}
        # per-draw units for the tests
        fnd = {d: float(f_noise(P, "base", [p for p in prs if d in p])[0]) for d in draws}
        r["units_T1"] = [r["f_per_draw"][d] - 0.5 for d in draws]
        r["units_T2"] = [r["f_per_draw"][d] - fnd[d] for d in draws]
        r["f_noise_per_draw"] = fnd
        res["methods"][q] = r
    return res


def tests(cells):
    fams = {"MMLU both models": [k for k in cells if k[1] == "mmlu" and k[2] in L.W4],
            "commonsense both models": [k for k in cells if k[1] in L.CS and k[2] in L.W4],
            "MMLU llama": [k for k in cells if k[1] == "mmlu" and k[0] == "llama" and k[2] in L.W4],
            "MMLU qwen": [k for k in cells if k[1] == "mmlu" and k[0] == "qwen" and k[2] in L.W4],
            "commonsense llama": [k for k in cells if k[1] in L.CS and k[0] == "llama" and k[2] in L.W4],
            "commonsense qwen": [k for k in cells if k[1] in L.CS and k[0] == "qwen" and k[2] in L.W4],
            "GPTQ-W3 commonsense (positive control, separate family)": [k for k in cells if k[2] == "gptq3"]}
    out = {}
    for fn, ks in fams.items():
        if not ks:
            continue
        ds = {tuple(cells[k]["draws"]) for k in ks}
        assert len(ds) == 1, (fn, ds)
        m = len(next(iter(ds))); sgn = L.sign_matrix(m)
        out[fn] = {"draws": list(next(iter(ds))), "n_cells": len(ks), "relabelings": len(sgn), "p_floor_two_sided": 2 / len(sgn), "p_floor_one_sided": 1 / len(sgn), "tests": {}}
        for t in ("T1", "T2"):
            E = np.array([cells[k]["methods"][k[2]][f"units_{t}"] for k in ks]).T
            raw2, adj2, _ = L.maxt(E, sgn)
            raw1, adj1 = one_sided_maxt(E, sgn)
            out[fn]["tests"][t] = {"|".join(k): {"mean_unit": float(E[:, j].mean()), "n_draws_below": int((E[:, j] < 0).sum()), "p_raw_two_sided": raw2[j], "p_maxT_two_sided": adj2[j],
                                                 "p_raw_one_sided": raw1[j], "p_maxT_one_sided": adj1[j]} for j, k in enumerate(ks)}
    return out


def check_against_a7(res):
    core = L.read("core_main.json")["results"]
    n = 0
    for key, r in res.items():
        c = core[key]
        assert abs(c["noise"]["f_oriented_pooled"]["est"] - r["noise"]["base"]["f_original_pooled"]["item"]["est"]) < 1e-9, key
        assert abs(c["noise"]["f_oriented_pooled"]["lo"] - r["noise"]["base"]["f_original_pooled"]["item"]["lo"]) < 1e-9, key
        for q in L.W4:
            if q in r["methods"]:
                a = c["methods"][q]["a7"]
                assert abs(a["f"]["est"] - r["methods"][q]["f"]["item"]["est"]) < 1e-9, (key, q)
                assert abs(a["f"]["hi"] - r["methods"][q]["f"]["item"]["hi"]) < 1e-9, (key, q)
                assert abs(a["f_minus_noise"]["est"] - r["methods"][q]["f_minus_noise_original"]["item"]["est"]) < 1e-9, (key, q)
                n += 1
    return n


def main():
    res, cells = {}, {}
    for fam in L.FAMS:
        for b in BENCH:
            D = L.Data(fam, b)
            r = analyse(D)
            res[f"{fam}|{b}"] = r
            for q in r["methods"]:
                cells[(fam, b, q)] = r
            print(fam, b, "methods", list(r["methods"]), flush=True)
    n = check_against_a7(res)
    print(f"reproduces core_main.json a7 (est, item CI) in {n} cells", flush=True)
    L.dump("direction.json", {"label": L.POSTHOC, "doc": __doc__, "reproduces_a7_cells": n, "results": res, "tests": tests(cells)})


if __name__ == "__main__":
    sys.exit(main())
