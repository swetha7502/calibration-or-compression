"""v4 a3: flips vs base margin (POST HOC). Margin = base log-probability gap between its top two options, same scoring as accuracy (token-mean; MMLU letters:
raw = token-mean; cloze: raw primary). Compression: base draw d -> quantized draw d. Prompt noise: every within-source base pair, both directions.
Standardization (Kitagawa): MMLU flip rate minus commonsense flip rate = composition (different margin distribution) + conditional (different flip rate at the
same margin). Margins of letter scoring and token-mean text scoring are on different scales, so the split is repeated with raw (unnormalized) margins for the commonsense tasks."""
import itertools

import numpy as np

import v4_lib as L
from v4_lib import M

NB = 20


def margins(D, mode):
    it = D.items(mode)
    out = {}
    for k in D.keys:
        if k[0] != "base":
            continue
        lp = it[k]["logp"]; o = np.argsort(-lp, axis=1, kind="stable")[:, :2]
        r = np.arange(len(lp))
        out[k[1]] = (lp[r, o[:, 0]] - lp[r, o[:, 1]], o)
    return out


def obs(D, mode, q=None):
    """Stacked (margin, flip, signed margin of the second run for the first run's top two, item) for compression (q) or prompt noise (q None)."""
    it, mg = D.items(mode), margins(D, mode)
    srcs = D.sources()
    r = np.arange(D.n)
    prs = [(("base", d), (q, d)) for c in srcs.values() for d in c] if q else [(("base", a), ("base", b)) for c in srcs.values() for x, y in itertools.combinations(c, 2) for a, b in ((x, y), (y, x))]
    prs = list(dict.fromkeys(prs))
    m, f, s = [], [], []
    for a, b in prs:
        mm, o = mg[a[1]]
        lp = it[b]["logp"]
        sm = lp[r, o[:, 0]] - lp[r, o[:, 1]]
        m.append(mm); f.append(it[a]["pred"] != it[b]["pred"]); s.append(sm)
    return np.stack(m), np.stack(f), np.stack(s)


def linfit(m, s):
    ok = np.isfinite(m) & np.isfinite(s)
    x, y = m[ok], s[ok]
    c = np.cov(x, y, bias=True); sl = c[0, 1] / c[0, 0]; b = y.mean() - sl * x.mean()
    return {"c": float(sl), "b": float(b), "resid_sd": float(np.std(y - sl * x - b)), "r2": float(c[0, 1] ** 2 / (c[0, 0] * c[1, 1])), "n_obs": int(ok.sum())}


def fitboot(m, s, R=200, seed=5):
    rng = np.random.default_rng(seed); n = m.shape[1]
    f0 = linfit(m, s); cs, bs = [], []
    for _ in range(R):
        i = rng.integers(0, n, n); z = linfit(m[:, i], s[:, i]); cs.append(z["c"]); bs.append(z["b"])
    f0["c_ci"] = [float(np.percentile(cs, p)) for p in (2.5, 97.5)]; f0["b_ci"] = [float(np.percentile(bs, p)) for p in (2.5, 97.5)]
    return f0


def curve(m, f, edges):
    b = np.clip(np.searchsorted(edges, m, side="right") - 1, 0, len(edges) - 2)
    nb = len(edges) - 1
    n = np.bincount(b.ravel(), minlength=nb).astype(float); k = np.bincount(b.ravel(), weights=f.ravel().astype(float), minlength=nb)
    return n, k


def kitagawa(cs, mm, edges):
    """cs: list of (m, f) per commonsense task (equal task weight); mm: (m, f) MMLU. -> decomposition of rate_mmlu - rate_cs."""
    ncs, kcs = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
    for m, f in cs:
        n, k = curve(m, f, edges); w = 1 / n.sum(); ncs += n * w; kcs += k * w
    pcs = ncs / ncs.sum(); rcs = np.where(ncs > 0, kcs / np.maximum(ncs, 1e-12), np.nan)
    n, k = curve(*mm, edges); pm = n / n.sum(); rm = np.where(n > 0, k / np.maximum(n, 1e-12), np.nan)
    ok = np.isfinite(rcs) & np.isfinite(rm)
    Rcs, Rm = float((pcs * np.nan_to_num(rcs)).sum()), float((pm * np.nan_to_num(rm)).sum())
    std = float((pm[ok] * rcs[ok]).sum() / pm[ok].sum())
    comp = float(((pm - pcs)[ok] * (rcs + rm)[ok] / 2).sum()); cond = float(((rm - rcs)[ok] * (pm + pcs)[ok] / 2).sum())
    return {"rate_commonsense": Rcs, "rate_mmlu": Rm, "mmlu_rate_predicted_by_commonsense_curve": std, "diff": Rm - Rcs, "composition": comp, "conditional": cond,
            "composition_share": comp / (Rm - Rcs) if abs(Rm - Rcs) > 1e-9 else None}


def main():
    res = {"label": L.POSTHOC, "curves": {}, "fits": {}, "standardization": {}}
    for fam in L.FAMS:
        store = {}
        for D in (x for x in L.all_data() if x.fam == fam):
            mode = "raw" if D.bench.startswith("mmlu") else "token"
            for q in (None, *D.methods()):
                m, f, s = obs(D, mode, q)
                store[(D.bench, q or "noise")] = (m, f)
                res["fits"][f"{fam}|{D.bench}|{q or 'noise'}"] = fitboot(m, s)
                store[(D.bench, (q or "noise") + "|raw")] = obs(D, "raw", q)[:2] if D.bench in L.CS else (m, f)
                store[(D.bench, (q or "noise") + "|std")] = obs(D, "token", q)[:2] if D.bench == "mmlu_cloze" else (m, f)   # token-mean, for the standardization
            # decile curves per benchmark (deciles of the base margin over all base draws)
            allm = np.concatenate([x[0] for x in margins(D, mode).values()])
            edges = np.quantile(allm, np.linspace(0, 1, 11)); edges[0], edges[-1] = -np.inf, np.inf
            cv = {"decile_mid_margin": [float(np.median(allm[(allm >= lo) & (allm < hi)])) if ((allm >= lo) & (allm < hi)).any() else None for lo, hi in zip(edges[:-1], edges[1:])]}
            rng = np.random.default_rng(9)
            for q in ("noise", *D.methods()):
                m, f = store[(D.bench, q)]
                n, k = curve(m, f, edges)
                reps = []
                for _ in range(200):
                    i = rng.integers(0, D.n, D.n); n1, k1 = curve(m[:, i], f[:, i], edges); reps.append(k1 / np.maximum(n1, 1))
                lo, hi = np.percentile(reps, [2.5, 97.5], axis=0)
                cv[q] = {"flip": (k / np.maximum(n, 1)).tolist(), "lo": lo.tolist(), "hi": hi.tolist(), "n": n.tolist(), "overall": float(f.mean())}
            res["curves"][f"{fam}|{D.bench}"] = cv
        st = {}
        for kind in ("noise", *L.W4):
            for label, tasks in (("all five commonsense", L.CS), ("4-option only (ARC-E, OBQA, HellaSwag)", ("arc_easy", "openbookqa", "hellaswag"))):
                for sc, suf in (("token", "|std"), ("raw", "|raw")):
                    for tgt in ("mmlu", "mmlu_cloze"):
                        if (tgt, kind + suf) not in store:
                            continue
                        mm = store[(tgt, kind + suf)]
                        cs = [store[(t, kind + suf)] for t in tasks]
                        pool = np.concatenate([x[0].ravel() for x in cs] + [mm[0].ravel()])
                        edges = np.quantile(pool[np.isfinite(pool)], np.linspace(0, 1, NB + 1)); edges[0], edges[-1] = -np.inf, np.inf
                        z = kitagawa(cs, mm, edges)
                        rng = np.random.default_rng(13); sh, pr = [], []
                        for _ in range(200):
                            cb = [(x[:, i], y[:, i]) for (x, y) in cs for i in [rng.integers(0, x.shape[1], x.shape[1])]]
                            i = rng.integers(0, mm[0].shape[1], mm[0].shape[1])
                            b = kitagawa(cb, (mm[0][:, i], mm[1][:, i]), edges); sh.append([b["composition"], b["conditional"]]); pr.append(b["mmlu_rate_predicted_by_commonsense_curve"])
                        z["composition_ci"], z["conditional_ci"] = np.percentile(np.array(sh)[:, 0], [2.5, 97.5]).tolist(), np.percentile(np.array(sh)[:, 1], [2.5, 97.5]).tolist()
                        st[f"{tgt}|{kind}|{label}|{sc} margins"] = z
        res["standardization"][fam] = st
        print("a3", fam, "ok", flush=True)
    L.dump("a3_margin.json", res)


if __name__ == "__main__":
    main()
