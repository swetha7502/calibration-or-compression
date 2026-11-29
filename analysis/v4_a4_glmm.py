"""v4 a4: Bayesian crossed GLMM (bambi / numpyro): flip ~ ctype + (1|item) + (1|drawpair), binomial logit, half-normal(1) priors on the random-effect SDs. POST HOC.
One model per benchmark x model x method. Rows: every (item, draw) compression comparison and every (item, within-source base draw pair) noise comparison, on a fixed
seeded item subsample. drawpair = the compression draw or the noise pair. Marginal difference in pp = flip probability (compression - noise) averaged over both random effects,
i.e. for a new item and a new prompt ("over prompts"). Results are cached per cell and data signature; resumable.
    v4_a4_glmm.py [--items 3000] [--only mmlu,mmlu_cloze] [--draws 600] [--tune 600]"""
import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")
import argparse  # noqa: E402
import hashlib  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import bambi as bmb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import v4_lib as L  # noqa: E402


def frame(D, q, n_items):
    it = D.items("raw" if D.bench.startswith("mmlu") else "token")
    srcs = D.sources()
    rng = np.random.default_rng(20261124)
    sel = np.sort(rng.choice(D.n, min(n_items, D.n), replace=False))
    draws = sorted({d for c in srcs.values() for d in c})
    prs = list(dict.fromkeys((a, b) for c in srcs.values() for a, b in itertools.combinations(c, 2)))
    rows = [(sel, np.full(len(sel), 1), np.full(len(sel), d, object), (it[("base", d)]["pred"] != it[(q, d)]["pred"])[sel]) for d in draws]
    rows += [(sel, np.zeros(len(sel), int), np.full(len(sel), f"{a}-{b}", object), (it[("base", a)]["pred"] != it[("base", b)]["pred"])[sel]) for a, b in prs]
    df = pd.DataFrame({"item": np.concatenate([r[0] for r in rows]).astype(str), "ctype": np.concatenate([r[1] for r in rows]).astype(float),
                       "drawpair": np.concatenate([r[2] for r in rows]).astype(str), "flip": np.concatenate([r[3] for r in rows]).astype(int)})
    return df, len(sel), draws, prs


def fit(df, tune, draws):
    # binomial rows; items with no flip at all are kept (they inform the item SD)
    pri = {"1|item": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=1)), "1|drawpair": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=1))}
    m = bmb.Model("flip ~ ctype + (1|item) + (1|drawpair)", df, family="bernoulli", priors=pri, noncentered=True)
    idata = m.fit(draws=draws, tune=tune, chains=4, inference_method="numpyro", random_seed=1, target_accept=0.9, progressbar=False)
    return idata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=int, default=3000); ap.add_argument("--cs_items", type=int, default=3000); ap.add_argument("--only", default=None)
    ap.add_argument("--draws", type=int, default=1000); ap.add_argument("--tune", type=int, default=1000)
    a = ap.parse_args()
    import arviz as az
    f = L.OUTJ / "a4_glmm.json"
    for D in sorted(L.all_data(), key=lambda d: not d.bench.startswith("mmlu")):
        if a.only and D.bench not in a.only.split(","):
            continue
        for q in D.methods():
            df, n, draws, prs = frame(D, q, a.items if D.bench.startswith("mmlu") else a.cs_items)
            sig = hashlib.sha1((df.to_csv(index=False) + f"{a.draws}{a.tune}").encode()).hexdigest()
            res = json.loads(f.read_text()) if f.exists() else {"label": L.POSTHOC, "cells": {}}
            key = f"{D.fam}|{D.bench}|{q}"
            if res["cells"].get(key, {}).get("sig") == sig:
                continue
            t = time.time()
            idata = fit(df, a.tune, a.draws)
            po = idata.posterior
            b0, b1 = po["Intercept"].values.ravel(), po["ctype"].values.ravel()
            s1, s2 = po["1|item_sigma"].values.ravel(), po["1|drawpair_sigma"].values.ravel()
            x, w = np.polynomial.hermite_e.hermegauss(40); w = w / w.sum()
            sd = np.sqrt(s1 ** 2 + s2 ** 2)[:, None]
            sig_ = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
            # bambi centers predictors only for the intercept; b0 is the uncentred intercept in the posterior
            p0, p1 = (sig_(b0[:, None] + sd * x) * w).sum(1), (sig_((b0 + b1)[:, None] + sd * x) * w).sum(1)
            rh = az.rhat(idata, var_names=["Intercept", "ctype", "1|item_sigma", "1|drawpair_sigma"])
            es = az.ess(idata, var_names=["Intercept", "ctype", "1|item_sigma", "1|drawpair_sigma"])
            q_ = lambda v: {"est": float(np.mean(v)), "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))}  # noqa: E731
            res = json.loads(f.read_text()) if f.exists() else {"label": L.POSTHOC, "cells": {}}
            res["cells"][key] = {"sig": sig, "n_items": n, "n_rows": len(df), "n_draws": len(draws), "n_pairs": len(prs), "log_odds_ctype": q_(b1), "diff_pp_marginal": q_(100 * (p1 - p0)),
                                 "p_comp": q_(p1), "p_noise": q_(p0), "raw_comp": float(df[df.ctype == 1].flip.mean()), "raw_noise": float(df[df.ctype == 0].flip.mean()),
                                 "sd_item": q_(s1), "sd_drawpair": q_(s2), "rhat_max": float(max(float(rh[v].max()) for v in rh.data_vars)), "ess_min": float(min(float(es[v].min()) for v in es.data_vars)),
                                 "divergences": int(idata.sample_stats["diverging"].values.sum()) if "diverging" in idata.sample_stats else None, "seconds": round(time.time() - t), "chains": 4, "draws": a.draws, "tune": a.tune}
            L.OUTJ.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(res, indent=1))
            print(key, {k: res["cells"][key][k] for k in ("log_odds_ctype", "diff_pp_marginal", "raw_comp", "raw_noise", "rhat_max", "ess_min", "divergences", "seconds")}, flush=True)


if __name__ == "__main__":
    main()
