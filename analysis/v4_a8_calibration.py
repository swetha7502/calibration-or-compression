"""v4 a8: calibration (POST HOC additions). Smooth ECE (relplot; Blasiok & Nakkiran) with reliability diagrams and bootstrap bands at the default prompt t0; mean smECE over all
draws; Murphy decomposition of the top-label Brier score (15 equal-mass bins); paired per-item multiclass Brier / NLL differences with CIs and MDEs (mean over draws,
from v4_core); debiased equal-mass ECE (existing metric). Scoring: token-mean (commonsense), raw = token-mean (MMLU letters), raw (cloze)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import relplot  # noqa: E402

import v4_lib as L  # noqa: E402
from v4_lib import M  # noqa: E402

COL = {"base": "#222222", "gptq": "#c0392b", "awq": "#2471a3", "bnb4": "#1e8449"}


def murphy(conf, corr, nb=15):
    b = M.equal_mass_bins(conf[None], nb)[0]
    n = len(conf); ybar = corr.mean()
    rel = res = within = 0.0
    for k in range(nb):
        s = b == k
        if s.any():
            w = s.sum() / n; c, y = conf[s].mean(), corr[s].mean()
            rel += w * (c - y) ** 2; res += w * (y - ybar) ** 2
            within += w * (np.var(conf[s]) - 2 * np.mean((conf[s] - c) * (corr[s] - y)))
    return {"reliability": float(rel), "resolution": float(res), "uncertainty": float(ybar * (1 - ybar)), "within_bin": float(within), "brier_top_label": float(((conf - corr) ** 2).mean())}


def main():
    L.FIG.mkdir(parents=True, exist_ok=True)
    out = {"label": L.POSTHOC, "cells": {}}
    core = L.read("core_main.json")["results"]
    for D in L.all_data():
        it = D.items("raw" if D.bench.startswith("mmlu") else "token")
        draws = sorted({d for c in D.sources().values() for d in c})
        d0 = draws[0] if "t0" not in draws else "t0"
        vs = ["base", *D.methods()]
        rng = np.random.default_rng(23)
        fig, axs = plt.subplots(1, len(vs), figsize=(3.2 * len(vs), 3.4), sharey=True)
        boots = [rng.integers(0, D.n, D.n) for _ in range(200)]
        for ax, v in zip(axs, vs):
            x = it[(v, d0)]
            g = relplot.prepare_rel_diagram(x["conf"], x["correct"], num_bootstrap=200)
            ax.fill_between(g["mesh"], g["lower"], g["upper"], color=COL[v], alpha=.2, lw=0); ax.plot(g["mesh"], g["mu"], color=COL[v], lw=1.6); ax.plot([0, 1], [0, 1], color="#999", lw=.8, ls="--")
            ax.set_title(f"{'base' if v == 'base' else L.NAME[v]}  smECE {float(relplot.smECE(x['conf'], x['correct'])):.3f}", fontsize=9); ax.set_xlabel("confidence", fontsize=8); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        axs[0].set_ylabel("accuracy", fontsize=8)
        fig.suptitle(f"{L.NAME[D.fam]}, {L.NAME[D.bench]}, draw {d0}: smooth reliability, 95% bootstrap band (post hoc)", fontsize=9); fig.tight_layout()
        fig.savefig(L.FIG / f"reliability_{D.fam}_{D.bench}.png", dpi=150); plt.close(fig)
        for v in vs:
            c = {"smece_mean_draws": float(np.mean([relplot.smECE(it[(v, d)]["conf"], it[(v, d)]["correct"]) for d in draws])), "smece_t0": float(relplot.smECE(it[(v, d0)]["conf"], it[(v, d0)]["correct"]))}
            mu = [murphy(it[(v, d)]["conf"], it[(v, d)]["correct"]) for d in draws]
            c["murphy"] = {k: float(np.mean([m[k] for m in mu])) for k in mu[0]}
            c["ece_debiased_mean_draws"] = float(np.mean([M.run_metrics(it[(v, d)], np.arange(D.n)[None], 15, [], ("ece_l2db_sqrt",))["ece_l2db_sqrt"][0] for d in draws]))
            if v != "base":
                b, q = it[("base", d0)], it[(v, d0)]
                db = [relplot.smECE(q["conf"][i], q["correct"][i]) - relplot.smECE(b["conf"][i], b["correct"][i]) for i in boots]
                c["d_smece_t0"] = L.summ(c["smece_t0"] - out["cells"][f"{D.fam}|{D.bench}|base"]["smece_t0"], db)
                r = core[f"{D.fam}|{D.bench}"]["methods"][v]
                for m in ("d_brier", "d_nll"):
                    c[m] = {"item": r[m]["item"], "crossed": r[m]["crossed"], "mde_bound_single_draw": r["verdicts"][m]["mde_bound_single_draw"], "mde_design_item": r["verdicts"][m]["mde_design_item"], "mde_design_crossed": r["verdicts"][m]["mde_design_crossed"]}
            out["cells"][f"{D.fam}|{D.bench}|{v}"] = c
        print("a8", D.fam, D.bench, flush=True)
    L.dump("a8_calibration.json", out)


if __name__ == "__main__":
    main()
