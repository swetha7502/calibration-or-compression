"""EXPLORATORY, POST HOC (amendment 1, section 6): Welch-Satterthwaite degrees of freedom for the seed-mean dECE.

    python src/explore_welch.py UNITS_qwen.json UNITS_llama.json --out DIR

Added after the (superseded) Qwen h3gauss results were seen. Not part of the confirmatory analysis: it does not change
any registered estimate, test or decision, and no REAL / EQUIVALENT classification is derived from it.

For each GPTQ / AWQ unit (seed-mean over k seeds) and scoring mode, from the registered units file:
    SE^2 = v_b + v_s  (unchanged)   v_b = se_boot^2 (item bootstrap of the seed mean, df treated as infinite)
                                    v_s = sd_between_seeds^2 / k
    nu   = (v_b + v_s)^2 / (v_s^2 / (k - 1)) = (k - 1) (1 + v_b / v_s)^2      (v_s = 0 -> nu = inf, normal)
    95% CI = est +- t_{0.975, nu} SE;  p = 2 t_nu.sf(|est| / SE);  TOST p vs +-0.01 (ECE SESOI), unadjusted.
Reported side by side with the registered t(k - 1) interval and p. bnb4 (single run) has no between-seed variance:
not applicable.
"""

import argparse
import json
import math
from pathlib import Path

from scipy import stats

SESOI_ECE = 0.01
METRIC = "ece_em"


def ws(u):
    k, est, se = u["k_seeds"], u["est"], u["se"]
    v_b, v_s = u["se_boot"] ** 2, u["sd_between_seeds"] ** 2 / k
    nu = math.inf if v_s == 0 else (k - 1) * (1 + v_b / v_s) ** 2
    t = stats.t(nu) if math.isfinite(nu) else stats.norm()
    q = t.ppf(0.975)
    return {"nu": nu, "v_b": v_b, "v_s": v_s, "share_item_var": v_b / (v_b + v_s) if v_b + v_s > 0 else None,
            "ci95": [est - q * se, est + q * se], "p": float(2 * t.sf(abs(est) / se)) if se > 0 else float(est == 0),
            "p_tost": float(max(t.sf((est + SESOI_ECE) / se), t.cdf((est - SESOI_ECE) / se))) if se > 0 else None}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("units", nargs="+")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rows = []
    for f in a.units:
        U = json.loads(Path(f).read_text())
        for task, T in U["tasks"].items():
            for mode, R in T["modes"].items():
                for meth, units in R.get("units", {}).items():
                    u = units.get(METRIC) if isinstance(units, dict) else None
                    if not u or u.get("k_seeds", 1) < 2:
                        continue
                    rows.append({"family": U["family"], "task": task, "mode": mode, "method": meth,
                                 "est": u["est"], "k": u["k_seeds"], "se": u["se"],
                                 "registered": {"df": u["df"], "ci95": u["ci95"], "p": u["p"], "p_tost": u.get("p_tost")},
                                 "welch_satterthwaite": ws(u)})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "welch_satterthwaite.json").write_text(json.dumps(rows, indent=1, default=str))
    f4 = lambda x: f"{x:+.4f}"  # noqa: E731
    lines = ["# EXPLORATORY, POST HOC -- Welch-Satterthwaite df for the seed-mean dECE (amendment 1, section 6)", "",
             "Not confirmatory: added after the superseded Qwen h3gauss results were seen. The registered analysis "
             "(t(k-1)) and its decisions are in prereg_decision/ and are unchanged. Unadjusted p-values; no classification.",
             "", "| model | task | mode | method | dECE | k | registered t(k-1): 95% CI, p | W-S: nu, 95% CI, p | "
             "TOST p (reg / W-S) | item share of SE^2 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        g, w = r["registered"], r["welch_satterthwaite"]
        nu = "inf" if not math.isfinite(w["nu"]) else f"{w['nu']:.1f}"
        tost = f"{g['p_tost']:.3g} / {w['p_tost']:.3g}" if g["p_tost"] is not None and w["p_tost"] is not None else "n/a"
        lines.append(f"| {r['family']} | {r['task']} | {r['mode']} | {r['method']} | {f4(r['est'])} | {r['k']} | "
                     f"t({g['df']}): [{f4(g['ci95'][0])}, {f4(g['ci95'][1])}], p={g['p']:.3g} | "
                     f"nu={nu}: [{f4(w['ci95'][0])}, {f4(w['ci95'][1])}], p={w['p']:.3g} | {tost} | "
                     f"{w['share_item_var']:.2f} |")
    (out / "welch_satterthwaite.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out}/welch_satterthwaite.{{md,json}} ({len(rows)} units)")


if __name__ == "__main__":
    main()
