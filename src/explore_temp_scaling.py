"""Post-hoc calibration correction (formerly "arm T"; amendment 2, EXPLORATORY, post hoc, no new GPU runs): temperature scaling
of the registered MCQ outputs.

    python src/explore_temp_scaling.py --family qwen --base_root R --base_label L --eval_root E --prefix P \\
        [--base_attns sdpa] [--tasks ...] [--seeds 0,1,2,3,4] [--B 2000] --out DIR

Runs = exactly the registered run set of one model (src/prereg_analysis.load_task: same layout, FAILED_OOM /
FAILED_CONFIG exclusions and joint non-finite item drop; that module is imported, not modified).
Per run (model x task x config): the option scores are the UNNORMALIZED (summed) logliks from the --log_samples
outputs; temperature scaling p_T = softmax(loglik / T) with ONE T per run, fitted by minimizing mean NLL of the
target over T in [0.05, 20] (bounded 1-D search on log T). 2-fold cross-fitting over items: a seeded split
(numpy default_rng(SPLIT_SEED + task index), the same split for every run of a task, so comparisons stay paired);
each item is scaled with the T fitted on the other fold.
Reported before / after scaling: ECE (15 equal-mass bins, L1), debiased L2 calibration error (Kumar et al.,
sqrt), Brier, NLL; the fitted T per fold; and quantization dECE = ECE(quant) - ECE(base) at the matched cell
(per seed and the seed mean, paired item bootstrap 95% CI with the cross-fitted temperatures held fixed).
Accuracy and flips are unchanged by construction (T > 0 preserves every argmax): asserted per run and per pair.
"""

import argparse
import json
import math
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402

SPLIT_SEED = 20261022
T_BOUNDS = (0.05, 20.0)
METRICS = ("acc", "ece_em", "ece_l2db_sqrt", "brier", "nll")


def nll_at(lls, mask, target, T):
    logp = M.option_logprobs(lls / T, mask)
    return float(-logp[np.arange(len(target)), target].mean())


def fit_temperature(lls, mask, target):
    res = minimize_scalar(lambda lt: nll_at(lls, mask, target, math.exp(lt)),
                          bounds=(math.log(T_BOUNDS[0]), math.log(T_BOUNDS[1])), method="bounded",
                          options={"xatol": 1e-6})
    return math.exp(res.x)


def folds_for(n, task_index):
    rng = np.random.default_rng(SPLIT_SEED + task_index)
    f = np.zeros(n, dtype=int)
    f[rng.permutation(n)[: n // 2]] = 1
    return f


def cross_fit(run, folds):
    """-> (scaled run with lls / T_out-of-fold per item, [T fitted on fold 0, T fitted on fold 1])."""
    Ts = [fit_temperature(run["lls"][folds == k], run["mask"][folds == k], run["target"][folds == k]) for k in (0, 1)]
    t_item = np.where(folds == 0, Ts[1], Ts[0])          # item in fold 0 is scaled with the T fitted on fold 1
    scaled = dict(run)
    scaled["lls"] = np.where(run["mask"], run["lls"] / t_item[:, None], run["lls"])
    return scaled, Ts


def point(it, n_bins=15):
    return {k: float(v[0]) for k, v in M.run_metrics(it, np.arange(len(it["target"]))[None], n_bins,
                                                     None, METRICS).items()}


def check_invariance(before, after, name):
    if not np.array_equal(before["pred"], after["pred"]):
        raise AssertionError(f"{name}: temperature scaling changed a prediction (must be impossible for T > 0)")


def delta_boot(items_b, items_q, idx_chunks):
    """Bootstrap replicates of mean_s ECE(q_s) - ECE(base) for one list of quantized runs (same idx for all)."""
    reps = []
    for idx in idx_chunks:
        eb = M.run_metrics(items_b, idx, 15, None, ("ece_em",))["ece_em"]
        reps.append(np.mean([M.run_metrics(it, idx, 15, None, ("ece_em",))["ece_em"] - eb for it in items_q], axis=0))
    return np.concatenate(reps)


def main():
    from prereg_analysis import grid_for, load_task, primary_bs  # registered module: imported, not modified
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("family", "base_root", "base_label", "eval_root", "prefix", "out"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--base_attns", default="sdpa")
    p.add_argument("--tasks", default="arc_easy,boolq,piqa,openbookqa,hellaswag")
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--B", type=int, default=2000)
    a = p.parse_args()
    lt = Namespace(base_root=a.base_root, base_label=a.base_label, base_attns=a.base_attns.split(","),
                   eval_root=a.eval_root, prefix=a.prefix, seeds=[int(x) for x in a.seeds.split(",")])
    report = {"family": a.family, "split_seed": SPLIT_SEED, "T_bounds": T_BOUNDS, "tasks": {}}
    lines = [f"# Post-hoc calibration correction (EXPLORATORY, post hoc, amendment 2; formerly arm T) -- temperature scaling, {a.family}", "",
             "Unnormalized (summed) option logliks; one T per run, 2-fold cross-fitted. Accuracy and flips unchanged "
             "(asserted). dECE = ECE(quant) - ECE(base) at the matched cell; paired item bootstrap 95% CI, T held fixed.", ""]
    for ti, task in enumerate(a.tasks.split(",")):
        data, status, groups, primary, base_primary, dropped, _ = load_task(lt, task)
        n = len(next(iter(data.values()))["target"])
        folds = folds_for(n, ti)
        runs, rows = {}, []
        for name, run in data.items():
            before = M.per_item(run, "raw")
            scaled, Ts = cross_fit(run, folds)
            after = M.per_item(scaled, "raw")
            check_invariance(before, after, f"{task}/{name}")
            mb, ma = point(before), point(after)
            assert mb["acc"] == ma["acc"], f"{task}/{name}: accuracy changed"
            runs[name] = (before, after)
            rows.append({"run": name, "T_fold0": Ts[0], "T_fold1": Ts[1], "before": mb, "after": ma})
        for x in runs:   # flips between any two runs are unchanged (implied by identical predictions; asserted)
            for y in runs:
                if x < y:
                    fb = int((runs[x][0]["pred"] != runs[y][0]["pred"]).sum())
                    fa = int((runs[x][1]["pred"] != runs[y][1]["pred"]).sum())
                    assert fb == fa, f"{task}: flips {x} vs {y} changed ({fb} -> {fa})"
        rng = np.random.default_rng(0)
        idx_chunks = [rng.integers(0, n, size=(min(500, a.B - s), n)) for s in range(0, a.B, 500)]
        deltas = []
        pb = primary_bs(task)
        for meth in ("gptq", "awq", "bnb4"):
            q = [primary[meth][s] for s in sorted(primary[meth])]
            if base_primary not in runs or not q:
                continue
            for phase, k in (("before", 0), ("after", 1)):
                reps = delta_boot(runs[base_primary][k], [runs[x][k] for x in q], idx_chunks)
                per_seed = [point(runs[x][k])["ece_em"] - point(runs[base_primary][k])["ece_em"] for x in q]
                deltas.append({"method": meth, "cell": f"bs{pb}", "phase": phase, "k_seeds": len(q),
                               "dECE_seed_mean": float(np.mean(per_seed)), "dECE_per_seed": per_seed,
                               "ci95": np.percentile(reps, [2.5, 97.5]).tolist()})
        report["tasks"][task] = {"n_items": n, "dropped_nonfinite": len(dropped),
                                 "excluded": {k: v for k, v in status.items() if v != "OK"}, "runs": rows, "dECE": deltas}
        lines += [f"## {task} (n={n})", "", "| run | T (fold 0 / fold 1) | ECE before -> after | debiased L2 | Brier | NLL | acc |",
                  "|---|---|---|---|---|---|---|"]
        for r in rows:
            b, f = r["before"], r["after"]
            lines.append(f"| {r['run']} | {r['T_fold0']:.3f} / {r['T_fold1']:.3f} | {b['ece_em']:.4f} -> {f['ece_em']:.4f} | "
                         f"{b['ece_l2db_sqrt']:.4f} -> {f['ece_l2db_sqrt']:.4f} | {b['brier']:.4f} -> {f['brier']:.4f} | "
                         f"{b['nll']:.4f} -> {f['nll']:.4f} | {b['acc']:.4f} (unchanged) |")
        lines += ["", "| method | cell | seeds | dECE before [95% CI] | dECE after scaling [95% CI] | CI excludes 0 (before / after) |",
                  "|---|---|---|---|---|---|"]
        for meth in ("gptq", "awq", "bnb4"):
            d = {x["phase"]: x for x in deltas if x["method"] == meth}
            if len(d) == 2:
                ex = lambda c: "yes" if c[0] > 0 or c[1] < 0 else "no"  # noqa: E731
                lines.append(f"| {meth} | {d['before']['cell']} | {d['before']['k_seeds']} | {d['before']['dECE_seed_mean']:+.4f} "
                             f"[{d['before']['ci95'][0]:+.4f}, {d['before']['ci95'][1]:+.4f}] | {d['after']['dECE_seed_mean']:+.4f} "
                             f"[{d['after']['ci95'][0]:+.4f}, {d['after']['ci95'][1]:+.4f}] | {ex(d['before']['ci95'])} / {ex(d['after']['ci95'])} |")
        lines.append("")
        print(f"{a.family} {task}: {len(rows)} runs scaled, invariance asserted", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"posthoc_calibration_correction_{a.family}.json").write_text(json.dumps(report, indent=1, default=float))
    (out / f"posthoc_calibration_correction_{a.family}.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out}/posthoc_calibration_correction_{a.family}.{{md,json}}")


if __name__ == "__main__":
    main()
