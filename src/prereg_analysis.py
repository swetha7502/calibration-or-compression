"""Pre-registered analysis (docs/preregistration.md): units, noise floors, tests, Holm/BH, decision tables.

Two steps (the heavy one per model family, the multiplicity step across both families):

    python src/prereg_analysis.py units --family qwen --base_root R --base_label L --eval_root E --prefix P \\
        [--base_attns sdpa,eager] [--tasks ...] [--seeds 0,1,2,3,4] [--B 10000] --out units_qwen.json
    python src/prereg_analysis.py decide units_qwen.json units_llama.json --out DIR

Run-dir conventions (as written by scripts/eval_quant_{qwen,llama}.sh and the base grids):
    base   {base_root}/{task}/{base_label}/fp/bs{B}_fp16_{attn}/run1
    gptq   {eval_root}/{task}/{prefix}-gptq_s{s}/prequant_triton/bs{B}_fp16_sdpa/run1
    awq    {eval_root}/{task}/{prefix}-awq_s{s}/prequant/bs{B}_fp16_sdpa/run1
    bnb4   {eval_root}/{task}/{base_label}/bnb4/bs{B}_fp16_sdpa/run1
Primary cell: bs16 sdpa (boolq bs4). Batch grid {32,16,4,1} (boolq {4,1}).

Per family x task x scoring mode (token = primary, raw = secondary):
  floors   for each metric: 95th percentile (linear) of |X(c1) - X(c2)| over all pairs of configs of the SAME
           model variant (base: batch x attention; gptq_s0, awq_s0, bnb4: batch), pooled. For AllFlips / KL
           the pair value is the AllFlips rate / mean KL(c1 || c2) between the two configs. Point estimates.
  units    method in {gptq, awq, bnb4}: delta of every metric (quant - base, primary cell, paired items), AllFlips
           rate (+ drops n10 / leapfrogs n01), mean KL(base || quant), per-seed values and exact McNemar per seed.
           gptq/awq: effect = mean over the k available seeds; SE^2 = Var_boot(seed-mean) + s^2_between-seed / k;
           CI / p from Student t with k - 1 df (k = 5 -> 4 df). bnb4 (single run): item bootstrap only, with
           p = (count + 1) / (B + 1) for one-sided tail counts (two-sided = 2 x min, capped at 1).
           Tests: two-sided H0 delta = 0; TOST vs +-SESOI (p_tost = max of the two one-sided p); flips / KL:
           one-sided H0 rate <= floor. Accuracy for bnb4: exact McNemar.
  H4       per method in {gptq, awq}: over all seed pairs (i<j) at the primary cell, the mean AllFlips rate and
           mean |ECE_i - ECE_j| (item bootstrap; seeds fixed): H4.1 flips > AllFlips floor, H4.2 |dECE| > ECE floor
           (one-sided), H4.3 D = mean |dECE|_seed-pairs - |seed-mean dECE_gptq - seed-mean dECE_awq| != 0 (two-sided).
One joint item resample per bootstrap replicate is applied to every run of the task (pairing preserved).
decide: Holm per primary family (H1 AllFlips, H2 dECE, H3 TOST dECE; 30 units each = 2 models x 3 methods x
5 tasks), Holm per H4 family (H4.1 flips vs floor, H4.2 dECE vs floor, H4.3 dECE vs method difference; 20 units
each = 2 models x 2 methods x 5 tasks), BH-FDR q=0.05 per secondary metric family (30 units each).
Display: CIs of rates (AllFlips, KL) are shown truncated at 0 in the tables (decision.json keeps the raw CI).
Classification per the pre-registration: REAL / EQUIVALENT / INCONCLUSIVE (H4: ABOVE_FLOOR / RECIPE>METHOD ...).
"""

import argparse
import json
import math
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402

TASKS = ("arc_easy", "boolq", "piqa", "openbookqa", "hellaswag")
GRID = (32, 16, 4, 1)
CALIB_METRICS = ("ece_em", "ece_l2db_sqrt", "brier", "nll", "ace", "acc")   # deltas (two-sided)
RATE_METRICS = ("allflips", "kl")                                           # vs floor (one-sided)
MODES = ("token", "raw")
SESOI_ECE = 0.01
SESOI_FLIPS_ABOVE_FLOOR = 0.01
ALPHA = 0.05
Z_MDE = stats.norm.ppf(0.975) + stats.norm.ppf(0.8)
RHO_D = 0.05


def primary_bs(task):
    return 4 if task == "boolq" else 16


def grid_for(task):
    return tuple(b for b in GRID if not (task == "boolq" and b > 4))


def sesoi_acc(n_items):
    mde = Z_MDE * math.sqrt(RHO_D / n_items)
    return max(mde, 0.01), mde


# ------------------------------------------------------------------ layout / loading

def layout(a, task):
    """-> {run_name: dir}, floor groups {variant: [run_name...]}, primary {method: {seed: run_name}}, base name."""
    runs, groups, primary = {}, {"base": []}, {"gptq": {}, "awq": {}, "bnb4": {}}
    pb = primary_bs(task)
    for attn in a.base_attns:
        for b in grid_for(task):
            n = f"base_bs{b}_{attn}"
            runs[n] = Path(a.base_root) / task / a.base_label / "fp" / f"bs{b}_fp16_{attn}" / "run1"
            groups["base"].append(n)
    base_primary = f"base_bs{pb}_sdpa"
    paths = {"gptq": lambda s, b: Path(a.eval_root) / task / f"{a.prefix}-gptq_s{s}" / "prequant_triton" / f"bs{b}_fp16_sdpa" / "run1",
             "awq": lambda s, b: Path(a.eval_root) / task / f"{a.prefix}-awq_s{s}" / "prequant" / f"bs{b}_fp16_sdpa" / "run1",
             "bnb4": lambda s, b: Path(a.eval_root) / task / a.base_label / "bnb4" / f"bs{b}_fp16_sdpa" / "run1"}
    for meth in ("gptq", "awq", "bnb4"):
        seeds = a.seeds if meth != "bnb4" else [0]
        groups[f"{meth}_s0"] = []
        for s in seeds:
            n = f"{meth}_s{s}_bs{pb}"
            runs[n] = paths[meth](s, pb)
            primary[meth][s] = n
        for b in grid_for(task):
            n = f"{meth}_s0_bs{b}"
            runs[n] = paths[meth](0, b)
            groups[f"{meth}_s0"].append(n)
    return runs, groups, primary, base_primary


def load_task(a, task):
    runs, groups, primary, base_primary = layout(a, task)
    status, loaded = {}, {}
    for n, d in runs.items():
        if (d / "FAILED_OOM.json").exists():
            status[n] = "FAILED_OOM"
        elif not (d / "metadata.json").exists():
            status[n] = "MISSING"
        else:
            loaded[n] = M.load_run(d, task, with_tokens=True)
    names = list(loaded)
    ok, failed = M.split_failed([loaded[n] for n in names])
    for k, bad, tot in failed:
        status[names[k]] = f"FAILED_CONFIG ({bad}/{tot} non-finite)"
    keep = [names[k] for k in ok]
    aligned, dropped = M.align([loaded[n] for n in keep]) if keep else ([], [])
    data = dict(zip(keep, aligned))
    for n in keep:
        status[n] = "OK"
    groups = {g: [n for n in ns if n in data] for g, ns in groups.items()}
    primary = {m: {s: n for s, n in d.items() if n in data} for m, d in primary.items()}
    return data, status, groups, primary, base_primary, dropped, {n: str(d) for n, d in runs.items()}


# ------------------------------------------------------------------ inference helpers

def boot_p_two(reps, null=0.0):
    B = len(reps)
    lo, hi = (np.sum(reps <= null) + 1) / (B + 1), (np.sum(reps >= null) + 1) / (B + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def boot_p_greater(reps, null):
    """one-sided H0: stat <= null."""
    return float((np.sum(reps <= null) + 1) / (len(reps) + 1))


def infer(per_seed, reps, floor=None, sesoi=None, rate=False):
    """Inference for one unit. per_seed: point values per seed (len k); reps: bootstrap replicates of the seed mean
    (or of the single-run statistic when k == 1). rate=True: one-sided test vs floor instead of two-sided vs 0."""
    per_seed = np.asarray(per_seed, float)
    k, est = len(per_seed), float(np.mean(per_seed))
    out = {"est": est, "k_seeds": k, "per_seed": per_seed.tolist()}
    if k >= 2:
        var_boot, var_seed = float(np.var(reps, ddof=1)), float(np.var(per_seed, ddof=1))
        se, df = math.sqrt(var_boot + var_seed / k), k - 1
        t = stats.t(df)
        out |= {"method": f"seed-mean, SE^2 = Var_boot + s^2/k, t({df})", "se": se, "se_boot": math.sqrt(var_boot),
                "sd_between_seeds": math.sqrt(var_seed), "df": df,
                "ci95": [est - t.ppf(0.975) * se, est + t.ppf(0.975) * se],
                "ci90": [est - t.ppf(0.95) * se, est + t.ppf(0.95) * se]}
        if rate:
            out["p"] = float(t.sf((est - floor) / se)) if se > 0 else float(est <= floor)
        else:
            out["p"] = float(2 * t.sf(abs(est) / se)) if se > 0 else float(est == 0)
            if sesoi is not None:
                out["p_tost"] = float(max(t.sf((est + sesoi) / se), t.cdf((est - sesoi) / se))) if se > 0 \
                    else float(not -sesoi < est < sesoi)
    else:
        out |= {"method": "single run, item bootstrap (percentile)",
                "ci95": np.percentile(reps, [2.5, 97.5]).tolist(), "ci90": np.percentile(reps, [5, 95]).tolist()}
        if rate:
            out["p"] = boot_p_greater(reps, floor)
        else:
            out["p"] = boot_p_two(reps, 0.0)
            if sesoi is not None:
                B = len(reps)
                out["p_tost"] = float(max((np.sum(reps <= -sesoi) + 1) / (B + 1), (np.sum(reps >= sesoi) + 1) / (B + 1)))
    if floor is not None:
        out["floor"] = floor
    return out


def holm(p):
    return M.holm(list(p))


def bh(p):
    p = np.asarray(p, float)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    q = np.empty(m)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        prev = min(prev, p[i] * m / (rank + 1))
        q[i] = prev
    return q.tolist()


# ------------------------------------------------------------------ units (one family)

def floors_for(items, groups):
    """95th percentile of within-variant between-config |dX| (and AllFlips / KL rates), pooled over variants."""
    pooled = {m: [] for m in (*M.RUN_METRICS, *RATE_METRICS)}
    pts = {n: {k: float(v[0]) for k, v in M.run_metrics(it, np.arange(len(it["target"]))[None]).items()}
           for n, it in items.items()}
    for g, names in groups.items():
        for x, y in combinations(names, 2):
            for m in M.RUN_METRICS:
                pooled[m].append(abs(pts[x][m] - pts[y][m]))
            pit = M.pair_items(items[x], items[y])
            pooled["allflips"].append(float(pit["allflips"].mean()))
            pooled["kl"].append(float(pit["kl"].mean()))
    return ({m: (float(np.percentile(v, 95)) if v else None) for m, v in pooled.items()},
            {m: len(v) for m, v in pooled.items()}, pts)


def task_units(a, task, data, groups, primary, base_primary, mode):
    items = {n: M.per_item(r, mode) for n, r in data.items()}
    floors, n_pairs, pts = floors_for(items, groups)
    if base_primary not in items:
        return {"error": f"base primary cell {base_primary} unavailable", "floors": floors}
    n = len(items[base_primary]["target"])
    classes = M.ace_classes(items[base_primary]["mask"], 15)
    qruns = {m: {s: items[nm] for s, nm in d.items()} for m, d in primary.items()}
    base = items[base_primary]
    pits = {m: {s: M.pair_items(base, it) for s, it in d.items()} for m, d in qruns.items()}
    seedpairs = {m: {(i, j): M.pair_items(d[i], d[j]) for i, j in combinations(sorted(d), 2)}
                 for m, d in qruns.items() if m != "bnb4"}

    reps = {m: {k: [] for k in (*CALIB_METRICS, *RATE_METRICS)} for m in qruns}
    h4reps = {m: {"flips": [], "dece": []} for m in seedpairs}
    h4reps["D"] = []
    rng = np.random.default_rng(a.seed)
    for start in range(0, a.B, a.chunk):
        idx = rng.integers(0, n, size=(min(a.chunk, a.B - start), n))
        bm = M.run_metrics(base, idx, 15, classes, CALIB_METRICS)
        qm = {m: {s: M.run_metrics(it, idx, 15, classes, CALIB_METRICS) for s, it in d.items()} for m, d in qruns.items()}
        seed_mean_dece = {}
        for m, d in qm.items():
            if not d:
                continue
            for k in CALIB_METRICS:
                reps[m][k].append(np.mean([d[s][k] - bm[k] for s in d], axis=0))
            reps[m]["allflips"].append(np.mean([pits[m][s]["allflips"][idx].mean(-1) for s in d], axis=0))
            reps[m]["kl"].append(np.mean([pits[m][s]["kl"][idx].mean(-1) for s in d], axis=0))
            seed_mean_dece[m] = np.mean([d[s]["ece_em"] - bm["ece_em"] for s in d], axis=0)
            if m in seedpairs and seedpairs[m]:
                h4reps[m]["flips"].append(np.mean([p["allflips"][idx].mean(-1) for p in seedpairs[m].values()], axis=0))
                h4reps[m]["dece"].append(np.mean([np.abs(d[i]["ece_em"] - d[j]["ece_em"]) for i, j in seedpairs[m]], axis=0))
        if "gptq" in seed_mean_dece and "awq" in seed_mean_dece:
            h4reps["D"].append(np.abs(seed_mean_dece["gptq"] - seed_mean_dece["awq"]))
    cat = lambda xs: np.concatenate(xs) if xs else np.array([])  # noqa: E731

    sa, mde = sesoi_acc(n)
    units, h4 = {}, {}
    for m, d in qruns.items():
        if not d:
            units[m] = {"error": "no runs"}
            continue
        u = {"seeds": sorted(d), "runs": {s: primary[m][s] for s in sorted(d)}}
        for k in CALIB_METRICS:
            per_seed = [pts[primary[m][s]][k] - pts[base_primary][k] for s in sorted(d)]
            sesoi = SESOI_ECE if k == "ece_em" else (sa if k == "acc" else None)
            u[k] = infer(per_seed, cat(reps[m][k]), floor=floors[k], sesoi=sesoi)
            if sesoi is not None:
                u[k]["sesoi"] = sesoi
        for k in RATE_METRICS:
            per_seed = [float(pits[m][s][k].mean()) for s in sorted(d)]
            u[k] = infer(per_seed, cat(reps[m][k]), floor=floors[k], rate=True)
            if k == "allflips":
                u[k]["sesoi"] = floors[k] + SESOI_FLIPS_ABOVE_FLOOR
                u[k]["n10_per_seed"] = [int(pits[m][s]["n10"].sum()) for s in sorted(d)]
                u[k]["n01_per_seed"] = [int(pits[m][s]["n01"].sum()) for s in sorted(d)]
        u["mcnemar_per_seed"] = [M.mcnemar_dict(pits[m][s]) for s in sorted(d)]
        if m == "bnb4":  # single run: accuracy test = exact McNemar
            u["acc"]["p"] = u["mcnemar_per_seed"][0]["p"]
            u["acc"]["method"] = "exact McNemar (single run)"
        units[m] = u
        if m in seedpairs and len(d) >= 2:
            fl, de = cat(h4reps[m]["flips"]), cat(h4reps[m]["dece"])
            pf = [float(p["allflips"].mean()) for p in seedpairs[m].values()]
            pe = [abs(pts[primary[m][i]]["ece_em"] - pts[primary[m][j]]["ece_em"]) for i, j in seedpairs[m]]
            h4[m] = {"n_seed_pairs": len(pf),
                     "flips": {"est": float(np.mean(pf)), "per_pair": pf, "floor": floors["allflips"],
                               "ci95": np.percentile(fl, [2.5, 97.5]).tolist(), "p": boot_p_greater(fl, floors["allflips"])},
                     "dece": {"est": float(np.mean(pe)), "per_pair": pe, "floor": floors["ece_em"],
                              "ci95": np.percentile(de, [2.5, 97.5]).tolist(), "p": boot_p_greater(de, floors["ece_em"])}}
    if "gptq" in h4 and "awq" in h4 and len(h4reps["D"]):
        method_diff = abs(units["gptq"]["ece_em"]["est"] - units["awq"]["ece_em"]["est"])
        Dreps = cat(h4reps["D"])
        for m in ("gptq", "awq"):
            de_reps = cat(h4reps[m]["dece"])
            diff = de_reps - Dreps
            h4[m]["vs_method"] = {"recipe_mean_abs_dece": h4[m]["dece"]["est"], "method_abs_diff": method_diff,
                                  "est": h4[m]["dece"]["est"] - method_diff,
                                  "ratio": (h4[m]["dece"]["est"] / method_diff) if method_diff > 0 else None,
                                  "ci95": np.percentile(diff, [2.5, 97.5]).tolist(), "p": boot_p_two(diff, 0.0)}
    return {"n_items": n, "floors": floors, "floor_n_pairs": n_pairs, "sesoi_acc": sa, "mde_acc": mde,
            "units": units, "h4": h4, "ace_classes": classes}


def cmd_units(a):
    out = {"family": a.family, "args": {k: (v if not isinstance(v, Path) else str(v)) for k, v in vars(a).items()
                                         if k != "func"}, "tasks": {}}
    for task in a.tasks:
        t0 = time.perf_counter()
        data, status, groups, primary, base_primary, dropped, dirs = load_task(a, task)
        res = {"status": status, "dirs": dirs, "dropped_nonfinite_items": len(dropped), "groups": groups,
               "modes": {}}
        for mode in MODES:
            res["modes"][mode] = task_units(a, task, data, groups, primary, base_primary, mode)
        res["wallclock_s"] = round(time.perf_counter() - t0, 1)
        out["tasks"][task] = res
        print(f"{a.family} {task}: {sum(v == 'OK' for v in status.values())} runs OK, "
              f"{ {k: v for k, v in status.items() if v != 'OK'} }  ({res['wallclock_s']} s)", flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    print(f"wrote {a.out}")


# ------------------------------------------------------------------ decide (both families)

def cmd_decide(a):
    fams = [json.loads(Path(f).read_text()) for f in a.units]
    rows = []  # one per family x task x method
    for F in fams:
        for task, T in F["tasks"].items():
            for mode, R in T["modes"].items():
                for meth, u in R.get("units", {}).items():
                    if "error" in u:
                        continue
                    rows.append({"family": F["family"], "task": task, "mode": mode, "method": meth, "u": u,
                                 "h4": R.get("h4", {}).get(meth), "sesoi_acc": R["sesoi_acc"], "mde_acc": R["mde_acc"]})
    prim = [r for r in rows if r["mode"] == "token"]

    def adjust(rs, getp, name, how):
        ps = [getp(r) for r in rs]
        adj = holm(ps) if how == "holm" else bh(ps)
        for r, x in zip(rs, adj):
            r.setdefault("adj", {})[name] = x
        return len(rs)

    m1 = adjust(prim, lambda r: r["u"]["allflips"]["p"], "H1", "holm")
    m2 = adjust(prim, lambda r: r["u"]["ece_em"]["p"], "H2", "holm")
    m3 = adjust(prim, lambda r: r["u"]["ece_em"]["p_tost"], "H3", "holm")
    h4 = [r for r in prim if r["h4"]]
    m41 = adjust(h4, lambda r: r["h4"]["flips"]["p"], "H4.1", "holm")
    m42 = adjust(h4, lambda r: r["h4"]["dece"]["p"], "H4.2", "holm")
    m43 = adjust([r for r in h4 if "vs_method" in r["h4"]], lambda r: r["h4"]["vs_method"]["p"], "H4.3", "holm")
    sec_specs = [("token", k) for k in ("ece_l2db_sqrt", "brier", "nll", "ace", "acc", "kl")] + \
                [("raw", k) for k in (*CALIB_METRICS, *RATE_METRICS)]
    sec_sizes = {}
    for mode, k in sec_specs:
        rs = [r for r in rows if r["mode"] == mode]
        sec_sizes[f"{mode}:{k}"] = adjust(rs, lambda r, k=k: r["u"][k]["p"], f"q:{k}", "bh")

    def classify_ece(r):
        u, adj = r["u"]["ece_em"], r["adj"]
        if adj["H2"] < ALPHA and abs(u["est"]) > u["floor"] and abs(u["est"]) >= SESOI_ECE:
            return "REAL"
        if adj["H3"] < ALPHA:
            return "EQUIVALENT"
        return "INCONCLUSIVE"

    def classify_flips(r):
        u = r["u"]["allflips"]
        return "REAL" if (r["adj"]["H1"] < ALPHA and u["est"] > u["floor"] and u["est"] >= u["sesoi"]) else "INCONCLUSIVE"

    fmt = lambda x, d=4: "n/a" if x is None else (f"{x:.{d}f}" if abs(x) >= 1e-3 or x == 0 else f"{x:.2e}")  # noqa: E731
    ci = lambda c: f"[{fmt(c[0])}, {fmt(c[1])}]"  # noqa: E731
    ci0 = lambda c: f"[{fmt(max(c[0], 0.0))}, {fmt(c[1])}]"  # rates: CI displayed truncated at 0  # noqa: E731
    out = [f"# Pre-registered analysis -- decision tables", "",
           f"Units files: {', '.join(a.units)}. Holm families: H1 m={m1}, H2 m={m2}, H3 m={m3}, H4.1 m={m41}, "
           f"H4.2 m={m42}, H4.3 m={m43}; secondary BH-FDR q={ALPHA} per metric family ({', '.join(f'{k} m={v}' for k, v in sec_sizes.items())}).",
           "Effects: gptq/awq = mean over seeds (t, k-1 df, SE^2 = Var_boot + s^2/k); bnb4 = single run (item bootstrap). "
           "Rate CIs (AllFlips, KL) are displayed truncated at 0.",
           "", "## H1 -- AllFlips rate vs numeric floor (token-mean; one-sided; REAL needs Holm p<0.05, rate > floor, rate >= floor + 1 pp)", "",
           "| model | task | method | AllFlips rate | 95% CI | per-seed | n10/n01 per seed | floor | SESOI | p | p_holm | decision |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in prim:
        u = r["u"]["allflips"]
        out.append(f"| {r['family']} | {r['task']} | {r['method']} | {fmt(u['est'])} | {ci0(u['ci95'])} | "
                   f"{', '.join(fmt(x) for x in u['per_seed'])} | {' '.join(f'{a_}/{b_}' for a_, b_ in zip(u['n10_per_seed'], u['n01_per_seed']))} | "
                   f"{fmt(u['floor'])} | {fmt(u['sesoi'])} | {fmt(u['p'])} | {fmt(r['adj']['H1'])} | {classify_flips(r)} |")
    out += ["", "## H2 / H3 -- dECE (token-mean, 15 equal-mass bins). REAL: Holm p<0.05 & |d| > floor & |d| >= 0.01. "
            "EQUIVALENT: Holm-adjusted TOST p<0.05 (+-0.01)", "",
            "| model | task | method | dECE | 95% CI | 90% CI | per-seed | sd seeds | floor | p | p_holm H2 | p_tost | p_holm H3 | decision |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in prim:
        u = r["u"]["ece_em"]
        out.append(f"| {r['family']} | {r['task']} | {r['method']} | {fmt(u['est'])} | {ci(u['ci95'])} | {ci(u['ci90'])} | "
                   f"{', '.join(fmt(x) for x in u['per_seed'])} | {fmt(u.get('sd_between_seeds'))} | {fmt(u['floor'])} | "
                   f"{fmt(u['p'])} | {fmt(r['adj']['H2'])} | {fmt(u['p_tost'])} | {fmt(r['adj']['H3'])} | {classify_ece(r)} |")
    out += ["", "## H4 -- recipe (calibration-seed) noise, all seed pairs at the primary cell (Holm per H4.1 / H4.2 / H4.3 family)", "",
            "| model | task | method | seed-pair AllFlips | floor | p_holm H4.1 | seed-pair abs dECE | ECE floor | p_holm H4.2 | "
            "abs method diff (seed-mean dECE) | recipe - method | 95% CI | p_holm H4.3 | decision |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in prim:
        h = r["h4"]
        if not h:
            continue
        vm = h.get("vs_method")
        d41 = "ABOVE_FLOOR" if r["adj"]["H4.1"] < ALPHA and h["flips"]["est"] > h["flips"]["floor"] else "not shown"
        d42 = "ABOVE_FLOOR" if r["adj"]["H4.2"] < ALPHA and h["dece"]["est"] > h["dece"]["floor"] else "not shown"
        d43 = ("RECIPE>METHOD" if vm["est"] > 0 else "RECIPE<METHOD") if vm and r["adj"].get("H4.3", 1) < ALPHA else "inconclusive"
        fci = ci0(h["flips"]["ci95"])
        out.append(f"| {r['family']} | {r['task']} | {r['method']} | {fmt(h['flips']['est'])} {fci} | {fmt(h['flips']['floor'])} | "
                   f"{fmt(r['adj']['H4.1'])} | {fmt(h['dece']['est'])} | {fmt(h['dece']['floor'])} | {fmt(r['adj']['H4.2'])} | "
                   f"{fmt(vm['method_abs_diff']) if vm else 'n/a'} | {fmt(vm['est']) if vm else 'n/a'} | "
                   f"{ci(vm['ci95']) if vm else 'n/a'} | {fmt(r['adj'].get('H4.3')) if vm else 'n/a'} | flips {d41}; dECE {d42}; {d43} |")
    out += ["", "## Secondary (exploratory; BH-FDR per metric family)", "",
            "| model | task | method | mode | metric | delta / rate | 95% CI | floor | p | q_BH | note |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for mode, k in sec_specs:
        for r in [r for r in rows if r["mode"] == mode]:
            u = r["u"][k]
            note = ""
            if k == "acc":
                real = r["adj"][f"q:{k}"] < ALPHA and abs(u["est"]) >= r["sesoi_acc"]
                note = (f"SESOI {fmt(r['sesoi_acc'])} (MDE {fmt(r['mde_acc'])}); "
                        f"{'confirmatory-grade' if r['mde_acc'] <= 0.01 else 'exploratory (MDE > 1 pp)'}"
                        f"{'; >= SESOI' if real else ''}")
            out.append(f"| {r['family']} | {r['task']} | {r['method']} | {mode} | {k} | {fmt(u['est'])} | "
                       f"{ci0(u['ci95']) if k in RATE_METRICS else ci(u['ci95'])} | "
                       f"{fmt(u.get('floor')) if k in RATE_METRICS else ''} | {fmt(u['p'])} | {fmt(r['adj'][f'q:{k}'])} | {note} |")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "decision.md").write_text("\n".join(out) + "\n")
    js = [{k: v for k, v in r.items()} | {"decision_H1": classify_flips(r) if r["mode"] == "token" else None,
                                          "decision_ECE": classify_ece(r) if r["mode"] == "token" else None}
          for r in rows]
    (Path(a.out) / "decision.json").write_text(json.dumps(js, indent=1, default=float))
    print(f"wrote {a.out}/decision.{{md,json}}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    u = sub.add_parser("units")
    u.add_argument("--family", required=True)
    u.add_argument("--base_root", required=True)
    u.add_argument("--base_label", required=True)
    u.add_argument("--base_attns", default="sdpa", type=lambda s: s.split(","))
    u.add_argument("--eval_root", required=True)
    u.add_argument("--prefix", required=True)
    u.add_argument("--tasks", default=",".join(TASKS), type=lambda s: s.split(","))
    u.add_argument("--seeds", default="0,1,2,3,4", type=lambda s: [int(x) for x in s.split(",")])
    u.add_argument("--B", type=int, default=10_000)
    u.add_argument("--chunk", type=int, default=250)
    u.add_argument("--seed", type=int, default=0, help="bootstrap RNG seed")
    u.add_argument("--out", required=True)
    u.set_defaults(func=cmd_units)
    d = sub.add_parser("decide")
    d.add_argument("units", nargs="+")
    d.add_argument("--out", required=True)
    d.set_defaults(func=cmd_decide)
    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
