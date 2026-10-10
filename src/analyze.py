"""Accuracy, calibration and run-vs-run disagreement with paired item-bootstrap CIs (no GPU).

    python src/analyze.py RUN_DIR [RUN_DIR ...] [--task arc_easy] [--pairs all|ref] [--out DIR]

Reads logliks_{task}.jsonl from each run dir (written by run_eval.py). Run dirs are grouped by config (their
parent dir). Between-config comparisons use the FIRST given run of each config; configs with several runs
(repeats, e.g. the non-deterministic ExLlamaV2 kernel) also get a within-config spread table.
Pairs: `all` = every (i, j), i < j, with config i as the reference; `ref` = first config vs each other one.
Run dirs holding FAILED_OOM.json (run_eval.py ran out of memory) are listed as FAILED_OOM and skipped.
Metric definitions: see src/metrics.py.
Prints tables per scoring mode, primary first: token = token-mean loglik, PRIMARY for calibration (all metrics;
needs samples_{task}.jsonl and the run's tokenizer in the local HF cache, else skipped with a loud warning);
raw = summed loglik, robustness check (all metrics); norm = length-normalized, accuracy + flips only. A run with > --max_nonfinite_frac (1%) non-finite option
logliks is a FAILED_CONFIG: excluded entirely and listed at the top with its count. Among the other runs,
items with a non-finite loglik in any run are dropped from all of them; the count is in every header.
With --out also writes analysis.json (all estimates + CIs, incl. deltas not shown in the tables) and the
printed tables to analysis.txt.
"""

import argparse
import json
import os
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402

FMT = {"acc": ".4f", "brier": ".4f", "nll": ".4f", "ece_em": ".4f", "ece_l2db_sqrt": ".4f", "ece_ew": ".4f",
       "ace": ".4f", "kl": ".2e"}
HEAD = {"ece_em": "ECE(L1,eq-mass)", "ece_l2db_sqrt": "debiasedL2-CE(sqrt)", "ece_ew": "ECE(L1,eq-width)",
        "ace": "ACE", "acc": "acc", "brier": "Brier", "nll": "NLL", "kl": "KL(a||b)"}
DELTA_COLS = ("d_ece_em", "d_ece_l2db_sqrt", "d_brier", "d_nll")  # d_ece_em is primary; bootstrap CIs


def labels(run_dirs):
    """Shortest distinguishing labels: drop the common leading path parts."""
    parts = [Path(os.path.abspath(d)).parts for d in run_dirs]
    i = 0
    while len(parts) > 1 and all(len(p) > i + 1 and p[i] == parts[0][i] for p in parts):
        i += 1
    if len(parts) == 1:
        i = max(len(parts[0]) - 2, 0)
    return ["/".join(p[i:]) for p in parts]


def cell(k, v):
    if k in M.PAIR_COUNTS:
        return f"{v['est']:.0f} [{v['lo']:.0f},{v['hi']:.0f}]"
    fmt = "+.4f" if k.startswith("d_") else FMT[k]
    return f"{v['est']:{fmt}} [{v['lo']:{fmt}},{v['hi']:{fmt}}]"


def head(k):
    return "d_" + HEAD[k[2:]] if k.startswith("d_") else HEAD.get(k, k)


def table(header, rows):
    w = [max(len(str(r[c])) for r in [header, *rows]) for c in range(len(header))]
    line = lambda r: "  ".join(str(x).ljust(w[c]) if c == 0 else str(x).rjust(w[c]) for c, x in enumerate(r))  # noqa: E731
    return "\n".join([line(header), line(["-" * x for x in w]), *map(line, rows)])


def render_spread(spread, mode):
    """Within-config spread table: {config label: within_config() result}."""
    if not spread:
        return ""
    cols = M.MODE_RUN_METRICS[mode]
    rows = []
    for name, w in spread.items():
        rows.append([name, w["n_runs"], "yes" if w["bit_identical"] else "NO"]
                    + [f"{w['metrics'][m]['range']:.4f}" for m in cols]
                    + [max(w["pairs"]["allflips"]), max(w["pairs"]["flips"])]
                    + ([f"{np.mean(w['pairs']['kl']):.2e}"] if "kl" in w["pairs"] else [])
                    + [f"{max(w['pairs']['max_abs_dll']):.3g}"])
    head_ = (["config", "runs", "bit-identical"] + [f"range {head(m)}" for m in cols]
             + ["max allflips", "max flips"] + (["mean KL"] if mode in M.CALIB_MODES else []) + ["max |dLL|"])
    return ("\nwithin-config spread over repeats (a measured noise source; between-config tables use run 1):\n"
            + table(head_, rows))


def render(res, names, pairs, dropped):
    rcols = M.MODE_RUN_METRICS[res["mode"]]
    role = {"token": " (PRIMARY for calibration)", "raw": " (robustness check)", "norm": " (acc/flips only)"}
    out = [f"== mode={res['mode']}{role.get(res['mode'], '')}  items={res['n_items']} used, {len(dropped)} dropped (non-finite loglik in some run)"
           f"  B={res['B']}  {int(res['ci'] * 100)}% percentile CIs"
           + (f"  bins={res['n_bins']}  ace_classes={res['ace_classes']}" if res["mode"] in M.CALIB_MODES else
              "  [acc + flips only: length-normalized softmax is near-uniform]")]
    out.append(table(["run", *map(head, rcols), "ties"], [[nm] + [cell(m, r[m]) for m in rcols] + [t]
                                                           for nm, r, t in zip(names, res["runs"], res["ties"])]))
    if pairs:
        pname = [f"{names[i]} -> {names[j]}" for i, j in pairs]
        has_kl = "kl" in res["pairs"][0]
        rows = []
        for nm, p, mc in zip(pname, res["pairs"], res["mcnemar"]):
            rows.append([nm, mc["n10"], mc["n01"], f"{p['d_acc']['est']:+.4f}", f"{mc['p']:.3g}", f"{mc['p_holm']:.3g}",
                         f"{p['flips']['est']:.0f}", f"{p['allflips']['est']:.0f}"]
                        + ([cell("kl", p["kl"])] if has_kl else []))
        out += ["", "accuracy & flips -- exact McNemar (primary test; Holm over all pairs of this task x mode; "
                    "n10 = drops a-correct/b-wrong, "
                    "n01 = leapfrogs a-wrong/b-correct, allflips = prediction changed):",
                table(["pair", "n10", "n01", "d_acc", "McNemar_p", f"p_holm(m={len(rows)})", "flips", "allflips"]
                      + (["KL(a||b) [boot CI]"] if has_kl else []), rows)]
        dcols = [c for c in DELTA_COLS if c in res["pairs"][0]]
        if dcols:
            out += ["", "calibration deltas d_x = x(b) - x(a), paired item bootstrap 95% CI:",
                    table(["pair", *map(head, dcols)], [[nm] + [cell(c, p[c]) for c in dcols]
                                                         for nm, p in zip(pname, res["pairs"])])]
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+", type=Path)
    p.add_argument("--task", default="arc_easy")
    p.add_argument("--pairs", choices=("all", "ref"), default="all")
    p.add_argument("--modes", default="token,raw,norm",
                   help="token (PRIMARY: token-mean; needs samples + tokenizer), raw (robustness), norm (acc+flips only)")
    p.add_argument("--B", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_bins", type=int, default=15)
    p.add_argument("--max_nonfinite_frac", type=float, default=M.MAX_NONFINITE_FRAC)
    p.add_argument("--label", default="DESCRIPTIVE: noise-floor comparisons between configurations of one model "
                   "(not confirmatory; McNemar Holm-adjusted per task x scoring mode, bootstrap CIs unadjusted)",
                   help="first line of the report; confirmatory (pre-registered) analyses pass their own label")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    all_names = labels(args.run_dirs)
    oom = [i for i, d in enumerate(args.run_dirs) if (d / "FAILED_OOM.json").exists()]
    present = [i for i in range(len(args.run_dirs)) if i not in oom]
    modes = args.modes.split(",")
    want_tokens = "token" in modes
    token_skip = None
    try:
        loaded = {i: M.load_run(args.run_dirs[i], args.task, with_tokens=want_tokens) for i in present}
    except (OSError, KeyError, ValueError) as e:
        if not want_tokens:
            raise
        msg = f"!! PRIMARY token mode SKIPPED (continuation token counts unavailable: {type(e).__name__}: {e})"
        print(msg, file=sys.stderr)
        token_skip = msg  # also goes into the report header
        modes = [m for m in modes if m != "token"]
        loaded = {i: M.load_run(args.run_dirs[i], args.task) for i in present}
    ok_local, failed = M.split_failed([loaded[i] for i in present], args.max_nonfinite_frac)
    ok = [present[k] for k in ok_local]
    failed_info = [{"run": all_names[present[k]], "run_dir": str(args.run_dirs[present[k]]), "n_nonfinite": b,
                    "n_logliks": t, "frac": b / t} for k, b, t in failed]
    oom_info = [{"run": all_names[i], "run_dir": str(args.run_dirs[i])} for i in oom]
    header = [f"== {args.label}", f"== FAILED_OOM (out of memory, no results): " + (str(len(oom)) if oom else "none")]
    header += [f"   {f['run']}" for f in oom_info]
    header += [f"== FAILED_CONFIG (excluded: > {args.max_nonfinite_frac:.0%} non-finite option logliks): "
               + (str(len(failed)) if failed else "none")]
    header += [f"   {f['run']}: non-finite {f['n_nonfinite']}/{f['n_logliks']} ({f['frac']:.1%})" for f in failed_info]
    if token_skip:
        header.append(token_skip)
    print("\n".join(header))
    if not ok:
        sys.exit("no usable runs left after FAILED_OOM / FAILED_CONFIG exclusion")
    aligned, dropped = M.align([loaded[i] for i in ok])
    by_run = dict(zip(ok, aligned))
    # group usable runs by config (= parent dir); the first given run represents the config
    configs = {}
    for i in ok:
        configs.setdefault(Path(os.path.abspath(args.run_dirs[i])).parent, []).append(i)
    reps = [members[0] for members in configs.values()]
    names = [all_names[i] for i in reps]
    runs = [by_run[i] for i in reps]
    repeat_groups = {all_names[m[0]].rsplit("/", 1)[0]: m for m in configs.values() if len(m) > 1}
    if dropped:
        print(f"WARNING: dropped {len(dropped)} items with non-finite logliks in some run (from all runs): "
              f"doc_ids {dropped[:20]}{' ...' if len(dropped) > 20 else ''}", file=sys.stderr)
    n = len(runs)
    if n < 2:
        print("(only one usable run: no pairs)")
    pairs = list(combinations(range(n), 2)) if args.pairs == "all" else [(0, j) for j in range(1, n)]

    t0 = time.perf_counter()
    results, text = [], []
    for mode in modes:
        res = M.analyze(runs, pairs, mode, B=args.B, seed=args.seed, n_bins=args.n_bins)
        res["within_config"] = {name: M.within_config([by_run[i] for i in members], mode, args.n_bins)
                                for name, members in repeat_groups.items()}
        results.append(res)
        text.append(render(res, names, pairs, dropped) + render_spread(res["within_config"], mode))
    text = "\n\n".join(text) + f"\n\n(n_dropped_nonfinite={len(dropped)}, {time.perf_counter() - t0:.0f}s)"
    print(text)
    text = "\n".join(header) + "\n\n" + text

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        report = {"label": args.label, "task": args.task, "run_dirs": [str(args.run_dirs[i]) for i in reps], "labels": names,
                  "repeat_groups": {k: [str(args.run_dirs[i]) for i in v] for k, v in repeat_groups.items()},
                  "max_nonfinite_frac": args.max_nonfinite_frac, "failed_configs": failed_info,
                  "failed_oom": oom_info,
                  "pairs": pairs, "n_dropped_nonfinite": len(dropped), "dropped_doc_ids": dropped,
                  "results": results}
        (args.out / "analysis.json").write_text(json.dumps(report, indent=2))
        (args.out / "analysis.txt").write_text(text + "\n")
        print(f"wrote {args.out}/analysis.{{json,txt}}")


if __name__ == "__main__":
    main()
