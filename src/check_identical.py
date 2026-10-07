"""Compare per-item option logliks across N run dirs (from run_eval.py).

The first dir is the reference. For each other dir and each task reports:
  - bit-identical (every option loglik has the same IEEE-754 bits)
  - max |diff| over all option logliks, number of items with any diff
  - number of items whose argmax answer changed (raw loglik = acc; length-normalized = acc_norm)
  - items whose max loglik is tied in the reference (argmax then depends on order)
  - non-finite (NaN/inf) logliks in either run
Exit code 0 iff all runs are bit-identical to the reference.
"""

import argparse
import json
import math
import sys
from pathlib import Path


def load(run_dir: Path):
    out = {}
    for p in sorted(run_dir.glob("logliks_*.jsonl")):
        task = p.stem.removeprefix("logliks_")
        with open(p) as f:
            out[task] = {r["doc_id"]: r for r in map(json.loads, f)}
    if not out:
        sys.exit(f"no logliks_*.jsonl in {run_dir}")
    return out


def argmax(xs):
    return max(range(len(xs)), key=lambda i: xs[i])  # first max on ties, like np.argmax


def compare(ref, other):
    stats = {"n_items": 0, "n_items_diff": 0, "n_options": 0, "bit_identical": True,
             "max_abs_diff": 0.0, "argmax_changed": 0, "argmax_norm_changed": 0,
             "tied_max_ref": 0, "nonfinite_ref": 0, "nonfinite_other": 0, "missing_items": 0}
    for doc_id, a in ref.items():
        b = other.get(doc_id)
        if b is None or len(b["lls"]) != len(a["lls"]):
            stats["missing_items"] += 1
            stats["bit_identical"] = False
            continue
        stats["n_items"] += 1
        stats["n_options"] += len(a["lls"])
        if a["lls_hex"] != b["lls_hex"]:
            stats["bit_identical"] = False
            stats["n_items_diff"] += 1
        for x, y in zip(a["lls"], b["lls"]):
            stats["nonfinite_ref"] += not math.isfinite(x)
            stats["nonfinite_other"] += not math.isfinite(y)
            if math.isfinite(x) and math.isfinite(y):
                stats["max_abs_diff"] = max(stats["max_abs_diff"], abs(x - y))
        stats["tied_max_ref"] += a["lls"].count(max(a["lls"])) > 1
        stats["argmax_changed"] += argmax(a["lls"]) != argmax(b["lls"])
        norm = lambda r: [ll / n for ll, n in zip(r["lls"], r["choice_lens"])]  # noqa: E731
        stats["argmax_norm_changed"] += argmax(norm(a)) != argmax(norm(b))
    stats["missing_items"] += len(set(other) - set(ref))
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+", type=Path)
    p.add_argument("--json", action="store_true", help="print machine-readable JSON only")
    args = p.parse_args()
    if len(args.run_dirs) < 2:
        sys.exit("need at least 2 run dirs")

    ref_dir, *others = args.run_dirs
    ref = load(ref_dir)
    report = {"reference": str(ref_dir), "comparisons": []}
    for d in others:
        other = load(d)
        for task in sorted(set(ref) | set(other)):
            if task not in ref or task not in other:
                report["comparisons"].append({"run": str(d), "task": task, "bit_identical": False,
                                              "error": "task missing in one run"})
                continue
            report["comparisons"].append({"run": str(d), "task": task, **compare(ref[task], other[task])})
    report["all_bit_identical"] = all(c["bit_identical"] for c in report["comparisons"])

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"reference: {ref_dir}")
        for c in report["comparisons"]:
            if "error" in c:
                print(f"  {c['run']} [{c['task']}]: {c['error']}")
                continue
            print(f"  {c['run']} [{c['task']}]: "
                  f"{'BIT-IDENTICAL' if c['bit_identical'] else 'DIFFERENT'} | "
                  f"items={c['n_items']} items_diff={c['n_items_diff']} max_abs_diff={c['max_abs_diff']:.6g} | "
                  f"argmax_changed={c['argmax_changed']} argmax_norm_changed={c['argmax_norm_changed']} | "
                  f"tied_max_ref={c['tied_max_ref']} nonfinite ref/other={c['nonfinite_ref']}/{c['nonfinite_other']} missing={c['missing_items']}")
        print(f"ALL BIT-IDENTICAL: {report['all_bit_identical']}")
    sys.exit(0 if report["all_bit_identical"] else 1)


if __name__ == "__main__":
    main()
