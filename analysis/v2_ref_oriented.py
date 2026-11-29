"""Post-hoc base-vs-base reference (see notes/log.md): every within-source pair of base draws (10 per source, 20 per benchmark), each with
a fixed random orientation (seed 20261119), so the signed mean has expectation 0 by design. Paired item bootstrap (B = 10,000, seed 0,
joint item resample), exact sign-flip p over the 20 oriented pairs, mean |delta acc|. Token-mean scoring. Pooled per model over benchmarks.

    python analysis/v2_ref_oriented.py --out DIR
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "src"))
import metrics as M  # noqa: E402
import v2_analyze as V2  # noqa: E402  (paths only)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    orng = np.random.default_rng(20261119)
    orient = {s: [(x, y) if orng.random() < 0.5 else (y, x) for x, y in itertools.combinations(c, 2)] for s, c in V2.SRC.items()}
    res = {"orientation": orient, "tasks": {}, "pooled": {}}
    for fam in ("qwen", "llama"):
        reps_all, pts = [], []
        for t in V2.TASKS:
            acc = {}
            for d in V2.DRAWS:
                p, name = V2.run_path(fam, "base", d, t)
                acc[d] = M.per_item(M.load_run(p, name, with_tokens=True), "token")["correct"]
            pairs = [p for s in orient.values() for p in s]
            X = np.stack([acc[y] - acc[x] for x, y in pairs], 1)
            n = X.shape[0]
            per = X.mean(0)
            rng = np.random.default_rng(0)
            reps = []
            for _ in range(40):
                idx = rng.integers(0, n, size=(250, n))
                W = np.zeros((250, n)); np.add.at(W, (np.repeat(np.arange(250), n), idx.ravel()), 1.0)
                reps.append((W @ X / n).mean(1))
            reps = np.concatenate(reps)
            signs = np.array(list(itertools.product((1, -1), repeat=len(per)))) if len(per) <= 20 else None
            p_sf = float(np.mean(np.abs((signs * per).mean(1)) >= abs(per.mean()) - 1e-15))
            res["tasks"][f"{fam}|{t}"] = {"signed": float(per.mean()), "lo": float(np.percentile(reps, 2.5)), "hi": float(np.percentile(reps, 97.5)),
                                         "p_signflip": p_sf, "abs_mean": float(np.abs(per).mean())}
            reps_all.append(reps); pts.append(per.mean())
            print(fam, t, res["tasks"][f"{fam}|{t}"], flush=True)
        pr = np.mean(reps_all, 0)
        res["pooled"][fam] = {"signed": float(np.mean(pts)), "lo": float(np.percentile(pr, 2.5)), "hi": float(np.percentile(pr, 97.5)),
                              "abs_mean": float(np.mean([res["tasks"][f"{fam}|{t}"]["abs_mean"] for t in V2.TASKS]))}
        print(fam, "pooled", res["pooled"][fam], flush=True)
    (Path(a.out) / "v2_ref_oriented.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
