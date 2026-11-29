"""v4 sensitivity of the MMLU flip excess (POST HOC; nothing is dropped from the main analysis): which noise pool drives the result?
(1) leave one noise source out; (2) leave one template out, incl. the two templates that cost a base model accuracy (t4 Llama, t5 Qwen); (3) option order without items whose
options refer to other options or positions; (4) paired signed accuracy facts. Item bootstrap CIs only (2,000 resamples, seed 7)."""
import glob
import itertools
import json
import re

import numpy as np

import v4_lib as L

RB = 2000
POS = re.compile(r"\b(all|none|both|neither|either|any) of (the )?(above|these|them|those)\b|\b(the )?(above|preceding|foregoing)\b|\boptions?\b [A-D]\b|\b(both )?\(?[A-D]\)? (and|or|nor) \(?[A-D]\)?\b(?! [a-z])|^(all|none|neither|both)\b|\b(neither|both)\b", re.I)


def doc_choices():
    """(subject, test index) -> choices, read from the base Llama t0 sample files."""
    import mmlu_conditions as C
    import mmlu_scheduler as S
    subj = sorted(json.loads((C.DATA / "subject_counts.json").read_text())["subjects"])
    out = {}
    for f in sorted(glob.glob(str(S.run_dir("llama", "base", "t0", "full") / "samples_mmlu_*.jsonl"))):
        name = f.split("samples_")[1][:-6]
        for line in open(f):
            r = json.loads(line)
            out[subj.index(name) * 100_000 + r["doc_id"]] = r["doc"]["choices"]
    return out


def src_excess(pred, c, q):
    comp = np.mean([pred[("base", d)] != pred[(q, d)] for d in c], 0)
    nz = np.mean([pred[("base", a)] != pred[("base", b)] for a, b in itertools.combinations(c, 2)], 0)
    return comp, nz


def main():
    rng = np.random.default_rng(7)
    ch = doc_choices()
    out = {"label": L.POSTHOC, "models": {}}
    for fam in L.FAMS:
        D = L.Data(fam, "mmlu")
        it = D.items("raw")
        pred = {k: v["pred"] for k, v in it.items()}
        n = D.n
        idx = [rng.integers(0, n, n) for _ in range(RB)]
        S = D.sources("main")
        acc = {f"{v}|{d}": float((pred[(v, d)] == D.target).mean()) for (v, d) in D.keys if v in ("base", *L.W4)}
        strict = np.array([any(POS.search(str(x)) for x in ch[int(i)]) for i in D.doc_ids])
        dup = np.array([len(set(map(str, ch[int(i)]))) < 4 for i in D.doc_ids])
        r = {"n": n, "acc": acc, "n_position_options": int(strict.sum()), "n_duplicate_options": int(dup.sum()), "pools": {}, "order_subsets": {}}

        def ci(e, sel=None):
            e = e if sel is None else e[sel]
            b = [e[rng.integers(0, len(e), len(e))].mean() for _ in range(RB)] if sel is not None else [e[i].mean() for i in idx]
            return L.summ(e.mean(), b)
        pools = {"all three sources (main)": S}
        pools.update({f"without {s}": {k: v for k, v in S.items() if k != s} for s in S})
        pools["templates t0, t1, t3, t4, t5"] = {"t": S["templates"]}
        for d in S["templates"]:
            pools[f"templates without {d}"] = {"t": tuple(x for x in S["templates"] if x != d)}
        pools["templates without t4 and t5"] = {"t": ("t0", "t1", "t3")}
        pools["templates t0-t2 (as reported)"] = {"t": ("t0", "t1", "t2")}
        pools["templates t0, t1 (no near-duplicate)"] = {"t": ("t0", "t1")}
        for lab, srcs in pools.items():
            r["pools"][lab] = {}
            for q in D.methods():
                parts = [src_excess(pred, c, q) for c in srcs.values()]
                r["pools"][lab][q] = {**ci(np.mean([a - b for a, b in parts], 0)), "comp": float(np.mean([a.mean() for a, _ in parts])), "noise": float(np.mean([b.mean() for _, b in parts]))}
        c = S["option order"]
        for lab, sel in (("all items", np.ones(n, bool)), ("no position-referring options", ~strict), ("position-referring options only", strict), ("no duplicate options", ~dup)):
            r["order_subsets"][lab] = {}
            for q in D.methods():
                a, b = src_excess(pred, c, q)
                r["order_subsets"][lab][q] = {**ci(a - b, sel), "n": int(sel.sum()), "comp": float(a[sel].mean()), "noise": float(b[sel].mean())}
        T, F = ("t0", "t1", "t2"), ("f0", "f1", "f2")
        fl = [float((pred[("base", a)] != pred[("base", b)]).mean()) for a in T for b in F]
        r["shot_switch_orig"] = {"mean": float(np.mean(fl)), "min": min(fl), "max": max(fl), "comp": {q: float(np.mean([(pred[(q, d)] != pred[("base", d)]).mean() for d in T + F])) for q in D.methods()}}
        out["models"][fam] = r
    L.dump("sensitivity.json", out)


if __name__ == "__main__":
    main()
