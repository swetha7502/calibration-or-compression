"""v4 a2: letter-prior check on MMLU (POST HOC). Letter scoring: predicted-letter distribution, per-letter recall, RStd = std of the per-letter recalls
(Zheng et al., ICLR 2024); debiasing = subtract each run's mean log-probability per letter over items, re-pick, recompute flips and flips minus noise.
Cloze scoring (when b2 is in): the same flips minus noise on matched draws (c0, c1 vs t0, t1), raw (primary), token-mean and char-normalized scoring."""
import itertools

import numpy as np

import v4_lib as L
from v4_lib import M

RB = 2000


def letter_lp(D, key):
    """log-softmax over the four options in LETTER space (as shown to the model)."""
    k = D.shift[key]
    x = D.scores(key, "raw")[:, [(j - k) % 4 for j in range(4)]]        # letter j shows original option (j - k) % 4
    return M.option_logprobs(x, np.ones_like(x, bool))


def to_content(pred, k):
    return (pred - k) % 4


def diag(pred, gold):
    rec = [float((pred[gold == j] == j).mean()) for j in range(4)]
    return {"pred_share": [float((pred == j).mean()) for j in range(4)], "gold_share": [float((gold == j).mean()) for j in range(4)], "recall": rec,
            "rstd": float(np.std(rec)), "acc": float((pred == gold).mean())}


def excess(pred, srcs, q, W):
    """Per source and pooled: compression minus noise (mean estimator), with item bootstrap replicates (W: list of idx chunks)."""
    out, Es = {}, []
    for s, c in srcs.items():
        comp = np.mean([pred[("base", d)] != pred[(q, d)] for d in c], 0)
        nz = np.mean([pred[("base", a)] != pred[("base", b)] for a, b in itertools.combinations(c, 2)], 0)
        Es.append(comp - nz)
        out[s] = (comp, nz)
    e = np.mean(Es, 0)
    return e, {s: (float(x.mean()), float(y.mean())) for s, (x, y) in out.items()}


def main():
    rng = np.random.default_rng(3)
    res = {"label": L.POSTHOC, "definition": "debias: lp[item, letter] - mean over items of lp[., letter], per run; RStd = population std of the 4 per-letter recalls (sample normalisation is not stated in our source)", "models": {}}
    for fam in L.FAMS:
        D = L.Data(fam, "mmlu")
        n = D.n
        idx = [rng.integers(0, n, n) for _ in range(RB)]
        runs, pred, predd = {}, {}, {}
        for key in D.keys:
            lp = letter_lp(D, key); k = D.shift[key]
            gold = (D.target + k) % 4
            off = lp.mean(0)
            p, pd = lp.argmax(1), (lp - off).argmax(1)
            pred[key], predd[key] = to_content(p, k), to_content(pd, k)
            runs["|".join(key)] = {"raw": diag(p, gold), "debiased": diag(pd, gold), "offset_centered": (off - off.mean()).tolist()}
        r = {"runs": runs, "excess": {}}
        for which in ("orig", "main"):
            srcs = D.sources(which)
            r["excess"][which] = {}
            for q in D.methods():
                e0, t0 = excess(pred, srcs, q, idx); e1, t1 = excess(predd, srcs, q, idx)
                b0, b1 = np.array([e0[i].mean() for i in idx]), np.array([e1[i].mean() for i in idx])
                r["excess"][which][q] = {"raw": L.summ(e0.mean(), b0), "debiased": L.summ(e1.mean(), b1), "remaining_fraction": L.summ(e1.mean() / e0.mean(), b1 / b0),
                                         "per_source_raw": t0, "per_source_debiased": t1,
                                         "d_acc_raw": float(np.mean([(pred[(q, d)] == D.target).mean() - (pred[("base", d)] == D.target).mean() for c in srcs.values() for d in c])),
                                         "d_acc_debiased": float(np.mean([(predd[(q, d)] == D.target).mean() - (predd[("base", d)] == D.target).mean() for c in srcs.values() for d in c]))}
        C = L.Data(fam, "mmlu_cloze")
        if C.ok and len(C.sources()):
            m = dict(zip(C.doc_ids.tolist(), range(C.n))); sel = np.array([i for i, x in enumerate(D.doc_ids) if x in m]); cs = np.array([m[D.doc_ids[i]] for i in sel])
            assert np.array_equal(C.target[cs], D.target[sel])
            idx2 = [rng.integers(0, len(sel), len(sel)) for _ in range(RB)]
            r["cloze"] = {"n": len(sel), "draws": list(C.sources()["cloze templates"]), "modes": {}, "runs": {}}
            lt = {key: pred[key][sel] for key in pred}; ltd = {key: predd[key][sel] for key in predd}
            tsrc = {"t": ("t0", "t1")}
            for mode in ("raw", "token", "norm"):
                it = C.items(mode)
                cp = {k: v["pred"][cs] for k, v in it.items()}
                if mode == "raw":
                    for k, v in it.items():
                        r["cloze"]["runs"]["|".join(k)] = diag(v["pred"], C.target)
                r["cloze"]["modes"][mode] = {}
                for q in C.methods():
                    ec, tc = excess(cp, {"c": ("c0", "c1")}, q, idx2); el, tl = excess(lt, tsrc, q, idx2); ed, td = excess(ltd, tsrc, q, idx2)
                    bc, bl, bd = (np.array([e[i].mean() for i in idx2]) for e in (ec, el, ed))
                    r["cloze"]["modes"][mode][q] = {"cloze": L.summ(ec.mean(), bc), "letter_matched_t0_t1": L.summ(el.mean(), bl), "letter_debiased_t0_t1": L.summ(ed.mean(), bd),
                                                    "cloze_minus_letter": L.summ(ec.mean() - el.mean(), bc - bl), "comp_noise_cloze": tc["c"], "comp_noise_letter": tl["t"],
                                                    "acc_base_cloze": float((cp[("base", "c0")] == C.target[cs]).mean()), "d_acc_cloze": float(np.mean([(cp[(q, d)] == C.target[cs]).mean() - (cp[("base", d)] == C.target[cs]).mean() for d in ("c0", "c1")])),
                                                    "d_acc_letter_t0_t1": float(np.mean([(lt[(q, d)] == D.target[sel]).mean() - (lt[("base", d)] == D.target[sel]).mean() for d in ("t0", "t1")]))}
        res["models"][fam] = r
        print("a2", fam, "ok", flush=True)
    L.dump("a2_letters.json", res)


if __name__ == "__main__":
    main()
