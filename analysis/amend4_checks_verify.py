"""A8: independent re-computation of A1, A4 and A7 for 2 random cells. Does not import amend4_analyze, amend4_checks or src/metrics.py.

    python analysis/amend4_checks_verify.py --family qwen --checks DIR/checks_qwen.json --out DIR/checks_verify_qwen.json
"""
import argparse
import itertools
import json
import math
import random
from pathlib import Path

import numpy as np

R = Path("/var/tmp/smv5809/qnf/results")
TASKS = ("arc_easy", "boolq", "piqa", "openbookqa", "hellaswag")
METHODS = ("gptq", "awq", "bnb4")
SRC = {"A": ("t0", "t1", "t2", "t3", "t4"), "B": ("f1", "f2", "f3", "f4", "f5")}
CFG = {"qwen": {"tok": "Qwen/Qwen2.5-7B-Instruct", "label": "Qwen__Qwen2.5-7B-Instruct", "prefix": "qwen2.5-7b", "base_root": "overnight_1",
                "q_root": "eval_quant", "a3": {"t1": "n2_alt", "f1": "n1_a", "f2": "n1_b"}, "new_root": "amendment_4"},
       "llama": {"tok": "meta-llama/Llama-3.1-8B-Instruct", "label": "meta-llama__Llama-3.1-8B-Instruct", "prefix": "llama3.1-8b", "base_root": "overnight_2",
                 "q_root": "eval_quant_llama", "a3": {}, "new_root": "amendment_5"}}


def path(fam, v, d, task):
    c = CFG[fam]
    b = 4 if task == "boolq" else 16
    tail = {"base": f"{c['label']}/fp", "bnb4": f"{c['label']}/bnb4", "gptq": f"{c['prefix']}-gptq_s0/prequant_triton", "awq": f"{c['prefix']}-awq_s0/prequant"}[v] + f"/bs{b}_fp16_sdpa/run1"
    if d == "t0":
        return R / (c["base_root"] if v == "base" else c["q_root"]) / task / tail, task
    if d in c["a3"]:
        return R / "amendment_3" / c["a3"][d] / task / tail, task
    p = R / c["new_root"] / d / task / tail
    if not (p / "metadata.json").exists():
        p = Path(str(p).replace(f"/bs{b}_", f"/bs{b // 2}_"))   # amendment 5 half-batch fallback
    return p, (f"amend4_{task}_{d}" if d.startswith("t") else task)


def samples(p, name):
    return sorted((json.loads(l) for l in open(p / f"samples_{name}.jsonl")), key=lambda s: s["doc_id"])


def cont_ids_by_offsets(tok, ctx, cont):
    """Different method from A1: tokenize the full text once and take tokens whose character span starts at or after the
    (whitespace-stripped) context end."""
    c = ctx.rstrip()
    text = c + ctx[len(c):] + cont
    enc = tok(text, return_offsets_mapping=True)
    return tuple(i for i, (s, e) in zip(enc["input_ids"], enc["offset_mapping"]) if s >= len(c) and e > s)


def scores(s, tok):
    out = []
    for (ctx, cont), r in zip(s["arguments"], s["resps"]):
        n = len(cont_ids_by_offsets(tok, ctx, cont))
        out.append(float(r[0][0]) / n)
    return out


def item_metrics(sc, tgt):
    m = max(sc)
    e = [math.exp(x - m) for x in sc]
    z = sum(e)
    p = [x / z for x in e]
    pred = max(range(len(sc)), key=lambda k: (sc[k], -k))
    return pred == tgt, sum((p[k] - (k == tgt)) ** 2 for k in range(len(p))), -math.log(p[tgt])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="qwen")
    ap.add_argument("--checks", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ck = json.loads(Path(a.checks).read_text())
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(CFG[a.family]["tok"], local_files_only=True)
    rng = random.Random(20261116)
    picks = [(rng.choice(TASKS), rng.choice(METHODS), rng.choice("AB")) for _ in range(2)]
    lines, ok = [], True
    for task, m, src in picks:
        # A1 (offsets method): continuation ids identical across all 10 draws, base runs
        allc = {}
        for d in SRC["A"] + SRC["B"]:
            p, name = path(a.family, "base", d, task)
            allc[d] = [[cont_ids_by_offsets(tok, c, x) for c, x in s["arguments"]] for s in samples(p, name)]
        diff = sum(allc[d] != allc["t0"] for d in allc)
        lines.append(f"A1 {task}: continuation token ids by an offset-based method identical across 10 draws: {diff == 0} (JSON reports {sum(ck['tasks'][task]['a1']['differs'].values())} differing options)")
        ok &= diff == 0 and sum(ck['tasks'][task]['a1']['differs'].values()) == 0
        # per-item vectors from raw samples
        per = {}
        for v in ("base", m):
            for d in SRC["A"] + SRC["B"]:
                p, name = path(a.family, v, d, task)
                ss = samples(p, name)
                per[(v, d)] = [item_metrics(scores(s, tok), int(s["target"])) for s in ss]
        n = len(per[("base", "t0")])
        corr = {k: np.array([x[0] for x in v], float) for k, v in per.items()}
        # A7: direction point estimate and sign-flip p
        for j, key in ((0, "correct"), (1, "brier"), (2, "nll")):
            dd = [np.mean([x[j] for x in per[(m, d)]]) - np.mean([x[j] for x in per[("base", d)]]) for d in SRC["A"] + SRC["B"]]
            signs = np.array(list(itertools.product((1, -1), repeat=10)))
            pval = float(np.mean(np.abs((signs * np.array(dd)).mean(1)) >= abs(np.mean(dd)) - 1e-15))
            js = ck["tasks"][task]["direction"][m][key]
            good = abs(np.mean(dd) - js["est"]) < 1e-9 and abs(pval - js["p_signflip"]) < 1e-12
            ok &= good
            lines.append(f"A7 {task} {m} Δ{key}: recomputed {np.mean(dd):+.6f} (sign-flip p {pval:.4f}), checks JSON {js['est']:+.6f} (p {js['p_signflip']:.4f}): {'match' if good else 'MISMATCH'}")
        # A4: point estimates of the cell (compression median, noise median / P95 / max) from correctness flips
        conds = SRC[src]
        comp = [float(np.mean(corr[("base", d)] != corr[(m, d)])) for d in conds]
        noise = [float(np.mean(corr[(v, x)] != corr[(v, y)])) for v in ("base", m) for x, y in itertools.combinations(conds, 2)]
        js = ck["tasks"][task]["cells"][f"full|{src}|{m}|flips"]
        vals = {"comp_median": np.median(comp), "noise_median": np.median(noise), "noise_p95": np.percentile(noise, 95), "noise_max": max(noise)}
        good = all(abs(vals[k] - js[k]["est"]) < 1e-12 for k in vals)
        ok &= good
        lines.append(f"A4 {task} {m} source {src}: compression median {vals['comp_median']:.5f}, noise median {vals['noise_median']:.5f}, P95 {vals['noise_p95']:.5f}, max {vals['noise_max']:.5f} "
                     f"vs checks JSON {js['comp_median']['est']:.5f} / {js['noise_median']['est']:.5f} / {js['noise_p95']['est']:.5f} / {js['noise_max']['est']:.5f}: {'match' if good else 'MISMATCH'}")
        # A4 bootstrap CI of S with the same random index sequence, by direct indexing (B = 10,000, chunks of 250, seed 0)
        rr = np.random.default_rng(0)
        cvec = np.stack([corr[("base", d)] != corr[(m, d)] for d in conds], 1).astype(float)
        nvec = np.stack([corr[(v, x)] != corr[(v, y)] for v in ("base", m) for x, y in itertools.combinations(conds, 2)], 1).astype(float)
        S = []
        for s0 in range(0, 10_000, 250):
            idx = rr.integers(0, n, size=(250, n))
            S.append(np.median(cvec[idx].mean(1), 1) - np.percentile(nvec[idx].mean(1), 95, axis=1))
        S = np.concatenate(S)
        lo, hi = np.percentile(S, [2.5, 97.5])
        good = abs(lo - js["S"]["lo"]) < 1e-9 and abs(hi - js["S"]["hi"]) < 1e-9
        ok &= good
        lines.append(f"A4 {task} {m} source {src}: S 95% CI by direct index resampling [{lo:+.5f}, {hi:+.5f}] vs checks JSON [{js['S']['lo']:+.5f}, {js['S']['hi']:+.5f}]: {'match' if good else 'MISMATCH'}")
    Path(a.out).write_text(json.dumps({"picks": picks, "lines": lines, "all_ok": bool(ok)}, indent=1))
    print("\n".join(lines)); print("ALL MATCH" if ok else "MISMATCH FOUND")


if __name__ == "__main__":
    main()
