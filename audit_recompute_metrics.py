#!/usr/bin/env python3
"""Standalone audit: re-derive the metrics by hand from raw --log_samples output and compare with the pipeline.

Reads samples_{task}.jsonl directly. Does NOT import src/metrics.py or any other project code.
Compares with the stored pipeline output in _analysis/{task}/matched_bs{B}/analysis.json and with harness acc in results.json.

    /var/tmp/smv5809/qnf/venv/bin/python audit_recompute_metrics.py --out audit_recompute_metrics.json
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

R = Path("/var/tmp/smv5809/qnf/results")
TASKS = ["arc_easy", "boolq", "piqa", "openbookqa", "hellaswag"]
FAM = {"qwen": ("overnight_1", "eval_quant", "Qwen__Qwen2.5-7B-Instruct", "qwen2.5-7b", "Qwen/Qwen2.5-7B-Instruct"),
       "llama": ("overnight_2", "eval_quant_llama", "meta-llama__Llama-3.1-8B-Instruct", "llama3.1-8b", "meta-llama/Llama-3.1-8B-Instruct")}
NB = 15


def read(d, task):
    rows = sorted((json.loads(l) for l in open(d / f"samples_{task}.jsonl")), key=lambda s: s["doc_id"])
    return {"id": [s["doc_id"] for s in rows], "tgt": [int(s["target"]) for s in rows],
            "ll": [[float(r[0][0]) for r in s["resps"]] for s in rows],
            "cont": [[a[1] for a in s["arguments"]] for s in rows], "ctx": [s["arguments"][0][0] for s in rows],
            "acc": [s["acc"] for s in rows], "acc_norm": [s.get("acc_norm") for s in rows],
            "hash": [(s["doc_hash"], s["prompt_hash"], s["target_hash"]) for s in rows]}


def softmax(x):
    x = np.asarray(x, float)
    e = np.exp(x - x.max())
    return e / e.sum()


def bins_of(values):
    """Equal-mass bins: order by value (stable), bin = floor(rank * 15 / n)."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    b = [0] * len(values)
    for rank, i in enumerate(order):
        b[i] = rank * NB // len(values)
    return b


def calibration(scores, tgt):
    P = [softmax(s) for s in scores]
    pred = [int(np.argmax(s)) for s in scores]            # first max on ties, as the harness
    conf = [float(p[k]) for p, k in zip(P, pred)]
    corr = [float(k == t) for k, t in zip(pred, tgt)]
    n = len(tgt)
    b = bins_of(conf)
    l1 = sq = 0.0
    for j in range(NB):
        ix = [i for i in range(n) if b[i] == j]
        if not ix:
            continue
        y, c, m = np.mean([corr[i] for i in ix]), np.mean([conf[i] for i in ix]), len(ix)
        l1 += m / n * abs(y - c)
        if m >= 2:
            sq += m / n * ((y - c) ** 2 - y * (1 - y) / (m - 1))    # Kumar et al. 2019 debiasing
    per_class = []
    for k in range(max(len(p) for p in P)):
        ix = [i for i in range(n) if len(P[i]) > k]
        if len(ix) < NB:
            continue
        bb = bins_of([P[i][k] for i in ix])
        gaps = []
        for j in range(NB):
            jj = [ix[q] for q in range(len(ix)) if bb[q] == j]
            if jj:
                gaps.append(abs(np.mean([float(tgt[i] == k) for i in jj]) - np.mean([P[i][k] for i in jj])))
        per_class.append(np.mean(gaps))
    brier = np.mean([sum((p[k] - (k == t)) ** 2 for k in range(len(p))) for p, t in zip(P, tgt)])
    nll = np.mean([-math.log(max(p[t], 1e-300)) for p, t in zip(P, tgt)])
    return {"P": P, "pred": pred, "corr": corr, "acc": float(np.mean(corr)), "ece_em": l1, "ece_l2db_sqrt": math.sqrt(max(sq, 0.0)),
            "ace": float(np.mean(per_class)), "brier": float(brier), "nll": float(nll)}


def flips(a, b):
    n = len(a["pred"])
    drops = sum(x == 1 and y == 0 for x, y in zip(a["corr"], b["corr"]))
    leap = sum(x == 0 and y == 1 for x, y in zip(a["corr"], b["corr"]))
    allf = sum(x != y for x, y in zip(a["pred"], b["pred"]))
    kl = np.mean([sum(pa * (math.log(max(pa, 1e-300)) - math.log(max(pb, 1e-300))) for pa, pb in zip(p, q)) for p, q in zip(a["P"], b["P"])])
    return {"n10": drops, "n01": leap, "flips": drops + leap, "allflips": allf, "kl": float(kl), "net_ok": abs((leap - drops) / n - (b["acc"] - a["acc"])) < 1e-12}


def token_lens(tok, d):
    out = []
    for ctx, conts in zip(d["ctx"], d["cont"]):
        c = ctx.rstrip()
        sp = ctx[len(c):]
        nc = len(tok(c)["input_ids"])
        out.append([len(tok(c + sp + x)["input_ids"]) - nc for x in conts])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="audit_recompute_metrics.json")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    report, worst = [], {}
    for fam, (basedir, evald, label, prefix, hub) in FAM.items():
        tok = AutoTokenizer.from_pretrained(hub, local_files_only=True)
        for task in TASKS:
            bs = 4 if task == "boolq" else 16
            cfg = f"bs{bs}_fp16_sdpa/run1"
            base_d = R / basedir / task / label / "fp" / cfg
            q_d = R / evald / task / f"{prefix}-gptq_s0" / "prequant_triton" / cfg
            b, q = read(base_d, task), read(q_d, task)
            assert b["id"] == q["id"] and b["tgt"] == q["tgt"], "items do not line up"
            assert [h[:1] + h[2:] for h in b["hash"]] == [h[:1] + h[2:] for h in q["hash"]] and [h[1] for h in b["hash"]] == [h[1] for h in q["hash"]]
            harness = json.loads((base_d / "results.json").read_text())["results"][task]
            pipe = json.loads((R / evald / "_analysis" / task / f"matched_bs{bs}" / "analysis.json").read_text())
            names = pipe["labels"]
            ia = next(i for i, n in enumerate(names) if "/fp/" in n)
            ib = next(i for i, n in enumerate(names) if "gptq_s0" in n)
            pair = pipe["pairs"].index([ia, ib])
            row = {"family": fam, "task": task, "cell": f"bs{bs}", "n": len(b["id"])}
            tl = token_lens(tok, b)
            for mode in ("raw", "token"):
                f = (lambda d: d["ll"]) if mode == "raw" else (lambda d: [[l / t for l, t in zip(ls, ts)] for ls, ts in zip(d["ll"], tl)])
                cb, cq = calibration(f(b), b["tgt"]), calibration(f(q), q["tgt"])
                fl = flips(cb, cq)
                res = next(x for x in pipe["results"] if x["mode"] == mode)
                pm = {k: res["runs"][ia][k]["est"] for k in ("acc", "ece_em", "ece_l2db_sqrt", "ace", "brier", "nll")}
                pq = {k: res["runs"][ib][k]["est"] for k in pm}
                pp = {k: res["pairs"][pair][k]["est"] for k in ("n10", "n01", "flips", "allflips", "kl")}
                d = {}
                for k in pm:
                    row[f"{mode}.base.{k}"] = (cb[k], pm[k])
                    row[f"{mode}.gptq.{k}"] = (cq[k], pq[k])
                for k in pp:
                    row[f"{mode}.pair.{k}"] = (fl[k], pp[k])
                row[f"{mode}.net_ok"] = fl["net_ok"]
                for k, v in row.items():
                    if isinstance(v, tuple):
                        worst[k.split(".")[-1]] = max(worst.get(k.split(".")[-1], 0.0), abs(v[0] - v[1]))
            lens = [[len(c) - 1 if c.startswith(" ") else len(c) for c in cs] for cs in b["cont"]]
            norm_pred = [int(np.argmax([l / m for l, m in zip(ls, ms)])) for ls, ms in zip(b["ll"], lens)]
            row["acc_vs_harness"] = (float(np.mean([float(int(np.argmax(l)) == t) for l, t in zip(b["ll"], b["tgt"])])), harness["acc,none"])
            if "acc_norm,none" in harness:
                row["accnorm_vs_harness"] = (float(np.mean([float(p == t) for p, t in zip(norm_pred, b["tgt"])])), harness["acc_norm,none"])
            report.append(row)
            print(fam, task, "acc me/harness %.6f / %.6f" % row["acc_vs_harness"],
                  "| acc_norm", ("%.6f / %.6f" % row["accnorm_vs_harness"]) if "accnorm_vs_harness" in row else "n/a",
                  "| raw ECE %.6f/%.6f debiased %.6f/%.6f ACE %.6f/%.6f" % (*row["raw.base.ece_em"], *row["raw.base.ece_l2db_sqrt"], *row["raw.base.ace"]),
                  "| drops %d/%d leap %d/%d all %d/%d KL %.6f/%.6f net_ok %s" % (*row["raw.pair.n10"], *row["raw.pair.n01"], *row["raw.pair.allflips"], *row["raw.pair.kl"], row["raw.net_ok"]), flush=True)
    print("largest |recomputed - pipeline| per metric:", {k: float(f"{v:.3g}") for k, v in worst.items()})
    Path(a.out).write_text(json.dumps({"worst_abs_diff": worst, "rows": report}, indent=1, default=float))


if __name__ == "__main__":
    main()
