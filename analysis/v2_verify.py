"""B1 / B2 checks for the v2 analysis. Independent of analysis/v2_analyze.py and src/metrics.py (raw-log readers from
analysis/amend4_checks_verify.py).

    python analysis/v2_verify.py --dir ANALYSIS_DIR --out FILE.json

B1: 2 random cells: A2 (compression median - base-noise median, point + 95% CI with the same index sequence), A3 (mean delta-acc and
sign-flip p over 10 draws, 95% CI), A4 (SD, range, sign reversals of per-draw delta-acc).
B2: per benchmark and draw, the base runs of Qwen and Llama have identical doc ids, identical prompt strings and continuations, and the
few-shot draws use identical exemplar ids (from each run's metadata); W3 runs (if present) likewise match their model's base runs.
"""
import argparse
import itertools
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import amend4_checks_verify as V  # noqa: E402

DRAWS = V.SRC["A"] + V.SRC["B"]


def path(fam, v, d, task):
    if v == "gptq3":
        b = 4 if task == "boolq" else 16
        pre = V.CFG[fam]["prefix"]
        name = task if (d == "t0" or d.startswith("f")) else f"amend4_{task}_{d}"
        return V.R / "v2_w3" / fam / d / task / f"{pre}-gptq3_s0" / "prequant_torch" / f"bs{b}_fp16_sdpa" / "run1", name
    return V.path(fam, v, d, task)


def preds(fam, tok, v, d, task):
    p, name = path(fam, v, d, task)
    out = []
    for s in V.samples(p, name):
        sc = V.scores(s, tok)
        out.append((max(range(len(sc)), key=lambda k: (sc[k], -k)), V.item_metrics(sc, int(s["target"]))[0]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    lines, ok = [], True
    rng = random.Random(20261119)
    for fam in ("qwen", "llama"):
        tok = AutoTokenizer.from_pretrained(V.CFG[fam]["tok"], local_files_only=True)
        task = rng.choice(V.TASKS)
        js = json.loads((Path(a.dir) / f"v2_{fam}_{task}.json").read_text())
        m = rng.choice([x for x in js["variants"] if x != "base"])
        src = rng.choice("AB")
        P = {(v, d): preds(fam, tok, v, d, task) for v in ("base", m) for d in DRAWS}
        n = len(P[("base", "t0")])
        conds = V.SRC[src]
        comp = np.stack([[x[0] != y[0] for x, y in zip(P[("base", d)], P[(m, d)])] for d in conds], 1).astype(float)
        bpair = np.stack([[x[0] != y[0] for x, y in zip(P[("base", u)], P[("base", w)])] for u, w in itertools.combinations(conds, 2)], 1).astype(float)
        dacc = np.stack([[y[1] - x[1] for x, y in zip(P[("base", d)], P[(m, d)])] for d in DRAWS], 1).astype(float)
        rr = np.random.default_rng(0)
        S, D = [], []
        for _ in range(40):
            idx = rr.integers(0, n, size=(250, n))
            S.append(np.median(comp[idx].mean(1), 1) - np.median(bpair[idx].mean(1), 1))
            D.append(dacc[idx].mean(1).mean(1))
        S, D = np.concatenate(S), np.concatenate(D)
        a2 = js["stats"][f"{m}|{src}|comp_minus_base_median"]
        mine = (float(np.median(comp.mean(0)) - np.median(bpair.mean(0))), float(np.percentile(S, 2.5)), float(np.percentile(S, 97.5)))
        good = all(abs(x - y) < 1e-9 for x, y in zip(mine, (a2["est"], a2["lo"], a2["hi"])))
        ok &= good
        lines.append(f"B1 A2 {fam} {task} {m} source {src}: {100 * mine[0]:+.3f} [{100 * mine[1]:+.3f}, {100 * mine[2]:+.3f}] pp vs analysis {100 * a2['est']:+.3f} [{100 * a2['lo']:+.3f}, {100 * a2['hi']:+.3f}]: {'match' if good else 'MISMATCH'}")
        per = dacc.mean(0)
        signs = np.array(list(itertools.product((1, -1), repeat=10)))
        p = float(np.mean(np.abs((signs * per).mean(1)) >= abs(per.mean()) - 1e-15))
        a3 = js["stats"][f"{m}|all|d_correct"]
        good = abs(per.mean() - a3["est"]) < 1e-9 and abs(p - a3["p_signflip"]) < 1e-12 and abs(np.percentile(D, 2.5) - a3["lo"]) < 1e-9 and abs(np.percentile(D, 97.5) - a3["hi"]) < 1e-9
        ok &= good
        lines.append(f"B1 A3 {fam} {task} {m}: Δacc {100 * per.mean():+.3f} pp [{100 * np.percentile(D, 2.5):+.3f}, {100 * np.percentile(D, 97.5):+.3f}], sign-flip p {p:.4f} vs analysis {100 * a3['est']:+.3f} [{100 * a3['lo']:+.3f}, {100 * a3['hi']:+.3f}], p {a3['p_signflip']:.4f}: {'match' if good else 'MISMATCH'}")
        jd = [js["per_draw"][m][d]["d_correct"] for d in DRAWS]
        rev_mine = int(sum(np.sign(x) == -np.sign(per.mean()) and x != 0 for x in per)); rev_js = int(sum(np.sign(x) == -np.sign(np.mean(jd)) and x != 0 for x in jd))
        good = np.allclose(per, jd, atol=1e-12) and rev_mine == rev_js
        ok &= good
        lines.append(f"B1 A4 {fam} {task} {m}: per-draw Δacc SD {100 * per.std(ddof=1):.3f} pp, range {100 * np.ptp(per):.3f} pp, opposite-sign draws {rev_mine} vs analysis per-draw values (SD {100 * np.std(jd, ddof=1):.3f}, {rev_js}): {'match' if good else 'MISMATCH'}")
    # B2
    for task in V.TASKS:
        same_ids = same_prompts = same_ex = True
        for d in DRAWS:
            rows = {}
            for fam in ("qwen", "llama"):
                p, name = path(fam, "base", d, task)
                rows[fam] = [(s["doc_id"], s["arguments"], s["target"]) for s in V.samples(p, name)]
                md = json.loads((p / "metadata.json").read_text())
                rec = (md.get("amendment_5") or md.get("amendment_4") or md.get("amendment_3") or {}).get("condition") or {}
                ex = rec.get("exemplar_ids") or rec.get("tasks", {}).get(task, {}).get("exemplar_ids")
                rows[fam + "_ex"] = ex
            same_ids &= [r[0] for r in rows["qwen"]] == [r[0] for r in rows["llama"]]
            same_prompts &= all(x[1] == y[1] and x[2] == y[2] for x, y in zip(rows["qwen"], rows["llama"]))
            if d.startswith("f"):
                same_ex &= rows["qwen_ex"] == rows["llama_ex"] and rows["qwen_ex"] is not None
        w3 = []
        for fam in ("qwen", "llama"):
            p3, n3 = path(fam, "gptq3", "t2", task)
            if (p3 / "metadata.json").exists():
                pb, nb = path(fam, "base", "t2", task)
                w3.append(f"{fam} W3 prompts = base: {[ (s['doc_id'], s['arguments']) for s in V.samples(p3, n3)] == [(s['doc_id'], s['arguments']) for s in V.samples(pb, nb)]}")
        good = same_ids and same_prompts and same_ex
        ok &= good
        lines.append(f"B2 {task}: Qwen vs Llama base runs, all 10 draws: identical doc ids {same_ids}, identical prompts + continuations + targets {same_prompts}, identical exemplar ids {same_ex}" + (f"; {'; '.join(w3)}" if w3 else ""))
    Path(a.out).write_text(json.dumps({"lines": lines, "all_ok": bool(ok)}, indent=1))
    print("\n".join(lines)); print("ALL CHECKS PASS" if ok else "SOME CHECK FAILED")


if __name__ == "__main__":
    main()
