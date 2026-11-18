"""Recompute 2 random rows of Table 1 (AllFlips and correctness versions) and 2 of Table 2 from the raw per-item logs.
Uses only the raw samples_*.jsonl files (scoring helpers from analysis/amend4_checks_verify.py, which does not use the pipeline code)
and the registered run directories for the hardware floor.

    /var/tmp/smv5809/qnf/venv/bin/python paper_assets/verify_tables.py
"""
import itertools
import json
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "analysis"))
import amend4_checks_verify as V  # noqa: E402  (raw-log readers only)

FAM = {"Qwen2.5-7B": "qwen", "Llama-3.1-8B": "llama"}
CHECKS = {"qwen": V.R / "amendment_4/_checks_partA/checks_qwen.json", "llama": V.R / "amendment_5/_analysis/checks_llama.json"}
UNITS = {"qwen": V.R / "eval_quant/_prereg/units_qwen.json", "llama": V.R / "eval_quant_llama/_prereg/units_llama.json"}
GRID = {"qwen": ("overnight_1", "eval_quant", ["sdpa"]), "llama": ("overnight_2", "eval_quant_llama", ["sdpa", "eager"])}
DRAWS = V.SRC["A"] + V.SRC["B"]


def per_run(fam, tok, v, d, task):
    p, name = V.path(fam, v, d, task)
    ss = V.samples(p, name)
    out = []
    for s in ss:
        sc = V.scores(s, tok)
        c, b, n = V.item_metrics(sc, int(s["target"]))
        out.append((max(range(len(sc)), key=lambda k: (sc[k], -k)), c, b, n))
    return out


def registered_floor(fam, tok, task):
    base_root, q_root, attns = GRID[fam]
    c = V.CFG[fam]
    grid = (4, 1) if task == "boolq" else (32, 16, 4, 1)
    groups = {"base": [V.R / base_root / task / c["label"] / "fp" / f"bs{b}_fp16_{a}" / "run1" for a in attns for b in grid]}
    for name, tail in (("gptq", f"{c['prefix']}-gptq_s0/prequant_triton"), ("awq", f"{c['prefix']}-awq_s0/prequant"), ("bnb4", f"{c['label']}/bnb4")):
        groups[name] = [V.R / q_root / task / tail / f"bs{b}_fp16_sdpa" / "run1" for b in grid]
    rates = []
    for dirs in groups.values():
        preds = [[max(range(len(sc)), key=lambda k: (sc[k], -k)) for sc in (V.scores(s, tok) for s in V.samples(d, task))] for d in dirs]
        for x, y in itertools.combinations(preds, 2):
            rates.append(float(np.mean([a != b for a, b in zip(x, y)])))
    return float(np.percentile(rates, 95))


def main():
    from transformers import AutoTokenizer
    rng = random.Random(20261118)
    lines, ok = [], True
    for model, fam in FAM.items():
        ck = json.loads(CHECKS[fam].read_text())
        tok = AutoTokenizer.from_pretrained(V.CFG[fam]["tok"], local_files_only=True)
        task, m = rng.choice(V.TASKS), rng.choice(V.METHODS)
        runs = {(v, d): per_run(fam, tok, v, d, task) for v in ("base", m) for d in DRAWS}
        n = len(runs[("base", "t0")])
        # Table 1 row (both flip definitions, both sources) + bootstrap CI of the compression median with the same index sequence
        for kind, col in (("allflips", 0), ("flips", 1)):
            for src in "AB":
                conds = V.SRC[src]
                cvec = np.stack([[a[col] != b[col] for a, b in zip(runs[("base", d)], runs[(m, d)])] for d in conds], 1).astype(float)
                nvec = np.stack([[a[col] != b[col] for a, b in zip(runs[(v, x)], runs[(v, y)])] for v in ("base", m) for x, y in itertools.combinations(conds, 2)], 1).astype(float)
                rr = np.random.default_rng(0)
                reps = []
                for _ in range(40):
                    idx = rr.integers(0, n, size=(250, n))
                    reps.append(np.median(cvec[idx].mean(1), 1))
                reps = np.concatenate(reps)
                mine = {"comp_median": float(np.median(cvec.mean(0))), "lo": float(np.percentile(reps, 2.5)), "hi": float(np.percentile(reps, 97.5)),
                        "noise_median": float(np.median(nvec.mean(0))), "noise_max": float(nvec.mean(0).max())}
                js = ck["tasks"][task]["cells"][f"full|{src}|{m}|{kind}"]
                ref = {"comp_median": js["comp_median"]["est"], "lo": js["comp_median"]["lo"], "hi": js["comp_median"]["hi"],
                       "noise_median": js["noise_median"]["est"], "noise_max": js["noise_max"]["est"]}
                good = all(abs(mine[k] - ref[k]) < 1e-9 for k in mine)
                ok &= good
                lines.append(f"Table 1 ({kind}) {model} {task} {m} {'templates' if src == 'A' else 'few-shot'}: compression {100 * mine['comp_median']:.2f} [{100 * mine['lo']:.2f}, {100 * mine['hi']:.2f}], "
                             f"noise {100 * mine['noise_median']:.2f}/{100 * mine['noise_max']:.2f} vs table source {100 * ref['comp_median']:.2f} [{100 * ref['lo']:.2f}, {100 * ref['hi']:.2f}], "
                             f"{100 * ref['noise_median']:.2f}/{100 * ref['noise_max']:.2f}: {'match' if good else 'MISMATCH'}")
        hf = registered_floor(fam, tok, task)
        reg = json.loads(UNITS[fam].read_text())["tasks"][task]["modes"]["token"]["floors"]["allflips"]
        good = abs(hf - reg) < 1e-12
        ok &= good
        lines.append(f"Table 1 {model} {task} hardware floor: recomputed from the registered batch/attention runs {100 * hf:.3f}% vs registered units file {100 * reg:.3f}%: {'match' if good else 'MISMATCH'}")
        # Table 2 row (a second random cell)
        task2, m2 = rng.choice(V.TASKS), rng.choice(V.METHODS)
        r2 = {(v, d): per_run(fam, tok, v, d, task2) for v in ("base", m2) for d in DRAWS}
        js = ck["tasks"][task2]["direction"][m2]
        for j, key in ((1, "correct"), (2, "brier"), (3, "nll")):
            dd = [np.mean([x[j] for x in r2[(m2, d)]]) - np.mean([x[j] for x in r2[("base", d)]]) for d in DRAWS]
            worse = sum(x < 0 for x in dd) if key == "correct" else None
            good = abs(np.mean(dd) - js[key]["est"]) < 1e-9 and (worse is None or worse == sum(x < 0 for x in js[key]["per_draw"]))
            ok &= good
            lines.append(f"Table 2 {model} {task2} {m2} Δ{key}: recomputed {np.mean(dd):+.6f}" + (f", draws worse {worse}/10" if worse is not None else "") +
                         f" vs table source {js[key]['est']:+.6f}: {'match' if good else 'MISMATCH'}")
    out = {"lines": lines, "all_ok": bool(ok)}
    (HERE / "verify_tables.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines)); print("ALL MATCH" if ok else "MISMATCH FOUND")


if __name__ == "__main__":
    main()
