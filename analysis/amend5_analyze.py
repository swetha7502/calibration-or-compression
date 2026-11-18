"""Amendment 5 (EXPLORATORY; docs/amendment5.md): the Amendment 4 analysis applied unchanged to Llama-3.1-8B-Instruct.

    python analysis/amend5_analyze.py --out DIR [--B 10000]

Identical code path: analysis/amend4_analyze.py (imported, not modified); only the run paths differ. T0 = the main study's registered
Llama reference cells; T1-T4 and F1-F5 = amendment_5 runs. Writes amend5_analysis.json (same format as amend4_analysis.json).
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import amend4_analyze as A  # noqa: E402

LABEL, PREFIX = "meta-llama__Llama-3.1-8B-Instruct", "llama3.1-8b"


def tail(v, task):
    c = f"bs{A.bs(task)}_fp16_sdpa/run1"
    return {"base": f"{LABEL}/fp/{c}", "bnb4": f"{LABEL}/bnb4/{c}", "gptq": f"{PREFIX}-gptq_s0/prequant_triton/{c}",
            "awq": f"{PREFIX}-awq_s0/prequant/{c}"}[v]


def run_path(v, cond, task, root=A.R):
    if cond == "t0":
        return root / ("overnight_2" if v == "base" else "eval_quant_llama") / task / tail(v, task), task
    name = f"amend4_{task}_{cond}" if cond.startswith("t") else task
    p = root / "amendment_5" / cond / task / tail(v, task)
    b = A.bs(task)
    half = Path(str(p).replace(f"/bs{b}_", f"/bs{b // 2}_"))
    if not (p / "metadata.json").exists() and (half / "metadata.json").exists():
        return half, name          # pre-specified half-batch fallback after two OOMs (amendment5.md section 3), flagged in the report
    return p, name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    A.run_path = run_path          # the only change: where the runs are
    res = {}
    for t in A.TASKS:
        res[t] = {m: A.analyze_task(t, m, a.B, a.seed) for m in ("token", "raw")}
        print(t, "done", flush=True)
    A.add_holm_and_verdicts(res)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "amend5_analysis.json").write_text(json.dumps(res, indent=1))
    print("wrote", Path(a.out) / "amend5_analysis.json")


if __name__ == "__main__":
    main()
