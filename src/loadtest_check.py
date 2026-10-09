"""Load-test verdict for one quantized checkpoint vs the base model on the same items (eval env).

    python src/loadtest_check.py --method gptq|awq --quant RUN_DIR --base RUN_DIR

FAIL (exit 1) if: no results; any non-finite loglik; wrong load path (gptq: quant_method gptq with the
TritonV2Linear kernel; awq: quant_method compressed-tensors); or logliks bit-identical to the base model
(the quantization did nothing). Otherwise PASS, reporting quant vs base accuracy (token-mean = primary,
raw), mean KL(base || quant) under token-mean scoring, flips, and max |delta loglik| -- so a degenerate
(e.g. huge KL, accuracy collapse) quantization is visible at a glance.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402

TASK = "arc_easy"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", required=True, choices=("gptq", "awq"))
    p.add_argument("--quant", required=True, type=Path)
    p.add_argument("--base", required=True, type=Path)
    args = p.parse_args()
    tag = f"{args.method} {args.quant.parts[-4] if len(args.quant.parts) >= 4 else args.quant}"

    if not (args.quant / "metadata.json").exists():
        print(f"  !! LOAD TEST FAILED {tag}: no results ({args.quant})")
        sys.exit(1)
    m = json.loads((args.quant / "metadata.json").read_text())
    problems = []
    nf = sum(m["n_nonfinite_logliks"].values())
    if nf:
        problems.append(f"{nf} non-finite logliks")
    path_ok = {"gptq": m["quant_method"] == "gptq" and m["quant_linear_classes"] == ["TritonV2Linear"],
               "awq": m["quant_method"] == "compressed-tensors"}[args.method]
    if not path_ok:
        problems.append(f"unexpected load path quant_method={m['quant_method']} classes={m['quant_linear_classes']}")
    if not (args.base / "metadata.json").exists():
        problems.append(f"base-model load test missing ({args.base})")
    if problems:
        print(f"  !! LOAD TEST FAILED {tag}: " + "; ".join(problems))
        sys.exit(1)

    q, b = M.load_run(args.quant, TASK, with_tokens=True), M.load_run(args.base, TASK, with_tokens=True)
    if not np.array_equal(q["doc_ids"], b["doc_ids"]):
        print(f"  !! LOAD TEST FAILED {tag}: quant and base evaluated different items")
        sys.exit(1)
    if np.array_equal(q["lls"], b["lls"], equal_nan=True):
        print(f"  !! LOAD TEST FAILED {tag}: logliks bit-identical to the base model (quantization did nothing)")
        sys.exit(1)
    out = {}
    for mode in ("token", "raw"):
        iq, ib = M.per_item(q, mode), M.per_item(b, mode)
        pit = M.pair_items(ib, iq)
        out[mode] = {"acc_base": ib["correct"].mean(), "acc_quant": iq["correct"].mean(),
                     "kl": pit["kl"].mean(), "allflips": int(pit["allflips"].sum())}
    dll = float(np.nanmax(np.abs(np.where(q["mask"], q["lls"] - b["lls"], 0.0))))
    t, r = out["token"], out["raw"]
    print(f"  PASS {tag} vs base on {len(q['doc_ids'])} items: "
          f"acc token-mean {t['acc_quant']:.2f} (base {t['acc_base']:.2f}), raw {r['acc_quant']:.2f} (base {r['acc_base']:.2f}); "
          f"mean KL(base||quant) token-mean {t['kl']:.2e}, raw {r['kl']:.2e}; allflips {t['allflips']}; "
          f"max |dLL| {dll:.3g}; executed={m.get('executed_linears')}")


if __name__ == "__main__":
    main()
