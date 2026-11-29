"""Step 5: perplexity of the public hugging-quants/Meta-Llama-3.1-8B-Instruct-GPTQ-INT4 (desc_act True, damp 0.1) with the same windows and
function as scripts/v3_ppl_diag.py (with and without BOS; 128-2048 tokens; Triton kernel).

    python scripts/v3_ref_ppl.py --out FILE.json
"""
import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.use_deterministic_algorithms(True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_w3_validate as W  # noqa: E402
import v3_ppl_diag as D  # noqa: E402

REF = "/var/tmp/smv5809/qnf/results/v3_ppl_diag/ref_ckpt"   # symlinked weights of hugging-quants f184d2b; config: is_marlin_format -> format=gptq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from gptqmodel import GPTQModel
    win = W.heldout_windows("llama3.1-8b")
    m = GPTQModel.load(REF, device="cuda:0", backend="gptq_triton", dtype=torch.float16, attn_implementation="sdpa").model
    res = {"classes": sorted({type(x).__name__ for x in m.modules() if "Linear" in type(x).__name__ and type(x).__name__ != "Linear"})}
    for bos in (False, True):
        res["bos" if bos else "nobos"] = {str(L): float(math.exp(np.concatenate([D.token_losses(m, w[:L], bos) for w in win]).mean())) for L in D.LENS}
    Path(a.out).write_text(json.dumps(res, indent=1)); print(json.dumps(res))


if __name__ == "__main__":
    main()
