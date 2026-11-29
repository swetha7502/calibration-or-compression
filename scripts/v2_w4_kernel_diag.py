"""Diagnostic: perplexity of the GPTQ W4 checkpoint with the Triton vs the Torch kernel, on 2048- and 512-token held-out windows.

    python scripts/v2_w4_kernel_diag.py --family llama|qwen --out FILE.json
"""
import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

torch.use_deterministic_algorithms(True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_w3_validate as W  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    hub, ck, tag = W.CFG[a.family]
    win = W.heldout_windows(tag)
    short = [w[:512] for w in win]
    from gptqmodel import GPTQModel
    out = {}
    for backend in ("gptq_triton", "gptq_torch"):
        q = GPTQModel.load(str(ck / "gptq_s0"), device="cuda:0", backend=backend, dtype=torch.float16, attn_implementation="sdpa")
        out[backend] = {"classes": sorted({type(x).__name__ for x in q.model.modules() if "Linear" in type(x).__name__ and type(x).__name__ != "Linear"}),
                        "ppl_2048": W.ppl(q.model, win), "ppl_512": W.ppl(q.model, short)}
        print(backend, out[backend], flush=True)
        del q; torch.cuda.empty_cache()
    import transformers
    m = transformers.AutoModelForCausalLM.from_pretrained(hub, dtype=torch.float16, attn_implementation="sdpa", device_map={"": 0}).eval()
    out["base_ppl_512"] = W.ppl(m, short)
    print("base 512", out["base_ppl_512"])
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
