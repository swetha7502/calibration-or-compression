"""Diagnostic: held-out perplexity (512-token windows) for every Llama / Qwen W4 GPTQ seed and AWQ seed 0.

    python scripts/v2_ppl_checkpoints.py --family llama --out FILE.json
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
    short = [w[:512] for w in W.heldout_windows(tag)]
    from gptqmodel import GPTQModel
    import transformers
    out = {}
    for s in range(5):
        q = GPTQModel.load(str(ck / f"gptq_s{s}"), device="cuda:0", backend="gptq_triton", dtype=torch.float16, attn_implementation="sdpa")
        out[f"gptq_s{s}"] = W.ppl(q.model, short); print(f"gptq_s{s}", out[f"gptq_s{s}"], flush=True)
        del q; torch.cuda.empty_cache()
    m = transformers.AutoModelForCausalLM.from_pretrained(str(ck / "awq_s0"), dtype=torch.float16, attn_implementation="sdpa", device_map={"": 0}).eval()
    out["awq_s0"] = W.ppl(m, short); print("awq_s0", out["awq_s0"], flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
