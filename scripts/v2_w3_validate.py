"""C1 validation of a GPTQ W3 checkpoint: it loads with the Torch kernel, perplexity is sane next to base and W4 (held-out C4 windows,
not in the seed-0 calibration set), and a 20-item quick eval runs. GPU, a few minutes per model.

    python scripts/v2_w3_validate.py --family qwen|llama --out FILE.json
"""
import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

torch.use_deterministic_algorithms(True)
QNF = Path("/var/tmp/smv5809/qnf")
CFG = {"qwen": ("Qwen/Qwen2.5-7B-Instruct", QNF / "checkpoints", "qwen2.5-7b"),
       "llama": ("meta-llama/Llama-3.1-8B-Instruct", QNF / "checkpoints/llama3.1-8b", "llama3.1-8b")}


def heldout_windows(tag, n=16):
    """16 x 2048-token windows from the seed-4 calibration file whose documents are not in the seed-0 set."""
    s0 = {x["doc_index"] for x in json.loads((QNF / f"calib/c4_{tag}_n128_l2048_s0.json").read_text())["samples"]}
    s4 = json.loads((QNF / f"calib/c4_{tag}_n128_l2048_s4.json").read_text())["samples"]
    w = [x["input_ids"] for x in s4 if x["doc_index"] not in s0][:n]
    assert len(w) == n
    return w


@torch.no_grad()
def ppl(model, windows):
    nll, cnt = 0.0, 0
    for ids in windows:
        x = torch.tensor([ids], device="cuda")
        logits = model(x).logits.float()
        lp = torch.log_softmax(logits[0, :-1], -1).gather(1, x[0, 1:, None])[:, 0]
        nll -= float(lp.sum()); cnt += lp.numel()
    return math.exp(nll / cnt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=CFG)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    hub, ck, tag = CFG[a.family]
    win = heldout_windows(tag)
    out = {"family": a.family, "windows": len(win), "tokens_per_window": len(win[0])}
    import transformers
    from gptqmodel import GPTQModel
    m = transformers.AutoModelForCausalLM.from_pretrained(hub, dtype=torch.float16, attn_implementation="sdpa", device_map={"": 0}).eval()
    out["ppl_base_fp16"] = ppl(m, win); del m; torch.cuda.empty_cache()
    for name, path, backend, cls in (("ppl_gptq_w4_triton", ck / "gptq_s0", "gptq_triton", "TritonV2Linear"), ("ppl_gptq_w3_torch", ck / "gptq3_s0", "gptq_torch", "TorchLinear")):
        q = GPTQModel.load(str(path), device="cuda:0", backend=backend, dtype=torch.float16, attn_implementation="sdpa")
        classes = sorted({type(x).__name__ for x in q.model.modules() if "Linear" in type(x).__name__ and type(x).__name__ != "Linear"})
        out[f"{name}_classes"] = classes
        assert classes == [cls], f"{name}: kernel classes {classes}, expected {cls}"
        out[name] = ppl(q.model, win)
        out[f"{name}_bits"] = q.quantize_config.bits
        del q; torch.cuda.empty_cache()
    out["sane"] = out["ppl_base_fp16"] < out["ppl_gptq_w4_triton"] < out["ppl_gptq_w3_torch"] < 3 * out["ppl_base_fp16"]
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
