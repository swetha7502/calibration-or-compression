"""Diagnose the Llama GPTQ-W4 perplexity anomaly (GPU; no checkpoint or result is modified).

    python scripts/v3_ppl_diag.py --out DIR

1. Perplexity on the held-out C4 windows (16 x 2048 tokens, documents not in the seed-0 calibration set) at context lengths 128 / 512 /
   1024 / 2048, WITHOUT a BOS token (as in the earlier check) and WITH BOS prepended (as lm-eval does for Llama), for base, GPTQ-W4 seeds
   0-4 (Triton), GPTQ-W3 (Torch), AWQ-W4 s0. Per-position mean loss (2048 tokens) for every model, both variants.
2. Hidden states of every decoder layer (5 windows, 2048 tokens): max |activation|, inf/NaN count, and relative error vs base, for base,
   W4 s0, W3; no-BOS and BOS. Then fp32: base and W4 s0 (Torch kernel, float32 compute) perplexity at 2048 tokens.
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

CK = Path("/var/tmp/smv5809/qnf/checkpoints/llama3.1-8b")
HUB = "meta-llama/Llama-3.1-8B-Instruct"
BOS = 128000
LENS = (128, 512, 1024, 2048)


def load(name, dtype=torch.float16):
    from gptqmodel import GPTQModel
    import transformers
    if name == "base":
        return transformers.AutoModelForCausalLM.from_pretrained(HUB, dtype=dtype, attn_implementation="sdpa", device_map={"": 0}).eval()
    if name == "awq_s0":
        return transformers.AutoModelForCausalLM.from_pretrained(str(CK / "awq_s0"), dtype=dtype, attn_implementation="sdpa", device_map={"": 0}).eval()
    backend = "gptq_torch" if (name == "gptq3_s0" or dtype == torch.float32) else "gptq_triton"
    return GPTQModel.load(str(CK / name), device="cuda:0", backend=backend, dtype=dtype, attn_implementation="sdpa").model


@torch.no_grad()
def token_losses(model, ids, bos):
    """Per-position NLL of window tokens 1..L-1 (no BOS) or 0..L-1 with BOS prepended (so the same text tokens are scored)."""
    x = torch.tensor([[BOS] + ids if bos else ids], device="cuda")
    lp = torch.log_softmax(model(x).logits.float()[0, :-1], -1)
    nll = -lp.gather(1, x[0, 1:, None])[:, 0]
    return (nll[1:] if bos else nll).cpu().numpy()      # score text tokens 2..L-1 in both cases (same targets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    win = W.heldout_windows("llama3.1-8b")
    res = {"ppl": {}, "curves": {}, "hidden": {}, "fp32": {}}
    for name in ("base", "gptq_s0", "gptq_s1", "gptq_s2", "gptq_s3", "gptq_s4", "gptq3_s0", "awq_s0"):
        m = load(name)
        for bos in (False, True):
            tag = f"{name}|{'bos' if bos else 'nobos'}"
            res["ppl"][tag] = {}
            for L in LENS:
                ls = np.concatenate([token_losses(m, w[:L], bos) for w in win])
                res["ppl"][tag][str(L)] = float(math.exp(ls.mean()))
            curve = np.mean([token_losses(m, w, bos) for w in win], 0)
            res["curves"][tag] = curve.tolist()
            print(tag, {k: round(v, 3) for k, v in res["ppl"][tag].items()}, flush=True)
        if name in ("base", "gptq_s0", "gptq3_s0"):
            for bos in (False, True):
                hs = []
                with torch.no_grad():
                    for w in win[:5]:
                        x = torch.tensor([[BOS] + w if bos else w], device="cuda")
                        o = m(x, output_hidden_states=True)
                        hs.append([h[0].float().cpu() for h in o.hidden_states])
                torch.save(hs, out / f"hidden_{name}_{'bos' if bos else 'nobos'}.pt")
                res["hidden"][f"{name}|{'bos' if bos else 'nobos'}"] = {
                    "max_abs": [float(max(h[l].abs().max() for h in hs)) for l in range(len(hs[0]))],
                    "nonfinite": [int(sum((~torch.isfinite(h[l])).sum() for h in hs)) for l in range(len(hs[0]))],
                    "max_abs_pos0": [float(max(h[l][0].abs().max() for h in hs)) for l in range(len(hs[0]))],
                    "max_abs_pos_gt0": [float(max(h[l][1:].abs().max() for h in hs)) for l in range(len(hs[0]))]}
        del m; torch.cuda.empty_cache()
    for name in ("gptq_s0", "gptq3_s0"):          # relative hidden-state error vs base, per layer
        for b in ("nobos", "bos"):
            base = torch.load(out / f"hidden_base_{b}.pt"); q = torch.load(out / f"hidden_{name}_{b}.pt")
            res["hidden"][f"{name}|{b}"]["rel_err_vs_base"] = [float(np.mean([((qq[l] - bb[l]).norm() / bb[l].norm()).item() for qq, bb in zip(q, base)])) for l in range(len(base[0]))]
            res["hidden"][f"{name}|{b}"]["rel_err_vs_base_excl_pos0"] = [float(np.mean([((qq[l][1:] - bb[l][1:]).norm() / bb[l][1:].norm()).item() for qq, bb in zip(q, base)])) for l in range(len(base[0]))]
    for name in ("base", "gptq_s0"):
        try:
            m = load(name, torch.float32)
            for bos in (False, True):
                ls = np.concatenate([token_losses(m, w, bos) for w in win])
                res["fp32"][f"{name}|{'bos' if bos else 'nobos'}"] = float(math.exp(ls.mean()))
            print("fp32", name, res["fp32"], flush=True)
            del m; torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            res["fp32"][f"{name}|error"] = f"{type(e).__name__}: {str(e)[:300]}"
            print("fp32", name, "failed", res["fp32"][f"{name}|error"], flush=True)
            torch.cuda.empty_cache()
    for f in out.glob("hidden_*.pt"):
        f.unlink()
    (out / "v3_ppl_diag.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
