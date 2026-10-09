"""Synthetic GPTQ kernel correctness on this GPU (no model is quantized; one random layer per shape).

For each shape (Qwen2.5-7B layer dims) and act-order setting: random fp16 W -> 4-bit sym RTN codes, group 128
(scales rounded to fp16 so the dequantized weight W_hat is exact) -> packed once with GPTQModel's packer ->
the same buffers loaded into each kernel (exllamav2, triton, marlin, torch) via gptqmodel_post_init.
Reference: fp32 X @ W_hat^T. Reported per kernel and #rows M of X:
  max_abs  max |y - ref|        rel  ||y - ref||_F / ||ref||_F
  det / distinct / repeat_max_abs   N_REPEAT identical calls: all bit-identical? #distinct outputs, max spread
A plain fp16 cuBLAS matmul X @ W_hat^T is shown as `dense_fp16` (the error floor of fp16 arithmetic alone).

    uv run --frozen python src/check_gptq_kernels.py [--out results/_checks/gptq_kernels.json]
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # HARD RULE, before CUDA init

import argparse
import json
import sys

import torch

torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32 = False

from gptqmodel.nn_modules.qlinear.exllamav2 import ExllamaV2Linear  # noqa: E402
from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear  # noqa: E402
from gptqmodel.nn_modules.qlinear.torch import TorchLinear  # noqa: E402
from gptqmodel.nn_modules.qlinear.tritonv2 import TritonV2Linear  # noqa: E402
from gptqmodel.utils.model import gptqmodel_post_init  # noqa: E402

KERNELS = {"exllamav2": ExllamaV2Linear, "triton": TritonV2Linear, "marlin": MarlinLinear, "torch": TorchLinear}
SHAPES = [(3584, 3584), (3584, 18944), (18944, 3584)]  # (in K, out N): attn proj, MLP up/gate, MLP down
ROWS = (1, 16, 128)
BITS, GROUP = 4, 128
N_REPEAT = 10  # determinism: distinct outputs over N_REPEAT identical calls


def make_codes(K, N, desc_act, gen):
    """-> W_hat (N, K) fp32 exact, scales/zeros (N, G) fp32, g_idx (K,) int32."""
    W = torch.randn(N, K, generator=gen) * 0.02
    G = K // GROUP
    if desc_act:  # act-order: groups follow a random permutation of the input channels
        perm = torch.randperm(K, generator=gen)
        g_idx = torch.empty(K, dtype=torch.int32)
        g_idx[perm] = (torch.arange(K) // GROUP).to(torch.int32)
    else:
        g_idx = (torch.arange(K) // GROUP).to(torch.int32)
    maxq, zero = 2 ** BITS - 1, 2 ** (BITS - 1)
    absmax = torch.zeros(N, G).scatter_reduce(1, g_idx.long().expand(N, K), W.abs(), "amax")
    scales = (absmax / (maxq - zero)).clamp_min(1e-6).half().float()  # fp16-exact scales
    zeros = torch.full((N, G), float(zero))
    s_k, z_k = scales[:, g_idx.long()], zeros[:, g_idx.long()]
    q = torch.clamp(torch.round(W / s_k + z_k), 0, maxq)
    W_hat = (q - z_k) * s_k
    return W_hat, scales, zeros, g_idx


def build(cls, K, N, desc_act, packed, dev):
    m = cls(bits=BITS, group_size=GROUP, sym=True, desc_act=desc_act, in_features=K, out_features=N,
            bias=False, pack_dtype=torch.int32, register_buffers=True)
    for name in ("qweight", "qzeros", "scales", "g_idx"):
        getattr(m, name).copy_(packed[name])
    holder = torch.nn.Module()
    holder.layer = m
    holder.to(dev)
    gptqmodel_post_init(holder, use_act_order=desc_act)
    # Return the HOLDER: it owns the ExLlamaV2 scratch space (holder.device_tensors) that the kernel's handle
    # points to. Returning only the layer frees the scratch -> illegal memory access on the dequant path.
    return holder.eval()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    dev = torch.device("cuda:0")
    print(f"GPU {torch.cuda.get_device_name(0)} sm_{''.join(map(str, torch.cuda.get_device_capability(0)))}  "
          f"torch {torch.__version__}  deterministic={torch.are_deterministic_algorithms_enabled()}")
    gen = torch.Generator().manual_seed(0)
    rows_out = []
    for desc_act in (False, True):
        for K, N in SHAPES:
            W_hat, scales, zeros, g_idx = make_codes(K, N, desc_act, gen)
            packer = TorchLinear(bits=BITS, group_size=GROUP, sym=True, desc_act=desc_act, in_features=K,
                                 out_features=N, bias=False, pack_dtype=torch.int32, register_buffers=True)
            lin = torch.nn.Linear(K, N, bias=False)
            lin.weight.data = W_hat.clone()
            packer.pack(lin, scales, zeros, g_idx)
            packed = {n: getattr(packer, n).detach().clone() for n in ("qweight", "qzeros", "scales", "g_idx")}
            Wd = W_hat.to(dev)
            for M in ROWS:
                X = (torch.randn(M, K, generator=gen)).half().to(dev)
                ref = X.float() @ Wd.T
                cands = {"dense_fp16": lambda X=X: X @ Wd.half().T}
                for kname, cls in KERNELS.items():
                    try:
                        mod = build(cls, K, N, desc_act, packed, dev)
                        cands[kname] = lambda X=X, mod=mod: mod.layer(X)
                    except Exception as e:  # noqa: BLE001
                        cands[kname] = e
                for kname, fn in cands.items():
                    rec = {"desc_act": desc_act, "K": K, "N": N, "M": M, "kernel": kname}
                    if isinstance(fn, Exception):
                        rec["error"] = f"build: {type(fn).__name__}: {str(fn)[:200]}"
                    else:
                        try:
                            with torch.no_grad():
                                ys = [fn() for _ in range(N_REPEAT)]
                            y1 = ys[0]
                            d = y1.float() - ref
                            distinct = len({y.cpu().numpy().tobytes() for y in ys})
                            spread = max((y.float() - y1.float()).abs().max().item() for y in ys)
                            rec.update(max_abs=d.abs().max().item(), rel=(d.norm() / ref.norm()).item(),
                                       det=distinct == 1, n_distinct=distinct, repeat_max_abs=spread,
                                       nonfinite=int((~torch.isfinite(y1)).sum()))
                        except Exception as e:  # noqa: BLE001
                            rec["error"] = f"forward: {type(e).__name__}: {str(e)[:200]}"
                    rows_out.append(rec)
                    if "error" in rec:
                        line = rec["error"]
                    else:
                        line = (f"max_abs={rec['max_abs']:.3e} rel={rec['rel']:.3e} det={rec['det']} "
                                f"distinct={rec['n_distinct']}/{N_REPEAT} repeat_max_abs={rec['repeat_max_abs']:.2e} "
                                f"nonfinite={rec['nonfinite']}")
                    print(f"  act_order={str(desc_act):5s} K={K:5d} N={N:5d} M={M:3d}  {kname:10s} {line}")
                    sys.stdout.flush()
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "rows": rows_out}, f, indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
