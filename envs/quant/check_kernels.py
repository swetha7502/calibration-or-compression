"""Which GPTQModel GPTQ inference kernels validate (and JIT-build) on this GPU? No quantization, no model load.

    cd envs/quant && CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=7.5 uv run --frozen python check_kernels.py

For each kernel: GPTQModel's own validate() (which JIT-builds CUDA extensions where needed) and validate_device()
for 4-bit, group 128, sym, fp16, a 4096x4096 layer, with act-order off and on. Then asks GPTQModel's
auto-selector which kernel it would pick.
"""

import time
import traceback

import torch
from gptqmodel.nn_modules.qlinear.bitblas import BitblasLinear
from gptqmodel.nn_modules.qlinear.exllamav2 import ExllamaV2Linear
from gptqmodel.nn_modules.qlinear.machete import MacheteLinear
from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.nn_modules.qlinear.tritonv2 import TritonV2Linear
from gptqmodel.utils.backend import BACKEND
from gptqmodel.models._const import DEVICE
from gptqmodel.utils.importer import select_quant_linear

KERNELS = [TorchLinear, TritonV2Linear, ExllamaV2Linear, MarlinLinear, MacheteLinear, BitblasLinear]

dev = torch.device("cuda:0")
print(f"GPU: {torch.cuda.get_device_name(0)}  capability: {torch.cuda.get_device_capability(0)}  "
      f"torch {torch.__version__} (CUDA {torch.version.cuda})")
for desc_act in (False, True):
    print(f"\n== bits=4 group_size=128 sym=True desc_act={desc_act} dtype=float16 4096x4096")
    for K in KERNELS:
        t0 = time.perf_counter()
        try:
            ok, err = K.validate(bits=4, group_size=128, desc_act=desc_act, sym=True, in_features=4096,
                                 out_features=4096, pack_dtype=torch.int32, dtype=torch.float16,
                                 device=DEVICE.CUDA)  # DEVICE enum: TorchLinear's declaration check rejects torch.device
            if ok:
                K.validate_device(DEVICE.CUDA)
            msg = "OK" if ok else f"NO  {type(err).__name__}: {str(err)[:160]}"
        except Exception as e:  # noqa: BLE001
            msg = f"NO  {type(e).__name__}: {str(e)[:160]}"
            if "--trace" in __import__("sys").argv:
                traceback.print_exc()
        print(f"  {K.__name__:16s} {msg}   ({time.perf_counter() - t0:.0f}s)")
    try:
        auto = select_quant_linear(bits=4, group_size=128, desc_act=desc_act, sym=True, device=DEVICE.CUDA,
                                   backend=BACKEND.AUTO, dtype=torch.float16, pack_dtype=torch.int32,
                                   multi_select=True)
        print(f"  AUTO candidates (in priority order): {[k.__name__ for k in auto]}")
    except Exception as e:  # noqa: BLE001
        print(f"  AUTO selection failed: {type(e).__name__}: {str(e)[:160]}")
