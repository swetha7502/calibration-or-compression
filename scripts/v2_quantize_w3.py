"""GPTQ W3 g128 positive control: src/quantize.py's GPTQ recipe (imported, not modified) with bits = 3. Everything else identical:
group 128, symmetric, desc_act False, damp 0.01, true-sequential, act_group_aware False, fallback None, fp16 + sdpa calibration,
the same 128 x 2048 C4 calibration set per model (seed 0).

    (cd envs/quant && uv run --frozen python ../../scripts/v2_quantize_w3.py --seed 0 --model M --calib C --out OUT)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import quantize as Q  # noqa: E402  (sets the determinism flags on import)
import gptqmodel  # noqa: E402

_QC = gptqmodel.QuantizeConfig


def qc_w3(**kw):
    kw["bits"] = 3
    return _QC(**kw)


gptqmodel.QuantizeConfig = qc_w3          # quantize_gptq() imports QuantizeConfig from gptqmodel at call time

if __name__ == "__main__":
    sys.argv = [sys.argv[0], "--method", "gptq", *sys.argv[1:]]
    Q.main()
