"""Quantize a model with GPTQ (GPTQModel) or AWQ (llm-compressor) on a fixed calibration set. QUANT ENV ONLY.

    cd envs/quant && uv run --frozen python ../../src/quantize.py --method gptq --seed 0 \
        --model Qwen/Qwen2.5-7B-Instruct --calib CALIB.json --out CHECKPOINT_DIR

Recipes (every knob explicit; library defaults that differ from the classic algorithms are overridden):
  gptq  W4, group 128, sym, desc_act=False, damp 0.01 (GPTQModel 7.5 default is 0.05), true_sequential,
        act_group_aware=False (GPTQModel's GAR reordering, on by default in 7.5, is not classic GPTQ),
        static_groups=False. Saved in GPTQ format (config.json quant_method "gptq").
  awq   llm-compressor AWQModifier (duo_scaling, n_grid=20) + QuantizationModifier scheme W4A16_ASYM
        (int4, asymmetric with int8 zero-points as in standard AWQ, group 128), lm_head ignored.
        Saved compressed-tensors (quant_method "compressed-tensors"). In the eval env transformers dequantizes
        it to dense fp16 (no int4 kernel), so AWQ results are fp16 matmuls on dequantized weights.
The calibration set (make_calib.py) is the same for both methods for a given seed; samples are fed in file order.
Writes recipe.json LAST (it marks the checkpoint complete): recipe, seed, calibration file + sha256, library
versions, GPU, determinism settings, wall-clock.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # HARD RULE, before CUDA init

import argparse
import datetime
import hashlib
import json
import random
import socket
import sys
import time
from importlib import metadata as importlib_metadata
from pathlib import Path

import numpy as np
import torch

# HARD RULE: deterministic algorithms. warn_only: the quantization libraries use a few ops without a
# deterministic implementation (they warn instead of aborting); recorded in recipe.json.
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

PKGS = ["torch", "transformers", "accelerate", "gptqmodel", "llmcompressor", "compressed-tensors", "numpy",
        "safetensors", "tokenizers", "datasets"]


def versions():
    out = {}
    for p in PKGS:
        try:
            out[p] = importlib_metadata.version(p)
        except importlib_metadata.PackageNotFoundError:
            out[p] = None
    return out


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def quantize_gptq(args, samples):
    from gptqmodel import GPTQModel, QuantizeConfig
    offload = Path(args.out).parent / f".offload_{Path(args.out).name}"
    qc = QuantizeConfig(bits=4, group_size=128, sym=True, desc_act=False, damp_percent=0.01,
                        damp_auto_increment=0.01, true_sequential=True, act_group_aware=False,
                        static_groups=False, offload_to_disk_path=str(offload))
    model = GPTQModel.load(args.model, qc, dtype=torch.float16)
    calib = [{"input_ids": s["input_ids"], "attention_mask": [1] * len(s["input_ids"])} for s in samples]
    # calibration_sort=None keeps file order (samples all have the same length anyway)
    model.quantize(calib, batch_size=1, calibration_sort=None)
    model.save(args.out)  # also saves the tokenizer (gptqmodel models/writer.py)
    return {"library": "gptqmodel", "quantize_config": qc.to_dict(), "batch_size": 1, "calibration_sort": None}


def quantize_awq(args, samples):
    from datasets import Dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from llmcompressor.modifiers.transform.awq import AWQModifier
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16)  # CPU; oneshot onloads layers
    tok = AutoTokenizer.from_pretrained(args.model)
    ds = Dataset.from_dict({"input_ids": [s["input_ids"] for s in samples],
                            "attention_mask": [[1] * len(s["input_ids"]) for s in samples]})
    recipe = [AWQModifier(duo_scaling=True, n_grid=20),
              QuantizationModifier(scheme="W4A16_ASYM", targets=["Linear"], ignore=["lm_head"])]
    oneshot(model=model, tokenizer=tok, dataset=ds, recipe=recipe, num_calibration_samples=len(samples),
            max_seq_length=len(samples[0]["input_ids"]), shuffle_calibration_samples=False, batch_size=1)
    model.save_pretrained(args.out, save_compressed=True)
    tok.save_pretrained(args.out)
    return {"library": "llmcompressor", "modifiers": [json.loads(json.dumps(m.model_dump(exclude_none=True),
                                                                           default=str)) for m in recipe],
            "scheme": "W4A16_ASYM (int4, asymmetric, int8 zero-points, group 128)", "shuffle_calibration_samples": False, "batch_size": 1}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", required=True, choices=("gptq", "awq"))
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--model", required=True)
    p.add_argument("--calib", required=True, help="calibration JSON from make_calib.py")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    out = Path(args.out)
    if (out / "recipe.json").exists():
        sys.exit(f"{out} is complete (recipe.json exists); refusing to overwrite")
    out.mkdir(parents=True, exist_ok=True)
    calib = json.loads(Path(args.calib).read_text())
    if calib["tokenizer"] != args.model:
        print(f"note: calibration tokenized with {calib['tokenizer']}, model {args.model}", file=sys.stderr)
    seed_all(args.seed)
    started = datetime.datetime.now().astimezone().isoformat()
    t0 = time.perf_counter()
    recipe = (quantize_gptq if args.method == "gptq" else quantize_awq)(args, calib["samples"])
    wall = time.perf_counter() - t0

    calib_bytes = Path(args.calib).read_bytes()
    meta = {
        "method": args.method, "seed": args.seed, "base_model": args.model, "recipe": recipe,
        "calibration": {"file": str(Path(args.calib).resolve()), "file_sha256": hashlib.sha256(calib_bytes).hexdigest(),
                        "tokens_sha256": calib["tokens_sha256"], "dataset": calib["dataset"], "shard": calib["shard"],
                        "n_samples": calib["n_samples"], "seqlen": calib["seqlen"], "seed": calib["seed"],
                        "sample_ids": [{k: s[k] for k in ("doc_index", "url", "start")} for s in calib["samples"]]},
        "versions": versions(), "python": sys.version, "hostname": socket.gethostname(),
        "gpu_name": torch.cuda.get_device_name(0), "cuda_runtime_torch": torch.version.cuda,
        "determinism": {"CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                        "use_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled()},
        "started_at": started, "finished_at": datetime.datetime.now().astimezone().isoformat(),
        "wallclock_quantize_s": round(wall, 1), "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "argv": sys.argv,
    }
    (out / "recipe.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"{out}: {args.method} seed {args.seed} done in {wall / 60:.1f} min")


if __name__ == "__main__":
    main()
