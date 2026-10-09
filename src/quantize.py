"""Quantize a model with GPTQ (GPTQModel) or AWQ (llm-compressor) on a fixed calibration set. QUANT ENV ONLY.

    cd envs/quant && uv run --frozen python ../../src/quantize.py --method gptq --seed 0 \
        --model Qwen/Qwen2.5-7B-Instruct --calib CALIB.json --out CHECKPOINT_DIR

Recipes (every knob explicit; library defaults that differ from the classic algorithms are overridden):
  gptq  W4, group 128, sym, desc_act=False, damp 0.01 (GPTQModel 7.5 default is 0.05), true_sequential,
        act_group_aware=False (GPTQModel's GAR reordering, on by default in 7.5, is not classic GPTQ),
        static_groups=False, fallback=None (GPTQModel 7.5 defaults to an RTN fallback for modules that see
        < 0.5% of the calibration tokens -- meant for MoE experts; disabled here: classic GPTQ only).
        Saved in GPTQ format (config.json quant_method "gptq").
        Calibration forward in fp16 with sdpa attention (set explicitly; recorded). Full calibration samples
        (128 x 2048 tokens).
  awq   llm-compressor AWQModifier (duo_scaling, n_grid=20) + QuantizationModifier scheme W4A16_ASYM
        (int4, asymmetric with int8 zero-points as in standard AWQ, group 128), lm_head ignored.
        Saved compressed-tensors (quant_method "compressed-tensors"). In the eval env transformers dequantizes
        it to dense fp16 (no int4 kernel), so AWQ results are fp16 matmuls on dequantized weights.
        Calibration uses the FIRST --awq_max_seq_len (default 512) tokens of the same samples: 128 x 512, the
        standard AWQ recipe (AutoAWQ defaults). Calibration runs in FP32: llm-compressor forces EAGER attention during calibration (utils/helpers.py
        use_eager_attention, needed for its subgraph tracing; not configurable), and Qwen2.5 + fp16 + eager
        overflows to NaN from layer 0, which made AWQ silently skip every smoothing (= plain RTN). The model is
        cast to fp16 after quantization and saved fp16 (scales rounded to fp16, as in standard AWQ checkpoints).
        Fails (exit 4, no recipe.json) unless every resolved AWQ mapping was smoothed (expected 3 per decoder
        layer for GQA models: v_proj->o_proj is shape-incompatible) and no smoothing was skipped.
The calibration set (make_calib.py) is the same for both methods for a given seed (AWQ uses each sample's first
512 tokens); samples are fed in file order. recipe.json records max_seq_len (tokens per sample actually used).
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
                        static_groups=False, fallback=None, offload_to_disk_path=str(offload))
    if qc.fallback is not None:
        raise SystemExit(f"GPTQ fallback could not be disabled: {qc.fallback}")
    model = GPTQModel.load(args.model, qc, dtype=torch.float16, attn_implementation="sdpa")
    attn = getattr(model.model.config, "_attn_implementation", None)
    if attn != "sdpa":
        raise SystemExit(f"GPTQ calibration attention is {attn!r}, expected 'sdpa' (fp16 eager overflows on Qwen2.5)")
    max_seq_len = len(samples[0]["input_ids"])
    calib = [{"input_ids": s["input_ids"], "attention_mask": [1] * len(s["input_ids"])} for s in samples]
    # calibration_sort=None keeps file order (samples all have the same length anyway)
    model.quantize(calib, batch_size=1, calibration_sort=None)
    model.save(args.out)  # also saves the tokenizer (gptqmodel models/writer.py)
    return {"library": "gptqmodel", "quantize_config": qc.to_dict(), "batch_size": 1, "calibration_sort": None,
            "calibration_dtype": "float16", "calibration_attention": attn, "saved_dtype": "float16",
            "n_samples": len(samples), "max_seq_len": max_seq_len,
            "fallback": None, "fallback_note": "disabled (QuantizeConfig fallback=None): no RTN fallback, classic GPTQ"}


def quantize_awq(args, samples):
    from datasets import Dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from llmcompressor.modifiers.transform.awq import AWQModifier
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from llmcompressor.modifiers.transform.awq import base as awq_base
    from loguru import logger as llmc_logger

    # Account for every AWQ smoothing: resolved mappings, mappings smoothed (one best-scale search each), skipped.
    stats = {"resolved": None, "resolved_names": [], "smoothed": 0, "smoothed_names": [], "skipped_warnings": []}
    cls = awq_base.AWQModifier
    orig_resolve, orig_best = cls._set_resolved_mappings, cls._compute_best_scale

    def counting_resolve(self, model):
        orig_resolve(self, model)
        stats["resolved"] = len(self._resolved_mappings)
        stats["resolved_names"] = [m.smooth_name for m in self._resolved_mappings]

    def counting_best(self, mapping, *a, **k):
        scales = orig_best(self, mapping, *a, **k)
        if not torch.isfinite(scales).all():
            stats["skipped_warnings"].append(f"non-finite best scales for {mapping.smooth_name}")
        stats["smoothed"] += 1
        stats["smoothed_names"].append(mapping.smooth_name)
        return scales

    cls._set_resolved_mappings, cls._compute_best_scale = counting_resolve, counting_best
    sink = llmc_logger.add(lambda msg: stats["skipped_warnings"].append(str(msg).strip())
                           if "Skipping smooth_layer" in str(msg) else None, level="WARNING")

    # FP32 calibration: llm-compressor forces eager attention; fp16 + eager overflows on Qwen2.5 (see docstring).
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)  # CPU; oneshot onloads layers
    tok = AutoTokenizer.from_pretrained(args.model)
    max_seq_len = min(args.awq_max_seq_len, len(samples[0]["input_ids"]))  # first N tokens of each sample
    ids = [s["input_ids"][:max_seq_len] for s in samples]
    ds = Dataset.from_dict({"input_ids": ids, "attention_mask": [[1] * len(x) for x in ids]})
    recipe = [AWQModifier(duo_scaling=True, n_grid=20),
              QuantizationModifier(scheme="W4A16_ASYM", targets=["Linear"], ignore=["lm_head"])]
    try:
        oneshot(model=model, tokenizer=tok, dataset=ds, recipe=recipe, num_calibration_samples=len(samples),
                max_seq_length=max_seq_len, shuffle_calibration_samples=False, batch_size=1)
    finally:
        cls._set_resolved_mappings, cls._compute_best_scale = orig_resolve, orig_best
        llmc_logger.remove(sink)
    n_layers = model.config.num_hidden_layers
    stats["expected"] = 3 * n_layers
    problems = []
    if stats["skipped_warnings"]:
        problems.append(f"{len(stats['skipped_warnings'])} smoothings skipped / non-finite")
    if stats["resolved"] != stats["expected"]:
        problems.append(f"resolved {stats['resolved']} mappings, expected {stats['expected']} (3 x {n_layers} layers)")
    if stats["smoothed"] != stats["resolved"]:
        problems.append(f"smoothed {stats['smoothed']} of {stats['resolved']} resolved mappings")
    if problems:
        Path(args.out, "FAILED_awq_stats.json").write_text(json.dumps(stats | {"problems": problems}, indent=2))
        print("AWQ INVALID: " + "; ".join(problems), file=sys.stderr)
        raise SystemExit(4)
    model.to(torch.float16)  # save a standard fp16 checkpoint (scales -> fp16; zero-points stay int8)
    model.save_pretrained(args.out, save_compressed=True)
    tok.save_pretrained(args.out)
    return {"library": "llmcompressor", "modifiers": [json.loads(json.dumps(m.model_dump(exclude_none=True),
                                                                           default=str)) for m in recipe],
            "scheme": "W4A16_ASYM (int4, asymmetric, int8 zero-points, group 128)", "shuffle_calibration_samples": False,
            "batch_size": 1, "calibration_dtype": "float32", "n_samples": len(samples), "max_seq_len": max_seq_len,
            "max_seq_len_note": "first max_seq_len tokens of each calibration sample (standard AWQ: 128 x 512)",
            "calibration_attention": "eager (forced by llm-compressor calibration_forward_context; not configurable)",
            "saved_dtype": "float16",
            "awq_smoothing": {k: stats[k] for k in ("expected", "resolved", "smoothed")} | {"skipped": 0}}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", required=True, choices=("gptq", "awq"))
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--model", required=True)
    p.add_argument("--calib", required=True, help="calibration JSON from make_calib.py")
    p.add_argument("--out", required=True)
    p.add_argument("--awq_max_seq_len", type=int, default=512,
                   help="AWQ: tokens per calibration sample (first N of each); GPTQ always uses the full samples")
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
