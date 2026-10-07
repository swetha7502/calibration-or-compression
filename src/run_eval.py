"""Run one deterministic zero-shot lm-eval pass and save results, per-sample logs, and metadata.

Output: {results_root}/{model}/{method}/bs{B}_{dtype}_{attn}/run{k}/
    results.json          aggregate metrics + task configs (lm-eval output minus samples)
    samples_{task}.jsonl  full lm-eval per-sample logs (log_samples=True)
    logliks_{task}.jsonl  compact per-item option logliks (input to check_identical.py)
    metadata.json         environment, versions, args, wall-clock
"""

import os

# Must be set before CUDA/cuBLAS initializes (HARD RULE).
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
import datetime
import json
import math
import platform
import socket
import subprocess
import sys
import time
from importlib import metadata as importlib_metadata
from pathlib import Path

import torch

torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

import transformers  # noqa: E402
from lm_eval import simple_evaluate  # noqa: E402
from lm_eval.models.huggingface import HFLM  # noqa: E402
from lm_eval.utils import handle_non_serializable  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_ROOT = os.environ.get("QNF_RESULTS", "/var/tmp/smv5809/qnf/results")
# GPUs whose results are dev-only (not comparable to the real study hardware).
DEV_ONLY_GPU_SUBSTRINGS = ("RTX 6000",)  # Quadro RTX 6000 (Turing)

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
DTYPE_SHORT = {"float16": "fp16", "bfloat16": "bf16", "float32": "fp32"}
METHODS = ("fp", "bnb_int8", "bnb_nf4", "prequant")
SEED = 1234


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="HF hub id or local path")
    p.add_argument("--method", required=True, choices=METHODS,
                   help="fp: unquantized; bnb_*: bitsandbytes on-the-fly; prequant: load an already-quantized checkpoint as-is")
    p.add_argument("--batch_size", required=True, type=int, help="explicit integer; 'auto' is forbidden")
    p.add_argument("--dtype", default="float16", choices=DTYPES)
    p.add_argument("--attn_impl", default="sdpa", choices=("sdpa", "eager"))
    p.add_argument("--tasks", required=True, help="comma-separated lm-eval task names")
    p.add_argument("--run_id", required=True, type=int)
    p.add_argument("--softmax_dtype", default=None, choices=(None, *DTYPES),
                   help="dtype for log_softmax in lm-eval; default None = model dtype (harness default)")
    p.add_argument("--limit", type=int, default=None, help="debug only: cap docs per task")
    p.add_argument("--results_root", default=DEFAULT_RESULTS_ROOT)
    p.add_argument("--model_label", default=None, help="dir name for the model (default: derived from --model)")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def run_dir_for(args) -> Path:
    label = args.model_label or args.model.rstrip("/").replace("/", "__")
    cfg = f"bs{args.batch_size}_{DTYPE_SHORT[args.dtype]}_{args.attn_impl}"
    if args.limit is not None:
        cfg += f"_limit{args.limit}"
    return Path(args.results_root) / label / args.method / cfg / f"run{args.run_id}"


def load_model(args):
    dtype = DTYPES[args.dtype]
    kwargs = dict(dtype=dtype, attn_implementation=args.attn_impl, device_map={"": 0})
    if args.method == "bnb_int8":
        kwargs["quantization_config"] = transformers.BitsAndBytesConfig(load_in_8bit=True)
    elif args.method == "bnb_nf4":
        kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
    model = transformers.AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    model.eval()
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model)
    return model, tokenizer


def _cmd(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"unavailable: {e}"


def _pkg_version(name):
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


def _lm_eval_commit():
    try:
        direct = json.loads(importlib_metadata.distribution("lm_eval").read_text("direct_url.json") or "{}")
        return direct.get("vcs_info", {}).get("commit_id")
    except Exception:  # noqa: BLE001
        return None


def _model_commit(args, model):
    sha = getattr(model.config, "_commit_hash", None)
    if sha or Path(args.model).exists():
        return sha
    try:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(args.model, local_files_only=True)).name
    except Exception:  # noqa: BLE001
        return None


def collect_metadata(args, model, run_dir):
    gpu_name = torch.cuda.get_device_name(0)
    pkgs = ["torch", "transformers", "accelerate", "bitsandbytes", "lm_eval", "datasets",
            "numpy", "tokenizers", "safetensors", "huggingface_hub"]
    return {
        "dev_only": any(s in gpu_name for s in DEV_ONLY_GPU_SUBSTRINGS),
        "gpu_name": gpu_name,
        "gpu_capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
        "gpu_driver": _cmd(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", "0"]),
        "cuda_runtime_torch": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "harness": "lm-evaluation-harness",
        "harness_commit": _lm_eval_commit(),
        "versions": {p: _pkg_version(p) for p in pkgs},
        "python": sys.version,
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "repo_commit": _cmd(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]),
        "repo_dirty": bool(_cmd(["git", "-C", str(REPO_ROOT), "status", "--porcelain"])),
        "model": args.model,
        "model_commit": _model_commit(args, model),
        "method": args.method,
        "batch_size": args.batch_size,
        "dtype": args.dtype,
        "attn_impl": args.attn_impl,
        "softmax_dtype": args.softmax_dtype,
        "tasks": args.tasks.split(","),
        "run_id": args.run_id,
        "limit": args.limit,
        "num_fewshot": 0,
        "apply_chat_template": False,
        "seed": SEED,
        "determinism": {
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "use_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "matmul_fp16_reduced_precision_reduction":
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
            "matmul_bf16_reduced_precision_reduction":
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        },
        "run_dir": str(run_dir),
        "argv": sys.argv,
    }


def write_logliks(path, samples, target_delimiter):
    """One line per doc: option logliks, is_greedy flags, choice lengths (for acc_norm), target."""
    n_nonfinite = 0
    with open(path, "w") as f:
        for s in sorted(samples, key=lambda s: s["doc_id"]):
            lls = [float(r[0][0]) for r in s["resps"]]
            n_nonfinite += sum(not math.isfinite(x) for x in lls)
            conts = [a[1] for a in s["arguments"]]
            f.write(json.dumps({
                "doc_id": s["doc_id"],
                "target": s["target"],
                "lls": lls,
                "lls_hex": [x.hex() for x in lls],
                "is_greedy": [bool(r[0][1]) for r in s["resps"]],
                "choice_lens": [len(c) - len(target_delimiter) if c.startswith(target_delimiter) else len(c)
                                for c in conts],
            }) + "\n")
    return n_nonfinite


def main():
    args = parse_args()
    run_dir = run_dir_for(args)
    if run_dir.exists() and any(run_dir.iterdir()) and not args.overwrite:
        sys.exit(f"refusing to overwrite non-empty {run_dir} (pass --overwrite)")
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(SEED)
    t0 = time.perf_counter()
    model, tokenizer = load_model(args)
    t_load = time.perf_counter() - t0

    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=args.batch_size,
              softmax_dtype=args.softmax_dtype)
    meta = collect_metadata(args, model, run_dir)
    meta["started_at"] = datetime.datetime.now().astimezone().isoformat()

    t1 = time.perf_counter()
    results = simple_evaluate(
        model=lm,
        tasks=args.tasks.split(","),
        num_fewshot=0,
        batch_size=args.batch_size,
        limit=args.limit,
        log_samples=True,
        apply_chat_template=False,
        random_seed=SEED, numpy_random_seed=SEED, torch_random_seed=SEED, fewshot_random_seed=SEED,
    )
    t_eval = time.perf_counter() - t1

    samples = results.pop("samples")
    nonfinite = {}
    for task, task_samples in samples.items():
        with open(run_dir / f"samples_{task}.jsonl", "w") as f:
            for s in task_samples:
                f.write(json.dumps(s, default=handle_non_serializable, ensure_ascii=False) + "\n")
        delim = results["configs"][task].get("target_delimiter", " ")
        nonfinite[task] = write_logliks(run_dir / f"logliks_{task}.jsonl", task_samples, delim)
    with open(run_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=handle_non_serializable)

    meta.update({
        "finished_at": datetime.datetime.now().astimezone().isoformat(),
        "wallclock_load_s": round(t_load, 2),
        "wallclock_eval_s": round(t_eval, 2),
        "wallclock_total_s": round(time.perf_counter() - t0, 2),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "n_samples": {t: len(s) for t, s in samples.items()},
        "n_nonfinite_logliks": nonfinite,
    })
    with open(run_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    summary = {t: {k: v for k, v in r.items() if "," in k} for t, r in results["results"].items()}
    print(json.dumps({"run_dir": str(run_dir), "results": summary, "nonfinite": nonfinite,
                      "wallclock_eval_s": meta["wallclock_eval_s"]}, indent=2))
    if any(nonfinite.values()):
        print(f"WARNING: non-finite logliks found: {nonfinite}", file=sys.stderr)


if __name__ == "__main__":
    main()
