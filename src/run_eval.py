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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a3_conditions as a3  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_ROOT = os.environ.get("QNF_RESULTS", "/var/tmp/smv5809/qnf/results")
DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
DTYPE_SHORT = {"float16": "fp16", "bfloat16": "bf16", "float32": "fp32"}
METHODS = ("fp", "bnb_int8", "bnb4", "prequant")
# GPTQ inference kernels that build and run on sm_75. Always explicit, never AUTO: GPTQModel's AUTO picks
# Marlin first on this GPU, and Marlin does NOT work here. gptqmodel 7.5.0 validates it for sm_75, but its CUDA
# source (gptqmodel_ext/marlin/dequant.h) is guarded by __CUDA_ARCH__ >= 800, so the JIT build fails.
# Values are gptqmodel BACKEND names / QuantLinear classes.
GPTQ_KERNELS = {"exllamav2": ("gptq_exllama_v2", "ExllamaV2Linear"),
                "triton": ("gptq_triton", "TritonV2Linear")}
SEED = 1234


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="HF hub id or local path")
    p.add_argument("--method", required=True, choices=METHODS,
                   help="fp: unquantized; bnb4: bitsandbytes NF4 quantized on load (compute dtype = --dtype, fp16), "
                        "bnb_int8: bitsandbytes LLM.int8 on load; prequant: load an already-quantized checkpoint as-is")
    p.add_argument("--batch_size", required=True, type=int, help="explicit integer; 'auto' is forbidden")
    p.add_argument("--dtype", default="float16", choices=("float16", "float32"),
                   help="study hardware (Quadro RTX 6000, sm_75) has no native bf16: fp16 is the study dtype")
    p.add_argument("--attn_impl", default="sdpa", choices=("sdpa", "eager"))
    p.add_argument("--tasks", required=True, help="comma-separated lm-eval task names")
    p.add_argument("--run_id", required=True, type=int)
    p.add_argument("--gptq_kernel", default=None, choices=GPTQ_KERNELS,
                   help="REQUIRED for prequant GPTQ checkpoints (never AUTO); not allowed otherwise. "
                        "Part of the run dir: method dir becomes prequant_{kernel}")
    p.add_argument("--softmax_dtype", default=None, choices=(None, *DTYPES),
                   help="dtype for log_softmax in lm-eval; default None = model dtype (harness default)")
    p.add_argument("--condition", default=None, choices=a3.PROMPT_CONDITIONS,
                   help="amendment 3 prompt condition: n1_a / n1_b (3 fixed exemplars), n2_alt (alternative template)")
    p.add_argument("--weight_noise", default=None, choices=tuple(a3.WEIGHT_NOISE),
                   help="amendment 3 N4: Gaussian noise on every nn.Linear weight in the transformer blocks (--method fp only)")
    p.add_argument("--limit", type=int, default=None, help="debug only: cap docs per task")
    p.add_argument("--results_root", default=DEFAULT_RESULTS_ROOT)
    p.add_argument("--model_label", default=None, help="dir name for the model (default: derived from --model)")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    args.quant_method = checkpoint_quant_method(args.model) if args.method == "prequant" else None
    if args.quant_method == "gptq" and args.gptq_kernel is None:
        p.error("prequant GPTQ checkpoint: --gptq_kernel is required (exllamav2 | triton)")
    if args.weight_noise and args.method != "fp":
        p.error("--weight_noise only applies to --method fp")
    if args.quant_method != "gptq" and args.gptq_kernel is not None:
        p.error(f"--gptq_kernel only applies to prequant GPTQ checkpoints (got method={args.method}, "
                f"quant_method={args.quant_method})")
    return args


def checkpoint_quant_method(model):
    """quantization_config.quant_method from the checkpoint's config.json: 'gptq' or 'compressed-tensors'."""
    if Path(model).exists():
        cfg_path = Path(model) / "config.json"
    else:
        from huggingface_hub import hf_hub_download
        cfg_path = hf_hub_download(model, "config.json")
    qc = json.loads(Path(cfg_path).read_text()).get("quantization_config")
    if qc is None:
        sys.exit(f"--method prequant but {model} has no quantization_config")
    qm = qc.get("quant_method")
    if qm not in ("gptq", "compressed-tensors"):
        sys.exit(f"unsupported prequant quant_method {qm!r} (supported: gptq, compressed-tensors)")
    return qm


def run_dir_for(args) -> Path:
    label = args.model_label or args.model.rstrip("/").replace("/", "__")
    cfg = f"bs{args.batch_size}_{DTYPE_SHORT[args.dtype]}_{args.attn_impl}"
    if args.limit is not None:
        cfg += f"_limit{args.limit}"
    method = f"{args.method}_{args.gptq_kernel}" if args.gptq_kernel else args.method
    return Path(args.results_root) / label / method / cfg / f"run{args.run_id}"


def load_model(args):
    dtype = DTYPES[args.dtype]
    kwargs = dict(dtype=dtype, attn_implementation=args.attn_impl, device_map={"": 0})
    if args.method == "bnb_int8":
        kwargs["quantization_config"] = transformers.BitsAndBytesConfig(load_in_8bit=True)
    elif args.method == "bnb4":
        # NF4, quantized on load; every knob explicit (no double quant, uint8 storage, compute in --dtype).
        kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=False, bnb_4bit_quant_storage=torch.uint8)
    if args.quant_method == "gptq":
        # GPTQModel's own loader: the kernel is passed explicitly as `backend` (transformers' GPTQ path needs optimum).
        from gptqmodel import GPTQModel
        qmodel = GPTQModel.load(args.model, device="cuda:0", backend=GPTQ_KERNELS[args.gptq_kernel][0],
                                dtype=dtype, attn_implementation=args.attn_impl)
        model = qmodel.model
    else:  # fp, bnb_*, and compressed-tensors checkpoints (transformers loads those natively)
        model = transformers.AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    model.eval()
    if args.quant_method == "gptq":
        want = GPTQ_KERNELS[args.gptq_kernel][1]
        got = quant_linear_classes(model)
        if got != {want}:
            sys.exit(f"GPTQ kernel mismatch: requested {args.gptq_kernel} ({want}), model has {sorted(got)}")
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model)
    return model, tokenizer


def add_weight_noise(model, sigma, seed):
    """N4: W <- fp16(fp32(W) + N(0, sigma)) for every nn.Linear in the transformer blocks (not embeddings, not lm_head).
    fp32 noise from one CPU generator, modules in named_modules order, so the draw is reproducible. Biases untouched."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    n_mod = n_el = n_changed = 0
    sq_w = sq_d = 0.0
    with torch.no_grad():
        for _, m in model.model.layers.named_modules():
            if not isinstance(m, torch.nn.Linear):
                continue
            w = m.weight.data.float().cpu()
            noised = (w + sigma * torch.randn(w.shape, generator=g, dtype=torch.float32)).to(m.weight.dtype)
            d = noised.float() - w
            n_mod += 1
            n_el += w.numel()
            n_changed += int((d != 0).sum())
            sq_w += float(w.double().pow(2).sum())
            sq_d += float(d.double().pow(2).sum())
            m.weight.data.copy_(noised)
    return {"sigma": sigma, "seed": seed, "n_modules": n_mod, "n_elements": n_el, "frac_elements_changed": n_changed / n_el,
            "weight_rms": math.sqrt(sq_w / n_el), "delta_rms_after_cast": math.sqrt(sq_d / n_el)}


def quant_linear_classes(model):
    """Class names of the quantized linear modules actually in the model (records the kernel really used)."""
    names = set()
    for m in model.modules():
        n = type(m).__name__
        if (any(base.__name__ == "BaseQuantLinear" for base in type(m).__mro__) or "Compressed" in n
                or type(m).__module__.startswith("bitsandbytes")):
            names.add(n)
    return names


def executed_linears(model):
    """{"Class:weight_dtype": count} over linear-like modules, AFTER the eval. Shows how the model actually ran,
    e.g. compressed-tensors int4 checkpoints are dequantized by transformers to dense fp16 Linear. GPTQ QuantLinear
    modules hold packed weights in `qweight` (no 2-D `weight`) and are counted as "Class:int{bits}-packed"."""
    counts = {}
    for m in model.modules():
        w = getattr(m, "weight", None)
        qw = getattr(m, "qweight", None)
        if isinstance(qw, torch.Tensor):
            k = f"{type(m).__name__}:int{getattr(m, 'bits', '?')}-packed"
        elif isinstance(w, torch.Tensor) and w.dim() == 2 and not isinstance(m, torch.nn.Embedding):
            k = f"{type(m).__name__}:{str(w.dtype).replace('torch.', '')}"
        else:
            continue
        counts[k] = counts.get(k, 0) + 1
    return dict(sorted(counts.items()))


def _cmd(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"unavailable: {e}"


def _quant_config(model):
    qc = getattr(model.config, "quantization_config", None)
    if qc is None:
        return None
    return qc if isinstance(qc, dict) else qc.to_dict()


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
            "numpy", "tokenizers", "safetensors", "huggingface_hub", "gptqmodel", "compressed-tensors"]
    return {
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
        "quant_method": args.quant_method,
        "gptq_kernel": args.gptq_kernel,
        "quant_linear_classes": sorted(quant_linear_classes(model)),
        "quantization_config": _quant_config(model),
        "batch_size": args.batch_size,
        "dtype": args.dtype,
        "attn_impl": args.attn_impl,
        "softmax_dtype": args.softmax_dtype,
        "tasks": args.tasks.split(","),
        "run_id": args.run_id,
        "limit": args.limit,
        "num_fewshot": args.num_fewshot,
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


EXIT_OOM = 3  # scripts/common.sh records this as FAILED_OOM


def main():
    args = parse_args()
    run_dir = run_dir_for(args)
    try:
        _main(args, run_dir)
    except torch.OutOfMemoryError as e:
        # Record the cell as FAILED_OOM (marker read by common.sh and analyze.py) instead of a bare crash.
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "FAILED_OOM.json").write_text(json.dumps({
            "error": str(e)[:2000], "argv": sys.argv, "gpu_name": torch.cuda.get_device_name(0),
            "max_memory_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
            "at": datetime.datetime.now().astimezone().isoformat()}, indent=2))
        print(f"FAILED_OOM: {run_dir}", file=sys.stderr)
        sys.exit(EXIT_OOM)


def _main(args, run_dir):
    if run_dir.exists() and any(run_dir.iterdir()) and not args.overwrite:
        sys.exit(f"refusing to overwrite non-empty {run_dir} (pass --overwrite)")
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(SEED)
    t0 = time.perf_counter()
    model, tokenizer = load_model(args)
    noise_record = None
    if args.weight_noise:
        noise_record = add_weight_noise(model, **a3.WEIGHT_NOISE[args.weight_noise])
    t_load = time.perf_counter() - t0

    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=args.batch_size,
              softmax_dtype=args.softmax_dtype)
    tasks, args.num_fewshot, cond_record = args.tasks.split(","), 0, None
    if args.condition:
        tasks, args.num_fewshot, cond_record = a3.build_tasks(args.condition, tasks)
    meta = collect_metadata(args, model, run_dir)
    if args.condition or args.weight_noise:
        meta["amendment_3"] = {"condition": cond_record, "weight_noise": noise_record}
    meta["started_at"] = datetime.datetime.now().astimezone().isoformat()

    t1 = time.perf_counter()
    results = simple_evaluate(
        model=lm,
        tasks=tasks,
        num_fewshot=args.num_fewshot,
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
        "executed_linears": executed_linears(model),
    })
    with open(run_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)

    summary = {t: {k: v for k, v in r.items() if "," in k} for t, r in results["results"].items()}
    print(json.dumps({"run_dir": str(run_dir), "results": summary, "nonfinite": nonfinite,
                      "wallclock_eval_s": meta["wallclock_eval_s"]}, indent=2))
    if any(nonfinite.values()):
        print(f"WARNING: non-finite logliks found: {nonfinite}", file=sys.stderr)


if __name__ == "__main__":
    main()
