"""v2 positive control (GPTQ W3): one (model, condition, task) cell. Copy of scripts/amend5_run_eval.py that also allows T0 (the
harness default task, 0-shot; there are no registered W3 cells) and the GPTQModel Torch kernel (Triton has no 3-bit support). Wraps src/run_eval.py (imported, not modified).

    python scripts/amend4_run_eval.py --model M --method fp|bnb4|prequant [--gptq_kernel triton] [--model_label L] \\
        --batch_size B --task arc_easy --condition t0..t4|f1..f5 [--gptq_kernel torch] --results_root DIR [--limit N] [--overwrite]

Same evaluation path as the main study (fp16, sdpa, determinism flags, --log_samples, no chat template, explicit batch size);
only the task object differs: a template YAML (t2-t4) or a fixed 3-exemplar draw (f3-f5), from scripts/amend4_conditions.py.
No git command is run (amendment 4 rule): code provenance is recorded as SHA-256 of the files used. nvidia-smi is broken on this
host since the 2026-11-12 driver package update, so the driver is recorded from /proc/driver/nvidia/version and libcuda.
"""
import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # HARD RULE, before any CUDA work

import argparse
import ctypes
import datetime
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
import run_eval as R  # noqa: E402  (sets torch.use_deterministic_algorithms(True) on import)
import amend4_conditions as C  # noqa: E402
import torch  # noqa: E402

R.GPTQ_KERNELS["torch"] = ("gptq_torch", "TorchLinear")   # registered at runtime; src/run_eval.py is not modified

_orig_cmd = R._cmd
R._cmd = lambda cmd: "not recorded (amendment 4: no git)" if cmd[0] == "git" else _orig_cmd(cmd)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def driver_record():
    out = {}
    try:
        out["kernel_module"] = Path("/proc/driver/nvidia/version").read_text().splitlines()[0]
    except OSError as e:
        out["kernel_module"] = f"unavailable: {e}"
    try:
        lib = ctypes.CDLL("libcuda.so.1")
        v = ctypes.c_int()
        lib.cuDriverGetVersion(ctypes.byref(v))
        out["cuDriverGetVersion"] = v.value
        out["libcuda"] = os.path.realpath("/usr/lib/x86_64-linux-gnu/libcuda.so.1")
    except OSError as e:
        out["libcuda"] = f"unavailable: {e}"
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--method", required=True, choices=("fp", "bnb4", "prequant"))
    p.add_argument("--gptq_kernel", default=None, choices=("triton", "torch"))
    p.add_argument("--model_label", default=None)
    p.add_argument("--batch_size", required=True, type=int)
    p.add_argument("--task", required=True, choices=C.TASKS)
    p.add_argument("--condition", required=True, choices=("t0", "t1", "t2", "t3", "t4", "f1", "f2", "f3", "f4", "f5"))
    p.add_argument("--results_root", required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    a.dtype, a.attn_impl, a.run_id, a.softmax_dtype, a.tasks = "float16", "sdpa", 1, None, a.task
    a.quant_method = R.checkpoint_quant_method(a.model) if a.method == "prequant" else None
    if (a.quant_method == "gptq") != (a.gptq_kernel is not None):
        sys.exit("GPTQ checkpoints need --gptq_kernel; other models must not pass it")
    run_dir = R.run_dir_for(a)
    if run_dir.exists() and any(run_dir.iterdir()) and not a.overwrite:
        sys.exit(f"refusing to overwrite non-empty {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        torch.manual_seed(R.SEED)
        t0 = time.perf_counter()
        model, tokenizer = R.load_model(a)
        t_load = time.perf_counter() - t0
        lm = R.HFLM(pretrained=model, tokenizer=tokenizer, batch_size=a.batch_size, softmax_dtype=None)
        if a.condition == "t0":
            from lm_eval.tasks import TaskManager
            tasks, a.num_fewshot, rec = [TaskManager().load([a.task])["tasks"][a.task]], 0, {"condition": "t0", "task_name": a.task}
        else:
            tasks, a.num_fewshot, rec = C.build_tasks(a.condition, a.task)
        meta = R.collect_metadata(a, model, run_dir)
        meta["v2_w3"] = {"condition": rec, "driver": driver_record(),
                               "code_sha256": {f: sha(HERE.parent / f) for f in ("src/run_eval.py", "scripts/amend4_run_eval.py",
                                                                                 "scripts/amend4_conditions.py", "scripts/amend5_run_eval.py", "scripts/v2_run_eval.py")},
                               "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF")}
        meta["started_at"] = datetime.datetime.now().astimezone().isoformat()
        t1 = time.perf_counter()
        results = R.simple_evaluate(model=lm, tasks=tasks, num_fewshot=a.num_fewshot, batch_size=a.batch_size, limit=a.limit,
                                    log_samples=True, apply_chat_template=False, random_seed=R.SEED, numpy_random_seed=R.SEED,
                                    torch_random_seed=R.SEED, fewshot_random_seed=R.SEED)
        t_eval = time.perf_counter() - t1
    except torch.OutOfMemoryError as e:
        (run_dir / "FAILED_OOM.json").write_text(json.dumps({"error": str(e)[:2000], "argv": sys.argv}, indent=2))
        sys.exit(R.EXIT_OOM)
    samples = results.pop("samples")
    nonfinite = {}
    for task, ts in samples.items():
        with open(run_dir / f"samples_{task}.jsonl", "w") as f:
            for s in ts:
                f.write(json.dumps(s, default=R.handle_non_serializable, ensure_ascii=False) + "\n")
        nonfinite[task] = R.write_logliks(run_dir / f"logliks_{task}.jsonl", ts, results["configs"][task].get("target_delimiter", " "))
    with open(run_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=R.handle_non_serializable)
    meta.update({"finished_at": datetime.datetime.now().astimezone().isoformat(), "wallclock_load_s": round(t_load, 2),
                 "wallclock_eval_s": round(t_eval, 2), "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
                 "n_samples": {t: len(s) for t, s in samples.items()}, "n_nonfinite_logliks": nonfinite,
                 "executed_linears": R.executed_linears(model)})
    with open(run_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print(json.dumps({"run_dir": str(run_dir), "acc": {t: r.get("acc,none") for t, r in results["results"].items()},
                      "nonfinite": nonfinite, "wallclock_eval_s": meta["wallclock_eval_s"]}))


if __name__ == "__main__":
    main()
