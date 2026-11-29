"""MMLU: one (model, condition, draw, item set) run. Same path as the rest of the study: src/run_eval.py's model loading, HFLM, metadata
and per-item logging (imported, not modified); fp16, sdpa, determinism flags, explicit batch, --log_samples, no chat template.

    python scripts/mmlu_run_eval.py MODEL_ARGS --batch_size 4 --draw t0|t1|t2|f0|f1|f2 --ids full|sub|first200|first20 --results_root DIR

All 57 subjects run in one call (batch composition is therefore the same for every MMLU run of an item set). Output files per subject:
samples_mmlu_<subject>.jsonl / logliks_mmlu_<subject>.jsonl; doc_id = index in the subject's test split.
"""
import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse  # noqa: E402
import ctypes  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src")); sys.path.insert(0, str(HERE))
import run_eval as R  # noqa: E402  (sets torch.use_deterministic_algorithms(True))
import mmlu_conditions as C  # noqa: E402
import torch  # noqa: E402

_orig = R._cmd
R._cmd = lambda cmd: "not recorded (no git)" if cmd[0] == "git" else _orig(cmd)
EXPECTED = {"full": 14042, "sub": 2850, "first200": 200, "first20": 20}


def ids_for(which):
    if which == "full":
        return None
    sets = C.id_sets()
    if which in ("sub", "first200"):
        return {f"{k}": v for k, v in sets[which].items()}
    first = {}
    left = 20
    for k, v in sets["first200"].items():
        first[k] = v[:left]; left -= len(first[k])
        if left == 0:
            break
    return {k: v for k, v in first.items() if v}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--method", required=True, choices=("fp", "bnb4", "prequant"))
    p.add_argument("--gptq_kernel", default=None, choices=("triton",))
    p.add_argument("--model_label", default=None)
    p.add_argument("--batch_size", required=True, type=int)
    p.add_argument("--draw", required=True, choices=C.DRAWS)
    p.add_argument("--ids", required=True, choices=tuple(EXPECTED))
    p.add_argument("--results_root", required=True)
    a = p.parse_args()
    a.dtype, a.attn_impl, a.run_id, a.softmax_dtype, a.tasks, a.limit = "float16", "sdpa", 1, None, "mmlu", None
    a.quant_method = R.checkpoint_quant_method(a.model) if a.method == "prequant" else None
    if (a.quant_method == "gptq") != (a.gptq_kernel == "triton"):
        sys.exit("GPTQ checkpoints need --gptq_kernel triton")
    run_dir = R.run_dir_for(a)
    if run_dir.exists() and any(run_dir.iterdir()):
        for f in run_dir.iterdir():
            f.unlink()
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        torch.manual_seed(R.SEED)
        t0 = time.perf_counter()
        model, tokenizer = R.load_model(a)
        t_load = time.perf_counter() - t0
        lm = R.HFLM(pretrained=model, tokenizer=tokenizer, batch_size=a.batch_size, softmax_dtype=None)
        tasks, a.num_fewshot, rec = C.build_tasks(a.draw)
        ids = ids_for(a.ids)
        if ids is not None:      # harness: a subject absent from `samples` would run on its FULL test set, so keep only selected subjects
            tasks = [t for t in tasks if t.config.task in ids]
            assert sorted(t.config.task for t in tasks) == sorted(ids), "subjects in the id list and tasks differ"
            ids = {k: sorted(v) for k, v in ids.items()}
        meta = R.collect_metadata(a, model, run_dir)
        v = ctypes.c_int(); ctypes.CDLL("libcuda.so.1").cuDriverGetVersion(ctypes.byref(v))
        meta["mmlu"] = {"draw": a.draw, "ids": a.ids, "condition": rec,
                        "doc_index_map": ids,   # with samples the harness renumbers doc_id 0..k-1; original test index = doc_index_map[subject][doc_id] "kernel_module": Path("/proc/driver/nvidia/version").read_text().splitlines()[0],
                        "cuDriverGetVersion": v.value, "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
                        "code_sha256": {f: hashlib.sha256((HERE.parent / f).read_bytes()).hexdigest() for f in
                                        ("src/run_eval.py", "scripts/mmlu_run_eval.py", "scripts/mmlu_conditions.py", "data/mmlu/templates.json", "data/mmlu/fewshot_sets.json", "data/mmlu/subsample_ids.json")}}
        meta["started_at"] = datetime.datetime.now().astimezone().isoformat()
        t1 = time.perf_counter()
        results = R.simple_evaluate(model=lm, tasks=tasks, num_fewshot=a.num_fewshot, batch_size=a.batch_size, samples=ids,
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
    n = sum(len(s) for s in samples.values())
    meta.update({"finished_at": datetime.datetime.now().astimezone().isoformat(), "wallclock_load_s": round(t_load, 2), "wallclock_eval_s": round(t_eval, 2),
                 "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3), "n_samples": {t: len(s) for t, s in samples.items()},
                 "n_items_total": n, "n_items_expected": EXPECTED[a.ids], "n_nonfinite_logliks": nonfinite, "executed_linears": R.executed_linears(model)})
    if n != EXPECTED[a.ids]:
        (run_dir / "INCOMPLETE.json").write_text(json.dumps({"n": n, "expected": EXPECTED[a.ids]}))
        sys.exit(f"item count {n} != expected {EXPECTED[a.ids]}")
    with open(run_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print(json.dumps({"run_dir": str(run_dir), "n": n, "acc": results["results"].get("mmlu", {}).get("acc,none"),
                      "nonfinite": sum(nonfinite.values()), "wallclock_eval_s": meta["wallclock_eval_s"], "peak_gb": meta["peak_gpu_mem_gb"]}))


if __name__ == "__main__":
    main()
