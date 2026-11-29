"""v4 MMLU runner: one (model, condition, draw) run. Copy of scripts/mmlu_run_eval.py (same loading, HFLM, metadata, logging, batch 4, fp16,
sdpa, determinism flags, no chat template) with more draws:
  t0-t2 (existing templates), s0-s3 (cyclic option shifts of t0; s0 = identity, test only), c0-c1 (cloze), t3-t5 (templates_v2.json).
GPTQ W3 uses the Torch kernel (as in scripts/v2_run_eval.py). Extra metadata key "v4" (driver, code sha256). doc_id = test-split index.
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
import mmlu_run_eval as E  # noqa: E402  (ids_for, EXPECTED)
import torch  # noqa: E402

R.GPTQ_KERNELS["torch"] = ("gptq_torch", "TorchLinear")
DRAWS = ("t0", "t1", "t2", "s0", "s1", "s2", "s3", "c0", "c1", "t3", "t4", "t5")
DATA = C.DATA
CODE = ("src/run_eval.py", "scripts/v4_run_eval.py", "scripts/mmlu_run_eval.py", "scripts/mmlu_conditions.py", "data/mmlu/templates.json",
        "data/mmlu/templates_v2.json", "data/mmlu/templates_cloze.json", "data/mmlu/option_shifts.json")


def shift_doc(d, k):
    return {"choices": [d["choices"][(j - k) % 4] for j in range(4)], "answer": (int(d["answer"]) + k) % 4}


def build(draw):
    from lm_eval.tasks import TaskManager
    rec = {"draw": draw}
    if draw[0] == "t" and draw in C.DRAWS:
        return C.build_tasks(draw)
    if draw[0] == "c":
        tpl = json.loads((DATA / "templates_cloze.json").read_text())["templates"][draw]
        tasks = TaskManager().load(["mmlu_continuation"])["tasks"]
    else:
        tpl = (json.loads((DATA / "templates.json").read_text())["t0"] if draw[0] == "s" else json.loads((DATA / "templates_v2.json").read_text())["templates"][draw])
        tasks = TaskManager().load(["mmlu"])["tasks"]
    gold = json.loads((DATA / "option_shifts.json").read_text())
    for name, t in tasks.items():
        t.config.doc_to_text = tpl
        if draw[0] == "s":
            k = int(draw[1])
            t.dataset["test"] = t.dataset["test"].map(lambda d: shift_doc(d, k), load_from_cache_file=False, keep_in_memory=True)
            want = gold["shifted_gold"][draw][name] if k else gold["original_gold"][name]
            assert [int(d["answer"]) for d in t.test_docs()] == want, name
    assert len(tasks) == 57
    rec["doc_to_text"] = tpl
    return list(tasks.values()), 0, rec


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--method", required=True, choices=("fp", "bnb4", "prequant"))
    p.add_argument("--gptq_kernel", default=None, choices=("triton", "torch"))
    p.add_argument("--model_label", default=None)
    p.add_argument("--batch_size", required=True, type=int)
    p.add_argument("--draw", required=True, choices=DRAWS)
    p.add_argument("--ids", required=True, choices=("full", "first20"))
    p.add_argument("--results_root", required=True)
    a = p.parse_args()
    a.dtype, a.attn_impl, a.run_id, a.softmax_dtype, a.tasks, a.limit = "float16", "sdpa", 1, None, "mmlu", None
    a.quant_method = R.checkpoint_quant_method(a.model) if a.method == "prequant" else None
    if (a.quant_method == "gptq") != (a.gptq_kernel is not None):
        sys.exit("GPTQ checkpoints need --gptq_kernel; other models must not pass it")
    run_dir = R.run_dir_for(a)
    if (run_dir / "metadata.json").exists():
        sys.exit(f"refusing to overwrite finished run {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    for f in run_dir.iterdir():
        f.unlink()
    try:
        torch.manual_seed(R.SEED)
        t0 = time.perf_counter()
        model, tokenizer = R.load_model(a)
        t_load = time.perf_counter() - t0
        lm = R.HFLM(pretrained=model, tokenizer=tokenizer, batch_size=a.batch_size, softmax_dtype=None)
        tasks, a.num_fewshot, rec = build(a.draw)
        ids = E.ids_for(a.ids)
        if ids is not None:
            strip = lambda s: s.replace("_continuation", "")  # noqa: E731
            tasks = [t for t in tasks if strip(t.config.task) in ids]
            ids = {t.config.task: sorted(ids[strip(t.config.task)]) for t in tasks}
        meta = R.collect_metadata(a, model, run_dir)
        v = ctypes.c_int(); ctypes.CDLL("libcuda.so.1").cuDriverGetVersion(ctypes.byref(v))
        meta["mmlu"] = {"draw": a.draw, "ids": a.ids, "condition": rec, "doc_index_map": ids}
        meta["v4"] = {"kernel_module": Path("/proc/driver/nvidia/version").read_text().splitlines()[0], "cuDriverGetVersion": v.value,
                      "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
                      "code_sha256": {f: hashlib.sha256((HERE.parent / f).read_bytes()).hexdigest() for f in CODE}}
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
                 "n_items_total": n, "n_items_expected": E.EXPECTED[a.ids], "n_nonfinite_logliks": nonfinite, "executed_linears": R.executed_linears(model)})
    if n != E.EXPECTED[a.ids]:
        (run_dir / "INCOMPLETE.json").write_text(json.dumps({"n": n, "expected": E.EXPECTED[a.ids]}))
        sys.exit(f"item count {n} != expected {E.EXPECTED[a.ids]}")
    with open(run_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print(json.dumps({"run_dir": str(run_dir), "n": n, "nonfinite": sum(nonfinite.values()), "wallclock_eval_s": meta["wallclock_eval_s"], "peak_gb": meta["peak_gpu_mem_gb"]}))


if __name__ == "__main__":
    main()
