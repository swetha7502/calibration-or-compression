"""MMLU sanity checks, run automatically by scripts/mmlu_run_all.sh before the timing run. Exit non-zero (abort) on any failure.

1. BOS: for both models, the prompts as tokenized for scoring (tokenizer defaults, as lm-eval's tok_encode uses): Llama prompts must start
   with <|begin_of_text|> (128000) exactly once; Qwen2.5 has no BOS token by design, so nothing may be prepended (ids equal those without
   special tokens). Checked on the first item of every subject for t0, t1, t2 and f0.
2. Item counts per subject: 57 subjects, 14,042 test items (frozen subject_counts.json), subsample = 50 per subject.
3. Bit-identity: the timing configuration (Llama base, t0 + f0 set, i.e. draw f0) on the first 200 items, run twice: logliks identical.
4. Memory: the longest 3-shot prompt at batch 4 for base and AWQ of both models (random token ids) must peak below 21.5 GB.
Writes results/mmlu/sanity.json.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import mmlu_conditions as C  # noqa: E402

QNF = Path("/var/tmp/smv5809/qnf")
OUT = ROOT / "results" / "mmlu"


def bos_check():
    from transformers import AutoTokenizer
    res = {}
    for fam, hub in (("llama", "meta-llama/Llama-3.1-8B-Instruct"), ("qwen", "Qwen/Qwen2.5-7B-Instruct")):
        tok = AutoTokenizer.from_pretrained(hub, local_files_only=True)
        bad, n = [], 0
        for d in ("t0", "t1", "t2", "f0"):
            tasks, nf, _ = C.build_tasks(d)
            for t in tasks:
                t.set_config(key="num_fewshot", value=nf); t.set_fewshot_seed(1234)
                ctx = t.fewshot_context(next(iter(t.test_docs())), nf)
                ids = tok(ctx)["input_ids"]; n += 1
                if fam == "llama":
                    ok = ids[0] == 128000 and ids.count(128000) == 1
                else:
                    ok = tok.bos_token is None and ids == tok(ctx, add_special_tokens=False)["input_ids"]
                if not ok:
                    bad.append(f"{d}/{t.config.task}")
        res[fam] = {"prompts_checked": n, "failures": bad, "bos_token": tok.bos_token, "pass": not bad}
    return res


def count_check():
    from lm_eval.tasks import TaskManager
    frozen = json.loads((C.DATA / "subject_counts.json").read_text())
    tasks = TaskManager().load(["mmlu"])["tasks"]
    counts = {n: len(list(t.test_docs())) for n, t in tasks.items()}
    sub = C.id_sets()["sub"]
    ok = len(counts) == 57 and sum(counts.values()) == 14042 and all(counts[n] == frozen["subjects"][n]["test"] for n in counts) \
        and all(len(v) == 50 and max(v) < counts[k] for k, v in sub.items())
    return {"subjects": len(counts), "total": sum(counts.values()), "min": min(counts.values()), "subsample_total": sum(len(v) for v in sub.values()), "pass": ok}


def identity_check():
    out = QNF / "results" / "mmlu_sanity"
    runs = []
    for k in (1, 2):
        root = out / f"rep{k}"
        cmd = [sys.executable, str(ROOT / "scripts/mmlu_run_eval.py"), "--model", "meta-llama/Llama-3.1-8B-Instruct", "--method", "fp",
               "--model_label", "meta-llama__Llama-3.1-8B-Instruct", "--batch_size", "4", "--draw", "f0", "--ids", "first200", "--results_root", str(root)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode:
            return {"pass": False, "error": p.stderr[-500:]}
        runs.append(root / "meta-llama__Llama-3.1-8B-Instruct/fp/bs4_fp16_sdpa/run1")
    files = sorted(f.name for f in runs[0].glob("logliks_*.jsonl"))
    same = all((runs[0] / f).read_text() == (runs[1] / f).read_text() for f in files)
    n = sum(sum(1 for _ in open(runs[0] / f)) for f in files)
    return {"items": n, "subject_files": len(files), "bit_identical": same, "pass": same and n == 200}


def memory_check():
    code = r'''
import os, sys, json
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch, transformers, torch.nn.functional as F
torch.use_deterministic_algorithms(True)
L = int(sys.argv[2]); out = {}
m = transformers.AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype=torch.float16, attn_implementation="sdpa", device_map={"": 0}).eval()
torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    o = F.log_softmax(m(torch.randint(0, 100000, (4, L), device="cuda")).logits, dim=-1)
print(json.dumps({"peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}))
'''
    res = {}
    for name, path, L in (("llama_base", "meta-llama/Llama-3.1-8B-Instruct", 2181), ("llama_awq", str(QNF / "checkpoints/llama3.1-8b/awq_s0"), 2181),
                          ("qwen_base", "Qwen/Qwen2.5-7B-Instruct", 2189), ("qwen_awq", str(QNF / "checkpoints/awq_s0"), 2189)):
        p = subprocess.run([sys.executable, "-c", code, path, str(L)], capture_output=True, text=True)
        try:
            res[name] = json.loads(p.stdout.strip().splitlines()[-1])
        except Exception:  # noqa: BLE001
            res[name] = {"peak_gb": None, "error": p.stderr[-300:]}
    ok = all(v.get("peak_gb") is not None and v["peak_gb"] < 21.5 for v in res.values())
    return {"batch": 4, "probes": res, "limit_gb": 21.5, "pass": ok}


def main():
    res = {"bos": bos_check()}
    res["counts"] = count_check()
    res["identity"] = identity_check()
    res["memory"] = memory_check()
    res["pass"] = all(v["pass"] if "pass" in v else all(x["pass"] for x in v.values()) for v in res.values())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sanity.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    if not res["pass"]:
        print("!! MMLU SANITY CHECK FAILED: see results/mmlu/sanity.json; nothing launched.", file=sys.stderr)
        sys.exit(1)
    print("== MMLU SANITY CHECKS PASSED")


if __name__ == "__main__":
    main()
