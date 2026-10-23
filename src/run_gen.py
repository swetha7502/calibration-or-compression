"""Arm G (amendment 2, EXPLORATORY): GSM8K generation cell with full per-item generations and token ids.

    python src/run_gen.py --model Qwen/Qwen2.5-7B-Instruct --dtype float16 --batch_size 16 --decoding greedy --run_id 1
    python src/run_gen.py ... --decoding sample --temperature 0.7 --seed 2

Output: {results_root}/{label}/{fp_greedy | fp_t0.7_s{seed}}/bs{B}_{dtype}_{attn}[_limit{N}]/run{k}/
    generations.jsonl   one line per item: id, prompt, generated token ids, text, extracted answers, correctness,
                        stop reason, non-finite logit steps, batch position
    metadata.json       environment, versions, generation config, prompt template hash, item-set hash, wall-clock
Fixed protocol (docs/amendment_2.md):
  items     data/arm_g/gsm8k500_ids.json (seeded 500-item subsample of GSM8K test); order = sorted ids; batches
            are consecutive chunks of B items in that order (no length sorting); --limit N = the first N items
  prompt    zero-shot, the model's chat template with its default system prompt, one user turn:
            "{question}\\nPlease reason step by step, and put your final answer within \\\\boxed{}."
            add_generation_prompt=True; left padding
  decoding  a fresh GenerationConfig: max_new_tokens 1024, repetition_penalty 1.0, top_k 0, top_p 1.0; greedy =
            do_sample False; sample = do_sample True, temperature T, torch seed set once at the start of the cell.
            Stop at EOS, <|im_end|> or <|endoftext|>. generate() still fills the config's None fields from the
            checkpoint's generation_config, so the EFFECTIVE config and logits processors are captured, checked
            (greedy: no processor; sample: one temperature warper at T; abort otherwise) and saved (effective_decoding)
  answers   primary: content of the last \\boxed{...}; secondary: last number in the text; numeric compare to the
            gold "#### x" value
  checks    per generated step and row: any non-finite logit (NaN/inf) is counted (nonfinite_steps)
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # HARD RULE, before CUDA init

import argparse
import datetime
import hashlib
import json
import platform
import re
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
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, LogitsProcessor, TemperatureLogitsWarper  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
ITEMS = REPO_ROOT / "data" / "arm_g" / "gsm8k500_ids.json"
DEFAULT_RESULTS_ROOT = os.environ.get("QNF_RESULTS", "/var/tmp/smv5809/qnf/results") + "/arm_g"
DTYPES = {"float16": torch.float16, "float32": torch.float32}
SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
PKGS = ["torch", "transformers", "accelerate", "datasets", "numpy", "tokenizers", "safetensors", "huggingface_hub"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--model_label", default=None)
    p.add_argument("--dtype", default="float16", choices=DTYPES)
    p.add_argument("--attn_impl", default="sdpa", choices=("sdpa",))
    p.add_argument("--batch_size", required=True, type=int, help="explicit integer; 'auto' is forbidden")
    p.add_argument("--decoding", required=True, choices=("greedy", "sample"))
    p.add_argument("--temperature", type=float, default=0.7, help="sample only")
    p.add_argument("--seed", type=int, default=0, help="torch seed set at the start of the cell (sample: 1,2,3)")
    p.add_argument("--max_new_tokens", type=int, default=1024)
    p.add_argument("--limit", type=int, default=None, help="pilot/smoke: first N items of the fixed order")
    p.add_argument("--run_id", type=int, default=1)
    p.add_argument("--results_root", default=DEFAULT_RESULTS_ROOT)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    if a.batch_size < 1:
        p.error("--batch_size must be a positive integer")
    return a


def run_dir_for(a):
    label = a.model_label or a.model.rstrip("/").replace("/", "__")
    method = "fp_greedy" if a.decoding == "greedy" else f"fp_t{a.temperature:g}_s{a.seed}"
    dshort = {"float16": "fp16", "float32": "fp32"}[a.dtype]
    cfg = f"bs{a.batch_size}_{dshort}_{a.attn_impl}" + (f"_limit{a.limit}" if a.limit else "")
    return Path(a.results_root) / label / method / cfg / f"run{a.run_id}"


def load_items(limit):
    from datasets import load_dataset
    spec = json.loads(ITEMS.read_text())
    ds = load_dataset(spec["dataset"], spec["config"], split=spec["split"], revision=spec["revision"])
    ids = spec["ids"]
    blob = json.dumps([[i, ds[i]["question"], ds[i]["answer"]] for i in ids], ensure_ascii=False)
    if hashlib.sha256(blob.encode()).hexdigest() != spec["items_sha256"]:
        sys.exit("GSM8K subsample does not reproduce items_sha256 in data/arm_g/gsm8k500_ids.json: refusing to run")
    items = [{"id": i, "question": ds[i]["question"], "gold": gold_value(ds[i]["answer"])} for i in ids]
    return (items[:limit] if limit else items), spec


NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _to_float(s):
    if s is None:
        return None
    s = s.replace(",", "").replace("$", "").replace("\\%", "").replace("%", "").replace("\\!", "").strip()
    s = re.sub(r"\\text\{[^}]*\}", "", s).strip().rstrip(".")
    m = NUM.search(s)
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def gold_value(answer):
    return _to_float(answer.split("####")[-1])


def last_boxed(text):
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + len("\\boxed{"), 1
    for k in range(j, len(text)):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[j:k]
    return None


def last_number(text):
    m = NUM.findall(text)
    return m[-1] if m else None


def correct(pred, gold):
    return pred is not None and gold is not None and abs(pred - gold) < 1e-6 * max(1.0, abs(gold))


DECODING_KEYS = ("do_sample", "num_beams", "temperature", "top_k", "top_p", "min_p", "typical_p", "top_h",
                 "epsilon_cutoff", "eta_cutoff", "repetition_penalty", "no_repeat_ngram_size", "max_new_tokens")


class NonFiniteCounter(LogitsProcessor):
    """Counts, per batch row, the generation steps whose logits contain NaN/inf (first in the processor list)."""
    def __init__(self, batch):
        self.counts = torch.zeros(batch, dtype=torch.long)

    def __call__(self, input_ids, scores):
        self.counts += (~torch.isfinite(scores)).any(-1).cpu()
        return scores


def watch_effective_decoding(model):
    """Record what generate() really applies: transformers fills the None fields of the passed GenerationConfig from
    the checkpoint's generation_config (e.g. temperature for greedy) and builds the logits processors from the result."""
    seen = []
    orig = model._get_logits_processor

    def spy(generation_config, *args, **kwargs):
        procs = orig(generation_config, *args, **kwargs)
        seen.append({"config": {k: getattr(generation_config, k) for k in DECODING_KEYS},
                     "processors": [type(x).__name__ for x in procs],
                     "temperature_warper": [x.temperature for x in procs if isinstance(x, TemperatureLogitsWarper)]})
        return procs
    model._get_logits_processor = spy
    return seen


def check_effective_decoding(eff, a):
    """Abort unless generate() applies exactly the protocol: greedy = argmax of the raw logits (no processor but the
    non-finite counter); sample = the counter + a single temperature warper at T (no top-k/top-p/min-p/penalty)."""
    want = ["NonFiniteCounter"] + (["TemperatureLogitsWarper"] if a.decoding == "sample" else [])
    c = eff["config"]
    ok = (eff["processors"] == want and c["do_sample"] is (a.decoding == "sample") and c["num_beams"] == 1
          and (a.decoding == "greedy" or eff["temperature_warper"] == [a.temperature]))
    if not ok:
        sys.exit(f"effective decoding differs from the protocol: {eff} (expected processors {want})")


def _pkg(name):
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


def _cmd(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"unavailable: {e}"


EXIT_OOM = 3  # scripts/common.sh records this as FAILED_OOM


def main():
    a = parse_args()
    out = run_dir_for(a)
    try:
        _main(a, out)
    except torch.OutOfMemoryError as e:
        out.mkdir(parents=True, exist_ok=True)
        (out / "FAILED_OOM.json").write_text(json.dumps({"error": str(e)[:2000], "argv": sys.argv,
            "max_memory_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
            "at": datetime.datetime.now().astimezone().isoformat()}, indent=2))
        print(f"FAILED_OOM: {out}", file=sys.stderr)
        sys.exit(EXIT_OOM)


def _main(a, out):
    if out.exists() and any(out.iterdir()) and not a.overwrite:
        sys.exit(f"refusing to overwrite non-empty {out} (pass --overwrite)")
    out.mkdir(parents=True, exist_ok=True)
    items, spec = load_items(a.limit)

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=DTYPES[a.dtype], attn_implementation=a.attn_impl,
                                                 device_map={"": 0}).eval()
    t_load = time.perf_counter() - t0
    eos = sorted({tid for tid in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"),
                                  tok.convert_tokens_to_ids("<|endoftext|>")) if isinstance(tid, int) and tid >= 0})
    gc = GenerationConfig(max_new_tokens=a.max_new_tokens, do_sample=a.decoding == "sample",
                          temperature=a.temperature if a.decoding == "sample" else None, top_k=0, top_p=1.0,
                          repetition_penalty=1.0, eos_token_id=eos, pad_token_id=tok.pad_token_id)
    prompts = [tok.apply_chat_template([{"role": "user", "content": it["question"] + SUFFIX}], tokenize=False,
                                       add_generation_prompt=True) for it in items]

    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    t1 = time.perf_counter()
    rows, n_gen_tokens = [], 0
    effective = watch_effective_decoding(model)
    with open(out / "generations.jsonl", "w") as f:
        for b0 in range(0, len(items), a.batch_size):
            chunk, ptxt = items[b0:b0 + a.batch_size], prompts[b0:b0 + a.batch_size]
            enc = tok(ptxt, return_tensors="pt", padding=True).to(0)
            nf = NonFiniteCounter(len(chunk))
            with torch.no_grad():
                gen = model.generate(**enc, generation_config=gc, logits_processor=[nf])
            if b0 == 0:
                check_effective_decoding(effective[0], a)
            if effective[-1] != effective[0]:
                sys.exit(f"effective decoding changed between batches: {effective[0]} vs {effective[-1]}")
            new = gen[:, enc["input_ids"].shape[1]:].cpu().tolist()
            for r, (it, ids) in enumerate(zip(chunk, new)):
                # trim at the first EOS (kept) and drop right padding after it
                cut = next((k + 1 for k, t in enumerate(ids) if t in eos), len(ids))
                ids = ids[:cut]
                text = tok.decode(ids, skip_special_tokens=True)
                boxed, flex = last_boxed(text), last_number(text)
                rec = {"id": it["id"], "batch_index": b0 // a.batch_size, "pos_in_batch": r,
                       "n_prompt_tokens": int(enc["attention_mask"][r].sum()), "gen_ids": ids, "n_gen_tokens": len(ids),
                       "stop": "eos" if ids and ids[-1] in eos else "max_new_tokens", "text": text,
                       "pred_boxed": boxed, "pred_flex": flex, "gold": it["gold"],
                       "correct_boxed": correct(_to_float(boxed), it["gold"]),
                       "correct_flex": correct(_to_float(flex), it["gold"]), "nonfinite_steps": int(nf.counts[r])}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                rows.append(rec)
                n_gen_tokens += len(ids)
            print(f"  batch {b0 // a.batch_size + 1}/{-(-len(items) // a.batch_size)}  "
                  f"{time.perf_counter() - t1:.0f}s  acc_boxed so far {sum(x['correct_boxed'] for x in rows) / len(rows):.3f}",
                  flush=True)
    t_gen = time.perf_counter() - t1

    meta = {
        "arm": "G (amendment 2, exploratory)", "gpu_name": torch.cuda.get_device_name(0),
        "gpu_capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
        "gpu_driver": _cmd(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", "0"]),
        "cuda_runtime_torch": torch.version.cuda, "hostname": socket.gethostname(), "python": sys.version,
        "platform": platform.platform(), "versions": {p: _pkg(p) for p in PKGS},
        "repo_commit": _cmd(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]),
        "repo_dirty": bool(_cmd(["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--", "src", "scripts", "data"])),
        "model": a.model, "model_commit": getattr(model.config, "_commit_hash", None), "dtype": a.dtype,
        "attn_impl": a.attn_impl, "batch_size": a.batch_size, "decoding": a.decoding, "seed": a.seed,
        "generation_config": gc.to_diff_dict(), "effective_decoding": effective[0], "eos_token_ids": eos, "padding_side": "left",
        "chat_template_sha256": hashlib.sha256((tok.chat_template or "").encode()).hexdigest(),
        "prompt_suffix": SUFFIX, "items": {k: spec[k] for k in ("dataset", "config", "split", "revision", "items_sha256")},
        "n_items": len(rows), "limit": a.limit,
        "determinism": {"CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                        "use_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                        "cudnn_benchmark": torch.backends.cudnn.benchmark,
                        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32},
        "acc_boxed": sum(x["correct_boxed"] for x in rows) / len(rows),
        "acc_flex": sum(x["correct_flex"] for x in rows) / len(rows),
        "n_truncated": sum(x["stop"] == "max_new_tokens" for x in rows),
        "n_nonfinite_items": sum(x["nonfinite_steps"] > 0 for x in rows), "n_gen_tokens": n_gen_tokens,
        "wallclock_load_s": round(t_load, 1), "wallclock_gen_s": round(t_gen, 1),
        "tokens_per_s": round(n_gen_tokens / t_gen, 1) if t_gen > 0 else None,
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "alloc_retries": torch.cuda.memory_stats().get("num_alloc_retries"),  # allocator freed its cache and retried
        "argv": sys.argv,
        "finished_at": datetime.datetime.now().astimezone().isoformat(),
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))  # written last = cell complete
    print(json.dumps({k: meta[k] for k in ("acc_boxed", "acc_flex", "n_truncated", "n_nonfinite_items",
                                           "wallclock_gen_s", "tokens_per_s", "peak_gpu_mem_gb")}))
    print(f"run_dir {out}")
    if meta["n_nonfinite_items"]:
        print(f"WARNING: non-finite logits in {meta['n_nonfinite_items']} items", file=sys.stderr)


if __name__ == "__main__":
    main()
