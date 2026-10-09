"""Build a C4 calibration set: N samples x SEQLEN tokens, reproducible from (seed, shard, tokenizer).

    python src/make_calib.py --seed 0 --tokenizer Qwen/Qwen2.5-7B-Instruct --out calib.json

Classic GPTQ sampling: shuffle the documents of one C4 train shard with the seed, keep documents with at
least SEQLEN + 1 tokens, take one random SEQLEN-token window from each until N samples. Every sample is
logged with its ID (shard, doc_index, url, start token), and the token ids are stored so GPTQ and AWQ for
the same seed calibrate on exactly the same tokens. CPU only. Runs in either env (transformers + hf_hub).
"""

import argparse
import gzip
import hashlib
import json
import time

import numpy as np
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

SHARD = "en/c4-train.00000-of-01024.json.gz"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--n_samples", type=int, default=128)
    p.add_argument("--seqlen", type=int, default=2048)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    t0 = time.perf_counter()
    path = hf_hub_download("allenai/c4", SHARD, repo_type="dataset")
    with gzip.open(path, "rt") as f:
        docs = [json.loads(line) for line in f]
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    rng = np.random.default_rng(args.seed)
    samples, n_seen = [], 0
    for idx in rng.permutation(len(docs)):
        n_seen += 1
        ids = tok(docs[idx]["text"], add_special_tokens=False)["input_ids"]
        if len(ids) < args.seqlen + 1:
            continue
        start = int(rng.integers(0, len(ids) - args.seqlen + 1))
        samples.append({"doc_index": int(idx), "url": docs[idx]["url"], "doc_tokens": len(ids), "start": start,
                        "input_ids": ids[start:start + args.seqlen]})
        if len(samples) == args.n_samples:
            break
    if len(samples) < args.n_samples:
        raise SystemExit(f"only {len(samples)} documents with >= {args.seqlen + 1} tokens in {SHARD}")
    flat = np.array([s["input_ids"] for s in samples], dtype=np.int64)
    out = {"dataset": "allenai/c4", "shard": SHARD, "seed": args.seed, "tokenizer": args.tokenizer,
           "n_samples": args.n_samples, "seqlen": args.seqlen, "docs_in_shard": len(docs), "docs_scanned": n_seen,
           "tokens_sha256": hashlib.sha256(flat.tobytes()).hexdigest(),
           "wallclock_s": round(time.perf_counter() - t0, 1), "samples": samples}
    with open(args.out, "w") as f:
        json.dump(out, f)
    print(f"{args.out}: {args.n_samples} x {args.seqlen} tokens, scanned {n_seen} docs, sha256 {out['tokens_sha256'][:16]}")


if __name__ == "__main__":
    main()
