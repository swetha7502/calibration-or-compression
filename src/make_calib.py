"""Build a C4 calibration set: N samples x SEQLEN tokens, reproducible from (seed, shard, tokenizer).

    python src/make_calib.py --seed 0 --tokenizer Qwen/Qwen2.5-7B-Instruct --out calib.json

Classic GPTQ sampling: shuffle the documents of one C4 train shard with the seed, keep documents with at
least SEQLEN + 1 tokens, take one random SEQLEN-token window from each until N samples. Every sample is
logged with its ID (shard, doc_index, url, start token), and the token ids are stored so GPTQ and AWQ for
the same seed calibrate on exactly the same tokens. CPU only. Runs in either env (transformers + hf_hub).

    python src/make_calib.py --align_to QWEN_CALIB.json --tokenizer meta-llama/Llama-3.1-8B-Instruct --out calib.json

--align_to: the SAME calibration set for another tokenizer. Same documents (doc_index) and the same text: each
reference window's start is mapped to a character offset (re-tokenizing with the reference tokenizer must
reproduce the stored ids exactly), and the new window is the SEQLEN tokens of the new tokenizer starting at the
first token at/after that character (shifted back only if the document ends too early; logged per sample).
A document with fewer than SEQLEN + 1 tokens under the new tokenizer (it was selected on the reference
tokenizer's length) is SUBSTITUTED by the next document of the same seed's shuffled order that has enough new
tokens and is not already in the set -- the original sampling rule -- with a fresh window (rng seed + 10_000);
logged per sample ("substituted_for").
No special tokens (no BOS), like the reference windows and the classic GPTQ/AWQ calibration windows.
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
    p.add_argument("--seed", type=int, default=None, help="required unless --align_to")
    p.add_argument("--align_to", default=None, help="reference calibration JSON to re-tokenize (same docs + text)")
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
    if args.align_to:
        return align(args, docs, tok, t0)
    if args.seed is None:
        p.error("--seed is required unless --align_to")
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


def align(args, docs, tok, t0):
    ref = json.loads(open(args.align_to).read())
    if ref["shard"] != SHARD:
        raise SystemExit(f"reference uses shard {ref['shard']}, this script {SHARD}")
    ref_tok = AutoTokenizer.from_pretrained(ref["tokenizer"])
    seqlen = ref["seqlen"]
    samples, n_shifted, to_substitute = [], 0, []
    for slot, s in enumerate(ref["samples"]):
        text = docs[s["doc_index"]]["text"]
        enc = ref_tok(text, add_special_tokens=False, return_offsets_mapping=True)
        if enc["input_ids"][s["start"]:s["start"] + seqlen] != s["input_ids"]:
            raise SystemExit(f"doc {s['doc_index']}: reference tokenization not reproduced; cannot align")
        char_start = enc["offset_mapping"][s["start"]][0]
        new = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        if len(new["input_ids"]) < seqlen + 1:
            to_substitute.append((slot, s["doc_index"], len(new["input_ids"])))
            samples.append(None)
            continue
        starts = [o[0] for o in new["offset_mapping"]]
        i = next((k for k, c in enumerate(starts) if c >= char_start), len(starts))
        shifted = i + seqlen > len(new["input_ids"])
        if shifted:
            i = len(new["input_ids"]) - seqlen
            n_shifted += 1
        samples.append({"doc_index": s["doc_index"], "url": s["url"], "doc_tokens": len(new["input_ids"]), "start": i,
                        "char_start": starts[i], "ref_char_start": char_start, "shifted_back": shifted,
                        "input_ids": new["input_ids"][i:i + seqlen]})
    used = {s["doc_index"] for s in ref["samples"]}
    order = iter(np.random.default_rng(ref["seed"]).permutation(len(docs)))
    rng_start = np.random.default_rng(ref["seed"] + 10_000)
    for slot, old_doc, old_len in to_substitute:
        for idx in order:
            idx = int(idx)
            if idx in used:
                continue
            ids = tok(docs[idx]["text"], add_special_tokens=False)["input_ids"]
            if len(ids) >= seqlen + 1:
                break
        else:
            raise SystemExit("ran out of documents for substitution")
        used.add(idx)
        start = int(rng_start.integers(0, len(ids) - seqlen + 1))
        samples[slot] = {"doc_index": idx, "url": docs[idx]["url"], "doc_tokens": len(ids), "start": start,
                         "substituted_for": {"doc_index": old_doc, "new_tokenizer_tokens": old_len},
                         "input_ids": ids[start:start + seqlen]}
    flat = np.array([s["input_ids"] for s in samples], dtype=np.int64)
    out = {"dataset": ref["dataset"], "shard": SHARD, "seed": ref["seed"], "tokenizer": args.tokenizer,
           "aligned_to": {"file": args.align_to, "tokenizer": ref["tokenizer"], "tokens_sha256": ref["tokens_sha256"]},
           "n_samples": len(samples), "seqlen": seqlen, "docs_in_shard": len(docs), "n_shifted_back": n_shifted,
           "n_substituted": len(to_substitute),
           "tokens_sha256": hashlib.sha256(flat.tobytes()).hexdigest(),
           "wallclock_s": round(time.perf_counter() - t0, 1), "samples": samples}
    with open(args.out, "w") as f:
        json.dump(out, f)
    print(f"{args.out}: {len(samples)} x {seqlen} tokens aligned to {args.align_to} "
          f"({n_shifted} windows shifted back, {len(to_substitute)} documents substituted), sha256 {out['tokens_sha256'][:16]}")


if __name__ == "__main__":
    main()
