"""POST HOC cross-check of v4_direction.py: drops / leapfrogs recomputed from the raw per-item logs with separate code.
Shares only the run-directory lookup (v4_lib.run_specs) with the pipeline; scoring, alignment and counting are re-implemented here:
MMLU letters = argmax of the raw loglik over the shown options, read from samples_mmlu_*.jsonl (lm-eval filtered_resps),
correct = argmax == target as shown; items matched by (subject, doc_id). Ties: first index; for option-shift draws the
pipeline breaks ties in the ORIGINAL option order, so both rules are reported there and the match uses the original-order rule.
Commonsense = token-mean argmax, from logliks_{task}.jsonl and samples_{task}.jsonl; continuation token counts from the
model tokenizer (len(tok(context + continuation)) - len(tok(context)), lm-eval's whitespace rule). First index wins ties."""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

import v4_lib as L

os.environ.setdefault("HF_HUB_OFFLINE", "1")


def path(fam, bench, v, d):
    return [s for s in L.run_specs(fam, bench) if s[0] == v and s[1] == d][0][2:4]


def mmlu_correct(p, shift=0):
    """shift k > 0: break ties by first index in the ORIGINAL option order (original option i was shown at (i + k) % 4)."""
    out = {}
    for f in sorted(glob.glob(str(Path(p) / "samples_mmlu_*.jsonl"))):
        subj = Path(f).name[len("samples_"):-len(".jsonl")]
        for line in open(f):
            r = json.loads(line)
            ll = [x[0] for x in r["filtered_resps"]]
            pick = int(np.argmax(ll)) if not shift else (int(np.argmax([ll[(i + shift) % 4] for i in range(4)])) + shift) % 4
            out[(subj, r["doc_id"])] = pick == r["target"]
    return out


_TOK = {}


def cs_correct(p, task):
    meta = json.loads((Path(p) / "metadata.json").read_text())
    from transformers import AutoTokenizer
    name = meta["model"]
    if name not in _TOK:
        _TOK[name] = AutoTokenizer.from_pretrained(name)
    tok = _TOK[name]
    args = {}
    for line in open(Path(p) / f"samples_{task}.jsonl"):
        r = json.loads(line); args[r["doc_id"]] = r["arguments"]
    out = {}
    for line in open(Path(p) / f"logliks_{task}.jsonl"):
        r = json.loads(line)
        sc = []
        for ll, (ctx, cont) in zip(r["lls"], args[r["doc_id"]]):
            if ctx.endswith(" "):
                ctx, cont = ctx[:-1], " " + cont
            n = len(tok(ctx + cont)["input_ids"]) - len(tok(ctx)["input_ids"])
            sc.append(ll / n)
        out[r["doc_id"]] = int(np.argmax(sc)) == r["target"]
    return out


def counts(a, b):
    keys = sorted(set(a) & set(b))
    dr = sum(a[k] and not b[k] for k in keys); lp = sum((not a[k]) and b[k] for k in keys)
    return {"n": len(keys), "drops": dr, "leaps": lp, "f": lp / (dr + lp)}


def pipeline(fam, bench, va, da, vb, db):
    D = L.Data(fam, bench)
    it = D.items("raw" if bench == "mmlu" else "token")
    ca, cb = it[(va, da)]["correct"].astype(bool), it[(vb, db)]["correct"].astype(bool)
    dr, lp = int((ca & ~cb).sum()), int((~ca & cb).sum())
    return {"n": int(D.n), "drops": dr, "leaps": lp, "f": lp / (dr + lp)}


CHECKS = [("llama", "mmlu", "base", "t0", "gptq", "t0"), ("llama", "mmlu", "base", "s2", "gptq", "s2"), ("llama", "mmlu", "base", "t0", "base", "s2"),
          ("llama", "mmlu", "base", "t0", "base", "t4"), ("qwen", "mmlu", "base", "f1", "bnb4", "f1"), ("qwen", "mmlu", "awq", "t1", "awq", "t3"),
          ("qwen", "arc_easy", "base", "t0", "awq", "t0"), ("qwen", "arc_easy", "base", "t1", "base", "t3"), ("llama", "hellaswag", "base", "f2", "gptq3", "f2")]


def main():
    rows, ok = [], True
    for fam, bench, va, da, vb, db in CHECKS:
        (pa, ta), (pb, tb) = path(fam, bench, va, da), path(fam, bench, vb, db)
        extra = {}
        if bench == "mmlu":
            a, b = mmlu_correct(pa), mmlu_correct(pb)
            if "s" in (da[0], db[0]):                       # option-shift draws: report both tie rules
                extra["independent_ties_in_shown_order"] = counts(a, b)
                a, b = mmlu_correct(pa, int(da[1]) if da[0] == "s" else 0), mmlu_correct(pb, int(db[1]) if db[0] == "s" else 0)
        else:
            a, b = cs_correct(pa, ta), cs_correct(pb, tb)
        ind, pip = counts(a, b), pipeline(fam, bench, va, da, vb, db)
        same = ind == pip
        ok &= same
        rows.append({"cell": f"{fam} {bench} {va}:{da} -> {vb}:{db}", "independent": ind, "pipeline": pip, "match": same, **extra})
        print(rows[-1], flush=True)
    L.dump("direction_check.json", {"label": L.POSTHOC, "doc": __doc__, "all_match": bool(ok), "rows": rows})
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
