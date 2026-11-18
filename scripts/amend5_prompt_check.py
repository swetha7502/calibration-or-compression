"""Amendment 5 pre-run check (CPU, no model run): with Llama-3.1-8B-Instruct's tokenizer, build every prompt of every condition
(T0-T4, F1-F5) through the harness and confirm the scored continuation token ids are identical to T0's for every item and option
(lm-eval _encode_pair semantics; Llama adds a BOS token). Also reports prompt lengths for the memory / time projection.

    python scripts/amend5_prompt_check.py --out FILE.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "analysis"))
import amend4_conditions as C  # noqa: E402
from amend4_checks import cont_token_ids  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default="meta-llama/Llama-3.1-8B-Instruct")
    a = ap.parse_args()
    from lm_eval.tasks import TaskManager
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    out = {}
    for t in C.TASKS:
        ref, row = None, {}
        for cond in ("t0", "t1", "t2", "t3", "t4", "f1", "f2", "f3", "f4", "f5"):
            if cond == "t0":
                tasks, nf = [TaskManager().load([t])["tasks"][t]], 0
            else:
                tasks, nf, _ = C.build_tasks(cond, t)
            k = tasks[0]
            k.set_config(key="num_fewshot", value=nf)
            k.set_fewshot_seed(1234)
            docs = list(k.eval_docs)
            ctx = [k.fewshot_context(d, nf) for d in docs]
            conts = [[" " + c for c in k.doc_to_choice(d)] for d in docs]
            ids = [[cont_token_ids(tok, c, x) for x in cs] for c, cs in zip(ctx, conts)]
            if ref is None:
                ref = ids
            differ = sum(a_[0] != b_[0] for x, y in zip(ids, ref) for a_, b_ in zip(x, y))
            notprefix = sum(not a_[1] for x in ids for a_ in x)
            L = np.array([len(tok(c)["input_ids"]) + max(len(i[0]) for i in x) for c, x in zip(ctx, ids)])
            row[cond] = {"differ_from_t0": differ, "not_prefix": notprefix, "max_len": int(L.max()), "mean_len": float(L.mean()), "n": len(docs)}
            print(t, cond, row[cond], flush=True)
        out[t] = row
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
