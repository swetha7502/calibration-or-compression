"""Worst-case memory test: scripts/mmlu_run_eval.py (imported, not modified) on the 20 longest prompts of a draw (the first batches of the
full run, which is where the OOM happened). Same arguments as mmlu_run_eval.py, with --ids longest20."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mmlu_run_eval as E  # noqa: E402


def longest20(draw, model):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    tasks, nf, _ = E.C.build_tasks(draw)
    rows = []
    for t in tasks:
        t.set_config(key="num_fewshot", value=nf)
        t.set_fewshot_seed(1234)
        ctx = [t.fewshot_context(d, nf) for d in t.test_docs()]
        rows += [(len(x), t.config.task, i) for i, x in enumerate(tok(ctx)["input_ids"])]
    rows.sort(reverse=True)
    print("longest prompts (tokens):", [r[0] for r in rows[:5]], flush=True)
    out = {}
    for _, task, i in rows[:20]:
        out.setdefault(task, []).append(i)
    return out


if __name__ == "__main__":
    a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    ids = longest20(a["--draw"], a["--model"])
    E.EXPECTED["longest20"] = 20
    E.ids_for = lambda which: ids
    E.main()
