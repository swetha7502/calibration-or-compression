"""MMLU conditions shared by the runner, the checks and the analysis. Draws (the study's convention): t0-t2 = templates, 0-shot;
f0-f2 = few-shot sets (3 of the 5 dev examples per subject) with the default template t0. Frozen inputs in data/mmlu/."""
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data" / "mmlu"
DRAWS = ("t0", "t1", "t2", "f0", "f1", "f2")


def build_tasks(draw):
    """-> (list of the 57 harness Task objects with the draw applied, num_fewshot, record)."""
    from lm_eval.api.samplers import FirstNSampler
    from lm_eval.tasks import TaskManager
    T = json.loads((DATA / "templates.json").read_text())
    FS = json.loads((DATA / "fewshot_sets.json").read_text())
    tasks = TaskManager().load(["mmlu"])["tasks"]
    rec = {"draw": draw, "fewshot": {}}
    for name, t in tasks.items():
        if draw.startswith("t"):
            t.config.doc_to_text = T[draw]
        else:
            dev = list(t.fewshot_docs())
            t.sampler = FirstNSampler([dev[i] for i in FS["sets"][name][draw]])
            rec["fewshot"][name] = FS["sets"][name][draw]
    rec["doc_to_text"] = T[draw if draw.startswith("t") else "t0"]
    return list(tasks.values()), (0 if draw.startswith("t") else FS["k"]), rec


def id_sets():
    return {"sub": json.loads((DATA / "subsample_ids.json").read_text())["ids"], "first200": json.loads((DATA / "first200_ids.json").read_text())}
