"""Amendment 3 (EXPLORATORY): exact evaluation conditions. N1 exemplar sets, N2 templates, N4 parameters.

    python src/a3_conditions.py --write     # draws the exemplars, writes data/amendment_3/conditions.json

N1: one fixed set of 3 exemplars per task and set, used for EVERY item, drawn with random.Random(seed).sample(range(n_train), 3)
    from the task's train split (after the task's own process_docs), never re-drawn. The harness's default sampler is not used: it
    draws different exemplars for each item, so a fewshot seed alone does not give an exemplar set.
N2: zero-shot, one alternative doc_to_text per task; the harness default arm is the reference cell itself.
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CONDITIONS_JSON = REPO / "data" / "amendment_3" / "conditions.json"
TASKS = ("arc_easy", "boolq", "piqa", "openbookqa", "hellaswag")
N_SHOT = 3
FEWSHOT_SEEDS = {"n1_a": 1001, "n1_b": 1002}
TEMPLATES = {
    "arc_easy": "Q: {{question}}\nA:",
    "boolq": "{{passage}}\nQ: {{question}}?\nA:",
    "piqa": "Goal: {{goal}}\nSolution:",
    "openbookqa": "Question: {{question_stem}}\nAnswer:",
    "hellaswag": "Complete the description with the most plausible ending.\n{{query}}",
}
WEIGHT_NOISE = {"n4_s1e-4": {"sigma": 1e-4, "seed": 20261104}, "n4_s5e-4": {"sigma": 5e-4, "seed": 20261105}}
PROMPT_CONDITIONS = ("n1_a", "n1_b", "n2_alt")


def doc_hash(doc):
    return hashlib.sha256(json.dumps(doc, sort_keys=True, default=str).encode()).hexdigest()[:16]


def write_conditions():
    from lm_eval.tasks import TaskManager
    tasks = TaskManager().load(list(TASKS))["tasks"]
    out = {"n_shot": N_SHOT, "fewshot_seeds": FEWSHOT_SEEDS, "templates": TEMPLATES, "weight_noise": WEIGHT_NOISE, "exemplars": {}}
    for name in TASKS:
        task = tasks[name]
        train = task.training_docs()
        out["exemplars"][name] = {"train_size": len(train)}
        for cond, seed in FEWSHOT_SEEDS.items():
            ids = random.Random(seed).sample(range(len(train)), N_SHOT)
            docs = [train[i] for i in ids]
            out["exemplars"][name][cond] = {"ids": ids, "doc_sha": [doc_hash(d) for d in docs],
                                            "targets": [str(task.doc_to_target(d)) for d in docs]}
        assert not set(out["exemplars"][name]["n1_a"]["ids"]) & set(out["exemplars"][name]["n1_b"]["ids"]), name
    CONDITIONS_JSON.parent.mkdir(parents=True, exist_ok=True)
    CONDITIONS_JSON.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["exemplars"], indent=1))


def load_conditions():
    return json.loads(CONDITIONS_JSON.read_text())


def build_tasks(condition, task_names):
    """-> (list of harness Task objects with the condition applied, num_fewshot, record for metadata.json)."""
    from lm_eval.api.samplers import FirstNSampler
    from lm_eval.tasks import TaskManager
    cfg = load_conditions()
    tasks = TaskManager().load(list(task_names))["tasks"]
    record = {"condition": condition, "tasks": {}}
    for name, task in tasks.items():
        if condition == "n2_alt":
            task.config.doc_to_text = cfg["templates"][name]
            record["tasks"][name] = {"doc_to_text": cfg["templates"][name]}
            continue
        train = task.training_docs()
        ex = cfg["exemplars"][name][condition]
        docs = [train[i] for i in ex["ids"]]
        if [doc_hash(d) for d in docs] != ex["doc_sha"]:
            raise SystemExit(f"{name}/{condition}: exemplars do not match conditions.json")
        task.sampler = FirstNSampler(docs)
        record["tasks"][name] = {"exemplar_ids": ex["ids"], "doc_sha": ex["doc_sha"]}
    return list(tasks.values()), (cfg["n_shot"] if condition != "n2_alt" else 0), record


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true")
    if ap.parse_args().write:
        write_conditions()
