"""Amendment 4 (EXPLORATORY): conditions. Templates T0-T4 (0-shot) and few-shot draws F1-F5 (3-shot, default template).

T0 = harness default (registered cells), T1 = amendment 3's alternative template (amendment-3 n2_alt cells), T2-T4 = task YAMLs in
scripts/amend4_tasks/. F1-F5: 3 exemplars drawn with random.Random(seed).sample(range(n_train), 3) from the task's train split
(after its process_docs), seeds 1001-1005, used in drawn order for every item via FirstNSampler. F1 and F2 are amendment 3's
n1_a / n1_b (seeds 1001, 1002); this module reproduces their ids, which is checked against data/amendment_3/conditions.json.

    python scripts/amend4_conditions.py --write      # draws, checks, writes scripts/amend4_tasks/fewshot_draws.json
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK_DIR = HERE / "amend4_tasks"
DRAWS_JSON = TASK_DIR / "fewshot_draws.json"
A3_JSON = HERE.parent / "data" / "amendment_3" / "conditions.json"
TASKS = ("arc_easy", "boolq", "piqa", "openbookqa", "hellaswag")
FEWSHOT_SEEDS = {"f1": 1001, "f2": 1002, "f3": 1003, "f4": 1004, "f5": 1005}
N_SHOT = 3


def doc_hash(doc):
    return hashlib.sha256(json.dumps(doc, sort_keys=True, default=str).encode()).hexdigest()[:16]


def write_draws():
    from lm_eval.tasks import TaskManager
    tasks = TaskManager().load(list(TASKS))["tasks"]
    a3 = json.loads(A3_JSON.read_text())["exemplars"]
    out = {"n_shot": N_SHOT, "seeds": FEWSHOT_SEEDS, "draws": {}}
    for name in TASKS:
        task = tasks[name]
        train = task.training_docs()
        d = {"train_size": len(train)}
        for cond, seed in FEWSHOT_SEEDS.items():
            ids = random.Random(seed).sample(range(len(train)), N_SHOT)
            docs = [train[i] for i in ids]
            d[cond] = {"ids": ids, "doc_sha": [doc_hash(x) for x in docs], "targets": [str(task.doc_to_target(x)) for x in docs]}
        for cond, a3c in (("f1", "n1_a"), ("f2", "n1_b")):
            assert d[cond]["ids"] == a3[name][a3c]["ids"] and d[cond]["doc_sha"] == a3[name][a3c]["doc_sha"], (name, cond)
        ids = [tuple(sorted(d[c]["ids"])) for c in FEWSHOT_SEEDS]
        assert len(set(ids)) == len(ids), f"{name}: two draws have the same exemplar set"
        out["draws"][name] = d
    DRAWS_JSON.write_text(json.dumps(out, indent=1) + "\n")
    return out


def build_tasks(condition, task):
    """-> ([harness Task], num_fewshot, record). condition in t2..t4 (YAML) or f3..f5 (exemplar draw)."""
    from lm_eval.api.samplers import FirstNSampler
    from lm_eval.tasks import TaskManager
    if condition.startswith("t"):
        name = f"amend4_{task}_{condition}"
        t = TaskManager(include_path=str(TASK_DIR)).load([name])["tasks"][name]
        return [t], 0, {"condition": condition, "task_name": name, "doc_to_text": t.config.doc_to_text,
                        "yaml_sha256": hashlib.sha256((TASK_DIR / f"{name}.yaml").read_bytes()).hexdigest()}
    draw = json.loads(DRAWS_JSON.read_text())["draws"][task][condition]
    t = TaskManager().load([task])["tasks"][task]
    train = t.training_docs()
    docs = [train[i] for i in draw["ids"]]
    if [doc_hash(x) for x in docs] != draw["doc_sha"]:
        raise SystemExit(f"{task}/{condition}: exemplars do not match {DRAWS_JSON}")
    t.sampler = FirstNSampler(docs)
    return [t], N_SHOT, {"condition": condition, "task_name": task, "exemplar_ids": draw["ids"], "doc_sha": draw["doc_sha"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true")
    if ap.parse_args().write:
        o = write_draws()
        for t, d in o["draws"].items():
            print(t, "train", d["train_size"], {c: d[c]["ids"] for c in FEWSHOT_SEEDS})
