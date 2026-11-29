"""MMLU setup (run once): checks the dataset, freezes the few-shot sets, the stratified subsample and the template text.

    python scripts/mmlu_setup.py            # writes data/mmlu/{fewshot_sets,subsample_ids,templates,first200_ids}.json

Few-shot: the study's k = 3 (scripts/amend4_tasks/fewshot_draws.json). k < 5, so each of the 3 sets is a seeded random subset of size 3 of
the subject's 5 dev examples (seeds 2001-2003; random.Random(seed + subject index).sample(range(5), 3)), used in drawn order.
Subsample: 50 test items per subject x 57 = 2,850, numpy default_rng(20261120 + subject index).choice(n, 50, replace=False), sorted.
Templates (0-shot, as for the other benchmarks): T0 = harness default; T1 = question / choices framing reworded; T2 = instruction line
(the same families as scripts/amend4_tasks). The subject description line and the scored continuations (" A".." D") are unchanged.
"""
import json
import random
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "data" / "mmlu"
K = json.loads((Path(__file__).resolve().parent / "amend4_tasks" / "fewshot_draws.json").read_text())["n_shot"]
OPTS = "A. {{choices[0]}}\nB. {{choices[1]}}\nC. {{choices[2]}}\nD. {{choices[3]}}"
TEMPLATES = {"t0": "{{question.strip()}}\n" + OPTS + "\nAnswer:",
             "t1": "Question: {{question.strip()}}\nChoices:\n" + OPTS + "\nThe answer is:",
             "t2": "Choose the best answer.\n{{question.strip()}}\n" + OPTS + "\nAnswer:"}
FS_SEEDS = {"f0": 2001, "f1": 2002, "f2": 2003}
SUB_SEED, SUB_N = 20261120, 50


def main():
    from lm_eval.tasks import TaskManager
    tasks = TaskManager().load(["mmlu"])["tasks"]
    names = sorted(tasks)
    assert len(names) == 57, len(names)
    counts, fewshot, sub, first = {}, {"k": K, "seeds": FS_SEEDS, "sets": {}}, {"seed": SUB_SEED, "per_subject": SUB_N, "ids": {}}, {}
    left = 200
    for i, n in enumerate(names):
        t = tasks[n]
        test, dev = list(t.test_docs()), list(t.fewshot_docs())
        counts[n] = {"test": len(test), "dev": len(dev)}
        assert len(dev) == 5, f"{n}: {len(dev)} dev examples"
        fewshot["sets"][n] = {f: random.Random(s + i).sample(range(5), K) if K < 5 else random.Random(s + i).sample(range(5), 5) for f, s in FS_SEEDS.items()}
        assert len({tuple(sorted(v)) for v in fewshot["sets"][n].values()}) >= 2, f"{n}: few-shot sets not distinct"
        sub["ids"][n] = sorted(int(x) for x in np.random.default_rng(SUB_SEED + i).choice(len(test), SUB_N, replace=False))
        take = min(left, len(test)); first[n] = list(range(take)); left -= take
    first = {k: v for k, v in first.items() if v}
    total = sum(c["test"] for c in counts.values())
    assert total == 14042, total
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fewshot_sets.json").write_text(json.dumps(fewshot, indent=1))
    (OUT / "subsample_ids.json").write_text(json.dumps(sub, indent=1))
    (OUT / "templates.json").write_text(json.dumps(TEMPLATES, indent=1))
    (OUT / "first200_ids.json").write_text(json.dumps(first, indent=1))
    (OUT / "subject_counts.json").write_text(json.dumps({"total_test": total, "subjects": counts}, indent=1))
    print("subjects", len(names), "test total", total, "min test per subject", min(c["test"] for c in counts.values()),
          "subsample", sum(len(v) for v in sub["ids"].values()), "k", K)


if __name__ == "__main__":
    main()
