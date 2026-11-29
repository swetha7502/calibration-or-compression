"""v4: write data/mmlu/option_shifts.json (b1), data/mmlu/templates_v2.json (b3) and data/mmlu/templates_cloze.json (b2). Refuses to overwrite."""
import json
from pathlib import Path

D = Path(__file__).resolve().parent.parent / "data" / "mmlu"


def write(name, obj):
    p = D / name
    assert not p.exists(), f"{p} exists; frozen"
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False))


def main():
    from lm_eval.tasks import TaskManager
    tasks = TaskManager().load(["mmlu"])["tasks"]
    gold = {k: [int(d["answer"]) for d in t.test_docs()] for k, t in sorted(tasks.items())}
    sh = {f"s{k}": {"shift": k, "new_position_of_original": [(i + k) % 4 for i in range(4)], "original_at_new_position": [(j - k) % 4 for j in range(4)]} for k in (1, 2, 3)}
    write("option_shifts.json", {"definition": "cyclic shift k: the content of original option i is shown at position (i + k) mod 4 (labels A-D stay in place); gold' = (gold + k) mod 4; "
                                 "template t0, 0-shot, item ids unchanged; shift 0 = the existing t0 runs. To compare answers across shifts map a predicted position j back to (j - k) mod 4.",
                                 "shifts": sh, "original_gold": gold, "shifted_gold": {s: {k: [(g + v["shift"]) % 4 for g in gold[k]] for k in gold} for s, v in sh.items()}})
    c = ["{{choices[%d]}}" % i for i in range(4)]
    q = "{{question.strip()}}"
    write("templates_v2.json", {
        "note": "FormatSpread-style (Sclar et al. 2024) 0-shot variants; each differs from t0 in separator, casing, answer prefix, spacing and option label style. "
                "The scored continuation is ' A'..' D' for every template. t2 (templates.json) is a near-duplicate of t0 (one added instruction line) and is kept but flagged.",
        "near_duplicates": {"t2": "t0"},
        "templates": {
            "t3": f"QUESTION: {q}\n(A) {c[0]}\n(B) {c[1]}\n(C) {c[2]}\n(D) {c[3]}\nANSWER:",
            "t4": f"Q: {q} || A) {c[0]} | B) {c[1]} | C) {c[2]} | D) {c[3]} || A:",
            "t5": f"question :: {q}\n\n[A] {c[0]}\n\n[B] {c[1]}\n\n[C] {c[2]}\n\n[D] {c[3]}\n\nanswer ::"},
        "features": {"t0": "newline separator; no question label; 'A. '; 'Answer:'", "t3": "newline; upper-case 'QUESTION:'; '(A) '; 'ANSWER:'",
                     "t4": "one line, ' | ' and ' || ' separators; 'Q:'; 'A) '; 'A:'", "t5": "blank-line separator; lower-case 'question ::'; '[A] '; 'answer ::'"}})
    write("templates_cloze.json", {"note": "harness mmlu_continuation tasks, prompt = t0 / t1 without the option lines",
                                   "templates": {"c0": f"{q}\nAnswer:", "c1": f"Question: {q}\nThe answer is:"}})


if __name__ == "__main__":
    main()
