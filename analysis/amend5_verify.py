"""Amendment 5 verification (docs/amendment5.md section 7), Llama. Copy of analysis/amend4_verify.py with Llama paths and tokenizer, and the
exemplar ids compared with Qwen's draws (scripts/amend4_tasks/fewshot_draws.json). Independent of the analysis code and src/metrics.py.

    python analysis/amend5_verify.py --analysis DIR/amend5_analysis.json --out DIR/amend5_verify.json

1. Recompute 3 random cells' compression flip rates (per draw, token-mean and raw) from raw samples_*.jsonl; compare with the analysis.
2. Item counts and doc ids identical across all 40 runs per task.
3. Exemplar ids per few-shot draw, read from each run's metadata; draws must differ.
4. SHA-256 of every file in docs/amend4_checksums_before.txt, recomputed and compared.
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from amend4_analyze import METHODS, SOURCES, TASKS, VARIANTS  # noqa: E402  (names only)
from amend5_analyze import run_path  # noqa: E402  (paths only)


def read(d, name):
    rows = sorted((json.loads(l) for l in open(d / f"samples_{name}.jsonl")), key=lambda s: s["doc_id"])
    return [s["doc_id"] for s in rows], [int(s["target"]) for s in rows], [[float(r[0][0]) for r in s["resps"]] for s in rows], \
        [[(a[0], a[1]) for a in s["arguments"]] for s in rows]


def toklen(tok, pairs):
    out = []
    for ctx, cont in pairs:
        c = ctx.rstrip()
        out.append(len(tok(c + ctx[len(c):] + cont)["input_ids"]) - len(tok(c)["input_ids"]))
    return out


def correct(lls, tgt, lens=None):
    res = []
    for i, (l, t) in enumerate(zip(lls, tgt)):
        s = [x / n for x, n in zip(l, lens[i])] if lens else l
        res.append(max(range(len(s)), key=lambda k: (s[k], -k)) == t)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    an = json.loads(Path(a.analysis).read_text())
    rep = {"flip_recompute": [], "alignment": {}, "exemplars": {}, "checksums": {}}
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct", local_files_only=True)
    rng = random.Random(20261116)
    picks = [(rng.choice(TASKS), rng.choice(list(SOURCES)), rng.choice(METHODS)) for _ in range(3)]
    for task, src, m in picks:
        for d in SOURCES[src]:
            pb, nb = run_path("base", d, task)
            pq, nq = run_path(m, d, task)
            ib, tb, lb, ab = read(pb, nb)
            iq, tq, lq, aq = read(pq, nq)
            assert ib == iq and tb == tq
            for mode in ("token", "raw"):
                lb_, lq_ = (None, None) if mode == "raw" else ([toklen(tok, x) for x in ab], [toklen(tok, x) for x in aq])
                cb, cq = correct(lb, tb, lb_), correct(lq, tq, lq_)
                mine = sum(x != y for x, y in zip(cb, cq)) / len(cb)
                theirs = an[task][mode]["cells"][f"{src}|{m}"]["comp_per_draw"][d]
                rep["flip_recompute"].append({"task": task, "source": src, "method": m, "draw": d, "mode": mode,
                                              "recomputed": mine, "analysis": theirs, "match": abs(mine - theirs) < 1e-12})
    for task in TASKS:
        ids = {}
        for v in VARIANTS:
            for conds in SOURCES.values():
                for d in conds:
                    p, name = run_path(v, d, task)
                    ids[f"{v}|{d}"] = [json.loads(l)["doc_id"] for l in open(p / f"logliks_{name}.jsonl")]
        ref = next(iter(ids.values()))
        rep["alignment"][task] = {"n_runs": len(ids), "n_items": len(ref), "all_identical": all(sorted(x) == sorted(ref) for x in ids.values())}
    for task in TASKS:
        e = {}
        for d in SOURCES["B"]:
            p, _ = run_path("base", d, task)
            md = json.loads((p / "metadata.json").read_text())
            rec = (md.get("amendment_5") or {}).get("condition") or {}
            e[d] = rec.get("exemplar_ids") or (rec.get("tasks", {}).get(task, {}).get("exemplar_ids"))
        qwen = json.loads((ROOT / "scripts" / "amend4_tasks" / "fewshot_draws.json").read_text())["draws"][task]
        rep["exemplars"][task] = {"ids": e, "all_distinct": len({tuple(sorted(v)) for v in e.values() if v}) == 5,
                                  "equal_to_qwen": all(e[d] == qwen[d]["ids"] for d in SOURCES["B"])}
    before = {}
    for line in (ROOT / "docs" / "amend5_checksums_before.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            h, f = line.split(maxsplit=1)
            before[f] = h
    changed = {f: "MISSING" if not (ROOT / f).exists() else "CHANGED" for f, h in before.items()
               if not (ROOT / f).exists() or hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != h}
    rep["checksums"] = {"n_files": len(before), "changed": changed, "all_identical": not changed}
    Path(a.out).write_text(json.dumps(rep, indent=1))
    ok = all(r["match"] for r in rep["flip_recompute"]) and all(v["all_identical"] for v in rep["alignment"].values()) \
        and all(v["all_distinct"] and v["equal_to_qwen"] for v in rep["exemplars"].values()) and rep["checksums"]["all_identical"]
    for r in rep["flip_recompute"]:
        print(f"{r['task']:10s} {r['source']} {r['method']:4s} {r['draw']} {r['mode']:5s} recomputed {r['recomputed']:.6f} analysis {r['analysis']:.6f} {'OK' if r['match'] else 'MISMATCH'}")
    print("alignment:", {t: (v["n_runs"], v["n_items"], v["all_identical"]) for t, v in rep["alignment"].items()})
    print("exemplars distinct / equal to Qwen:", {t: (v["all_distinct"], v["equal_to_qwen"]) for t, v in rep["exemplars"].items()})
    print("checksums:", rep["checksums"]["n_files"], "files; changed:", changed or "none")
    print("ALL CHECKS PASS" if ok else "!! SOME CHECK FAILED")


if __name__ == "__main__":
    main()
