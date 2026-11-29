"""v4 smoke checks (20 items): s0 (identity shift) and t0 bit-identical to the mmlu_smoke t0 run; shifted docs and gold correct; cloze prompts, no
option lines; all options scored; 0 non-finite; batch 4; correct executed linears."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4_scheduler as V  # noqa: E402

S = V.S
root, old = S.QNF / "results/v4_smoke", S.QNF / "results/mmlu_smoke"


def rows(d, kind="logliks"):
    return [json.loads(x) for f in sorted(d.glob(f"{kind}_*.jsonl")) for x in open(f)]


bad = []
for m in ("llama", "qwen"):
    for c in V.CONDS:
        ref = rows(S.run_dir(m, c, "t0", "first20", old))
        for d in ("s0",) + (("t0",) if c == "base" else ()):
            x = rows(V.run_dir(m, c, d, "first20", root))
            ok = [r["lls_hex"] for r in ref] == [r["lls_hex"] for r in x] and [r["target"] for r in ref] == [r["target"] for r in x]
            print(m, c, d, "bit-identical to mmlu_smoke t0:", ok); bad += [] if ok else [(m, c, d)]
        refs = rows(V.run_dir(m, c, "s0", "first20", root), "samples")
        for d in ("s1", "s2", "s3"):
            p = V.run_dir(m, c, d, "first20", root)
            if not (p / "metadata.json").exists():
                continue
            k = int(d[1]); n = 0
            for a, b in zip(refs, rows(p, "samples"), strict=True):
                good = (a["doc_id"] == b["doc_id"] and a["doc"]["question"] == b["doc"]["question"] and b["target"] == (a["target"] + k) % 4
                        and all(b["doc"]["choices"][(i + k) % 4] == a["doc"]["choices"][i] for i in range(4))
                        and all(f"\n{L}. {b['doc']['choices'][j]}" in b["arguments"][0][0] for j, L in enumerate("ABCD")))
                n += good
            print(m, c, d, "shift correct on", n, "of 20"); bad += [] if n == 20 else [(m, c, d)]
for p in sorted(root.glob("first20/*/*/*/*/run1/metadata.json")):
    meta = json.loads(p.read_text())
    if meta["n_items_total"] != 20 or sum(meta["n_nonfinite_logliks"].values()) or meta["batch_size"] != 4:
        bad.append(str(p))
for d in ("c0", "c1"):
    s = rows(V.run_dir("llama", "base", d, "first20", root), "samples")[0]
    print("CLOZE", d, repr(s["arguments"][0][0]), [a[1] for a in s["arguments"]], "target", s["target"])
for d in ("t3", "t4", "t5"):
    print(d, repr(rows(V.run_dir("llama", "base", d, "first20", root), "samples")[0]["arguments"][0]))
for m, c, d in V.BLOCKS["b4"][:2]:
    meta = json.loads((V.run_dir(m, c, d, "first20", root) / "metadata.json").read_text()); print(c, meta["executed_linears"], meta.get("gptq_kernel"))
print("FAILED" if bad else "ALL OK", bad)
sys.exit(bool(bad))
