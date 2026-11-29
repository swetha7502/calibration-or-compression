"""MMLU analysis (run automatically at the end of the scheduler; also by hand). MMLU is analysed only within itself.

    python analysis/mmlu_analyze.py [--root DIR --ids full|sub|first20 --out DIR --report FILE --B 10000]

Reuses analysis/v2_analyze.py (vectors, stats; imported, not modified) with the MMLU draws: templates t0-t2 (0-shot) and few-shot sets f0-f2.
Loader: the 57 subject files of a run are concatenated; doc ids are mapped back to the original test index (metadata mmlu.doc_index_map);
runs are restricted to the model's item set (decision.json: full or the 2,850-item subsample; a full Llama timing run is restricted to the
subsample ids if Llama runs subsampled). The answer options are single tokens, so token-mean = unnormalized scoring (asserted).
Statistics as in v2: AllFlips; compression (base vs quantized, same draw) vs noise floors (base-base and quant-quant across draws);
symmetric LARGER / SIMILAR / SMALLER label and +-1 pp equivalence; direction (delta acc / Brier / NLL / debiased ECE, mean over 6 draws,
paired item bootstrap CI, exact sign-flip test over the 6 draws, Holm over the 3 methods); drops / leapfrogs / all-flips per draw;
oriented base-vs-base reference; per-subject breakdown (exploratory). If Llama ran on the full set, the same analysis restricted to the
subsample ids is reported next to it.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "src")); sys.path.insert(0, str(HERE.parent / "scripts"))
import metrics as M  # noqa: E402
import v2_analyze as V2  # noqa: E402
import mmlu_scheduler as S  # noqa: E402  (run paths only)
import mmlu_conditions as C  # noqa: E402

SRC6 = {"A": ("t0", "t1", "t2"), "B": ("f0", "f1", "f2")}
DRAWS6 = SRC6["A"] + SRC6["B"]


def set_draws(src):
    """Point the imported v2 statistics at a set of draws (module globals read at call time)."""
    V2.SRC, V2.DRAWS = src, tuple(d for c in src.values() for d in c)


set_draws(SRC6)
COND = ("base", "gptq", "awq", "bnb4")
SUBJ = sorted(json.loads((C.DATA / "subject_counts.json").read_text())["subjects"])


def load_run(d, keep=None):
    meta = json.loads((d / "metadata.json").read_text())
    imap = meta.get("mmlu", {}).get("doc_index_map")
    parts = []
    for f in sorted(d.glob("logliks_mmlu_*.jsonl")):
        subj = f.name[len("logliks_"):-len(".jsonl")]
        r = M.load_logliks(f)
        orig = np.array([imap[subj][i] for i in r["doc_ids"]]) if imap else r["doc_ids"]
        key = SUBJ.index(subj) * 100_000 + orig
        sel = np.ones(len(key), bool) if keep is None else np.isin(key, keep)
        parts.append({k: (v[sel] if k != "doc_ids" else key[sel]) for k, v in r.items()})
    run = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    o = np.argsort(run["doc_ids"], kind="stable")
    run = {k: v[o] for k, v in run.items()}
    run["toklens"] = np.ones_like(run["lens"])       # single-token options (" A".." D"): token-mean = raw
    return run


def rdir(model, c, d, ids_dir, root):
    """Run dir of a cell; falls back to the batch-2 dir (logged deviation) if the batch-4 run does not exist."""
    p = S.run_dir(model, c, d, ids_dir, root)
    q = Path(str(p).replace(f"/bs{S.BATCH}_", "/bs2_"))
    return q if not (p / "metadata.json").exists() and (q / "metadata.json").exists() else p


def have(model, c, d, ids_dir, root, timing=False):
    return (rdir(model, c, d, ids_dir, root) / "metadata.json").exists() or (timing and c == "base" and d == "f0")


def distinct_fewshot_ids():
    """Items of the subjects whose three few-shot sets are three different exemplar sets (post hoc sensitivity; the setup check was weak)."""
    fs = json.loads((C.DATA / "fewshot_sets.json").read_text())["sets"]
    ok = [k for k, v in fs.items() if len({tuple(sorted(x)) for x in v.values()}) == 3]
    n = json.loads((C.DATA / "subject_counts.json").read_text())["subjects"]
    return np.array(sorted(SUBJ.index(k) * 100_000 + i for k in ok for i in range(n[k]["test"]))), len(ok)


def keep_ids(which):
    if which == "full":
        return None
    sets = C.id_sets()
    src = sets["sub"] if which == "sub" else None
    if which == "first20":
        return np.array([SUBJ.index("mmlu_abstract_algebra") * 100_000 + i for i in range(20)])
    return np.array(sorted(SUBJ.index(k) * 100_000 + i for k, v in src.items() for i in v))


def analyze(model, root, ids_dir, keep, B, timing_full_for_f0=False, src=SRC6, note=None):
    set_draws(src)
    vs = [c for c in COND if all(have(model, c, d, ids_dir, root, timing_full_for_f0) for d in V2.DRAWS)]
    missing = {c: [d for d in V2.DRAWS if not have(model, c, d, ids_dir, root, timing_full_for_f0)] for c in COND if c not in vs}
    keys, runs = [], []
    for v in vs:
        for d in V2.DRAWS:
            p = S.run_dir(model, v, d, "full", root) if (timing_full_for_f0 and v == "base" and d == "f0") else rdir(model, v, d, ids_dir, root)
            keys.append((v, d)); runs.append(load_run(p, keep))
    ok, failed = M.split_failed(runs)
    assert not failed, failed
    aligned, dropped = M.align(runs)
    items = {k: M.per_item(r, "token") for k, r in zip(keys, aligned)}
    items_raw = {k: M.per_item(r, "raw") for k, r in zip(keys, aligned)}
    assert all(np.array_equal(items[k]["pred"], items_raw[k]["pred"]) for k in items), "token-mean and raw predictions differ"
    n = len(aligned[0]["target"])
    names, X = V2.vectors(items, vs)
    ece = lambda idx: {(mode, v, d): M.run_metrics(it[(v, d)], idx, 15, [], ("ece_l2db_sqrt",))["ece_l2db_sqrt"]  # noqa: E731
                       for mode, it in (("token", items), ("raw", items_raw)) for v in vs for d in V2.DRAWS}
    point = V2.stats({nm: X.mean(0)[i:i + 1] for i, nm in enumerate(names)}, ece(np.arange(n)[None]), vs)
    rng = np.random.default_rng(0)
    reps = {k: [] for k in point}
    for s0 in range(0, B, 250):
        c = min(250, B - s0)
        idx = rng.integers(0, n, size=(c, n))
        W = np.zeros((c, n)); np.add.at(W, (np.repeat(np.arange(c), n), idx.ravel()), 1.0)
        mm = W @ X / n
        st = V2.stats({nm: mm[:, i] for i, nm in enumerate(names)}, ece(idx), vs)
        for k, v in st.items():
            reps[k].append(v)
    reps = {k: np.concatenate(v) for k, v in reps.items()}
    res = {"model": model, "ids": ids_dir if not timing_full_for_f0 else "sub (base f0 from the full timing run, restricted)", "n_items": n,
           "dropped_nonfinite": len(dropped), "variants": vs, "B": B, "draws": list(V2.DRAWS), "sources": {k: list(v) for k, v in src.items()},
           "missing": missing, "note": note, "stats": {}}
    for k in point:
        if k[0] == "ref":
            continue
        res["stats"]["|".join(k)] = V2.summ(point[k][0], reps[k]) | {"lo90": float(np.percentile(reps[k], 5)), "hi90": float(np.percentile(reps[k], 95))}
    res["per_draw"], res["accuracy"] = {}, {f"{v}|{d}": float(items[(v, d)]["correct"].mean()) for v in vs for d in V2.DRAWS}
    for q in vs[1:]:
        pd_ = {}
        for d in V2.DRAWS:
            b, x = items[("base", d)], items[(q, d)]
            n10 = int(((b["correct"] == 1) & (x["correct"] == 0)).sum()); n01 = int(((b["correct"] == 0) & (x["correct"] == 1)).sum())
            pd_[d] = {"allflips": float((b["pred"] != x["pred"]).mean()), "drops": n10 / n, "leapfrogs": n01 / n, "d_correct": float(x["correct"].mean() - b["correct"].mean()),
                      "mcnemar_p": M.mcnemar_exact(n10, n01)}
        res["per_draw"][q] = pd_
        for k in ("correct", "brier", "nll"):
            vals = [items[(q, d)][k].mean() - items[("base", d)][k].mean() for d in V2.DRAWS]
            res["stats"][f"{q}|all|d_{k}"]["p_signflip"] = V2.sign_flip_p(vals)
    for k in ("correct", "brier", "nll"):
        ps = [res["stats"][f"{q}|all|d_{k}"]["p_signflip"] for q in vs[1:]]
        order = sorted(range(len(ps)), key=lambda i: ps[i]); run_, adj = 0.0, [0.0] * len(ps)
        for r_, i in enumerate(order):
            run_ = max(run_, min(1.0, (len(ps) - r_) * ps[i])); adj[i] = run_
        for q, p in zip(vs[1:], adj):
            res["stats"][f"{q}|all|d_{k}"]["p_holm"] = p
    orng = np.random.default_rng(20261119)
    pairs = [(x, y) if orng.random() < 0.5 else (y, x) for s in V2.SRC.values() for x, y in itertools.combinations(s, 2)]
    Xr = np.stack([items[("base", y)]["correct"] - items[("base", x)]["correct"] for x, y in pairs], 1)
    rr = np.random.default_rng(0); rep = []
    for s0 in range(0, B, 250):
        idx = rr.integers(0, n, size=(min(250, B - s0), n)); rep.append(Xr[idx].mean(1).mean(1))
    rep = np.concatenate(rep)
    res["reference_oriented"] = {"signed": float(Xr.mean()), "lo": float(np.percentile(rep, 2.5)), "hi": float(np.percentile(rep, 97.5)),
                                 "abs_mean": float(np.abs(Xr.mean(0)).mean()), "p_signflip": V2.sign_flip_p(Xr.mean(0))}
    subj = aligned[0]["doc_ids"] // 100_000
    res["per_subject"] = {}
    for si in sorted(set(subj.tolist())):
        sel = subj == si
        res["per_subject"][SUBJ[si]] = {q: {"allflips_median": float(np.median([(items[("base", d)]["pred"][sel] != items[(q, d)]["pred"][sel]).mean() for d in V2.DRAWS])),
                                            "d_acc_mean": float(np.mean([items[(q, d)]["correct"][sel].mean() - items[("base", d)]["correct"][sel].mean() for d in V2.DRAWS])),
                                            "n": int(sel.sum())} for q in vs[1:]}
    return res


def label(s):
    return "LARGER" if s["lo"] > 0 else "SMALLER" if s["hi"] < 0 else "SIMILAR"


def driver_lines(partial):
    f = S.REPO_OUT / "repro_controls.json"
    L = ["- **Driver:** 45 runs used NVIDIA kernel module 595.91.07. Qwen AWQ f0–f2 ran out of memory there and " + ("are being rerun" if partial else "were rerun") +
         " at batch 4 on 595.112.07 (host reboot 2026-11-23) with `expandable_segments`."]
    if f.exists():
        for c in json.loads(f.read_text())["controls"]:
            L.append(f"  - Control, finished cell rerun on the new driver and allocator: {c['cell']}: " + (c["error"] if "error" in c else
                     ("bit-identical" if c["bit_identical"] else f"NOT bit-identical: {c['items_with_any_loglik_difference']} of {c['items']} items differ (max {c['max_abs_loglik_difference']:.4f}), {c['prediction_changes']} predictions change") + f" ({c['items']} items)"))
    return L


def report(results, out, partial=False):
    MN = {"gptq": "GPTQ-W4 s0", "awq": "AWQ-W4 s0", "bnb4": "NF4"}
    SN = {"A": "templates", "B": "few-shot"}
    L = ["# MMLU: compression vs prompt / few-shot noise (EXPLORATORY)" + (" — PARTIAL" if partial else ""), "",
         "MMLU test set (57 subjects), compared only within itself. Draws: templates t0–t2 (0-shot) and few-shot sets f0–f2 (3 of the 5 dev examples per subject, default template). "
         "Flips = AllFlips; single-token options, so token-mean = unnormalized scoring. Paired item bootstrap, B = 10,000.", ""]
    if partial:
        L += ["> **PARTIAL:** 45 of 48 runs. Qwen AWQ-W4 has only its template draws (t0–t2), so it appears only in the section marked PARTIAL below. "
              "Holm p-values in the main Qwen section are over 2 methods and will change when AWQ is added.", ""]
    nc = {"LARGER": 0, "SIMILAR": 0, "SMALLER": 0}
    for key in ("llama (full)", "llama (sub)", "qwen (full)", "qwen (sub)"):
        if key in results:
            r = results[key]
            for q in r["variants"][1:]:
                for src in r["sources"]:
                    nc[label(r["stats"][f"{q}|{src}|comp_minus_base_median"])] += 1
    L += ["## Read this first", "",
          f"- **Compression vs base-model prompt noise on MMLU (main sections; method × source cells): LARGER {nc['LARGER']}, SIMILAR {nc['SIMILAR']}, SMALLER {nc['SMALLER']}.** "
          "On the other five benchmarks W4 compression was mostly SMALLER than or SIMILAR to prompt noise (`results/v2_report.md`); the two are not pooled. "
          "The MMLU floors rest on 3 templates and 3 few-shot sets per source (3 draw pairs), against 5 and 5 (10 pairs) there, and the templates differ.",
          "- **Direction p-values cannot reach 0.05 here by design.** The exact sign-flip test over 6 draws has a smallest two-sided p of 2/64 = 0.031, so the smallest Holm-adjusted p is 0.094 with 3 methods (0.062 with 2; 0.75 in a 3-draw section). "
          "Read the bootstrap CIs; a p_Holm at that minimum means all 6 draws moved the same way.",
          "- **The few-shot noise floor is deflated:** in 22 of 57 subjects two of the three few-shot sets contain the same exemplars (4 pairs are identical in order too, so they contribute exactly zero noise), because the setup check was too weak. "
          "The sensitivity sections use only the 35 subjects with three different sets (post hoc).",
          ] + driver_lines(partial) + [""]
    for key, r in results.items():
        src, k = r["sources"], len(r["draws"])
        L += [f"## {key} — items: {r['ids']} (n = {r['n_items']}); draws: {', '.join(r['draws'])}", ""]
        if r.get("note"):
            L += [f"**{r['note']}**", ""]
        if r.get("missing"):
            L += ["**Not in this section (missing draws):** " + "; ".join(f"{MN[c]} (missing {', '.join(d)})" for c, d in r["missing"].items()), ""]
        hd = [f"vs {SN[x]} noise: diff (pp) [95% CI], label" for x in src]
        L += [f"| Method | Compression flips (median of {k} draws) | " + " | ".join(hd) + f" | Base / quant pair flips ({'; '.join(SN[x] for x in src)}) | Δacc (pp) [95% CI], p_Holm | ΔBrier [CI] | ΔNLL [CI] | ΔECE debiased [CI] |",
              "|---|---|" + "---|" * len(hd) + "---|---|---|---|---|"]
        for q in r["variants"][1:]:
            s = lambda x: r["stats"][x]  # noqa: E731
            c10 = np.median([v["allflips"] for v in r["per_draw"][q].values()])
            cells = []
            for sc in src:
                x = s(f"{q}|{sc}|comp_minus_base_median"); eq = " EQUIV." if -0.01 <= x["lo90"] and x["hi90"] <= 0.01 else ""
                cells.append(f"{100 * x['est']:+.1f} [{100 * x['lo']:+.1f}, {100 * x['hi']:+.1f}] {label(x)}{eq}")
            fl = "; ".join(f"{100 * s(f'{q}|{sc}|base_median')['est']:.1f}/{100 * s(f'{q}|{sc}|quant_median')['est']:.1f}%" for sc in src)
            d = s(f"{q}|all|d_correct")
            g = lambda x: f"{s(x)['est']:+.4f} [{s(x)['lo']:+.4f}, {s(x)['hi']:+.4f}]"  # noqa: E731
            L.append(f"| {MN[q]} | {100 * c10:.1f}% | " + " | ".join(cells) + f" | {fl} | {100 * d['est']:+.2f} [{100 * d['lo']:+.2f}, {100 * d['hi']:+.2f}], {d['p_holm']:.3f} | "
                     f"{g(f'{q}|all|d_brier')} | {g(f'{q}|all|d_nll')} | {g(f'{q}|all|d_ece_token')} |")
        ro = r["reference_oriented"]
        L += ["", f"Reference (base draw vs base draw, all pairs, fixed random orientation): signed {100 * ro['signed']:+.2f} pp [{100 * ro['lo']:+.2f}, {100 * ro['hi']:+.2f}], mean |Δacc| {100 * ro['abs_mean']:.2f} pp.", "",
              "Per draw (drops / leapfrogs / all-flips, %):", ""]
        for q in r["variants"][1:]:
            L.append(f"- {MN[q]}: " + "; ".join(f"{d} {100 * v['drops']:.1f}/{100 * v['leapfrogs']:.1f}/{100 * v['allflips']:.1f}" for d, v in r["per_draw"][q].items()))
        L += ["", "Accuracy per run: " + ", ".join(f"{a} {100 * v:.1f}%" for a, v in r["accuracy"].items()), ""]
        if "sensitivity" in key or "PARTIAL" in key:
            continue
        L += ["<details><summary>Per-subject breakdown (EXPLORATORY): compression all-flips median / Δacc mean over the draws</summary>", "",
              "| Subject | n | " + " | ".join(MN[q] for q in r["variants"][1:]) + " |", "|---|---|" + "---|" * (len(r["variants"]) - 1)]
        for subj, v in r["per_subject"].items():
            L.append(f"| {subj[5:]} | {next(iter(v.values()))['n']} | " + " | ".join(f"{100 * v[q]['allflips_median']:.1f}% / {100 * v[q]['d_acc_mean']:+.1f} pp" for q in r["variants"][1:]) + " |")
        L += ["", "</details>", ""]
    Path(out).write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(S.OUT))
    ap.add_argument("--ids", default=None, help="override the item set (testing); default from results/mmlu/decision.json")
    ap.add_argument("--out", default=str(S.OUT / "_analysis"))
    ap.add_argument("--report", default=str(S.REPO_OUT / "report.md"))
    ap.add_argument("--B", type=int, default=10_000)
    a = ap.parse_args()
    root = Path(a.root)
    sens, n_sens = distinct_fewshot_ids()
    partial = False
    dec = {} if a.ids else json.loads((S.REPO_OUT / "decision.json").read_text())["decisions"]
    results = {}
    for model in ("llama", "qwen"):
        mode = a.ids or dec.get(model, {}).get("mode")
        if mode is None:
            continue
        timing = model == "llama" and mode == "sub" and not a.ids
        results[f"{model} ({mode})"] = analyze(model, root, mode, keep_ids(mode), a.B, timing_full_for_f0=timing)
        if model == "llama" and mode == "full" and not a.ids:
            results["llama (full set, restricted to the subsample ids)"] = analyze(model, root, "full", keep_ids("sub"), a.B)
        if not a.ids:
            full_m = [c for c in COND if all(have(model, c, d, mode, root, timing) for d in DRAWS6)]
            only_t = [c for c in COND if c not in full_m and all(have(model, c, d, mode, root, timing) for d in SRC6["A"])]
            if only_t:      # methods with only the template draws: separate, clearly marked section with all methods on those 3 draws
                partial = True
                results[f"{model} ({mode}) — PARTIAL, template draws only"] = analyze(
                    model, root, mode, keep_ids(mode), a.B, src={"A": SRC6["A"]},
                    note=f"PARTIAL: {', '.join(only_t)} has only draws t0–t2; every method is restricted to those 3 draws here, so this section is not comparable with the 6-draw sections.")
            if mode == "full":
                results[f"{model} ({mode}) — sensitivity: {n_sens} subjects with three different few-shot sets (post hoc)"] = analyze(model, root, mode, sens, a.B)
        print("analysed", model, mode, flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "mmlu_analysis.json").write_text(json.dumps(results, indent=1))
    report(results, a.report, partial)
    print("wrote", a.report)


if __name__ == "__main__":
    main()
