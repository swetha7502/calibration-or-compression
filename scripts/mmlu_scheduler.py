"""MMLU scheduler (started once by scripts/mmlu_run_all.sh). 48 runs: Llama then Qwen x {base, GPTQ-W4 s0 (Triton), AWQ-W4 s0, NF4}
x 6 draws {t0, t1, t2 (0-shot templates), f0, f1, f2 (3-shot sets at t0)}. Batch 4, fp16, sdpa, determinism flags, max_split_size_mb:256.

Timing run first = Llama base f0 on the FULL set (wall-clock T; also a grid run). Mode per model (full | sub) decided once, before the
model's block, then fixed. Deadline 2026-11-26 23:59 America/New_York minus a 12 h buffer.
- Llama: full iff T <= 45 min AND now + (rest of Llama full) + (all Qwen subsampled) <= deadline - buffer.
- Qwen:  full iff now + (all Qwen full) <= deadline - buffer, from measured times.
Run-time model: until a quantized method has a measured run, it takes 1.5 x base; afterwards its measured mean. Subsample time =
(T - overhead) x 2850 / 14042 + overhead, overhead = wall-clock minus eval time, from the runs' logs.
Resume: a run is done if its metadata.json exists with the expected item count. OOM / crash: retry once, then skip and log.
Writes results/mmlu/status.json after every run and results/mmlu/decision.json; decisions also go to notes/log.md. At the end, the
analysis (analysis/mmlu_analyze.py) runs automatically.
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
QNF = Path("/var/tmp/smv5809/qnf")
OUT = QNF / "results" / "mmlu"
REPO_OUT = ROOT / "results" / "mmlu"
LOG = ROOT / "notes" / "log.md"
TZ = ZoneInfo("America/New_York")
DEADLINE = datetime.datetime(2026, 11, 26, 23, 59, tzinfo=TZ)
BUFFER = datetime.timedelta(hours=12)
BATCH = 4
DRAWS_BASE = ("f0", "t0", "t1", "t2", "f1", "f2")      # timing run first
DRAWS = ("t0", "t1", "t2", "f0", "f1", "f2")
N = {"full": 14042, "sub": 2850}
CK = QNF / "checkpoints"
MODELS = {
    "llama": {"base": ("meta-llama/Llama-3.1-8B-Instruct", "fp", None, "meta-llama__Llama-3.1-8B-Instruct", "fp"),
              "gptq": (str(CK / "llama3.1-8b/gptq_s0"), "prequant", "triton", "llama3.1-8b-gptq_s0", "prequant_triton"),
              "awq": (str(CK / "llama3.1-8b/awq_s0"), "prequant", None, "llama3.1-8b-awq_s0", "prequant"),
              "bnb4": ("meta-llama/Llama-3.1-8B-Instruct", "bnb4", None, "meta-llama__Llama-3.1-8B-Instruct", "bnb4")},
    "qwen": {"base": ("Qwen/Qwen2.5-7B-Instruct", "fp", None, "Qwen__Qwen2.5-7B-Instruct", "fp"),
             "gptq": (str(CK / "gptq_s0"), "prequant", "triton", "qwen2.5-7b-gptq_s0", "prequant_triton"),
             "awq": (str(CK / "awq_s0"), "prequant", None, "qwen2.5-7b-awq_s0", "prequant"),
             "bnb4": ("Qwen/Qwen2.5-7B-Instruct", "bnb4", None, "Qwen__Qwen2.5-7B-Instruct", "bnb4")}}
CONDS = ("base", "gptq", "awq", "bnb4")


def now():
    return datetime.datetime.now(TZ)


def log(msg):
    line = f"- {now():%F %T} — [mmlu scheduler] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def run_dir(model, cond, draw, ids, root=OUT):
    _, _, _, label, mdir = MODELS[model][cond]
    return root / ids / draw / label / mdir / f"bs{BATCH}_fp16_sdpa" / "run1"


def done(model, cond, draw, ids, root=OUT):
    m = run_dir(model, cond, draw, ids, root) / "metadata.json"
    if not m.exists():
        return None
    meta = json.loads(m.read_text())
    return meta if meta.get("n_items_total") == meta.get("n_items_expected") else None


def run(model, cond, draw, ids, root=OUT, expected_ids=None):
    path, method, kernel, label, _ = MODELS[model][cond]
    cmd = [sys.executable, str(ROOT / "scripts/mmlu_run_eval.py"), "--model", path, "--method", method, "--model_label", label,
           "--batch_size", str(BATCH), "--draw", draw, "--ids", ids, "--results_root", str(root / ids / draw)]
    if kernel:
        cmd += ["--gptq_kernel", kernel]
    for attempt in (1, 2):
        t0 = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True)
        wall = time.time() - t0
        meta = done(model, cond, draw, ids, root)
        if meta:
            return {"wall": wall, "eval": meta["wallclock_eval_s"], "peak_gb": meta["peak_gpu_mem_gb"], "attempt": attempt}
        err = (p.stderr or "")[-600:].replace("\n", " | ")
        log(f"run FAILED {model}/{cond}/{draw}/{ids} attempt {attempt} (exit {p.returncode}, {wall:.0f}s): {err[-300:]}")
    return None


class Timer:
    def __init__(self, state):
        self.s = state      # {"times": {"model|cond|ids": [[wall, eval], ...]}}

    def add(self, model, cond, ids, r):
        self.s["times"].setdefault(f"{model}|{cond}|{ids}", []).append([r["wall"], r["eval"]])

    def overhead(self):
        v = [w - e for k, xs in self.s["times"].items() for w, e in xs]
        return sorted(v)[len(v) // 2] if v else 60.0

    def mean(self, model, cond, ids):
        xs = self.s["times"].get(f"{model}|{cond}|{ids}")
        return sum(w for w, _ in xs) / len(xs) if xs else None

    def scaled(self, wall, src, dst):
        ov = self.overhead()
        return wall if src == dst else (wall - ov) * N[dst] / N[src] + ov

    def est(self, model, cond, ids, T):
        """Estimated wall-clock of one run, in this order: measured (same model, condition, item set); measured on the other item set,
        rescaled; for Qwen, Llama's measurement of the same condition; else base x (1.0 base | 1.5 quantized), base = measured or T."""
        for m_ in ([model] if model == "llama" else [model, "llama"]):
            for src in (ids, "sub" if ids == "full" else "full"):
                w = self.mean(m_, cond, src)
                if w is not None:
                    return self.scaled(w, src, ids)
        if cond != "base":
            return 1.5 * self.est(model, "base", ids, T)
        return self.scaled(T, "full", ids)


def remaining(model, ids_by_model, skip_done=True):
    out = []
    for md in (["llama", "qwen"] if model is None else [model]):
        ids = ids_by_model.get(md)
        for cond in CONDS:
            for d in (DRAWS_BASE if cond == "base" else DRAWS):
                if ids is None:
                    continue
                if md == "llama" and cond == "base" and d == "f0":
                    continue       # timing run (full) is reused in both modes
                if skip_done and done(md, cond, d, ids):
                    continue
                out.append((md, cond, d, ids))
    return out


def projected(timer, T, runs):
    return sum(timer.est(m, c, ids, T) for m, c, d, ids in runs)


def write_status(state, timer, T, current=None):
    modes = state["decision"]
    done_runs = [k for k in state["done"]]
    rem = []
    for md in ("llama", "qwen"):
        if md in modes:
            rem += remaining(md, {md: modes[md]["mode"]})
    proj = {}
    if "qwen" not in modes and T is not None:
        for q in ("full", "sub"):
            rs = rem + remaining("qwen", {"qwen": q})
            proj[f"if_qwen_{q}"] = (now() + datetime.timedelta(seconds=projected(timer, T, rs))).isoformat()
    finish = (now() + datetime.timedelta(seconds=projected(timer, T, rem) if T else 0)).isoformat()
    st = {"updated": now().isoformat(), "deadline": DEADLINE.isoformat(), "deadline_minus_buffer": (DEADLINE - BUFFER).isoformat(),
          "timing_run": state.get("timing"), "decisions": modes, "runs_done": len(done_runs), "runs_total": 48,
          "done": done_runs, "failed": state["failed"], "remaining": [f"{m}/{c}/{d}/{i}" for m, c, d, i in rem],
          "current": current, "projected_finish": finish if "qwen" in modes or not proj else None, "projected_finish_by_qwen_mode": proj or None,
          "measured_mean_wall_s": {k: round(sum(w for w, _ in v) / len(v), 1) for k, v in state["times"].items()}}
    REPO_OUT.mkdir(parents=True, exist_ok=True)
    (REPO_OUT / "status.json").write_text(json.dumps(st, indent=1))
    (REPO_OUT / "decision.json").write_text(json.dumps({"deadline": DEADLINE.isoformat(), "buffer_h": 12, "decisions": modes,
                                                       "timing_run": state.get("timing")}, indent=1))
    (OUT / "_scheduler_state.json").write_text(json.dumps(state, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="run all 48 cells on 20 items into results/mmlu_smoke (no decisions)")
    a = ap.parse_args()
    if a.smoke:
        root = QNF / "results" / "mmlu_smoke"
        for md in ("llama", "qwen"):
            for cond in CONDS:
                for d in DRAWS:
                    if done(md, cond, d, "first20", root):
                        continue
                    r = run(md, cond, d, "first20", root)
                    print(f"smoke {md}/{cond}/{d}: {'OK' if r else 'FAILED'} {r}", flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    sp = OUT / "_scheduler_state.json"
    state = json.loads(sp.read_text()) if sp.exists() else {"decision": {}, "done": [], "failed": [], "times": {}, "timing": None}
    timer = Timer(state)
    # 1. timing run
    T = None
    tmeta = done("llama", "base", "f0", "full")
    if tmeta is None:
        start = now()
        state["timing"] = {"run": "llama/base/f0/full", "started": start.isoformat()}
        write_status(state, timer, None, current="timing run llama/base/f0/full")
        log(f"timing run started {start:%F %T %Z}: Llama base, template t0, few-shot set f0, full MMLU (14,042 items)")
        r = run("llama", "base", "f0", "full")
        if r is None:
            log("timing run FAILED twice; aborting (no mode decision possible)")
            state["failed"].append("llama/base/f0/full"); write_status(state, timer, None); sys.exit(1)
        timer.add("llama", "base", "full", r)
        state["done"].append("llama/base/f0/full")
        state["timing"].update({"finished": now().isoformat(), "T_s": round(r["wall"], 1), "eval_s": r["eval"]})
    elif state.get("timing", {}) is None or "T_s" not in (state.get("timing") or {}):
        state["timing"] = {"run": "llama/base/f0/full", "T_s": None, "eval_s": tmeta["wallclock_eval_s"], "note": "found on disk"}
    T = state["timing"]["T_s"] or (tmeta or done("llama", "base", "f0", "full"))["wallclock_eval_s"] + timer.overhead()
    state["timing"]["T_s"] = round(T, 1)
    # 2. Llama decision
    if "llama" not in state["decision"]:
        ov = timer.overhead()
        rest_llama_full = projected(timer, T, remaining("llama", {"llama": "full"}))
        qwen_sub = projected(timer, T, remaining("qwen", {"qwen": "sub"}, skip_done=False))
        finish = now() + datetime.timedelta(seconds=rest_llama_full + qwen_sub)
        ok = T <= 45 * 60 and finish <= DEADLINE - BUFFER
        mode = "full" if ok else "sub"
        state["decision"]["llama"] = {"mode": mode, "decided_at": now().isoformat(), "T_min": round(T / 60, 2), "overhead_s": round(ov, 1),
                                      "rest_llama_full_h": round(rest_llama_full / 3600, 2), "all_qwen_sub_h": round(qwen_sub / 3600, 2),
                                      "projected_finish": finish.isoformat(), "limit": (DEADLINE - BUFFER).isoformat(),
                                      "rule": "full iff T <= 45 min and now + rest of Llama full + all Qwen subsampled <= deadline - 12 h"}
        log(f"DECISION Llama = {mode.upper()}: T = {T / 60:.1f} min (limit 45); projected finish of rest-of-Llama-full ({rest_llama_full / 3600:.1f} h) + all-Qwen-sub ({qwen_sub / 3600:.1f} h) = {finish:%F %T %Z} vs limit {DEADLINE - BUFFER:%F %T %Z}")
    write_status(state, timer, T)
    # 3. run blocks
    for md in ("llama", "qwen"):
        if md not in state["decision"]:
            qfull = projected(timer, T, remaining("qwen", {"qwen": "full"}, skip_done=False))
            finish = now() + datetime.timedelta(seconds=qfull)
            mode = "full" if finish <= DEADLINE - BUFFER else "sub"
            state["decision"]["qwen"] = {"mode": mode, "decided_at": now().isoformat(), "all_qwen_full_h": round(qfull / 3600, 2),
                                         "projected_finish_if_full": finish.isoformat(), "limit": (DEADLINE - BUFFER).isoformat(),
                                         "measured_mean_wall_s": {k: round(sum(w for w, _ in v) / len(v), 1) for k, v in state["times"].items()},
                                         "rule": "full iff now + all Qwen full (measured times) <= deadline - 12 h"}
            log(f"DECISION Qwen = {mode.upper()}: projected all-Qwen-full {qfull / 3600:.1f} h -> finish {finish:%F %T %Z} vs limit {DEADLINE - BUFFER:%F %T %Z}")
            write_status(state, timer, T)
        ids = state["decision"][md]["mode"]
        for (m, cond, d, i) in remaining(md, {md: ids}, skip_done=False):
            key = f"{m}/{cond}/{d}/{i}"
            if done(m, cond, d, i):
                if key not in state["done"]:
                    state["done"].append(key)
                continue
            if key in state["failed"]:
                continue
            write_status(state, timer, T, current=key)
            log(f"run start {key}")
            r = run(m, cond, d, i)
            if r is None:
                state["failed"].append(key); log(f"run SKIPPED after 2 failures: {key}")
            else:
                timer.add(m, cond, i, r); state["done"].append(key)
                log(f"run done {key}: {r['wall'] / 60:.1f} min, peak {r['peak_gb']} GB")
            write_status(state, timer, T)
    log(f"all runs finished: {len(state['done'])} done, {len(state['failed'])} failed")
    write_status(state, timer, T)
    p = subprocess.run([sys.executable, str(ROOT / "analysis/mmlu_analyze.py")], capture_output=True, text=True)
    log(f"analysis exit {p.returncode}: {(p.stdout or '')[-300:]} {(p.stderr or '')[-300:]}")


if __name__ == "__main__":
    main()
