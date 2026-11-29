"""v4 GPU scheduler (tmux session v4; scripts/v4_run_all.sh). Priority: b1 (option shifts s1-s3, 24 runs), b2 (cloze c0-c1, 16), b3 (templates
t3-t5, 24; cut to 2, then 1 template if the projection misses the deadline), b4 (public GPTQ-INT4 Llama t0, Llama GPTQ-W3 t0/t1; only if time).
MMLU full test set, batch 4, fp16, sdpa, determinism flags, expandable_segments. Raw outputs: $QNF/results/v4/full/<draw>/...; status:
results/v4/status.json. Resume: a run is done iff its metadata.json has the expected item count. A failure is retried once, then logged; a
relaunch retries failed runs. Deadline 2026-11-27 09:00 America/New_York; b3 / b4 runs start only if they are projected to end before it.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mmlu_scheduler as S  # noqa: E402  (model table and paths only)

ROOT, QNF, TZ = S.ROOT, S.QNF, ZoneInfo("America/New_York")
OUT, REPO = QNF / "results" / "v4", ROOT / "results" / "v4"
DEADLINE = datetime.datetime(2026, 11, 27, 9, 0, tzinfo=TZ)
BATCH, N = 4, {"full": 14042, "first20": 20}
CONDS = ("base", "gptq", "awq", "bnb4")
EXTRA = {"public": (str(QNF / "results/v3_ppl_diag/ref_ckpt"), "prequant", "triton", "llama3.1-8b-gptq_public_hf", "prequant_triton"),
         "gptq3": (str(QNF / "checkpoints/llama3.1-8b/gptq3_s0"), "prequant", "torch", "llama3.1-8b-gptq3_s0", "prequant_torch")}
BLOCKS = {"b1": [(m, c, d) for d in ("s1", "s2", "s3") for m in ("llama", "qwen") for c in CONDS],
          "b2": [(m, c, d) for d in ("c0", "c1") for m in ("llama", "qwen") for c in CONDS],
          "b3": [(m, c, d) for d in ("t3", "t4", "t5") for m in ("llama", "qwen") for c in CONDS],
          "b4": [("llama", "public", "t0"), ("llama", "gptq3", "t0"), ("llama", "gptq3", "t1")]}
PRIOR = {"base": 540, "awq": 540, "gptq": 700, "bnb4": 740, "public": 700, "gptq3": 2400}   # seconds, from the MMLU 0-shot runs; cloze x3 until measured


def now():
    return datetime.datetime.now(TZ)


def log(msg):
    line = f"- {now():%F %T} — [v4 scheduler] {msg}"
    print(line, flush=True)
    with open(S.LOG, "a") as f:
        f.write(line + "\n")


def spec(m, c):
    return EXTRA[c] if c in EXTRA else S.MODELS[m][c]


def run_dir(m, c, d, ids="full", root=OUT):
    _, _, _, label, mdir = spec(m, c)
    return root / ids / d / label / mdir / f"bs{BATCH}_fp16_sdpa" / "run1"


def done(m, c, d, ids="full", root=OUT):
    p = run_dir(m, c, d, ids, root) / "metadata.json"
    if not p.exists():
        return None
    meta = json.loads(p.read_text())
    return meta if meta.get("n_items_total") == N[ids] else None


def run(m, c, d, ids="full", root=OUT):
    path, method, kernel, label, _ = spec(m, c)
    cmd = [sys.executable, str(ROOT / "scripts/v4_run_eval.py"), "--model", path, "--method", method, "--model_label", label,
           "--batch_size", str(BATCH), "--draw", d, "--ids", ids, "--results_root", str(root / ids / d)] + (["--gptq_kernel", kernel] if kernel else [])
    for attempt in (1, 2):
        t0 = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True)
        meta = done(m, c, d, ids, root)
        if meta:
            return {"wall": time.time() - t0, "peak_gb": meta["peak_gpu_mem_gb"], "nonfinite": sum(meta["n_nonfinite_logliks"].values())}
        log(f"run FAILED {m}/{c}/{d}/{ids} attempt {attempt} (exit {p.returncode}): {(p.stderr or '')[-400:].replace(chr(10), ' | ')}")
    return None


def kind(d):
    return "cloze" if d[0] == "c" else "letter"


def est(times, m, c, d):
    k = kind(d)
    for mm in (m, "llama", "qwen"):
        v = times.get(f"{mm}|{c}|{k}")
        if v:
            return sum(v) / len(v)
    if k == "cloze":                    # scale by any measured cloze / prior ratio, else x3
        r = [w / PRIOR[key.split("|")[1]] for key, v in times.items() if key.endswith("cloze") for w in v]
        return PRIOR[c] * (max(r) if r else 3.0)
    return PRIOR[c]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        root = QNF / "results" / "v4_smoke"
        cells = [(m, c, d) for m in ("llama", "qwen") for c in CONDS for d in ("s0", "s1", "c0", "t4")]
        cells += [(m, "base", d) for m in ("llama", "qwen") for d in ("t0", "s2", "s3", "c1", "t3", "t5")]
        cells += [("llama", "public", "t0"), ("llama", "gptq3", "t0")]
        for cell in cells:
            if done(*cell, "first20", root):
                continue
            r = run(*cell, "first20", root)
            print("smoke", "/".join(cell), "OK" if r else "FAILED", r, flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True); REPO.mkdir(parents=True, exist_ok=True)
    sp = OUT / "_scheduler_state.json"
    st = json.loads(sp.read_text()) if sp.exists() else {"times": {}, "failed": [], "cut": [], "decisions": []}
    st["failed"] = []                                   # relaunch retries failures

    def todo(blocks):
        return [(b, *x) for b in blocks for x in BLOCKS[b] if not done(*x) and "/".join(x) not in st["failed"] and f"{b}:{x[2]}" not in st["cut"]]

    def finish(blocks):
        return now() + datetime.timedelta(seconds=sum(est(st["times"], *x[1:]) for x in todo(blocks)))

    def status(cur=None):
        alld = {b: [done(*x) is not None for x in BLOCKS[b]] for b in BLOCKS}
        j = {"updated": now().isoformat(), "deadline": DEADLINE.isoformat(), "current": cur,
             "blocks": {b: {"done": sum(v), "total": len(v)} for b, v in alld.items()}, "runs_done": sum(map(sum, alld.values())), "runs_total": sum(map(len, alld.values())),
             "failed": st["failed"], "cut": st["cut"], "decisions": st["decisions"],
             "projected_finish": {"through_b1": finish(["b1"]).isoformat(), "through_b2": finish(["b1", "b2"]).isoformat(),
                                  "through_b3": finish(["b1", "b2", "b3"]).isoformat(), "through_b4": finish(list(BLOCKS)).isoformat()},
             "measured_mean_wall_s": {k: round(sum(v) / len(v)) for k, v in st["times"].items()}, "remaining": ["/".join(x) for x in todo(list(BLOCKS))]}
        (REPO / "status.json").write_text(json.dumps(j, indent=1)); sp.write_text(json.dumps(st, indent=1))

    def decide(msg):
        st["decisions"].append(f"{now():%F %T} {msg}"); log("DECISION " + msg)

    def cuts():
        """b3 -> 2 templates -> 1 template if the projection through b3 misses the deadline; b1 / b2 are never cut."""
        for d in ("t5", "t4"):
            if finish(["b1", "b2", "b3"]) > DEADLINE and f"b3:{d}" not in st["cut"]:
                f_ = finish(["b1", "b2", "b3"]); st["cut"].append(f"b3:{d}")
                decide(f"b3 template {d} cut: projection through b3 {f_:%F %T} is after {DEADLINE:%F %T}")

    log(f"started; kernel module {Path('/proc/driver/nvidia/version').read_text().splitlines()[0][:90]}; {os.environ.get('PYTORCH_CUDA_ALLOC_CONF')}; projected finish of everything {finish(list(BLOCKS)):%F %T} vs deadline {DEADLINE:%F %T}")
    for b in BLOCKS:
        for x in BLOCKS[b]:
            key = "/".join(x)
            if done(*x):
                continue
            cuts()
            if f"{b}:{x[2]}" in st["cut"]:
                continue
            e = now() + datetime.timedelta(seconds=est(st["times"], *x))
            if b in ("b3", "b4") and e > DEADLINE:
                decide(f"{key} not started: projected end {e:%F %T} is after the deadline"); continue
            status(key); log(f"run start {b} {key}")
            r = run(*x)
            if r is None:
                st["failed"].append(key); log(f"run SKIPPED after 2 failures: {key}")
            else:
                st["times"].setdefault(f"{x[0]}|{x[1]}|{kind(x[2])}", []).append(round(r["wall"], 1))
                log(f"run done {key}: {r['wall'] / 60:.1f} min, peak {r['peak_gb']} GB, non-finite {r['nonfinite']}")
            status()
        log(f"block {b} finished")
    log(f"all blocks finished; failed {st['failed']}, cut {st['cut']}")
    status()


if __name__ == "__main__":
    main()
