"""v4 shared code: item-level cache of every run (token-mean / raw / char-normalized scores in ORIGINAL option order), sources of draws, bootstrap.
Everything in v4 is post hoc / exploratory. Existing analysis modules are imported, never modified."""
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (HERE, ROOT / "src", ROOT / "scripts"):
    sys.path.insert(0, str(p))
import metrics as M  # noqa: E402

QNF = Path("/var/tmp/smv5809/qnf")
TEST = os.environ.get("V4_TEST_ROOT")                         # dry run on synthetic runs: every output and the v4 run root move there
CACHE = Path(TEST) / "_cache" if TEST else QNF / "results" / "v4" / "_cache"
REP = Path(TEST) / "report" if TEST else ROOT / "results" / "v4"
OUTJ = REP / "json"
FIG = REP / "figures"
CS = ("arc_easy", "boolq", "piqa", "openbookqa", "hellaswag")
W4 = ("gptq", "awq", "bnb4")
FAMS = ("llama", "qwen")
NAME = {"arc_easy": "ARC-Easy", "boolq": "BoolQ", "piqa": "PIQA", "openbookqa": "OpenBookQA", "hellaswag": "HellaSwag", "mmlu": "MMLU", "mmlu_cloze": "MMLU cloze",
        "gptq": "GPTQ-W4", "awq": "AWQ-W4", "bnb4": "NF4", "gptq3": "GPTQ-W3", "public": "public GPTQ-INT4", "llama": "Llama-3.1-8B", "qwen": "Qwen2.5-7B"}
FORMAT = {**{b: "text" for b in CS}, "mmlu": "letter", "mmlu_cloze": "text"}
B, SEED = 10_000, 0
POSTHOC = "POST HOC (v4, chosen after seeing results; exploratory)"


# ------------------------------------------------------------------ cache
def _mmlu_load(d, want_tokens):
    """57 subject files of one MMLU run -> one run dict (doc id = subject index x 1e5 + test index)."""
    import mmlu_conditions as C
    subj = sorted(json.loads((C.DATA / "subject_counts.json").read_text())["subjects"])
    meta = json.loads((d / "metadata.json").read_text())
    imap = meta.get("mmlu", {}).get("doc_index_map")
    parts = []
    for f in sorted(d.glob("logliks_mmlu_*.jsonl")):
        task = f.name[len("logliks_"):-len(".jsonl")]
        r = M.load_run(d, task, with_tokens=want_tokens)
        name = task.replace("_continuation", "")
        o = np.array([imap[task][i] for i in r["doc_ids"]]) if imap else r["doc_ids"]
        r["doc_ids"] = subj.index(name) * 100_000 + o
        parts.append(r)
    run = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    o = np.argsort(run["doc_ids"], kind="stable")
    run = {k: v[o] for k, v in run.items()}
    if not want_tokens:
        run["toklens"] = np.ones_like(run["lens"])
    return run


def _unshift(run, k):
    """Shifted-option run -> original option order: original option i was shown at position (i + k) % 4."""
    out = dict(run)
    perm = [(i + k) % 4 for i in range(4)]
    for key in ("lls", "mask", "lens", "toklens"):
        out[key] = run[key][:, perm]
    out["target"] = (run["target"] - k) % 4
    return out


def run_specs(fam, bench):
    """-> [(variant, draw, dir, taskname or None, shift)] of every run that exists."""
    import mmlu_scheduler as S
    import v4_scheduler as V
    import v2_analyze as V2
    if TEST:
        V.run_dir.__defaults__ = ("full", Path(TEST)); V.done.__defaults__ = ("full", Path(TEST))
    out = []

    def complete(d):                       # a v4 draw is used only if all 8 cells (both models) are in, so both models always have the same draws
        return all(V.done(f_, x, d) for f_ in FAMS for x in ("base", *W4))
    if bench in CS:
        for v in (*("base", *W4), "gptq3"):
            for d in V2.DRAWS:
                p, name = V2.run_path(fam, v, d, bench)
                if (p / "metadata.json").exists():
                    out.append((v, d, p, name, 0))
        return out
    if bench == "mmlu_cloze":
        return [(v, d, V.run_dir(fam, v, d), None, 0) for d in ("c0", "c1") if complete(d) for v in ("base", *W4)]
    for v in ("base", *W4):
        for d in ("t0", "t1", "t2", "f0", "f1", "f2"):
            out.append((v, d, S.run_dir(fam, v, d, "full"), None, 0))
        for d in ("s1", "s2", "s3", "t3", "t4", "t5"):
            if complete(d):
                out.append((v, d, V.run_dir(fam, v, d), None, int(d[1]) if d[0] == "s" else 0))
    for m, c, d in V.BLOCKS["b4"]:
        if m == fam and V.done(m, c, d):
            out.append((c, d, V.run_dir(m, c, d), None, 0))
    return out


def build(fam, bench):
    specs = run_specs(fam, bench)
    if bench == "mmlu_cloze":
        ok = [d for d in ("c0", "c1") if sum(s[1] == d for s in specs) == 4]
        specs = [s for s in specs if s[1] in ok]
    if not specs:
        return None
    sig = json.dumps([(s[0], s[1], str(s[2])) for s in specs])
    f = CACHE / f"{fam}_{bench}.npz"
    if f.exists() and str(np.load(f, allow_pickle=False)["sig"]) == sig:
        return f
    runs = []
    for v, d, p, name, k in specs:
        r = M.load_run(p, name, with_tokens=True) if name else _mmlu_load(p, bench == "mmlu_cloze")
        runs.append(_unshift(r, k) if k else r)
    ok, failed = M.split_failed(runs)
    assert not failed, (fam, bench, [specs[i][:2] for i, *_ in failed])
    al, dropped = M.align(runs)
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, sig=np.array(sig), variants=np.array([s[0] for s in specs]), draws=np.array([s[1] for s in specs]), shifts=np.array([s[4] for s in specs]),
                        lls=np.stack([r["lls"] for r in al]), toklens=np.stack([r["toklens"] for r in al]).astype(np.int32),
                        lens=np.stack([r["lens"] for r in al]).astype(np.int32), mask=al[0]["mask"], target=al[0]["target"],
                        doc_ids=al[0]["doc_ids"], n_dropped=np.array(len(dropped)))
    os.replace(tmp, f)
    return f


class Data:
    """Cached runs of one model x benchmark. self.items(mode) -> {(variant, draw): per-item dict}."""

    def __init__(self, fam, bench):
        f = build(fam, bench)
        self.ok = f is not None
        if not self.ok:
            return
        z = np.load(f, allow_pickle=False)
        self.fam, self.bench = fam, bench
        self.keys = [(str(v), str(d)) for v, d in zip(z["variants"], z["draws"])]
        self.shift = dict(zip(self.keys, z["shifts"].tolist()))
        self.lls, self.tok, self.len = z["lls"], z["toklens"], z["lens"]
        self.mask, self.target, self.doc_ids = z["mask"], z["target"], z["doc_ids"]
        self.n, self.dropped = len(self.target), int(z["n_dropped"])
        self._c = {}

    def scores(self, key, mode):
        i = self.keys.index(key)
        x = self.lls[i]
        return x / self.tok[i] if mode == "token" else x / self.len[i] if mode == "norm" else x

    def items(self, mode="token"):
        if mode not in self._c:
            self._c[mode] = {}
            for k in self.keys:
                i = self.keys.index(k)
                self._c[mode][k] = M.per_item({"lls": self.lls[i], "mask": self.mask, "target": self.target, "lens": self.len[i], "toklens": self.tok[i]}, mode)
        return self._c[mode]

    def has(self, v, d):
        return (v, d) in self.keys

    def methods(self):
        return [q for q in W4 if any(k[0] == q for k in self.keys)]

    def sources(self, which="main"):
        """Draw families. orig = as first reported; main = extended pool when available (MMLU: t2 dropped as a near-duplicate once t3-t5 exist)."""
        if self.bench in CS:
            s = {"templates": ("t0", "t1", "t2", "t3", "t4"), "few-shot": ("f1", "f2", "f3", "f4", "f5")}
        elif self.bench == "mmlu_cloze":
            s = {"cloze templates": ("c0", "c1")}
        else:
            s = {"templates": ("t0", "t1", "t2"), "few-shot": ("f0", "f1", "f2")}
            if which in ("main", "all"):
                new = tuple(d for d in ("t3", "t4", "t5") if self.has("base", d))
                if new:
                    s["templates"] = ("t0", "t1", *new)
                    if which == "all":
                        s["templates incl. t2"] = ("t0", "t1", "t2", *new)
                if which == "all":
                    s["templates t0-t2 (as reported)"] = ("t0", "t1", "t2")
                    if new:
                        s["format variants (t0 + t3-t5)"] = ("t0", *new)
                if any(self.has("base", d) for d in ("s1", "s2", "s3")):
                    s["option order"] = ("t0", *[d for d in ("s1", "s2", "s3") if self.has("base", d)])
        return {k: tuple(d for d in v if self.has("base", d)) for k, v in s.items() if sum(self.has("base", d) for d in v) >= 2}


def benches(fam):
    return [*CS, "mmlu", "mmlu_cloze"]


def all_data():
    for fam in FAMS:
        for b in benches(fam):
            d = Data(fam, b)
            if d.ok and d.sources():
                yield d


# ------------------------------------------------------------------ statistics
def item_boot(X, B=B, seed=SEED, chunk=250):
    """Paired item bootstrap of the column means of X (n x k) -> (B, k). Same resampling stream as analysis/mmlu_analyze.py and v2_analyze.py."""
    n = len(X)
    rng = np.random.default_rng(seed)
    out = []
    for s0 in range(0, B, chunk):
        c = min(chunk, B - s0)
        idx = rng.integers(0, n, size=(c, n))
        W = np.zeros((c, n), np.float64)
        np.add.at(W, (np.repeat(np.arange(c), n), idx.ravel()), 1.0)
        out.append(W @ X / n)
    return np.concatenate(out)


def summ(pt, reps, extra=()):
    r = np.asarray(reps, float)
    return {"est": float(pt), "lo": float(np.percentile(r, 2.5)), "hi": float(np.percentile(r, 97.5)), "lo90": float(np.percentile(r, 5)), "hi90": float(np.percentile(r, 95)),
            "se": float(r.std(ddof=1)), **dict(extra)}


def holm(ps):
    ps = np.asarray(ps, float); order = np.argsort(ps, kind="stable"); run, adj = 0.0, np.zeros(len(ps))
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    return adj.tolist()


def sign_matrix(m, seed=1, cap=12, nrand=10_000):
    """All 2^m sign vectors if m <= cap, else nrand random ones (first row = identity)."""
    if m <= cap:
        return np.array(list(itertools.product((1.0, -1.0), repeat=m)))
    r = np.random.default_rng(seed).choice([1.0, -1.0], size=(nrand, m)); r[0] = 1
    return r


def tstat(E):
    """Studentized column statistic of E (..., m, k) along axis -2."""
    m = E.shape[-2]
    sd = E.std(-2, ddof=1)
    return np.abs(E.mean(-2)) / np.maximum(sd / np.sqrt(m), 1e-12)


def maxt(E, sgn=None, step_down=True):
    """Westfall-Young max-T with a joint sign flip of the units (rows of E: units x cells). -> raw p, adjusted p (step-down), p floor."""
    m, k = E.shape
    sgn = sign_matrix(m) if sgn is None else sgn
    T = np.concatenate([tstat(s[:, :, None] * E[None]) for s in np.array_split(sgn, max(1, len(sgn) // 512))])
    t0 = tstat(E[None])[0]
    tol = 1e-9 * np.maximum(1, t0)
    raw = (T >= t0 - tol).mean(0)
    order = np.argsort(-t0, kind="stable")
    adj = np.zeros(k); run = 0.0
    for r, j in enumerate(order):
        mx = T[:, order[r:]].max(1) if step_down else T.max(1)
        run = max(run, float((mx >= t0[j] - tol[j]).mean())); adj[j] = run
    return raw.tolist(), adj.tolist(), 2.0 / len(sgn) if m <= 12 else 1.0 / len(sgn)


def dump(name, obj):
    OUTJ.mkdir(parents=True, exist_ok=True)
    (OUTJ / name).write_text(json.dumps(obj, indent=1, default=float))
    print("wrote", OUTJ / name, flush=True)


def read(name):
    f = OUTJ / name
    return json.loads(f.read_text()) if f.exists() else None
