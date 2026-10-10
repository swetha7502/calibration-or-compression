"""Per-item multiple-choice metrics, calibration, run-vs-run disagreement, and a paired item bootstrap.

Inputs are the compact per-item logs written by run_eval.py (logliks_{task}.jsonl): one line per doc with
the option logliks, the target index and the option lengths in characters (lm-eval's acc_norm denominator).

Scoring modes (each a softmax over the options, temperature 1). Order of importance: token, raw, norm.
  raw   softmax(loglik)                 -- robustness check; argmax == lm-eval `acc`. All metrics below.
  norm  softmax(loglik / choice_len)    -- robustness; argmax == lm-eval `acc_norm`. acc + flips ONLY:
        per-char normalization shrinks score gaps ~40x, so this softmax is near-uniform and its
        calibration / KL numbers are meaningless.
  token softmax(loglik / n_tokens)      -- PRIMARY for calibration (all tasks), ALL metrics: token-mean loglik.
        n_tokens is recomputed offline with the run's own tokenizer exactly as lm-eval splits the pair
        (api/model.py _encode_pair: context's trailing spaces move to the continuation; n_tokens =
        len(enc(context + continuation)) - len(enc(context))). Needs samples_{task}.jsonl + metadata.json.
Prediction = argmax score; confidence = max prob.
Ties: when several options share the max score, the prediction is the FIRST (lowest-index) of them, i.e.
np.argmax -- the same rule lm-eval uses (lm_eval/api/task.py: `pred = np.argmax(lls)`, and
`np.argmax(lls / completion_len)` for acc_norm; pinned commit ddd6722). So a tied item is correct only if
the target is the first tied option, and its confidence is the (shared) max prob. Ties are rare; the
per-run count (`ties`, items whose max score is attained by >= 2 options) is reported next to each run.

Run-level exclusion: a run whose fraction of non-finite option logliks exceeds max_nonfinite_frac (default
1%) is a FAILED_CONFIG (e.g. fp16 overflow) and is excluded entirely. Among the remaining runs, items with
any non-finite loglik in any run are dropped from all of them (joint drop, keeps pairing).

Per-run metrics (means over items):
  acc, brier (multiclass: sum_k (p_k - y_k)^2), nll (-log p_target),
  ece_em      L1 top-label ECE, 15 equal-mass bins
  ece_l2db_sqrt  Kumar et al. 2019 debiased L2 top-label calibration error, same equal-mass bins. Reported as
              the SQRT (an L2 error, same units as ECE), not the squared estimate:
              sqrt(max(0, sum_b w_b [(ybar_b - cbar_b)^2 - ybar_b (1 - ybar_b) / (n_b - 1)])), bins with n_b < 2 add 0.
              An L2 quantity: compare it with other L2 values, not with the L1 ECEs.
  ece_ew      L1 top-label ECE, 15 equal-width bins on [0, 1] (comparison only)
  ace         Nixon et al. 2019 adaptive calibration error: class-wise (class = option position A, B, ...),
              15 equal-mass bins per class, mean |acc - conf| over non-empty bins, then mean over classes.
              Only positions present in >= n_bins items are used (ARC-Easy: A-D; E has 4 items).
Pairwise (run a = reference, run b = other; same items):
  n10 = drops (a correct, b wrong), n01 = leapfrogs (a wrong, b correct), flips = n10 + n01,
  allflips = items whose prediction changed (includes wrong -> different wrong),
  kl = mean_i KL(p_a,i || p_b,i) (raw only), d_<metric> = metric(b) - metric(a) for each per-run metric of the mode.
Tests:
  acc / flips: exact McNemar (PRIMARY): two-sided binomial test on the discordant items,
              p = min(1, 2 * P(X <= min(n10, n01))), X ~ Bin(n10 + n01, 1/2); p = 1 if there are none.
              Holm-adjusted p (p_holm) over the family = all pairs of one task x one scoring mode
              (one analyze() call). Bootstrap CIs are not multiplicity-adjusted.
              (The percentile bootstrap is unreliable with a handful of discordant items, e.g. 4-0.)
  calibration (ECE, debiased L2, Brier, NLL, KL) and their deltas: paired item bootstrap.
Repeats of one config (e.g. the non-deterministic ExLlamaV2 kernel): within_config() summarizes them as
within-config spread (no bootstrap): per metric min/max/range/SD over repeats; between repeats: flips,
allflips, mean KL, max |delta loglik|; plus whether all repeats are bit-identical. This spread is a noise
source being measured, not an error.
Bootstrap: B replicates; each draws n item indices with replacement ONCE and applies them to every run,
so pairwise deltas keep the item pairing. 95% percentile CIs. (Counts and d_acc are bootstrapped too and
kept in the JSON, but McNemar is the test to report for them.)
"""

import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np

MODES = ("token", "raw", "norm")  # primary first
CALIB_MODES = ("raw", "token")  # modes whose softmax is meaningful enough for calibration / KL
RUN_METRICS = ("acc", "brier", "nll", "ece_em", "ece_l2db_sqrt", "ece_ew", "ace")
MODE_RUN_METRICS = {"raw": RUN_METRICS, "norm": ("acc",), "token": RUN_METRICS}
PAIR_COUNTS = ("n10", "n01", "flips", "allflips")


def pair_metric_names(mode):
    run = MODE_RUN_METRICS[mode]
    return (*PAIR_COUNTS, *(("kl",) if mode in CALIB_MODES else ()), *(f"d_{m}" for m in run))


# ---------------------------------------------------------------- loading

MAX_NONFINITE_FRAC = 0.01

def load_logliks(path):
    """-> dict(doc_ids (n,), target (n,), lls (n, K) NaN-padded, mask (n, K) bool, lens (n, K))."""
    with open(path) as f:
        rows = sorted(map(json.loads, f), key=lambda r: r["doc_id"])
    n, k = len(rows), max(len(r["lls"]) for r in rows)
    lls, lens = np.full((n, k), np.nan), np.ones((n, k))
    mask = np.zeros((n, k), bool)
    for i, r in enumerate(rows):
        m = len(r["lls"])
        lls[i, :m], lens[i, :m], mask[i, :m] = r["lls"], r["choice_lens"], True
    return {"doc_ids": np.array([r["doc_id"] for r in rows]), "target": np.array([int(r["target"]) for r in rows]),
            "lls": lls, "mask": mask, "lens": lens}


def nonfinite_count(run):
    """-> (number of non-finite option logliks, number of option logliks)."""
    return int((run["mask"] & ~np.isfinite(run["lls"])).sum()), int(run["mask"].sum())


def split_failed(runs, max_frac=MAX_NONFINITE_FRAC):
    """-> (indices of usable runs, [(index, n_nonfinite, n_total)] of FAILED_CONFIG runs)."""
    ok, failed = [], []
    for i, r in enumerate(runs):
        bad, tot = nonfinite_count(r)
        (failed.append((i, bad, tot)) if bad > max_frac * tot else ok.append(i))
    return ok, failed


def align(runs):
    """Check that runs share doc ids, targets and option counts. Drop items with a non-finite option loglik
    in ANY run (jointly, to keep pairing). -> (runs restricted to kept items, dropped doc ids)."""
    ref = runs[0]
    for r in runs[1:]:
        if not (np.array_equal(r["doc_ids"], ref["doc_ids"]) and np.array_equal(r["target"], ref["target"])
                and np.array_equal(r["mask"], ref["mask"])):
            raise ValueError("runs differ in doc ids / targets / option counts; cannot pair them")
    bad = np.zeros(len(ref["target"]), bool)
    for r in runs:
        bad |= ~np.where(r["mask"], np.isfinite(r["lls"]), True).all(1)
    keep = ~bad
    return [{k: v[keep] for k, v in r.items()} for r in runs], ref["doc_ids"][bad].tolist()


# ---------------------------------------------------------------- per-item quantities

def option_logprobs(scores, mask):
    """Log-softmax over valid options; padded options get -inf. float64."""
    s = np.where(mask, scores, -np.inf).astype(np.float64)
    mx = s.max(-1, keepdims=True)
    return s - (mx + np.log(np.exp(s - mx).sum(-1, keepdims=True)))


def per_item(run, mode):
    """Per-item arrays for one run and scoring mode."""
    if mode == "norm":
        scores = run["lls"] / run["lens"]
    elif mode == "token":
        if "toklens" not in run:
            raise ValueError("token mode needs run['toklens'] (load_run(..., with_tokens=True))")
        scores = run["lls"] / run["toklens"]
    else:
        scores = run["lls"]
    mask, target = run["mask"], run["target"]
    logp = option_logprobs(scores, mask)
    p = np.exp(logp)
    valid = np.where(mask, scores, -np.inf)
    pred = np.argmax(valid, -1)  # first max on ties (= lm-eval); from scores, not p: avoids underflow ties
    tied = (valid == valid.max(-1, keepdims=True)).sum(-1) > 1
    onehot = np.eye(p.shape[1])[target]
    return {"logp": logp, "p": p, "mask": mask, "target": target, "pred": pred,
            "conf": p[np.arange(len(p)), pred], "correct": (pred == target).astype(np.float64),
            "nll": -logp[np.arange(len(p)), target], "brier": ((p - onehot) ** 2).sum(-1), "tied": tied}


def pair_items(a, b):
    """Per-item pairwise quantities, a = reference."""
    ca, cb = a["correct"].astype(bool), b["correct"].astype(bool)
    with np.errstate(invalid="ignore"):  # padded options: -inf - -inf; masked out below
        kl = np.where(a["mask"], a["p"] * (a["logp"] - b["logp"]), 0.0).sum(-1)
    return {"n10": (ca & ~cb).astype(np.float64), "n01": (~ca & cb).astype(np.float64),
            "flips": (ca != cb).astype(np.float64), "allflips": (a["pred"] != b["pred"]).astype(np.float64),
            "kl": kl}


def mcnemar_exact(n10, n01):
    """Exact two-sided McNemar p-value (binomial test of n10 vs n01 at 1/2)."""
    n, k = n10 + n01, min(n10, n01)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


# ---------------------------------------------------------------- binned calibration (batched over leading dims)

def _bin_sums(bin_ids, x, y, n_bins):
    """Per-bin (count, sum x, sum y) over the last axis; bin id == n_bins means 'excluded'."""
    lead = bin_ids.shape[:-1]
    L = int(np.prod(lead))
    flat = (bin_ids.reshape(L, -1) + (n_bins + 1) * np.arange(L)[:, None]).ravel()
    size = L * (n_bins + 1)
    out = [np.bincount(flat, weights=w, minlength=size).reshape(L, n_bins + 1)[:, :n_bins].reshape(*lead, n_bins)
           for w in (None, x.reshape(L, -1).ravel(), y.reshape(L, -1).ravel())]
    return out


def equal_mass_bins(x, n_bins, valid=None):
    """Bin id per element: sort by x (stable), bin = floor(rank * n_bins / n_valid). Invalid -> n_bins."""
    if valid is None:
        valid = np.ones(x.shape, bool)
    order = np.argsort(np.where(valid, x, np.inf), axis=-1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(x.shape[-1]), x.shape), axis=-1)
    m = valid.sum(-1, keepdims=True)
    return np.where(valid, rank * n_bins // np.maximum(m, 1), n_bins)


def equal_width_bins(x, n_bins):
    return np.minimum((x * n_bins).astype(np.int64), n_bins - 1)


def ece_l1(conf, correct, bin_ids, n_bins):
    _, sc, sy = _bin_sums(bin_ids, conf, correct, n_bins)
    return np.abs(sy - sc).sum(-1) / conf.shape[-1]


def ece_l2_debiased_sq(conf, correct, bin_ids, n_bins):
    """Kumar et al. 2019 debiased estimate of the squared L2 calibration error (can be negative)."""
    cnt, sc, sy = _bin_sums(bin_ids, conf, correct, n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        ybar, cbar = sy / cnt, sc / cnt
        err = (ybar - cbar) ** 2 - ybar * (1 - ybar) / (cnt - 1)
    err = np.where(cnt >= 2, err, 0.0)
    return (cnt / conf.shape[-1] * err).sum(-1)


def ace(p, mask, target, n_bins, classes):
    """Nixon et al. 2019 ACE over the given option positions; equal-mass bins within each class."""
    if not classes:  # no position has >= n_bins items (tiny inputs): ACE undefined
        return np.full(p.shape[:-2], np.nan)
    per_class = []
    for k in classes:
        pk, vk = p[..., k], mask[..., k]
        cnt, sc, sy = _bin_sums(equal_mass_bins(pk, n_bins, vk), pk, (target == k).astype(np.float64), n_bins)
        with np.errstate(invalid="ignore", divide="ignore"):
            gap = np.abs(sy - sc) / cnt
        per_class.append(np.where(cnt > 0, gap, 0.0).sum(-1) / np.maximum((cnt > 0).sum(-1), 1))
    return np.mean(per_class, axis=0)


def ace_classes(mask, n_bins):
    return [k for k in range(mask.shape[1]) if mask[:, k].sum() >= n_bins]


# ---------------------------------------------------------------- metrics over (resampled) items

def run_metrics(it, idx, n_bins=15, classes=None, names=RUN_METRICS):
    """Metrics `names` for one run's per-item dict over item index array idx (B, n). Returns {name: (B,)}."""
    if classes is None:
        classes = ace_classes(it["mask"], n_bins)
    conf, corr = it["conf"][idx], it["correct"][idx]
    em = equal_mass_bins(conf, n_bins) if {"ece_em", "ece_l2db_sqrt"} & set(names) else None
    fns = {
        "acc": lambda: corr.mean(-1),
        "brier": lambda: it["brier"][idx].mean(-1),
        "nll": lambda: it["nll"][idx].mean(-1),
        "ece_em": lambda: ece_l1(conf, corr, em, n_bins),
        "ece_l2db_sqrt": lambda: np.sqrt(np.maximum(ece_l2_debiased_sq(conf, corr, em, n_bins), 0)),
        "ece_ew": lambda: ece_l1(conf, corr, equal_width_bins(conf, n_bins), n_bins),
        "ace": lambda: ace(it["p"][idx], it["mask"][idx], it["target"][idx], n_bins, classes),
    }
    return {k: fns[k]() for k in names}


def pair_metrics(pa, idx, ma, mb, names):
    """pa = pair_items(a, b); ma/mb = run_metrics of a/b on the same idx; names from pair_metric_names."""
    out = {k: pa[k][idx].sum(-1) for k in PAIR_COUNTS}  # counts
    if "kl" in names:
        out["kl"] = pa["kl"][idx].mean(-1)
    out.update({k: mb[k[2:]] - ma[k[2:]] for k in names if k.startswith("d_")})
    return out


def analyze(runs, pairs, mode, B=10_000, seed=0, n_bins=15, chunk=500, ci=0.95):
    """runs: aligned run dicts; pairs: list of (i, j) with i = reference.
    -> {"runs": [{metric: {est, lo, hi}}], "pairs": [...], "ace_classes": [...]}."""
    rnames, pnames = MODE_RUN_METRICS[mode], pair_metric_names(mode)
    items = [per_item(r, mode) for r in runs]
    n = len(items[0]["target"])
    classes = ace_classes(items[0]["mask"], n_bins)
    pits = [pair_items(items[i], items[j]) for i, j in pairs]

    def evaluate(idx):
        rm = [run_metrics(it, idx, n_bins, classes, rnames) for it in items]
        pm = [pair_metrics(pit, idx, rm[i], rm[j], pnames) for pit, (i, j) in zip(pits, pairs)]
        return rm, pm

    point_r, point_p = evaluate(np.arange(n)[None])
    rng = np.random.default_rng(seed)
    reps_r = [{k: [] for k in rnames} for _ in items]
    reps_p = [{k: [] for k in pnames} for _ in pairs]
    for start in range(0, B, chunk):
        idx = rng.integers(0, n, size=(min(chunk, B - start), n))  # one draw shared by all runs
        rm, pm = evaluate(idx)
        for reps, vals in zip(reps_r + reps_p, rm + pm):
            for k, v in vals.items():
                reps[k].append(v)

    q = [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100]

    def summarize(point, reps):
        out = {}
        for k, v in point.items():
            lo, hi = np.percentile(np.concatenate(reps[k]), q)
            out[k] = {"est": float(v[0]), "lo": float(lo), "hi": float(hi)}
        return out

    return {"mode": mode, "n_items": n, "B": B, "seed": seed, "n_bins": n_bins, "ci": ci,
            "ace_classes": classes if mode in CALIB_MODES else None,
            "runs": [summarize(p, r) for p, r in zip(point_r, reps_r)],
            "ties": [int(it["tied"].sum()) for it in items],
            "mcnemar": _with_holm([mcnemar_dict(pit) for pit in pits]),
            "pairs": [summarize(p, r) for p, r in zip(point_p, reps_p)]}


def within_config(runs, mode, n_bins=15):
    """Spread over repeats of ONE config (aligned runs). Point estimates only."""
    names = MODE_RUN_METRICS[mode]
    items = [per_item(r, mode) for r in runs]
    n = len(items[0]["target"])
    classes = ace_classes(items[0]["mask"], n_bins)
    vals = [run_metrics(it, np.arange(n)[None], n_bins, classes, names) for it in items]
    metrics = {}
    for m in names:
        v = np.array([float(x[m][0]) for x in vals])
        metrics[m] = {"values": v.tolist(), "min": float(v.min()), "max": float(v.max()),
                      "range": float(v.max() - v.min()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
    pairs = {"allflips": [], "flips": [], "max_abs_dll": []} | ({"kl": []} if mode in CALIB_MODES else {})
    for i, j in combinations(range(len(runs)), 2):
        pit = pair_items(items[i], items[j])
        pairs["allflips"].append(int(pit["allflips"].sum()))
        pairs["flips"].append(int(pit["flips"].sum()))
        d = np.where(runs[i]["mask"], np.abs(runs[i]["lls"] - runs[j]["lls"]), 0.0)
        pairs["max_abs_dll"].append(float(d.max()))
        if "kl" in pairs:
            pairs["kl"].append(float(pit["kl"].mean()))
    bit_identical = all(np.array_equal(r["lls"], runs[0]["lls"], equal_nan=True) for r in runs[1:])
    return {"n_runs": len(runs), "bit_identical": bit_identical, "metrics": metrics, "pairs": pairs}


def _with_holm(mc):
    for d, ph in zip(mc, holm([d["p"] for d in mc])):
        d["p_holm"] = ph
    return mc


def holm(pvals):
    """Holm step-down adjusted p-values (same order as the input)."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def mcnemar_dict(pit):
    n10, n01 = int(pit["n10"].sum()), int(pit["n01"].sum())
    return {"n10": n10, "n01": n01, "p": mcnemar_exact(n10, n01)}


def load_run(run_dir, task, with_tokens=False):
    path = Path(run_dir) / f"logliks_{task}.jsonl"
    if not path.exists():
        raise FileNotFoundError(path)
    run = load_logliks(path)
    if with_tokens:
        run["toklens"] = continuation_token_lens(run_dir, task, run["doc_ids"], run["mask"].shape[1])
    return run


def encode_pair_lens(tokenizer, pairs):
    """Continuation token counts for (context, continuation) pairs, exactly as lm-eval's causal _encode_pair."""
    ctxs, wholes = [], []
    for ctx, cont in pairs:
        n_sp = len(ctx) - len(ctx.rstrip())
        if n_sp:
            ctx, cont = ctx[:-n_sp], ctx[-n_sp:] + cont
        ctxs.append(ctx)
        wholes.append(ctx + cont)
    uniq = sorted(set(ctxs))
    ctx_len = dict(zip(uniq, map(len, tokenizer(uniq)["input_ids"])))
    whole_len = list(map(len, tokenizer(wholes)["input_ids"]))
    return [w - ctx_len[c] for w, c in zip(whole_len, ctxs)]


_TOKENIZERS, _TOKLEN_CACHE = {}, {}


def continuation_token_lens(run_dir, task, doc_ids, k):
    """(n, k) continuation token counts (1 for padded options), tokenizer = metadata.json "model", offline."""
    import hashlib
    run_dir = Path(run_dir)
    tok_id = json.loads((run_dir / "metadata.json").read_text())["model"]
    rows = {}
    with open(run_dir / f"samples_{task}.jsonl") as f:
        for line in f:
            s = json.loads(line)
            rows[int(s["doc_id"])] = [tuple(a[:2]) for a in s["arguments"]]
    key = (tok_id, hashlib.sha1(json.dumps([rows[int(d)] for d in doc_ids]).encode()).hexdigest())
    if key not in _TOKLEN_CACHE:
        if tok_id not in _TOKENIZERS:
            from transformers import AutoTokenizer
            _TOKENIZERS[tok_id] = AutoTokenizer.from_pretrained(tok_id, local_files_only=True)
        flat = [pair for d in doc_ids for pair in rows[int(d)]]
        lens = iter(encode_pair_lens(_TOKENIZERS[tok_id], flat))
        out = np.ones((len(doc_ids), k))
        for i, d in enumerate(doc_ids):
            for j in range(len(rows[int(d)])):
                out[i, j] = next(lens)
        if (out < 1).any():
            raise ValueError(f"{run_dir}: continuation with < 1 token")
        _TOKLEN_CACHE[key] = out
    return _TOKLEN_CACHE[key].copy()
