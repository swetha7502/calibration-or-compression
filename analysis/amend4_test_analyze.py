"""Synthetic tests for analysis/amend4_analyze.py (known answers)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import amend4_analyze as A  # noqa: E402
import metrics as M  # noqa: E402


def run(pred, target, k=4):
    n = len(pred)
    lls = np.full((n, k), -2.0)
    lls[np.arange(n), pred] = 0.0
    return M.per_item({"lls": lls, "mask": np.ones((n, k), bool), "target": target, "lens": np.ones((n, k)), "doc_ids": np.arange(n)}, "raw")


def synthetic(n=2000, comp=0.10, noise=0.01, seed=0):
    """Every variant x draw: base draw d flips a disjoint `noise` fraction; quant flips `comp` more items vs base(d)."""
    rng = np.random.default_rng(seed)
    target = np.zeros(n, dtype=int)
    items = {}
    perm = rng.permutation(n)
    for src, conds in A.SOURCES.items():
        for j, d in enumerate(conds):
            base = np.zeros(n, dtype=int)
            base[perm[j * int(noise * n):(j + 1) * int(noise * n)]] = 1
            items[("base", d)] = run(base, target)
            for m in A.METHODS:
                q = base.copy()
                q[perm[-int(comp * n):]] = 2
                items[(m, d)] = run(q, target)
    return items, n


def point(items, n):
    names, X = A.build_vectors(items, n)
    return A.summarize(X.mean(0, keepdims=True), names)


class Known(unittest.TestCase):
    def test_compression_and_noise_rates(self):
        items, n = synthetic()
        r = point(items, n)[("A", "gptq")]
        self.assertAlmostEqual(float(r["comp_median_flips"][0]), 0.10, places=6)
        self.assertAlmostEqual(float(r["noise_base_median"][0]), 0.02, places=6)   # two disjoint 1% sets differ on 2%
        self.assertAlmostEqual(float(r["noise_quant_median"][0]), 0.02, places=6)
        self.assertAlmostEqual(float(r["S"][0]), 0.10 - 0.02, places=6)
        self.assertAlmostEqual(float(r["comp_median_n10"][0]), 0.10, places=6)
        self.assertEqual(float(r["comp_median_n01"][0]), 0.0)
        self.assertAlmostEqual(float(r["dacc_median"][0]), -0.10, places=6)

    def test_verdicts(self):
        self.assertEqual(A.verdict(0.01, 0.05, 0.001, 0.1, 0.02), "BEYOND NOISE")
        self.assertEqual(A.verdict(0.01, 0.05, 0.2, 0.1, 0.02), "INCONCLUSIVE")       # CI > 0 but fails Holm
        self.assertEqual(A.verdict(-0.05, 0.01, 0.5, 0.01, 0.02), "WITHIN NOISE")      # compression median <= noise median
        self.assertEqual(A.verdict(-0.05, -0.01, 1.0, 0.03, 0.02), "WITHIN NOISE")     # CI <= 0
        self.assertEqual(A.verdict(-0.01, 0.02, 0.3, 0.03, 0.02), "INCONCLUSIVE")

    def test_weights_equal_index_resampling(self):
        items, n = synthetic(n=300)
        names, X = A.build_vectors(items, n)
        rng = np.random.default_rng(1)
        idx = rng.integers(0, n, size=(3, n))
        W = np.zeros((3, n))
        np.add.at(W, (np.repeat(np.arange(3), n), idx.ravel()), 1.0)
        self.assertTrue(np.allclose(W @ X / n, X[idx].mean(1)))

    def test_paths(self):
        p, name = A.run_path("gptq", "t3", "boolq")
        self.assertTrue(str(p).endswith("amendment_4/t3/boolq/qwen2.5-7b-gptq_s0/prequant_triton/bs4_fp16_sdpa/run1"))
        self.assertEqual(name, "amend4_boolq_t3")
        self.assertEqual(A.run_path("base", "f1", "piqa")[0].parts[-7:-4], ("amendment_3", "n1_a", "piqa"))
        self.assertEqual(A.run_path("awq", "t0", "arc_easy")[0].parts[-6], "eval_quant")


if __name__ == "__main__":
    unittest.main()
