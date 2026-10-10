"""Unit tests for src/prereg_analysis.py (synthetic data).   python -m unittest discover -s tests"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import prereg_analysis as P  # noqa: E402
from test_metrics import make_run  # noqa: E402


class TestInfer(unittest.TestCase):
    def test_seed_mean_se_and_t(self):
        rng = np.random.default_rng(0)
        per_seed = [0.010, 0.014, 0.008, 0.012, 0.016]
        reps = 0.012 + rng.normal(0, 0.002, 10_000)          # item-bootstrap replicates of the seed mean
        r = P.infer(per_seed, reps, floor=0.002, sesoi=0.01)
        se = math.sqrt(np.var(reps, ddof=1) + np.var(per_seed, ddof=1) / 5)
        self.assertAlmostEqual(r["se"], se)
        self.assertEqual(r["df"], 4)
        self.assertAlmostEqual(r["p"], 2 * stats.t(4).sf(0.012 / se))
        t975 = stats.t(4).ppf(0.975)
        np.testing.assert_allclose(r["ci95"], [0.012 - t975 * se, 0.012 + t975 * se])
        # TOST against +-0.01: estimate 0.012 > SESOI -> not equivalent (large p)
        self.assertGreater(r["p_tost"], 0.5)

    def test_tost_equivalent_when_tight_near_zero(self):
        rng = np.random.default_rng(1)
        r = P.infer([0.0005, -0.0004, 0.0001, 0.0002, -0.0001], rng.normal(0, 0.0005, 10_000), floor=0.002, sesoi=0.01)
        self.assertLess(r["p_tost"], 1e-3)
        self.assertGreater(r["p"], 0.05)

    def test_single_run_bootstrap_p(self):
        reps = np.array([0.5] * 9 + [-0.5])                    # 1 of 10 replicates <= 0
        r = P.infer([0.5], reps, sesoi=1.0)
        self.assertAlmostEqual(r["p"], 2 * (1 + 1) / 11)        # (count + 1) / (B + 1), two-sided
        self.assertAlmostEqual(r["p_tost"], max((0 + 1) / 11, (0 + 1) / 11))
        self.assertEqual(r["method"], "single run, item bootstrap (percentile)")

    def test_rate_one_sided_vs_floor(self):
        rng = np.random.default_rng(2)
        hi = P.infer([0.05] * 5, 0.05 + rng.normal(0, 0.002, 5000), floor=0.01, rate=True)
        lo = P.infer([0.009, 0.011, 0.010, 0.010, 0.010], 0.010 + rng.normal(0, 0.002, 5000), floor=0.01, rate=True)
        self.assertAlmostEqual(hi["p"], stats.t(4).sf((0.05 - 0.01) / hi["se"]))   # t(4): heavy tails
        self.assertLess(hi["p"], 1e-4)
        self.assertGreater(lo["p"], 0.3)
        one = P.infer([0.05], 0.05 + rng.normal(0, 0.002, 5000), floor=0.01, rate=True)
        self.assertAlmostEqual(one["p"], 1 / 5001)

    def test_bh(self):
        p = [0.01, 0.04, 0.03, 0.005]
        q = P.bh(p)
        # BH: sorted p 0.005,0.01,0.03,0.04 -> 0.02,0.02,0.04,0.04
        np.testing.assert_allclose(q, [0.02, 0.04, 0.04, 0.02])
        self.assertEqual(P.bh([]), [])

    def test_sesoi_acc(self):
        s, mde = P.sesoi_acc(2376)
        self.assertAlmostEqual(mde, (stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) * math.sqrt(0.05 / 2376))
        self.assertAlmostEqual(s, mde)
        s, mde = P.sesoi_acc(10042)
        self.assertEqual(s, 0.01)


class TestFloors(unittest.TestCase):
    def test_floor_pools_within_variant_pairs_only(self):
        rng = np.random.default_rng(3)
        target = rng.integers(0, 4, 200).tolist()
        base = rng.normal(0, 2, (200, 4))
        runs = {f"base_{i}": make_run((base + rng.normal(0, 0.01, base.shape)).tolist(), target) for i in range(3)}
        far = make_run((base + rng.normal(0, 3, base.shape)).tolist(), target)   # a different "model"
        runs["q_a"], runs["q_b"] = far, far
        items = {n: P.M.per_item(r, "raw") for n, r in runs.items()}
        floors, n_pairs, _ = P.floors_for(items, {"base": ["base_0", "base_1", "base_2"], "q": ["q_a", "q_b"]})
        self.assertEqual(n_pairs["ece_em"], 3 + 1)          # C(3,2) base pairs + 1 q pair; never base-vs-q
        self.assertLess(floors["allflips"], 0.1)            # tiny within-variant noise, the base-vs-q gap is excluded
        vals = []
        pts = {n: P.M.run_metrics(it, np.arange(200)[None]) for n, it in items.items()}
        for x, y in [("base_0", "base_1"), ("base_0", "base_2"), ("base_1", "base_2"), ("q_a", "q_b")]:
            vals.append(abs(float(pts[x]["ece_em"][0]) - float(pts[y]["ece_em"][0])))
        self.assertAlmostEqual(floors["ece_em"], float(np.percentile(vals, 95)))


if __name__ == "__main__":
    unittest.main()
