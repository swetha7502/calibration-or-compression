"""Tests for src/a3_analysis.py on synthetic data with known answers."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import a3_analysis as A  # noqa: E402
import metrics as M  # noqa: E402


def run_with_preds(pred, target, k=4, conf_logit=2.0):
    """A run whose argmax is pred; all other options are conf_logit lower."""
    n = len(pred)
    lls = np.full((n, k), -conf_logit)
    lls[np.arange(n), pred] = 0.0
    return {"lls": lls, "mask": np.ones((n, k), bool), "target": target, "lens": np.ones((n, k)), "doc_ids": np.arange(n)}


def setup(n=2000, c_flip=0.2, d_flip=0.01, seed=1):
    """target = 0, base all correct except 10%; quant / noise flip known disjoint item sets to a wrong option."""
    rng = np.random.default_rng(seed)
    target = np.zeros(n, dtype=int)
    base = np.where(np.arange(n) < n // 10, 1, 0)
    perm = rng.permutation(np.arange(n // 10, n))
    q, noise = base.copy(), base.copy()
    q[perm[: int(c_flip * n)]] = 2
    noise[perm[-int(d_flip * n):]] = 3
    return {k: M.per_item(run_with_preds(v, target), "raw") for k, v in {"base": base, "q": q, "noise": noise}.items()}


class Labels(unittest.TestCase):
    def test_label(self):
        self.assertEqual(A.label(0.001, 0.2, 0.01), "beyond")
        self.assertEqual(A.label(-0.2, -0.001, 0.01), "within")
        self.assertEqual(A.label(-0.005, 0.005, 0.01), "within")
        self.assertEqual(A.label(-0.005, 0.05, 0.01), "inconclusive")
        self.assertEqual(A.label(-0.05, 0.005, 0.01), "inconclusive")
        self.assertEqual(A.label(0.0, 0.0, 0.01), "within")

    def test_ratio(self):
        self.assertEqual(A.ratio(0.1, 0.05), 2.0)
        self.assertEqual(A.ratio(0.1, 0.0), float("inf"))
        self.assertIsNone(A.ratio(0.0, 0.0))


class Sets(unittest.TestCase):
    def test_overlap(self):
        a = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], bool)
        b = np.array([0, 0, 1, 1, 0, 0, 0, 0, 0, 0], bool)
        self.assertEqual(A.overlap(a, b), (1.0, 0.4))
        c = np.array([0, 0, 0, 1, 1, 0, 0, 0, 0, 0], bool)
        self.assertEqual(A.overlap(a, c)[0], 0.5)
        self.assertEqual(A.overlap(a, np.zeros(10, bool)), (None, None))

    def test_deciles_equal_and_ties(self):
        b = A.decile_bins(np.ones(100))
        self.assertTrue((np.bincount(b) == 10).all())
        self.assertTrue((b == np.arange(100) // 10).all())

    def test_top_margin(self):
        p = np.array([[0.7, 0.2, 0.1, 0.0]])
        mask = np.array([[True, True, True, False]])
        self.assertAlmostEqual(A.top_margin(p, mask)[0], 0.5)

    def test_wilson(self):
        lo, hi = A.wilson(50, 100)
        self.assertAlmostEqual(lo, 0.4038, places=3)
        self.assertAlmostEqual(hi, 0.5962, places=3)


class Bootstrap(unittest.TestCase):
    def run_b(self, items, deltas, comps, B=400):
        return A.bootstrap(items, deltas, comps, B=B, chunk=100)

    def test_known_rates_and_beyond(self):
        items = setup()
        deltas = {"C|m|ref": [("base", "q")], "D|x|base": [("base", "noise")]}
        r = self.run_b(items, deltas, [("primary", "m", "C|m|ref", "D|x|base")])
        self.assertAlmostEqual(r["deltas"]["C|m|ref"]["flips"]["est"], 0.2)
        self.assertAlmostEqual(r["deltas"]["D|x|base"]["flips"]["est"], 0.01)
        self.assertAlmostEqual(r["deltas"]["C|m|ref"]["drops"]["est"], 0.2)
        self.assertEqual(r["deltas"]["C|m|ref"]["leapfrogs"]["est"], 0.0)
        c = next(x for x in r["comparisons"] if x["metric"] == "flips")
        self.assertEqual(c["label"], "beyond")
        self.assertAlmostEqual(c["ratio"], 20.0)
        self.assertLess(c["lo"], 0.19)
        self.assertGreater(c["hi"], 0.19)

    def test_noise_larger_is_within(self):
        items = setup(c_flip=0.01, d_flip=0.2)
        deltas = {"C|m|ref": [("base", "q")], "D|x|base": [("base", "noise")]}
        r = self.run_b(items, deltas, [("primary", "m", "C|m|ref", "D|x|base")])
        self.assertEqual(next(x for x in r["comparisons"] if x["metric"] == "flips")["label"], "within")

    def test_same_pair_gives_exact_zero(self):
        """Joint resampling: the same pair under two keys must differ by exactly 0 in every replicate."""
        items = setup()
        deltas = {"C|m|ref": [("base", "q")], "D|x|base": [("base", "q")]}
        r = self.run_b(items, deltas, [("primary", "m", "C|m|ref", "D|x|base")])
        for c in r["comparisons"]:
            self.assertEqual((c["lo"], c["hi"], c["diff"]), (0.0, 0.0, 0.0))
            self.assertEqual(c["label"], "within")

    def test_bootstrap_se_matches_binomial(self):
        items = setup(n=4000, c_flip=0.2)
        r = self.run_b(items, {"C|m|ref": [("base", "q")]}, [], B=1000)
        f = r["deltas"]["C|m|ref"]["flips"]
        self.assertAlmostEqual((f["hi"] - f["lo"]) / (2 * 1.96), np.sqrt(0.2 * 0.8 / 4000), delta=0.0008)

    def test_mean_over_pairs(self):
        items = setup()
        r = self.run_b(items, {"D|N3|m": [("base", "q"), ("base", "noise")]}, [])
        self.assertAlmostEqual(r["deltas"]["D|N3|m"]["flips"]["est"], (0.2 + 0.01) / 2)

    def test_identical_runs_zero_levels(self):
        items = setup()
        items["copy"] = items["base"]
        r = self.run_b(items, {"D|x|base": [("base", "copy")]}, [])
        for m in ("flips", "allflips", "ece_db", "ece_l1", "brier", "nll"):
            self.assertEqual(r["deltas"]["D|x|base"][m]["est"], 0.0)

    def test_wrong_to_wrong_is_allflip_not_flip(self):
        target = np.zeros(10, dtype=int)
        a = M.per_item(run_with_preds(np.ones(10, dtype=int), target), "raw")
        b = M.per_item(run_with_preds(np.full(10, 2), target), "raw")
        r = self.run_b({"base": a, "q": b}, {"C|m|ref": [("base", "q")]}, [], B=100)
        self.assertEqual(r["deltas"]["C|m|ref"]["flips"]["est"], 0.0)
        self.assertEqual(r["deltas"]["C|m|ref"]["allflips"]["est"], 1.0)


class Design(unittest.TestCase):
    def test_deltas_and_comparisons(self):
        d = A.build_deltas("arc_easy")
        self.assertEqual(len(d["D|N0|base"]), 6)
        self.assertEqual(len(A.build_deltas("boolq")["D|N0|base"]), 1)
        self.assertEqual(d["D|N3|gptq"], [("gptq_s0", f"gptq_s{s}") for s in (1, 2, 3, 4)])
        self.assertNotIn("D|N3|bnb4", d)
        for _, _, c, k in A.build_comparisons():
            self.assertIn(c, d)
            self.assertIn(k, d)

    def test_every_delta_run_has_a_path(self):
        for t in A.TASKS:
            p = A.run_paths("/x", t)
            for prs in A.build_deltas(t).values():
                for a, b in prs:
                    self.assertIn(a, p)
                    self.assertIn(b, p)

    def test_available_drops_missing_runs(self):
        d, c, skipped = A.available(A.build_deltas("arc_easy"), A.build_comparisons(), {"base", "gptq_s0"})
        self.assertEqual(list(d), ["C|gptq|ref"])
        self.assertEqual(c, [])
        self.assertGreater(len(skipped), 10)


class MarginBins(unittest.TestCase):
    def test_flips_concentrated_in_low_margin(self):
        n = 1000
        target = np.zeros(n, dtype=int)
        lls = np.zeros((n, 2))
        lls[:, 1] = -np.linspace(0.01, 5, n)     # margin grows with the index, base always correct
        base = {"lls": lls, "mask": np.ones((n, 2), bool), "target": target, "lens": np.ones((n, 2)), "doc_ids": np.arange(n)}
        q = dict(base)
        q["lls"] = lls.copy()
        q["lls"][:100] = lls[:100, ::-1]         # the 100 lowest-margin items flip
        items = {"base": M.per_item(base, "raw"), "q": M.per_item(q, "raw")}
        s = A.margin_bins(items, {"D|x|base": [("base", "q")]})["series"]["D|x|base::flips"]
        self.assertEqual(s[0]["rate"], 1.0)
        self.assertTrue(all(r["rate"] == 0.0 for r in s[1:]))


if __name__ == "__main__":
    unittest.main()
