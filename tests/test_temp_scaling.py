"""Tests for src/explore_temp_scaling.py on synthetic data with a known temperature."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import explore_temp_scaling as T  # noqa: E402
import metrics as M  # noqa: E402


def synthetic(n=20000, k=4, t_true=2.0, seed=0):
    """Model logliks = log_softmax(z) but the truth is softmax(z / t_true): overconfident by t_true."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 3, (n, k))
    p_true = np.exp(z / t_true); p_true /= p_true.sum(1, keepdims=True)
    target = np.array([rng.choice(k, p=row) for row in p_true])
    lls = z - np.log(np.exp(z).sum(1, keepdims=True))
    return {"doc_ids": np.arange(n), "target": target, "lls": lls, "mask": np.ones((n, k), bool), "lens": np.ones((n, k))}


class TestTemperatureScaling(unittest.TestCase):
    def test_recovers_known_temperature(self):
        run = synthetic(t_true=2.0)
        t_hat = T.fit_temperature(run["lls"], run["mask"], run["target"])
        self.assertAlmostEqual(t_hat, 2.0, delta=0.08)
        run = synthetic(t_true=0.6, seed=1)                   # underconfident model -> T < 1
        self.assertAlmostEqual(T.fit_temperature(run["lls"], run["mask"], run["target"]), 0.6, delta=0.03)

    def test_cross_fit_is_out_of_fold_and_improves_calibration(self):
        run = synthetic(t_true=2.0)
        folds = T.folds_for(len(run["target"]), 0)
        self.assertEqual(abs(int(folds.sum()) - len(folds) // 2), 0)
        scaled, Ts = T.cross_fit(run, folds)
        for t in Ts:
            self.assertAlmostEqual(t, 2.0, delta=0.12)
        # item in fold 0 is scaled with the T from fold 1
        i0 = int(np.flatnonzero(folds == 0)[0])
        np.testing.assert_allclose(scaled["lls"][i0], run["lls"][i0] / Ts[1])
        before, after = M.per_item(run, "raw"), M.per_item(scaled, "raw")
        T.check_invariance(before, after, "synthetic")      # predictions unchanged
        mb, ma = T.point(before), T.point(after)
        self.assertEqual(mb["acc"], ma["acc"])
        self.assertLess(ma["ece_em"], 0.5 * mb["ece_em"])
        self.assertLess(ma["nll"], mb["nll"])
        self.assertLess(ma["brier"], mb["brier"])

    def test_split_is_seeded_and_task_specific(self):
        np.testing.assert_array_equal(T.folds_for(1000, 3), T.folds_for(1000, 3))
        self.assertFalse(np.array_equal(T.folds_for(1000, 0), T.folds_for(1000, 1)))

    def test_invariance_check_catches_a_changed_prediction(self):
        run = synthetic(n=200)
        before = M.per_item(run, "raw")
        broken = dict(run)
        broken["lls"] = run["lls"].copy()
        broken["lls"][0] = broken["lls"][0][::-1]               # not a temperature: changes an argmax
        with self.assertRaises(AssertionError):
            T.check_invariance(before, M.per_item(broken, "raw"), "broken")

    def test_calibrated_model_keeps_t_near_one(self):
        run = synthetic(t_true=1.0, seed=2)
        self.assertAlmostEqual(T.fit_temperature(run["lls"], run["mask"], run["target"]), 1.0, delta=0.05)


if __name__ == "__main__":
    unittest.main()
