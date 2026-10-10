"""Unit tests for src/metrics.py on tiny synthetic data.   python -m unittest discover -s tests"""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import metrics as M  # noqa: E402


def make_run(lls, target, lens=None):
    """lls: list of per-item option loglik lists (ragged ok)."""
    n, k = len(lls), max(map(len, lls))
    L, mask, ln = np.full((n, k), np.nan), np.zeros((n, k), bool), np.ones((n, k))
    for i, row in enumerate(lls):
        L[i, :len(row)], mask[i, :len(row)] = row, True
        if lens is not None:
            ln[i, :len(row)] = lens[i]
    return {"doc_ids": np.arange(n), "target": np.array(target), "lls": L, "mask": mask, "lens": ln}


def naive_ece_l1(conf, correct, bins):
    tot = 0.0
    for b in set(bins):
        sel = [i for i in range(len(conf)) if bins[i] == b]
        tot += len(sel) / len(conf) * abs(np.mean([correct[i] for i in sel]) - np.mean([conf[i] for i in sel]))
    return tot


class TestPerItem(unittest.TestCase):
    def test_softmax_pred_conf_nll_brier(self):
        run = make_run([[math.log(0.7), math.log(0.2), math.log(0.1)], [0.0, 0.0]], target=[0, 0])
        it = M.per_item(run, "raw")
        np.testing.assert_allclose(it["p"][0], [0.7, 0.2, 0.1])
        np.testing.assert_allclose(it["p"][1], [0.5, 0.5, 0.0])  # padded option gets 0
        self.assertEqual(list(it["pred"]), [0, 0])  # tie -> first max, like np.argmax / lm-eval
        np.testing.assert_allclose(it["conf"], [0.7, 0.5])
        np.testing.assert_allclose(it["nll"], [-math.log(0.7), math.log(2)])
        np.testing.assert_allclose(it["brier"], [0.3 ** 2 + 0.2 ** 2 + 0.1 ** 2, 0.5])

    def test_softmax_shift_invariant_and_extreme(self):
        run = make_run([[-1000.0, -1001.0], [-5.0, -6.0]], target=[0, 0])
        it = M.per_item(run, "raw")
        np.testing.assert_allclose(it["p"][0], it["p"][1])
        self.assertTrue(np.isfinite(it["nll"]).all())

    def test_ties_first_index_and_count(self):
        run = make_run([[-1.0, -2.0, -1.0], [-3.0, -1.0, -1.0], [-1.0, -2.0]], target=[2, 1, 0])
        it = M.per_item(run, "raw")
        self.assertEqual(it["pred"].tolist(), [0, 1, 0])          # first max wins, like np.argmax / lm-eval
        self.assertEqual(it["correct"].tolist(), [0.0, 1.0, 1.0])  # item 0: target is the 2nd tied option
        self.assertEqual(it["tied"].tolist(), [True, True, False])
        res = M.analyze([run], [], "raw", B=50, seed=0)
        self.assertEqual(res["ties"], [2])

    def test_norm_mode_matches_acc_norm(self):
        # raw prefers option 0 (-4 > -6); per-char prefers option 1 (-6/6 = -1 > -4/2 = -2)
        run = make_run([[-4.0, -6.0]], target=[1], lens=[[2, 6]])
        self.assertEqual(M.per_item(run, "raw")["pred"][0], 0)
        self.assertEqual(M.per_item(run, "norm")["pred"][0], 1)


class TestCalibration(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.conf = rng.uniform(0.25, 1, 97)
        self.correct = (rng.uniform(size=97) < self.conf).astype(float)

    def test_equal_mass_bins_sizes_and_order(self):
        b = M.equal_mass_bins(self.conf, 15)
        sizes = np.bincount(b, minlength=15)
        self.assertLessEqual(sizes.max() - sizes.min(), 1)
        self.assertEqual(sizes.sum(), 97)
        o = np.argsort(self.conf, kind="stable")
        self.assertTrue((np.diff(b[o]) >= 0).all())  # bins are contiguous in sorted order

    def test_equal_mass_bins_ignores_invalid(self):
        valid = np.array([True, False, True, True])
        b = M.equal_mass_bins(np.array([0.9, 0.1, 0.5, 0.2]), 3, valid)
        self.assertEqual(list(b), [2, 3, 1, 0])

    def test_ece_l1_matches_naive(self):
        for bins in (M.equal_mass_bins(self.conf, 15), M.equal_width_bins(self.conf, 15)):
            self.assertAlmostEqual(M.ece_l1(self.conf, self.correct, bins, 15),
                                   naive_ece_l1(self.conf, self.correct, list(bins)), places=12)

    def test_ece_hand_example(self):
        conf = np.array([0.95, 0.95, 0.55, 0.55])
        correct = np.array([1.0, 1.0, 1.0, 0.0])
        # equal-width, 15 bins: bin 14 {0.95,0.95}: |1-0.95|; bin 8 {0.55,0.55}: |0.5-0.55| -> 0.5*0.05 + 0.5*0.05
        self.assertAlmostEqual(M.ece_l1(conf, correct, M.equal_width_bins(conf, 15), 15), 0.05)
        self.assertEqual(M.equal_width_bins(np.array([1.0, 0.0]), 15).tolist(), [14, 0])

    def test_perfect_model_is_zero(self):
        conf, corr = np.ones(30), np.ones(30)
        for bins in (M.equal_mass_bins(conf, 15), M.equal_width_bins(conf, 15)):
            self.assertEqual(M.ece_l1(conf, corr, bins, 15), 0.0)

    def test_debiased_formula_hand(self):
        # one bin of 4: ybar=0.5, cbar=0.8 -> (0.3)^2 - 0.25/3
        conf, corr = np.full(4, 0.8), np.array([1.0, 1.0, 0.0, 0.0])
        self.assertAlmostEqual(M.ece_l2_debiased_sq(conf, corr, np.zeros(4, int), 1), 0.09 - 0.25 / 3)
        # bins with < 2 items contribute 0
        self.assertEqual(M.ece_l2_debiased_sq(np.array([0.9]), np.array([0.0]), np.zeros(1, int), 1), 0.0)

    def test_debiased_is_unbiased_when_calibrated(self):
        rng = np.random.default_rng(0)
        conf = rng.uniform(0.3, 1, (400, 300))
        corr = (rng.uniform(size=conf.shape) < conf).astype(float)
        bins = M.equal_mass_bins(conf, 15)
        deb = M.ece_l2_debiased_sq(conf, corr, bins, 15)
        _, sc, sy = M._bin_sums(bins, conf, corr, 15)
        cnt = M._bin_sums(bins, conf, corr, 15)[0]
        plugin = (cnt / 300 * ((sy - sc) / cnt) ** 2).sum(-1)
        self.assertLess(abs(deb.mean()), 0.15 * plugin.mean())  # plugin is biased up; debiased ~ 0
        self.assertGreater(plugin.mean(), 0.003)

    def test_ace_hand(self):
        # 2 items, 2 classes, 1 bin: class0 p=[0.8,0.4], y=[1,0] -> |0.5-0.6|=0.1; class1 p=[0.2,0.6], y=[0,1] -> 0.1
        p = np.array([[0.8, 0.2], [0.4, 0.6]])
        self.assertAlmostEqual(M.ace(p, np.ones((2, 2), bool), np.array([0, 1]), 1, [0, 1]), 0.1)

    def test_ace_classes_threshold(self):
        mask = np.ones((20, 5), bool)
        mask[4:, 4] = False
        self.assertEqual(M.ace_classes(mask, 15), [0, 1, 2, 3])

    def test_batched_equals_rowwise(self):
        rng = np.random.default_rng(2)
        conf = rng.uniform(0.25, 1, (5, 40))
        corr = (rng.uniform(size=conf.shape) < conf).astype(float)
        batched = M.ece_l1(conf, corr, M.equal_mass_bins(conf, 7), 7)
        rows = [M.ece_l1(c, y, M.equal_mass_bins(c, 7), 7) for c, y in zip(conf, corr)]
        np.testing.assert_allclose(batched, rows)


class TestPairs(unittest.TestCase):
    def test_flip_counts_and_kl(self):
        # targets all 0. a preds: 0,0,1,1,2 ; b preds: 0,1,0,2,2
        def lls(preds):
            return [[0.0 if k == p else -3.0 for k in range(3)] for p in preds]
        a = M.per_item(make_run(lls([0, 0, 1, 1, 2]), [0] * 5), "raw")
        b = M.per_item(make_run(lls([0, 1, 0, 2, 2]), [0] * 5), "raw")
        pi = M.pair_items(a, b)
        self.assertEqual(pi["n10"].sum(), 1)       # item 1: correct -> wrong (drop)
        self.assertEqual(pi["n01"].sum(), 1)       # item 2: wrong -> correct (leapfrog)
        self.assertEqual(pi["flips"].sum(), 2)
        self.assertEqual(pi["allflips"].sum(), 3)  # + item 3: wrong -> different wrong
        self.assertEqual(pi["kl"][0], 0.0)
        pa, pb = a["p"][1], b["p"][1]
        self.assertAlmostEqual(pi["kl"][1], float((pa * np.log(pa / pb)).sum()))

    def test_kl_ragged_options(self):
        a = M.per_item(make_run([[0.0, -1.0], [0.0, -1.0, -2.0]], [0, 0]), "raw")
        self.assertTrue(np.allclose(M.pair_items(a, a)["kl"], 0.0))


class TestBootstrapAndAnalyze(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        n = 300
        self.target = rng.integers(0, 4, n).tolist()
        base = rng.normal(0, 2, (n, 4))
        base[np.arange(n), self.target] += 1.5
        self.a = make_run(base.tolist(), self.target)
        noisy = base + rng.normal(0, 0.3, base.shape)
        self.b = make_run(noisy.tolist(), self.target)

    def test_identical_runs_zero_deltas(self):
        res = M.analyze([self.a, self.a], [(0, 1)], "raw", B=300, seed=0)
        for k in M.pair_metric_names("raw"):
            v = res["pairs"][0][k]
            self.assertEqual((v["est"], v["lo"], v["hi"]), (0.0, 0.0, 0.0), k)

    def test_point_estimates_and_ci_contain(self):
        res = M.analyze([self.a, self.b], [(0, 1)], "raw", B=500, seed=0)
        it = M.per_item(self.a, "raw")
        self.assertAlmostEqual(res["runs"][0]["acc"]["est"], it["correct"].mean())
        for r in res["runs"] + res["pairs"]:
            for k, v in r.items():
                self.assertLessEqual(v["lo"], v["hi"], k)
        p = res["pairs"][0]
        self.assertAlmostEqual(p["d_acc"]["est"], (p["n01"]["est"] - p["n10"]["est"]) / 300)

    def test_pairing_shrinks_delta_ci(self):
        # joint resampling: CI of d_acc is far narrower than the CI of acc itself for near-identical runs
        res = M.analyze([self.a, self.b], [(0, 1)], "raw", B=1000, seed=0)
        w_acc = res["runs"][0]["acc"]["hi"] - res["runs"][0]["acc"]["lo"]
        w_d = res["pairs"][0]["d_acc"]["hi"] - res["pairs"][0]["d_acc"]["lo"]
        self.assertLess(w_d, 0.5 * w_acc)

    def test_norm_mode_acc_and_flips_only(self):
        res = M.analyze([self.a, self.b], [(0, 1)], "norm", B=200, seed=0)
        self.assertEqual(list(res["runs"][0]), ["acc"])
        self.assertEqual(set(res["pairs"][0]), {"n10", "n01", "flips", "allflips", "d_acc"})

    def test_raw_pair_has_calibration_deltas(self):
        res = M.analyze([self.a, self.b], [(0, 1)], "raw", B=200, seed=0)
        p, ra, rb = res["pairs"][0], res["runs"][0], res["runs"][1]
        for m in ("ece_em", "ece_l2db_sqrt", "brier", "nll", "acc"):
            self.assertAlmostEqual(p[f"d_{m}"]["est"], rb[m]["est"] - ra[m]["est"], places=12)
            self.assertLessEqual(p[f"d_{m}"]["lo"], p[f"d_{m}"]["hi"])

    def test_reproducible_and_chunk_invariant(self):
        r1 = M.analyze([self.a, self.b], [(0, 1)], "raw", B=400, seed=7, chunk=400)
        r2 = M.analyze([self.a, self.b], [(0, 1)], "raw", B=400, seed=7, chunk=400)
        self.assertEqual(r1, r2)

    def test_align_drops_nonfinite_jointly_and_checks_targets(self):
        b = {k: v.copy() for k, v in self.b.items()}
        b["lls"][5, 2] = np.nan
        b["lls"][9, 0] = -np.inf
        (ra, rb), dropped = M.align([self.a, b])
        self.assertEqual(dropped, [5, 9])
        self.assertEqual(len(ra["target"]), len(rb["target"]))
        self.assertNotIn(5, ra["doc_ids"])
        b["target"] = b["target"].copy()
        b["target"][0] = (b["target"][0] + 1) % 4
        with self.assertRaises(ValueError):
            M.align([self.a, b])


class TestMcNemar(unittest.TestCase):
    def test_known_values(self):
        self.assertEqual(M.mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(M.mcnemar_exact(4, 0), 0.125)            # 2 * (1/2)^4
        self.assertAlmostEqual(M.mcnemar_exact(5, 2), 2 * 29 / 128)     # C(7,0)+C(7,1)+C(7,2) = 29
        self.assertEqual(M.mcnemar_exact(2, 5), M.mcnemar_exact(5, 2))  # symmetric
        self.assertEqual(M.mcnemar_exact(3, 3), 1.0)                    # capped at 1
        self.assertLess(M.mcnemar_exact(40, 10), 1e-4)

    def test_holm(self):
        # textbook example: p = [0.01, 0.04, 0.03, 0.005], m = 4
        adj = M.holm([0.01, 0.04, 0.03, 0.005])
        np.testing.assert_allclose(adj, [0.03, 0.06, 0.06, 0.02])
        self.assertEqual(M.holm([]), [])
        self.assertEqual(M.holm([0.5, 0.9]), [1.0, 1.0])
        try:
            from scipy.stats import false_discovery_control  # noqa: F401
            from statsmodels.stats.multitest import multipletests
            np.testing.assert_allclose(adj, multipletests([0.01, 0.04, 0.03, 0.005], method="holm")[1])
        except ImportError:
            pass

    def test_analyze_reports_holm(self):
        def lls(preds):
            return [[0.0 if k == p else -3.0 for k in range(3)] for p in preds]
        a = make_run(lls([0] * 10), [0] * 10)
        b = make_run(lls([1] * 6 + [0] * 4), [0] * 10)
        res = M.analyze([a, b, a], [(0, 1), (0, 2), (1, 2)], "raw", B=20, seed=0)
        ps = [d["p"] for d in res["mcnemar"]]
        self.assertEqual([d["p_holm"] for d in res["mcnemar"]], M.holm(ps))

    def test_matches_scipy_binomtest(self):
        try:
            from scipy.stats import binomtest
        except ImportError:
            self.skipTest("scipy not available")
        for n10, n01 in [(1, 0), (7, 2), (13, 30), (100, 80)]:
            self.assertAlmostEqual(M.mcnemar_exact(n10, n01), binomtest(n10, n10 + n01, 0.5).pvalue, places=12)

    def test_in_analyze_output(self):
        def lls(preds):
            return [[0.0 if k == p else -3.0 for k in range(3)] for p in preds]
        a = make_run(lls([0, 0, 0, 0, 1, 1]), [0] * 6)
        b = make_run(lls([1, 1, 1, 0, 0, 1]), [0] * 6)  # 3 drops, 1 leapfrog
        res = M.analyze([a, b], [(0, 1)], "raw", B=50, seed=0)
        p = M.mcnemar_exact(3, 1)
        self.assertEqual(res["mcnemar"][0], {"n10": 3, "n01": 1, "p": p, "p_holm": p})  # one pair: Holm = raw


class TestWithinConfig(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        self.target = rng.integers(0, 4, 200).tolist()
        self.base = rng.normal(0, 2, (200, 4))

    def test_identical_repeats_zero_spread(self):
        r = make_run(self.base.tolist(), self.target)
        w = M.within_config([r, r, r], "raw")
        self.assertTrue(w["bit_identical"])
        self.assertEqual(w["n_runs"], 3)
        self.assertTrue(all(v["range"] == 0.0 and v["sd"] == 0.0 for v in w["metrics"].values()))
        self.assertEqual(w["pairs"]["allflips"], [0, 0, 0])
        self.assertEqual(w["pairs"]["max_abs_dll"], [0.0, 0.0, 0.0])

    def test_nondeterministic_repeats(self):
        a = make_run(self.base.tolist(), self.target)
        b_lls = self.base.copy()
        b_lls[0] = b_lls[0][::-1]                     # changes item 0's prediction (unless symmetric)
        b = make_run(b_lls.tolist(), self.target)
        w = M.within_config([a, b], "raw")
        self.assertFalse(w["bit_identical"])
        ia, ib = M.per_item(a, "raw"), M.per_item(b, "raw")
        self.assertEqual(w["pairs"]["allflips"], [int((ia["pred"] != ib["pred"]).sum())])
        self.assertAlmostEqual(w["metrics"]["acc"]["range"], abs(ia["correct"].mean() - ib["correct"].mean()))
        self.assertAlmostEqual(w["pairs"]["max_abs_dll"][0], float(np.abs(self.base[0] - self.base[0][::-1]).max()))

    def test_norm_mode_only_acc(self):
        r = make_run(self.base.tolist(), self.target)
        w = M.within_config([r, r], "norm")
        self.assertEqual(list(w["metrics"]), ["acc"])
        self.assertNotIn("kl", w["pairs"])


class WsTok:
    """Whitespace tokenizer with the HF call interface."""
    def __call__(self, texts):
        return {"input_ids": [t.split() for t in texts]}


class TestTokenMode(unittest.TestCase):
    def test_encode_pair_lens_moves_trailing_space(self):
        # "Q: a " + "b c" -> context "Q: a", continuation " b c" -> 2 tokens
        self.assertEqual(M.encode_pair_lens(WsTok(), [("Q: a ", "b c"), ("Q: a", " b")]), [2, 1])

    def test_token_mode_scores(self):
        run = make_run([[-6.0, -4.0]], target=[0])
        run["toklens"] = np.array([[3.0, 1.0]])        # per-token: -2 vs -4 -> option 0 wins
        self.assertEqual(M.per_item(run, "raw")["pred"][0], 1)
        self.assertEqual(M.per_item(run, "token")["pred"][0], 0)
        res = M.analyze([run, run], [(0, 1)], "token", B=20, seed=0)
        self.assertIn("ece_em", res["runs"][0])
        self.assertIn("kl", res["pairs"][0])

    def test_token_mode_requires_toklens(self):
        with self.assertRaises(ValueError):
            M.per_item(make_run([[0.0, -1.0]], [0]), "token")


class TestFailedConfig(unittest.TestCase):
    def test_split_failed_threshold(self):
        good = make_run([[0.0, -1.0]] * 100, [0] * 100)                      # 200 logliks
        one_bad = {k: v.copy() for k, v in good.items()}
        one_bad["lls"][3, 1] = np.nan                                         # 1/200 = 0.5% -> usable
        overflow = {k: v.copy() for k, v in good.items()}
        overflow["lls"][:90, :] = np.inf                                      # 180/200 -> FAILED
        ok, failed = M.split_failed([good, one_bad, overflow])
        self.assertEqual(ok, [0, 1])
        self.assertEqual(failed, [(2, 180, 200)])
        self.assertEqual(M.nonfinite_count(one_bad), (1, 200))
        # threshold is strict ">": exactly 1% stays usable
        edge = {k: v.copy() for k, v in good.items()}
        edge["lls"][0, :] = np.nan
        self.assertEqual(M.split_failed([edge])[0], [0])

    def test_padding_not_counted_as_nonfinite(self):
        run = make_run([[0.0, -1.0, -2.0], [0.0, -1.0]], [0, 0])               # padded slot is NaN in lls
        self.assertEqual(M.nonfinite_count(run), (0, 5))


class TestLoad(unittest.TestCase):
    def test_load_logliks_roundtrip(self):
        rows = [{"doc_id": 1, "target": 2, "lls": [-1.0, -2.0, -0.5], "choice_lens": [3, 4, 5]},
                {"doc_id": 0, "target": 0, "lls": [-1.0, -2.0], "choice_lens": [1, 2]}]
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "logliks_t.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            run = M.load_run(d, "t")
        self.assertEqual(run["doc_ids"].tolist(), [0, 1])
        self.assertEqual(run["mask"].tolist(), [[True, True, False], [True, True, True]])
        self.assertEqual(run["lens"][1].tolist(), [3, 4, 5])
        self.assertEqual(M.per_item(run, "raw")["pred"].tolist(), [0, 2])


if __name__ == "__main__":
    unittest.main()
