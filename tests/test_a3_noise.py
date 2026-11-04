"""Tests for N4 weight noise and the amendment 3 conditions."""

import json
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.argv = sys.argv[:1]
import a3_conditions as a3  # noqa: E402
import run_eval as R  # noqa: E402


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Linear(64, 64)
        self.norm = torch.nn.LayerNorm(64)


class Inner(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(10, 64)
        self.layers = torch.nn.ModuleList([Block(), Block()])


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Inner()
        self.lm_head = torch.nn.Linear(64, 10)


class WeightNoise(unittest.TestCase):
    def fresh(self):
        torch.manual_seed(0)
        return Tiny().float()

    def test_only_block_linears_change(self):
        m, ref = self.fresh(), self.fresh()
        rec = R.add_weight_noise(m, 0.01, 5)
        self.assertEqual(rec["n_modules"], 2)
        self.assertTrue(torch.equal(m.lm_head.weight, ref.lm_head.weight))
        self.assertTrue(torch.equal(m.model.embed.weight, ref.model.embed.weight))
        for x, y in zip(m.model.layers, ref.model.layers):
            self.assertTrue(torch.equal(x.a.bias, y.a.bias))
            self.assertTrue(torch.equal(x.norm.weight, y.norm.weight))
            self.assertFalse(torch.equal(x.a.weight, y.a.weight))

    def test_sigma_and_seed(self):
        a, b, c, ref = self.fresh(), self.fresh(), self.fresh(), self.fresh()
        R.add_weight_noise(a, 0.01, 5)
        R.add_weight_noise(b, 0.01, 5)
        R.add_weight_noise(c, 0.01, 6)
        self.assertTrue(torch.equal(a.model.layers[0].a.weight, b.model.layers[0].a.weight))
        self.assertFalse(torch.equal(a.model.layers[0].a.weight, c.model.layers[0].a.weight))
        d = a.model.layers[0].a.weight - ref.model.layers[0].a.weight
        self.assertAlmostEqual(d.std().item(), 0.01, delta=0.0005)
        self.assertAlmostEqual(d.mean().item(), 0.0, delta=0.001)

    def test_fp16_noise_is_added_then_cast_once(self):
        m = self.fresh().half()
        rec = R.add_weight_noise(m, 1e-4, 5)
        self.assertEqual(m.model.layers[0].a.weight.dtype, torch.float16)
        self.assertGreater(rec["frac_elements_changed"], 0.5)


class Conditions(unittest.TestCase):
    def test_frozen_file(self):
        c = json.loads(a3.CONDITIONS_JSON.read_text())
        self.assertEqual(c["fewshot_seeds"], a3.FEWSHOT_SEEDS)
        self.assertEqual(c["templates"], a3.TEMPLATES)
        for t in a3.TASKS:
            e = c["exemplars"][t]
            self.assertEqual(len(e["n1_a"]["ids"]), 3)
            self.assertFalse(set(e["n1_a"]["ids"]) & set(e["n1_b"]["ids"]))


if __name__ == "__main__":
    unittest.main()
