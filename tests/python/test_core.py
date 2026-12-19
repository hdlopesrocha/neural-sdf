"""Core tests: configuration, deterministic RNG, autodiff gradients, neural
model Eikonal gradients, checkpoint restore and training determinism."""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from terrain_learning.autodiff import tensor as T
from terrain_learning.autodiff.nn import Adam
from terrain_learning.config import apply_overrides, canonical_json, config_hash, load_config
from terrain_learning.datasets.groundtruth import SampleSet
from terrain_learning.hardware import detect_hardware, select_training_backend
from terrain_learning.models.neural_sdf import NeuralSdf
from terrain_learning.training.losses import LossConfig
from terrain_learning.training.sampler import Sampler
from terrain_learning.training.trainer import Trainer, sample_val_metric


def _toy_samples(n=240, seed=0, bounds_min=(0, 0, 0), bounds_max=(100, 50, 100)):
    rng = np.random.default_rng(seed)
    dmin = np.asarray(bounds_min, dtype=float); dmax = np.asarray(bounds_max, dtype=float)
    p = dmin + rng.random((n, 3)) * (dmax - dmin)
    target = p[:, 1] - 25.0
    return SampleSet(points=p, targets=target, target_type=np.full(n, "exact_sdf"),
                     confidence=np.ones(n, np.float32), provenance=np.full(n, "simulated"),
                     region=np.full(n, "toy"), split=np.full(n, "train"),
                     eikonal_weight=np.ones(n, np.float32), normal_weight=np.zeros(n, np.float32),
                     normals=np.tile(np.array([0.0, 1.0, 0.0]), (n, 1)))


class TestCore(unittest.TestCase):
    def test_config_overrides_and_hash(self):
        cfg = {"seed": 0, "neural": {"mlp": {"width": 32}}, "steps": 10}
        c2 = apply_overrides(cfg, ["seed=3", "neural.mlp.width=64", "name=exp"])
        self.assertEqual(c2["seed"], 3)
        self.assertEqual(c2["neural"]["mlp"]["width"], 64)
        self.assertEqual(c2["name"], "exp")
        h1 = config_hash(cfg)
        self.assertEqual(h1, config_hash(copy.deepcopy(cfg)))
        self.assertNotEqual(h1, config_hash(c2))
        self.assertTrue(canonical_json({"b": 1, "a": 2}).startswith('{"a":2'))

    def test_load_configs(self):
        root = Path(__file__).resolve().parents[2]
        for p in sorted((root / "configs").glob("*.json")):
            cfg = load_config(p)
            self.assertIn("name", cfg)

    def test_hardware_backend_detection(self):
        hw = detect_hardware()
        self.assertIn("cpu", hw)
        self.assertGreaterEqual(hw["cpu"]["logical_cores"], 1)
        self.assertTrue(hw["backends"]["numpy"]["available"])
        b = select_training_backend("numpy")
        self.assertEqual(b["backend"], "numpy")
        # auto must never fail: falls back to numpy when torch is missing
        auto = select_training_backend("auto")
        self.assertIn(auto["backend"], ("numpy", "torch"))
        self.assertIn("reason", auto)
        with self.assertRaises(ValueError):
            select_training_backend("bogus")

    def test_basic_gradients_against_finite_differences(self):
        rng = np.random.default_rng(0)
        a = T.tensor(rng.standard_normal((4, 3)), requires_grad=True)
        b = T.tensor(rng.standard_normal((3, 5)), requires_grad=True)
        w = T.tensor(rng.standard_normal((4, 5)), requires_grad=False)

        def loss_value():
            x = T.tanh(a @ b)
            return float(((x * w).sum() + (a ** 2).mean() + T.sqrt((x * x).sum() + 1.0)).data)

        x = T.tanh(a @ b)
        loss = (x * w).sum() + (a ** 2).mean() + T.sqrt((x * x).sum() + 1.0)
        loss.backward()
        eps = 1e-6
        for idx in [(0, 0), (2, 1), (3, 2)]:
            old = a.data[idx]
            a.data[idx] = old + eps; lp = loss_value()
            a.data[idx] = old - eps; lm = loss_value()
            a.data[idx] = old
            self.assertAlmostEqual(a.grad[idx], (lp - lm) / (2 * eps), places=5)

    def test_eikonal_gradient_fourier_and_hash(self):
        pts = np.array([[10., 20., 30.], [50., 25., 70.], [80., 10., 20.]])
        for cfg in [
            {"encoding": "fourier", "fourier": {"num_frequencies": 2}, "mlp": {"width": 8, "depth_hidden": 1, "activation": "silu"}, "seed": 1},
            {"encoding": "fourier_hash", "fourier": {"num_frequencies": 2},
             "hash": {"num_levels": 2, "base_resolution": 4, "max_resolution": 8, "features_per_level": 2, "table_size": 64},
             "mlp": {"width": 8, "depth_hidden": 1, "activation": "tanh"}, "seed": 2},
        ]:
            model = NeuralSdf(cfg, [0, 0, 0], [100, 50, 100])
            d, gp = model.forward(pts, need_grad=True)
            eik = ((T.sqrt((gp * gp).sum(axis=1)) - 1.0) ** 2).mean()
            eik.backward()
            # spatial derivative vs finite difference of eval_numpy
            for axis in range(3):
                pp = pts.copy(); pp[:, axis] += 1e-5
                pm = pts.copy(); pm[:, axis] -= 1e-5
                fd = (model.eval_numpy(pp) - model.eval_numpy(pm)) / 2e-5
                np.testing.assert_allclose(gp.data[:, axis], fd, atol=1e-4)
            self.assertLess(np.abs(model.eval_numpy(pts) - d.data).max(), 1e-12)
            params = model.parameters()
            def lv():
                d2, g2 = model.forward(pts, need_grad=True)
                return float(((T.sqrt((g2 * g2).sum(axis=1)) - 1.0) ** 2).mean().data)
            checked = 0
            for P in params:
                if P.grad is None:
                    continue
                flat = P.data.reshape(-1); gflat = P.grad.reshape(-1)
                k = int(np.argmax(np.abs(gflat)))
                if abs(gflat[k]) < 1e-7:
                    continue
                old = flat[k]
                flat[k] = old + 1e-5; lp = lv()
                flat[k] = old - 1e-5; lm = lv()
                flat[k] = old
                self.assertAlmostEqual(gflat[k], (lp - lm) / 2e-5, places=4)
                checked += 1
                if checked >= 3:
                    break
            self.assertGreaterEqual(checked, 1)

    def test_training_determinism_checkpoint_and_restore(self):
        train = _toy_samples(200, seed=1)
        val = _toy_samples(60, seed=2)
        cfg = {"encoding": "fourier", "fourier": {"num_frequencies": 2}, "mlp": {"width": 16, "depth_hidden": 1, "activation": "silu"}, "seed": 5}
        results = []
        for _ in range(2):
            model = NeuralSdf(cfg, [0, 0, 0], [100, 50, 100])
            tr = Trainer(model, LossConfig(lambda_sdf=1.0, lambda_eikonal=0.05, lambda_normal=0.0, distance_scale=20.0),
                         {"lr": 0.01, "lr_final_factor": 0.1, "schedule": "cosine", "grad_clip": 10.0}, seed=0)
            sampler = Sampler(train, strategy="uniform", seed=3)
            res = tr.train_steps(sampler, n_steps=25, total_steps=25, val_fn=sample_val_metric(model, val, max_points=50),
                                 eval_every=25, batch_size=32, log_every=0)
            results.append(res["best_metric"])
        self.assertAlmostEqual(results[0], results[1], places=12)
        # checkpoint save, mutate, reload and compare predictions
        with tempfile.TemporaryDirectory() as td:
            model = NeuralSdf(cfg, [0, 0, 0], [100, 50, 100])
            tr = Trainer(model, LossConfig(), {"lr": 0.01, "schedule": "constant"}, seed=0)
            sampler = Sampler(train, strategy="uniform", seed=3)
            tr.train_steps(sampler, n_steps=10, total_steps=10, batch_size=32, log_every=0)
            probs = np.array([[10., 20., 30.], [50., 25., 70.]])
            before = model.eval_numpy(probs)
            ckpt = tr.save_checkpoint(Path(td) / "c.pt.npz")
            # corrupt model then restore
            for p in model.parameters():
                p.data = p.data * 0.0 + 123.0
            tr2 = Trainer(model, LossConfig(), {"lr": 0.01, "schedule": "constant"}, seed=0)
            meta = tr2.load_checkpoint(ckpt)
            self.assertEqual(meta["step_index"], 10)
            np.testing.assert_allclose(model.eval_numpy(probs), before, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
