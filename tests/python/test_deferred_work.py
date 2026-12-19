"""Regression tests for the formerly deferred work: calibrated Eikonal mode,
built-in evolution objectives (uncertainty/GPU/LoD/cross-region), cross-region
training augmentation, compact TSLO v2 shared representations, and C++ runtime
spatial LoD / octree evaluation (via Python-side format checks)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from terrain_learning.config import ProjectPaths
from terrain_learning.datasets.groundtruth import SampleSet
from terrain_learning.evaluation.objectives import (
    measure_cross_region_generalisation, measure_gpu_inference_cost, measure_lod_transition_error,
)
from terrain_learning.evolution.engine import EvolutionEngine
from terrain_learning.evolution.genome import Genome
from terrain_learning.export.tslm import eval_tslm, export_model, read_tslm_raw
from terrain_learning.grammar.graph import SdfGraph
from terrain_learning.lod.octree import FLAG_SHARED, NeuralOctree, OctreeNode
from terrain_learning.models.neural_sdf import NeuralSdf
from terrain_learning.models.symbolic import SymbolicModel
from terrain_learning.training.losses import LossConfig, compute_losses
from terrain_learning.training.sampler import Batch
from terrain_learning.training.uncertainty import calibrated_ensemble_uncertainty

REAL_DATA = (ProjectPaths().cache_dir / "processed" / "madeira_central.tslh").exists()
CROSS_CACHE = (ProjectPaths().cache_dir / "samples" / "madeira_west_eval_whole.npz").exists()
TOOL = Path(__file__).resolve().parents[2] / "bin" / "tsl-run"


class _PlaneGradModel:
    """Toy model with configurable constant gradient magnitude along y."""

    def __init__(self, gy=2.0):
        self.gy = float(gy)

    def forward(self, points, need_grad=False):
        from terrain_learning.autodiff import tensor as T
        pts = np.asarray(points, dtype=np.float64)
        d = T.tensor(pts[:, 1] - 25.0, requires_grad=False)
        grad = None
        if need_grad:
            grad = T.tensor(np.tile([0.0, self.gy, 0.0], (pts.shape[0], 1)), requires_grad=False)
        return d, grad


class TestCalibratedEikonal(unittest.TestCase):
    def _batch(self, n=4):
        return Batch(points=np.zeros((n, 3)), targets=np.zeros(n), weights=np.ones(n),
                     eikonal_weight=np.ones(n), normal_weight=np.zeros(n), normals=np.zeros((n, 3)),
                     indices=np.arange(n), field_class=np.full(n, "APPROXIMATE_SDF"))

    def test_calibrated_mode_uses_configured_target_grad_norm(self):
        model = _PlaneGradModel(gy=2.0)
        batch = self._batch()
        cfg_match = LossConfig(lambda_sdf=0.0, lambda_eikonal=1.0, lambda_normal=0.0,
                               eikonal_mode="calibrated", lambda_eikonal_approx=1.0,
                               eikonal_approx_target_gamma=2.0)
        bd = compute_losses(model, batch, cfg_match, need_grad=True)
        self.assertAlmostEqual(bd.values["eikonal"], 0.0, places=5)
        cfg_wrong = LossConfig(lambda_sdf=0.0, lambda_eikonal=1.0, lambda_normal=0.0,
                               eikonal_mode="calibrated", lambda_eikonal_approx=1.0,
                               eikonal_approx_target_gamma=1.0)
        bd2 = compute_losses(model, batch, cfg_wrong, need_grad=True)
        self.assertAlmostEqual(bd2.values["eikonal"], 1.0, places=5)
        # implicit samples still get zero weight
        batch_imp = Batch(points=batch.points, targets=batch.targets, weights=batch.weights,
                          eikonal_weight=batch.eikonal_weight, normal_weight=batch.normal_weight,
                          normals=batch.normals, indices=batch.indices,
                          field_class=np.full(4, "IMPLICIT_FIELD"))
        bd3 = compute_losses(model, batch_imp, cfg_match, need_grad=True)
        self.assertEqual(bd3.values.get("eikonal", 0.0), 0.0)
        # approximate weight zero disables the term even in calibrated mode
        cfg_zero = LossConfig(lambda_sdf=0.0, lambda_eikonal=1.0, lambda_normal=0.0,
                              eikonal_mode="calibrated", lambda_eikonal_approx=0.0,
                              eikonal_approx_target_gamma=2.0)
        bd4 = compute_losses(model, batch, cfg_zero, need_grad=True)
        self.assertEqual(bd4.values.get("eikonal", 0.0), 0.0)
        with self.assertRaises(ValueError):
            LossConfig(eikonal_mode="not-a-mode")


class TestCalibratedUncertainty(unittest.TestCase):
    def _model(self):
        dmin, dmax = np.array([0.0, 0.0, 0.0]), np.array([100.0, 60.0, 100.0])
        cfg = {"encoding": "fourier", "fourier": {"num_frequencies": 2},
               "mlp": {"width": 8, "depth_hidden": 1, "activation": "silu"}, "seed": 4}
        return NeuralSdf(cfg, dmin, dmax), dmin, dmax

    def test_neural_and_symbolic_ensemble_calibration(self):
        m, dmin, dmax = self._model()
        rng = np.random.default_rng(0)
        pts = dmin + rng.random((64, 3)) * (dmax - dmin)
        residual = rng.uniform(0.1, 2.0, 64)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "n.tslm"
            export_model(m, p, "unc_neural")
            res = calibrated_ensemble_uncertainty(str(p), pts, residual, k=2, target_coverage=0.9, seed=1)
            self.assertGreater(res["uncertainty_m"], 0.0)
            self.assertTrue(np.isfinite(res["calibration_scale"]))
            self.assertEqual(res["ensemble_members"], 3)
            self.assertEqual(res["calibration_points"], 64)
            self.assertAlmostEqual(res["calibration_scale"],
                                   res["residual_quantile_m"] / max(res["raw_std_quantile_m"], 1e-12), places=6)
            self.assertIn("not a guaranteed bound", res["method"])
            # symbolic-only model perturbation path
            g = SdfGraph()
            a = g.add("plane", params={"n": [0, 1, 0], "offset": 25.0})
            b = g.add("sphere", params={"center": [50, 35, 50], "radius": 10.0})
            g.add("smooth_union", [a, b], params={"k": 2.0})
            sm = SymbolicModel(g, dmin, dmax)
            p2 = Path(td) / "s.tslm"
            export_model(sm, p2, "unc_symbolic")
            res2 = calibrated_ensemble_uncertainty(str(p2), pts, residual, k=2, seed=2)
            self.assertGreater(res2["uncertainty_m"], 0.0)
            self.assertFalse(res2["used_weight_blocks"])
            with self.assertRaises(ValueError):
                calibrated_ensemble_uncertainty(str(p), pts, residual[:5])


class TestBuiltinObjectiveMeasurements(unittest.TestCase):
    def _samples(self, n=120, seed=1):
        dmin, dmax = np.array([0.0, 0.0, 0.0]), np.array([100.0, 60.0, 100.0])
        rng = np.random.default_rng(seed)
        p = dmin + rng.random((n, 3)) * (dmax - dmin)
        h = 20.0 + 0.1 * p[:, 0]
        return SampleSet(points=p, targets=p[:, 1] - h, target_type=np.full(n, "approx_heightfield"),
                         confidence=np.ones(n, np.float32), provenance=np.full(n, "simulated"),
                         region=np.full(n, "toy"), split=np.full(n, "train"),
                         eikonal_weight=np.ones(n, np.float32), normal_weight=np.ones(n, np.float32),
                         normals=np.tile([0.0, 1.0, 0.0], (n, 1)).astype(np.float32),
                         metadata={"domain_min": dmin.tolist(), "domain_max": dmax.tolist()})

    def test_gpu_cost_measurement_and_fallback(self):
        if not TOOL.exists():
            self.skipTest("native tsl-run binary not built")
        dmin, dmax = np.array([0.0, 0.0, 0.0]), np.array([100.0, 60.0, 100.0])
        m = NeuralSdf({"encoding": "fourier", "fourier": {"num_frequencies": 1},
                       "mlp": {"width": 8, "depth_hidden": 1, "activation": "silu"}, "seed": 1}, dmin, dmax)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "m.tslm"
            export_model(m, p, "gpu_obj")
            res = measure_gpu_inference_cost(p, points=128, repeats=1)
            self.assertGreater(res["gpu_inference_cost"], 0.0)
            self.assertTrue(np.isfinite(res["gpu_inference_cost"]))
            self.assertIn(res["backend"], ("vulkan_neural_component", "cpu_fallback"))
            self.assertIn("note", res)

    def test_lod_transition_proxy(self):
        samples = self._samples(96, 2)
        teacher = NeuralSdf({"encoding": "fourier", "fourier": {"num_frequencies": 2},
                             "mlp": {"width": 8, "depth_hidden": 1, "activation": "silu"}, "seed": 2},
                            [0.0, 0.0, 0.0], [100.0, 60.0, 100.0])
        res = measure_lod_transition_error(teacher, samples, samples,
                                           config={"steps": 3, "batch_size": 32, "probe_points": 16, "seed": 1})
        self.assertGreaterEqual(res["lod_transition_error"], 0.0)
        self.assertTrue(np.isfinite(res["lod_transition_error"]))
        self.assertEqual(res["student_steps"], 3)
        self.assertIn("proxy", res["note"])

    def test_cross_region_generalisation_measurement(self):
        if not CROSS_CACHE:
            self.skipTest("madeira_west evaluation samples not cached")
        m = NeuralSdf({"encoding": "fourier", "fourier": {"num_frequencies": 1},
                       "mlp": {"width": 8, "depth_hidden": 1, "activation": "silu"}, "seed": 3},
                      [0.0, 0.0, 0.0], [100.0, 60.0, 100.0])
        res = measure_cross_region_generalisation(m, "madeira_west", max_points=50)
        self.assertEqual(res["region"], "madeira_west")
        self.assertEqual(res["max_points"], 50)
        self.assertTrue(np.isfinite(res["cross_region_generalisation"]))
        self.assertGreaterEqual(res["cross_region_generalisation"], 0.0)
        self.assertIn("zero-shot", res["note"])


class TestEvolutionBuiltinObjectives(unittest.TestCase):
    def test_builtin_objectives_and_cross_region_training(self):
        if not REAL_DATA:
            self.skipTest("real Madeira region data not prepared")
        with tempfile.TemporaryDirectory() as td:
            cfg = {
                "name": "deferred_obj", "seed": 3, "population_size": 2, "generations": 1,
                "ensemble_size": 2,
                "graph_fit_steps": 3, "graph_fit_points": 60, "topology_dims": [6, 3, 6],
                "eval_samples": 80, "inference_timing_repeats": 1,
                "objectives": ["val_mae_m", "uncertainty", "lod_transition_error",
                               "cross_region_generalisation", "gpu_inference_cost"],
                "uncertainty_ensemble_members": 1, "uncertainty_calibration_points": 64,
                "lod_objective_config": {"steps": 2, "batch_size": 16, "probe_points": 12},
                "cross_region_samples": 40, "gpu_objective_points": 64, "gpu_objective_repeats": 1,
                "train_regions": ["madeira_central", "madeira_west"],
            }
            eng = EvolutionEngine(cfg, run_dir=Path(td) / "run")
            res = eng.run()
            self.assertIn("max_accuracy", res["champions"])
            entries = list(eng.archive.entries.values())
            entry = next((e for e in entries if (e.metrics.get("uncertainty_calibration") or {}).get("trained_ensemble")), entries[0])
            m = entry.metrics
            self.assertIn("uncertainty_m", m)
            self.assertIn("uncertainty_calibration", m)
            self.assertIn("lod_transition_error", m)
            self.assertIn("cross_region_generalisation", m)
            self.assertIn("gpu_inference_cost", m)
            self.assertEqual(m.get("alignment", {}).get("mode"), "translate")
            for name in ("uncertainty", "lod_transition_error", "cross_region_generalisation", "gpu_inference_cost"):
                self.assertIn(name, m["objectives"])
                self.assertTrue(np.isfinite(m["objectives"][name]), (name, m["objectives"].get(name)))
            self.assertEqual(len(m["objective_vector"]), 5)
            # at least the hybrid candidate trained an extra ensemble member and used trained-ensemble calibration
            any_trained = any((e.metrics.get("uncertainty_calibration") or {}).get("trained_ensemble")
                              for e in entries)
            self.assertTrue(any_trained, "trained ensemble uncertainty path not exercised")
            self.assertEqual(eng._train_regions, ["madeira_central", "madeira_west"])
            self.assertGreater(len(eng._train.points), 5000, "cross-region training samples concatenated")


class TestRegionFrameAlignment(unittest.TestCase):
    def test_translate_and_uniform_scale_alignment(self):
        from terrain_learning.datasets.groundtruth import align_samples_domains, translate_samples
        n = 10
        rng = np.random.default_rng(0)
        pts = np.array([rng.uniform([0, 0, 0], [100, 60, 100]) for _ in range(n)])
        s = SampleSet(points=pts, targets=rng.normal(size=n), target_type=np.full(n, "approx_heightfield"),
                      confidence=np.ones(n, np.float32), provenance=np.full(n, "simulated"),
                      region=np.full(n, "src"), split=np.full(n, "train"),
                      eikonal_weight=np.ones(n, np.float32), normal_weight=np.ones(n, np.float32),
                      normals=np.tile([0.0, 1.0, 0.0], (n, 1)).astype(np.float32),
                      metadata={"domain_min": [0.0, 0.0, 0.0], "domain_max": [100.0, 60.0, 100.0]})
        out, info = align_samples_domains(s, [0.0, 0.0, 0.0], [100.0, 40.0, 100.0], mode="translate")
        np.testing.assert_allclose(out.points, pts + np.array([0.0, -10.0, 0.0]))
        np.testing.assert_allclose(out.targets, s.targets)
        np.testing.assert_allclose(out.metadata["domain_min"], [-0.0, -10.0, 0.0])
        np.testing.assert_allclose(out.metadata["domain_max"], [100.0, 50.0, 100.0])
        self.assertEqual(info["mode"], "translate")
        # rigid translate helper preserves targets and normals
        t, ti = translate_samples(s, [1.0, 2.0, 3.0])
        np.testing.assert_allclose(t.points, pts + np.array([1.0, 2.0, 3.0]))
        np.testing.assert_allclose(t.targets, s.targets)
        self.assertEqual(ti["translation"], [1.0, 2.0, 3.0])
        # uniform scale scales targets and points consistently
        us, ui = align_samples_domains(s, [0.0, 0.0, 0.0], [200.0, 120.0, 200.0], mode="uniform_scale")
        self.assertAlmostEqual(ui["scale"], 2.0)
        np.testing.assert_allclose(us.targets, s.targets * 2.0)
        np.testing.assert_allclose(us.points, (pts - np.array([50, 30, 50])) * 2.0 + np.array([100, 60, 100]))
        none_s, ni = align_samples_domains(s, [0.0, 0.0, 0.0], [10.0, 10.0, 10.0], mode="none")
        np.testing.assert_allclose(none_s.points, pts)
        self.assertEqual(ni["mode"], "none")
        with self.assertRaises(ValueError):
            align_samples_domains(s, [0, 0, 0], [1, 1, 1], mode="bogus")


class TestCompactTslo(unittest.TestCase):
    def _build(self):
        def field(p):
            p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
            cell = np.floor(p / 2.0)
            centers = cell * 2.0 + 1.0
            return np.linalg.norm(p - centers, axis=1) - 0.35
        t = NeuralOctree()
        root = OctreeNode(mn=np.zeros(3), size=4.0,
                          corners=field(np.array([[((c >> 2) & 1) * 4.0, ((c >> 1) & 1) * 4.0, (c & 1) * 4.0] for c in range(8)])),
                          children=[-1] * 8)
        t.nodes = [root]
        for c in range(8):
            mn = np.array([((c >> 2) & 1) * 2.0, ((c >> 1) & 1) * 2.0, (c & 1) * 2.0])
            pts = np.array([[mn[0] + ((k >> 2) & 1) * 2.0, mn[1] + ((k >> 1) & 1) * 2.0, mn[2] + (k & 1) * 2.0] for k in range(8)])
            t.nodes.append(OctreeNode(mn=mn, size=2.0, corners=field(pts), parent=0))
            root.children[c] = len(t.nodes) - 1
        t.domain_min = np.zeros(3)
        t.domain_max = np.full(3, 4.0)
        st = t.deduplicate(field, descriptor_mode="corner")
        return t, field, st

    def test_compact_roundtrip_eval_and_size(self):
        t, field, st = self._build()
        self.assertEqual(st["merged"], 7)
        pts = np.array([[0.5, 0.5, 0.5], [1.0, 1.0, 1.0], [3.2, 1.4, 2.7], [2.4, 3.1, 1.8], [10.0, 10.0, 10.0]])
        vals = t.eval_trilinear(pts)
        self.assertFalse(np.isfinite(vals[-1]), "outside domain returns NaN")
        # sampled points inside the leaf cells are trilinearly interpolated
        self.assertTrue(np.all(np.isfinite(vals[:-1])))
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "v1.tslo"
            p2 = Path(td) / "v2.tslo"
            t.save(p1, compact=False)
            t.save(p2, compact=True)
            self.assertLess(p2.stat().st_size, p1.stat().st_size)
            raw = p2.read_bytes()
            self.assertEqual(int.from_bytes(raw[4:8], "little"), 2)
            back = NeuralOctree.from_bytes(raw)
            self.assertEqual(len(back.nodes), len(t.nodes))
            self.assertEqual(sum(1 for n in back.nodes if n.is_leaf() and (n.flags & FLAG_SHARED)), 7)
            np.testing.assert_allclose(back.eval_trilinear(pts[:4]), vals[:4], atol=1e-6)
            # reconstructed corners agree with the original within tolerance
            for a, b in zip(t.nodes, back.nodes):
                np.testing.assert_allclose(a.corners, b.corners, atol=1e-4)
            # checksum corruption rejected
            bad = bytearray(raw)
            bad[60] ^= 0xFF
            with self.assertRaises(ValueError):
                NeuralOctree.from_bytes(bytes(bad))
        # compact works without dedup too (all nodes unique reps)
        t2, field2, _ = self._build()
        for n in t2.nodes:
            n.flags &= ~FLAG_SHARED
            n.rep_ref = 0
        t2.dedup_stats = {}
        raw2 = t2.to_bytes(compact=True)
        back2 = NeuralOctree.from_bytes(raw2)
        self.assertEqual(len(back2.nodes), len(t2.nodes))
        np.testing.assert_allclose(back2.eval_trilinear(pts[:4]), vals[:4], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
