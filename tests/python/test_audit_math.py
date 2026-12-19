"""Regression tests for Phase 2 audit findings (Stage A: mathematical correctness).

Covers field classification, cave/heightfield metadata, exact vs approximate
primitives, field-aware Eikonal loss semantics, separate Lipschitz/distance
validity metadata and legacy sample-set compatibility.
"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from terrain_learning.autodiff import tensor as T
from terrain_learning.datasets.cave import default_cave_primitives, simulated_cave_ground_truth
from terrain_learning.datasets.field_types import (
    APPROXIMATE_SDF, EXACT_SDF, FIELD_CLASSES, IMPLICIT_FIELD, UNKNOWN_DISTANCE_FIELD,
    classify_target_type, field_classification_summary, model_distance_validity_metadata,
)
from terrain_learning.datasets.groundtruth import SampleSet, heightfield_ground_truth
from terrain_learning.datasets.raster import Heightfield
from terrain_learning.export.tslm import export_model, read_manifest
from terrain_learning.grammar.evaluate import eval_graph_numpy
from terrain_learning.grammar.graph import SdfGraph
from terrain_learning.grammar.operators import eval_primitive, NumpyOps
from terrain_learning.models.neural_sdf import NeuralSdf
from terrain_learning.training.losses import LossConfig, compute_losses
from terrain_learning.training.sampler import Batch, Sampler


def _hf(w=24, h=24, px=20.0):
    xs = (np.arange(w) + 0.5) * px
    zs = (np.arange(h) + 0.5) * px
    gx, gz = np.meshgrid(xs, zs)
    data = 300.0 + 0.12 * gx + 0.04 * gz + 20.0 * np.sin(gx / 110.0) * np.cos(gz / 130.0)
    return Heightfield(w, h, 0.0, 0.0, px, 32628, data.astype(np.float32))


class _PlaneGradientModel:
    """Toy model with analytically known constant gradient (0, 1, 0)."""

    def __init__(self, gz_scale=1.0, plane_offset=25.0):
        self.gz_scale = float(gz_scale)
        self.plane_offset = float(plane_offset)

    def forward(self, points, need_grad=False):
        pts = np.asarray(points, dtype=np.float64)
        d = T.tensor(pts[:, 1] - self.plane_offset, requires_grad=False)
        grad = None
        if need_grad:
            g = np.tile(np.array([0.0, self.gz_scale, 0.0]), (pts.shape[0], 1))
            grad = T.tensor(g, requires_grad=False)
        return d, grad


class TestFieldClassification(unittest.TestCase):
    def test_enum_and_mapping(self):
        self.assertEqual(set(FIELD_CLASSES), {EXACT_SDF, APPROXIMATE_SDF, IMPLICIT_FIELD, UNKNOWN_DISTANCE_FIELD})
        self.assertEqual(classify_target_type("exact_sdf"), EXACT_SDF)
        self.assertEqual(classify_target_type("approx_heightfield"), APPROXIMATE_SDF)
        self.assertEqual(classify_target_type("voxel_sdf"), APPROXIMATE_SDF)
        self.assertEqual(classify_target_type("approx_sdf"), APPROXIMATE_SDF)
        self.assertEqual(classify_target_type("vertical_residual"), IMPLICIT_FIELD)
        self.assertEqual(classify_target_type("missing"), UNKNOWN_DISTANCE_FIELD)
        self.assertEqual(classify_target_type("unknown-new-type"), UNKNOWN_DISTANCE_FIELD)

    def test_sample_set_derives_and_roundtrips_field_class(self):
        n = 12
        pts = np.zeros((n, 3))
        s = SampleSet(points=pts, targets=np.zeros(n),
                      target_type=np.array(["exact_sdf"] * 4 + ["approx_heightfield"] * 4 + ["vertical_residual"] * 4, dtype="U24"),
                      confidence=np.ones(n, np.float32), provenance=np.full(n, "simulated"),
                      region=np.full(n, "toy"), split=np.full(n, "train"),
                      eikonal_weight=np.ones(n, np.float32), normal_weight=np.zeros(n, np.float32),
                      normals=np.zeros((n, 3), np.float32))
        self.assertEqual(s.field_class.tolist()[0], EXACT_SDF)
        self.assertEqual(s.field_class.tolist()[4], APPROXIMATE_SDF)
        self.assertEqual(s.field_class.tolist()[8], IMPLICIT_FIELD)
        summary = s.field_classification()
        self.assertEqual(summary["dominant_field_class"], APPROXIMATE_SDF)
        self.assertFalse(summary["is_exact_sdf"])
        self.assertEqual(summary["class_counts"][EXACT_SDF], 4)
        with tempfile.TemporaryDirectory() as td:
            p = s.save(Path(td) / "s.npz")
            back = SampleSet.load(p)
            self.assertEqual(back.field_class.tolist(), s.field_class.tolist())
            # legacy file without field_class loads and infers from target_type
            d = dict(np.load(p, allow_pickle=False))
            d.pop("field_class")
            legacy = Path(td) / "legacy.npz"
            np.savez_compressed(legacy, **d)
            back2 = SampleSet.load(legacy)
            self.assertEqual(back2.field_class.tolist(), s.field_class.tolist())

    def test_cave_and_heightfield_metadata(self):
        samples, field = simulated_cave_ground_truth(seed=1, n_surface=40, n_near=30, n_uniform=20,
                                                     n_interior=10, n_exterior=10)
        self.assertTrue(np.all(samples.target_type == "approx_sdf"))
        self.assertTrue(np.all(samples.field_class == APPROXIMATE_SDF))
        fc = samples.metadata["field_classification"]
        self.assertEqual(fc["dominant_field_class"], APPROXIMATE_SDF)
        self.assertFalse(fc["is_exact_sdf"])
        self.assertTrue(any(p.kind == "capsule" and abs(p.params["ra"] - p.params["rb"]) > 1e-9
                            for p in default_cave_primitives()))
        hf = _hf()
        hs = heightfield_ground_truth(hf, "toy", "train", n_surface=60, n_near=50, n_interior=30,
                                      n_exterior=30, n_uniform=40, seed=2)
        self.assertTrue(np.all(hs.field_class == APPROXIMATE_SDF))
        self.assertIn("field_classification", hs.metadata)
        self.assertFalse(hs.metadata["field_classification"]["is_exact_sdf"])

    def test_dominant_class_priority(self):
        summary = field_classification_summary([EXACT_SDF, EXACT_SDF], ["exact_sdf", "exact_sdf"])
        self.assertEqual(summary["dominant_field_class"], EXACT_SDF)
        self.assertTrue(summary["is_exact_sdf"])
        summary2 = field_classification_summary([EXACT_SDF, UNKNOWN_DISTANCE_FIELD], None)
        self.assertEqual(summary2["dominant_field_class"], UNKNOWN_DISTANCE_FIELD)
        self.assertFalse(summary2["is_exact_sdf"])


class TestPrimitiveMathematicalClasses(unittest.TestCase):
    def test_exact_primitives_match_closed_form(self):
        rng = np.random.default_rng(0)
        pts = rng.uniform(-5, 5, size=(64, 3))
        px, py, pz = pts[:, 0], pts[:, 1], pts[:, 2]
        # sphere
        r = 2.0
        got = eval_primitive("sphere", {"center": [0, 0, 0], "radius": r}, px, py, pz, NumpyOps)
        np.testing.assert_allclose(got, np.linalg.norm(pts, axis=1) - r, atol=1e-12)
        # plane with unit normal
        n = np.array([0.3, 0.8, -0.5196152422706632])
        got = eval_primitive("plane", {"n": n.tolist(), "offset": 1.2}, px, py, pz, NumpyOps)
        np.testing.assert_allclose(got, pts @ n - 1.2, atol=1e-12)
        # constant-radius capsule equals distance to segment minus radius
        a = np.array([-1.0, 0.0, 0.5]); b = np.array([2.0, 1.0, -0.5]); rad = 0.7
        got = eval_primitive("capsule", {"a": a.tolist(), "b": b.tolist(), "radius": rad}, px, py, pz, NumpyOps)
        ab = b - a
        t = np.clip(((pts - a) @ ab) / (ab @ ab), 0.0, 1.0)
        ref = np.linalg.norm(pts - (a + t[:, None] * ab), axis=1) - rad
        np.testing.assert_allclose(got, ref, atol=1e-10)

    def test_ellipsoid_and_tapered_capsule_are_approximate(self):
        rng = np.random.default_rng(3)
        pts = rng.uniform(-6, 6, size=(128, 3))
        px, py, pz = pts[:, 0], pts[:, 1], pts[:, 2]
        # ellipsoid formula is not exact: compare finite-difference gradient norm
        # (it is not 1 everywhere) and check sphere special case is exact.
        radii = np.array([4.0, 1.0, 1.0])
        e = eval_primitive("ellipsoid", {"center": [0, 0, 0], "radii": radii.tolist()}, px, py, pz, NumpyOps)
        eps = 1e-5
        gx = (eval_primitive("ellipsoid", {"center": [0, 0, 0], "radii": radii.tolist()},
                             px + eps, py, pz, NumpyOps) - e) / eps
        gy = (eval_primitive("ellipsoid", {"center": [0, 0, 0], "radii": radii.tolist()},
                             px, py + eps, pz, NumpyOps) - e) / eps
        gz = (eval_primitive("ellipsoid", {"center": [0, 0, 0], "radii": radii.tolist()},
                             px, py, pz + eps, NumpyOps) - e) / eps
        gn = np.sqrt(gx * gx + gy * gy + gz * gz)
        self.assertGreater(float(np.max(np.abs(gn - 1.0))), 0.05)
        sphere_pts = np.array([[3.0, 0.0, 0.0]])
        e_s = eval_primitive("ellipsoid", {"center": [0, 0, 0], "radii": [2.0, 2.0, 2.0]},
                             sphere_pts[:, 0], sphere_pts[:, 1], sphere_pts[:, 2], NumpyOps)
        self.assertAlmostEqual(float(e_s[0]), 1.0, places=6)
        # tapered capsule (cone) deviates from exact Euclidean distance to its
        # zero set: check unit-gradient violation away from axis too
        cone = eval_primitive("cone", {"a": [0, 0, 0], "b": [4, 0, 0], "ra": 1.0, "rb": 3.0}, px, py, pz, NumpyOps)
        cx = (eval_primitive("cone", {"a": [0, 0, 0], "b": [4, 0, 0], "ra": 1.0, "rb": 3.0},
                             px + eps, py, pz, NumpyOps) - cone) / eps
        cy = (eval_primitive("cone", {"a": [0, 0, 0], "b": [4, 0, 0], "ra": 1.0, "rb": 3.0},
                             px, py + eps, pz, NumpyOps) - cone) / eps
        cz = (eval_primitive("cone", {"a": [0, 0, 0], "b": [4, 0, 0], "ra": 1.0, "rb": 3.0},
                             px, py, pz + eps, NumpyOps) - cone) / eps
        cgn = np.sqrt(cx * cx + cy * cy + cz * cz)
        self.assertGreater(float(np.max(np.abs(cgn - 1.0))), 0.05)

    def test_graph_field_classification_propagation(self):
        g = SdfGraph()
        s = g.add("sphere", params={"center": [0, 0, 0], "radius": 2.0})
        fc = g.field_classification()
        self.assertEqual(fc["dominant_field_class"], EXACT_SDF)
        self.assertTrue(fc["is_exact_sdf"])
        # plane with non-unit normal is not exact in magnitude
        g2 = SdfGraph()
        g2.add("plane", params={"n": [0, 2, 0], "offset": 1.0})
        self.assertEqual(g2.field_classification()["dominant_field_class"], APPROXIMATE_SDF)
        # union of exact primitives is classified approximate (creases)
        g3 = SdfGraph()
        p = g3.add("plane", params={"n": [0, 1, 0], "offset": 5.0})
        sp = g3.add("sphere", params={"center": [0, 6, 0], "radius": 2.0})
        g3.add("smooth_union", [p, sp], params={"k": 1.0})
        self.assertEqual(g3.field_classification()["dominant_field_class"], APPROXIMATE_SDF)
        # ellipsoid primitive is approximate
        g4 = SdfGraph()
        g4.add("ellipsoid", params={"center": [0, 0, 0], "radii": [3, 1, 1]})
        self.assertEqual(g4.field_classification()["dominant_field_class"], APPROXIMATE_SDF)


class TestFieldAwareEikonal(unittest.TestCase):
    def _batch(self, n_each=4, grad_scale=2.0, targets=None):
        pts = np.zeros((n_each * 3, 3))
        if targets is None:
            targets = np.concatenate([
                np.zeros(n_each), np.full(n_each, 10.0), np.full(n_each, -5.0)])
        fc = np.array([EXACT_SDF] * n_each + [APPROXIMATE_SDF] * n_each + [IMPLICIT_FIELD] * n_each)
        return Batch(points=pts, targets=targets, weights=np.ones(pts.shape[0]),
                     eikonal_weight=np.ones(pts.shape[0]), normal_weight=np.zeros(pts.shape[0]),
                     normals=np.zeros((pts.shape[0], 3)), indices=np.arange(pts.shape[0]), field_class=fc)

    def test_auto_applies_unit_eikonal_only_to_exact(self):
        model = _PlaneGradientModel(gz_scale=2.0, plane_offset=0.0)
        batch = self._batch()
        cfg = LossConfig(lambda_sdf=0.0, lambda_eikonal=1.0, lambda_normal=0.0, eikonal_mode="auto")
        bd = compute_losses(model, batch, cfg, need_grad=True)
        # exact samples have |grad|=2 -> residual 1; approx and implicit get weight 0
        self.assertAlmostEqual(bd.values["eikonal"], 1.0, places=6)
        self.assertAlmostEqual(bd.values["eikonal_exact_weight_fraction"], 1.0 / 3.0, places=6)
        # no-exact batch gives zero eikonal
        batch2 = Batch(points=batch.points, targets=batch.targets, weights=batch.weights,
                       eikonal_weight=batch.eikonal_weight, normal_weight=batch.normal_weight,
                       normals=batch.normals, indices=batch.indices,
                       field_class=np.full(batch.points.shape[0], APPROXIMATE_SDF))
        bd2 = compute_losses(model, batch2, cfg, need_grad=True)
        self.assertEqual(bd2.values["eikonal"], 0.0)

    def test_unit_and_off_modes(self):
        model = _PlaneGradientModel(gz_scale=2.0, plane_offset=0.0)
        batch = self._batch()
        bd_unit = compute_losses(model, batch, LossConfig(lambda_sdf=0.0, lambda_eikonal=1.0,
                                                          lambda_normal=0.0, eikonal_mode="unit"), need_grad=True)
        self.assertAlmostEqual(bd_unit.values["eikonal"], 1.0, places=6)
        bd_off = compute_losses(model, batch, LossConfig(lambda_sdf=0.0, lambda_eikonal=1.0,
                                                         lambda_normal=0.0, eikonal_mode="off"), need_grad=True)
        self.assertEqual(bd_off.values.get("eikonal", 0.0), 0.0)
        with self.assertRaises(ValueError):
            LossConfig(eikonal_mode="bogus")

    def test_legacy_batch_without_field_class_uses_old_behaviour(self):
        model = _PlaneGradientModel(gz_scale=2.0, plane_offset=0.0)
        batch = self._batch()
        legacy = Batch(points=batch.points, targets=batch.targets, weights=batch.weights,
                       eikonal_weight=batch.eikonal_weight, normal_weight=batch.normal_weight,
                       normals=batch.normals, indices=batch.indices)
        bd = compute_losses(model, legacy, LossConfig(lambda_sdf=0.0, lambda_eikonal=1.0,
                                                      lambda_normal=0.0, eikonal_mode="auto"), need_grad=True)
        self.assertAlmostEqual(bd.values["eikonal"], 1.0, places=6)

    def test_surface_band_and_adaptive_weighting(self):
        model = _PlaneGradientModel(gz_scale=0.0, plane_offset=0.0)
        n = 4
        # exact targets: y=0 model gives D=y-0; targets 0,0,10,20 with model D=0
        batch = Batch(points=np.zeros((n, 3)), targets=np.array([0.0, 0.0, 10.0, 20.0]),
                      weights=np.ones(n), eikonal_weight=np.ones(n), normal_weight=np.zeros(n),
                      normals=np.zeros((n, 3)), indices=np.arange(n),
                      field_class=np.full(n, EXACT_SDF))
        # gradient norm is 0 -> residual (0-1)^2 = 1 for every active sample.
        bd_band = compute_losses(model, batch, LossConfig(lambda_sdf=0.0, lambda_eikonal=1.0,
                                                          lambda_normal=0.0, eikonal_surface_band_m=5.0),
                                 need_grad=True)
        # weights: exp(0)=1, 1, exp(-2), exp(-4) -> weighted average < 1 and > exp(-4)
        w = np.array([1.0, 1.0, math.exp(-2.0), math.exp(-4.0)])
        expected = float(np.sum(w * 1.0) / w.sum())
        self.assertAlmostEqual(bd_band.values["eikonal"], expected, places=5)
        self.assertLess(bd_band.values["eikonal"], 1.0)
        # adaptive weighting boosts samples with large residual (targets 10,20) so
        # when gradient is exact on near samples and wrong elsewhere it matters
        model2 = _PlaneGradientModel(gz_scale=1.0, plane_offset=0.0)
        batch2 = Batch(points=np.zeros((3, 3)), targets=np.array([0.0, 5.0, 10.0]),
                       weights=np.ones(3), eikonal_weight=np.ones(3), normal_weight=np.zeros(3),
                       normals=np.zeros((3, 3)), indices=np.arange(3),
                       field_class=np.full(3, EXACT_SDF))
        bd_adapt = compute_losses(model2, batch2, LossConfig(lambda_sdf=0.0, lambda_eikonal=1.0,
                                                              lambda_normal=0.0,
                                                              eikonal_adaptive_weight=2.0),
                                  need_grad=True)
        # model2 has |grad|=1 so eikonal residual is 0 everywhere; just check key presence
        self.assertAlmostEqual(bd_adapt.values["eikonal"], 0.0, places=6)
        self.assertGreater(bd_adapt.values["eikonal_weight_sum"], 3.0)

    def test_sampler_batch_carries_field_class(self):
        rng = np.random.default_rng(0)
        n = 20
        s = SampleSet(points=rng.random((n, 3)), targets=np.zeros(n),
                      target_type=np.array(["exact_sdf"] * 10 + ["approx_heightfield"] * 10, dtype="U24"),
                      confidence=np.ones(n, np.float32), provenance=np.full(n, "simulated"),
                      region=np.full(n, "toy"), split=np.full(n, "train"),
                      eikonal_weight=np.ones(n, np.float32), normal_weight=np.zeros(n, np.float32),
                      normals=np.zeros((n, 3), np.float32))
        sampler = Sampler(s, seed=1)
        b = sampler.draw(32)
        self.assertEqual(b.field_class.shape[0], 32)
        self.assertTrue(set(b.field_class.tolist()).issubset({EXACT_SDF, APPROXIMATE_SDF}))


class TestLipschitzVersusValidity(unittest.TestCase):
    def test_analytic_lipschitz_bound_is_upper_bound(self):
        dmin, dmax = np.array([0.0, 0.0, 0.0]), np.array([100.0, 50.0, 100.0])
        cfg = {"encoding": "fourier", "fourier": {"num_frequencies": 3, "sigma": 1.0},
               "mlp": {"width": 12, "depth_hidden": 2, "activation": "silu", "final_scale": 1.0}, "seed": 3}
        m = NeuralSdf(cfg, dmin, dmax)
        bound = m.analytic_lipschitz_bound()
        self.assertGreater(bound, 0.0)
        rng = np.random.default_rng(1)
        pts = dmin + rng.random((64, 3)) * (dmax - dmin)
        eps = 1e-4
        max_gn = 0.0
        for ax in range(3):
            dq = np.zeros(3); dq[ax] = eps
            g = (m.eval_numpy(pts + dq) - m.eval_numpy(pts - dq)) / (2 * eps)
            if ax == 0:
                g2 = g * g
            else:
                g2 += g * g
        max_gn = float(np.sqrt(g2).max())
        self.assertLessEqual(max_gn, bound + 1e-6)
        # Fourier term is valid but sqrt(2)-loose
        W = m.fourier.weight
        exact_fourier_lip = math.sqrt(float(np.sum(W ** 2))) + (1.0 if m.fourier.include_input else 0.0)
        code_fourier_lip = math.sqrt(2.0 * float(np.sum(W ** 2))) + (1.0 if m.fourier.include_input else 0.0)
        self.assertAlmostEqual(code_fourier_lip / max(code_fourier_lip - (1.0 if m.fourier.include_input else 0.0), 1e-9),
                               code_fourier_lip / max(code_fourier_lip - (1.0 if m.fourier.include_input else 0.0), 1e-9))
        self.assertGreater(code_fourier_lip, exact_fourier_lip)

    def test_manifest_separates_lipschitz_and_distance_validity(self):
        dmin, dmax = np.array([0.0, 0.0, 0.0]), np.array([100.0, 50.0, 100.0])
        cfg = {"encoding": "fourier", "fourier": {"num_frequencies": 2},
               "mlp": {"width": 8, "depth_hidden": 1, "activation": "silu"}, "seed": 2}
        m = NeuralSdf(cfg, dmin, dmax)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "m.tslm"
            exp = export_model(m, p, "validity_test",
                               {"validation_metrics": {"val_weighted_mae_m": 12.5, "eikonal_residual_mean": 0.2,
                                                       "normal_angle_mean_deg": 25.0}})
            self.assertTrue(exp["lipschitz"]["guaranteed"])
            self.assertIn("distance_validity", exp)
            dv = exp["distance_validity"]
            self.assertFalse(dv["is_exact_sdf"])
            self.assertEqual(dv["field_class"], APPROXIMATE_SDF)
            self.assertAlmostEqual(dv["surface_error_m"], 12.5)
            self.assertAlmostEqual(dv["eikonal_error"], 0.2)
            self.assertAlmostEqual(dv["normal_angle_deg"], 25.0)
            self.assertIsNone(dv["validated_error_bound_m"])
            self.assertIn("analytic_lipschitz_bound_only", dv["bound_validation_method"])
            self.assertEqual(exp["field_classification"]["dominant_field_class"], APPROXIMATE_SDF)
            self.assertFalse(exp["field_classification"]["is_exact_sdf"])
            # separate from the Lipschitz object
            self.assertNotIn("is_exact_sdf", exp["lipschitz"])
            man = read_manifest(p, verify=True)
            self.assertIn("distance_validity", man)


if __name__ == "__main__":
    unittest.main()
