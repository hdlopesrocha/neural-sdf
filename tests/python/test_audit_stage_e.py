"""Regression tests for Stage E: spatial LoD allocation, feature-aware
distillation and spatial transition continuity/blending checks."""

from __future__ import annotations

import unittest

import numpy as np

from terrain_learning.config import ProjectPaths
from terrain_learning.datasets.groundtruth import SampleSet
from terrain_learning.lod.hierarchy import (
    blended_lod_eval, compute_spatial_importance, spatial_feature_sample_weights,
    spatial_lod_policy_summary, train_student, transition_blending_report,
    transition_blending_weights, transition_continuity_checks,
)
from terrain_learning.models.neural_sdf import NeuralSdf, merge_neural_config

REAL_DATA = (ProjectPaths().cache_dir / "processed" / "madeira_central.tslh").exists()


class _SmoothField:
    kind = "symbolic_graph"

    def __init__(self, base_y=50.0, amp=0.0):
        self.base_y = float(base_y)
        self.amp = float(amp)
        self.bounds_min = np.array([0.0, 0.0, 0.0])
        self.bounds_max = np.array([100.0, 100.0, 100.0])

    def eval_numpy(self, p):
        p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
        h = self.base_y + self.amp * np.sin(p[:, 0] / 18.0) * np.cos(p[:, 2] / 21.0)
        return p[:, 1] - h


def _val_samples(n=120, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform([0, 0, 0], [100, 100, 100], (n, 3))
    return SampleSet(
        points=p, targets=np.zeros(n), target_type=np.full(n, "approx_heightfield"),
        confidence=np.ones(n, np.float32), provenance=np.full(n, "derived"),
        region=np.full(n, "toy"), split=np.full(n, "val"),
        eikonal_weight=np.ones(n, np.float32), normal_weight=np.ones(n, np.float32),
        normals=np.tile([0.0, 1.0, 0.0], (n, 1)).astype(np.float32),
        metadata={"domain_min": [0.0, 0.0, 0.0], "domain_max": [100.0, 100.0, 100.0], "val_box_local": None},
    )


class TestSpatialLod(unittest.TestCase):
    def test_spatial_importance_allocation_and_cave_features(self):
        if not REAL_DATA:
            self.skipTest("real region data not prepared")
        pol = compute_spatial_importance("madeira_central", grid_size=3)
        self.assertEqual(pol["grid_size"], 3)
        self.assertEqual(len(pol["cells"]), 9)
        self.assertIn("relief", pol["components_used"])
        self.assertIn("slope", pol["components_used"])
        levels = [c["recommended_level"] for c in pol["cells"]]
        self.assertTrue(set(levels).issubset({0, 1, 2}))
        # higher importance is never allocated a coarser recommended level than lower importance
        ordered = sorted(pol["cells"], key=lambda c: c["importance"], reverse=True)
        self.assertLessEqual(ordered[0]["recommended_level"], ordered[-1]["recommended_level"])
        # geometric/derived-context feature allocation, not distance-only
        self.assertIn("not camera distance alone", pol["note"])
        self.assertEqual(pol["feature_weights"]["ridge_valley_peak"], 0.25)
        # cave feature proposals raise importance in the containing cell
        cave = np.array([[3000.0, 1000.0, 3000.0]])
        pol2 = compute_spatial_importance("madeira_central", grid_size=3, cave_feature_points=cave)
        cell_center = [c for c in pol2["cells"] if c["ix"] == 1 and c["iz"] == 1][0]
        self.assertGreater(cell_center["components"]["cave_features"], 0.0)
        self.assertIn("cave_features", pol2["components_used"])
        summary = spatial_lod_policy_summary(pol2, [0, 1, 2, 3, 4])
        self.assertEqual(summary["cell_count"], 9)
        self.assertEqual(sum(summary["level_counts"].values()), 9)
        self.assertIn("allocated_ladder_levels", summary)

    def test_spatial_feature_sample_weights(self):
        if not REAL_DATA:
            self.skipTest("real region data not prepared")
        from terrain_learning.datasets.prepare import load_region
        hf = load_region("madeira_central")
        rng = np.random.default_rng(0)
        p = rng.uniform([0, 0, 0], [6000, 2000, 6000], (60, 3))
        s = SampleSet(points=p, targets=np.zeros(60), target_type=np.full(60, "approx_heightfield"),
                      confidence=np.ones(60, np.float32), provenance=np.full(60, "derived"),
                      region=np.full(60, "madeira_central"), split=np.full(60, "train"),
                      eikonal_weight=np.ones(60, np.float32), normal_weight=np.zeros(60, np.float32),
                      normals=np.zeros((60, 3), np.float32))
        w = spatial_feature_sample_weights(hf, s)
        self.assertEqual(w.shape, (60,))
        self.assertTrue(np.all(np.isfinite(w)))
        self.assertTrue(np.all(w >= 1.0))
        self.assertGreater(float(w.max()), 1.5)

    def test_feature_aware_distillation_runs(self):
        dmin, dmax = np.array([0.0, 0.0, 0.0]), np.array([100.0, 60.0, 100.0])
        cfg = {"encoding": "fourier", "fourier": {"num_frequencies": 3},
               "mlp": {"width": 16, "depth_hidden": 2, "activation": "silu"}, "seed": 4}
        teacher = NeuralSdf(cfg, dmin, dmax)
        rng = np.random.default_rng(2)
        p = dmin + rng.random((160, 3)) * (dmax - dmin)
        tg = p[:, 1] - 25.0
        train = SampleSet(points=p, targets=tg, target_type=np.full(160, "exact_sdf"),
                          confidence=np.ones(160, np.float32), provenance=np.full(160, "simulated"),
                          region=np.full(160, "toy"), split=np.full(160, "train"),
                          eikonal_weight=np.ones(160, np.float32),
                          normal_weight=np.concatenate([np.ones(80), np.zeros(80)]).astype(np.float32),
                          normals=np.tile([0.0, 1.0, 0.0], (160, 1)).astype(np.float32),
                          metadata={"domain_min": dmin.tolist(), "domain_max": dmax.tolist()})
        fw = np.ones(160)
        fw[:60] = 4.0
        student, info = train_student(teacher, cfg, train, train, {
            "steps": 6, "batch_size": 32, "eval_every": 3, "lambda_teacher": 0.5,
            "probe_points": 32, "seed": 3}, feature_weights=fw)
        self.assertIsInstance(student, NeuralSdf)
        self.assertTrue(info["feature_aware"])
        self.assertGreaterEqual(info["probe_weight_max"], 1.0)
        self.assertTrue(np.isfinite(info["best_val_weighted_mae_m"]))
        with self.assertRaises(ValueError):
            train_student(teacher, cfg, train, train, {"steps": 2, "probe_points": 8}, feature_weights=np.ones(5))


class TestTransitionContinuity(unittest.TestCase):
    def test_weights_pure_regions_and_continuity(self):
        pts = np.array([[-2.0, 0, 0], [-1.0, 0, 0], [0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0]])
        w = transition_blending_weights(pts, axis=0, boundary=0.0, band=1.0)
        np.testing.assert_allclose(w, [0.0, 0.0, 0.5, 1.0, 1.0], atol=1e-12)
        fine = _SmoothField(50.0, 4.0)
        coarse = _SmoothField(53.0, 1.0)
        vf = blended_lod_eval(fine, coarse, pts, axis=0, boundary=0.0, band=1.0)
        # outside blend band fields equal pure models exactly
        self.assertAlmostEqual(vf[0], fine.eval_numpy(pts[:1])[0], places=12)
        self.assertAlmostEqual(vf[-1], coarse.eval_numpy(pts[-1:])[0], places=12)
        # midpoint equals average
        self.assertAlmostEqual(vf[2], 0.5 * (fine.eval_numpy(pts[2:3])[0] + coarse.eval_numpy(pts[2:3])[0]), places=12)
        # monotone weights
        self.assertTrue(np.all(np.diff(w) >= 0.0))

    def test_transition_continuity_checks_and_blending_report(self):
        fine = _SmoothField(50.0, 3.0)
        coarse = _SmoothField(51.5, 1.0)
        val = _val_samples()
        checks = transition_continuity_checks(coarse, fine, val, n_points=80, seed=2, topology_dims=(8, 4, 8))
        for key in ("near_surface_field_diff_mean_m", "column_height_diff_mean_m",
                    "near_surface_sign_agreement", "normal_difference_mean_deg",
                    "columns_fine_hit_coarse_missing", "columns_coarse_hit_fine_missing",
                    "hole_fraction", "topology"):
            self.assertIn(key, checks)
        self.assertGreaterEqual(checks["near_surface_sign_agreement"], 0.8)
        self.assertEqual(checks["columns_fine_hit_coarse_missing"], 0)
        self.assertEqual(checks["topology"]["violations"], 0)
        rep = transition_blending_report(coarse, fine, val, axis=0, boundary_fraction=0.5,
                                         band_fraction=0.15, topology_dims=(8, 4, 8))
        self.assertTrue(rep["no_seam_jump_at_boundaries"], rep)
        self.assertLess(rep["pure_fine_side_max_error_m"], 1e-5)
        self.assertLess(rep["pure_coarse_side_max_error_m"], 1e-5)
        self.assertAlmostEqual(rep["weight_midpoint"], 0.5, places=6)
        self.assertLess(rep["mid_weighted_invariant_error"], 1e-6)
        self.assertEqual(rep["blended_missing_where_fine_hit"], 0)
        self.assertEqual(rep["topology_violations"], 0)
        self.assertGreaterEqual(rep["normal_gradient_jump_along_axis"], 0.0)
        self.assertIn("not wired into", rep["note"])
        # blending across z axis works too
        rep_z = transition_blending_report(coarse, fine, val, axis=2, boundary_fraction=0.4,
                                          band_fraction=0.2, topology_dims=(8, 4, 8))
        self.assertTrue(rep_z["no_seam_jump_at_boundaries"])
        self.assertEqual(rep_z["axis"], 2)


if __name__ == "__main__":
    unittest.main()
