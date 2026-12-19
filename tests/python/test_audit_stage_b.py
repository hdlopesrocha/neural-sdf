"""Regression tests for Stage B: adaptive octree certificates/multi-criteria
subdivision and multi-resolution / geological-feature topology validation."""

from __future__ import annotations

import math
import unittest

import numpy as np

from terrain_learning.datasets.cave import cave_sdf
from terrain_learning.lod.octree import (
    FLAG_CERTIFIED_EMPTY, FLAG_FEATURE, FLAG_SURFACE_CONTAINING, FLAG_UNCERTAIN,
    OctreeNode, NeuralOctree,
)
from terrain_learning.topology.metrics import (
    DEFAULT_RESOLUTION_LADDER, cave_topology_report, geological_topology_report,
    mask_topology_report, topology_of_field_multires, topology_reference_comparison,
)


def _corners(node: OctreeNode) -> np.ndarray:
    return node.corners


class TestOctreeCertification(unittest.TestCase):
    def test_validated_lipschitz_certifies_empty_cell(self):
        # D = y + 10 on [0,1]^3: |D(center)| = 10.5 > L*r = 0.866 -> certified
        field = lambda p: np.asarray(p, dtype=np.float64).reshape(-1, 3)[:, 1] + 10.0
        t = NeuralOctree()
        t.build_adaptive(field, [0, 0, 0], [1, 1, 1], max_depth=4, node_budget=50,
                         error_threshold=0.01, min_leaf_size=0.05,
                         lipschitz_bound=1.0, lipschitz_validated=True)
        self.assertEqual(len(t.nodes), 1, "certified empty cell must not split")
        self.assertTrue(t.nodes[0].flags & FLAG_CERTIFIED_EMPTY)
        self.assertFalse(t.nodes[0].flags & FLAG_UNCERTAIN)
        self.assertEqual(t.node_state(t.nodes[0]), "certified_empty")
        self.assertEqual(t.build_stats["states"].get("certified_empty"), 1)
        self.assertTrue(t.build_stats["lipschitz_validated"])

    def test_unvalidated_or_loose_bound_never_certifies(self):
        field = lambda p: np.asarray(p, dtype=np.float64).reshape(-1, 3)[:, 1] + 10.0
        # unvalidated bound: no certificate and uncertain cells get sampled
        t = NeuralOctree()
        t.build_adaptive(field, [0, 0, 0], [1, 1, 1], max_depth=3, node_budget=30,
                         error_threshold=1e9, min_leaf_size=0.2,
                         lipschitz_bound=1.0, lipschitz_validated=False, probes=2)
        self.assertGreater(len(t.nodes), 1, "uncertain same-sign cells must receive sampling/subdivision")
        self.assertFalse(any(n.flags & FLAG_CERTIFIED_EMPTY for n in t.nodes))
        self.assertTrue(any(n.flags & FLAG_UNCERTAIN for n in t.nodes))
        # validated but too loose bound cannot certify either
        t2 = NeuralOctree()
        t2.build_adaptive(field, [0, 0, 0], [1, 1, 1], max_depth=2, node_budget=20,
                          error_threshold=1e9, min_leaf_size=0.25,
                          lipschitz_bound=100.0, lipschitz_validated=True, probes=2)
        self.assertFalse(any(n.flags & FLAG_CERTIFIED_EMPTY for n in t2.nodes))
        self.assertTrue(any(n.flags & FLAG_UNCERTAIN for n in t2.nodes))
        # explicit certificate disabled
        t3 = NeuralOctree()
        t3.build_adaptive(field, [0, 0, 0], [1, 1, 1], max_depth=1, node_budget=10,
                          error_threshold=1e9, min_leaf_size=0.9,
                          lipschitz_bound=1.0, lipschitz_validated=True, certify_empty=False,
                          refine_uncertain=False)
        self.assertFalse(any(n.flags & FLAG_CERTIFIED_EMPTY for n in t3.nodes))

    def test_small_internal_structure_with_same_sign_corners(self):
        center = np.array([0.17, 0.17, 0.17])
        radius = 0.05

        def field(p):
            p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
            ds = np.linalg.norm(p - center, axis=1) - radius
            return np.where(ds < 0.0, ds, 1.0)  # +1 everywhere outside tiny pocket

        # Root corners/probes/center all see +1; only uncertainty-driven
        # refinement / centre probing can discover the pocket.
        t = NeuralOctree()
        t.build_adaptive(field, [0, 0, 0], [1, 1, 1], max_depth=4, node_budget=400,
                         error_threshold=1e9, min_leaf_size=1.0 / 32.0,
                         lipschitz_bound=None, lipschitz_validated=False, probes=1)
        root = t.nodes[0]
        self.assertTrue(np.all(root.corners > 0))
        self.assertGreater(len(t.nodes), 8)
        # structure discovered as a sign change/negative sample at depth
        negatives = [n for n in t.nodes if np.any(n.corners < 0) or n.center_value < 0]
        self.assertTrue(negatives, "small internal pocket should be discovered by extra sampling")
        # no uncertified node may be labelled certified empty (no valid bound)
        self.assertFalse(any(n.flags & FLAG_CERTIFIED_EMPTY for n in t.nodes))

    def test_multi_criteria_gradient_split_and_feature_priority(self):
        # trilinear-exact field: interpolation error is zero, gradient varies
        def bilinear(p):
            p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
            return p[:, 1] + 0.5 * p[:, 0] * p[:, 1]
        t0 = NeuralOctree()
        t0.build_adaptive(bilinear, [0, 0, 0], [1, 1, 1], max_depth=2, node_budget=40,
                          error_threshold=1e9, min_leaf_size=1.0 / 8.0,
                          gradient_threshold=None, refine_uncertain=False)
        self.assertEqual(len(t0.nodes), 1)
        t1 = NeuralOctree()
        t1.build_adaptive(bilinear, [0, 0, 0], [1, 1, 1], max_depth=2, node_budget=40,
                          error_threshold=1e9, min_leaf_size=1.0 / 8.0,
                          gradient_threshold=0.1, refine_uncertain=False)
        self.assertGreater(len(t1.nodes), 1, "gradient variation criterion must trigger subdivision")
        self.assertEqual(t1.max_depth(), 2)

        # feature-aware priority: curved bump field; with a small budget the
        # feature-point tree marks feature cells and allocates refinement nearby
        def bump(p):
            p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
            return p[:, 1] + 0.12 * np.exp(-((p[:, 0] - 0.8) ** 2 + (p[:, 2] - 0.8) ** 2) / 0.03)
        tf = NeuralOctree()
        tf.build_adaptive(bump, [0, 0, 0], [1, 1, 1], max_depth=3, node_budget=60,
                          error_threshold=0.005, min_leaf_size=1.0 / 16.0,
                          refine_uncertain=False,
                          feature_points=np.array([[0.8, 0.5, 0.8]]), feature_radius_m=0.2,
                          feature_weight=6.0)
        feature_nodes = [n for n in tf.nodes if n.flags & FLAG_FEATURE]
        self.assertTrue(feature_nodes)
        deeper = [n for n in tf.nodes if n.size < 1.0 and n.mn[0] > 0.5 and n.mn[2] > 0.5]
        self.assertTrue(deeper, "refinement should be allocated near feature point")
        # semantic tag populated
        self.assertTrue(any(n.semantic == 1 for n in feature_nodes))


class TestMultiResolutionTopology(unittest.TestCase):
    def test_multires_sphere_and_reference_comparison(self):
        center = np.array([0.0, 0.0, 0.0])
        radius = 1.1
        field = lambda p: np.linalg.norm(np.asarray(p, dtype=np.float64).reshape(-1, 3) - center, axis=1) - radius
        res = topology_of_field_multires(field, [-2, -2, -2], [2, 2, 2], resolutions=[(12, 12, 12), (20, 20, 20)])
        self.assertEqual(len(res["levels"]), 2)
        finest = res["finest"]
        self.assertEqual(finest["components"], 1)
        self.assertEqual(finest["cavities"], 0)
        self.assertEqual(finest["tunnels"], 0)
        comp = topology_reference_comparison(res, {"components": 1, "cavities": 0, "euler_characteristic": 1, "tunnels": 0})
        self.assertTrue(comp["all_levels_preserved"], comp)
        self.assertTrue(comp["finest_preserved"])
        bad = topology_reference_comparison(res, {"components": 2, "cavities": 0, "euler_characteristic": 1, "tunnels": 0})
        self.assertFalse(bad["all_levels_preserved"])
        self.assertGreater(bad["total_violations_finest"], 0)

    def test_resolution_dependent_thin_torus(self):
        # torus around y axis in [-2,2]^3 with thin minor radius: coarse grid
        # cannot resolve the hole/tunnel, fine grid does.
        def torus(p):
            p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
            q = np.sqrt(p[:, 0] ** 2 + p[:, 2] ** 2) - 1.1
            return np.sqrt(q * q + p[:, 1] ** 2) - 0.16
        res = topology_of_field_multires(torus, [-2, -2, -2], [2, 2, 2],
                                         resolutions=[(10, 5, 10), (48, 48, 48)])
        coarse, fine = res["levels"]
        self.assertEqual(fine["metrics"]["tunnels"], 1)
        self.assertEqual(fine["metrics"]["components"], 1)
        self.assertNotEqual(coarse["metrics"]["tunnels"], fine["metrics"]["tunnels"])
        self.assertTrue(res["resolution_sensitive"])
        self.assertFalse(res["stable_metrics"]["tunnels"])

    def test_multires_budget_scaling(self):
        field = lambda p: np.asarray(p, dtype=np.float64).reshape(-1, 3)[:, 1] - 0.0
        res = topology_of_field_multires(field, [-1, -1, -1], [1, 1, 1],
                                         resolutions=[(64, 32, 64)], max_voxels_per_level=2000)
        dims = res["levels"][0]["dims"]
        self.assertLessEqual(int(np.prod(dims)), 2000)


class TestGeologicalTopology(unittest.TestCase):
    def _river_masks(self):
        ref = np.zeros((24, 24), dtype=bool)
        ref[12, 2:22] = True          # main channel
        ref[4:12, 12] = True          # branch north
        ref[12:20, 18] = True         # branch south
        pred_ok = ref.copy()
        pred_broken = ref.copy()
        pred_broken[4:9, 12] = False  # disconnected branch
        return ref, pred_ok, pred_broken

    def test_river_branching_and_disconnected_segment(self):
        ref, pred_ok, pred_broken = self._river_masks()
        ok = mask_topology_report(ref, pred_ok, feature="river")
        self.assertTrue(ok["branching_preserved"])
        self.assertEqual(ok["reference_components"], 1)
        broken = mask_topology_report(ref, pred_broken, feature="river")
        self.assertFalse(broken["branching_preserved"])
        self.assertLess(broken["recall"], 1.0)
        self.assertIn("2D", broken["semantics"])

    def test_lake_and_cliff_masks(self):
        ref = np.zeros((16, 16), dtype=bool)
        ref[4:12, 4:12] = True
        pred = ref.copy()
        ok = mask_topology_report(ref, pred, feature="lake")
        self.assertTrue(ok["enclosed_regions_preserved"])
        self.assertEqual(ok["feature"], "lake")
        cliff_ref = np.zeros((16, 16), dtype=bool)
        cliff_ref[8, :] = True
        cliff_pred = cliff_ref.copy()
        cliff_pred[8, 8:] = False
        cliff = mask_topology_report(cliff_ref, cliff_pred, feature="cliff")
        self.assertFalse(cliff["cliff_edge_preserved"])
        self.assertEqual(cliff["feature"], "cliff")

    def test_cave_volumetric_report_and_semantics(self):
        dmin, dmax = [0.0, 0.0, 0.0], [24.0, 12.0, 20.0]
        # points inside the thin passage vs surrounding rock
        thin_pts = np.array([[6.0, 5.0, 3.0], [6.0, 5.0, 2.0], [2.0, 1.0, 18.0]])
        rep = cave_topology_report(cave_sdf, dmin, dmax, (12, 6, 10), thin_probe_points=thin_pts,
                                   resolutions=[(12, 6, 10), (24, 12, 20)])
        self.assertEqual(rep["feature"], "cave")
        self.assertIn("cave air void", rep["semantics"])
        self.assertIn("multires", rep)
        self.assertEqual(rep["thin_probe_points"], 3)
        self.assertAlmostEqual(rep["thin_structure_open_fraction"], 2.0 / 3.0, places=6)
        # terrain-specific report documents heightfield-derived solid limitation
        plane = lambda p: np.asarray(p, dtype=np.float64).reshape(-1, 3)[:, 1] - 2.0
        terrain = geological_topology_report("terrain", eval_fn=plane, bounds_min=[-1, -1, -1],
                                             bounds_max=[1, 1, 1], resolutions=[(10, 10, 10)])
        self.assertEqual(terrain["feature"], "terrain")
        self.assertIn("heightfield", terrain["semantics"])
        with self.assertRaises(ValueError):
            geological_topology_report("unknown-feature")
        with self.assertRaises(ValueError):
            geological_topology_report("cave")


if __name__ == "__main__":
    unittest.main()
