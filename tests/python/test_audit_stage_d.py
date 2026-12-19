"""Regression tests for Stage D: scalable deduplication, geometric descriptors,
shared instance transforms and compression quality reporting."""

from __future__ import annotations

import unittest

import numpy as np

from terrain_learning.lod.octree import (
    FLAG_SHARED, NODE_RECORD, NeuralOctree, OctreeNode,
)


def _corners_for(mn, size, field):
    pts = np.array([[mn[0] + ((c >> 2) & 1) * size, mn[1] + ((c >> 1) & 1) * size,
                     mn[2] + (c & 1) * size] for c in range(8)], dtype=np.float64)
    return np.asarray(field(pts), dtype=np.float64)


def _tree_from_leaves(leaves, field):
    """leaves: list of (mn, size); returns NeuralOctree with dummy root."""
    t = NeuralOctree()
    root = OctreeNode(mn=np.array([0.0, 0.0, 0.0]), size=max(s for _, s in leaves),
                      corners=np.zeros(8), children=[-1] * 8)
    t.nodes = [root]
    for i, (mn, size) in enumerate(leaves):
        mn = np.asarray(mn, dtype=np.float64)
        leaf = OctreeNode(mn=mn, size=float(size), corners=_corners_for(mn, float(size), field), parent=0)
        t.nodes.append(leaf)
        if i < 8:
            root.children[i] = i + 1
    return t


class TestBucketedDedup(unittest.TestCase):
    def test_translation_scale_rotation_and_non_equivalence(self):
        # Piecewise fields represent translated/scaled/rotated copies of the
        # same local geometry inside different leaves.
        def translation_field(p):
            p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
            out = np.empty(p.shape[0])
            a = p[:, 0] < 4.0
            out[a] = np.linalg.norm(p[a] - np.array([0.5, 0.5, 0.5]), axis=1) - 0.25
            out[~a] = np.linalg.norm(p[~a] - np.array([5.5, 0.5, 0.5]), axis=1) - 0.25
            return out
        t = _tree_from_leaves([([0, 0, 0], 1.0), ([5, 0, 0], 1.0)], translation_field)
        st = t.deduplicate(translation_field, descriptor_mode="canonical", allow_rotation=False)
        self.assertEqual(st["candidates"], 2)
        self.assertEqual(st["merged"], 1)
        self.assertEqual(st["lookup"], "bucketed")
        self.assertEqual(st["shared_instances"], 1)
        self.assertGreater(st["bucket_count"], 0)
        self.assertEqual(len(t.shared_instances), 1)
        inst = t.shared_instances[0]
        np.testing.assert_allclose(inst["translation_m"], [5.0, 0.0, 0.0])
        self.assertAlmostEqual(inst["scale"], 1.0)
        self.assertTrue(t.nodes[2].flags & FLAG_SHARED)
        rep = t.compression_report()
        self.assertEqual(rep["leaf_count"], 2)
        self.assertEqual(rep["unique_representations"], 1)
        self.assertEqual(rep["shared_instances"], 1)
        self.assertGreater(rep["estimated_compression_ratio"], 1.0)

        # Uniform scale equivalence: leaf A size 1 vs leaf B size 2, field
        # values scale by 2 -> normalised descriptor matches.
        def scale_field(p):
            p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
            out = np.empty(p.shape[0])
            a = p[:, 0] < 4.0
            out[a] = np.linalg.norm(p[a] - np.array([0.5, 0.5, 0.5]), axis=1) - 0.25
            out[~a] = np.linalg.norm(p[~a] - np.array([6.0, 1.0, 1.0]), axis=1) - 0.5
            return out
        ts = _tree_from_leaves([([0, 0, 0], 1.0), ([5, 0, 0], 2.0)], scale_field)
        st_scale = ts.deduplicate(scale_field, descriptor_mode="canonical", allow_rotation=False)
        self.assertEqual(st_scale["merged"], 1, st_scale)
        self.assertAlmostEqual(ts.shared_instances[0]["scale"], 2.0)
        # legacy corner mode does not claim scale equivalence (corner values differ)
        t_legacy = _tree_from_leaves([([0, 0, 0], 1.0), ([5, 0, 0], 2.0)], scale_field)
        st_legacy = t_legacy.deduplicate(scale_field, descriptor_mode="corner")
        self.assertEqual(st_legacy["merged"], 0)
        self.assertEqual(st_legacy["unique_representations"], 2)

        # Cubic rotation equivalence: capsule along x vs capsule along z.
        def rotation_field(p):
            p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
            out = np.empty(p.shape[0])
            a = p[:, 0] < 4.0
            pa = p[a]
            pa_pad = np.stack([pa[:, 0], pa[:, 1], pa[:, 2]], axis=1)
            aa = np.array([0.2, 0.5, 0.5]); ba = np.array([0.8, 0.5, 0.5])
            ab = ba - aa
            tt = np.clip(((pa - aa) @ ab) / (ab @ ab), 0.0, 1.0)
            out[a] = np.linalg.norm(pa - (aa + tt[:, None] * ab), axis=1) - 0.12
            pb = p[~a]
            ab2 = np.array([0.0, 0.0, 0.6])
            aa2 = np.array([5.5, 0.5, 0.2])
            tt2 = np.clip(((pb - aa2) @ ab2) / (ab2 @ ab2), 0.0, 1.0)
            out[~a] = np.linalg.norm(pb - (aa2 + tt2[:, None] * ab2), axis=1) - 0.12
            return out
        tr = _tree_from_leaves([([0, 0, 0], 1.0), ([5, 0, 0], 1.0)], rotation_field)
        st_rot_no = tr.deduplicate(rotation_field, descriptor_mode="canonical", allow_rotation=False)
        self.assertEqual(st_rot_no["merged"], 0)
        st_rot = tr.deduplicate(rotation_field, descriptor_mode="canonical", allow_rotation=True)
        self.assertEqual(st_rot["merged"], 1, st_rot)
        R = np.asarray(tr.shared_instances[0]["rotation"], dtype=np.float64)
        self.assertEqual(R.shape, (3, 3))
        self.assertAlmostEqual(abs(float(np.linalg.det(R))), 1.0, places=6)

        # Similar but non-equivalent geometry (different radius/length) rejected
        def non_equiv_field(p):
            p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
            out = np.empty(p.shape[0])
            a = p[:, 0] < 4.0
            out[a] = np.linalg.norm(p[a] - np.array([0.5, 0.5, 0.5]), axis=1) - 0.25
            out[~a] = np.linalg.norm(p[~a] - np.array([5.5, 0.5, 0.5]), axis=1) - 0.32
            return out
        tn = _tree_from_leaves([([0, 0, 0], 1.0), ([5, 0, 0], 1.0)], non_equiv_field)
        stn = tn.deduplicate(non_equiv_field, descriptor_mode="canonical")
        self.assertEqual(stn["merged"], 0)
        self.assertEqual(stn["unique_representations"], 2)

    def test_compression_error_limits_and_bucket_collision_verification(self):
        # Two leaves with identical corners; interior fields differ by a small
        # offset.  Within tolerance they merge; above tolerance they do not.
        base_corners_field = lambda p: np.linalg.norm(np.asarray(p).reshape(-1, 3) - np.array([0.5, 0.5, 0.5]), axis=1) - 0.3

        def make_field(offset):
            def f(p):
                p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
                out = np.linalg.norm(p - np.array([0.5, 0.5, 0.5]), axis=1) - 0.3
                out = np.where(p[:, 0] > 4.0, out + offset, out)
                return out
            return f
        # offset 0.0005 < 1e-3 tol -> merged; corners identical because offset is interior-only? corners differ by offset too.
        # Use a perturbation that vanishes at corners: offset * sin(pi x)*sin(pi y)*sin(pi z)
        def perturbed(amp):
            def f(p):
                p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
                base = np.linalg.norm(p - np.where(p[:, 0:1] > 4.0, np.array([5.5, 0.5, 0.5]), np.array([0.5, 0.5, 0.5])), axis=1) - 0.3
                return base + amp * np.sin(np.pi * p[:, 0]) * np.sin(np.pi * p[:, 1]) * np.sin(np.pi * p[:, 2])
            return f
        f_small = perturbed(5e-4)
        t1 = _tree_from_leaves([([0, 0, 0], 1.0), ([5, 0, 0], 1.0)], f_small)
        st1 = t1.deduplicate(f_small, corner_tolerance=1e-5, interior_tolerance=1e-3, descriptor_mode="canonical")
        self.assertEqual(st1["merged"], 1, st1)
        self.assertLessEqual(st1["max_merged_geometric_error_m"], 1e-3 + 1e-9)
        f_large = perturbed(5e-3)
        t2 = _tree_from_leaves([([0, 0, 0], 1.0), ([5, 0, 0], 1.0)], f_large)
        st2 = t2.deduplicate(f_large, corner_tolerance=1e-5, interior_tolerance=1e-3, descriptor_mode="canonical")
        self.assertEqual(st2["merged"], 0, st2)
        self.assertGreaterEqual(st2["rejected_interior_mismatch"], 1)

        # Deliberate bucket collision: huge bucket tolerance puts unequal
        # geometry into one bucket; full verification must reject the merge.
        def spheres(p):
            p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
            a = p[:, 0] < 4.0
            out = np.empty(p.shape[0])
            out[a] = np.linalg.norm(p[a] - np.array([0.5, 0.5, 0.5]), axis=1) - 0.2
            out[~a] = np.linalg.norm(p[~a] - np.array([5.5, 0.5, 0.5]), axis=1) - 0.1
            return out
        tcol = _tree_from_leaves([([0, 0, 0], 1.0), ([5, 0, 0], 1.0)], spheres)
        stc = tcol.deduplicate(spheres, descriptor_mode="canonical", bucket_tolerance=2.0,
                               interior_tolerance=1e-3, corner_tolerance=1e-5)
        self.assertEqual(stc["merged"], 0)
        self.assertGreater(stc["bucket_lookups"], 0)
        self.assertGreater(stc["bucket_false_candidates"], 0)

    def test_topology_difference_rejected_and_tslo_roundtrip(self):
        # identical corners, one leaf contains a closed interior pocket: topology differs
        def field(p):
            p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
            base = np.linalg.norm(p - np.where(p[:, 0:1] > 4.0, np.array([5.5, 0.5, 0.5]), np.array([0.5, 0.5, 0.5])), axis=1) - 0.5
            # pocket perturbation at centre of second leaf only, zero at corners
            pert = np.exp(-((p[:, 0] - 5.5) ** 2 + (p[:, 1] - 0.5) ** 2 + (p[:, 2] - 0.5) ** 2) / 0.02)
            return base - 2.0 * pert * (p[:, 0] > 4.0)
        t = _tree_from_leaves([([0, 0, 0], 1.0), ([5, 0, 0], 1.0)], field)
        st = t.deduplicate(field, descriptor_mode="canonical")
        self.assertEqual(st["merged"], 0)
        self.assertEqual(st["unique_representations"], 2)
        raw = t.to_bytes()
        back = NeuralOctree.from_bytes(raw)
        self.assertEqual(len(back.nodes), len(t.nodes))
        # shared instances/dedup stats preserved in header when created
        def tf(p):
            p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
            out = np.empty(p.shape[0])
            a = p[:, 0] < 4.0
            out[a] = np.linalg.norm(p[a] - np.array([0.5, 0.5, 0.5]), axis=1) - 0.25
            out[~a] = np.linalg.norm(p[~a] - np.array([5.5, 0.5, 0.5]), axis=1) - 0.25
            return out
        t2 = _tree_from_leaves([([0, 0, 0], 1.0), ([5, 0, 0], 1.0)], tf)
        t2.deduplicate(tf, descriptor_mode="canonical")
        back2 = NeuralOctree.from_bytes(t2.to_bytes())
        self.assertEqual(len(back2.shared_instances), len(t2.shared_instances))
        self.assertEqual(back2.dedup_stats.get("merged"), 1)
        self.assertEqual(back2.nodes[2].flags & FLAG_SHARED, FLAG_SHARED)


if __name__ == "__main__":
    unittest.main()
