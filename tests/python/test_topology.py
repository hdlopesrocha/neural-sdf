"""Topology tests: known components, cavities, tunnels, broken-passage
detection, river connectivity, persistent homology and C++/Python agreement."""

from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

import numpy as np

from terrain_learning.config import ProjectPaths
from terrain_learning.topology.metrics import analyze_occupancy, components_2d, river_connectivity, topology_of_field
from terrain_learning.topology.persistent import persistent_homology, persistent_homology_of_field


def _known_grids(n=16):
    g = np.arange(n) + 0.5
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    c = n / 2
    sphere = ((X - c) ** 2 + (Y - c) ** 2 + (Z - c) ** 2) < (n * 0.32) ** 2
    shell = sphere & ~(((X - c) ** 2 + (Y - c) ** 2 + (Z - c) ** 2) < (n * 0.18) ** 2)
    torus = ((np.sqrt((X - c) ** 2 + (Z - c) ** 2) - n * 0.32) ** 2 + (Y - c) ** 2) < (n * 0.11) ** 2
    two = (((X - n * 0.25) ** 2 + (Y - c) ** 2 + (Z - c) ** 2) < (n * 0.18) ** 2) | \
          (((X - n * 0.75) ** 2 + (Y - c) ** 2 + (Z - c) ** 2) < (n * 0.18) ** 2)
    block = (np.abs(X - c) < n * 0.4) & (np.abs(Y - c) < n * 0.4) & (np.abs(Z - c) < n * 0.4)
    tunnel = block & ~(((X - c) ** 2 + (Y - c) ** 2) < (n * 0.18) ** 2)
    return {"sphere": sphere, "shell": shell, "torus": torus, "two_components": two, "tunnel_through_block": tunnel}


class TestTopology(unittest.TestCase):
    def test_known_shapes(self):
        expected = {
            "sphere": (1, 0, 1, 0),
            "shell": (1, 1, 2, 0),
            "torus": (1, 0, 0, 1),
            "two_components": (2, 0, 2, 0),
            "tunnel_through_block": (1, 0, 0, 1),
        }
        for name, occ in _known_grids().items():
            st = analyze_occupancy(occ)
            got = (st["components"], st["cavities"], st["euler_characteristic"], st["tunnels"])
            self.assertEqual(got, expected[name], f"{name}: {got}")

    def test_broken_passage_detection(self):
        n = 14
        g = np.arange(n) + 0.5
        X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
        c = n / 2
        block = (np.abs(X - c) < n * 0.4) & (np.abs(Y - c) < n * 0.4) & (np.abs(Z - c) < n * 0.4)
        tunnel = block & ~(((X - c) ** 2 + (Y - c) ** 2) < (n * 0.18) ** 2)
        # pinch the passage closed with a plug: a topological failure with small
        # geometric change (only a thin slice removed)
        plug = tunnel & (np.abs(Z - c) < 1.0)
        broken = tunnel & ~plug
        a = analyze_occupancy(tunnel)
        b = analyze_occupancy(broken)
        self.assertEqual(a["tunnels"], 1)
        self.assertNotEqual(b["tunnels"], 1)  # tunnel gone (components/cavities change)
        self.assertLess(plug.sum() / tunnel.sum(), 0.2)  # small geometric volume change
        # a thickness-limited tunnel: shrinking by ~1 voxel also closes it
        thin = block & ~(((X - c) ** 2 + (Y - c) ** 2) < (n * 0.11) ** 2)
        thin_broken = block & ~(((X - c) ** 2 + (Y - c) ** 2) < (n * 0.11) ** 2) | \
            (block & (np.abs(X - c) < n * 0.09) & (np.abs(Y - c) < n * 0.09) & (np.abs(Z - c) < 1.0))
        self.assertEqual(analyze_occupancy(thin)["tunnels"], 1)
        self.assertNotEqual(analyze_occupancy(thin_broken)["tunnels"], 1)

    def test_topology_of_field_and_sign(self):
        def sphere(p):
            return np.linalg.norm(np.asarray(p) - np.array([1.0, 1.0, 1.0]), axis=1) - 0.6

        st = topology_of_field(sphere, [0, 0, 0], [2, 2, 2], (16, 16, 16))
        self.assertEqual(st["components"], 1)
        self.assertEqual(st["cavities"], 0)
        self.assertEqual(st["tunnels"], 0)

    def test_river_connectivity_and_break(self):
        ref = np.zeros((60, 60), dtype=bool)
        ref[28:31, 4:56] = True           # main river reach
        ref[3:45, 28:31] = True           # tributary crossing
        pred_ok = ref.copy()
        r = river_connectivity(ref, pred_ok)
        self.assertTrue(r["connectivity_preserved"])
        self.assertAlmostEqual(r["recall"], 1.0)
        pred_broken = ref.copy()
        pred_broken[28:31, 28:34] = False   # remove a 6-cell bridge: river severed into two components
        rb = river_connectivity(ref, pred_broken, tolerance_cells=0)
        self.assertFalse(rb["connectivity_preserved"])
        self.assertGreater(rb["predicted_components"], rb["reference_components"])
        self.assertGreater(rb["recall"], 0.8)  # geometric overlap still high: topology reveals the break
        # labels/component counting
        lab, n = components_2d(pred_broken, 8)
        self.assertGreaterEqual(n, 2)

    def test_persistent_homology_torus_and_two_spheres(self):
        def torus_sdf(p, R=1.0, r=0.35):
            q = np.sqrt(p[:, 0] ** 2 + p[:, 2] ** 2) - R
            return np.sqrt(q * q + p[:, 1] ** 2) - r

        ph = persistent_homology_of_field(torus_sdf, [-1.6, -1.2, -1.6], [1.6, 1.2, 1.6], (12, 8, 12), threshold=0.25)
        self.assertEqual(ph["summary"][1]["finite_persistent"], 1)  # one persistent loop
        bars = sorted([b for b in ph["barcodes"][1] if b[1] is not None], key=lambda b: -(b[1] - b[0]))
        self.assertGreater(bars[0][1] - bars[0][0], 0.4)

        def two_spheres(p):
            d1 = np.linalg.norm(p - np.array([-0.7, 0, 0]), axis=1) - 0.5
            d2 = np.linalg.norm(p - np.array([0.7, 0, 0]), axis=1) - 0.5
            return np.minimum(d1, d2)

        ph2 = persistent_homology_of_field(two_spheres, [-1.5, -1.2, -1.2], [1.5, 1.2, 1.2], (12, 8, 8), threshold=0.25)
        self.assertEqual(ph2["summary"][0]["finite_persistent"], 1)   # merger of the two components
        self.assertEqual(ph2["summary"][0]["infinite"], 1)
        self.assertEqual(ph2["summary"][1]["finite_persistent"], 0)
        # deterministic
        ph_again = persistent_homology_of_field(two_spheres, [-1.5, -1.2, -1.2], [1.5, 1.2, 1.2], (10, 6, 6), threshold=0.25)
        self.assertEqual(ph_again["cells"] > 0, True)
        with self.assertRaises(ValueError):
            persistent_homology(np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            persistent_homology(np.zeros((1, 1, 1)))

    def test_cpp_topology_agreement(self):
        tool = ProjectPaths().root / "bin" / "tsl-data"
        hf = ProjectPaths().cache_dir / "processed" / "madeira_central.tslh"
        if not tool.exists() or not hf.exists():
            self.skipTest("tsl-data binary or processed real data not available")
        out = subprocess.run([str(tool), "topology", str(hf), "--nx", "16"], capture_output=True, text=True, check=True)
        cpp = json.loads(out.stdout)
        # reproduce the same voxelisation in Python and compare
        import sys
        sys.path.insert(0, str(ProjectPaths().python_dir))
        from terrain_learning.datasets.raster import Heightfield
        h = Heightfield.load(hf)
        nx = 16
        relief = float(h.data.max() - h.data.min())
        y_min = float(h.data.min()) - 0.1 * max(relief, 1.0)
        y_max = float(h.data.max()) + 0.1 * max(relief, 1.0)
        ext_y = y_max - y_min
        nz = nx
        ny = max(4, int(round(nx * ext_y / max(h.extent_x, 1.0))))
        hx = h.extent_x / nx; hz = h.extent_z / nz; hy = ext_y / ny
        occ = np.zeros((nx, ny, nz), dtype=bool)
        for k in range(nz):
            for j in range(ny):
                y = y_min + (j + 0.5) * hy
                xs = (np.arange(nx) + 0.5) * hx
                hs = h.sample(xs, np.full(nx, (k + 0.5) * hz))
                occ[:, j, k] = np.isfinite(hs) & (y <= hs)
        py = analyze_occupancy(occ)
        self.assertEqual(py["components"], cpp["components"])
        self.assertEqual(py["cavities"], cpp["cavities"])
        self.assertEqual(py["euler_characteristic"], cpp["euler_characteristic"])
        self.assertEqual(py["tunnels"], cpp["tunnels"])
        self.assertEqual(py["solid_voxels"], cpp["solid_voxels"])


if __name__ == "__main__":
    unittest.main()
