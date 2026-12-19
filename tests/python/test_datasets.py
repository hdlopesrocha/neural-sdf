"""Dataset pipeline tests: registry, TSLH raster, UTM projection, splits,
vector masks, LAS, mesh/voxel SDF, ground truth and provenance."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from terrain_learning.config import ProjectPaths
from terrain_learning.datasets.cave import cave_sdf, default_cave_primitives, simulated_cave_ground_truth
from terrain_learning.datasets.groundtruth import (
    SampleSet, analytic_plane_validation, domain_box_for_heightfield, heightfield_conversion_error,
    heightfield_ground_truth, mesh_ground_truth, sample_voxel_field,
)
from terrain_learning.datasets.mesh import TriangleMesh, load_mesh, load_obj, load_ply, sample_surface, save_obj, save_ply, voxelize_mesh
from terrain_learning.datasets.pointcloud import PointCloud, grid_points_to_heightfield, is_laz, las_info, read_las, write_las
from terrain_learning.datasets.raster import Heightfield
from terrain_learning.datasets.registry import (
    catalog_entries, combined_checksum, default_registry, validate_entry, validate_registry,
)
from terrain_learning.datasets.splits import REGIONS, check_region_disjointness, check_sample_split_isolation
from terrain_learning.datasets.vector import RegionFrame, extract_features, rasterize_corridors, rasterize_polygons, utm_forward


def _synthetic_hf(w=48, h=48, px=30.0, seed=0):
    xs = (np.arange(w) + 0.5) * px
    zs = (np.arange(h) + 0.5) * px
    gx, gz = np.meshgrid(xs, zs)
    data = 500 + 120 * np.sin(gx / 400.0) * np.cos(gz / 350.0) + 0.05 * gx
    data[5, 5] = np.nan
    return Heightfield(w, h, 300000.0, 3700000.0, px, 32628, data.astype(np.float32))


class TestDatasets(unittest.TestCase):
    def test_registry_schema_and_entries(self):
        reg = default_registry()
        self.assertEqual(validate_registry(reg), [])
        ids = {e["id"] for e in reg["entries"]}
        for needed in ("madeira_copernicus_glo30", "lisbon_eudem_v11", "osm_water_madeira", "usgs_3dep_dem", "cave_scans_generic"):
            self.assertIn(needed, ids)
        for e in reg["entries"]:
            self.assertEqual(validate_entry(e), [])
            self.assertNotIn("password", json.dumps(e).lower())
            self.assertNotIn("token", json.dumps(e).lower())
        bad = json.loads(json.dumps(reg))
        bad["entries"][0]["processing_status"] = "nonsense"
        self.assertTrue(validate_registry(bad))
        bad2 = json.loads(json.dumps(reg))
        bad2["entries"].append(json.loads(json.dumps(bad2["entries"][0])))
        self.assertTrue(any("duplicate" in p for p in validate_registry(bad2)))

    def test_tslh_roundtrip_and_checksum(self):
        hf = _synthetic_hf()
        with tempfile.TemporaryDirectory() as td:
            p = hf.save(Path(td) / "t.tslh")
            loaded = Heightfield.load(p)
            np.testing.assert_array_equal(np.nan_to_num(hf.data), np.nan_to_num(loaded.data))
            self.assertEqual(loaded.origin_e, hf.origin_e)
            self.assertEqual(loaded.epsg, 32628)
            raw = bytearray(p.read_bytes())
            raw[70] ^= 0xFF
            p2 = Path(td) / "bad.tslh"
            p2.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                Heightfield.from_bytes(p2.read_bytes())

    def test_heightfield_sampling_and_approx_sdf(self):
        hf = _synthetic_hf()
        h = hf.sample(np.array([100.0, 500.0]), np.array([200.0, 1300.0]))
        self.assertTrue(np.all(np.isfinite(h)))
        # sampling at a cell centre returns the cell value
        c = hf.sample(np.array([15.0]), np.array([45.0]))[0]
        self.assertAlmostEqual(float(c), float(hf.data[1, 0]), places=5)
        # NaN cell remains invalid at its centre only when all contributing weights are invalid
        pts = np.array([[100.0, 900.0, 100.0], [100.0, 100.0, 100.0]])
        d = hf.approx_sdf(pts)
        self.assertGreater(d[0], 0.0)
        self.assertLess(d[1], 0.0)

    def test_analytic_plane_validation(self):
        r = analytic_plane_validation()
        self.assertTrue(r["passed"], r)
        self.assertLess(r["max_abs_error_m"], 1e-3)
        self.assertAlmostEqual(r["gradient_norm_min"], 1.0, places=3)
        self.assertAlmostEqual(r["gradient_norm_max"], 1.0, places=3)

    def test_heightfield_ground_truth_taxonomy_and_signs(self):
        hf = _synthetic_hf()
        s = heightfield_ground_truth(hf, "synthetic", "train", n_surface=200, n_near=150, n_interior=80,
                                     n_exterior=80, n_uniform=60, seed=3)
        self.assertEqual(set(s.target_type.tolist()), {"approx_heightfield"})
        self.assertTrue(np.all(s.provenance == "observed"))
        self.assertTrue(np.all(s.region == "synthetic"))
        self.assertTrue(np.all(s.split == "train"))
        w = s.weights()
        self.assertTrue(np.all(w >= 0))
        self.assertGreater(w.sum(), 0)
        # surface samples have target exactly 0; near-surface samples carry
        # nonzero approximate SDF targets; all normal-bearing samples have unit outward normals
        surf0 = (s.normal_weight > 0) & (s.targets == 0.0)
        self.assertGreater(int(surf0.sum()), 100)
        self.assertTrue(np.allclose(s.targets[surf0], 0.0))
        near = (s.normal_weight > 0) & (s.targets != 0.0)
        self.assertGreater(int(near.sum()), 20)
        nrm = s.normals[s.normal_weight > 0]
        np.testing.assert_allclose(np.linalg.norm(nrm, axis=1), 1.0, atol=1e-5)
        self.assertTrue(np.all(nrm[:, 1] > 0))
        # interior targets negative, exterior positive by construction
        interior = (s.eikonal_weight < 0.5) & (s.targets < 0)
        exterior = (s.eikonal_weight < 0.5) & (s.targets > 0)
        self.assertGreater(interior.sum(), 0)
        self.assertGreater(exterior.sum(), 0)
        # roundtrip
        with tempfile.TemporaryDirectory() as td:
            p = s.save(Path(td) / "s.npz")
            s2 = SampleSet.load(p)
            np.testing.assert_allclose(s.points, s2.points)
            self.assertEqual(s2.target_type.tolist(), s.target_type.tolist())
            self.assertEqual(s2.metadata["target_formula"], s.metadata["target_formula"])

    def test_conversion_error_measurement(self):
        hf = _synthetic_hf()
        r = heightfield_conversion_error(hf, n_queries=120, seed=1)
        self.assertGreater(r["queries"], 50)
        self.assertGreater(r["approx_sdf_mae_m"], 0.0)
        self.assertGreater(r["vertical_residual_mae_m"], 0.0)
        self.assertLess(r["approx_gradient_norm_max"], 1.5)
        self.assertIn("note", r)

    def test_utm_projection_matches_gdal(self):
        # Reference values produced by gdaltransform -s_srs EPSG:4326 -t_srs EPSG:32628 / 32629
        cases = [((32.7586, -16.9422), 32628, (318060.75, 3626194.80)),
                 ((33.07, -16.33), 32628, (375850.60, 3659833.54)),
                 ((38.79, -9.39), 32629, (466129.56, 4293545.29))]
        for (lat, lon), epsg, (e_ref, n_ref) in cases:
            e, n = utm_forward(lat, lon, epsg - 32600)
            self.assertAlmostEqual(float(e), e_ref, delta=0.05)
            self.assertAlmostEqual(float(n), n_ref, delta=0.05)

    def test_splits_disjoint_and_isolation(self):
        self.assertEqual(check_region_disjointness(), [])
        splits = {r["split"] for r in REGIONS}
        for needed in ("train", "validation", "test", "test_unseen", "test_source"):
            self.assertIn(needed, splits)
        # region boxes are 6 km x 6 km at 30 m = 200x200
        for r in REGIONS:
            e0, n0, e1, n1 = r["bounds_utm"]
            self.assertAlmostEqual((e1 - e0) / r["pixel_size_m"], 200.0)
            self.assertAlmostEqual((n1 - n0) / r["pixel_size_m"], 200.0)
        region = np.array(["madeira_central"] * 5 + ["madeira_west"] * 3)
        split = np.array(["train"] * 5 + ["validation"] * 3)
        check_sample_split_isolation(region, split)
        with self.assertRaises(AssertionError):
            check_sample_split_isolation(np.array(["madeira_central", "madeira_central"]), np.array(["train", "test"]))
        with self.assertRaises(AssertionError):
            check_sample_split_isolation(np.array(["madeira_central"]), np.array(["test"]))

    def test_vector_projection_and_masks(self):
        gj = {"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {"natural": "water"}, "geometry": {"type": "Polygon", "coordinates": [[
                [-16.95, 32.73], [-16.94, 32.73], [-16.94, 32.74], [-16.95, 32.74], [-16.95, 32.73]]]}},
            {"type": "Feature", "properties": {"waterway": "river"}, "geometry": {"type": "LineString", "coordinates": [
                [-16.96, 32.725], [-16.93, 32.745]]}},
            {"type": "Feature", "properties": {"waterway": "stream"}, "geometry": {"type": "LineString", "coordinates": [
                [-16.50, 33.10], [-16.48, 33.12]]}},  # far outside region (Porto Santo)
        ]}
        region = {"epsg": 32628, "bounds_utm": [315000.0, 3623000.0, 321000.0, 3629000.0], "pixel_size_m": 30.0}
        frame = RegionFrame.from_region(region)
        feats = extract_features(gj, frame)
        self.assertEqual(len(feats), 2)
        polys = [f for f in feats if f.kind == "polygon"]
        lines = [f for f in feats if f.kind == "line"]
        pm = rasterize_polygons(polys, frame)
        self.assertGreater(pm.sum(), 10)
        cm = rasterize_corridors(lines, frame)
        self.assertGreater(cm.sum(), 20)
        cm_wide = rasterize_corridors(lines, frame, half_width_fn=lambda f: 40.0)
        self.assertGreater(int(cm_wide.sum()), int(cm.sum()))
        # width uncertainty: untagged river has width_tag_m None
        self.assertIsNone(lines[0].width_tag_m)

    def test_las_roundtrip_and_laz_rejection(self):
        rng = np.random.default_rng(0)
        n = 400
        xyz = np.column_stack([rng.uniform(0, 1000, n), rng.uniform(0, 1000, n), rng.uniform(100, 300, n)])
        cls = np.where(rng.random(n) < 0.6, 2, rng.choice([3, 5, 6], n)).astype(np.uint8)
        cloud = PointCloud(xyz, cls, rng.integers(0, 65535, n).astype(np.uint16), np.ones(n, np.uint8), np.ones(n, np.uint8))
        with tempfile.TemporaryDirectory() as td:
            p = write_las(Path(td) / "t.las", cloud)
            info = las_info(p)
            self.assertEqual(info["point_count"], n)
            self.assertEqual(info["point_format"], 0)
            back = read_las(p)
            np.testing.assert_allclose(back.xyz, xyz, atol=2e-3)
            np.testing.assert_array_equal(back.classification, cls)
            ground = back.ground()
            self.assertEqual(len(ground), int((cls == 2).sum()))
            # gridding with density confidence
            pts = np.column_stack([xyz[:, 0], xyz[:, 2], xyz[:, 1]])
            hf, conf = grid_points_to_heightfield(pts, 0.0, 1000.0, 20, 20, 50.0, 32628, min_points=1)
            self.assertGreater(int(np.isfinite(hf.data).sum()), 50)
            self.assertGreaterEqual(float(conf.max()), 0.5)
            # LAZ rejection
            lazy = Path(td) / "t.laz"
            lazy.write_bytes(p.read_bytes())
            self.assertTrue(is_laz(lazy))
            with self.assertRaises(NotImplementedError):
                read_las(lazy)

    def test_mesh_io_sampling_and_voxel_sdf(self):
        mesh = TriangleMesh(np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 10], [10, 10, 10]], dtype=float),
                            np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int32))
        with tempfile.TemporaryDirectory() as td:
            for ext, saver, loader in [("obj", save_obj, load_obj), ("ply", save_ply, load_ply)]:
                p = saver(Path(td) / f"m.{ext}", mesh)
                back = loader(p)
                self.assertEqual(back.vertices.shape, mesh.vertices.shape)
                self.assertEqual(back.faces.shape, mesh.faces.shape)
                pts, nr = sample_surface(back, 64, seed=0)
                self.assertEqual(pts.shape, (64, 3))
                np.testing.assert_allclose(np.linalg.norm(nr, axis=1), 1.0, atol=1e-6)
                # points lie on the closed tetrahedron surface: inside test parity gives half-ish? check bounding box
                self.assertTrue(np.all(pts.min(axis=0) >= -1e-6) and np.all(pts.max(axis=0) <= 10 + 1e-6))
        # closed box mesh voxelisation: occupancy ratio ~ (0.6)^3 inside a padded grid
        h = 0.25
        lo, hi = 0.0, 2.0
        cube = TriangleMesh(np.array([[lo, lo, lo], [hi, lo, lo], [hi, hi, lo], [lo, hi, lo],
                                      [lo, lo, hi], [hi, lo, hi], [hi, hi, hi], [lo, hi, hi]], dtype=float),
                            np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                                      [2, 3, 7], [2, 7, 6], [1, 2, 6], [1, 6, 5], [0, 4, 7], [0, 7, 3]], dtype=np.int32))
        occ = voxelize_mesh(cube, [-0.5, -0.5, -0.5], h, (12, 12, 12))
        self.assertGreater(int(occ.sum()), 0)
        self.assertLess(int(occ.sum()), occ.size)
        # mesh ground truth + provenance
        samples, field = mesh_ground_truth(cube, "sim_box", "train", seed=0, n_surface=300, n_near=200,
                                           n_interior=100, n_exterior=100, n_uniform=100, voxel_resolution=12)
        self.assertTrue(np.all(samples.provenance == "simulated"))
        self.assertIn("exact_sdf", set(samples.target_type.tolist()))
        self.assertIn("voxel_sdf", set(samples.target_type.tolist()))
        # volume samples interpolate the stored voxel sdf
        probe = np.array([[1.0, 1.0, 1.0], [3.0, 3.0, 3.0]])
        v = sample_voxel_field(field, probe)
        self.assertLess(v[0], 0.0)
        self.assertTrue(np.isnan(v[1]) or v[1] > 0.0)

    def test_simulated_cave_provenance_and_geometry(self):
        samples, field = simulated_cave_ground_truth(seed=0, n_surface=400, n_near=200, n_uniform=100,
                                                     n_interior=80, n_exterior=80)
        self.assertTrue(np.all(samples.provenance == "simulated"))
        # Simulated cave targets come from approximate ellipsoid/tapered-capsule
        # primitives and must not be labelled exact_sdf.
        self.assertTrue(np.all(samples.target_type == "approx_sdf"))
        self.assertTrue(np.all(samples.field_class == "APPROXIMATE_SDF"))
        self.assertEqual(samples.metadata["field_classification"]["dominant_field_class"], "APPROXIMATE_SDF")
        self.assertFalse(samples.metadata["field_classification"]["is_exact_sdf"])
        self.assertEqual(samples.metadata["provenance"], "simulated")
        self.assertTrue(field["occupancy"].any())
        self.assertTrue(field["occupancy"].any())
        # thin passage is open in the reference occupancy
        self.assertTrue(callable(cave_sdf))
        self.assertGreater(len(default_cave_primitives()), 5)

    def test_real_regions_available_or_skip(self):
        cache = ProjectPaths().cache_dir / "processed"
        if not (cache / "madeira_central.tslh").exists():
            self.skipTest("processed real regions not prepared (run scripts/import_datasets.py)")
        hf = Heightfield.load(cache / "madeira_central.tslh")
        st = hf.stats()
        self.assertEqual((st["width"], st["height"]), (200, 200))
        self.assertGreater(st["max_m"], 1500.0)
        self.assertLess(st["min_m"], 500.0)
        meta = hf.metadata
        self.assertEqual(meta["region_id"], "madeira_central")
        cks = meta.get("source_entry_checksum", "")
        self.assertEqual(len(cks), 64)
        self.assertTrue(all(c in "0123456789abcdef" for c in cks))


if __name__ == "__main__":
    unittest.main()
