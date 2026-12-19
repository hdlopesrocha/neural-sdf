"""Tests for the terrain realism implementation stages:

Stage B dataset correctness (LAS formats 0-10/streaming/CRS/VLR, optional LAZ
diagnostics, axis regression, ground/surface semantics, adaptive robust gridding,
DGT explicit import workflow); Stage C geomorphology/hydrology and triangulated
exact ground truth; Stage D feature-aware sampling/bands/quality/cache keys;
Stage E hierarchical model and extended losses; Stage F LoD validation; Stage I
extended Studio visualizations.
"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from terrain_learning.config import ProjectPaths
from terrain_learning.datasets.groundtruth import (
    SampleSet, dataset_quality_report, heightfield_ground_truth,
    resolution_aware_bands, save_dataset_quality_report,
)
from terrain_learning.datasets.raster import Heightfield
from terrain_learning.datasets.pointcloud import (
    PointCloud, adaptive_grid_points_to_heightfield, detect_point_cloud_outliers,
    grid_lidar_semantics, grid_points_to_heightfield, is_laz, iter_las_chunks,
    las_info, las_to_local_points, laz_backend_status, merge_heightfield_tiles,
    read_las, write_las,
)
from terrain_learning.datasets.geomorphology import (
    compute_scale_features, d8_flow_accumulation, d8_flow_direction, extract_geomorphology,
    extract_hydrology, geomorphology_summary,
)
from terrain_learning.datasets.geometry import (
    TriangleBVH, TriangulatedField, adaptive_terrain_mesh, close_terrain_solid,
    compare_approx_vs_triangulated, points_inside_mesh, signed_distance_to_mesh,
    triangulated_terrain_ground_truth, validate_watertight_mesh, vertex_normals,
)
from terrain_learning.datasets.dgt_lidar import (
    DGT_PRODUCTS, DgtImportRequest, dgt_registry_entry, execute_dgt_import,
    load_tile_catalog, plan_dgt_import,
)
from terrain_learning.datasets.registry import default_registry, validate_entry
from terrain_learning.datasets.mesh import TriangleMesh, sample_surface
from terrain_learning.evaluation.data import sampling_fingerprint

REAL_DATA = (ProjectPaths().cache_dir / "processed" / "madeira_central.tslh").exists()


def _synth_hf(w=24, h=24, px=2.0, kind="hill"):
    xs = (np.arange(w) + 0.5) * px
    zs = (np.arange(h) + 0.5) * px
    gx, gz = np.meshgrid(xs, zs)
    cx, cz = 0.5 * w * px, 0.5 * h * px
    if kind == "plane":
        H = 50.0 + 0.2 * gx + 0.1 * gz
    elif kind == "hill":
        H = 80.0 * np.exp(-((gx - cx) ** 2 + (gz - cz) ** 2) / (2.0 * (0.28 * w * px) ** 2))
    elif kind == "ridge":
        H = 40.0 - 0.6 * np.abs(gx - cx) + 0.02 * gz
    elif kind == "valley":
        H = 60.0 + 0.6 * np.abs(gx - cx) + 0.02 * gz
    elif kind == "cliff":
        H = 20.0 + 40.0 / (1.0 + np.exp(-(gx - cx) / (0.25 * px)))
    else:
        raise ValueError(kind)
    return Heightfield(w, h, 500000.0, 3700000.0, px, 3763, H.astype(np.float32))


def _cube_mesh(lo=0.0, hi=1.0):
    v = np.array([[lo, lo, lo], [hi, lo, lo], [hi, hi, lo], [lo, hi, lo],
                  [lo, lo, hi], [hi, lo, hi], [hi, hi, hi], [lo, hi, hi]], dtype=float)
    f = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [2, 3, 7], [2, 7, 6], [1, 2, 6], [1, 6, 5], [0, 4, 7], [0, 7, 3]], dtype=np.int32)
    return TriangleMesh(v, f)


class _HeightModel:
    kind = "height_model"

    def __init__(self, hf, weights=(1.0, 1.0)):
        self.hf = hf
        self.weights = weights
        self.bounds_min = np.array([0.36087 * hf.width * hf.pixel_size, 0.0, 0.0])
        self.bounds_min = np.array([0.0, float(np.nanmin(hf.data)) - 20.0, 0.0])
        self.bounds_max = np.array([hf.extent_x, float(np.nanmax(hf.data)) + 40.0, hf.extent_z])

    def eval_numpy(self, p):
        p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
        return self.weights[0] * (p[:, 1] - self.hf.sample(p[:, 0], p[:, 2])) + self.weights[1] * 0.1 * (p[:, 1] - 0.5 * (self.bounds_min[1] + self.bounds_max[1]))

    def num_parameters(self):
        return 1


def _uv_sphere(radius=1.0, nlat=10, nlon=16):
    verts = [[0.0, radius, 0.0]]
    for i in range(1, nlat):
        phi = math.pi * i / nlat
        for j in range(nlon):
            th = 2.0 * math.pi * j / nlon
            verts.append([radius * math.sin(phi) * math.cos(th), radius * math.cos(phi),
                          radius * math.sin(phi) * math.sin(th)])
    verts.append([0.0, -radius, 0.0])
    bottom = len(verts) - 1
    faces = []
    for j in range(nlon):
        faces.append([0, 1 + j, 1 + (j + 1) % nlon])
    for i in range(nlat - 2):
        r0 = 1 + i * nlon; r1 = 1 + (i + 1) * nlon
        for j in range(nlon):
            a = r0 + j; b = r0 + (j + 1) % nlon; c = r1 + j; d = r1 + (j + 1) % nlon
            faces.append([a, c, d]); faces.append([a, d, b])
    last = 1 + (nlat - 2) * nlon
    for j in range(nlon):
        faces.append([bottom, last + (j + 1) % nlon, last + j])
    m = TriangleMesh(np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32))
    from terrain_learning.datasets.geometry import signed_volume
    if signed_volume(m) < 0.0:
        m = TriangleMesh(m.vertices.copy(), m.faces[:, ::-1].astype(np.int32).copy())
    return m


class TestPointCloudAndSemantics(unittest.TestCase):
    def _cloud(self, n=16):
        rng = np.random.default_rng(4)
        xyz = np.column_stack([rng.uniform(300000, 300100, n), rng.uniform(3600000, 3600100, n),
                               rng.uniform(100, 200, n)])
        cls = np.resize(np.array([2, 3, 5, 6, 9, 7], np.uint8), n)
        return PointCloud(
            xyz, cls, rng.integers(0, 65535, n).astype(np.uint16), np.ones(n, np.uint8),
            np.full(n, 2, np.uint8), gps_time=np.linspace(0, 1, n),
            rgb=rng.integers(0, 65535, (n, 3)).astype(np.uint16),
            nir=rng.integers(0, 65535, n).astype(np.uint16),
            point_source_id=np.arange(n, dtype=np.uint16), metadata={"epsg": 3763},
        )

    def test_las_formats_0_to_10_streaming_and_vlrs(self):
        cloud = self._cloud()
        with tempfile.TemporaryDirectory() as td:
            for fmt in range(11):
                p = Path(td) / f"f{fmt}.las"
                write_las(p, cloud, point_format=fmt, version="1.4" if fmt >= 6 else "1.2",
                          crs_epsg=3763)
                info = las_info(p)
                self.assertEqual(info["point_format"], fmt)
                self.assertEqual(info["point_count"], len(cloud))
                self.assertEqual(info["version"], "1.4" if fmt >= 6 else "1.2")
                back = read_las(p, chunk_points=5)
                np.testing.assert_allclose(back.xyz, cloud.xyz, atol=2e-3)
                self.assertIn("EPSG:3763", back.crs or "")
                if fmt in (6, 7, 8, 9, 10):
                    np.testing.assert_array_equal(back.classification, cloud.classification)
                    np.testing.assert_array_equal(back.number_of_returns, cloud.number_of_returns)
                if fmt in (2, 3, 5, 7, 8, 10):
                    np.testing.assert_array_equal(back.rgb, cloud.rgb)
                if fmt in (8, 10):
                    np.testing.assert_array_equal(back.nir, cloud.nir)
                if fmt in (1, 3, 4, 5, 6, 7, 8, 9, 10):
                    np.testing.assert_allclose(back.gps_time, cloud.gps_time)
                self.assertEqual(len(list(iter_las_chunks(p, chunk_points=6))), 3)
            # WKT CRS + vertical reference extraction
            wkt = ('PROJCS["ETRS89 / TM06",AUTHORITY["EPSG","3763"],'
                   'VERT_CS["EGM2008 height"]]')
            p8 = Path(td) / "wkt.las"
            write_las(p8, cloud, point_format=8, version="1.4", crs_wkt=wkt)
            back = read_las(p8)
            self.assertEqual(back.epsg, 3763)
            self.assertIn("EGM2008", back.vertical_reference or "")
            info = las_info(p8)
            self.assertTrue(any(v["record_id"] == 2112 for v in info["vlrs"]))

    def test_laz_backend_diagnostic(self):
        cloud = self._cloud(4)
        status = laz_backend_status()
        self.assertIn("laspy", status)
        self.assertIn("lazrs", status)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "fake.laz"
            p.write_bytes(b"LASF" + b"\x00" * 300)
            self.assertTrue(is_laz(p))
            if not status["available"]:
                with self.assertRaises(NotImplementedError) as ctx:
                    read_las(p)
                self.assertIn("laspy", str(ctx.exception))
                self.assertIn("lazrs", str(ctx.exception))

    def test_optional_laspy_laz_streaming_path_with_fake_backend(self):
        import sys
        import types
        from unittest import mock
        cloud = self._cloud(12)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "stream.las"
            write_las(p, cloud, point_format=8, version="1.4", crs_epsg=3763)
            laz_path = Path(td) / "stream.laz"
            raw_fake = bytearray(p.read_bytes())
            raw_fake[104] |= 0x80  # mark header compression flag for the fake laspy backend path
            laz_path.write_bytes(bytes(raw_fake))  # fake compressed file for fake laspy
            n = len(cloud)
            class FakeRecord:
                pass
            rec = FakeRecord()
            rec.x = cloud.xyz[:, 0]; rec.y = cloud.xyz[:, 1]; rec.z = cloud.xyz[:, 2]
            rec.classification = cloud.classification
            rec.intensity = cloud.intensity
            rec.return_number = cloud.return_number
            rec.number_of_returns = cloud.number_of_returns
            rec.gps_time = cloud.gps_time
            rec.red = cloud.rgb[:, 0]; rec.green = cloud.rgb[:, 1]; rec.blue = cloud.rgb[:, 2]
            rec.nir = cloud.nir
            rec.point_source_id = cloud.point_source_id
            rec.user_data = np.zeros(n, np.uint8)
            class FakeReader:
                def __init__(self):
                    self.header = types.SimpleNamespace(
                        scales=[0.001, 0.001, 0.001], offsets=[0.0, 0.0, 0.0],
                        point_format=types.SimpleNamespace(id=8),
                        version=types.SimpleNamespace(major=1, minor=4), vlrs=[])
                def __enter__(self): return self
                def __exit__(self, *a): return False
                def chunk_iterator(self, size):
                    for s in range(0, n, min(size, 5)):
                        sub = FakeRecord()
                        e = min(n, s + min(size, 5))
                        for k in ("x", "y", "z", "classification", "intensity", "return_number",
                                  "number_of_returns", "gps_time", "red", "green", "blue", "nir",
                                  "point_source_id", "user_data"):
                            setattr(sub, k, getattr(rec, k)[s:e])
                        yield sub
            fake_laspy = types.ModuleType("laspy")
            fake_laspy.__spec__ = __import__("importlib.machinery", fromlist=["ModuleSpec"]).ModuleSpec("laspy", loader=None)
            fake_laspy.open = lambda path: FakeReader()
            with mock.patch.dict(sys.modules, {"laspy": fake_laspy}):
                with mock.patch("terrain_learning.datasets.pointcloud.laz_backend_status",
                                return_value={"laspy": True, "lazrs": True, "available": True, "message": "fake"}):
                    from terrain_learning.datasets.pointcloud import iter_laz_chunks_laspy
                    chunks = list(iter_laz_chunks_laspy(laz_path, chunk_points=5, max_points=11))
                    self.assertEqual([len(c) for c in chunks], [5, 5, 1])
                    back = read_las(laz_path, max_points=11)
                    self.assertEqual(len(back), 11)
                    np.testing.assert_allclose(back.xyz, cloud.xyz[:11], atol=1e-6)
                    np.testing.assert_array_equal(back.classification, cloud.classification[:11])
                    np.testing.assert_array_equal(back.nir, cloud.nir[:11])
                    self.assertEqual(back.metadata["decompression_backend"], "laspy+lazrs")

    def test_real_laz_roundtrip_with_laspy_lazrs(self):
        status = laz_backend_status()
        if not status["available"]:
            self.skipTest("optional laspy/lazrs not installed")
        import laspy  # type: ignore
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "real.laz"
            header = laspy.LasHeader(point_format=8, version="1.4")
            header.scales = [0.001, 0.001, 0.001]
            header.offsets = [300000.0, 3600000.0, 0.0]
            las = laspy.LasData(header)
            rng = np.random.default_rng(7)
            n = 70
            las.x = 300000 + rng.uniform(0, 100, n)
            las.y = 3600000 + rng.uniform(0, 100, n)
            las.z = 100 + rng.uniform(0, 50, n)
            cls = np.resize(np.array([2, 3, 6, 9], np.uint8), n)
            las.classification = cls
            las.return_number = np.ones(n, np.uint8)
            las.number_of_returns = np.full(n, 2, np.uint8)
            las.gps_time = np.linspace(0, 1, n)
            las.red = rng.integers(0, 65535, n).astype(np.uint16)
            las.green = rng.integers(0, 65535, n).astype(np.uint16)
            las.blue = rng.integers(0, 65535, n).astype(np.uint16)
            las.nir = rng.integers(0, 65535, n).astype(np.uint16)
            las.write(str(p))
            info = las_info(p)
            self.assertTrue(info["compressed"])
            self.assertEqual(info["point_format"], 8)
            cloud = read_las(p, chunk_points=25)
            self.assertEqual(len(cloud), n)
            np.testing.assert_allclose(cloud.xyz[:, 0], las.x, atol=1e-6)
            np.testing.assert_allclose(cloud.xyz[:, 1], las.y, atol=1e-6)
            np.testing.assert_allclose(cloud.xyz[:, 2], las.z, atol=1e-5)
            np.testing.assert_array_equal(cloud.classification, cls)
            np.testing.assert_array_equal(cloud.rgb[:, 0], las.red)
            np.testing.assert_array_equal(cloud.nir, las.nir)
            np.testing.assert_allclose(cloud.gps_time, las.gps_time)
            self.assertEqual(cloud.metadata["decompression_backend"], "laspy+lazrs")
            chunks = list(iter_las_chunks(p, chunk_points=30))
            self.assertEqual([len(c) for c in chunks], [30, 30, 10])
            # ground/surface separation works on real decompressed records
            self.assertEqual(len(cloud.ground()), int((cls == 2).sum()))
            # explicit fallback diagnostic when the optional backend is missing
            from unittest import mock
            with mock.patch("terrain_learning.datasets.pointcloud.laz_backend_status",
                            return_value={"laspy": False, "lazrs": False, "available": False,
                                          "message": "missing"}):
                with self.assertRaises(NotImplementedError) as ctx:
                    read_las(p)
                self.assertIn("laspy", str(ctx.exception))
                self.assertIn("lazrs", str(ctx.exception))

    def test_axis_bug_fixed_and_adaptive_robust_gridding(self):
        pts = []
        exp = np.zeros((10, 10))
        for i in range(10):
            for j in range(10):
                x = (i + 0.5) * 2.0
                z = (j + 0.5) * 2.0
                y = 50.0 + 0.5 * x + 0.25 * z
                pts.append([x, y, z])
                exp[j, i] = y
        pts = np.asarray(pts)
        hf, conf = grid_points_to_heightfield(pts, 0, 100, 10, 10, 2.0, 32628, min_points=1)
        np.testing.assert_allclose(hf.data, exp, atol=1e-5)
        self.assertIn("y=up", hf.metadata["axes"])
        # regression with one gross isolated outlier
        noisy = pts.copy()
        noisy[5, 1] += 500.0
        keep = detect_point_cloud_outliers(noisy, 2.0, sigma=4.0)
        self.assertFalse(keep[5])
        self.assertGreater(keep.mean(), 0.98)
        hfa, ca, diag = adaptive_grid_points_to_heightfield(noisy, 0, 100, 10, 10, 2.0, 32628, min_points=1)
        self.assertEqual(diag["outliers_removed"], 1)
        # the cell whose sole measurement was an outlier stays nodata (no fabrication)
        self.assertTrue(np.isnan(hfa.data[5, 0]))
        finite = np.isfinite(hfa.data)
        self.assertEqual(int((~finite).sum()), 1)
        np.testing.assert_allclose(hfa.data[finite], exp[finite], atol=1e-4)
        self.assertEqual(len(diag["operations"]), 4)
        # explicit LAS axis contract
        src = np.array([[300010.0, 3600020.0, 150.0]])
        local = las_to_local_points(src, 300000.0, 3600100.0)
        np.testing.assert_allclose(local[0], [10.0, 150.0, 80.0])
        # merging overlapping tiles keeps confidence-weighted no seams
        hf1 = Heightfield(5, 5, 0.0, 10.0, 2.0, 32628, np.full((5, 5), 10.0, np.float32))
        hf2 = Heightfield(5, 5, 4.0, 10.0, 2.0, 32628, np.full((5, 5), 12.0, np.float32))
        merged, mconf, mdiag = merge_heightfield_tiles(
            [(hf1, np.ones((5, 5), np.float32)), (hf2, np.ones((5, 5), np.float32))],
            (0.0, 0.0, 14.0, 10.0), 2.0, 32628, feather_m=2.0)
        self.assertEqual(merged.width, 7)
        self.assertTrue(np.isfinite(merged.data[2, 2]))
        self.assertAlmostEqual(float(np.nanmean(merged.data)), 11.0, delta=1.0)

    def test_ground_surface_separation(self):
        # two returns per location: ground at y=100, building/vegetation above
        rng = np.random.default_rng(1)
        n_ground = 60
        ground_xyz = np.column_stack([rng.uniform(300000, 300080, n_ground),
                                      rng.uniform(3600000, 3600080, n_ground), np.full(n_ground, 100.0)])
        above = ground_xyz[:30].copy(); above[:, 2] = 120.0
        xyz = np.concatenate([ground_xyz, above], axis=0)
        cls = np.concatenate([np.full(n_ground, 2, np.uint8), np.full(30, 6, np.uint8)])
        cloud = PointCloud(xyz, cls, np.ones(len(xyz), np.uint16), np.ones(len(xyz), np.uint8),
                           np.ones(len(xyz), np.uint8), metadata={"epsg": 3763})
        sem = grid_lidar_semantics(cloud, 300000.0, 3600080.0, 8, 8, 10.0, 3763,
                                   adaptive=False, min_points=1)
        g = sem["ground_dtm"]["heightfield"].data
        s = sem["surface_dsm"]["heightfield"].data
        both = np.isfinite(g) & np.isfinite(s)
        self.assertTrue(both.any())
        np.testing.assert_allclose(g[both], 100.0, atol=1e-5)
        self.assertTrue(np.all(s[both] >= 100.0))
        self.assertGreater(float(np.nanmax(s)), float(np.nanmax(g)))
        self.assertIn("ground class 2", sem["ground_dtm"]["heightfield"].metadata["semantic_source"])
        self.assertIn("not bare-earth", sem["above_ground"]["heightfield"].metadata["semantic_source"])


class TestDGTWorkflow(unittest.TestCase):
    def test_registry_entry_and_request_validation(self):
        entry = dgt_registry_entry()
        self.assertEqual(validate_entry(entry), [])
        reg = default_registry()
        self.assertIn("dgt_lidar_mainland", {e["id"] for e in reg["entries"]})
        self.assertIn("continental", entry["limitations"][0].lower())
        req = DgtImportRequest(bounds_wgs84=(-9.0, 38.5, -8.9, 38.6), products=("MDT",), resolution_m=2.0)
        info = req.validate()
        self.assertAlmostEqual(info["products"], ["MDT"]) if False else self.assertEqual(info["products"], ["MDT"])
        with self.assertRaises(ValueError):
            DgtImportRequest(bounds_wgs84=None, bounds_utm=None).validate()
        with self.assertRaises(ValueError):
            DgtImportRequest(bounds_wgs84=(-9, 38, -8.9, 38.1), products=("MDT",), resolution_m=1.0).validate()
        with self.assertRaises(ValueError):
            DgtImportRequest(bounds_wgs84=(-9, 38, -8.9, 38.1), products=("LAZ",), max_download_bytes=0).validate()
        with self.assertRaises(ValueError):
            DgtImportRequest(bounds_wgs84=(-10.0, 36.8, -6.0, 42.5), products=("LAZ",)).validate()
        self.assertEqual(set(DGT_PRODUCTS), {"LAZ", "MDT", "MDS"})
        self.assertEqual(DGT_PRODUCTS["LAZ"]["density_points_per_m2"], 10.0)

    def test_plan_budget_and_explicit_local_import(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            src = td / "src"
            src.mkdir()
            f_mdt = src / "tile1_MDT_2m.tif"; f_mdt.write_bytes(b"fake-mdt-bytes")
            f_mds = src / "tile1_MDS_2m.tif"; f_mds.write_bytes(b"fake-mds-bytes-longer")
            f_out = src / "tile2_MDT_2m.tif"; f_out.write_bytes(b"outside-bounds")
            catalog = [
                {"id": "tile1", "bounds_wgs84": [-9.2, 38.6, -9.0, 38.8],
                 "products": {"MDT": {"2.0": {"path": str(f_mdt), "size_bytes": f_mdt.stat().st_size,
                                              "sha256": __import__("hashlib").sha256(f_mdt.read_bytes()).hexdigest()}},
                              "MDS": {"2.0": {"path": str(f_mds), "size_bytes": f_mds.stat().st_size}}}},
                {"id": "tile2", "bounds_wgs84": [-8.0, 39.5, -7.8, 39.7],
                 "products": {"MDT": {"2.0": {"path": str(f_out), "size_bytes": f_out.stat().st_size}}}},
            ]
            req = DgtImportRequest(bounds_wgs84=(-9.1, 38.65, -9.05, 38.7), products=("MDT", "MDS"),
                                   resolution_m=2.0, max_download_bytes=1000)
            plan = plan_dgt_import(req, catalog)
            self.assertEqual(plan["tile_count"], 1)
            self.assertEqual(plan["file_count"], 2)
            self.assertLessEqual(plan["estimated_bytes"], 1000)
            self.assertIn("DGT", plan["licence"] + plan["attribution"])
            dry = execute_dgt_import(plan, td / "dest", dry_run=True)
            self.assertTrue(dry["dry_run"])
            self.assertFalse((td / "dest").exists())
            # budget cap enforced at plan time
            req_small = DgtImportRequest(bounds_wgs84=(-9.1, 38.65, -9.05, 38.7), products=("MDT", "MDS"),
                                         resolution_m=2.0, max_download_bytes=5)
            with self.assertRaises(ValueError):
                plan_dgt_import(req_small, catalog)
            # explicit import copies only selected files, verifies metadata
            manifest = {"schema_version": 1, "name": "test", "entries": [dgt_registry_entry()]}
            prov = execute_dgt_import(plan, td / "dest", manifest=manifest,
                                       registry_path=td / "registry.json")
            self.assertEqual(len(prov["files"]), 2)
            self.assertEqual(prov["total_bytes"], f_mdt.stat().st_size + f_mds.stat().st_size)
            self.assertTrue((td / "dest" / "import_provenance.json").exists())
            self.assertEqual(manifest["entries"][0]["processing_status"], "imported")
            self.assertEqual(len(manifest["entries"][0]["files"]), 2)
            self.assertTrue((td / "registry.json").exists())
            # corrupting an output cache checksum is detectable via recorded digest
            self.assertTrue(all(len(f["sha256"]) == 64 for f in prov["files"]))


    def test_stac_catalog_parsing_and_public_endpoint_metadata(self):
        from terrain_learning.datasets.dgt_lidar import (
            DGT_DOWNLOAD_PORTAL, DGT_STAC_API, parse_dgt_stac_response,
        )
        self.assertIn("cdd.dgterritorio.gov.pt", DGT_DOWNLOAD_PORTAL)
        self.assertIn("/dgt-be/v1", DGT_STAC_API)
        payload = {"context": {"matched": 3}, "features": [
            {"id": "MDT-2m-110196-07-2024", "collection": "MDT-2m",
             "bbox": [-9.1680734, 38.7178964, -9.156447, 38.7270043],
             "properties": {"file:size": 1001129, "datetime": "2025-04-02T00:00:00Z",
                            "proj:projjson": {"id": {"authority": "EPSG", "code": 3763}},
                            "proj:bbox": [30000.0, -120000.0, 31000.0, -119000.0]},
             "assets": {"data": {"href": "https://example.invalid/mdt.tif", "type": "image/tiff"}}},
            {"id": "MDS-2m-110196-07-2024", "collection": "MDS-2m",
             "bbox": [-9.1680734, 38.7178964, -9.156447, 38.7270043],
             "properties": {"file:size": 1002000, "datetime": "2025-04-02T00:00:00Z",
                            "proj:projjson": {"id": {"authority": "EPSG", "code": 3763}}},
             "assets": {"data": {"href": "https://example.invalid/mds.tif"}}},
            {"id": "MDT-2m-999999-07-2024", "collection": "MDT-2m",
             "bbox": [-8.0, 39.5, -7.9, 39.6],
             "properties": {"file:size": 5},
             "assets": {"data": {"href": "https://example.invalid/out.tif"}}},
        ]}
        tiles, meta = parse_dgt_stac_response(payload, products=("MDT", "MDS"), resolution_m=2.0)
        self.assertEqual(len(tiles), 2)
        byid = {t["id"]: t for t in tiles}
        self.assertIn("110196-07-2024", byid)
        tile = byid["110196-07-2024"]
        self.assertEqual(set(tile["products"].keys()), {"MDT", "MDS"})
        self.assertEqual(tile["products"]["MDT"]["2.0"]["size_bytes"], 1001129)
        self.assertEqual(tile["metadata"]["crs_epsg"], 3763)
        self.assertEqual(tile["metadata"]["licence"], "CC-BY-4.0")
        self.assertEqual(tile["metadata"]["stac_bbox_native"][0], 30000.0)
        req = DgtImportRequest(bounds_wgs84=(-9.17, 38.72, -9.16, 38.73),
                               products=("MDT", "MDS"), resolution_m=2.0,
                               max_download_bytes=5_000_000)
        plan = plan_dgt_import(req, tiles)
        self.assertEqual(plan["file_count"], 2)  # only the intersecting tile


class TestGroundTruthGeometry(unittest.TestCase):
    def test_plane_sphere_like_closed_sdf_and_open_unsigned(self):
        cube = _cube_mesh(0.0, 2.0)
        field = TriangulatedField(cube, closed=True)
        self.assertEqual(field.field_class, "EXACT_SDF")
        self.assertTrue(field.validation["watertight"])
        pts = np.array([[1.0, 1.0, 1.0], [2.5, 1.0, 1.0], [-0.5, 1.0, 1.0], [1.0, 3.0, 1.0]])
        vals = field.evaluate(pts)
        self.assertAlmostEqual(vals[0], -1.0, places=5)
        self.assertAlmostEqual(vals[1], 0.5, places=5)
        self.assertAlmostEqual(vals[2], 0.5, places=5)
        self.assertAlmostEqual(vals[3], 1.0, places=5)
        vals2, meta = signed_distance_to_mesh(cube, pts, closed=True)
        np.testing.assert_allclose(vals2, vals)
        self.assertIn("exact", meta["note"].lower())
        # open patch: unsigned only, never exact signed
        open_mesh = TriangleMesh(cube.vertices, cube.faces[:2])
        open_field = TriangulatedField(open_mesh, closed=False)
        self.assertNotEqual(open_field.field_class, "EXACT_SDF")
        self.assertEqual(open_field.target_type, "unsigned_distance")
        uv = open_field.evaluate(pts)
        self.assertTrue(np.all(uv >= 0.0))
        self.assertIn("unsigned", open_field.metadata["note"].lower())
        # watertight validation rejects open mesh for signed classification
        self.assertFalse(validate_watertight_mesh(open_mesh)["watertight"])
        with self.assertRaises(ValueError):
            TriangulatedField(open_mesh, closed=True)

    def test_bvh_matches_brute_force_and_normals(self):
        cube = _cube_mesh(0.0, 2.0)
        bvh = TriangleBVH(cube, leaf_size=3)
        rng = np.random.default_rng(0)
        q = rng.uniform(-1.0, 3.0, (30, 3))
        d, cp, faces = bvh.closest_points(q)
        v = cube.vertices[cube.faces]
        from terrain_learning.datasets.geometry import closest_points_on_triangles
        for i in range(q.shape[0]):
            cps = []
            for tri in v:
                c, d2 = closest_points_on_triangles(q[i], tri[0:1], tri[1:2], tri[2:3])
                cps.append(c[0])
            bd = float(np.min(np.linalg.norm(np.asarray(cps) - q[i], axis=1)))
            self.assertAlmostEqual(float(d[i]), bd, places=8)
        vn = vertex_normals(cube)
        np.testing.assert_allclose(np.linalg.norm(vn, axis=1), 1.0, atol=1e-6)
        # inside test
        self.assertTrue(points_inside_mesh(cube, np.array([[1.0, 1.0, 1.0]]))[0])
        self.assertFalse(points_inside_mesh(cube, np.array([[3.0, 1.0, 1.0]]))[0])

    def test_analytic_sphere_box_and_terrain_feature_signs(self):
        sphere = _uv_sphere(1.0, nlat=12, nlon=20)
        val = validate_watertight_mesh(sphere)
        self.assertTrue(val["watertight"])
        sf = TriangulatedField(sphere, closed=True)
        pts = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        got = sf.evaluate(pts)
        analytic = np.array([-1.0, float(np.linalg.norm(pts[1]) - 1.0), 1.0, 0.0])
        # closed triangulated sphere approximates the analytic sphere within
        # the mesh discretisation (12x20 lat/long => < 0.06 radius)
        self.assertLess(float(np.max(np.abs(got - analytic))), 0.06)
        # heightfield terrain kinds: exact closed terrain SDF sign + ridge,
        # valley and cliff preservation (no fabricated underground caves)
        for kind in ("ridge", "valley", "cliff"):
            hf = _synth_hf(kind=kind, px=1.0)
            mesh, info = adaptive_terrain_mesh(hf, max_depth=2, error_tolerance_m=1.0)
            bottom = float(np.nanmin(hf.data) - 10.0)
            solid, sinfo = close_terrain_solid(mesh, bottom)
            self.assertTrue(sinfo["watertight"], kind)
            field = TriangulatedField(solid, closed=True)
            x0, z0 = 0.5 * hf.extent_x, 0.5 * hf.extent_z
            h = float(hf.sample(np.array(x0), np.array(z0)))
            above = field.evaluate(np.array([[x0, h + 5.0, z0]]))[0]
            below = field.evaluate(np.array([[x0, bottom + 2.0, z0]]))[0]
            self.assertGreater(above, 0.0, kind)
            self.assertLess(below, 0.0, kind)
            self.assertEqual(field.field_class, "EXACT_SDF")

    def test_adaptive_triangulation_and_terrain_exact_sdf(self):
        plane = _synth_hf(kind="plane")
        hill = _synth_hf(kind="hill")
        # localized bump: only the bump region refines while flat areas stay coarse
        w = h = 24; px = 2.0
        xs = (np.arange(w) + 0.5) * px; zs = (np.arange(h) + 0.5) * px
        gx, gz = np.meshgrid(xs, zs)
        Hb = 30.0 + 25.0 * np.exp(-((gx - 14.0) ** 2 + (gz - 14.0) ** 2) / (2.0 * 5.0 ** 2))
        bump_hf = Heightfield(w, h, 0, h * px, px, 32628, Hb.astype(np.float32))
        mask_local = np.zeros((h, w), dtype=bool); mask_local[0:10, 0:12] = True
        mp, ip = adaptive_terrain_mesh(plane, max_depth=3, error_tolerance_m=0.2)
        mh, ih = adaptive_terrain_mesh(plane, max_depth=4, error_tolerance_m=1e9,
                                       feature_masks={"ridge": mask_local}, feature_threshold=0.5)
        self.assertLess(len(mp.faces), len(mh.faces), "planar terrain must use fewer triangles than locally refined terrain")
        self.assertGreater(ih["hanging_vertices"], 0)
        hill = bump_hf
        solid, sinfo = close_terrain_solid(mh, -50.0)
        self.assertTrue(sinfo["watertight"])
        field = TriangulatedField(solid, closed=True)
        # points below/above the terrain solid
        below = np.array([[12.0, -10.0, 12.0]])
        above = np.array([[12.0, 250.0, 12.0]])
        db = field.evaluate(below)[0]
        da = field.evaluate(above)[0]
        self.assertLess(db, 0.0)
        self.assertGreater(da, 0.0)
        # error comparison metric is measured honestly
        cmp = compare_approx_vs_triangulated(hill, n_queries=40, seed=1, max_depth=2, error_tolerance_m=1.0)
        self.assertGreater(cmp["queries"], 10)
        self.assertGreater(cmp["approx_vs_triangulated_mae_m"], 0.0)
        self.assertFalse(cmp["mesh"]["crack_free"] is False)

    def test_triangulated_ground_truth_samples_semantics(self):
        hf = _synth_hf(kind="hill")
        samples, field, info = triangulated_terrain_ground_truth(
            hf, "syn", "train", closed=True, max_depth=2, error_tolerance_m=2.0,
            seed=0, n_surface=40, n_near=30, n_interior=10, n_exterior=10, n_uniform=10)
        self.assertEqual(field.field_class, "EXACT_SDF")
        self.assertTrue(np.all(samples.target_type == "exact_sdf"))
        self.assertTrue(np.all(samples.field_class == "EXACT_SDF"))
        self.assertGreater(len(samples), 40)
        v, meta = signed_distance_to_mesh(field.mesh, np.array([[12.0, 80.0, 12.0]]), closed=True)
        self.assertGreater(v[0], 0.0)
        # open variant is unsigned / not exact
        samples_o, field_o, info_o = triangulated_terrain_ground_truth(
            hf, "syn", "train", closed=False, max_depth=2, error_tolerance_m=2.0,
            seed=0, n_surface=20, n_near=10, n_interior=0, n_exterior=0, n_uniform=0)
        self.assertEqual(field_o.field_class, "UNKNOWN_DISTANCE_FIELD")
        self.assertTrue(np.all(samples_o.targets >= 0.0))
        self.assertIn("unsigned_distance", set(samples_o.target_type.tolist()))


class TestGeomorphologyAndHydrology(unittest.TestCase):
    def test_plane_and_hill_features(self):
        plane = _synth_hf(kind="plane")
        pf = compute_scale_features(plane, 4.0)
        expected_slope = math.degrees(math.atan(math.hypot(0.2, 0.1)))
        valid = np.isfinite(pf["slope_deg"])
        self.assertTrue(valid.any())
        self.assertAlmostEqual(float(np.nanmean(pf["slope_deg"])), expected_slope, places=3)
        expected_aspect = (math.degrees(math.atan2(-0.2, 0.1)) + 360.0) % 360.0
        self.assertAlmostEqual(float(np.nanmean(pf["aspect_deg"])), expected_aspect, places=3)
        for key in ("profile_curvature", "plan_curvature", "mean_curvature", "gaussian_curvature"):
            self.assertLess(float(np.nanmax(np.abs(pf[key]))), 1e-4)
        hill = _synth_hf(kind="hill")
        geo = extract_geomorphology(hill, scales_m=(1.0, 2.0, 5.0, 10.0))
        summary = geomorphology_summary(geo)
        json.dumps(summary)
        self.assertIn("mountain_peaks", geo["masks"])
        self.assertGreater(int(geo["masks"]["mountain_peaks"].sum()), 0)
        self.assertGreater(float(np.nanmax(np.abs(geo["primary_features"]["mean_curvature"]))), 1e-5)
        self.assertIn("derived", geo["provenance"]["source"])
        self.assertTrue(any(v["resolution_limited"] for v in geo["scale_metadata"].values()))
        # synthetic ridge/valley/cliff mask responses
        ridge_geo = extract_geomorphology(_synth_hf(kind="ridge"), scales_m=(2.0, 4.0), primary_scale_m=2.0)
        valley_geo = extract_geomorphology(_synth_hf(kind="valley"), scales_m=(2.0, 4.0), primary_scale_m=2.0)
        self.assertGreater(int(ridge_geo["masks"]["mountain_ridges"].sum()), 0)
        self.assertGreater(int(valley_geo["masks"]["valleys"].sum()), 0)
        cliff_geo = extract_geomorphology(_synth_hf(kind="cliff", px=1.0), scales_m=(2.0,), primary_scale_m=2.0,
                                          cliff_slope_deg=35.0)
        self.assertGreater(int(cliff_geo["masks"]["cliffs"].sum()), 0)

    def test_nodata_boundaries_and_hydrology(self):
        hf = _synth_hf(kind="plane")
        hole = hf.data.copy(); hole[12, 12] = np.nan
        hf_hole = Heightfield(hf.width, hf.height, hf.origin_e, hf.origin_n, hf.pixel_size, hf.epsg, hole)
        f = compute_scale_features(hf_hole, 4.0)
        self.assertTrue(np.isnan(f["slope_deg"][12, 12]))
        self.assertTrue(np.isnan(f["mean_curvature"][12, 12]))
        direction = d8_flow_direction(hf)
        self.assertTrue(set(np.unique(direction).tolist()).issubset({0, 1, 2, 4, 8, 16, 32, 64, 128}))
        flow = d8_flow_accumulation(direction, np.isfinite(hf.data), pixel_size_m=hf.pixel_size)
        self.assertAlmostEqual(float(flow["accumulation_cells"].max()), float(hf.width * hf.height))
        self.assertTrue(np.allclose(flow["accumulation_area_m2"], flow["accumulation_cells"] * hf.pixel_size ** 2))
        hydro = extract_hydrology(hf, channel_threshold_cells=20.0)
        self.assertGreater(int(hydro["channel_mask"].sum()), 0)
        self.assertEqual(hydro["sink_count"], 1)
        self.assertGreater(float(hydro["accumulation_area_m2"].max()), 0.0)
        # threshold effect
        hydro2 = extract_hydrology(hf, channel_threshold_cells=400.0)
        self.assertLess(int(hydro2["channel_mask"].sum()), int(hydro["channel_mask"].sum()))


class TestSamplingAndDatasetQuality(unittest.TestCase):
    def test_resolution_aware_bands_and_categories(self):
        b_fine = resolution_aware_bands(0.5)
        b_coarse = resolution_aware_bands(30.0)
        self.assertIn(1.0, b_fine)
        self.assertNotIn(1.0, b_coarse)
        self.assertGreater(b_coarse[-1], b_fine[-1])
        hf = _synth_hf(kind="hill")
        geo = extract_geomorphology(hf, scales_m=(2.0, 4.0), primary_scale_m=2.0)
        s = heightfield_ground_truth(
            hf, "syn", "train", n_surface=60, n_near=60, n_interior=15, n_exterior=15,
            n_uniform=20, seed=3, n_surface_curvature=15,
            feature_masks={"mountain_ridges": geo["masks"]["mountain_ridges"],
                           "valleys": geo["masks"]["valleys"],
                           "cliffs": geo["masks"]["cliffs"]},
            feature_counts={"mountain_ridges": 12, "valleys": 8, "cliffs": 6},
            n_adaptive_error=10, n_adaptive_uncertainty=10,
            adaptive_error_map=np.abs(np.gradient(hf.data.astype(float))[1]),
        )
        cats = set(s.category.tolist())
        self.assertIn("surface", cats)
        self.assertIn("surface_curvature", cats)
        self.assertTrue(any(c.startswith("near_") for c in cats))
        self.assertIn("ridge", cats)
        self.assertIn("uniform_stratified", cats)
        self.assertIn("adaptive_error", cats)
        self.assertEqual(len(s.category), len(s))
        rep = dataset_quality_report(s)
        self.assertEqual(rep["counts"]["total"], len(s))
        self.assertGreater(rep["distributions"]["confidence"]["count"], 0)
        self.assertEqual(rep["source"]["region"], "syn")
        self.assertGreater(rep["distributions"]["normal_quality"]["normal_samples"], 50)
        self.assertIn("sampling_configuration", rep)
        with tempfile.TemporaryDirectory() as td:
            art = save_dataset_quality_report(s, td)
            self.assertTrue(Path(art["json"]).exists())
            self.assertTrue(Path(art["heatmaps"]["sample_density"]).exists())
            self.assertTrue(Path(art["heatmaps"]["distance_distribution"]).exists())
        # roundtrip category/curvature
        with tempfile.TemporaryDirectory() as td:
            p = s.save(Path(td) / "s.npz")
            back = SampleSet.load(p)
            np.testing.assert_array_equal(back.category, s.category)
            np.testing.assert_allclose(back.curvature, s.curvature)

    def test_sampler_feature_mixtures_and_cache_keys(self):
        hf = _synth_hf(kind="hill")
        s = heightfield_ground_truth(hf, "syn", "train", n_surface=80, n_near=60, n_interior=10,
                                     n_exterior=10, n_uniform=20, seed=1,
                                     n_surface_curvature=20)
        from terrain_learning.training.sampler import Sampler, coverage_floor_indices
        sampler = Sampler(s, strategy="mixed", seed=2, coverage_cell_m=10.0, mixture={
            "uniform": 0.2, "surface": 0.2, "feature": 0.2, "ridge": 0.05,
            "spatial": 0.2, "error": 0.1, "uncertainty": 0.05})
        sampler.update_signals(error=np.abs(s.targets), uncertainty=np.ones(len(s)))
        b = sampler.draw(96)
        self.assertEqual(b.points.shape, (96, 3))
        self.assertTrue(np.all(np.isfinite(b.points)))
        # feature weights are reflected in realised batch weights
        self.assertTrue(np.all(b.feature_weight > 0))
        self.assertGreater(float(b.feature_weight.max()), float(b.feature_weight.min()))
        # coverage floor representatives from distinct cells
        idx = coverage_floor_indices(s.points, 10.0, 1, np.random.default_rng(0))
        cells = {tuple(c) for c in np.floor(s.points[:, [0, 2]] / 10.0).astype(int)}
        picked = {tuple(c) for c in np.floor(s.points[idx][:, [0, 2]] / 10.0).astype(int)}
        self.assertEqual(cells, picked)
        # fingerprint changes with seed/config/version components
        base = sampling_fingerprint("madeira_central", "train", {"surface": 10}, seed=1,
                                    val_box=(0, 0, 10, 10), buffer_m=1.0, sample_box_local=None,
                                    exclude_box_local=None, exclude_buffer_m=0.0)
        changed_seed = sampling_fingerprint("madeira_central", "train", {"surface": 10}, seed=2,
                                            val_box=(0, 0, 10, 10), buffer_m=1.0, sample_box_local=None,
                                            exclude_box_local=None, exclude_buffer_m=0.0)
        changed_feat = sampling_fingerprint("madeira_central", "train", {"surface": 10}, seed=1,
                                            val_box=(0, 0, 10, 10), buffer_m=1.0, sample_box_local=None,
                                            exclude_box_local=None, exclude_buffer_m=0.0,
                                            feature_config={"scales_m": [1, 2]})
        self.assertNotEqual(base["fingerprint"], changed_seed["fingerprint"])
        self.assertNotEqual(base["fingerprint"], changed_feat["fingerprint"])
        self.assertIn("source_sha256", base["components"])
        self.assertIn("sampling_algorithm_version", base["components"])


class TestHierarchicalModelAndLosses(unittest.TestCase):
    def _samples(self, n=80):
        rng = np.random.default_rng(0)
        dmin = np.array([0.0, 0.0, 0.0]); dmax = np.array([100.0, 50.0, 100.0])
        p = dmin + rng.random((n, 3)) * (dmax - dmin)
        h = 25.0 + 0.05 * p[:, 0]
        return SampleSet(points=p, targets=p[:, 1] - h, target_type=np.full(n, "exact_sdf"),
                         confidence=np.ones(n, np.float32), provenance=np.full(n, "simulated"),
                         region=np.full(n, "toy"), split=np.full(n, "train"),
                         eikonal_weight=np.ones(n, np.float32),
                         normal_weight=np.ones(n, np.float32),
                         normals=np.tile([0.0, 1.0, 0.0], (n, 1)).astype(np.float32),
                         metadata={"domain_min": dmin.tolist(), "domain_max": dmax.tolist()},
                         category=np.full(n, "surface"), curvature=np.zeros(n, np.float32))

    def _model(self):
        from terrain_learning.models.hierarchical import HierarchicalNeuralSdf
        cfg = {
            "global": {"mlp": {"width": 10, "depth_hidden": 1}, "fourier": {"num_frequencies": 2}},
            "medium": {"mlp": {"width": 8, "depth_hidden": 1}, "fourier": {"num_frequencies": 2}},
            "fine": {"mlp": {"width": 8, "depth_hidden": 1}, "encoding": "fourier_hash",
                     "fourier": {"num_frequencies": 1},
                     "hash": {"num_levels": 2, "base_resolution": 4, "max_resolution": 8,
                              "features_per_level": 2, "table_size": 32}},
        }
        return HierarchicalNeuralSdf(cfg, [0.0, 0.0, 0.0], [100.0, 50.0, 100.0])

    def test_hierarchical_forward_gradients_stages_export(self):
        from terrain_learning.models.hierarchical import train_hierarchical_progressive
        from terrain_learning.training.losses import LossConfig
        from terrain_learning.training.sampler import Sampler
        from terrain_learning.training.metrics import finite_difference_gradient
        from terrain_learning.export.tslm import export_model, eval_tslm
        s = self._samples()
        m = self._model()
        self.assertEqual(set(m.branches.keys()), {"global", "medium", "fine"})
        d, g = m.forward(s.points[:8], need_grad=True)
        np.testing.assert_allclose(d.data, m.eval_numpy(s.points[:8]), atol=1e-6)
        fd = finite_difference_gradient(m, s.points[:8], 0.01)
        self.assertLess(float(np.max(np.abs(g.data - fd))), 1e-3)
        # analytic Lipschitz bound covers random gradients
        rng = np.random.default_rng(2)
        q = rng.uniform([0, 0, 0], [100, 50, 100], (30, 3))
        fdg = np.stack([(m.eval_numpy(q + np.eye(3)[a] * 0.01) - m.eval_numpy(q - np.eye(3)[a] * 0.01)) / 0.02 for a in range(3)], axis=1)
        self.assertLessEqual(float(np.linalg.norm(fdg, axis=1).max()), m.analytic_lipschitz_bound() + 1e-3)
        # stages freeze / unfreeze branches
        st = m.set_stage("global")
        self.assertEqual(st["trainable"], ["global"])
        self.assertFalse(any(p.requires_grad for p in list(m.branches["medium"].parameters())))
        st = m.set_stage("joint")
        self.assertTrue(all(p.requires_grad for p in m.parameters()))
        # amplitudes bound residuals
        bv = m.branch_values(s.points)
        self.assertLessEqual(float(np.abs(bv["medium"]).max()), m.branch_amplitudes["medium"] + 1e-6)
        self.assertLessEqual(float(np.abs(bv["fine"]).max()), m.branch_amplitudes["fine"] + 1e-6)
        # progressive training + checkpoint + export
        lc = LossConfig(lambda_sdf=1.0, lambda_eikonal=0.02, lambda_normal=0.02,
                        lambda_surface=0.1, lambda_feature=0.05, lambda_multiscale=0.02,
                        lambda_topology=0.02, lambda_curvature=0.01,
                        lambda_gradient_consistency=0.02, distance_scale=50.0)
        smp = Sampler(s, strategy="mixed", seed=1)
        with tempfile.TemporaryDirectory() as td:
            hist = train_hierarchical_progressive(
                m, smp, lc, stages=("global", "medium", "fine", "joint"), stage_steps=2,
                batch_size=24, optim_cfg={"lr": 0.005}, eval_every=50, log_every=50,
                checkpoint_dir=td, resume_from=str(Path(td) / "stage_global.npz") if False else None)
            self.assertEqual(hist["order"], ["global", "medium", "fine", "joint"])
            self.assertTrue((Path(td) / "final.npz").exists())
            p = Path(td) / "hier.tslm"
            export_model(m, p, "hier_test")
            q = s.points[:12]
            np.testing.assert_allclose(eval_tslm(str(p), q), m.eval_numpy(q), atol=1e-4)
        # extended loss keys finite
        from terrain_learning.training.losses import compute_losses
        b = smp.draw(32)
        bd = compute_losses(m, b, lc, need_grad=True)
        for key in ("sdf", "eikonal", "normal", "surface", "feature", "curvature",
                    "multiscale", "gradient_consistency", "topology", "total"):
            self.assertIn(key, bd.values)
            if key != "total":
                self.assertTrue(np.isfinite(bd.values[key]))
            self.assertTrue(np.isfinite(bd.values[key]))

    def test_lod_validation_report(self):
        from terrain_learning.lod.hierarchy import validate_lod_hierarchy, write_lod_validation_report
        hf = _synth_hf(kind="hill")
        fine = _HeightModel(hf, (1.0, 0.0))
        coarse = _HeightModel(hf, (1.0, 1.0))
        bmin = fine.bounds_min; bmax = fine.bounds_max
        rep = validate_lod_hierarchy({0: fine, 1: coarse}, hf, bmin, bmax, grid_size=12, region_id="syn")
        self.assertIn("levels", rep)
        for lvl in ("0", "1"):
            r = rep["levels"][lvl]
            for key in ("missing_peaks", "collapsed_ridges", "disconnected_valleys",
                        "disappearing_channels", "surface_holes", "normal_discontinuities", "checks"):
                self.assertIn(key, r)
        tr = rep["transitions"]["0->1"]
        self.assertTrue(tr["available"])
        self.assertIn("transition_popping", tr)
        self.assertIn("abrupt_geometry_change", tr)
        with tempfile.TemporaryDirectory() as td:
            out = write_lod_validation_report(rep, td)
            self.assertTrue(Path(out["json"]).exists())
            self.assertTrue(Path(out["markdown"]).exists())


class TestVerticalAndNonRigidAlignment(unittest.TestCase):
    def test_utm_and_pt_tm06_inverse_and_geoid_heightfield_conversion(self):
        from terrain_learning.datasets.vector import utm_forward
        from terrain_learning.datasets.vertical import (
            PT_TM06_LAT0, PT_TM06_LON0, GeoidGrid, convert_heightfield_vertical,
            convert_pointcloud_vertical, pt_tm06_inverse, transverse_mercator_forward,
            utm_inverse,
        )
        for lat, lon, zone in [(32.7586, -16.9422, 28), (38.79, -9.39, 29)]:
            e, n = utm_forward(lat, lon, zone)
            la, lo = utm_inverse(e, n, zone)
            self.assertAlmostEqual(float(la), lat, places=7)
            self.assertAlmostEqual(float(lo), lon, places=7)
        la0, lo0 = pt_tm06_inverse(0.0, 0.0)
        self.assertAlmostEqual(float(la0), PT_TM06_LAT0, places=4)
        self.assertAlmostEqual(float(lo0), PT_TM06_LON0, places=4)
        e_tm, n_tm = transverse_mercator_forward(38.79, -9.39, lat0_deg=PT_TM06_LAT0,
                                                 lon0_deg=PT_TM06_LON0, k0=1.0,
                                                 inv_f=298.257222101, false_e=0.0, false_n=0.0)
        la_tm, lo_tm = pt_tm06_inverse(e_tm, n_tm)
        self.assertAlmostEqual(float(la_tm), 38.79, places=6)
        self.assertAlmostEqual(float(lo_tm), -9.39, places=6)
        # projected geoid plane covering synthetic heightfield
        hf = Heightfield(5, 4, 300000.0, 3600100.0, 10.0, 32628,
                         np.full((4, 5), 100.0, np.float32),
                         {"vertical_reference": "ellipsoidal WGS84 height"})
        geoid = GeoidGrid.plane(kind="projected", refs=(300000.0, 3599900.0, 300100.0, 3600100.0),
                                n0=50.0, grad=(0.01, -0.02), n=11)
        out, rep = convert_heightfield_vertical(hf, geoid, target_reference="orthometric EGM2008")
        self.assertEqual(rep["direction"], "ellipsoidal_to_orthometric")
        self.assertIn("H_orth = h_ell - N", rep["formula"])
        self.assertEqual(out.metadata["vertical_reference"], "orthometric EGM2008")
        self.assertEqual(out.metadata["original_vertical_reference"], "ellipsoidal WGS84 height")
        expected_N = geoid.sample_projected(
            hf.origin_e + (np.arange(5) + 0.5)[None, :] * 10.0,
            hf.origin_n - (np.arange(4) + 0.5)[:, None] * 10.0)
        np.testing.assert_allclose(out.data, 100.0 - expected_N, atol=1e-5)
        back, rep2 = convert_heightfield_vertical(
            out, geoid, source_reference="orthometric EGM2008",
            target_reference="ellipsoidal WGS84 height")
        np.testing.assert_allclose(back.data, hf.data, atol=1e-5)
        # geographic geoid grid over the UTM footprint
        e0, e1 = hf.origin_e, hf.origin_e + hf.extent_x
        n0_, n1_ = hf.origin_n - hf.extent_z, hf.origin_n
        lats, lons = [], []
        for e in (e0, e1):
            for n in (n0_, n1_):
                la, lo = utm_inverse(e, n, 28)
                lats.append(la); lons.append(lo)
        geoid_geo = GeoidGrid.from_latlon(
            np.linspace(min(lats), max(lats), 9), np.linspace(min(lons), max(lons), 9),
            np.full((9, 9), 55.0))
        out_geo, rep_geo = convert_heightfield_vertical(
            hf, geoid_geo, target_reference="orthometric EGM2008")
        np.testing.assert_allclose(out_geo.data, 45.0, atol=0.1)
        # incompatible references require explicit direction
        with self.assertRaises(ValueError):
            convert_heightfield_vertical(hf, geoid, source_reference="weird datum",
                                         target_reference="other weird datum")
        # point cloud conversion preserves layout/attributes
        cloud = PointCloud(np.array([[300050.0, 3600050.0, 100.0]]), np.array([2], np.uint8),
                           np.ones(1, np.uint16), np.ones(1, np.uint8), np.ones(1, np.uint8),
                           vertical_reference="ellipsoidal WGS84 height", metadata={"epsg": 32628})
        c2, info = convert_pointcloud_vertical(cloud, geoid, target_reference="orthometric EGM2008")
        N0 = geoid.sample_projected(np.array([300050.0]), np.array([3600050.0]))[0]
        self.assertAlmostEqual(float(c2.xyz[0, 2]), 100.0 - N0, places=6)
        self.assertEqual(c2.vertical_reference, "orthometric EGM2008")
        self.assertEqual(info["direction"], "ellipsoidal_to_orthometric")

    def test_non_rigid_rbf_warp_and_target_scaling_caveat(self):
        from terrain_learning.datasets.alignment import NonRigidWarp
        rng = np.random.default_rng(0)
        src = rng.uniform(0, 100, (40, 3))
        true = np.column_stack([src[:, 0] + 2 + 0.02 * src[:, 2],
                                src[:, 1] + 1 + 0.01 * src[:, 0],
                                src[:, 2] - 1])
        w = NonRigidWarp.fit(src, true, length_scale=40.0, smoothing=1e-8)
        self.assertLess(w.fit_residual_max_m, 1e-4)
        np.testing.assert_allclose(w.transform(src), true, atol=1e-3)
        t = NonRigidWarp.translation([3.0, 4.0, 5.0])
        np.testing.assert_allclose(t.transform([[1, 2, 3]]), [[4, 6, 8]], atol=1e-8)
        np.testing.assert_allclose(t.local_metric_scale([[1, 2, 3]]), [1.0], atol=1e-6)
        n = 30
        p = rng.uniform(0, 100, (n, 3))
        s = SampleSet(points=p, targets=rng.normal(size=n), target_type=np.full(n, "approx_heightfield"),
                      confidence=np.ones(n, np.float32), provenance=np.full(n, "observed"),
                      region=np.full(n, "src"), split=np.full(n, "train"),
                      eikonal_weight=np.ones(n, np.float32), normal_weight=np.ones(n, np.float32),
                      normals=np.tile([0.0, 1.0, 0.0], (n, 1)).astype(np.float32),
                      metadata={"domain_min": [0, 0, 0], "domain_max": [100, 100, 100]})
        out, info = w.apply_to_samples(s)
        self.assertEqual(info["mode"], "non_rigid_rbf")
        self.assertTrue(info["targets_approximate"])
        self.assertIn("non_rigid_alignment", out.metadata)
        np.testing.assert_allclose(out.points, w.transform(p), atol=1e-4)
        scales = w.local_metric_scale(p)
        np.testing.assert_allclose(out.targets, s.targets * scales, atol=1e-3)
        np.testing.assert_allclose(np.linalg.norm(out.normals, axis=1), 1.0, atol=1e-5)
        out_t, info_t = t.apply_to_samples(s)
        np.testing.assert_allclose(out_t.points, p + np.array([3, 4, 5]), atol=1e-4)
        np.testing.assert_allclose(out_t.targets, s.targets, atol=1e-4)


class TestIntervalAndHeteroscedastic(unittest.TestCase):
    def _samples(self, n=160, seed=0):
        rng = np.random.default_rng(seed)
        dmin = np.array([0.0, 0.0, 0.0]); dmax = np.array([100.0, 50.0, 100.0])
        p = dmin + rng.random((n, 3)) * (dmax - dmin)
        h = 25.0 + 0.05 * p[:, 0]
        return SampleSet(points=p, targets=p[:, 1] - h, target_type=np.full(n, "exact_sdf"),
                         confidence=np.ones(n, np.float32), provenance=np.full(n, "simulated"),
                         region=np.full(n, "toy"), split=np.full(n, "train"),
                         eikonal_weight=np.ones(n, np.float32),
                         normal_weight=np.ones(n, np.float32),
                         normals=np.tile([0.0, 1.0, 0.0], (n, 1)).astype(np.float32),
                         metadata={"domain_min": dmin.tolist(), "domain_max": dmax.tolist()},
                         category=np.full(n, "surface"), curvature=np.zeros(n, np.float32))

    def test_interval_local_lipschitz_certification(self):
        from terrain_learning.models.neural_sdf import NeuralSdf
        from terrain_learning.training.interval_lipschitz import certified_march_step
        rng = np.random.default_rng(3)
        for act in ("silu", "tanh", "sigmoid", "sine", "softplus", "relu"):
            m = NeuralSdf({"encoding": "fourier",
                           "fourier": {"num_frequencies": 3, "include_input": True, "sigma": 1.0, "seed": 1},
                           "mlp": {"width": 12, "depth_hidden": 2, "activation": act, "final_scale": 0.5},
                           "seed": 2}, [0, 0, 0], [100, 40, 100])
            bmin = np.array([20.0, 10.0, 30.0]); bmax = np.array([50.0, 25.0, 60.0])
            res = m.local_interval_lipschitz(bmin, bmax)
            self.assertTrue(res["supported"])
            self.assertLessEqual(res["bound"], res["global_analytic_bound"] + 1e-6)
            pts = bmin + rng.random((60, 3)) * (bmax - bmin)
            eps = 1e-4; maxg = 0.0
            for ax in range(3):
                dq = np.zeros(3); dq[ax] = eps
                g = (m.eval_numpy(pts + dq) - m.eval_numpy(pts - dq)) / (2 * eps)
                g2 = g * g if ax == 0 else g2 + g * g
            maxg = float(np.sqrt(g2).max())
            self.assertGreaterEqual(res["bound"], maxg * 0.9999 - 1e-8, act)
            step = certified_march_step(m, bmin + 1.0, bmin, bmax, 2.0, safety_factor=0.8)
            self.assertTrue(step["supported"])
            self.assertAlmostEqual(step["step"], 0.8 * 2.0 / res["bound"], places=6)
        # plain encoding and tighter-than-global case
        mp = NeuralSdf({"encoding": "fourier", "fourier": {"num_frequencies": 3, "include_input": True, "seed": 1},
                        "mlp": {"width": 12, "depth_hidden": 2, "activation": "sigmoid", "final_scale": 0.5},
                        "seed": 2}, [0, 0, 0], [100, 40, 100])
        rp = mp.local_interval_lipschitz([20, 10, 30], [50, 25, 60])
        self.assertLess(rp["bound"], rp["global_analytic_bound"])
        # hash encodings are explicitly unsupported
        mh = NeuralSdf({"encoding": "fourier_hash",
                        "fourier": {"num_frequencies": 1, "include_input": True, "seed": 1},
                        "hash": {"num_levels": 2, "base_resolution": 4, "max_resolution": 8,
                                 "features_per_level": 2, "table_size": 32},
                        "mlp": {"width": 8, "depth_hidden": 1, "activation": "silu", "final_scale": 0.2},
                        "seed": 2}, [0, 0, 0], [100, 40, 100])
        rh = mh.local_interval_lipschitz([20, 10, 30], [50, 25, 60])
        self.assertFalse(rh["supported"])
        self.assertIn("hash", rh["reason"])

    def test_heteroscedastic_training_export_calibration_and_runtime_mean(self):
        from terrain_learning.models.heteroscedastic import (
            HeteroscedasticNeuralSdf, calibrate_heteroscedastic_sigma,
        )
        from terrain_learning.training.losses import LossConfig, compute_losses
        from terrain_learning.training.sampler import Sampler
        from terrain_learning.training.trainer import Trainer
        from terrain_learning.export.tslm import (
            eval_tslm, eval_tslm_sigma, export_model, read_tslm_raw,
        )
        s = self._samples(140, seed=1)
        m = HeteroscedasticNeuralSdf({
            "encoding": "fourier", "fourier": {"num_frequencies": 2, "include_input": True, "seed": 0},
            "mlp": {"width": 10, "depth_hidden": 1, "activation": "silu", "final_scale": 0.5},
            "variance": {"width": 8, "depth_hidden": 1, "final_scale": 0.05, "seed": 5},
            "seed": 1,
        }, [0, 0, 0], [100, 50, 100])
        lc = LossConfig(lambda_sdf=1.0, lambda_eikonal=0.02, lambda_normal=0.02,
                        lambda_heteroscedastic=1.0, distance_scale=50.0, eikonal_mode="unit")
        smp = Sampler(s, strategy="uniform", seed=0)
        tr = Trainer(m, lc, {"lr": 0.01, "lr_final_factor": 0.1}, seed=0)
        tr.train_steps(smp, n_steps=12, total_steps=12, batch_size=32, eval_every=0, log_every=6)
        rec = tr.history[-1]
        self.assertIn("heteroscedastic", rec)
        self.assertTrue(np.isfinite(rec["heteroscedastic"]))
        self.assertGreater(rec.get("sigma_mean_m", 0.0), 0.0)
        b = smp.draw(16)
        bd = compute_losses(m, b, lc, need_grad=True)
        self.assertTrue(np.isfinite(bd.values["heteroscedastic"]))
        sig = m.eval_sigma_numpy(s.points)
        self.assertTrue(np.all(np.isfinite(sig)))
        self.assertTrue(np.all(sig > 0.0))
        self.assertLessEqual(float(np.max(np.abs(m.eval_log_variance_numpy(s.points)))),
                             4.0 + 1e-5)  # bounded variance head
        cal = calibrate_heteroscedastic_sigma(m, s.points[:80], np.abs(np.random.default_rng(0).normal(0, 1, 80)))
        self.assertGreater(cal["calibration_scale"], 0.0)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "hetero.tslm"
            export_model(m, p, "hetero_test")
            man, blocks = read_tslm_raw(p)
            self.assertEqual(man["kind"], "heteroscedastic_neural_mlp")
            self.assertEqual(man["uncertainty_head"]["type"], "gaussian_log_variance")
            q = s.points[:10]
            np.testing.assert_allclose(eval_tslm(str(p), q), m.eval_numpy(q), atol=1e-4)
            np.testing.assert_allclose(eval_tslm_sigma(str(p), q), m.eval_sigma_numpy(q), atol=1e-4)
            tool = ProjectPaths().root / "bin" / "tsl-run"
            if tool.exists():
                import subprocess
                pf = Path(td) / "pts.txt"; of = Path(td) / "out.txt"
                np.savetxt(pf, q, fmt="%.9g")
                proc = subprocess.run([str(tool), "eval", str(p), "--points", str(pf), "--out", str(of)],
                                      capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                got = np.loadtxt(of)[:, 3]
                self.assertLess(float(np.max(np.abs(got - m.eval_numpy(q)))), 1e-3)

    def test_hierarchical_native_cli_parity_if_fixture_built(self):
        from terrain_learning.export.tslm import eval_tslm
        tool = ProjectPaths().root / "bin" / "tsl-run"
        fixture = Path(__file__).resolve().parent / "fixtures" / "tiny_hierarchical.tslm"
        if not tool.exists() or not fixture.exists():
            self.skipTest("native tools/fixture not built")
        import subprocess
        rng = np.random.default_rng(0)
        pts = rng.uniform([0, 0, 0], [100, 40, 100], (20, 3))
        with tempfile.TemporaryDirectory() as td:
            pf = Path(td) / "pts.txt"; of = Path(td) / "out.txt"
            np.savetxt(pf, pts, fmt="%.9g")
            proc = subprocess.run([str(tool), "eval", str(fixture), "--points", str(pf), "--out", str(of)],
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            got = np.loadtxt(of)[:, 3]
            ref = eval_tslm(str(fixture), pts)
            self.assertLess(float(np.max(np.abs(got - ref))), 1e-3)


class TestStudioAndExperiments(unittest.TestCase):
    def test_studio_extended_helpers(self):
        from terrain_learning.studio.render import (
            Camera, curvature_error_grid, feature_preservation_colors, normal_error_grid,
            render_ray_step_visualization, render_triangle_mesh, sample_distribution_map,
            uncertainty_grid_from_samples, visualize_lod_policy,
        )
        hf = _synth_hf(kind="hill")
        m = _HeightModel(hf)
        bmin, bmax = m.bounds_min, m.bounds_max
        cam = Camera.default_for_domain(bmin, bmax, width=80, height=60)
        mesh, _ = adaptive_terrain_mesh(hf, max_depth=2, error_tolerance_m=1.0)
        img = render_triangle_mesh(mesh, cam, background=(0, 0, 0))
        self.assertEqual(img.shape, (60, 80, 3))
        self.assertGreater(int((img.sum(axis=-1) > 0).sum()), 0)
        hpred, nerr = normal_error_grid(m, hf, bmin, bmax, nx=12, nz=12)
        self.assertEqual(hpred.shape, (12, 12))
        self.assertTrue(np.isfinite(nerr).any())
        xs = np.linspace(bmin[0], bmax[0], 12); zs = np.linspace(bmin[2], bmax[2], 12)
        gx, gz = np.meshgrid(xs, zs)
        hfref = hf.sample(gx, gz)
        cerr = curvature_error_grid(hpred, hfref, xs, zs, hf)
        self.assertEqual(cerr.shape, (12, 12))
        geo = extract_geomorphology(hf, scales_m=(4.0,), primary_scale_m=4.0)
        colors = feature_preservation_colors(hpred, hfref, geo["masks"], xs, zs, hf)
        self.assertEqual(colors.shape, (12, 12, 3))
        rs = render_ray_step_visualization(m, bmin, bmax, Camera(eye=cam.eye, target=cam.target,
                                                               width=20, height=16), max_steps=30)
        self.assertEqual(rs["image"].shape, (16, 20, 3))
        self.assertGreater(float(rs["mean_steps_per_ray"]), 0.0)
        with tempfile.TemporaryDirectory() as td:
            lod = visualize_lod_policy({"grid_size": 2, "cells": [
                {"ix": 0, "iz": 0, "recommended_level": 0}, {"ix": 1, "iz": 0, "recommended_level": 2},
                {"ix": 0, "iz": 1, "recommended_level": 1}, {"ix": 1, "iz": 1, "recommended_level": 2}]},
                Path(td) / "lod.png")
            self.assertTrue(Path(lod["image"]).exists())
        hfg = heightfield_ground_truth(hf, "syn", "train", n_surface=40, n_near=10, n_interior=0,
                                       n_exterior=0, n_uniform=0, seed=0)
        dens = sample_distribution_map(hfg, bmin, bmax, 16, 16)
        unc = uncertainty_grid_from_samples(hfg, bmin, bmax, 16, 16)
        self.assertEqual(dens.shape, (16, 16))
        self.assertEqual(unc.shape, (16, 16))

    def test_studio_extended_compare_with_cpu_raymarch(self):
        if not REAL_DATA:
            self.skipTest("real region data not prepared")
        from terrain_learning.studio import cli as studio_cli
        from terrain_learning.evaluation.data import region_domain
        from terrain_learning.models.neural_sdf import NeuralSdf
        from terrain_learning.export.tslm import export_model
        dmin, dmax = region_domain("madeira_central")
        m = NeuralSdf({"encoding": "fourier", "fourier": {"num_frequencies": 2},
                       "mlp": {"width": 10, "depth_hidden": 1, "activation": "silu"}, "seed": 0}, dmin, dmax)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            mp = td / "m.tslm"
            export_model(m, mp, "studio_ext")
            rng = np.random.default_rng(0)
            n = 60
            pts = dmin + rng.random((n, 3)) * (dmax - dmin)
            ss = SampleSet(points=pts, targets=np.zeros(n), target_type=np.full(n, "approx_heightfield"),
                           confidence=np.ones(n, np.float32), provenance=np.full(n, "observed"),
                           region=np.full(n, "madeira_central"), split=np.full(n, "test"),
                           eikonal_weight=np.ones(n, np.float32), normal_weight=np.zeros(n, np.float32),
                           normals=np.zeros((n, 3), np.float32),
                           metadata={"domain_min": list(dmin), "domain_max": list(dmax),
                                     "category_counts": {"surface": n}})
            sp = ss.save(td / "samples.npz")
            rc = studio_cli.main([
                "compare", "--region", "madeira_central", "--models", f"ext={mp}",
                "--out-dir", str(td / "cmp"), "--grid", "10", "--width", "60", "--height", "40",
                "--extended", "--lod-boundaries", "--ray-steps", "--ray-steps-max", "15",
                "--samples", str(sp), "--raymarch-backend", "cpu",
                "--raymarch-width", "48", "--raymarch-height", "32",
            ])
            self.assertEqual(rc, 0)
            self.assertTrue((td / "cmp" / "comparison.png").exists())
            self.assertTrue((td / "cmp" / "view_reference_triangulated.png").exists())
            self.assertTrue((td / "cmp" / "view_ext_normal_error.png").exists())
            self.assertTrue((td / "cmp" / "view_ext_curvature_error.png").exists())
            self.assertTrue((td / "cmp" / "view_ext_features.png").exists())
            self.assertTrue((td / "cmp" / "lod_boundaries.png").exists())
            self.assertTrue((td / "cmp" / "view_ext_raymarch.png").exists())
            data = json.loads((td / "cmp" / "comparison.json").read_text())
            self.assertIn("reference_triangulated", data["views"])
            self.assertIn("normal_error", data["views"]["ext"])
            self.assertIn("feature_preservation_image", data["views"]["ext"])
            self.assertIn("ray_steps", data["views"]["ext"])
            self.assertIn("raymarch", data["views"]["ext"])
            self.assertEqual(data["views"]["ext"]["raymarch"]["backend_requested"], "cpu")
            self.assertIn("samples", data["views"])

    def test_controlled_experiment_driver_smoke(self):
        if not REAL_DATA:
            self.skipTest("real region data not prepared")
        from terrain_learning.evaluation.realism import run_controlled_comparison
        with tempfile.TemporaryDirectory() as td:
            res = run_controlled_comparison(
                region_id="madeira_central", out_dir=Path(td),
                steps=2, batch_size=24, distillation_steps=2, seed=0,
                counts={"surface": 60, "near": 40, "interior": 15, "exterior": 15, "uniform": 12},
                val_counts={"surface": 30, "near": 15, "interior": 6, "exterior": 6, "uniform": 5},
                include_distillation=False)
            for key in ("A_baseline", "B_improved_ground_truth", "C_feature_aware",
                        "D_multiscale_neural", "E_hierarchical_progressive", "F_hierarchical_adaptive"):
                self.assertIn(key, res["results"])
                r = res["results"][key]
                self.assertEqual(r["gradient_steps"], 2)
                self.assertIn("validation_samples", r)
                self.assertIn("heightfield_val_block", r)
                self.assertIn("feature_preservation", r)
                self.assertTrue(np.isfinite(r["validation_samples"]["mae_m"]))
            self.assertTrue((Path(td) / "controlled_comparison.json").exists())
            self.assertTrue((Path(td) / "controlled_comparison.md").exists())


if __name__ == "__main__":
    unittest.main()
