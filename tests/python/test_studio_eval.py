"""Studio, benchmark and experiment helper tests."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from terrain_learning.config import ProjectPaths, read_json
from terrain_learning.datasets.groundtruth import SampleSet
from terrain_learning.lod.octree import NeuralOctree
from terrain_learning.models.neural_sdf import NeuralSdf
from terrain_learning.export.tslm import export_model, read_manifest
from terrain_learning.studio.render import Camera, composite, render_height_grid, save_png
from terrain_learning.studio import cli as studio_cli
from terrain_learning.training.metrics import extract_surface_height

REAL_DATA = (ProjectPaths().cache_dir / "processed" / "madeira_central.tslh").exists()


class TestStudioEval(unittest.TestCase):
    def test_offscreen_renderer(self):
        nx, nz = 24, 24
        xs = np.linspace(0, 100, nx)
        zs = np.linspace(0, 100, nz)
        gx, gz = np.meshgrid(xs, zs)
        h = 20 + 8 * np.sin(gx / 25.0) * np.cos(gz / 30.0)
        cam = Camera.default_for_domain([0, 0, 0], [100, 50, 100], width=160, height=120)
        img = render_height_grid(h, xs, zs, cam)
        self.assertEqual(img.shape, (120, 160, 3))
        self.assertEqual(img.dtype, np.uint8)
        bg = np.array([24, 30, 44], dtype=np.float64) / 255.0 * 255.0
        non_bg = np.any(np.abs(img.astype(float) - bg) > 2, axis=-1)
        self.assertGreater(non_bg.mean(), 0.05)  # terrain visible
        # error colormap variant
        img2 = render_height_grid(h, xs, zs, cam, colormap="error", value_range=(0.0, 10.0))
        self.assertEqual(img2.shape, img.shape)
        # deterministic for identical camera
        img3 = render_height_grid(h, xs, zs, cam)
        np.testing.assert_array_equal(img, img3)
        comp = composite([img, img2], ["a", "b"], cols=2)
        self.assertEqual(comp.shape[0], img.shape[0] + 22 + 2 * 8)
        with tempfile.TemporaryDirectory() as td:
            save_png(Path(td) / "x.png", img)
            self.assertGreater((Path(td) / "x.png").stat().st_size, 100)

    def test_extract_surface_height_on_known_field(self):
        def field(p):
            p = np.asarray(p)
            return p[:, 1] - (10.0 + 0.05 * p[:, 0])  # plane

        xs = np.array([0.0, 20.0, 60.0, 100.0]); zs = np.array([5.0, 15.0, 25.0, 35.0])
        h = extract_surface_height(field, xs, zs, -50.0, 100.0)
        np.testing.assert_allclose(h, 10.0 + 0.05 * xs, atol=1e-3)

    def test_studio_cli_compare_monitor_discovery_dashboard(self):
        from terrain_learning.evolution.engine import EvolutionEngine
        if not REAL_DATA:
            self.skipTest("real data not prepared")
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            # tiny model file for the comparison viewport
            dmin, dmax = [315000.0 - 315000.0, 178.162, 0.0], [6000.0, 2209.6, 6000.0]
            # use real domain of madeira_central through the cached samples metadata
            from terrain_learning.evaluation.data import region_domain
            dmin, dmax = region_domain("madeira_central")
            m = NeuralSdf({"encoding": "fourier", "fourier": {"num_frequencies": 2},
                           "mlp": {"width": 12, "depth_hidden": 1, "activation": "silu"}, "seed": 0}, dmin, dmax)
            model_path = td / "m.tslm"
            export_model(m, model_path, "studio_toy")
            tree = NeuralOctree()
            tree.build_adaptive(lambda p: np.asarray(m.eval_numpy(p)), dmin, dmax, max_depth=1, node_budget=9, error_threshold=0.5, min_leaf_size=500.0)
            oct_path = td / "o.tslo"
            tree.save(oct_path)
            cam = Camera.default_for_domain(dmin, dmax, width=200, height=140)
            rc = studio_cli.main(["compare", "--region", "madeira_central", "--models", f"toy={model_path}",
                                  "--model-octree", f"oc={oct_path}", "--out-dir", str(td / "cmp"),
                                  "--grid", "20", "--width", "200", "--height", "140",
                                  "--camera", json.dumps(cam.to_dict())])
            self.assertEqual(rc, 0)
            self.assertTrue((td / "cmp" / "comparison.png").exists())
            comp = read_json(td / "cmp" / "comparison.json")
            self.assertTrue(comp["synchronized_camera"])
            self.assertIn("toy", comp["views"])
            self.assertIn("height_mae_m", comp["views"]["toy"])
            self.assertEqual(comp["camera"]["eye"], cam.to_dict()["eye"])
            # dataset list via studio
            self.assertEqual(studio_cli.main(["datasets", "list"]), 0)
            # monitor/dashboard from a tiny evolution run
            cfg = {"name": "studio_evo", "seed": 1, "population_size": 2, "generations": 1, "elitism": 1,
                   "crossover_rate": 0.0, "graph_fit_steps": 6, "graph_fit_points": 120,
                   "topology_dims": [8, 4, 8], "limits": {"max_graph_nodes": 48, "max_graph_parameters": 350}}
            eng = EvolutionEngine(cfg, run_dir=td / "run")
            res = eng.run()
            self.assertEqual(studio_cli.main(["monitor", str(td / "run")]), 0)
            self.assertTrue((td / "run" / "studio" / "monitor.png").exists())
            # discovery viewer with a library file
            from terrain_learning.grammar.library import MacroLibrary
            lib = MacroLibrary()
            lib.save(td / "lib.json")
            self.assertEqual(studio_cli.main(["discovery", "--library", str(td / "lib.json"), "--out-dir", str(td / "disc")]), 0)
            self.assertTrue((td / "disc" / "discovery.json").exists())
            # dashboard collecting the evolution summary
            self.assertEqual(studio_cli.main(["dashboard", str(td / "run")]), 0)
            self.assertTrue((td / "run" / "studio" / "dashboard.png").exists())
            dash = read_json(td / "run" / "studio" / "dashboard.json")
            self.assertGreater(len(dash["rows"]), 0)

    def test_baseline_experiment_helpers_determinism_and_checkpoint(self):
        if not REAL_DATA:
            self.skipTest("real data not prepared")
        from terrain_learning.evaluation.experiments import run_baseline_experiment
        cfg = {"name": "unit_baseline", "region": "madeira_central", "seed": 0, "sample_seed": 1,
               "counts": {"surface": 250, "near": 150, "interior": 60, "exterior": 60, "uniform": 60},
               "val_counts": {"surface": 120, "near": 80, "interior": 30, "exterior": 30, "uniform": 30},
               "val_box_local": [2550.0, 2550.0, 3450.0, 3450.0],
               "sample_cache_tag": "unit_test_small",
               "neural": {"encoding": "fourier", "fourier": {"num_frequencies": 2},
                          "mlp": {"width": 16, "depth_hidden": 1, "activation": "silu"}, "seed": 0},
               "loss": {"lambda_sdf": 1.0, "lambda_eikonal": 0.05, "lambda_normal": 0.0, "distance_scale": 50.0},
               "training": {"steps": 12, "batch_size": 64, "lr": 0.01, "eval_every": 6, "log_every": 0,
                            "early_stopping_patience": 5},
               "topology_dims": [6, 3, 6], "eval_columns": 120, "feature_columns": 150,
               "include_chamfer": False, "cross_region": False}
        with tempfile.TemporaryDirectory() as td:
            r1 = run_baseline_experiment(cfg, Path(td) / "a")
            r2 = run_baseline_experiment(cfg, Path(td) / "b")
            self.assertAlmostEqual(r1["best_val_weighted_mae_m"], r2["best_val_weighted_mae_m"], places=9)
            self.assertTrue(Path(r1["model_path"]).exists())
            man = read_manifest(r1["model_path"], verify=True)
            self.assertEqual(man["kind"], "neural_mlp")
            self.assertIn("validation_metrics", man)
            self.assertIn("dataset_provenance", man)
            self.assertTrue((Path(td) / "a" / "checkpoints" / "best.npz").exists())
            # model can be reconstructed from the run dir
            from terrain_learning.evaluation.experiments import load_model_from_run
            m, _ = load_model_from_run(Path(td) / "a")
            self.assertIsInstance(m, NeuralSdf)

    def test_native_tools_parity_if_built(self):
        tool = ProjectPaths().root / "bin" / "tsl-run"
        insp = ProjectPaths().root / "bin" / "tsl-inspect"
        if not tool.exists() or not insp.exists():
            self.skipTest("native tools not built (run make)")
        with tempfile.TemporaryDirectory() as td:
            dmin, dmax = np.array([0.0, 0.0, 0.0]), np.array([100.0, 50.0, 100.0])
            m = NeuralSdf({"encoding": "fourier", "fourier": {"num_frequencies": 3},
                           "mlp": {"width": 16, "depth_hidden": 2, "activation": "silu"}, "seed": 2}, dmin, dmax)
            p = Path(td) / "n.tslm"
            export_model(m, p, "parity")
            rng = np.random.default_rng(0)
            pts = dmin + rng.random((128, 3)) * (dmax - dmin)
            pts_file = Path(td) / "pts.txt"
            np.savetxt(pts_file, pts, fmt="%.9g")
            out = subprocess.run([str(tool), "eval", str(p), "--points", str(pts_file), "--out", str(Path(td) / "out.txt")],
                                 capture_output=True, text=True, check=True)
            got = np.loadtxt(Path(td) / "out.txt")
            ref = m.eval_numpy(pts)
            self.assertLess(np.abs(got[:, 3] - ref).max(), 1e-3)
            info = subprocess.run([str(insp), str(p), "--json"], capture_output=True, text=True, check=True)
            j = json.loads(info.stdout)
            self.assertTrue(j["valid"])
            self.assertEqual(j["kind"], "neural_mlp")


if __name__ == "__main__":
    unittest.main()
