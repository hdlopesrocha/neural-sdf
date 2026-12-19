"""Regression tests for Stage C: representation-level evolutionary genomes,
extended objectives, progressive evaluation and diversity metrics."""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from terrain_learning.config import ProjectPaths
from terrain_learning.evolution.engine import (
    CALLBACK_OBJECTIVES, EXTENDED_OBJECTIVE_NAMES, OBJECTIVE_NAMES, SUPPORTED_OBJECTIVES, EvolutionEngine,
)
from terrain_learning.evolution.genome import Genome, validate_genome
from terrain_learning.evolution.operators import (
    crossover_genomes, mutate_architecture, mutate_encoding_config,
    mutate_feature_and_shared_components, mutate_hierarchical_representation,
    mutate_spatial_representation,
)
from terrain_learning.evolution.pareto import ArchiveEntry
from terrain_learning.grammar.graph import SdfGraph
from terrain_learning.models.neural_sdf import merge_neural_config

REAL_DATA = (ProjectPaths().cache_dir / "processed" / "madeira_central.tslh").exists()


def _graph():
    g = SdfGraph()
    p = g.add("plane", params={"n": [0, 1, 0], "offset": 20.0})
    s = g.add("sphere", params={"center": [50, 30, 50], "radius": 8.0})
    g.add("smooth_union", [p, s], params={"k": 5.0})
    return g.to_dict()


def _genome(seed=0, kind="hybrid", **changes):
    neural = merge_neural_config({
        "encoding": "fourier", "fourier": {"num_frequencies": 3},
        "mlp": {"width": 16, "depth_hidden": 2, "activation": "silu"}, "seed": seed})
    kw = dict(id=f"g-{seed}", generation=0, kind=kind, graph=_graph(), neural=neural,
              residual={"enabled": kind == "hybrid", "amplitude": 8.0}, seed=seed,
              training={"steps": 20, "batch_size": 32, "lr": 0.01})
    kw.update(changes)
    return Genome(**kw)


class TestRepresentationGenome(unittest.TestCase):
    def test_defaults_roundtrip_and_validation(self):
        g = _genome(0)
        self.assertEqual(g.spatial["decomposition"], "global")
        self.assertEqual(g.hierarchical["enabled"], False)
        self.assertEqual(g.shared_components, [])
        self.assertEqual(g.feature_components, [])
        self.assertEqual(validate_genome(g), [])
        d = g.to_dict()
        for key in ("spatial", "hierarchical", "shared_components", "feature_components"):
            self.assertIn(key, d)
        back = Genome.from_dict(d)
        self.assertEqual(back.to_dict(), d)
        # legacy genome dict without representation fields loads defaults
        legacy = {k: v for k, v in d.items() if k not in ("spatial", "hierarchical", "shared_components", "feature_components")}
        gl = Genome.from_dict(legacy)
        self.assertEqual(gl.spatial["decomposition"], "global")
        self.assertEqual(validate_genome(gl), [])
        # invalid representation fields rejected
        bad = g.copy_with(spatial={"decomposition": "nonsense", "tiles": [], "lod_allocation": "uniform"})
        self.assertTrue(any("decomposition" in p for p in validate_genome(bad)))
        bad2 = g.copy_with(hierarchical={"enabled": True, "octree_levels": 99, "local_residuals": []})
        self.assertTrue(any("octree_levels" in p for p in validate_genome(bad2)))
        bad3 = g.copy_with(feature_components=[{"feature": "not_a_feature"}])
        self.assertTrue(any("feature" in p for p in validate_genome(bad3)))
        good = g.copy_with(
            spatial={"decomposition": "tiled", "tiles": [{"tile": 0, "lod": 2}], "lod_allocation": "feature_weighted"},
            hierarchical={"enabled": True, "octree_levels": 3, "local_residuals": [{"tile": 0, "amplitude": 3.0}]},
            shared_components=[{"kind": "graph_subgraph", "instances": 3}],
            feature_components=[{"feature": "ridge", "importance": 2.0}],
        )
        self.assertEqual(validate_genome(good), [])

    def test_representation_mutations_cover_all_fields_and_validate(self):
        g = _genome(1)
        seen_spatial = seen_hier = seen_feat = seen_shared = seen_enc = False
        for seed in range(120):
            rng = np.random.default_rng(seed)
            child = mutate_architecture(g, rng)
            self.assertEqual(validate_genome(child), [], (seed, validate_genome(child)))
            if child.spatial.get("decomposition") == "tiled" or child.spatial.get("tiles"):
                seen_spatial = True
            if child.hierarchical.get("enabled") and child.hierarchical.get("octree_levels", 0) > 0:
                seen_hier = True
            if child.feature_components:
                seen_feat = True
            if child.shared_components:
                seen_shared = True
            if str(child.neural.get("encoding", "fourier")) != "fourier":
                seen_enc = True
        self.assertTrue(seen_spatial, "spatial representation mutation never sampled")
        self.assertTrue(seen_hier, "hierarchical/local-residual mutation never sampled")
        self.assertTrue(seen_feat, "feature-component mutation never sampled")
        self.assertTrue(seen_shared, "shared-component mutation never sampled")
        self.assertTrue(seen_enc, "encoding/hash-grid mutation never sampled")
        # dedicated mutators are deterministic for equal rng seeds
        a = mutate_spatial_representation(g, np.random.default_rng(77))
        b = mutate_spatial_representation(g, np.random.default_rng(77))
        self.assertEqual(a.to_dict(), b.to_dict())
        c = mutate_hierarchical_representation(g, np.random.default_rng(77))
        self.assertEqual(c.to_dict(), mutate_hierarchical_representation(g, np.random.default_rng(77)).to_dict())
        d = mutate_feature_and_shared_components(g, np.random.default_rng(77))
        self.assertEqual(d.to_dict(), mutate_feature_and_shared_components(g, np.random.default_rng(77)).to_dict())
        e = mutate_encoding_config(g, np.random.default_rng(77))
        self.assertEqual(e.to_dict(), mutate_encoding_config(g, np.random.default_rng(77)).to_dict())
        # hash-grid config gets populated when hash encoding selected
        hcfg = g.copy_with(neural={**g.neural, "encoding": "fourier_hash"})
        self.assertEqual(validate_genome(hcfg), [])
        m = hcfg.copy_with()
        hfound = False
        for seed in range(20):
            ch = mutate_encoding_config(hcfg, np.random.default_rng(seed))
            if ch.neural.get("encoding") in ("hash", "fourier_hash"):
                hfound = True
                h = ch.neural["hash"]
                self.assertGreaterEqual(h["num_levels"], 2)
                self.assertGreaterEqual(h["features_per_feature"] if "features_per_feature" in h else h["features_per_level"], 1)
                self.assertLessEqual(h["features_per_level"], 4)
                self.assertEqual(validate_genome(ch), [])
        self.assertTrue(hfound)

    def test_crossover_mixes_representation_fields(self):
        a = _genome(2, spatial={"decomposition": "tiled", "tiles": [{"tile": 0, "lod": 1}], "lod_allocation": "spatial"},
                    hierarchical={"enabled": True, "octree_levels": 2, "local_residuals": []},
                    feature_components=[{"feature": "ridge", "importance": 1.5}],
                    shared_components=[{"kind": "graph_subgraph", "instances": 2}])
        b = _genome(3, neural={**_genome(3).neural, "encoding": "fourier_hash"},
                    spatial={"decomposition": "global", "tiles": [], "lod_allocation": "uniform"},
                    hierarchical={"enabled": False, "octree_levels": 0, "local_residuals": []},
                    feature_components=[], shared_components=[])
        mixed_spatial = mixed_hier = mixed_feat = mixed_shared = False
        for seed in range(40):
            child = crossover_genomes(a, b, np.random.default_rng(seed), {"max_graph_nodes": 64, "max_graph_parameters": 400}, f"c{seed}")
            self.assertIsNotNone(child)
            self.assertEqual(validate_genome(child), [])
            if child.spatial["decomposition"] == "global":
                mixed_spatial = True
            if not child.hierarchical["enabled"]:
                mixed_hier = True
            if not child.feature_components:
                mixed_feat = True
            if not child.shared_components:
                mixed_shared = True
        self.assertTrue(all([mixed_spatial, mixed_hier, mixed_feat, mixed_shared]))


class TestObjectivesAndProgressive(unittest.TestCase):
    def _engine(self, td, **cfg):
        base = {"name": "audit_test", "seed": 1, "population_size": 1, "generations": 1,
                "graph_fit_steps": 4, "graph_fit_points": 80, "topology_dims": [8, 4, 8],
                "limits": {"max_graph_nodes": 48, "max_graph_parameters": 350}}
        base.update(cfg)
        return EvolutionEngine(base, run_dir=Path(td) / "run")

    def test_supported_objective_names_and_unknown_rejected(self):
        for name in EXTENDED_OBJECTIVE_NAMES:
            self.assertIn(name, SUPPORTED_OBJECTIVES)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                self._engine(td, objectives=["not_an_objective"])
            eng = self._engine(td, objectives=["val_mae_m", "volumetric_sdf_error", "normal_angle_deg",
                                               "generalisation_error", "serialized_bytes", "parameter_count"])
            self.assertEqual(eng.objectives, ["val_mae_m", "volumetric_sdf_error", "normal_angle_deg",
                                              "generalisation_error", "serialized_bytes", "parameter_count"])
            g = _genome(5)
            m = {
                "val_mae_m": 10.0, "topology_violations": 1, "graph_nodes": 4, "serialized_bytes": 2048,
                "inference_us_per_point": 2.0, "constraint_violations": [],
                "val_rmse_m": 12.0, "val_normal_angle_deg": 15.0, "generalisation_error": 14.0,
                "parameter_count": 42, "geological_feature_error": 0.2,
            }
            eng._assemble_objectives(m, g)
            self.assertEqual(m["objective_vector"][0], 10.0)
            self.assertEqual(m["objective_vector"][1], 12.0)
            self.assertAlmostEqual(m["objectives"]["volumetric_sdf_error"], 12.0)
            self.assertAlmostEqual(m["objectives"]["serialized_kb"], 2.0)
            self.assertAlmostEqual(m["objectives"]["geological_feature_preservation"], 0.8)
            # callback objective raises without measurement callback
            eng2 = self._engine(td, objectives=["val_mae_m", "gpu_inference_cost"])
            m2 = dict(m)
            with self.assertRaises(RuntimeError):
                eng2._resolve_objective_value("gpu_inference_cost", m2, g)
            m2["gpu_inference_cost"] = 0.25
            self.assertAlmostEqual(eng2._resolve_objective_value("gpu_inference_cost", m2, g), 0.25)
            self.assertIn("gpu_inference_cost", CALLBACK_OBJECTIVES)

    def test_progressive_promotion_preserves_fine_structure_risk(self):
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td, progressive={"enabled": True, "screen_reject_factor": 3.0})
            g = _genome(6)
            struct = __import__("terrain_learning.evolution.engine", fromlist=["genome_id_structure"]).genome_id_structure(g)
            # fabricate an archive dominated by a much better duplicate candidate
            eng.archive.entries["old"] = ArchiveEntry(
                id="old", genome=g.to_dict(), objectives=[1.0, 0.0, 4.0, 1.0, 1.0, 0.0],
                objective_names=OBJECTIVE_NAMES, metrics={"val_mae_m": 1.0, "structure_hash": struct},
                generation=0, model_path=None, structure_hash=struct)
            dominated_screen = {"val_mae_m": 100.0, "topology_violations": 0}
            promote, reasons = eng._promote_after_screen(g, dominated_screen)
            self.assertFalse(promote)
            self.assertIn("screened_strictly_dominated_duplicate", reasons)
            # coarse topology change keeps the candidate
            promote2, reasons2 = eng._promote_after_screen(g, {"val_mae_m": 100.0, "topology_violations": 1})
            self.assertTrue(promote2)
            self.assertIn("coarse_topology_change", reasons2)
            # feature components keep the candidate even with dominated error
            g2 = g.copy_with(feature_components=[{"feature": "cave", "importance": 3.0}])
            promote3, reasons3 = eng._promote_after_screen(g2, dominated_screen)
            self.assertTrue(promote3)
            self.assertIn("feature_or_shared_components", reasons3)
            # medium stage keeps topology-violating candidates and rejects dominated duplicates
            medium = {"val_mae_m": 100.0, "topology_violations": 0, "structure_hash": struct}
            p_m, r_m = eng._promote_after_medium(medium, g)
            self.assertFalse(p_m)
            self.assertIn("medium_strictly_dominated_duplicate", r_m)
            medium["topology_violations"] = 2
            p_m2, r_m2 = eng._promote_after_medium(medium, g)
            self.assertTrue(p_m2)

    def test_progressive_engine_run_and_diversity_metrics(self):
        if not REAL_DATA:
            self.skipTest("real region data not prepared")
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td, progressive={
                "enabled": True, "screen_samples": 80, "screen_topology_dims": [6, 3, 6],
                "medium_samples": 180, "medium_topology_dims": [8, 4, 8], "always_promote": True})
            res = eng.run()
            self.assertEqual(eng.progressive_stats["screen"], 1)
            self.assertEqual(eng.progressive_stats["medium"], 1)
            self.assertEqual(eng.progressive_stats["full"], 1)
            hist = res["history"][-1]
            for key in ("structure_diversity", "behaviour_diversity", "primitive_composition_diversity",
                        "diversity_score", "screened_only_count", "progressive_stats"):
                self.assertIn(key, hist)
            self.assertTrue(np.isfinite(hist["diversity_score"]))
            self.assertIn("max_accuracy", res["champions"])
            # extended geological objective + callback objective in a real run
            cfg_path = Path(td) / "run2"
            eng2 = EvolutionEngine({
                "name": "audit_f", "seed": 2, "population_size": 1, "generations": 1,
                "graph_fit_steps": 3, "graph_fit_points": 60, "topology_dims": [6, 3, 6],
                "eval_samples": 100, "feature_objective_columns": 24,
                "objectives": ["val_mae_m", "geological_feature_preservation", "gpu_inference_cost"],
            }, run_dir=cfg_path)
            eng2.set_extra_objective_measure(lambda model, genome, metrics: {"gpu_inference_cost": 0.5})
            res2 = eng2.run()
            self.assertIn("max_accuracy", res2["champions"])
            entry = next(iter(eng2.archive.entries.values()))
            self.assertIn("gpu_inference_cost", entry.metrics["objectives"])
            self.assertIn("critical_feature_preservation", entry.metrics["feature_metrics"])
            self.assertGreaterEqual(entry.metrics["geological_feature_preservation"], 0.0)
            self.assertEqual(entry.metrics["objectives"]["gpu_inference_cost"], 0.5)


if __name__ == "__main__":
    unittest.main()
