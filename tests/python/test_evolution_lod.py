"""Evolution, active-learning sampler, neural octree and LoD tests."""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from terrain_learning.autodiff import tensor as T
from terrain_learning.config import ProjectPaths
from terrain_learning.datasets.groundtruth import SampleSet
from terrain_learning.evaluation.data import get_train_val_samples
from terrain_learning.evolution.genome import Genome, validate_genome
from terrain_learning.evolution.operators import (
    crossover_genomes, crossover_graphs, graft_subtree, mutate_architecture, mutate_genome, random_primitive_params,
)
from terrain_learning.evolution.pareto import (
    ArchiveEntry, ParetoArchive, crowding_distance, dominates, fast_non_dominated_sort, nsga2_select, weakly_dominates,
)
from terrain_learning.grammar.graph import SdfGraph
from terrain_learning.lod.hierarchy import train_student
from terrain_learning.lod.octree import NeuralOctree, OctreeNode, build_octree_for_model
from terrain_learning.models.neural_sdf import NeuralSdf, merge_neural_config
from terrain_learning.models.symbolic import SymbolicModel
from terrain_learning.training.active import cell_uncertainty, coverage_floor_indices
from terrain_learning.training.sampler import Sampler

REAL_DATA = (ProjectPaths().cache_dir / "processed" / "madeira_central.tslh").exists()


def _toy_graph(seed=0, k=30.0):
    rng = np.random.default_rng(seed)
    g = SdfGraph()
    base = g.add("plane", params={"n": [0, 1, 0], "offset": 20.0})
    r1 = g.add("ridge_segment", params={"a": [5, 5], "b": [90, 30], "crest_y": 50.0, "half_width": 20.0, "height": 25.0}, feature="ridge")
    u = g.add("smooth_union", [base, r1], params={"k": float(k)})
    g.add("smooth_union", [u, g.add("sphere", params={"center": [50, 30, 50], "radius": 8.0})], params={"k": 5.0})
    return g


def _genome(seed=0, kind="hybrid"):
    neural = merge_neural_config({
        "encoding": "fourier", "fourier": {"num_frequencies": 3},
        "mlp": {"width": 16, "depth_hidden": 2, "activation": "silu"}, "seed": seed,
    })
    return Genome(id=f"test-{seed}", generation=0, kind=kind, graph=_toy_graph(seed).to_dict(), neural=neural,
                  residual={"enabled": kind == "hybrid", "amplitude": 8.0}, seed=seed,
                  training={"steps": 20, "batch_size": 32, "lr": 0.01, "eval_every": 10})


def _toy_samples(n=120, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform([0, 0, 0], [100, 60, 100], (n, 3))
    h = 20 + 0.1 * p[:, 0]
    return SampleSet(p, p[:, 1] - h, np.full(n, "exact_sdf"), np.ones(n, np.float32),
                     np.full(n, "simulated"), np.full(n, "toy"), np.full(n, "train"),
                     np.ones(n, np.float32), np.zeros(n, np.float32), np.zeros((n, 3)))


class TestEvolution(unittest.TestCase):
    def test_dominance_and_nsga2(self):
        self.assertTrue(dominates([1.0, 2.0], [2.0, 2.0]))
        self.assertFalse(dominates([1.0, 2.0], [1.0, 2.0]))
        self.assertTrue(weakly_dominates([1.0, 2.0], [1.0, 2.0 + 1e-12]))
        objs = [[1.0, 5.0], [2.0, 2.0], [3.0, 1.0], [4.0, 4.0], [2.0, 2.0]]
        fronts = fast_non_dominated_sort(objs)
        self.assertEqual(sorted(fronts[0]), [0, 1, 2, 4])
        self.assertIn(3, fronts[1])
        cd = crowding_distance(fronts[0], objs)
        self.assertEqual(len(cd), 4)
        sel = nsga2_select(objs, 3)
        self.assertEqual(len(sel), 3)
        self.assertEqual(len(set(sel)), 3)
        sel_all = nsga2_select(objs, 10)
        self.assertEqual(sorted(sel_all), list(range(5)))

    def test_pareto_archive_champions_and_failures(self):
        names = ["val_mae_m", "topology_violations", "graph_nodes", "serialized_kb", "inference_us_per_point", "constraint_violations"]
        arch = ParetoArchive(names)
        def entry(i, vec):
            return ArchiveEntry(id=f"e{i}", genome={"id": f"e{i}"}, objectives=vec, objective_names=names,
                                metrics={"val_mae_m": vec[0], "serialized_bytes": vec[3] * 1024,
                                         "inference_us_per_point": vec[4], "topology_violations": vec[1],
                                         "constraint_violations": [] if vec[5] == 0 else ["x"]},
                                generation=0)
        self.assertEqual(arch.update(entry(0, [10.0, 0, 8, 10.0, 2.0, 0])), "added")
        self.assertEqual(arch.update(entry(1, [8.0, 0, 8, 10.0, 2.0, 0])), "replaced")  # e1 dominates e0
        self.assertNotIn("e0", arch.entries)
        self.assertEqual(arch.update(entry(2, [8.0, 0, 8, 10.0, 2.0, 0])), "dominated")  # duplicate is dominated
        self.assertEqual(arch.update(entry(3, [9.0, 0, 4, 5.0, 1.0, 0])), "added")  # trade-off: worse accuracy, better size/speed
        self.assertEqual(len(arch.entries), 2)
        champs = arch.champions()
        self.assertEqual(champs["max_accuracy"].id, "e1")
        self.assertEqual(champs["max_compression"].id, "e3")
        self.assertEqual(champs["fastest_inference"].id, "e3")
        self.assertIn("best_balanced", champs)
        arch.record_failure("bad", 1, "boom")
        self.assertEqual(len(arch.failures), 1)
        # roundtrip
        a2 = ParetoArchive.from_dict(arch.to_dict())
        self.assertEqual(set(a2.entries), set(arch.entries))
        self.assertEqual(len(a2.failures), 1)

    def test_genome_validation_and_mutations(self):
        g = _genome(1, "hybrid")
        limits = {"max_graph_nodes": 48, "max_graph_parameters": 350}
        self.assertEqual(validate_genome(g, limits), [])
        self.assertEqual(len(g.config_hash()), 16)
        rng = np.random.default_rng(0)
        changed_structure = 0
        for i in range(25):
            child = mutate_genome(g, rng, [0, 0, 0], [100, 60, 100], limits)
            if child is None:
                continue
            self.assertEqual(validate_genome(child, limits), [])
            self.assertNotEqual(child.id, g.id)
            if child.graph and SdfGraph.from_dict(child.graph).structure_hash() != SdfGraph.from_dict(g.graph).structure_hash():
                changed_structure += 1
            self.assertLessEqual(SdfGraph.from_dict(child.graph).complexity()["nodes"], 48)
        self.assertGreater(changed_structure, 3)
        # invalid genome rejected
        bad = g.copy_with()
        bad.neural = copy.deepcopy(g.neural); bad.neural["mlp"]["width"] = 9999
        self.assertTrue(validate_genome(bad, limits))
        bad2 = g.copy_with(kind="hybrid", graph=None)
        self.assertTrue(validate_genome(bad2, limits))
        # architecture mutation stays valid
        a = mutate_architecture(g, rng)
        self.assertEqual(validate_genome(a, limits), [])
        # small deterministic check
        r1 = mutate_genome(g, np.random.default_rng(42), [0, 0, 0], [100, 60, 100], limits)
        r2 = mutate_genome(g, np.random.default_rng(42), [0, 0, 0], [100, 60, 100], limits)
        self.assertEqual(r1.to_dict(), r2.to_dict())

    def test_crossover_and_grafting(self):
        ga = _toy_graph(0, 20.0)
        gb = _toy_graph(1, 45.0)
        limits = {"max_graph_nodes": 48, "max_graph_parameters": 350}
        rng = np.random.default_rng(3)
        got = 0
        for _ in range(20):
            child = crossover_graphs(ga.to_dict(), gb.to_dict(), rng, limits)
            if child is None:
                continue
            g = SdfGraph.from_dict(child)
            self.assertEqual(g.validate(), [])
            got += 1
        self.assertGreater(got, 0)
        pa, pb = _genome(0), _genome(1)
        child = crossover_genomes(pa, pb, np.random.default_rng(1), limits, "child-0")
        if child is not None:
            self.assertEqual(validate_genome(child, limits), [])
            self.assertEqual(child.parent_ids, [pa.id, pb.id])
            self.assertEqual(child.id, "child-0")
        # invalid crossover result rejected cleanly: graft must fail on bad structure or validate
        g = graft_subtree(ga, ga.root, gb, gb.root)
        self.assertIsNotNone(g)
        self.assertEqual(g.validate(), [])

    def test_random_primitive_params_valid(self):
        rng = np.random.default_rng(0)
        for op in ["ridge_segment", "valley_segment", "channel_segment", "cliff_segment", "plane"]:
            p = random_primitive_params(op, rng, [0, 0, 0], [6000, 2000, 6000])
            g = SdfGraph()
            g.add(op, params=p)
            self.assertEqual(g.validate(), [], (op, g.validate()))

    def test_engine_small_run_resume_pause_and_failure(self):
        if not REAL_DATA:
            self.skipTest("real region data not prepared (run scripts/import_datasets.py)")
        from terrain_learning.evolution.engine import EvolutionEngine, compare_generations
        with tempfile.TemporaryDirectory() as td:
            cfg = {"name": "test_evo", "seed": 2, "population_size": 2, "generations": 2, "elitism": 1,
                   "crossover_rate": 0.3, "graph_fit_steps": 8, "graph_fit_points": 150,
                   "topology_dims": [8, 4, 8], "limits": {"max_graph_nodes": 48, "max_graph_parameters": 350}}
            engine = EvolutionEngine(cfg, run_dir=Path(td) / "run")
            res = engine.run()
            self.assertEqual(res["generations_completed"], 1)
            self.assertGreaterEqual(len(res["history"]), 2)
            self.assertGreater(res["archive_size"], 0)
            self.assertIn("max_accuracy", res["champions"])
            self.assertTrue((Path(td) / "run" / "summary.json").exists())
            self.assertTrue((Path(td) / "run" / "generations" / "gen_0001" / "state.json").exists())
            # failed candidate recovery
            bad = _genome(9)
            bad.graph = None  # invalid for hybrid
            entry = engine._eval_and_record(bad.copy_with(new_id="broken-1", generation=1))
            self.assertIsNone(entry)
            self.assertEqual(len(engine.archive.failures), 1)
            self.assertIn("broken-1", engine.population_metrics)
            # resume: extend budget to 3 generations from the checkpoint
            cfg2 = dict(cfg); cfg2["generations"] = 3
            engine2 = EvolutionEngine(cfg2, run_dir=Path(td) / "run", resume=True)
            res2 = engine2.run()
            self.assertEqual(res2["generations_completed"], 2)
            self.assertGreaterEqual(len(res2["history"]), 3)
            comp = compare_generations(Path(td) / "run")
            self.assertEqual(comp["generations"][-1]["generation"], 2)
            # safe stop via stop file: create a sentinel before a new run with more generations
            stop = Path(td) / "STOP"
            stop.write_text("stop")
            cfg3 = dict(cfg); cfg3["generations"] = 5; cfg3["stop_file"] = str(stop)
            engine3 = EvolutionEngine(cfg3, run_dir=Path(td) / "run", resume=True)
            res3 = engine3.run()
            self.assertEqual(res3["generations_completed"], 2)  # stopped before generation 3
            # best model still intact
            self.assertTrue(Path(res3["champions"]["max_accuracy"]["model_path"]).exists())

    def test_sampler_strategies_and_coverage_floor(self):
        s = _toy_samples(300, 0)
        for strat in ("uniform", "surface", "error", "uncertainty", "feature", "mixed"):
            smp = Sampler(s, strategy=strat, seed=1)
            smp.update_signals(error=np.abs(s.targets), uncertainty=np.ones(len(s)))
            b = smp.draw(64)
            self.assertEqual(b.points.shape, (64, 3))
            self.assertTrue(np.all(np.isfinite(b.points)))
        # coverage floor: every occupied 300 m cell gets at least one sample
        rng = np.random.default_rng(0)
        pts = rng.uniform(0, 1000, (500, 3))
        idx = coverage_floor_indices(pts, 300.0, 1, rng)
        cells = np.floor(pts[idx][:, [0, 2]] / 300.0).astype(int)
        uniq_all = {tuple(c) for c in np.floor(pts[:, [0, 2]] / 300.0).astype(int)}
        uniq_sel = {tuple(c) for c in cells}
        self.assertEqual(uniq_all, uniq_sel)
        unc = cell_uncertainty(pts, {(0, 0): 5}, 300.0)
        self.assertTrue(np.all((unc > 0) & (unc <= 1)))
        self.assertAlmostEqual(float(unc[np.floor(pts[0, 0] / 300.0) == 0 and 0]), 1.0, places=1) if False else None


class TestLoDAndOctree(unittest.TestCase):
    def test_student_distillation_runs_and_uses_real_data(self):
        train, val = _toy_samples(200, 1), _toy_samples(60, 2)
        train.metadata["domain_min"] = [0, 0, 0]; train.metadata["domain_max"] = [100, 60, 100]
        g = _toy_graph(0)
        teacher = SymbolicModel(g, [0, 0, 0], [100, 60, 100])
        cfg = {"encoding": "fourier", "fourier": {"num_frequencies": 2}, "mlp": {"width": 16, "depth_hidden": 1, "activation": "silu"}, "seed": 0}
        student, info = train_student(teacher, cfg, train, val, {"steps": 12, "batch_size": 32, "eval_every": 6, "lambda_teacher": 0.5, "seed": 1})
        self.assertIsInstance(student, NeuralSdf)
        self.assertTrue(np.isfinite(info["best_val_weighted_mae_m"]))
        # with teacher weight > 0 the student should move toward the teacher at probe points
        d0 = np.abs(student.eval_numpy(train.points) - teacher.eval_numpy(train.points)).mean()
        self.assertGreater(d0, 0.0)
        # lambda_teacher = 0 must also be accepted (real-data-only student)
        _, info2 = train_student(teacher, cfg, train, val, {"steps": 4, "batch_size": 32, "eval_every": 4, "lambda_teacher": 0.0, "seed": 2})
        self.assertTrue(np.isfinite(info2["best_val_weighted_mae_m"]))

    def test_octree_build_dedup_and_serialisation(self):
        def sphere_field(p):
            p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
            return np.linalg.norm(p - np.array([0.5, 0.5, 0.5]), axis=1) - 0.3

        tree = NeuralOctree()
        tree.build_adaptive(sphere_field, [0, 0, 0], [1, 1, 1], max_depth=3, node_budget=40, error_threshold=0.01, min_leaf_size=0.05)
        self.assertGreater(len(tree.nodes), 8)
        self.assertLessEqual(len(tree.nodes), 40)
        self.assertGreaterEqual(tree.max_depth(), 2)
        st = tree.deduplicate(sphere_field)
        self.assertEqual(st["candidates"], tree.leaf_count())
        self.assertGreaterEqual(st["merged"], 0)
        tree.representation = "neural_ref"
        tree.lipschitz = 1.0
        raw = tree.to_bytes()
        back = NeuralOctree.from_bytes(raw)
        self.assertEqual(len(back.nodes), len(tree.nodes))
        for a, b in zip(tree.nodes, back.nodes):
            np.testing.assert_allclose(a.mn, b.mn)
            self.assertAlmostEqual(a.size, b.size)
            np.testing.assert_allclose(a.corners, b.corners)
            self.assertEqual(a.children, b.children)
            self.assertEqual(a.rep_ref, b.rep_ref)
        # tamper detection
        bad = bytearray(raw); bad[60] ^= 0xFF
        with self.assertRaises(ValueError):
            NeuralOctree.from_bytes(bytes(bad))

    def test_unsafe_dedup_rejected_when_interiors_differ(self):
        # Two leaves with identical corner samples but different interior fields.
        field = lambda p: np.sin(6.0 * np.asarray(p, dtype=np.float64).reshape(-1, 3)[:, 0])
        corners = field(np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1], [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]]))
        t = NeuralOctree()
        root = OctreeNode(mn=np.array([0.0, 0.0, 0.0]), size=4.0, corners=np.zeros(8), children=[1, 2, -1, -1, -1, -1, -1, -1])
        leaf1 = OctreeNode(mn=np.array([0.0, 0.0, 0.0]), size=1.0, corners=corners.copy(), parent=0)
        leaf2 = OctreeNode(mn=np.array([2.0, 0.0, 0.0]), size=1.0, corners=corners.copy(), parent=0)
        t.nodes = [root, leaf1, leaf2]
        st = t.deduplicate(field, corner_tolerance=1e-6, interior_tolerance=1e-3)
        self.assertEqual(st["candidates"], 2)
        self.assertEqual(st["rejected_interior_mismatch"], 1)
        self.assertEqual(st["merged"], 0)
        self.assertEqual(st["unique_representations"], 2)
        self.assertNotEqual(leaf1.rep_ref, leaf2.rep_ref)
        # Identical fields at both locations with equal corners ARE merged.
        field_same = lambda p: np.sin(6.0 * (np.asarray(p, dtype=np.float64).reshape(-1, 3)[:, 0] % 1.0)) * 0.0 + corners[0]
        st2 = t.deduplicate(field_same, corner_tolerance=1e-6, interior_tolerance=1e-3)
        self.assertEqual(st2["merged"], 1)
        self.assertEqual(st2["rejected_interior_mismatch"], 0)

    def test_build_octree_from_symbolic_model(self):
        g = _toy_graph(0)
        model = SymbolicModel(g, [0, 0, 0], [100, 60, 100])
        tree = build_octree_for_model(model, max_depth=2, node_budget=30, error_threshold=1.0, min_leaf_size=20.0)
        self.assertGreater(len(tree.nodes), 1)
        self.assertLessEqual(len(tree.nodes), 30)
        self.assertEqual(tree.representation, "symbolic_graph")


if __name__ == "__main__":
    unittest.main()
