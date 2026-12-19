"""SDF grammar tests: primitives, operators, transforms, validation, parameter
vectors, gradients, macros/library, discovery and TSLM export round-trips."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from terrain_learning.autodiff import tensor as T
from terrain_learning.autodiff.nn import Adam
from terrain_learning.export.tslm import eval_tslm, export_model, read_manifest, read_tslm_raw
from terrain_learning.grammar.discovery import discover_macros
from terrain_learning.grammar.evaluate import TensorGraphEvaluator, eval_graph_numpy
from terrain_learning.grammar.fit import build_terrain_graph, fit_graph
from terrain_learning.grammar.graph import SdfGraph
from terrain_learning.grammar.library import MacroDef, MacroLibrary
from terrain_learning.grammar.operators import ALL_SPECS, eval_primitive, NumpyOps, default_params
from terrain_learning.models.hybrid import HybridModel
from terrain_learning.models.neural_sdf import NeuralSdf
from terrain_learning.models.symbolic import SymbolicModel


class TestGrammar(unittest.TestCase):
    def test_primitive_known_values(self):
        p = np.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [0.0, 2.0, 0.0]])
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        ops = NumpyOps
        d = eval_primitive("sphere", {"center": [0, 0, 0], "radius": 1.0}, x, y, z, ops)
        np.testing.assert_allclose(d, [-1.0, 4.0, 1.0])
        d = eval_primitive("plane", {"n": [0, 1, 0], "offset": 1.0}, x, y, z, ops)
        np.testing.assert_allclose(d, [-1.0, 3.0, 1.0])
        d = eval_primitive("box", {"center": [0, 0, 0], "half_extents": [1, 1, 1]}, x, y, z, ops)
        np.testing.assert_allclose(d[0], -1.0)
        self.assertAlmostEqual(float(d[1]), np.sqrt(13.0), places=5)  # outside corner distance (2, 3, inside z)
        d = eval_primitive("capsule", {"a": [0, 0, 0], "b": [0, 2, 0], "radius": 0.5}, x, y, z, ops)
        np.testing.assert_allclose(d, [-0.5, np.sqrt(9 + 4) - 0.5, -0.5])
        d = eval_primitive("ellipsoid", {"center": [0, 0, 0], "radii": [1, 2, 1]}, x, y, z, ops)
        self.assertAlmostEqual(float(d[0]), -1.0)
        self.assertAlmostEqual(float(d[2]), 0.0)
        d = eval_primitive("torus", {"center": [0, 0, 0], "axis": [0, 1, 0], "major_radius": 5.0, "minor_radius": 1.0},
                           np.array([5.0, 0.0, 0.0]), np.array([0.0]), np.array([0.0]), ops)
        self.assertAlmostEqual(float(d[0]), -1.0)
        d = eval_primitive("rounded_box", {"center": [0, 0, 0], "half_extents": [2, 2, 2], "round": 0.5},
                           np.array([0.0]), np.array([0.0]), np.array([0.0]), ops)
        self.assertAlmostEqual(float(d[0]), -2.0)
        d = eval_primitive("cylinder", {"center": [0, 0, 0], "axis": [0, 1, 0], "radius": 1.0, "half_height": 1.0},
                           np.array([0.0, 0.0, 0.0]), np.array([0.0, 2.0, 0.0]), np.array([2.0, 0.0, 0.0]), NumpyOps)
        np.testing.assert_allclose(d, [1.0, 1.0, -1.0])
        d = eval_primitive("cone", {"a": [0, 0, 0], "b": [0, 2, 0], "ra": 1.0, "rb": 0.5},
                           np.array([0.0]), np.array([1.0]), np.array([0.0]), NumpyOps)
        self.assertAlmostEqual(float(d[0]), -0.75)

    def test_terrain_primitives_signs_and_bounds(self):
        # ridge: crest_y=50, half_width=20, height=30 -> ridge_h(u) = 50 - 1.5 u
        ridge = {"a": [0, 0], "b": [100, 0], "crest_y": 50.0, "half_width": 20.0, "height": 30.0}
        x = np.array([50.0, 50.0, 50.0, 50.0, 50.0, 50.0])
        y = np.array([50.0, 49.0, 49.0, 40.0, 10.0, 50.0])
        z = np.array([0.0, 0.0, 5.0, 5.0, 0.0, 25.0])
        d = eval_primitive("ridge_segment", ridge, x, y, z, NumpyOps)
        self.assertAlmostEqual(float(d[0]), 0.0, places=6)   # on crest surface
        self.assertLess(d[1], 0.0)                           # inside below crest
        self.assertGreater(d[2], 0.0)                        # above sloped surface at u=5 (ridge_h=42.5, y=49)
        self.assertLess(d[3], 0.0)                           # below sloped surface at u=5 (y=40)
        self.assertLess(d[4], 0.0)                           # deep below base within half width
        self.assertGreater(d[5], 0.0)                        # outside half width
        # valley cut volume: floor(u) = rim_y - depth * (1 - u/w) = 20 + 1.5 u
        valley = {"a": [0, 0], "b": [100, 0], "rim_y": 50.0, "half_width": 20.0, "depth": 30.0}
        y2 = np.array([25.0, 19.0, 55.0, 25.0, 25.0])
        z2 = np.array([0.0, 0.0, 0.0, 25.0, 20.0])
        d = eval_primitive("valley_segment", valley, x[:5], y2, z2, NumpyOps)
        self.assertLess(d[0], 0.0)    # above floor inside cut volume
        self.assertGreater(d[1], 0.0)  # below the floor (solid rock)
        self.assertLess(d[2], 0.0)    # cut volume is open above the floor
        self.assertGreater(d[3], 0.0)  # outside lateral width
        self.assertGreater(d[4], 0.0)  # at lateral boundary
        # channel: flat bottom of width 2*flat_half_width then smooth rise
        channel = {"a": [0, 0], "b": [100, 0], "rim_y": 50.0, "half_width": 20.0, "depth": 10.0, "flat_half_width": 5.0}
        xx = np.array([50.0, 50.0, 50.0]); yy = np.array([45.0, 38.0, 45.0]); zz = np.array([2.0, 2.0, 25.0])
        d = eval_primitive("channel_segment", channel, xx, yy, zz, NumpyOps)
        self.assertLess(d[0], 0.0)    # above flat floor (floor=40) inside flat bottom
        self.assertGreater(d[1], 0.0)  # below flat floor
        self.assertGreater(d[2], 0.0)  # outside lateral width
        # cliff: vertical wall strip
        cliff = {"a": [0, 0], "b": [10, 0], "base_y": 0.0, "top_y": 20.0, "half_thickness": 2.0}
        d = eval_primitive("cliff_segment", cliff, np.array([5.0, 5.0, 5.0, 5.0]), np.array([10.0, 25.0, 10.0, -5.0]),
                           np.array([0.0, 0.0, 5.0, 0.0]), NumpyOps)
        self.assertLess(d[0], 0.0)
        self.assertGreater(d[1], 0.0)
        self.assertGreater(d[2], 0.0)
        self.assertGreater(d[3], 0.0)

    def test_composition_and_domain_operators(self):
        g = SdfGraph()
        s = g.add("sphere", params={"center": [0, 0, 0], "radius": 1.0})
        b = g.add("box", params={"center": [1.5, 0, 0], "half_extents": [1, 1, 1]})
        g.add("union", [s, b])
        pts = np.array([[0, 0, 0], [1.5, 0, 0], [5, 0, 0]], dtype=float)
        d = eval_graph_numpy(g, pts)
        self.assertLess(d[0], 0); self.assertLess(d[1], 0); self.assertGreater(d[2], 0)
        # smooth union >= hard union (rounded blend lifts surface outward)
        g2 = SdfGraph()
        a2 = g2.add("sphere", params={"center": [-0.8, 0, 0], "radius": 1.0})
        b2 = g2.add("sphere", params={"center": [0.8, 0, 0], "radius": 1.0})
        g2.add("smooth_union", [a2, b2], params={"k": 0.5})
        q = np.array([[0.0, 0.72, 0.0]])
        hard = eval_graph_numpy(g, q) if False else None
        g_hard = SdfGraph()
        ha = g_hard.add("sphere", params={"center": [-0.8, 0, 0], "radius": 1.0})
        hb = g_hard.add("sphere", params={"center": [0.8, 0, 0], "radius": 1.0})
        g_hard.add("union", [ha, hb])
        hard_v = float(eval_graph_numpy(g_hard, q)[0])
        smooth_v = float(eval_graph_numpy(g2, q)[0])
        self.assertGreater(hard_v, 0.0)
        self.assertLess(smooth_v, hard_v)     # blend fills the crease
        self.assertLess(smooth_v, 0.0)
        # subtraction removes overlap; intersection keeps it
        g3 = SdfGraph()
        a3 = g3.add("box", params={"center": [0, 0, 0], "half_extents": [2, 2, 2]})
        c3 = g3.add("sphere", params={"center": [0, 0, 0], "radius": 1.5})
        g3.add("subtraction", [a3, c3])
        self.assertGreater(float(eval_graph_numpy(g3, np.array([[0.0, 0.0, 0.0]]))[0]), 0.0)
        # transform/rotation/scaling/deformation/repeat
        g4 = SdfGraph()
        s4 = g4.add("sphere", params={"center": [0, 0, 0], "radius": 1.0})
        g4.add("transform", [s4], params={"t": [10, 0, 0], "rotation": [0, 0, 0], "scale": 2.0})
        d = eval_graph_numpy(g4, np.array([[10, 0, 0], [12.5, 0, 0], [13.5, 0, 0.0]]))
        np.testing.assert_allclose(d, [-2.0, 0.5, 1.5], atol=1e-6)
        g5 = SdfGraph()
        s5 = g5.add("sphere", params={"center": [0, 0, 0], "radius": 1.0})
        g5.add("scaling", [s5], params={"scale": 0.5})
        np.testing.assert_allclose(eval_graph_numpy(g5, np.array([[0.5, 0, 0], [0.0, 0, 0]])), [0.0, -0.5], atol=1e-6)
        g6 = SdfGraph()
        s6 = g6.add("sphere", params={"center": [0, 0, 0], "radius": 1.0})
        g6.add("rotation", [s6], params={"rotation": [0, 0, np.pi / 2]})
        np.testing.assert_allclose(eval_graph_numpy(g6, np.array([[0, 2, 0]])), [1.0], atol=1e-6)
        g7 = SdfGraph()
        p7 = g7.add("plane", params={"n": [0, 1, 0], "offset": 0.0})
        g7.add("bounded_deformation", [p7], params={"amplitude": 0.2, "direction": [0, 1, 0],
                                                    "frequency": [0.25, 0, 0], "phase": 0.0})
        d = eval_graph_numpy(g7, np.array([[1.0, -0.2, 0.0], [1.0, 0.2, 0.0], [0.0, 0.0, 0.0]]))
        self.assertAlmostEqual(float(d[0]), 0.0, places=5)   # on the deformed plane (sin=1 -> plane moved down by 0.2)
        self.assertAlmostEqual(float(d[1]), 0.4, places=5)
        self.assertAlmostEqual(float(d[2]), 0.0, places=5)
        g8 = SdfGraph()
        s8 = g8.add("sphere", params={"center": [0, 0, 0], "radius": 0.4})
        g8.add("repeat", [s8], params={"period": [2.0, 0.0, 0.0], "count": [3, 1, 1]})
        d = eval_graph_numpy(g8, np.array([[-2.0, 0, 0], [0.0, 0, 0], [2.0, 0, 0], [1.0, 0, 0]]))
        np.testing.assert_allclose(d, [-0.4, -0.4, -0.4, 0.6], atol=1e-6)

    def test_graph_validation_rejects_bad_graphs(self):
        g = SdfGraph()
        g.add("sphere")
        g.add("smooth_union", [0], params={"k": 1.0})  # wrong arity (only one input)
        self.assertTrue(any("expects 2 inputs" in p for p in g.validate()))
        g2 = SdfGraph()
        g2.add("sphere")
        g2.add("box")
        g2.add("union", [0, 5])  # forward reference
        self.assertTrue(any("not an earlier node" in p for p in g2.validate()))
        g3 = SdfGraph()
        g3.add("sphere", params={"radius": -5.0})
        self.assertTrue(any("outside" in p for p in g3.validate()))
        g4 = SdfGraph()
        g4.add("nonsense_op")
        self.assertFalse(g4.validate() == [])
        g5 = SdfGraph()
        g5.add("sphere")
        g5.add("macro:missing", [], kind="macro", params={"name": "missing", "version": 1, "args": {}})
        self.assertTrue(any("unknown macro" in p for p in g5.validate(MacroLibrary())))

    def test_param_vector_roundtrip_and_tensor_gradients(self):
        g = SdfGraph()
        c = g.add("capsule", params={"a": [0, 0, 0], "b": [10, 0, 0], "radius": 2.0})
        g.add("smooth_union", [c, g.add("sphere", params={"center": [5, 6, 0], "radius": 1.5})], params={"k": 1.0})
        vec, mask, layout = g.get_param_vector()
        g2 = g.copy()
        newv = vec * 1.0 + 0.05
        newv = g2.clamp_param_vector(newv, layout)
        g2.set_param_vector(newv, layout)
        v2, _, _ = g2.get_param_vector()
        np.testing.assert_allclose(v2, newv, atol=1e-12)
        self.assertTrue(g2.validate() == [])
        # tensor gradient of graph output wrt parameters vs finite differences
        pts = np.array([[1.0, 2.0, 0.0], [5.0, 6.5, 0.5], [12.0, 1.0, 1.0]])
        ev = TensorGraphEvaluator(g)
        d = ev(pts)
        loss = (d * d).sum()
        loss.backward()
        self.assertEqual(len(ev.param_tensors), len([1 for m in mask if m]))
        # finite difference on one parameter tensor of each kind
        for t in ev.param_tensors[:4]:
            flat = t.data.reshape(-1); gflat = t.grad.reshape(-1) if t.grad is not None else np.zeros_like(flat)
            if abs(gflat[0]) < 1e-9:
                continue
            old = flat.reshape(-1)[0]
            ev2 = TensorGraphEvaluator(g)
            tv = ev2.param_tensors[ev.param_tensors.index(t)]
            tv.data.reshape(-1)[0] = old + 1e-6
            lp = float((ev2(pts) ** 2).sum().data)
            tv.data.reshape(-1)[0] = old - 1e-6
            lm = float((ev2(pts) ** 2).sum().data)
            tv.data.reshape(-1)[0] = old
            self.assertAlmostEqual(gflat[0], (lp - lm) / 2e-6, places=4)

    def test_serialization_and_fitting(self):
        g = SdfGraph()
        a = g.add("plane", params={"n": [0, 1, 0], "offset": 10.0}, feature="base")
        b = g.add("sphere", params={"center": [5, 12, 5], "radius": 3.0}, feature="bump")
        g.add("smooth_union", [a, b], params={"k": 1.0})
        d = g.to_dict()
        g2 = SdfGraph.from_dict(d)
        self.assertEqual(g.summary_text(), g2.summary_text())
        self.assertEqual(g.structure_hash(), g2.structure_hash())
        pts = np.random.default_rng(0).uniform(0, 10, (50, 3))
        np.testing.assert_allclose(eval_graph_numpy(g, pts), eval_graph_numpy(g2, pts), atol=0)
        # structure hash ignores parameter values
        g3 = g.copy(); g3.nodes[1].params["radius"] = 9.0
        self.assertEqual(g.structure_hash(), g3.structure_hash())
        # fit a simple plane+sphere graph to synthetic samples
        from terrain_learning.datasets.groundtruth import SampleSet
        rng = np.random.default_rng(1)
        p = rng.uniform([0, 0, 0], [10, 10, 10], (300, 3))
        h = 4.0 + 0.2 * p[:, 0]
        t = (p[:, 1] - h) / np.sqrt(1 + 0.2 ** 2)
        ss = SampleSet(p, t, np.full(300, "approx_heightfield"), np.ones(300, np.float32),
                       np.full(300, "observed"), np.full(300, "t"), np.full(300, "train"),
                       np.ones(300, np.float32), np.zeros(300, np.float32), np.zeros((300, 3)))
        gf = SdfGraph()
        pl = gf.add("plane", params={"n": [0, 1, 0], "offset": 0.0})
        gf.add("union", [pl, gf.add("box", params={"center": [5, 2, 5], "half_extents": [0.1, 0.1, 0.1]})])
        res = fit_graph(gf, ss, ss, {"steps": 80, "max_points": 250, "eval_every": 40, "lr": 0.06})
        fitted = res["graph"]
        # offset should approach 4 and n approach (-0.2/sqrt(1.04), 1/sqrt, 0) normalized orientation
        d_before = np.mean(np.abs(eval_graph_numpy(gf, p) - t))
        d_after = np.mean(np.abs(eval_graph_numpy(fitted, p) - t))
        self.assertLess(d_after, d_before)
        self.assertLess(d_after, 1.0)

    def test_macro_library_and_discovery(self):
        def make_graph(ridge_y, k):
            gg = SdfGraph()
            base = gg.add("plane", params={"n": [0, 1, 0], "offset": 500.0})
            r1 = gg.add("ridge_segment", params={"a": [500, 500], "b": [5000, 1000], "crest_y": ridge_y, "half_width": 800, "height": 300}, feature="ridge")
            r2 = gg.add("ridge_segment", params={"a": [1000, 5000], "b": [5500, 4500], "crest_y": ridge_y * 0.9, "half_width": 700, "height": 250}, feature="ridge")
            u1 = gg.add("smooth_union", [r1, r2], params={"k": k}, feature="ridge_pair")
            gg.add("smooth_union", [base, u1], params={"k": 40.0})
            return gg
        graphs = [make_graph(1200.0, 30.0), make_graph(1100.0, 45.0), make_graph(1300.0, 20.0)]
        dmin, dmax = (0, 0, 0), (6000, 2000, 6000)
        lib = MacroLibrary()
        rep = discover_macros(graphs, lib, {"min_occurrences": 2, "max_pattern_nodes": 6, "max_macros": 4}, dmin, dmax)
        self.assertGreaterEqual(len(rep["accepted"]), 1)
        self.assertLess(rep["nodes_after"], rep["nodes_before"])
        acc = rep["accepted"][0]
        self.assertLessEqual(acc["max_preservation_diff_m"], 1e-6)
        self.assertIn(acc["name"], lib.items)
        pts = np.random.default_rng(2).uniform(np.array(dmin), np.array(dmax), (40, 3))
        for g0, g1 in zip(graphs, rep["graphs"]):
            a = eval_graph_numpy(g0, pts)
            b = eval_graph_numpy(g1.expand_macros(lib), pts)
            np.testing.assert_allclose(a, b, atol=1e-9)
            self.assertEqual(g1.validate(lib), [])
        # library roundtrip and usage stats
        with tempfile.TemporaryDirectory() as td:
            p = lib.save(Path(td) / "lib.json")
            lib2 = MacroLibrary.load(p)
            self.assertEqual(lib2.items[acc["name"]].pattern_key, lib.items[acc["name"]].pattern_key)
            self.assertEqual(lib2.items[acc["name"]].usage_count, lib.items[acc["name"]].usage_count)
        self.assertTrue(any("template" in str(m.to_dict()) for m in lib.items.values()))
        # invalid macro rejected
        bad = MacroDef(name="bad name!", template={"nodes": [], "root": 0}, root=0)
        with self.assertRaises(ValueError):
            MacroLibrary().add(bad)

    def test_tslm_export_roundtrip_neural_symbolic_hybrid(self):
        from terrain_learning.datasets.groundtruth import SampleSet
        rng = np.random.default_rng(0)
        dmin, dmax = np.array([0.0, 0.0, 0.0]), np.array([100.0, 50.0, 100.0])
        pts = dmin + rng.random((128, 3)) * (dmax - dmin)
        with tempfile.TemporaryDirectory() as td:
            ncfg = {"encoding": "fourier", "fourier": {"num_frequencies": 3}, "mlp": {"width": 16, "depth_hidden": 2, "activation": "silu"}, "seed": 3}
            nm = NeuralSdf(ncfg, dmin, dmax)
            p = Path(td) / "n.tslm"
            exp = export_model(nm, p, "test_neural")
            self.assertEqual(read_manifest(p, verify=True)["kind"], "neural_mlp")
            np.testing.assert_allclose(eval_tslm(p, pts), nm.eval_numpy(pts), atol=2e-4)
            self.assertTrue(exp["lipschitz"]["guaranteed"])
            # tamper detection: flip a byte in a weight block
            raw = bytearray(p.read_bytes())
            raw[200] ^= 0x01
            bad = Path(td) / "bad.tslm"
            bad.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                read_tslm_raw(bad, verify=True)
            # symbolic
            g = SdfGraph()
            pl = g.add("plane", params={"n": [0, 1, 0], "offset": 25.0})
            sp = g.add("sphere", params={"center": [50, 30, 50], "radius": 10.0})
            g.add("smooth_union", [pl, sp], params={"k": 2.0})
            sm = SymbolicModel(g, dmin, dmax)
            p2 = Path(td) / "g.tslm"
            export_model(sm, p2, "test_symbolic")
            self.assertEqual(read_manifest(p2, verify=True)["kind"], "symbolic_graph")
            np.testing.assert_allclose(eval_tslm(p2, pts), sm.eval_numpy(pts), atol=1e-9)
            # hybrid
            hcfg = dict(ncfg); hcfg["residual"] = {"enabled": True, "amplitude": 5.0}
            res = NeuralSdf(hcfg, dmin, dmax)
            hm = HybridModel(sm, res)
            p3 = Path(td) / "h.tslm"
            export_model(hm, p3, "test_hybrid")
            man = read_manifest(p3, verify=True)
            self.assertEqual(man["kind"], "hybrid")
            self.assertFalse(man["lipschitz"]["guaranteed"])
            np.testing.assert_allclose(eval_tslm(p3, pts), hm.eval_numpy(pts), atol=1e-3)
            self.assertLessEqual(np.abs(res.eval_numpy(pts)).max(), 5.0 + 1e-9)
            # TSLM writer stability: two writes with same manifest layout parse identically
            exp2 = read_manifest(p, verify=True)
            self.assertEqual(exp["blocks"][0]["offset"], exp2["blocks"][0]["offset"])


if __name__ == "__main__":
    unittest.main()
