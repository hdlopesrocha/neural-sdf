#!/usr/bin/env python3
"""Generate deterministic TSLM fixtures and reference values for the C++
tests.  Run automatically by `make test-cpp`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from terrain_learning.datasets.groundtruth import SampleSet  # noqa: E402
from terrain_learning.export.tslm import eval_tslm, export_model  # noqa: E402
from terrain_learning.grammar.graph import SdfGraph  # noqa: E402
from terrain_learning.models.hybrid import HybridModel  # noqa: E402
from terrain_learning.models.neural_sdf import NeuralSdf  # noqa: E402
from terrain_learning.models.symbolic import SymbolicModel  # noqa: E402

OUT = Path(__file__).resolve().parent / "fixtures"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> int:
    rng = np.random.default_rng(1234)
    fixtures: dict = {}

    # ---- 1. simple Fourier neural model -----------------------------------
    dmin, dmax = np.array([0.0, 0.0, 0.0]), np.array([100.0, 40.0, 100.0])
    ncfg = {"encoding": "fourier", "fourier": {"num_frequencies": 3, "include_input": True, "sigma": 1.0, "axis_aligned": False, "seed": 5},
            "mlp": {"width": 12, "depth_hidden": 2, "activation": "silu", "final_scale": 3.0}, "seed": 7}
    nm = NeuralSdf(ncfg, dmin, dmax)
    pts = dmin + rng.random((64, 3)) * (dmax - dmin)
    export_model(nm, OUT / "tiny_neural.tslm", "fixture_neural")
    fixtures["neural"] = {"points": pts.tolist(), "values": eval_tslm(str(OUT / "tiny_neural.tslm"), pts).tolist(),
                          "lipschitz": float(nm.analytic_lipschitz_bound()),
                          "bounds_min": dmin.tolist(), "bounds_max": dmax.tolist()}

    # second neural fixture (different seed) for fused two-model Vulkan blend tests
    ncfg_b = dict(ncfg); ncfg_b["seed"] = 9
    ncfg_b["mlp"] = dict(ncfg["mlp"]); ncfg_b["mlp"]["final_scale"] = 2.5
    nm_b = NeuralSdf(ncfg_b, dmin, dmax)
    export_model(nm_b, OUT / "tiny_neural_b.tslm", "fixture_neural_b")

    # small trained planar neural fixture for renderer CPU/GPU parity and
    # ray-marching benchmarks (well-defined zero surface inside model bounds)
    from terrain_learning.autodiff.nn import Adam
    from terrain_learning.training.losses import LossConfig, compute_losses
    from terrain_learning.training.sampler import Batch
    rng_plane = np.random.default_rng(505)
    pm = NeuralSdf({"encoding": "fourier",
                    "fourier": {"num_frequencies": 3, "include_input": True, "sigma": 1.0,
                                "axis_aligned": False, "seed": 1},
                    "mlp": {"width": 16, "depth_hidden": 2, "activation": "silu", "final_scale": 0.5},
                    "seed": 2}, dmin, dmax)
    opt_p = Adam(pm.parameters(), lr=0.02, weight_decay=1e-4, clip_norm=20.0)
    lc_p = LossConfig(lambda_sdf=1.0, lambda_eikonal=0.05, lambda_normal=0.02,
                      distance_scale=20.0, eikonal_mode="unit")
    for _ in range(180):
        pp = dmin + rng_plane.random((256, 3)) * (dmax - dmin)
        bb = Batch(points=pp, targets=pp[:, 1] - 20.0, weights=np.ones(256),
                   eikonal_weight=np.ones(256), normal_weight=np.ones(256),
                   normals=np.tile([0.0, 1.0, 0.0], (256, 1)), indices=np.arange(256),
                   field_class=np.full(256, "EXACT_SDF"))
        bd = compute_losses(pm, bb, lc_p, need_grad=True)
        bd.total.backward(); opt_p.step(); opt_p.zero_grad()
    export_model(pm, OUT / "tiny_plane.tslm", "fixture_plane_neural",
                 {"note": "small trained planar neural fixture for renderer parity/benchmarks; surface y ~ 20 m"})
    plane_pts = dmin + rng_plane.random((32, 3)) * (dmax - dmin)
    fixtures["plane"] = {"points": plane_pts.tolist(),
                         "values": eval_tslm(str(OUT / "tiny_plane.tslm"), plane_pts).tolist(),
                         "bounds_min": dmin.tolist(), "bounds_max": dmax.tolist()}

    # smaller/lower-capacity coarse planar neural partner for fused LoD tests
    pc = NeuralSdf({"encoding": "fourier",
                    "fourier": {"num_frequencies": 2, "include_input": True, "sigma": 1.0,
                                "axis_aligned": False, "seed": 3},
                    "mlp": {"width": 10, "depth_hidden": 1, "activation": "silu", "final_scale": 0.5},
                    "seed": 4}, dmin, dmax)
    opt_c = Adam(pc.parameters(), lr=0.02, weight_decay=1e-4, clip_norm=20.0)
    for _ in range(80):
        pp = dmin + rng_plane.random((128, 3)) * (dmax - dmin)
        bb = Batch(points=pp, targets=pp[:, 1] - 20.0, weights=np.ones(128),
                   eikonal_weight=np.ones(128), normal_weight=np.ones(128),
                   normals=np.tile([0.0, 1.0, 0.0], (128, 1)), indices=np.arange(128),
                   field_class=np.full(128, "EXACT_SDF"))
        bd = compute_losses(pc, bb, lc_p, need_grad=True)
        bd.total.backward(); opt_c.step(); opt_c.zero_grad()
    export_model(pc, OUT / "tiny_plane_coarse.tslm", "fixture_plane_coarse",
                 {"note": "coarse planar neural partner for fused Vulkan LoD tests"})

    # compact hierarchical model fixture for Python/C++ hierarchical TSLM parity
    from terrain_learning.models.hierarchical import HierarchicalNeuralSdf
    hh = HierarchicalNeuralSdf({
        "global": {"encoding": "fourier",
                   "fourier": {"num_frequencies": 2, "include_input": True, "sigma": 1.0,
                               "axis_aligned": False, "seed": 5},
                   "mlp": {"width": 8, "depth_hidden": 1, "activation": "silu", "final_scale": 0.5},
                   "residual": {"enabled": False, "amplitude": 0.0}, "seed": 7},
        "medium": {"encoding": "fourier",
                   "fourier": {"num_frequencies": 2, "include_input": True, "sigma": 1.0,
                               "axis_aligned": False, "seed": 8},
                   "mlp": {"width": 8, "depth_hidden": 1, "activation": "silu", "final_scale": 0.2},
                   "residual": {"enabled": True, "amplitude": 5.0}, "seed": 9},
        "fine": {"encoding": "fourier_hash",
                 "fourier": {"num_frequencies": 1, "include_input": True, "sigma": 1.0,
                             "axis_aligned": True, "seed": 10},
                 "hash": {"num_levels": 2, "base_resolution": 4, "max_resolution": 8,
                          "features_per_level": 2, "table_size": 32},
                 "mlp": {"width": 6, "depth_hidden": 1, "activation": "silu", "final_scale": 0.1},
                 "residual": {"enabled": True, "amplitude": 1.0}, "seed": 11},
    }, dmin, dmax)
    export_model(hh, OUT / "tiny_hierarchical.tslm", "fixture_hierarchical")
    hpts = dmin + rng_plane.random((32, 3)) * (dmax - dmin)
    fixtures["hierarchical"] = {"points": hpts.tolist(),
                                "values": eval_tslm(str(OUT / "tiny_hierarchical.tslm"), hpts).tolist(),
                                "bounds_min": dmin.tolist(), "bounds_max": dmax.tolist(),
                                "active_branches": hh.active_branches}

    # trained heteroscedastic fixture (mean field + variance head) for export,
    # calibration and native-mean parity tests
    from terrain_learning.models.heteroscedastic import HeteroscedasticNeuralSdf
    hm = HeteroscedasticNeuralSdf({
        "encoding": "fourier",
        "fourier": {"num_frequencies": 2, "include_input": True, "sigma": 1.0,
                    "axis_aligned": False, "seed": 13},
        "mlp": {"width": 10, "depth_hidden": 1, "activation": "silu", "final_scale": 0.5},
        "variance": {"width": 8, "depth_hidden": 1, "final_scale": 0.05, "seed": 14},
        "seed": 15,
    }, dmin, dmax)
    export_model(hm, OUT / "tiny_hetero.tslm", "fixture_hetero")
    from terrain_learning.export.tslm import eval_tslm_sigma
    hpts2 = dmin + rng_plane.random((24, 3)) * (dmax - dmin)
    fixtures["hetero"] = {"points": hpts2.tolist(),
                          "values": eval_tslm(str(OUT / "tiny_hetero.tslm"), hpts2).tolist(),
                          "sigma": eval_tslm_sigma(str(OUT / "tiny_hetero.tslm"), hpts2).tolist(),
                          "bounds_min": dmin.tolist(), "bounds_max": dmax.tolist()}

    # spatial LoD octree fixture aligned with the planar renderer fixture
    from terrain_learning.lod.octree import NeuralOctree
    from terrain_learning.export.tslm import read_tslm_raw
    pman, pblocks = read_tslm_raw(OUT / "tiny_plane.tslm", verify=True)
    oct_plane = NeuralOctree()
    oct_plane.build_adaptive(lambda p: eval_tslm(pman, p, pblocks), dmin, dmax,
                             max_depth=3, node_budget=80, error_threshold=0.2,
                             min_leaf_size=10.0, loD=0)
    oct_plane.save(OUT / "tiny_plane_octree.tslo")
    fixtures["plane_octree"] = {"file": "tiny_plane_octree.tslo", "nodes": len(oct_plane.nodes),
                                "leaves": oct_plane.leaf_count()}

    # ladder metadata fixture for runtime LoD selection tests
    export_model(nm, OUT / "ladder_neural.tslm", "fixture_ladder_neural",
                 {"lod_levels": [
                     {"level": 0, "name": "full", "surface_error_m": 0.1},
                     {"level": 1, "name": "coarse", "surface_error_m": 1.2},
                 ]})

    # ---- 2. Fourier + hash-grid neural model ------------------------------
    hcfg = {"encoding": "fourier_hash", "fourier": {"num_frequencies": 2, "include_input": True, "sigma": 1.0, "seed": 1},
            "hash": {"num_levels": 2, "base_resolution": 4, "max_resolution": 8, "features_per_level": 2, "table_size": 64},
            "mlp": {"width": 10, "depth_hidden": 1, "activation": "tanh", "final_scale": 2.0}, "seed": 11}
    hm = NeuralSdf(hcfg, dmin, dmax)
    export_model(hm, OUT / "tiny_hash.tslm", "fixture_hash")
    fixtures["hash"] = {"points": pts.tolist(), "values": eval_tslm(str(OUT / "tiny_hash.tslm"), pts).tolist()}

    # ---- 3. symbolic graph exercising every primitive and operator --------
    g = SdfGraph()
    n_plane = g.add("plane", params={"n": [0.1, 0.99, 0.0], "offset": 15.0}, feature="base")
    n_sphere = g.add("sphere", params={"center": [20, 18, 20], "radius": 6.0}, feature="hill")
    n_ell = g.add("ellipsoid", params={"center": [70, 20, 25], "radii": [8, 5, 6]})
    n_box = g.add("box", params={"center": [45, 14, 70], "half_extents": [5, 3, 4]})
    n_rbox = g.add("rounded_box", params={"center": [60, 12, 80], "half_extents": [4, 3, 4], "round": 1.0})
    n_cap = g.add("capsule", params={"a": [5, 10, 80], "b": [25, 14, 90], "ra": 0.0, "radius": 2.5}) if False else g.add("capsule", params={"a": [5, 10, 80], "b": [25, 14, 90], "radius": 2.5})
    n_cyl = g.add("cylinder", params={"center": [85, 12, 55], "axis": [0.2, 0.97, 0.1], "radius": 3.0, "half_height": 5.0})
    n_cone = g.add("cone", params={"a": [10, 8, 10], "b": [16, 22, 12], "ra": 4.0, "rb": 1.2})
    n_torus = g.add("torus", params={"center": [40, 10, 35], "axis": [0.1, 0.99, 0.05], "major_radius": 7.0, "minor_radius": 1.8})
    n_patch = g.add("heightfield_patch", params={"center_x": 50.0, "center_z": 50.0, "size_x": 60.0, "size_z": 60.0,
                                                 "heights": [[8.0, 10.0, 9.0], [9.0, 14.0, 11.0], [7.0, 9.0, 8.0]]}, feature="patch")
    n_ridge = g.add("ridge_segment", params={"a": [15, 60], "b": [70, 85], "crest_y": 26.0, "half_width": 12.0, "height": 14.0}, feature="ridge")
    n_valley = g.add("valley_segment", params={"a": [5, 40], "b": [60, 20], "rim_y": 22.0, "half_width": 9.0, "depth": 10.0}, feature="valley")
    n_channel = g.add("channel_segment", params={"a": [60, 5], "b": [95, 45], "rim_y": 20.0, "half_width": 7.0, "depth": 6.0, "flat_half_width": 2.0}, feature="channel")
    n_cliff = g.add("cliff_segment", params={"a": [80, 10], "b": [95, 25], "base_y": 4.0, "top_y": 24.0, "half_thickness": 2.5}, feature="cliff")
    n_union = g.add("smooth_union", [n_plane, n_sphere], params={"k": 3.0})
    n_union2 = g.add("smooth_union", [n_union, n_ell], params={"k": 2.0})
    n_int = g.add("intersection", [n_union2, g.add("box", params={"center": [50, 20, 50], "half_extents": [49.5, 30.0, 49.5]})])
    n_sub = g.add("smooth_subtraction", [n_int, n_valley], params={"k": 1.5})
    n_sub2 = g.add("smooth_subtraction", [n_sub, n_channel], params={"k": 1.0})
    n_sub3 = g.add("subtraction", [n_sub2, n_box])
    n_u = g.add("smooth_union", [n_sub3, n_ridge], params={"k": 2.0})
    n_ru = g.add("union", [n_u, n_rbox])
    n_ru2 = g.add("union", [n_ru, n_cap])
    n_ru3 = g.add("union", [n_ru2, n_cyl])
    n_ru4 = g.add("union", [n_ru3, n_cone])
    n_ru5 = g.add("union", [n_ru4, n_torus])
    n_si = g.add("smooth_intersection", [g.add("sphere", params={"center": [50, 5, 50], "radius": 60.0}), n_ru5], params={"k": 1.5})
    n_pu = g.add("smooth_union", [n_si, n_patch], params={"k": 2.5})
    n_pu2 = g.add("union", [n_pu, n_cliff])
    # transform + rotation + scaling + bounded deformation + repeat on small shapes
    n_t = g.add("transform", [g.add("sphere", params={"center": [0, 0, 0], "radius": 1.0})],
                params={"t": [88, 12, 88], "rotation": [0.2, 0.5, -0.1], "scale": 3.0})
    n_rot = g.add("rotation", [g.add("box", params={"center": [0, 0, 0], "half_extents": [2, 1, 3]})],
                  params={"rotation": [0.3, 0.2, 0.4]})
    n_rot_t = g.add("transform", [n_rot], params={"t": [12, 9, 30], "rotation": [0, 0, 0], "scale": 1.5})
    n_sc = g.add("scaling", [g.add("sphere", params={"center": [5, 5, 0], "radius": 2.0})], params={"scale": 0.5})
    n_sc_t = g.add("transform", [n_sc], params={"t": [90, 8, 5], "rotation": [0, 0, 0], "scale": 4.0})
    n_rep = g.add("repeat", [g.add("sphere", params={"center": [0, 0, 0], "radius": 1.2})],
                  params={"period": [4.0, 0.0, 0.0], "count": [3, 1, 1]})
    n_rep_t = g.add("transform", [n_rep], params={"t": [35, 9, 92], "rotation": [0, 0, 0], "scale": 1.0})
    n_def = g.add("bounded_deformation", [g.add("plane", params={"n": [0, 1, 0], "offset": 0.0})],
                  params={"amplitude": 1.5, "direction": [0, 1, 0], "frequency": [0.11, 0.0, 0.07], "phase": 0.4})
    n_def_t = g.add("transform", [n_def], params={"t": [20, 26, 86], "rotation": [0, 0, 0], "scale": 1.0})
    n_all = g.add("union", [n_pu2, n_t])
    n_all = g.add("union", [n_all, n_rot_t])
    n_all = g.add("union", [n_all, n_sc_t])
    n_all = g.add("union", [n_all, n_rep_t])
    n_all = g.add("union", [n_all, n_def_t])
    g.root = n_all
    assert g.validate() == [], g.validate()
    sm = SymbolicModel(g, dmin, dmax)
    export_model(sm, OUT / "tiny_symbolic.tslm", "fixture_symbolic")
    fixtures["symbolic"] = {"points": pts.tolist(), "values": eval_tslm(str(OUT / "tiny_symbolic.tslm"), pts).tolist(),
                            "nodes": len(g.nodes), "lipschitz": sm.lipschitz_bound(),
                            "structure_hash": g.structure_hash()}
    (OUT / "tiny_graph.json").write_text(json.dumps(g.to_dict(), indent=1))

    # ---- 3b. single ridge segment (guards 2-component segment parameters) ----
    gr = SdfGraph()
    gr.add("ridge_segment", params={"a": [20, 20], "b": [80, 80], "crest_y": 30.0, "half_width": 10.0, "height": 15.0})
    smr = SymbolicModel(gr, dmin, dmax)
    export_model(smr, OUT / "tiny_ridge.tslm", "fixture_ridge")
    rpts = np.array([[50., 28., 50.], [50., 10., 50.], [50., 35., 50.], [20., 25., 20.], [90., 25., 90.], [50., 28., 30.]])
    fixtures["ridge"] = {"points": rpts.tolist(), "values": eval_tslm(str(OUT / "tiny_ridge.tslm"), rpts).tolist()}

    # ---- 4. hybrid: symbolic base + bounded residual ----------------------
    hb = {"encoding": "fourier", "fourier": {"num_frequencies": 2, "include_input": True, "sigma": 1.0, "seed": 2},
          "mlp": {"width": 10, "depth_hidden": 1, "activation": "tanh", "final_scale": 2.0},
          "residual": {"enabled": True, "amplitude": 6.0}, "seed": 13}
    res = NeuralSdf(hb, dmin, dmax)
    hyb = HybridModel(sm, res)
    export_model(hyb, OUT / "tiny_hybrid.tslm", "fixture_hybrid")
    fixtures["hybrid"] = {"points": pts.tolist(), "values": eval_tslm(str(OUT / "tiny_hybrid.tslm"), pts).tolist(),
                          "amplitude": 6.0}
    (OUT / "tiny_graph_expanded.txt").write_text("")

    # ---- 5. ill-conditioned neural model for conservative marching --------
    # Search a small neural model + vertical rays where naive sphere tracing
    # (assumes 1-Lipschitz, no bisection) misses the surface while conservative
    # stepping with the validated analytic Lipschitz bound finds it.
    def conservative_march(model, origin, direction, L, max_steps=512, eps=0.02, step_scale=0.8, max_step=250.0, max_distance=20000.0):
        o = np.asarray(origin, float); dvec = np.asarray(direction, float); dvec = dvec / np.linalg.norm(dvec)
        t = 0.0
        def f(t_):
            return float(model.eval_numpy((o + dvec * t_)[None, :])[0])
        d = f(t)
        steps = 0
        for _ in range(max_steps):
            if abs(d) <= eps:
                return True, t, steps
            step = min(step_scale * abs(d) / L, max_step)
            nt = t + step
            nd = f(nt)
            if (d > 0) != (nd > 0):
                lo, hi = t, nt; dlo = d
                for _it in range(28):
                    mid = 0.5 * (lo + hi); dm = f(mid)
                    if (dlo > 0) == (dm > 0): lo, dlo = mid, dm
                    else: hi = mid
                return True, 0.5 * (lo + hi), steps + 1
            t, d = nt, nd
            steps += 1
            if t > max_distance:
                break
        return False, t, steps

    def naive_march(model, origin, direction, max_steps=512, eps=0.02, max_distance=20000.0):
        o = np.asarray(origin, float); dvec = np.asarray(direction, float); dvec = dvec / np.linalg.norm(dvec)
        t = 0.0
        for s in range(max_steps):
            d = float(model.eval_numpy((o + dvec * t)[None, :])[0])
            if abs(d) <= eps:
                return True, t, s + 1
            t += max(abs(d), eps * 0.1)
            if t > max_distance:
                break
        return False, t, max_steps

    # Train a small network on D*(p) = 2 (y - 5) - 0.35 |x - 5|, a field whose
    # gradient along y is ~2 (NOT 1-Lipschitz).  Naive sphere tracing steps by
    # |D| and jumps through the surface; conservative stepping with the
    # validated analytic Lipschitz bound + bisection finds it (more steps).
    from terrain_learning.autodiff import tensor as T
    from terrain_learning.autodiff.nn import Adam
    icfg = {"encoding": "fourier", "fourier": {"num_frequencies": 2, "include_input": True, "sigma": 1.0, "seed": 0},
            "mlp": {"width": 24, "depth_hidden": 2, "activation": "silu", "final_scale": 2.0}, "seed": 3}
    im = NeuralSdf(icfg, [0, 0, 0], [10, 10, 10])
    rng2 = np.random.default_rng(0)
    P_train = rng2.uniform(0, 10, (1500, 3))
    target = 2 * (P_train[:, 1] - 5) - 0.35 * np.abs(P_train[:, 0] - 5)
    opt = Adam(im.parameters(), lr=0.02)
    pt = T.tensor(target)
    for _step in range(250):
        d, _ = im.forward(P_train, need_grad=False)
        diff = (d - pt) / 5.0
        loss = (diff * diff).mean()
        loss.backward(); opt.step(); opt.zero_grad()
    L = float(im.analytic_lipschitz_bound())
    rays = []
    misses = 0
    for _ in range(16):
        x, z = rng2.uniform(1, 9, 2)
        origin = np.array([x, 10.0, z]); direction = np.array([0.0, -1.0, 0.0])
        nh, nt_, ns = naive_march(im, origin, direction, max_steps=512, max_distance=30.0)
        ch, ct, cs = conservative_march(im, origin, direction, L, max_steps=6000, max_distance=30.0)
        if ch and not nh:
            misses += 1
            rays.append({"origin": origin.tolist(), "dir": direction.tolist(), "naive_hit": bool(nh),
                         "conservative_hit": bool(ch), "conservative_t": float(ct),
                         "conservative_steps": int(cs), "true_crossing_t": float(10.0 - 5.0 + 0.175 * abs(x - 5) * 0.0)})
    assert misses >= 4, f"ill-conditioned fixture produced only {misses} naive misses"
    export_model(im, OUT / "ill_conditioned.tslm", "fixture_ill_conditioned")
    fixtures["ill"] = {"rays": rays, "lipschitz": L, "naive_misses": misses, "max_steps_conservative": 6000,
                       "note": "validated analytic Lipschitz bound is loose; conservative marching + bisection finds surfaces that naive |D| stepping skips (with many more steps)"}

    # ---- 6. NaN neural fixture (invalid field handling) -------------------
    nanm = NeuralSdf({"encoding": "fourier", "fourier": {"num_frequencies": 1, "include_input": True, "seed": 1},
                      "mlp": {"width": 8, "depth_hidden": 1, "activation": "silu", "final_scale": 1.0}, "seed": 2},
                     [0, 0, 0], [10, 10, 10])
    nan_path = OUT / "nan_neural.tslm"
    export_model(nanm, nan_path, "fixture_nan_neural")
    from terrain_learning.export.tslm import read_tslm_raw, write_tslm
    nan_manifest, nan_blocks = read_tslm_raw(nan_path, verify=True)
    first_weight = next(k for k in nan_blocks if k.startswith("mlp.layer") and k.endswith(".W"))
    nan_blocks[first_weight] = nan_blocks[first_weight].copy()
    nan_blocks[first_weight].reshape(-1)[0] = np.nan
    write_tslm(nan_path, nan_manifest, [(b["name"], nan_blocks[b["name"]], b["dtype"]) for b in nan_manifest["blocks"]])

    # ---- 7. thin slab symbolic fixture (conservative march regression) ----
    gs = SdfGraph()
    p_hi = gs.add("plane", params={"n": [0, 1, 0], "offset": 51.0})
    p_lo = gs.add("plane", params={"n": [0, -1, 0], "offset": -49.0})
    gs.add("intersection", [p_hi, p_lo], params={})
    slab_model = SymbolicModel(gs, [0.0, 0.0, 0.0], [10.0, 100.0, 10.0])
    export_model(slab_model, OUT / "thin_slab.tslm", "fixture_thin_slab")
    slab_probe = np.array([[5.0, 50.0, 5.0], [5.0, 52.0, 5.0], [5.0, 48.0, 5.0]])
    fixtures["thin_slab"] = {"probe": slab_probe.tolist(), "values": eval_tslm(str(OUT / "thin_slab.tslm"), slab_probe).tolist()}

    # ---- 8. malformed TSLM files (format hardening tests) ------------------
    import hashlib
    import struct
    import time
    mal_dir = OUT / "malformed"
    mal_dir.mkdir(exist_ok=True)

    def build_raw(blocks_spec, *, manifest_mut=None, header_version=1, manifest_version=1,
                  truncate=None, bad_digest=False, valid_bounds=True):
        """blocks_spec: list of dicts {name,dtype,shape,payload,offset?}."""
        payloads = [b["payload"] for b in blocks_spec]
        manifest = {
            "format": "TSLM", "format_version": manifest_version, "kind": "test",
            "bounds_min": [0.0, 0.0, 0.0], "bounds_max": [1.0, 1.0, 1.0],
            "checksums": {"algorithm": "SHA-256", "block_digests_included": True, "file_digest": "trailing_32_bytes"},
            "blocks": [],
        }
        if not valid_bounds:
            manifest["bounds_min"] = [0.0, 2.0, 0.0]
            manifest["bounds_max"] = [1.0, 1.0, 1.0]
        if manifest_mut:
            manifest_mut(manifest)
        start = 0
        for _ in range(12):
            mb = json.dumps(manifest, indent=1).encode("utf-8")
            start = (24 + len(mb) + 15) & ~15
            off = start
            descr = []
            for i, b in enumerate(blocks_spec):
                boff = b.get("offset", off)
                if "shape" not in b or "dtype" not in b:
                    descr.append({"name": b["name"], "dtype": b.get("dtype", "float32"),
                                  "shape": b.get("shape", [4]), "offset": boff,
                                  "nbytes": b.get("nbytes", len(b["payload"])),
                                  "sha256": b.get("sha256", hashlib.sha256(b["payload"]).hexdigest())})
                else:
                    descr.append({"name": b["name"], "dtype": b["dtype"], "shape": b["shape"],
                                  "offset": boff, "nbytes": b.get("nbytes", len(b["payload"])),
                                  "sha256": b.get("sha256", hashlib.sha256(b["payload"]).hexdigest())})
                if "offset" not in b:
                    off = (off + len(b["payload"]) + 15) & ~15
            manifest["blocks"] = descr
            if start == getattr(build_raw, "_last", None):
                break
            build_raw._last = start
        mb = json.dumps(manifest, indent=1).encode("utf-8")
        start = (24 + len(mb) + 15) & ~15
        out = bytearray(FILE_HEADER.pack(MAGIC, header_version, 0, len(mb), int(time.time())))
        out += mb
        out += b"\x00" * (start - len(out))
        for b in blocks_spec:
            if "offset" in b:
                target = b["offset"]
                if target >= len(out):
                    out += b"\x00" * (target - len(out))
                out += b["payload"]
            else:
                for p in [b["payload"]]:
                    out += p
                    pad = (16 - len(out) % 16) % 16
                    out += b"\x00" * pad
        return bytes(out)

    from terrain_learning.export.tslm import FILE_HEADER, MAGIC, _align16
    payload16 = np.arange(4, dtype="<f4").tobytes()
    def write_mal(name, raw):
        (mal_dir / name).write_bytes(raw)
        return "malformed/" + name

    # compute a valid file to derive data_start for offset tests
    valid_manifest = json.dumps({"format": "TSLM", "format_version": 1, "kind": "test",
                                 "bounds_min": [0, 0, 0], "bounds_max": [1, 1, 1], "blocks": []}).encode()
    # easiest: build valid raw then mutate manifest? We'll build via helper and inspect
    valid_blocks = [{"name": "a", "payload": payload16}, {"name": "b", "payload": payload16}]
    b1 = {"name": "a", "payload": payload16}
    b2 = {"name": "b", "payload": payload16}
    b2dup = {"name": "b", "payload": payload16}
    manifest_files = []
    def sha_of(p):
        return hashlib.sha256(p).hexdigest()
    # derive data_start for one-block valid manifest by calling build_raw-like loop
    tmp_manifest = {"format": "TSLM", "format_version": 1, "kind": "test",
                    "bounds_min": [0, 0, 0], "bounds_max": [1, 1, 1],
                    "checksums": {"algorithm": "SHA-256", "block_digests_included": True, "file_digest": "trailing_32_bytes"},
                    "blocks": []}
    fixed_offsets = []
    for _ in range(12):
        mb = json.dumps(tmp_manifest, indent=1).encode()
        start = (24 + len(mb) + 15) & ~15
        tmp_manifest["blocks"] = [{"name": "a", "dtype": "float32", "shape": [4], "offset": start,
                                   "nbytes": 16, "sha256": sha_of(payload16)}]
        if fixed_offsets and fixed_offsets[-1] == start:
            break
        fixed_offsets.append(start)
    data_start = start

    # 8a. valid control
    raw_valid = bytearray()
    mb = json.dumps({**tmp_manifest, "blocks": [{"name": "a", "dtype": "float32", "shape": [4],
                                                   "offset": data_start, "nbytes": 16,
                                                   "sha256": sha_of(payload16)}]}, indent=1).encode()
    # rebuild with final manifest length fixed point to guarantee offset consistency
    ctrl = {"format": "TSLM", "format_version": 1, "kind": "test", "bounds_min": [0, 0, 0], "bounds_max": [1, 1, 1],
            "checksums": {"algorithm": "SHA-256", "block_digests_included": True, "file_digest": "trailing_32_bytes"},
            "blocks": []}
    ds = 0
    for _ in range(12):
        mb = json.dumps(ctrl, indent=1).encode()
        ns = _align16(24 + len(mb))
        ctrl["blocks"] = [{"name": "a", "dtype": "float32", "shape": [4], "offset": ns, "nbytes": 16,
                           "sha256": sha_of(payload16)}]
        if ns == ds:
            break
        ds = ns
    mb = json.dumps(ctrl, indent=1).encode()
    data_start = _align16(24 + len(mb))
    out = bytearray(FILE_HEADER.pack(MAGIC, 1, 0, len(mb), int(time.time()))) + mb
    out += b"\x00" * (data_start - len(out)) + payload16
    pad = (16 - len(out) % 16) % 16
    out += b"\x00" * pad
    good_raw = bytes(out) + hashlib.sha256(bytes(out)).digest()
    (mal_dir / "valid_control.tslm").write_bytes(good_raw)

    def finalize(manifest_obj, payload_blocks, *, header_version=1, mutate_raw=None, flip_digest=False):
        mb = json.dumps(manifest_obj, indent=1).encode()
        ds = _align16(24 + len(mb))
        # manifest offsets must match final bytes; caller supplies offsets already
        arr = bytearray(FILE_HEADER.pack(MAGIC, header_version, 0, len(mb), int(time.time()))) + mb
        arr += b"\x00" * (ds - len(arr))
        for p in payload_blocks:
            arr += p
            arr += b"\x00" * ((16 - len(arr) % 16) % 16)
        if mutate_raw:
            arr = mutate_raw(arr)
        digest = hashlib.sha256(bytes(arr)).digest()
        if flip_digest:
            digest = bytes([digest[0] ^ 0xFF]) + digest[1:]
        return bytes(arr) + digest

    # helper to build a manifest fixed point for descriptors
    def craft(descriptors_fn, payload_blocks, **kw):
        m = {"format": "TSLM", "format_version": 1, "kind": "test",
             "bounds_min": [0, 0, 0], "bounds_max": [1, 1, 1],
             "checksums": {"algorithm": "SHA-256", "block_digests_included": True, "file_digest": "trailing_32_bytes"},
             "blocks": []}
        last = None
        for _ in range(15):
            mb = json.dumps(m, indent=1).encode()
            ds = _align16(24 + len(mb))
            m["blocks"] = descriptors_fn(ds)
            if ds == last:
                break
            last = ds
        return finalize(m, payload_blocks, **kw)

    malformed = []
    # overlap: two block descriptors point at same offset with same payload
    malformed.append(write_mal("overlap.tslm", craft(lambda ds: [
        {"name": "a", "dtype": "float32", "shape": [4], "offset": ds, "nbytes": 16, "sha256": sha_of(payload16)},
        {"name": "b", "dtype": "float32", "shape": [4], "offset": ds, "nbytes": 16, "sha256": sha_of(payload16)},
    ], [payload16])))
    # duplicate block name at two offsets
    payload16b = np.array([5, 6, 7, 8], dtype="<f4").tobytes()
    malformed.append(write_mal("duplicate_name.tslm", craft(lambda ds: [
        {"name": "a", "dtype": "float32", "shape": [4], "offset": ds, "nbytes": 16, "sha256": sha_of(payload16)},
        {"name": "a", "dtype": "float32", "shape": [4], "offset": ds + 16, "nbytes": 16, "sha256": sha_of(payload16b)},
    ], [payload16, payload16b])))
    # offset inside manifest (before data start)
    malformed.append(write_mal("offset_in_manifest.tslm", craft(lambda ds: [
        {"name": "a", "dtype": "float32", "shape": [4], "offset": 32, "nbytes": 16, "sha256": sha_of(payload16)},
    ], [payload16])))
    # zero shape dimension
    malformed.append(write_mal("zero_shape.tslm", craft(lambda ds: [
        {"name": "a", "dtype": "float32", "shape": [0, 4], "offset": ds, "nbytes": 0, "sha256": sha_of(b"")},
    ], [b""])))
    # huge shape product / overflow
    malformed.append(write_mal("huge_shape.tslm", craft(lambda ds: [
        {"name": "a", "dtype": "float32", "shape": [100000, 100000, 100000], "offset": ds, "nbytes": 16,
         "sha256": sha_of(payload16)},
    ], [payload16])))
    # shape/nbytes mismatch
    malformed.append(write_mal("shape_mismatch.tslm", craft(lambda ds: [
        {"name": "a", "dtype": "float32", "shape": [2], "offset": ds, "nbytes": 16, "sha256": sha_of(payload16)},
    ], [payload16])))
    # unknown dtype
    malformed.append(write_mal("unknown_dtype.tslm", craft(lambda ds: [
        {"name": "a", "dtype": "float64", "shape": [2], "offset": ds, "nbytes": 16, "sha256": sha_of(payload16)},
    ], [payload16])))
    # bad manifest version
    def _badfmt(m):
        m["format_version"] = 2
    m_badfmt = {"format": "TSLM", "format_version": 2, "kind": "test", "bounds_min": [0, 0, 0], "bounds_max": [1, 1, 1],
                "checksums": {"algorithm": "SHA-256"}, "blocks": []}
    last = None
    for _ in range(15):
        mb = json.dumps(m_badfmt, indent=1).encode(); ds = _align16(24 + len(mb))
        m_badfmt["blocks"] = [{"name": "a", "dtype": "float32", "shape": [4], "offset": ds, "nbytes": 16,
                               "sha256": sha_of(payload16)}]
        if ds == last: break
        last = ds
    malformed.append(write_mal("bad_manifest_version.tslm", finalize(m_badfmt, [payload16])))
    # trailing digest flip
    malformed.append(write_mal("bad_digest.tslm", craft(lambda ds: [
        {"name": "a", "dtype": "float32", "shape": [4], "offset": ds, "nbytes": 16, "sha256": sha_of(payload16)},
    ], [payload16], flip_digest=True)))
    # truncated file
    good = (mal_dir / "valid_control.tslm").read_bytes()
    malformed.append(write_mal("truncated.tslm", good[:len(good) // 2]))
    # unsupported file header version
    malformed.append(write_mal("bad_header_version.tslm", craft(lambda ds: [
        {"name": "a", "dtype": "float32", "shape": [4], "offset": ds, "nbytes": 16, "sha256": sha_of(payload16)},
    ], [payload16], header_version=9)))
    fixtures["malformed_tslm"] = malformed
    # also make a malformed file where payload digest is wrong
    def wrong_block_digest(ds):
        return [{"name": "a", "dtype": "float32", "shape": [4], "offset": ds, "nbytes": 16,
                 "sha256": "0" * 64}]
    malformed.append(write_mal("bad_block_digest.tslm", craft(wrong_block_digest, [payload16])))
    fixtures["malformed_tslm"] = malformed

    # ---- 9. compact TSLO v2 shared-representation octree fixture ----------
    from terrain_learning.lod.octree import FLAG_SHARED, NeuralOctree, OctreeNode
    def periodic_spheres(p):
        p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
        cell = np.floor(p / 2.0)
        centers = cell * 2.0 + 1.0
        return np.linalg.norm(p - centers, axis=1) - 0.35
    ot = NeuralOctree()
    root = OctreeNode(mn=np.zeros(3), size=4.0, corners=periodic_spheres(np.array([[((c >> 2) & 1) * 4.0, ((c >> 1) & 1) * 4.0, (c & 1) * 4.0] for c in range(8)])), children=[-1] * 8)
    ot.nodes = [root]
    for c in range(8):
        mn = np.array([((c >> 2) & 1) * 2.0, ((c >> 1) & 1) * 2.0, (c & 1) * 2.0])
        pts8 = np.array([[mn[0] + ((k >> 2) & 1) * 2.0, mn[1] + ((k >> 1) & 1) * 2.0, mn[2] + (k & 1) * 2.0] for k in range(8)])
        ot.nodes.append(OctreeNode(mn=mn, size=2.0, corners=periodic_spheres(pts8), parent=0))
        root.children[c] = len(ot.nodes) - 1
    ot.domain_min = np.zeros(3); ot.domain_max = np.full(3, 4.0)
    ded = ot.deduplicate(periodic_spheres, descriptor_mode="corner")
    assert ded["merged"] == 7, ded
    eval_pts = np.array([[0.5, 0.5, 0.5], [1.0, 1.0, 1.0], [3.2, 1.4, 2.7], [2.4, 3.1, 1.8], [3.9, 3.9, 3.9]])
    vals_v1 = ot.eval_trilinear(eval_pts)
    v1_path = OUT / "shared_octree.tslo"
    v2_path = OUT / "compact_octree.tslo"
    ot.save(v1_path, compact=False)
    ot.save(v2_path, compact=True)
    back = NeuralOctree.load(v2_path)
    vals_v2 = back.eval_trilinear(eval_pts)
    assert np.allclose(vals_v1, vals_v2, atol=1e-6, equal_nan=True), (vals_v1, vals_v2)
    assert v2_path.stat().st_size < v1_path.stat().st_size
    fixtures["compact_octree"] = {
        "file": "compact_octree.tslo", "v1_file": "shared_octree.tslo", "v2_size": v2_path.stat().st_size,
        "v1_size": v1_path.stat().st_size, "nodes": len(ot.nodes), "leaves": ot.leaf_count(),
        "merged": ded["merged"], "points": eval_pts.tolist(), "values": vals_v1.tolist(),
    }

    (OUT / "fixtures.json").write_text(json.dumps(fixtures, indent=1))
    print(f"fixtures written to {OUT}: neural, hash, symbolic ({len(g.nodes)} nodes), hybrid, ill-conditioned (L={L:.2f}, naive misses={misses}/{len(rays)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
