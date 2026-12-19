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

    (OUT / "fixtures.json").write_text(json.dumps(fixtures, indent=1))
    print(f"fixtures written to {OUT}: neural, hash, symbolic ({len(g.nodes)} nodes), hybrid, ill-conditioned (L={L:.2f}, naive misses={misses}/{len(rays)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
