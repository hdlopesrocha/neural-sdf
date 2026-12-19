"""Terrain-oriented SDF graph construction and gradient-based parameter
fitting (Adam over Tensor-graph parameters, validation-based selection)."""

from __future__ import annotations

import copy
import math
import time
from typing import Any

import numpy as np

from ..autodiff import tensor as T
from ..autodiff.nn import Adam
from ..datasets.groundtruth import SampleSet
from ..datasets.raster import Heightfield
from ..logging_util import get_logger
from .evaluate import TensorGraphEvaluator, eval_graph_numpy
from .graph import SdfGraph

log = get_logger("grammar.fit")

DEFAULT_BUILD_CONFIG: dict[str, Any] = {
    "n_ridges": 3,
    "n_valleys": 2,
    "patch_grid": [5, 5],
    "use_channels": True,
    "ridge_percentile": 92.0,
    "valley_percentile": 8.0,
    "smooth_k_ridge": 40.0,
    "smooth_k_valley": 25.0,
    "smooth_k_patch": 60.0,
    "seed": 0,
}


def _kmeans(points: np.ndarray, k: int, rng: np.random.Generator, iters: int = 25) -> np.ndarray:
    n = points.shape[0]
    k = max(1, min(k, n))
    # k-means++ seeding
    centers = [points[rng.integers(0, n)]]
    for _ in range(1, k):
        d2 = np.min(((points[:, None, :] - np.array(centers)[None, :, :]) ** 2).sum(axis=2), axis=1)
        probs = d2 / max(d2.sum(), 1e-12)
        centers.append(points[rng.choice(n, p=probs)])
    centers_arr = np.array(centers, dtype=np.float64)
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(iters):
        d2 = ((points[:, None, :] - centers_arr[None, :, :]) ** 2).sum(axis=2)
        labels = np.argmin(d2, axis=1)
        for j in range(k):
            m = labels == j
            if m.any():
                centers_arr[j] = points[m].mean(axis=0)
    return labels


def _segment_from_cluster(xz: np.ndarray, extent: float) -> tuple[list[float], list[float], float]:
    mean = xz.mean(axis=0)
    centered = xz - mean
    cov = centered.T @ centered / max(len(xz), 1)
    vals, vecs = np.linalg.eigh(cov)
    direction = vecs[:, np.argmax(vals)]
    proj = centered @ direction
    perp = centered @ np.array([-direction[1], direction[0]])
    a = mean + direction * proj.min()
    b = mean + direction * proj.max()
    spread = float(np.std(perp)) if len(perp) > 1 else 0.0
    return [float(np.clip(a[0], 0, extent)), float(np.clip(a[1], 0, extent))], \
           [float(np.clip(b[0], 0, extent)), float(np.clip(b[1], 0, extent))], spread


def build_terrain_graph(hf: Heightfield, domain_min, domain_max,
                        config: dict[str, Any] | None = None) -> SdfGraph:
    """Construct an initial terrain SDF graph for a heightfield region:
    base half-space + ridge segments (smooth-union) - valley/channel cuts
    (smooth-subtraction) + a bilinear heightfield patch."""
    cfg = copy.deepcopy(DEFAULT_BUILD_CONFIG)
    cfg.update(config or {})
    rng = np.random.default_rng(int(cfg["seed"]))
    w, h = hf.width, hf.height
    xs = (np.arange(w) + 0.5) * hf.pixel_size
    zs = (np.arange(h) + 0.5) * hf.pixel_size
    gx, gz = np.meshgrid(xs, zs)
    vals = hf.data
    valid = np.isfinite(vals)
    px = gx[valid].astype(np.float64)
    pz = gz[valid].astype(np.float64)
    ph = vals[valid].astype(np.float64)
    if px.size == 0:
        raise ValueError("heightfield has no valid cells")
    extent_x, extent_z = hf.extent_x, hf.extent_z
    relief = float(ph.max() - ph.min())
    base_y = float(np.percentile(ph, 25.0)) - 0.02 * relief
    domain_half = 0.5 * (np.asarray(domain_max, dtype=np.float64) - np.asarray(domain_min, dtype=np.float64))

    graph = SdfGraph()
    base_id = graph.add("plane", params={"n": [0.0, 1.0, 0.0], "offset": base_y}, feature="base_plane")
    prev = base_id

    # --- ridges: high-percentile clusters fitted with principal segments ----
    ridge_pct = float(cfg["ridge_percentile"])
    sel = ph >= np.percentile(ph, ridge_pct)
    ridge_points = np.stack([px[sel], pz[sel]], axis=1)
    ridge_h = ph[sel]
    n_ridges = int(cfg["n_ridges"])
    if n_ridges > 0 and ridge_points.shape[0] >= n_ridges * 5:
        labels = _kmeans(ridge_points / np.array([extent_x, extent_z]), n_ridges, rng)
        clusters = []
        for j in range(n_ridges):
            m = labels == j
            if m.sum() < 8:
                continue
            clusters.append((m.sum(), j, m))
        clusters.sort(reverse=True)
        for _, j, m in clusters[:n_ridges]:
            a, b, spread = _segment_from_cluster(ridge_points[m], max(extent_x, extent_z))
            if math.hypot(b[0] - a[0], b[1] - a[1]) < 0.15 * max(extent_x, extent_z):
                # extend a short cluster along its principal direction
                direction = np.array(b) - np.array(a)
                nrm = np.linalg.norm(direction)
                if nrm < 1e-6:
                    continue
                direction /= nrm
                mid = 0.5 * (np.array(a) + np.array(b))
                half_len = 0.12 * max(extent_x, extent_z)
                a = (mid - direction * half_len).tolist()
                b = (mid + direction * half_len).tolist()
            crest_y = float(np.percentile(ridge_h[m], 98.0))
            half_width = float(np.clip(1.6 * spread + 0.06 * max(extent_x, extent_z), 150.0, 0.35 * max(extent_x, extent_z)))
            height = float(max(crest_y - base_y, 0.05 * relief))
            rid = graph.add("ridge_segment", params={
                "a": a, "b": b, "crest_y": crest_y, "half_width": half_width, "height": height,
            }, feature="ridge")
            prev = graph.add("smooth_union", [prev, rid], params={"k": float(cfg["smooth_k_ridge"])}, feature="ridge_union")

    # --- valleys / channels: low-percentile clusters used as cuts ----------
    valley_pct = float(cfg["valley_percentile"])
    sel_low = ph <= np.percentile(ph, valley_pct)
    low_points = np.stack([px[sel_low], pz[sel_low]], axis=1)
    low_h = ph[sel_low]
    n_valleys = int(cfg["n_valleys"])
    if n_valleys > 0 and low_points.shape[0] >= n_valleys * 5:
        labels = _kmeans(low_points / np.array([extent_x, extent_z]), n_valleys, rng)
        clusters = []
        for j in range(n_valleys):
            m = labels == j
            if m.sum() < 8:
                continue
            clusters.append((m.sum(), j, m))
        clusters.sort(reverse=True)
        for idx, (_, j, m) in enumerate(clusters[:n_valleys]):
            a, b, spread = _segment_from_cluster(low_points[m], max(extent_x, extent_z))
            if math.hypot(b[0] - a[0], b[1] - a[1]) < 0.1 * max(extent_x, extent_z):
                continue
            floor_y = float(np.percentile(low_h[m], 5.0))
            rim_y = float(np.percentile(low_h[m], 85.0)) + 0.01 * relief
            depth = float(max(rim_y - floor_y, 0.02 * relief))
            half_width = float(np.clip(1.8 * spread + 0.05 * max(extent_x, extent_z), 120.0, 0.3 * max(extent_x, extent_z)))
            if cfg.get("use_channels", True) and idx == 0:
                vid = graph.add("channel_segment", params={
                    "a": a, "b": b, "rim_y": rim_y, "half_width": half_width,
                    "depth": depth, "flat_half_width": 0.2 * half_width,
                }, feature="channel")
                fname = "channel_subtract"
            else:
                vid = graph.add("valley_segment", params={
                    "a": a, "b": b, "rim_y": rim_y, "half_width": half_width, "depth": depth,
                }, feature="valley")
                fname = "valley_subtract"
            prev = graph.add("smooth_subtraction", [prev, vid], params={"k": float(cfg["smooth_k_valley"])}, feature=fname)

    # --- bilinear heightfield patch over the domain ------------------------
    nu, nv = (int(v) for v in cfg["patch_grid"])
    if nu >= 2 and nv >= 2:
        us = np.linspace(0.0, extent_x, nu)
        vs = np.linspace(0.0, extent_z, nv)
        gx2, gz2 = np.meshgrid(us, vs, indexing="ij")
        hpatch = hf.sample(gx2, gz2)
        if np.any(~np.isfinite(hpatch)):
            hpatch = np.where(np.isfinite(hpatch), hpatch, float(np.nanmean(ph)))
        pid = graph.add("heightfield_patch", params={
            "center_x": 0.5 * extent_x, "center_z": 0.5 * extent_z,
            "size_x": extent_x, "size_z": extent_z,
            "heights": hpatch.astype(float).tolist(),
        }, feature="patch")
        prev = graph.add("smooth_union", [prev, pid], params={"k": float(cfg["smooth_k_patch"])}, feature="patch_union")
    graph.root = prev
    graph.metadata["generator"] = "build_terrain_graph"
    graph.metadata["build_config"] = cfg
    return graph


def fit_graph(graph: SdfGraph, train: SampleSet, val: SampleSet | None,
              config: dict[str, Any] | None = None, library=None) -> dict[str, Any]:
    """Fit continuous graph parameters with Adam using confidence-weighted SDF
    regression plus an optional pull towards the initial parameters."""
    cfg = {
        "steps": 350, "lr": 0.06, "lr_final_factor": 0.05, "schedule": "cosine",
        "grad_clip": 10.0, "max_points": 6000, "eval_every": 50,
        "lambda_reg": 0.0, "seed": 0, "distance_scale": None,
    }
    cfg.update(config or {})
    rng = np.random.default_rng(int(cfg["seed"]))
    t0 = time.perf_counter()

    def select(samples: SampleSet, max_points: int):
        w = samples.weights().astype(np.float64)
        idx = np.flatnonzero(w > 0)
        if idx.size > max_points:
            idx = np.sort(rng.choice(idx, size=max_points, replace=False))
        pts = samples.points[idx].astype(np.float64)
        ww = w[idx].astype(np.float64)
        ww = ww / max(ww.mean(), 1e-12)
        return pts, samples.targets[idx].astype(np.float64), ww

    tr_pts, tr_tgt, tr_w = select(train, int(cfg["max_points"]))
    val_pts = val_tgt = val_w = None
    if val is not None:
        val_pts, val_tgt, val_w = select(val, int(cfg["max_points"]))
    relief = 1.0
    if tr_pts.size:
        relief = max(float(np.ptp(tr_pts[:, 1])), float(np.ptp(tr_tgt)), 1.0)
    dist_scale = float(cfg["distance_scale"]) if cfg.get("distance_scale") else max(relief / 8.0, 10.0)

    evaluator = TensorGraphEvaluator(graph, library=library)
    params = evaluator.param_tensors
    if not params:
        raise ValueError("graph has no trainable parameters")
    initial_values, _, layout = evaluator.graph.get_param_vector()
    initial_trainable = np.array([t.data.reshape(-1)[0] for t in params], dtype=np.float64)
    # Per-parameter step scales so one Adam learning rate works for metre-scale
    # coordinates/heights and small blend radii alike.
    geometry_scale = max(float(np.ptp(tr_pts[:, 0])), float(np.ptp(tr_pts[:, 2])), 1.0)
    lr_scales = []
    for k, t in enumerate(params):
        e = layout[k]
        pname = e["param"]
        if e["kind"] == "matrix":
            lr_scales.append(max(relief / 50.0, 0.5))
        elif pname == "k":
            lr_scales.append(max(geometry_scale / 300.0, 0.01))
        elif pname == "rotation":
            lr_scales.append(0.01)
        elif pname in ("n", "axis", "direction", "frequency"):
            lr_scales.append(0.02)
        else:
            lr_scales.append(max(geometry_scale, relief) / 8.0)
    opt = Adam(params, lr=float(cfg["lr"]), weight_decay=0.0,
               clip_norm=float(cfg["grad_clip"]) if float(cfg["grad_clip"]) > 0 else None,
               lr_scales=lr_scales)
    w_t = T.tensor(tr_w, requires_grad=False)
    w_sum = float(tr_w.sum())
    tgt_t = T.tensor(tr_tgt, requires_grad=False)
    px = T.tensor(tr_pts[:, 0], requires_grad=False)
    py = T.tensor(tr_pts[:, 1], requires_grad=False)
    pz = T.tensor(tr_pts[:, 2], requires_grad=False)
    total_steps = int(cfg["steps"])
    base_lr = float(cfg["lr"])
    final_lr = base_lr * float(cfg["lr_final_factor"])
    history: list[dict[str, Any]] = []
    best_val = float("inf")
    best_values = initial_values.copy()
    best_step = 0

    def current_values() -> np.ndarray:
        vals = initial_values.copy()
        for k, t in evaluator.tensors.items():
            flat = np.asarray(t.data, dtype=np.float64).reshape(-1)
            if layout[k]["kind"] == "matrix":
                vals[k:k + flat.size] = flat
            else:
                vals[k] = flat[0]
        return vals

    def val_metric() -> float:
        if val_pts is None:
            return float("nan")
        synced = copy.copy(evaluator.graph)
        # sync evaluator params into graph copy
        saved = evaluator.graph
        evaluator.write_back()
        pred = eval_graph_numpy(evaluator.graph, val_pts, library=None)
        err = np.abs(pred - val_tgt)
        m = float(np.sum(val_w * err) / max(val_w.sum(), 1e-12))
        # keep the graph in sync (evaluator still references its own copy)
        return m

    for step in range(total_steps):
        frac = step / max(total_steps - 1, 1)
        lr = final_lr + (base_lr - final_lr) * 0.5 * (1.0 + math.cos(math.pi * frac))
        d = evaluator.root_fn(px, py, pz)
        diff = (d - tgt_t) / dist_scale
        loss = (w_t * diff * diff).sum() / w_sum
        if float(cfg["lambda_reg"]) > 0.0:
            reg = None
            for t, init in zip(params, initial_trainable):
                term = ((t - init) ** 2).mean()
                reg = term if reg is None else reg + term
            loss = loss + reg * (float(cfg["lambda_reg"]) / len(params))
        loss.backward()
        opt.step(lr)
        evaluator.zero_grad()
        evaluator.clamp()
        if step % int(cfg["eval_every"]) == 0 or step == total_steps - 1:
            evaluator.write_back()
            # validation uses the synced graph; without a validation set the
            # training weighted MAE tracks progress instead.
            if val_pts is not None:
                pred = eval_graph_numpy(evaluator.graph, val_pts)
                vm = float(np.sum(val_w * np.abs(pred - val_tgt)) / max(val_w.sum(), 1e-12))
            else:
                pred = eval_graph_numpy(evaluator.graph, tr_pts)
                vm = float(np.sum(tr_w * np.abs(pred - tr_tgt)) / max(tr_w.sum(), 1e-12))
            if vm < best_val:
                best_val = vm
                best_step = step
                best_values = evaluator.graph.get_param_vector()[0].copy()
            rec = {"step": step, "lr": lr, "loss": float(loss.data), "val_weighted_mae_m": best_val}
            history.append(rec)
            if step % (int(cfg["eval_every"]) * 4) == 0 or step == total_steps - 1:
                log.info("grammar fit step %d/%d loss=%.5g val_wmae=%.2f m", step, total_steps, rec["loss"], best_val)

    # restore best parameters into a fresh graph copy
    fitted = graph.copy()
    fitted.set_param_vector(best_values, layout)
    evaluator.graph = fitted
    return {
        "graph": fitted,
        "history": history,
        "best_val_weighted_mae_m": best_val,
        "best_step": best_step,
        "steps": total_steps,
        "seconds": time.perf_counter() - t0,
        "distance_scale": dist_scale,
        "train_points": int(tr_pts.shape[0]),
        "initial_params": initial_values.tolist(),
        "fitted_params": best_values.tolist(),
    }
