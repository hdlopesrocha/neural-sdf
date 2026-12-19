"""Hierarchical LoD construction: teacher -> distilled students (teacher
guidance + real-data supervision), feature preservation, topology agreement,
transition consistency and LoD manifest export."""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..autodiff import tensor as T
from ..autodiff.nn import Adam
from ..config import write_json
from ..datasets.prepare import load_region
from ..datasets.splits import get_region
from ..datasets.vector import RegionFrame, water_masks
from ..export.tslm import export_model
from ..grammar.evaluate import eval_graph_dict
from ..logging_util import get_logger
from ..models.neural_sdf import NeuralSdf, merge_neural_config
from ..topology.metrics import topology_of_field
from ..training.losses import LossConfig, compute_losses
from ..training.metrics import (
    eval_model, evaluate_heightfield_field, evaluate_samples, extract_surface_height,
    finite_difference_gradient,
)
from ..training.sampler import Sampler
from .octree import build_octree_for_model

log = get_logger("lod")

DEFAULT_LADDER = [
    {"level": 0, "name": "full", "type": "teacher"},
    {"level": 1, "name": "high", "type": "student", "neural": {"fourier": {"num_frequencies": 5}, "mlp": {"width": 48, "depth_hidden": 3, "activation": "silu"}}, "steps": 800, "lambda_teacher": 0.5, "lr": 0.007},
    {"level": 2, "name": "medium", "type": "student", "neural": {"fourier": {"num_frequencies": 4}, "mlp": {"width": 32, "depth_hidden": 2, "activation": "silu"}}, "steps": 700, "lambda_teacher": 0.5, "lr": 0.007},
    {"level": 3, "name": "low", "type": "student", "neural": {"fourier": {"num_frequencies": 3}, "mlp": {"width": 24, "depth_hidden": 2, "activation": "silu"}}, "steps": 600, "lambda_teacher": 0.5, "lr": 0.007},
    {"level": 4, "name": "minimal", "type": "student", "neural": {"fourier": {"num_frequencies": 2}, "mlp": {"width": 16, "depth_hidden": 1, "activation": "silu"}}, "steps": 500, "lambda_teacher": 0.5, "lr": 0.007},
]


def train_student(teacher, student_cfg: dict[str, Any], train, val,
                  config: dict[str, Any] | None = None,
                  feature_weights: np.ndarray | None = None) -> tuple[NeuralSdf, dict[str, Any]]:
    """Distil a student from teacher guidance AND real data.

    loss = real SDF/eikonal/normal losses + lambda_teacher * MSE(D_student, D_teacher)
    on unlabeled probe points (uniform + near-surface).  Real data is never
    removed from the objective so teacher errors cannot silently propagate.
    """
    cfg = {
        "steps": 400, "batch_size": 512, "lr": 0.008, "lr_final_factor": 0.08,
        "lambda_teacher": 0.5, "probe_points": 768, "seed": 0,
        "lambda_sdf": 1.0, "lambda_eikonal": 0.06, "lambda_normal": 0.06,
        "distance_scale": 100.0, "eval_every": 100,
        "eikonal_mode": "auto", "lambda_eikonal_approx": 0.0,
        "eikonal_surface_band_m": None, "eikonal_adaptive_weight": 0.0,
    }
    cfg.update(config or {})
    rng = np.random.default_rng(int(cfg["seed"]))
    dmin = np.asarray(train.metadata["domain_min"], dtype=np.float64)
    dmax = np.asarray(train.metadata["domain_max"], dtype=np.float64)
    ncfg = merge_neural_config(student_cfg)
    ncfg["residual"] = {"enabled": False, "amplitude": 0.0}
    ncfg.setdefault("seed", int(cfg["seed"]) + 101)
    student = NeuralSdf(ncfg, dmin, dmax)
    teacher_bounds_min = getattr(teacher, "bounds_min", dmin)
    teacher_bounds_max = getattr(teacher, "bounds_max", dmax)
    if not (np.allclose(teacher_bounds_min, dmin) and np.allclose(teacher_bounds_max, dmax)):
        raise ValueError("teacher and training domain bounds differ; LoD distillation needs a shared domain")

    # Probe set: half uniform volume, half drawn from near-surface samples.
    # With feature_weights (from ridges/valleys/steep slopes), near-surface
    # probes are drawn proportionally to importance and the distillation loss
    # is importance-weighted so students preserve important geology.
    n_probe = int(cfg["probe_points"])
    n_uni = n_probe // 2
    uni = dmin + rng.random((n_uni, 3)) * (dmax - dmin)
    surf_mask = train.normal_weight > 0
    surf_pool = train.points[surf_mask]
    probe_weights = np.ones(n_probe, dtype=np.float64)
    fw_surf = None
    if feature_weights is not None:
        fw = np.asarray(feature_weights, dtype=np.float64).reshape(-1)
        if fw.shape[0] != len(train):
            raise ValueError(f"feature_weights length {fw.shape[0]} != training samples {len(train)}")
        fw = np.where(np.isfinite(fw) & (fw > 0), fw, 0.0)
        if float(fw.sum()) <= 0:
            fw = np.ones(len(train), dtype=np.float64)
        fw_surf = fw[surf_mask]
        if fw_surf.size and float(fw_surf.sum()) > 0:
            probs = fw_surf / float(fw_surf.sum())
            pick = rng.choice(surf_pool.shape[0], size=n_probe - n_uni, replace=True, p=probs)
            near = surf_pool[pick]
            w_near = fw_surf[pick]
            w_near = w_near / max(float(w_near.mean()), 1e-12)
            probe_weights[n_uni:] = w_near
        else:
            near = surf_pool[rng.integers(0, surf_pool.shape[0], size=n_probe - n_uni)] if surf_pool.shape[0] else dmin + rng.random((n_probe - n_uni, 3)) * (dmax - dmin)
    elif surf_pool.shape[0] > 0:
        pick = rng.integers(0, surf_pool.shape[0], size=n_probe - n_uni)
        near = surf_pool[pick]
    else:
        near = dmin + rng.random((n_probe - n_uni, 3)) * (dmax - dmin)
    probes = np.concatenate([uni, near], axis=0)
    teacher_vals = eval_model(teacher, probes).astype(np.float64)
    probe_w_t = T.tensor(probe_weights, requires_grad=False)
    probe_w_sum = T.tensor(max(float(probe_weights.sum()), 1e-12), requires_grad=False)

    lc = LossConfig(lambda_sdf=float(cfg["lambda_sdf"]), lambda_eikonal=float(cfg["lambda_eikonal"]),
                    lambda_normal=float(cfg["lambda_normal"]), distance_scale=float(cfg["distance_scale"]),
                    eikonal_mode=str(cfg.get("eikonal_mode", "auto")),
                    lambda_eikonal_approx=float(cfg.get("lambda_eikonal_approx", 0.0)),
                    eikonal_surface_band_m=cfg.get("eikonal_surface_band_m"),
                    eikonal_adaptive_weight=float(cfg.get("eikonal_adaptive_weight", 0.0)))
    opt = Adam(student.parameters(), lr=float(cfg["lr"]), weight_decay=1e-4, clip_norm=20.0)
    sampler = Sampler(train, strategy="mixed", seed=int(cfg["seed"]) + 3)
    scale = max(float(cfg["distance_scale"]), 1e-9)
    tgt_probe = T.tensor(teacher_vals, requires_grad=False)
    lt = float(cfg["lambda_teacher"])
    steps = int(cfg["steps"])
    t0 = time.perf_counter()
    history: list[dict[str, Any]] = []
    best = {"metric": float("inf"), "params": None, "step": -1}
    for step in range(steps):
        frac = step / max(steps - 1, 1)
        lr_now = float(cfg["lr"]) * (float(cfg["lr_final_factor"]) + (1 - float(cfg["lr_final_factor"])) * 0.5 * (1 + math.cos(math.pi * frac)))
        batch = sampler.draw(int(cfg["batch_size"]))
        # Shared field-aware loss implementation (SDF + Eikonal + normal).
        breakdown = compute_losses(student, batch, lc, need_grad=True)
        loss = breakdown.total
        dloss_value = 0.0
        if lt > 0:
            dp, _ = student.forward(probes, need_grad=False)
            dloss = ((probe_w_t * (dp - tgt_probe) ** 2).sum() / probe_w_sum) / (scale * scale)
            loss = loss + dloss * lt
            dloss_value = float(dloss.data)
        loss.backward()
        opt.lr = lr_now
        opt.step(lr_now)
        opt.zero_grad()
        if (step + 1) % int(cfg["eval_every"]) == 0 or step == steps - 1:
            vm = evaluate_samples(student, val, max_points=2500, seed=5)
            metric = float(vm.get("weighted_mae_m", vm["mae_m"]))
            if metric < best["metric"]:
                best = {"metric": metric, "params": {k: v.copy() for k, v in student.param_state().items()}, "step": step}
            history.append({"step": step, "loss": float(loss.data), "val_weighted_mae_m": metric,
                            "teacher_distill_loss": dloss_value,
                            "sdf": breakdown.values.get("sdf"),
                            "eikonal": breakdown.values.get("eikonal")})
            log.info("  student step %d/%d loss=%.4g val_wmae=%.2f m", step, steps, float(loss.data), metric)
    if best["params"] is not None:
        student.load_param_state(best["params"])
    return student, {"history": history, "best_val_weighted_mae_m": best["metric"], "best_step": best["step"],
                     "seconds": time.perf_counter() - t0, "config": cfg,
                     "feature_aware": bool(feature_weights is not None),
                     "probe_weight_max": float(probe_weights.max()) if probe_weights.size else 1.0}


# ---------------------------------------------------------------------------
# Feature preservation
# ---------------------------------------------------------------------------

def build_feature_reference(region_id: str, *, n_columns: int = 1600, seed: int = 0,
                            exclude_box_local=None, exclude_buffer_m: float = 0.0) -> dict[str, Any]:
    """Reference features computed from the REAL heightfield + OSM water
    vectors: ridge/valley/peak masks, river and lake cells over a column grid.
    Columns inside ``exclude_box_local`` (e.g. the spatially held-out block
    excluded from training) are dropped so feature preservation measures the
    in-region reconstruction region rather than the unobserved holdout block."""
    hf = load_region(region_id)
    region = get_region(region_id)
    rng = np.random.default_rng(seed)
    xs = rng.uniform(0, hf.extent_x, size=n_columns)
    zs = rng.uniform(0, hf.extent_z, size=n_columns)
    href = hf.sample(xs, zs)
    ok = np.isfinite(href)
    if exclude_box_local is not None:
        bx0, bz0, bx1, bz1 = exclude_box_local
        ok &= ~((xs >= bx0 - exclude_buffer_m) & (xs <= bx1 + exclude_buffer_m) &
                (zs >= bz0 - exclude_buffer_m) & (zs <= bz1 + exclude_buffer_m))
    xs, zs, href = xs[ok], zs[ok], href[ok]
    valid = hf.data[np.isfinite(hf.data)]
    p_ridge = float(np.percentile(valid, 85.0))
    p_valley = float(np.percentile(valid, 15.0))
    p_peak = float(np.percentile(valid, 99.0))
    ref = {
        "region_id": region_id, "xs": xs, "zs": zs, "href": href,
        "ridge_mask": href >= p_ridge, "valley_mask": href <= p_valley, "peak_mask": href >= p_peak,
        "thresholds": {"ridge_m": p_ridge, "valley_m": p_valley, "peak_m": p_peak},
        "river_mask": np.zeros(len(xs), dtype=bool), "lake_mask": np.zeros(len(xs), dtype=bool),
        "water": None,
    }
    # OSM water masks (derived context)
    try:
        from ..config import ProjectPaths
        geojson = ProjectPaths().cache_dir / "raw" / "vector" / f"{'madeira' if 'madeira' in region_id or 'porto' in region_id else 'lisbon'}_water.geojson"
        if geojson.exists():
            frame = RegionFrame.from_region(region)
            wm = water_masks(geojson, frame)
            cols = np.clip(np.floor(xs / hf.pixel_size).astype(int), 0, frame.width - 1)
            rows = np.clip(np.floor(zs / hf.pixel_size).astype(int), 0, frame.height - 1)
            ref["river_mask"] = wm["rivers"][rows, cols]
            ref["lake_mask"] = wm["lakes"][rows, cols]
            ref["water"] = {k: v for k, v in wm.items() if not isinstance(v, np.ndarray)}
    except Exception as exc:  # pragma: no cover
        ref["water_error"] = str(exc)
    return ref


def evaluate_feature_preservation(model, ref: dict[str, Any], y_min: float, y_max: float,
                                  ridge_tol_m: float = 60.0, valley_tol_m: float = 60.0,
                                  peak_tol_m: float = 80.0, water_tol_m: float = 45.0) -> dict[str, Any]:
    eval_fn = lambda p: eval_model(model, p)
    hpred = extract_surface_height(eval_fn, ref["xs"], ref["zs"], y_min, y_max, levels=128, iters=26)
    href = ref["href"]
    ok = np.isfinite(hpred)
    err = np.abs(hpred - href)
    out: dict[str, Any] = {"columns": int(ref["xs"].shape[0]), "missing_crossing": int((~ok).sum())}

    def group(mask, tol, prefix):
        m = mask & ok
        if not m.any():
            out[f"{prefix}_cells"] = 0
            return
        e = err[m]
        out[f"{prefix}_cells"] = int(m.sum())
        out[f"{prefix}_height_error_mean_m"] = float(e.mean())
        out[f"{prefix}_height_error_p90_m"] = float(np.percentile(e, 90))
        out[f"{prefix}_preserved_fraction"] = float(np.mean(e <= tol))

    group(ref["ridge_mask"], ridge_tol_m, "ridge")
    group(ref["valley_mask"], valley_tol_m, "valley")
    group(ref["peak_mask"], peak_tol_m, "peak")
    group(ref["river_mask"], water_tol_m, "river")
    group(ref["lake_mask"], water_tol_m, "lake")
    # overall critical feature preservation: ridges, peaks and water must be kept
    crit = []
    for key in ("ridge_preserved_fraction", "peak_preserved_fraction"):
        if key in out:
            crit.append(out[key])
    if "river_preserved_fraction" in out and out.get("river_cells", 0) > 0:
        crit.append(out["river_preserved_fraction"])
    out["critical_feature_preservation"] = float(np.mean(crit)) if crit else None
    out["critical_features_within_tolerance"] = bool(all(v >= 0.85 for v in crit)) if crit else True
    return out


def _reference_topology_for_region(region_id: str, dims=(12, 6, 12)):
    hf = load_region(region_id)
    from ..datasets.groundtruth import domain_box_for_heightfield
    dmin, dmax = domain_box_for_heightfield(hf)
    topo = topology_of_field(lambda p: p[:, 1] - hf.sample(p[:, 0], p[:, 2]), dmin, dmax, dims)
    return topo, dmin, dmax


def evaluate_lod_level(model, val, ref_features, ref_topo, region_id: str, dims=(12, 6, 12),
                       val_box=None, probe_points=None) -> dict[str, Any]:
    sm = evaluate_samples(model, val, max_points=2000, seed=9)
    hf = load_region(region_id)
    bmin = np.asarray(val.metadata["domain_min"], dtype=np.float64)
    bmax = np.asarray(val.metadata["domain_max"], dtype=np.float64)
    hfm = evaluate_heightfield_field(model, hf, bmin, bmax, n_columns=800, seed=3,
                                     max_surface_cloud=5000, box_local=val_box)
    topo = topology_of_field(lambda p: eval_model(model, p), bmin, bmax, dims)
    topo_viol = (abs(topo["components"] - ref_topo["components"]) + abs(topo["cavities"] - ref_topo["cavities"]) +
                 abs(topo["tunnels"] - ref_topo["tunnels"]) + abs(topo["euler_characteristic"] - ref_topo["euler_characteristic"]))
    feats = evaluate_feature_preservation(model, ref_features, float(bmin[1]), float(bmax[1]))
    if probe_points is None:
        rng = np.random.default_rng(4321)
        probe_points = bmin + rng.random((256, 3)) * (bmax - bmin)
    t0 = time.perf_counter()
    for _ in range(2):
        eval_model(model, probe_points)
    inf_us = (time.perf_counter() - t0) / 2.0 * 1e6 / probe_points.shape[0]
    return {
        "val_weighted_mae_m": float(sm.get("weighted_mae_m", sm["mae_m"])),
        "val_mae_m": float(sm["mae_m"]),
        "val_surface_mae_m": float(sm.get("surface_mae_m", float("nan"))),
        "val_rmse_m": float(sm["rmse_m"]),
        "normal_angle_mean_deg": float(sm.get("normal_angle_mean_deg", float("nan"))),
        "eikonal_residual_mean": float(sm.get("eikonal_residual_mean", float("nan"))),
        "height_mae_m": hfm.get("height_mae_m"),
        "height_rmse_m": hfm.get("height_rmse_m"),
        "height_p95_abs_m": hfm.get("height_p95_abs_m"),
        "height_max_abs_m": hfm.get("height_max_abs_m"),
        "volume_relative_difference": hfm.get("volume_relative_difference"),
        "chamfer_m": hfm.get("chamfer_m"),
        "surface_error_m": float(hfm.get("height_rmse_m", sm["rmse_m"])),
        "topology": {"components": topo["components"], "cavities": topo["cavities"],
                     "euler": topo["euler_characteristic"], "tunnels": topo["tunnels"]},
        "reference_topology": {"components": ref_topo["components"], "cavities": ref_topo["cavities"],
                               "euler": ref_topo["euler_characteristic"], "tunnels": ref_topo["tunnels"]},
        "topology_violations": int(topo_viol),
        "topology_preserved": bool(topo_viol == 0),
        "features": feats,
        "inference_us_per_point": float(inf_us),
    }


def transition_consistency(coarse, fine, val, n_points: int = 1500, seed: int = 1) -> dict[str, Any]:
    """Discrepancy between adjacent LoD fields near the surface and on columns."""
    pts = val.points
    w = val.weights().astype(np.float64)
    near = np.abs(val.targets) < 30.0
    idx = np.flatnonzero(near)
    rng = np.random.default_rng(seed)
    if idx.size > n_points:
        idx = rng.choice(idx, size=n_points, replace=False)
    p = pts[idx]
    dc = eval_model(coarse, p)
    df = eval_model(fine, p)
    diff = np.abs(dc - df)
    bmin = np.asarray(val.metadata["domain_min"], dtype=np.float64)
    bmax = np.asarray(val.metadata["domain_max"], dtype=np.float64)
    xs = rng.uniform(bmin[0], bmax[0], size=500)
    zs = rng.uniform(bmin[2], bmax[2], size=500)
    hc = extract_surface_height(lambda q: eval_model(coarse, q), xs, zs, bmin[1], bmax[1])
    hf_ = extract_surface_height(lambda q: eval_model(fine, q), xs, zs, bmin[1], bmax[1])
    ok = np.isfinite(hc) & np.isfinite(hf_)
    hd = np.abs(hc[ok] - hf_[ok]) if ok.any() else np.array([0.0])
    return {
        "near_surface_field_diff_mean_m": float(diff.mean()),
        "near_surface_field_diff_p95_m": float(np.percentile(diff, 95)),
        "near_surface_field_diff_max_m": float(diff.max()),
        "column_height_diff_mean_m": float(hd.mean()),
        "column_height_diff_p95_m": float(np.percentile(hd, 95)),
        "column_height_diff_max_m": float(hd.max()),
        "columns_compared": int(ok.sum()),
        "note": "crack-free transition is assessed by near-surface field agreement; no runtime rendering transition is claimed",
    }


# ---------------------------------------------------------------------------
# Spatial LoD allocation, feature-aware sampling and transition continuity
# ---------------------------------------------------------------------------

def compute_spatial_importance(region_id: str, *, grid_size: int = 4, val_box=None,
                               feature_weights: dict[str, float] | None = None,
                               cave_feature_points: np.ndarray | None = None,
                               uncertainty_map: np.ndarray | None = None,
                               conditioning_importance_map: np.ndarray | None = None,
                               derived_hydrology: bool = True) -> dict[str, Any]:
    """Allocate LoD importance over a local 2-D x/z grid from real terrain features.

    Importance combines local relief, mean slope, ridge/valley/peak presence,
    derived OSM water context, optional derived D8 channel/lake network,
    optional uncertainty and conditioning/prototype-importance maps, and
    optional cave/feature proposal points.  Recommended levels: 0 = highest
    geometric detail (peaks, ridges, river banks/corridors, high-uncertainty
    or conditioning-important cells, steep slopes), 1 = medium, 2 = low
    (flat/simple cells).  The caller maps these to available ladder levels;
    distance alone is never used.
    """
    hf = load_region(region_id)
    return spatial_importance_from_heightfield(
        hf, region_id=region_id, grid_size=grid_size,
        feature_weights=feature_weights, cave_feature_points=cave_feature_points,
        uncertainty_map=uncertainty_map,
        conditioning_importance_map=conditioning_importance_map,
        derived_hydrology=derived_hydrology)


def spatial_importance_from_heightfield(
        hf, *, region_id: str = "local_heightfield", grid_size: int = 4,
        feature_weights: dict[str, float] | None = None,
        cave_feature_points: np.ndarray | None = None,
        uncertainty_map: np.ndarray | None = None,
        conditioning_importance_map: np.ndarray | None = None,
        derived_hydrology: bool = False) -> dict[str, Any]:
    """Heightfield-based feature-aware spatial LoD policy.

    Optional ``uncertainty_map`` / ``conditioning_importance_map`` may be
    HxW grids matching the heightfield or ``grid_size`` x ``grid_size`` grids
    (normalized to [0,1]; values are clipped into range).  Derived hydrology
    uses D8 channel/lake masks and is tagged derived context, not observed
    geometry; uncertainty and conditioning maps are caller-supplied priors or
    predicted diagnostics and retain that caveat in the returned metadata.
    """
    n = max(1, int(grid_size))
    weights = {"relief": 0.25, "slope": 0.25, "ridge_valley_peak": 0.25,
               "water": 0.15, "cave_features": 0.10,
               "hydrology": 0.12, "uncertainty": 0.10, "conditioning": 0.08}
    if feature_weights:
        weights.update({str(k): float(v) for k, v in feature_weights.items()})
    H = np.asarray(hf.data, dtype=np.float64)
    valid_mask = np.isfinite(H)
    valid = H[valid_mask]
    if valid.size == 0:
        raise ValueError("heightfield has no valid cells")
    p15, p85, p99 = (float(np.percentile(valid, q)) for q in (15.0, 85.0, 99.0))
    gy, gx = np.gradient(H, hf.pixel_size)
    slope = np.sqrt(gx * gx + gy * gy)
    slope_valid = slope[valid_mask]
    slope_ref = max(float(np.percentile(slope_valid, 95)), 1e-6) if slope_valid.size else 1.0
    ridge_mask = valid_mask & (H >= p85)
    valley_mask = valid_mask & (H <= p15)
    peak_mask = valid_mask & (H >= p99)
    water_mask = np.zeros_like(valid_mask)
    water_meta = None
    try:
        from ..config import ProjectPaths
        wpath = ProjectPaths().cache_dir / "raw" / "vector" / f"{'madeira' if 'madeira' in region_id or 'porto' in region_id else 'lisbon'}_water.geojson"
        if wpath.exists():
            frame = RegionFrame.from_region(get_region(region_id))
            wm = water_masks(wpath, frame)
            for j in range(hf.height):
                fj = min(frame.height - 1, int(j * frame.height / max(hf.height, 1)))
                ii = np.clip((np.arange(hf.width) * frame.width / max(hf.width, 1)).astype(int), 0, frame.width - 1)
                water_mask[j] = wm["water"][fj, ii]
            water_meta = {k: v for k, v in wm.items() if not isinstance(v, np.ndarray)}
    except Exception as exc:  # pragma: no cover
        water_meta = {"error": str(exc)}
    # OSM water cells plus immediate adjacent boundary cells for bank emphasis
    water_cells = water_mask.copy()
    if water_mask.any():
        bank = water_mask.copy()
        bank[1:, :] |= water_mask[:-1, :]
        bank[:-1, :] |= water_mask[1:, :]
        bank[:, 1:] |= water_mask[:, :-1]
        bank[:, :-1] |= water_mask[:, 1:]
        water_cells = bank
    # derived D8 channel/lake network (not observed 3-D water geometry)
    hydro_mask = np.zeros_like(valid_mask)
    hydro_meta = {"available": False, "derived": True,
                  "note": "derived D8 drainage context; not observed water geometry"}
    if derived_hydrology:
        try:
            from ..datasets.geomorphology import extract_hydrology
            threshold = max(16.0, 0.005 * hf.width * hf.height)
            hyd = extract_hydrology(hf, channel_threshold_cells=threshold)
            hydro_mask = valid_mask & (hyd["channel_mask"] | hyd["lake_mask"] | hyd["lake_candidate_mask"])
            hydro_meta.update({
                "available": True, "channel_threshold_cells": float(threshold),
                "channel_cells": int(hyd["channel_mask"].sum()),
                "lake_cells": int(hyd["lake_mask"].sum()),
                "sink_count": int(hyd["sink_count"]),
            })
        except Exception as exc:  # pragma: no cover
            hydro_meta.update({"error": str(exc)})
    def _prepare_map(m, name):
        if m is None:
            return None, {"provided": False}
        arr = np.asarray(m, dtype=np.float64)
        if arr.shape == (n, n):
            grid_vals = np.clip(np.where(np.isfinite(arr), arr, 0.0), 0.0, 1.0)
            return grid_vals, {"provided": True, "source": "cell_grid", "shape": list(arr.shape)}
        if arr.shape == H.shape:
            return arr, {"provided": True, "source": "heightfield_grid", "shape": list(arr.shape)}
        raise ValueError(f"{name} shape {arr.shape} must match heightfield {H.shape} or policy grid {(n, n)}")
    unc_arr, unc_meta = _prepare_map(uncertainty_map, "uncertainty_map")
    cond_arr, cond_meta = _prepare_map(conditioning_importance_map, "conditioning_importance_map")
    cave_pts = None if cave_feature_points is None else np.asarray(cave_feature_points, dtype=np.float64).reshape(-1, 3)
    cells: list[dict[str, Any]] = []
    raw_importances: list[float] = []
    used_components = ["relief", "slope", "ridge_valley_peak"]
    if water_mask.any():
        used_components.append("water")
    if hydro_mask.any():
        used_components.append("hydrology")
    if unc_arr is not None and np.isfinite(unc_arr).any():
        used_components.append("uncertainty")
    if cond_arr is not None and np.isfinite(cond_arr).any():
        used_components.append("conditioning")
    if cave_pts is not None and cave_pts.shape[0] > 0:
        used_components.append("cave_features")
    wsum = max(sum(max(weights.get(k, 0.0), 0.0) for k in used_components), 1e-12)
    for iz in range(n):
        z0 = hf.extent_z * iz / n
        z1 = hf.extent_z * (iz + 1) / n
        j0 = int(np.floor(iz * hf.height / n)); j1 = max(j0 + 1, int(np.ceil((iz + 1) * hf.height / n)))
        for ix in range(n):
            x0 = hf.extent_x * ix / n
            x1 = hf.extent_x * (ix + 1) / n
            i0 = int(np.floor(ix * hf.width / n)); i1 = max(i0 + 1, int(np.ceil((ix + 1) * hf.width / n)))
            sl = (slice(j0, min(j1, hf.height)), slice(i0, min(i1, hf.width)))
            sub = H[sl]
            fin = np.isfinite(sub)
            if fin.any():
                vals = sub[fin]
                relief_n = float(np.clip((np.percentile(vals, 95) - np.percentile(vals, 5)) / max(float(valid.max() - valid.min()), 1e-6), 0.0, 1.0))
            else:
                relief_n = 0.0
            slp = slope[sl]
            slope_n = float(np.clip(np.nanmean(slp) / slope_ref, 0.0, 1.0)) if np.isfinite(slp).any() else 0.0
            rvp = float((ridge_mask[sl].sum() + 2.0 * peak_mask[sl].sum() + valley_mask[sl].sum()) /
                        max(3.0 * fin.sum(), 1.0))
            rvp = float(np.clip(rvp, 0.0, 1.0))
            wfrac = float(water_cells[sl].mean()) if water_cells[sl].size else 0.0
            hfrac = float(hydro_mask[sl].mean()) if hydro_mask[sl].size else 0.0
            cave_score = 0.0
            if cave_pts is not None and cave_pts.shape[0] > 0:
                inside = (cave_pts[:, 0] >= x0) & (cave_pts[:, 0] <= x1) & (cave_pts[:, 2] >= z0) & (cave_pts[:, 2] <= z1)
                cave_score = 1.0 if inside.any() else 0.0
            if unc_arr is not None:
                if unc_arr.shape == (n, n):
                    uncn = float(unc_arr[iz, ix])
                else:
                    u_sl = unc_arr[sl]
                    uncn = float(np.nanmean(u_sl)) if np.isfinite(u_sl).any() else 0.0
                uncn = float(np.clip(uncn, 0.0, 1.0))
            else:
                uncn = 0.0
            if cond_arr is not None:
                if cond_arr.shape == (n, n):
                    condn = float(cond_arr[iz, ix])
                else:
                    c_sl = cond_arr[sl]
                    condn = float(np.nanmean(c_sl)) if np.isfinite(c_sl).any() else 0.0
                condn = float(np.clip(condn, 0.0, 1.0))
            else:
                condn = 0.0
            comp = {"relief": relief_n, "slope": slope_n, "ridge_valley_peak": rvp,
                    "water": min(1.0, wfrac * 3.0), "cave_features": cave_score,
                    "hydrology": min(1.0, hfrac * 4.0),
                    "uncertainty": uncn, "conditioning": condn}
            imp = sum(max(weights.get(k, 0.0), 0.0) * comp.get(k, 0.0) for k in used_components) / wsum
            raw_importances.append(float(imp))
            cells.append({
                "ix": ix, "iz": iz, "bounds_local": [float(x0), float(z0), float(x1), float(z1)],
                "importance": float(imp), "components": comp,
            })
    vals = np.asarray(raw_importances, dtype=np.float64)
    if vals.size:
        lo, hi = float(vals.min()), float(vals.max())
        span = hi - lo
        norm = (vals - lo) / span if span > 1e-12 else np.ones_like(vals)
        q_hi = float(np.percentile(norm, 65.0))
        q_lo = float(np.percentile(norm, 30.0))
        for cell, nv in zip(cells, norm.tolist()):
            cell["importance_normalized"] = float(nv)
            cell["recommended_level"] = 0 if nv >= q_hi else (1 if nv >= q_lo else 2)
    else:
        q_hi = q_lo = 0.0
    return {
        "region": region_id, "grid_size": n,
        "cells": cells, "feature_weights": weights, "components_used": used_components,
        "thresholds": {"ridge_m": p85, "valley_m": p15, "peak_m": p99, "slope_p95": slope_ref,
                       "normalized_high": q_hi, "normalized_medium": q_lo},
        "water_context": water_meta, "hydrology_context": hydro_meta,
        "uncertainty_context": unc_meta, "conditioning_context": cond_meta,
        "provenance": {
            "geometric": "derived from heightfield relief/slope/height quantiles",
            "hydrology": "derived D8 channel/lake masks (not observed water geometry)",
            "uncertainty_conditioning": "caller-supplied predicted/prior maps; not measured ground truth",
            "osm_water": "2-D contextual vector data where present",
            "cave_features": "explicit proposal points (simulated when labelled so)",
        },
        "recommended_levels": {"0": "highest detail (peaks, ridges, slopes, water edges, channels, high uncertainty/conditioning importance)",
                               "1": "medium detail", "2": "low detail (flat/simple cells)"},
        "note": ("Spatial LoD allocation uses geometric and derived-context feature importance, "
                 "not camera distance alone; water/channel masks are 2-D/D8 derived context and cave points, "
                 "uncertainty maps and conditioning-importance maps retain their supplied provenance."),
    }


def spatial_lod_policy_summary(policy: dict[str, Any], ladder_levels: list[int] | None = None) -> dict[str, Any]:
    """Summarise cell counts per recommended/allocated LoD level."""
    cells = policy.get("cells", [])
    counts: dict[str, int] = {}
    for c in cells:
        key = str(int(c.get("recommended_level", 2)))
        counts[key] = counts.get(key, 0) + 1
    out = {"grid_size": policy.get("grid_size"), "cell_count": len(cells), "level_counts": counts}
    if ladder_levels:
        # map highest-detail recommended level to the finest available ladder level
        finest = min(ladder_levels)
        max_idx = len(ladder_levels) - 1
        mapped: dict[str, int] = {}
        grid_n = int(policy.get("grid_size", 1))
        for c in cells:
            lev = int(c.get("recommended_level", max_idx))
            mapped[str(int(c["iz"]) * grid_n + int(c["ix"]))] = int(ladder_levels[min(lev, max_idx)])
        out["allocated_ladder_levels"] = mapped
        out["finest_ladder_level"] = finest
    return out


def spatial_feature_sample_weights(hf, samples, *, derived_hydrology: bool = False,
                                   uncertainty_map: np.ndarray | None = None,
                                   conditioning_importance_map: np.ndarray | None = None) -> np.ndarray:
    """Importance weights for training/distillation samples from terrain features.

    Optional derived D8 channel/lake masks, uncertainty maps and conditioning/
    prototype-importance maps add emphasis for feature-aware distillation.
    Maps must match the heightfield grid (or be None); derived hydrology is
    labelled derived context, never observed water geometry.
    """
    from ..datasets.raster import Heightfield
    pts = np.asarray(samples.points, dtype=np.float64)
    h, gx, gz = hf.sample_with_gradient(pts[:, 0], pts[:, 2])
    slope = np.sqrt(gx * gx + gz * gz)
    valid = np.isfinite(h) & np.isfinite(slope)
    valid_heights = hf.data[np.isfinite(hf.data)]
    p15, p85, p99 = float(np.percentile(valid_heights, 15)), float(np.percentile(valid_heights, 85)), float(np.percentile(valid_heights, 99))
    w = np.ones(pts.shape[0], dtype=np.float64)
    w[valid] += 1.5 * np.clip(slope[valid] / 1.5, 0.0, 1.0)
    w[valid] += 1.0 * (h[valid] >= p85) + 1.0 * (h[valid] <= p15) + 1.5 * (h[valid] >= p99)
    w[valid] += 1.0 * (np.asarray(samples.normal_weight)[valid] > 0)
    def _sample_map(arr, name):
        a = np.asarray(arr, dtype=np.float32)
        if a.shape != hf.data.shape:
            raise ValueError(f"{name} shape {a.shape} must match heightfield {hf.data.shape}")
        gh = Heightfield(hf.width, hf.height, hf.origin_e, hf.origin_n, hf.pixel_size, hf.epsg, a, {})
        return np.asarray(gh.sample(pts[:, 0], pts[:, 2]), dtype=np.float64)
    if derived_hydrology:
        try:
            from ..datasets.geomorphology import extract_hydrology
            threshold = max(16.0, 0.005 * hf.width * hf.height)
            hyd = extract_hydrology(hf, channel_threshold_cells=threshold)
            hm = (hyd["channel_mask"] | hyd["lake_mask"] | hyd["lake_candidate_mask"]).astype(np.float32)
            hv = _sample_map(hm, "hydrology mask")
            w[valid] += 2.0 * np.clip(np.nan_to_num(hv[valid]), 0.0, 1.0)
        except Exception:
            pass
    if uncertainty_map is not None:
        uv = np.clip(np.nan_to_num(_sample_map(uncertainty_map, "uncertainty_map")), 0.0, 1.0)
        w[valid] += 2.0 * uv[valid]
    if conditioning_importance_map is not None:
        cv = np.clip(np.nan_to_num(_sample_map(conditioning_importance_map, "conditioning_importance_map")), 0.0, 1.0)
        w[valid] += 1.5 * cv[valid]
    return np.where(np.isfinite(w) & (w > 0), w, 1.0)


def transition_blending_weights(points, axis: int, boundary: float, band: float) -> np.ndarray:
    """Smooth transition weight: 0 on the fine side, 1 on the coarse side,
    with a linear-smoothstep blend band of width 2*band centred on boundary."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    band = max(float(band), 1e-9)
    t = np.clip((p[:, int(axis)] - (float(boundary) - band)) / (2.0 * band), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def blended_lod_eval(fine, coarse, points, *, axis: int = 0, boundary: float, band: float) -> np.ndarray:
    """Spatially blended transition field between a fine and coarse LoD model."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    w = transition_blending_weights(p, axis, boundary, band)
    df = eval_model(fine, p).astype(np.float64)
    dc = eval_model(coarse, p).astype(np.float64)
    return (1.0 - w) * df + w * dc


def transition_continuity_checks(coarse, fine, val, n_points: int = 1500, seed: int = 1,
                                 topology_dims: tuple[int, int, int] = (12, 6, 12),
                                 bounds: tuple[np.ndarray, np.ndarray] | None = None) -> dict[str, Any]:
    """Numerical transition checks: position/surface, sign, normal, holes and
    topology agreement between adjacent LoD levels (no runtime blending claimed)."""
    rng = np.random.default_rng(seed)
    base = transition_consistency(coarse, fine, val, n_points=n_points, seed=seed)
    pts = val.points
    near = np.abs(val.targets) < 30.0
    idx = np.flatnonzero(near)
    if idx.size > n_points:
        idx = rng.choice(idx, size=n_points, replace=False)
    p = pts[idx]
    dc = eval_model(coarse, p).astype(np.float64)
    df = eval_model(fine, p).astype(np.float64)
    diff = np.abs(dc - df)
    sign_agree = float(np.mean(np.sign(dc) == np.sign(df)))
    gc = finite_difference_gradient(coarse, p, 0.05)
    gf = finite_difference_gradient(fine, p, 0.05)
    nc = np.linalg.norm(gc, axis=1); nf = np.linalg.norm(gf, axis=1)
    good = (nc > 1e-9) & (nf > 1e-9)
    if good.any():
        cos = np.sum(gc[good] * gf[good], axis=1) / (nc[good] * nf[good])
        ang = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
        normal_diff_mean = float(ang.mean()); normal_diff_p95 = float(np.percentile(ang, 95))
    else:
        normal_diff_mean = normal_diff_p95 = float("nan")
    bmin = np.asarray(val.metadata.get("domain_min", [-1, -1, -1]), dtype=np.float64) if bounds is None else np.asarray(bounds[0], dtype=np.float64)
    bmax = np.asarray(val.metadata.get("domain_max", [1, 1, 1]), dtype=np.float64) if bounds is None else np.asarray(bounds[1], dtype=np.float64)
    xs = rng.uniform(bmin[0], bmax[0], size=400)
    zs = rng.uniform(bmin[2], bmax[2], size=400)
    hc = extract_surface_height(lambda q: eval_model(coarse, q), xs, zs, float(bmin[1]), float(bmax[1]))
    hf_ = extract_surface_height(lambda q: eval_model(fine, q), xs, zs, float(bmin[1]), float(bmax[1]))
    ok_fine = np.isfinite(hf_); ok_coarse = np.isfinite(hc)
    holes_fine_to_coarse = int(np.sum(ok_fine & ~ok_coarse))
    holes_coarse_to_fine = int(np.sum(ok_coarse & ~ok_fine))
    both = ok_fine & ok_coarse
    hd = np.abs(hc[both] - hf_[both]) if both.any() else np.array([0.0])
    topo_c = topology_of_field(lambda q: eval_model(coarse, q), bmin, bmax, topology_dims)
    topo_f = topology_of_field(lambda q: eval_model(fine, q), bmin, bmax, topology_dims)
    topo_diff = (abs(topo_c["components"] - topo_f["components"]) + abs(topo_c["cavities"] - topo_f["cavities"]) +
                 abs(topo_c["tunnels"] - topo_f["tunnels"]) + abs(topo_c["euler_characteristic"] - topo_f["euler_characteristic"]))
    return {
        **base,
        "near_surface_sign_agreement": sign_agree,
        "normal_difference_mean_deg": normal_diff_mean,
        "normal_difference_p95_deg": normal_diff_p95,
        "columns_fine_hit_coarse_missing": holes_fine_to_coarse,
        "columns_coarse_hit_fine_missing": holes_coarse_to_fine,
        "hole_fraction": float((holes_fine_to_coarse + holes_coarse_to_fine) / max(int(ok_fine.sum() + ok_coarse.sum()), 1)),
        "topology": {"coarse": {k: topo_c[k] for k in ("components", "cavities", "euler_characteristic", "tunnels")},
                     "fine": {k: topo_f[k] for k in ("components", "cavities", "euler_characteristic", "tunnels")},
                     "violations": int(topo_diff)},
        "note": ("Numerical transition consistency checks only; runtime rendering does not yet blend "
                 "LoD levels, so seamless runtime transitions are not claimed."),
    }


def transition_blending_report(coarse, fine, val, *, axis: int = 0, boundary_fraction: float = 0.5,
                               band_fraction: float = 0.12, seed: int = 7,
                               topology_dims: tuple[int, int, int] = (12, 6, 12)) -> dict[str, Any]:
    """Evaluate a spatial overlap-blended transition between coarse and fine.

    Within +/-band around the boundary the fields are blended with a smoothstep
    weight; outside they equal the pure models.  Reports position/surface
    continuity, sign and normal checks, hole/crack counts and topology of the
    blended field against fine/coarse.
    """
    rng = np.random.default_rng(seed)
    bmin = np.asarray(val.metadata.get("domain_min", [-1, -1, -1]), dtype=np.float64)
    bmax = np.asarray(val.metadata.get("domain_max", [1, 1, 1]), dtype=np.float64)
    lo = float(bmin[axis]); hi = float(bmax[axis])
    boundary = lo + float(boundary_fraction) * (hi - lo)
    band = max(float(band_fraction) * (hi - lo), 1e-6)
    # pure-region checks
    left = bmin + rng.random((64, 3)) * (bmax - bmin)
    left[:, axis] = lo + rng.random(64) * max(boundary - band - lo, 1e-9)
    right = bmin + rng.random((64, 3)) * (bmax - bmin)
    right[:, axis] = boundary + band + rng.random(64) * max(hi - boundary - band, 1e-9)
    blend_left = blended_lod_eval(fine, coarse, left, axis=axis, boundary=boundary, band=band)
    blend_right = blended_lod_eval(fine, coarse, right, axis=axis, boundary=boundary, band=band)
    fine_left = eval_model(fine, left); coarse_right = eval_model(coarse, right)
    pure_left_err = float(np.max(np.abs(blend_left - fine_left)))
    pure_right_err = float(np.max(np.abs(blend_right - coarse_right)))
    # continuity across boundary: dense line of points across band, blended vs both
    ts = np.linspace(boundary - band, boundary + band, 401)
    line = np.tile(0.5 * (bmin + bmax), (ts.shape[0], 1))
    line[:, axis] = ts
    line[:, 1] = 0.5 * (bmin[1] + bmax[1])
    vals = blended_lod_eval(fine, coarse, line, axis=axis, boundary=boundary, band=band)
    dv = np.abs(np.diff(vals))
    step = float(ts[1] - ts[0]) if ts.size > 1 else 1.0
    max_slope = float(dv.max() / step) if dv.size else 0.0
    w = transition_blending_weights(line, axis, boundary, band)
    mid_val = float(vals[len(vals) // 2])
    fine_mid = float(eval_model(fine, line[len(line) // 2:len(line) // 2 + 1])[0])
    coarse_mid = float(eval_model(coarse, line[len(line) // 2:len(line) // 2 + 1])[0])
    # column surface extraction: blended field defined on points inside band
    def blended_fn(p):
        return blended_lod_eval(fine, coarse, p, axis=axis, boundary=boundary, band=band)
    xs = rng.uniform(bmin[0], bmax[0], size=250)
    zs = rng.uniform(bmin[2], bmax[2], size=250)
    hs_f = extract_surface_height(lambda q: eval_model(fine, q), xs, zs, float(bmin[1]), float(bmax[1]))
    hs_b = extract_surface_height(blended_fn, xs, zs, float(bmin[1]), float(bmax[1]))
    okf, okb = np.isfinite(hs_f), np.isfinite(hs_b)
    blended_missing = int(np.sum(okf & ~okb))
    blended_height_err = float(np.mean(np.abs(hs_f[okf & okb] - hs_b[okf & okb]))) if (okf & okb).any() else float("nan")
    topo_f = topology_of_field(lambda q: eval_model(fine, q), bmin, bmax, topology_dims)
    topo_b = topology_of_field(blended_fn, bmin, bmax, topology_dims)
    topo_diff = (abs(topo_f["components"] - topo_b["components"]) + abs(topo_f["cavities"] - topo_b["cavities"]) +
                 abs(topo_f["tunnels"] - topo_b["tunnels"]) + abs(topo_f["euler_characteristic"] - topo_b["euler_characteristic"]))
    # normal continuity proxy at boundary line
    eps = max(0.5 * band / 40.0, 1e-5)
    line_p = line + np.array([eps if axis == 0 else 0.0, 0.0, eps if axis == 2 else 0.0])
    line_m = line - np.array([eps if axis == 0 else 0.0, 0.0, eps if axis == 2 else 0.0])
    gp = (blended_lod_eval(fine, coarse, line_p, axis=axis, boundary=boundary, band=band) -
          blended_lod_eval(fine, coarse, line_m, axis=axis, boundary=boundary, band=band)) / (2 * eps)
    normal_jump = float(np.max(np.abs(np.diff(gp)))) if gp.size > 1 else 0.0
    return {
        "axis": int(axis), "boundary": float(boundary), "band_m": float(band),
        "pure_fine_side_max_error_m": pure_left_err,
        "pure_coarse_side_max_error_m": pure_right_err,
        "no_seam_jump_at_boundaries": bool(pure_left_err < 1e-5 and pure_right_err < 1e-5),
        "weight_midpoint": float(w[len(w) // 2]),
        "blended_mid_value": mid_val,
        "fine_mid_value": fine_mid,
        "coarse_mid_value": coarse_mid,
        "mid_weighted_invariant_error": float(abs(mid_val - (0.5 * fine_mid + 0.5 * coarse_mid))),
        "max_field_slope_along_axis": max_slope,
        "normal_gradient_jump_along_axis": normal_jump,
        "columns_checked": int(xs.size),
        "blended_missing_where_fine_hit": blended_missing,
        "blended_height_error_mean_m": blended_height_err,
        "topology_fine": {k: topo_f[k] for k in ("components", "cavities", "euler_characteristic", "tunnels")},
        "topology_blended": {k: topo_b[k] for k in ("components", "cavities", "euler_characteristic", "tunnels")},
        "topology_violations": int(topo_diff),
        "note": ("Python spatial overlap-blended transition prototype (smoothstep band); not wired into "
                 "the C++ runtime renderer on GPU, so no seamless runtime rendering claim is made."),
    }


def build_lod_hierarchy(teacher, train, val, region_id: str, run_dir: str | Path,
                        config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Train and evaluate the full LoD ladder, export one TSLM per level with
    shared lod_levels metadata, and write lod_report.json / .md."""
    cfg = {"ladder": copy.deepcopy(DEFAULT_LADDER), "topology_dims": [12, 6, 12],
           "seed": 0, "octree_levels": [0, 2], "spatial_lod_grid": 4,
           "feature_aware_probes": True, "topology_resolutions": None}
    cfg.update(config or {})
    rd = Path(run_dir)
    rd.mkdir(parents=True, exist_ok=True)
    val_box = tuple(val.metadata.get("val_box_local")) if val.metadata.get("val_box_local") else None
    t0 = time.perf_counter()
    log.info("LoD: building feature reference for %s", region_id)
    ref_features = build_feature_reference(region_id, n_columns=int(cfg.get("feature_columns", 1400)),
                                           seed=cfg["seed"], exclude_box_local=val_box,
                                           exclude_buffer_m=float(train.metadata.get("buffer_m", 100.0) or 0.0))
    ref_topo, dmin, dmax = _reference_topology_for_region(region_id, tuple(cfg["topology_dims"]))
    # Spatial LoD importance allocation (geometric + derived feature context,
    # not distance-only) and feature-aware distillation sample weights.
    spatial_policy = None
    fw_train = None
    try:
        spatial_policy = compute_spatial_importance(region_id, grid_size=int(cfg.get("spatial_lod_grid", 4)),
                                                    val_box=val_box)
        if bool(cfg.get("feature_aware_probes", True)):
            hf_region = load_region(region_id)
            fw_train = spatial_feature_sample_weights(hf_region, train)
    except Exception as exc:  # pragma: no cover
        spatial_policy = {"error": str(exc)}
    levels_models: list[tuple[dict[str, Any], Any]] = []
    for spec in cfg["ladder"]:
        spec = dict(spec)
        if spec.get("type") == "teacher":
            model = teacher
            info = {"note": "teacher model"}
        else:
            base_neural = {"encoding": "fourier", "fourier": {"include_input": True, "sigma": 1.0, "axis_aligned": False},
                           "mlp": {"final_scale": 1.0}}
            ncfg = merge_neural_config({**base_neural, **copy.deepcopy(spec.get("neural", {}))})
            if "fourier" in spec.get("neural", {}):
                ncfg["fourier"].update(spec["neural"]["fourier"])
            if "mlp" in spec.get("neural", {}):
                ncfg["mlp"].update(spec["neural"]["mlp"])
            ncfg["fourier"]["seed"] = int(cfg["seed"]) + int(spec["level"])
            model, info = train_student(teacher, ncfg, train, val, {
                "steps": int(spec.get("steps", 350)), "lambda_teacher": float(spec.get("lambda_teacher", 0.5)),
                "seed": int(cfg["seed"]) * 131 + int(spec["level"]) * 17, "eval_every": max(50, int(spec.get("steps", 350)) // 5),
                "batch_size": int(cfg.get("batch_size", 512)), "lr": float(spec.get("lr", 0.007)),
                "lr_final_factor": 0.05, "probe_points": int(cfg.get("probe_points", 384)),
                "eikonal_mode": str(cfg.get("eikonal_mode", "auto")),
                "lambda_eikonal_approx": float(cfg.get("lambda_eikonal_approx", 0.0)),
                "eikonal_surface_band_m": cfg.get("eikonal_surface_band_m"),
                "eikonal_adaptive_weight": float(cfg.get("eikonal_adaptive_weight", 0.0)),
            }, feature_weights=fw_train)
        levels_models.append((spec, model))

    # Evaluate every level
    entries: list[dict[str, Any]] = []
    metrics_by_level: dict[int, dict[str, Any]] = {}
    probe = dmin + np.random.default_rng(4321).random((256, 3)) * (dmax - dmin)
    model_paths: dict[int, Path] = {}
    for spec, model in levels_models:
        lvl = int(spec["level"])
        log.info("LoD: evaluating level %d (%s)", lvl, spec.get("name"))
        m = evaluate_lod_level(model, val, ref_features, ref_topo, region_id, tuple(cfg["topology_dims"]),
                               val_box=val_box, probe_points=probe)
        path = rd / f"lod_{lvl}_{spec.get('name', 'level')}.tslm"
        export_model(model, path, f"{region_id}_lod{lvl}_{spec.get('name', 'level')}",
                     {"training": {"lod_level": lvl, "lod_name": spec.get("name"), "parent_config": spec},
                      "validation_metrics": {"val_weighted_mae_m": m["val_weighted_mae_m"], "height_rmse_m": m["height_rmse_m"]},
                      "dataset_provenance": {"region": region_id}})
        model_paths[lvl] = path
        metrics_by_level[lvl] = m
    # transition consistency between adjacent levels
    for i in range(len(levels_models)):
        spec, model = levels_models[i]
        lvl = int(spec["level"])
        if i == 0:
            metrics_by_level[lvl]["transition_to_previous"] = None
        else:
            prev_spec, prev_model = levels_models[i - 1]
            metrics_by_level[lvl]["transition_to_previous"] = transition_consistency(model, prev_model, val)
    # parameter counts and sizes
    for spec, model in levels_models:
        lvl = int(spec["level"])
        m = metrics_by_level[lvl]
        params = int(model.num_parameters()) if hasattr(model, "num_parameters") else 0
        if getattr(model, "kind", None) == "hybrid":
            params = int(model.num_parameters())
        entries.append({
            "level": lvl, "name": spec.get("name", f"level{lvl}"), "type": spec.get("type", "student"),
            "file": model_paths[lvl].name, "kind": getattr(model, "kind", "neural_mlp"),
            "parameter_count": params, "serialized_bytes": int(model_paths[lvl].stat().st_size),
            "surface_error_m": float(m["surface_error_m"]),
            "val_weighted_mae_m": m["val_weighted_mae_m"], "height_mae_m": m["height_mae_m"],
            "height_rmse_m": m["height_rmse_m"], "normal_angle_mean_deg": m["normal_angle_mean_deg"],
            "topology_violations": m["topology_violations"], "topology_preserved": m["topology_preserved"],
            "critical_feature_preservation": m["features"].get("critical_feature_preservation"),
            "critical_features_within_tolerance": m["features"].get("critical_features_within_tolerance"),
            "inference_us_per_point": m["inference_us_per_point"],
            "metrics": m,
        })
    # Rewrite every level file with the shared lod_levels manifest (sizes now known)
    for spec, model in levels_models:
        lvl = int(spec["level"])
        m = metrics_by_level[lvl]
        extra = {
            "lod_level": lvl, "lod_name": spec.get("name"), "lod_levels": entries,
            "training": {"lod_level": lvl, "lod_name": spec.get("name"), "parent_config": spec},
            "validation_metrics": {"val_weighted_mae_m": m["val_weighted_mae_m"], "height_rmse_m": m["height_rmse_m"]},
            "dataset_provenance": {"region": region_id},
        }
        export_model(model, model_paths[lvl], f"{region_id}_lod{lvl}_{spec.get('name', 'level')}", extra)
    # Neural octrees for selected levels
    octree_summary: dict[str, Any] = {}
    for spec, model in levels_models:
        lvl = int(spec["level"])
        if lvl in cfg.get("octree_levels", []):
            try:
                tree = build_octree_for_model(model, max_depth=int(cfg.get("octree_max_depth", 3)),
                                              node_budget=int(cfg.get("octree_budget", 600)),
                                              error_threshold=float(cfg.get("octree_error_threshold", 2.0)),
                                              min_leaf_size=float(cfg.get("octree_min_leaf", 50.0)), loD=lvl)
                opath = rd / f"octree_lod_{lvl}.tslo"
                tree.save(opath)
                octree_summary[str(lvl)] = {
                    "file": opath.name, "nodes": len(tree.nodes), "leaves": tree.leaf_count(),
                    "max_depth": tree.max_depth(), "bytes": opath.stat().st_size,
                    "dedup": tree.dedup_stats,
                    "note": "NeuralOctree (.tslo) built from the level field; engine raymarch table export via tsl-run export-table",
                }
            except Exception as exc:
                octree_summary[str(lvl)] = {"error": str(exc)}
    report = {
        "region": region_id,
        "config": cfg,
        "levels": entries,
        "octrees": octree_summary,
        "feature_reference": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                              for k, v in ref_features.items() if k in ("thresholds", "water")},
        "spatial_lod": spatial_policy,
        "spatial_lod_summary": spatial_lod_policy_summary(spatial_policy or {},
                                                         [int(s.get("level", i)) for i, s in enumerate(cfg["ladder"])]),
        "feature_aware_distillation": bool(fw_train is not None),
        "reference_topology": {k: ref_topo[k] for k in ("components", "cavities", "euler_characteristic", "tunnels")},
        "seconds": time.perf_counter() - t0,
    }
    write_json(rd / "lod_report.json", report)
    lines = ["# LoD report", "", f"Region: {region_id}", "",
             "| level | name | params | bytes | surface err (m) | height MAE (m) | normals (deg) | topo viol | features ok | inf (us/pt) |",
             "|---|---|---:|---:|---:|---:|---:|---:|---|---:|"]
    for e in entries:
        lines.append(f"| {e['level']} | {e['name']} | {e['parameter_count']} | {e['serialized_bytes']} | "
                     f"{e['surface_error_m']:.2f} | {e['height_mae_m']:.2f} | {e['normal_angle_mean_deg']:.1f} | "
                     f"{e['topology_violations']} | {e['critical_features_within_tolerance']} | {e['inference_us_per_point']:.2f} |")
    (rd / "lod_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Independent LoD hierarchy validation report
# ---------------------------------------------------------------------------

def validate_lod_hierarchy(level_models: dict[int, Any], hf, bounds_min, bounds_max, *,
                           grid_size: int = 28, seed: int = 0,
                           ridge_tol_m: float = 60.0, valley_tol_m: float = 60.0,
                           peak_tol_m: float = 80.0, channel_tol_m: float = 45.0,
                           cliff_tol_m: float = 40.0, normal_discontinuity_deg: float = 60.0,
                           popping_tolerance_m: float = 15.0,
                           region_id: str | None = None) -> dict[str, Any]:
    """Validate every LoD level and adjacent transitions against the real
    heightfield and derived geomorphological masks.

    Checks: missing peaks, collapsed ridges, disconnected valleys, disappearing
    channels, surface holes, normal discontinuities, LoD transition popping
    and abrupt geometry changes.  Returns a JSON-serialisable report.
    """
    from ..datasets.geomorphology import extract_geomorphology
    bmin = np.asarray(bounds_min, dtype=np.float64)
    bmax = np.asarray(bounds_max, dtype=np.float64)
    n = max(8, int(grid_size))
    xs_1d = bmin[0] + (np.arange(n) + 0.5) / n * (bmax[0] - bmin[0])
    zs_1d = bmin[2] + (np.arange(n) + 0.5) / n * (bmax[2] - bmin[2])
    gx, gz = np.meshgrid(xs_1d, zs_1d)
    xs = gx.ravel(); zs = gz.ravel()
    href = np.asarray(hf.sample(xs, zs), dtype=np.float64)
    valid_ref = np.isfinite(href)
    px = float(hf.pixel_size)
    scales = [max(2.0 * px, 25.0), max(4.0 * px, 50.0)]
    geo = extract_geomorphology(hf, scales_m=scales, primary_scale_m=max(2.0 * px, 25.0))
    masks = geo["masks"]

    def mask_at(name: str) -> np.ndarray:
        arr = masks.get(name)
        if arr is None:
            return np.zeros(len(xs), dtype=bool)
        ii = np.clip(np.floor(xs / px).astype(int), 0, hf.width - 1)
        jj = np.clip(np.floor(zs / px).astype(int), 0, hf.height - 1)
        return np.asarray(arr, dtype=bool)[jj, ii] & valid_ref

    ref_masks = {
        "peak": mask_at("mountain_peaks"), "ridge": mask_at("mountain_ridges"),
        "valley": mask_at("valleys"), "channel": mask_at("water_channels") | mask_at("erosion_channels"),
        "cliff": mask_at("cliffs"),
    }
    _, rgx, rgz = hf.sample_with_gradient(xs, zs)
    nref = np.stack([-rgx, np.ones_like(rgx), -rgz], axis=1)
    nref /= np.maximum(np.linalg.norm(nref, axis=1, keepdims=True), 1e-12)

    level_reports: dict[str, Any] = {}
    model_heights: dict[int, np.ndarray] = {}
    for lvl in sorted(level_models.keys()):
        model = level_models[lvl]
        eval_fn = lambda p, m=model: eval_model(m, p)
        hpred = extract_surface_height(eval_fn, xs, zs, float(bmin[1]), float(bmax[1]),
                                       levels=96, iters=20).reshape(n, n)
        ht = hpred.ravel()
        have = np.isfinite(ht) & valid_ref
        missing = valid_ref & ~np.isfinite(ht)
        err = np.abs(ht - href)
        model_heights[int(lvl)] = hpred
        feats: dict[str, Any] = {}
        for name, tol in (("peak", peak_tol_m), ("ridge", ridge_tol_m), ("valley", valley_tol_m),
                          ("channel", channel_tol_m), ("cliff", cliff_tol_m)):
            rm = ref_masks[name]
            if not rm.any():
                feats[name] = {"reference_cells": 0, "preserved_fraction": None,
                               "missing_count": 0, "preserved_mask": None}
                continue
            preserved = rm & have & (err <= tol)
            feats[name] = {
                "reference_cells": int(rm.sum()),
                "preserved_cells": int(preserved.sum()),
                "preserved_fraction": float(preserved.sum() / max(int(rm.sum()), 1)),
                "missing_count": int((rm & ~preserved).sum()),
            }
            # connectivity of reference vs preserved mask on the 2D grid
            from ..topology.metrics import components_2d
            ref_grid = rm.reshape(n, n)
            pred_grid = preserved.reshape(n, n)
            _, ref_comp = components_2d(ref_grid)
            _, pred_comp = components_2d(pred_grid)
            feats[name]["reference_components"] = int(ref_comp)
            feats[name]["preserved_components"] = int(pred_comp)
            feats[name]["disconnected"] = bool(pred_comp > ref_comp or (ref_comp > 0 and pred_comp == 0))
        missing_peaks = int(feats["peak"]["missing_count"])
        collapsed_ridges = bool((feats["ridge"]["preserved_fraction"] is not None) and
                                feats["ridge"]["preserved_fraction"] < 0.85)
        disconnected_valleys = bool(feats["valley"].get("disconnected", False) or
                                    ((feats["valley"]["preserved_fraction"] is not None) and
                                     feats["valley"]["preserved_fraction"] < 0.70))
        disappearing_channels = bool(feats["channel"].get("disconnected", False) or
                                     ((feats["channel"]["preserved_fraction"] is not None) and
                                      feats["channel"]["preserved_fraction"] < 0.70))
        # normal discontinuity at predicted surface
        normal_stats = {"mean_deg": None, "p95_deg": None, "discontinuity_fraction": None}
        if have.any():
            gp = np.stack([xs[have], ht[have], zs[have]], axis=1)
            eps = max(px * 0.25, 1e-3)
            gmod = finite_difference_gradient(model, gp, eps)
            gn = np.linalg.norm(gmod, axis=1)
            good = gn > 1e-9
            if good.any():
                cos = np.sum(gmod[good] * nref[have][good], axis=1) / np.maximum(gn[good], 1e-12)
                ang = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
                normal_stats = {
                    "mean_deg": float(ang.mean()),
                    "p95_deg": float(np.percentile(ang, 95)),
                    "discontinuity_fraction": float(np.mean(ang > normal_discontinuity_deg)),
                    "samples": int(good.sum()),
                }
        surface_holes = {
            "columns_reference_valid": int(valid_ref.sum()),
            "columns_model_missing": int(missing.sum()),
            "hole_fraction": float(missing.sum() / max(int(valid_ref.sum()), 1)),
            "surface_present": bool(missing.sum() / max(int(valid_ref.sum()), 1) < 0.02),
        }
        level_reports[str(int(lvl))] = {
            "level": int(lvl),
            "columns_compared": int(have.sum()),
            "height_mae_m": float(np.mean(err[have])) if have.any() else float("nan"),
            "height_rmse_m": float(math.sqrt(np.mean(err[have] ** 2))) if have.any() else float("nan"),
            "height_p95_abs_m": float(np.percentile(err[have], 95)) if have.any() else float("nan"),
            "height_max_abs_m": float(np.max(err[have])) if have.any() else float("nan"),
            "missing_peaks": missing_peaks,
            "collapsed_ridges": collapsed_ridges,
            "disconnected_valleys": disconnected_valleys,
            "disappearing_channels": disappearing_channels,
            "surface_holes": surface_holes,
            "normal_discontinuities": normal_stats,
            "features": {k: {kk: vv for kk, vv in v.items() if kk != "preserved_mask"}
                         for k, v in feats.items()},
            "checks": {
                "peaks_present": bool(missing_peaks == 0),
                "ridges_continuous": not collapsed_ridges,
                "valleys_connected": not disconnected_valleys,
                "channels_connected": not disappearing_channels,
                "no_surface_holes": surface_holes["surface_present"],
                "normals_acceptable": bool(normal_stats["p95_deg"] is not None and
                                           normal_stats["p95_deg"] < 75.0),
            },
        }
    # adjacent transitions: popping / abrupt geometry change
    transitions: dict[str, Any] = {}
    levels = sorted(level_models.keys())
    for i in range(1, len(levels)):
        fine_lvl, coarse_lvl = levels[i - 1], levels[i]
        hf_ = model_heights[fine_lvl]
        hc_ = model_heights[coarse_lvl]
        both = np.isfinite(hf_) & np.isfinite(hc_)
        if not both.any():
            transitions[f"{fine_lvl}->{coarse_lvl}"] = {"available": False}
            continue
        jump = np.abs(hf_[both] - hc_[both])
        relief = max(float(np.nanmax(href) - np.nanmin(href)), 1.0)
        transitions[f"{fine_lvl}->{coarse_lvl}"] = {
            "available": True,
            "mean_abs_height_jump_m": float(jump.mean()),
            "p95_abs_height_jump_m": float(np.percentile(jump, 95)),
            "max_abs_height_jump_m": float(jump.max()),
            "popping_fraction_above_tol": float(np.mean(jump > popping_tolerance_m)),
            "normalized_p95_jump": float(np.percentile(jump, 95) / relief),
            "transition_popping": bool(np.percentile(jump, 95) > popping_tolerance_m),
            "abrupt_geometry_change": bool(np.percentile(jump, 95) > max(2.0 * popping_tolerance_m, 0.08 * relief)),
            "tolerance_m": float(popping_tolerance_m),
        }
    report = {
        "schema_version": 1,
        "region": region_id, "grid_size": n,
        "bounds_min": bmin.tolist(), "bounds_max": bmax.tolist(),
        "levels": level_reports, "transitions": transitions,
        "thresholds": {"ridge_tol_m": ridge_tol_m, "valley_tol_m": valley_tol_m,
                       "peak_tol_m": peak_tol_m, "channel_tol_m": channel_tol_m,
                       "cliff_tol_m": cliff_tol_m, "normal_discontinuity_deg": normal_discontinuity_deg,
                       "popping_tolerance_m": popping_tolerance_m},
        "reference_source": "real heightfield surface + derived geomorphological masks (masks are derived context, not observed geometry)",
        "note": ("Independent per-level validation and adjacent-level transition checks; "
                 "runtime LoD blending support does not by itself guarantee zero visual popping."),
    }
    return report


def write_lod_validation_report(report: dict[str, Any], run_dir: str | Path) -> dict[str, Any]:
    """Write lod_validation_report.json and a Markdown summary table."""
    rd = Path(run_dir)
    rd.mkdir(parents=True, exist_ok=True)
    write_json(rd / "lod_validation_report.json", report)
    lines = ["# LoD hierarchy validation report", "",
             f"Region: {report.get('region')}  grid: {report.get('grid_size')}",
             "", "| level | height MAE (m) | p95 (m) | missing peaks | collapsed ridges | disconnected valleys | disappearing channels | holes | normal p95 (deg) |",
             "|---:|---:|---:|---:|---|---|---|---:|---:|"]
    for k in sorted(report["levels"].keys(), key=lambda z: int(z)):
        r = report["levels"][k]
        ns = r["normal_discontinuities"]
        lines.append(
            f"| {k} | {r['height_mae_m']:.2f} | {r['height_p95_abs_m']:.2f} | {r['missing_peaks']} | "
            f"{r['collapsed_ridges']} | {r['disconnected_valleys']} | {r['disappearing_channels']} | "
            f"{r['surface_holes']['hole_fraction']:.3f} | "
            f"{(ns['p95_deg'] if ns['p95_deg'] is not None else float('nan')):.1f} |")
    lines += ["", "## Transitions", "", "| transition | mean jump (m) | p95 jump (m) | max jump (m) | popping fraction | popping | abrupt |",
              "|---|---:|---:|---:|---:|---|---|"]
    for k, t in report.get("transitions", {}).items():
        if not t.get("available", True):
            continue
        lines.append(f"| {k} | {t['mean_abs_height_jump_m']:.2f} | {t['p95_abs_height_jump_m']:.2f} | "
                     f"{t['max_abs_height_jump_m']:.2f} | {t['popping_fraction_above_tol']:.3f} | "
                     f"{t['transition_popping']} | {t['abrupt_geometry_change']} |")
    (rd / "lod_validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"json": str(rd / "lod_validation_report.json"),
            "markdown": str(rd / "lod_validation_report.md")}
