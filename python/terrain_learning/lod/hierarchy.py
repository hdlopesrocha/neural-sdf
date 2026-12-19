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
from ..training.losses import LossConfig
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
                  config: dict[str, Any] | None = None) -> tuple[NeuralSdf, dict[str, Any]]:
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
    n_probe = int(cfg["probe_points"])
    n_uni = n_probe // 2
    uni = dmin + rng.random((n_uni, 3)) * (dmax - dmin)
    surf_mask = train.normal_weight > 0
    surf_pool = train.points[surf_mask]
    if surf_pool.shape[0] > 0:
        pick = rng.integers(0, surf_pool.shape[0], size=n_probe - n_uni)
        near = surf_pool[pick]
    else:
        near = dmin + rng.random((n_probe - n_uni, 3)) * (dmax - dmin)
    probes = np.concatenate([uni, near], axis=0)
    teacher_vals = eval_model(teacher, probes).astype(np.float64)

    lc = LossConfig(lambda_sdf=float(cfg["lambda_sdf"]), lambda_eikonal=float(cfg["lambda_eikonal"]),
                    lambda_normal=float(cfg["lambda_normal"]), distance_scale=float(cfg["distance_scale"]))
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
        d, grad = student.forward(batch.points, need_grad=True)
        w = T.tensor(batch.weights, requires_grad=False)
        wsum = T.tensor(max(float(batch.weights.sum()), 1e-12), requires_grad=False)
        tgt = T.tensor(batch.targets, requires_grad=False)
        diff = (d - tgt) / scale
        loss = (w * diff * diff).sum() / wsum
        g2 = (grad * grad).sum(axis=1)
        gn = T.sqrt(g2 + 1e-12)
        ew = T.tensor(batch.eikonal_weight, requires_grad=False)
        ew_sum = T.tensor(max(float(batch.eikonal_weight.sum()), 1e-12), requires_grad=False)
        loss = loss + ((ew * (gn - 1.0) ** 2).sum() / ew_sum) * float(cfg["lambda_eikonal"])
        nw = T.tensor(batch.normal_weight, requires_grad=False)
        nw_sum = T.tensor(max(float(batch.normal_weight.sum()), 1e-12), requires_grad=False)
        if float(batch.normal_weight.sum()) > 1e-9:
            nrm = T.tensor(batch.normals, requires_grad=False)
            cos = T.clip((grad * nrm).sum(axis=1) / T.sqrt(g2 + 1e-12), -1.0, 1.0)
            loss = loss + ((nw * (1.0 - cos)).sum() / nw_sum) * float(cfg["lambda_normal"])
        if lt > 0:
            dp, _ = student.forward(probes, need_grad=False)
            dloss = ((dp - tgt_probe) ** 2).mean() / (scale * scale)
            loss = loss + dloss * lt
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
                            "teacher_distill_loss": float(dloss.data) if lt > 0 else 0.0})
            log.info("  student step %d/%d loss=%.4g val_wmae=%.2f m", step, steps, float(loss.data), metric)
    if best["params"] is not None:
        student.load_param_state(best["params"])
    return student, {"history": history, "best_val_weighted_mae_m": best["metric"], "best_step": best["step"],
                     "seconds": time.perf_counter() - t0, "config": cfg}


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


def build_lod_hierarchy(teacher, train, val, region_id: str, run_dir: str | Path,
                        config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Train and evaluate the full LoD ladder, export one TSLM per level with
    shared lod_levels metadata, and write lod_report.json / .md."""
    cfg = {"ladder": copy.deepcopy(DEFAULT_LADDER), "topology_dims": [12, 6, 12],
           "seed": 0, "octree_levels": [0, 2]}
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
            })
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
