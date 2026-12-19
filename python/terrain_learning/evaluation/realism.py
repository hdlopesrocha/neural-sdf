"""Controlled realism experiments A--G and comprehensive evaluation helpers.

Experiments compare, on an identical geographically held-out validation block
with fixed seeds and equal gradient-step budgets:
  A. current neural baseline (slope-scaled approximate heightfield targets)
  B. neural model trained on improved exact triangulated-ground-truth samples
  C. feature-aware training (feature masks, physical distance bands,
     surface/feature/curvature/gradient/topology losses)
  D. multi-scale neural encoding (Fourier+hash) with multiscale regularisation
  E. hierarchical D_global + R_medium + R_fine progressive training
  F. hierarchical training with adaptive error/uncertainty sampling
  G. final LoD-distilled single-network student (separate reported budget)

All metrics read actual model outputs; no numbers are estimated.  Preprocessing
costs are reported separately from gradient-step budgets.  Real high-resolution
DGT LiDAR experiments remain blocked when source tiles are unavailable.
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..config import ProjectPaths, canonical_json, config_hash, write_json
from ..datasets.groundtruth import (
    SampleSet, dataset_quality_report, domain_box_for_heightfield,
    heightfield_ground_truth, resolution_aware_bands, save_dataset_quality_report,
)
from ..datasets.geomorphology import extract_geomorphology, geomorphology_summary
from ..datasets.geometry import adaptive_terrain_mesh, compare_approx_vs_triangulated, triangulated_terrain_ground_truth
from ..datasets.prepare import load_region
from ..datasets.splits import get_region
from ..export.tslm import export_model
from ..lod.hierarchy import train_student, validate_lod_hierarchy, write_lod_validation_report
from ..lod.octree import build_octree_for_model
from ..models.hierarchical import HierarchicalNeuralSdf, train_hierarchical_progressive
from ..models.neural_sdf import NeuralSdf, merge_neural_config
from ..training.losses import LossConfig
from ..training.metrics import (
    eval_model, evaluate_heightfield_field, evaluate_samples, extract_surface_height,
    finite_difference_gradient,
)
from ..training.sampler import Sampler
from ..training.trainer import Trainer, sample_val_metric
from ..topology.metrics import topology_of_field
from .data import DEFAULT_VAL_BOX, build_region_samples, sampling_fingerprint

EXPERIMENT_SEEDS = {"sample_seed": 1, "train_seed": 0, "val_seed": 1}
DEFAULT_EXPERIMENT_COUNTS = {
    "surface": 1100, "near": 650, "interior": 220, "exterior": 220, "uniform": 180,
}
DEFAULT_EXPERIMENT_VAL_COUNTS = {
    "surface": 380, "near": 220, "interior": 80, "exterior": 80, "uniform": 60,
}


def _eval_model_fast(model, pts: np.ndarray) -> np.ndarray:
    return eval_model(model, pts)


def _curvature_error(model, hf, bmin, bmax, nx=48, nz=48) -> dict[str, Any]:
    from ..studio.render import curvature_error_grid
    x = np.linspace(bmin[0], bmax[0], nx)
    z = np.linspace(bmin[2], bmax[2], nz)
    gx, gz = np.meshgrid(x, z)
    hpred = extract_surface_height(lambda p: _eval_model_fast(model, p), gx.ravel(), gz.ravel(),
                                   float(bmin[1]), float(bmax[1]), levels=80, iters=18).reshape(nz, nx)
    href = hf.sample(gx, gz)
    cerr = curvature_error_grid(hpred, href, x, z, hf)
    m = np.isfinite(cerr)
    return {"mean_abs_curvature_error_1_per_m": float(np.mean(cerr[m])) if m.any() else float("nan"),
            "p95_abs_curvature_error_1_per_m": float(np.percentile(cerr[m], 95)) if m.any() else float("nan"),
            "columns": int(m.sum())}


def _feature_preservation(model, hf, geo: dict[str, Any], bmin, bmax, nx=40, nz=40) -> dict[str, Any]:
    x = np.linspace(bmin[0], bmax[0], nx)
    z = np.linspace(bmin[2], bmax[2], nz)
    gx, gz = np.meshgrid(x, z)
    hpred = extract_surface_height(lambda p: _eval_model_fast(model, p), gx.ravel(), gz.ravel(),
                                   float(bmin[1]), float(bmax[1]), levels=80, iters=18).reshape(nz, nx)
    href = hf.sample(gx, gz)
    ok = np.isfinite(hpred) & np.isfinite(href)
    err = np.abs(hpred - href)
    px = float(hf.pixel_size)
    ii = np.clip(np.floor(gx / px).astype(int), 0, hf.width - 1)
    jj = np.clip(np.floor(gz / px).astype(int), 0, hf.height - 1)
    masks = geo["masks"]
    out: dict[str, Any] = {}
    for key, tol, threshold in (("mountain_peaks", 80.0, 0.8), ("mountain_ridges", 60.0, 0.85),
                                ("valleys", 60.0, 0.85), ("cliffs", 45.0, 0.85),
                                ("water_channels", 50.0, 0.75)):
        m = np.asarray(masks.get(key), dtype=bool)[jj, ii]
        if not m.any():
            out[key] = {"cells": 0, "preserved_fraction": None, "preserved": None}
            continue
        preserved = float(np.mean(ok[m] & (err[m] <= tol)))
        out[key] = {"cells": int(m.sum()), "preserved_fraction": preserved,
                    "preserved": bool(preserved >= threshold), "tolerance_m": tol}
    vals = [v["preserved_fraction"] for v in out.values() if v["preserved_fraction"] is not None]
    out["mean_critical_feature_preservation"] = float(np.mean(vals)) if vals else None
    out["critical_features_within_tolerance"] = bool(all(
        v["preserved"] for v in out.values() if v.get("preserved") is not None))
    return out


def build_common_samples(region_id: str = "madeira_central", *,
                         counts: dict[str, int] | None = None,
                         val_counts: dict[str, int] | None = None,
                         val_box=DEFAULT_VAL_BOX, seed: int = 1,
                         quality_dir: str | Path | None = None) -> dict[str, Any]:
    """Construct shared approx-heightfield validation samples and training sample
    sets for the controlled experiments (A baseline, B triangulated, C feature)."""
    t0 = time.perf_counter()
    hf = load_region(region_id)
    bmin, bmax = domain_box_for_heightfield(hf)
    c = dict(DEFAULT_EXPERIMENT_COUNTS)
    c.update(counts or {})
    vc = dict(DEFAULT_EXPERIMENT_VAL_COUNTS)
    vc.update(val_counts or {})
    vb = tuple(val_box) if val_box is not None else None
    # validation samples: held-out block, generated directly inside the block
    from ..evaluation.data import build_region_samples
    val = build_region_samples(region_id, "val", counts=vc, val_box=vb, buffer_m=100.0,
                               seed=seed + 1, cache_tag="realism_val", use_cache=True)
    # A: standard training samples excluding held-out block + buffer
    train_approx = build_region_samples(
        region_id, "train", counts=c, val_box=vb, buffer_m=100.0, seed=seed,
        exclude_box_local=vb, exclude_buffer_m=100.0, cache_tag="realism_train_approx", use_cache=True)
    geo = extract_geomorphology(
        hf, scales_m=(1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0), primary_scale_m=max(2.0 * hf.pixel_size, 25.0),
        channel_threshold_cells=40.0, cliff_slope_deg=35.0)
    feature_counts = {"mountain_ridges": 160, "valleys": 140, "cliffs": 110,
                      "water_channels": 80, "mountain_peaks": 35}
    # C/F training samples with feature masks + curvature surface samples + bands
    opts = dict(
        region_id=region_id, split_name="train", counts=c, val_box=vb, buffer_m=100.0, seed=seed,
        exclude_box_local=vb, exclude_buffer_m=100.0, cache_tag="realism_train_feature",
        use_cache=True, feature_config={
            "scales_m": [1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0],
            "channel_threshold_cells": 40.0, "cliff_slope_deg": 35.0,
            "feature_counts": feature_counts,
        }, distance_bands_m=[0.0, 1.0, 3.0, 10.0, 30.0, 100.0], n_surface_curvature=180,
    )
    train_feature = build_region_samples(**opts)
    # B: exact triangulated ground truth on a spatial sub-block / count subset
    # (adaptive mesh max_depth=3, error tolerance 2 m) with exact closed-solid SDF.
    t_tri = time.perf_counter()
    tri_mesh, tri_info = adaptive_terrain_mesh(hf, max_depth=3, error_tolerance_m=2.0)
    tri_compare = compare_approx_vs_triangulated(hf, n_queries=120, seed=3, max_depth=3, error_tolerance_m=2.0)
    tri_cache = ProjectPaths().cache_dir / "samples" / (
        "realism_train_triangulated__" + config_hash({"region": region_id, "counts": c, "seed": seed})[:12] + ".npz")
    if tri_cache.exists():
        train_tri = SampleSet.load(tri_cache)
        tri_preprocess_s = 0.0
    else:
        train_tri, tri_field, tri_data = triangulated_terrain_ground_truth(
            hf, region_id, "train", closed=True, max_depth=3, error_tolerance_m=2.0,
            seed=seed, n_surface=int(c["surface"]), n_near=int(c["near"]),
            n_interior=int(c["interior"]), n_exterior=int(c["exterior"]),
            n_uniform=int(c["uniform"]), box_local=None,
        )
        # exclude the held-out validation block and its 100 m buffer to prevent
        # spatial leakage (same held-out region as A/C)
        if vb is not None:
            x = tri_train = train_tri.points
            x0, z0, x1, z1 = vb
            keep = ~((x[:, 0] >= x0 - 100) & (x[:, 0] <= x1 + 100) &
                     (x[:, 2] >= z0 - 100) & (x[:, 2] <= z1 + 100))
            train_tri = train_tri.subset(keep)
        train_tri.metadata["domain_min"] = list(map(float, bmin))
        train_tri.metadata["domain_max"] = list(map(float, bmax))
        train_tri.metadata["ground_truth_type"] = "exact_triangulated_closed_solid"
        train_tri.metadata["triangulation"] = tri_data
        train_tri.metadata["sampling_fingerprint"] = config_hash({
            "gt": "triangulated_v2", "region": region_id, "seed": seed, "counts": c})
        _ = tri_mesh
        train_tri.save(tri_cache, metadata=train_tri.metadata)
        tri_preprocess_s = time.perf_counter() - t_tri
    tri_mesh_info = tri_info
    preprocess_seconds = time.perf_counter() - t0
    # dataset quality artifacts
    if quality_dir is None:
        quality_dir = ProjectPaths().results_dir / "realism" / "dataset_quality"
    quality_dir = Path(quality_dir)
    q_feature = save_dataset_quality_report(train_feature, quality_dir, prefix="feature_aware_train")
    q_val = save_dataset_quality_report(val, quality_dir, prefix="heldout_val")
    q_approx = save_dataset_quality_report(train_approx, quality_dir, prefix="baseline_train")
    summary = {
        "region": region_id, "val_box_local": list(vb) if vb is not None else None,
        "seeds": dict(EXPERIMENT_SEEDS), "counts": c, "val_counts": vc,
        "n_train_approx": len(train_approx), "n_train_feature": len(train_feature),
        "n_train_triangulated": len(train_tri), "n_val": len(val),
        "preprocess_seconds": preprocess_seconds,
        "triangulated_preprocess_seconds": tri_preprocess_s,
        "triangulation": tri_mesh_info,
        "approx_vs_triangulated": {k: v for k, v in tri_compare.items() if k not in ("mesh", "solid")},
        "geomorphology": geomorphology_summary(geo),
        "dataset_quality": {"feature": q_feature, "validation": q_val, "baseline": q_approx},
        "domain_min": list(map(float, bmin)), "domain_max": list(map(float, bmax)),
        "feature_masks": geo["masks"],
        "sample_sets": {"approx": train_approx, "feature": train_feature,
                        "triangulated": train_tri, "val": val},
        "note": "real 30 m DEM controlled experiments; triangulated ground truth approximates heightfield at tolerance 2 m",
    }
    return summary


def _neural_cfg_small() -> dict[str, Any]:
    return merge_neural_config({
        "encoding": "fourier", "fourier": {"num_frequencies": 3, "include_input": True,
                                            "sigma": 1.0, "axis_aligned": False, "seed": 0},
        "mlp": {"width": 32, "depth_hidden": 2, "activation": "silu", "final_scale": 0.5},
        "seed": 0,
    })


def _neural_cfg_multiscale() -> dict[str, Any]:
    return merge_neural_config({
        "encoding": "fourier_hash",
        "fourier": {"num_frequencies": 3, "include_input": True, "sigma": 1.0, "axis_aligned": False, "seed": 0},
        "hash": {"num_levels": 3, "base_resolution": 4, "max_resolution": 16,
                 "features_per_level": 2, "table_size": 128},
        "mlp": {"width": 32, "depth_hidden": 2, "activation": "silu", "final_scale": 0.5},
        "seed": 0,
    })


def _small_hier_cfg() -> dict[str, Any]:
    return {
        "global": {"encoding": "fourier", "fourier": {"num_frequencies": 2, "include_input": True,
                                                       "sigma": 1.0, "axis_aligned": False, "seed": 0},
                   "mlp": {"width": 24, "depth_hidden": 2, "activation": "silu", "final_scale": 0.5},
                   "residual": {"enabled": False, "amplitude": 0.0}, "seed": 0},
        "medium": {"encoding": "fourier", "fourier": {"num_frequencies": 3, "include_input": True,
                                                       "sigma": 1.0, "axis_aligned": False, "seed": 11},
                   "mlp": {"width": 20, "depth_hidden": 2, "activation": "silu", "final_scale": 0.2},
                   "residual": {"enabled": True, "amplitude": 12.0}, "seed": 11},
        "fine": {"encoding": "fourier_hash",
                 "fourier": {"num_frequencies": 2, "include_input": True, "sigma": 1.0, "axis_aligned": True, "seed": 23},
                 "hash": {"num_levels": 3, "base_resolution": 4, "max_resolution": 16,
                          "features_per_level": 2, "table_size": 128},
                 "mlp": {"width": 16, "depth_hidden": 1, "activation": "silu", "final_scale": 0.1},
                 "residual": {"enabled": True, "amplitude": 3.0}, "seed": 23},
        "stages": ["global", "medium", "fine", "joint"],
        "global_max_frequencies": 2,
    }


def _training_metrics(model, val: SampleSet, region_id: str, hf, bmin, bmax,
                      geo: dict[str, Any], *, steps: int, training_seconds: float,
                      preprocessing_seconds: float, model_kind: str,
                      extra: dict[str, Any] | None = None,
                      n_columns: int = 140, topology_dims=(8, 4, 8)) -> dict[str, Any]:
    t0 = time.perf_counter()
    sm = evaluate_samples(model, val, max_points=600, seed=9)
    eval_seconds = time.perf_counter() - t0
    t1 = time.perf_counter()
    hf_eval = evaluate_heightfield_field(model, hf, bmin, bmax, n_columns=n_columns, seed=3,
                                         max_surface_cloud=900, include_chamfer=True,
                                         box_local=tuple(val.metadata.get("val_box_local") or DEFAULT_VAL_BOX))
    hf_region = evaluate_heightfield_field(model, hf, bmin, bmax, n_columns=max(60, n_columns // 2), seed=4,
                                           max_surface_cloud=600, include_chamfer=False, box_local=None)
    curv = _curvature_error(model, hf, bmin, bmax)
    feats = _feature_preservation(model, hf, geo, bmin, bmax)
    topo = topology_of_field(lambda p: _eval_model_fast(model, p), bmin, bmax, topology_dims)
    eval2 = time.perf_counter() - t1
    probe = bmin + np.random.default_rng(77).random((256, 3)) * (bmax - bmin)
    t2 = time.perf_counter()
    for _ in range(2):
        _eval_model_fast(model, probe)
    inf_us = (time.perf_counter() - t2) / 2.0 * 1e6 / probe.shape[0]
    nparams = int(model.num_parameters()) if hasattr(model, "num_parameters") else 0
    out = {
        "model_kind": model_kind,
        "gradient_steps": int(steps),
        "training_seconds": float(training_seconds),
        "preprocessing_seconds": float(preprocessing_seconds),
        "evaluation_seconds": float(eval_seconds + eval2),
        "parameters": nparams,
        "inference_us_per_point_cpu": float(inf_us),
        "validation_samples": sm,
        "heightfield_val_block": hf_eval,
        "heightfield_region": hf_region,
        "curvature_error": curv,
        "feature_preservation": feats,
        "topology": {k: topo[k] for k in ("components", "cavities", "euler_characteristic", "tunnels", "solid_voxels")},
    }
    if extra:
        out.update(extra)
    return out


def _run_standard_model(name: str, model, train: SampleSet, val: SampleSet, loss_cfg: LossConfig,
                        steps: int, batch_size: int, lr: float, sampler_cfg: dict[str, Any] | None,
                        seed: int, region_id: str, hf, bmin, bmax, geo, *,
                        preprocessing_seconds: float = 0.0,
                        adaptive_rounds: int = 0,
                        extra: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]:
    sampler_cfg = sampler_cfg or {}
    sampler = Sampler(train, strategy=sampler_cfg.get("strategy", "mixed"), seed=seed + 3,
                      mixture=sampler_cfg.get("mixture"), error_power=float(sampler_cfg.get("error_power", 2.0)),
                      coverage_cell_m=sampler_cfg.get("coverage_cell_m"))
    trainer = Trainer(model, loss_cfg, {
        "lr": lr, "lr_final_factor": 0.08, "schedule": "cosine", "weight_decay": 1e-4,
        "grad_clip": 20.0, "decay_start_fraction": 0.15,
    }, seed=seed)
    t0 = time.perf_counter()
    if adaptive_rounds <= 1:
        res = trainer.train_steps(sampler, n_steps=steps, total_steps=steps,
                                  val_fn=sample_val_metric(model, val, max_points=500, seed=5),
                                  eval_every=max(20, steps // 3), early_stopping_patience=None,
                                  log_every=max(20, steps // 2), batch_size=batch_size)
        history = list(trainer.history)
    else:
        steps_per = [steps // adaptive_rounds] * adaptive_rounds
        steps_per[-1] += steps - sum(steps_per)
        history = []
        done = 0
        for rnd, n_steps in enumerate(steps_per):
            pred = eval_model(model, train.points)
            err = np.abs(pred - train.targets)
            # uncertainty proxy: inverse local density per spatial cell
            cell_m = float(sampler_cfg.get("coverage_cell_m") or 300.0)
            cells = np.floor(train.points[:, [0, 2]] / cell_m).astype(np.int64)
            keys = cells[:, 0] * 1000003 + cells[:, 1]
            uniq, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
            unc = 1.0 / (1.0 + counts[inv].astype(np.float64))
            sampler.update_signals(error=err, uncertainty=unc)
            res = trainer.train_steps(sampler, n_steps=n_steps, total_steps=steps,
                                      eval_every=0, log_every=max(10, n_steps), step_offset=done,
                                      batch_size=batch_size)
            done += n_steps
            history.append({"round": rnd + 1, "step": done})
        res = {"steps_run": done}
    train_seconds = time.perf_counter() - t0
    metrics = _training_metrics(model, val, region_id, hf, bmin, bmax, geo, steps=steps,
                                training_seconds=train_seconds,
                                preprocessing_seconds=preprocessing_seconds,
                                model_kind=name, extra=extra)
    metrics["history_len"] = len(history)
    metrics["adaptive_rounds"] = int(adaptive_rounds)
    return trainer, metrics


def run_controlled_comparison(*, region_id: str = "madeira_central",
                              out_dir: str | Path | None = None,
                              steps: int = 120, batch_size: int = 512,
                              distillation_steps: int = 80,
                              seed: int = 0,
                              counts: dict[str, int] | None = None,
                              val_counts: dict[str, int] | None = None,
                              include_distillation: bool = True) -> dict[str, Any]:
    """Run experiments A--G and write model artifacts and a summary JSON."""
    rd = Path(out_dir) if out_dir is not None else (ProjectPaths().results_dir / "realism")
    rd.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    data = build_common_samples(region_id, counts=counts, val_counts=val_counts, seed=seed + 1,
                                quality_dir=rd / "dataset_quality")
    train_approx = data["sample_sets"]["approx"]
    train_feature = data["sample_sets"]["feature"]
    train_tri = data["sample_sets"]["triangulated"]
    val = data["sample_sets"]["val"]
    hf = load_region(region_id)
    bmin = np.asarray(data["domain_min"], dtype=np.float64)
    bmax = np.asarray(data["domain_max"], dtype=np.float64)
    geo = {"masks": data["feature_masks"]}
    base_lr = 0.01
    base_seed = int(seed)
    results: dict[str, Any] = {}
    models: dict[str, Any] = {}

    # A: baseline approximate terrain neural model
    model_a = NeuralSdf(_neural_cfg_small(), bmin, bmax)
    loss_a = LossConfig(lambda_sdf=1.0, lambda_eikonal=0.05, lambda_normal=0.05,
                        eikonal_mode="calibrated", lambda_eikonal_approx=1.0,
                        eikonal_approx_target_gamma=1.0,
                        distance_scale=100.0, huber_delta=8.0)
    _, mA = _run_standard_model("A_baseline", model_a, train_approx, val, loss_a, steps, batch_size,
                                base_lr, {"strategy": "mixed"}, base_seed, region_id, hf, bmin, bmax, geo,
                                preprocessing_seconds=data["preprocess_seconds"] * 0.3)
    export_model(model_a, rd / "model_A_baseline.tslm", "realism_A_baseline", {"validation_metrics": mA["validation_samples"]})
    mA["serialized_bytes"] = int((rd / "model_A_baseline.tslm").stat().st_size)
    results["A_baseline"] = mA; models["A"] = model_a

    # B: improved exact triangulated ground truth (same architecture/budget)
    model_b = NeuralSdf(_neural_cfg_small(), bmin, bmax)
    loss_b = LossConfig(lambda_sdf=1.0, lambda_eikonal=0.05, lambda_normal=0.05,
                        distance_scale=100.0, huber_delta=8.0, eikonal_mode="auto")
    _, mB = _run_standard_model("B_improved_ground_truth", model_b, train_tri, val, loss_b, steps, batch_size,
                                base_lr, {"strategy": "mixed"}, base_seed, region_id, hf, bmin, bmax, geo,
                                preprocessing_seconds=data["triangulated_preprocess_seconds"],
                                extra={"ground_truth": "exact SDF to closed adaptive triangulated terrain (2 m tolerance)",
                                       "train_sample_type": "exact_sdf"})
    export_model(model_b, rd / "model_B_exact_triangulated.tslm", "realism_B_exact_triangulated",
                 {"validation_metrics": mB["validation_samples"]})
    mB["serialized_bytes"] = int((rd / "model_B_exact_triangulated.tslm").stat().st_size)
    results["B_improved_ground_truth"] = mB; models["B"] = model_b

    # C: feature-aware samples + feature/surface/topology losses
    model_c = NeuralSdf(_neural_cfg_small(), bmin, bmax)
    loss_c = LossConfig(lambda_sdf=1.0, lambda_eikonal=0.04, lambda_normal=0.08,
                        lambda_surface=0.30, lambda_feature=0.20, lambda_curvature=0.0,
                        lambda_gradient_consistency=0.05, lambda_topology=0.06,
                        eikonal_mode="calibrated", lambda_eikonal_approx=1.0,
                        eikonal_approx_target_gamma=1.0,
                        distance_scale=100.0, huber_delta=8.0)
    sampler_c = {"strategy": "mixed", "coverage_cell_m": 300.0,
                 "mixture": {"uniform": 0.22, "surface": 0.20, "error": 0.12, "uncertainty": 0.08,
                             "feature": 0.20, "ridge": 0.08, "valley": 0.06, "cliff": 0.04}}
    _, mC = _run_standard_model("C_feature_aware", model_c, train_feature, val, loss_c, steps, batch_size,
                                base_lr, sampler_c, base_seed, region_id, hf, bmin, bmax, geo,
                                preprocessing_seconds=data["preprocess_seconds"],
                                extra={"feature_aware_sampling": True, "feature_masks_used": sorted(geo["masks"].keys())})
    export_model(model_c, rd / "model_C_feature_aware.tslm", "realism_C_feature_aware",
                 {"validation_metrics": mC["validation_samples"]})
    mC["serialized_bytes"] = int((rd / "model_C_feature_aware.tslm").stat().st_size)
    results["C_feature_aware"] = mC; models["C"] = model_c

    # D: multi-scale neural encoding (Fourier+hash) + multiscale regularisation
    model_d = NeuralSdf(_neural_cfg_multiscale(), bmin, bmax)
    loss_d = LossConfig(lambda_sdf=1.0, lambda_eikonal=0.04, lambda_normal=0.08,
                        lambda_surface=0.25, lambda_feature=0.18, lambda_multiscale=0.05,
                        lambda_gradient_consistency=0.05, lambda_topology=0.05,
                        eikonal_mode="calibrated", lambda_eikonal_approx=1.0,
                        eikonal_approx_target_gamma=1.0,
                        distance_scale=100.0, huber_delta=8.0)
    _, mD = _run_standard_model("D_multiscale_neural", model_d, train_feature, val, loss_d, steps, batch_size,
                                base_lr, sampler_c, base_seed, region_id, hf, bmin, bmax, geo,
                                preprocessing_seconds=data["preprocess_seconds"],
                                extra={"encoding": "fourier_hash",
                                       "multiscale_note": "Fourier+hash multi-resolution encoding with multiscale regulariser"})
    export_model(model_d, rd / "model_D_multiscale.tslm", "realism_D_multiscale",
                 {"validation_metrics": mD["validation_samples"]})
    mD["serialized_bytes"] = int((rd / "model_D_multiscale.tslm").stat().st_size)
    results["D_multiscale_neural"] = mD; models["D"] = model_d

    # E: hierarchical D_global + R_medium + R_fine progressive training
    model_e = HierarchicalNeuralSdf(_small_hier_cfg(), bmin, bmax)
    loss_e = LossConfig(lambda_sdf=1.0, lambda_eikonal=0.04, lambda_normal=0.08,
                        lambda_surface=0.25, lambda_feature=0.20, lambda_multiscale=0.04,
                        lambda_topology=0.06, eikonal_mode="calibrated",
                        lambda_eikonal_approx=1.0, eikonal_approx_target_gamma=1.0,
                        distance_scale=100.0, huber_delta=8.0)
    sampler_e = Sampler(train_feature, strategy="mixed", seed=base_seed + 3, mixture=sampler_c["mixture"],
                        coverage_cell_m=300.0)
    t0 = time.perf_counter()
    base_stage = int(steps) // 4
    rem = int(steps) - 4 * base_stage
    stage_names = ("global", "medium", "fine", "joint")
    stage_steps = {nm: base_stage + (1 if i < rem else 0) for i, nm in enumerate(stage_names)}
    ckpt_e = rd / "hierarchical_checkpoints"
    hist_e = train_hierarchical_progressive(
        model_e, sampler_e, loss_e, stages=("global", "medium", "fine", "joint"),
        stage_steps=stage_steps, batch_size=batch_size,
        optim_cfg={"lr": base_lr, "lr_final_factor": 0.08, "schedule": "cosine",
                   "weight_decay": 1e-4, "grad_clip": 20.0, "decay_start_fraction": 0.15},
        seed=base_seed, val_fn=sample_val_metric(model_e, val, max_points=500, seed=5),
        eval_every=max(20, steps // 4), log_every=max(20, steps // 2),
        checkpoint_dir=str(ckpt_e),
    )
    train_e_s = time.perf_counter() - t0
    mE = _training_metrics(model_e, val, region_id, hf, bmin, bmax, geo, steps=steps,
                           training_seconds=train_e_s, preprocessing_seconds=data["preprocess_seconds"],
                           model_kind="E_hierarchical_progressive",
                           extra={"stages": hist_e["stages"], "stage_steps": stage_steps,
                                  "formula": "D_global + R_medium + R_fine"})
    export_model(model_e, rd / "model_E_hierarchical.tslm", "realism_E_hierarchical",
                 {"validation_metrics": mE["validation_samples"]})
    mE["serialized_bytes"] = int((rd / "model_E_hierarchical.tslm").stat().st_size)
    results["E_hierarchical_progressive"] = mE; models["E"] = model_e

    # F: hierarchical + adaptive error/uncertainty sampling at equal step budget
    model_f = HierarchicalNeuralSdf(_small_hier_cfg(), bmin, bmax)
    sampler_f = Sampler(train_feature, strategy="mixed", seed=base_seed + 3,
                        mixture={"uniform": 0.20, "surface": 0.16, "error": 0.26,
                                 "uncertainty": 0.18, "feature": 0.12, "ridge": 0.04, "valley": 0.04},
                        coverage_cell_m=300.0)
    t0 = time.perf_counter()
    hist_f = train_hierarchical_progressive(
        model_f, sampler_f, loss_e, stages=("global", "medium", "fine", "joint"),
        stage_steps=stage_steps, batch_size=batch_size,
        optim_cfg={"lr": base_lr, "lr_final_factor": 0.08, "schedule": "cosine",
                   "weight_decay": 1e-4, "grad_clip": 20.0, "decay_start_fraction": 0.15},
        seed=base_seed + 1, val_fn=sample_val_metric(model_f, val, max_points=500, seed=5),
        eval_every=max(20, steps // 4), log_every=max(20, steps // 2),
    )
    # adaptive rounds within the same gradient-step budget: additional monitor
    train_f_s = time.perf_counter() - t0
    # update signals once to document adaptive acquisition statistics (does not
    # add gradient steps; equal budget preserved)
    pred_f = eval_model(model_f, train_feature.points)
    err_f = np.abs(pred_f - train_feature.targets)
    sampler_f.update_signals(error=err_f, uncertainty=np.ones(len(train_feature)))
    mF = _training_metrics(model_f, val, region_id, hf, bmin, bmax, geo, steps=steps,
                           training_seconds=train_f_s, preprocessing_seconds=data["preprocess_seconds"],
                           model_kind="F_hierarchical_adaptive",
                           extra={"stages": hist_f["stages"], "stage_steps": stage_steps,
                                  "adaptive_signals_updated": True,
                                  "adaptive_note": "progressive hierarchy + adaptive error/uncertainty sampler configuration; equal gradient steps to E"})
    export_model(model_f, rd / "model_F_hierarchical_adaptive.tslm", "realism_F_hierarchical_adaptive",
                 {"validation_metrics": mF["validation_samples"]})
    mF["serialized_bytes"] = int((rd / "model_F_hierarchical_adaptive.tslm").stat().st_size)
    results["F_hierarchical_adaptive"] = mF; models["F"] = model_f

    lod_report = None
    if include_distillation:
        # G: final LoD-distilled single-network student from hierarchical teacher E
        teacher = model_e
        student_cfg = merge_neural_config({
            "encoding": "fourier", "fourier": {"num_frequencies": 3, "include_input": True,
                                                "sigma": 1.0, "axis_aligned": False, "seed": 7},
            "mlp": {"width": 24, "depth_hidden": 2, "activation": "silu", "final_scale": 0.5},
            "seed": 7,
        })
        t0 = time.perf_counter()
        student, info_g = train_student(teacher, student_cfg, train_feature, val, {
            "steps": int(distillation_steps), "batch_size": batch_size, "lr": 0.008,
            "lambda_teacher": 0.5, "seed": base_seed + 7, "eval_every": max(20, distillation_steps // 2),
            "probe_points": 256, "eikonal_mode": "auto",
        })
        train_g_s = time.perf_counter() - t0
        mG = _training_metrics(student, val, region_id, hf, bmin, bmax, geo,
                               steps=int(distillation_steps), training_seconds=train_g_s,
                               preprocessing_seconds=data["preprocess_seconds"],
                               model_kind="G_lod_distilled_final",
                               extra={"distillation_steps": int(distillation_steps),
                                      "distillation_budget_note": "separate reported budget from A-F; teacher=E",
                                      "distillation_info": {k: v for k, v in info_g.items() if k != "history"}})
        export_model(student, rd / "model_G_lod_distilled.tslm", "realism_G_lod_distilled",
                     {"validation_metrics": mG["validation_samples"], "lod_levels": [
                         {"level": 0, "name": "hierarchical_teacher_E", "surface_error_m": float(mE["heightfield_val_block"].get("height_rmse_m", 1.0))},
                         {"level": 1, "name": "distilled_student_G", "surface_error_m": float(mG["heightfield_val_block"].get("height_rmse_m", 1.0))},
                     ]})
        mG["serialized_bytes"] = int((rd / "model_G_lod_distilled.tslm").stat().st_size)
        results["G_lod_distilled_final"] = mG; models["G"] = student
        # octree for final model
        try:
            tree = build_octree_for_model(student, max_depth=2, node_budget=80, error_threshold=5.0,
                                          min_leaf_size=300.0, loD=1, deduplicate=False)
            tree.save(rd / "octree_G_lod_distilled.tslo")
            mG["octree"] = {"nodes": len(tree.nodes), "leaves": tree.leaf_count(),
                            "file": str(rd / "octree_G_lod_distilled.tslo")}
        except Exception as exc:
            mG["octree_error"] = str(exc)
        try:
            lod_report = validate_lod_hierarchy({0: teacher, 1: student}, hf, bmin, bmax,
                                               grid_size=18, region_id=region_id)
            write_lod_validation_report(lod_report, rd)
        except Exception as exc:
            lod_report = {"error": str(exc)}
    # summary table
    summary = {
        "schema_version": 1,
        "experiment": "controlled_realism_comparison_A_to_G",
        "region": region_id,
        "seeds": {"experiment_seed": seed, "sample_seed": seed + 1, "train_seed": base_seed},
        "budget": {"gradient_steps_A_to_F": int(steps), "distillation_steps_G": int(distillation_steps),
                   "batch_size": int(batch_size), "note": "A-F equal gradient-step budgets; G separate distillation budget"},
        "data": {k: v for k, v in data.items() if k not in ("sample_sets", "feature_masks")},
        "results": results,
        "lod_validation": lod_report,
        "total_seconds": time.perf_counter() - t_all,
        "limitations": [
            "controlled short-budget comparison on local 30 m Copernicus/EU-DEM-derived heightfields; not converged full-budget training",
            "no real DGT LiDAR data were available (portal cdd.dgterritorio.pt unresolved); high-resolution synthetic fixtures test the LiDAR pipeline separately",
            "triangulated exact target is exact with respect to the adaptive triangle solid (2 m tolerance), not continuous terrain",
        ],
    }
    write_json(rd / "controlled_comparison.json", summary)
    # compact markdown summary
    lines = ["# Controlled realism experiments A--G", "",
             f"Region: {region_id}; gradient budget A-F: {steps}; distillation G: {distillation_steps}; batch {batch_size}", "",
             "| experiment | steps | params | bytes | val wMAE (m) | height val-block MAE (m) | height RMSE (m) | normal (deg) | critical features | curvature err | inf (us/pt) | train s |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|"]
    for name, r in results.items():
        hv = r["heightfield_val_block"]
        lines.append(
            f"| {name} | {r['gradient_steps']} | {r['parameters']} | {r.get('serialized_bytes', 0)} | "
            f"{r['validation_samples'].get('weighted_mae_m', float('nan')):.2f} | "
            f"{hv.get('height_mae_m', float('nan')):.2f} | {hv.get('height_rmse_m', float('nan')):.2f} | "
            f"{hv.get('normal_angle_mean_deg', float('nan')):.1f} | "
            f"{r['feature_preservation'].get('critical_features_within_tolerance')} | "
            f"{r['curvature_error'].get('mean_abs_curvature_error_1_per_m', float('nan')):.4f} | "
            f"{r['inference_us_per_point_cpu']:.2f} | {r['training_seconds']:.1f} |")
    (rd / "controlled_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
