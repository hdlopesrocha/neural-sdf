"""Experiment drivers: neural baseline, symbolic grammar fit, hybrid,
active learning comparison, topology/cave failure study and the full
benchmark pipeline.  Every experiment writes a resolved configuration,
history, metrics and exported models to a non-overwriting run directory."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..config import ProjectPaths, config_hash, new_run_dir, write_json
from ..datasets.cave import cave_field_data, default_cave_primitives, simulated_cave_ground_truth
from ..datasets.groundtruth import SampleSet, domain_box_for_heightfield
from ..datasets.prepare import load_region
from ..datasets.splits import get_region
from ..datasets.vector import RegionFrame, water_masks
from ..export.tslm import export_model
from ..grammar.fit import build_terrain_graph, fit_graph
from ..grammar.graph import SdfGraph
from ..logging_util import get_logger, timed
from ..lod.hierarchy import build_lod_hierarchy, build_feature_reference, evaluate_feature_preservation, _reference_topology_for_region
from ..models.hybrid import HybridModel
from ..models.neural_sdf import NeuralSdf, merge_neural_config
from ..models.symbolic import SymbolicModel
from ..topology.metrics import analyze_occupancy, components_2d, river_connectivity, topology_of_field
from ..training.active import compare_uniform_vs_adaptive
from ..training.losses import LossConfig
from ..training.metrics import eval_model, evaluate_heightfield_field, evaluate_samples, extract_surface_height
from ..training.sampler import Sampler
from ..training.trainer import Trainer, sample_val_metric
from .data import (
    DEFAULT_VAL_BOX, build_region_samples, full_region_eval_samples, get_train_val_samples,
    region_domain, small_evolution_samples,
)

log = get_logger("experiments")

CROSS_REGIONS = ["madeira_west", "madeira_east", "porto_santo", "lisbon_nw"]


def _topology_reference(region_id: str, dims=(12, 6, 12)):
    return _reference_topology_for_region(region_id, dims)


def _river_preservation(model, region_id: str, reference_hf, y_min: float, y_max: float,
                        tol_m: float = 45.0, max_cells: int = 900) -> dict[str, Any]:
    """Real-data river/water feature connectivity: rasterise the OSM river
    corridors (DERIVED context) for the region, extract the model's surface
    height at those cells, and test whether the model keeps the observed
    corridor cells (|h_model - h_ref| <= tol) connected like the reference."""
    region = get_region(region_id)
    frame = RegionFrame.from_region(region)
    geojson = ProjectPaths().cache_dir / "raw" / "vector" / (
        "madeira_water.geojson" if ("madeira" in region_id or "porto" in region_id) else "lisbon_water.geojson")
    if not geojson.exists():
        return {"available": False, "reason": "vector extract not imported"}
    wm = water_masks(geojson, frame)
    ref_rivers = wm["rivers"]
    if not ref_rivers.any():
        return {"available": True, "reference_cells": 0, "note": "no river cells in this region"}
    rows, cols = np.nonzero(ref_rivers)
    if rows.size > max_cells:
        sel = np.linspace(0, rows.size - 1, max_cells).astype(int)
        rows, cols = rows[sel], cols[sel]
    xs = (cols + 0.5) * frame.pixel
    zs = (rows + 0.5) * frame.pixel
    href = reference_hf.sample(xs, zs)
    hpred = extract_surface_height(lambda p: eval_model(model, p), xs, zs, y_min, y_max, levels=128, iters=26)
    ok = np.isfinite(href) & np.isfinite(hpred)
    kept = ok & (np.abs(hpred - href) <= tol_m)
    ref_cells = np.zeros(ref_rivers.shape, dtype=bool)
    ref_cells[rows[ok], cols[ok]] = True
    pred_cells = np.zeros(ref_rivers.shape, dtype=bool)
    pred_cells[rows[kept], cols[kept]] = True
    conn = river_connectivity(ref_cells, pred_cells, tolerance_cells=2)
    conn.update({
        "available": True, "tolerance_m": tol_m, "cells_compared": int(ok.sum()),
        "cells_preserved": int(kept.sum()),
        "height_error_mean_m": float(np.mean(np.abs(hpred[ok] - href[ok]))) if ok.any() else float("nan"),
        "note": "reference river corridor is an OSM-derived context mask (widths inferred); connectivity is evaluated on preserved corridor cells",
    })
    return conn


def full_field_evaluation(model, region_id: str, val_samples: SampleSet | None = None, *,
                          val_box=None, topology_dims=(12, 6, 12), include_river: bool = True,
                          n_columns: int = 1200, include_chamfer: bool = True,
                          ref_features=None, ref_topo=None, region_eval_samples: SampleSet | None = None) -> dict[str, Any]:
    """Comprehensive evaluation of a model on a region: sample metrics, height
    metrics on the whole region and the held-out block, topology, features."""
    hf = load_region(region_id)
    dmin, dmax = domain_box_for_heightfield(hf)
    out: dict[str, Any] = {}
    if val_samples is not None:
        out["samples_val"] = evaluate_samples(model, val_samples, max_points=2500, seed=9)
    if region_eval_samples is not None:
        out["samples_region"] = evaluate_samples(model, region_eval_samples, max_points=2500, seed=10)
    out["heightfield_val_block"] = evaluate_heightfield_field(
        model, hf, dmin, dmax, n_columns=n_columns, seed=3, include_chamfer=include_chamfer, box_local=val_box)
    out["heightfield_region"] = evaluate_heightfield_field(
        model, hf, dmin, dmax, n_columns=n_columns, seed=4, include_chamfer=include_chamfer, box_local=None)
    if ref_topo is None:
        ref_topo, _, _ = _topology_reference(region_id, topology_dims)
    topo = topology_of_field(lambda p: eval_model(model, p), dmin, dmax, topology_dims)
    topo_viol = (abs(topo["components"] - ref_topo["components"]) + abs(topo["cavities"] - ref_topo["cavities"]) +
                 abs(topo["tunnels"] - ref_topo["tunnels"]) + abs(topo["euler_characteristic"] - ref_topo["euler_characteristic"]))
    out["topology"] = {
        "model": {k: topo[k] for k in ("components", "cavities", "euler_characteristic", "tunnels", "solid_voxels")},
        "reference": {k: ref_topo[k] for k in ("components", "cavities", "euler_characteristic", "tunnels", "solid_voxels")},
        "violations": int(topo_viol), "preserved": bool(topo_viol == 0),
    }
    if ref_features is None and include_river:
        ref_features = build_feature_reference(region_id, n_columns=1200, seed=0)
    if ref_features is not None:
        out["features"] = evaluate_feature_preservation(model, ref_features, float(dmin[1]), float(dmax[1]))
    if include_river:
        out["river_connectivity"] = _river_preservation(model, region_id, hf, float(dmin[1]), float(dmax[1]))
    v = np.asarray(dmin, dtype=np.float64)
    rng = np.random.default_rng(77)
    probe = v + rng.random((512, 3)) * (np.asarray(dmax) - v)
    t0 = time.perf_counter()
    for _ in range(2):
        eval_model(model, probe)
    out["inference_us_per_point_cpu"] = (time.perf_counter() - t0) / 2.0 * 1e6 / probe.shape[0]
    return out


def cross_region_zero_shot(model, regions: list[str] | None = None) -> dict[str, Any]:
    """Evaluate a model trained on one region directly on other geographic
    regions (zero-shot).  Expected to be poor for coordinate MLPs: this is
    the memorisation baseline of the geographic-transfer benchmark."""
    out = {}
    for rid in (regions or CROSS_REGIONS):
        samples = full_region_eval_samples(rid)
        m = evaluate_samples(model, samples, max_points=2000, seed=11)
        out[rid] = {"mae_m": float(m["mae_m"]), "rmse_m": float(m["rmse_m"]),
                    "surface_mae_m": float(m.get("surface_mae_m", float("nan"))),
                    "note": "zero-shot (no training samples from this region)"}
    return out


# ---------------------------------------------------------------------------
# Baseline experiment
# ---------------------------------------------------------------------------

def run_baseline_experiment(config: dict[str, Any], run_dir: str | Path | None = None) -> dict[str, Any]:
    cfg = copy.deepcopy(config)
    seed = int(cfg.get("seed", 0))
    region = cfg.get("region", "madeira_central")
    val_box = tuple(cfg.get("val_box_local", DEFAULT_VAL_BOX))
    rd = Path(run_dir) if run_dir else new_run_dir(ProjectPaths().results_dir / cfg.get("name", "baseline"), f"seed{seed}")
    rd.mkdir(parents=True, exist_ok=True)
    if run_dir is None:
        write_json(rd / "config_resolved.json", cfg)
    t_start = time.perf_counter()
    counts = cfg.get("counts")
    val_counts = cfg.get("val_counts")
    train, val = get_train_val_samples(region, val_box=val_box, counts=counts, val_counts=val_counts,
                                       seed=int(cfg.get("sample_seed", 1)),
                                       cache_tag=cfg.get("sample_cache_tag", region))
    dmin = np.asarray(train.metadata["domain_min"], dtype=np.float64)
    dmax = np.asarray(train.metadata["domain_max"], dtype=np.float64)
    ncfg = merge_neural_config(cfg.get("neural"))
    ncfg["residual"] = {"enabled": False, "amplitude": 0.0}
    model = NeuralSdf(ncfg, dmin, dmax)
    lc = LossConfig.from_dict(cfg.get("loss", {"lambda_sdf": 1.0, "lambda_eikonal": 0.08, "lambda_normal": 0.08, "distance_scale": 100.0}))
    tr_cfg = cfg.get("training", {})
    trainer = Trainer(model, lc, {
        "lr": float(tr_cfg.get("lr", 0.01)), "lr_final_factor": float(tr_cfg.get("lr_final_factor", 0.05)),
        "schedule": tr_cfg.get("schedule", "cosine"), "weight_decay": float(tr_cfg.get("weight_decay", 1e-4)),
        "grad_clip": float(tr_cfg.get("grad_clip", 20.0)),
        "decay_start_fraction": float(tr_cfg.get("decay_start_fraction", 0.15)),
    }, seed=seed)
    sampler = Sampler(train, strategy=cfg.get("sampling", {}).get("strategy", "mixed"), seed=seed + 3,
                      mixture=cfg.get("sampling", {}).get("mixture"),
                      error_power=float(cfg.get("sampling", {}).get("error_power", 2.0)))
    steps = int(tr_cfg.get("steps", 1200))
    batch_size = int(tr_cfg.get("batch_size", 2048))
    log.info("baseline: %s train=%d val=%d params=%d steps=%d", region, len(train), len(val), model.num_parameters(), steps)
    result = trainer.train_steps(
        sampler, n_steps=steps, total_steps=steps,
        val_fn=sample_val_metric(model, val, max_points=2500, seed=5),
        eval_every=int(tr_cfg.get("eval_every", 150)),
        early_stopping_patience=tr_cfg.get("early_stopping_patience", 8),
        log_every=int(tr_cfg.get("log_every", 300)), batch_size=batch_size,
    )
    ckpt_dir = rd / "checkpoints"
    trainer.save_checkpoint(ckpt_dir / "last.npz", extra={"config_hash": config_hash(cfg)})
    trainer.restore_best()
    trainer.save_checkpoint(ckpt_dir / "best.npz", extra={"config_hash": config_hash(cfg)})
    train_seconds = time.perf_counter() - t_start
    # evaluation
    ref_topo, _, _ = _topology_reference(region, tuple(cfg.get("topology_dims", [12, 6, 12])))
    ref_features = build_feature_reference(region, n_columns=int(cfg.get("feature_columns", 1200)), seed=0,
                                           exclude_box_local=val_box, exclude_buffer_m=100.0)
    region_eval = full_region_eval_samples(region)
    ev = full_field_evaluation(model, region, val_samples=val, val_box=val_box,
                               topology_dims=tuple(cfg.get("topology_dims", [12, 6, 12])),
                               n_columns=int(cfg.get("eval_columns", 1200)), include_chamfer=bool(cfg.get("include_chamfer", True)),
                               ref_features=ref_features, ref_topo=ref_topo, region_eval_samples=region_eval)
    frozen = evaluator_freeze_metrics(ev)
    if cfg.get("cross_region", True):
        ev["cross_region_zero_shot"] = cross_region_zero_shot(model)
    # export
    model_path = rd / "model.tslm"
    export_model(model, model_path, f"{region}_neural_baseline_seed{seed}", {
        "training": {"config": cfg, "steps_run": result["steps_run"], "best_step": result["best_step"],
                     "gradient_steps": result["steps_run"], "train_seconds": train_seconds,
                     "checkpoint": "checkpoints/best.npz"},
        "validation_metrics": frozen,
        "dataset_provenance": {
            "region": region, "train_samples": len(train), "val_samples": len(val),
            "val_box_local": list(val_box), "source_id": get_region(region)["source_id"],
            "split_protocol": "spatially held-out block inside the training region for model selection; separate regions for transfer tests",
        },
        "uncertainty": {"type": "empirical", "value": None, "guaranteed_error_bound": False,
                        "note": "no empirical uncertainty estimate stored"},
    })
    summary = {
        "experiment": "baseline_neural_sdf", "region": region, "seed": seed,
        "run_dir": str(rd), "config": cfg, "config_hash": config_hash(cfg),
        "model_path": str(model_path), "checkpoint_best": str(ckpt_dir / "best.npz"),
        "num_parameters": int(model.num_parameters()),
        "lipschitz_analytic_bound": float(model.analytic_lipschitz_bound()),
        "train_result": {k: v for k, v in result.items()},
        "train_seconds": train_seconds,
        "best_val_weighted_mae_m": result["best_metric"], "best_step": result["best_step"],
        "evaluation": ev, "validation_metrics": frozen,
        "seconds": time.perf_counter() - t_start,
        "deterministic": {"seed": seed, "config_hash": config_hash(cfg),
                          "train_samples": len(train), "val_samples": len(val)},
    }
    write_json(rd / "metrics.json", summary)
    write_json(rd / "history.json", trainer.history)
    log.info("baseline done: best val wmae %.2f m @ step %d, height_mae(val block)=%.2f m, total %.1fs",
             result["best_metric"], result["best_step"], ev["heightfield_val_block"].get("height_mae_m", float("nan")),
             summary["seconds"])
    return summary


def evaluator_freeze_metrics(ev: dict[str, Any]) -> dict[str, Any]:
    """Compact scalar validation metrics stored in the TSLM manifest."""
    sv = ev.get("samples_val", {})
    hv = ev.get("heightfield_val_block", {})
    hr = ev.get("heightfield_region", {})
    out = {
        "val_weighted_mae_m": sv.get("weighted_mae_m"),
        "val_surface_mae_m": sv.get("surface_mae_m"),
        "val_normal_angle_mean_deg": sv.get("normal_angle_mean_deg"),
        "val_eikonal_residual_mean": sv.get("eikonal_residual_mean"),
        "height_mae_val_block_m": hv.get("height_mae_m"),
        "height_rmse_val_block_m": hv.get("height_rmse_m"),
        "height_mae_region_m": hr.get("height_mae_m"),
        "height_rmse_region_m": hr.get("height_rmse_m"),
        "topology_violations": ev.get("topology", {}).get("violations"),
    }
    return {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in out.items() if v is not None}


# ---------------------------------------------------------------------------
# Symbolic grammar experiment
# ---------------------------------------------------------------------------

def run_grammar_experiment(config: dict[str, Any], run_dir: str | Path | None = None) -> dict[str, Any]:
    cfg = copy.deepcopy(config)
    region = cfg.get("region", "madeira_central")
    val_box = tuple(cfg.get("val_box_local", DEFAULT_VAL_BOX))
    seed = int(cfg.get("seed", 0))
    rd = Path(run_dir) if run_dir else new_run_dir(ProjectPaths().results_dir / cfg.get("name", "grammar"), "fit")
    rd.mkdir(parents=True, exist_ok=True)
    if run_dir is None:
        write_json(rd / "config_resolved.json", cfg)
    t_start = time.perf_counter()
    counts = cfg.get("counts")
    val_counts = cfg.get("val_counts")
    train, val = get_train_val_samples(region, val_box=val_box, counts=counts, val_counts=val_counts,
                                       seed=int(cfg.get("sample_seed", 1)),
                                       cache_tag=cfg.get("sample_cache_tag", region))
    hf = load_region(region)
    dmin = np.asarray(train.metadata["domain_min"], dtype=np.float64)
    dmax = np.asarray(train.metadata["domain_max"], dtype=np.float64)
    builder_cfg = cfg.get("builder", {})
    graph = build_terrain_graph(hf, dmin, dmax, builder_cfg)
    log.info("grammar: initial graph nodes=%d params=%d", len(graph.nodes), graph.complexity()["parameters"])
    fit_cfg = {
        "steps": int(cfg.get("fit_steps", 260)),
        "lr": float(cfg.get("fit_lr", 0.06)),
        "lr_final_factor": float(cfg.get("lr_final_factor", 0.05)),
        "max_points": int(cfg.get("fit_points", 5000)),
        "eval_every": int(cfg.get("eval_every", 65)),
        "grad_clip": 10.0, "seed": seed,
    }
    res = fit_graph(graph, train, val, fit_cfg)
    fitted = res["graph"]
    model = SymbolicModel(fitted, dmin, dmax)
    ref_topo, _, _ = _topology_reference(region, tuple(cfg.get("topology_dims", [12, 6, 12])))
    ref_features = build_feature_reference(region, n_columns=int(cfg.get("feature_columns", 1200)), seed=0,
                                           exclude_box_local=val_box, exclude_buffer_m=100.0)
    region_eval = full_region_eval_samples(region)
    ev = full_field_evaluation(model, region, val_samples=val, val_box=val_box,
                               topology_dims=tuple(cfg.get("topology_dims", [12, 6, 12])),
                               n_columns=int(cfg.get("eval_columns", 1200)), include_chamfer=bool(cfg.get("include_chamfer", True)),
                               ref_features=ref_features, ref_topo=ref_topo, region_eval_samples=region_eval)
    frozen = evaluator_freeze_metrics(ev)
    graph_path = rd / "graph_initial.json"
    graph.save(graph_path)
    fitted_path = rd / "graph_fitted.json"
    fitted.save(fitted_path)
    model_path = rd / "symbolic.tslm"
    export_model(model, model_path, f"{region}_symbolic_graph", {
        "training": {"config": cfg, "fit_result": {k: v for k, v in res.items() if k not in ("graph", "history", "initial_params", "fitted_params")},
                     "gradient_steps": res["steps"], "optimizer": "adam"},
        "validation_metrics": frozen,
        "dataset_provenance": {"region": region, "val_box_local": list(val_box), "source_id": get_region(region)["source_id"]},
    })
    summary = {
        "experiment": "symbolic_grammar_fit", "region": region, "run_dir": str(rd), "config": cfg,
        "config_hash": config_hash(cfg), "model_path": str(model_path),
        "graph_path": str(fitted_path), "structure_hash": fitted.structure_hash(),
        "complexity": fitted.complexity(), "lipschitz": model.lipschitz_bound(),
        "initial_val_weighted_mae_m": None, "fit": {
            "steps": res["steps"], "best_val_weighted_mae_m": res["best_val_weighted_mae_m"],
            "best_step": res["best_step"], "seconds": res["seconds"],
        },
        "evaluation": ev, "validation_metrics": frozen, "seconds": time.perf_counter() - t_start,
    }
    write_json(rd / "metrics.json", summary)
    log.info("grammar fit done: val wmae %.2f m (train-point fit), height_mae(val block)=%.2f m, nodes=%d params=%d",
             res["best_val_weighted_mae_m"], ev["heightfield_val_block"].get("height_mae_m", float("nan")),
             fitted.complexity()["nodes"], fitted.complexity()["parameters"])
    return summary


# ---------------------------------------------------------------------------
# Hybrid experiment
# ---------------------------------------------------------------------------

def run_hybrid_experiment(config: dict[str, Any], run_dir: str | Path | None = None,
                          grammar_summary: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = copy.deepcopy(config)
    region = cfg.get("region", "madeira_central")
    val_box = tuple(cfg.get("val_box_local", DEFAULT_VAL_BOX))
    seed = int(cfg.get("seed", 0))
    rd = Path(run_dir) if run_dir else new_run_dir(ProjectPaths().results_dir / cfg.get("name", "hybrid"), "train")
    rd.mkdir(parents=True, exist_ok=True)
    if run_dir is None:
        write_json(rd / "config_resolved.json", cfg)
    t_start = time.perf_counter()
    counts = cfg.get("counts")
    val_counts = cfg.get("val_counts")
    train, val = get_train_val_samples(region, val_box=val_box, counts=counts, val_counts=val_counts,
                                       seed=int(cfg.get("sample_seed", 1)),
                                       cache_tag=cfg.get("sample_cache_tag", region))
    dmin = np.asarray(train.metadata["domain_min"], dtype=np.float64)
    dmax = np.asarray(train.metadata["domain_max"], dtype=np.float64)
    graph_path = cfg.get("graph_path")
    if not graph_path and grammar_summary is not None:
        graph_path = grammar_summary.get("graph_path")
    if graph_path and Path(graph_path).exists():
        fitted = SdfGraph.load(graph_path)
        graph_source = str(graph_path)
    else:
        hf = load_region(region)
        g = build_terrain_graph(hf, dmin, dmax, cfg.get("builder", {}))
        fres = fit_graph(g, train, val, {"steps": int(cfg.get("base_fit_steps", 160)),
                                         "max_points": int(cfg.get("base_fit_points", 4000)),
                                         "eval_every": 80, "seed": seed})
        fitted = fres["graph"]
        fitted.save(rd / "base_graph_fitted.json")
        graph_source = str(rd / "base_graph_fitted.json")
    base = SymbolicModel(fitted, dmin, dmax)
    amp = float(cfg.get("residual_amplitude_m", 25.0))
    ncfg = merge_neural_config(cfg.get("neural"))
    ncfg["residual"] = {"enabled": True, "amplitude": amp}
    residual = NeuralSdf(ncfg, dmin, dmax)
    model = HybridModel(base, residual)
    lc = LossConfig.from_dict(cfg.get("loss", {"lambda_sdf": 1.0, "lambda_eikonal": 0.1, "lambda_normal": 0.08,
                                               "lambda_residual_amp": 0.02, "distance_scale": 100.0}))
    tr_cfg = cfg.get("training", {})
    trainer = Trainer(model, lc, {
        "lr": float(tr_cfg.get("lr", 0.008)), "lr_final_factor": float(tr_cfg.get("lr_final_factor", 0.05)),
        "schedule": "cosine", "weight_decay": float(tr_cfg.get("weight_decay", 1e-4)),
        "grad_clip": float(tr_cfg.get("grad_clip", 20.0)),
        "decay_start_fraction": float(tr_cfg.get("decay_start_fraction", 0.15)),
    }, seed=seed)
    sampler = Sampler(train, strategy=cfg.get("sampling", {}).get("strategy", "mixed"), seed=seed + 3,
                      mixture=cfg.get("sampling", {}).get("mixture"),
                      error_power=float(cfg.get("sampling", {}).get("error_power", 2.0)))
    steps = int(tr_cfg.get("steps", 700))
    result = trainer.train_steps(
        sampler, n_steps=steps, total_steps=steps,
        val_fn=sample_val_metric(model, val, max_points=2500, seed=5),
        eval_every=int(tr_cfg.get("eval_every", 120)),
        early_stopping_patience=tr_cfg.get("early_stopping_patience", 8),
        log_every=int(tr_cfg.get("log_every", 250)), batch_size=int(tr_cfg.get("batch_size", 1024)),
    )
    ckpt_dir = rd / "checkpoints"
    trainer.save_checkpoint(ckpt_dir / "last.npz")
    trainer.restore_best()
    trainer.save_checkpoint(ckpt_dir / "best.npz")
    train_seconds = time.perf_counter() - t_start
    ref_topo, _, _ = _topology_reference(region, tuple(cfg.get("topology_dims", [12, 6, 12])))
    ref_features = build_feature_reference(region, n_columns=int(cfg.get("feature_columns", 1200)), seed=0,
                                           exclude_box_local=val_box, exclude_buffer_m=100.0)
    region_eval = full_region_eval_samples(region)
    ev = full_field_evaluation(model, region, val_samples=val, val_box=val_box,
                               topology_dims=tuple(cfg.get("topology_dims", [12, 6, 12])),
                               n_columns=int(cfg.get("eval_columns", 1200)), include_chamfer=bool(cfg.get("include_chamfer", True)),
                               ref_features=ref_features, ref_topo=ref_topo, region_eval_samples=region_eval)
    frozen = evaluator_freeze_metrics(ev)
    model_path = rd / "hybrid.tslm"
    export_model(model, model_path, f"{region}_hybrid_seed{seed}", {
        "training": {"config": cfg, "graph_source": graph_source, "steps_run": result["steps_run"],
                     "best_step": result["best_step"], "train_seconds": train_seconds},
        "validation_metrics": frozen,
        "dataset_provenance": {"region": region, "val_box_local": list(val_box), "source_id": get_region(region)["source_id"]},
    })
    summary = {
        "experiment": "hybrid_symbolic_plus_bounded_residual", "region": region, "seed": seed,
        "run_dir": str(rd), "config": cfg, "config_hash": config_hash(cfg),
        "model_path": str(model_path), "graph_source": graph_source,
        "residual_amplitude_m": amp,
        "base_complexity": fitted.complexity(),
        "neural_parameters": int(residual.num_parameters()),
        "total_parameters": int(model.num_parameters()),
        "lipschitz_bound": float(model.analytic_lipschitz_bound()),
        "train_result": {k: v for k, v in result.items()},
        "train_seconds": train_seconds,
        "best_val_weighted_mae_m": result["best_metric"], "best_step": result["best_step"],
        "evaluation": ev, "validation_metrics": frozen, "seconds": time.perf_counter() - t_start,
    }
    write_json(rd / "metrics.json", summary)
    write_json(rd / "history.json", trainer.history)
    log.info("hybrid done: best val wmae %.2f m, height_mae(val block)=%.2f m",
             result["best_metric"], ev["heightfield_val_block"].get("height_mae_m", float("nan")))
    return summary


# ---------------------------------------------------------------------------
# Active learning experiment
# ---------------------------------------------------------------------------

def run_active_learning_experiment(config: dict[str, Any], run_dir: str | Path | None = None) -> dict[str, Any]:
    cfg = copy.deepcopy(config)
    region = cfg.get("region", "madeira_central")
    val_box = tuple(cfg.get("val_box_local", DEFAULT_VAL_BOX))
    rd = Path(run_dir) if run_dir else new_run_dir(ProjectPaths().results_dir / cfg.get("name", "active_learning"), "cmp")
    rd.mkdir(parents=True, exist_ok=True)
    if run_dir is None:
        write_json(rd / "config_resolved.json", cfg)
    counts = cfg.get("counts", {"surface": 4200, "near": 2200, "interior": 800, "exterior": 800, "uniform": 700})
    val_counts = cfg.get("val_counts", {"surface": 700, "near": 400, "interior": 200, "exterior": 200, "uniform": 150})
    train, val = get_train_val_samples(region, val_box=val_box, counts=counts, val_counts=val_counts,
                                       seed=int(cfg.get("sample_seed", 21)), cache_tag=cfg.get("sample_cache_tag", region + "_active"))
    res = compare_uniform_vs_adaptive(train, val, cfg.get("comparison", {}), run_dir=rd)
    res.update({"experiment": "active_learning_comparison", "region": region, "run_dir": str(rd), "config": cfg})
    write_json(rd / "metrics.json", res)
    log.info("active learning: uniform final %.2f m vs adaptive final %.2f m (improvement %.2f%%)",
             res["uniform"]["final_val_weighted_mae_m"], res["adaptive"]["final_val_weighted_mae_m"],
             100 * res["final_improvement_fraction"])
    return res


# ---------------------------------------------------------------------------
# Topology / cave failure experiment (explicitly SIMULATED cave geometry)
# ---------------------------------------------------------------------------

def run_cave_topology_experiment(config: dict[str, Any], run_dir: str | Path | None = None) -> dict[str, Any]:
    """Volumetric (simulated) cave reconstruction with a full model and a
    capacity/step-limited compressed model.  The benchmark compares geometric
    error with voxel topology (components, cavities, tunnels) to detect
    topological failure that geometric error alone does not reveal."""
    cfg = copy.deepcopy(config)
    rd = Path(run_dir) if run_dir else new_run_dir(ProjectPaths().results_dir / cfg.get("name", "topology_cave"), "cave")
    rd.mkdir(parents=True, exist_ok=True)
    if run_dir is None:
        write_json(rd / "config_resolved.json", cfg)
    t0 = time.perf_counter()
    samples, field = simulated_cave_ground_truth(seed=int(cfg.get("sample_seed", 3)),
                                                 n_surface=int(cfg.get("n_surface", 3500)),
                                                 n_near=int(cfg.get("n_near", 2000)),
                                                 n_uniform=int(cfg.get("n_uniform", 1200)),
                                                 n_interior=int(cfg.get("n_interior", 800)),
                                                 n_exterior=int(cfg.get("n_exterior", 800)))
    dmin = np.asarray(samples.metadata["domain_min"], dtype=np.float64)
    dmax = np.asarray(samples.metadata["domain_max"], dtype=np.float64)
    dims_eval = tuple(int(v) for v in cfg.get("topology_dims", [48, 24, 40]))
    # reference occupancy on the evaluation grid from the analytic field
    grid_occ = occupancy_from_analytic_cave(field, dmin, dmax, dims_eval)
    ref_topo = analyze_occupancy(grid_occ)
    split = samples.split
    train_mask = split == "train"
    # internal validation block in the cave domain (x > 6.5 m) as a spatial holdout
    pts = samples.points
    val_mask = train_mask & (pts[:, 0] > float(cfg.get("val_split_x", 16.5)))
    tr_mask = train_mask & ~val_mask
    train = samples.subset(tr_mask)
    val = samples.subset(val_mask)
    variants_cfg = cfg.get("variants", [
        {"name": "full", "neural": {"fourier": {"num_frequencies": 5}, "mlp": {"width": 64, "depth_hidden": 3, "activation": "silu"}}, "steps": 900, "lr": 0.008, "batch_size": 1024},
        {"name": "compressed", "neural": {"fourier": {"num_frequencies": 2}, "mlp": {"width": 16, "depth_hidden": 1, "activation": "silu"}}, "steps": 260, "lr": 0.006, "batch_size": 512},
    ])
    results: dict[str, Any] = {}
    for vi, vc in enumerate(variants_cfg):
        name = vc["name"]
        ncfg = merge_neural_config(vc["neural"])
        ncfg["residual"] = {"enabled": False, "amplitude": 0.0}
        ncfg["seed"] = int(vc.get("seed", 100 + vi))
        model = NeuralSdf(ncfg, dmin, dmax)
        lc = LossConfig(lambda_sdf=1.0, lambda_eikonal=float(vc.get("lambda_eikonal", 0.06)),
                        lambda_normal=float(vc.get("lambda_normal", 0.04)), distance_scale=10.0)
        tr = Trainer(model, lc, {"lr": float(vc.get("lr", 0.008)), "lr_final_factor": 0.05,
                                 "schedule": "cosine", "grad_clip": 5.0, "decay_start_fraction": 0.15}, seed=int(vc.get("seed", vi)))
        sampler = Sampler(train, strategy="mixed", seed=41 + vi,
                          mixture={"uniform": 0.4, "surface": 0.3, "error": 0.15, "uncertainty": 0.1, "feature": 0.05})
        log.info("cave variant '%s': %d params", name, model.num_parameters())
        res = tr.train_steps(sampler, n_steps=int(vc.get("steps", 600)), total_steps=int(vc.get("steps", 600)),
                             val_fn=sample_val_metric(model, val, max_points=1200, seed=5),
                             eval_every=max(50, int(vc.get("steps", 600)) // 5), batch_size=int(vc.get("batch_size", 1024)),
                             log_every=200)
        tr.restore_best()
        sm = evaluate_samples(model, val, max_points=2500, seed=5)
        topo = topology_of_field(lambda p: eval_model(model, p), dmin, dmax, dims_eval)
        # thin-passage closure indicator: occupancy at probe points along the thin tunnel axis
        probes = np.stack([np.full(24, 6.0), np.full(24, 5.0), np.linspace(1.6, 5.2, 24)], axis=1)  # thin passage (z 1.6..5.2)
        probe_d = eval_model(model, probes)
        thin_open_fraction = float(np.mean(probe_d < 0.0))
        # reference on same probes: all inside the thin passage except near ends
        probe_ref = np.array([-0.3, -0.1, 0.0, 0.0])  # conservative: report model only vs analytic check below
        d_true = np.asarray(cave_analytic(probes))
        thin_ref_fraction = float(np.mean(d_true < 0.0))
        entry = {
            "name": name, "neural": ncfg, "num_parameters": int(model.num_parameters()),
            "steps": int(vc.get("steps", 600)), "best_step": res["best_step"],
            "sample_mae_m": float(sm["mae_m"]), "sample_rmse_m": float(sm["rmse_m"]),
            "surface_mae_m": float(sm.get("surface_mae_m", float("nan"))),
            "val_weighted_mae_m": float(sm.get("weighted_mae_m", sm["mae_m"])),
            "topology": {k: topo[k] for k in ("components", "cavities", "euler_characteristic", "tunnels", "solid_voxels")},
            "topology_violations": {
                "components_delta": int(topo["components"] - ref_topo["components"]),
                "cavities_delta": int(topo["cavities"] - ref_topo["cavities"]),
                "tunnels_delta": int(topo["tunnels"] - ref_topo["tunnels"]),
                "euler_delta": int(topo["euler_characteristic"] - ref_topo["euler_characteristic"]),
            },
            "topology_preserved": bool(topo["components"] == ref_topo["components"] and topo["cavities"] == ref_topo["cavities"] and topo["tunnels"] == ref_topo["tunnels"]),
            "thin_passage_open_fraction_model": thin_open_fraction,
            "thin_passage_open_fraction_reference": thin_ref_fraction,
            "thin_passage_preserved": bool(thin_open_fraction >= 0.9 * max(thin_ref_fraction, 1e-9)),
            "grad_norm_mean": float(sm.get("grad_norm_mean", float("nan"))),
        }
        rd_model = rd / f"cave_{name}.tslm"
        export_model(model, rd_model, f"simulated_cave_{name}", {
            "training": {"config": vc, "provenance": "simulated"},
            "validation_metrics": {"sample_mae_m": entry["sample_mae_m"], "topology_violations": entry["topology_violations"]},
            "dataset_provenance": {"source": "simulated_cave", "provenance": "simulated",
                                   "note": "SIMULATED cave geometry; not measured data"},
        })
        entry["model_path"] = str(rd_model)
        results[name] = entry
    # detect a meaningful topological failure: a variant that loses topology while
    # its geometric error stays within a factor of the full model's error.
    full = results.get("full")
    failure = None
    for name, r in results.items():
        if name == "full" or full is None:
            continue
        if (not r["topology_preserved"] or not r["thin_passage_preserved"]) and r["sample_mae_m"] <= 4.0 * max(full["sample_mae_m"], 1e-6):
            failure = {"variant": name, "geometric_mae_m": r["sample_mae_m"], "full_mae_m": full["sample_mae_m"],
                       "ratio": r["sample_mae_m"] / max(full["sample_mae_m"], 1e-9),
                       "topology_violations": r["topology_violations"],
                       "thin_passage_open_model": r["thin_passage_open_fraction_model"],
                       "thin_passage_open_reference": r["thin_passage_open_fraction_reference"]}
    summary = {
        "experiment": "topology_cave_simulated", "run_dir": str(rd), "config": cfg,
        "provenance": "simulated",
        "note": "SIMULATED cave volume from an analytic union of capsules/ellipsoids; no measured cave data is present locally. Results cannot be claimed for real caves.",
        "domain_min": dmin.tolist(), "domain_max": dmax.tolist(), "voxel_dims": list(dims_eval),
        "reference_topology": {k: ref_topo[k] for k in ("components", "cavities", "euler_characteristic", "tunnels", "solid_voxels")},
        "variants": results,
        "topological_failure_detected": failure is not None,
        "topological_failure": failure,
        "seconds": time.perf_counter() - t0,
    }
    write_json(rd / "metrics.json", summary)
    if failure:
        log.info("cave topology: detected failure for '%s' (mae=%.3f m vs full %.3f m, tunnels %s vs ref %s)",
                 failure["variant"], failure["geometric_mae_m"], failure["full_mae_m"],
                 results[failure["variant"]]["topology"]["tunnels"], ref_topo["tunnels"])
    return summary


def occupancy_from_analytic_cave(field: dict[str, Any], dmin, dmax, dims) -> np.ndarray:
    """True reference occupancy (occupied = cave void, D<0) on the evaluation
    grid sampled from the analytic simulated cave field sdf via trilinear
    interpolation of the stored voxel field."""
    from ..datasets.groundtruth import sample_voxel_field
    nx, ny, nz = (int(v) for v in dims)
    xs = dmin[0] + (np.arange(nx) + 0.5) * (dmax[0] - dmin[0]) / nx
    ys = dmin[1] + (np.arange(ny) + 0.5) * (dmax[1] - dmin[1]) / ny
    zs = dmin[2] + (np.arange(nz) + 0.5) * (dmax[2] - dmin[2]) / nz
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    d = sample_voxel_field(field, pts).reshape(nx, ny, nz)
    return d < 0.0


def cave_analytic(pts: np.ndarray) -> np.ndarray:
    from ..datasets.cave import cave_sdf
    return cave_sdf(pts)


def load_checkpoint_params(path: str | Path) -> dict[str, np.ndarray]:
    d = np.load(Path(path), allow_pickle=False)
    return {k[2:]: d[k] for k in d.files if k.startswith("p:")}


def load_model_from_run(run_dir: str | Path):
    """Reconstruct the trained Python model from an experiment run directory
    (used for LoD distillation, studio comparisons and re-evaluation)."""
    rd = Path(run_dir)
    metrics = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
    exp = metrics.get("experiment", "")
    region = metrics.get("region", "madeira_central")
    dmin, dmax = region_domain(region)
    cfg = metrics.get("config", {})
    if exp == "baseline_neural_sdf":
        ncfg = merge_neural_config(cfg.get("neural"))
        ncfg["residual"] = {"enabled": False, "amplitude": 0.0}
        model = NeuralSdf(ncfg, dmin, dmax)
        ckpt = rd / "checkpoints" / "best.npz"
        model.load_param_state(load_checkpoint_params(ckpt))
        return model, metrics
    if exp == "symbolic_grammar_fit":
        graph = SdfGraph.load(metrics["graph_path"])
        return SymbolicModel(graph, dmin, dmax), metrics
    if exp == "hybrid_symbolic_plus_bounded_residual":
        graph_path = metrics.get("graph_source")
        if not graph_path or not Path(graph_path).exists():
            graph_path = rd / "base_graph_fitted.json"
        graph = SdfGraph.load(graph_path)
        base = SymbolicModel(graph, dmin, dmax)
        ncfg = merge_neural_config(cfg.get("neural"))
        ncfg["residual"] = {"enabled": True, "amplitude": float(metrics.get("residual_amplitude_m", cfg.get("residual_amplitude_m", 25.0)))}
        residual = NeuralSdf(ncfg, dmin, dmax)
        residual.load_param_state(load_checkpoint_params(rd / "checkpoints" / "best.npz"))
        return HybridModel(base, residual), metrics
    raise ValueError(f"cannot reconstruct model for experiment '{exp}' from {rd}")


def run_discovery_stage(rd: str | Path, cfg: dict[str, Any], grammar_summary: dict[str, Any] | None,
                        evolution_summary: dict[str, Any] | None,
                        grammar_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Mine recurring SDF subgraphs across the fitted grammar graph(s) and the
    evolution archive.  To give the miner a realistic cross-region population,
    a second terrain graph with the same builder structure is fitted on the
    geographical validation region (madeira_west) when enabled."""
    from ..grammar.discovery import discover_macros
    from ..grammar.fit import build_terrain_graph, fit_graph
    from ..grammar.graph import SdfGraph
    from ..grammar.library import MacroLibrary
    rd = Path(rd)
    gcfg = cfg.get("grammar", {})
    t = time.perf_counter()
    graphs: list[SdfGraph] = []
    sources: list[str] = []
    if grammar_summary is not None:
        graphs.append(SdfGraph.load(grammar_summary["graph_path"]))
        sources.append("grammar:madeira_central")
    extra_meta: dict[str, Any] = {}
    if cfg.get("cross_region_source", True):
        try:
            w_region = cfg.get("source_region", "madeira_west")
            val_box = tuple(gcfg.get("val_box_local", DEFAULT_VAL_BOX))
            train_w, val_w = get_train_val_samples(
                w_region, val_box=val_box, counts=gcfg.get("counts"), val_counts=gcfg.get("val_counts"),
                seed=int(gcfg.get("sample_seed", 1)), cache_tag=f"{w_region}_grammar")
            hf_w = load_region(w_region)
            dmin_w, dmax_w = domain_box_for_heightfield(hf_w)
            g_w = build_terrain_graph(hf_w, dmin_w, dmax_w, gcfg.get("builder", {}))
            res_w = fit_graph(g_w, train_w, val_w, {
                "steps": int(cfg.get("cross_fit_steps", 140)), "max_points": int(cfg.get("cross_fit_points", 3500)),
                "eval_every": 70, "seed": 0,
            })
            g_w_fit = res_w["graph"]
            g_w_fit.save(rd / "library" / "graph_madeira_west_fitted.json")
            graphs.append(g_w_fit)
            sources.append(f"grammar:{w_region}")
            extra_meta["cross_region_fit"] = {
                "region": w_region, "val_weighted_mae_m": res_w["best_val_weighted_mae_m"],
                "nodes": g_w_fit.complexity()["nodes"], "parameters": g_w_fit.complexity()["parameters"],
            }
        except Exception as exc:  # non-fatal
            extra_meta["cross_region_fit_error"] = str(exc)
    if evolution_summary is not None:
        for e in evolution_summary.get("archive", {}).get("entries", [])[:6]:
            gd = (e.get("genome") or {}).get("graph")
            if gd:
                try:
                    graphs.append(SdfGraph.from_dict(gd))
                    sources.append(f"evolution:{e['id']}")
                except Exception:
                    pass
    lib = MacroLibrary()
    disc = {"accepted": [], "rejected": [], "nodes_before": 0, "nodes_after": 0, "parameters_before": 0, "parameters_after": 0}
    if len(graphs) >= 2:
        dmin, dmax = region_domain(gcfg.get("region", "madeira_central"))
        disc = discover_macros(graphs, lib, cfg.get("discovery", {}), dmin, dmax, base_id="benchmark")
    lib_dir = rd / "library"
    lib_dir.mkdir(parents=True, exist_ok=True)
    lib.save(lib_dir / "primitive_library.json")
    report = {
        "sources": sources,
        "accepted": disc["accepted"], "rejected": disc["rejected"],
        "nodes_before": disc["nodes_before"], "nodes_after": disc["nodes_after"],
        "parameters_before": disc["parameters_before"], "parameters_after": disc["parameters_after"],
        "graphs_considered": len(graphs),
        "seconds": time.perf_counter() - t, **extra_meta,
    }
    write_json(lib_dir / "discovery_report.json", report)
    return report
