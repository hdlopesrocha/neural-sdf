#!/usr/bin/env python3
"""Run the reproducible Earth System Benchmark and write JSON/Markdown artifacts.

Sections: real-data reconstruction/runtime summary (existing controlled A-G
benchmark), multimodal/provenance, Natural Process Learning, conditioned and
multi-task synthetic comparison, temporal 4D snapshots, spectral/naturalness,
conditional VAE generation, natural feature discovery, causal interventions,
layered subsurface/water semantics and few-shot cross-region transfer.

Only locally present real data are used as measured data.  Catalogue-only
products, synthetic bathymetry priors, NPL evolution and generated landscapes
are always explicitly labelled.  No benchmark number is fabricated.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import traceback
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from terrain_learning.config import ProjectPaths, load_config, write_json  # noqa: E402
from terrain_learning.datasets.raster import Heightfield  # noqa: E402
from terrain_learning.models.neural_sdf import NeuralSdf, merge_neural_config  # noqa: E402
from terrain_learning.models.hierarchical import HierarchicalNeuralSdf  # noqa: E402
from terrain_learning.models.neural_sdf import merge_neural_config  # noqa: E402
from terrain_learning.models.neural_sdf import _act_np  # noqa: E402
from terrain_learning.models.symbolic import SymbolicModel  # noqa: E402

REAL_DATA = (ProjectPaths().cache_dir / "processed" / "madeira_central.tslh").exists()
PROCESSED = ProjectPaths().cache_dir / "processed"


def _load_region(rid: str) -> Heightfield:
    return Heightfield.load(PROCESSED / f"{rid}.tslh")


def _synthetic_initial(size: int, px: float, *, seed: int = 0, name: str = "synthetic_initial") -> Heightfield:
    xs = (np.arange(size) + 0.5) * px
    zs = (np.arange(size) + 0.5) * px
    X, Z = np.meshgrid(xs, zs)
    rng = np.random.default_rng(seed)
    cx = 0.5 * size * px
    H = 24.0 + 0.015 * (X - cx) + 3.5 * np.sin(2 * np.pi * X / (size * px)) + \
        2.0 * np.cos(4 * np.pi * Z / (size * px)) + \
        9.0 * np.exp(-((X - 0.38 * size * px) ** 2 + (Z - 0.45 * size * px) ** 2) / (2 * (0.16 * size * px) ** 2)) + \
        0.05 * rng.normal(size=(size, size))
    return Heightfield(size, size, 0.0, size * px, px, 3763, H.astype(np.float32), {
        "source_id": f"{name}_size{size}_seed{seed}", "provenance": "synthetic",
        "synthetic": True, "vertical_reference": "relative_simulation_datum",
        "licence": "project-generated synthetic data", "data_type": "synthetic_simulation_input"})


def _teacher_sample_set(points: np.ndarray, values: np.ndarray, bmin, bmax, *,
                        region: str = "distillation_snapshot") -> Any:
    from terrain_learning.datasets.groundtruth import SampleSet
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    vals = np.asarray(values, dtype=np.float64).reshape(-1)
    n = len(pts)
    return SampleSet(
        points=pts, targets=vals, target_type=np.full(n, "approx_heightfield"),
        confidence=np.ones(n, np.float32), provenance=np.full(n, "simulated"),
        region=np.full(n, region), split=np.full(n, "train"),
        eikonal_weight=np.zeros(n, np.float32), normal_weight=np.zeros(n, np.float32),
        normals=np.zeros((n, 3), np.float32),
        metadata={"domain_min": [float(v) for v in bmin], "domain_max": [float(v) for v in bmax],
                  "provenance": "simulated teacher-generated distillation samples",
                  "synthetic": True, "ground_truth_type": "teacher_snapshot_distillation"})


def _deployment_distillation_report(student, teacher_eval, points: np.ndarray, bmin, bmax,
                                    out_path: Path, label: str, *, student_info: dict[str, Any],
                                    native_points: int = 1024) -> dict[str, Any]:
    """Export a compact distilled student to TSLM and validate Python/native parity."""
    from terrain_learning.export.tslm import export_model, eval_tslm, read_tslm_raw
    from terrain_learning.evaluation.objectives import measure_gpu_inference_cost
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_model(student, out_path, f"distilled_{label}", extra={
        "distillation": {k: v for k, v in student_info.items() if k in ("teacher_kind", "distilled_time", "fixed_condition_distillation", "note")}})
    manifest, blocks = read_tslm_raw(out_path, verify=True)
    tslm_vals = eval_tslm(manifest, pts, blocks).astype(np.float64)
    student_vals = np.asarray(student.eval_numpy(pts), dtype=np.float64).reshape(-1)
    teacher_vals = np.asarray(teacher_eval, dtype=np.float64).reshape(-1)
    py_diff_vs_student = np.abs(tslm_vals - student_vals)
    student_err = np.abs(student_vals - teacher_vals)
    rec: dict[str, Any] = {
        "model_path": str(out_path), "serialized_bytes": int(out_path.stat().st_size),
        "kind": manifest.get("kind"), "student_parameters": int(student.num_parameters()),
        "probe_points": int(len(pts)),
        "student_vs_teacher_mean_abs_m": float(student_err.mean()),
        "student_vs_teacher_max_abs_m": float(student_err.max()),
        "tslm_python_vs_student_mean_abs_m": float(py_diff_vs_student.mean()),
        "tslm_python_vs_student_max_abs_m": float(py_diff_vs_student.max()),
        "student_support": {"python_autodiff": True, "native_cpp": True, "vulkan": True,
                            "note": "distilled fixed-snapshot NeuralSdf exported as neural_mlp TSLM; full conditioned/temporal graph is not natively evaluated"},
    }
    try:
        # one warm-up process to bring the integrated GPU out of idle/clock ramp,
        # then record the benchmark with the configured repeats.
        try:
            measure_gpu_inference_cost(out_path, points=int(native_points), repeats=1)
        except Exception:
            pass
        rec["native_benchmark"] = measure_gpu_inference_cost(out_path, points=int(native_points), repeats=3)
    except Exception as exc:
        rec["native_benchmark"] = {"error": str(exc)}
    return rec


def _section_reconstruction_and_runtime(cfg: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"available": False, "note": "controlled real-data comparison artifact not found"}
    src = ROOT / cfg["reconstruction_source"]
    if src.exists():
        d = json.loads(src.read_text())
        rows = {}
        for name, v in d.get("results", {}).items():
            vm = v.get("validation_samples", {}); hm = v.get("heightfield_val_block", {})
            feat = v.get("feature_preservation", {}) or {}
            rows[name] = {
                "gradient_steps": v.get("gradient_steps", v.get("steps")),
                "num_parameters": v.get("num_parameters"),
                "serialized_bytes": v.get("serialized_bytes"),
                "training_seconds": v.get("train_seconds", v.get("seconds")),
                "inference_us_per_point": v.get("inference_us_per_point", v.get("inference_us_per_point")),
                "validation_weighted_mae_m": vm.get("weighted_mae_m"),
                "validation_mae_m": vm.get("mae_m"),
                "heightfield_val_block_mae_m": hm.get("height_mae_m"),
                "heightfield_val_block_rmse_m": hm.get("height_rmse_m"),
                "normal_angle_mean_deg": vm.get("normal_angle_mean_deg", v.get("normal_angle_deg")),
                "critical_feature_preservation_mean": feat.get("mean_critical_feature_preservation"),
                "critical_features_within_tolerance": feat.get("critical_features_within_tolerance"),
                "num_parameters": v.get("num_parameters", v.get("parameter_count")),
            }
        out = {
            "available": True, "source": str(cfg["reconstruction_source"]),
            "experiment": d.get("experiment"), "region": d.get("region"),
            "seeds": d.get("seeds"), "budget": d.get("budget"),
            "data": d.get("data"), "results": rows,
            "limitations": d.get("limitations", []),
            "improvements_A_to_G": {
                "heightfield_val_block_mae_change_m": (rows.get("G_lod_distilled_final", {}).get("heightfield_val_block_mae_m", float("nan")) -
                                                       rows.get("A_baseline", {}).get("heightfield_val_block_mae_m", float("nan"))),
                "validation_weighted_mae_change_m": (rows.get("G_lod_distilled_final", {}).get("validation_weighted_mae_m", float("nan")) -
                                                     rows.get("A_baseline", {}).get("validation_weighted_mae_m", float("nan"))),
                "note": "negative values mean reduction of error (improvement); A-F share 350 steps, G is a separately budgeted 180-step distillation student; short-budget and not converged",
            },
            "note": "reuses the existing measured controlled A-G run on real 30 m Madeira DEM; no retraining or invented numbers",
        }
    # LoD validation summary if present
    lodp = ROOT / "results" / "realism_controlled" / "lod_validation_report.json"
    if lodp.exists():
        ld = json.loads(lodp.read_text())
        out["lod_validation"] = {
            "source": "results/realism_controlled/lod_validation_report.json",
            "keys": sorted(ld.keys()),
            "summary": {k: v for k, v in ld.items() if isinstance(v, (int, float, str, bool))},
        }
    # feature-aware spatial LoD policy using real terrain + derived hydrology
    try:
        from terrain_learning.lod.hierarchy import compute_spatial_importance, spatial_lod_policy_summary
        pol = compute_spatial_importance("madeira_central", grid_size=6, derived_hydrology=True)
        out["feature_aware_lod_policy"] = {
            "region": "madeira_central", "grid_size": 6,
            "components_used": pol["components_used"], "feature_weights": pol["feature_weights"],
            "level_summary": spatial_lod_policy_summary(pol, [0, 1, 2, 3, 4]),
            "hydrology_context": pol["hydrology_context"], "water_context": pol["water_context"],
            "provenance": pol["provenance"],
            "note": pol["note"],
        }
    except Exception as exc:
        out["feature_aware_lod_policy"] = {"error": str(exc)}
    # raymarch benchmark summary
    rp = ROOT / cfg.get("raymarch_source", "results/raymarch_benchmark.json")
    if rp.exists():
        rm = json.loads(rp.read_text())
        out["raymarch_benchmark"] = {
            "source": str(cfg.get("raymarch_source")),
            "summary": {k: v for k, v in rm.items() if k in ("backend", "resolution", "width", "height", "mean_ms", "fps", "rays_per_second", "configurations", "results", "hardware")},
            "top_level_keys": sorted(rm.keys()),
            "note": "see results/raymarch_benchmark.json/.md and report tables for measured CPU/Vulkan timings",
        }
    return out


def _section_multimodal(cfg: dict[str, Any]) -> dict[str, Any]:
    from terrain_learning.datasets.multimodal import (
        ConditioningProvider, LandOceanField, MultimodalTerrainDataset, required_provenance,
    )
    from terrain_learning.datasets.geomorphology import compute_scale_features
    from terrain_learning.datasets.registry import load_registry
    mcfg = load_config(ROOT / cfg["configs"]["multimodal"])
    out: dict[str, Any] = {"config": mcfg, "provenance_policy": "measured / derived / simulated / synthetic preserved per layer; no auto-download"}
    if REAL_DATA:
        hf = _load_region(mcfg.get("region", "madeira_central"))
        ds = MultimodalTerrainDataset(hf, mcfg.get("region", "madeira_central"))
        sf = compute_scale_features(hf, scale_m=30.0)
        meta = required_provenance(
            name="slope_deg", source="derived from local Copernicus GLO-30 regional heightfield",
            version="1", licence=hf.metadata.get("licence", "see registry"),
            crs=f"EPSG:{hf.epsg}", vertical_reference="not_applicable_horizontal_slope_deg",
            resolution_m=float(hf.pixel_size), acquisition_date=None,
            temporal_coverage=str(hf.metadata.get("acquisition_date", "source DEM composite")),
            uncertainty_m=None, transformation_history=["derived slope from source DEM via central differences at 30 m"],
            provenance_kind="derived", role="conditioning_numeric", units="degree",
            notes="derived geomorphometric layer, not an independent observation")
        ds.add_array_layer(sf["slope_deg"], meta, allow_vertical_reference_mismatch=True)
        provider = ConditioningProvider.from_dataset(ds, include_geometry=False)
        pts = np.array([[300.0, 500.0, 300.0], [3000.0, 1000.0, 3000.0], [5700.0, 500.0, 5700.0]])
        cb = provider.sample(pts)
        real = {
            "region": mcfg.get("region", "madeira_central"),
            "surface_semantics": hf.metadata.get("data_type", "unknown"),
            "source_id": hf.metadata.get("source_id"), "licence": hf.metadata.get("licence"),
            "vertical_reference": hf.metadata.get("vertical_reference"),
            "stats": hf.stats(), "quality_report": ds.quality_report(),
            "conditioning_descriptor": provider.descriptor(),
            "sample_numeric_shape": list(cb.numeric.shape),
            "sample_valid_fraction": float(cb.valid.mean()),
            "note": "real local elevation is Copernicus GLO-30 (DSM semantics recorded by source metadata); slope layer is derived, not observed",
        }
        out["real_local_dem"] = real
    else:
        out["real_local_dem"] = {"available": False, "note": "local processed Madeira DEM not present"}
    # Land-ocean continuous solid field demo with explicitly synthetic bathymetry prior
    dcfg = mcfg["land_ocean_demo"]
    n = int(dcfg["grid_size"][0]); px = float(dcfg["pixel_size_m"])
    xs = (np.arange(n) + 0.5) * px; X, Z = np.meshgrid(xs, xs)
    coast = 0.5 * n * px
    land = Heightfield(n, n, 0.0, n * px, px, 3763,
                       np.where(X < coast, np.maximum(0.0, (coast - X) / px * 0.35), np.nan).astype(np.float32),
                       {"vertical_reference": "MSL", "source_id": "synthetic_land_ocean_demo_land",
                        "provenance": "synthetic", "synthetic": True,
                        "notes": "synthetic land strip for land-ocean semantics demonstration; not the real Madeira DEM"})
    depth = np.where(X >= coast, 5.0 + (X - coast) * 2.0, np.nan)
    bathy = Heightfield(n, n, 0.0, n * px, px, 3763, depth.astype(np.float32),
                        {"vertical_reference": "MSL", "source_id": "synthetic_bathymetry_prior",
                         "provenance": "synthetic_prior", "synthetic": True,
                         "notes": "SYNTHETIC bathymetry prior; no real GEBCO/EMODnet tile was downloaded"})
    lof = LandOceanField(land, bathy, bathymetry_units="depth_m", sea_level_m=float(dcfg["sea_level_m"]),
                         intertidal_half_band_m=float(dcfg["intertidal_half_band_m"]),
                         nearshore_max_depth_m=float(dcfg["nearshore_max_depth_m"]),
                         shelf_max_depth_m=float(dcfg["shelf_max_depth_m"]),
                         slope_max_depth_m=float(dcfg["slope_max_depth_m"]))
    out["land_ocean_demo"] = {
        "provenance": "synthetic_land_and_synthetic_bathymetry_prior",
        "zone_summary": lof.zone_summary(nx=64, nz=64),
        "semantics": {
            "solid_field": "land DTM above sea level + solid seabed below sea level (depth positive down in source)",
            "water_surface_separate": True,
            "ocean_water_surface_demo": float(lof.water_surface_elevation(np.array([coast + 800.0]), np.array([coast]))[0]),
            "solid_seabed_demo_m": float(lof.solid_elevation(np.array([coast + 800.0]), np.array([coast]))[0]),
        },
        "note": "continuous land-ocean semantics verified on synthetic land+bathymetry; no claim of real bathymetry or real coastal reconstruction",
    }
    reg = load_registry()
    out["catalogue"] = {
        "total_entries": len(reg["entries"]),
        "catalogued_only": sorted(e["id"] for e in reg["entries"] if e.get("processing_status") == "catalogued"),
        "local_files_present": sorted(e["id"] for e in reg["entries"] if e.get("files")),
        "really_downloaded_in_this_work": [],
        "note": "no GEBCO, EMODnet, geological, climate or satellite data were downloaded; registry entries are catalogue metadata only; local real data pre-existed in the repository cache",
    }
    return out


def _section_npl(cfg: dict[str, Any]) -> dict[str, Any]:
    from terrain_learning.processes.npl import (
        generate_process_dataset, simulate_coastal_evolution, simulate_karst_dissolution,
        simulate_landscape_evolution, simulate_volcanic_cone,
    )
    ncfg = load_config(ROOT / cfg["configs"]["npl"])
    out: dict[str, Any] = {"config": ncfg, "algorithms_selected": ["stream-power fluvial incision + D8 drainage + sediment routing/deposition", "thermal diffusion + talus transport", "tectonic uplift/fold/fault fields", "coastal wave/sea-level/beach/delta/dune", "volcanic cone/lava channels", "karst dissolution/sinkholes/fractures"], "algorithms_not_selected": ncfg.get("algorithms_not_selected", {})}
    out_dir = ROOT / (Path(cfg["out_dir"]) / "npl")
    out_dir.mkdir(parents=True, exist_ok=True)
    # controlled synthetic process dataset (reproducible samples for existing pipelines)
    ds_cfg = ncfg["synthetic_process_dataset"]
    summary = generate_process_dataset(out_dir / "process_dataset", ds_cfg["process"], size=ds_cfg["size"],
                                       pixel_size_m=ds_cfg["pixel_size_m"], initial_config=ds_cfg["config"],
                                       samples_per_snapshot=ds_cfg["samples_per_snapshot"])
    out["synthetic_process_dataset"] = {"out_dir": summary["out_dir"], "snapshots": summary["snapshots"],
                                        "times": summary["times"], "budgets": summary["budgets"],
                                        "sample_files": summary["sample_files"], "synthetic": True, "provenance": "simulated"}
    if REAL_DATA:
        hf = _load_region("madeira_central")
        rc = ncfg["landscape_evolution_real_region"]
        off_i, off_j = rc["crop_offset_cells"]
        ncell = rc["crop_size_cells"]
        x0, z0 = off_i * hf.pixel_size, off_j * hf.pixel_size
        x1, z1 = x0 + ncell * hf.pixel_size, z0 + ncell * hf.pixel_size
        crop = hf.crop_local(x0, z0, x1, z1, out_width=ncell, out_height=ncell)
        crop.metadata = {**hf.metadata, "source_id": hf.metadata.get("source_id"), "crop_local_box_m": [x0, z0, x1, z1]}
        # D8 vs Tarboton-style D-infinity split routing comparison on the real crop
        from terrain_learning.datasets.geomorphology import extract_hydrology
        hyd_cmp = {}
        for routing in ("d8", "dinf"):
            hd = extract_hydrology(crop, channel_threshold_cells=15.0, routing=routing)
            split_frac = None
            if routing == "dinf":
                ws = hd["dinf_receiver_weights"]
                split_frac = float(np.mean((ws[..., 0] > 1e-9) & (ws[..., 1] > 1e-9)))
            hyd_cmp[routing] = {
                "channel_cells": int(hd["channel_mask"].sum()),
                "sink_count": int(hd["sink_count"]),
                "max_accumulation_cells": float(np.max(hd["accumulation_cells"])),
                "mean_accumulation_cells": float(np.mean(hd["accumulation_cells"][np.isfinite(crop.data)])),
                "split_cell_fraction_two_receivers": split_frac,
            }
        out["hydrology_routing_comparison"] = {
            "terrain": "real Madeira DSM crop 28x28 initialized at cell offset (40,40)",
            "channel_threshold_cells": 15.0, "routing": hyd_cmp,
            "note": "D8 and D-infinity are derived hydrology from the same terrain; D-infinity uses triangular-facet two-receiver splitting and DAG accumulation while watershed labels remain D8 for compatibility",
        }
        seq = simulate_landscape_evolution(crop, rc, region_id="madeira_central_crop_simulated_evolution")
        seq_dir = seq.save(out_dir / "real_region_simulated_evolution")
        out["real_region_initial_condition_simulation"] = {
            "sequence_dir": str(seq_dir), "source_region": "madeira_central", "crop_local_box_m": [x0, z0, x1, z1],
            "initial_condition_provenance": "measured Copernicus GLO-30 DSM crop",
            "evolution_provenance": "simulated (approximate NPL; NOT measured historical terrain)",
            "times": seq.times, "steps": seq.steps, "budgets": seq.budgets,
            "initial_mean_m": float(np.nanmean(seq.snapshots[0])), "final_mean_m": float(np.nanmean(seq.snapshots[-1])),
            "mean_change_m": float(np.nanmean(seq.snapshots[-1] - seq.snapshots[0])),
            "config": rc,
        }
    # other reference processes on explicitly synthetic inputs
    size = 24; px = 10.0
    hf0 = _synthetic_initial(size, px, seed=1, name="synthetic_process")
    hf_low = Heightfield(hf0.width, hf0.height, hf0.origin_e, hf0.origin_n, hf0.pixel_size, hf0.epsg,
                         (hf0.data * 0.12 + 2.0).astype(np.float32), {**hf0.metadata, "source_id": "synthetic_coastal_input"})
    cc = ncfg["coastal_delta"]
    co = simulate_coastal_evolution(hf_low, {**{k: cc[k] for k in ("steps", "snapshot_interval", "sea_level_m", "sea_level_rise_m_per_step", "wave_energy", "delta_sediment_rate_m3_per_step", "delta_channel_threshold", "dune_deposition_rate")}}, region_id="synthetic_coastal_delta")
    out["coastal_delta"] = {"times": co.times, "steps": co.steps, "budgets": co.budgets, "synthetic": True,
                            "initial_condition_provenance": "synthetic scaled seed terrain"}
    vc = ncfg["volcanic"]
    vo = simulate_volcanic_cone(hf0, {**{k: vc[k] for k in ("steps", "snapshot_interval", "cone_height_m", "cone_radius_m", "lava_channels")}}, region_id="synthetic_volcano")
    out["volcanic"] = {"times": vo.times, "budgets": vo.budgets, "synthetic": True,
                       "max_height_before_m": float(np.max(hf0.data)), "max_height_after_m": float(np.max(vo.snapshots[-1]))}
    kc = ncfg["karst"]
    ka = simulate_karst_dissolution(hf0, {**{k: kc[k] for k in ("steps", "snapshot_interval", "fracture_density", "dissolution_rate_m_per_step", "sinkholes")}}, region_id="synthetic_karst")
    out["karst"] = {"times": ka.times, "budgets": ka.budgets, "synthetic": True,
                    "min_height_before_m": float(np.min(hf0.data)), "min_height_after_m": float(np.min(ka.snapshots[-1]))}
    return out


def _conditioned_dataset(ccfg: dict[str, Any]):
    from terrain_learning.datasets.conditioning import build_conditioned_samples_from_heightfield
    from terrain_learning.datasets.groundtruth import SampleSet
    from terrain_learning.models.generative import generate_synthetic_landscape
    psize = int(ccfg["patch_size"]); px = float(ccfg["pixel_size_m"])
    train_sets, val_sets = [], []
    provider = None; aux_specs = None; land_meta = {}
    counts = ccfg["samples_per_landscape"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for pi, preset in enumerate(ccfg["presets"]):
            land_meta[preset] = {}
            for split, seeds in (("train", (0, 1)), ("val", (2,))):
                for seed in seeds:
                    hf, cond = generate_synthetic_landscape(preset, size=psize, pixel_size_m=px, seed=seed)
                    extra_num = {f"preset_{k}": np.full((psize, psize), float(v), dtype=np.float32)
                                 for k, v in cond["values"].items()}
                    s, aux, prov = build_conditioned_samples_from_heightfield(
                        hf, n_surface=counts["n_surface"], n_near=counts["n_near"],
                        n_interior=counts["n_interior"], n_exterior=counts["n_exterior"],
                        n_uniform=counts["n_uniform"], seed=100 * pi + seed,
                        extra_numeric=extra_num, geomorphology_scale_m=40.0)
                    dmin = np.array([0.0, -140.0, 0.0]); dmax = np.array([psize * px, 220.0, psize * px])
                    s.metadata["domain_min"] = dmin.tolist(); s.metadata["domain_max"] = dmax.tolist()
                    s.metadata["preset"] = preset; s.metadata["landscape_seed"] = int(seed)
                    land_meta[preset][f"{split}_{seed}"] = {
                        "height_min_m": float(np.min(hf.data)), "height_max_m": float(np.max(hf.data)),
                        "provenance": "synthetic", "conditions": cond["values"]}
                    if split == "train":
                        train_sets.append(s)
                    else:
                        val_sets.append(s)
                    provider = prov; aux_specs = aux["task_specs"]
    train = SampleSet.concat(train_sets); val = SampleSet.concat(val_sets)
    bmin = np.array([0.0, -140.0, 0.0]); bmax = np.array([psize * px, 220.0, psize * px])
    return train, val, provider, aux_specs, bmin, bmax, land_meta


def _base_hierarchical_cfg(ccfg: dict[str, Any]) -> dict[str, Any]:
    mcfg = json.loads(json.dumps(ccfg["model"]))
    for name in ("global", "medium", "fine"):
        mcfg[name] = dict(mcfg[name])
        if name == "global":
            mcfg[name]["residual"] = {"enabled": False, "amplitude": 0.0}
        else:
            mcfg[name]["residual"] = {"enabled": True, "amplitude": 10.0 if name == "medium" else 3.0}
    return mcfg


def _section_conditioned(cfg: dict[str, Any]) -> dict[str, Any]:
    from terrain_learning.training.losses import LossConfig
    from terrain_learning.training.sampler import Sampler
    from terrain_learning.training.trainer import Trainer
    from terrain_learning.training.metrics import evaluate_samples
    from terrain_learning.models.conditioned import ConditionedHierarchicalNeuralSdf
    from terrain_learning.models.multitask import MultiTaskConditionedSDF
    ccfg = load_config(ROOT / cfg["configs"]["conditioned"])
    train, val, provider, aux_specs, bmin, bmax, land_meta = _conditioned_dataset(ccfg)
    base_cfg = _base_hierarchical_cfg(ccfg)
    cond_block = {**ccfg["conditioning"], "numeric_dim": provider.numeric_dim, "categorical_cardinalities": []}
    task_names = list(ccfg["multitask"]["tasks"])
    tasks = {k: dict(aux_specs[k]) for k in task_names if k in aux_specs}
    models = {
        "hierarchical_baseline": HierarchicalNeuralSdf(base_cfg, bmin, bmax),
        "conditioned_hierarchical": ConditionedHierarchicalNeuralSdf({**base_cfg, "conditioning": cond_block}, bmin, bmax),
    }
    mt_cfg = {**base_cfg, "conditioning": cond_block, "tasks": tasks,
              "multitask": {k: v for k, v in ccfg["multitask"].items() if k != "tasks"}}
    models["multitask_conditioned"] = MultiTaskConditionedSDF(mt_cfg, bmin, bmax)
    results: dict[str, Any] = {}
    steps = int(ccfg["steps"]); batch = int(ccfg["batch_size"])
    for name, model in models.items():
        lc = LossConfig(lambda_sdf=1.0, lambda_eikonal=0.02, lambda_normal=0.02,
                        distance_scale=float(ccfg["distance_scale"]), eikonal_mode="auto")
        if name == "multitask_conditioned":
            lc = LossConfig(lambda_sdf=1.0, lambda_eikonal=0.02, lambda_normal=0.02,
                            distance_scale=float(ccfg["distance_scale"]), eikonal_mode="auto",
                            lambda_multitask=float(ccfg["multitask"]["lambda_multitask"]))
        tr = Trainer(model, lc, {"lr": float(ccfg["lr"]), "lr_final_factor": 0.1, "schedule": "cosine",
                                 "weight_decay": 1e-4, "grad_clip": 20.0}, seed=int(ccfg["seed"]))
        t0 = time.perf_counter()
        run = tr.train_steps(Sampler(train, strategy="mixed", seed=int(ccfg["seed"]) + 1),
                             n_steps=steps, total_steps=steps, batch_size=batch, log_every=0)
        seconds = time.perf_counter() - t0
        ev = evaluate_samples(model, val, max_points=1500, seed=11)
        rec: dict[str, Any] = {
            "gradient_steps": steps, "batch_size": batch, "train_seconds": float(seconds),
            "num_parameters": int(model.num_parameters()),
            "val_weighted_mae_m": ev["weighted_mae_m"], "val_mae_m": ev["mae_m"],
            "val_rmse_m": ev["rmse_m"], "val_normal_angle_mean_deg": ev.get("normal_angle_mean_deg"),
            "condition_swap_response_mean_abs_m": None,
            "runtime_support": (model.describe().get("runtime_support") if hasattr(model, "describe") else None),
        }
        if getattr(model, "uses_conditioning", False):
            # counterfactual condition swap response on validation points
            p1 = model.eval_numpy(val.points, numeric=val.condition_numeric, valid=val.condition_valid,
                                  categorical=val.condition_categorical, categorical_valid=val.condition_categorical_valid)
            p2 = model.eval_numpy(val.points, numeric=val.condition_numeric[::-1], valid=val.condition_valid,
                                  categorical=val.condition_categorical, categorical_valid=val.condition_categorical_valid)
            rec["condition_swap_response_mean_abs_m"] = float(np.mean(np.abs(p1 - p2)))
            if hasattr(model, "eval_gates_numpy"):
                gates = model.eval_gates_numpy(val.points[:32], numeric=val.condition_numeric[:32], valid=val.condition_valid[:32],
                                               categorical=val.condition_categorical[:32], categorical_valid=val.condition_categorical_valid[:32])
                rec["gate_ranges"] = {k: [float(v.min()), float(v.max())] for k, v in gates.items()}
            rec["analytic_lipschitz_bound_fixed_condition"] = float(model.analytic_lipschitz_bound())
        if name == "multitask_conditioned":
            aux = model.eval_aux_numpy(val.points, numeric=val.condition_numeric, valid=val.condition_valid,
                                       categorical=val.condition_categorical, categorical_valid=val.condition_categorical_valid)
            task_metrics = {}
            for task, target in val.aux_targets.items():
                if task not in aux:
                    continue
                pred = aux[task].reshape(len(val), -1)
                tgt = np.asarray(target, dtype=np.float64).reshape(len(val), -1)
                masks = np.asarray(val.aux_masks[task], dtype=bool)
                ok = masks & np.all(np.isfinite(tgt), axis=1)
                if not ok.any():
                    task_metrics[task] = {"samples": 0, "available": False}
                    continue
                mae = float(np.mean(np.abs(pred[ok] - tgt[ok])))
                rmse = float(np.sqrt(np.mean((pred[ok] - tgt[ok]) ** 2)))
                task_metrics[task] = {"samples": int(ok.sum()), "mae": mae, "rmse": rmse,
                                      "target_std": float(np.std(tgt[ok])),
                                      "charge": tasks.get(task, {}).get("charge", "derived")}
            rec["masked_task_metrics"] = task_metrics
        results[name] = rec
    # --- fixed-condition snapshot distillation -> TSLM -> native CPU/Vulkan parity ---
    deployment: dict[str, Any] = {"available": False}
    try:
        from terrain_learning.models.conditioned import distill_conditioned_snapshot
        from terrain_learning.models.neural_sdf import NeuralSdf
        model_cond = models["conditioned_hierarchical"]
        # representative fixed validation condition (valid numeric entries, first categorical)
        num0 = np.where(val.condition_valid[0], val.condition_numeric[0], 0.0)
        cat0 = val.condition_categorical[0]
        valid0 = np.ones(len(num0), dtype=bool)
        cval0 = np.ones(len(cat0), dtype=bool)
        def _cond_eval(p):
            n = len(p)
            return model_cond.eval_numpy(p, numeric=np.tile(num0, (n, 1)), valid=np.tile(valid0, (n, 1)),
                                         categorical=np.tile(cat0, (n, 1)), categorical_valid=np.tile(cval0, (n, 1)))
        rng_d = np.random.default_rng(123)
        n_tr = 256; n_va = 128; n_pr = 256
        p_tr = rng_d.uniform(bmin, bmax, (n_tr, 3)); p_va = rng_d.uniform(bmin, bmax, (n_va, 3))
        tr_dist = _teacher_sample_set(p_tr, _cond_eval(p_tr), bmin, bmax, region="conditioned_snapshot")
        va_dist = _teacher_sample_set(p_va, _cond_eval(p_va), bmin, bmax, region="conditioned_snapshot")
        va_dist.split = np.full(n_va, "val")
        student, sinfo = distill_conditioned_snapshot(
            model_cond, tr_dist, va_dist, numeric=num0, valid=valid0, categorical=cat0,
            categorical_valid=cval0,
            config={"steps": int(cfg.get("distillation", {}).get("steps", 300)),
                    "batch_size": 64, "probe_points": 192, "lambda_teacher": 1.0,
                    "lambda_eikonal": 0.0, "lambda_normal": 0.0,
                    "eval_every": int(cfg.get("distillation", {}).get("steps", 300)), "lr": 0.01})
        probe_pts = rng_d.uniform(bmin, bmax, (n_pr, 3))
        dep = _deployment_distillation_report(
            student, _cond_eval(probe_pts), probe_pts, bmin, bmax,
            ROOT / (Path(cfg["out_dir"]) / "distillation" / "conditioned_snapshot.tslm"),
            "conditioned_snapshot", student_info=sinfo,
            native_points=int(cfg.get("distillation", {}).get("native_points", 1024)))
        dep["teacher_kind"] = model_cond.kind
        dep["fixed_condition"] = {"numeric": num0.tolist(), "categorical": cat0.tolist(),
                                  "note": "snapshot distilled at one fixed validation condition; point-dependent full conditioning graph is not natively evaluated"}
        dep["teacher_validation_wmae_m"] = results["conditioned_hierarchical"]["val_weighted_mae_m"]
        dep["available"] = True
        deployment = dep
    except Exception as exc:
        deployment = {"available": False, "error": str(exc), "traceback": traceback.format_exc()[-1500:]}
    return {
        "deployment_distillation": deployment,
        "dataset": {"train_samples": len(train), "val_samples": len(val),
                    "presets": list(ccfg["presets"]), "held_out_split": "per-preset seed 2",
                    "conditioning_numeric_dim": provider.numeric_dim,
                    "conditioning_numeric_names": provider.numeric_names,
                    "provenance": "synthetic terrain + synthetic preset conditions + derived geomorphometry/hydrology task labels",
                    "landscape_meta": land_meta},
        "budget": {"steps": steps, "batch_size": batch, "note": "equal gradient-step budget for baseline, conditioned and multi-task models"},
        "results": results,
        "honest_interpretation": "Under this short equal-budget synthetic run, compare measured validation errors directly; conditioning/multi-task capacity did not automatically improve geometric accuracy if measured worse; task capabilities and condition response are reported separately",
        "note": "conditioned/multi-task models are Python research architectures (no native/Vulkan runtime); task labels are derived, not independent observations",
    }


def _section_temporal(cfg: dict[str, Any]) -> dict[str, Any]:
    from terrain_learning.processes.npl import simulate_landscape_evolution
    from terrain_learning.datasets.temporal import TemporalTerrainDataset
    from terrain_learning.models.temporal import TemporalNeuralSdf, train_temporal_sdf, evaluate_temporal_snapshots
    from terrain_learning.training.losses import LossConfig
    from terrain_learning.training.sampler import Sampler
    from terrain_learning.training.trainer import Trainer
    from terrain_learning.training.metrics import evaluate_samples
    from terrain_learning.datasets.groundtruth import SampleSet, domain_box_for_heightfield
    tcfg = load_config(ROOT / cfg["configs"]["temporal"])
    size = int(tcfg["grid"]["size"]); px = float(tcfg["grid"]["pixel_size_m"])
    # synthetic low-relief initial terrain, explicitly labelled; NPL sequence simulated
    xs = (np.arange(size) + 0.5) * px; X, Z = np.meshgrid(xs, xs)
    H = 18.0 + 4.0 * np.exp(-((X - 0.35 * size * px) ** 2 + (Z - 0.4 * size * px) ** 2) / (2.0 * 40.0 ** 2)) + \
        3.0 * np.exp(-((X - 0.7 * size * px) ** 2 + (Z - 0.65 * size * px) ** 2) / (2.0 * 35.0 ** 2)) + 0.03 * X
    hf = Heightfield(size, size, 0.0, size * px, px, 3763, H.astype(np.float32), {
        "source_id": "synthetic_temporal_initial", "provenance": "synthetic", "synthetic": True,
        "vertical_reference": "relative_simulation_datum", "licence": "project-generated synthetic"})
    seq = simulate_landscape_evolution(hf, tcfg["process_config"], region_id="synthetic_temporal_sequence")
    out_dir = ROOT / (Path(cfg["out_dir"]) / "temporal")
    seq_dir = seq.save(out_dir / "sequence")
    ds = TemporalTerrainDataset.from_process_sequence(seq)
    batches = ds.to_temporal_batches(tcfg["samples_per_snapshot"], seed=0)
    hold = int(tcfg["held_out_snapshot_index"])
    train_b = [b for i, b in enumerate(batches) if i != hold]
    val_hold = [batches[hold]]
    bmin, bmax = domain_box_for_heightfield(hf)
    steps = int(tcfg["steps"]); batch = int(tcfg["batch_size"])
    results: dict[str, Any] = {}
    trained_temporal: dict[str, Any] = {}
    for label, tcfg_key in (("temporal_fourier", "temporal_fourier"), ("temporal_latent_keyframes", "temporal_latent")):
        m = TemporalNeuralSdf({"spatial": tcfg["spatial"], "temporal": tcfg[tcfg_key]}, bmin, bmax)
        before = evaluate_temporal_snapshots(m, val_hold)
        t0 = time.perf_counter()
        info = train_temporal_sdf(m, train_b, val_batches=val_hold, config={
            "steps": steps, "batch_size": batch, "lr": float(tcfg["lr"]),
            "lambda_eikonal": float(tcfg["lambda_eikonal"]),
            "lambda_temporal_smoothness": float(tcfg["lambda_temporal_smoothness"]),
            "log_every": max(1, steps // 4), "eval_every": max(1, steps // 2)}, seed=int(tcfg["seed"]))
        seconds = time.perf_counter() - t0
        hold_eval = evaluate_temporal_snapshots(m, val_hold)
        all_eval = evaluate_temporal_snapshots(m, batches)
        trained_temporal[label] = m
        results[label] = {
            "held_out_snapshot_index": hold, "held_out_time": batches[hold]["time"],
            "train_snapshot_indices": [i for i in range(len(batches)) if i != hold],
            "gradient_steps": steps, "batch_size": batch, "train_seconds": float(seconds),
            "num_parameters": int(m.num_parameters()),
            "held_out_weighted_mae_before_m": before["weighted_mae_m"],
            "held_out_weighted_mae_after_m": hold_eval["weighted_mae_m"],
            "held_out_snapshot_details": hold_eval["snapshots"],
            "all_snapshots_after": all_eval,
            "best_val_weighted_mae_m": info.get("best_val_weighted_mae_m"),
            "temporal_smoothness_last": info["history"][-1].get("temporal_smoothness") if info.get("history") else None,
            "runtime_support": m.describe()["runtime_support"],
            "lipschitz_bound_fixed_time_condition": float(m.analytic_lipschitz_bound()),
        }
    # static spatial-only baseline on the same training snapshots with equal steps/batch
    train_all = SampleSet.concat([b["sample_set"] for b in train_b])
    sbase = NeuralSdf(merge_neural_config(tcfg["spatial"]), bmin, bmax)
    tr = Trainer(sbase, LossConfig(lambda_sdf=1.0, lambda_eikonal=0.0, lambda_normal=0.0, distance_scale=50.0),
                 {"lr": float(tcfg["lr"]), "lr_final_factor": 0.1, "schedule": "cosine",
                  "weight_decay": 1e-4, "grad_clip": 20.0}, seed=int(tcfg["seed"]))
    t0 = time.perf_counter()
    tr.train_steps(Sampler(train_all, strategy="uniform", seed=int(tcfg["seed"]) + 1), n_steps=steps,
                   total_steps=steps, batch_size=batch, log_every=0)
    sec = time.perf_counter() - t0
    hold_static = evaluate_samples(sbase, batches[hold]["sample_set"], max_points=1500, seed=1)
    all_static = [{"time": b["time"], "weighted_mae_m": evaluate_samples(sbase, b["sample_set"], max_points=1500, seed=1)["weighted_mae_m"]} for b in batches]
    results["static_spatial_baseline"] = {
        "gradient_steps": steps, "batch_size": batch, "train_seconds": float(sec),
        "num_parameters": int(sbase.num_parameters()),
        "held_out_weighted_mae_after_m": hold_static["weighted_mae_m"],
        "all_snapshots_after": all_static,
        "note": "static NeuralSdf sees training snapshots but has no time input; evaluated at all times",
    }
    # --- fixed-time temporal snapshot distillation -> TSLM -> native CPU/Vulkan parity ---
    deployment_t: dict[str, Any] = {"available": False}
    try:
        from terrain_learning.models.temporal import distill_temporal_snapshot
        m_fourier = trained_temporal["temporal_fourier"]
        t_snap = float(batches[hold]["time"])
        rng_t = np.random.default_rng(321)
        n_tr = 256; n_va = 128; n_pr = 256
        p_tr = rng_t.uniform(bmin, bmax, (n_tr, 3)); p_va = rng_t.uniform(bmin, bmax, (n_va, 3))
        tr_dist = _teacher_sample_set(p_tr, m_fourier.eval_numpy(p_tr, t_snap), bmin, bmax, region="temporal_snapshot")
        va_dist = _teacher_sample_set(p_va, m_fourier.eval_numpy(p_va, t_snap), bmin, bmax, region="temporal_snapshot")
        va_dist.split = np.full(n_va, "val")
        student_t, sinfo_t = distill_temporal_snapshot(
            m_fourier, t_snap, tr_dist, va_dist,
            config={"steps": int(cfg.get("distillation", {}).get("steps", 300)),
                    "batch_size": 64, "probe_points": 192, "lambda_teacher": 1.0,
                    "lambda_eikonal": 0.0, "lambda_normal": 0.0,
                    "eval_every": int(cfg.get("distillation", {}).get("steps", 300)), "lr": 0.01})
        probe_pts = rng_t.uniform(bmin, bmax, (n_pr, 3))
        dep_t = _deployment_distillation_report(
            student_t, m_fourier.eval_numpy(probe_pts, t_snap), probe_pts, bmin, bmax,
            ROOT / (Path(cfg["out_dir"]) / "distillation" / "temporal_snapshot.tslm"),
            "temporal_snapshot", student_info=sinfo_t,
            native_points=int(cfg.get("distillation", {}).get("native_points", 1024)))
        dep_t["teacher_kind"] = m_fourier.kind
        dep_t["distilled_time"] = t_snap
        dep_t["available"] = True
        deployment_t = dep_t
    except Exception as exc:
        deployment_t = {"available": False, "error": str(exc), "traceback": traceback.format_exc()[-1500:]}
    return {
        "deployment_distillation": deployment_t,
        "sequence": {"path": str(seq_dir), "times": seq.times, "steps": seq.steps,
                     "process": seq.process_name, "provenance": "simulated", "synthetic": True,
                     "measured_historical": False,
                     "initial_metadata": hf.metadata, "budgets": seq.budgets,
                     "note": "simulated evolution snapshots; NOT measured historical reconstruction"},
        "dataset_manifest": ds.manifest(),
        "budget": {"steps": steps, "batch_size": batch, "note": "equal gradient-step budget for temporal models and static baseline; static baseline uses SDF loss only while temporal adds temporal smoothness"},
        "results": results,
        "note": "row differs only in temporal architecture; held-out middle snapshot tests temporal interpolation from simulated sequence; no measured-history claim",
    }


def _section_spectral_naturalness(cfg: dict[str, Any]) -> dict[str, Any]:
    from terrain_learning.spectral import (
        directional_power_spectrum, fractal_dimension_estimate, multi_scale_variogram,
        radial_power_spectrum, scale_dependent_roughness, spectral_similarity,
        structure_tensor_analysis, wavelet_energies,
    )
    from terrain_learning.evaluation.naturalness import (
        NaturalnessConfig, evaluate_naturalness, naturalness_from_model_surface, naturalness_to_flat_metrics,
    )
    from terrain_learning.evaluation.objectives import measure_model_naturalness
    from terrain_learning.export.tslm import read_tslm_raw, eval_tslm
    out: dict[str, Any] = {"resolution_aware": True}
    if REAL_DATA:
        hf = _load_region("madeira_central")
        # crop central block for spectral summary (64x64) to keep FFT bounded
        sub = hf.crop_local(1800.0, 1800.0, 3600.0, 3600.0, out_width=64, out_height=64)
        rs = radial_power_spectrum(sub.data, sub.pixel_size, bins=16)
        ds = directional_power_spectrum(sub.data, sub.pixel_size, n_directions=8)
        wv = wavelet_energies(sub.data, levels=3)
        st = structure_tensor_analysis(sub.data, sub.pixel_size)
        vg = multi_scale_variogram(sub.data, sub.pixel_size, lags_cells=(1, 2, 4, 8))
        rg = scale_dependent_roughness(sub.data, sub.pixel_size, scales_m=(30.0, 60.0, 120.0, 240.0))
        fd = fractal_dimension_estimate(rs)
        out["real_dem_spectral"] = {
            "source": "real Madeira central Copernicus GLO-30 30 m crop 1800 m square, resampled to 64x64 for FFT demonstration",
            "provenance": "measured local DEM source (DSM semantics per registry); resampling recorded",
            "pixel_size_m": sub.pixel_size, "nyquist_cycles_per_m": rs["nyquist_cycles_per_m"],
            "resolved_band_fraction": rs["resolved_band_fraction"],
            "radial_frequencies_cycles_per_m": rs["frequencies_cycles_per_m"].tolist(),
            "radial_log_power": [float(np.log(max(v, 1e-30))) if np.isfinite(v) else None for v in rs["power"]],
            "directional_anisotropy": ds["anisotropy"], "dominant_direction_rad": ds["dominant_direction_rad"],
            "directional_energy": ds["energy"].tolist(), "wavelet_levels": wv["levels"],
            "mean_structure_coherence": st["mean_coherence"], "anisotropy_fraction": st["anisotropy_fraction"],
            "variogram_lags": [{"lag_m": l["lag_m"], "gamma_m2": l["gamma_m2_isotropic"]} for l in vg["lags"]],
            "scale_roughness": rg["scales"], "fractal_dimension_estimate": fd,
            "note": "Hann-windowed, plane-detrended statistics over resolved frequencies; spectral slope is an empirical proxy, not a geological measurement",
        }
        # naturalness component demo: perfect reference vs structured degradation + noise
        H = np.asarray(sub.data, dtype=np.float64)
        px = float(sub.pixel_size)
        ref_hf = Heightfield(sub.width, sub.height, sub.origin_e, sub.origin_n, px, sub.epsg,
                             H.astype(np.float32), {**sub.metadata, "vertical_reference": hf.metadata.get("vertical_reference", "unknown")})
        rng = np.random.default_rng(5)
        ys, xs = np.mgrid[0:H.shape[0], 0:H.shape[1]]
        degraded = H + 3.0 * rng.normal(size=H.shape) + 2.5 * np.sin(ys / 3.0) + 4.0 * np.sin(xs / 5.0)
        cfg_nat = NaturalnessConfig(include_aggregate=True, topology_dims=(12, 6, 12))
        rep_perfect = evaluate_naturalness(H, ref_hf, pixel_size_m=px, config=cfg_nat,
                                           reference_source="measured local DEM crop", reference_is_measured=True)
        rep_deg = evaluate_naturalness(degraded, ref_hf, pixel_size_m=px, config=cfg_nat,
                                       reference_source="measured local DEM crop", reference_is_measured=True)
        out["naturalness_synthetic_degradation_demo"] = {
            "reference": "real local DEM crop (measured), prediction comparison is a controlled diagnostic degradation of that reference (not a model)",
            "perfect": naturalness_to_flat_metrics(rep_perfect),
            "degraded": naturalness_to_flat_metrics(rep_deg),
            "degraded_aggregate": rep_deg.get("aggregate"),
            "degraded_sensitivity": rep_deg.get("sensitivity"),
            "component_scores_perfect": {k: rep_perfect["components"][k]["score"] for k in rep_perfect["component_order"]},
            "component_scores_degraded": {k: rep_deg["components"][k]["score"] for k in rep_deg["component_order"]},
            "reference_type_by_component": {k: rep_perfect["components"][k]["reference_type"] for k in rep_perfect["component_order"]},
            "measured_ground_truth_by_component": {k: rep_perfect["components"][k]["measured_ground_truth"] for k in rep_perfect["component_order"]},
            "note": "components reported separately; aggregate is uncalibrated diagnostic with weight sensitivity; optional unavailable components are not fabricated",
        }
        # naturalness of trained controlled model A and G on held-out real block
        model_metrics = {}
        for label, rel in (("A_baseline", "results/realism_controlled/model_A_baseline.tslm"),
                           ("G_lod_distilled_final", "results/realism_controlled/model_G_lod_distilled.tslm")):
            mp = ROOT / rel
            if not mp.exists():
                continue
            manifest, blocks = read_tslm_raw(mp, verify=True)
            class _W:
                def __init__(self):
                    self.manifest = manifest; self.blocks = blocks
                    self.bounds_min = np.asarray(manifest["bounds_min"], dtype=np.float64)
                    self.bounds_max = np.asarray(manifest["bounds_max"], dtype=np.float64)
                def eval_numpy(self, p):
                    return eval_tslm(self.manifest, np.asarray(p, dtype=np.float64), self.blocks)
            w = _W()
            try:
                mm = measure_model_naturalness(w, "madeira_central", nx=12, nz=12, include_topology=True)
            except Exception as exc:
                mm = {"error": str(exc)}
            model_metrics[label] = mm
        out["real_model_naturalness"] = model_metrics
    return out


def _section_generative(cfg: dict[str, Any]) -> dict[str, Any]:
    from terrain_learning.models.generative import (
        build_conditional_patch_dataset, train_conditional_vae, evaluate_conditional_generation,
        save_conditional_vae, condition_vector, CONDITION_NAMES,
    )
    from terrain_learning.spectral import spectral_similarity
    gcfg = load_config(ROOT / cfg["configs"]["generative"])
    out_dir = ROOT / (Path(cfg["out_dir"]) / "generative"); out_dir.mkdir(parents=True, exist_ok=True)
    ds = build_conditional_patch_dataset(gcfg["presets"], n_per_preset=int(gcfg["n_per_preset"]),
                                         patch_size=int(gcfg["patch_size"]), pixel_size_m=float(gcfg["pixel_size_m"]),
                                         seed=int(gcfg["dataset_seed"]), include_real_patches=bool(gcfg.get("include_real_patches_for_heldout_stats", False)))
    results: dict[str, Any] = {}
    models = {}
    for label, lam_spec in (("with_spectral_aux", float(gcfg["lambda_spectral"])), ("without_spectral_aux", 0.0)):
        model, info = train_conditional_vae(
            ds["patches"], {"numeric": ds["numeric"], "categorical": ds["categorical"]},
            config=gcfg["model"], steps=int(gcfg["steps"]), batch_size=int(gcfg["batch_size"]),
            lr=float(gcfg["lr"]), beta_kl=float(gcfg["beta_kl"]),
            lambda_spectral=lam_spec, spectral_min_freq_fraction=float(gcfg["spectral_min_freq_fraction"]),
            spectral_max_freq_fraction=float(gcfg["spectral_max_freq_fraction"]),
            seed=int(gcfg["train_seed"]), pixel_size_m=float(gcfg["pixel_size_m"]))
        models[label] = (model, info)
    for label, (model, info) in models.items():
        ev = evaluate_conditional_generation(model, ds, presets=list(gcfg["presets"]),
                                             n_samples=int(gcfg["evaluation_samples_per_preset"]),
                                             seed=int(gcfg["evaluation_seed"]), pixel_size_m=float(gcfg["pixel_size_m"]))
        # reconstruction MSE on training patches (synthetic, for ablation only)
        enc = model.encode_numpy(ds["patches"], numeric=ds["numeric"], categorical=ds["categorical"])
        dec = model.decode_numpy(enc["mu"], numeric=ds["numeric"], categorical=ds["categorical"])
        rec_mse = float(np.mean((dec - ds["patches"]) ** 2))
        rec_rmse = float(np.sqrt(rec_mse))
        # mean spectral similarity of generated samples to held-out synthetic reference landscape per preset
        spec_diffs = []
        from terrain_learning.models.generative import generate_synthetic_landscape
        for preset in gcfg["presets"]:
            ref_hf, _ = generate_synthetic_landscape(preset, size=max(8, model.patch_size * 2),
                                                     pixel_size_m=float(gcfg["pixel_size_m"]),
                                                     seed=int(gcfg["evaluation_seed"]) + 500 + list(gcfg["presets"]).index(preset))
            ref_patch = np.asarray(ref_hf.data[:model.patch_size, :model.patch_size], dtype=np.float64)
            gen = model.sample(condition_vector(preset), n_samples=2, seed=int(gcfg["evaluation_seed"]) + 3)
            for s in gen:
                sim = spectral_similarity(ref_patch, s, float(gcfg["pixel_size_m"]), bins=8, n_directions=6)
                if np.isfinite(sim["log_radial_power_mae"]):
                    spec_diffs.append(sim["log_radial_power_mae"])
        results[label] = {
            "training": {"steps": int(info["steps"]), "batch_size": int(gcfg["batch_size"]),
                         "beta_kl": info["beta_kl"], "lambda_spectral": info["lambda_spectral"],
                         "final": info["final"], "history": info["history"],
                         "num_parameters": int(model.num_parameters()),
                         "data_mean": info["data_mean"], "data_std": info["data_std"]},
            "reconstruction_on_synthetic_train_patches": {"mse": rec_mse, "rmse_m": rec_rmse},
            "heldout_synthetic_spectral_similarity_log_power_mae_mean": float(np.mean(spec_diffs)) if spec_diffs else None,
            "evaluation": ev,
        }
        if label == "with_spectral_aux":
            ck = save_conditional_vae(model, out_dir / "conditional_vae.npz",
                                      extra={"dataset": {"presets": list(gcfg["presets"]), "synthetic_only": True}})
            results[label]["checkpoint"] = str(ck)
    # figure of generated samples (synthetic) and a few dataset patches
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        model = models["with_spectral_aux"][0]
        presets_show = list(gcfg["presets"])
        ncols = 6; nrows = 2
        fig, axes = plt.subplots(nrows, ncols, figsize=(2.1 * ncols, 4.4))
        for ax in axes.ravel():
            ax.axis("off")
        for j, preset in enumerate(presets_show[:ncols]):
            s = model.sample(condition_vector(preset), n_samples=2, seed=int(gcfg["evaluation_seed"]) + j)
            ax = axes[0, j]; ax.imshow(s[0], cmap="terrain", origin="upper")
            ax.set_title(preset.replace("_", " "), fontsize=7); ax.axis("off")
            ax2 = axes[1, j]; ax2.imshow(s[1], cmap="terrain", origin="upper"); ax2.axis("off")
        fig.suptitle("Conditional VAE synthetic samples (2 latent draws per prescribed condition; NOT measured terrain)", fontsize=9)
        fig.tight_layout()
        fig_path = ROOT / "docs" / "figures" / "earth_generation_samples.png"
        fig.savefig(fig_path, dpi=120); plt.close(fig)
        results["sample_figure"] = str(fig_path)
    except Exception as exc:  # pragma: no cover
        results["sample_figure_error"] = str(exc)
    return {
        "dataset": {"patches": int(len(ds["patches"])), "preset_count": len(gcfg["presets"]),
                    "patch_size": int(gcfg["patch_size"]), "pixel_size_m": float(gcfg["pixel_size_m"]),
                    "provenance_counts": ds["provenance_counts"],
                    "real_eval_patches_separate": len(ds.get("real_eval_patches", [])),
                    "condition_names": list(CONDITION_NAMES),
                    "note": "training patches are synthetic; measured patches kept separate without invented conditions"},
        "results": results,
        "ablation_note": "spectral auxiliary loss ablation run with identical seed/steps/data; compare measured spectral and reconstruction metrics directly (no assumed benefit)",
        "model_alternatives_not_selected": {"3D diffusion": "not justified by local data availability/compute budget", "full 3D neural-field GAN": "not selected"},
        "note": "generated outputs are synthetic and evaluated on held-out generation seeds; preset metadata is prescribed, not observed",
    }


def _section_feature_discovery(cfg: dict[str, Any]) -> dict[str, Any]:
    from terrain_learning.natural_features import (
        FeatureDiscoveryIndex, extract_heightfield_patches,
    )
    from terrain_learning.models.generative import generate_synthetic_landscape, PRESET_NAMES
    fcfg = cfg["feature_discovery"]
    out_dir = ROOT / (Path(cfg["out_dir"]) / "feature_discovery"); out_dir.mkdir(parents=True, exist_ok=True)
    patches: list[dict[str, Any]] = []
    for pi, preset in enumerate(PRESET_NAMES):
        hf, _ = generate_synthetic_landscape(preset, size=20, pixel_size_m=20.0, seed=200 + pi)
        recs = extract_heightfield_patches(hf, patch_size=int(fcfg["synthetic_patch_size"]),
                                           stride=int(fcfg["synthetic_patch_stride"]),
                                           provenance="synthetic", region=f"synthetic:{preset}")
        # keep 2 deterministic patches per preset for balanced motif discovery
        if len(recs) > 2:
            recs = [recs[0], recs[len(recs) // 2]]
        patches.extend(recs)
    real_patch_records = []
    if REAL_DATA:
        hf = _load_region("madeira_central")
        # use a bounded central crop and deterministic stride so runtime/index size stays modest
        crop = hf.crop_local(1200.0, 1200.0, 4200.0, 4200.0, out_width=100, out_height=100)
        crop.metadata = {**hf.metadata, "source_id": hf.metadata.get("source_id", "madeira_copernicus_glo30")}
        real = extract_heightfield_patches(crop, patch_size=int(fcfg["real_patch_size"]),
                                           stride=int(fcfg["real_patch_stride"]),
                                           provenance="measured", region="madeira_central")
        if len(real) > int(fcfg["max_real_patches"]):
            sel = np.linspace(0, len(real) - 1, int(fcfg["max_real_patches"])).astype(int)
            real = [real[i] for i in sel]
        for r in real:
            r["extra"] = {"source_semantics": "Copernicus GLO-30 DSM crop (measured local product; not DTM bare earth)"}
        real_patch_records = real
        patches.extend(real)
    pix = 20.0
    # Descriptors assume their own pixel size; mixed patch sizes/pixels need separate or use nominal size.
    # For mixed real (30m px, 12x12) and synthetic (20m px, 8x8), we extract descriptors at their native pixel size
    # via a tiny wrapper by encoding each group separately? Index requires one pixel size; build separate indices to stay honest.
    results: dict[str, Any] = {}
    for label, group, px, ps in (("synthetic_presets", [p for p in patches if p["provenance"] == "synthetic"], 20.0, 8),
                                 ("real_madeira_blocks", real_patch_records, 30.0, 12)):
        if not group:
            results[label] = {"available": False, "note": "no patches"}
            continue
        idx = FeatureDiscoveryIndex(px)
        t0 = time.perf_counter()
        fit = idx.fit(group, n_clusters=min(int(fcfg["n_clusters"]), len(group)), contrastive_steps=int(fcfg["contrastive_steps"]),
                      contrastive_batch=min(24, len(group)), augmentations=int(fcfg["augmentations"]),
                      embed_dim=int(fcfg["embed_dim"]), hidden_dim=int(fcfg["hidden_dim"]), seed=0)
        sec = time.perf_counter() - t0
        ipath = idx.save(out_dir / f"{label}_index.json")
        # query example using first patch
        q = idx.query(group[0]["patch"], top_k=3)
        cl = {k: {"size": v["size"], "representative_source_id": v["representative_source_id"],
                  "representative_region": v["representative_region"],
                  "provenance_counts": v["provenance_counts"], "region_counts": v["region_counts"],
                  "label_status": v["label_status"]} for k, v in fit["cluster_metadata"].items()}
        results[label] = {
            "patches": len(group), "pixel_size_m": px, "patch_size": ps, "seconds": float(sec),
            "descriptor_dim": fit["descriptor_dim"], "embedding_dim": fit["embedding_dim"],
            "n_clusters": fit["n_clusters"], "inertia": fit["inertia"],
            "contrastive": {k: v for k, v in fit["contrastive"].items() if k != "history"},
            "clusters": cl, "example_query": q, "index_path": str(ipath),
            "provenance_counts": dict(Counter(str(r["provenance"]) for r in group)),
        }
        if label == "synthetic_presets":
            # descriptive only: do clusters align with synthetic preset labels? not authoritative geology.
            by_cluster: dict[int, Counter] = {}
            for rec, a in zip(idx.records, idx.assignments):
                by_cluster.setdefault(int(a), Counter())[rec["region"].replace("synthetic:", "")] += 1
            purities = []
            for c, cnt in by_cluster.items():
                tot = sum(cnt.values()); purities.append(max(cnt.values()) / max(tot, 1))
            results[label]["descriptive_synthetic_preset_purity"] = float(np.mean(purities))
            results[label]["descriptive_note"] = "preset labels are synthetic generator inputs used only as descriptive sanity check; clusters remain unsupervised motif ids"
            sheet_rel = fcfg.get("save_prototype_sheet")
            if sheet_rel:
                sp = idx.save_prototype_sheet(ROOT / sheet_rel, [p["patch"] for p in group])
                results[label]["prototype_sheet"] = str(sp) if sp else None
    # --- measured prototype-token conditioning ablation on a synthetic patch split ---
    ablation: dict[str, Any] = {"available": False}
    try:
        from terrain_learning.models.generative import (
            build_conditional_patch_dataset, train_conditional_vae, condition_vector,
        )
        gcfg = load_config(ROOT / cfg["configs"]["generative"])
        ad = build_conditional_patch_dataset(gcfg["presets"], n_per_preset=4, patch_size=8,
                                             pixel_size_m=20.0, seed=42)
        names = list(ad["preset_names"])
        seen: dict[str, int] = {}
        tr_idx, va_idx = [], []
        for i, pname in enumerate(names):
            seen[pname] = seen.get(pname, 0) + 1
            (tr_idx if seen[pname] <= 2 else va_idx).append(i)
        tr_idx = np.asarray(tr_idx); va_idx = np.asarray(va_idx)
        items = [{"patch": ad["patches"][i], "provenance": "synthetic",
                  "source_id": f"synthetic_generator:{names[i]}", "region": names[i]} for i in tr_idx]
        tidx = FeatureDiscoveryIndex(20.0)
        tfit = tidx.fit(items, n_clusters=4, contrastive_steps=15, contrastive_batch=16,
                        augmentations=int(fcfg["augmentations"]), embed_dim=6, hidden_dim=12, seed=0)
        tokens = tidx.prototype_tokens(ad["patches"])
        base_cfg = {**gcfg["model"], "numeric_dim": int(ad["numeric"].shape[1]), "seed": 0}
        tok_cfg = {**gcfg["model"], "numeric_dim": int(ad["numeric"].shape[1] + tokens.shape[1]), "seed": 0}
        tok_num = np.concatenate([ad["numeric"], tokens], axis=1)
        out_ab: dict[str, Any] = {
            "train_patches": int(len(tr_idx)), "val_patches": int(len(va_idx)),
            "n_clusters": int(tfit["n_clusters"]), "token_dim": int(tokens.shape[1]),
            "steps": 50, "batch_size": 24, "seed": 1,
            "provenance": "synthetic patches and derived prototype tokens; no measured-terrain claim",
        }
        models_ab = {}
        for label, num, cfg_v in (("baseline", ad["numeric"], base_cfg),
                                  ("with_prototype_tokens", tok_num, tok_cfg)):
            model_ab, info_ab = train_conditional_vae(
                ad["patches"][tr_idx],
                {"numeric": num[tr_idx], "categorical": ad["categorical"][tr_idx]},
                config=cfg_v, steps=50, batch_size=24, lr=0.015, beta_kl=0.005,
                lambda_spectral=0.0, seed=1, pixel_size_m=20.0)
            enc = model_ab.encode_numpy(ad["patches"][va_idx], numeric=num[va_idx], categorical=ad["categorical"][va_idx])
            dec = model_ab.decode_numpy(enc["mu"], numeric=num[va_idx], categorical=ad["categorical"][va_idx])
            val_rmse = float(np.sqrt(np.mean((dec - ad["patches"][va_idx]) ** 2)))
            # generation response across presets: use preset condition (+ mean train tokens per preset for token model)
            within = []; centroids = {}
            for pi, preset in enumerate(gcfg["presets"]):
                cvec = condition_vector(preset)
                num_cond = np.asarray(cvec["numeric"], dtype=np.float64).reshape(-1)
                if label == "with_prototype_tokens":
                    pmask = np.asarray([names[i] == preset for i in tr_idx])
                    mean_tok = tokens[tr_idx][pmask].mean(axis=0) if pmask.any() else np.zeros(tokens.shape[1])
                    num_cond = np.concatenate([num_cond, mean_tok])
                cond_dict = {"numeric": num_cond, "categorical": cvec["categorical"]}
                samp = model_ab.sample(cond_dict, n_samples=3, seed=int(gcfg["evaluation_seed"]) + pi)
                sf = samp.reshape(len(samp), -1)
                centroids[preset] = sf.mean(axis=0)
                for a in range(len(sf)):
                    for b in range(a + 1, len(sf)):
                        within.append(float(np.sqrt(np.mean((sf[a] - sf[b]) ** 2))))
            cnames = list(centroids.keys()); between = []
            for i in range(len(cnames)):
                for j in range(i + 1, len(cnames)):
                    between.append(float(np.sqrt(np.mean((centroids[cnames[i]] - centroids[cnames[j]]) ** 2))))
            out_ab[label] = {
                "validation_reconstruction_rmse_m": val_rmse,
                "within_preset_generation_pairwise_rmse_m": float(np.mean(within)) if within else None,
                "inter_preset_centroid_rmse_m": float(np.mean(between)) if between else None,
                "training_final_loss": info_ab["final"]["loss"] if info_ab.get("final") else None,
                "num_parameters": int(model_ab.num_parameters()),
            }
            models_ab[label] = model_ab
        out_ab["delta_with_tokens_minus_baseline"] = {
            k: (out_ab["with_prototype_tokens"][k] - out_ab["baseline"][k])
            for k in ("validation_reconstruction_rmse_m", "within_preset_generation_pairwise_rmse_m",
                      "inter_preset_centroid_rmse_m")}
        out_ab["interpretation"] = ("Prototype tokens are derived from patch descriptors (side-information conditioning); "
                                    "validation reconstruction uses tokens computed from the reconstructed patch itself, so improvement (if any) "
                                    "must not be interpreted as label-free geometry inference. Generation uses mean training tokens per prescribed preset. "
                                    "Compare measured deltas; no assumed improvement.")
        out_ab["available"] = True
        ablation = out_ab
    except Exception as exc:  # pragma: no cover
        ablation = {"available": False, "error": str(exc), "traceback": traceback.format_exc()[-1500:]}
    return {"results": results, "prototype_token_ablation": ablation,
            "note": "feature discovery is unsupervised; cluster labels are cluster_NN hypotheses with source-linked provenance; prototype-token evaluation is reported as a measured ablation with explicit side-information caveat"}


def _section_causal_subsurface(cfg: dict[str, Any]) -> dict[str, Any]:
    from terrain_learning.geology.causal import default_geological_causal_graph, evaluate_causal_interventions
    from terrain_learning.geology.subsurface import LayeredSubsurfaceModel, SeparateWaterField
    out_dir = ROOT / (Path(cfg["out_dir"]) / "causal_subsurface"); out_dir.mkdir(parents=True, exist_ok=True)
    hf = _synthetic_initial(24, 10.0, seed=4, name="synthetic_causal_initial")
    g = default_geological_causal_graph()
    ivs = evaluate_causal_interventions(hf, cfg["causal"]["interventions"], graph=g, config=cfg["causal"]["config"])
    write_json(out_dir / "causal_graph.json", g.to_dict())
    write_json(out_dir / "causal_interventions.json", ivs)
    response_summary = {}
    for name, r in ivs["interventions"].items():
        response_summary[name] = {"do_node": r["do_node"], "value": r["value"],
                                  "changed_parameters": r["changed_parameters"],
                                  "response_delta": r["response_delta"],
                                  "intervention_budgets_selected": {k: r["intervention_budgets"].get(k) for k in
                                                                    ("eroded_volume_m3", "deposited_volume_m3", "mass_balance_residual_m3")}}
    # layered subsurface on real surface crop if available, else synthetic; layers always explicit prior
    if REAL_DATA:
        base = _load_region("madeira_central")
        surf = base.crop_local(1700.0, 1700.0, 2900.0, 2900.0, out_width=24, out_height=24)
        surf.metadata = {**base.metadata, "source_id": base.metadata.get("source_id"), "crop_local_box_m": [1700.0, 1700.0, 2900.0, 2900.0]}
        surface_provenance = "measured local Copernicus GLO-30 DSM crop"
    else:
        surf = _synthetic_initial(20, 10.0, seed=9, name="synthetic_subsurface_surface")
        surface_provenance = "synthetic"
    sc = cfg["subsurface"]
    sub = LayeredSubsurfaceModel.from_synthetic_priors(
        surf, thicknesses_m=sc["thicknesses_m"], material_classes=sc["material_classes"],
        names=sc["names"], uncertainty_m=10.0)
    man = sub.layers_manifest()
    write_json(out_dir / "subsurface_manifest.json", {"surface_provenance": surface_provenance, **man, **sub.field_metadata()})
    # query one column diagnostics
    cols = np.array([[0.25 * surf.extent_x, 0.5 * surf.extent_z], [0.75 * surf.extent_x, 0.5 * surf.extent_z]])
    q_summary = {}
    for ci, (x, z) in enumerate(cols):
        h0 = float(surf.sample(np.array([x]), np.array([z]))[0])
        ys = h0 + np.array([1.0, -1.5, -6.0, -18.0, -45.0])
        pts = np.column_stack([np.full(len(ys), x), ys, np.full(len(ys), z)])
        q = sub.query(pts)
        q_summary[f"column_{ci}"] = {"x": float(x), "z": float(z), "surface_height_m": h0,
                                     "probe_depths_m": (h0 - ys).tolist(),
                                     "material_class": q["material_class"].tolist(),
                                     "unit_indicators": {l.name: q[f"unit_{l.name}"].tolist() for l in sub.layers},
                                     "terrain_surface_sdf_m": q["terrain_surface_sdf"].tolist()}
    # Python multi-field TSLM export (native runtime explicitly unsupported for this kind)
    subsurf_export: dict[str, Any] = {"available": False}
    try:
        from terrain_learning.export.tslm import export_layered_subsurface_model, eval_layered_tslm, read_tslm_raw
        tslm_path = out_dir / "subsurface_layers.tslm"
        man_tslm = export_layered_subsurface_model(sub, tslm_path, "benchmark_subsurface_priors")
        probe_pts = np.column_stack([
            np.full(5, cols[0][0]), np.asarray(q_summary["column_0"]["probe_depths_m"]) * -1.0 + q_summary["column_0"]["surface_height_m"], np.full(5, cols[0][1])])
        q_model = sub.query(probe_pts)
        loaded, blocks = read_tslm_raw(tslm_path, verify=True)
        q_tslm = eval_layered_tslm(loaded, probe_pts, blocks)
        max_diff = 0.0
        for k, v in q_model.items():
            max_diff = max(max_diff, float(np.nanmax(np.abs(np.asarray(v, dtype=np.float64) - np.asarray(q_tslm[k], dtype=np.float64)))))
        subsurf_export = {
            "available": True, "path": str(tslm_path), "bytes": int(tslm_path.stat().st_size),
            "kind": loaded["kind"], "layers": len(loaded["layers"]),
            "python_eval_vs_model_max_abs": max_diff,
            "field_metadata": loaded["field_metadata"], "runtime_support": loaded["runtime_support"],
            "provenance_summary": loaded["layers_manifest"]["provenance_summary"],
            "note": "multi-field approximate layers; Python-only TSLM kind, explicitly rejected by native/Vulkan runtime",
        }
    except Exception as exc:
        subsurf_export = {"available": False, "error": str(exc), "traceback": traceback.format_exc()[-1200:]}
    # separate water semantics quick demo from synthetic land/bathy grid (always labelled)
    n = 20; px = 20.0
    xs = (np.arange(n) + 0.5) * px; X, Z = np.meshgrid(xs, xs)
    solid = np.where(X < 200.0, 10.0 + 0.1 * (200.0 - X), -5.0 - 0.5 * (X - 200.0)).astype(np.float32)
    hf_w = Heightfield(n, n, 0.0, n * px, px, 3763, solid, {"vertical_reference": "MSL", "source_id": "synthetic_water_demo"})
    wf = SeparateWaterField(hf_w, sea_level_m=0.0, ocean_mask=X >= 200.0)
    water_demo = {"manifest": wf.manifest(), "demo_provenance": "synthetic land/bathy geometry for water-field semantics",
                  "probe": wf.query(np.array([[300.0, -5.0, 100.0], [50.0, 10.0, 100.0]]))["ocean_water_inside"].tolist()}
    return {
        "causal_graph": g.inspect(), "causal_interventions": response_summary,
        "causal_note": "controlled approximate paired NPL simulations with one condition changed; graph edges are process-model/hypothesis tags, not proven causality from observations; all responses simulated",
        "subsurface": {"surface_provenance": surface_provenance, "layers_manifest": man,
                       "field_metadata": sub.field_metadata(), "column_queries": q_summary,
                       "tslm_export": subsurf_export,
                       "note": "default layers are synthetic thickness priors; surface DEM does not determine underground geology"},
        "separate_water": water_demo,
    }


def _section_transfer(cfg: dict[str, Any]) -> dict[str, Any]:
    from terrain_learning.datasets.prepare import load_region
    from terrain_learning.datasets.groundtruth import SampleSet
    from terrain_learning.datasets.conditioning import build_conditioned_samples_from_heightfield
    from terrain_learning.evaluation.transfer import adapt_to_region
    from terrain_learning.training.losses import LossConfig
    from terrain_learning.training.sampler import Sampler
    from terrain_learning.training.trainer import Trainer
    from terrain_learning.datasets.groundtruth import domain_box_for_heightfield
    tcfg = cfg["transfer"]
    out: dict[str, Any] = {"available": False}
    target = tcfg.get("target_region", "madeira_west")
    if not (PROCESSED / f"{target}.tslh").exists():
        out["note"] = f"target region cache {target}.tslh not present"
        return out
    # train small source-region model quickly from cached samples (real measured source region)
    try:
        from terrain_learning.evaluation.data import build_region_samples
        src = "madeira_central"
        hf_src = load_region(src); bmin, bmax = domain_box_for_heightfield(hf_src)
        train_s = build_region_samples(src, "train", counts={"surface": 80, "near": 45, "interior": 15, "exterior": 15, "uniform": 15},
                                       seed=0, cache_tag="earth_transfer_source", use_cache=True)
        model_cfg = merge_neural_config({"encoding": "fourier", "fourier": {"num_frequencies": 3},
                                         "mlp": {"width": 24, "depth_hidden": 2, "activation": "silu"}, "seed": 0})
        base = NeuralSdf(model_cfg, bmin, bmax)
        tr = Trainer(base, LossConfig(lambda_sdf=1.0, lambda_eikonal=0.02, lambda_normal=0.02,
                                      distance_scale=100.0, eikonal_mode="auto"),
                     {"lr": 0.01, "lr_final_factor": 0.1, "schedule": "cosine", "weight_decay": 1e-4, "grad_clip": 20.0}, seed=0)
        t0 = time.perf_counter()
        tr.train_steps(Sampler(train_s, strategy="mixed", seed=1), n_steps=50, total_steps=50,
                       batch_size=64, log_every=0)
        src_seconds = time.perf_counter() - t0
        res = adapt_to_region(base, target, support_counts=tcfg.get("support_samples"),
                              source_region=tcfg.get("source_region", "lisbon_nw"),
                              steps=int(tcfg["steps"]), batch_size=int(tcfg["batch_size"]),
                              lr=float(tcfg["lr"]), distance_scale=100.0, seed=0)
        m = res["metrics"]
        out = {
            "available": True, "source_region": src, "target_region": target,
            "zero_shot_target_region": tcfg.get("source_region", "lisbon_nw"),
            "source_model_training_seconds": float(src_seconds), "source_model_parameters": int(base.num_parameters()),
            "few_shot": m, "summary": {
                "support_samples": m["support_samples"], "adaptation_steps": m["steps"],
                "adaptation_seconds": m["train_seconds"], "seconds_per_step": m["seconds_per_step"],
                "target_heldout_block_before_wmae_m": m["before_val_weighted_mae_m"],
                "target_heldout_block_after_wmae_m": m["after_val_weighted_mae_m"],
                "target_delta_wmae_m": m["val_delta_weighted_mae_m"],
                "separate_region_zero_shot_before_m": m["target_region"]["before_weighted_mae_m"] if m.get("target_region") else None,
                "separate_region_zero_shot_after_m": m["target_region"]["after_weighted_mae_m"] if m.get("target_region") else None,
            },
            "note": "geographically disjoint support/held-out blocks; cross-region evaluation uses aligned local frames (translation), not geodetic datum conversion; report actual before/after deltas without assuming improvement",
        }
    except Exception as exc:
        out = {"available": False, "note": f"transfer experiment failed: {exc}", "traceback": traceback.format_exc()[-2000:]}
    return out


def _section_evolution(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run a tiny reproducible multi-objective evolution with naturalness objective."""
    from terrain_learning.evolution.engine import EvolutionEngine
    ecfg = load_config(ROOT / cfg["configs"]["evolution"])
    out_dir = ROOT / (Path(cfg["out_dir"]) / "evolution")
    # fresh directory for reproducible run artifacts (results/ is git-ignored)
    if out_dir.exists():
        import shutil
        shutil.rmtree(out_dir)
    t0 = time.perf_counter()
    eng = EvolutionEngine(ecfg, run_dir=out_dir)
    res = eng.run()
    elapsed = time.perf_counter() - t0
    entries = []
    for e in eng.archive.entries.values():
        m = e.metrics
        entries.append({
            "id": e.id, "generation": e.generation,
            "objective_names": list(e.objective_names), "objectives": list(e.objectives),
            "val_mae_m": m.get("val_mae_m"),
            "naturalness_error": m.get("naturalness_error"),
            "spectral_consistency_error": m.get("spectral_consistency_error"),
            "hydrological_consistency_error": m.get("hydrological_consistency_error"),
            "naturalness_available_components": m.get("naturalness_available_components"),
            "model_memory_kb": m.get("model_memory_kb"),
            "serialized_bytes": m.get("serialized_bytes"),
            "inference_us_per_point": m.get("inference_us_per_point"),
            "topology_violations": m.get("topology_violations"),
            "constraint_violations": m.get("constraint_violations"),
            "naturalness_components": m.get("naturalness_components"),
            "model_kind": m.get("model_kind"),
        })
    return {
        "config": ecfg, "run_dir": str(out_dir), "seconds": float(elapsed),
        "generations_completed": int(res.get("generations_completed", 0)),
        "generations_recorded": int(len(res.get("history", []))),
        "archive_size": int(res.get("archive_size", len(entries))),
        "failures": res.get("failures", []),
        "history": res.get("history", []),
        "archive": entries,
        "champions": {k: {"id": v.get("id"), "objectives": v.get("objectives")}
                      for k, v in (res.get("champions") or {}).items()},
        "objective_names": list(SUPPORTED := ecfg.get("objectives", [])),
        "note": ("tiny short-budget Pareto evolution demonstration (3 candidates, 1 generation) using the existing NSGA-II engine; "
                 "naturalness_error is coarse held-out-block 1 - mean available components; not a production convergence claim"),
    }


def _write_markdown(summary: dict[str, Any], path: Path) -> None:
    lines = ["# Earth System Benchmark", "",
             f"Generated: {summary['timestamp']}", "",
             "All numbers are measured by `scripts/run_earth_intelligence_benchmark.py` from the local repository/data; synthetic/simulated components are labelled explicitly.", ""]
    rec = summary.get("reconstruction_and_runtime", {})
    if rec.get("available"):
        lines += ["## Reconstruction (existing controlled real 30 m Madeira A--G run)", "",
                  f"Budget: {rec.get('budget')}", "",
                  "| model | steps | params | bytes | val wMAE (m) | height val-block MAE (m) | height RMSE (m) | normal deg | critical features |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
        for k, r in rec["results"].items():
            lines.append(f"| {k} | {r.get('gradient_steps')} | {r.get('num_parameters')} | {r.get('serialized_bytes')} | "
                         f"{r.get('validation_weighted_mae_m')} | {r.get('heightfield_val_block_mae_m')} | {r.get('heightfield_val_block_rmse_m')} | "
                         f"{r.get('normal_angle_mean_deg')} | {r.get('critical_features_within_tolerance')} |")
        lines += ["", f"A->G height-field MAE change: {rec.get('improvements_A_to_G', {}).get('heightfield_val_block_mae_change_m')} m (negative = improvement; short-budget, not converged).", ""]
        fl = rec.get("feature_aware_lod_policy")
        if fl and "components_used" in fl:
            lines += ["Feature-aware spatial LoD policy (real terrain + derived hydrology):",
                      f"- components={fl['components_used']}; hydrology={fl.get('hydrology_context')}; levels={fl.get('level_summary', {}).get('level_counts')}", ""]
    m = summary.get("multimodal", {})
    if m:
        lines += ["## Multimodal / land--ocean / catalogue", ""]
        if m.get("real_local_dem"):
            r = m["real_local_dem"]
            lines += [f"- Real local DEM: {r.get('region')} ({r.get('surface_semantics')}), {r.get('stats', {}).get('width')}x{r.get('stats', {}).get('height')} @ {r.get('stats', {}).get('pixel_size_m')} m, vertical reference `{r.get('vertical_reference')}`; quality issues: {len(r.get('quality_report', {}).get('issues', []))}.",
                      f"- Derived conditioning sample shape {r.get('sample_numeric_shape')}, valid fraction {r.get('sample_valid_fraction'):.3f}."]
        if m.get("land_ocean_demo"):
            l = m["land_ocean_demo"]
            lines += [f"- Land--ocean demo provenance: **{l['provenance']}**; zone counts: {l['zone_summary']['classes']}; separate water surface/solid seabed: {l['semantics']['ocean_water_surface_demo']} / {l['semantics']['solid_seabed_demo_m']:.1f} m."]
        c = m.get("catalogue", {})
        lines += [f"- Catalogue entries: {c.get('total_entries')} total, {len(c.get('catalogued_only', []))} catalogued-only; downloaded in this work: {c.get('really_downloaded_in_this_work')}.", ""]
    n = summary.get("npl", {})
    if n:
        lines += ["## Natural Process Learning (simulated; approximate models)", ""]
        if "real_region_initial_condition_simulation" in n:
            r = n["real_region_initial_condition_simulation"]
            lines += [f"- Real-DEM crop initial condition: mean elevation change {r['mean_change_m']:.4f} m over {r['steps']} simulated steps; mass balance residual {r['budgets']['mass_balance_residual_m3']:.4g} m^3 (tolerance {r['budgets']['mass_balance_tolerance_m3']:.4g}); provenance: {r['evolution_provenance']}."]
        for k in ("synthetic_process_dataset", "coastal_delta", "volcanic", "karst"):
            if k in n:
                b = n[k].get("budgets", {})
                lines.append(f"- {k}: budgets keys = {sorted(k for k in b if 'volume' in k or 'residual' in k)}; synthetic={n[k].get('synthetic', True)}.")
        lines.append("")
    cnd = summary.get("conditioned", {})
    if cnd:
        lines += ["## Conditioned / multi-task synthetic equal-budget comparison", "",
                  f"Dataset: {cnd['dataset']['train_samples']} train / {cnd['dataset']['val_samples']} val synthetic samples; budget {cnd['budget']['steps']} steps x batch {cnd['budget']['batch_size']}.", "",
                  "| model | params | val wMAE (m) | val MAE (m) | condition swap response (m) | train s |", "|---|---:|---:|---:|---:|---:|"]
        for k, r in cnd["results"].items():
            lines.append(f"| {k} | {r['num_parameters']} | {r['val_weighted_mae_m']:.4f} | {r['val_mae_m']:.4f} | {r['condition_swap_response_mean_abs_m']} | {r['train_seconds']:.3f} |")
        mt = cnd["results"].get("multitask_conditioned", {})
        if mt.get("masked_task_metrics"):
            lines += ["", "Masked multi-task errors (derived targets, validation): " + "; ".join(
                f"{k} MAE={v.get('mae', float('nan')):.4g} (n={v.get('samples')})" for k, v in mt["masked_task_metrics"].items())]
        lines += ["", cnd.get("honest_interpretation", ""), ""]
    tmp = summary.get("temporal", {})
    if tmp:
        lines += ["## Temporal 4D (simulated sequence, not measured history)", "",
                  "| model | params | held-out snapshot wMAE (m) | all snapshots wMAE (m) | train s |", "|---|---:|---:|---:|---:|"]
        for k, r in tmp["results"].items():
            all_w = r.get("all_snapshots_after", {})
            if isinstance(all_w, dict):
                all_w = all_w.get("weighted_mae_m")
            else:
                all_w = float(np.mean([x["weighted_mae_m"] for x in all_w])) if all_w else None
            lines.append(f"| {k} | {r['num_parameters']} | {r['held_out_weighted_mae_after_m'] if 'held_out_weighted_mae_after_m' in r else r.get('held_out_weighted_mae_after_m')} | {all_w} | {r['train_seconds']:.3f} |")
        lines += ["", f"Held-out snapshot index/time: {tmp['results']['temporal_fourier']['held_out_snapshot_index']} / {tmp['results']['temporal_fourier']['held_out_time']}; sequence provenance: simulated.", ""]
    sp = summary.get("spectral_naturalness", {})
    if sp.get("naturalness_synthetic_degradation_demo"):
        d = sp["naturalness_synthetic_degradation_demo"]
        lines += ["## Naturalness Score (perfect vs degraded real DEM crop)", "",
                  "| component | perfect score | degraded score | reference type | measured GT |", "|---|---:|---:|---|---|"]
        for k in d["component_scores_perfect"]:
            lines.append(f"| {k} | {d['component_scores_perfect'][k]} | {d['component_scores_degraded'][k]} | {d['reference_type_by_component'][k]} | {d['measured_ground_truth_by_component'][k]} |")
        lines += ["", f"Degraded aggregate (diagnostic, weights sensitive): {d.get('degraded_aggregate')}; aggregate range {d.get('degraded_sensitivity', {}).get('aggregate_range')}.", ""]
        if sp.get("real_model_naturalness"):
            lines += ["Real trained-model naturalness (held-out block, coarse surface extraction):"]
            for lab, mm in sp["real_model_naturalness"].items():
                lines.append(f"- {lab}: error={mm.get('naturalness_error')}, available={mm.get('naturalness_available_components')}, unavailable={mm.get('naturalness_unavailable_components')}")
            lines.append("")
    gen = summary.get("generative", {})
    if gen:
        lines += ["## Conditional VAE generation (synthetic only)", ""]
        for lab, r in gen["results"].items():
            if lab == "sample_figure":
                continue
            ev = r["evaluation"]
            lines.append(f"- {lab}: params={r['training']['num_parameters']}, recon RMSE={r['reconstruction_on_synthetic_train_patches']['rmse_m']:.3f} m, "
                         f"mean within-preset pairwise RMSE={ev['diversity']['mean_within_preset_pairwise_rmse_m']:.3f} m, "
                         f"mean inter-preset centroid RMSE={ev['diversity']['mean_inter_preset_centroid_rmse_m']:.3f} m, "
                         f"near-duplicate fraction={ev['memorisation'].get('near_duplicate_fraction')}, "
                         f"held-out spectral log-power MAE={r['heldout_synthetic_spectral_similarity_log_power_mae_mean']}")
        lines.append("")
    fd = summary.get("feature_discovery", {}).get("results", {})
    if fd:
        lines += ["## Natural Feature Discovery (unsupervised motifs)", ""]
        for lab, r in fd.items():
            if not r.get("available", True):
                continue
            lines.append(f"- {lab}: patches={r['patches']}, clusters={r['n_clusters']}, inertia={r['inertia']:.4g}, descriptor_dim={r['descriptor_dim']}, embedding_dim={r['embedding_dim']}, contrastive final loss={r['contrastive'].get('final_loss')}")
        lines.append("")
    cs = summary.get("causal_subsurface", {})
    if cs:
        lines += ["## Geological causal graph, interventions and subsurface semantics", ""]
        for k, r in cs.get("causal_interventions", {}).items():
            d = r["response_delta"]
            lines.append(f"- intervention `{k}={r['value']}` -> mean elevation delta {d.get('mean_elevation_m')} m, mean slope delta {d.get('mean_slope_deg')} deg, flooded fraction delta {d.get('flooded_fraction')} (simulated only).")
        lines += [f"- Subsurface layers: {[l['name'] + ':' + l['provenance'] for l in cs.get('subsurface', {}).get('layers_manifest', {}).get('layers', [])]} on surface provenance `{cs.get('subsurface', {}).get('surface_provenance')}`.",
                  f"- Separate water fields: {cs.get('separate_water', {}).get('manifest', {}).get('separate_fields')}", ""]
    tr = summary.get("transfer", {})
    if tr.get("available"):
        s = tr["summary"]
        lines += ["## Few-shot cross-region transfer (real locally cached regions)", "",
                  f"- support samples={s['support_samples']}, steps={s['adaptation_steps']}, adaptation time={s['adaptation_seconds']:.3f} s ({s['seconds_per_step']*1000:.1f} ms/step); target held-out block wMAE before={s['target_heldout_block_before_wmae_m']:.3f} after={s['target_heldout_block_after_wmae_m']:.3f} m (delta {s['target_delta_wmae_m']:.3f} m); zero-shot other region before={s['separate_region_zero_shot_before_m']} after={s['separate_region_zero_shot_after_m']}.", ""]
    # deployment distillation summary
    for label, sec in (("conditioned", summary.get("conditioned", {}).get("deployment_distillation")),
                       ("temporal", summary.get("temporal", {}).get("deployment_distillation"))):
        if sec and sec.get("available"):
            nb = sec.get("native_benchmark") or {}
            lines += [f"## Deployment distillation ({label} fixed snapshot -> TSLM neural_mlp)", "",
                      f"- TSLM `{sec.get('model_path')}`: {sec.get('serialized_bytes')} bytes, {sec.get('student_parameters')} parameters; student-vs-teacher mean abs error {sec.get('student_vs_teacher_mean_abs_m'):.4f} m; Python TSLM-vs-student max diff {sec.get('tslm_python_vs_student_max_abs_m'):.3g} m.",
                      f"- Native benchmark: backend={nb.get('backend')}, Vulkan supported={nb.get('vulkan_supported')}, GPU={nb.get('gpu_inference_cost')} us/pt, CPU={nb.get('cpu_us_per_point')} us/pt, max GPU-CPU diff={nb.get('max_abs_diff_vs_cpu')}",
                      f"- Caveat: fixed condition/time snapshot only; full conditioned/temporal graph is not natively evaluated.", ""]
    ev = summary.get("evolution", {})
    if ev:
        lines += ["## Multi-objective evolution with naturalness objective", "",
                  f"- Run directory: {ev.get('run_dir')}; recorded {ev.get('generations_recorded', ev.get('generations_completed'))} generation(s); archive {ev.get('archive_size')} entries; failures {len(ev.get('failures', []))}; elapsed {ev.get('seconds'):.2f} s.",
                  f"- Objectives: {ev.get('objective_names')}",
                  "", "| id | val wMAE (m) | naturalness error | model memory KB | serialized bytes |", "|---|---:|---:|---:|---:|"]
        for e in ev.get("archive", []):
            lines.append(f"| {e['id']} | {e.get('val_mae_m')} | {e.get('naturalness_error')} | {e.get('model_memory_kb')} | {e.get('serialized_bytes')} |")
        lines += ["", ev.get("note", ""), ""]
    lines += ["## Limitations", ""] + [f"- {x}" for x in summary.get("limitations", [])] + [""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Earth System Benchmark")
    ap.add_argument("--config", default="configs/earth_benchmark.json")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--tracked-out", default=None)
    ap.add_argument("--sections", default="", help="comma-separated subset: reconstruction,multimodal,npl,conditioned,temporal,spectral_naturalness,generative,feature_discovery,causal_subsurface,transfer,evolution")
    args = ap.parse_args()
    cfg = load_config(ROOT / args.config)
    if args.out_dir:
        cfg["out_dir"] = args.out_dir
    if args.tracked_out:
        cfg["tracked_out"] = args.tracked_out
    out_dir = ROOT / cfg["out_dir"]; out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    summary: dict[str, Any] = {
        "schema_version": 1, "name": cfg.get("name", "earth_system_benchmark"),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__},
        "config": cfg,
        "datasets": {
            "local_real_available": [p.name for p in sorted(PROCESSED.glob("*.tslh"))],
            "really_downloaded_in_this_work": [],
            "catalogue_only_examples": ["DGT tiles (account required)", "GEBCO", "EMODnet", "Portuguese geological maps", "WorldClim", "ERA5-Land", "Sentinel-2", "Landsat"],
            "synthetic_or_simulated": ["NPL process sequences", "land-ocean bathymetry demo prior", "conditional synthetic landscapes/VAE", "subsurface layer priors", "conditioned/multitask training landscapes"],
        },
        "sections_completed": [], "section_errors": {},
    }
    section_fns = {
        "reconstruction": ("reconstruction_and_runtime", _section_reconstruction_and_runtime),
        "multimodal": ("multimodal", _section_multimodal),
        "npl": ("npl", _section_npl),
        "conditioned": ("conditioned", _section_conditioned),
        "temporal": ("temporal", _section_temporal),
        "spectral_naturalness": ("spectral_naturalness", _section_spectral_naturalness),
        "generative": ("generative", _section_generative),
        "feature_discovery": ("feature_discovery", _section_feature_discovery),
        "causal_subsurface": ("causal_subsurface", _section_causal_subsurface),
        "transfer": ("transfer", _section_transfer),
        "evolution": ("evolution", _section_evolution),
    }
    wanted = [s.strip() for s in args.sections.split(",") if s.strip()] if args.sections else list(section_fns.keys())
    for sec in wanted:
        if sec not in section_fns:
            raise SystemExit(f"unknown section: {sec}")
        key, fn = section_fns[sec]
        print(f"[earth-benchmark] running {sec} ...", flush=True)
        t = time.perf_counter()
        try:
            summary[key] = fn(cfg)
            summary["sections_completed"].append(sec)
            print(f"[earth-benchmark] {sec} done in {time.perf_counter()-t:.2f}s", flush=True)
        except Exception as exc:
            tb = traceback.format_exc()
            summary["section_errors"][sec] = {"error": str(exc), "traceback": tb[-4000:]}
            print(f"[earth-benchmark] {sec} FAILED: {exc}\n{tb[-1500:]}", flush=True)
    summary["limitations"] = cfg.get("limitations", [])
    summary["total_seconds"] = time.perf_counter() - t0
    write_json(out_dir / "earth_system_benchmark.json", summary)
    _write_markdown(summary, out_dir / "earth_system_benchmark.md")
    if cfg.get("tracked_out"):
        # tracked summary is JSON; the human-readable Markdown is kept alongside
        # full artifacts under the git-ignored results/ directory.
        tp = ROOT / cfg["tracked_out"]; tp.parent.mkdir(parents=True, exist_ok=True)
        write_json(tp, summary)
    print(json.dumps({"out_dir": str(out_dir), "seconds": summary["total_seconds"],
                      "sections_completed": summary["sections_completed"],
                      "errors": {k: v["error"] for k, v in summary["section_errors"].items()}}, indent=2))
    return 0 if not summary["section_errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
