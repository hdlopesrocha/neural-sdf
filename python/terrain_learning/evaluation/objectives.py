"""Built-in measurements for optional evolutionary objectives.

Provides reproducible, explicitly-labelled measurements for GPU inference cost
(native Vulkan/CPU fallback benchmark), cross-region zero-shot generalisation
and a lightweight LoD transition-error proxy.  These are optional objectives
used only when requested; their caveats are recorded next to every value.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from ..config import ProjectPaths
from ..datasets.groundtruth import SampleSet
from ..lod.hierarchy import train_student
from ..training.metrics import eval_model, evaluate_samples

ROOT = Path(__file__).resolve().parents[3]


def measure_gpu_inference_cost(model_path: str | Path, *, points: int = 1024, repeats: int = 3,
                               run_bin: str | Path | None = None) -> dict[str, Any]:
    """Measure GPU/backend inference cost using the native benchmark tool.

    If the model architecture is unsupported by the Vulkan path or no Vulkan
    device is available, the measured CPU fallback cost is reported with
    ``vulkan_supported=False`` so the objective remains a truthful backend-cost
    measurement rather than silently pretending GPU support.
    """
    tool = Path(run_bin) if run_bin is not None else (ROOT / "bin" / "tsl-run")
    if not tool.exists():
        raise RuntimeError(f"native benchmark tool not found: {tool}")
    cmd = [str(tool), "bench", str(model_path), "--points", str(int(points)),
           "--repeats", str(int(repeats)), "--vulkan"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(f"native benchmark failed: {proc.stderr[-300:]}")
    j = json.loads(proc.stdout)
    vk = j.get("vulkan") or {}
    supported = bool(vk.get("supported"))
    initialized = bool(vk.get("initialized"))
    if supported and initialized and vk.get("gpu_us_per_point") is not None:
        cost = float(vk["gpu_us_per_point"])
        backend = "vulkan_neural_component" if j.get("kind") != "hybrid" else "vulkan_neural_residual_only"
    else:
        cost = float(j.get("cpu_us_per_point", j.get("cpu_neural_us_per_point", float("inf"))))
        backend = "cpu_fallback"
    return {
        "gpu_inference_cost": cost,
        "backend": backend,
        "vulkan_supported": supported,
        "vulkan_initialized": initialized,
        "device": vk.get("device"),
        "cpu_us_per_point": j.get("cpu_us_per_point"),
        "cpu_neural_us_per_point": j.get("cpu_neural_us_per_point"),
        "max_abs_diff_vs_cpu": vk.get("max_abs_diff_vs_cpu"),
        "note": ("For hybrid models Vulkan evaluates the neural residual only and the host adds "
                 "the symbolic base on CPU; unsupported architectures report CPU fallback cost."),
    }


def measure_cross_region_generalisation(model, region_id: str = "madeira_west", *,
                                        max_points: int = 300, seed: int = 11,
                                        align: str = "translate") -> dict[str, Any]:
    """Zero-shot cross-region weighted sample MAE on held-out region samples.

    When the model exposes domain bounds, region samples can be aligned to the
    model's local frame by rigid translation of domain centres (terrain
    regions already share metric x/z frames; vertical alignment compensates
    different elevation ranges).  Alignment preserves target SDF distances and
    is recorded in the result.
    """
    from .data import full_region_eval_samples
    from ..datasets.groundtruth import align_samples_domains
    samples = full_region_eval_samples(region_id)
    align_info: dict[str, Any] = {"mode": "none"}
    if align != "none" and hasattr(model, "bounds_min") and hasattr(model, "bounds_max"):
        samples, align_info = align_samples_domains(
            samples, getattr(model, "bounds_min"), getattr(model, "bounds_max"), mode=align)
    # Cap evaluation size deterministically while keeping all weight classes.
    sm = evaluate_samples(model, samples, max_points=int(max_points), seed=int(seed))
    return {
        "cross_region_generalisation": float(sm.get("weighted_mae_m", sm.get("mae_m"))),
        "mae_m": float(sm.get("mae_m")),
        "rmse_m": float(sm.get("rmse_m")),
        "region": region_id,
        "max_points": int(max_points),
        "alignment": align_info,
        "note": "zero-shot evaluation on a different geographic region (frame aligned by translation when bounds are available); the model was not trained on this region",
    }


def measure_lod_transition_error(teacher, train: SampleSet, val: SampleSet, *,
                                 config: dict[str, Any] | None = None,
                                 feature_weights: np.ndarray | None = None) -> dict[str, Any]:
    """Lightweight LoD transition-error proxy.

    Distils a very small student from the candidate teacher (small step budget
    for evolution speed) and measures the near-surface field disagreement
    between the two adjacent LoD levels on validation points.  This is a fast
    selection proxy, not a replacement for the full LoD ladder evaluation.
    """
    cfg = {"steps": 12, "batch_size": 32, "probe_points": 64, "width": 8, "depth_hidden": 1,
           "num_frequencies": 2, "seed": 17, "lambda_teacher": 0.5, "lr": 0.01,
           "eval_every": 12}
    cfg.update(config or {})
    student_cfg = {
        "encoding": "fourier", "fourier": {"num_frequencies": int(cfg["num_frequencies"])},
        "mlp": {"width": int(cfg["width"]), "depth_hidden": int(cfg["depth_hidden"]),
                "activation": "silu", "final_scale": 1.0},
        "seed": int(cfg["seed"]) + 31,
    }
    student, info = train_student(
        teacher, student_cfg, train, val,
        {"steps": int(cfg["steps"]), "batch_size": int(cfg["batch_size"]),
         "probe_points": int(cfg["probe_points"]), "seed": int(cfg["seed"]),
         "lambda_teacher": float(cfg["lambda_teacher"]), "lr": float(cfg["lr"]),
         "eval_every": int(cfg["eval_every"]), "eikonal_mode": "auto"},
        feature_weights=feature_weights)
    near = np.abs(val.targets) < 30.0
    idx = np.flatnonzero(near)
    if idx.size == 0:
        idx = np.arange(min(len(val), 256))
    if idx.size > 256:
        idx = np.linspace(0, idx.size - 1, 256).astype(int)
        idx = np.flatnonzero(near)[idx] if near.any() else idx
    pts = val.points[idx]
    dt = eval_model(teacher, pts).astype(np.float64)
    ds = eval_model(student, pts).astype(np.float64)
    diff = np.abs(dt - ds)
    return {
        "lod_transition_error": float(diff.mean()),
        "lod_transition_error_p95_m": float(np.percentile(diff, 95)),
        "lod_transition_error_points": int(diff.size),
        "student_steps": int(cfg["steps"]),
        "student_params": int(student.num_parameters()),
        "note": ("fast LoD transition proxy: near-surface field disagreement between the candidate "
                 "and a tiny distilled student; not a full ladder or runtime transition guarantee"),
    }


def measure_model_naturalness(model, region_id: str = "madeira_central", *,
                              nx: int = 12, nz: int = 12, include_topology: bool = False,
                              y_bounds: tuple[float, float] | None = None,
                              reference_fraction: float = 1.0, seed: int = 0,
                              levels: int = 72, iters: int = 16) -> dict[str, Any]:
    """Measure Naturalness Score components for a model on a held-out block.

    The predicted surface is extracted from the SDF evaluator on a square
    geographic block inside the region's validation box (never random sample
    leakage) and compared with the reference heightfield there.  Spectral and
    anisotropic components are statistical-reference metrics; hydrological /
    geometric / normal / curvature components use the measured reference DEM.
    ``naturalness_error`` is ``1 - mean(available component scores)`` and is
    intended only as an optional evolutionary objective; component metrics
    should be inspected alongside it.
    """
    from ..datasets.prepare import load_region
    from ..datasets.splits import get_region
    from .data import DEFAULT_VAL_BOX
    from .naturalness import evaluate_naturalness, NaturalnessConfig
    from ..training.metrics import eval_model, extract_surface_height
    from ..datasets.raster import Heightfield
    hf_full = load_region(region_id)
    reg = get_region(region_id)
    vb = tuple(float(v) for v in reg.get("default_val_box_local", DEFAULT_VAL_BOX))
    x0, z0, x1, z1 = vb
    cx, cz = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
    half = float(reference_fraction) * 0.5 * min(x1 - x0, z1 - z0)
    side = 2.0 * half
    if side <= 0:
        raise ValueError("reference_fraction must be positive")
    # square evaluation block in local metres -> square pixels for spectral analysis
    bx0 = max(0.0, cx - half); bz0 = max(0.0, cz - half)
    bx1 = min(hf_full.extent_x, bx0 + side); bz1 = min(hf_full.extent_z, bz0 + side)
    if abs((bx1 - bx0) - (bz1 - bz0)) > 1e-6:
        # adjust lower bound if clipped at domain edge
        bx0 = max(0.0, bx1 - min(bx1 - bx0, bz1 - bz0)); bz0 = max(0.0, bz1 - (bx1 - bx0))
    box = (bx0, bz0, bx1, bz1)
    nx = max(6, int(nx)); nz = max(6, int(nz))
    px = float((bx1 - bx0) / nx)
    if abs(px - (bz1 - bz0) / nz) > 1e-9:
        # choose nz so pixel size matches in x and z
        nz = max(6, int(round((bz1 - bz0) / px)))
    xs = bx0 + (np.arange(nx) + 0.5) * px
    zs = bz0 + (np.arange(nz) + 0.5) * ((bz1 - bz0) / nz)
    gx, gz = np.meshgrid(xs, zs)
    ref_vals = hf_full.sample(gx, gz).astype(np.float64)
    valid = np.isfinite(ref_vals)
    if not valid.any():
        return {"naturalness_error": 1.0, "naturalness": None, "error": "no valid reference cells in evaluation block"}
    if y_bounds is None:
        vals = ref_vals[valid]
        span = max(float(vals.max() - vals.min()), 20.0)
        y_bounds = (float(vals.min()) - 0.25 * span, float(vals.max()) + 0.35 * span)
    pred = extract_surface_height(lambda p: eval_model(model, p), gx.ravel(), gz.ravel(),
                                  float(y_bounds[0]), float(y_bounds[1]),
                                  levels=max(8, int(levels)), iters=max(1, int(iters))).reshape(nz, nx)
    hf_ref = Heightfield(nx, nz, bx0, bz1, px, hf_full.epsg, ref_vals.astype(np.float32),
                         {**hf_full.metadata, "region_id": region_id, "evaluation_block_local": list(box)})
    rep = evaluate_naturalness(pred, hf_ref, pixel_size_m=px,
                               config=NaturalnessConfig(include_aggregate=False, topology_dims=(12, 6, 12)),
                               reference_source="measured DEM reference", reference_is_measured=True,
                               compute_topology=bool(include_topology))
    core = ["geometric_accuracy", "normal_accuracy", "curvature_consistency", "spectral_similarity",
            "anisotropic_consistency", "hydrological_consistency", "topological_consistency"]
    avail = [c for c in core if rep["components"][c]["available"] and rep["components"][c]["score"] is not None]
    nat_error = float(1.0 - np.mean([rep["components"][c]["score"] for c in avail])) if avail else 1.0
    out = {
        "naturalness_error": nat_error,
        "spectral_consistency_error": (None if not rep["components"]["spectral_similarity"]["available"]
                                       else float(1.0 - rep["components"]["spectral_similarity"]["score"])),
        "hydrological_consistency_error": (None if not rep["components"]["hydrological_consistency"]["available"]
                                           else float(1.0 - rep["components"]["hydrological_consistency"]["score"])),
        "naturalness_available_components": avail,
        "naturalness_unavailable_components": rep["unavailable_components"],
        "naturalness_components": {k: {"score": rep["components"][k]["score"],
                                       "available": rep["components"][k]["available"],
                                       "reference_type": rep["components"][k]["reference_type"],
                                       "measured_ground_truth": rep["components"][k]["measured_ground_truth"]}
                                   for k in rep["component_order"]},
        "naturalness_evaluation_block_local": list(box),
        "grid": [nx, nz],
        "note": "coarse held-out-block surface extraction; naturalness_error = 1 - mean available core components; inspect components independently; synthetic/statistical-reference components flagged per component",
    }
    return out
