"""Naturalness Score: independently reported terrain-quality components.

The score is deliberately a *vector* of components, each with its own
reference source, normalization and availability status.  A single aggregate
is optional and explicitly flagged as an uncalibrated diagnostic (default
weights) with weight-sensitivity analysis; it never replaces or hides the
individual metrics.  Metrics backed by measured reference grids are kept
distinct from metrics backed by statistical reference distributions or
simulated process budgets.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from ..datasets.geomorphology import d8_flow_accumulation, d8_flow_direction
from ..datasets.raster import Heightfield
from ..spectral import spectral_similarity
from ..topology.metrics import topology_of_field

COMPONENT_NAMES = (
    "geometric_accuracy", "normal_accuracy", "curvature_consistency",
    "spectral_similarity", "anisotropic_consistency", "hydrological_consistency",
    "geological_consistency", "topological_consistency", "environmental_consistency",
    "process_consistency", "temporal_consistency", "uncertainty_calibration",
)


DEFAULT_WEIGHTS = {name: 1.0 / len(COMPONENT_NAMES) for name in COMPONENT_NAMES}


@dataclass
class NaturalnessConfig:
    # error -> score normalisation constants: score = 1 / (1 + error / scale)
    elevation_mae_scale_m: float = 5.0
    normal_angle_scale_deg: float = 15.0
    curvature_scale_1_per_m: float = 0.02
    spectral_scale: float = 0.5
    directional_scale: float = 0.5
    channel_threshold_cells: float = 12.0
    channel_tolerance_cells: int = 1
    topology_dims: tuple[int, int, int] = (14, 6, 14)
    include_aggregate: bool = False
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    sensitivity_delta: float = 0.2

    def __post_init__(self) -> None:
        for name in ("elevation_mae_scale_m", "normal_angle_scale_deg", "curvature_scale_1_per_m",
                     "spectral_scale", "directional_scale"):
            if float(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        self.weights = {k: float(v) for k, v in self.weights.items()}
        unknown = [k for k in self.weights if k not in COMPONENT_NAMES]
        if unknown:
            raise ValueError(f"unknown naturalness weight component(s): {unknown}")
        if any(v < 0 for v in self.weights.values()):
            raise ValueError("naturalness weights must be non-negative")


def _score_from_error(err: float | None, scale: float) -> float | None:
    if err is None or not np.isfinite(err):
        return None
    return float(1.0 / (1.0 + max(float(err), 0.0) / float(scale)))


def _nanmean_or_none(x: np.ndarray) -> float | None:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    return float(x.mean()) if x.size else None


def _normals(h: np.ndarray, px: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gz, gx = np.gradient(np.asarray(h, dtype=np.float64), px)
    n = np.stack([-gx, np.ones_like(h, dtype=np.float64), -gz], axis=-1)
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    return n, gx, gz


def _curvature(h: np.ndarray, px: float) -> np.ndarray:
    gz, gx = np.gradient(np.asarray(h, dtype=np.float64), px)
    gzz, gzx = np.gradient(gz, px); gxz, gxx = np.gradient(gx, px)
    return gxx + gzz


def _binary_dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    out = m.copy()
    if radius <= 0:
        return out
    h, w = m.shape
    for dj in range(-radius, radius + 1):
        for di in range(-radius, radius + 1):
            if di * di + dj * dj > radius * radius + 1:
                continue
            src = np.zeros_like(m)
            j0, j1 = max(0, -dj), min(h, h - dj)
            i0, i1 = max(0, -di), min(w, w - di)
            if j1 > j0 and i1 > i0:
                src[j0 + dj:j1 + dj, i0 + di:i1 + di] = m[j0:j1, i0:i1]
            out |= src
    return out


def _component(name: str, score: float | None, *, error: float | None = None,
               reference_type: str = "unavailable", measured_ground_truth: bool = False,
               available: bool | None = None, details: dict[str, Any] | None = None,
               note: str = "") -> dict[str, Any]:
    avail = (score is not None and np.isfinite(score)) if available is None else bool(available)
    if score is not None and np.isfinite(score):
        score = float(np.clip(score, 0.0, 1.0))
    else:
        score = None
    return {
        "name": name, "available": bool(avail), "score": score,
        "higher_is_better": True, "error": None if error is None or not np.isfinite(error) else float(error),
        "reference_type": reference_type,
        "measured_ground_truth": bool(measured_ground_truth),
        "details": details or {}, "note": note,
    }


def _topology_score(ref_h: np.ndarray, pred_h: np.ndarray, px: float, dims: tuple[int, int, int],
                    valid: np.ndarray) -> tuple[float | None, dict[str, Any]]:
    finite = valid & np.isfinite(ref_h) & np.isfinite(pred_h)
    if not finite.any():
        return None, {"status": "no data"}
    hmin = float(min(np.nanmin(ref_h[finite]), np.nanmin(pred_h[finite])))
    hmax = float(max(np.nanmax(ref_h[finite]), np.nanmax(pred_h[finite])))
    pad = max(1.0, 0.1 * (hmax - hmin + 1e-6))
    H, W = ref_h.shape

    def field_fn(h):
        def f(p):
            p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
            # nearest/bilinear sample on grid local coordinates x,z
            u = np.clip(p[:, 0] / px - 0.5, 0.0, W - 1.0)
            v = np.clip(p[:, 2] / px - 0.5, 0.0, H - 1.0)
            i0 = np.floor(u).astype(int); j0 = np.floor(v).astype(int)
            i1 = np.minimum(i0 + 1, W - 1); j1 = np.minimum(j0 + 1, H - 1)
            fx = u - i0; fz = v - j0
            hh = np.where(np.isfinite(h), h, np.nan)
            vals = np.stack([hh[j0, i0], hh[j0, i1], hh[j1, i0], hh[j1, i1]], axis=1)
            wt = np.stack([(1 - fx) * (1 - fz), fx * (1 - fz), (1 - fx) * fz, fx * fz], axis=1)
            ok = np.isfinite(vals); ws = np.where(ok, wt, 0.0).sum(axis=1)
            hs = np.where(ws > 1e-8, np.where(ok, wt * vals, 0.0).sum(axis=1) / np.maximum(ws, 1e-30), np.nan)
            # treat uncovered as outside/far from surface but finite
            hs = np.where(np.isfinite(hs), hs, hmin - pad)
            return p[:, 1] - hs
        return f
    bmin = np.array([0.0, hmin - pad, 0.0]); bmax = np.array([W * px, hmax + pad, H * px])
    try:
        tr = topology_of_field(field_fn(ref_h), bmin, bmax, dims)
        tp = topology_of_field(field_fn(pred_h), bmin, bmax, dims)
    except Exception as exc:  # pragma: no cover
        return None, {"status": f"error: {exc}"}
    keys = ("components", "cavities", "euler_characteristic", "tunnels")
    matches = {k: int(tr[k]) == int(tp[k]) for k in keys}
    score = float(sum(matches.values())) / len(keys)
    return score, {"reference": {k: tr[k] for k in keys}, "prediction": {k: tp[k] for k in keys},
                   "per_metric_match": matches, "dims": list(dims),
                   "note": "voxel topology agreement on a common coarse occupancy grid"}


def _channels_from_heightfield(hf: Heightfield, threshold: float) -> dict[str, np.ndarray]:
    H = np.asarray(hf.data, dtype=np.float64)
    valid = np.isfinite(H)
    direction = d8_flow_direction(hf, valid_mask=valid)
    flow = d8_flow_accumulation(direction, valid, pixel_size_m=hf.pixel_size)
    return {"direction": direction, "accumulation": flow["accumulation_cells"],
            "channel_mask": valid & (flow["accumulation_cells"] >= float(threshold)), "valid": valid}


def temporal_consistency_metrics(sequence: Sequence[np.ndarray], times: Sequence[float] | None = None,
                                 mass_tolerance_fraction: float = 0.05) -> dict[str, Any]:
    """Process-based temporal plausibility metrics for a simulated/observed
    sequence (plausibility only unless truth exists; caller labels source)."""
    snaps = [np.asarray(s, dtype=np.float64) for s in sequence]
    if len(snaps) < 2:
        raise ValueError("temporal consistency requires at least two snapshots")
    shape = snaps[0].shape
    if any(s.shape != shape for s in snaps):
        raise ValueError("all sequence snapshots must share a shape")
    valid = np.isfinite(snaps[0])
    for s in snaps:
        valid &= np.isfinite(s)
    if not valid.any():
        return {"available": False, "status": "no valid cells"}
    ts = np.asarray(times, dtype=np.float64) if times is not None else np.arange(len(snaps), dtype=np.float64)
    if len(ts) != len(snaps) or np.any(np.diff(ts) <= 0):
        raise ValueError("times must be strictly increasing and match sequence length")
    # second-difference roughness normalised by first-difference magnitude
    d1 = [snaps[i + 1][valid] - snaps[i][valid] for i in range(len(snaps) - 1)]
    jumps = np.array([float(np.sqrt(np.mean(d ** 2))) for d in d1])
    d2 = []
    for i in range(len(d1) - 1):
        d2.append(float(np.sqrt(np.mean(((d1[i + 1] / (ts[i + 2] - ts[i + 1])) -
                                         (d1[i] / (ts[i + 1] - ts[i]))) ** 2))))
    roughness = float(np.mean(d2) / max(np.mean(jumps), 1e-12)) if d2 else 0.0
    total_change = float(abs(np.nansum(snaps[-1][valid] - snaps[0][valid])))
    # mass/volume change accounting if provided by budgets is handled in process component;
    # here we report path smoothness (lower roughness is smoother, not necessarily more accurate)
    return {"available": True, "step_rms_change": jumps, "second_difference_roughness": roughness,
            "total_delta_elevation_sum_m": total_change,
            "plausibility_only": True,
            "note": "temporal smoothness/plausibility metric; measured history required to claim temporal accuracy"}


def evaluate_naturalness(pred: Heightfield | np.ndarray, reference: Heightfield | np.ndarray, *,
                         pixel_size_m: float | None = None,
                         config: NaturalnessConfig | dict[str, Any] | None = None,
                         reference_source: str = "reference_heightfield",
                         reference_is_measured: bool = False,
                         geology_pred: np.ndarray | None = None,
                         geology_reference: np.ndarray | None = None,
                         geology_source: str = "unspecified",
                         environment_pred: np.ndarray | dict[str, Any] | None = None,
                         environment_reference: np.ndarray | dict[str, Any] | None = None,
                         environment_source: str = "unspecified",
                         process_budgets: dict[str, Any] | None = None,
                         process_source: str = "simulated_process",
                         temporal_sequence: Sequence[np.ndarray] | None = None,
                         temporal_times: Sequence[float] | None = None,
                         temporal_source: str = "simulated_sequence",
                         uncertainty: dict[str, Any] | None = None,
                         compute_topology: bool = True) -> dict[str, Any]:
    """Evaluate all Naturalness Score components on a predicted heightfield.

    Components requiring missing labels (geology, environment, process,
    temporal, uncertainty) are returned as ``available=False, score=None``
    rather than fabricated.
    """
    cfg = config if isinstance(config, NaturalnessConfig) else NaturalnessConfig(**(config or {}))
    def _arr(x):
        if isinstance(x, Heightfield):
            return np.asarray(x.data, dtype=np.float64), float(x.pixel_size)
        return np.asarray(x, dtype=np.float64), pixel_size_m
    ph, pxp = _arr(pred); rh, pxr = _arr(reference)
    if pxp is None or pxr is None:
        raise ValueError("pixel_size_m required for array inputs")
    if ph.shape != rh.shape:
        raise ValueError(f"prediction and reference shapes differ: {ph.shape} vs {rh.shape}")
    if abs(pxp - pxr) > 1e-9:
        raise ValueError("prediction and reference pixel sizes must match")
    px = float(pxp)
    valid = np.isfinite(ph) & np.isfinite(rh)
    components: dict[str, dict[str, Any]] = {}
    ref_label = "measured" if reference_is_measured else reference_source

    # 1. geometric accuracy (heightfield surface error)
    if valid.any():
        err = ph[valid] - rh[valid]
        mae = float(np.mean(np.abs(err))); rmse = float(np.sqrt(np.mean(err ** 2)))
        components["geometric_accuracy"] = _component(
            "geometric_accuracy", _score_from_error(mae, cfg.elevation_mae_scale_m),
            error=mae, reference_type=ref_label, measured_ground_truth=reference_is_measured,
            details={"height_mae_m": mae, "height_rmse_m": rmse, "p95_abs_m": float(np.percentile(np.abs(err), 95)),
                     "normalisation": f"1/(1+MAE/{cfg.elevation_mae_scale_m} m)", "valid_fraction": float(valid.mean())})
    else:
        components["geometric_accuracy"] = _component("geometric_accuracy", None, reference_type=ref_label,
                                                       measured_ground_truth=reference_is_measured,
                                                       available=False, note="no overlapping valid cells")

    # 2. normal accuracy
    if valid.any():
        nr, gxr, gzr = _normals(rh, px); npred, gxp, gzp = _normals(ph, px)
        # exclude one-cell border where gradients are one-sided
        inner = valid.copy(); inner[0, :] = inner[-1, :] = False; inner[:, 0] = inner[:, -1] = False
        if not inner.any():
            inner = valid
        dot = np.sum(nr * npred, axis=-1)
        ang = np.degrees(np.arccos(np.clip(dot[inner], -1.0, 1.0)))
        mean_ang = float(ang.mean())
        score = float(max(0.0, 1.0 - mean_ang / 90.0))
        components["normal_accuracy"] = _component(
            "normal_accuracy", score, error=mean_ang, reference_type=ref_label,
            measured_ground_truth=reference_is_measured,
            details={"normal_angle_mean_deg": mean_ang, "normal_angle_p95_deg": float(np.percentile(ang, 95)),
                     "normalisation": "max(0, 1 - mean_angle_deg/90)"})
    else:
        components["normal_accuracy"] = _component("normal_accuracy", None, reference_type=ref_label, available=False)

    # 3. curvature consistency
    if valid.any():
        cr = _curvature(rh, px); cp = _curvature(ph, px)
        inner = valid.copy(); inner[0, :] = inner[-1, :] = False; inner[:, 0] = inner[:, -1] = False
        if not inner.any():
            inner = valid
        cerr = float(np.mean(np.abs(cp[inner] - cr[inner])))
        components["curvature_consistency"] = _component(
            "curvature_consistency", _score_from_error(cerr, cfg.curvature_scale_1_per_m), error=cerr,
            reference_type=ref_label, measured_ground_truth=reference_is_measured,
            details={"mean_abs_laplacian_error_1_per_m": cerr,
                     "reference_curvature_interp": "mean of gxx+gzz",
                     "normalisation": f"1/(1+err/{cfg.curvature_scale_1_per_m})"})
    else:
        components["curvature_consistency"] = _component("curvature_consistency", None, reference_type=ref_label, available=False)

    # 4 & 5. spectral and anisotropic consistency
    if ph.shape[0] >= 6 and ph.shape[1] >= 6 and np.isfinite(ph).sum() >= 16:
        sim = spectral_similarity(rh, ph, px)
        base = {"log_radial_power_mae": sim["log_radial_power_mae"],
                "radial_power_correlation": sim["radial_power_correlation"],
                "wavelet_detail_l1": sim["wavelet_detail_l1"],
                "variogram_relative_difference": sim["variogram_relative_difference"],
                "fractal_dimension_real": sim["fractal_dimension_real"],
                "fractal_dimension_pred": sim["fractal_dimension_pred"],
                "resolved_bins": sim["resolved_bins"]}
        components["spectral_similarity"] = _component(
            "spectral_similarity", _score_from_error(sim["log_radial_power_mae"], cfg.spectral_scale),
            error=sim["log_radial_power_mae"], reference_type="statistical_reference_spectrum",
            measured_ground_truth=False,
            details={**base, "reference_grid_source": ref_label,
                     "normalisation": f"1/(1+log_radial_power_mae/{cfg.spectral_scale})"})
        aniso_err = float(sim["anisotropy_difference"] + sim["directional_energy_l1"])
        components["anisotropic_consistency"] = _component(
            "anisotropic_consistency", _score_from_error(aniso_err, cfg.directional_scale), error=aniso_err,
            reference_type="statistical_reference_spectrum", measured_ground_truth=False,
            details={"anisotropy_difference": sim["anisotropy_difference"],
                     "directional_energy_l1": sim["directional_energy_l1"],
                     "dominant_direction_real_rad": sim["dominant_direction_real_rad"],
                     "dominant_direction_pred_rad": sim["dominant_direction_pred_rad"],
                     "normalisation": f"1/(1+(anisotropy_diff+dir_L1)/{cfg.directional_scale})"})
    else:
        for nm in ("spectral_similarity", "anisotropic_consistency"):
            components[nm] = _component(nm, None, reference_type="statistical_reference_spectrum",
                                        measured_ground_truth=False, available=False,
                                        note="grid too small for resolved spectral analysis")

    # 6. hydrological consistency (D8 channel network agreement over valid cells)
    if valid.any() and ph.shape[0] >= 4 and ph.shape[1] >= 4:
        # Fill missing cells with reference for hydrology only where prediction missing?
        # Compute only where both finite; missing prediction cells are invalid for D8.
        hf_ref = Heightfield(ph.shape[1], ph.shape[0], 0.0, ph.shape[0] * px, px, 0, rh.astype(np.float32), {})
        hf_pred = Heightfield(ph.shape[1], ph.shape[0], 0.0, ph.shape[0] * px, px, 0, ph.astype(np.float32), {})
        hyd_r = _channels_from_heightfield(hf_ref, cfg.channel_threshold_cells)
        hyd_p = _channels_from_heightfield(hf_pred, cfg.channel_threshold_cells)
        both_valid = hyd_r["valid"] & hyd_p["valid"]
        mr = hyd_r["channel_mask"] & both_valid; mp = hyd_p["channel_mask"] & both_valid
        if both_valid.sum() >= 4:
            tol = max(0, int(cfg.channel_tolerance_cells))
            match_r = (mr & _binary_dilate(mp, tol)).sum()
            match_p = (mp & _binary_dilate(mr, tol)).sum()
            precision = float(match_p / max(int(mp.sum()), 1)) if mp.any() else (1.0 if not mr.any() else 0.0)
            recall = float(match_r / max(int(mr.sum()), 1)) if mr.any() else (1.0 if not mp.any() else 0.0)
            f1 = float(2 * precision * recall / max(precision + recall, 1e-12))
            # exact flow direction agreement among both-valid cells (diagnostic)
            flow_agree = float(np.mean(hyd_r["direction"][both_valid] == hyd_p["direction"][both_valid]))
            components["hydrological_consistency"] = _component(
                "hydrological_consistency", f1, error=float(1.0 - f1), reference_type=ref_label,
                measured_ground_truth=reference_is_measured,
                details={"channel_precision_tol": precision, "channel_recall_tol": recall,
                         "channel_f1_tol": f1, "channel_jaccard_exact": float(
                             (mr & mp).sum() / max((mr | mp).sum(), 1)),
                         "flow_direction_agreement_exact": flow_agree,
                         "channel_threshold_cells": cfg.channel_threshold_cells,
                         "tolerance_cells": tol, "valid_cells": int(both_valid.sum()),
                         "normalisation": "channel F1 with spatial tolerance; no drainage claim where invalid"})
        else:
            components["hydrological_consistency"] = _component(
                "hydrological_consistency", None, reference_type=ref_label, available=False,
                measured_ground_truth=reference_is_measured, note="insufficient overlapping valid cells for D8")
    else:
        components["hydrological_consistency"] = _component("hydrological_consistency", None, reference_type=ref_label,
                                                             available=False)

    # 7. geological consistency (requires observed/prior geological labels)
    if geology_pred is not None and geology_reference is not None:
        gp = np.asarray(geology_pred); gr = np.asarray(geology_reference)
        if gp.shape != gr.shape or gp.shape != ph.shape:
            raise ValueError("geology arrays must match prediction/reference shape")
        m = valid & np.isfinite(gp) & np.isfinite(gr)
        if m.any():
            agree = float(np.mean(np.round(gp[m]) == np.round(gr[m])))
            components["geological_consistency"] = _component(
                "geological_consistency", agree, error=float(1 - agree),
                reference_type=f"{geology_source}; measured_ground_truth={str(geology_source).lower()=='measured'}",
                measured_ground_truth=str(geology_source).lower() == "measured",
                details={"label_agreement": agree, "valid_cells": int(m.sum()),
                         "normalisation": "categorical agreement on valid cells",
                         "warning": "geological map labels are not exact 3D subsurface truth; labels may be priors"})
        else:
            components["geological_consistency"] = _component("geological_consistency", None, reference_type=geology_source, available=False)
    else:
        components["geological_consistency"] = _component(
            "geological_consistency", None, reference_type="unavailable", available=False,
            note="no geological labels supplied; DEM surface alone cannot establish underground geology")

    # 8. topological consistency
    if compute_topology and valid.any():
        score, det = _topology_score(rh, ph, px, tuple(cfg.topology_dims), valid)
        components["topological_consistency"] = _component(
            "topological_consistency", score, error=None if score is None else float(1 - score),
            reference_type=ref_label, measured_ground_truth=reference_is_measured,
            details=det, note="coarse voxel topology agreement; resolution sensitivity not certified here")
    else:
        components["topological_consistency"] = _component("topological_consistency", None, reference_type=ref_label,
                                                            available=False, note="topology disabled or no data")

    # 9. environmental consistency (optional labels or metrics)
    if environment_pred is not None and environment_reference is not None:
        if isinstance(environment_pred, dict) and isinstance(environment_reference, dict):
            errs = {}
            scores = []
            for k, rv in environment_reference.items():
                if k not in environment_pred:
                    continue
                pv = np.asarray(environment_pred[k], dtype=np.float64); rvv = np.asarray(rv, dtype=np.float64)
                m = np.isfinite(pv) & np.isfinite(rvv)
                if not m.any():
                    continue
                rmse = float(np.sqrt(np.mean((pv[m] - rvv[m]) ** 2)))
                errs[k] = rmse
                scores.append(1.0 / (1.0 + rmse))
            if scores:
                components["environmental_consistency"] = _component(
                    "environmental_consistency", float(np.mean(scores)), error=float(1 - np.mean(scores)),
                    reference_type=environment_source, measured_ground_truth=str(environment_source).lower() == "measured",
                    details={"per_variable_rmse": errs, "note": "normalisation varies by variable; inspect per-variable errors"})
            else:
                components["environmental_consistency"] = _component("environmental_consistency", None, reference_type=environment_source, available=False)
        else:
            ep = np.asarray(environment_pred); er = np.asarray(environment_reference)
            if ep.shape != er.shape:
                raise ValueError("environment arrays must match shapes")
            m = np.isfinite(ep) & np.isfinite(er)
            if str(environment_source).lower() in ("categorical", "landcover", "geology", "biome"):
                agree = float(np.mean(np.round(ep[m]) == np.round(er[m]))) if m.any() else float("nan")
                components["environmental_consistency"] = _component(
                    "environmental_consistency", agree, error=float(1 - agree) if np.isfinite(agree) else None,
                    reference_type=environment_source, measured_ground_truth=str(environment_source).lower() == "measured",
                    details={"agreement": agree, "valid_cells": int(m.sum())})
            else:
                rmse = float(np.sqrt(np.mean((ep[m] - er[m]) ** 2))) if m.any() else float("nan")
                components["environmental_consistency"] = _component(
                    "environmental_consistency", 1.0 / (1.0 + rmse) if np.isfinite(rmse) else None,
                    error=rmse, reference_type=environment_source,
                    measured_ground_truth=str(environment_source).lower() == "measured",
                    details={"rmse": rmse, "normalisation": "1/(1+rmse) in native units"})
    else:
        components["environmental_consistency"] = _component(
            "environmental_consistency", None, reference_type="unavailable", available=False,
            note="no environmental prediction/reference labels supplied")

    # 10. physical process consistency (from NPL budgets / process checks)
    if process_budgets:
        budget_err = process_budgets.get("mass_balance_residual_m3")
        tol = process_budgets.get("mass_balance_tolerance_m3")
        vol_res = process_budgets.get("volume_accounting_residual_m3")
        notes = []
        score_parts = []
        if budget_err is not None:
            tol_v = float(tol) if tol is not None else max(1.0, abs(float(process_budgets.get("initial_volume_m3", 1.0))) * 1e-6)
            rel = abs(float(budget_err)) / max(tol_v, 1e-9)
            score_parts.append(1.0 / (1.0 + rel))
            notes.append({"mass_balance_residual_m3": float(budget_err), "tolerance_m3": tol_v,
                          "relative_to_tolerance": float(rel)})
        if vol_res is not None:
            scale_v = max(1.0, abs(float(process_budgets.get("river_sediment_supply_m3", 0.0))) +
                          abs(float(process_budgets.get("wave_eroded_volume_m3", 0.0))))
            relv = abs(float(vol_res)) / scale_v
            score_parts.append(1.0 / (1.0 + 5.0 * relv))
            notes.append({"volume_accounting_residual_m3": float(vol_res), "relative": float(relv)})
        if "water_input_proxy_m3" in process_budgets:
            notes.append({"water_budget": "rainfall/runoff volume proxy only; no SWE water balance claimed"})
        if score_parts:
            score_p = float(np.mean(score_parts))
            components["process_consistency"] = _component(
                "process_consistency", score_p, error=float(1 - score_p), reference_type=process_source,
                measured_ground_truth=False,
                details={"budget_checks": notes, "normalisation": "inverse residual/tolerance",
                         "note": "process consistency uses simulated budgets/approximate models, not measured physical truth"})
        else:
            components["process_consistency"] = _component("process_consistency", None, reference_type=process_source,
                                                            available=False, note="no recognised mass/volume budget keys")
    else:
        components["process_consistency"] = _component(
            "process_consistency", None, reference_type="unavailable", available=False,
            note="no process budgets/constraints supplied")

    # 11. temporal consistency
    if temporal_sequence is not None:
        tm = temporal_consistency_metrics(temporal_sequence, temporal_times)
        if tm.get("available"):
            # smooth path score in [0,1]: roughness ratio 0 -> 1
            r = float(tm["second_difference_roughness"])
            score_t = 1.0 / (1.0 + r ** 2)
            components["temporal_consistency"] = _component(
                "temporal_consistency", score_t, error=r, reference_type=temporal_source,
                measured_ground_truth=False,
                details={**tm, "normalisation": "1/(1+second_difference_roughness^2)",
                         "note": "temporal plausibility/smoothness only; no measured-history accuracy is implied"})
        else:
            components["temporal_consistency"] = _component("temporal_consistency", None, reference_type=temporal_source,
                                                             available=False, note=tm.get("status", "unavailable"))
    else:
        components["temporal_consistency"] = _component(
            "temporal_consistency", None, reference_type="unavailable", available=False,
            note="no temporal sequence supplied")

    # 12. uncertainty calibration (empirical; never a guaranteed bound)
    if uncertainty is not None:
        if "residuals" in uncertainty and ("sigma" in uncertainty or "predicted_sigma" in uncertainty):
            res = np.abs(np.asarray(uncertainty["residuals"], dtype=np.float64).reshape(-1))
            sig = np.asarray(uncertainty.get("sigma", uncertainty.get("predicted_sigma")), dtype=np.float64).reshape(-1)
            if res.shape != sig.shape or res.size < 2:
                raise ValueError("uncertainty residuals and sigma must share length >= 2")
            target = float(uncertainty.get("target_coverage", 0.9))
            # empirical coverage at target z (normal approx) and calibration error
            try:
                from math import erf, sqrt
                # inverse normal via binary search (stdlib only)
                lo, hi = 0.0, 8.0
                for _ in range(80):
                    mid = 0.5 * (lo + hi)
                    cdf = 0.5 * (1.0 + erf(mid / math.sqrt(2.0)))
                    if cdf < (0.5 + 0.5 * target):
                        lo = mid
                    else:
                        hi = mid
                z = 0.5 * (lo + hi)
            except Exception:
                z = 1.6448536269514722
            interval = z * sig
            cov = float(np.mean(res <= interval))
            # interval width penalty relative to residual quantile
            q = float(np.quantile(res, target))
            width_mean = float(np.mean(interval))
            sharpness = float(q / max(width_mean, 1e-12))
            cal_score = float(max(0.0, 1.0 - abs(cov - target)) * min(1.0, sharpness))
            components["uncertainty_calibration"] = _component(
                "uncertainty_calibration", cal_score, error=float(abs(cov - target)),
                reference_type="empirical_validation_residuals", measured_ground_truth=False,
                details={"target_coverage": target, "achieved_coverage": cov,
                         "mean_interval_width": width_mean, "residual_quantile": q,
                         "sharpness_ratio": sharpness, "points": int(res.size),
                         "normalisation": "(1-|coverage-target|)*min(1, residual_quantile/interval_width)",
                         "note": "empirical calibration proxy on supplied residuals; not a guaranteed confidence bound"})
        else:
            components["uncertainty_calibration"] = _component(
                "uncertainty_calibration", None, reference_type="empirical_validation_residuals",
                available=False, note="uncertainty dict requires residuals and sigma")
    else:
        components["uncertainty_calibration"] = _component(
            "uncertainty_calibration", None, reference_type="unavailable", available=False,
            note="no uncertainty residuals/sigma supplied")

    # ensure all named components present
    for nm in COMPONENT_NAMES:
        if nm not in components:
            components[nm] = _component(nm, None, available=False)

    available = [nm for nm in COMPONENT_NAMES if components[nm]["available"] and components[nm]["score"] is not None]
    missing = [nm for nm in COMPONENT_NAMES if nm not in available]
    weighted_scores = {nm: components[nm]["score"] * float(cfg.weights.get(nm, 0.0)) for nm in available}
    wsum = sum(float(cfg.weights.get(nm, 0.0)) for nm in available)
    aggregate = float(sum(weighted_scores.values()) / wsum) if wsum > 0 else None
    result: dict[str, Any] = {
        "components": components, "component_order": list(COMPONENT_NAMES),
        "available_components": available, "unavailable_components": missing,
        "reference_source": ref_label, "reference_is_measured": bool(reference_is_measured),
        "pixel_size_m": px, "grid_shape": list(ph.shape),
        "aggregate": None, "aggregate_weights": copy.deepcopy(cfg.weights),
        "aggregate_diagnostic_only": True,
        "aggregate_note": "aggregate is an uncalibrated diagnostic over available components with user weights; component metrics must be inspected independently",
    }
    if cfg.include_aggregate and aggregate is not None:
        # sensitivity: +/- delta on one weight at a time and leave-one-out
        sensitivity = []
        base_weights = dict(cfg.weights)
        total_w = sum(float(base_weights.get(nm, 0.0)) for nm in available)
        for nm in available:
            for direction, factor in (("increase", 1.0 + cfg.sensitivity_delta), ("decrease", max(0.0, 1.0 - cfg.sensitivity_delta))):
                w2 = dict(base_weights)
                w2[nm] = max(0.0, w2.get(nm, 0.0) * factor)
                sw = sum(w2[x] for x in available)
                val = sum(components[x]["score"] * w2[x] for x in available) / sw if sw > 0 else None
                sensitivity.append({"component": nm, "perturbation": direction,
                                    "weight": w2[nm], "aggregate": val,
                                    "delta_from_base": None if val is None else float(val - aggregate)})
        loo = {}
        for nm in available:
            rest = [x for x in available if x != nm]
            sw = sum(base_weights.get(x, 0.0) for x in rest)
            loo[nm] = float(sum(components[x]["score"] * base_weights[x] for x in rest) / sw) if sw > 0 else None
        result["aggregate"] = aggregate
        result["sensitivity"] = {"delta": cfg.sensitivity_delta, "single_weight_perturbations": sensitivity,
                                 "leave_one_out": loo,
                                 "aggregate_range": [min([aggregate] + [s["aggregate"] for s in sensitivity if s["aggregate"] is not None]),
                                                     max([aggregate] + [s["aggregate"] for s in sensitivity if s["aggregate"] is not None])] if sensitivity else [aggregate, aggregate]}
    return result


def naturalness_to_flat_metrics(report: dict[str, Any]) -> dict[str, Any]:
    """Flatten component scores into a JSON-friendly summary for benchmarks."""
    out: dict[str, Any] = {"available_components": report["available_components"],
                           "unavailable_components": report["unavailable_components"],
                           "aggregate": report.get("aggregate"),
                           "aggregate_diagnostic_only": True}
    for nm in report["component_order"]:
        c = report["components"][nm]
        out[nm] = {"available": c["available"], "score": c["score"], "error": c["error"],
                   "reference_type": c["reference_type"], "measured_ground_truth": c["measured_ground_truth"]}
    return out


def naturalness_from_model_surface(eval_fn: Callable[[np.ndarray], np.ndarray], reference: Heightfield,
                                   *, nx: int = 28, nz: int = 28, y_bounds: tuple[float, float] | None = None,
                                   levels: int = 64, iters: int = 16, **kwargs: Any) -> dict[str, Any]:
    """Extract a heightfield surface from an SDF evaluator and score it."""
    from ..training.metrics import extract_surface_height
    xs = (np.arange(nx) + 0.5) * (reference.extent_x / nx)
    zs = (np.arange(nz) + 0.5) * (reference.extent_z / nz)
    gx, gz = np.meshgrid(xs, zs)
    if y_bounds is None:
        vals = reference.data[np.isfinite(reference.data)]
        lo, hi = float(vals.min()), float(vals.max())
        span = max(hi - lo, 20.0)
        y_bounds = (lo - 0.2 * span, hi + 0.3 * span)
    pred = extract_surface_height(eval_fn, gx.ravel(), gz.ravel(), float(y_bounds[0]), float(y_bounds[1]),
                                  levels=levels, iters=iters).reshape(nz, nx)
    # Reference sampled at the exact extracted surface grid; Heightfield.pixel_size differs
    ref_sampled = reference.sample(gx, gz).astype(np.float32)
    px_x = float(xs[1] - xs[0]) if nx > 1 else float(reference.pixel_size)
    px_z = float(zs[1] - zs[0]) if nz > 1 else float(reference.pixel_size)
    if abs(px_x - px_z) > 1e-6:
        raise ValueError("naturalness grid requires square pixels")
    hf_ref = Heightfield(nx, nz, reference.origin_e, reference.origin_n + (reference.extent_z - nz * px_x),
                         px_x, reference.epsg, ref_sampled, reference.metadata)
    return evaluate_naturalness(pred, hf_ref, pixel_size_m=px_x, **kwargs)
