"""Empirical, calibrated uncertainty estimation for exported TSLM models.

The implementation is a deterministic weight-perturbation ensemble evaluated on
the exported TSLM file (neural/hybrid models perturb float32 weight blocks;
symbolic-only models perturb numeric graph parameters).  Ensemble dispersion
is calibrated on validation residuals with a split-conformal-style quantile
scale so that the reported uncertainty is explicitly tied to observed held-out
error coverage.  It is an empirical proxy, never a certified error bound.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import numpy as np

from ..datasets.field_types import infer_field_classes
from ..export.tslm import eval_tslm, read_tslm_raw


def _perturb_blocks(blocks: dict[str, np.ndarray], rng: np.random.Generator, rel: float) -> dict[str, np.ndarray]:
    out = {}
    for name, arr in blocks.items():
        a = np.asarray(arr)
        if a.dtype.kind == "f" and (name.startswith("mlp.layer") or name == "hash.table") and a.size:
            scale = float(np.sqrt(np.mean(a.astype(np.float64) ** 2))) * float(rel)
            out[name] = (a.astype(np.float64) + rng.normal(0.0, max(scale, 1e-12), size=a.shape)).astype(a.dtype)
        else:
            out[name] = a.copy()
    return out


def _perturb_graph(graph: dict[str, Any], rng: np.random.Generator, rel: float) -> dict[str, Any]:
    g = copy.deepcopy(graph)

    def perturb(v):
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)):
            return float(v) * (1.0 + float(rng.normal(0.0, rel)))
        if isinstance(v, list):
            return [perturb(x) for x in v]
        return v

    for node in g.get("nodes", []):
        params = node.get("params")
        if isinstance(params, dict):
            for key in list(params.keys()):
                if key in ("name", "version", "args", "rotation"):
                    continue
                params[key] = perturb(params[key])
    return g


def calibrated_ensemble_from_predictions(predictions: np.ndarray, residuals: np.ndarray, *,
                                         target_coverage: float = 0.9,
                                         max_calibration_points: int = 384) -> dict[str, Any]:
    """Calibrate dispersion of an existing ensemble (array [members, N]) on
    validation residual quantiles (split-conformal-style scale)."""
    arr = np.asarray(predictions, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 2:
        raise ValueError("predictions must have shape [members>=1, N>=2]")
    res = np.abs(np.asarray(residuals, dtype=np.float64).reshape(-1))
    if res.shape[0] != arr.shape[1]:
        raise ValueError("predictions and residuals length mismatch")
    n = arr.shape[1]
    if n > max_calibration_points:
        sel = np.linspace(0, n - 1, max_calibration_points).astype(int)
        arr, res = arr[:, sel], res[sel]
    raw_std = arr.std(axis=0)
    coverage = float(np.clip(target_coverage, 0.05, 0.999))
    q_res = float(np.quantile(res, coverage))
    q_std = float(np.quantile(raw_std, coverage))
    scale = q_res / max(q_std, 1e-12)
    cal_std = raw_std * scale
    return {
        "uncertainty_m": float(np.mean(cal_std)),
        "mean_raw_std_m": float(np.mean(raw_std)),
        "calibration_scale": float(scale),
        "target_coverage": coverage,
        "residual_quantile_m": q_res,
        "raw_std_quantile_m": q_std,
        "achieved_residual_within_1sigma_fraction": float(np.mean(res <= cal_std)),
        "calibration_points": int(arr.shape[1]),
        "ensemble_members": int(arr.shape[0]),
        "method": ("empirical ensemble dispersion calibrated on validation residual "
                   "quantiles; empirical proxy, not a guaranteed bound"),
    }


def trained_ensemble_uncertainty(member_predictions: np.ndarray, residuals: np.ndarray, *,
                                 target_coverage: float = 0.9) -> dict[str, Any]:
    """Calibrated uncertainty for a genuinely trained ensemble of models."""
    out = calibrated_ensemble_from_predictions(member_predictions, residuals, target_coverage=target_coverage)
    out["method"] = ("trained model ensemble dispersion calibrated on validation residual "
                     "quantiles; empirical proxy, not a guaranteed bound")
    out["trained_ensemble"] = True
    return out


def calibrated_ensemble_uncertainty(model_path: str, points: np.ndarray, residuals: np.ndarray, *,
                                     k: int = 3, target_coverage: float = 0.9,
                                     perturbation: float = 0.01, seed: int = 0,
                                     max_calibration_points: int = 384) -> dict[str, Any]:
    """Evaluate a calibrated weight-perturbation ensemble for a TSLM model.

    ``points`` and ``residuals`` (absolute errors) are validation points used
    to calibrate the dispersion scale; the returned ``uncertainty_m`` is the
    mean calibrated standard deviation over those points (the caller may also
    request calibrated intervals).
    """
    manifest, blocks = read_tslm_raw(model_path, verify=True)
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    res = np.abs(np.asarray(residuals, dtype=np.float64).reshape(-1))
    if p.shape[0] != res.shape[0]:
        raise ValueError("points and residuals must have equal length")
    n = p.shape[0]
    if n > max_calibration_points:
        sel = np.linspace(0, n - 1, max_calibration_points).astype(int)
        p, res = p[sel], res[sel]
        n = p.shape[0]
    if n < 2:
        raise ValueError("calibration requires at least two points")
    rng = np.random.default_rng(int(seed))
    kind = str(manifest.get("kind", ""))
    base = np.asarray(eval_tslm(manifest, p, blocks), dtype=np.float64)
    members = [base]
    used_weight_blocks = bool(blocks)
    for _ in range(max(1, int(k))):
        if kind in ("neural_mlp", "hybrid"):
            b2 = _perturb_blocks(blocks, rng, perturbation)
            m2 = manifest
            members.append(np.asarray(eval_tslm(m2, p, b2), dtype=np.float64))
        elif kind == "symbolic_graph":
            m2 = copy.deepcopy(manifest)
            m2["graph"] = _perturb_graph(manifest["graph"], rng, perturbation)
            members.append(np.asarray(eval_tslm(m2, p, blocks), dtype=np.float64))
            used_weight_blocks = False
        else:
            raise ValueError(f"uncertainty ensemble does not support model kind {kind}")
    arr = np.stack(members, axis=0)
    raw_std = arr.std(axis=0)
    coverage = float(np.clip(target_coverage, 0.05, 0.999))
    q_res = float(np.quantile(res, coverage))
    q_std = float(np.quantile(raw_std, coverage))
    scale = q_res / max(q_std, 1e-12)
    cal_std = raw_std * scale
    # achieved coverage: fraction of residuals within calibrated 1-sigma
    # interval; report honestly alongside target coverage quantile calibration.
    achieved = float(np.mean(res <= cal_std)) if n else float("nan")
    return {
        "uncertainty_m": float(np.mean(cal_std)),
        "mean_raw_std_m": float(np.mean(raw_std)),
        "calibration_scale": float(scale),
        "target_coverage": coverage,
        "residual_quantile_m": q_res,
        "raw_std_quantile_m": q_std,
        "achieved_residual_within_1sigma_fraction": achieved,
        "calibration_points": int(n),
        "ensemble_members": len(members),
        "perturbation": float(perturbation),
        "method": ("deterministic weight/graph-parameter perturbation ensemble calibrated on "
                   "validation residual quantiles; empirical proxy, not a guaranteed bound"),
        "used_weight_blocks": used_weight_blocks,
    }
