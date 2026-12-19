"""SDF-specific losses built on the Tensor autodiff engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..autodiff import tensor as T
from ..autodiff.tensor import Tensor
from ..datasets.field_types import APPROXIMATE_SDF, EXACT_SDF
from .sampler import Batch


@dataclass
class LossConfig:
    lambda_sdf: float = 1.0
    lambda_eikonal: float = 0.05
    lambda_normal: float = 0.02
    lambda_residual_amp: float = 0.0
    distance_scale: float = 1.0  # divide targets/distances by this before squaring (normalisation)
    huber_delta: float | None = None
    # Field-aware Eikonal semantics:
    #   "auto" (default): unit-Eikonal only on EXACT_SDF samples;
    #       APPROXIMATE_SDF samples get multiplier lambda_eikonal_approx;
    #       IMPLICIT/UNKNOWN or absent field_class samples get zero unit-Eikonal.
    #       Legacy batches without field_class fall back to the old behaviour
    #       (all samples) for backward compatibility.
    #   "unit": old field-agnostic behaviour (apply to every weighted sample).
    #   "off": no Eikonal term.
    #   "calibrated": approximate samples receive a calibrated target gradient
    #       magnitude ``eikonal_approx_target_gamma`` (instead of assuming the
    #       exact-distance unit gradient) with multiplier lambda_eikonal_approx.
    eikonal_mode: str = "auto"
    lambda_eikonal_approx: float = 0.0
    eikonal_approx_target_gamma: float = 1.0
    eikonal_surface_band_m: float | None = None
    eikonal_adaptive_weight: float = 0.0

    def __post_init__(self) -> None:
        mode = str(self.eikonal_mode).lower()
        if mode not in ("auto", "unit", "off", "calibrated"):
            raise ValueError(f"unknown eikonal_mode: {self.eikonal_mode}")
        self.eikonal_mode = mode
        if self.lambda_eikonal_approx < 0 or self.eikonal_adaptive_weight < 0:
            raise ValueError("Eikonal weights must be non-negative")
        if self.eikonal_surface_band_m is not None and self.eikonal_surface_band_m <= 0:
            raise ValueError("eikonal_surface_band_m must be positive")

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "LossConfig":
        d = d or {}
        return cls(
            lambda_sdf=float(d.get("lambda_sdf", 1.0)),
            lambda_eikonal=float(d.get("lambda_eikonal", 0.05)),
            lambda_normal=float(d.get("lambda_normal", 0.02)),
            lambda_residual_amp=float(d.get("lambda_residual_amp", 0.0)),
            distance_scale=float(d.get("distance_scale", 1.0)),
            huber_delta=d.get("huber_delta"),
            eikonal_mode=str(d.get("eikonal_mode", "auto")),
            lambda_eikonal_approx=float(d.get("lambda_eikonal_approx", 0.0)),
            eikonal_approx_target_gamma=float(d.get("eikonal_approx_target_gamma", 1.0)),
            eikonal_surface_band_m=(None if d.get("eikonal_surface_band_m") is None
                                    else float(d.get("eikonal_surface_band_m"))),
            eikonal_adaptive_weight=float(d.get("eikonal_adaptive_weight", 0.0)),
        )


def eikonal_field_multipliers(field_class, cfg: LossConfig) -> np.ndarray | None:
    """Per-sample multiplier for the unit-Eikonal penalty under ``cfg``.

    Returns None when no field-class information is available and the legacy
    behaviour should be used (only possible in ``auto`` mode).
    """
    if field_class is None:
        return None
    fc = np.asarray(field_class, dtype=str)
    mult = np.zeros(fc.shape[0], dtype=np.float64)
    if cfg.eikonal_mode == "unit":
        mult[:] = 1.0
        return mult
    if cfg.eikonal_mode == "off":
        return mult
    # auto/calibrated: unit gradient is appropriate only for EXACT_SDF targets
    mult[fc == EXACT_SDF] = 1.0
    if cfg.lambda_eikonal_approx > 0.0:
        mult[fc == APPROXIMATE_SDF] = float(cfg.lambda_eikonal_approx)
    return mult


def eikonal_target_norms(field_class, cfg: LossConfig) -> np.ndarray | None:
    """Per-sample target gradient magnitude for the Eikonal term."""
    fc = None if field_class is None else np.asarray(field_class, dtype=str)
    if cfg.eikonal_mode == "calibrated" and fc is not None:
        gamma = np.ones(fc.shape[0], dtype=np.float64)
        gamma[fc == APPROXIMATE_SDF] = float(cfg.eikonal_approx_target_gamma)
        return gamma
    if fc is None:
        return None
    return np.ones(fc.shape[0], dtype=np.float64)


@dataclass
class LossBreakdown:
    total: Tensor
    values: dict[str, float] = field(default_factory=dict)


def compute_losses(model, batch: Batch, cfg: LossConfig, need_grad: bool = True) -> LossBreakdown:
    """Compute the weighted SDF, Eikonal and normal losses for one batch.

    ``model`` provides ``forward(points, need_grad) -> (d, grad)`` where both
    are Tensors.  Gradients (including Eikonal second-order terms) flow back
    to all parameters through the returned ``total`` Tensor.
    """
    need_grad = need_grad and (cfg.lambda_eikonal > 0.0 or cfg.lambda_normal > 0.0)
    d, grad = model.forward(batch.points, need_grad=need_grad)
    scale = max(cfg.distance_scale, 1e-9)
    w = T.tensor(batch.weights, requires_grad=False)
    wsum = T.tensor(max(float(batch.weights.sum()), 1e-12), requires_grad=False)

    # --- signed distance regression (confidence weighted) -----------------
    diff = (d - T.tensor(batch.targets, requires_grad=False)) / scale
    if cfg.huber_delta is not None:
        delta = float(cfg.huber_delta) / scale
        ad = T.abs_(diff)
        quad = T.minimum(ad, T.tensor(delta, requires_grad=False)) ** 2 * 0.5 + delta * (ad - T.minimum(ad, T.tensor(delta, requires_grad=False)))
        sdf_loss = (w * quad).sum() / wsum
    else:
        sdf_loss = (w * diff * diff).sum() / wsum
    total = sdf_loss * float(cfg.lambda_sdf)
    values = {"sdf": float(sdf_loss.data), "sdf_mae_m": float((w * T.abs_(d - T.tensor(batch.targets, requires_grad=False))).sum().data / wsum.data)}

    # --- Eikonal: (||grad_p D|| - 1)^2 ------------------------------------
    if need_grad and grad is not None:
        g2 = (grad * grad).sum(axis=1)
        gnorm = T.sqrt(g2 + 1e-12)
        if cfg.lambda_eikonal > 0.0:
            ew_np = np.asarray(batch.eikonal_weight, dtype=np.float64).copy()
            mult = eikonal_field_multipliers(getattr(batch, "field_class", None), cfg)
            if mult is not None:
                ew_np = ew_np * mult
            if cfg.eikonal_surface_band_m is not None:
                band = float(cfg.eikonal_surface_band_m)
                ew_np = ew_np * np.exp(-np.abs(np.asarray(batch.targets, dtype=np.float64)) / band)
            if cfg.eikonal_adaptive_weight > 0.0:
                # Detached residual magnitude weight: large errors near the surface
                # get more gradient-consistency pressure without altering the SDF loss.
                res = np.abs(np.asarray(d.data, dtype=np.float64) - np.asarray(batch.targets, dtype=np.float64)) / scale
                ew_np = ew_np * (1.0 + float(cfg.eikonal_adaptive_weight) * np.minimum(res, 1.0))
            ew_sum_val = float(ew_np.sum())
            if ew_sum_val > 1e-12:
                ew = T.tensor(ew_np, requires_grad=False)
                ew_sum = T.tensor(ew_sum_val, requires_grad=False)
                tgamma_np = eikonal_target_norms(getattr(batch, "field_class", None), cfg)
                tgamma = T.tensor(tgamma_np, requires_grad=False) if tgamma_np is not None else None
                residual = ((gnorm - tgamma) ** 2) if tgamma is not None else ((gnorm - 1.0) ** 2)
                eik = (ew * residual).sum() / ew_sum
                total = total + eik * float(cfg.lambda_eikonal)
                values["eikonal"] = float(eik.data)
                values["grad_norm_mean"] = float((ew * gnorm).sum().data / ew_sum.data)
                values["eikonal_weight_sum"] = ew_sum_val
                if mult is not None:
                    base_ew = np.asarray(batch.eikonal_weight, dtype=np.float64)
                    exact_mask = np.asarray(batch.field_class, dtype=str) == EXACT_SDF
                    values["eikonal_exact_weight_fraction"] = float(
                        base_ew[exact_mask].sum() / max(float(base_ew.sum()), 1e-12))
            else:
                values["eikonal"] = 0.0
                values["eikonal_weight_sum"] = 0.0
        if cfg.lambda_normal > 0.0:
            nw = T.tensor(batch.normal_weight, requires_grad=False)
            nw_sum = T.tensor(max(float(batch.normal_weight.sum()), 1e-12), requires_grad=False)
            nrm = T.tensor(batch.normals, requires_grad=False)
            # outward normal of D is +grad D; observed normals are outward
            dot = (grad * nrm).sum(axis=1) / (T.sqrt(g2 + 1e-12))
            cos = T.clip(dot, -1.0, 1.0)
            nloss = (nw * (1.0 - cos)).sum() / nw_sum
            if float(batch.normal_weight.sum()) > 1e-9:
                total = total + nloss * float(cfg.lambda_normal)
            values["normal"] = float(nloss.data)
            with np.errstate(invalid="ignore"):
                cos_d = np.where(batch.normal_weight > 0, cos.data, np.nan)
            if np.isfinite(cos_d).any():
                values["normal_angle_deg_mean"] = float(np.nanmean(np.degrees(np.arccos(np.clip(cos_d, -1, 1)))))
    if cfg.lambda_residual_amp > 0.0 and getattr(model, "amplitude", None):
        amp = float(model.amplitude)
        raw_reg = ((d / amp) ** 2 * w).sum() / wsum
        total = total + raw_reg * float(cfg.lambda_residual_amp)
        values["residual_reg"] = float(raw_reg.data)
    values["total"] = float(total.data)
    return LossBreakdown(total=total, values=values)
