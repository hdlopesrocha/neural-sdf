"""SDF-specific losses built on the Tensor autodiff engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..autodiff import tensor as T
from ..autodiff.tensor import Tensor
from .sampler import Batch


@dataclass
class LossConfig:
    lambda_sdf: float = 1.0
    lambda_eikonal: float = 0.05
    lambda_normal: float = 0.02
    lambda_residual_amp: float = 0.0
    distance_scale: float = 1.0  # divide targets/distances by this before squaring (normalisation)
    huber_delta: float | None = None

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
        )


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
            ew = T.tensor(batch.eikonal_weight, requires_grad=False)
            ew_sum = T.tensor(max(float(batch.eikonal_weight.sum()), 1e-12), requires_grad=False)
            eik = (ew * (gnorm - 1.0) ** 2).sum() / ew_sum
            total = total + eik * float(cfg.lambda_eikonal)
            values["eikonal"] = float(eik.data)
            values["grad_norm_mean"] = float((ew * gnorm).sum().data / ew_sum.data)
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
