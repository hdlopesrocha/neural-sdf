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
    # Extended objectives (all configurable, default off for compatibility).
    lambda_surface: float = 0.0        # extra zero-surface/near-surface reconstruction penalty
    lambda_curvature: float = 0.0      # reference curvature preservation (Laplacian vs target proxy)
    lambda_feature: float = 0.0        # feature-weighted residual penalty (ridges/cliffs/valleys/...)
    lambda_multiscale: float = 0.0     # hierarchical branch consistency / residual scale regularisation
    lambda_gradient_consistency: float = 0.0  # reference gradient vector consistency where normals exist
    lambda_topology: float = 0.0       # sign-preservation hinge loss away from the surface
    curvature_fd_eps_m: float = 0.25
    surface_loss_band_m: float = 2.0
    topology_margin: float = 0.0
    lambda_heteroscedastic: float = 0.0  # Gaussian NLL for trained uncertainty heads
    # Masked multi-task auxiliary heads (conditioned models exposing forward_aux)
    lambda_multitask: float = 0.0
    multitask_weights: dict[str, float] = field(default_factory=dict)
    multitask_huber_delta: float | None = None
    # Resolution-aware spectral regularisation (applied only when a batch carries
    # a spectral target/statistics payload in ``spectral_target`` and model
    # exposes ``spectral_features``; disabled by default).
    lambda_spectral: float = 0.0
    spectral_weight_anisotropy: float = 0.0
    spectral_min_resolved_fraction: float = 0.0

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
            lambda_surface=float(d.get("lambda_surface", 0.0)),
            lambda_curvature=float(d.get("lambda_curvature", 0.0)),
            lambda_feature=float(d.get("lambda_feature", 0.0)),
            lambda_multiscale=float(d.get("lambda_multiscale", 0.0)),
            lambda_gradient_consistency=float(d.get("lambda_gradient_consistency", 0.0)),
            lambda_topology=float(d.get("lambda_topology", 0.0)),
            curvature_fd_eps_m=float(d.get("curvature_fd_eps_m", 0.25)),
            surface_loss_band_m=float(d.get("surface_loss_band_m", 2.0)),
            topology_margin=float(d.get("topology_margin", 0.0)),
            lambda_heteroscedastic=float(d.get("lambda_heteroscedastic", 0.0)),
            lambda_multitask=float(d.get("lambda_multitask", 0.0)),
            multitask_weights={str(k): float(v) for k, v in dict(d.get("multitask_weights") or {}).items()},
            multitask_huber_delta=(None if d.get("multitask_huber_delta") is None else float(d.get("multitask_huber_delta"))),
            lambda_spectral=float(d.get("lambda_spectral", 0.0)),
            spectral_weight_anisotropy=float(d.get("spectral_weight_anisotropy", 0.0)),
            spectral_min_resolved_fraction=float(d.get("spectral_min_resolved_fraction", 0.0)),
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


def _condition_kwargs(batch: Batch) -> dict[str, Any]:
    return {
        "numeric": getattr(batch, "condition_numeric", None),
        "valid": getattr(batch, "condition_valid", None),
        "categorical": getattr(batch, "condition_categorical", None),
        "categorical_valid": getattr(batch, "condition_categorical_valid", None),
    }


def _model_forward(model, points: np.ndarray, need_grad: bool, cond_kw: dict[str, Any]):
    if getattr(model, "uses_conditioning", False):
        return model.forward(points, need_grad=need_grad, **cond_kw)
    return model.forward(points, need_grad=need_grad)


def compute_losses(model, batch: Batch, cfg: LossConfig, need_grad: bool = True) -> LossBreakdown:
    """Compute the weighted SDF, Eikonal and normal losses for one batch.

    ``model`` provides ``forward(points, need_grad) -> (d, grad)`` where both
    are Tensors.  Gradients (including Eikonal second-order terms) flow back
    to all parameters through the returned ``total`` Tensor.
    """
    need_grad = need_grad and (cfg.lambda_eikonal > 0.0 or cfg.lambda_normal > 0.0 or
                               cfg.lambda_gradient_consistency > 0.0)
    cond_kw = _condition_kwargs(batch)
    d, grad = _model_forward(model, batch.points, need_grad, cond_kw)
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
    # --- surface loss: zero-surface / near-surface weighted accuracy --------
    if cfg.lambda_surface > 0.0:
        surf_mask = ((batch.normal_weight > 0) |
                     (np.abs(batch.targets) <= max(float(cfg.surface_loss_band_m), 1e-9)))
        if surf_mask.any():
            sm_w = np.where(surf_mask, batch.weights, 0.0)
            sm_sum = float(sm_w.sum())
            sm_t = T.tensor(sm_w, requires_grad=False)
            sm_den = T.tensor(max(sm_sum, 1e-12), requires_grad=False)
            surf_loss = (sm_t * diff * diff).sum() / sm_den
            total = total + surf_loss * float(cfg.lambda_surface)
            values["surface"] = float(surf_loss.data)
        else:
            values["surface"] = 0.0
    # --- feature loss: emphasis on designated geomorphological features -----
    if cfg.lambda_feature > 0.0:
        fw = getattr(batch, "feature_weight", None)
        if fw is not None:
            fw_np = np.asarray(fw, dtype=np.float64).reshape(-1)
            fw_np = np.where(np.isfinite(fw_np) & (fw_np > 0), fw_np, 0.0)
        else:
            fw_np = np.ones(batch.targets.shape[0], dtype=np.float64)
        if fw_np.sum() > 1e-12:
            fw_t = T.tensor(fw_np, requires_grad=False)
            fw_sum = T.tensor(float(fw_np.sum()), requires_grad=False)
            feat_loss = (fw_t * diff * diff).sum() / fw_sum
            total = total + feat_loss * float(cfg.lambda_feature)
            values["feature"] = float(feat_loss.data)
        else:
            values["feature"] = 0.0
    # --- curvature loss: finite-difference Laplacian of the model field ----
    if cfg.lambda_curvature > 0.0:
        eps = max(float(cfg.curvature_fd_eps_m), 1e-4)
        pts = np.asarray(batch.points, dtype=np.float64)
        lap = None
        for ax in range(3):
            dp = np.zeros(3); dp[ax] = eps
            dp_t, _ = _model_forward(model, pts + dp, False, cond_kw)
            dm_t, _ = _model_forward(model, pts - dp, False, cond_kw)
            term = dp_t + dm_t
            lap = term if lap is None else lap + term
        lap = (lap - d * 6.0) / (eps * eps)  # d was computed at pts
        ct = getattr(batch, "curvature_target", None)
        if ct is not None and np.asarray(ct).shape[0] == pts.shape[0]:
            # reference curvature stored as mean curvature proxy; Laplacian of
            # an exact signed distance relates to twice the mean curvature.
            target_lap = T.tensor(-2.0 * np.asarray(ct, dtype=np.float64), requires_grad=False)
            cdiff = (lap - target_lap) / max(scale, 1e-9)
            curv_loss = (w * cdiff * cdiff).sum() / wsum
        else:
            curv_loss = (w * (lap / max(scale, 1e-9)) ** 2).sum() / wsum
        total = total + curv_loss * float(cfg.lambda_curvature)
        values["curvature"] = float(curv_loss.data)
    # --- multi-scale consistency (hierarchical branches or scale regulariser)
    if cfg.lambda_multiscale > 0.0:
        if hasattr(model, "hierarchical_terms"):
            if getattr(model, "uses_conditioning", False):
                terms = model.hierarchical_terms(batch.points, **cond_kw)
            else:
                terms = model.hierarchical_terms(batch.points)
            # terms: dict of branch Tensors; penalise medium+fine residual
            # norm relative to branch amplitudes plus coarse-scale agreement.
            reg = None
            for name in ("global", "medium", "fine"):
                if name in terms and terms[name] is not None:
                    t = terms[name]
                    amp = 1.0
                    amps = getattr(model, "branch_amplitudes", None)
                    if isinstance(amps, dict) and amps.get(name):
                        amp = float(amps[name])
                    r = (w * (t / max(scale, 1e-9)) ** 2).sum() / wsum * (amp / max(scale, 1e-9)) ** 2 if name != "global" else None
                    if name != "global":
                        # use absolute branch contribution normalised by its bounded amplitude
                        rb = (w * (t / max(amp, 1e-9)) ** 2).sum() / wsum
                        reg = rb if reg is None else reg + rb
            if reg is None:
                reg = (w * (d / max(scale, 1e-9)) ** 2).sum() / wsum
            total = total + reg * float(cfg.lambda_multiscale)
            values["multiscale"] = float(reg.data)
        else:
            # generic single-network fallback: penalise high-frequency Laplacian
            # energy lightly (scale regulariser) so the key is always logged.
            eps = max(float(cfg.curvature_fd_eps_m), 1e-4)
            pts = np.asarray(batch.points, dtype=np.float64)
            lap = None
            for ax in range(3):
                dp = np.zeros(3); dp[ax] = eps
                dp_t, _ = _model_forward(model, pts + dp, False, cond_kw)
                dm_t, _ = _model_forward(model, pts - dp, False, cond_kw)
                term = dp_t + dm_t
                lap = term if lap is None else lap + term
            lap = (lap - d * 6.0) / (eps * eps)
            reg = (w * (lap * eps / max(scale, 1e-9)) ** 2).sum() / wsum
            total = total + reg * float(cfg.lambda_multiscale)
            values["multiscale"] = float(reg.data)
    # --- gradient consistency with reference normals -----------------------
    if cfg.lambda_gradient_consistency > 0.0 and grad is not None:
        nw = np.asarray(batch.normal_weight, dtype=np.float64)
        use = nw > 0
        if use.any():
            nrm = np.asarray(batch.normals, dtype=np.float64)
            fc = getattr(batch, "field_class", None)
            if fc is not None:
                gamma = np.where(np.asarray(fc, dtype=str) == APPROXIMATE_SDF,
                                 float(cfg.eikonal_approx_target_gamma) if cfg.eikonal_mode == "calibrated" else 1.0,
                                 1.0)
            else:
                gamma = np.ones(len(nw))
            target_grad = T.tensor(nrm * gamma[:, None], requires_grad=False)
            gdiff = (grad - target_grad) / max(scale, 1e-9)
            gw = T.tensor(np.where(use, nw, 0.0), requires_grad=False)
            gw_sum = T.tensor(max(float(np.where(use, nw, 0.0).sum()), 1e-12), requires_grad=False)
            gl = (gw * (gdiff * gdiff).sum(axis=1)).sum() / gw_sum
            total = total + gl * float(cfg.lambda_gradient_consistency)
            values["gradient_consistency"] = float(gl.data)
        else:
            values["gradient_consistency"] = 0.0
    # --- topology loss: preserve sign away from the zero surface -----------
    if cfg.lambda_topology > 0.0:
        tgt_np = np.asarray(batch.targets, dtype=np.float64)
        strong = np.abs(tgt_np) > 0.5
        if strong.any():
            sign = np.where(tgt_np >= 0, 1.0, -1.0)
            margin = float(cfg.topology_margin)
            # penalty when sign(D) disagrees with sign(target)
            hinge = T.relu(-T.tensor(np.where(strong, sign, 0.0), requires_grad=False) * (d / scale) + margin)
            tw = T.tensor(np.where(strong, batch.weights, 0.0), requires_grad=False)
            tw_sum = T.tensor(max(float(np.where(strong, batch.weights, 0.0).sum()), 1e-12), requires_grad=False)
            topo_loss = (tw * hinge).sum() / tw_sum
            total = total + topo_loss * float(cfg.lambda_topology)
            values["topology"] = float(topo_loss.data)
        else:
            values["topology"] = 0.0
    if cfg.lambda_residual_amp > 0.0 and getattr(model, "amplitude", None):
        amp = float(model.amplitude)
        raw_reg = ((d / amp) ** 2 * w).sum() / wsum
        total = total + raw_reg * float(cfg.lambda_residual_amp)
        values["residual_reg"] = float(raw_reg.data)
    # --- heteroscedastic Gaussian negative log-likelihood -----------------
    if cfg.lambda_heteroscedastic > 0.0 and hasattr(model, "forward_variance"):
        log_var = model.forward_variance(batch.points)
        inv_var = T.exp(T.neg(log_var))
        nll = (diff * diff * inv_var + log_var) * 0.5
        hnll = (w * nll).sum() / wsum
        total = total + hnll * float(cfg.lambda_heteroscedastic)
        values["heteroscedastic"] = float(hnll.data)
        sig = T.exp(log_var * 0.5)
        values["sigma_mean_m"] = float((w * sig).sum().data / wsum.data * scale)
    # --- masked multi-task auxiliary heads --------------------------------
    if cfg.lambda_multitask > 0.0 and hasattr(model, "forward_aux"):
        aux_out = model.forward_aux(batch.points, **cond_kw) if getattr(model, "uses_conditioning", False) else model.forward_aux(batch.points)
        aux_t = getattr(batch, "aux_targets", None) or {}
        aux_m = getattr(batch, "aux_masks", None) or {}
        task_specs = getattr(model, "task_specs", {})
        mt_total = None
        for task, out in aux_out.items():
            if task not in aux_t:
                continue
            spec = task_specs.get(task, {"type": "regression", "weight": 1.0})
            tgt_np = np.asarray(aux_t[task], dtype=np.float64)
            if tgt_np.ndim == 1:
                tgt_np = tgt_np[:, None]
            out_np = np.asarray(out.data, dtype=np.float64)
            if out_np.ndim == 1:
                out_np = out_np[:, None]
            if spec.get("type") == "regression":
                if out_np.shape[1] == 1 and tgt_np.shape[1] != 1 and tgt_np.shape[0] == out_np.shape[0]:
                    # scalar head against single-column target is fine
                    if tgt_np.shape[1] != 1:
                        raise ValueError(f"aux target shape {tgt_np.shape} != head output {out_np.shape} for task {task}")
                else:
                    if tgt_np.shape != out_np.shape:
                        raise ValueError(f"aux target shape {tgt_np.shape} != head output {out_np.shape} for task {task}")
            mask_np = None
            if task in aux_m:
                mask_np = np.asarray(aux_m[task], dtype=bool).reshape(-1)
            else:
                mask_np = np.all(np.isfinite(tgt_np), axis=1)
            finite = np.isfinite(tgt_np)
            sample_ok = mask_np & np.all(finite, axis=1)
            if spec.get("type") == "classification":
                valid_rows = np.flatnonzero(sample_ok)
                classes = int(spec.get("dim", out_np.shape[1]))
                idx_np = tgt_np[:, 0].astype(np.int64) if tgt_np.shape[1] == 1 else np.argmax(tgt_np, axis=1)
                inrange = (idx_np >= 0) & (idx_np < classes)
                valid_rows = np.array([i for i in valid_rows if inrange[i]], dtype=np.int64)
                if valid_rows.size == 0:
                    values[f"aux_{task}"] = 0.0
                    continue
                # log-softmax in the autodiff graph (detached max for stability)
                sub = out[valid_rows]
                mx = T.tensor(np.max(sub.data, axis=1, keepdims=True), requires_grad=False)
                log_probs = (sub - mx) - T.log(T.exp(sub - mx).sum(axis=1, keepdims=True))
                onehot = np.zeros((valid_rows.size, classes), dtype=np.float64)
                onehot[np.arange(valid_rows.size), idx_np[valid_rows]] = 1.0
                nll = -(log_probs * T.tensor(onehot, requires_grad=False)).sum(axis=1)
                sw = T.tensor(np.asarray(batch.weights, dtype=np.float64)[valid_rows], requires_grad=False)
                sw_sum = T.tensor(max(float(sw.data.sum()), 1e-12), requires_grad=False)
                task_loss = (sw * nll).sum() / sw_sum
                if cfg.multitask_huber_delta is not None:
                    # Huber on logits-to-target is not meaningful; keep CE for classification
                    pass
            else:
                if not sample_ok.any():
                    values[f"aux_{task}"] = 0.0
                    continue
                tgt_t = T.tensor(np.where(finite, tgt_np, 0.0), requires_grad=False)
                diff_dim = (out - tgt_t) / max(scale, 1e-9)
                if cfg.multitask_huber_delta is not None:
                    dlt = float(cfg.multitask_huber_delta) / max(scale, 1e-9)
                    ad = T.abs_(diff_dim)
                    loss_dim = T.minimum(ad, T.tensor(dlt, requires_grad=False)) ** 2 * 0.5 + dlt * (ad - T.minimum(ad, T.tensor(dlt, requires_grad=False)))
                else:
                    loss_dim = diff_dim * diff_dim
                per_row = (loss_dim * T.tensor(finite.astype(np.float64), requires_grad=False)).sum(axis=1)
                mask_w = np.where(sample_ok, np.asarray(batch.weights, dtype=np.float64), 0.0)
                mw = T.tensor(mask_w, requires_grad=False)
                mw_sum = T.tensor(max(float(mask_w.sum()), 1e-12), requires_grad=False)
                task_loss = (mw * per_row).sum() / mw_sum
            tweight = float(cfg.multitask_weights.get(task, float(spec.get("weight", 1.0))))
            if tweight <= 0:
                values[f"aux_{task}"] = float(task_loss.data)
                continue
            weighted = task_loss * tweight
            mt_total = weighted if mt_total is None else mt_total + weighted
            values[f"aux_{task}"] = float(task_loss.data)
        if mt_total is not None:
            total = total + mt_total * float(cfg.lambda_multitask)
            values["multitask"] = float(mt_total.data)
        else:
            values["multitask"] = 0.0
    else:
        values.setdefault("multitask", 0.0)
    # --- resolution-aware spectral loss hook (optional) -------------------
    if cfg.lambda_spectral > 0.0 and hasattr(model, "spectral_features"):
        spec = getattr(batch, "spectral_target", None)
        if spec is not None:
            pred_spec = model.spectral_features(spec, cfg) if callable(getattr(model, "spectral_features")) else None
            if pred_spec is not None:
                total = total + pred_spec * float(cfg.lambda_spectral)
                values["spectral"] = float(pred_spec.data if hasattr(pred_spec, "data") else pred_spec)
    else:
        values.setdefault("spectral", 0.0)
    # always log every loss independently (zero when disabled/inapplicable)
    for _key in ("sdf", "eikonal", "normal", "surface", "curvature", "feature",
                 "multiscale", "gradient_consistency", "topology", "heteroscedastic",
                 "multitask", "spectral"):
        values.setdefault(_key, 0.0)
    values["total"] = float(total.data)
    return LossBreakdown(total=total, values=values)
