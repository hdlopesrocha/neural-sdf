"""Trained heteroscedastic neural SDF: shared encoding + mean MLP + a second
MLP head predicting a bounded log-variance (per-point uncertainty) trained
with a Gaussian negative-log-likelihood term.

Unlike post-hoc weight-perturbation ensembles, the uncertainty head is trained
jointly with the signed-distance field:

    D(p) = mean_mlp(enc(q)),              log sigma^2(p) = A_v * tanh(var_mlp(enc(q)) / A_v)

The variance head shares the Fourier/hash/plain encoding with the mean field.
It is exported as TSLM kind ``heteroscedastic_neural_mlp``; native runtime
evaluates the mean field through the same path as neural_mlp, while
``export.tslm.eval_tslm_sigma`` evaluates the trained uncertainty head in
Python.  Calibration against validation residuals is provided explicitly.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from ..autodiff import tensor as T
from ..autodiff.nn import MLP, activation_name
from .neural_sdf import NeuralSdf, _act_np, merge_neural_config


def default_heteroscedastic_config(user: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = merge_neural_config(copy.deepcopy(user or {}))
    v = dict(cfg.get("variance") or {})
    v.setdefault("width", min(int(cfg["mlp"].get("width", 64)), 32))
    v.setdefault("depth_hidden", 1)
    v.setdefault("activation", cfg["mlp"].get("activation", "silu"))
    v.setdefault("final_scale", 0.05)
    v.setdefault("log_variance_limit", 4.0)
    v.setdefault("seed", int(cfg.get("seed", 0)) + 777)
    cfg["variance"] = v
    return cfg


class HeteroscedasticNeuralSdf:
    kind = "heteroscedastic_neural_mlp"

    def __init__(self, config: dict[str, Any] | None, bounds_min, bounds_max):
        cfg = default_heteroscedastic_config(config)
        self.config_data = cfg
        self.bounds_min = np.asarray(bounds_min, dtype=np.float64).reshape(3)
        self.bounds_max = np.asarray(bounds_max, dtype=np.float64).reshape(3)
        self.center = 0.5 * (self.bounds_min + self.bounds_max)
        self.half_extent = 0.5 * (self.bounds_max - self.bounds_min)
        self.base = NeuralSdf(cfg, self.bounds_min, self.bounds_max)
        vc = cfg["variance"]
        self.variance_cfg = vc
        self.log_variance_limit = float(vc.get("log_variance_limit", 4.0))
        if self.log_variance_limit <= 0:
            raise ValueError("variance.log_variance_limit must be positive")
        gen = np.random.default_rng(int(vc.get("seed", 0)))
        self.variance_mlp = MLP(
            input_dim=self.base.config.encoding_dim(),
            width=int(vc["width"]), depth_hidden=int(vc["depth_hidden"]),
            activation=activation_name(vc.get("activation", "silu")),
            generator=gen, final_scale=float(vc.get("final_scale", 0.05)),
        )
        self.config = self.base.config
        self.amplitude = self.base.amplitude

    # ---- parameters/state ------------------------------------------------
    def parameters(self) -> list[T.Tensor]:
        return list(self.base.parameters()) + list(self.variance_mlp.parameters())

    def num_parameters(self) -> int:
        return int(self.base.num_parameters() + self.variance_mlp.num_parameters())

    def zero_grad(self) -> None:
        self.base.zero_grad()
        self.variance_mlp_parameters_zero()

    def variance_mlp_parameters_zero(self) -> None:
        for p in self.variance_mlp.parameters():
            p.grad = None

    def param_state(self) -> dict[str, np.ndarray]:
        out = {f"base.{k}": v.copy() for k, v in self.base.param_state().items()}
        for k, v in self.variance_mlp.state("variance_mlp").items():
            out[f"variance.{k}"] = v.copy()
        return out

    def load_param_state(self, state: dict[str, Any]) -> None:
        base_state, var_state = {}, {}
        for k, v in state.items():
            if k.startswith("base."):
                base_state[k[len("base."):]] = v
            elif k.startswith("variance."):
                var_state[k[len("variance."):]] = v
            else:
                # backward-compatible unprefixed mean-field state
                base_state[k] = v
        if base_state:
            self.base.load_param_state(base_state)
        if var_state:
            self.variance_mlp.load_state(var_state, "variance_mlp")

    # ---- Tensor paths ----------------------------------------------------
    def forward(self, points: np.ndarray, need_grad: bool = False):
        return self.base.forward(points, need_grad=need_grad)

    def forward_variance(self, points: np.ndarray):
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        q = self.base.normalize_np(p)
        v, _ = self.base._encode_dual(q, False)
        raw = self.variance_mlp.forward(v)
        lim = float(self.log_variance_limit)
        return T.tanh(raw / lim) * lim

    # ---- NumPy inference -------------------------------------------------
    def _variance_raw_numpy(self, q: np.ndarray) -> np.ndarray:
        h = self.base._encode_numpy(q)
        for i, layer in enumerate(self.variance_mlp.layers):
            h = h @ layer["W"].data + layer["b"].data
            if i < len(self.variance_mlp.layers) - 1:
                h = _act_np(h, self.variance_mlp.activation)
        return h.reshape(-1)

    def eval_numpy(self, points: np.ndarray) -> np.ndarray:
        return self.base.eval_numpy(points)

    def eval_log_variance_numpy(self, points: np.ndarray) -> np.ndarray:
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        q = self.base.normalize_np(p)
        raw = self._variance_raw_numpy(q)
        lim = float(self.log_variance_limit)
        return lim * np.tanh(raw / lim)

    def eval_sigma_numpy(self, points: np.ndarray) -> np.ndarray:
        return np.exp(0.5 * self.eval_log_variance_numpy(points))

    def analytic_lipschitz_bound(self) -> float:
        return float(self.base.analytic_lipschitz_bound())

    def describe(self) -> dict[str, Any]:
        out = self.base.describe()
        out["kind"] = self.kind
        out["mean_field"] = self.base.describe()
        out["uncertainty_head"] = {
            "type": "gaussian_log_variance",
            "shares_encoding": True,
            "variance_mlp": self.variance_mlp.state("variance_mlp") and {
                "width": self.variance_mlp.width,
                "depth_hidden": self.variance_mlp.depth_hidden,
                "activation": self.variance_mlp.activation,
                "log_variance_limit": self.log_variance_limit,
            },
            "note": "trained per-point Gaussian log-variance head (bounded); sigma = exp(0.5*log_var); empirical calibration still recommended",
        }
        return out

    def copy(self) -> "HeteroscedasticNeuralSdf":
        m = HeteroscedasticNeuralSdf(copy.deepcopy(self.config_data), self.bounds_min, self.bounds_max)
        m.load_param_state(self.param_state())
        return m


def calibrate_heteroscedastic_sigma(model: HeteroscedasticNeuralSdf, points: np.ndarray,
                                    residuals: np.ndarray, *, target_coverage: float = 0.9) -> dict[str, Any]:
    """Split-conformal-style multiplicative calibration of trained sigma on
    validation residuals: scale = quantile_{coverage}(|r| / sigma) / z_coverage,
    or simply residual quantile / sigma quantile; returns calibrated scale and
    coverage diagnostics (empirical, not a guaranteed bound)."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    r = np.abs(np.asarray(residuals, dtype=np.float64).reshape(-1))
    if p.shape[0] != r.shape[0] or p.shape[0] < 2:
        raise ValueError("points and residuals must have equal length >= 2")
    sigma_raw = np.asarray(model.eval_sigma_numpy(p), dtype=np.float64)
    cov = float(np.clip(target_coverage, 0.05, 0.999))
    q_res = float(np.quantile(r, cov))
    q_sig = float(np.quantile(sigma_raw, cov))
    scale = q_res / max(q_sig, 1e-12)
    sigma_cal = sigma_raw * scale
    return {
        "calibration_scale": float(scale),
        "target_coverage": cov,
        "sigma_raw_mean": float(np.mean(sigma_raw)),
        "sigma_calibrated_mean": float(np.mean(sigma_cal)),
        "residual_quantile_m": q_res,
        "raw_sigma_quantile_m": q_sig,
        "achieved_fraction_within_calibrated_sigma": float(np.mean(r <= sigma_cal)),
        "method": "multiplicative conformal-style calibration of trained heteroscedastic sigma on validation residual quantiles; empirical proxy, not a guaranteed bound",
    }
