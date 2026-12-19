"""Lightweight conditional VAE and synthetic process-conditioned landscape
generator for terrain patches.

A full 3-D diffusion model is deliberately not implemented: the local data
availability and CPU compute budget do not justify it.  This module provides a
NumPy-autodiff conditional VAE over coarse terrain patches, conditioned by
interpretable environmental/geological parameters and an explicit landscape
preset embedding.  It includes a differentiable resolution-aware 2-D DFT
spectral auxiliary loss (only resolved frequencies enter the loss).

Generated samples are explicitly synthetic/simulated; they are never reported
as measured terrain.  Diversity, conditioning response, memorisation and
spectral/geomorphological statistics are evaluated on held-out generation
seeds.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from ..autodiff import tensor as T
from ..autodiff.nn import Adam, activation_name
from ..datasets.groundtruth import SampleSet, heightfield_ground_truth
from ..datasets.raster import Heightfield
from ..spectral import spectral_similarity

CONDITION_NAMES = [
    "relief_m", "erosion_intensity", "water_availability", "tectonic_uplift",
    "rock_resistance", "sea_level_m", "landscape_age", "climate_aridity",
]

LANDSCAPE_PRESETS: dict[str, dict[str, float]] = {
    "alpine_mountain_range": {"relief_m": 120.0, "erosion_intensity": 0.75, "water_availability": 0.65, "tectonic_uplift": 0.85, "rock_resistance": 0.7, "sea_level_m": 0.0, "landscape_age": 0.7, "climate_aridity": 0.25},
    "volcanic_island": {"relief_m": 95.0, "erosion_intensity": 0.45, "water_availability": 0.55, "tectonic_uplift": 0.8, "rock_resistance": 0.85, "sea_level_m": 0.0, "landscape_age": 0.4, "climate_aridity": 0.35},
    "glacial_valley": {"relief_m": 110.0, "erosion_intensity": 0.85, "water_availability": 0.6, "tectonic_uplift": 0.45, "rock_resistance": 0.6, "sea_level_m": 0.0, "landscape_age": 0.8, "climate_aridity": 0.2},
    "arid_canyon": {"relief_m": 85.0, "erosion_intensity": 0.65, "water_availability": 0.1, "tectonic_uplift": 0.6, "rock_resistance": 0.55, "sea_level_m": 0.0, "landscape_age": 0.75, "climate_aridity": 0.9},
    "tropical_river_basin": {"relief_m": 65.0, "erosion_intensity": 0.6, "water_availability": 0.95, "tectonic_uplift": 0.25, "rock_resistance": 0.45, "sea_level_m": 0.0, "landscape_age": 0.65, "climate_aridity": 0.1},
    "meandering_river_plain": {"relief_m": 30.0, "erosion_intensity": 0.4, "water_availability": 0.9, "tectonic_uplift": 0.05, "rock_resistance": 0.25, "sea_level_m": 0.0, "landscape_age": 0.6, "climate_aridity": 0.2},
    "coastal_cliff": {"relief_m": 70.0, "erosion_intensity": 0.7, "water_availability": 0.5, "tectonic_uplift": 0.35, "rock_resistance": 0.65, "sea_level_m": 0.0, "landscape_age": 0.7, "climate_aridity": 0.4},
    "sandy_beach_dune": {"relief_m": 18.0, "erosion_intensity": 0.35, "water_availability": 0.4, "tectonic_uplift": 0.05, "rock_resistance": 0.15, "sea_level_m": 0.0, "landscape_age": 0.3, "climate_aridity": 0.5},
    "estuary_delta": {"relief_m": 22.0, "erosion_intensity": 0.5, "water_availability": 0.95, "tectonic_uplift": 0.05, "rock_resistance": 0.2, "sea_level_m": 0.0, "landscape_age": 0.5, "climate_aridity": 0.2},
    "continental_shelf": {"relief_m": 40.0, "erosion_intensity": 0.15, "water_availability": 1.0, "tectonic_uplift": 0.05, "rock_resistance": 0.5, "sea_level_m": 0.0, "landscape_age": 0.6, "climate_aridity": 0.3},
    "deep_ocean_trench": {"relief_m": 90.0, "erosion_intensity": 0.1, "water_availability": 1.0, "tectonic_uplift": 0.35, "rock_resistance": 0.6, "sea_level_m": 0.0, "landscape_age": 0.8, "climate_aridity": 0.5},
    "middle_plateau": {"relief_m": 55.0, "erosion_intensity": 0.5, "water_availability": 0.45, "tectonic_uplift": 0.5, "rock_resistance": 0.6, "sea_level_m": 0.0, "landscape_age": 0.7, "climate_aridity": 0.55},
}
PRESET_NAMES = list(LANDSCAPE_PRESETS.keys())


def condition_vector(preset: str | None = None, overrides: dict[str, float] | None = None,
                     categorical: int | None = None) -> dict[str, Any]:
    """Build interpretable numeric + categorical conditioning for generation."""
    if preset is not None:
        if preset not in LANDSCAPE_PRESETS:
            raise ValueError(f"unknown landscape preset: {preset}")
        values = dict(LANDSCAPE_PRESETS[preset])
        cat = PRESET_NAMES.index(preset)
    else:
        values = {k: 0.0 for k in CONDITION_NAMES}
        cat = 0
    for k, v in (overrides or {}).items():
        if k not in CONDITION_NAMES:
            raise ValueError(f"unknown condition name: {k}")
        values[k] = float(v)
    if categorical is not None:
        cat = int(categorical)
    if cat < 0 or cat >= len(PRESET_NAMES):
        raise ValueError("categorical preset index out of range")
    return {"numeric": np.asarray([values[k] for k in CONDITION_NAMES], dtype=np.float64),
            "categorical": np.asarray([cat], dtype=np.int64),
            "condition_names": list(CONDITION_NAMES), "preset": preset,
            "values": values,
            "note": "conditions are prescribed synthetic landscape parameters, not observations"}


# ---------------------------------------------------------------------------
# Differentiable dense stack and resolution-aware spectral loss
# ---------------------------------------------------------------------------

class _DenseStack:
    def __init__(self, dims: Sequence[int], activation: str, generator: np.random.Generator,
                 final_scale: float = 1.0):
        self.activation = activation_name(activation)
        self.layers: list[dict[str, T.Tensor]] = []
        for i in range(len(dims) - 1):
            fan_in, fan_out = int(dims[i]), int(dims[i + 1])
            is_last = i == len(dims) - 2
            std = (10.0 * float(final_scale) / 0.1) * 0.01 * math.sqrt(1.0 / fan_in) if is_last else math.sqrt(2.0 / (fan_in + fan_out))
            W = generator.standard_normal((fan_in, fan_out)) * std
            b = np.zeros(fan_out, dtype=np.float64)
            self.layers.append({"W": T.tensor(W, requires_grad=True), "b": T.tensor(b, requires_grad=True)})

    def parameters(self):
        out = []
        for layer in self.layers:
            out.extend([layer["W"], layer["b"]])
        return out

    def forward(self, x: T.Tensor, activate_last: bool = True) -> T.Tensor:
        h = x
        n = len(self.layers)
        for i, layer in enumerate(self.layers):
            h = h @ layer["W"] + layer["b"]
            if i < n - 1 or activate_last:
                if self.activation == "silu":
                    h = T.silu(h)
                elif self.activation == "tanh":
                    h = T.tanh(h)
                elif self.activation == "relu":
                    h = T.relu(h)
                elif self.activation == "sigmoid":
                    h = T.sigmoid(h)
                elif self.activation == "sine":
                    h = T.sin(h)
                elif self.activation == "softplus":
                    h = T.softplus(h)
                else:
                    raise ValueError(self.activation)
        return h

    def forward_numpy(self, x: np.ndarray, activate_last: bool = True) -> np.ndarray:
        from .neural_sdf import _act_np
        h = x
        n = len(self.layers)
        for i, layer in enumerate(self.layers):
            h = h @ layer["W"].data + layer["b"].data
            if i < n - 1 or activate_last:
                h = _act_np(h, self.activation)
        return h


def _dft_basis(size: int, pixel_size_m: float, min_freq_fraction: float = 0.05,
               max_freq_fraction: float = 0.5) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Real/imaginary 2-D DFT basis for resolved non-DC frequencies.

    Flattened patch convention: row-major ``z * size + x``.  ``max_freq_fraction``
    is relative to the source Nyquist frequency 0.5/pixel_size and must be <= 1;
    frequencies above it are excluded from the loss.
    """
    if size < 4:
        raise ValueError("DFT spectral loss requires size >= 4")
    if pixel_size_m <= 0:
        raise ValueError("pixel_size_m must be positive")
    nyq = 0.5 / float(pixel_size_m)
    fmin = float(min_freq_fraction) * nyq
    fmax = min(1.0, float(max_freq_fraction)) * nyq
    if not (0.0 <= min_freq_fraction < max_freq_fraction <= 1.0):
        raise ValueError("frequency fractions must satisfy 0 <= min < max <= 1 (of Nyquist)")
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    flat_y = yy.ravel().astype(np.float64); flat_x = xx.ravel().astype(np.float64)
    # use FFT frequencies for integer wavenumbers kx, ky in [-size/2, size/2)
    ks = np.fft.fftfreq(size, d=1.0 / size)  # integer cycles across patch
    rows_re, rows_im, meta_freqs = [], [], []
    for ky in ks:
        for kx in ks:
            if kx == 0 and ky == 0:
                continue
            fx = kx / (size * float(pixel_size_m)); fy = ky / (size * float(pixel_size_m))
            fr = math.hypot(fx, fy)
            if fr < fmin or fr > fmax + 1e-15:
                continue
            phase = 2.0 * math.pi * (kx * flat_x + ky * flat_y) / size
            # orthonormal basis scaled so Parseval-like power matches mean-square
            rows_re.append(np.cos(phase) / size)
            rows_im.append(-np.sin(phase) / size)
            meta_freqs.append([fx, fy])
    if not rows_re:
        raise ValueError("no non-DC frequencies fall inside the resolved spectral band; increase patch size")
    return (np.asarray(rows_re, dtype=np.float64), np.asarray(rows_im, dtype=np.float64),
            {"n_frequencies": len(rows_re), "pixel_size_m": float(pixel_size_m),
             "nyquist_cycles_per_m": float(nyq), "band_cycles_per_m": [float(fmin), float(fmax)],
             "max_frequency_fraction_of_nyquist": float(max_freq_fraction),
             "note": "real/imag DFT basis over resolved frequencies only"})


def dft_spectral_loss_tensor(pred_flat: T.Tensor, target_flat: np.ndarray, size: int,
                             pixel_size_m: float, *, min_freq_fraction: float = 0.05,
                             max_freq_fraction: float = 0.5, eps: float = 1e-8) -> tuple[T.Tensor, dict[str, Any]]:
    """Differentiable log-power radial-spectral MSE for flattened patches.

    ``pred_flat`` has shape (N, size*size); ``target_flat`` is constant numpy
    in the same flattening.  Only frequencies within the resolved band enter.
    """
    B_re, B_im, meta = _dft_basis(size, pixel_size_m, min_freq_fraction, max_freq_fraction)
    pre = T.tensor(B_re.T.copy(), requires_grad=False)   # (P, K)
    pim = T.tensor(B_im.T.copy(), requires_grad=False)
    zr = pred_flat @ pre
    zi = pred_flat @ pim
    ppow = zr * zr + zi * zi
    tgt = np.asarray(target_flat, dtype=np.float64)
    tr = tgt @ B_re.T; ti = tgt @ B_im.T
    tpow = np.maximum(tr * tr + ti * ti, eps)
    log_p = T.log(ppow + eps)
    log_t = T.tensor(np.log(tpow), requires_grad=False)
    loss_t = ((log_p - log_t) ** 2).mean()
    return loss_t, {"n_frequencies": meta["n_frequencies"], "loss": float(loss_t.data),
                    "band_cycles_per_m": meta["band_cycles_per_m"]}


# ---------------------------------------------------------------------------
# Conditional VAE
# ---------------------------------------------------------------------------

@dataclass
class ConditionalVAEConfig:
    patch_size: int = 8
    latent_dim: int = 6
    hidden_dim: int = 32
    depth_hidden: int = 1
    activation: str = "tanh"
    numeric_dim: int = len(CONDITION_NAMES)
    categorical_cardinalities: list[int] = field(default_factory=lambda: [len(PRESET_NAMES)])
    condition_embedding_dim: int = 8
    condition_hidden_dim: int = 16
    logvar_limit: float = 4.0
    final_scale: float = 1.0
    seed: int = 0

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "ConditionalVAEConfig":
        d = d or {}
        return cls(**{k: copy.deepcopy(v) for k, v in d.items() if k in cls.__dataclass_fields__})


class ConditionalVAE:
    kind = "conditional_vae_terrain_patch"

    def __init__(self, config: ConditionalVAEConfig | dict[str, Any] | None, *, data_mean: float = 0.0,
                 data_std: float = 1.0):
        cfg = config if isinstance(config, ConditionalVAEConfig) else ConditionalVAEConfig.from_dict(config)
        self.config = cfg
        self.patch_size = int(cfg.patch_size)
        if self.patch_size < 4:
            raise ValueError("patch_size must be >= 4")
        self.flat_dim = self.patch_size * self.patch_size
        self.latent_dim = int(cfg.latent_dim)
        self.numeric_dim = int(cfg.numeric_dim)
        self.categorical_cardinalities = [int(x) for x in cfg.categorical_cardinalities]
        self.cond_emb_dim = int(cfg.condition_embedding_dim)
        self.cond_hidden_dim = int(cfg.condition_hidden_dim)
        self.logvar_limit = float(cfg.logvar_limit)
        self.data_mean = float(data_mean); self.data_std = float(max(data_std, 1e-12))
        gen = np.random.default_rng(int(cfg.seed))
        self.cond_W = T.tensor(gen.standard_normal((max(self.numeric_dim + len(self.categorical_cardinalities) * self.cond_emb_dim, 1), self.cond_hidden_dim)) *
                               math.sqrt(2.0 / max(self.cond_hidden_dim, 1)) * 0.5, requires_grad=True)
        self.cond_b = T.tensor(np.zeros(self.cond_hidden_dim), requires_grad=True)
        self.cat_tables = [T.tensor(gen.standard_normal((card + 1, self.cond_emb_dim)) * 0.05, requires_grad=True)
                           for card in self.categorical_cardinalities]
        self.encoder = _DenseStack([self.flat_dim + self.cond_hidden_dim, cfg.hidden_dim, cfg.hidden_dim], cfg.activation, gen, final_scale=1.0) \
            if int(cfg.depth_hidden) >= 2 else _DenseStack([self.flat_dim + self.cond_hidden_dim, cfg.hidden_dim], cfg.activation, gen, final_scale=1.0)
        self.enc_mu = _DenseStack([self.encoder.layers[-1]["W"].shape[1], self.latent_dim], "tanh", gen, final_scale=1.0)
        self.enc_logvar = _DenseStack([self.encoder.layers[-1]["W"].shape[1], self.latent_dim], "tanh", gen, final_scale=1.0)
        # zero-init last map so encoded logvar starts near 0 (unit-ish variance)
        self.enc_logvar.layers[-1]["W"].data[...] = 0.0; self.enc_logvar.layers[-1]["b"].data[...] = 0.0
        self.decoder = _DenseStack([self.latent_dim + self.cond_hidden_dim, cfg.hidden_dim, self.flat_dim], cfg.activation, gen, final_scale=1.0)

    def parameters(self):
        out = [self.cond_W, self.cond_b] + self.cat_tables
        out += self.encoder.parameters() + self.enc_mu.parameters() + self.enc_logvar.parameters() + self.decoder.parameters()
        return out

    def num_parameters(self) -> int:
        return int(sum(p.data.size for p in self.parameters()))

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = None

    def _condition_inputs(self, n: int, numeric=None, categorical=None, categorical_valid=None):
        if numeric is None:
            num = np.zeros((n, self.numeric_dim), dtype=np.float64)
        else:
            num = np.asarray(numeric, dtype=np.float64)
            if num.ndim == 1:
                num = num[None, :] if n == 1 else np.tile(num, (n, 1))
            if num.shape != (n, self.numeric_dim):
                raise ValueError(f"numeric conditioning shape {num.shape} != {(n, self.numeric_dim)}")
            num = np.nan_to_num(num)
        if categorical is None:
            cat = np.zeros((n, len(self.categorical_cardinalities)), dtype=np.int64)
        else:
            cat = np.asarray(categorical, dtype=np.int64)
            if cat.ndim == 1:
                cat = cat[:, None]
            if cat.shape[0] == 1 and n > 1:
                cat = np.tile(cat, (n, 1))
            if cat.shape != (n, len(self.categorical_cardinalities)):
                raise ValueError("categorical conditioning shape mismatch")
        if categorical_valid is None:
            cval = np.ones_like(cat, dtype=bool)
        else:
            cval = np.asarray(categorical_valid, dtype=bool).reshape(n, len(self.categorical_cardinalities))
        cat_eff = np.empty_like(cat)
        for j, card in enumerate(self.categorical_cardinalities):
            ok = cval[:, j] & (cat[:, j] >= 0) & (cat[:, j] < card)
            cat_eff[:, j] = np.where(ok, cat[:, j], card)
        return num, cat_eff

    def condition_hidden_tensor(self, n: int, numeric=None, categorical=None, categorical_valid=None) -> T.Tensor:
        num, cat = self._condition_inputs(n, numeric, categorical, categorical_valid)
        parts = []
        if self.numeric_dim > 0:
            parts.append(T.tensor(num, requires_grad=False))
        for j, tab in enumerate(self.cat_tables):
            parts.append(T.embedding(tab, cat[:, j]))
        raw = T.concat(parts, axis=-1) if parts else T.tensor(np.zeros((n, 1)), requires_grad=False)
        if raw.shape[1] < self.cond_W.shape[0]:
            raw = T.concat([raw, T.tensor(np.zeros((n, self.cond_W.shape[0] - raw.shape[1])), requires_grad=False)], axis=-1)
        return T.tanh(raw @ self.cond_W + self.cond_b)

    def condition_hidden_numpy(self, n: int, numeric=None, categorical=None, categorical_valid=None) -> np.ndarray:
        num, cat = self._condition_inputs(n, numeric, categorical, categorical_valid)
        parts = []
        if self.numeric_dim > 0:
            parts.append(num)
        for j, tab in enumerate(self.cat_tables):
            parts.append(tab.data[cat[:, j]])
        raw = np.concatenate(parts, axis=-1) if parts else np.zeros((n, 1))
        if raw.shape[1] < self.cond_W.shape[0]:
            raw = np.concatenate([raw, np.zeros((n, self.cond_W.shape[0] - raw.shape[1]))], axis=1)
        return np.tanh(raw @ self.cond_W.data + self.cond_b.data)

    # ---- Tensor path -----------------------------------------------------
    def forward(self, patches_norm: np.ndarray, *, numeric=None, categorical=None,
                categorical_valid=None, eps: np.ndarray | None = None):
        """Return dict of Tensors: recon flat, mu, logvar, z, kl, recon_mse."""
        x = np.asarray(patches_norm, dtype=np.float64)
        if x.ndim == 3:
            n = x.shape[0]
            xf = x.reshape(n, -1)
        elif x.ndim == 2 and x.shape[1] == self.flat_dim:
            xf = x; n = x.shape[0]
        else:
            raise ValueError("patches must have shape (N, size, size) or (N, size*size)")
        ch = self.condition_hidden_tensor(n, numeric, categorical, categorical_valid)
        h = self.encoder.forward(T.concat([T.tensor(xf, requires_grad=False), ch], axis=-1))
        mu = self.enc_mu.forward(h)
        raw_lv = self.enc_logvar.forward(h)
        lim = self.logvar_limit
        logvar = lim * T.tanh(raw_lv / lim) if lim > 0 else raw_lv * 0.0
        if eps is None:
            eps_np = np.zeros((n, self.latent_dim), dtype=np.float64)
        else:
            eps_np = np.asarray(eps, dtype=np.float64).reshape(n, self.latent_dim)
        z = mu + T.exp(logvar * 0.5) * T.tensor(eps_np, requires_grad=False)
        dec_in = T.concat([z, ch], axis=-1)
        recon = self.decoder.forward(dec_in, activate_last=False)
        tgt = T.tensor(xf, requires_grad=False)
        recon_mse = ((recon - tgt) ** 2).mean()
        # KL(q(z|x,c) || N(0,I)) averaged over batch and latent dims
        kl = 0.5 * (mu * mu + T.exp(logvar) - 1.0 - logvar).sum(axis=1).mean()
        return {"recon": recon, "mu": mu, "logvar": logvar, "z": z,
                "recon_mse": recon_mse, "kl": kl, "x_flat": xf}

    # ---- NumPy generation / encoding -------------------------------------
    def encode_numpy(self, patches_phys: np.ndarray, *, numeric=None, categorical=None,
                     categorical_valid=None) -> dict[str, np.ndarray]:
        x = np.asarray(patches_phys, dtype=np.float64)
        if x.ndim == 3:
            n = x.shape[0]; xf = x.reshape(n, -1)
        else:
            xf = x.reshape(x.shape[0], -1); n = xf.shape[0]
        xn = (xf - self.data_mean) / self.data_std
        ch = self.condition_hidden_numpy(n, numeric, categorical, categorical_valid)
        h = self.encoder.forward_numpy(np.concatenate([xn, ch], axis=-1))
        mu = self.enc_mu.forward_numpy(h)
        raw_lv = self.enc_logvar.forward_numpy(h)
        lv = self.logvar_limit * np.tanh(raw_lv / self.logvar_limit)
        return {"mu": mu, "logvar": lv}

    def decode_numpy(self, z: np.ndarray, *, numeric=None, categorical=None,
                     categorical_valid=None) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64)
        if z.ndim == 1:
            z = z[None, :]
        n = z.shape[0]
        ch = self.condition_hidden_numpy(n, numeric, categorical, categorical_valid)
        xf_norm = self.decoder.forward_numpy(np.concatenate([z, ch], axis=-1), activate_last=False)
        return (xf_norm * self.data_std + self.data_mean).reshape(n, self.patch_size, self.patch_size)

    def sample(self, condition: dict[str, Any] | np.ndarray, n_samples: int = 1, *, seed: int = 0,
               temperature: float = 1.0) -> np.ndarray:
        """Generate physical patches (n_samples, size, size) for a condition."""
        rng = np.random.default_rng(int(seed))
        z = rng.standard_normal((int(n_samples), self.latent_dim)) * float(temperature)
        if isinstance(condition, dict):
            numeric = condition.get("numeric")
            categorical = condition.get("categorical")
            if numeric is not None and np.asarray(numeric).ndim == 1:
                numeric = np.tile(np.asarray(numeric), (int(n_samples), 1))
            if categorical is not None and np.asarray(categorical).ndim == 1:
                categorical = np.tile(np.asarray(categorical), (int(n_samples), 1))
        else:
            numeric = np.tile(np.asarray(condition, dtype=np.float64).reshape(1, -1), (int(n_samples), 1))
            categorical = None
        return self.decode_numpy(z, numeric=numeric, categorical=categorical)

    # ---- persistence -----------------------------------------------------
    def param_state(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        out["conditioning.cond_W"] = self.cond_W.data.copy()
        out["conditioning.cond_b"] = self.cond_b.data.copy()
        for i, tab in enumerate(self.cat_tables):
            out[f"conditioning.cat_{i}"] = tab.data.copy()
        for name, stack in (("encoder", self.encoder), ("enc_mu", self.enc_mu),
                            ("enc_logvar", self.enc_logvar), ("decoder", self.decoder)):
            for i, layer in enumerate(stack.layers):
                out[f"{name}.layer{i}.W"] = layer["W"].data.copy()
                out[f"{name}.layer{i}.b"] = layer["b"].data.copy()
        out["meta.data_mean"] = np.asarray(self.data_mean)
        out["meta.data_std"] = np.asarray(self.data_std)
        return out

    def load_param_state(self, state: dict[str, Any]) -> None:
        for k, v in state.items():
            if k == "conditioning.cond_W":
                self.cond_W.data = np.asarray(v, dtype=np.float64).copy()
            elif k == "conditioning.cond_b":
                self.cond_b.data = np.asarray(v, dtype=np.float64).copy()
            elif k.startswith("conditioning.cat_"):
                i = int(k.split("_")[-1]); self.cat_tables[i].data = np.asarray(v, dtype=np.float64).copy()
            elif k == "meta.data_mean":
                self.data_mean = float(np.asarray(v).reshape(-1)[0])
            elif k == "meta.data_std":
                self.data_std = float(np.asarray(v).reshape(-1)[0])
            else:
                parts = k.split(".")
                stack = {"encoder": self.encoder, "enc_mu": self.enc_mu,
                         "enc_logvar": self.enc_logvar, "decoder": self.decoder}.get(parts[0])
                if stack is not None and len(parts) == 3 and parts[1].startswith("layer"):
                    i = int(parts[1][5:]); li = stack.layers[i]
                    li["W" if parts[2] == "W" else "b"].data = np.asarray(v, dtype=np.float64).copy()

    def describe(self) -> dict[str, Any]:
        return {"kind": self.kind, "config": copy.deepcopy(self.config.__dict__),
                "num_parameters": self.num_parameters(), "data_mean": self.data_mean, "data_std": self.data_std,
                "condition_names": list(CONDITION_NAMES), "preset_names": list(PRESET_NAMES),
                "runtime_support": {"python_generation": True, "native_cpp": False, "vulkan": False,
                                    "note": "research generator; generated heightfields can be converted to samples/TSLM students"},
                "provenance": "synthetic generator; outputs are simulated, never measured terrain"}


def train_conditional_vae(patches: np.ndarray, conditions: dict[str, Any], *,
                          config: dict[str, Any] | None = None,
                          steps: int = 80, batch_size: int = 32, lr: float = 0.01,
                          beta_kl: float = 0.01, lambda_spectral: float = 0.0,
                          spectral_min_freq_fraction: float = 0.05,
                          spectral_max_freq_fraction: float = 0.5,
                          seed: int = 0, pixel_size_m: float = 10.0) -> tuple[ConditionalVAE, dict[str, Any]]:
    """Deterministically train the conditional VAE on terrain patches."""
    p = np.asarray(patches, dtype=np.float64)
    if p.ndim != 3 or p.shape[1] != p.shape[2]:
        raise ValueError("patches must have shape (N, size, size)")
    if p.shape[0] < 2:
        raise ValueError("need at least two patches")
    cfg = ConditionalVAEConfig.from_dict(config)
    if cfg.patch_size != p.shape[1]:
        cfg.patch_size = int(p.shape[1])
    mean = float(p.mean()); std = float(p.std())
    std = std if std > 1e-9 else 1.0
    model = ConditionalVAE(cfg, data_mean=mean, data_std=std)
    pn = (p - mean) / std
    numeric = np.asarray(conditions.get("numeric"), dtype=np.float64)
    categorical = np.asarray(conditions.get("categorical"), dtype=np.int64)
    if numeric.ndim == 1:
        numeric = np.tile(numeric, (p.shape[0], 1))
    if categorical.ndim == 1:
        categorical = categorical.reshape(-1, 1)
    if numeric.shape[0] != p.shape[0]:
        raise ValueError("conditions.numeric length must match patches")
    if categorical.shape[0] != p.shape[0]:
        raise ValueError("conditions.categorical length must match patches")
    # Build condition embedding and use deterministic reparameterisation noise per step.
    rng = np.random.default_rng(int(seed) + 500)
    opt = Adam(model.parameters(), lr=float(lr), weight_decay=1e-4, clip_norm=20.0)
    history: list[dict[str, Any]] = []
    spec_enabled = float(lambda_spectral) > 0.0
    for step in range(int(steps)):
        idx = rng.integers(0, p.shape[0], size=int(batch_size))
        eps = rng.standard_normal((int(batch_size), model.latent_dim))
        out = model.forward(pn[idx], numeric=numeric[idx], categorical=categorical[idx], eps=eps)
        loss = out["recon_mse"] + float(beta_kl) * out["kl"]
        spec_val = 0.0
        if spec_enabled:
            # spectral auxiliary loss in normalised patch units; frequency band
            # selection is resolution-aware via the supplied pixel size.
            spec_loss, spec_meta = dft_spectral_loss_tensor(
                out["recon"], pn[idx].reshape(len(idx), -1), model.patch_size, pixel_size_m,
                min_freq_fraction=spectral_min_freq_fraction,
                max_freq_fraction=spectral_max_freq_fraction)
            loss = loss + float(lambda_spectral) * spec_loss
            spec_val = float(spec_loss.data)
        loss.backward()
        lr_now = float(lr) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / max(int(steps) - 1, 1))))
        opt.lr = lr_now
        opt.step(lr_now)
        opt.zero_grad()
        if step == 0 or step == int(steps) - 1 or (step + 1) % max(1, int(steps) // 10) == 0:
            history.append({"step": step, "loss": float(loss.data),
                            "recon_mse": float(out["recon_mse"].data), "kl": float(out["kl"].data),
                            "spectral": spec_val})
    return model, {"history": history, "config": cfg.__dict__, "steps": int(steps),
                   "beta_kl": float(beta_kl), "lambda_spectral": float(lambda_spectral),
                   "pixel_size_m": float(pixel_size_m), "data_mean": mean, "data_std": std,
                   "final": history[-1] if history else None}


# ---------------------------------------------------------------------------
# Process-conditioned synthetic landscape generator (explicitly synthetic)
# ---------------------------------------------------------------------------

def generate_synthetic_landscape(preset: str, *, size: int = 16, pixel_size_m: float = 20.0,
                                 seed: int = 0, overrides: dict[str, float] | None = None) -> tuple[Heightfield, dict[str, Any]]:
    """Generate an interpretable synthetic landscape patch for a preset.

    These are **synthetic conditioning priors**, not physically exact process
    simulations and not measurements.  Process-style structures include ridge
    crests, V/U valleys, river channels, coastal cliffs/beach, delta fans,
    volcanic cones, dune fields and ocean trenches, controlled by conditions.
    """
    cond = condition_vector(preset, overrides)
    v = cond["values"]
    rng = np.random.default_rng(int(seed) * 1000003 + PRESET_NAMES.index(preset) * 9176 + 13)
    xs = (np.arange(size) + 0.5) * pixel_size_m
    zs = (np.arange(size) + 0.5) * pixel_size_m
    X, Z = np.meshgrid(xs, zs)
    L = size * pixel_size_m
    cx = L * (0.45 + 0.1 * rng.random()); cz = L * (0.5 + 0.1 * rng.random())
    relief = float(v["relief_m"]); ero = float(v["erosion_intensity"]); water = float(v["water_availability"])
    uplift = float(v["tectonic_uplift"]); res = float(v["rock_resistance"]); age = float(v["landscape_age"])
    arid = float(v["climate_aridity"])
    # deterministic low-amplitude multi-scale base roughness (not a random displacement claim)
    ph = rng.uniform(0, 2 * math.pi, 4)
    waves = np.zeros_like(X)
    for k, (fx, fz, amp) in enumerate([(1.0, 0.6, 0.28), (2.0, -1.3, 0.15), (3.0, 2.1, 0.08), (5.0, -3.2, 0.04)]):
        waves += amp * np.sin(2 * math.pi * (fx * X + fz * Z) / L + ph[k])
    if preset == "alpine_mountain_range":
        ridge = np.exp(-((X - cx) / (0.16 * L)) ** 2) * (0.55 + 0.45 * np.sin(5 * Z / L + 0.7) ** 2)
        ridge2 = np.exp(-((Z - (cz + 0.12 * L)) / (0.13 * L)) ** 2) * 0.55 * np.exp(-((X - 0.65 * L) / (0.25 * L)) ** 2)
        h = 0.35 * relief + relief * (ridge + ridge2) * (0.85 + 0.15 * res) - 0.25 * relief * ero * np.abs(X - cx) / L + 0.12 * relief * waves
    elif preset == "volcanic_island":
        rr = np.hypot(X - cx, Z - cz)
        R = 0.36 * L
        t = np.clip(1.0 - rr / R, 0.0, 1.0)
        cone = relief * (t ** 1.6) * (1.0 + 0.08 * np.cos(8 * np.arctan2(Z - cz, X - cx)))
        h = 5.0 + cone - 0.2 * relief * (1.0 - t) * 0.0 + 0.06 * relief * waves * (0.3 + age)
    elif preset == "glacial_valley":
        val = np.exp(-((X - cx) / (0.18 * L)) ** 2)
        u_shape = 1.0 - np.exp(-((np.abs(X - cx) / (0.2 * L)) ** 1.4))
        h = relief * (0.35 + 0.6 * u_shape * (1.0 - ero * 0.55 * val)) + 0.1 * relief * waves * (0.5 + res)
    elif preset == "arid_canyon":
        meander = cx + 0.12 * L * np.sin(2 * math.pi * Z / (0.7 * L))
        canyon = np.exp(-((X - meander) / (0.09 * L)) ** 2)
        plateau = relief * np.where(np.abs(X - meander) < 0.28 * L, 0.55, 0.95)
        terraces = 0.08 * relief * np.sin(12 * np.abs(X - meander) / L)
        h = plateau - relief * 0.55 * canyon + terraces + 0.12 * relief * waves * (0.4 + 0.6 * arid) * (0.4 + res)
    elif preset in ("tropical_river_basin", "meandering_river_plain"):
        meander = cx + 0.18 * L * np.sin(2 * math.pi * Z / (0.9 * L) + 0.4) * np.cos(2 * math.pi * Z / L)
        width = (0.035 + 0.02 * (preset == "tropical_river_basin")) * L
        channel = np.exp(-((X - meander) / width) ** 2)
        flood = np.exp(-((X - meander) / (0.22 * L)) ** 2)
        h = 4.0 + relief * (0.35 + 0.5 * flood * (1.0 - water * 0.5)) - relief * 0.35 * channel + 0.09 * relief * waves * (0.5 + 0.5 * ero)
        if preset == "tropical_river_basin":
            hills = 0.35 * relief * (1.0 - flood) * (0.7 + 0.3 * np.sin(7 * Z / L) ** 2)
            h = h + hills
    elif preset == "coastal_cliff":
        coast = 0.52 * L + 0.05 * L * np.sin(2 * math.pi * Z / L)
        land = (X < coast).astype(np.float64)
        dist = (coast - X) / L
        h = np.where(X < coast, 0.25 * relief + relief * 0.7 * np.clip(dist * 5.0, 0.0, 1.0), -0.1 * relief + relief * 0.15 * (X - coast) / L)
        # cliff face steepness near coast
        cliff = np.exp(-((X - (coast - 0.03 * L)) / (0.035 * L)) ** 2)
        h = h - relief * 0.25 * cliff * (0.5 + ero) + 0.1 * relief * waves * land
    elif preset == "sandy_beach_dune":
        coast = 0.35 * L + 0.05 * L * np.sin(2 * math.pi * Z / L)
        h = np.where(X < coast, -0.12 * relief - 0.3 * relief * (coast - X) / L * 0.5,
                     0.02 * relief + 0.16 * relief * np.sin(2 * math.pi * (X - coast) / (0.25 * L)) ** 2 * np.exp(-((X - coast) / (0.6 * L)) ** 2))
        h = h + 0.04 * relief * waves * (0.3 + 0.7 * arid)
    elif preset == "estuary_delta":
        mouth_x = 0.35 * L
        trunk = np.exp(-((Z - (0.5 * L + 0.06 * L * np.sin(2 * math.pi * X / L))) / (0.05 * L)) ** 2)
        fans = np.exp(-((X - 0.5 * L) / (0.35 * L)) ** 2) * (X > mouth_x)
        h = 3.0 + relief * 0.35 * fans - relief * 0.3 * trunk * (X < 0.6 * L) - 6.0 * np.clip((X - 0.62 * L) / (0.38 * L), 0, 1)
        h = h + 0.06 * relief * waves * fans
    elif preset in ("continental_shelf", "deep_ocean_trench"):
        if preset == "continental_shelf":
            slope_x = 0.25 * L + 0.35 * L * (0.5 + 0.5 * np.tanh((X - 0.55 * L) / (0.12 * L)))
            h = 8.0 - 0.15 * relief - 0.85 * relief * np.clip((X - slope_x) / (0.55 * L), 0.0, 1.0)
            h = h + 0.03 * relief * waves
        else:
            trench = np.exp(-((X - cx) / (0.12 * L)) ** 2)
            arc = np.exp(-((X - (cx + 0.24 * L)) / (0.08 * L)) ** 2)
            h = -0.45 * relief - 0.55 * relief * trench + 0.55 * relief * arc + 0.05 * relief * waves
            h = h + 2.0
    elif preset == "middle_plateau":
        plateau = 0.55 * relief * (0.6 + 0.4 * np.tanh((Z - 0.3 * L) / (0.1 * L)))
        dissect = 0.2 * relief * np.abs(np.sin(2 * math.pi * X / (0.38 * L))) ** 1.5 * (1.0 - 0.5 * arid)
        h = 15.0 + plateau - dissect * ero + 0.12 * relief * waves * (0.3 + res)
    else:
        raise ValueError(f"unsupported preset: {preset}")
    # sea level / erosion clipping shaping (still synthetic)
    sea = float(v["sea_level_m"])
    if preset not in ("continental_shelf", "deep_ocean_trench"):
        h = h + sea
    h = h.astype(np.float32)
    meta = {
        "source_id": f"synthetic_generator:{preset}", "provenance": "synthetic", "synthetic": True,
        "preset": preset, "conditions": cond, "seed": int(seed),
        "vertical_reference": "preset_relative_datum",
        "licence": "project-generated synthetic data",
        "note": "process-conditioned synthetic landscape prior; not measured terrain and not a calibrated physical simulation",
        "generator": "deterministic analytic process-structured preset generator",
    }
    hf = Heightfield(size, size, 0.0, size * pixel_size_m, pixel_size_m, 0, h, meta)
    return hf, cond


def build_conditional_patch_dataset(presets: Sequence[str] | None = None, *, n_per_preset: int = 8,
                                    patch_size: int = 8, pixel_size_m: float = 20.0,
                                    seed: int = 0, include_real_patches: bool = False) -> dict[str, Any]:
    """Build synthetic (optionally real) patches with conditions for VAE training.

    Real patches, when requested, come from locally prepared heightfields and
    are tagged ``measured``; synthetic presets are tagged ``synthetic``.  The
    returned dictionary preserves per-patch provenance and conditions.
    """
    presets = list(presets or PRESET_NAMES)
    rng = np.random.default_rng(int(seed) + 7)
    patches, nums, cats, prov, names = [], [], [], [], []
    for pi, preset in enumerate(presets):
        for k in range(int(n_per_preset)):
            hf, cond = generate_synthetic_landscape(preset, size=max(16, patch_size * 2), pixel_size_m=pixel_size_m,
                                                    seed=int(seed) + pi * 1000 + k)
            # crop deterministic varied patch (with random flips for diversity but explicit seed)
            ox = int(rng.integers(0, hf.width - patch_size + 1)); oz = int(rng.integers(0, hf.height - patch_size + 1))
            patch = np.asarray(hf.data[oz:oz + patch_size, ox:ox + patch_size], dtype=np.float64)
            if rng.random() < 0.5:
                patch = patch[:, ::-1]
            if rng.random() < 0.5:
                patch = patch[::-1, :]
            patches.append(patch.copy())
            nums.append(cond["numeric"]); cats.append(cond["categorical"][0])
            prov.append("synthetic"); names.append(preset)
    provenance_counts = {"synthetic": len(patches)}
    if include_real_patches:
        # Real terrain patches have no measured climate/geology conditioning layers
        # locally; attaching synthetic preset conditions to measured patches would
        # fabricate provenance.  We therefore return them separately as unlabeled
        # measured patches for held-out statistical evaluation only.
        from ..config import ProjectPaths
        processed = ProjectPaths().cache_dir / "processed"
        real_patches = []
        if processed.exists():
            for path in sorted(processed.glob("*.tslh"))[:6]:
                hf = Heightfield.load(path)
                if hf.width < patch_size or hf.height < patch_size:
                    continue
                for k in range(int(n_per_preset)):
                    if hf.width == patch_size and hf.height == patch_size:
                        ox = oz = 0
                    else:
                        ox = int(rng.integers(0, hf.width - patch_size + 1))
                        oz = int(rng.integers(0, hf.height - patch_size + 1))
                    patch = np.asarray(hf.data[oz:oz + patch_size, ox:ox + patch_size], dtype=np.float64)
                    if np.isfinite(patch).all():
                        real_patches.append((patch, path.stem))
        provenance_counts["measured_unlabeled_eval_patches"] = len(real_patches)
        return {"patches": np.asarray(patches, dtype=np.float64),
                "numeric": np.asarray(nums, dtype=np.float64),
                "categorical": np.asarray(cats, dtype=np.int64)[:, None],
                "provenance": np.asarray(prov, dtype=object),
                "preset_names": list(names), "provenance_counts": provenance_counts,
                "real_eval_patches": real_patches,
                "pixel_size_m": float(pixel_size_m),
                "condition_names": list(CONDITION_NAMES), "preset_vocab": list(PRESET_NAMES),
                "note": "synthetic patches carry synthetic conditions; measured patches are kept separate and are NOT assigned invented conditions"}
    return {"patches": np.asarray(patches, dtype=np.float64),
            "numeric": np.asarray(nums, dtype=np.float64),
            "categorical": np.asarray(cats, dtype=np.int64)[:, None],
            "provenance": np.asarray(prov, dtype=object),
            "preset_names": list(names), "provenance_counts": provenance_counts,
            "pixel_size_m": float(pixel_size_m),
            "condition_names": list(CONDITION_NAMES), "preset_vocab": list(PRESET_NAMES),
            "note": "synthetic patches are explicitly labelled; never mix with measured data without provenance"}


# ---------------------------------------------------------------------------
# Generation evaluation and conversion to existing pipelines
# ---------------------------------------------------------------------------

def save_conditional_vae(model: ConditionalVAE, path: str | Path, extra: dict[str, Any] | None = None) -> Path:
    import json
    from pathlib import Path as _P
    p = _P(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"p::{k}": np.asarray(v) for k, v in model.param_state().items()}
    meta = {"format": "ConditionalVAE", "version": 1, "config": copy.deepcopy(model.config.__dict__),
            "extra": extra or {}, "provenance": "synthetic generator; outputs simulated",
            "condition_names": list(CONDITION_NAMES), "preset_vocab": list(PRESET_NAMES)}
    arrays["meta_json"] = np.array(json.dumps(meta))
    np.savez_compressed(p, **arrays)
    return p


def load_conditional_vae(path: str | Path) -> tuple[ConditionalVAE, dict[str, Any]]:
    import json
    from pathlib import Path as _P
    d = np.load(_P(path), allow_pickle=False)
    meta = json.loads(str(d["meta_json"]))
    if meta.get("format") != "ConditionalVAE":
        raise ValueError("not a ConditionalVAE checkpoint")
    model = ConditionalVAE(ConditionalVAEConfig.from_dict(meta["config"]))
    state = {k[3:]: d[k] for k in d.files if k.startswith("p::")}
    model.load_param_state(state)
    return model, meta


def synthetic_patch_heightfield(patch: np.ndarray, pixel_size_m: float, condition: dict[str, Any] | None = None,
                                *, seed: int = 0, source: str = "conditional_vae_generation") -> Heightfield:
    """Wrap a generated patch as an explicitly synthetic Heightfield."""
    a = np.asarray(patch, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError("patch must be 2-D")
    h, w = a.shape
    meta = {
        "source_id": source, "provenance": "synthetic", "synthetic": True,
        "condition": copy.deepcopy(condition) if isinstance(condition, dict) else None,
        "seed": int(seed), "vertical_reference": "generator_relative_datum",
        "licence": "project-generated synthetic data",
        "note": "generated landscape patch; not measured terrain; conditions are prescribed not observed",
    }
    return Heightfield(w, h, 0.0, h * float(pixel_size_m), float(pixel_size_m), 0, a, meta)


def generated_sample_set(patch: np.ndarray, pixel_size_m: float, *, condition: dict[str, Any] | None = None,
                         seed: int = 0, n_surface: int = 80, n_near: int = 50,
                         n_interior: int = 20, n_exterior: int = 20, n_uniform: int = 20) -> SampleSet:
    """Convert a generated patch into a simulated SampleSet for the existing trainer."""
    hf = synthetic_patch_heightfield(patch, pixel_size_m, condition, seed=seed)
    s = heightfield_ground_truth(hf, "synthetic_generation", "train",
                                 n_surface=n_surface, n_near=n_near, n_interior=n_interior,
                                 n_exterior=n_exterior, n_uniform=n_uniform, seed=seed,
                                 near_band_m=max(2.0 * pixel_size_m, 2.0), max_valid_fraction=0.8)
    s.provenance = np.full(len(s), "simulated", dtype=s.provenance.dtype)
    s.metadata.update({"synthetic": True, "provenance": "simulated",
                       "generator": "conditional_vae_or_synthetic_patch",
                       "condition": copy.deepcopy(condition) if isinstance(condition, dict) else None,
                       "note": "generated terrain training samples; not measured"})
    return s


def _patch_stats(patch: np.ndarray, pixel_size_m: float) -> dict[str, Any]:
    from ..datasets.geomorphology import extract_hydrology
    p = np.asarray(patch, dtype=np.float32)
    h, w = p.shape
    hf = Heightfield(w, h, 0.0, h * pixel_size_m, pixel_size_m, 0, p, {})
    gz, gx = np.gradient(p.astype(np.float64), pixel_size_m)
    slope = np.degrees(np.arctan(np.hypot(gx, gz)))
    hydro = extract_hydrology(hf, channel_threshold_cells=max(4.0, 0.08 * h * w))
    return {"mean_slope_deg": float(np.nanmean(slope)), "max_slope_deg": float(np.nanmax(slope)),
            "std_height_m": float(np.std(p)), "range_height_m": float(np.max(p) - np.min(p)),
            "channel_fraction": float(np.mean(hydro["channel_mask"])),
            "roughness_m": float(np.std(np.diff(p.astype(np.float64), axis=0)))}


def evaluate_conditional_generation(model: ConditionalVAE, dataset: dict[str, Any] | None = None, *,
                                    presets: Sequence[str] | None = None, n_samples: int = 6,
                                    seed: int = 123, pixel_size_m: float | None = None,
                                    near_duplicate_tolerance_m: float | None = None) -> dict[str, Any]:
    """Evaluate diversity, conditioning response, memorisation and terrain structure."""
    if dataset is not None:
        train_patches = np.asarray(dataset["patches"], dtype=np.float64).reshape(len(dataset["patches"]), -1)
        px = float(pixel_size_m or dataset.get("pixel_size_m", 10.0))
    else:
        train_patches = None
        px = float(pixel_size_m or 10.0)
    presets = list(presets or PRESET_NAMES)
    per_preset: dict[str, Any] = {}
    generated_by_preset: dict[str, np.ndarray] = {}
    condition_by_preset: dict[str, dict[str, Any]] = {}
    all_samples = []
    memorisation_min = []
    for pi, preset in enumerate(presets):
        cond = condition_vector(preset)
        condition_by_preset[preset] = cond
        samples = model.sample(cond, n_samples=int(n_samples), seed=int(seed) + pi * 131)
        generated_by_preset[preset] = samples
        all_samples.append(samples.reshape(int(n_samples), -1))
        flat = samples.reshape(len(samples), -1)
        # within-preset diversity (pairwise RMSE) and height variability
        pair_rmse = []
        for i in range(len(flat)):
            for j in range(i + 1, len(flat)):
                pair_rmse.append(float(np.sqrt(np.mean((flat[i] - flat[j]) ** 2))))
        mean_pair = float(np.mean(pair_rmse)) if pair_rmse else 0.0
        pstd = float(np.mean(np.std(flat, axis=0)))
        stats = [_patch_stats(s, px) for s in samples]
        per_preset[preset] = {
            "samples": int(n_samples), "within_preset_pairwise_rmse_m": mean_pair,
            "within_preset_mean_std_m": pstd,
            "unique_sample_fraction": float(len(np.unique(np.round(flat, 6), axis=0)) / max(1, len(flat))),
            "mean_slope_deg": float(np.mean([s["mean_slope_deg"] for s in stats])),
            "mean_std_height_m": float(np.mean([s["std_height_m"] for s in stats])),
            "mean_roughness_m": float(np.mean([s["roughness_m"] for s in stats])),
            "mean_channel_fraction": float(np.mean([s["channel_fraction"] for s in stats])),
            "spectral_radial_slope_diversity": None,
        }
        if train_patches is not None:
            dist = np.sqrt(np.mean((flat[:, None, :] - train_patches[None, :, :]) ** 2, axis=2))
            dmin = dist.min(axis=1)
            memorisation_min.extend(dmin.tolist())
            per_preset[preset]["min_rmse_to_training_patch_mean_m"] = float(dmin.mean())
            per_preset[preset]["min_rmse_to_training_patch_min_m"] = float(dmin.min())
    # spectral summaries per generated preset (mean radial spectrum and anisotropy)
    from ..spectral import radial_power_spectrum, directional_power_spectrum
    spectral_summary = {}
    for preset, samples in generated_by_preset.items():
        specs = [radial_power_spectrum(s, px, bins=8) for s in samples]
        stack_p = np.stack([s["power"] for s in specs], axis=0)
        cnt_p = np.sum(np.isfinite(stack_p), axis=0)
        powers = np.where(cnt_p > 0, np.nansum(np.where(np.isfinite(stack_p), stack_p, 0.0), axis=0) / np.maximum(cnt_p, 1), np.nan)
        dirs = [directional_power_spectrum(s, px, n_directions=6) for s in samples]
        aniso = [float(d["anisotropy"]) for d in dirs]
        spectral_summary[preset] = {
            "mean_radial_log_power": [float(np.log(max(v, 1e-30))) for v in powers],
            "resolved_band_fraction": float(specs[0]["resolved_band_fraction"]),
            "anisotropy_mean": float(np.mean(aniso)),
            "anisotropy_std": float(np.std(aniso)),
        }
        per_preset[preset]["spectral_radial_slope_diversity"] = float(np.std([np.log(np.maximum(s["power"], 1e-30)) for s in specs]))
    # conditional separation: centroid distance between preset mean fields
    centroids = {p: generated_by_preset[p].reshape(len(generated_by_preset[p]), -1).mean(axis=0) for p in presets}
    inter = []
    names = list(centroids.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            inter.append(float(np.sqrt(np.mean((centroids[names[i]] - centroids[names[j]]) ** 2))))
    all_flat = np.concatenate(all_samples, axis=0) if all_samples else np.zeros((0, 1))
    if memorisation_min:
        tol = float(near_duplicate_tolerance_m) if near_duplicate_tolerance_m is not None else max(0.5, 0.01 * float(np.std(train_patches)))
        near_frac = float(np.mean(np.asarray(memorisation_min) <= tol))
        memorisation = {"train_patches": int(train_patches.shape[0]), "min_rmse_mean_m": float(np.mean(memorisation_min)),
                        "min_rmse_min_m": float(np.min(memorisation_min)),
                        "near_duplicate_tolerance_m": tol,
                        "near_duplicate_fraction": near_frac,
                        "note": "nearest-patch distance in raw patch space; detects literal copies, approximate memorisation requires broader tests"}
    else:
        memorisation = {"available": False, "note": "no training patches supplied for memorisation check"}
    return {
        "presets": presets, "n_samples_per_preset": int(n_samples), "seed": int(seed),
        "generated_provenance": "synthetic", "pixel_size_m": px,
        "per_preset": per_preset, "spectral_summary": spectral_summary,
        "diversity": {
            "mean_within_preset_pairwise_rmse_m": float(np.mean([v["within_preset_pairwise_rmse_m"] for v in per_preset.values()])),
            "overall_patch_std_m": float(np.mean(np.std(all_flat, axis=0))),
            "unique_sample_fraction": float(len(np.unique(np.round(all_flat, 6), axis=0)) / max(1, all_flat.shape[0])),
            "mean_inter_preset_centroid_rmse_m": float(np.mean(inter)) if inter else 0.0,
            "inter_preset_centroid_rmse_m": inter,
            "conditioning_response": "centroid separation measures response to prescribed conditions; not proof of physical causality",
        },
        "memorisation": memorisation,
        "held_out_evaluation": {"evaluation_seed": int(seed), "training_used_for_memorisation_check": dataset is not None,
                                "note": "generated outputs are synthetic and evaluated on held-out generation seeds; no claim of measured-terrain generalisation from this alone"},
    }
