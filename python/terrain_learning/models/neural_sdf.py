"""Neural implicit SDF: Fourier and/or hash-grid encoding + MLP, with an
optional bounded residual output mode R(p) = A * tanh(f(p) / A) and exact
forward-mode spatial derivatives for Eikonal / normal losses.

The model maps local metric coordinates p = (x, y, z) in metres to a signed
distance in metres, using internal normalisation q = (p - center) / half_extent.
Both the Tensor (training) and NumPy (fast inference / export reference) paths
implement the identical arithmetic.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from ..autodiff import tensor as T
from ..autodiff.nn import Adam, FourierEncoding, HashGridEncoding, MLP, activation_name


def default_neural_config() -> dict[str, Any]:
    return {
        "encoding": "fourier",
        "fourier": {"num_frequencies": 4, "include_input": True, "sigma": 1.0,
                    "axis_aligned": False, "seed": 0},
        "hash": {"num_levels": 3, "base_resolution": 4, "max_resolution": 16,
                 "features_per_level": 2, "table_size": 512},
        "mlp": {"width": 64, "depth_hidden": 3, "activation": "silu", "final_scale": 0.1},
        "residual": {"enabled": False, "amplitude": 0.0},
        "seed": 0,
    }


def merge_neural_config(user: dict[str, Any] | None) -> dict[str, Any]:
    cfg = copy.deepcopy(default_neural_config())
    for k, v in (user or {}).items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k].update(v)
        else:
            cfg[k] = copy.deepcopy(v)
    return cfg


class NeuralSdfConfig:
    def __init__(self, user: dict[str, Any] | None = None):
        self.data = merge_neural_config(user)
        self.encoding = str(self.data.get("encoding", "fourier")).lower()
        if self.encoding not in ("fourier", "hash", "fourier_hash", "none"):
            raise ValueError(f"unknown neural encoding: {self.encoding}")
        self.fourier_cfg = dict(self.data["fourier"])
        self.hash_cfg = dict(self.data["hash"])
        self.mlp_cfg = dict(self.data["mlp"])
        self.residual_cfg = dict(self.data["residual"])
        self.seed = int(self.data.get("seed", 0))
        self.use_fourier = self.encoding in ("fourier", "fourier_hash")
        self.use_hash = self.encoding in ("hash", "fourier_hash")
        if self.encoding == "none" and self.fourier_cfg.get("include_input", True):
            self.include_input = True
        else:
            self.include_input = bool(self.fourier_cfg.get("include_input", True))
        self.amplitude: float | None = None
        if self.residual_cfg.get("enabled", False):
            self.amplitude = float(self.residual_cfg.get("amplitude", 0.0))
            if self.amplitude <= 0.0:
                self.amplitude = None
        self.activation = activation_name(self.mlp_cfg.get("activation", "silu"))

    def encoding_dim(self) -> int:
        dim = 0
        if self.use_fourier:
            nf = int(self.fourier_cfg.get("num_frequencies", 4))
            dim += 2 * 3 * nf + (3 if self.fourier_cfg.get("include_input", True) else 0)
        if self.use_hash:
            dim += int(self.hash_cfg["num_levels"]) * int(self.hash_cfg["features_per_level"])
        if self.encoding == "none":
            dim += 3
        return dim


class NeuralSdf:
    def __init__(self, config: dict[str, Any] | None, bounds_min, bounds_max):
        self.config = NeuralSdfConfig(config)
        self.bounds_min = np.asarray(bounds_min, dtype=np.float64).reshape(3)
        self.bounds_max = np.asarray(bounds_max, dtype=np.float64).reshape(3)
        if np.any(self.bounds_max <= self.bounds_min):
            raise ValueError("model bounds must have positive extent on every axis")
        self.center = 0.5 * (self.bounds_min + self.bounds_max)
        self.half_extent = 0.5 * (self.bounds_max - self.bounds_min)
        self.amplitude = self.config.amplitude

        gen = np.random.default_rng(self.config.seed)
        self.fourier: FourierEncoding | None = None
        self.hash: HashGridEncoding | None = None
        self.raw_fourier_weight: np.ndarray | None = None
        if self.config.use_fourier:
            fc = self.config.fourier_cfg
            self.fourier = FourierEncoding(
                num_frequencies=int(fc.get("num_frequencies", 4)),
                include_input=bool(fc.get("include_input", True)),
                sigma=float(fc.get("sigma", 1.0)),
                axis_aligned=bool(fc.get("axis_aligned", False)),
                seed=int(fc.get("seed", self.config.seed)),
            )
            self.raw_fourier_weight = self.fourier.weight.copy()
        if self.config.use_hash:
            hc = self.config.hash_cfg
            self.hash = HashGridEncoding(
                num_levels=int(hc["num_levels"]),
                base_resolution=int(hc["base_resolution"]),
                max_resolution=int(hc["max_resolution"]),
                features_per_level=int(hc["features_per_level"]),
                table_size=int(hc["table_size"]),
                generator=gen,
            )
        self.mlp = MLP(
            input_dim=self.config.encoding_dim(),
            width=int(self.config.mlp_cfg.get("width", 64)),
            depth_hidden=int(self.config.mlp_cfg.get("depth_hidden", 3)),
            activation=self.config.mlp_cfg.get("activation", "silu"),
            generator=gen,
            final_scale=float(self.config.mlp_cfg.get("final_scale", 0.1)),
        )

    # ---- parameters ------------------------------------------------------
    def parameters(self) -> list[T.Tensor]:
        params: list[T.Tensor] = []
        if self.hash is not None:
            params.extend(self.hash.parameters())
        params.extend(self.mlp.parameters())
        return params

    def num_parameters(self) -> int:
        return sum(p.data.size for p in self.parameters())

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = None

    def param_state(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        if self.hash is not None:
            out["hash.table"] = self.hash.table.data.copy()
        out.update(self.mlp.state("mlp"))
        return out

    def load_param_state(self, state: dict[str, np.ndarray]) -> None:
        if self.hash is not None and "hash.table" in state:
            t = np.asarray(state["hash.table"], dtype=np.float64)
            if t.shape != self.hash.table.data.shape:
                raise ValueError("hash table shape mismatch")
            self.hash.table.data = t.copy()
        self.mlp.load_state(state, "mlp")

    # ---- helpers ---------------------------------------------------------
    def normalize_np(self, p: np.ndarray) -> np.ndarray:
        return (np.asarray(p, dtype=np.float64) - self.center) / self.half_extent

    def _encode_dual(self, q: np.ndarray, need_grad: bool):
        parts_v = []
        parts_g = []
        dim = 0
        if self.fourier is not None:
            enc = self.fourier.encode(q, need_grad)
            parts_v.append(enc.value)
            if need_grad:
                parts_g.append(enc.grad)
            dim += enc.value.shape[-1]
        if self.hash is not None:
            enc = self.hash.encode(q, need_grad)
            parts_v.append(enc.value)
            if need_grad:
                parts_g.append(enc.grad)
            dim += enc.value.shape[-1]
        if self.config.encoding == "none":
            parts_v.append(T.tensor(q, requires_grad=False))
            if need_grad:
                parts_g.append(T.tensor(np.broadcast_to(np.eye(3), (q.shape[0], 3, 3)).copy(), requires_grad=False))
            dim += 3
        if len(parts_v) == 1:
            v = parts_v[0]
            g = parts_g[0] if need_grad else None
        else:
            v = T.concat(parts_v, axis=-1)
            g = T.concat(parts_g, axis=-1) if need_grad else None
        assert v.shape[-1] == dim == self.config.encoding_dim(), (v.shape, dim, self.config.encoding_dim())
        return v, g

    def forward(self, p: np.ndarray, need_grad: bool = False):
        """Training path: returns (D (N,), grad_p D (N,3) or None) as Tensors.

        ``p`` is a constant numpy array of local metric points.  All network
        parameters and hash tables are Tensor nodes, so calling ``backward`` on
        any loss of the returned values (including gradients of ``grad_p D``
        for Eikonal/normal terms) differentiates exactly through both the
        forward-mode spatial derivative and the reverse-mode parameter graph.
        """
        p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
        q = self.normalize_np(p)
        v, g = self._encode_dual(q, need_grad)
        d, grad_q = self.mlp.forward_dual(v, g if need_grad else None)
        if self.amplitude is not None:
            a = float(self.amplitude)
            raw = d
            d = T.tanh(raw / a) * a
            if need_grad:
                th = d / a
                grad_q = grad_q * (1.0 - th * th).reshape((-1, 1))
        grad_p = None
        if need_grad:
            inv_h = 1.0 / self.half_extent
            grad_p = grad_q * T.tensor(inv_h[None, :], requires_grad=False)
        return d, grad_p

    # ---- fast NumPy inference --------------------------------------------
    def _encode_numpy(self, q: np.ndarray) -> np.ndarray:
        parts = []
        if self.fourier is not None:
            W = self.fourier.weight
            if self.fourier.include_input:
                parts.append(q)
            if W.shape[0] > 0:
                proj = q @ W.T
                parts.append(np.sin(proj))
                parts.append(np.cos(proj))
        if self.hash is not None:
            h = self.hash
            table = h.table.data
            for res in h.resolutions:
                s = q * res
                i0 = np.floor(s).astype(np.int64)
                f = s - i0
                fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
                corners = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
                                    [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]], dtype=np.int64)
                out = np.zeros((q.shape[0], table.shape[1]), dtype=np.float64)
                for c in range(8):
                    ix = i0[:, 0] + corners[c, 0]
                    iy = i0[:, 1] + corners[c, 1]
                    iz = i0[:, 2] + corners[c, 2]
                    wx = fx if corners[c, 0] else (1.0 - fx)
                    wy = fy if corners[c, 1] else (1.0 - fy)
                    wz = fz if corners[c, 2] else (1.0 - fz)
                    w = wx * wy * wz
                    p1, p2, p3 = np.uint64(1), np.uint64(2654435761), np.uint64(805459861)
                    idx = (((ix.astype(np.uint64) * p1) ^ (iy.astype(np.uint64) * p2) ^
                            (iz.astype(np.uint64) * p3)) % np.uint64(h.table_size)).astype(np.int64)
                    out += table[idx] * w[:, None]
                parts.append(out)
        if self.config.encoding == "none":
            parts.append(q)
        return np.concatenate(parts, axis=-1)

    def eval_numpy(self, p: np.ndarray) -> np.ndarray:
        """Pure NumPy forward pass matching the Tensor path (float64)."""
        p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
        q = self.normalize_np(p)
        h = self._encode_numpy(q)
        for i, layer in enumerate(self.mlp.layers):
            h = h @ layer["W"].data + layer["b"].data
            if i < len(self.mlp.layers) - 1:
                h = _act_np(h, self.config.activation)
        d = h.reshape(-1)
        if self.amplitude is not None:
            d = self.amplitude * np.tanh(d / self.amplitude)
        return d

    # ---- analytic Lipschitz bound ---------------------------------------
    def analytic_lipschitz_bound(self) -> float:
        """Validated analytic upper bound on ||grad_p D|| in metres.

        Encoding Lipschitz: Fourier features [sin(w_j.q), cos(w_j.q)] have
        gradient norm exactly sqrt(sum_j ||w_j||^2) (plus 1 for raw-coordinate
        channels);
        each hash-grid level has gradient norm <= 2 * res_l * sqrt(F)
        (trilinear weights have gradient norm <= 2*res per axis); raw
        coordinates contribute 1.  The MLP is bounded by the product of
        weight matrix spectral norms times the maximum activation derivative.
        Output scaling by amplitude (tanh) never increases the bound.  The
        result is converted from q-space to physical metres by dividing by the
        smallest half-extent.  It is conservative (validated), not tight.
        """
        enc_lip = 0.0
        if self.fourier is not None:
            f = self.fourier
            row_norms_sq = float(np.sum(f.weight ** 2)) if f.weight.size else 0.0
            lip = math.sqrt(row_norms_sq) if f.weight.size else 0.0
            if f.include_input:
                lip += 1.0
            enc_lip += lip
        if self.hash is not None:
            h = self.hash
            # At each level the trilinear weights have per-axis derivative
            # magnitude <= 2 * res_l; the feature vectors are bounded by the
            # largest row norm in the table.  Summing over levels and axes
            # gives a conservative bound.
            row_norms = np.sqrt(np.sum(h.table.data ** 2, axis=1)) if h.table.data.size else np.zeros(1)
            max_feature_norm = float(np.max(row_norms))
            enc_lip += 2.0 * float(np.sum(h.resolutions)) * math.sqrt(3.0) * max_feature_norm
        if self.config.encoding == "none":
            enc_lip += 1.0
        mlp_lip = 1.0
        act = self.config.activation
        act_lip = {"relu": 1.0, "tanh": 1.0, "silu": 1.1000001, "sine": 1.0,
                   "sigmoid": 0.25, "softplus": 1.0}.get(act, 1.2)
        n_hidden = len(self.mlp.layers) - 1
        mlp_lip *= act_lip ** n_hidden
        for layer in self.mlp.layers:
            # spectral norm via largest singular value (exact, cheap)
            sv = np.linalg.svd(layer["W"].data, compute_uv=False)
            mlp_lip *= float(sv[0]) if sv.size else 0.0
        min_half = float(np.min(self.half_extent))
        return enc_lip * mlp_lip / max(min_half, 1e-12)

    def local_interval_lipschitz(self, box_min, box_max) -> dict[str, Any]:
        """Certified local upper bound on ||grad_p D|| over a physical box.

        Uses interval propagation through the Fourier/plain MLP (see
        training/interval_lipschitz.py); hash-grid encodings return an
        explicit unsupported result.  This is a valid upper bound for exact
        arithmetic, tighter than the global spectral-product bound on many
        boxes, and can feed the runtime local-Lipschitz march callback.
        """
        from ..training.interval_lipschitz import interval_local_lipschitz_bound
        return interval_local_lipschitz_bound(self, box_min, box_max)

    # ---- misc ------------------------------------------------------------
    def describe(self) -> dict[str, Any]:
        return {
            "kind": "neural_mlp",
            "config": copy.deepcopy(self.config.data),
            "encoding_dim": self.config.encoding_dim(),
            "num_parameters": int(self.num_parameters()),
            "residual_amplitude": self.amplitude,
            "input": "normalised q = (p - center) / half_extent, p in local metric metres (x east, y up, z south)",
            "output": "signed distance in metres (negative inside)",
            "activation": self.config.activation,
            "mlp_layers": [
                {"in": layer["W"].shape[0], "out": layer["W"].shape[1]}
                for layer in self.mlp.layers
            ],
        }


def _act_np(x: np.ndarray, name: str) -> np.ndarray:
    if name == "silu":
        return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))
    if name == "tanh":
        return np.tanh(x)
    if name == "relu":
        return np.maximum(x, 0.0)
    if name == "sine":
        return np.sin(x)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))
    if name == "softplus":
        return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)
    raise ValueError(name)
