"""Neural building blocks on top of the reverse-mode Tensor: parameters,
MLP, Fourier / hash-grid encodings with forward-mode spatial derivatives
(dual values), Adam, and checkpoint helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from . import tensor as T
from .tensor import Tensor

# ---------------------------------------------------------------------------
# Parameters / initialisation
# ---------------------------------------------------------------------------

def init_weight(fan_in: int, fan_out: int, generator: np.random.Generator,
                scheme: str = "xavier", scale: float = 1.0, requires_grad: bool = True) -> Tensor:
    if scheme == "xavier":
        std = math.sqrt(2.0 / (fan_in + fan_out))
    elif scheme == "he":
        std = math.sqrt(2.0 / fan_in)
    elif scheme == "lecun":
        std = math.sqrt(1.0 / fan_in)
    elif scheme == "small":
        std = 0.01 * math.sqrt(1.0 / fan_in)
    else:
        std = float(scheme)
    w = generator.standard_normal((fan_in, fan_out)) * std * scale
    return T.tensor(w, requires_grad=requires_grad)


def init_bias(n: int, value: float = 0.0, requires_grad: bool = True) -> Tensor:
    return T.tensor(np.full(n, value, dtype=np.float64), requires_grad=requires_grad)


def linear(x, W: Tensor, b: Tensor | None) -> Tensor:
    y = x @ W
    if b is not None:
        y = y + b
    return y


# ---------------------------------------------------------------------------
# Activations (value + derivative)
# ---------------------------------------------------------------------------

def activation_name(name: str) -> str:
    n = name.lower()
    if n in ("silu", "swish"):
        return "silu"
    if n == "tanh":
        return "tanh"
    if n == "relu":
        return "relu"
    if n in ("sine", "sin"):
        return "sine"
    if n == "sigmoid":
        return "sigmoid"
    if n == "softplus":
        return "softplus"
    raise ValueError(f"unknown activation: {name}")


def apply_activation(x: Tensor, name: str) -> Tensor:
    if name == "silu":
        return T.silu(x)
    if name == "tanh":
        return T.tanh(x)
    if name == "relu":
        return T.relu(x)
    if name == "sine":
        return T.sin(x)
    if name == "sigmoid":
        return T.sigmoid(x)
    if name == "softplus":
        return T.softplus(x)
    raise ValueError(name)


def activation_derivative(x_data: np.ndarray, y_data: np.ndarray, name: str) -> np.ndarray:
    """Derivative as a constant array at x (diagnostics / numpy inference)."""
    if name == "silu":
        s = 1.0 / (1.0 + np.exp(-np.clip(x_data, -60.0, 60.0)))
        return s * (1.0 + x_data * (1.0 - s))
    if name == "tanh":
        return 1.0 - y_data * y_data
    if name == "relu":
        return (x_data > 0.0).astype(np.float64)
    if name == "sine":
        return np.cos(x_data)
    if name == "sigmoid":
        return y_data * (1.0 - y_data)
    if name == "softplus":
        return 1.0 / (1.0 + np.exp(-np.clip(x_data, -60.0, 60.0)))
    raise ValueError(name)


def activation_derivative_tensor(pre: Tensor, y: Tensor, name: str) -> Tensor:
    """Derivative f'(pre) as a differentiable Tensor.

    Keeping the derivative in the autodiff graph is what makes the gradient of
    the Eikonal loss (which depends on grad_p D) exact with respect to the
    parameters: the derivative of f' with respect to the pre-activation is the
    second-order term of the network.
    """
    if name == "silu":
        s = T.sigmoid(pre)
        return s * (1.0 + pre * (1.0 - s))
    if name == "tanh":
        return 1.0 - y * y
    if name == "relu":
        return T.tensor((pre.data > 0.0).astype(np.float64), requires_grad=False)
    if name == "sine":
        return T.cos(pre)
    if name == "sigmoid":
        return y * (1.0 - y)
    if name == "softplus":
        return T.sigmoid(pre)
    raise ValueError(name)


# ---------------------------------------------------------------------------
# MLP
# ---------------------------------------------------------------------------

class MLP:
    """Fully connected network: input_dim -> width x depth_hidden -> 1.

    Parameters are Tensors stored in ``self.params`` (ordered dict-like list of
    (name, Tensor)).  ``forward`` accepts encoded features; ``forward_dual``
    also propagates forward-mode spatial derivatives ``grad`` of shape
    (N, 3, input_dim) and returns (value (N,), gradient (N, 3)).
    """

    def __init__(self, input_dim: int, width: int, depth_hidden: int, activation: str,
                 generator: np.random.Generator, final_scale: float = 0.01):
        self.input_dim = int(input_dim)
        self.width = int(width)
        self.depth_hidden = int(depth_hidden)
        self.activation = activation_name(activation)
        self.layers: list[dict[str, Tensor]] = []
        dims = [self.input_dim] + [self.width] * self.depth_hidden + [1]
        for li in range(len(dims) - 1):
            fan_in, fan_out = dims[li], dims[li + 1]
            is_last = li == len(dims) - 2
            scheme = "xavier" if not is_last else (final_scale, "small")
            if isinstance(final_scale, (int, float)) and final_scale != 0.01 and not is_last:
                scheme = "xavier"
            W = init_weight(fan_in, fan_out, generator,
                            scheme="small" if is_last else "xavier",
                            scale=(final_scale / 0.01 if is_last and final_scale else 1.0))
            b = init_bias(fan_out, 0.0)
            self.layers.append({"W": W, "b": b})

    def parameters(self) -> list[Tensor]:
        out: list[Tensor] = []
        for layer in self.layers:
            out.append(layer["W"])
            out.append(layer["b"])
        return out

    def num_parameters(self) -> int:
        return sum(p.data.size for p in self.parameters())

    def forward(self, x: Tensor) -> Tensor:
        h = x
        for i, layer in enumerate(self.layers):
            h = linear(h, layer["W"], layer["b"])
            if i < len(self.layers) - 1:
                h = apply_activation(h, self.activation)
        return h.reshape((-1,))

    def forward_dual(self, v: Tensor, grad: Tensor | None):
        """Forward pass with optional spatial derivative (N, 3, D)."""
        h = v
        g = grad
        for i, layer in enumerate(self.layers):
            h = linear(h, layer["W"], layer["b"])
            if g is not None:
                g = g @ layer["W"]
            if i < len(self.layers) - 1:
                pre = h
                h = apply_activation(pre, self.activation)
                if g is not None:
                    d = activation_derivative_tensor(pre, h, self.activation)
                    g = g * d.reshape((pre.shape[0], 1, pre.shape[1]))
        if g is None:
            return h.reshape((-1,)), None
        return h.reshape((-1,)), g.reshape((h.shape[0], 3))

    # ---- serialization ---------------------------------------------------
    def state(self, prefix: str = "mlp") -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for i, layer in enumerate(self.layers):
            out[f"{prefix}.layer{i}.W"] = layer["W"].data
            out[f"{prefix}.layer{i}.b"] = layer["b"].data
        return out

    def load_state(self, state: dict[str, np.ndarray], prefix: str = "mlp") -> None:
        for i, layer in enumerate(self.layers):
            layer["W"].data = np.asarray(state[f"{prefix}.layer{i}.W"], dtype=np.float64)
            layer["b"].data = np.asarray(state[f"{prefix}.layer{i}.b"], dtype=np.float64)

    def reset_parameters(self, generator: np.random.Generator, final_scale: float = 0.01) -> None:
        dims = [self.input_dim] + [self.width] * self.depth_hidden + [1]
        for li, layer in enumerate(self.layers):
            fan_in, fan_out = dims[li], dims[li + 1]
            is_last = li == len(dims) - 2
            if is_last:
                w = generator.standard_normal((fan_in, fan_out)) * (final_scale / 0.01) * 0.01 * math.sqrt(1.0 / fan_in)
            else:
                w = generator.standard_normal((fan_in, fan_out)) * math.sqrt(2.0 / (fan_in + fan_out))
            layer["W"].data = w
            layer["W"].grad = None
            layer["b"].data = np.zeros(fan_out)
            layer["b"].grad = None


# ---------------------------------------------------------------------------
# Encodings
# ---------------------------------------------------------------------------

@dataclass
class Encoded:
    value: Tensor                  # (N, F)
    grad: Tensor | None = None     # (N, 3, F): d feature / d q


class FourierEncoding:
    """Fourier features of normalised coordinates q in [-1, 1]^3.

    feature = [q (optional), sin(2^l pi (B q)), cos(2^l pi (B q))] where B is
    either the identity (axis-aligned) or a seeded Gaussian matrix with
    standard deviation ``sigma``.  Spatial derivatives are propagated in
    forward mode alongside the values.
    """

    def __init__(self, num_frequencies: int = 4, include_input: bool = True,
                 sigma: float = 1.0, axis_aligned: bool = False, seed: int = 0,
                 max_frequency: int | None = None):
        self.num_frequencies = int(num_frequencies)
        self.include_input = bool(include_input)
        self.sigma = float(sigma)
        self.axis_aligned = bool(axis_aligned)
        if axis_aligned or sigma <= 0.0:
            B = np.eye(3)
        else:
            g = np.random.default_rng(seed + 1234)
            B = g.standard_normal((3, 3)) * self.sigma
        freqs = []
        for l in range(self.num_frequencies):
            if max_frequency is not None:
                f = float(l) / max(1, self.num_frequencies - 1) * 0.0  # placeholder, unused
            freqs.append(2.0 ** l)
        rows = []
        for f in freqs:
            rows.append((f * math.pi) * B)
        self.weight = np.concatenate(rows, axis=0) if rows else np.zeros((0, 3))  # (3L, 3)
        self.output_dim = (3 if self.include_input else 0) + 2 * self.weight.shape[0]

    def config(self) -> dict[str, Any]:
        return {
            "type": "fourier",
            "num_frequencies": self.num_frequencies,
            "include_input": self.include_input,
            "sigma": self.sigma,
            "axis_aligned": self.axis_aligned or self.sigma <= 0.0,
        }

    def encode(self, q: np.ndarray, need_grad: bool = False) -> Encoded:
        q_const = T.tensor(q, requires_grad=False)                     # (N, 3)
        W = self.weight.astype(np.float64)                             # (3L, 3)
        vals = []
        grads = []
        if self.include_input:
            vals.append(q_const)
            if need_grad:
                eye = np.broadcast_to(np.eye(3), (q.shape[0], 3, 3)).copy()
                grads.append(T.tensor(eye, requires_grad=False))
        if W.shape[0] > 0:
            proj = q_const @ T.tensor(W.T, requires_grad=False)        # (N, 3L)
            s = T.sin(proj)
            c = T.cos(proj)
            vals.extend([s, c])
            if need_grad:
                # d sin(w.q)/dq_c = cos(w.q) * w_c
                c_data = c.data
                s_data = s.data
                gs = c_data[:, None, :] * W.T[None, :, :]
                gc = -s_data[:, None, :] * W.T[None, :, :]
                grads.extend([T.tensor(gs, requires_grad=False), T.tensor(gc, requires_grad=False)])
        v = T.concat(vals, axis=-1)
        g = T.concat(grads, axis=-1) if need_grad else None
        return Encoded(v, g)


def _hash_indices(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, table_size: int) -> np.ndarray:
    p1, p2, p3 = np.uint64(1), np.uint64(2654435761), np.uint64(805459861)
    x = ix.astype(np.int64).astype(np.uint64)
    y = iy.astype(np.int64).astype(np.uint64)
    z = iz.astype(np.int64).astype(np.uint64)
    h = (x * p1) ^ (y * p2) ^ (z * p3)
    return (h % np.uint64(table_size)).astype(np.int64)


class HashGridEncoding:
    """Multi-resolution hash grid (Instant-NGP style) with learnable features.

    Level l has resolution N_l = base_resolution * 2^l (clamped to
    max_resolution), a feature table of shape (table_size, features_per_level)
    and trilinear interpolation between the 8 surrounding lattice corners.
    Hashing uses the standard prime XOR hash; collisions are part of the
    method.  ``encode`` returns values and exact spatial derivatives (used for
    Eikonal / normal losses); both flow gradients into the feature tables.
    """

    def __init__(self, num_levels: int = 4, base_resolution: int = 4,
                 max_resolution: int = 32, features_per_level: int = 2,
                 table_size: int = 1024, generator: np.random.Generator | None = None):
        self.num_levels = int(num_levels)
        self.base_resolution = int(base_resolution)
        self.max_resolution = int(max_resolution)
        self.features_per_level = int(features_per_level)
        self.table_size = int(table_size)
        self.log2_hashmap_size = int(math.log2(self.table_size))
        resolutions = []
        for l in range(self.num_levels):
            r = self.base_resolution * (2 ** l)
            resolutions.append(float(min(r, self.max_resolution)))
        self.resolutions = np.asarray(resolutions, dtype=np.float64)
        gen = generator or np.random.default_rng(7)
        self.table = T.tensor(
            gen.uniform(-1e-4, 1e-4, size=(self.table_size, self.features_per_level)), requires_grad=True)
        self.output_dim = self.num_levels * self.features_per_level

    def parameters(self) -> list[Tensor]:
        return [self.table]

    def config(self) -> dict[str, Any]:
        return {
            "type": "hash_grid",
            "num_levels": self.num_levels,
            "base_resolution": self.base_resolution,
            "max_resolution": self.max_resolution,
            "features_per_level": self.features_per_level,
            "table_size": self.table_size,
        }

    def encode(self, q: np.ndarray, need_grad: bool = False) -> Encoded:
        n = q.shape[0]
        vals: list[Tensor] = []
        grads: list[Tensor] = []
        corner_sign = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
                                [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]], dtype=np.int64)
        for li, res in enumerate(self.resolutions):
            s = q * res                                          # (N, 3)
            i0 = np.floor(s).astype(np.int64)
            f = s - i0
            fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
            # Gather the 8 corner features: indices shape (N, 8)
            corner_idx = np.stack([
                _hash_indices(i0[:, 0] + corner_sign[c, 0], i0[:, 1] + corner_sign[c, 1],
                              i0[:, 2] + corner_sign[c, 2], self.table_size)
                for c in range(8)
            ], axis=1)
            feats = T.embedding(self.table, corner_idx)         # (N, 8, F)
            wx = np.stack([1.0 - fx, fx], axis=1)                # (N, 2)
            wy = np.stack([1.0 - fy, fy], axis=1)
            wz = np.stack([1.0 - fz, fz], axis=1)
            # corner order matches corner_sign: bit0=z, bit1=y, bit2=x
            cw = np.stack([
                wx[:, 0] * wy[:, 0] * wz[:, 0],
                wx[:, 0] * wy[:, 0] * wz[:, 1],
                wx[:, 0] * wy[:, 1] * wz[:, 0],
                wx[:, 0] * wy[:, 1] * wz[:, 1],
                wx[:, 1] * wy[:, 0] * wz[:, 0],
                wx[:, 1] * wy[:, 0] * wz[:, 1],
                wx[:, 1] * wy[:, 1] * wz[:, 0],
                wx[:, 1] * wy[:, 1] * wz[:, 1],
            ], axis=1)                                           # (N, 8)
            cw_t = T.tensor(cw[:, :, None], requires_grad=False)  # (N, 8, 1)
            vals.append((feats * cw_t).sum(axis=1))              # (N, F)
            if need_grad:
                # derivative weights wrt fx, fy, fz for each corner
                dwx = np.stack([-np.ones_like(fx), np.ones_like(fx)], axis=1)
                dwy = np.stack([-np.ones_like(fy), np.ones_like(fy)], axis=1)
                dwz = np.stack([-np.ones_like(fz), np.ones_like(fz)], axis=1)
                dcx = np.stack([
                    dwx[:, 0] * wy[:, 0] * wz[:, 0], dwx[:, 0] * wy[:, 0] * wz[:, 1],
                    dwx[:, 0] * wy[:, 1] * wz[:, 0], dwx[:, 0] * wy[:, 1] * wz[:, 1],
                    dwx[:, 1] * wy[:, 0] * wz[:, 0], dwx[:, 1] * wy[:, 0] * wz[:, 1],
                    dwx[:, 1] * wy[:, 1] * wz[:, 0], dwx[:, 1] * wy[:, 1] * wz[:, 1],
                ], axis=1) * res
                dcy = np.stack([
                    wx[:, 0] * dwy[:, 0] * wz[:, 0], wx[:, 0] * dwy[:, 0] * wz[:, 1],
                    wx[:, 0] * dwy[:, 1] * wz[:, 0], wx[:, 0] * dwy[:, 1] * wz[:, 1],
                    wx[:, 1] * dwy[:, 0] * wz[:, 0], wx[:, 1] * dwy[:, 0] * wz[:, 1],
                    wx[:, 1] * dwy[:, 1] * wz[:, 0], wx[:, 1] * dwy[:, 1] * wz[:, 1],
                ], axis=1) * res
                dcz = np.stack([
                    wx[:, 0] * wy[:, 0] * dwz[:, 0], wx[:, 0] * wy[:, 0] * dwz[:, 1],
                    wx[:, 0] * wy[:, 1] * dwz[:, 0], wx[:, 0] * wy[:, 1] * dwz[:, 1],
                    wx[:, 1] * wy[:, 0] * dwz[:, 0], wx[:, 1] * wy[:, 0] * dwz[:, 1],
                    wx[:, 1] * wy[:, 1] * dwz[:, 0], wx[:, 1] * wy[:, 1] * dwz[:, 1],
                ], axis=1) * res
                dstack = np.stack([dcx, dcy, dcz], axis=1)        # (N, 3, 8)
                d_t = T.tensor(dstack[:, :, :, None], requires_grad=False)  # (N,3,8,1)
                g_level = (feats[:, None, :, :] * d_t).sum(axis=2)  # (N, 3, F)
                grads.append(g_level)
        v = T.concat(vals, axis=-1)
        g = T.concat(grads, axis=-1) if need_grad else None
        return Encoded(v, g)


# ---------------------------------------------------------------------------
# Optimiser
# ---------------------------------------------------------------------------

class Adam:
    def __init__(self, params: Iterable[Tensor], lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.0, clip_norm: float | None = 5.0,
                 lr_scales: Iterable[float] | None = None):
        self.params = [p for p in params if p.requires_grad]
        self.lr_scales = list(lr_scales) if lr_scales is not None else [1.0] * len(self.params)
        if len(self.lr_scales) != len(self.params):
            raise ValueError("lr_scales length must match the number of trainable parameters")
        self.lr = float(lr)
        self.b1, self.b2 = betas
        self.eps = eps
        self.weight_decay = float(weight_decay)
        self.clip_norm = clip_norm
        self.t = 0
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]
        self.last_grad_norm = 0.0

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def step(self, lr: float | None = None) -> float:
        lr = self.lr if lr is None else float(lr)
        self.t += 1
        grads = [p.grad if p.grad is not None else np.zeros_like(p.data) for p in self.params]
        total = math.sqrt(sum(float(np.sum(g * g)) for g in grads))
        self.last_grad_norm = total
        scale = 1.0
        if self.clip_norm is not None and total > self.clip_norm and total > 0:
            scale = self.clip_norm / total
        bc1 = 1.0 - self.b1 ** self.t
        bc2 = 1.0 - self.b2 ** self.t
        for i, p in enumerate(self.params):
            g = grads[i] * scale
            if self.weight_decay:
                g = g + self.weight_decay * p.data
            self.m[i] = self.b1 * self.m[i] + (1.0 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1.0 - self.b2) * (g * g)
            mhat = self.m[i] / bc1
            vhat = self.v[i] / bc2
            p.data = p.data - (lr * self.lr_scales[i]) * mhat / (np.sqrt(vhat) + self.eps)
        return total

    def state_dict(self) -> dict[str, Any]:
        return {"t": self.t, "lr": self.lr, "m": [m.copy() for m in self.m], "v": [v.copy() for v in self.v]}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.t = int(state["t"])
        self.lr = float(state.get("lr", self.lr))
        if len(state.get("m", [])) == len(self.m):
            self.m = [np.asarray(m, dtype=np.float64).copy() for m in state["m"]]
            self.v = [np.asarray(v, dtype=np.float64).copy() for v in state["v"]]
