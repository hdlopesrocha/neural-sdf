"""Experimental 4-D temporal landscape SDF: D(x, y, z, t, c).

Architecture:
    D(p, t, c) = D_spatial(p) + A_t * tanh(F(p, z_time(t), enc(c)) / A_t)

* ``D_spatial`` is the existing ``NeuralSdf`` static field;
* the temporal residual is strictly bounded by ``A_t`` and zero-initialised;
* ``z_time(t)`` supports two compared representations:
  - ``fourier``: Fourier features of normalised time (time-conditioned residual);
  - ``latent_keyframes``: learned per-keyframe latents linearly interpolated
    in time (shared spatial representation with temporal latent interpolation);
* conditions ``c`` use masked numeric descriptors and categorical embeddings
  (same contract as conditioned models).

Only **spatial** derivatives enter the SDF/Eikonal constraints.  Temporal
smoothness is regularised separately (second/simple time differences) and is
never treated as a unit-gradient distance constraint.  All temporal data carry
provenance (measured / derived / simulated); generated evolution is never
reported as measured history.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Sequence

import numpy as np

from ..autodiff import tensor as T
from ..autodiff.nn import FourierEncoding, MLP, activation_name, apply_activation
from ..datasets.raster import Heightfield
from .neural_sdf import NeuralSdf, _act_np, merge_neural_config


def default_temporal_config(user: dict[str, Any] | None = None) -> dict[str, Any]:
    user = copy.deepcopy(user or {})
    spatial_user = user.get("spatial") or {k: v for k, v in user.items() if k not in ("temporal", "spatial")}
    tcfg = {
        "time_representation": "fourier",
        "t_min": 0.0, "t_max": 1.0,
        "n_time_harmonics": 2,
        "keyframe_times": [0.0, 0.5, 1.0],
        "latent_dim": 6,
        "residual_amplitude": 3.0,
        "residual_frequencies": 2,
        "residual_width": 24,
        "residual_depth": 1,
        "residual_activation": "silu",
        "numeric_dim": 0,
        "categorical_cardinalities": [],
        "embedding_dim": 4,
        "condition_hidden_dim": 8,
        "seed": 71,
    }
    tcfg.update(dict(user.get("temporal") or {}))
    out = {"spatial": merge_neural_config(spatial_user), "temporal": tcfg}
    return out


class TemporalNeuralSdf:
    kind = "temporal_neural_mlp"
    uses_time = True

    def __init__(self, config: dict[str, Any] | None, bounds_min, bounds_max):
        self.config_data = default_temporal_config(config)
        self.bounds_min = np.asarray(bounds_min, dtype=np.float64).reshape(3)
        self.bounds_max = np.asarray(bounds_max, dtype=np.float64).reshape(3)
        self.center = 0.5 * (self.bounds_min + self.bounds_max)
        self.half_extent = 0.5 * (self.bounds_max - self.bounds_min)
        self.base = NeuralSdf(self.config_data["spatial"], self.bounds_min, self.bounds_max)
        tc = self.config_data["temporal"]
        self.tcfg = tc
        self.time_representation = str(tc.get("time_representation", "fourier"))
        if self.time_representation not in ("fourier", "latent_keyframes"):
            raise ValueError(f"unknown time_representation: {self.time_representation}")
        self.t_min = float(tc.get("t_min", 0.0)); self.t_max = float(tc.get("t_max", 1.0))
        if not (self.t_max > self.t_min):
            raise ValueError("temporal.t_max must exceed t_min")
        self.residual_amplitude = float(tc.get("residual_amplitude", 3.0))
        if self.residual_amplitude < 0:
            raise ValueError("residual_amplitude must be non-negative")
        self.numeric_dim = int(tc.get("numeric_dim", 0))
        self.categorical_cardinalities = [int(v) for v in tc.get("categorical_cardinalities", [])]
        self.embedding_dim = int(tc.get("embedding_dim", 4))
        self.cond_hidden_dim = int(tc.get("condition_hidden_dim", 8))
        gen = np.random.default_rng(int(tc.get("seed", 0)))
        # time features
        if self.time_representation == "fourier":
            self.n_time_harmonics = int(tc.get("n_time_harmonics", 2))
            self.time_feature_dim = 1 + 2 * self.n_time_harmonics
            self.latent_table = None
            self.keyframe_times = None
        else:
            kt = np.asarray(tc.get("keyframe_times", [self.t_min, 0.5 * (self.t_min + self.t_max), self.t_max]), dtype=np.float64)
            if kt.ndim != 1 or kt.size < 2 or np.any(np.diff(kt) <= 0):
                raise ValueError("keyframe_times must be strictly increasing with >= 2 entries")
            if kt[0] > self.t_min + 1e-12 or kt[-1] < self.t_max - 1e-12:
                raise ValueError("keyframe_times must cover [t_min, t_max]")
            self.keyframe_times = kt
            self.latent_dim = int(tc.get("latent_dim", 6))
            self.time_feature_dim = self.latent_dim
            self.latent_table = T.tensor(gen.standard_normal((kt.size, self.latent_dim)) * 0.2, requires_grad=True)
            self.n_time_harmonics = 0
        # spatial residual encoder
        self.residual_encoder = FourierEncoding(
            num_frequencies=int(tc.get("residual_frequencies", 2)), include_input=True,
            sigma=1.0, axis_aligned=False, seed=int(tc.get("seed", 0)) + 13)
        self.residual_encoder_weight = self.residual_encoder.weight.copy()
        # condition embedding
        c_in = self.numeric_dim + len(self.categorical_cardinalities) * self.embedding_dim
        self.cond_in_dim = c_in
        self.cond_W = T.tensor(gen.standard_normal((max(c_in, 1), self.cond_hidden_dim)) * 0.5, requires_grad=True)
        self.cond_b = T.tensor(np.zeros(self.cond_hidden_dim), requires_grad=True)
        self.cat_tables = [T.tensor(gen.standard_normal((card + 1, self.embedding_dim)) * 0.05, requires_grad=True)
                           for card in self.categorical_cardinalities]
        res_in = self.residual_encoder.output_dim + self.time_feature_dim + self.cond_hidden_dim
        self.residual_mlp = MLP(res_in, int(tc.get("residual_width", 24)),
                                int(tc.get("residual_depth", 1)),
                                tc.get("residual_activation", "silu"), generator=gen, final_scale=0.05)
        for layer in (self.residual_mlp.layers[-1]["W"], self.residual_mlp.layers[-1]["b"]):
            layer.data[...] = 0.0
            layer.grad = None
        self.config = self.base.config
        self.amplitude = None

    def parameters(self):
        out = list(self.base.parameters()) + [self.cond_W, self.cond_b] + self.cat_tables
        if self.latent_table is not None:
            out.append(self.latent_table)
        out += self.residual_mlp.parameters()
        return out

    def num_parameters(self) -> int:
        return int(sum(p.data.size for p in self.parameters()))

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = None

    def param_state(self) -> dict[str, np.ndarray]:
        out = {f"base.{k}": v.copy() for k, v in self.base.param_state().items()}
        out["conditioning.cond_W"] = self.cond_W.data.copy()
        out["conditioning.cond_b"] = self.cond_b.data.copy()
        for i, tab in enumerate(self.cat_tables):
            out[f"conditioning.cat_{i}"] = tab.data.copy()
        if self.latent_table is not None:
            out["temporal.latent_table"] = self.latent_table.data.copy()
        out.update(self.residual_mlp.state("temporal_mlp"))
        return out

    def load_param_state(self, state: dict[str, np.ndarray]) -> None:
        base = {k[5:]: v for k, v in state.items() if k.startswith("base.")}
        if base:
            self.base.load_param_state(base)
        for k, v in state.items():
            if k == "conditioning.cond_W":
                self.cond_W.data = np.asarray(v, dtype=np.float64).copy()
            elif k == "conditioning.cond_b":
                self.cond_b.data = np.asarray(v, dtype=np.float64).copy()
            elif k.startswith("conditioning.cat_"):
                i = int(k.split("_")[-1]); self.cat_tables[i].data = np.asarray(v, dtype=np.float64).copy()
            elif k == "temporal.latent_table" and self.latent_table is not None:
                self.latent_table.data = np.asarray(v, dtype=np.float64).copy()
        try:
            self.residual_mlp.load_state(state, "temporal_mlp")
        except KeyError:
            pass

    # ---- time / condition features --------------------------------------
    def _time_values(self, t, n: int) -> np.ndarray:
        if t is None:
            t = self.t_min
        t_arr = np.asarray(t, dtype=np.float64)
        if t_arr.ndim == 0:
            t_arr = np.full(n, float(t_arr))
        else:
            t_arr = t_arr.reshape(-1)
            if t_arr.size == 1:
                t_arr = np.full(n, float(t_arr[0]))
            elif t_arr.size != n:
                raise ValueError("time array must be scalar or length N")
        if np.any(t_arr < self.t_min - 1e-9) or np.any(t_arr > self.t_max + 1e-9):
            raise ValueError(f"time values must lie in [{self.t_min}, {self.t_max}]")
        return np.clip(t_arr, self.t_min, self.t_max)

    def _time_features_numpy(self, t_arr: np.ndarray) -> np.ndarray:
        n = t_arr.size
        if self.time_representation == "fourier":
            u = 2.0 * (t_arr - self.t_min) / (self.t_max - self.t_min) - 1.0
            parts = [u[:, None]]
            for k in range(1, self.n_time_harmonics + 1):
                parts.append(np.sin(math.pi * k * u)[:, None])
                parts.append(np.cos(math.pi * k * u)[:, None])
            return np.concatenate(parts, axis=-1)
        # keyframe latent interpolation (linear; deterministic weights)
        kt = self.keyframe_times
        hi = np.searchsorted(kt, t_arr, side="right")
        hi = np.clip(hi, 1, kt.size - 1)
        lo = hi - 1
        span = np.maximum(kt[hi] - kt[lo], 1e-12)
        alpha = np.clip((t_arr - kt[lo]) / span, 0.0, 1.0)
        W = np.zeros((n, kt.size), dtype=np.float64)
        rows = np.arange(n)
        W[rows, lo] = 1.0 - alpha
        W[rows, hi] += alpha
        return W  # weights; tensor path multiplies latent_table

    def _time_features_tensor(self, t_arr: np.ndarray) -> T.Tensor:
        if self.time_representation == "fourier":
            return T.tensor(self._time_features_numpy(t_arr), requires_grad=False)
        W = self._time_features_numpy(t_arr)       # (N, K) interpolation weights
        return T.tensor(W, requires_grad=False) @ self.latent_table

    def _normalise_conditions(self, n: int, numeric, valid, categorical, categorical_valid):
        if numeric is None:
            num = np.zeros((n, self.numeric_dim)); val = np.zeros((n, self.numeric_dim), dtype=bool)
        else:
            num = np.asarray(numeric, dtype=np.float64)
            if num.ndim == 1:
                num = num[None, :] if n == 1 else np.tile(num, (n, 1))
            if num.shape != (n, self.numeric_dim):
                raise ValueError("numeric conditioning shape mismatch")
            num = np.nan_to_num(num)
            val = np.ones((n, self.numeric_dim), dtype=bool) if valid is None else np.asarray(valid, dtype=bool).reshape(n, self.numeric_dim)
        if categorical is None:
            cat = np.full((n, len(self.categorical_cardinalities)), -1, dtype=np.int64)
            cval = np.zeros((n, len(self.categorical_cardinalities)), dtype=bool)
        else:
            cat = np.asarray(categorical, dtype=np.int64)
            if cat.ndim == 1:
                cat = cat[:, None]
            if cat.shape[0] == 1 and n > 1:
                cat = np.tile(cat, (n, 1))
            if cat.shape != (n, len(self.categorical_cardinalities)):
                raise ValueError("categorical conditioning shape mismatch")
            cval = (cat >= 0) if categorical_valid is None else np.asarray(categorical_valid, dtype=bool).reshape(n, len(self.categorical_cardinalities))
        cat_eff = np.empty_like(cat)
        for j, card in enumerate(self.categorical_cardinalities):
            ok = cval[:, j] & (cat[:, j] >= 0) & (cat[:, j] < card)
            cat_eff[:, j] = np.where(ok, cat[:, j], card)
        return num * val.astype(np.float64), val, cat_eff, cval

    def _condition_hidden_tensor(self, ci):
        parts = []
        if self.numeric_dim > 0:
            parts.append(T.tensor(ci[0], requires_grad=False))
        for j, tab in enumerate(self.cat_tables):
            parts.append(T.embedding(tab, ci[2][:, j]))
        raw = T.concat(parts, axis=-1) if parts else T.tensor(np.zeros((ci[0].shape[0], 1)), requires_grad=False)
        if raw.shape[1] < self.cond_W.shape[0]:
            raw = T.concat([raw, T.tensor(np.zeros((raw.shape[0], self.cond_W.shape[0] - raw.shape[1])), requires_grad=False)], axis=-1)
        return T.tanh(raw @ self.cond_W + self.cond_b)

    def _condition_hidden_numpy(self, ci):
        parts = []
        if self.numeric_dim > 0:
            parts.append(ci[0])
        for j, tab in enumerate(self.cat_tables):
            parts.append(tab.data[ci[2][:, j]])
        raw = np.concatenate(parts, axis=-1) if parts else np.zeros((ci[0].shape[0], 1))
        if raw.shape[1] < self.cond_W.shape[0]:
            raw = np.concatenate([raw, np.zeros((raw.shape[0], self.cond_W.shape[0] - raw.shape[1]))], axis=1)
        return np.tanh(raw @ self.cond_W.data + self.cond_b.data)

    # ---- forward ---------------------------------------------------------
    def forward(self, points: np.ndarray, t=0.0, need_grad: bool = False, *,
                numeric=None, valid=None, categorical=None, categorical_valid=None):
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        n = pts.shape[0]
        t_arr = self._time_values(t, n)
        ci = self._normalise_conditions(n, numeric, valid, categorical, categorical_valid)
        ch = self._condition_hidden_tensor(ci)
        d_base, g_base = self.base.forward(pts, need_grad=need_grad)
        q = (pts - self.center) / self.half_extent
        enc = self.residual_encoder.encode(q, need_grad=need_grad)
        tf = self._time_features_tensor(t_arr)
        v = T.concat([enc.value, tf, ch], axis=-1)
        if need_grad:
            zeros = T.tensor(np.zeros((n, 3, self.time_feature_dim + self.cond_hidden_dim)), requires_grad=False)
            g_in = T.concat([enc.grad, zeros], axis=-1)
        else:
            g_in = None
        raw, grad_q = self.residual_mlp.forward_dual(v, g_in)
        a = self.residual_amplitude
        if a > 0:
            th = T.tanh(raw / a)
            res = th * a
            if need_grad:
                grad_q = grad_q * (1.0 - th * th).reshape((-1, 1))
        else:
            res = raw * 0.0
            if need_grad:
                grad_q = grad_q * 0.0
        d = d_base + res
        g = None
        if need_grad:
            gr = grad_q * T.tensor((1.0 / self.half_extent)[None, :], requires_grad=False)
            g = g_base + gr if g_base is not None else gr
        return d, g

    def eval_numpy(self, points: np.ndarray, t=0.0, *, numeric=None, valid=None,
                   categorical=None, categorical_valid=None) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        n = pts.shape[0]
        t_arr = self._time_values(t, n)
        ci = self._normalise_conditions(n, numeric, valid, categorical, categorical_valid)
        ch = self._condition_hidden_numpy(ci)
        q = (pts - self.center) / self.half_extent
        W = self.residual_encoder.weight
        parts = [q] if self.residual_encoder.include_input else []
        if W.shape[0] > 0:
            proj = q @ W.T
            parts.extend([np.sin(proj), np.cos(proj)])
        enc = np.concatenate(parts, axis=-1)
        if self.time_representation == "fourier":
            tf = self._time_features_numpy(t_arr)
        else:
            Wt = self._time_features_numpy(t_arr)
            tf = Wt @ self.latent_table.data
        v = np.concatenate([enc, tf, ch], axis=-1)
        x = v
        for i, layer in enumerate(self.residual_mlp.layers):
            x = x @ layer["W"].data + layer["b"].data
            if i < len(self.residual_mlp.layers) - 1:
                x = _act_np(x, self.residual_mlp.activation)
        raw = x.reshape(-1)
        a = self.residual_amplitude
        res = a * np.tanh(raw / a) if a > 0 else np.zeros_like(raw)
        return self.base.eval_numpy(pts) + res

    def sample_path(self, points: np.ndarray, times: Sequence[float], **cond) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        out = np.empty((len(times), pts.shape[0]), dtype=np.float64)
        for i, t in enumerate(times):
            c2 = {k: (np.tile(np.asarray(v), (pts.shape[0], 1)) if v is not None and np.asarray(v).ndim == 1 and np.asarray(v).size > 1 else v)
                  for k, v in cond.items()}
            out[i] = self.eval_numpy(pts, float(t), **c2)
        return out

    def analytic_lipschitz_bound(self) -> float:
        base_b = float(self.base.analytic_lipschitz_bound())
        enc = self.residual_encoder
        enc_lip = (1.0 if enc.include_input else 0.0) + (float(np.sqrt(np.sum(enc.weight ** 2))) if enc.weight.size else 0.0)
        act_lip = {"relu": 1.0, "tanh": 1.0, "silu": 1.1000001, "sine": 1.0,
                   "sigmoid": 0.25, "softplus": 1.0}.get(self.residual_mlp.activation, 1.2)
        mlp_lip = act_lip ** (len(self.residual_mlp.layers) - 1)
        for layer in self.residual_mlp.layers:
            sv = np.linalg.svd(layer["W"].data, compute_uv=False)
            mlp_lip *= float(sv[0]) if sv.size else 0.0
        res_b = enc_lip * mlp_lip / max(float(np.min(self.half_extent)), 1e-12) if self.residual_amplitude > 0 else 0.0
        return base_b + res_b

    def copy(self) -> "TemporalNeuralSdf":
        m = TemporalNeuralSdf(copy.deepcopy(self.config_data), self.bounds_min, self.bounds_max)
        m.load_param_state(self.param_state())
        return m

    def describe(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "formula": "D(p,t,c) = D_spatial(p) + A_t * tanh(F(p, z_time(t), enc(c)) / A_t)",
            "time_representation": self.time_representation,
            "temporal": copy.deepcopy(self.tcfg),
            "base": self.base.describe(),
            "num_parameters": int(self.num_parameters()),
            "lipschitz_bound_fixed_time_condition": float(self.analytic_lipschitz_bound()),
            "spatial_vs_temporal_note": "Eikonal/unit-gradient constraints apply to spatial gradient only; temporal derivatives are regularised separately for smoothness",
            "runtime_support": {"python_autodiff": True, "native_cpp": False, "vulkan": False,
                                "note": "experimental 4-D model; snapshot at a fixed time can be distilled to a compact TSLM student for CPU/Vulkan"},
            "field_validity": "base field + bounded temporal residual; combined field validity must be evaluated; not certified exact SDF",
        }


# ---------------------------------------------------------------------------
# Temporal training, snapshots and distillation
# ---------------------------------------------------------------------------

def _temporal_batch_cond(batch: dict[str, Any], idx: np.ndarray, n: int) -> dict[str, Any]:
    out = {}
    for key, bkey in (("numeric", "condition_numeric"), ("valid", "condition_valid"),
                      ("categorical", "condition_categorical"),
                      ("categorical_valid", "condition_categorical_valid")):
        arr = batch.get(bkey, batch.get(key))
        if arr is not None:
            a = np.asarray(arr)
            if a.shape[0] == 1:
                out[key] = np.tile(a, (n, 1)) if a.ndim > 1 else np.full(n, a[0])
            else:
                out[key] = a[idx]
    return out


def train_temporal_sdf(model: TemporalNeuralSdf, batches: Sequence[dict[str, Any]], *,
                       config: dict[str, Any] | None = None, val_batches: Sequence[dict[str, Any]] | None = None,
                       seed: int = 0) -> dict[str, Any]:
    """Train the 4-D model with SDF + spatial-Eikonal + temporal smoothness.

    Each batch carries ``points``, ``targets``, scalar/array ``time``, optional
    weights/field_class/eikonal_weight/conditioning arrays.  The Eikonal term
    uses only the **spatial** gradient and only rows marked ``EXACT_SDF`` (or
    explicit eikonal_weight > 0 when field_class is absent), so approximate
    heightfield targets are not forced to unit gradient.  Temporal smoothness
    is a separate finite-difference penalty, never an Eikonal constraint on t.
    """
    from ..autodiff import tensor as T
    from ..autodiff.nn import Adam
    from ..datasets.field_types import EXACT_SDF
    cfg = {
        "steps": 120, "batch_size": 128, "lr": 0.005, "lr_final_factor": 0.1,
        "lambda_eikonal": 0.02, "lambda_temporal_smoothness": 0.01,
        "temporal_eps": 0.02, "temporal_penalty": "first_difference",
        "huber_delta": None, "distance_scale": 50.0, "weight_decay": 1e-4,
        "log_every": 30, "eval_every": 60, "grad_clip": 20.0,
        "lambda_latent_smoothness": 0.005, "early_stopping_patience": None,
    }
    cfg.update(config or {})
    if not batches:
        raise ValueError("temporal training requires at least one snapshot batch")
    rng = np.random.default_rng(int(seed) + 17)
    opt = Adam(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]),
               clip_norm=float(cfg["grad_clip"]))
    scale = max(float(cfg["distance_scale"]), 1e-9)
    history: list[dict[str, Any]] = []
    best = {"metric": float("inf"), "params": None, "step": -1}
    steps = int(cfg["steps"])
    if steps <= 0:
        raise ValueError("steps must be positive")
    for step in range(steps):
        bi = int(rng.integers(0, len(batches)))
        b = batches[bi]
        pts_all = np.asarray(b["points"], dtype=np.float64).reshape(-1, 3)
        n_avail = pts_all.shape[0]
        bs = min(int(cfg["batch_size"]), max(1, n_avail))
        if "weights" in b and b["weights"] is not None:
            w_all = np.asarray(b["weights"], dtype=np.float64).reshape(-1)
            w_all = np.where(np.isfinite(w_all) & (w_all > 0), w_all, 0.0)
            if w_all.sum() <= 0:
                w_all = np.ones(n_avail)
            idx = rng.choice(n_avail, size=bs, replace=True, p=w_all / w_all.sum())
        else:
            idx = rng.integers(0, n_avail, size=bs)
        pts = pts_all[idx]
        tgt = np.asarray(b["targets"], dtype=np.float64).reshape(-1)[idx]
        t_np = np.asarray(b.get("time", 0.0), dtype=np.float64)
        t_val = float(t_np.reshape(-1)[0]) if t_np.ndim > 0 else float(t_np)
        t_arr = np.full(pts.shape[0], t_val)
        cond = _temporal_batch_cond(b, idx, pts.shape[0])
        w_np = np.ones(pts.shape[0], dtype=np.float64)
        if "weights" in b and b["weights"] is not None:
            ww = np.asarray(b["weights"], dtype=np.float64).reshape(-1)[idx]
            w_np = np.where(np.isfinite(ww) & (ww > 0), ww, 0.0)
        w_np = w_np / max(float(w_np.mean()), 1e-12)
        w = T.tensor(w_np, requires_grad=False)
        wsum = T.tensor(max(float(w_np.sum()), 1e-12), requires_grad=False)
        lam_eik = float(cfg["lambda_eikonal"])
        need_grad = lam_eik > 0
        d, grad = model.forward(pts, t_arr, need_grad=need_grad, **cond)
        diff = (d - T.tensor(tgt, requires_grad=False)) / scale
        if cfg.get("huber_delta") is not None:
            dl = float(cfg["huber_delta"]) / scale
            ad = T.abs_(diff)
            per = T.minimum(ad, T.tensor(dl, requires_grad=False)) ** 2 * 0.5 + dl * (ad - T.minimum(ad, T.tensor(dl, requires_grad=False)))
        else:
            per = diff * diff
        sdf_loss = (w * per).sum() / wsum
        total = sdf_loss
        values: dict[str, Any] = {"sdf": float(sdf_loss.data),
                                  "sdf_mae_m": float((w * T.abs_(d - T.tensor(tgt, requires_grad=False))).sum().data / wsum.data * scale)}
        if need_grad and grad is not None:
            g2 = (grad * grad).sum(axis=1)
            gn = T.sqrt(g2 + 1e-12)
            ew_np = np.ones(pts.shape[0], dtype=np.float64)
            fc = b.get("field_class")
            if fc is not None:
                fc_i = np.asarray(fc, dtype=str).reshape(-1)[idx]
                ew_np = (fc_i == EXACT_SDF).astype(np.float64)
            if b.get("eikonal_weight") is not None:
                ew_np = ew_np * np.asarray(b["eikonal_weight"], dtype=np.float64).reshape(-1)[idx]
            if float(ew_np.sum()) > 1e-12:
                ew = T.tensor(ew_np, requires_grad=False)
                eik = (ew * (gn - 1.0) ** 2).sum() / T.tensor(float(ew_np.sum()), requires_grad=False)
                total = total + eik * lam_eik
                values["eikonal"] = float(eik.data)
                values["eikonal_exact_fraction"] = float(ew_np.mean())
            else:
                values["eikonal"] = 0.0
        lam_t = float(cfg["lambda_temporal_smoothness"])
        if lam_t > 0:
            eps = max(float(cfg["temporal_eps"]) * (model.t_max - model.t_min), 1e-9)
            t_hi = np.minimum(model.t_max, t_arr + eps); t_lo = np.maximum(model.t_min, t_arr - eps)
            # use actual step sizes to handle boundaries
            dt_hi = np.maximum(t_hi - t_arr, 1e-9); dt_lo = np.maximum(t_arr - t_lo, 1e-9)
            c_hi = {k: v for k, v in cond.items()}
            c_lo = {k: v for k, v in cond.items()}
            d_hi, _ = model.forward(pts, t_hi, need_grad=False, **c_hi)
            d_lo, _ = model.forward(pts, t_lo, need_grad=False, **c_lo)
            if str(cfg.get("temporal_penalty")) == "second_difference":
                # second derivative in time with non-uniform clamping at boundaries
                t_cur = t_arr
                s = (d_hi - 2.0 * d + d_lo) / np.maximum(0.5 * (dt_hi + dt_lo), 1e-9) ** 2
            else:
                forward_diff = (d_hi - d) / T.tensor(dt_hi, requires_grad=False)
                backward_diff = (d - d_lo) / T.tensor(dt_lo, requires_grad=False)
                s = 0.5 * (forward_diff + backward_diff)
            # normalise by field scale so lambda has consistent units
            temp_loss = (w * s * s).sum() / wsum * (scale * scale) * 0.01
            total = total + temp_loss * lam_t
            values["temporal_smoothness"] = float(temp_loss.data)
        else:
            values["temporal_smoothness"] = 0.0
        lam_l = float(cfg.get("lambda_latent_smoothness", 0.0))
        if lam_l > 0 and model.latent_table is not None and model.latent_table.data.shape[0] >= 3:
            lt = model.latent_table
            d2 = lt[2:] - 2.0 * lt[1:-1] + lt[:-2]
            lat_loss = (d2 * d2).mean()
            total = total + lat_loss * lam_l
            values["latent_smoothness"] = float(lat_loss.data)
        total.backward()
        frac = step / max(steps - 1, 1)
        lr_now = float(cfg["lr"]) * (float(cfg["lr_final_factor"]) + (1 - float(cfg["lr_final_factor"])) * 0.5 * (1.0 + math.cos(math.pi * frac)))
        opt.lr = lr_now; opt.step(lr_now); opt.zero_grad()
        values.update({"step": step, "loss": float(total.data), "lr": lr_now})
        if step == 0 or (step + 1) % max(1, int(cfg["log_every"])) == 0 or step == steps - 1:
            history.append(values)
        if val_batches is not None and ((step + 1) % max(1, int(cfg["eval_every"])) == 0 or step == steps - 1):
            vm = evaluate_temporal_snapshots(model, val_batches)
            metric = float(vm["weighted_mae_m"])
            if metric < best["metric"]:
                best = {"metric": metric, "params": {k: v.copy() for k, v in model.param_state().items()}, "step": step}
        if cfg.get("early_stopping_patience") and history:
            pass
    if best["params"] is not None:
        model.load_param_state(best["params"])
    return {"history": history, "best_val_weighted_mae_m": None if best["params"] is None else best["metric"],
            "best_step": best["step"], "config": cfg,
            "final_loss": history[-1]["loss"] if history else None}


def evaluate_temporal_snapshots(model: TemporalNeuralSdf, batches: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate each temporal snapshot (per-snapshot and aggregate MAE)."""
    per = []
    all_err = []; all_w = []
    total_s = 0.0; total_w = 0.0
    for i, b in enumerate(batches):
        pts = np.asarray(b["points"], dtype=np.float64).reshape(-1, 3)
        t = float(np.asarray(b.get("time", 0.0)).reshape(-1)[0])
        n = pts.shape[0]
        cond = _temporal_batch_cond(b, np.arange(n), n)
        pred = model.eval_numpy(pts, t, **cond)
        tgt = np.asarray(b["targets"], dtype=np.float64).reshape(-1)
        w = np.ones(n) if b.get("weights") is None else np.asarray(b["weights"], dtype=np.float64).reshape(-1)
        ok = np.isfinite(tgt) & np.isfinite(pred) & (w > 0)
        ae = np.abs(pred[ok] - tgt[ok])
        ww = w[ok]
        per.append({"time": t, "provenance": b.get("provenance", b.get("provenance_kind", "unspecified")),
                    "samples": int(ok.sum()), "mae_m": float(ae.mean()) if ae.size else float("nan"),
                    "weighted_mae_m": float((ww * ae).sum() / max(ww.sum(), 1e-12)) if ae.size else float("nan")})
        all_err.append(ae); all_w.append(ww)
        total_s += float((ww * ae).sum()); total_w += float(ww.sum())
    return {"snapshots": per, "weighted_mae_m": float(total_s / max(total_w, 1e-12)),
            "mean_abs_m": float(np.concatenate([e for e in all_err if e.size]).mean()) if any(e.size for e in all_err) else float("nan"),
            "note": "per-snapshot errors; simulated snapshots are not measured historical accuracy"}


def snapshot_teacher(model: TemporalNeuralSdf, time: float, *, numeric=None, valid=None,
                     categorical=None, categorical_valid=None):
    """Wrap a fixed-time snapshot as an evaluator compatible with train_student."""
    class _FixedTimeSnapshot:
        kind = "temporal_snapshot_teacher"
        def __init__(self):
            self.bounds_min = model.bounds_min
            self.bounds_max = model.bounds_max
            self.time = float(time)
        def eval_numpy(self, points):
            pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
            n = pts.shape[0]
            def _tile(x):
                if x is None:
                    return None
                a = np.asarray(x)
                if a.ndim == 1 and a.size > 1:
                    return np.tile(a, (n, 1))
                return a
            return model.eval_numpy(pts, self.time, numeric=_tile(numeric), valid=_tile(valid),
                                    categorical=_tile(categorical), categorical_valid=_tile(categorical_valid))
    return _FixedTimeSnapshot()


def distill_temporal_snapshot(model: TemporalNeuralSdf, time: float, train, val, *,
                              config: dict[str, Any] | None = None,
                              numeric=None, valid=None, categorical=None, categorical_valid=None):
    """Distil one temporal snapshot into a compact supported NeuralSdf student."""
    from ..lod.hierarchy import train_student
    teacher = snapshot_teacher(model, time, numeric=numeric, valid=valid,
                               categorical=categorical, categorical_valid=categorical_valid)
    student_cfg = {
        "encoding": "fourier", "fourier": {"num_frequencies": 4},
        "mlp": {"width": 32, "depth_hidden": 2, "activation": "silu", "final_scale": 1.0},
        "seed": 91,
    }
    cfg = {"steps": 40, "batch_size": 128, "probe_points": 256, "lambda_teacher": 0.5,
           "seed": 0, "lr": 0.008, "eval_every": 40}
    cfg.update(config or {})
    student, info = train_student(teacher, student_cfg, train, val, cfg)
    info["distilled_time"] = float(time)
    info["teacher_kind"] = model.kind
    info["note"] = "fixed-time temporal snapshot distilled to a standard neural_mlp TSLM student for CPU/Vulkan runtime"
    return student, info
