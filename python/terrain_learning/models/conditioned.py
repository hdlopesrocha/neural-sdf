"""Conditioned hierarchical neural SDF with modular environmental/geological
conditioning, FiLM-style gates and a bounded conditional residual.

Architecture (extends the existing hierarchical model without replacing it):

    D(p | c) = D_global(p)
             + g_medium(c) * R_medium(p)
             + g_fine(c)   * R_fine(p)
             + A_c * tanh(F_theta(p, enc(c)) / A_c)

where ``c`` combines standardised numeric descriptors (validity-masked: missing
values are never fabricated), learned categorical embeddings (missing class
index reserved), and ``enc(c)`` is a shared condition embedding.  Gates are
parameterised as ``1 + gate_scale * tanh(raw)`` and their final weights are
zero-initialised, so a freshly created model is exactly the underlying
hierarchical model.  The conditional residual reuses a small Fourier encoding
and its output is strictly bounded by ``A_c``.

All conditioning operations depend only on ``c`` (not on ``p``), so for a
fixed condition vector the spatial derivative/Lipschitz behaviour is governed
by the base branches (scaled by bounded gates) and the Fourier residual.  This
model is a Python research/autodiff architecture; native/Vulkan runtime support
is through distillation to a supported compact student and is not claimed for
the conditioning graph itself.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from ..autodiff import tensor as T
from ..autodiff.nn import FourierEncoding, MLP, activation_name, apply_activation
from .hierarchical import HierarchicalNeuralSdf, merge_hierarchical_config
from .neural_sdf import _act_np


def default_conditioned_config(user: dict[str, Any] | None = None) -> dict[str, Any]:
    base = merge_hierarchical_config(None)
    out = copy.deepcopy(base)
    cond = {
        "numeric_dim": 0,
        "categorical_cardinalities": [],
        "embedding_dim": 4,
        "hidden_dim": 16,
        "activation": "tanh",
        "gate_scale": 0.15,
        "residual_amplitude": 2.0,
        "residual_frequencies": 2,
        "residual_width": 24,
        "residual_depth": 1,
        "residual_activation": "silu",
        "seed": 70,
    }
    cond.update(dict((user or {}).get("conditioning") or {}))
    out["conditioning"] = cond
    for k, v in (user or {}).items():
        if k == "conditioning":
            continue
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class ConditionedHierarchicalNeuralSdf:
    kind = "conditioned_hierarchical_neural_mlp"
    uses_conditioning = True

    def __init__(self, config: dict[str, Any] | None, bounds_min, bounds_max):
        self.config_data = default_conditioned_config(config)
        self.bounds_min = np.asarray(bounds_min, dtype=np.float64).reshape(3)
        self.bounds_max = np.asarray(bounds_max, dtype=np.float64).reshape(3)
        self.center = 0.5 * (self.bounds_min + self.bounds_max)
        self.half_extent = 0.5 * (self.bounds_max - self.bounds_min)
        self.base = HierarchicalNeuralSdf(self.config_data, self.bounds_min, self.bounds_max)
        self.cond_cfg = self.config_data["conditioning"]
        if int(self.cond_cfg["numeric_dim"]) < 0:
            raise ValueError("conditioning.numeric_dim must be non-negative")
        self.numeric_dim = int(self.cond_cfg["numeric_dim"])
        self.categorical_cardinalities = [int(v) for v in self.cond_cfg["categorical_cardinalities"]]
        if any(v <= 0 for v in self.categorical_cardinalities):
            raise ValueError("categorical cardinalities must be positive")
        self.embedding_dim = int(self.cond_cfg["embedding_dim"])
        self.hidden_dim = int(self.cond_cfg["hidden_dim"])
        self.gate_scale = float(self.cond_cfg["gate_scale"])
        if self.gate_scale < 0:
            raise ValueError("conditioning.gate_scale must be non-negative")
        self.activation = activation_name(self.cond_cfg.get("activation", "tanh"))
        gen = np.random.default_rng(int(self.cond_cfg.get("seed", 0)))
        in_dim = self.numeric_dim + len(self.categorical_cardinalities) * self.embedding_dim
        self.cond_in_dim = in_dim
        # Even with zero conditioning dimensions keep a dummy zero input so the
        # encoder is well-defined (and the model reduces exactly to the base).
        W = gen.standard_normal((max(in_dim, 1), self.hidden_dim)) * np.sqrt(2.0 / max(in_dim, 1) + self.hidden_dim) * 0.5
        self.cond_W = T.tensor(W, requires_grad=True)
        self.cond_b = T.tensor(np.zeros(self.hidden_dim), requires_grad=True)
        self.cat_tables: list[T.Tensor] = []
        for card in self.categorical_cardinalities:
            tab = gen.standard_normal((card + 1, self.embedding_dim)) * 0.05
            self.cat_tables.append(T.tensor(tab, requires_grad=True))
        # zero-initialised FiLM gate heads -> gate == 1 at init
        self.gateW_m = T.tensor(np.zeros((self.hidden_dim, 1)), requires_grad=True)
        self.gateb_m = T.tensor(np.zeros(1), requires_grad=True)
        self.gateW_f = T.tensor(np.zeros((self.hidden_dim, 1)), requires_grad=True)
        self.gateb_f = T.tensor(np.zeros(1), requires_grad=True)
        # bounded conditional residual
        self.residual_amplitude = float(self.cond_cfg.get("residual_amplitude", 2.0))
        if self.residual_amplitude < 0:
            raise ValueError("residual_amplitude must be non-negative")
        self.residual_freq = int(self.cond_cfg.get("residual_frequencies", 2))
        self.residual_encoder = FourierEncoding(
            num_frequencies=self.residual_freq, include_input=True, sigma=1.0,
            axis_aligned=False, seed=int(self.cond_cfg.get("seed", 0)) + 17,
        )
        self.residual_raw_weight = self.residual_encoder.weight.copy()
        res_in = self.residual_encoder.output_dim + self.hidden_dim
        self.cond_mlp = MLP(
            input_dim=res_in, width=int(self.cond_cfg.get("residual_width", 24)),
            depth_hidden=int(self.cond_cfg.get("residual_depth", 1)),
            activation=self.cond_cfg.get("residual_activation", "silu"),
            generator=gen, final_scale=0.05,
        )
        # zero final layer so R_c(p, c) == 0 at initialisation
        for layer in (self.cond_mlp.layers[-1]["W"], self.cond_mlp.layers[-1]["b"]):
            layer.data[...] = 0.0
            layer.grad = None
        self.config = self.base.config
        self.amplitude = None

    # ---- parameters / state ---------------------------------------------
    def parameters(self) -> list[T.Tensor]:
        out = list(self.base.parameters())
        out.extend([self.cond_W, self.cond_b, self.gateW_m, self.gateb_m,
                    self.gateW_f, self.gateb_f])
        out.extend(self.cat_tables)
        out.extend(self.cond_mlp.parameters())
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
        out["conditioning.gateW_m"] = self.gateW_m.data.copy()
        out["conditioning.gateb_m"] = self.gateb_m.data.copy()
        out["conditioning.gateW_f"] = self.gateW_f.data.copy()
        out["conditioning.gateb_f"] = self.gateb_f.data.copy()
        for i, tab in enumerate(self.cat_tables):
            out[f"conditioning.cat_table_{i}"] = tab.data.copy()
        out.update(self.cond_mlp.state("cond_mlp"))
        return out

    def load_param_state(self, state: dict[str, np.ndarray]) -> None:
        base_state = {}
        for k, v in state.items():
            if k.startswith("base."):
                base_state[k[5:]] = v
            elif k.startswith("conditioning."):
                name = k.split(".", 1)[1]
                if name == "cond_W" and getattr(self, "cond_W", None) is not None:
                    self.cond_W.data = np.asarray(v, dtype=np.float64).copy()
                elif name == "cond_b":
                    self.cond_b.data = np.asarray(v, dtype=np.float64).copy()
                elif name == "gateW_m":
                    self.gateW_m.data = np.asarray(v, dtype=np.float64).copy()
                elif name == "gateb_m":
                    self.gateb_m.data = np.asarray(v, dtype=np.float64).copy()
                elif name == "gateW_f":
                    self.gateW_f.data = np.asarray(v, dtype=np.float64).copy()
                elif name == "gateb_f":
                    self.gateb_f.data = np.asarray(v, dtype=np.float64).copy()
                elif name.startswith("cat_table_"):
                    i = int(name.split("_")[-1])
                    if i < len(self.cat_tables):
                        self.cat_tables[i].data = np.asarray(v, dtype=np.float64).copy()
        if base_state:
            self.base.load_param_state(base_state)
        try:
            self.cond_mlp.load_state(state, "cond_mlp")
        except KeyError:
            pass

    # ---- conditioning helpers -------------------------------------------
    def _normalise_conditions(self, n: int, numeric, valid, categorical, categorical_valid):
        if numeric is None:
            num = np.zeros((n, self.numeric_dim), dtype=np.float64)
            val = np.zeros((n, self.numeric_dim), dtype=bool)
        else:
            num = np.asarray(numeric, dtype=np.float64)
            if num.ndim == 1:
                num = num[:, None]
            if num.shape != (n, self.numeric_dim):
                raise ValueError(f"numeric conditioning shape {num.shape} != {(n, self.numeric_dim)}")
            num = np.nan_to_num(num, nan=0.0, posinf=0.0, neginf=0.0)
            if valid is None:
                val = np.ones((n, self.numeric_dim), dtype=bool)
            else:
                val = np.asarray(valid, dtype=bool).reshape(n, self.numeric_dim)
        if categorical is None:
            cat = np.full((n, len(self.categorical_cardinalities)), -1, dtype=np.int64)
            cval = np.zeros((n, len(self.categorical_cardinalities)), dtype=bool)
        else:
            cat = np.asarray(categorical, dtype=np.int64)
            if cat.ndim == 1:
                cat = cat[:, None]
            if cat.shape != (n, len(self.categorical_cardinalities)):
                raise ValueError(f"categorical conditioning shape {cat.shape} != {(n, len(self.categorical_cardinalities))}")
            if categorical_valid is None:
                cval = cat >= 0
            else:
                cval = np.asarray(categorical_valid, dtype=bool).reshape(n, len(self.categorical_cardinalities))
        # masked numeric values do not contribute; categories out-of-range/missing use reserved index
        num_eff = num * val.astype(np.float64)
        cat_eff = np.empty_like(cat)
        for j, card in enumerate(self.categorical_cardinalities):
            missing_idx = card
            ok = cval[:, j] & (cat[:, j] >= 0) & (cat[:, j] < card)
            cat_eff[:, j] = np.where(ok, cat[:, j], missing_idx)
        return num_eff, val, cat_eff, cval

    def condition_inputs(self, n: int, numeric=None, valid=None, categorical=None, categorical_valid=None) -> dict[str, np.ndarray]:
        num, val, cat, cval = self._normalise_conditions(n, numeric, valid, categorical, categorical_valid)
        return {"numeric_eff": num, "numeric_valid": val, "categorical_eff": cat, "categorical_valid": cval}

    def _condition_hidden_tensor(self, ci: dict[str, np.ndarray]):
        parts = []
        if self.numeric_dim > 0:
            parts.append(T.tensor(ci["numeric_eff"], requires_grad=False))
        for j, tab in enumerate(self.cat_tables):
            emb = T.embedding(tab, ci["categorical_eff"][:, j])     # (N, emb)
            parts.append(emb)
        if parts:
            raw = T.concat(parts, axis=-1)
        else:
            raw = T.tensor(np.zeros((ci["numeric_eff"].shape[0], 1)), requires_grad=False)
        if raw.shape[1] < self.cond_W.shape[0]:
            pad = T.tensor(np.zeros((raw.shape[0], self.cond_W.shape[0] - raw.shape[1])), requires_grad=False)
            raw = T.concat([raw, pad], axis=-1)
        h = apply_activation(raw @ self.cond_W + self.cond_b, self.activation)
        return h

    def _gates_tensor(self, h):
        # gate = 1 + scale * tanh(raw); returns scalar per sample (N,)
        raw_m = (h @ self.gateW_m + self.gateb_m).reshape((-1,))
        raw_f = (h @ self.gateW_f + self.gateb_f).reshape((-1,))
        return 1.0 + self.gate_scale * T.tanh(raw_m), 1.0 + self.gate_scale * T.tanh(raw_f)

    def _condition_hidden_numpy(self, ci: dict[str, np.ndarray]) -> np.ndarray:
        parts = []
        if self.numeric_dim > 0:
            parts.append(ci["numeric_eff"])
        for j, tab in enumerate(self.cat_tables):
            parts.append(tab.data[ci["categorical_eff"][:, j]])
        if parts:
            raw = np.concatenate(parts, axis=-1)
        else:
            raw = np.zeros((ci["numeric_eff"].shape[0], 1))
        if raw.shape[1] < self.cond_W.shape[0]:
            raw = np.concatenate([raw, np.zeros((raw.shape[0], self.cond_W.shape[0] - raw.shape[1]))], axis=1)
        pre = raw @ self.cond_W.data + self.cond_b.data
        return _act_np(pre, self.activation)

    def _residual_tensor(self, pts: np.ndarray, ci, h):
        n = pts.shape[0]
        q = (pts - self.center) / self.half_extent
        enc = self.residual_encoder.encode(q, need_grad=True)
        v = T.concat([enc.value, h], axis=-1)
        zeros = T.tensor(np.zeros((n, 3, self.hidden_dim)), requires_grad=False)
        g_in = T.concat([enc.grad, zeros], axis=-1)
        raw, grad_q = self.cond_mlp.forward_dual(v, g_in)
        a = self.residual_amplitude
        if a > 0:
            th = T.tanh(raw / a)
            val = th * a
            grad_q = grad_q * (1.0 - th * th).reshape((-1, 1))
        else:
            val = raw * 0.0
            grad_q = grad_q * 0.0
        grad_p = grad_q * T.tensor((1.0 / self.half_extent)[None, :], requires_grad=False)
        return val, grad_p

    def _residual_numpy(self, pts: np.ndarray, ci, h: np.ndarray) -> np.ndarray:
        q = (pts - self.center) / self.half_extent
        # encode residual Fourier features matching FourierEncoding.encode (value only)
        W = self.residual_encoder.weight
        parts = []
        if self.residual_encoder.include_input:
            parts.append(q)
        if W.shape[0] > 0:
            proj = q @ W.T
            parts.extend([np.sin(proj), np.cos(proj)])
        feat = np.concatenate(parts, axis=-1)
        v = np.concatenate([feat, h], axis=-1)
        x = v
        for i, layer in enumerate(self.cond_mlp.layers):
            x = x @ layer["W"].data + layer["b"].data
            if i < len(self.cond_mlp.layers) - 1:
                x = _act_np(x, self.cond_mlp.activation)
        raw = x.reshape(-1)
        a = self.residual_amplitude
        return a * np.tanh(raw / a) if a > 0 else np.zeros_like(raw)

    # ---- forward ---------------------------------------------------------
    def forward(self, points: np.ndarray, need_grad: bool = False, *,
                numeric=None, valid=None, categorical=None, categorical_valid=None):
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        n = pts.shape[0]
        ci = self.condition_inputs(n, numeric, valid, categorical, categorical_valid)
        h = self._condition_hidden_tensor(ci)
        gate_m, gate_f = self._gates_tensor(h)
        d_total = None
        g_total = None
        for name in self.base.active_branches:
            d, g = self.base.branches[name].forward(pts, need_grad=need_grad)
            if name == "medium":
                d = d * gate_m
                if need_grad and g is not None:
                    g = g * gate_m.reshape((-1, 1))
            elif name == "fine":
                d = d * gate_f
                if need_grad and g is not None:
                    g = g * gate_f.reshape((-1, 1))
            d_total = d if d_total is None else d_total + d
            if need_grad and g is not None:
                g_total = g if g_total is None else g_total + g
        if d_total is None:
            raise RuntimeError("no active hierarchical branches")
        if self.residual_amplitude > 0:
            dr, gr = self._residual_tensor(pts, ci, h)
            d_total = d_total + dr
            if need_grad:
                g_total = gr if g_total is None else g_total + gr
        return d_total, (g_total if need_grad else None)

    def hierarchical_terms(self, points: np.ndarray, need_grad: bool = False, *,
                           numeric=None, valid=None, categorical=None, categorical_valid=None):
        """Return conditioned branch terms (for multiscale regularisation)."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        n = pts.shape[0]
        ci = self.condition_inputs(n, numeric, valid, categorical, categorical_valid)
        h = self._condition_hidden_tensor(ci)
        gm, gf = self._gates_tensor(h)
        terms: dict[str, Any] = {}
        for name in ("global", "medium", "fine"):
            if name not in self.base.active_branches:
                terms[name] = None
                continue
            d, g = self.base.branches[name].forward(pts, need_grad=need_grad)
            if name == "medium":
                d = d * gm
                if need_grad and g is not None:
                    g = g * gm.reshape((-1, 1))
            elif name == "fine":
                d = d * gf
                if need_grad and g is not None:
                    g = g * gf.reshape((-1, 1))
            terms[name] = d
            if need_grad:
                terms[name + "_grad"] = g
        if self.residual_amplitude > 0:
            dr, gr = self._residual_tensor(pts, ci, h)
            terms["condition_residual"] = dr
            if need_grad:
                terms["condition_residual_grad"] = gr
        return terms

    def eval_numpy(self, points: np.ndarray, *, numeric=None, valid=None, categorical=None,
                   categorical_valid=None) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        n = pts.shape[0]
        ci = self.condition_inputs(n, numeric, valid, categorical, categorical_valid)
        h = self._condition_hidden_numpy(ci)
        gm = 1.0 + self.gate_scale * np.tanh((h @ self.gateW_m.data + self.gateb_m.data).reshape(-1))
        gf = 1.0 + self.gate_scale * np.tanh((h @ self.gateW_f.data + self.gateb_f.data).reshape(-1))
        out = np.zeros(n, dtype=np.float64)
        for name in self.base.active_branches:
            d = self.base.branches[name].eval_numpy(pts)
            if name == "medium":
                d = d * gm
            elif name == "fine":
                d = d * gf
            out = out + d
        if self.residual_amplitude > 0:
            out = out + self._residual_numpy(pts, ci, h)
        return out

    def eval_gates_numpy(self, points: np.ndarray, *, numeric=None, valid=None, categorical=None,
                         categorical_valid=None) -> dict[str, np.ndarray]:
        n = np.asarray(points).reshape(-1, 3).shape[0]
        ci = self.condition_inputs(n, numeric, valid, categorical, categorical_valid)
        h = self._condition_hidden_numpy(ci)
        gm = 1.0 + self.gate_scale * np.tanh((h @ self.gateW_m.data + self.gateb_m.data).reshape(-1))
        gf = 1.0 + self.gate_scale * np.tanh((h @ self.gateW_f.data + self.gateb_f.data).reshape(-1))
        return {"medium": gm, "fine": gf}

    def analytic_lipschitz_bound(self) -> float:
        """Conservative bound for fixed conditioning.

        Gates are independent of p; their maximum magnitude is 1+gate_scale.
        The conditional residual uses Fourier+MLP only, so the usual analytic
        spectral bound applies.  Conditioning/embedding lookup itself has no
        spatial derivative and therefore adds no Lipschitz term.
        """
        total = 0.0
        for name in self.base.active_branches:
            b = float(self.base.branches[name].analytic_lipschitz_bound())
            if name in ("medium", "fine"):
                b *= (1.0 + self.gate_scale)
            total += b
        if self.residual_amplitude > 0:
            enc = self.residual_encoder
            enc_lip = (1.0 if enc.include_input else 0.0) + (
                float(np.sqrt(np.sum(enc.weight ** 2))) if enc.weight.size else 0.0)
            act_lip = {"relu": 1.0, "tanh": 1.0, "silu": 1.1000001, "sine": 1.0,
                       "sigmoid": 0.25, "softplus": 1.0}.get(self.cond_mlp.activation, 1.2)
            mlp_lip = act_lip ** (len(self.cond_mlp.layers) - 1)
            for layer in self.cond_mlp.layers:
                sv = np.linalg.svd(layer["W"].data, compute_uv=False)
                mlp_lip *= float(sv[0]) if sv.size else 0.0
            total += enc_lip * mlp_lip / max(float(np.min(self.half_extent)), 1e-12)
        return float(total)

    def copy(self) -> "ConditionedHierarchicalNeuralSdf":
        m = ConditionedHierarchicalNeuralSdf(copy.deepcopy(self.config_data), self.bounds_min, self.bounds_max)
        m.load_param_state(self.param_state())
        return m

    def describe(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "formula": "D_global(p) + g_m(c) R_medium(p) + g_f(c) R_fine(p) + A_c*tanh(F(p, enc(c))/A_c)",
            "conditioning": {
                "numeric_dim": self.numeric_dim,
                "categorical_cardinalities": list(self.categorical_cardinalities),
                "embedding_dim": self.embedding_dim,
                "hidden_dim": self.hidden_dim,
                "gate_scale": self.gate_scale,
                "residual_amplitude_m": self.residual_amplitude,
                "gate_init": "identity (1.0) via zero-initialised final gate weights",
                "residual_init": "zero via zero-initialised final residual layer",
                "missing_policy": "numeric masked by validity and zeroed; categorical missing uses reserved embedding index",
            },
            "base": self.base.describe(),
            "num_parameters": int(self.num_parameters()),
            "lipschitz_bound_fixed_condition": float(self.analytic_lipschitz_bound()),
            "lipschitz_note": "bound is conditional on fixed c; gates are p-independent; categorical embeddings add no p-derivative; residual is Fourier+MLP",
            "runtime_support": {"python_autodiff": True, "native_cpp": False, "vulkan": False,
                                "note": "not exported/supported in native runtime; distill to compact neural_mlp/hierarchical student for CPU/Vulkan deployment"},
            "field_validity": self.base.describe().get("field_validity", "combined field validity must be evaluated"),
        }


# ---------------------------------------------------------------------------
# Fixed-condition snapshot distillation to a compact runtime student
# ---------------------------------------------------------------------------

def conditioned_snapshot_teacher(model, *, numeric=None, valid=None, categorical=None,
                                 categorical_valid=None, condition_fn=None):
    """Wrap a conditioned model at fixed condition(s) as an ``eval_numpy(points)``
    teacher compatible with the existing compact LoD student distiller.

    ``condition_fn(points) -> dict`` supports point-dependent conditioning
    (keys ``numeric``, ``valid``, ``categorical``, ``categorical_valid``).
    Otherwise condition arrays must be fixed single-row/vector values (the
    same condition applied to every evaluated point); multi-row arrays are
    rejected rather than silently misaligned with arbitrary probe points.
    """
    class _FixedConditionSnapshot:
        kind = "conditioned_snapshot_teacher"

        def __init__(self):
            self.bounds_min = model.bounds_min
            self.bounds_max = model.bounds_max
            self.source_kind = model.kind
            fixed = {}
            if condition_fn is None:
                for name, arr, width in (("numeric", numeric, model.numeric_dim),
                                          ("categorical", categorical, len(model.categorical_cardinalities))):
                    if arr is None:
                        continue
                    a = np.asarray(arr)
                    if a.ndim == 0:
                        a = a.reshape(1, 1)
                    elif a.ndim == 1:
                        if a.size == width:
                            a = a.reshape(1, width)
                        elif a.size == 1:
                            a = a.reshape(1, 1)
                        else:
                            raise ValueError(f"{name} conditioning vector length {a.size} does not match width {width}")
                    if a.shape[0] != 1:
                        raise ValueError(f"fixed {name} conditioning must have a single row; "
                                         "pass condition_fn(points) for point-dependent conditions")
                    # broadcast width if scalar single value
                    if a.shape[1] == 1 and width > 1:
                        a = np.repeat(a, width, axis=1)
                    fixed[name] = a
                # validity masks: if absent, default numeric valid=True, categorical valid=False/-1
                if numeric is not None and valid is not None:
                    va = np.asarray(valid, dtype=bool)
                    if va.ndim == 0:
                        va = va.reshape(1, 1)
                    elif va.ndim == 1:
                        va = va.reshape(1, -1)
                    if va.shape[0] != 1:
                        raise ValueError("fixed valid mask must have a single row; pass condition_fn for point-dependent conditions")
                    if va.shape[1] == 1 and model.numeric_dim > 1:
                        va = np.repeat(va, model.numeric_dim, axis=1)
                    fixed["valid"] = va
                if categorical is not None and categorical_valid is not None:
                    ca = np.asarray(categorical_valid, dtype=bool)
                    if ca.ndim == 0:
                        ca = ca.reshape(1, 1)
                    elif ca.ndim == 1:
                        ca = ca.reshape(1, -1)
                    if ca.shape[0] != 1:
                        raise ValueError("fixed categorical valid mask must have a single row; pass condition_fn for point-dependent conditions")
                    if ca.shape[1] == 1 and len(model.categorical_cardinalities) > 1:
                        ca = np.repeat(ca, len(model.categorical_cardinalities), axis=1)
                    fixed["categorical_valid"] = ca
            self.fixed = fixed
            self.condition_fn = condition_fn
            self.model = model

        def eval_numpy(self, points):
            pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
            n = pts.shape[0]
            if self.condition_fn is not None:
                kw = dict(self.condition_fn(pts))
                for key in ("numeric", "categorical"):
                    if key in kw and kw[key] is not None:
                        a = np.asarray(kw[key])
                        if a.ndim == 1:
                            kw[key] = a[None, :] if (a.size in (model.numeric_dim, len(model.categorical_cardinalities))) else np.tile(a, (n, 1))
                        if np.asarray(kw[key]).shape[0] == 1 and n > 1:
                            kw[key] = np.tile(kw[key], (n, 1))
                for key in ("valid", "categorical_valid"):
                    if key in kw and kw[key] is not None:
                        a = np.asarray(kw[key], dtype=bool)
                        if a.ndim == 1:
                            a = a.reshape(1, -1)
                        if a.shape[0] == 1 and n > 1:
                            a = np.tile(a, (n, 1))
                        kw[key] = a
                return model.eval_numpy(pts, **kw)
            kw = {}
            for name, a in self.fixed.items():
                kw[name] = np.tile(a, (n, 1)) if n > 1 else a
            return model.eval_numpy(pts, **kw)
    return _FixedConditionSnapshot()


def distill_conditioned_snapshot(model, train, val, *, numeric=None, valid=None, categorical=None,
                                 categorical_valid=None, condition_fn=None,
                                 config: dict[str, Any] | None = None):
    """Distil a conditioned (or multi-task) model at fixed condition(s) into a
    compact standard ``NeuralSdf`` student deployable as ``neural_mlp`` TSLM on
    native CPU/Vulkan runtimes.  ``train``/``val`` must share the model domain.
    """
    from ..lod.hierarchy import train_student
    teacher = conditioned_snapshot_teacher(model, numeric=numeric, valid=valid,
                                           categorical=categorical,
                                           categorical_valid=categorical_valid,
                                           condition_fn=condition_fn)
    student_cfg = {
        "encoding": "fourier", "fourier": {"num_frequencies": 4},
        "mlp": {"width": 32, "depth_hidden": 2, "activation": "silu", "final_scale": 1.0},
        "seed": 93,
    }
    cfg = {"steps": 40, "batch_size": 128, "probe_points": 256, "lambda_teacher": 0.5,
           "seed": 0, "lr": 0.008, "eval_every": 40}
    cfg.update(config or {})
    student, info = train_student(teacher, student_cfg, train, val, cfg)
    info["teacher_kind"] = getattr(model, "kind", type(model).__name__)
    info["fixed_condition_distillation"] = condition_fn is None
    info["note"] = ("conditioned snapshot distilled to standard neural_mlp TSLM student "
                    "for CPU/Vulkan runtime; conditioning graph itself is not evaluated natively")
    return student, info
