"""Masked multi-task prediction heads attached to a conditioned SDF.

The SDF itself remains the single geometric field; auxiliary heads predict
task-specific targets where labels exist (slope, aspect sin/cos, curvature,
roughness, ridge/valley likelihood, flow accumulation, geology/land-cover class,
water/coast masks, uncertainty).  Tasks are configured explicitly with a type
(``regression`` or ``classification``), output dimension/classes and weight;
losses are computed only where per-sample masks/targets are valid.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from ..autodiff import tensor as T
from ..autodiff.nn import FourierEncoding, MLP, activation_name, apply_activation
from .conditioned import ConditionedHierarchicalNeuralSdf
from .neural_sdf import _act_np


def default_task_specs() -> dict[str, dict[str, Any]]:
    return {
        "slope_deg": {"type": "regression", "dim": 1, "weight": 1.0},
        "aspect_sin_cos": {"type": "regression", "dim": 2, "weight": 0.5},
        "curvature": {"type": "regression", "dim": 1, "weight": 0.5},
        "roughness": {"type": "regression", "dim": 1, "weight": 0.5},
        "ridge_likelihood": {"type": "regression", "dim": 1, "weight": 0.5},
        "valley_likelihood": {"type": "regression", "dim": 1, "weight": 0.5},
        "flow_log_accumulation": {"type": "regression", "dim": 1, "weight": 0.5},
        "landcover": {"type": "classification", "classes": 4, "weight": 0.5},
        "geology": {"type": "classification", "classes": 4, "weight": 0.5},
        "water_mask": {"type": "regression", "dim": 1, "weight": 0.5},
        "uncertainty_log_var": {"type": "regression", "dim": 1, "weight": 0.2},
    }


class _AuxHead:
    """Small MLP head with configurable output dimension (reuses Tensor/Adam)."""

    def __init__(self, input_dim: int, width: int, depth_hidden: int, output_dim: int,
                 activation: str, generator: np.random.Generator, final_scale: float = 0.1):
        self.activation = activation
        dims = [int(input_dim)] + [int(width)] * int(depth_hidden) + [int(output_dim)]
        self.layers: list[dict[str, T.Tensor]] = []
        for li in range(len(dims) - 1):
            fan_in, fan_out = dims[li], dims[li + 1]
            is_last = li == len(dims) - 2
            std = (10.0 * float(final_scale) / 0.1) * 0.01 * np.sqrt(1.0 / fan_in) if is_last else np.sqrt(2.0 / (fan_in + fan_out))
            W = generator.standard_normal((fan_in, fan_out)) * std
            b = np.zeros(fan_out, dtype=np.float64)
            self.layers.append({"W": T.tensor(W, requires_grad=True), "b": T.tensor(b, requires_grad=True)})

    def parameters(self):
        out = []
        for layer in self.layers:
            out.extend([layer["W"], layer["b"]])
        return out

    def state(self, prefix: str) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for i, layer in enumerate(self.layers):
            out[f"{prefix}.layer{i}.W"] = layer["W"].data
            out[f"{prefix}.layer{i}.b"] = layer["b"].data
        return out

    def load_state(self, state: dict[str, np.ndarray], prefix: str) -> None:
        for i, layer in enumerate(self.layers):
            layer["W"].data = np.asarray(state[f"{prefix}.layer{i}.W"], dtype=np.float64)
            layer["b"].data = np.asarray(state[f"{prefix}.layer{i}.b"], dtype=np.float64)

    def forward_tensor(self, x: T.Tensor) -> T.Tensor:
        h = x
        for i, layer in enumerate(self.layers):
            h = h @ layer["W"] + layer["b"]
            if i < len(self.layers) - 1:
                h = apply_activation(h, self.activation)
        return h

    def forward_numpy(self, x: np.ndarray) -> np.ndarray:
        h = x
        for i, layer in enumerate(self.layers):
            h = h @ layer["W"].data + layer["b"].data
            if i < len(self.layers) - 1:
                h = _act_np(h, self.activation)
        return h


class MultiTaskConditionedSDF:
    kind = "multitask_conditioned_neural_mlp"
    uses_conditioning = True

    def __init__(self, config: dict[str, Any] | None, bounds_min, bounds_max):
        cfg = copy.deepcopy(config or {})
        self.config_data = copy.deepcopy(cfg)
        self.base_sdf = ConditionedHierarchicalNeuralSdf(cfg, bounds_min, bounds_max)
        self.bounds_min = self.base_sdf.bounds_min
        self.bounds_max = self.base_sdf.bounds_max
        self.center = self.base_sdf.center
        self.half_extent = self.base_sdf.half_extent
        raw_specs = cfg.get("tasks", default_task_specs())
        self.task_specs: dict[str, dict[str, Any]] = {}
        for name, spec in raw_specs.items():
            kind = str(spec.get("type", "regression"))
            if kind not in ("regression", "classification"):
                raise ValueError(f"invalid task type for {name}: {kind}")
            dim = int(spec.get("dim", spec.get("classes", 1)))
            if dim <= 0:
                raise ValueError(f"task {name} dim must be positive")
            self.task_specs[str(name)] = {"type": kind, "dim": dim,
                                          "weight": float(spec.get("weight", 1.0)),
                                          "charge": str(spec.get("charge", "unspecified"))}
        self.head_cfg = dict(cfg.get("multitask") or {})
        self.head_hidden = int(self.head_cfg.get("hidden_dim", 12))
        self.head_depth = int(self.head_cfg.get("depth_hidden", 1))
        self.head_activation = activation_name(self.head_cfg.get("activation", "silu"))
        self.head_frequencies = int(self.head_cfg.get("frequencies", 2))
        self.head_encoder = FourierEncoding(num_frequencies=self.head_frequencies, include_input=True,
                                            sigma=1.0, axis_aligned=False,
                                            seed=int(self.head_cfg.get("seed", 31)))
        gen = np.random.default_rng(int(self.head_cfg.get("seed", 31)))
        in_dim = self.head_encoder.output_dim + self.base_sdf.hidden_dim
        self.heads: dict[str, _AuxHead] = {}
        for name, spec in self.task_specs.items():
            self.heads[name] = _AuxHead(in_dim, self.head_hidden, self.head_depth, int(spec["dim"]),
                                        self.head_activation, generator=gen,
                                        final_scale=float(self.head_cfg.get("final_scale", 0.1)))
        # contract: base sdf keys + aux.<task> weights
        self.config = self.base_sdf.config
        self.amplitude = None

    @property
    def numeric_dim(self) -> int:
        return self.base_sdf.numeric_dim

    @property
    def categorical_cardinalities(self) -> list[int]:
        return self.base_sdf.categorical_cardinalities

    def parameters(self):
        out = list(self.base_sdf.parameters())
        for mlp in self.heads.values():
            out.extend(mlp.parameters())
        return out

    def num_parameters(self) -> int:
        return int(sum(p.data.size for p in self.parameters()))

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = None

    def param_state(self) -> dict[str, np.ndarray]:
        out = {f"base.{k}": v.copy() for k, v in self.base_sdf.param_state().items()}
        for name, mlp in self.heads.items():
            out.update(mlp.state(f"aux.{name}"))
        return out

    def load_param_state(self, state: dict[str, Any]) -> None:
        base_state = {k[5:]: v for k, v in state.items() if k.startswith("base.")}
        if base_state:
            self.base_sdf.load_param_state(base_state)
        for name, head in self.heads.items():
            prefix = f"aux.{name}."
            sub = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
            if len(sub) == len(head.layers) * 2:
                head.load_state({f"m.{k}": v for k, v in sub.items()}, "m")

    def forward(self, points, need_grad: bool = False, **cond):
        return self.base_sdf.forward(points, need_grad=need_grad, **cond)

    def hierarchical_terms(self, points, need_grad: bool = False, **cond):
        return self.base_sdf.hierarchical_terms(points, need_grad=need_grad, **cond)

    def condition_inputs(self, n, numeric=None, valid=None, categorical=None, categorical_valid=None):
        return self.base_sdf.condition_inputs(n, numeric, valid, categorical, categorical_valid)

    def _head_features_tensor(self, pts: np.ndarray, ci: dict[str, np.ndarray]):
        n = pts.shape[0]
        q = (pts - self.center) / self.half_extent
        enc = self.head_encoder.encode(q, need_grad=False).value
        h = self.base_sdf._condition_hidden_tensor(ci)
        return T.concat([enc, h], axis=-1)

    def _head_features_numpy(self, pts: np.ndarray, ci: dict[str, np.ndarray]) -> np.ndarray:
        q = (pts - self.center) / self.half_extent
        W = self.head_encoder.weight
        parts = []
        if self.head_encoder.include_input:
            parts.append(q)
        if W.shape[0] > 0:
            proj = q @ W.T
            parts.extend([np.sin(proj), np.cos(proj)])
        enc = np.concatenate(parts, axis=-1)
        h = self.base_sdf._condition_hidden_numpy(ci)
        return np.concatenate([enc, h], axis=-1)

    def forward_aux(self, points, *, numeric=None, valid=None, categorical=None, categorical_valid=None) -> dict[str, T.Tensor]:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        ci = self.base_sdf.condition_inputs(pts.shape[0], numeric, valid, categorical, categorical_valid)
        feat = self._head_features_tensor(pts, ci)
        out: dict[str, T.Tensor] = {}
        for name, head in self.heads.items():
            out[name] = head.forward_tensor(feat)
        return out

    def eval_aux_numpy(self, points, *, numeric=None, valid=None, categorical=None, categorical_valid=None) -> dict[str, np.ndarray]:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        ci = self.base_sdf.condition_inputs(pts.shape[0], numeric, valid, categorical, categorical_valid)
        feat = self._head_features_numpy(pts, ci)
        out: dict[str, np.ndarray] = {}
        for name, head in self.heads.items():
            out[name] = head.forward_numpy(feat)
        return out

    def eval_numpy(self, points, **cond):
        return self.base_sdf.eval_numpy(points, **cond)

    def analytic_lipschitz_bound(self) -> float:
        return float(self.base_sdf.analytic_lipschitz_bound())

    def describe(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "base_sdf": self.base_sdf.describe(),
            "tasks": copy.deepcopy(self.task_specs),
            "task_charges_note": "task charge metadata records observed/derived/simulated label origin; masked losses apply only where labels exist",
            "num_parameters": int(self.num_parameters()),
            "runtime_support": {"python_autodiff": True, "native_cpp": False, "vulkan": False,
                                "note": "research model; distill compact SDF student before native/Vulkan deployment"},
        }
