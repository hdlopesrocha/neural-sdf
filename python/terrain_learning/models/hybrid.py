"""Hybrid model: symbolic SDF base + bounded neural residual.

    D_final(p) = D_base(p) + R_theta(p),  |R_theta(p)| <= amplitude

The residual network is trained with gradient descent; the base graph may be
fixed or co-fitted.  The final Lipschitz bound is the sum of the base bound
and the residual network's analytic bound (validated upper bound on ||grad||).
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from ..autodiff import tensor as T
from .neural_sdf import NeuralSdf
from .symbolic import SymbolicModel


class HybridModel:
    kind = "hybrid"

    def __init__(self, base: SymbolicModel, residual: NeuralSdf):
        self.base = base
        self.residual = residual
        self.bounds_min = np.asarray(base.bounds_min, dtype=np.float64).copy()
        self.bounds_max = np.asarray(base.bounds_max, dtype=np.float64).copy()
        if not (np.allclose(base.bounds_min, residual.bounds_min, atol=1e-6) and
                np.allclose(base.bounds_max, residual.bounds_max, atol=1e-6)):
            raise ValueError("hybrid base and residual must share the same domain bounds")
        self.center = 0.5 * (self.bounds_min + self.bounds_max)
        self.half_extent = 0.5 * (self.bounds_max - self.bounds_min)
        self.metadata: dict[str, Any] = {}

    def parameters(self):
        return self.residual.parameters()

    def num_parameters(self) -> int:
        return int(self.base.num_parameters() + self.residual.num_parameters())

    def zero_grad(self) -> None:
        self.residual.zero_grad()

    def param_state(self) -> dict[str, Any]:
        return self.residual.param_state()

    def load_param_state(self, state: dict[str, Any]) -> None:
        self.residual.load_param_state(state)

    def eval_numpy(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        return self.base.eval_numpy(pts) + self.residual.eval_numpy(pts)

    def _base_values_and_gradients(self, pts: np.ndarray):
        base_vals = self.base.eval_numpy(pts)
        eps = 0.01
        grad = np.zeros_like(pts)
        for ax in range(3):
            dq = np.zeros(3); dq[ax] = eps
            grad[:, ax] = (self.base.eval_numpy(pts + dq) - self.base.eval_numpy(pts - dq)) / (2.0 * eps)
        return base_vals, grad

    def forward(self, points: np.ndarray, need_grad: bool = False):
        """Training path: returns (D_final, grad_p D_final) as Tensors.

        The base value and base gradient are constants for the residual
        parameters (d(base)/d(theta) = 0), added through Tensor constants so
        SDF, Eikonal and normal losses see the full hybrid field.
        """
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        d_res, g_res = self.residual.forward(pts, need_grad=need_grad)
        base_vals, base_grad = self._base_values_and_gradients(pts)
        d_total = d_res + T.tensor(base_vals, requires_grad=False)
        if not need_grad:
            return d_total, None
        g_total = g_res + T.tensor(base_grad, requires_grad=False)
        return d_total, g_total

    def analytic_lipschitz_bound(self) -> float:
        """Sum of the residual network's validated analytic bound and the
        graph's operator bound (conservative total)."""
        return float(self.base.lipschitz_bound() + self.residual.analytic_lipschitz_bound())

    def describe(self) -> dict[str, Any]:
        return {
            "kind": "hybrid",
            "residual_amplitude_m": float(self.residual.amplitude or 0.0),
            "graph_complexity": self.base.graph.complexity(),
            "structure_hash": self.base.graph.structure_hash(),
            "neural_parameters": int(self.residual.num_parameters()),
            "lipschitz": {
                "type": "mixed_bound",
                "value": self.analytic_lipschitz_bound(),
                "components": {
                    "base_graph_operator_bound": self.base.lipschitz_bound(),
                    "residual_analytic_bound": self.residual.analytic_lipschitz_bound(),
                },
                "guaranteed": False,
                "note": "residual bound is a validated analytic bound; base graph bound follows operator rules and the patch is approximate",
            },
        }

    def copy(self) -> "HybridModel":
        res = NeuralSdf(copy.deepcopy(self.residual.config.data), self.bounds_min, self.bounds_max)
        res.load_param_state(self.residual.param_state())
        h = HybridModel(self.base.copy(), res)
        h.metadata = copy.deepcopy(self.metadata)
        return h
