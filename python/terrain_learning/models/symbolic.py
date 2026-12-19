"""Symbolic SDF graph model wrapper (NumPy evaluation, metadata, export)."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from ..datasets.raster import Heightfield
from ..grammar.evaluate import compile_numpy, eval_graph_numpy
from ..grammar.graph import SdfGraph


class SymbolicModel:
    kind = "symbolic_graph"

    def __init__(self, graph: SdfGraph, bounds_min, bounds_max, library=None,
                 metadata: dict[str, Any] | None = None):
        self.graph = graph.expand_macros(library) if (library is not None and graph.macro_names()) else graph.copy()
        self.bounds_min = np.asarray(bounds_min, dtype=np.float64).reshape(3)
        self.bounds_max = np.asarray(bounds_max, dtype=np.float64).reshape(3)
        self.center = 0.5 * (self.bounds_min + self.bounds_max)
        self.half_extent = 0.5 * (self.bounds_max - self.bounds_min)
        self.metadata = dict(metadata or {})
        self.macro_refs = graph.macro_names()
        self._fn = compile_numpy(self.graph)

    def eval_numpy(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        out = np.empty(pts.shape[0], dtype=np.float64)
        chunk = 32768
        with np.errstate(over="ignore", invalid="ignore"):
            for s in range(0, pts.shape[0], chunk):
                p = pts[s:s + chunk]
                out[s:s + chunk] = self._fn(p[:, 0].copy(), p[:, 1].copy(), p[:, 2].copy())
        return out

    def parameters(self):
        return []

    def num_parameters(self) -> int:
        return int(self.graph.complexity()["parameters"])

    def lipschitz_bound(self) -> float:
        val, _ = self.graph.infer_lipschitz()
        return float(val)

    def describe(self) -> dict[str, Any]:
        cplx = self.graph.complexity()
        return {
            "kind": "symbolic_graph",
            "graph_format_version": self.graph.version,
            "complexity": cplx,
            "structure_hash": self.graph.structure_hash(),
            "macro_refs": self.macro_refs,
            "lipschitz": {"type": "conservative_operator_bound", "value": self.lipschitz_bound(),
                          "guaranteed": False,
                          "note": "propagated operator bound; approximate terrain primitives are not exact SDFs"},
        }

    def copy(self) -> "SymbolicModel":
        return SymbolicModel(self.graph.copy(), self.bounds_min, self.bounds_max, None, copy.deepcopy(self.metadata))
