"""Graph evaluation: NumPy compiled expressions, TSLM reference evaluation and
differentiable Tensor evaluation for gradient-based parameter fitting."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..autodiff import tensor as T
from .graph import SdfGraph
from .operators import (
    ALL_SPECS, OPERATOR_SPECS, PRIMITIVE_SPECS, NumpyOps, TensorOps,
    eval_primitive, make_operator_fn,
)


def _compile(graph: SdfGraph, ops, node_params: dict[int, dict[str, Any]]):
    """Compile a macro-free graph into a callable f(px, py, pz)."""
    fns: list[Any] = []
    for node in graph.nodes:
        if node.kind == "primitive":
            P = node_params[node.id]
            op = node.op
            fns.append((lambda P=P, op=op: (lambda px, py, pz: eval_primitive(op, P, px, py, pz, ops)))())
        elif node.kind == "operator":
            P = node_params[node.id]
            child_fns = [fns[i] for i in node.inputs]
            fns.append(make_operator_fn(node.op, P, child_fns, ops))
        else:
            raise ValueError(f"cannot compile node kind '{node.kind}' (expand macros first)")
    return fns[graph.root]


def compile_numpy(graph: SdfGraph, library=None):
    g = graph.expand_macros(library) if any(n.kind == "macro" for n in graph.nodes) else graph
    node_params = {n.id: {k: (np.asarray(v, dtype=np.float64) if isinstance(v, list) and k == "heights" else v)
                          for k, v in n.params.items()} for n in g.nodes}
    return _compile(g, NumpyOps, node_params)


def eval_graph_numpy(graph: SdfGraph, points: np.ndarray, library=None) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    fn = compile_numpy(graph, library)
    out = np.empty(pts.shape[0], dtype=np.float64)
    chunk = 32768
    with np.errstate(over="ignore", invalid="ignore"):
        for s in range(0, pts.shape[0], chunk):
            p = pts[s:s + chunk]
            out[s:s + chunk] = fn(p[:, 0].copy(), p[:, 1].copy(), p[:, 2].copy())
    return out


def eval_graph_dict(graph_dict: dict[str, Any], points: np.ndarray) -> np.ndarray:
    return eval_graph_numpy(SdfGraph.from_dict(graph_dict), points)


class TensorGraphEvaluator:
    """Differentiable evaluation of an SDF graph at fixed sample points.

    Parameters listed as trainable by ``SdfGraph.param_layout(trainable)``
    become Tensor leaves; calling ``fn(points)`` returns a Tensor whose
    ``backward()`` fills their ``.grad``.  After an optimiser step call
    ``clamp()`` and ``write_back()`` to keep ranges valid and the graph
    serialisation in sync.
    """

    def __init__(self, graph: SdfGraph, library=None, trainable: dict[str, bool] | None = None,
                 points: np.ndarray | None = None):
        g = graph.expand_macros(library) if any(n.kind == "macro" for n in graph.nodes) else graph.copy()
        self.graph = g
        self.ops = TensorOps(T)
        values, train_mask, layout = g.get_param_vector()
        self.layout = layout
        self._layout_by_node_param: dict[tuple[int, str], list[int]] = {}
        for k, e in enumerate(layout):
            self._layout_by_node_param.setdefault((e["node"], e["param"]), []).append(k)
        self.tensors: dict[int, T.Tensor] = {}   # layout index -> scalar Tensor (trainable only)
        self.param_tensors: list[T.Tensor] = []
        self.node_params: dict[int, dict[str, Any]] = {}
        for node in g.nodes:
            P: dict[str, Any] = {}
            spec = ALL_SPECS.get(node.op)
            if spec is None:
                self.node_params[node.id] = P
                continue
            for pname, ps in spec.get("params", {}).items():
                idxs = self._layout_by_node_param.get((node.id, pname), [])
                kind = ps["kind"]
                if not idxs:
                    P[pname] = np.asarray(node.params[pname], dtype=np.float64) if kind == "matrix" else node.params[pname]
                    continue
                tr = bool(train_mask[idxs[0]])
                if kind == "scalar":
                    k = idxs[0]
                    if tr:
                        t = T.tensor(float(values[k]), requires_grad=True)
                        self.tensors[k] = t
                        self.param_tensors.append(t)
                        P[pname] = t
                    else:
                        P[pname] = float(values[k])
                elif kind in ("vec2", "vec3"):
                    if tr:
                        comps = []
                        for k in idxs:
                            t = T.tensor(float(values[k]), requires_grad=True)
                            self.tensors[k] = t
                            self.param_tensors.append(t)
                            comps.append(t)
                        P[pname] = comps
                    else:
                        P[pname] = [float(values[k]) for k in idxs]
                elif kind == "matrix":
                    shape = list(np.asarray(node.params[pname], dtype=np.float64).shape)
                    flat = values[idxs]
                    if tr:
                        t = T.tensor(flat.copy(), requires_grad=True)
                        self.tensors[idxs[0]] = t
                        self.param_tensors.append(t)
                        P[pname] = t
                        P["_shape"] = shape
                    else:
                        P[pname] = flat.reshape(shape)
            if node.kind == "operator" and node.op == "repeat":
                P["period"] = list(node.params["period"])
                P["count"] = list(node.params["count"])
            if node.op == "transform":
                # rotation is a non-trainable constant list unless explicitly trained
                if not any(isinstance(c, T.Tensor) for c in (P["rotation"] if isinstance(P["rotation"], list) else [])):
                    P["rotation"] = [float(x) for x in node.params["rotation"]]
            self.node_params[node.id] = P
        self.root_fn = _compile(g, self.ops, self.node_params)

    def __call__(self, points: np.ndarray) -> T.Tensor:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        px = T.tensor(pts[:, 0], requires_grad=False)
        py = T.tensor(pts[:, 1], requires_grad=False)
        pz = T.tensor(pts[:, 2], requires_grad=False)
        return self.root_fn(px, py, pz)

    def zero_grad(self) -> None:
        for t in self.param_tensors:
            t.grad = None

    def clamp(self) -> None:
        for k, t in self.tensors.items():
            e = self.layout[k]
            t.data = np.clip(t.data, e["min"], e["max"])

    def write_back(self) -> None:
        values, _, _ = self.graph.get_param_vector()
        for k, t in self.tensors.items():
            d = np.asarray(t.data, dtype=np.float64).reshape(-1)
            if self.layout[k]["kind"] == "matrix":
                start = k
                values[start:start + d.size] = d
            else:
                values[k] = d[0]
        self.graph.set_param_vector(values, self.layout)
