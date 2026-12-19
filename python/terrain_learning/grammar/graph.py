"""Typed SDF graph (grammar): nodes, validation, parameter vectors,
complexity, bounds, Lipschitz inference, canonical structure hashing,
JSON serialisation and macro expansion."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .operators import ALL_SPECS, OPERATOR_SPECS, PRIMITIVE_SPECS, default_params, lipschitz_bound

GRAPH_FORMAT_VERSION = 1


@dataclass
class GraphNode:
    id: int
    kind: str            # "primitive" | "operator" | "macro" | "input"
    op: str
    inputs: list[int] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    feature: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": int(self.id), "kind": self.kind, "op": self.op,
            "inputs": [int(i) for i in self.inputs],
            "params": _jsonable(self.params), "feature": self.feature,
            "meta": _jsonable(self.meta),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GraphNode":
        node = cls(
            id=int(d["id"]), kind=str(d.get("kind") or _kind_for_op(str(d["op"]))),
            op=str(d["op"]), inputs=[int(i) for i in d.get("inputs", [])],
            params=copy.deepcopy(d.get("params", {})),
            feature=str(d.get("feature", "")), meta=copy.deepcopy(d.get("meta", {})),
        )
        return node


def _jsonable(v: Any) -> Any:
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


def _kind_for_op(op: str) -> str:
    if op in PRIMITIVE_SPECS:
        return "primitive"
    if op in OPERATOR_SPECS:
        return "operator"
    if op.startswith("macro:"):
        return "macro"
    if op == "input":
        return "input"
    return "unknown"


class SdfGraph:
    def __init__(self, nodes: list[GraphNode] | None = None, root: int = -1,
                 version: int = GRAPH_FORMAT_VERSION, metadata: dict[str, Any] | None = None):
        self.nodes: list[GraphNode] = list(nodes or [])
        self.root: int = int(root)
        self.version = int(version)
        self.metadata: dict[str, Any] = dict(metadata or {})

    # ---- construction ----------------------------------------------------
    def add(self, op: str, inputs: list[int] | tuple[int, ...] = (), params: dict[str, Any] | None = None,
            feature: str = "", kind: str | None = None, meta: dict[str, Any] | None = None) -> int:
        nid = len(self.nodes)
        base = default_params(op) if op in ALL_SPECS else {}
        if params:
            for k, v in params.items():
                base[k] = copy.deepcopy(v)
        node = GraphNode(id=nid, kind=kind or _kind_for_op(op), op=op, inputs=[int(i) for i in inputs],
                         params=base, feature=feature, meta=dict(meta or {}))
        self.nodes.append(node)
        self.root = nid
        return nid

    def node(self, nid: int) -> GraphNode:
        return self.nodes[nid]

    def root_node(self) -> GraphNode:
        if self.root < 0 or self.root >= len(self.nodes):
            raise ValueError("graph has no valid root")
        return self.nodes[self.root]

    def copy(self) -> "SdfGraph":
        return SdfGraph.from_dict(self.to_dict())

    # ---- validation ------------------------------------------------------
    def validate(self, library=None, max_nodes: int = 256) -> list[str]:
        problems: list[str] = []
        n = len(self.nodes)
        if n == 0:
            return ["graph has no nodes"]
        if n > max_nodes:
            problems.append(f"graph has {n} nodes > limit {max_nodes}")
        if self.root < 0 or self.root >= n:
            problems.append("root index out of range")
        for i, node in enumerate(self.nodes):
            if node.id != i:
                problems.append(f"node ids must be contiguous topological indices (node {i} has id {node.id})")
            if node.kind == "primitive" or node.op in PRIMITIVE_SPECS:
                if node.inputs:
                    problems.append(f"node {i}: primitive {node.op} takes no inputs")
                if node.op not in PRIMITIVE_SPECS:
                    problems.append(f"node {i}: unknown primitive '{node.op}'")
                    continue
                spec = PRIMITIVE_SPECS[node.op]
                problems.extend(self._validate_params(i, spec, node.params))
            elif node.kind == "operator" or node.op in OPERATOR_SPECS:
                if node.op not in OPERATOR_SPECS:
                    problems.append(f"node {i}: unknown operator '{node.op}'")
                    continue
                spec = OPERATOR_SPECS[node.op]
                arity = spec["arity"]
                if len(node.inputs) != arity:
                    problems.append(f"node {i}: {node.op} expects {arity} inputs, got {len(node.inputs)}")
                for inp in node.inputs:
                    if not (0 <= inp < i):
                        problems.append(f"node {i}: input {inp} is not an earlier node (DAG/topological order violated)")
                problems.extend(self._validate_params(i, spec, node.params))
            elif node.kind == "macro":
                for inp in node.inputs:
                    if not (0 <= inp < i):
                        problems.append(f"node {i}: macro input {inp} is not an earlier node")
                args = node.params.get("args", {})
                if not isinstance(args, dict):
                    problems.append(f"node {i}: macro args must be a dict")
                if library is not None:
                    name = node.params.get("name") or node.op.split(":", 1)[-1]
                    if name not in library.items:
                        problems.append(f"node {i}: unknown macro '{name}'")
                    else:
                        md = library.items[name]
                        for pname, pspec in md.param_specs.items():
                            if pname not in args:
                                problems.append(f"node {i}: macro '{name}' missing argument '{pname}'")
                            else:
                                v = args[pname]
                                vals = np.asarray(v, dtype=np.float64).reshape(-1)
                                if np.any(vals < pspec["min"] - 1e-9) or np.any(vals > pspec["max"] + 1e-9):
                                    problems.append(f"node {i}: macro arg '{pname}' out of range")
                        if md.n_inputs != len(node.inputs):
                            problems.append(f"node {i}: macro '{name}' expects {md.n_inputs} inputs, got {len(node.inputs)}")
            else:
                problems.append(f"node {i}: unknown node kind '{node.kind}'")
        return problems

    @staticmethod
    def _validate_params(i: int, spec: dict[str, Any], params: dict[str, Any]) -> list[str]:
        problems = []
        for pname, ps in spec.get("params", {}).items():
            if pname not in params:
                problems.append(f"node {i}: missing parameter '{pname}'")
                continue
            v = params[pname]
            if ps["kind"] == "scalar":
                if isinstance(v, (list, tuple, dict, np.ndarray)):
                    try:
                        val = float(np.asarray(v).reshape(-1)[0])
                        if np.asarray(v).size != 1:
                            problems.append(f"node {i}: parameter '{pname}' must be scalar")
                    except Exception:
                        problems.append(f"node {i}: parameter '{pname}' must be scalar")
                        continue
                else:
                    val = float(v)
                if not math.isfinite(val):
                    problems.append(f"node {i}: parameter '{pname}' is not finite")
                elif val < ps["min"] - 1e-9 or val > ps["max"] + 1e-9:
                    problems.append(f"node {i}: parameter '{pname}'={val} outside [{ps['min']}, {ps['max']}]")
            elif ps["kind"] == "vec2":
                arr = np.asarray(v, dtype=np.float64).reshape(-1)
                if arr.size != 2:
                    problems.append(f"node {i}: parameter '{pname}' must have 2 components")
                elif np.any(~np.isfinite(arr)) or np.any(arr < ps["min"] - 1e-9) or np.any(arr > ps["max"] + 1e-9):
                    problems.append(f"node {i}: parameter '{pname}' out of range")
            elif ps["kind"] == "vec3":
                arr = np.asarray(v, dtype=np.float64).reshape(-1)
                if arr.size != 3:
                    problems.append(f"node {i}: parameter '{pname}' must have 3 components")
                elif np.any(~np.isfinite(arr)) or np.any(arr < ps["min"] - 1e-9) or np.any(arr > ps["max"] + 1e-9):
                    problems.append(f"node {i}: parameter '{pname}' out of range")
            elif ps["kind"] == "matrix":
                try:
                    arr = np.asarray(v, dtype=np.float64)
                    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2 or arr.shape[0] > 32 or arr.shape[1] > 32:
                        problems.append(f"node {i}: parameter '{pname}' must be a matrix (nu,nv) 2..32")
                    elif np.any(~np.isfinite(arr)) or np.any(arr < ps["min"] - 1e-9) or np.any(arr > ps["max"] + 1e-9):
                        problems.append(f"node {i}: parameter '{pname}' out of range")
                except Exception:
                    problems.append(f"node {i}: parameter '{pname}' must be numeric")
        return problems

    # ---- parameter vector ------------------------------------------------
    def param_layout(self, trainable: dict[str, bool] | None = None) -> list[dict[str, Any]]:
        """Flattened layout of every continuous scalar/matrix parameter.

        ``trainable`` optionally maps op names (or exact ``op:param``) to a
        boolean; by default all continuous params are trainable except
        rotations inside transform/rotation operators (still optimisable via
        evolution or explicit override)."""
        layout: list[dict[str, Any]] = []
        for node in self.nodes:
            if node.kind in ("primitive", "operator") and node.op in ALL_SPECS:
                spec = ALL_SPECS[node.op]
                for pname, ps in spec.get("params", {}).items():
                    if ps["kind"] == "scalar":
                        tr = self._is_trainable(node.op, pname, ps["kind"], trainable)
                        layout.append({"node": node.id, "op": node.op, "param": pname, "index": None, "shape": [],
                                       "kind": "scalar", "min": ps["min"], "max": ps["max"], "trainable": tr})
                    elif ps["kind"] in ("vec2", "vec3"):
                        n = 2 if ps["kind"] == "vec2" else 3
                        tr = self._is_trainable(node.op, pname, ps["kind"], trainable)
                        for k in range(n):
                            layout.append({"node": node.id, "op": node.op, "param": pname, "index": k, "shape": [n],
                                           "kind": ps["kind"], "min": ps["min"], "max": ps["max"], "trainable": tr})
                    elif ps["kind"] == "matrix":
                        arr = np.asarray(node.params[pname], dtype=np.float64)
                        tr = self._is_trainable(node.op, pname, ps["kind"], trainable)
                        for k in range(arr.size):
                            layout.append({"node": node.id, "op": node.op, "param": pname, "index": k, "shape": list(arr.shape),
                                           "kind": "matrix", "min": ps["min"], "max": ps["max"], "trainable": tr})
            elif node.kind == "macro":
                args = node.params.get("args", {})
                for pname, v in args.items():
                    arr = np.asarray(v, dtype=np.float64)
                    if arr.ndim == 0:
                        layout.append({"node": node.id, "op": node.op, "param": pname, "index": None, "shape": [],
                                       "kind": "scalar", "min": -1e9, "max": 1e9, "trainable": True})
                    else:
                        flat = arr.reshape(-1)
                        for k in range(flat.size):
                            layout.append({"node": node.id, "op": node.op, "param": pname, "index": k, "shape": list(arr.shape),
                                           "kind": "vec", "min": -1e9, "max": 1e9, "trainable": True})
        return layout

    @staticmethod
    def _is_trainable(op: str, pname: str, kind: str, trainable: dict[str, bool] | None) -> bool:
        if trainable:
            key = f"{op}:{pname}"
            if key in trainable:
                return bool(trainable[key])
            if pname in trainable:
                return bool(trainable[pname])
            if op in trainable:
                return bool(trainable[op])
        if op in ("transform", "rotation") and pname == "rotation":
            return False
        if op == "repeat" and kind == "vec3":
            return False
        return True

    def get_param_vector(self) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
        layout = self.param_layout()
        values = np.zeros(len(layout), dtype=np.float64)
        trainable = np.zeros(len(layout), dtype=bool)
        for k, e in enumerate(layout):
            v = self.nodes[e["node"]].params[e["param"]]
            if e["index"] is None:
                values[k] = float(v)
            else:
                values[k] = float(np.asarray(v, dtype=np.float64).reshape(-1)[e["index"]])
            trainable[k] = e["trainable"]
        return values, trainable, layout

    def set_param_vector(self, values: np.ndarray, layout: list[dict[str, Any]] | None = None,
                         mask: np.ndarray | None = None) -> None:
        if layout is None:
            _, _, layout = self.get_param_vector()
        values = np.asarray(values, dtype=np.float64)
        for k, e in enumerate(layout):
            if mask is not None and not mask[k]:
                continue
            node = self.nodes[e["node"]]
            pname = e["param"]
            if e["index"] is None:
                node.params[pname] = float(values[k])
            else:
                arr = np.asarray(node.params[pname], dtype=np.float64).reshape(e["shape"]).copy() if e["shape"] else np.asarray([values[k]], dtype=np.float64)
                flat = arr.reshape(-1)
                flat[e["index"]] = values[k]
                node.params[pname] = (arr.tolist() if e["shape"] == [] else (arr.reshape(-1).tolist() if len(e["shape"]) == 1 else arr.tolist()))
                if len(e["shape"]) == 1:
                    node.params[pname] = [float(x) for x in arr.reshape(-1)]
                elif len(e["shape"]) == 2:
                    node.params[pname] = arr.reshape(e["shape"]).tolist()

    def clamp_param_vector(self, values: np.ndarray, layout: list[dict[str, Any]] | None = None) -> np.ndarray:
        if layout is None:
            _, _, layout = self.get_param_vector()
        out = np.asarray(values, dtype=np.float64).copy()
        for k, e in enumerate(layout):
            lo, hi = e["min"], e["max"]
            if np.isfinite(lo):
                out[k] = max(out[k], lo)
            if np.isfinite(hi):
                out[k] = min(out[k], hi)
        return out

    # ---- complexity / bounds / Lipschitz --------------------------------
    def complexity(self) -> dict[str, Any]:
        prims = sum(1 for n in self.nodes if n.kind == "primitive")
        ops = sum(1 for n in self.nodes if n.kind == "operator")
        macros = sum(1 for n in self.nodes if n.kind == "macro")
        layout = self.param_layout()
        cost = 0.0
        for n in self.nodes:
            if n.op in ALL_SPECS:
                cost += float(ALL_SPECS[n.op].get("cost", 1.0))
                if n.op in ("smooth_union", "smooth_intersection", "smooth_subtraction"):
                    cost += 1.0
            elif n.kind == "macro":
                cost += 3.0
        depth = [0] * len(self.nodes)
        for n in self.nodes:
            depth[n.id] = 1 + max([depth[i] for i in n.inputs], default=0)
        unique_prims = sorted({n.op for n in self.nodes if n.kind == "primitive"})
        return {
            "nodes": len(self.nodes), "primitives": prims, "operators": ops, "macros": macros,
            "parameters": len(layout), "unique_primitives": len(unique_prims),
            "unique_primitive_ops": unique_prims, "depth": max(depth) if depth else 0,
            "eval_cost_estimate": float(cost),
        }

    def field_classification(self, library=None) -> dict[str, Any]:
        """Propagate an explicit mathematical field class through the DAG.

        Exact primitives stay EXACT_SDF under rigid/uniform-scale transforms;
        approximate primitives/terrain fields and smooth/blended or CSG
        combinations are APPROXIMATE_SDF (hard min/max of exact SDFs is not an
        exact Euclidean distance around creases); implicit/unknown nodes
        degrade the result accordingly.
        """
        from ..datasets.field_types import (
            APPROXIMATE_SDF, EXACT_SDF, IMPLICIT_FIELD, PRIMITIVE_FIELD_CLASS,
            UNKNOWN_DISTANCE_FIELD, field_classification_summary,
        )
        exact = {EXACT_SDF}
        approx = {APPROXIMATE_SDF}
        implicit = {IMPLICIT_FIELD}
        unknown = {UNKNOWN_DISTANCE_FIELD}
        classes: list[str] = [UNKNOWN_DISTANCE_FIELD] * len(self.nodes)
        for node in self.nodes:
            if node.kind in ("primitive", "operator") and node.op in ALL_SPECS:
                if node.kind == "primitive":
                    cls = PRIMITIVE_FIELD_CLASS.get(node.op, APPROXIMATE_SDF)
                    if node.op == "plane":
                        n = np.asarray(node.params.get("n", [0, 1, 0]), dtype=np.float64)
                        if abs(float(np.linalg.norm(n)) - 1.0) > 1e-6:
                            # non-unit normal scales the signed scalar, preserving
                            # the zero set but not the distance magnitude
                            cls = APPROXIMATE_SDF
                    classes[node.id] = cls
                else:
                    child = [classes[i] for i in node.inputs]
                    if node.op in ("rotation", "transform", "scaling") and len(child) == 1:
                        c = child[0]
                        # uniform positive scaling/rotation of an exact SDF remains exact
                        if c == EXACT_SDF:
                            if node.op == "scaling":
                                sc = np.asarray(node.params.get("scale", [1, 1, 1]), dtype=np.float64).reshape(-1)
                                if sc.size == 1:
                                    sc = np.repeat(sc, 3)
                                if not np.all(np.isfinite(sc)) or np.any(sc <= 0) or not np.allclose(sc, sc[0]):
                                    c = APPROXIMATE_SDF
                            elif node.op == "transform":
                                sc = np.asarray(node.params.get("scale", [1, 1, 1]), dtype=np.float64).reshape(-1)
                                if sc.size == 1:
                                    sc = np.repeat(sc, 3)
                                if not np.all(np.isfinite(sc)) or np.any(sc <= 0) or not np.allclose(sc, sc[0]):
                                    c = APPROXIMATE_SDF
                        classes[node.id] = c
                    elif node.op == "bounded_deformation":
                        classes[node.id] = APPROXIMATE_SDF if child and child[0] != UNKNOWN_DISTANCE_FIELD else UNKNOWN_DISTANCE_FIELD
                    else:
                        # CSG / smooth blending / repeat: distance profile is an
                        # approximation of the exact Euclidean distance near
                        # creases/blends/replicated boundaries.
                        if any(c == UNKNOWN_DISTANCE_FIELD for c in child):
                            classes[node.id] = UNKNOWN_DISTANCE_FIELD
                        elif any(c == IMPLICIT_FIELD for c in child):
                            classes[node.id] = IMPLICIT_FIELD
                        elif node.op in ("union", "intersection", "subtraction") and all(c == EXACT_SDF for c in child):
                            classes[node.id] = APPROXIMATE_SDF
                        else:
                            classes[node.id] = APPROXIMATE_SDF
            elif node.kind == "macro":
                if library is not None and node.op in library.items:
                    expanded = library.instantiate(node) if hasattr(library, "instantiate") else None
                    classes[node.id] = APPROXIMATE_SDF
                else:
                    classes[node.id] = APPROXIMATE_SDF
            else:
                classes[node.id] = UNKNOWN_DISTANCE_FIELD
        root_cls = classes[self.root] if classes and 0 <= self.root < len(classes) else UNKNOWN_DISTANCE_FIELD
        per_op: dict[str, str] = {}
        for n in self.nodes:
            per_op[n.op] = classes[n.id]
        return {
            "dominant_field_class": root_cls,
            "is_exact_sdf": bool(root_cls == EXACT_SDF),
            "node_classes": per_op,
            "note": ("Exact SDF classification is claimed only for exact primitives under rigid/uniform-scale "
                     "transforms; CSG, smooth blending, terrain primitives and learned fields are approximate."),
        }

    def infer_lipschitz(self, library=None) -> tuple[float, list[float]]:
        bounds = [0.0] * len(self.nodes)
        for node in self.nodes:
            child_bounds = [bounds[i] for i in node.inputs]
            if node.kind in ("primitive", "operator") and node.op in ALL_SPECS:
                bounds[node.id] = float(lipschitz_bound(node.op, node.params, child_bounds))
            elif node.kind == "macro":
                name = node.params.get("name") or node.op.split(":", 1)[-1]
                if library is not None and name in library.items:
                    expanded = library.instantiate(node)
                    val, _ = expanded.infer_lipschitz(library)
                    bounds[node.id] = float(val)
                else:
                    bounds[node.id] = float(max(child_bounds) if child_bounds else 100.0)
            else:
                bounds[node.id] = 1.0
        return (bounds[self.root] if bounds else 0.0), bounds

    def bounds(self, domain_min=None, domain_max=None) -> tuple[np.ndarray, np.ndarray]:
        """Per-node conservative AABBs; returns the root bound.  Falls back to
        the provided domain box when the computed bound is empty/unbounded."""
        boxes: list[tuple[np.ndarray, np.ndarray] | None] = [None] * len(self.nodes)
        big = 1.0e9
        for node in self.nodes:
            b = None
            op = node.op
            P = node.params
            if node.kind == "primitive":
                if op == "plane":
                    n = np.asarray(P["n"], dtype=np.float64)
                    off = float(P["offset"])
                    # half-space n.p <= offset: sample a large box cut by the plane
                    b = (np.array([-big, -big, -big]), np.array([big, big, big]))
                elif op == "sphere":
                    c = np.asarray(P["center"], dtype=np.float64); r = float(P["radius"])
                    b = (c - r, c + r)
                elif op == "ellipsoid":
                    c = np.asarray(P["center"], dtype=np.float64); r = np.asarray(P["radii"], dtype=np.float64)
                    b = (c - r, c + r)
                elif op in ("box", "rounded_box"):
                    c = np.asarray(P["center"], dtype=np.float64); h = np.asarray(P["half_extents"], dtype=np.float64)
                    b = (c - h, c + h)
                elif op == "capsule":
                    a = np.asarray(P["a"], dtype=np.float64); bb = np.asarray(P["b"], dtype=np.float64); r = float(P["radius"])
                    b = (np.minimum(a, bb) - r, np.maximum(a, bb) + r)
                elif op == "cylinder":
                    c = np.asarray(P["center"], dtype=np.float64); ax = np.asarray(P["axis"], dtype=np.float64)
                    ax = ax / max(np.linalg.norm(ax), 1e-12)
                    r = float(P["radius"]); hh = float(P["half_height"])
                    ext = np.abs(ax) * hh + r
                    b = (c - ext, c + ext)
                elif op == "cone":
                    a = np.asarray(P["a"], dtype=np.float64); bb = np.asarray(P["b"], dtype=np.float64)
                    b = (np.minimum(a, bb) - max(float(P["ra"]), float(P["rb"])), np.maximum(a, bb) + max(float(P["ra"]), float(P["rb"])))
                elif op == "torus":
                    c = np.asarray(P["center"], dtype=np.float64); R = float(P["major_radius"]) + float(P["minor_radius"])
                    b = (c - R, c + R)
                elif op == "heightfield_patch":
                    H = np.asarray(P["heights"], dtype=np.float64)
                    cx, cz, sx, sz = float(P["center_x"]), float(P["center_z"]), float(P["size_x"]), float(P["size_z"])
                    b = (np.array([cx - sx / 2, H.min(), cz - sz / 2]), np.array([cx + sx / 2, H.max(), cz + sz / 2]))
                elif op in ("ridge_segment", "cliff_segment"):
                    a = np.asarray(P["a"], dtype=np.float64); bb = np.asarray(P["b"], dtype=np.float64)
                    w = float(P["half_width"]) if op == "ridge_segment" else float(P["half_thickness"])
                    if op == "ridge_segment":
                        y0, y1 = float(P["crest_y"]) - float(P["height"]), float(P["crest_y"])
                    else:
                        y0, y1 = float(P["base_y"]), float(P["top_y"])
                    b = (np.array([min(a[0], bb[0]) - w, y0, min(a[1], bb[1]) - w]),
                         np.array([max(a[0], bb[0]) + w, y1, max(a[1], bb[1]) + w]))
                elif op in ("valley_segment", "channel_segment"):
                    a = np.asarray(P["a"], dtype=np.float64); bb = np.asarray(P["b"], dtype=np.float64)
                    w = float(P["half_width"]); rim = float(P["rim_y"]); depth = float(P["depth"])
                    # cut volume is open above the floor; bound it above by rim_y + depth
                    b = (np.array([min(a[0], bb[0]) - w, rim - depth, min(a[1], bb[1]) - w]),
                         np.array([max(a[0], bb[0]) + w, rim + 1.0, max(a[1], bb[1]) + w]))
            elif node.kind == "operator":
                cb = [boxes[i] for i in node.inputs]
                if op in ("union", "smooth_union"):
                    valid = [x for x in cb if x is not None]
                    if valid:
                        b = (np.min([x[0] for x in valid], axis=0), np.max([x[1] for x in valid], axis=0))
                elif op in ("intersection", "smooth_intersection"):
                    if all(x is not None for x in cb) and cb:
                        b = (np.max([x[0] for x in cb], axis=0), np.min([x[1] for x in cb], axis=0))
                        if np.any(b[1] < b[0]):
                            b = (b[0], b[0])
                elif op in ("subtraction", "smooth_subtraction"):
                    b = cb[0]
                elif op == "transform":
                    if cb and cb[0] is not None:
                        mn, mx = cb[0]
                        s = float(P["scale"])
                        from .operators import rotation_matrix_ops, NumpyOps
                        R = np.array(rotation_matrix_ops(P["rotation"], NumpyOps), dtype=np.float64)
                        t = np.asarray(P["t"], dtype=np.float64)
                        corners = np.array([[x, y, z] for x in (mn[0], mx[0]) for y in (mn[1], mx[1]) for z in (mn[2], mx[2])])
                        world = (corners * s) @ R.T + t
                        b = (world.min(axis=0), world.max(axis=0))
                elif op == "rotation":
                    if cb and cb[0] is not None:
                        mn, mx = cb[0]
                        from .operators import rotation_matrix_ops, NumpyOps
                        R = np.array(rotation_matrix_ops(P["rotation"], NumpyOps), dtype=np.float64)
                        corners = np.array([[x, y, z] for x in (mn[0], mx[0]) for y in (mn[1], mx[1]) for z in (mn[2], mx[2])])
                        world = corners @ R.T
                        b = (world.min(axis=0), world.max(axis=0))
                elif op == "scaling":
                    if cb and cb[0] is not None:
                        s = float(P["scale"])
                        b = (cb[0][0] * s, cb[0][1] * s)
                elif op == "bounded_deformation":
                    if cb and cb[0] is not None:
                        amp = float(P["amplitude"])
                        b = (cb[0][0] - amp, cb[0][1] + amp)
                elif op == "repeat":
                    if cb and cb[0] is not None:
                        period = np.asarray(P["period"], dtype=np.float64)
                        count = np.asarray(P["count"], dtype=np.float64)
                        ext = (count - 1) * 0.5 * period
                        b = (cb[0][0] - ext, cb[0][1] + ext)
            elif node.kind == "macro" and node.meta.get("bounds"):
                mb = node.meta["bounds"]
                b = (np.asarray(mb[0], dtype=np.float64), np.asarray(mb[1], dtype=np.float64))
            boxes[node.id] = b
        rb = boxes[self.root] if 0 <= self.root < len(boxes) else None
        if rb is None or domain_min is None or domain_max is None:
            if rb is None:
                return (np.array([-1.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0]))
            return rb
        mn = np.maximum(rb[0], np.asarray(domain_min, dtype=np.float64))
        mx = np.minimum(rb[1], np.asarray(domain_max, dtype=np.float64))
        if np.any(mx <= mn):
            return (np.asarray(domain_min, dtype=np.float64), np.asarray(domain_max, dtype=np.float64))
        return (mn, mx)

    # ---- canonical structure / hashing -----------------------------------
    def canonical_structure(self, expand_library=None) -> Any:
        """Nested structure independent of continuous parameter values."""
        memo: dict[int, Any] = {}

        def rec(nid: int) -> Any:
            # Note: nid may index nodes appended by macro expansion below.
            if nid in memo:
                return memo[nid]
            node = self.nodes[nid]
            if node.kind == "primitive":
                out = ("prim", node.op, node.feature)
            elif node.kind == "operator":
                children = [rec(i) for i in node.inputs]
                if node.op in ("union", "intersection", "smooth_union", "smooth_intersection"):
                    children = sorted(children, key=lambda c: json.dumps(c, sort_keys=True))
                out = ("op", node.op, tuple(children), node.feature)
            elif node.kind == "macro":
                name = node.params.get("name") or node.op.split(":", 1)[-1]
                if expand_library is not None and name in expand_library.items:
                    mapped = [id_map.get(i, -1) for i in node.inputs]
                    body, root_new = expand_library.items[name].instantiate(mapped, node.params.get("args", {}), base_id=len(self.nodes))
                    expanded = SdfGraph(self.nodes + body, root=root_new)
                    out = ("macro_expanded", name, json.dumps(expanded.canonical_structure()))
                else:
                    out = ("macro", name, tuple(rec(i) for i in node.inputs), node.feature)
            else:
                out = ("input", node.meta.get("index"))
            memo[nid] = out
            return out

        return rec(self.root)

    def structure_hash(self, expand_library=None) -> str:
        blob = json.dumps(self.canonical_structure(expand_library), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    def subtree_keys(self) -> list[str]:
        """Canonical key (op structure only) of every node's subtree."""
        keys: list[str] = []

        def rec(nid: int) -> str:
            node = self.nodes[nid]
            if node.kind == "primitive":
                out = f"{node.op}"
            elif node.kind == "operator":
                ch = [rec(i) for i in node.inputs]
                if node.op in ("union", "intersection", "smooth_union", "smooth_intersection"):
                    ch = sorted(ch)
                out = f"{node.op}({','.join(ch)})"
            elif node.kind == "macro":
                name = node.params.get("name") or node.op.split(":", 1)[-1]
                out = f"macro[{name}]"
            else:
                out = "input"
            while len(keys) <= nid:
                keys.append("")
            keys[nid] = out
            return out

        if self.nodes:
            rec(self.root)
        return keys

    # ---- macro expansion -------------------------------------------------
    def expand_macros(self, library, _depth: int = 0) -> "SdfGraph":
        """Return an equivalent macro-free graph (template instantiation)."""
        if _depth > 16:
            raise ValueError("macro expansion too deep")
        if not any(n.kind == "macro" for n in self.nodes):
            return self.copy()
        new_nodes: list[GraphNode] = []
        id_map: dict[int, int] = {}
        for node in self.nodes:
            mapped_inputs = [id_map[i] for i in node.inputs]
            if node.kind != "macro":
                nn = GraphNode(id=len(new_nodes), kind=node.kind, op=node.op, inputs=mapped_inputs,
                               params=copy.deepcopy(node.params), feature=node.feature,
                               meta=copy.deepcopy(node.meta))
                new_nodes.append(nn)
                id_map[node.id] = nn.id
            else:
                name = node.params.get("name") or node.op.split(":", 1)[-1]
                if name not in library.items:
                    raise KeyError(f"unknown macro '{name}'")
                md = library.items[name]
                args = node.params.get("args", {})
                body, root_new = md.instantiate(mapped_inputs, args, base_id=len(new_nodes))
                new_nodes.extend(body)
                id_map[node.id] = root_new
        g = SdfGraph(new_nodes, root=id_map[self.root], metadata=copy.deepcopy(self.metadata))
        return g.expand_macros(library, _depth + 1)

    def macro_names(self) -> list[str]:
        return sorted({(n.params.get("name") or n.op.split(":", 1)[-1]) for n in self.nodes if n.kind == "macro"})

    def prune_unreachable(self) -> "SdfGraph":
        """Return a copy containing only nodes reachable from the root,
        reindexed in topological order."""
        reachable = set()
        stack = [self.root]
        while stack:
            nid = stack.pop()
            if nid in reachable or nid < 0 or nid >= len(self.nodes):
                continue
            reachable.add(nid)
            stack.extend(self.nodes[nid].inputs)
        new_nodes: list[GraphNode] = []
        remap: dict[int, int] = {}
        for node in self.nodes:
            if node.id not in reachable:
                continue
            nn = GraphNode(id=len(new_nodes), kind=node.kind, op=node.op,
                           inputs=[remap[i] for i in node.inputs],
                           params=copy.deepcopy(node.params), feature=node.feature,
                           meta=copy.deepcopy(node.meta))
            new_nodes.append(nn)
            remap[node.id] = nn.id
        return SdfGraph(new_nodes, root=remap[self.root], version=self.version,
                        metadata=copy.deepcopy(self.metadata))

    # ---- serialization ---------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "tsl_sdf_graph", "version": self.version,
            "root": int(self.root),
            "nodes": [n.to_dict() for n in self.nodes],
            "metadata": _jsonable(self.metadata),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SdfGraph":
        nodes = [GraphNode.from_dict(n) for n in d.get("nodes", [])]
        return cls(nodes, root=int(d.get("root", len(nodes) - 1)), version=int(d.get("version", GRAPH_FORMAT_VERSION)),
                   metadata=copy.deepcopy(d.get("metadata", {})))

    def to_json(self, indent: int = 1) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json() + "\n", encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "SdfGraph":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def summary_text(self) -> str:
        lines = [f"SdfGraph nodes={len(self.nodes)} root={self.root} structure={self.structure_hash()}"]
        for n in self.nodes:
            marker = "*" if n.id == self.root else " "
            inp = f" <- {n.inputs}" if n.inputs else ""
            prm = ", ".join(f"{k}={_fmt(v)}" for k, v in n.params.items())
            lab = f" [{n.feature}]" if n.feature else ""
            lines.append(f" {marker} #{n.id} {n.kind}:{n.op}{inp}{lab} ({prm})")
        return "\n".join(lines)


def _fmt(v: Any) -> str:
    if isinstance(v, (list, tuple)):
        if len(v) > 6:
            return f"[{len(v)} values]"
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.4g}"
    return str(v)
