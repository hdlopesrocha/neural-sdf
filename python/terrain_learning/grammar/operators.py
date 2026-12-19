"""Symbolic SDF primitives and composition operators with parameter metadata.

Every primitive and operator is implemented once against an arithmetic adapter
so the same formulas run on NumPy arrays (serialisation/runtime agreement,
evaluation) and on autodiff Tensors (gradient-based parameter fitting).  All
fields use the project sign convention: negative inside, zero on surface,
positive outside.  Approximate terrain primitives are flagged ``exact=False``
in their specification and documented below.

Primitives
----------
plane(n, offset)                n . p - offset                     exact (half-space; unit n)
sphere(center, radius)          |p - c| - r                        exact
ellipsoid(center, radii)        (|(p-c)/r| - 1) * min(r)           conservative (exact for spheres)
box(center, half_extents)       IQ box SDF                         exact
rounded_box(center, half_extents, round)                           exact
capsule(a, b, radius)           distance to segment - r            exact
cylinder(center, axis, radius, half_height)  IQ capped cylinder    exact
cone(a, b, ra, rb)              tapered capsule approximation      approximate (bound 1+|ra-rb|/|b-a|)
torus(center, axis, R, r)       exact torus                        exact
heightfield_patch(center, size, heights[nu,nv])  slope-scaled bilinear patch   approximate
ridge_segment(a, b, crest_y, half_width, height)  slope-scaled triangular ridge approximate
valley_segment(a, b, rim_y, half_width, depth)    V-shaped cut volume (use in subtraction) approximate
channel_segment(a, b, rim_y, half_width, depth, flat_half_width)  flat-bottom cut volume approximate
cliff_segment(a, b, base_y, top_y, half_thickness)  vertical wall strip exact-ish (max of exact fields)

Operators
---------
union, intersection, subtraction                      hard CSG (L = max(L_a, L_b))
smooth_union, smooth_intersection, smooth_subtraction  quadratic smooth CSG, radius k (L <= max)
transform(t, rotation_vector, scale)                 rigid + uniform scale (L unchanged)
rotation(rotation_vector)                            pure rotation (L unchanged)
scaling(scale)                                       uniform scale (L unchanged)
bounded_deformation(amp, direction, freq, phase)     p' = p + dir*amp*sin(2*pi*(freq.p)+phase) (L *= 1 + 2*pi*amp*|freq|)
repeat(period, count)                                finite lattice min over count_x*count_y*count_z copies (L unchanged)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


class NumpyOps:
    name = "numpy"

    @staticmethod
    def c(v):
        return np.asarray(v, dtype=np.float64)

    @staticmethod
    def sqrt(a):
        return np.sqrt(a)

    @staticmethod
    def abs(a):
        return np.abs(a)

    @staticmethod
    def minimum(a, b):
        return np.minimum(a, b)

    @staticmethod
    def maximum(a, b):
        return np.maximum(a, b)

    @staticmethod
    def sin(a):
        return np.sin(a)

    @staticmethod
    def cos(a):
        return np.cos(a)

    @staticmethod
    def tanh(a):
        return np.tanh(a)

    @staticmethod
    def clip(a, lo, hi):
        return np.clip(a, lo, hi)

    @staticmethod
    def matvec(W, v):
        return W @ v

    @staticmethod
    def stack_cols(cols):
        return np.stack(cols, axis=1)


class TensorOps:
    name = "tensor"

    def __init__(self, T):
        self.T = T

    def c(self, v):
        return self.T.tensor(np.asarray(v, dtype=np.float64), requires_grad=False)

    def sqrt(self, a):
        return self.T.sqrt(a)

    def abs(self, a):
        return self.T.abs_(a)

    def minimum(self, a, b):
        return self.T.minimum(a, b)

    def maximum(self, a, b):
        return self.T.maximum(a, b)

    def sin(self, a):
        return self.T.sin(a)

    def cos(self, a):
        return self.T.cos(a)

    def tanh(self, a):
        return self.T.tanh(a)

    def clip(self, a, lo, hi):
        # minimum/maximum accept scalars and Tensors alike (bound may depend on a parameter)
        return self.T.minimum(self.T.maximum(a, lo), hi)

    def matvec(self, W, v):
        # W: (N, K) constant matrix, v: (K,) tensor -> (N,)
        K = v.shape[0]
        return self.T.matmul(self.c(W), v.reshape((K, 1))).reshape((-1,))

    def stack_cols(self, cols):
        return self.T.stack(cols, axis=1)


def _vec3(v) -> tuple[Any, Any, Any]:
    return v[0], v[1], v[2]


def _rotation_matrix(rotvec) -> np.ndarray:
    """Rodrigues rotation from an axis-angle vector (angle = |rotvec|)."""
    r = np.asarray(rotvec, dtype=np.float64)
    angle = float(np.linalg.norm(r))
    if angle < 1e-12:
        return np.eye(3)
    k = r / angle
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * (K @ K)


def _segment_dist2(px, pz, az, bz, ax, bx, ops):
    """Distance in the (x, z) plane from (px, pz) to segment a-b."""
    dx = bx - ax
    dz = bz - az
    denom = dx * dx + dz * dz
    denom_safe = denom + 1e-12
    t = ops.clip(((px - ax) * dx + (pz - az) * dz) / denom_safe, 0.0, 1.0)
    cx = ax + t * dx
    cz = az + t * dz
    return ops.sqrt((px - cx) ** 2 + (pz - cz) ** 2)


# ---------------------------------------------------------------------------
# Parameter specifications (typed parameters with ranges and meaning)
# ---------------------------------------------------------------------------

M = 1.0e6  # generous upper bound for coordinates in local metres

PRIMITIVE_SPECS: dict[str, dict[str, Any]] = {
    "plane": {
        "exact": True, "cost": 1.0,
        "doc": "Half-space n.p - offset (unit n; negative below the plane).",
        "params": {
            "n": {"kind": "vec3", "default": [0, 1, 0], "min": -1, "max": 1, "unit": "unitless", "doc": "plane normal (outward, unit length)"},
            "offset": {"kind": "scalar", "default": 0.0, "min": -M, "max": M, "unit": "m", "doc": "signed offset along n"},
        },
    },
    "sphere": {
        "exact": True, "cost": 1.0,
        "doc": "Sphere |p - center| - radius.",
        "params": {
            "center": {"kind": "vec3", "default": [0, 0, 0], "min": -M, "max": M, "unit": "m"},
            "radius": {"kind": "scalar", "default": 10.0, "min": 1e-3, "max": M, "unit": "m"},
        },
    },
    "ellipsoid": {
        "exact": False, "cost": 1.0,
        "doc": "Conservative ellipsoid SDF (|(p-c)/r| - 1) * min(r); exact for spheres, lower bound otherwise.",
        "params": {
            "center": {"kind": "vec3", "default": [0, 0, 0], "min": -M, "max": M, "unit": "m"},
            "radii": {"kind": "vec3", "default": [10, 10, 10], "min": 1e-3, "max": M, "unit": "m"},
        },
    },
    "box": {
        "exact": True, "cost": 1.0,
        "doc": "Axis-aligned box in the primitive's own coordinates.",
        "params": {
            "center": {"kind": "vec3", "default": [0, 0, 0], "min": -M, "max": M, "unit": "m"},
            "half_extents": {"kind": "vec3", "default": [10, 10, 10], "min": 1e-3, "max": M, "unit": "m"},
        },
    },
    "rounded_box": {
        "exact": True, "cost": 1.0,
        "doc": "Box with rounded edges of radius round.",
        "params": {
            "center": {"kind": "vec3", "default": [0, 0, 0], "min": -M, "max": M, "unit": "m"},
            "half_extents": {"kind": "vec3", "default": [10, 10, 10], "min": 1e-3, "max": M, "unit": "m"},
            "round": {"kind": "scalar", "default": 1.0, "min": 0.0, "max": M, "unit": "m"},
        },
    },
    "capsule": {
        "exact": True, "cost": 1.0,
        "doc": "Capsule around segment a-b with radius.",
        "params": {
            "a": {"kind": "vec3", "default": [0, 0, 0], "min": -M, "max": M, "unit": "m"},
            "b": {"kind": "vec3", "default": [0, 10, 0], "min": -M, "max": M, "unit": "m"},
            "radius": {"kind": "scalar", "default": 1.0, "min": 1e-3, "max": M, "unit": "m"},
        },
    },
    "cylinder": {
        "exact": True, "cost": 1.0,
        "doc": "Capped cylinder around center along unit axis.",
        "params": {
            "center": {"kind": "vec3", "default": [0, 0, 0], "min": -M, "max": M, "unit": "m"},
            "axis": {"kind": "vec3", "default": [0, 1, 0], "min": -1, "max": 1, "unit": "unitless"},
            "radius": {"kind": "scalar", "default": 1.0, "min": 1e-3, "max": M, "unit": "m"},
            "half_height": {"kind": "scalar", "default": 1.0, "min": 1e-3, "max": M, "unit": "m"},
        },
    },
    "cone": {
        "exact": False, "cost": 1.0,
        "doc": "Tapered capsule approximation (radius ra at a, rb at b).",
        "params": {
            "a": {"kind": "vec3", "default": [0, 0, 0], "min": -M, "max": M, "unit": "m"},
            "b": {"kind": "vec3", "default": [0, 10, 0], "min": -M, "max": M, "unit": "m"},
            "ra": {"kind": "scalar", "default": 1.0, "min": 1e-3, "max": M, "unit": "m"},
            "rb": {"kind": "scalar", "default": 0.5, "min": 1e-3, "max": M, "unit": "m"},
        },
    },
    "torus": {
        "exact": True, "cost": 1.0,
        "doc": "Torus around center with unit axis, major radius R, minor radius r.",
        "params": {
            "center": {"kind": "vec3", "default": [0, 0, 0], "min": -M, "max": M, "unit": "m"},
            "axis": {"kind": "vec3", "default": [0, 1, 0], "min": -1, "max": 1, "unit": "unitless"},
            "major_radius": {"kind": "scalar", "default": 5.0, "min": 1e-3, "max": M, "unit": "m"},
            "minor_radius": {"kind": "scalar", "default": 1.0, "min": 1e-3, "max": M, "unit": "m"},
        },
    },
    "heightfield_patch": {
        "exact": False, "cost": 2.0,
        "doc": "Bilinear heightfield patch (nu x nv control heights over a local rectangle) with slope-scaled approximate SDF.",
        "params": {
            "center_x": {"kind": "scalar", "default": 0.0, "min": -M, "max": M, "unit": "m"},
            "center_z": {"kind": "scalar", "default": 0.0, "min": -M, "max": M, "unit": "m"},
            "size_x": {"kind": "scalar", "default": 1000.0, "min": 1.0, "max": M, "unit": "m"},
            "size_z": {"kind": "scalar", "default": 1000.0, "min": 1.0, "max": M, "unit": "m"},
            "heights": {"kind": "matrix", "default": [[0.0, 0.0], [0.0, 0.0]], "min": -M, "max": M, "unit": "m"},
        },
    },
    "ridge_segment": {
        "exact": False, "cost": 2.0,
        "doc": "Triangular ridge along horizontal segment a-b with crest elevation crest_y, half width and height (slope-scaled approximate SDF).",
        "params": {
            "a": {"kind": "vec2", "default": [0, 0], "min": -M, "max": M, "unit": "m"},
            "b": {"kind": "vec2", "default": [1000, 0], "min": -M, "max": M, "unit": "m"},
            "crest_y": {"kind": "scalar", "default": 500.0, "min": -M, "max": M, "unit": "m"},
            "half_width": {"kind": "scalar", "default": 500.0, "min": 1.0, "max": M, "unit": "m"},
            "height": {"kind": "scalar", "default": 300.0, "min": 0.0, "max": M, "unit": "m"},
        },
    },
    "valley_segment": {
        "exact": False, "cost": 2.0,
        "doc": "V-shaped valley CUT volume along segment a-b (negative inside the cut; use in subtraction).",
        "params": {
            "a": {"kind": "vec2", "default": [0, 0], "min": -M, "max": M, "unit": "m"},
            "b": {"kind": "vec2", "default": [1000, 0], "min": -M, "max": M, "unit": "m"},
            "rim_y": {"kind": "scalar", "default": 600.0, "min": -M, "max": M, "unit": "m"},
            "half_width": {"kind": "scalar", "default": 300.0, "min": 1.0, "max": M, "unit": "m"},
            "depth": {"kind": "scalar", "default": 200.0, "min": 0.0, "max": M, "unit": "m"},
        },
    },
    "channel_segment": {
        "exact": False, "cost": 2.5,
        "doc": "Flat-bottomed channel CUT volume along segment a-b (negative inside; use in subtraction).",
        "params": {
            "a": {"kind": "vec2", "default": [0, 0], "min": -M, "max": M, "unit": "m"},
            "b": {"kind": "vec2", "default": [1000, 0], "min": -M, "max": M, "unit": "m"},
            "rim_y": {"kind": "scalar", "default": 600.0, "min": -M, "max": M, "unit": "m"},
            "half_width": {"kind": "scalar", "default": 200.0, "min": 1.0, "max": M, "unit": "m"},
            "depth": {"kind": "scalar", "default": 80.0, "min": 0.0, "max": M, "unit": "m"},
            "flat_half_width": {"kind": "scalar", "default": 50.0, "min": 0.0, "max": M, "unit": "m"},
        },
    },
    "cliff_segment": {
        "exact": True, "cost": 1.5,
        "doc": "Vertical wall strip along horizontal segment a-b between base_y and top_y with half thickness.",
        "params": {
            "a": {"kind": "vec2", "default": [0, 0], "min": -M, "max": M, "unit": "m"},
            "b": {"kind": "vec2", "default": [500, 0], "min": -M, "max": M, "unit": "m"},
            "base_y": {"kind": "scalar", "default": 0.0, "min": -M, "max": M, "unit": "m"},
            "top_y": {"kind": "scalar", "default": 300.0, "min": -M, "max": M, "unit": "m"},
            "half_thickness": {"kind": "scalar", "default": 20.0, "min": 0.1, "max": M, "unit": "m"},
        },
    },
}

OPERATOR_SPECS: dict[str, dict[str, Any]] = {
    "union": {"arity": 2, "cost": 1.0, "doc": "Hard union min(a, b).", "params": {}},
    "intersection": {"arity": 2, "cost": 1.0, "doc": "Hard intersection max(a, b).", "params": {}},
    "subtraction": {"arity": 2, "cost": 1.0, "doc": "Hard subtraction max(a, -b); b is the cut.", "params": {}},
    "smooth_union": {"arity": 2, "cost": 2.0, "doc": "Quadratic polynomial smooth union with radius k.", "params": {"k": {"kind": "scalar", "default": 10.0, "min": 1e-4, "max": 1e5, "unit": "m"}}},
    "smooth_intersection": {"arity": 2, "cost": 2.0, "doc": "Smooth intersection -smin(-a, -b, k).", "params": {"k": {"kind": "scalar", "default": 10.0, "min": 1e-4, "max": 1e5, "unit": "m"}}},
    "smooth_subtraction": {"arity": 2, "cost": 2.0, "doc": "Smooth subtraction -smin(-a, b, k).", "params": {"k": {"kind": "scalar", "default": 10.0, "min": 1e-4, "max": 1e5, "unit": "m"}}},
    "transform": {"arity": 1, "cost": 1.5, "doc": "p_local = R^T (p - t) / s; d = s * child(p_local).", "params": {
        "t": {"kind": "vec3", "default": [0, 0, 0], "min": -M, "max": M, "unit": "m"},
        "rotation": {"kind": "vec3", "default": [0, 0, 0], "min": -6.5, "max": 6.5, "unit": "rad (axis-angle)"},
        "scale": {"kind": "scalar", "default": 1.0, "min": 1e-3, "max": 1e3, "unit": "unitless"},
    }},
    "rotation": {"arity": 1, "cost": 1.0, "doc": "Apply rotation about the origin (axis-angle vector); distances unchanged.", "params": {
        "rotation": {"kind": "vec3", "default": [0, 0, 0], "min": -6.5, "max": 6.5, "unit": "rad (axis-angle)"},
    }},
    "scaling": {"arity": 1, "cost": 1.0, "doc": "Uniform scaling about the origin: d(p) = s * child(p / s).", "params": {
        "scale": {"kind": "scalar", "default": 1.0, "min": 1e-3, "max": 1e3, "unit": "unitless"},
    }},
    "bounded_deformation": {"arity": 1, "cost": 2.0, "doc": "p' = p + dir * amp * sin(2*pi*(freq . p) + phase); amplitude bounded by amp.", "params": {
        "amplitude": {"kind": "scalar", "default": 5.0, "min": 0.0, "max": 1e4, "unit": "m"},
        "direction": {"kind": "vec3", "default": [0, 1, 0], "min": -1, "max": 1, "unit": "unitless"},
        "frequency": {"kind": "vec3", "default": [0, 0, 0.001], "min": -1, "max": 1, "unit": "1/m"},
        "phase": {"kind": "scalar", "default": 0.0, "min": -1e6, "max": 1e6, "unit": "rad"},
    }},
    "repeat": {"arity": 1, "cost": 1.0, "doc": "Finite lattice repetition: min over count_x*count_y*count_z translated copies centred on the origin.", "params": {
        "period": {"kind": "vec3", "default": [100, 0, 100], "min": 0.0, "max": M, "unit": "m"},
        "count": {"kind": "vec3", "default": [1, 1, 1], "min": 1, "max": 8, "unit": "instances"},
    }},
}

ALL_SPECS = {**PRIMITIVE_SPECS, **OPERATOR_SPECS}


def default_params(op: str) -> dict[str, Any]:
    spec = ALL_SPECS[op]
    out: dict[str, Any] = {}
    for name, ps in spec.get("params", {}).items():
        d = ps["default"]
        if isinstance(d, list):
            out[name] = [list(row) if isinstance(row, list) else float(row) for row in d] if ps["kind"] == "matrix" else [float(x) for x in d]
        else:
            out[name] = float(d)
    return out


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def _unit_axis(axis, ops):
    ax, ay, az = _vec3(axis)
    norm = ops.sqrt(ax * ax + ay * ay + az * az) + 1e-12
    return ax / norm, ay / norm, az / norm


def eval_primitive(op: str, P: dict[str, Any], px, py, pz, ops) -> Any:
    if op == "plane":
        nx, ny, nz = _vec3(P["n"])
        return nx * px + ny * py + nz * pz - P["offset"]
    if op == "sphere":
        cx, cy, cz = _vec3(P["center"])
        r = P["radius"]
        return ops.sqrt((px - cx) ** 2 + (py - cy) ** 2 + (pz - cz) ** 2) - r
    if op == "ellipsoid":
        cx, cy, cz = _vec3(P["center"])
        rx, ry, rz = _vec3(P["radii"])
        ux = (px - cx) / rx
        uy = (py - cy) / ry
        uz = (pz - cz) / rz
        rmin = ops.minimum(ops.minimum(rx, ry), rz)
        return (ops.sqrt(ux * ux + uy * uy + uz * uz) - 1.0) * rmin
    if op == "box":
        cx, cy, cz = _vec3(P["center"])
        hx, hy, hz = _vec3(P["half_extents"])
        qx = ops.abs(px - cx) - hx
        qy = ops.abs(py - cy) - hy
        qz = ops.abs(pz - cz) - hz
        outside = ops.sqrt(ops.maximum(qx, 0.0) ** 2 + ops.maximum(qy, 0.0) ** 2 + ops.maximum(qz, 0.0) ** 2)
        inside = ops.minimum(ops.maximum(ops.maximum(qx, qy), qz), 0.0)
        return outside + inside
    if op == "rounded_box":
        cx, cy, cz = _vec3(P["center"])
        hx, hy, hz = _vec3(P["half_extents"])
        r = P["round"]
        qx = ops.abs(px - cx) - (hx - r)
        qy = ops.abs(py - cy) - (hy - r)
        qz = ops.abs(pz - cz) - (hz - r)
        outside = ops.sqrt(ops.maximum(qx, 0.0) ** 2 + ops.maximum(qy, 0.0) ** 2 + ops.maximum(qz, 0.0) ** 2)
        inside = ops.minimum(ops.maximum(ops.maximum(qx, qy), qz), 0.0)
        return outside + inside - r
    if op == "capsule":
        ax, ay, az = _vec3(P["a"])
        bx, by, bz = _vec3(P["b"])
        dx, dy, dz = bx - ax, by - ay, bz - az
        denom = dx * dx + dy * dy + dz * dz + 1e-12
        t = ops.clip(((px - ax) * dx + (py - ay) * dy + (pz - az) * dz) / denom, 0.0, 1.0)
        qx = px - (ax + t * dx)
        qy = py - (ay + t * dy)
        qz = pz - (az + t * dz)
        return ops.sqrt(qx * qx + qy * qy + qz * qz) - P["radius"]
    if op == "cylinder":
        cx, cy, cz = _vec3(P["center"])
        ux, uy, uz = _unit_axis(P["axis"], ops)
        qx, qy, qz = px - cx, py - cy, pz - cz
        axial = qx * ux + qy * uy + qz * uz
        rx = qx - axial * ux
        ry = qy - axial * uy
        rz = qz - axial * uz
        radial = ops.sqrt(rx * rx + ry * ry + rz * rz)
        d_rad = radial - P["radius"]
        d_ax = ops.abs(axial) - P["half_height"]
        outside = ops.sqrt(ops.maximum(d_rad, 0.0) ** 2 + ops.maximum(d_ax, 0.0) ** 2)
        inside = ops.minimum(ops.maximum(d_rad, d_ax), 0.0)
        return outside + inside
    if op == "cone":
        ax, ay, az = _vec3(P["a"])
        bx, by, bz = _vec3(P["b"])
        dx, dy, dz = bx - ax, by - ay, bz - az
        denom = dx * dx + dy * dy + dz * dz + 1e-12
        t = ops.clip(((px - ax) * dx + (py - ay) * dy + (pz - az) * dz) / denom, 0.0, 1.0)
        qx = px - (ax + t * dx)
        qy = py - (ay + t * dy)
        qz = pz - (az + t * dz)
        r = P["ra"] + (P["rb"] - P["ra"]) * t
        return ops.sqrt(qx * qx + qy * qy + qz * qz) - r
    if op == "torus":
        cx, cy, cz = _vec3(P["center"])
        ux, uy, uz = _unit_axis(P["axis"], ops)
        qx, qy, qz = px - cx, py - cy, pz - cz
        axial = qx * ux + qy * uy + qz * uz
        rx = qx - axial * ux
        ry = qy - axial * uy
        rz = qz - axial * uz
        radial = ops.sqrt(rx * rx + ry * ry + rz * rz)
        dr = radial - P["major_radius"]
        return ops.sqrt(dr * dr + axial * axial) - P["minor_radius"]
    if op in ("ridge_segment", "valley_segment", "channel_segment", "cliff_segment"):
        ax, az = P["a"][0], P["a"][1]
        bx, bz = P["b"][0], P["b"][1]
        u = _segment_dist2(px, pz, az, bz, ax, bx, ops)
        if op == "ridge_segment":
            w = P["half_width"]
            H = P["height"]
            crest = P["crest_y"]
            slope = H / (w + 1e-9)
            s = ops.sqrt(1.0 + slope * slope)
            ridge_h = crest - slope * u
            return ops.maximum((py - ridge_h) / s, u - w)
        if op == "valley_segment":
            w = P["half_width"]
            depth = P["depth"]
            rim = P["rim_y"]
            slope = depth / (w + 1e-9)
            s = ops.sqrt(1.0 + slope * slope)
            floor = rim - depth + slope * u
            return ops.maximum((floor - py) / s, u - w)
        if op == "channel_segment":
            w = P["half_width"]
            depth = P["depth"]
            rim = P["rim_y"]
            fw = ops.clip(P["flat_half_width"], 0.0, 0.99 * w)
            # t = clamp((u - fw) / (w - fw), 0, 1); floor = rim - depth + depth * smoothstep(t)
            span = w - fw + 1e-9
            t = ops.clip((u - fw) / span, 0.0, 1.0)
            floor = rim - depth + depth * (t * t * (3.0 - 2.0 * t))
            max_slope = 1.5 * depth / span
            s = ops.sqrt(1.0 + max_slope * max_slope)
            return ops.maximum((floor - py) / s, u - w)
        # cliff_segment
        t = P["half_thickness"]
        return ops.maximum(ops.maximum(u - t, py - P["top_y"]), P["base_y"] - py)
    if op == "heightfield_patch":
        return _eval_heightfield_patch(P, px, py, pz, ops)
    raise ValueError(f"unknown primitive op: {op}")


def _patch_weights(coords: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear interpolation index weights and derivative weights on a 1D
    grid of n control points: returns W (N, n) and dW/dt (N, n) (per unit t)."""
    N = coords.shape[0]
    t = np.clip(coords, 0.0, 1.0) * (n - 1)
    i0 = np.floor(t).astype(np.int64)
    i0 = np.clip(i0, 0, n - 2) if n > 1 else np.zeros(N, dtype=np.int64)
    f = t - i0
    W = np.zeros((N, n), dtype=np.float64)
    dW = np.zeros((N, n), dtype=np.float64)
    rows = np.arange(N)
    W[rows, i0] += 1.0 - f
    W[rows, i0 + 1] += f
    dW[rows, i0] += -1.0
    dW[rows, i0 + 1] += 1.0
    return W, (dW * (n - 1) if n > 1 else dW)


def _eval_heightfield_patch(P, px, py, pz, ops) -> Any:
    px_np = px.data if ops.name == "tensor" else np.asarray(px, dtype=np.float64)
    pz_np = pz.data if ops.name == "tensor" else np.asarray(pz, dtype=np.float64)
    H_val = P["heights"]
    H_flat_tensor = None
    if ops.name == "numpy":
        H_np = np.asarray(H_val, dtype=np.float64)
        nu, nv = H_np.shape
        H_flat = H_np.reshape(-1)
    else:
        if hasattr(H_val, "data"):
            nu, nv = P["_shape"]
            H_flat_tensor = H_val.reshape((nu * nv,))
            H_flat = None
        else:
            H_np = np.asarray(H_val, dtype=np.float64)
            nu, nv = H_np.shape
            H_flat = H_np.reshape(-1)
    cx, cz, sx, sz = P["center_x"], P["center_z"], P["size_x"], P["size_z"]
    if ops.name == "numpy":
        cx_d, cz_d, sx_d, sz_d = float(cx), float(cz), float(sx), float(sz)
    else:
        cx_d = float(cx.data) if hasattr(cx, "data") else float(cx)
        cz_d = float(cz.data) if hasattr(cz, "data") else float(cz)
        sx_d = float(sx.data) if hasattr(sx, "data") else float(sx)
        sz_d = float(sz.data) if hasattr(sz, "data") else float(sz)
    tx = (px_np - (cx_d - 0.5 * sx_d)) / sx_d
    tz = (pz_np - (cz_d - 0.5 * sz_d)) / sz_d
    Wu, dWu = _patch_weights(tx, nu)
    Wv, dWv = _patch_weights(tz, nv)
    W = (Wu[:, :, None] * Wv[:, None, :]).reshape(-1, nu * nv)
    dWdx = (dWu[:, :, None] * Wv[:, None, :]).reshape(-1, nu * nv) / sx_d
    dWdz = (Wu[:, :, None] * dWv[:, None, :]).reshape(-1, nu * nv) / sz_d
    if H_flat_tensor is not None:
        h = ops.matvec(W, H_flat_tensor)
        dhdx = ops.matvec(dWdx, H_flat_tensor)
        dhdz = ops.matvec(dWdz, H_flat_tensor)
    else:
        h = W @ H_flat
        dhdx = dWdx @ H_flat
        dhdz = dWdz @ H_flat
    s = ops.sqrt(1.0 + dhdx * dhdx + dhdz * dhdz)
    return (py - h) / s


def _smin(a, b, k, ops):
    kk = k + 1e-12
    h = ops.clip(0.5 + 0.5 * (b - a) / kk, 0.0, 1.0)
    return b + (a - b) * h - kk * h * (1.0 - h)


def rotation_matrix_ops(rotvec, ops):
    """Rodrigues rotation matrix from an axis-angle vector, over an arithmetic
    adapter (works for float/numpy lists and for Tensors, so rotations can be
    optimised by gradient descent).  Returns a 3x3 list of rows."""
    rx, ry, rz = rotvec[0], rotvec[1], rotvec[2]
    theta2 = rx * rx + ry * ry + rz * rz + 1e-12
    theta = ops.sqrt(theta2)
    sin_t = ops.sin(theta)
    cos_t = ops.cos(theta)
    # k = r / theta; for tiny angles sin(t)/t -> 1 and (1-cos)/t^2 -> 0.5
    a = sin_t / theta
    b = (1.0 - cos_t) / theta2
    # K = [[0,-kz,ky],[kz,0,-kx],[-ky,kx,0]]; R = I + a*K + b*K^2 with k = r/theta,
    # i.e. absorbing 1/theta into a and b: use r directly:
    # R = I + a*[r]_x + b*[r]_x^2
    R00 = 1.0 - b * (ry * ry + rz * rz)
    R01 = -a * rz + b * rx * ry
    R02 = a * ry + b * rx * rz
    R10 = a * rz + b * rx * ry
    R11 = 1.0 - b * (rx * rx + rz * rz)
    R12 = -a * rx + b * ry * rz
    R20 = -a * ry + b * rx * rz
    R21 = a * rx + b * ry * rz
    R22 = 1.0 - b * (rx * rx + ry * ry)
    return [[R00, R01, R02], [R10, R11, R12], [R20, R21, R22]]


def make_operator_fn(op: str, P: dict[str, Any], child_fns: list, ops):
    """Return a callable f(px, py, pz) evaluating the operator node.

    Child callables accept arbitrary coordinate arrays/Tensors, which lets
    nested transforms, rotations, deformations and finite repetitions apply
    domain maps before evaluating their child expression.
    """
    if op == "union":
        fa, fb = child_fns
        return lambda px, py, pz: ops.minimum(fa(px, py, pz), fb(px, py, pz))
    if op == "intersection":
        fa, fb = child_fns
        return lambda px, py, pz: ops.maximum(fa(px, py, pz), fb(px, py, pz))
    if op == "subtraction":
        fa, fb = child_fns
        return lambda px, py, pz: ops.maximum(fa(px, py, pz), -fb(px, py, pz))
    if op == "smooth_union":
        fa, fb = child_fns
        k = P["k"]
        return lambda px, py, pz: _smin(fa(px, py, pz), fb(px, py, pz), k, ops)
    if op == "smooth_intersection":
        fa, fb = child_fns
        k = P["k"]
        return lambda px, py, pz: -_smin(-fa(px, py, pz), -fb(px, py, pz), k, ops)
    if op == "smooth_subtraction":
        fa, fb = child_fns
        k = P["k"]
        return lambda px, py, pz: -_smin(-fa(px, py, pz), fb(px, py, pz), k, ops)
    if op == "transform":
        fn = child_fns[0]
        rot = P["rotation"]
        t = P["t"]
        s = P["scale"]

        def f(px, py, pz):
            R = rotation_matrix_ops(rot, ops)
            dx = px - t[0]
            dy = py - t[1]
            dz = pz - t[2]
            # local = R^T (p - t) / s
            lx = (R[0][0] * dx + R[1][0] * dy + R[2][0] * dz) / s
            ly = (R[0][1] * dx + R[1][1] * dy + R[2][1] * dz) / s
            lz = (R[0][2] * dx + R[1][2] * dy + R[2][2] * dz) / s
            return s * fn(lx, ly, lz)

        return f
    if op == "rotation":
        fn = child_fns[0]
        rot = P["rotation"]

        def f(px, py, pz):
            R = rotation_matrix_ops(rot, ops)
            lx = R[0][0] * px + R[1][0] * py + R[2][0] * pz
            ly = R[0][1] * px + R[1][1] * py + R[2][1] * pz
            lz = R[0][2] * px + R[1][2] * py + R[2][2] * pz
            return fn(lx, ly, lz)

        return f
    if op == "scaling":
        fn = child_fns[0]
        s = P["scale"]
        return lambda px, py, pz: s * fn(px / s, py / s, pz / s)
    if op == "bounded_deformation":
        fn = child_fns[0]
        amp = P["amplitude"]
        d = P["direction"]
        fr = P["frequency"]
        phase = P["phase"]

        def f(px, py, pz):
            w = ops.sin(2.0 * math.pi * (fr[0] * px + fr[1] * py + fr[2] * pz) + phase) * amp
            return fn(px + d[0] * w, py + d[1] * w, pz + d[2] * w)

        return f
    if op == "repeat":
        fn = child_fns[0]
        period = P["period"]
        count = P["count"]
        cx, cy, cz = int(round(count[0])), int(round(count[1])), int(round(count[2]))

        def f(px, py, pz):
            result = None
            for i in range(cx):
                ox = (i - (cx - 1) * 0.5) * period[0]
                for j in range(cy):
                    oy = (j - (cy - 1) * 0.5) * period[1]
                    for k in range(cz):
                        oz = (k - (cz - 1) * 0.5) * period[2]
                        v = fn(px - ox, py - oy, pz - oz)
                        result = v if result is None else ops.minimum(result, v)
            return result

        return f
    raise ValueError(f"unknown operator: {op}")


def lipschitz_bound(op: str, P: dict[str, Any], child_bounds: list[float]) -> float:
    """Conservative Lipschitz bound for a node given its children's bounds."""
    if op in PRIMITIVE_SPECS:
        if op == "plane":
            n = P["n"]
            return float(math.sqrt(sum(float(v) ** 2 for v in n)))
        if op == "ellipsoid":
            return 1.0
        if op == "cone":
            a, b = P["a"], P["b"]
            length = math.sqrt(sum((float(a[i]) - float(b[i])) ** 2 for i in range(3)))
            return 1.0 + abs(float(P["ra"]) - float(P["rb"])) / max(length, 1e-6)
        if op == "heightfield_patch":
            H = np.asarray(P["heights"], dtype=np.float64)
            nu, nv = H.shape
            sx, sz = max(float(P["size_x"]), 1e-6), max(float(P["size_z"]), 1e-6)
            smax = 0.0
            if nu > 1:
                smax = max(smax, float(np.max(np.abs(np.diff(H, axis=0)))) / (sx / (nu - 1)))
            if nv > 1:
                smax = max(smax, float(np.max(np.abs(np.diff(H, axis=1)))) / (sz / (nv - 1)))
            return float(1.5 * math.sqrt(1.0 + smax * smax))
        if op == "ridge_segment":
            return float(math.sqrt(1.0 + (float(P["height"]) / max(float(P["half_width"]), 1e-6)) ** 2))
        if op == "valley_segment":
            return float(math.sqrt(1.0 + (float(P["depth"]) / max(float(P["half_width"]), 1e-6)) ** 2))
        if op == "channel_segment":
            w = max(float(P["half_width"]), 1e-6)
            fw = min(max(float(P["flat_half_width"]), 0.0), 0.99 * w)
            return float(math.sqrt(1.0 + (1.5 * float(P["depth"]) / max(w - fw, 1e-6)) ** 2))
        if op == "cliff_segment":
            return 1.0
        return 1.0  # sphere, box, rounded_box, capsule, cylinder, torus
    la = child_bounds[0] if child_bounds else 1.0
    lb = child_bounds[1] if len(child_bounds) > 1 else 1.0
    if op in ("union", "intersection", "subtraction", "smooth_union", "smooth_intersection", "smooth_subtraction", "repeat", "transform", "rotation", "scaling"):
        return max(la, lb) if len(child_bounds) > 1 else la
    if op == "bounded_deformation":
        amp = float(P["amplitude"])
        freq = P["frequency"]
        fl = math.sqrt(sum(float(v) ** 2 for v in freq))
        return la * (1.0 + 2.0 * math.pi * amp * fl)
    raise ValueError(f"unknown op {op}")


def eval_compiled_numpy(root, px: np.ndarray, py: np.ndarray, pz: np.ndarray) -> np.ndarray:
    """Evaluate a compiled node tree (created by grammar.evaluate.compile_graph)
    on NumPy coordinate arrays."""
    ops = NumpyOps
    return root.at(px, py, pz)


def smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)
