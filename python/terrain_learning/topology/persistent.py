"""Optional cubical persistent homology on a scalar field sampled on a small
regular grid (lower-star / sublevel-set filtration over Z2).

Cells of the cubical complex of an nx x ny x nz voxel grid are vertices
(0-cells), axis edges (1-cells), axis faces (2-cells) and cubes (3-cells).
A cell's filtration value is the maximum value of its vertices.  The standard
boundary-matrix reduction yields persistence intervals in dimensions 0 and 1
and the final Betti numbers beta0 (components), beta1 (tunnels/loops) and beta2
(cavities of the sublevel set at +infinity, i.e. of the whole complex = 0 for
a box).  This is intentionally a bounded-resolution research utility, not a
differentiable loss.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np


def _reduce(pairs: list[tuple[int, int]]) -> tuple[int, int]:
    return pairs


def persistent_homology(values: np.ndarray, threshold_persistent: float = 0.0) -> dict[str, Any]:
    """Compute persistent homology of the sublevel-set filtration of ``values``
    shape (nx+1, ny+1, nz+1) sampled on the vertices of an nx x ny x nz grid."""
    V = np.asarray(values, dtype=np.float64)
    if V.ndim != 3:
        raise ValueError("vertex value array must be 3D")
    vx, vy, vz = V.shape
    nx, ny, nz = vx - 1, vy - 1, vz - 1
    if min(nx, ny, nz) < 1:
        raise ValueError("grid too small")

    cells: list[tuple[int, int, int, int, int]] = []  # (dim, a, i, j, k) a = axis/orientation
    for i in range(vx):
        for j in range(vy):
            for k in range(vz):
                cells.append((0, 0, i, j, k))
    for a in range(3):
        for i in range(nx + (0 if a == 0 else 1)):
            for j in range(ny + (0 if a == 1 else 1)):
                for k in range(nz + (0 if a == 2 else 1)):
                    cells.append((1, a, i, j, k))
    for a in range(3):  # a = normal axis of the face
        for i in range(nx + (1 if a == 0 else 0)):
            for j in range(ny + (1 if a == 1 else 0)):
                for k in range(nz + (1 if a == 2 else 0)):
                    cells.append((2, a, i, j, k))
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                cells.append((3, 0, i, j, k))

    def cell_value(cell) -> float:
        dim, a, i, j, k = cell
        if dim == 0:
            return float(V[i, j, k])
        if dim == 1:
            offs = [(0, 0, 0), (0, 0, 0)]
            e = [0, 0, 0]
            e[a] = 1
            v0 = V[i, j, k]
            v1 = V[i + e[0], j + e[1], k + e[2]]
            return float(max(v0, v1))
        if dim == 2:
            u, v = [ax for ax in range(3) if ax != a]
            vals = []
            for du in (0, 1):
                for dv in (0, 1):
                    idx = [i, j, k]
                    idx[u] += du
                    idx[v] += dv
                    vals.append(V[idx[0], idx[1], idx[2]])
            return float(max(vals))
        vals = [V[i + di, j + dj, k + dk] for di in (0, 1) for dj in (0, 1) for dk in (0, 1)]
        return float(max(vals))

    indexed = [(cell_value(c), c[0], idx, c) for idx, c in enumerate(cells)]
    indexed.sort(key=lambda t: (t[0], t[1]))
    order_index = {t[3]: n for n, t in enumerate(indexed)}  # cell tuple -> sorted index
    sorted_values = np.array([t[0] for t in indexed], dtype=np.float64)
    sorted_cells = [t[3] for t in indexed]

    def boundary(cell) -> list[int]:
        dim, a, i, j, k = cell
        out: list[int] = []
        if dim == 1:
            out.append(order_index[(0, 0, i, j, k)])
            e = [0, 0, 0]
            e[a] = 1
            out.append(order_index[(0, 0, i + e[0], j + e[1], k + e[2])])
        elif dim == 2:
            u, v = [ax for ax in range(3) if ax != a]
            # two edges along u (at v-offset 0 and 1) and two along v (at u-offset 0 and 1)
            for axis, su, sv in [(u, 0, 0), (u, 0, 1), (v, 0, 0), (v, 1, 0)]:
                idx = [i, j, k]
                idx[u] += su
                idx[v] += sv
                out.append(order_index[(1, axis, idx[0], idx[1], idx[2])])
        elif dim == 3:
            for axis in range(3):
                for side in (0, 1):
                    idx = [i, j, k]
                    idx[axis] += side
                    out.append(order_index[(2, axis, idx[0], idx[1], idx[2])])
        return sorted(out)

    # Standard column reduction over Z2.
    reduced: dict[int, dict[int, int]] = {}   # pivot row -> column (set of rows)
    paired: set[int] = set()                  # columns that are deaths (have a pivot)
    killer: dict[int, int] = {}               # pivot row -> death column index
    births: dict[int, list[int]] = {0: [], 1: [], 2: [], 3: []}  # dim -> list of creator column indices
    intervals: dict[int, list[tuple[float, float | None]]] = {0: [], 1: [], 2: []}
    for col_idx, cell in enumerate(sorted_cells):
        dim = cell[0]
        if dim == 0:
            births[0].append(col_idx)
            continue
        rows = boundary(cell)
        col = {r: 1 for r in rows}
        while col:
            pivot = max(col)
            if pivot in reduced:
                other = reduced[pivot]
                for r in other:
                    if r in col:
                        del col[r]
                    else:
                        col[r] = 1
            else:
                break
        if not col:
            if dim <= 2:
                births[dim].append(col_idx)
            elif dim == 3:
                # 3-cycles in a box never occur; keep counting births defensively
                births[3].append(col_idx)
        else:
            pivot = max(col)
            reduced[pivot] = col
            paired.add(col_idx)
            killer[pivot] = col_idx
            row_dim = sorted_cells[pivot][0]
            if row_dim <= 2:
                intervals[row_dim].append((float(sorted_values[pivot]), float(sorted_values[col_idx])))

    # Unpaired creators -> infinite intervals.
    for dim in (0, 1, 2):
        for b in births[dim]:
            if b not in killer:
                intervals[dim].append((float(sorted_values[b]), None))
    barcodes = {}
    persistent_counts = {}
    for dim in (0, 1, 2):
        bars = sorted(intervals[dim], key=lambda t: (t[0], t[1] if t[1] is not None else np.inf))
        barcodes[dim] = bars
        finite = [b for b in bars if b[1] is not None]
        infinite = [b for b in bars if b[1] is None]
        persistent_counts[dim] = {
            "infinite": len(infinite),
            "finite_total": len(finite),
            "finite_persistent": int(sum(1 for b in finite if (b[1] - b[0]) > threshold_persistent)),
            "max_finite_persistence": float(max([b[1] - b[0] for b in finite], default=0.0)),
        }
    return {
        "shape": [nx, ny, nz],
        "barcodes": barcodes,
        "summary": persistent_counts,
        # Betti numbers of the full complex: unpaired creators at +infinity
        "betti": [persistent_counts[d]["infinite"] for d in (0, 1, 2)],
        "cells": int(len(sorted_cells)),
    }


def persistent_homology_of_field(eval_fn: Callable[[np.ndarray], np.ndarray], bounds_min, bounds_max,
                                 dims: tuple[int, int, int], threshold: float = 0.0) -> dict[str, Any]:
    """Sample the field at the vertices of a dims grid and compute barcodes."""
    bmin = np.asarray(bounds_min, dtype=np.float64)
    bmax = np.asarray(bounds_max, dtype=np.float64)
    nx, ny, nz = (int(d) for d in dims)
    xs = np.linspace(bmin[0], bmax[0], nx + 1)
    ys = np.linspace(bmin[1], bmax[1], ny + 1)
    zs = np.linspace(bmin[2], bmax[2], nz + 1)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    vals = np.asarray(eval_fn(pts), dtype=np.float64).reshape(nx + 1, ny + 1, nz + 1)
    return persistent_homology(vals, threshold_persistent=threshold)
