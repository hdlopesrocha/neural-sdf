"""Robust voxel topology metrics (primary) and river connectivity.

Occupancy convention: ``occ[i, j, k] == True`` means inside the solid.
Connectivity: 6-connectivity for both solid components and empty regions
(same as src/geometry/VoxelTopology.cpp; a test checks exact agreement).
- components   : 6-connected solid components
- cavities     : 6-connected empty regions that do not touch the grid boundary
- euler        : Euler characteristic of the occupied cubical complex (V-E+F-C)
- tunnels      : components + cavities - euler  (beta1 / handles)
"""

from __future__ import annotations

from collections import deque
from typing import Any, Callable

import numpy as np


def _label_components(mask: np.ndarray, connectivity: int = 6) -> tuple[np.ndarray, int]:
    """Label connected components of a 3D boolean mask.  Returns (labels, count)
    where background is 0 and components are numbered from 1."""
    nx, ny, nz = mask.shape
    labels = np.zeros(mask.shape, dtype=np.int32)
    if connectivity == 6:
        offsets = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    elif connectivity == 26:
        offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                   if not (dx == 0 and dy == 0 and dz == 0)]
    else:
        raise ValueError("connectivity must be 6 or 26")
    count = 0
    flat = mask.ravel()
    lab = labels.reshape(-1)
    # Flat-index BFS (fast enough for grids up to ~100^3).
    strides = (ny * nz, nz, 1)
    for start in np.flatnonzero(flat):
        if lab[start] != 0:
            continue
        count += 1
        lab[start] = count
        dq = deque([int(start)])
        while dq:
            cur = dq.popleft()
            x = cur // strides[0]
            rem = cur - x * strides[0]
            y = rem // strides[1]
            z = rem - y * strides[1]
            for dx, dy, dz in offsets:
                ax, ay, az = x + dx, y + dy, z + dz
                if 0 <= ax < nx and 0 <= ay < ny and 0 <= az < nz:
                    ni = ax * strides[0] + ay * strides[1] + az
                    if flat[ni] and lab[ni] == 0:
                        lab[ni] = count
                        dq.append(ni)
    return labels, count


def _unique_rows(rows: np.ndarray) -> int:
    if rows.shape[0] == 0:
        return 0
    # rows: integer array (N, 4) -> use structured view for exact uniqueness
    arr = np.ascontiguousarray(rows.astype(np.int64))
    view = arr.view([("", arr.dtype)] * arr.shape[1]).reshape(-1)
    return int(np.unique(view).size)


def analyze_occupancy(occ: np.ndarray) -> dict[str, Any]:
    """Compute component, cavity, Euler and tunnel counts for a 3D occupancy
    grid.  Matches src/geometry/VoxelTopology.hpp."""
    occ = np.asarray(occ, dtype=bool)
    if occ.ndim != 3:
        raise ValueError("occupancy must be 3D")
    nx, ny, nz = occ.shape
    solid = int(occ.sum())
    out: dict[str, Any] = {"grid": [nx, ny, nz], "solid_voxels": solid}
    if solid == 0:
        out.update({"components": 0, "cavities": 0, "outside_empty_components": 1 if occ.size else 0,
                    "euler_characteristic": 0, "tunnels": 0, "largest_component_voxels": 0})
        return out
    lab, ncomp = _label_components(occ, 6)
    out["components"] = int(ncomp)
    if ncomp:
        counts = np.bincount(lab.ravel())
        out["largest_component_voxels"] = int(counts[1:].max())
        out["component_voxels"] = sorted([int(c) for c in counts[1:]], reverse=True)
    # Empty regions: pad by one empty voxel so "outside" is a single border-connected region.
    padded = np.pad(~occ, 1, constant_values=True)
    elab, ecount = _label_components(padded, 6)
    # The padding layer is component 1 (first flat index); any other empty component is enclosed.
    border_label = int(elab[0, 0, 0])
    enclosed = 0
    for c in range(1, ecount + 1):
        if c != border_label:
            enclosed += 1
    out["cavities"] = int(enclosed)
    out["outside_empty_components"] = 1
    # Euler characteristic via unique cells of occupied voxels.
    vox = np.argwhere(occ).astype(np.int64)  # (N, 3) x,y,z
    # vertices: 8 per voxel
    offs = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=np.int64)
    verts = (vox[:, None, :] + offs[None, :, :]).reshape(-1, 3)
    vkeys = np.concatenate([verts, np.zeros((verts.shape[0], 1), dtype=np.int64)], axis=1)
    V = _unique_rows(vkeys)
    # edges: 12 per voxel with orientation in 4th column
    eoffs = []
    for j in (0, 1):
        for k in (0, 1):
            eoffs.append([0, j, k, 0])
    for i in (0, 1):
        for k in (0, 1):
            eoffs.append([i, 0, k, 1])
    for i in (0, 1):
        for j in (0, 1):
            eoffs.append([i, j, 0, 2])
    eoffs = np.array(eoffs, dtype=np.int64)
    ebase = vox[:, None, :] + eoffs[None, :, :3]
    edges = np.concatenate([ebase, np.broadcast_to(eoffs[None, :, 3:4], (vox.shape[0], 12, 1))], axis=2)
    E = _unique_rows(edges.reshape(-1, 4))
    # faces: 6 per voxel with orientation in 4th column
    foffs = []
    for k in (0, 1):
        foffs.append([0, 0, k, 0])
    for j in (0, 1):
        foffs.append([0, j, 0, 1])
    for i in (0, 1):
        foffs.append([i, 0, 0, 2])
    foffs = np.array(foffs, dtype=np.int64)
    fbase = vox[:, None, :] + foffs[None, :, :3]
    faces = np.concatenate([fbase, np.broadcast_to(foffs[None, :, 3:4], (vox.shape[0], 6, 1))], axis=2)
    F = _unique_rows(faces.reshape(-1, 4))
    C = solid
    euler = V - E + F - C
    out["euler_characteristic"] = int(euler)
    out["voxel_cells"] = {"V": int(V), "E": int(E), "F": int(F), "C": int(C)}
    out["tunnels"] = int(ncomp + enclosed - euler)
    return out


def occupancy_from_field(eval_fn: Callable[[np.ndarray], np.ndarray], bounds_min, bounds_max,
                         dims: tuple[int, int, int]) -> dict[str, Any]:
    """Sample a scalar field at voxel centres; inside where D < 0."""
    bmin = np.asarray(bounds_min, dtype=np.float64)
    bmax = np.asarray(bounds_max, dtype=np.float64)
    nx, ny, nz = (int(d) for d in dims)
    xs = bmin[0] + (np.arange(nx) + 0.5) * (bmax[0] - bmin[0]) / nx
    ys = bmin[1] + (np.arange(ny) + 0.5) * (bmax[1] - bmin[1]) / ny
    zs = bmin[2] + (np.arange(nz) + 0.5) * (bmax[2] - bmin[2]) / nz
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    vals = np.empty(pts.shape[0], dtype=np.float64)
    chunk = 32768
    for s in range(0, pts.shape[0], chunk):
        vals[s:s + chunk] = eval_fn(pts[s:s + chunk])
    values = vals.reshape(nx, ny, nz)
    return {"occupancy": values < 0.0, "values": values, "dims": (nx, ny, nz),
            "origin": bmin, "voxel_size": (bmax - bmin) / np.array([nx, ny, nz])}


def topology_of_field(eval_fn: Callable[[np.ndarray], np.ndarray], bounds_min, bounds_max,
                      dims: tuple[int, int, int]) -> dict[str, Any]:
    occ_data = occupancy_from_field(eval_fn, bounds_min, bounds_max, dims)
    stats = analyze_occupancy(occ_data["occupancy"])
    stats["dims"] = list(dims)
    stats["voxel_size_m"] = occ_data["voxel_size"].tolist()
    return stats


def topology_of_samples_field(model, dims: tuple[int, int, int]) -> dict[str, Any]:
    from ..training.metrics import eval_model
    bmin, bmax = model.bounds_min, model.bounds_max
    return topology_of_field(lambda p: eval_model(model, p), bmin, bmax, dims)


# ---------------------------------------------------------------------------
# River connectivity (2D masks)
# ---------------------------------------------------------------------------

def components_2d(mask: np.ndarray, connectivity: int = 8) -> tuple[np.ndarray, int]:
    mask = np.asarray(mask, dtype=bool)
    h, w = mask.shape
    labels = np.zeros(mask.shape, dtype=np.int32)
    if connectivity == 8:
        offs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    else:
        offs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    count = 0
    for j in range(h):
        for i in range(w):
            if not mask[j, i] or labels[j, i] != 0:
                continue
            count += 1
            labels[j, i] = count
            dq = deque([(j, i)])
            while dq:
                cj, ci = dq.popleft()
                for dj, di in offs:
                    aj, ai = cj + dj, ci + di
                    if 0 <= aj < h and 0 <= ai < w and mask[aj, ai] and labels[aj, ai] == 0:
                        labels[aj, ai] = count
                        dq.append((aj, ai))
    return labels, count


def river_connectivity(reference_mask: np.ndarray, predicted_mask: np.ndarray,
                       tolerance_cells: int = 1) -> dict[str, Any]:
    """Compare river/channel masks (2D, cell resolution).

    - overlap IoU and recall of reference cells by the predicted mask
      (dilated by tolerance_cells);
    - largest reference component recall (fraction of the main network
      represented in the prediction);
    - component counts of reference and prediction;
    - ``connectivity_preserved``: fraction of reference components whose
      cells are at least 60% covered by the predicted mask, and whether the
      predicted mask does not fragment the largest reference component into
      more pieces than the reference.
    """
    ref = np.asarray(reference_mask, dtype=bool)
    pred = np.asarray(predicted_mask, dtype=bool)
    if ref.shape != pred.shape:
        raise ValueError("mask shapes differ")
    h, w = ref.shape
    pred_dil = pred.copy()
    for _ in range(int(tolerance_cells)):
        p = np.pad(pred_dil, 1, constant_values=False)
        pred_dil = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:] | \
                   p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:]
    inter = ref & pred_dil
    union = ref | pred
    recall = float(inter.sum() / max(ref.sum(), 1))
    precision = float((pred & ref).sum() / max(pred.sum(), 1))
    iou = float((ref & pred).sum() / max(union.sum(), 1))
    rlab, rcount = components_2d(ref, 8)
    plab, pcount = components_2d(pred, 8)
    comp_recalls = []
    for c in range(1, rcount + 1):
        m = rlab == c
        comp_recalls.append(float((m & pred_dil).sum() / max(m.sum(), 1)))
    largest_ref = int(np.argmax(np.bincount(rlab.ravel())[1:]) + 1) if rcount else 0
    # fragmentation of the largest reference component: how many predicted
    # components overlap its region substantially
    frag = 0
    if largest_ref:
        m = rlab == largest_ref
        overl = plab[m]
        vals, cnts = np.unique(overl[overl > 0], return_counts=True)
        frag = int(np.sum(cnts >= max(3, 0.1 * m.sum() / max(len(cnts), 1))))
    return {
        "reference_cells": int(ref.sum()),
        "predicted_cells": int(pred.sum()),
        "recall": recall,
        "precision": precision,
        "iou": iou,
        "reference_components": int(rcount),
        "predicted_components": int(pcount),
        "component_recalls": comp_recalls,
        "fraction_components_covered_60pct": float(np.mean([r >= 0.6 for r in comp_recalls])) if comp_recalls else 1.0,
        "largest_component_fragments": int(frag),
        "connectivity_preserved": bool(recall >= 0.85 and frag <= 1 and rcount == pcount),
    }
