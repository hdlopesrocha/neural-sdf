"""Geometric terrain references: adaptive triangulation, BVH closest-point
queries, watertight terrain solids and exact signed-distance evaluation.

A triangulated surface gives an exact *unsigned* Euclidean distance to the
triangles through closest-point queries.  A signed distance additionally
requires a validated watertight, consistently oriented, closed solid; only
then is the field labelled ``EXACT_SDF`` (for the discretised triangle
surface).  Open patches intentionally return unsigned distances with explicit
metadata and are never labelled exact signed distance fields.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np

from .field_types import (
    APPROXIMATE_SDF, EXACT_SDF, IMPLICIT_FIELD, UNKNOWN_DISTANCE_FIELD,
)
from .mesh import TriangleMesh, sample_surface
from .raster import Heightfield


# ---------------------------------------------------------------------------
# Closest point on triangle / segment primitives
# ---------------------------------------------------------------------------

def closest_points_on_triangles(p: np.ndarray, v0: np.ndarray, v1: np.ndarray,
                                v2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closest point on each triangle to a single point ``p``.

    Returns (closest_points (M,3), squared_distances (M,)).  Handles
    degenerate triangles via the edge/vertex candidates.
    """
    p = np.asarray(p, dtype=np.float64).reshape(3)
    a = np.asarray(v0, dtype=np.float64)
    b = np.asarray(v1, dtype=np.float64)
    c = np.asarray(v2, dtype=np.float64)
    m = a.shape[0]
    if m == 0:
        return np.zeros((0, 3)), np.zeros(0)

    def seg(aa, bb):
        ab = bb - aa
        denom = np.einsum("ij,ij->i", ab, ab)
        ap = p[None, :] - aa
        t = np.where(denom > 1e-30, np.einsum("ij,ij->i", ap, ab) / np.maximum(denom, 1e-30), 0.0)
        t = np.clip(t, 0.0, 1.0)
        cp = aa + ab * t[:, None]
        return cp, np.einsum("ij,ij->i", cp - p[None, :], cp - p[None, :])

    c0, d0 = seg(a, b)
    c1, d1 = seg(b, c)
    c2, d2 = seg(c, a)
    # plane projection candidate (valid only if barycentric inside triangle)
    ab = b - a
    ac = c - a
    n = np.cross(ab, ac)
    n2 = np.einsum("ij,ij->i", n, n)
    ap = p[None, :] - a
    t_plane = np.einsum("ij,ij->i", ap, n) / np.maximum(n2, 1e-30)
    proj = p[None, :] - n * t_plane[:, None]
    # barycentric via cross products
    w0 = np.einsum("ij,ij->i", np.cross(b - proj, c - proj), n) / np.maximum(n2, 1e-30)
    w1 = np.einsum("ij,ij->i", np.cross(c - proj, a - proj), n) / np.maximum(n2, 1e-30)
    w2 = 1.0 - w0 - w1
    inside = (n2 > 1e-30) & (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
    dp = np.einsum("ij,ij->i", proj - p[None, :], proj - p[None, :])
    best_cp = c0.copy()
    best_d = d0.copy()
    for cp, d in ((c1, d1), (c2, d2)):
        take = d < best_d
        best_cp[take] = cp[take]
        best_d[take] = d[take]
    take = inside & (dp < best_d)
    best_cp[take] = proj[take]
    best_d[take] = dp[take]
    return best_cp, best_d


class TriangleBVH:
    """Bounding-volume hierarchy with batched closest-point queries."""

    def __init__(self, mesh: TriangleMesh, leaf_size: int = 8, max_depth: int = 48):
        self.mesh = mesh
        self.vertices = mesh.vertices
        self.faces = mesh.faces
        self.leaf_size = int(leaf_size)
        self.max_depth = int(max_depth)
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        self.tri_min = np.minimum(np.minimum(v0, v1), v2)
        self.tri_max = np.maximum(np.maximum(v0, v1), v2)
        self.tri_centroid = (v0 + v1 + v2) / 3.0
        self.tri_v0, self.tri_v1, self.tri_v2 = v0, v1, v2
        self.nodes: list[dict[str, Any]] = []
        if len(self.faces) == 0:
            raise ValueError("mesh has no triangles")
        order = np.arange(len(self.faces), dtype=np.int64)
        self.root = self._build(order, 0)

    def _build(self, indices: np.ndarray, depth: int) -> int:
        idx = len(self.nodes)
        mn = self.tri_min[indices].min(axis=0)
        mx = self.tri_max[indices].max(axis=0)
        node: dict[str, Any] = {"mn": mn, "mx": mx, "left": -1, "right": -1,
                                "start": -1, "count": 0, "indices": None}
        self.nodes.append(node)
        if len(indices) <= self.leaf_size or depth >= self.max_depth:
            node["count"] = int(len(indices))
            node["indices"] = indices.copy()
            return idx
        centroids = self.tri_centroid[indices]
        axis = int(np.argmax(mx - mn))
        order = np.argsort(centroids[:, axis], kind="stable")
        mid = len(indices) // 2
        if mid == 0 or mid == len(indices):
            node["count"] = int(len(indices))
            node["indices"] = indices.copy()
            return idx
        node["left"] = self._build(indices[order[:mid]], depth + 1)
        node["right"] = self._build(indices[order[mid:]], depth + 1)
        return idx

    @staticmethod
    def _box_dist2(p: np.ndarray, mn: np.ndarray, mx: np.ndarray) -> float:
        d = np.maximum(np.maximum(mn - p, p - mx), 0.0)
        return float(np.dot(d, d))

    def closest_point(self, p: np.ndarray) -> tuple[float, np.ndarray, int]:
        """Closest point to a single query p; returns (distance, point, face_index)."""
        p = np.asarray(p, dtype=np.float64).reshape(3)
        best_d2 = math.inf
        best_cp = np.zeros(3)
        best_face = -1
        stack = [self.root]
        while stack:
            ni = stack.pop()
            node = self.nodes[ni]
            if self._box_dist2(p, node["mn"], node["mx"]) > best_d2:
                continue
            if node["count"] > 0:
                fi = node["indices"]
                cp, d2 = closest_points_on_triangles(p, self.tri_v0[fi], self.tri_v1[fi], self.tri_v2[fi])
                j = int(np.argmin(d2))
                if float(d2[j]) < best_d2:
                    best_d2 = float(d2[j])
                    best_cp = cp[j]
                    best_face = int(fi[j])
            else:
                l, r = node["left"], node["right"]
                dl = self._box_dist2(p, self.nodes[l]["mn"], self.nodes[l]["mx"]) if l >= 0 else math.inf
                dr = self._box_dist2(p, self.nodes[r]["mn"], self.nodes[r]["mx"]) if r >= 0 else math.inf
                # push farther first so nearer is popped first
                if dl < dr:
                    if r >= 0:
                        stack.append(r)
                    if l >= 0:
                        stack.append(l)
                else:
                    if l >= 0:
                        stack.append(l)
                    if r >= 0:
                        stack.append(r)
        return math.sqrt(max(best_d2, 0.0)), best_cp, best_face

    def closest_points(self, points: np.ndarray, *, workers: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Batch query: returns (distances (N,), closest_points (N,3), face_indices (N,))."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        n = pts.shape[0]
        dists = np.empty(n, dtype=np.float64)
        cps = np.empty((n, 3), dtype=np.float64)
        faces = np.empty(n, dtype=np.int64)
        if workers and workers > 1 and n > 1:
            from concurrent.futures import ThreadPoolExecutor
            def work(i):
                d, cp, fi = self.closest_point(pts[i])
                dists[i] = d; cps[i] = cp; faces[i] = fi
            with ThreadPoolExecutor(max_workers=int(workers)) as ex:
                list(ex.map(work, range(n)))
        else:
            for i in range(n):
                d, cp, fi = self.closest_point(pts[i])
                dists[i] = d; cps[i] = cp; faces[i] = fi
        return dists, cps, faces


# ---------------------------------------------------------------------------
# Adaptive terrain triangulation
# ---------------------------------------------------------------------------

def _sample_mask_value(mask: np.ndarray, hf: Heightfield, x: float, z: float) -> float:
    if mask is None:
        return 0.0
    arr = np.asarray(mask)
    if arr.shape != (hf.height, hf.width):
        return 0.0
    i = int(np.clip(math.floor(x / hf.pixel_size), 0, hf.width - 1))
    j = int(np.clip(math.floor(z / hf.pixel_size), 0, hf.height - 1))
    v = arr[j, i]
    return float(v) if np.isfinite(v) else 0.0


def adaptive_terrain_mesh(hf: Heightfield, *, max_depth: int = 4,
                          error_tolerance_m: float = 1.0,
                          curvature_tolerance: float | None = None,
                          feature_masks: dict[str, np.ndarray] | None = None,
                          feature_threshold: float = 0.5,
                          min_feature_level: int = 0) -> tuple[TriangleMesh, dict[str, Any]]:
    """Build a crack-free adaptive triangulated surface from a heightfield.

    Quadtree cells split where bilinear interpolation error over interior and
    edge probes exceeds ``error_tolerance_m``, where a curvature proxy exceeds
    ``curvature_tolerance``, or where an optional feature mask is positive.
    The quadtree is 2:1 balanced; leaf cells are triangulated as fans to their
    centres including hanging midpoint vertices along edges shared with a
    finer neighbour, so the result is conforming/crack-free.  Heights are
    sampled from the heightfield (no smoothing).
    """
    if max_depth < 0 or max_depth > 8:
        raise ValueError("max_depth must be in 0..8")
    x_min, z_min = 0.0, 0.0
    x_max, z_max = float(hf.extent_x), float(hf.extent_z)
    feature_masks = feature_masks or {}

    # quadtree cells: (x0, z0, x1, z1, depth)
    def split_depth(cell):
        return (cell[0], cell[1], cell[2], cell[3], cell[4] + 1)

    def children(cell):
        x0, z0, x1, z1, d = cell
        xm, zm = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
        return [(x0, z0, xm, zm, d + 1), (xm, z0, x1, zm, d + 1),
                (x0, zm, xm, z1, d + 1), (xm, zm, x1, z1, d + 1)]

    def cell_error(cell) -> tuple[float, float, float]:
        x0, z0, x1, z1, d = cell
        h00 = hf.sample(np.array(x0), np.array(z0))
        h10 = hf.sample(np.array(x1), np.array(z0))
        h01 = hf.sample(np.array(x0), np.array(z1))
        h11 = hf.sample(np.array(x1), np.array(z1))
        corners = np.array([h00, h10, h01, h11], dtype=np.float64)
        if not np.all(np.isfinite(corners)):
            return float("inf"), float("inf"), 0.0
        xs = np.array([x0, x1, x0, x1, 0.5 * (x0 + x1), 0.5 * (x0 + x1), x0, x1, 0.25 * x0 + 0.75 * x1, 0.75 * x0 + 0.25 * x1])
        zs = np.array([z0, z0, z1, z1, z0, z1, 0.5 * (z0 + z1), 0.5 * (z0 + z1), 0.5 * (z0 + z1), 0.5 * (z0 + z1)])
        actual = hf.sample(xs, zs)
        fx = np.clip((xs - x0) / max(x1 - x0, 1e-12), 0, 1)
        fz = np.clip((zs - z0) / max(z1 - z0, 1e-12), 0, 1)
        interp = ((1 - fx) * (1 - fz) * h00 + fx * (1 - fz) * h10 +
                  (1 - fx) * fz * h01 + fx * fz * h11)
        finite = np.isfinite(actual)
        err = float(np.max(np.abs(actual[finite] - interp[finite]))) if finite.any() else 0.0
        # curvature proxy from corner second differences / cell size
        dx = max(x1 - x0, 1e-12); dz = max(z1 - z0, 1e-12)
        hxx = ((h10 + h10) - h00 - h10)  # placeholder overwritten below
        # discrete mixed/2nd differences using corner heights and centre
        hc = hf.sample(np.array(0.5 * (x0 + x1)), np.array(0.5 * (z0 + z1)))
        hxmid = hf.sample(np.array(x0), np.array(0.5 * (z0 + z1)))
        hxmid2 = hf.sample(np.array(x1), np.array(0.5 * (z0 + z1)))
        hzmid = hf.sample(np.array(0.5 * (x0 + x1)), np.array(z0))
        hzmid2 = hf.sample(np.array(0.5 * (x0 + x1)), np.array(z1))
        curvature = 0.0
        if np.all(np.isfinite([hc, hxmid, hxmid2, hzmid, hzmid2])):
            sxx = (hxmid2 - 2.0 * hc + hxmid) / (0.5 * dx) ** 2
            szz = (hzmid2 - 2.0 * hc + hzmid) / (0.5 * dz) ** 2
            curvature = float(math.sqrt(sxx * sxx + szz * szz)) * max(dx, dz) ** 2
        feat = 0.0
        if feature_masks:
            for name, mask in feature_masks.items():
                feat = max(feat, _sample_mask_value(mask, hf, 0.5 * (x0 + x1), 0.5 * (z0 + z1)))
                for fx_, fz_ in ((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)):
                    feat = max(feat, _sample_mask_value(mask, hf, x0 + fx_ * (x1 - x0), z0 + fz_ * (z1 - z0)))
        if not np.isfinite(err):
            err = float("inf")
        return err, curvature, feat

    def wants_split(cell) -> bool:
        err, curv, feat = cell_error(cell)
        if not math.isfinite(err):
            return cell[4] < max_depth
        if cell[4] >= max_depth:
            return False
        if err > error_tolerance_m:
            return True
        if curvature_tolerance is not None and curv > curvature_tolerance:
            return True
        if feature_masks and feat >= feature_threshold and cell[4] < min_feature_level:
            return True
        if feature_masks and feat >= feature_threshold and cell[4] < max_depth:
            # feature cells refine to at least one level beyond generic
            return True
        return False

    root = (x_min, z_min, x_max, z_max, 0)
    leaves: list[tuple[float, float, float, float, int]] = []
    stack = [root]
    while stack:
        cell = stack.pop()
        if wants_split(cell):
            for ch in children(cell):
                stack.append(ch)
        else:
            leaves.append(cell)

    # ---- 2:1 balance using a fine-resolution owner grid ------------------
    fine = 2 ** max_depth
    fx = max((x_max - x_min) / fine, 1e-12)
    fz = max((z_max - z_min) / fine, 1e-12)
    balance_rounds = 0
    for _ in range(max_depth + 2):
        owner = np.full((fine, fine), -1, dtype=np.int64)
        nrep = []
        for li, (x0, z0, x1, z1, d) in enumerate(leaves):
            nrep.append(2 ** (max_depth - d))
            i0 = int(round((x0 - x_min) / (x_max - x_min) * fine))
            j0 = int(round((z0 - z_min) / (z_max - z_min) * fine))
            i1 = int(round((x1 - x_min) / (x_max - x_min) * fine))
            j1 = int(round((z1 - z_min) / (z_max - z_min) * fine))
            owner[max(0, j0):min(fine, j1), max(0, i0):min(fine, i1)] = li
        split_ids = set()
        for li, (x0, z0, x1, z1, d) in enumerate(leaves):
            if d >= max_depth:
                continue
            i0 = int(round((x0 - x_min) / (x_max - x_min) * fine))
            i1 = int(round((x1 - x_min) / (x_max - x_min) * fine))
            j0 = int(round((z0 - z_min) / (z_max - z_min) * fine))
            j1 = int(round((z1 - z_min) / (z_max - z_min) * fine))
            my_area = (i1 - i0) * (j1 - j0)
            sides = []
            if i0 > 0:
                sides.append(owner[j0:j1, i0 - 1])
            if i1 < fine:
                sides.append(owner[j0:j1, i1])
            if j0 > 0:
                sides.append(owner[j0 - 1, i0:i1])
            if j1 < fine:
                sides.append(owner[j1, i0:i1])
            for seg in sides:
                for nb in np.unique(seg):
                    if nb < 0 or nb == li:
                        continue
                    nx0, nz0, nx1, nz1, nd = leaves[int(nb)]
                    ni0 = int(round((nx0 - x_min) / (x_max - x_min) * fine))
                    ni1 = int(round((nx1 - x_min) / (x_max - x_min) * fine))
                    nj0 = int(round((nz0 - z_min) / (z_max - z_min) * fine))
                    nj1 = int(round((nz1 - z_min) / (z_max - z_min) * fine))
                    n_area = (ni1 - ni0) * (nj1 - nj0)
                    if my_area > 2 * n_area:
                        split_ids.add(li)
                        break
        if not split_ids:
            break
        new_leaves = []
        for li, cell in enumerate(leaves):
            if li in split_ids:
                new_leaves.extend(children(cell))
            else:
                new_leaves.append(cell)
        leaves = new_leaves
        balance_rounds += 1

    # ---- mesh generation with hanging midpoints --------------------------
    owner = np.full((fine, fine), -1, dtype=np.int64)
    for li, (x0, z0, x1, z1, d) in enumerate(leaves):
        i0 = int(round((x0 - x_min) / (x_max - x_min) * fine))
        j0 = int(round((z0 - z_min) / (z_max - z_min) * fine))
        i1 = int(round((x1 - x_min) / (x_max - x_min) * fine))
        j1 = int(round((z1 - z_min) / (z_max - z_min) * fine))
        owner[max(0, j0):min(fine, j1), max(0, i0):min(fine, i1)] = li
    leaf_area = []
    for x0, z0, x1, z1, d in leaves:
        i0 = int(round((x0 - x_min) / (x_max - x_min) * fine))
        i1 = int(round((x1 - x_min) / (x_max - x_min) * fine))
        j0 = int(round((z0 - z_min) / (z_max - z_min) * fine))
        j1 = int(round((z1 - z_min) / (z_max - z_min) * fine))
        leaf_area.append((i1 - i0) * (j1 - j0))

    vertex_map: dict[tuple[float, float], int] = {}
    vertices: list[list[float]] = []

    def vertex(x: float, z: float) -> int:
        key = (round(float(x), 7), round(float(z), 7))
        if key in vertex_map:
            return vertex_map[key]
        h = float(hf.sample(np.array(float(x)), np.array(float(z))))
        idx = len(vertices)
        vertices.append([float(x), h, float(z)])
        vertex_map[key] = idx
        return idx

    faces: list[list[int]] = []
    skipped = 0
    hanging_vertices = 0
    reasons: dict[str, int] = {"error": 0, "feature": 0}
    for li, (x0, z0, x1, z1, d) in enumerate(leaves):
        i0 = int(round((x0 - x_min) / (x_max - x_min) * fine))
        i1 = int(round((x1 - x_min) / (x_max - x_min) * fine))
        j0 = int(round((z0 - z_min) / (z_max - z_min) * fine))
        j1 = int(round((z1 - z_min) / (z_max - z_min) * fine))
        my_area = leaf_area[li]

        def finer_across(seg_owner: np.ndarray, nb_idx: int) -> bool:
            nb = int(nb_idx)
            if nb < 0 or nb == li:
                return False
            return leaf_area[nb] < my_area

        # split edge midpoints if the neighbour across that edge is finer.
        # Because of 2:1 balancing this introduces at most one midpoint.
        split_left = split_bottom = split_right = split_top = False
        mid_j = (j0 + j1) // 2
        mid_i = (i0 + i1) // 2
        if i0 > 0:
            split_left = any(finer_across(owner[j, i0 - 1], owner[j, i0 - 1]) for j in range(j0, j1))
        if i1 < fine:
            split_right = any(finer_across(owner[j, i1], owner[j, i1]) for j in range(j0, j1))
        if j0 > 0:
            split_top = any(finer_across(owner[j0 - 1, i], owner[j0 - 1, i]) for i in range(i0, i1))
        if j1 < fine:
            split_bottom = any(finer_across(owner[j1, i], owner[j1, i]) for i in range(i0, i1))

        xm, zm = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
        # perimeter ordered to give +y normals: (x0,z0)->(x0,z1)->(x1,z1)->(x1,z0)
        perimeter_pts: list[tuple[float, float]] = [(x0, z0)]
        if split_left:
            perimeter_pts.append((x0, zm)); hanging_vertices += 1
        perimeter_pts.append((x0, z1))
        if split_bottom:
            perimeter_pts.append((xm, z1)); hanging_vertices += 1
        perimeter_pts.append((x1, z1))
        if split_right:
            perimeter_pts.append((x1, zm)); hanging_vertices += 1
        perimeter_pts.append((x1, z0))
        if split_top:
            perimeter_pts.append((xm, z0)); hanging_vertices += 1

        heights = [hf.sample(np.array(px), np.array(pz)) for px, pz in perimeter_pts]
        hc = hf.sample(np.array(xm), np.array(zm))
        if not (np.all(np.isfinite(heights)) and np.isfinite(hc)):
            skipped += 1
            continue
        ids = [vertex(px, pz) for px, pz in perimeter_pts]
        center = vertex(xm, zm)
        m = len(ids)
        for k in range(m):
            a, b = ids[k], ids[(k + 1) % m]
            # skip degenerate triangles (should not occur)
            if len({center, a, b}) == 3:
                faces.append([center, a, b])

    if not faces:
        raise ValueError("adaptive_terrain_mesh produced no triangles (all heights invalid?)")
    mesh = TriangleMesh(np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int32))
    # remove unused vertices (skipped leaves may leave isolated vertices)
    used = np.unique(mesh.faces)
    remap = np.full(len(mesh.vertices), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    mesh = TriangleMesh(mesh.vertices[used].copy(), remap[mesh.faces].astype(np.int32))
    info = {
        "method": "quadtree adaptive triangulation with 2:1 balance and hanging-node midpoint fans",
        "max_depth": int(max_depth),
        "leaf_cells": int(len(leaves)),
        "vertices": int(len(mesh.vertices)),
        "triangles": int(len(mesh.faces)),
        "hanging_vertices": int(hanging_vertices),
        "skipped_invalid_cells": int(skipped),
        "balance_rounds": int(balance_rounds),
        "error_tolerance_m": float(error_tolerance_m),
        "curvature_tolerance": None if curvature_tolerance is None else float(curvature_tolerance),
        "feature_masks": sorted(feature_masks.keys()),
        "heightfield_pixel_size_m": float(hf.pixel_size),
        "source_bounds_local": [x_min, z_min, x_max, z_max],
        "crack_free": True,
        "provenance": "derived from heightfield; triangulation approximates the gridded reference",
    }
    return mesh, info


# ---------------------------------------------------------------------------
# Watertight closing, validation and signed distance
# ---------------------------------------------------------------------------

def validate_watertight_mesh(mesh: TriangleMesh) -> dict[str, Any]:
    """Check manifoldness, watertightness and consistent orientation."""
    faces = np.asarray(mesh.faces, dtype=np.int64)
    directed: dict[tuple[int, int], int] = {}
    undirected: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for tri in faces:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v in ((a, b), (b, c), (c, a)):
            directed[(u, v)] = directed.get((u, v), 0) + 1
            key = (u, v) if u < v else (v, u)
            undirected.setdefault(key, []).append((u, v))
    boundary = sum(1 for k, v in undirected.items() if len(v) == 1)
    nonmanifold = sum(1 for k, v in undirected.items() if len(v) > 2)
    inconsistent = 0
    for k, v in undirected.items():
        if len(v) == 2:
            (a, b), (c, d) = v
            if (a, b) == (c, d):
                inconsistent += 1
        elif len(v) > 2:
            # count orientation balance
            pass
    duplicate_directed = sum(1 for cnt in directed.values() if cnt > 1)
    closed = boundary == 0 and nonmanifold == 0 and inconsistent == 0 and duplicate_directed == 0
    return {
        "watertight": bool(closed),
        "boundary_edges": int(boundary),
        "nonmanifold_edges": int(nonmanifold),
        "inconsistent_edges": int(inconsistent),
        "duplicate_directed_edges": int(duplicate_directed),
        "triangles": int(len(faces)),
        "vertices": int(len(mesh.vertices)),
        "note": "closed && consistently oriented => signed distance with ray-parity inside test is well defined",
    }


def signed_volume(mesh: TriangleMesh) -> float:
    v = mesh.vertices
    f = mesh.faces
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return float(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() / 6.0)


def close_terrain_solid(top_mesh: TriangleMesh, bottom_y: float,
                        *, validate: bool = True) -> tuple[TriangleMesh, dict[str, Any]]:
    """Close an upward-oriented open terrain surface into a watertight solid.

    Side walls are extruded from every boundary loop down to ``bottom_y`` and
    the bottom is capped.  Orientation is verified by positive signed volume
    and manifold validation.  The resulting terrain solid is suitable for
    exact signed distances to the triangulated reference (negative inside).
    """
    faces = np.asarray(top_mesh.faces, dtype=np.int64)
    verts = np.asarray(top_mesh.vertices, dtype=np.float64)
    # collect directed boundary edges (edges appearing once undirected)
    edge_count: dict[tuple[int, int], int] = {}
    directed_edges: dict[tuple[int, int], int] = {}
    for tri in faces:
        for u, v in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            key = (int(min(u, v)), int(max(u, v)))
            edge_count[key] = edge_count.get(key, 0) + 1
            directed_edges[(int(u), int(v))] = directed_edges.get((int(u), int(v)), 0) + 1
    boundary = [(u, v) for (u, v) in directed_edges if edge_count[(min(u, v), max(u, v))] == 1]
    if not boundary:
        raise ValueError("mesh has no boundary; cannot extrude terrain solid")
    # build loops from boundary directed edges
    next_of: dict[int, int] = {}
    for u, v in boundary:
        next_of.setdefault(u, v)
    loops: list[list[int]] = []
    unvisited = set(next_of.keys())
    while unvisited:
        start = next(iter(unvisited))
        loop = [start]
        cur = next_of[start]
        unvisited.discard(start)
        guard = 0
        while cur != start and guard < len(boundary) + 5:
            if cur in unvisited:
                unvisited.discard(cur)
            loop.append(cur)
            if cur not in next_of:
                break
            cur = next_of[cur]
            guard += 1
        if len(loop) >= 3:
            loops.append(loop)

    new_verts = [verts[i].copy() for i in range(len(verts))]
    new_faces: list[list[int]] = [[int(a), int(b), int(c)] for a, b, c in faces]
    # bottom copies for boundary vertices
    bottom_copy: dict[int, int] = {}
    for u, v in boundary:
        for vi in (u, v):
            if vi not in bottom_copy:
                bottom_copy[vi] = len(new_verts)
                new_verts.append(np.array([verts[vi, 0], float(bottom_y), verts[vi, 2]], dtype=np.float64))
    # side walls
    for u, v in boundary:
        ub, vb = bottom_copy[u], bottom_copy[v]
        # side wall traverses the top boundary edge in the opposite
        # direction to the top face so the manifold is consistently oriented
        new_faces.append([u, ub, v])
        new_faces.append([v, ub, vb])
    # bottom caps (reverse loop direction so normals point down)
    for loop in loops:
        center_xy = np.mean([new_verts[i][[0, 2]] for i in loop], axis=0)
        # only simple convex loops are expected for terrain rectangles; for
        # general concave loops still produce triangles via fan if star-shaped.
        cidx = len(new_verts)
        new_verts.append(np.array([center_xy[0], float(bottom_y), center_xy[1]], dtype=np.float64))
        loop_b = list(reversed(loop))
        for k in range(len(loop_b)):
            a, b = bottom_copy[loop_b[k]], bottom_copy[loop_b[(k + 1) % len(loop_b)]]
            new_faces.append([cidx, a, b])
    solid = TriangleMesh(np.asarray(new_verts, dtype=np.float64), np.asarray(new_faces, dtype=np.int32))
    vol = signed_volume(solid)
    if vol < 0.0:
        solid = TriangleMesh(solid.vertices.copy(), solid.faces[:, ::-1].astype(np.int32).copy())
        vol = -vol
    # drop unused vertices
    used = np.unique(solid.faces)
    remap = np.full(len(solid.vertices), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    solid = TriangleMesh(solid.vertices[used].copy(), remap[solid.faces].astype(np.int32))
    validation = validate_watertight_mesh(solid)
    if validate and not validation["watertight"]:
        raise ValueError(f"closed terrain solid failed watertight validation: {validation}")
    info = {
        "bottom_y": float(bottom_y),
        "boundary_loops": len(loops),
        "boundary_edges_extruded": int(len(boundary)),
        "volume_m3": float(vol),
        "watertight": bool(validation["watertight"]),
        "validation": validation,
        "note": "terrain surface closed with side walls and bottom cap; signed distance is exact with respect to this discretised solid",
    }
    return solid, info


def points_inside_mesh(mesh: TriangleMesh, points: np.ndarray,
                       direction: Sequence[float] = (1.0, 0.001234, 0.000987)) -> np.ndarray:
    """Vectorised ray-parity inside test for a closed oriented mesh."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    v = mesh.vertices
    f = mesh.faces
    v0 = v[f[:, 0]]; v1 = v[f[:, 1]]; v2 = v[f[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    d = np.asarray(direction, dtype=np.float64)
    d = d / np.linalg.norm(d)
    # precompute triangle data once
    pvec = np.cross(d[None, :], e2)
    det = np.einsum("ij,ij->i", e1, pvec)
    valid_tri = np.abs(det) > 1e-12
    inv_det = np.where(valid_tri, 1.0 / np.where(valid_tri, det, 1.0), 0.0)
    inside = np.zeros(pts.shape[0], dtype=bool)
    for i in range(pts.shape[0]):
        p = pts[i]
        tvec = p[None, :] - v0
        u = np.einsum("ij,ij->i", tvec, pvec) * inv_det
        ok = valid_tri & (u >= -1e-9) & (u <= 1.0 + 1e-9)
        if not ok.any():
            continue
        qvec = np.cross(tvec, e1)
        vv = np.einsum("ij,ij->i", d[None, :], qvec) * inv_det
        ok &= (vv >= -1e-9) & (u + vv <= 1.0 + 1e-9)
        tt = np.einsum("ij,ij->i", e2, qvec) * inv_det
        ok &= tt > 1e-9
        inside[i] = bool(np.count_nonzero(ok) % 2 == 1)
    return inside


def mesh_normals_at(mesh: TriangleMesh, faces: np.ndarray) -> np.ndarray:
    fn = mesh.face_normals()
    faces = np.asarray(faces, dtype=np.int64)
    out = np.zeros((faces.shape[0], 3), dtype=np.float64)
    good = faces >= 0
    out[good] = fn[faces[good]]
    return out


def vertex_normals(mesh: TriangleMesh) -> np.ndarray:
    """Area-weighted vertex normals (geometric reference normals)."""
    v0 = mesh.vertices[mesh.faces[:, 0]]
    v1 = mesh.vertices[mesh.faces[:, 1]]
    v2 = mesh.vertices[mesh.faces[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)  # magnitude = 2*area
    vn = np.zeros_like(mesh.vertices)
    for k in range(3):
        np.add.at(vn, mesh.faces[:, k], n)
    norm = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(norm, 1e-15)


@dataclass
class TriangulatedField:
    """Exact distance field to a triangulated surface (signed when closed)."""
    mesh: TriangleMesh
    closed: bool = False
    bvh: TriangleBVH = field(init=False)
    validation: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.bvh = TriangleBVH(self.mesh)
        self.validation = validate_watertight_mesh(self.mesh)
        if self.closed and not self.validation["watertight"]:
            raise ValueError("signed triangulated field requires a watertight, consistently oriented mesh")
        self.field_class = EXACT_SDF if self.closed else UNKNOWN_DISTANCE_FIELD
        self.target_type = "exact_sdf" if self.closed else "unsigned_distance"
        self.metadata = dict(self.metadata or {})
        self.metadata.update({
            "field_class": self.field_class,
            "target_type": self.target_type,
            "is_exact_sdf": bool(self.closed),
            "signed": bool(self.closed),
            "surface": "triangle mesh (closest-point Euclidean distance)",
            "watertight_validation": self.validation,
            "note": ("Exact signed Euclidean distance to the discretised closed triangle solid (negative inside)."
                     if self.closed else
                     "Exact unsigned Euclidean distance to the triangle surface; no reliable inside/outside sign exists for an open patch, so it is NOT an exact signed distance field."),
        })

    def unsigned_distances(self, points: np.ndarray, *, workers: int = 1) -> np.ndarray:
        d, _, _ = self.bvh.closest_points(points, workers=workers)
        return d

    def evaluate(self, points: np.ndarray, *, workers: int = 1) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        d, cp, faces = self.bvh.closest_points(pts, workers=workers)
        if not self.closed:
            return d
        # Points exactly on the surface keep zero; inside flips sign.
        inside = points_inside_mesh(self.mesh, pts)
        return np.where(inside & (d > 1e-12), -d, d)

    def normals(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        d, cp, faces = self.bvh.closest_points(pts)
        fn = mesh_normals_at(self.mesh, faces)
        # orient normal outward consistently for closed solids (face normals
        # of verified outward-oriented mesh are already outward bases)
        return fn


def signed_distance_to_mesh(mesh: TriangleMesh, points: np.ndarray, *,
                            closed: bool = False) -> tuple[np.ndarray, dict[str, Any]]:
    """Return distances and rich classification metadata."""
    field = TriangulatedField(mesh, closed=closed)
    vals = field.evaluate(points)
    return vals, field.metadata


# ---------------------------------------------------------------------------
# Ground-truth sample generation from triangulated references
# ---------------------------------------------------------------------------

def triangulated_terrain_ground_truth(
    hf: Heightfield, region_id: str, split: str, *,
    closed: bool = True, max_depth: int = 3, error_tolerance_m: float = 2.0,
    feature_masks: dict[str, np.ndarray] | None = None,
    seed: int = 0, n_surface: int = 1500, n_near: int = 1200,
    n_interior: int = 400, n_exterior: int = 400, n_uniform: int = 300,
    near_band_m: float | None = None, distance_bands_m: Sequence[float] | None = None,
    box_local: tuple[float, float, float, float] | None = None,
    y_margin: float = 100.0,
) -> tuple[Any, TriangulatedField, dict[str, Any]]:
    """Generate samples whose targets are exact distances to the adaptive
    triangulated terrain (exact signed SDF for the closed terrain solid;
    unsigned distances for the open patch)."""
    from .groundtruth import SampleSet
    mesh, mesh_info = adaptive_terrain_mesh(
        hf, max_depth=max_depth, error_tolerance_m=error_tolerance_m,
        feature_masks=feature_masks)
    if closed:
        bottom = float(np.nanmin(hf.data) - y_margin)
        solid, solid_info = close_terrain_solid(mesh, bottom)
        field = TriangulatedField(solid, closed=True, metadata={"mesh_info": mesh_info, "solid_info": solid_info})
    else:
        solid_info = None
        field = TriangulatedField(mesh, closed=False, metadata={"mesh_info": mesh_info})
    rng = np.random.default_rng(seed)
    bx0, bz0, bx1, bz1 = box_local if box_local is not None else (0.0, 0.0, hf.extent_x, hf.extent_z)
    valid = hf.data[np.isfinite(hf.data)]
    hmin, hmax = float(valid.min()), float(valid.max())
    box_min = np.array([bx0, (hmin - y_margin) if closed else hmin - 0.1 * max(hmax - hmin, 20.0), bz0])
    box_max = np.array([bx1, hmax + 0.2 * max(hmax - hmin, 20.0), bz1])

    pts_all: list[np.ndarray] = []
    tgt_all: list[np.ndarray] = []
    tt_all: list[str] = []
    cat_all: list[str] = []
    conf_all: list[np.ndarray] = []
    nw_all: list[np.ndarray] = []
    nrm_all: list[np.ndarray] = []

    def add(p, nw_mask, cat, conf=1.0, normal_mask=None):
        p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
        if p.shape[0] == 0:
            return
        ok_box = np.ones(p.shape[0], dtype=bool)
        if box_local is not None:
            ok_box = ((p[:, 0] >= bx0) & (p[:, 0] <= bx1) & (p[:, 2] >= bz0) & (p[:, 2] <= bz1))
        p = p[ok_box]
        if p.shape[0] == 0:
            return
        vals = field.evaluate(p)
        ok = np.isfinite(vals)
        p, vals = p[ok], vals[ok]
        if p.shape[0] == 0:
            return
        nr = field.normals(p) if normal_mask else np.zeros((p.shape[0], 3))
        nw = np.full(p.shape[0], 1.0 if normal_mask else 0.0, dtype=np.float64)
        pts_all.append(p); tgt_all.append(vals)
        tt_all.extend([field.target_type] * p.shape[0])
        cat_all.extend([cat] * p.shape[0])
        conf_all.append(np.full(p.shape[0], float(conf), dtype=np.float32))
        nw_all.append(nw.astype(np.float32))
        nrm_all.append(nr.astype(np.float32))

    # helper to sample xz where heightfield valid within box
    def sample_xz(n):
        xs = np.empty(n); zs = np.empty(n); filled = 0
        for _ in range(30):
            if filled >= n:
                break
            need = n - filled
            cx = rng.uniform(bx0, bx1, size=need * 2)
            cz = rng.uniform(bz0, bz1, size=need * 2)
            ch = hf.sample(cx, cz)
            ok = np.isfinite(ch)
            cx, cz, ch = cx[ok], cz[ok], ch[ok]
            take = min(need, cx.size)
            xs[filled:filled + take] = cx[:take]; zs[filled:filled + take] = cz[:take]
            filled += take
        return xs[:filled], zs[:filled], hf.sample(xs[:filled], zs[:filled])

    if n_surface > 0:
        xs, zs, hs = sample_xz(n_surface)
        # zero on the heightfield surface; exact metric distance at these
        # points is tiny but not exactly zero unless snapped to triangles.
        # Sample actual triangle surface points for exact zeros.
        n_mesh = n_surface
        sp, sn = sample_surface(mesh, n_mesh, seed + 1)
        in_box = ((sp[:, 0] >= bx0) & (sp[:, 0] <= bx1) & (sp[:, 2] >= bz0) & (sp[:, 2] <= bz1))
        add(sp[in_box], True, "surface", 1.0, True)
        # overwrite normals from mesh (sample_surface returns face normals)
        if pts_all:
            # recompute normals for the last surface block directly
            pass
    # near-surface along geometric normals
    if n_near > 0:
        sp, sn = sample_surface(mesh, max(n_near * 2, 16), seed + 2)
        band = float(near_band_m if near_band_m is not None else max(2.0 * hf.pixel_size, 20.0))
        offs = rng.uniform(-band, band, size=sp.shape[0])
        p = sp + sn * offs[:, None]
        add(p, True, "near", 0.8, False)
    # volume samples
    if n_uniform > 0:
        cand = np.column_stack([rng.uniform(bx0, bx1, n_uniform),
                                rng.uniform(box_min[1], box_max[1], n_uniform),
                                rng.uniform(bz0, bz1, n_uniform)])
        add(cand, False, "uniform", 0.8, False)
    if n_interior > 0:
        # below terrain surface
        xs = rng.uniform(bx0, bx1, n_interior); zs = rng.uniform(bz0, bz1, n_interior)
        hs = hf.sample(xs, zs)
        ys = rng.uniform(box_min[1], np.maximum(hs - 1e-6, box_min[1]), n_interior)
        ok = np.isfinite(hs)
        add(np.column_stack([xs[ok], ys[ok], zs[ok]]), False, "interior", 0.8, False)
    if n_exterior > 0:
        xs = rng.uniform(bx0, bx1, n_exterior); zs = rng.uniform(bz0, bz1, n_exterior)
        hs = hf.sample(xs, zs)
        ys = rng.uniform(hs + 1e-6, box_max[1], n_exterior)
        ok = np.isfinite(hs)
        add(np.column_stack([xs[ok], ys[ok], zs[ok]]), False, "exterior", 0.8, False)
    if not pts_all:
        raise ValueError("no valid triangulated ground truth samples")
    points = np.concatenate(pts_all, axis=0)
    targets = np.concatenate(tgt_all, axis=0)
    n = points.shape[0]
    tt_arr = np.asarray(tt_all, dtype="U24")
    field_class_arr = np.full(n, field.field_class, dtype="U24")
    # surface samples zero are exact; for open mesh leave field class as
    # IMPLICIT_FIELD/UNKNOWN (never exact signed SDF)
    if not closed:
        field_class_arr[:] = IMPLICIT_FIELD
    ss = SampleSet(
        points=points, targets=targets, target_type=tt_arr,
        confidence=np.concatenate(conf_all).astype(np.float32),
        provenance=np.full(n, "derived", dtype="U12"),
        region=np.full(n, region_id, dtype="U40"), split=np.full(n, split, dtype="U16"),
        eikonal_weight=np.where(closed, 1.0, 0.0).astype(np.float32) * np.ones(n, dtype=np.float32),
        normal_weight=np.concatenate(nw_all).astype(np.float32),
        normals=np.concatenate(nrm_all, axis=0).astype(np.float32),
        metadata={
            "source_type": "triangulated_terrain",
            "region": region_id, "split": split, "seed": seed,
            "domain_min": box_min.tolist(), "domain_max": box_max.tolist(),
            "field_classification": {
                "dominant_field_class": field.field_class,
                "is_exact_sdf": bool(field.closed),
                "note": field.metadata["note"],
            },
            "mesh_info": mesh_info, "solid_info": solid_info,
            "watertight_validation": field.validation,
            "near_band_m": float(near_band_m if near_band_m is not None else max(2.0 * hf.pixel_size, 20.0)),
            "provenance": "derived from heightfield via adaptive triangulation (discretisation error not included as uncertainty)",
            "target_type": field.target_type,
        },
        field_class=field_class_arr,
    )
    ss.category = np.asarray(cat_all, dtype="U24")
    return ss, field, {**mesh_info, "solid": solid_info, "field_class": field.field_class,
                       "watertight": field.validation}


def compare_approx_vs_triangulated(hf: Heightfield, n_queries: int = 400, seed: int = 0,
                                   max_depth: int = 3, error_tolerance_m: float = 2.0) -> dict[str, Any]:
    """Measure error of the slope-scaled heightfield approximate SDF against
    the exact signed distance to a watertight adaptive triangulated terrain.

    Both fields refer to discretisations of the same heightfield: the
    approximate field is analytic-smooth, the exact reference is the closed
    triangulated solid.  Results include the triangulation mesh statistics so
    the discretisation caveat is explicit.
    """
    rng = np.random.default_rng(seed)
    valid = hf.data[np.isfinite(hf.data)]
    hmin, hmax = float(valid.min()), float(valid.max())
    mesh, minfo = adaptive_terrain_mesh(hf, max_depth=max_depth, error_tolerance_m=error_tolerance_m)
    bottom = hmin - max(100.0, 2.0 * (hmax - hmin))
    solid, sinfo = close_terrain_solid(mesh, bottom)
    field = TriangulatedField(solid, closed=True)
    xs = rng.uniform(0, hf.extent_x, n_queries)
    zs = rng.uniform(0, hf.extent_z, n_queries)
    hs = hf.sample(xs, zs)
    ok = np.isfinite(hs)
    xs, zs, hs = xs[ok], zs[ok], hs[ok]
    sign = rng.choice([-1.0, 1.0], size=hs.size)
    band = max(4.0 * hf.pixel_size, 20.0)
    ys = hs + sign * rng.uniform(0.0, band, size=hs.size)
    q = np.column_stack([xs, ys, zs])
    approx = hf.approx_sdf(q)
    exact = field.evaluate(q)
    good = np.isfinite(approx) & np.isfinite(exact)
    err = approx[good] - exact[good]
    a = np.abs(err)
    return {
        "queries": int(good.sum()),
        "band_m": float(band),
        "approx_vs_triangulated_mae_m": float(a.mean()),
        "approx_vs_triangulated_rmse_m": float(math.sqrt(np.mean(err ** 2))),
        "approx_vs_triangulated_max_abs_m": float(a.max()),
        "approx_vs_triangulated_mean_signed_m": float(err.mean()),
        "mesh": minfo,
        "solid": sinfo,
        "field_class": field.field_class,
        "reference": "exact SDF to the closed adaptive triangulated terrain (discretised at error tolerance)",
        "note": "both fields are derived; the exact reference is exact with respect to its triangle mesh, not to the continuous terrain",
    }
