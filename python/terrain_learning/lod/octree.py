"""Adaptive Neural Octree (Python builder) with representation references,
interior-verified deduplication and .tslo binary serialisation compatible
with src/octree/NeuralOctree.cpp.

Format TSLO v1:
  16-byte prefix: magic "TSLO", uint32 version=1, uint32 flags=0,
                  uint32 header_len
  header JSON (UTF-8): format, version, representation, lipschitz, node_count,
                       domain_min, domain_max
  N x 96-byte node records:  <12f 4i 4B 7f>
      mn[3], size, corners[8], parent, firstChild, repKind, repRef,
      childMask, loD, flags, semantic, error, uncertainty, sampleCount,
      lipschitz, centerValue, reserved[2]
  N x 8 int32 children indices (-1 = none)
  32-byte SHA-256 of everything before it.
Corner order: bit2 = x, bit1 = y, bit0 = z (same as the engine's SDF lattice).
"""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

TSLO_MAGIC = b"TSLO"
TSLO_VERSION = 1
TSLO_VERSION_COMPACT = 2
NODE_RECORD = struct.Struct("<12f4i4B7f")
assert NODE_RECORD.size == 96
# Compact v2 node record omits the eight corner floats (stored once in the
# representation table and reconstructed via rep_ref/scale or overrides).
COMPACT_NODE_RECORD = struct.Struct("<4f4i4B7f")
assert COMPACT_NODE_RECORD.size == 64

REP_CORNER_SDF = 0
REP_NEURAL_REF = 1
REP_GRAPH_REF = 2
REP_LOCAL_RESIDUAL = 3
REP_HYBRID = 4

# Node flag bits (stored in the existing 1-byte flags field of TSLO v1).
FLAG_SUBDIVIDED = 1 << 0
FLAG_SHARED = 1 << 1
FLAG_CERTIFIED_EMPTY = 1 << 2
FLAG_UNCERTAIN = 1 << 3
FLAG_SURFACE_CONTAINING = 1 << 4
FLAG_FEATURE = 1 << 5


@dataclass
class OctreeNode:
    mn: np.ndarray
    size: float
    corners: np.ndarray            # (8,)
    parent: int = -1
    children: list[int] = field(default_factory=lambda: [-1] * 8)
    rep_kind: int = REP_NEURAL_REF
    rep_ref: int = 0
    lod: int = 0
    flags: int = 0
    semantic: int = 0
    error: float = 0.0
    uncertainty: float = 0.0
    sample_count: float = 0.0
    lipschitz: float = 0.0
    center_value: float = 0.0

    def is_leaf(self) -> bool:
        return all(c < 0 for c in self.children)


def _corner_points(node: OctreeNode) -> np.ndarray:
    h = node.size
    pts = np.empty((8, 3), dtype=np.float64)
    for c in range(8):
        pts[c, 0] = node.mn[0] + ((c >> 2) & 1) * h
        pts[c, 1] = node.mn[1] + ((c >> 1) & 1) * h
        pts[c, 2] = node.mn[2] + (c & 1) * h
    return pts


def _eval_corners(field: Callable[[np.ndarray], np.ndarray], mn: np.ndarray, size: float) -> np.ndarray:
    node = OctreeNode(mn=np.asarray(mn, dtype=np.float64), size=float(size), corners=np.zeros(8))
    pts = _corner_points(node)
    return np.asarray(field(pts), dtype=np.float64).reshape(8)


def _trilinear(corners: np.ndarray, lx: float, ly: float, lz: float) -> float:
    def at(x, y, z):
        return corners[(x << 2) | (y << 1) | z]
    x00 = at(0, 0, 0) * (1 - lx) + at(1, 0, 0) * lx
    x10 = at(0, 1, 0) * (1 - lx) + at(1, 1, 0) * lx
    x01 = at(0, 0, 1) * (1 - lx) + at(1, 0, 1) * lx
    x11 = at(0, 1, 1) * (1 - lx) + at(1, 1, 1) * lx
    y0 = x00 * (1 - ly) + x10 * ly
    y1 = x01 * (1 - ly) + x11 * ly
    return float(y0 * (1 - lz) + y1 * lz)


def space_type(corners: np.ndarray) -> int:
    finite = corners[np.isfinite(corners)]
    if finite.size == 0:
        return 0
    has_pos = bool(np.any(finite >= 0))
    has_neg = bool(np.any(finite < 0))
    if has_pos and has_neg:
        return 1
    return 0 if has_pos else 2


class NeuralOctree:
    def __init__(self) -> None:
        self.nodes: list[OctreeNode] = []
        self.domain_min = np.zeros(3)
        self.domain_max = np.zeros(3)
        self.representation = "neural_ref"
        self.lipschitz = 1.0
        self.dedup_stats: dict[str, Any] = {}
        self.build_stats: dict[str, Any] = {}
        self.shared_instances: list[dict[str, Any]] = []

    # ---- construction ----------------------------------------------------
    @staticmethod
    def node_depth(nodes: list[OctreeNode], idx: int) -> int:
        depth = 0
        p = nodes[idx].parent
        while p >= 0:
            depth += 1
            p = nodes[p].parent
        return depth

    def node_state(self, node: OctreeNode) -> str:
        """Explicit cell state derived from flags / signs."""
        if node.flags & FLAG_CERTIFIED_EMPTY:
            return "certified_empty"
        if node.flags & FLAG_SURFACE_CONTAINING:
            return "surface_containing"
        if node.flags & FLAG_UNCERTAIN:
            return "uncertain"
        finite = node.corners[np.isfinite(node.corners)]
        if finite.size and np.all(finite > 0):
            return "interior_positive_unverified"
        if finite.size and np.all(finite < 0):
            return "interior_negative_unverified"
        return "uncertain"

    def build_adaptive(self, field: Callable[[np.ndarray], np.ndarray],
                       domain_min, domain_max, *, max_depth: int = 4, node_budget: int = 1500,
                       error_threshold: float = 2.0, min_leaf_size: float = 20.0,
                       loD: int = 0, adaptive: bool = True, probes: int = 2,
                       rep_kind: int = REP_NEURAL_REF,
                       lipschitz_bound: float | None = None,
                       lipschitz_validated: bool = False,
                       safety_margin: float = 0.05,
                       certify_empty: bool = True,
                       refine_uncertain: bool = True,
                       gradient_threshold: float | None = None,
                       curvature_threshold: float | None = None,
                       feature_points: np.ndarray | None = None,
                       feature_radius_m: float = 0.0,
                       feature_weight: float = 1.0) -> "NeuralOctree":
        """Build an adaptive octree with multi-criteria refinement.

        Beyond corner/trilinear interpolation error, subdivision considers:
        gradient variation across faces, curvature/second-difference proxies,
        uncertainty (same-sign cells that cannot be certified empty), feature
        importance from optional feature points, and a Lipschitz empty-space
        certificate ``|D(c)| > (1 + margin) * L * (sqrt(3)/2) * side`` used
        *only* when ``lipschitz_validated`` is true and ``L`` is finite and
        positive.  Unvalidated bounds never certify emptiness; same-sign
        uncertified cells are flagged uncertain and receive extra sampling /
        subdivision while the node budget allows.
        """
        dmin = np.asarray(domain_min, dtype=np.float64)
        dmax = np.asarray(domain_max, dtype=np.float64)
        sizes = dmax - dmin
        if not np.allclose(sizes, sizes[0], rtol=1e-6):
            side = float(np.max(sizes))
            center = 0.5 * (dmin + dmax)
            dmin = center - 0.5 * side
            dmax = center + 0.5 * side
        self.domain_min, self.domain_max = dmin, dmax
        side = float(dmax[0] - dmin[0])
        L_valid = bool(lipschitz_validated and lipschitz_bound is not None and
                       math.isfinite(float(lipschitz_bound)) and float(lipschitz_bound) > 0.0)
        L = float(lipschitz_bound) if L_valid else 0.0
        feats = None
        if feature_points is not None:
            fp = np.asarray(feature_points, dtype=np.float64).reshape(-1, 3)
            if fp.shape[0] > 0 and feature_weight > 0.0:
                feats = fp
        self.feature_radius_m = float(feature_radius_m)
        self.feature_weight = float(feature_weight)

        root = OctreeNode(mn=dmin.copy(), size=side, corners=_eval_corners(field, dmin, side),
                          rep_kind=rep_kind, lod=loD)
        self.nodes = [root]
        P = max(1, int(probes))
        lin = np.array([i / (P + 1) for i in range(1, P + 1)], dtype=np.float64)
        probe_local = np.array([[i, j, k] for i in lin for j in lin for k in lin], dtype=np.float64)

        def feature_importance(center: np.ndarray, size: float) -> tuple[float, bool]:
            if feats is None:
                return 1.0, False
            # distance from cell center to nearest feature proposal
            d2 = np.sum((feats - center[None, :]) ** 2, axis=1)
            dmin_f = float(np.sqrt(d2.min()))
            radius = max(self.feature_radius_m, 0.25 * size, 1e-9)
            imp = 1.0 + self.feature_weight * math.exp(-dmin_f / radius)
            return float(imp), bool(imp > 1.05)

        def analyze(node: OctreeNode) -> dict[str, Any]:
            # interior probes: interpolation error and sign evidence
            if probe_local.shape[0]:
                pts = node.mn + probe_local * node.size
                actual = np.asarray(field(pts), dtype=np.float64).reshape(-1)
                interp = np.array([_trilinear(node.corners, float(lx), float(ly), float(lz))
                                   for lx, ly, lz in probe_local], dtype=np.float64)
                finite = np.isfinite(actual)
                interp_err = float(np.max(np.abs(actual[finite] - interp[finite]))) if finite.any() else float("inf")
                probe_vals = actual[finite]
                samples = max(1, int(finite.sum()))
            else:
                interp_err = 0.0
                probe_vals = np.array([], dtype=np.float64)
                samples = 0
            center = node.mn + 0.5 * node.size
            dc = float(np.asarray(field(center[None, :]), dtype=np.float64).reshape(-1)[0])
            node.center_value = dc
            all_vals = np.concatenate([node.corners[np.isfinite(node.corners)],
                                       probe_vals, np.array([dc]) if np.isfinite(dc) else np.array([])])
            has_pos = bool(np.any(all_vals > 0.0))
            has_neg = bool(np.any(all_vals < 0.0))
            sign_change = has_pos and has_neg
            # Lipschitz empty-space certificate (validated bounds only)
            r = 0.5 * math.sqrt(3.0) * node.size
            certified = False
            if certify_empty and L_valid and math.isfinite(dc):
                certified = abs(dc) > (1.0 + safety_margin) * L * r
            uncertain = (not sign_change) and (not certified)
            # gradient variation from face finite differences
            c = node.corners
            h = max(node.size, 1e-12)
            if np.all(np.isfinite(c)) and node.size > 0:
                # corners indexed bit2=x, bit1=y, bit0=z
                gx = np.array([c[((x + 1) << 2) | (y << 1) | z] - c[(x << 2) | (y << 1) | z]
                               for x in (0,) for y in (0, 1) for z in (0, 1)], dtype=np.float64) / h
                gy = np.array([c[(x << 2) | (1 << 1) | z] - c[(x << 2) | z]
                               for x in (0, 1) for z in (0, 1)], dtype=np.float64) / h
                gz = np.array([c[(x << 2) | (y << 1) | 1] - c[(x << 2) | (y << 1)]
                               for x in (0, 1) for y in (0, 1)], dtype=np.float64) / h
                gvar = float(max(np.ptp(gx), np.ptp(gy), np.ptp(gz)))
                # curvature proxy: differences of opposite face gradients / second differences
                curv = float(max(np.max(np.abs(np.diff(gx))), np.max(np.abs(np.diff(gy))), np.max(np.abs(np.diff(gz)))))
            else:
                gvar = float("inf")
                curv = float("inf")
            imp, is_feat = feature_importance(center, node.size)
            node.error = interp_err
            node.sample_count = float(8 + samples + 1)
            node.lipschitz = L if L_valid else 0.0
            node.uncertainty = 1.0 if uncertain else (0.0 if certified else 0.25)
            if is_feat:
                node.semantic = max(int(node.semantic), 1)
            # reset state bits before setting new ones
            node.flags &= ~(FLAG_CERTIFIED_EMPTY | FLAG_UNCERTAIN | FLAG_SURFACE_CONTAINING | FLAG_FEATURE)
            if certified:
                node.flags |= FLAG_CERTIFIED_EMPTY
            elif sign_change:
                node.flags |= FLAG_SURFACE_CONTAINING
            else:
                node.flags |= FLAG_UNCERTAIN
            if is_feat:
                node.flags |= FLAG_FEATURE
            return {"error": interp_err, "grad_var": gvar, "curvature": curv, "uncertain": uncertain,
                    "certified": certified, "sign_change": sign_change, "feature_importance": imp,
                    "center_value": dc}

        def priority_of(info: dict[str, Any]) -> float:
            # normalized criteria contributions; higher = split earlier under budget
            err_term = info["error"] / max(float(error_threshold), 1e-9) if adaptive else 1.0
            feat_term = (info["feature_importance"] - 1.0)
            unc_term = 1.0 if info["uncertain"] else 0.0
            grad_term = (info["grad_var"] / max(float(gradient_threshold), 1e-9)
                         if gradient_threshold is not None else 0.0)
            curv_term = (info["curvature"] / max(float(curvature_threshold), 1e-9)
                         if curvature_threshold is not None else 0.0)
            return (err_term + 0.75 * feat_term + 0.5 * unc_term + 0.5 * grad_term +
                    0.25 * curv_term + 0.1 * info["feature_importance"])

        info_root = analyze(root)
        heap: list[tuple[float, int, int, dict[str, Any]]] = [(-priority_of(info_root), 0, 0, info_root)]
        counter = 1
        processed = 0
        while heap and len(self.nodes) < node_budget:
            neg_prio, _, idx, info = heapq.heappop(heap)
            processed += 1
            node = self.nodes[idx]
            depth = self.node_depth(self.nodes, idx)
            if node.size <= min_leaf_size or depth >= max_depth:
                continue
            if info["certified"]:
                # valid Lipschitz certificate: provably no zero crossing inside
                continue
            if adaptive:
                feat = info["feature_importance"]
                want_split = info["error"] > float(error_threshold) / max(feat, 1.0)
                if gradient_threshold is not None and info["grad_var"] > float(gradient_threshold) / max(feat, 1.0):
                    want_split = True
                if curvature_threshold is not None and info["curvature"] > float(curvature_threshold) / max(feat, 1.0):
                    want_split = True
                if refine_uncertain and info["uncertain"]:
                    want_split = True
            else:
                want_split = (depth + 1 < max_depth)
            if not want_split or len(self.nodes) + 8 > node_budget:
                continue
            base = len(self.nodes)
            half = node.size * 0.5
            node.flags |= FLAG_SUBDIVIDED
            for c in range(8):
                cmn = node.mn + np.array([(c >> 2) & 1, (c >> 1) & 1, c & 1], dtype=np.float64) * half
                child = OctreeNode(mn=cmn, size=half, corners=_eval_corners(field, cmn, half),
                                   parent=idx, rep_kind=node.rep_kind, rep_ref=node.rep_ref,
                                   lod=min(loD + 1, 255))
                node.children[c] = base + c
                self.nodes.append(child)
            for c in range(8):
                cidx = base + c
                cinfo = analyze(self.nodes[cidx])
                heapq.heappush(heap, (-priority_of(cinfo), counter, cidx, cinfo))
                counter += 1
        # analyze leaves that were never popped (for accurate flags/state)
        for i, node in enumerate(self.nodes):
            if node.is_leaf() and not (node.flags & (FLAG_CERTIFIED_EMPTY | FLAG_UNCERTAIN | FLAG_SURFACE_CONTAINING)):
                analyze(node)
        states: dict[str, int] = {}
        for n in self.nodes:
            st = self.node_state(n)
            states[st] = states.get(st, 0) + 1
        self.build_stats = {"nodes": len(self.nodes), "leaves": self.leaf_count(),
                            "max_depth": self.max_depth(), "states": states,
                            "lipschitz_validated": L_valid,
                            "lipschitz_bound": L if L_valid else None,
                            "safety_margin": float(safety_margin)}
        return self

    # ---- safe deduplication ---------------------------------------------
    @staticmethod
    def _stencil_points(node: OctreeNode, S: int = 4) -> np.ndarray:
        lin = (np.arange(S) + 0.5) / S
        gx, gy, gz = np.meshgrid(lin, lin, lin, indexing="ij")
        local = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        return node.mn + local * node.size

    def _canonical_descriptor(self, node: OctreeNode, field) -> dict[str, Any]:
        """Normalised geometric fingerprint used for candidate bucketing.

        Values are divided by node size (translation and uniform-scale
        invariant); gradient/curvature statistics, occupancy topology, radial
        distribution and bounding volume are included.  The descriptor only
        proposes candidates; full geometric verification decides merges.
        """
        S = 4
        pts = self._stencil_points(node, S)
        vals = np.asarray(field(pts), dtype=np.float64).reshape(S, S, S)
        size = max(float(node.size), 1e-12)
        norm_vals = vals / size
        occ = vals < 0.0
        neg, trans = self._topology_signature(occ)
        # normalised gradient and curvature proxies from the stencil
        gy, gx, gz = np.gradient(norm_vals)
        gnorm = np.sqrt(gx * gx + gy * gy + gz * gz)
        lap = (np.gradient(gx, axis=0) + np.gradient(gy, axis=1) + np.gradient(gz, axis=2))
        # radial distribution of normalised |D| (rotation-invariant)
        grid = np.meshgrid(*[(np.arange(S) + 0.5) / S - 0.5] * 3, indexing="ij")
        radius = np.sqrt(grid[0] ** 2 + grid[1] ** 2 + grid[2] ** 2).reshape(-1)
        absn = np.abs(norm_vals).reshape(-1)
        order = np.argsort(radius)
        radial = absn[order]
        bins = np.array_split(radial, 4)
        radial_stats = np.array([float(np.mean(b)) if b.size else 0.0 for b in bins] +
                                [float(np.mean(gnorm)), float(np.std(gnorm)),
                                 float(np.mean(np.abs(lap))), float(np.mean(occ))], dtype=np.float64)
        vector = np.concatenate([norm_vals.reshape(-1), radial_stats,
                                 np.array([float(neg), float(trans), float(size)], dtype=np.float64)])
        return {"vals": vals, "norm_vals": norm_vals, "occ": occ, "topo": (neg, trans),
                "radial": radial_stats, "grad_norm": gnorm, "curvature": lap,
                "points": pts, "size": size, "vector": vector}

    @staticmethod
    def _rotation_group() -> list[np.ndarray]:
        """24 orientation-preserving cubic rotations (signed permutations)."""
        mats = []
        import itertools
        for perm in itertools.permutations(range(3)):
            for signs in itertools.product((-1, 1), repeat=3):
                P = np.zeros((3, 3), dtype=np.float64)
                for i, (j, sgn) in enumerate(zip(perm, signs)):
                    P[i, j] = float(sgn)
                if round(float(np.linalg.det(P))) == 1:
                    mats.append(P)
        return mats

    def _verify_candidate(self, node: OctreeNode, rep: dict[str, Any], field,
                          corner_tolerance: float, interior_tolerance: float,
                          allow_rotation: bool) -> tuple[bool, float, np.ndarray | None]:
        """Full geometric verification of a candidate bucket match.

        Supports exact translation/scale-normalised geometry and (optionally)
        cubic rotation equivalence.  Returns (matched, max_abs_diff, rotation).
        """
        size_a = max(float(node.size), 1e-12)
        size_b = max(float(rep["size"]), 1e-12)
        if abs(size_a - size_b) / max(size_a, size_b) > 1e-9:
            # scale equivalence: compare fields in physical metres on stencil
            # points of node evaluated against rep stencil in its own frame
            pass
        # corner values normalised by size (translation + uniform-scale invariant)
        corners_a = node.corners / size_a
        corners_b = rep["corners_norm"]
        if float(np.max(np.abs(corners_a - corners_b))) > corner_tolerance / max(size_a, size_b):
            if not allow_rotation:
                return False, float("inf"), None
        # interior values normalised by size (physical tolerance mapped to norm units)
        tol_norm = interior_tolerance / max(size_a, size_b) if interior_tolerance > 0 else 0.0
        diff_direct = float(np.max(np.abs(node_vals_norm := self._eval_stencil_norm(node, field) -
                                       rep["norm_vals"])))
        if rep["topo"] == self._topology_signature((self._eval_stencil(node, field) < 0.0)):
            if diff_direct <= tol_norm:
                return True, diff_direct * max(size_a, size_b), np.eye(3)
        if not allow_rotation:
            return False, diff_direct * max(size_a, size_b), None
        # try cubic rotations: rotate query stencil points about node centre and
        # compare against rep stencil points about rep centre (normalised field)
        S = 4
        lin = (np.arange(S) + 0.5) / S - 0.5
        gx, gy, gz = np.meshgrid(lin, lin, lin, indexing="ij")
        local = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)  # in [-0.5, 0.5]
        center_a = node.mn + 0.5 * node.size
        center_b = rep["center"]
        # sample rep field on its local stencil in rep coordinates (world field)
        rep_pts = rep["center"] + local * rep["size"]
        rep_norm = np.asarray(field(rep_pts), dtype=np.float64).reshape(-1) / size_b
        best_diff = float("inf")
        best_R = None
        for R in self._rotation_group():
            # node local point -> world; rotate normalized local offset by R
            world = center_a + (local @ R.T) * node.size
            vals = np.asarray(field(world), dtype=np.float64).reshape(-1) / size_a
            d = float(np.max(np.abs(vals - rep_norm)))
            if d < best_diff:
                best_diff = d
                best_R = R
        if best_diff <= tol_norm:
            return True, best_diff * max(size_a, size_b), best_R
        return False, min(diff_direct, best_diff) * max(size_a, size_b), None

    def _eval_stencil(self, node: OctreeNode, field, S: int = 4) -> np.ndarray:
        return np.asarray(field(self._stencil_points(node, S)), dtype=np.float64).reshape(S, S, S)

    def _eval_stencil_norm(self, node: OctreeNode, field, S: int = 4) -> np.ndarray:
        return self._eval_stencil(node, field, S) / max(float(node.size), 1e-12)

    @staticmethod
    def _topology_signature(occ: np.ndarray) -> tuple[int, int]:
        neg = int(occ.sum())
        trans = 0
        trans += int(np.sum(occ[:-1, :, :] != occ[1:, :, :]))
        trans += int(np.sum(occ[:, :-1, :] != occ[:, 1:, :]))
        trans += int(np.sum(occ[:, :, :-1] != occ[:, :, 1:]))
        return neg, trans

    def deduplicate(self, field: Callable[[np.ndarray], np.ndarray], corner_tolerance: float = 1e-4,
                    interior_tolerance: float = 1e-3, *, descriptor_mode: str = "corner",
                    allow_rotation: bool = False, bucket_tolerance: float | None = None) -> dict[str, Any]:
        """Deduplicate leaf representations with bucketed candidate lookup.

        ``descriptor_mode="corner"`` (default, backward compatible) buckets by
        quantised corner samples and verifies interior stencil values/topology.
        ``descriptor_mode="canonical"`` uses translation/scale-normalised
        geometric descriptors (and optional cubic rotation verification).
        Hash buckets only propose candidates; full geometric verification
        decides merges.  No dataclass field or TSLO record is broken: shared
        instances are recorded in the TSLO header metadata.
        """
        if descriptor_mode not in ("corner", "canonical"):
            raise ValueError(f"unknown descriptor_mode: {descriptor_mode}")
        reps: list[dict[str, Any]] = []
        buckets: dict[tuple, list[int]] = {}
        self.shared_instances = []
        candidates = merged = rejected_interior = bucket_lookups = bucket_false = 0
        max_diff_merged = 0.0
        max_geom_error = 0.0
        tol_c = max(float(corner_tolerance), 1e-12)
        bucket_step = float(bucket_tolerance) if bucket_tolerance is not None else tol_c * 4.0
        for node_idx, node in enumerate(self.nodes):
            if not node.is_leaf() or (node.flags & FLAG_SHARED):
                continue
            candidates += 1
            desc = self._canonical_descriptor(node, field)
            sig = desc["vals"]
            topo = desc["topo"]
            if descriptor_mode == "corner":
                # compact bucket key on quantised corners (rounded); candidates
                # still verified on full stencil + topology.
                qc = np.round(node.corners / max(bucket_step, 1e-12)).astype(np.int64)
                key = tuple(int(v) for v in qc.tolist())
            else:
                # canonical bucket key: sorted normalised corners (invariant to
                # translation, uniform scale and cubic rotations).  Interior
                # values / radial statistics are verified afterwards, so small
                # interior perturbations still share a bucket.
                step = max(bucket_step, 1e-12)
                cn = np.sort(node.corners / max(node.size, 1e-12))
                q = np.round(cn / step).astype(np.int64)
                key = tuple(int(v) for v in q.tolist())
            candidate_indices = buckets.get(key, [])
            matched = -1
            match_diff = 0.0
            match_rot = None
            corners_any = False
            for ri in candidate_indices:
                bucket_lookups += 1
                rep = reps[ri]
                if descriptor_mode == "corner":
                    # legacy semantics: physical corner values equal + interior
                    corners_match = bool(np.allclose(rep["corners"], node.corners, atol=corner_tolerance, rtol=0.0))
                    if not corners_match:
                        bucket_false += 1
                        continue
                    corners_any = True
                    diff = float(np.max(np.abs(sig - rep["sig"])))
                    if diff <= interior_tolerance and topo == rep["topo"]:
                        matched = rep["ref"]
                        match_diff = diff
                        break
                else:
                    matched_ok, diff, rot = self._verify_candidate(
                        node, rep, field, corner_tolerance, interior_tolerance, allow_rotation)
                    if matched_ok:
                        matched = rep["ref"]
                        match_diff = diff
                        match_rot = rot
                        break
                    else:
                        bucket_false += 1
                        if np.allclose(rep["corners"], node.corners, atol=corner_tolerance, rtol=0.0):
                            corners_any = True
            if matched >= 0:
                node.rep_ref = matched
                node.flags |= FLAG_SHARED
                merged += 1
                max_diff_merged = max(max_diff_merged, match_diff)
                max_geom_error = max(max_geom_error, match_diff)
                rep = reps[matched]
                R = np.eye(3) if match_rot is None else np.asarray(match_rot, dtype=np.float64)
                self.shared_instances.append({
                    "node_index": int(node_idx), "rep_ref": int(matched),
                    "rep_node": int(rep["node_index"]),
                    "translation_m": (node.mn + 0.5 * node.size - (rep["center"])).tolist(),
                    "scale": float(node.size / max(rep["size"], 1e-12)),
                    "rotation": R.tolist(),
                    "geometric_error_m": float(match_diff),
                })
            else:
                if corners_any:
                    rejected_interior += 1
                ref_index = len(reps)
                node.rep_ref = ref_index
                rep = {"ref": ref_index, "node_index": int(node_idx), "corners": node.corners.copy(),
                       "corners_norm": node.corners / max(float(node.size), 1e-12),
                       "sig": sig, "vals": desc["vals"], "norm_vals": desc["norm_vals"],
                       "topo": topo, "radial": desc["radial"], "size": float(node.size),
                       "center": node.mn + 0.5 * node.size}
                reps.append(rep)
                buckets.setdefault(key, []).append(ref_index)
        self.dedup_stats = {
            "candidates": candidates, "merged": merged,
            "rejected_interior_mismatch": rejected_interior,
            "unique_representations": len(reps),
            "max_merged_interior_difference": max_diff_merged,
            "max_merged_geometric_error_m": max_geom_error,
            "descriptor_mode": descriptor_mode,
            "allow_rotation": bool(allow_rotation),
            "lookup": "bucketed",
            "bucket_count": len(buckets),
            "bucket_lookups": bucket_lookups,
            "bucket_false_candidates": bucket_false,
            "shared_instances": len(self.shared_instances),
            "sharing_ratio": float(merged / max(candidates, 1)),
        }
        return self.dedup_stats

    def compression_report(self) -> dict[str, Any]:
        """Holistic deduplication/compression report (no file format changes)."""
        leaves = self.leaf_count()
        unique = int(self.dedup_stats.get("unique_representations", leaves))
        record_bytes = NODE_RECORD.size + 32  # node record + child index array
        original = leaves * record_bytes
        compressed_estimate = unique * record_bytes + len(self.shared_instances) * 8 * 12
        return {
            "leaf_count": leaves, "unique_representations": unique,
            "shared_instances": int(self.dedup_stats.get("shared_instances", 0)),
            "original_representation_estimate_bytes": int(original),
            "compressed_representation_estimate_bytes": int(compressed_estimate),
            "estimated_compression_ratio": float(original / max(compressed_estimate, 1)),
            "geometric_error": float(self.dedup_stats.get("max_merged_geometric_error_m", 0.0)),
            "interior_error": float(self.dedup_stats.get("max_merged_interior_difference", 0.0)),
            "dedup_stats": dict(self.dedup_stats),
            "note": ("TSLO v1 records remain fully backward compatible; compact TSLO v2 "
                     "(to_bytes(compact=True)/save(..., compact=True)) stores one normalized corner "
                     "representation per non-shared node and reconstructs shared leaves by rep_ref/scale."),
        }

    # ---- queries ---------------------------------------------------------
    def leaf_count(self) -> int:
        return sum(1 for n in self.nodes if n.is_leaf())

    def max_depth(self) -> int:
        best = 0
        for n in self.nodes:
            d = 0
            p = n.parent
            while p >= 0:
                d += 1
                p = self.nodes[p].parent
            best = max(best, d)
        return best

    def node_corners(self, idx: int) -> np.ndarray:
        return self.nodes[idx].corners.copy()

    # ---- runtime evaluation ---------------------------------------------
    def eval_trilinear(self, points, chunk: int = 4096) -> np.ndarray:
        """Evaluate the octree piecewise-trilinear field at world points."""
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        out = np.full(p.shape[0], np.nan, dtype=np.float64)
        if not self.nodes:
            return out
        for s in range(0, p.shape[0], chunk):
            q = p[s:s + chunk]
            for row, pt in enumerate(q):
                idx = 0
                for _ in range(64):
                    node = self.nodes[idx]
                    if node.is_leaf():
                        if node.size <= 0:
                            break
                        mn = node.mn
                        if not np.all(np.isfinite(node.corners)):
                            break
                        lx = float(np.clip((pt[0] - mn[0]) / node.size, 0.0, 1.0))
                        ly = float(np.clip((pt[1] - mn[1]) / node.size, 0.0, 1.0))
                        lz = float(np.clip((pt[2] - mn[2]) / node.size, 0.0, 1.0))
                        # only accept points inside the root domain
                        rx, ry, rz = pt[0] - self.domain_min[0], pt[1] - self.domain_min[1], pt[2] - self.domain_min[2]
                        span = self.domain_max - self.domain_min
                        if np.all(rx >= -1e-9) and np.all(rx <= span[0] + 1e-9) and np.all(ry >= -1e-9) and np.all(ry <= span[1] + 1e-9) and np.all(rz >= -1e-9) and np.all(rz <= span[2] + 1e-9):
                            out[s + row] = _trilinear(node.corners, lx, ly, lz)
                        break
                    bx = 1 if pt[0] >= node.mn[0] + 0.5 * node.size else 0
                    by = 1 if pt[1] >= node.mn[1] + 0.5 * node.size else 0
                    bz = 1 if pt[2] >= node.mn[2] + 0.5 * node.size else 0
                    child = node.children[(bx << 2) | (by << 1) | bz]
                    if child < 0 or child >= len(self.nodes):
                        break
                    idx = child
        return out

    # ---- serialisation ---------------------------------------------------
    def to_bytes(self, compact: bool = False) -> bytes:
        if compact:
            return self._to_bytes_compact()
        header = {
            "format": "TSLO", "version": TSLO_VERSION, "representation": self.representation,
            "lipschitz": float(self.lipschitz), "node_count": len(self.nodes),
            "domain_min": [float(v) for v in self.domain_min], "domain_max": [float(v) for v in self.domain_max],
            "dedup": self.dedup_stats,
            "build": self.build_stats,
            "shared_instances": self.shared_instances,
        }
        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        out = bytearray()
        out += TSLO_MAGIC
        out += struct.pack("<II", TSLO_VERSION, 0)
        out += struct.pack("<I", len(header_bytes))
        out += header_bytes
        for node in self.nodes:
            mask = 0
            for c in range(8):
                if node.children[c] >= 0:
                    mask |= 1 << c
            rec = NODE_RECORD.pack(
                float(node.mn[0]), float(node.mn[1]), float(node.mn[2]), float(node.size),
                *[float(v) for v in node.corners],
                int(node.parent), int(node.children[0]), int(node.rep_kind), int(node.rep_ref),
                int(mask), int(node.lod & 0xFF), int(node.flags & 0xFF), int(node.semantic & 0xFF),
                float(node.error), float(node.uncertainty), float(node.sample_count), float(node.lipschitz),
                float(node.center_value), 0.0, 0.0,
            )
            out += rec
        for node in self.nodes:
            out += struct.pack("<8i", *[int(c) for c in node.children])
        out += hashlib.sha256(bytes(out)).digest()
        return bytes(out)

    def _to_bytes_compact(self) -> bytes:
        n = len(self.nodes)
        shared_leaf = [bool(node.is_leaf() and (node.flags & FLAG_SHARED)) for node in self.nodes]
        unique_leaf_nodes = [i for i, node in enumerate(self.nodes) if node.is_leaf() and not shared_leaf[i]]
        if any((not shared_leaf[i]) and node.is_leaf() for i, node in enumerate(self.nodes)):
            pass
        # corner table entries for every non-shared node (internal + unique leaves)
        corner_table: list[np.ndarray] = []
        entry_of_node: dict[int, int] = {}
        for i, node in enumerate(self.nodes):
            if shared_leaf[i]:
                continue
            entry_of_node[i] = len(corner_table)
            size = max(float(node.size), 1e-12)
            corner_table.append(np.asarray(node.corners, dtype=np.float64) / size)
        overrides: list[tuple[int, np.ndarray]] = []
        for i, node in enumerate(self.nodes):
            if not shared_leaf[i]:
                continue
            if not (0 <= int(node.rep_ref) < len(unique_leaf_nodes)):
                overrides.append((i, np.asarray(node.corners, dtype=np.float64)))
                continue
            rep_node = self.nodes[unique_leaf_nodes[int(node.rep_ref)]]
            rep_norm = np.asarray(rep_node.corners, dtype=np.float64) / max(float(rep_node.size), 1e-12)
            approx = rep_norm * float(node.size)
            if not np.allclose(approx, node.corners, atol=1e-5 * max(1.0, float(node.size)), rtol=1e-5):
                overrides.append((i, np.asarray(node.corners, dtype=np.float64)))
        header = {
            "format": "TSLO", "version": TSLO_VERSION_COMPACT, "compact": True,
            "representation": self.representation, "lipschitz": float(self.lipschitz),
            "node_count": n, "representation_count": len(corner_table),
            "corner_override_count": len(overrides),
            "domain_min": [float(v) for v in self.domain_min],
            "domain_max": [float(v) for v in self.domain_max],
            "dedup": self.dedup_stats, "build": self.build_stats,
            "shared_instances": self.shared_instances,
        }
        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        out = bytearray()
        out += TSLO_MAGIC
        out += struct.pack("<II", TSLO_VERSION_COMPACT, 0)
        out += struct.pack("<I", len(header_bytes))
        out += header_bytes
        for node in self.nodes:
            mask = 0
            for c in range(8):
                if node.children[c] >= 0:
                    mask |= 1 << c
            out += COMPACT_NODE_RECORD.pack(
                float(node.mn[0]), float(node.mn[1]), float(node.mn[2]), float(node.size),
                int(node.parent), int(node.children[0]), int(node.rep_kind), int(node.rep_ref),
                int(mask), int(node.lod & 0xFF), int(node.flags & 0xFF), int(node.semantic & 0xFF),
                float(node.error), float(node.uncertainty), float(node.sample_count), float(node.lipschitz),
                float(node.center_value), 0.0, 0.0,
            )
        for node in self.nodes:
            out += struct.pack("<8i", *[int(c) for c in node.children])
        for entry in corner_table:
            out += struct.pack("<8f", *[float(v) for v in entry])
        for node_idx, corners in overrides:
            out += struct.pack("<i8f", int(node_idx), *[float(v) for v in corners])
        out += hashlib.sha256(bytes(out)).digest()
        return bytes(out)

    def save(self, path: str | Path, compact: bool = False) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.to_bytes(compact=compact))
        return p

    @classmethod
    def from_bytes(cls, raw: bytes) -> "NeuralOctree":
        if len(raw) < 16 + 32 or raw[:4] != TSLO_MAGIC:
            raise ValueError("bad TSLO file")
        version, _flags, header_len = struct.unpack_from("<III", raw, 4)
        if version not in (TSLO_VERSION, TSLO_VERSION_COMPACT):
            raise ValueError("unsupported TSLO version")
        if hashlib.sha256(raw[:-32]).digest() != raw[-32:]:
            raise ValueError("TSLO checksum mismatch")
        if header_len <= 0 or 16 + header_len + 32 > len(raw):
            raise ValueError("invalid TSLO header length")
        header = json.loads(raw[16:16 + header_len].decode("utf-8"))
        n = int(header["node_count"])
        if n <= 0:
            raise ValueError("invalid TSLO node count")
        pos = 16 + header_len
        tree = cls()
        tree.domain_min = np.asarray(header["domain_min"], dtype=np.float64)
        tree.domain_max = np.asarray(header["domain_max"], dtype=np.float64)
        tree.representation = header.get("representation", "neural_ref")
        tree.lipschitz = float(header.get("lipschitz", 1.0))
        tree.dedup_stats = header.get("dedup", {}) or {}
        tree.build_stats = header.get("build", {}) or {}
        tree.shared_instances = list(header.get("shared_instances", []))
        body_end = len(raw) - 32
        if version == TSLO_VERSION:
            if pos + n * (NODE_RECORD.size + 32) > body_end:
                raise ValueError("truncated TSLO payload")
            for _ in range(n):
                vals = NODE_RECORD.unpack_from(raw, pos)
                pos += NODE_RECORD.size
                mn = np.array(vals[0:3], dtype=np.float64)
                size = float(vals[3])
                corners = np.array(vals[4:12], dtype=np.float64)
                parent, first_child, rep_kind, rep_ref = (int(v) for v in vals[12:16])
                mask, lod, flags, semantic = (int(v) for v in vals[16:20])
                error, unc, sc, lip, cv = (float(v) for v in vals[20:25])
                tree.nodes.append(OctreeNode(mn=mn, size=size, corners=corners, parent=parent,
                                             rep_kind=rep_kind, rep_ref=rep_ref, lod=lod, flags=flags,
                                             semantic=semantic, error=error, uncertainty=unc,
                                             sample_count=sc, lipschitz=lip, center_value=cv))
            for i in range(n):
                if pos + 32 > body_end:
                    raise ValueError("truncated TSLO children")
                children = list(struct.unpack_from("<8i", raw, pos))
                pos += 32
                tree.nodes[i].children = children
            return tree
        # ---- compact v2 ----
        R = int(header.get("representation_count", -1))
        O = int(header.get("corner_override_count", 0))
        if R < 0 or O < 0 or R > n:
            raise ValueError("invalid compact TSLO counts")
        needed = n * COMPACT_NODE_RECORD.size + n * 32 + R * 32 + O * 36
        if pos + needed != body_end:
            raise ValueError("compact TSLO payload size mismatch")
        for _ in range(n):
            vals = COMPACT_NODE_RECORD.unpack_from(raw, pos)
            pos += COMPACT_NODE_RECORD.size
            mn = np.array(vals[0:3], dtype=np.float64)
            size = float(vals[3])
            parent, first_child, rep_kind, rep_ref = (int(v) for v in vals[4:8])
            mask, lod, flags, semantic = (int(v) for v in vals[8:12])
            error, unc, sc, lip, cv = (float(v) for v in vals[12:17])
            tree.nodes.append(OctreeNode(mn=mn, size=size, corners=np.zeros(8), parent=parent,
                                         rep_kind=rep_kind, rep_ref=rep_ref, lod=lod, flags=flags,
                                         semantic=semantic, error=error, uncertainty=unc,
                                         sample_count=sc, lipschitz=lip, center_value=cv))
        for i in range(n):
            children = list(struct.unpack_from("<8i", raw, pos))
            pos += 32
            tree.nodes[i].children = children
        table = np.frombuffer(raw, dtype="<f4", count=R * 8, offset=pos).reshape(R, 8).astype(np.float64)
        pos += R * 32
        override_map: dict[int, np.ndarray] = {}
        for _ in range(O):
            vals = struct.unpack_from("<i8f", raw, pos)
            pos += 36
            idx = int(vals[0])
            if not (0 <= idx < n):
                raise ValueError("compact TSLO override index out of range")
            override_map[idx] = np.array(vals[1:9], dtype=np.float64)
        shared_leaf = [bool(node.is_leaf() and (node.flags & FLAG_SHARED)) for node in tree.nodes]
        unique_leaf_nodes = [i for i, node in enumerate(tree.nodes) if node.is_leaf() and not shared_leaf[i]]
        entry_of_node: dict[int, int] = {}
        next_entry = 0
        for i, node in enumerate(tree.nodes):
            if shared_leaf[i]:
                continue
            if next_entry >= R:
                raise ValueError("compact TSLO corner table too small")
            entry_of_node[i] = next_entry
            node.corners = table[next_entry] * float(node.size)
            next_entry += 1
        if next_entry != R:
            raise ValueError("compact TSLO corner table count mismatch")
        for i, node in enumerate(tree.nodes):
            if not shared_leaf[i]:
                if i in override_map:
                    raise ValueError("override for a non-shared node")
                continue
            if i in override_map:
                node.corners = override_map[i].copy()
                continue
            if not (0 <= int(node.rep_ref) < len(unique_leaf_nodes)):
                raise ValueError("compact TSLO shared leaf has invalid rep_ref and no override")
            rep_node_idx = unique_leaf_nodes[int(node.rep_ref)]
            rep_entry = entry_of_node[rep_node_idx]
            node.corners = table[rep_entry] * float(node.size)
        if any(nodes.corners is None for nodes in tree.nodes):
            raise ValueError("compact TSLO reconstruction failed")
        return tree

    @classmethod
    def load(cls, path: str | Path) -> "NeuralOctree":
        return cls.from_bytes(Path(path).read_bytes())


def build_octree_for_model(model, *, max_depth: int = 4, node_budget: int = 1200,
                           error_threshold: float = 2.0, min_leaf_size: float = 20.0,
                           loD: int = 0, deduplicate: bool = True, field=None,
                           refine_uncertain: bool = True, gradient_threshold: float | None = None,
                           curvature_threshold: float | None = None,
                           feature_points=None, feature_radius_m: float = 0.0,
                           feature_weight: float = 1.0,
                           lipschitz_validated: bool | None = None) -> NeuralOctree:
    """Build an adaptive neural octree for a learned model and deduplicate
    leaf representations with interior verification."""
    from ..training.metrics import eval_model
    eval_fn = field or (lambda p: eval_model(model, p))
    tree = NeuralOctree()
    kind = getattr(model, "kind", "neural_ref")
    tree.representation = kind
    lip = 1.0
    if hasattr(model, "analytic_lipschitz_bound"):
        lip = float(model.analytic_lipschitz_bound())
    elif hasattr(model, "lipschitz_bound"):
        lip = float(model.lipschitz_bound())
    tree.lipschitz = lip
    if lipschitz_validated is None:
        # Only the pure neural analytic bound is exported as guaranteed=true;
        # hybrid/symbolic manifests are unvalidated by design.
        lipschitz_validated = (kind == "neural_mlp" and hasattr(model, "analytic_lipschitz_bound"))
    tree.build_adaptive(eval_fn, model.bounds_min, model.bounds_max, max_depth=max_depth,
                        node_budget=node_budget, error_threshold=error_threshold,
                        min_leaf_size=min_leaf_size, loD=loD,
                        rep_kind=REP_HYBRID if kind == "hybrid" else (REP_GRAPH_REF if kind == "symbolic_graph" else REP_NEURAL_REF),
                        lipschitz_bound=lip, lipschitz_validated=bool(lipschitz_validated),
                        refine_uncertain=refine_uncertain, gradient_threshold=gradient_threshold,
                        curvature_threshold=curvature_threshold, feature_points=feature_points,
                        feature_radius_m=feature_radius_m, feature_weight=feature_weight)
    if deduplicate:
        tree.deduplicate(eval_fn)
    return tree
