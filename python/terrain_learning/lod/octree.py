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
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

TSLO_MAGIC = b"TSLO"
TSLO_VERSION = 1
NODE_RECORD = struct.Struct("<12f4i4B7f")
assert NODE_RECORD.size == 96

REP_CORNER_SDF = 0
REP_NEURAL_REF = 1
REP_GRAPH_REF = 2
REP_LOCAL_RESIDUAL = 3
REP_HYBRID = 4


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

    # ---- construction ----------------------------------------------------
    def build_adaptive(self, field: Callable[[np.ndarray], np.ndarray],
                       domain_min, domain_max, *, max_depth: int = 4, node_budget: int = 1500,
                       error_threshold: float = 2.0, min_leaf_size: float = 20.0,
                       loD: int = 0, adaptive: bool = True, probes: int = 2,
                       rep_kind: int = REP_NEURAL_REF) -> "NeuralOctree":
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
        root = OctreeNode(mn=dmin.copy(), size=side, corners=_eval_corners(field, dmin, side),
                          rep_kind=rep_kind, lod=loD)
        self.nodes = [root]
        head = 0
        while head < len(self.nodes) and len(self.nodes) < node_budget:
            idx = head
            head += 1
            node = self.nodes[idx]
            depth = 0
            p = node.parent
            while p >= 0:
                depth += 1
                p = self.nodes[p].parent
            if node.size <= min_leaf_size or depth >= max_depth:
                continue
            P = max(1, int(probes))
            max_err = 0.0
            for i in range(1, P + 1):
                for j in range(1, P + 1):
                    for k in range(1, P + 1):
                        lx, ly, lz = i / (P + 1), j / (P + 1), k / (P + 1)
                        pt = node.mn + np.array([lx, ly, lz]) * node.size
                        actual = float(np.asarray(field(pt[None, :]), dtype=np.float64).reshape(-1)[0])
                        max_err = max(max_err, abs(actual - _trilinear(node.corners, lx, ly, lz)))
            node.error = float(max_err)
            want_split = (max_err > error_threshold) if adaptive else (depth + 1 < max_depth)
            if not want_split or len(self.nodes) + 8 > node_budget:
                continue
            base = len(self.nodes)
            half = node.size * 0.5
            for c in range(8):
                cmn = node.mn + np.array([(c >> 2) & 1, (c >> 1) & 1, c & 1], dtype=np.float64) * half
                child = OctreeNode(mn=cmn, size=half, corners=_eval_corners(field, cmn, half),
                                   parent=idx, rep_kind=node.rep_kind, rep_ref=node.rep_ref,
                                   lod=min(loD + 1, 255))
                node.children[c] = base + c
                self.nodes.append(child)
            node.flags |= 1
        return self

    # ---- safe deduplication ---------------------------------------------
    def _interior_signature(self, node: OctreeNode, field) -> tuple[np.ndarray, np.ndarray]:
        S = 4
        lin = (np.arange(S) + 0.5) / S
        gx, gy, gz = np.meshgrid(lin, lin, lin, indexing="ij")
        local = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        pts = node.mn + local * node.size
        vals = np.asarray(field(pts), dtype=np.float64).reshape(S, S, S)
        occ = vals < 0.0
        return vals, occ

    @staticmethod
    def _topology_signature(occ: np.ndarray) -> tuple[int, int]:
        neg = int(occ.sum())
        trans = 0
        trans += int(np.sum(occ[:-1, :, :] != occ[1:, :, :]))
        trans += int(np.sum(occ[:, :-1, :] != occ[:, 1:, :]))
        trans += int(np.sum(occ[:, :, :-1] != occ[:, :, 1:]))
        return neg, trans

    def deduplicate(self, field: Callable[[np.ndarray], np.ndarray], corner_tolerance: float = 1e-4,
                    interior_tolerance: float = 1e-3) -> dict[str, Any]:
        reps: list[dict[str, Any]] = []
        candidates = merged = rejected_interior = 0
        max_diff_merged = 0.0
        for node in self.nodes:
            if not node.is_leaf() or (node.flags & 2):
                continue
            candidates += 1
            sig, occ = self._interior_signature(node, field)
            topo = self._topology_signature(occ)
            matched = -1
            corners_matched = False
            for rep in reps:
                if not np.allclose(rep["corners"], node.corners, atol=corner_tolerance, rtol=0.0):
                    continue
                corners_matched = True
                diff = float(np.max(np.abs(sig - rep["sig"])))
                if diff <= interior_tolerance and topo == rep["topo"]:
                    matched = rep["ref"]
                    max_diff_merged = max(max_diff_merged, diff)
                    break
            if matched >= 0:
                node.rep_ref = matched
                node.flags |= 2
                merged += 1
            else:
                if corners_matched:
                    rejected_interior += 1
                node.rep_ref = len(reps)
                reps.append({"ref": len(reps), "corners": node.corners.copy(), "sig": sig, "topo": topo})
        self.dedup_stats = {
            "candidates": candidates, "merged": merged, "rejected_interior_mismatch": rejected_interior,
            "unique_representations": len(reps), "max_merged_interior_difference": max_diff_merged,
        }
        return self.dedup_stats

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

    # ---- serialisation ---------------------------------------------------
    def to_bytes(self) -> bytes:
        header = {
            "format": "TSLO", "version": TSLO_VERSION, "representation": self.representation,
            "lipschitz": float(self.lipschitz), "node_count": len(self.nodes),
            "domain_min": [float(v) for v in self.domain_min], "domain_max": [float(v) for v in self.domain_max],
            "dedup": self.dedup_stats,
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

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.to_bytes())
        return p

    @classmethod
    def from_bytes(cls, raw: bytes) -> "NeuralOctree":
        if len(raw) < 16 + 32 or raw[:4] != TSLO_MAGIC:
            raise ValueError("bad TSLO file")
        version, _flags, header_len = struct.unpack_from("<III", raw, 4)
        if version != TSLO_VERSION:
            raise ValueError("unsupported TSLO version")
        if hashlib.sha256(raw[:-32]).digest() != raw[-32:]:
            raise ValueError("TSLO checksum mismatch")
        header = json.loads(raw[16:16 + header_len].decode("utf-8"))
        n = int(header["node_count"])
        pos = 16 + header_len
        tree = cls()
        tree.domain_min = np.asarray(header["domain_min"], dtype=np.float64)
        tree.domain_max = np.asarray(header["domain_max"], dtype=np.float64)
        tree.representation = header.get("representation", "neural_ref")
        tree.lipschitz = float(header.get("lipschitz", 1.0))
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
            children = list(struct.unpack_from("<8i", raw, pos))
            pos += 32
            tree.nodes[i].children = children
        return tree

    @classmethod
    def load(cls, path: str | Path) -> "NeuralOctree":
        return cls.from_bytes(Path(path).read_bytes())


def build_octree_for_model(model, *, max_depth: int = 4, node_budget: int = 1200,
                           error_threshold: float = 2.0, min_leaf_size: float = 20.0,
                           loD: int = 0, deduplicate: bool = True, field=None) -> NeuralOctree:
    """Build an adaptive neural octree for a learned model and deduplicate
    leaf representations with interior verification."""
    from ..training.metrics import eval_model
    eval_fn = field or (lambda p: eval_model(model, p))
    tree = NeuralOctree()
    tree.representation = getattr(model, "kind", "neural_ref")
    lip = 1.0
    if hasattr(model, "analytic_lipschitz_bound"):
        lip = float(model.analytic_lipschitz_bound())
    elif hasattr(model, "lipschitz_bound"):
        lip = float(model.lipschitz_bound())
    tree.lipschitz = lip
    tree.build_adaptive(eval_fn, model.bounds_min, model.bounds_max, max_depth=max_depth,
                        node_budget=node_budget, error_threshold=error_threshold,
                        min_leaf_size=min_leaf_size, loD=loD, rep_kind=REP_HYBRID if getattr(model, "kind", "") == "hybrid" else (REP_GRAPH_REF if getattr(model, "kind", "") == "symbolic_graph" else REP_NEURAL_REF))
    if deduplicate:
        tree.deduplicate(eval_fn)
    return tree
