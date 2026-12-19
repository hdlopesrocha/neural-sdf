"""Ground-truth construction: turning normalised datasets into training
samples with explicit target types, confidence, provenance and unknown masks.

Primary sign convention: negative inside the solid (below the terrain surface /
inside the mesh), zero on the surface, positive outside.

Target types
------------
exact_sdf           analytic primitive or validated mesh SDF (supports Eikonal)
approx_heightfield  slope-scaled heightfield approximate SDF (y - h)/sqrt(1+|grad h|^2)
vertical_residual   y - h (diagnostic only; not a distance)
voxel_sdf           signed distance to voxel boundary centres from occupancy
unsigned_distance   distance to surface without a reliable sign
occupancy           occupancy label only (0 outside, 1 inside)
missing             no observation (never trained on)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .field_types import (
    APPROXIMATE_SDF, EXACT_SDF, FIELD_CLASS_DTYPE, IMPLICIT_FIELD, TARGET_TYPE_TO_FIELD_CLASS,
    TARGET_TYPE_WEIGHT, UNKNOWN_DISTANCE_FIELD, classify_target_type, field_classification_summary,
    infer_field_classes,
)
from .mesh import TriangleMesh, sample_surface, signed_distance_from_occupancy, voxelize_mesh
from .raster import Heightfield

# Kept as a module-level mapping for backwards compatibility with existing
# callers; values now live in field_types.TARGET_TYPE_WEIGHT.
TARGET_WEIGHT = dict(TARGET_TYPE_WEIGHT)


@dataclass
class SampleSet:
    points: np.ndarray            # (N, 3) local metric (x east, y up, z south)
    targets: np.ndarray           # (N,)
    target_type: np.ndarray       # (N,) str
    confidence: np.ndarray        # (N,) float32
    provenance: np.ndarray        # (N,) str: observed | derived | simulated | missing
    region: np.ndarray            # (N,) str
    split: np.ndarray             # (N,) str
    eikonal_weight: np.ndarray    # (N,) float32 sampling importance for Eikonal
    normal_weight: np.ndarray     # (N,) float32 > 0 when normals are measurable
    normals: np.ndarray           # (N, 3) float32 unit normals (outward), zeros when unknown
    metadata: dict[str, Any] = field(default_factory=dict)
    field_class: np.ndarray | None = None  # (N,) canonical field classification (derived if omitted)
    category: np.ndarray | None = None     # (N,) sample category (surface/near_very/ridge/...)
    curvature: np.ndarray | None = None    # (N,) reference mean-curvature proxy (1/m), 0 when unavailable
    # Optional environmental/geological conditioning columns (multimodal datasets)
    condition_numeric: np.ndarray | None = None       # (N, C) standardised numeric conditioning
    condition_valid: np.ndarray | None = None         # (N, C) bool validity mask
    condition_categorical: np.ndarray | None = None   # (N, K) int32 class ids (-1 missing)
    condition_categorical_valid: np.ndarray | None = None  # (N, K) bool
    aux_targets: dict[str, np.ndarray] = field(default_factory=dict)  # task -> (N,) or (N,D)
    aux_masks: dict[str, np.ndarray] = field(default_factory=dict)    # task -> (N,) bool

    def __post_init__(self) -> None:
        n = int(np.asarray(self.points).shape[0])
        if self.condition_numeric is not None:
            cn = np.asarray(self.condition_numeric, dtype=np.float64)
            if cn.ndim == 1:
                cn = cn[:, None]
            if cn.shape[0] != n:
                raise ValueError("condition_numeric length mismatch")
            self.condition_numeric = cn
            if self.condition_valid is None:
                self.condition_valid = np.isfinite(cn)
            else:
                cv = np.asarray(self.condition_valid, dtype=bool)
                if cv.shape != cn.shape:
                    raise ValueError("condition_valid shape mismatch")
                self.condition_valid = cv
        if self.condition_categorical is not None:
            cc = np.asarray(self.condition_categorical, dtype=np.int64)
            if cc.ndim == 1:
                cc = cc[:, None]
            if cc.shape[0] != n:
                raise ValueError("condition_categorical length mismatch")
            self.condition_categorical = cc
            if self.condition_categorical_valid is None:
                self.condition_categorical_valid = cc >= 0
            else:
                cv = np.asarray(self.condition_categorical_valid, dtype=bool)
                if cv.shape != cc.shape:
                    raise ValueError("condition_categorical_valid shape mismatch")
                self.condition_categorical_valid = cv
        self.aux_targets = {str(k): np.asarray(v, dtype=np.float64) for k, v in dict(self.aux_targets or {}).items()}
        self.aux_masks = {str(k): np.asarray(v, dtype=bool) for k, v in dict(self.aux_masks or {}).items()}
        for k, v in self.aux_targets.items():
            if v.ndim >= 1 and v.shape[0] != n:
                raise ValueError(f"aux_targets[{k}] length mismatch")
            if k in self.aux_masks and self.aux_masks[k].shape[0] != n:
                raise ValueError(f"aux_masks[{k}] length mismatch")
        if self.field_class is None:
            self.field_class = infer_field_classes(self.target_type)
        else:
            fc = np.asarray(self.field_class, dtype=FIELD_CLASS_DTYPE)
            if fc.shape[0] != n:
                raise ValueError(f"field_class length {fc.shape[0]} != sample count {n}")
            self.field_class = fc
        if self.category is None:
            self.category = np.asarray(self.target_type, dtype="U32").copy()
        else:
            cat = np.asarray(self.category, dtype="U32")
            if cat.shape[0] != n:
                raise ValueError(f"category length {cat.shape[0]} != sample count {n}")
            self.category = cat
        if self.curvature is None:
            self.curvature = np.zeros(n, dtype=np.float32)
        else:
            cv = np.asarray(self.curvature, dtype=np.float32)
            if cv.shape[0] != n:
                raise ValueError(f"curvature length {cv.shape[0]} != sample count {n}")
            self.curvature = cv

    def field_classification(self) -> dict[str, Any]:
        """Summary of canonical field classes present in this sample set."""
        meta = self.metadata.get("field_classification") if isinstance(self.metadata, dict) else None
        summary = field_classification_summary(self.field_class, self.target_type)
        if isinstance(meta, dict):
            # preserve explicit generator notes alongside the computed counts
            merged = dict(meta)
            merged.update(summary)
            merged.setdefault("class_counts", summary["class_counts"])
            return merged
        return summary

    def __len__(self) -> int:
        return int(self.points.shape[0])

    def weights(self) -> np.ndarray:
        w = np.asarray(self.confidence, dtype=np.float64) * np.array(
            [TARGET_WEIGHT.get(str(t), 0.0) for t in self.target_type.tolist()], dtype=np.float64)
        w[~np.isfinite(self.targets)] = 0.0
        return w.astype(np.float32)

    def subset(self, mask: np.ndarray) -> "SampleSet":
        return SampleSet(
            self.points[mask], self.targets[mask], self.target_type[mask],
            self.confidence[mask], self.provenance[mask], self.region[mask], self.split[mask],
            self.eikonal_weight[mask], self.normal_weight[mask], self.normals[mask],
            dict(self.metadata), self.field_class[mask], self.category[mask],
            self.curvature[mask],
            None if self.condition_numeric is None else self.condition_numeric[mask],
            None if self.condition_valid is None else self.condition_valid[mask],
            None if self.condition_categorical is None else self.condition_categorical[mask],
            None if self.condition_categorical_valid is None else self.condition_categorical_valid[mask],
            {k: v[mask] for k, v in self.aux_targets.items()},
            {k: v[mask] for k, v in self.aux_masks.items()},
        )

    def save(self, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(self.metadata)
        if metadata:
            meta.update(metadata)
        extra: dict[str, Any] = {}
        if self.condition_numeric is not None:
            extra["condition_numeric"] = self.condition_numeric.astype(np.float32)
            extra["condition_valid"] = self.condition_valid.astype(bool)
        if self.condition_categorical is not None:
            extra["condition_categorical"] = self.condition_categorical.astype(np.int32)
            extra["condition_categorical_valid"] = self.condition_categorical_valid.astype(bool)
        if self.aux_targets:
            mask_meta: dict[str, list[int]] = {}
            for k, v in self.aux_targets.items():
                arr = np.asarray(v, dtype=np.float32)
                if arr.ndim == 1:
                    arr = arr[:, None]
                extra[f"aux_target::{k}"] = arr
                if k in self.aux_masks:
                    extra[f"aux_mask::{k}"] = np.asarray(self.aux_masks[k], dtype=bool)
                    mask_meta[k] = [int(arr.shape[0]), int(arr.shape[1]), 1]
                else:
                    mask_meta[k] = [int(arr.shape[0]), int(arr.shape[1]), 0]
            meta["_aux_task_layout"] = mask_meta
        np.savez_compressed(
            p, points=self.points.astype(np.float32), targets=self.targets.astype(np.float32),
            target_type=self.target_type.astype("U24"), confidence=self.confidence.astype(np.float32),
            provenance=self.provenance.astype("U12"), region=self.region.astype("U40"),
            split=self.split.astype("U16"), eikonal_weight=self.eikonal_weight.astype(np.float32),
            normal_weight=self.normal_weight.astype(np.float32), normals=self.normals.astype(np.float32),
            metadata_json=np.array(json.dumps(meta)),
            field_class=np.asarray(self.field_class, dtype=FIELD_CLASS_DTYPE),
            category=np.asarray(self.category, dtype="U32"),
            curvature=np.asarray(self.curvature, dtype=np.float32), **extra,
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> "SampleSet":
        d = np.load(Path(path), allow_pickle=False)
        meta = json.loads(str(d["metadata_json"])) if "metadata_json" in d.files else {}
        return cls(
            points=d["points"].astype(np.float64), targets=d["targets"].astype(np.float64),
            target_type=d["target_type"].astype(str), confidence=d["confidence"].astype(np.float32),
            provenance=d["provenance"].astype(str), region=d["region"].astype(str),
            split=d["split"].astype(str), eikonal_weight=d["eikonal_weight"].astype(np.float32),
            normal_weight=d["normal_weight"].astype(np.float32),
            normals=d["normals"].astype(np.float32) if "normals" in d.files else np.zeros((len(d["points"]), 3)),
            metadata=meta,
            field_class=d["field_class"].astype(str) if "field_class" in d.files else None,
            category=d["category"].astype(str) if "category" in d.files else None,
            curvature=d["curvature"].astype(np.float32) if "curvature" in d.files else None,
            condition_numeric=d["condition_numeric"].astype(np.float64) if "condition_numeric" in d.files else None,
            condition_valid=d["condition_valid"].astype(bool) if "condition_valid" in d.files else None,
            condition_categorical=d["condition_categorical"].astype(np.int64) if "condition_categorical" in d.files else None,
            condition_categorical_valid=d["condition_categorical_valid"].astype(bool) if "condition_categorical_valid" in d.files else None,
            aux_targets={k[len("aux_target::"):]: d[k].astype(np.float64).reshape(d[k].shape[0], -1)
                         for k in d.files if k.startswith("aux_target::")},
            aux_masks={k[len("aux_mask::"):]: d[k].astype(bool)
                       for k in d.files if k.startswith("aux_mask::")},
        )

    @staticmethod
    def concat(sets: list["SampleSet"]) -> "SampleSet":
        if not sets:
            raise ValueError("no sample sets to concatenate")
        # Optional conditioning columns: pad missing sets with zero + invalid mask.
        conds = [s for s in sets if s.condition_numeric is not None]
        cond_cat = [s for s in sets if s.condition_categorical is not None]
        num_parts, val_parts, cat_parts, cval_parts = [], [], [], []
        if conds:
            width = conds[0].condition_numeric.shape[1]
            if any(s.condition_numeric.shape[1] != width for s in conds):
                raise ValueError("cannot concatenate sets with different numeric conditioning widths")
            for s in sets:
                if s.condition_numeric is None:
                    num_parts.append(np.zeros((len(s), width), dtype=np.float64))
                    val_parts.append(np.zeros((len(s), width), dtype=bool))
                else:
                    num_parts.append(s.condition_numeric); val_parts.append(s.condition_valid)
        if cond_cat:
            k = cond_cat[0].condition_categorical.shape[1]
            if any(s.condition_categorical.shape[1] != k for s in cond_cat):
                raise ValueError("cannot concatenate sets with different categorical conditioning widths")
            for s in sets:
                if s.condition_categorical is None:
                    cat_parts.append(np.full((len(s), k), -1, dtype=np.int64))
                    cval_parts.append(np.zeros((len(s), k), dtype=bool))
                else:
                    cat_parts.append(s.condition_categorical); cval_parts.append(s.condition_categorical_valid)
        # Aux tasks: union of keys; missing sets get zero targets with invalid masks.
        aux_targets: dict[str, np.ndarray] = {}
        aux_masks: dict[str, np.ndarray] = {}
        all_keys = sorted({k for s in sets for k in s.aux_targets})
        for k in all_keys:
            dim = next(np.asarray(s.aux_targets[k]).reshape(len(s), -1).shape[1] for s in sets if k in s.aux_targets)
            tp, mp = [], []
            for s in sets:
                if k in s.aux_targets:
                    arr = np.asarray(s.aux_targets[k], dtype=np.float64).reshape(len(s), dim)
                    tp.append(arr)
                    mp.append(np.asarray(s.aux_masks.get(k, np.all(np.isfinite(arr), axis=1)), dtype=bool))
                else:
                    tp.append(np.zeros((len(s), dim), dtype=np.float64))
                    mp.append(np.zeros(len(s), dtype=bool))
            aux_targets[k] = np.concatenate(tp, axis=0)
            aux_masks[k] = np.concatenate(mp, axis=0)
        return SampleSet(
            np.concatenate([s.points for s in sets], axis=0),
            np.concatenate([s.targets for s in sets], axis=0),
            np.concatenate([s.target_type for s in sets], axis=0),
            np.concatenate([s.confidence for s in sets], axis=0),
            np.concatenate([s.provenance for s in sets], axis=0),
            np.concatenate([s.region for s in sets], axis=0),
            np.concatenate([s.split for s in sets], axis=0),
            np.concatenate([s.eikonal_weight for s in sets], axis=0),
            np.concatenate([s.normal_weight for s in sets], axis=0),
            np.concatenate([s.normals for s in sets], axis=0),
            dict(sets[0].metadata),
            np.concatenate([s.field_class for s in sets], axis=0),
            np.concatenate([s.category for s in sets], axis=0),
            np.concatenate([s.curvature for s in sets], axis=0),
            np.concatenate(num_parts, axis=0) if num_parts else None,
            np.concatenate(val_parts, axis=0) if val_parts else None,
            np.concatenate(cat_parts, axis=0) if cat_parts else None,
            np.concatenate(cval_parts, axis=0) if cval_parts else None,
            aux_targets, aux_masks,
        )


def translate_samples(samples: SampleSet, translation) -> tuple[SampleSet, dict[str, Any]]:
    """Rigidly translate a SampleSet in its local metric frame.

    Signed distance targets are translation-invariant, so targets/normals are
    unchanged; only points and domain metadata bounds move.
    """
    t = np.asarray(translation, dtype=np.float64).reshape(3)
    out = SampleSet(
        points=samples.points + t[None, :], targets=samples.targets.copy(),
        target_type=samples.target_type.copy(), confidence=samples.confidence.copy(),
        provenance=samples.provenance.copy(), region=samples.region.copy(),
        split=samples.split.copy(), eikonal_weight=samples.eikonal_weight.copy(),
        normal_weight=samples.normal_weight.copy(), normals=samples.normals.copy(),
        metadata=json.loads(json.dumps(samples.metadata)), field_class=samples.field_class.copy(),
        category=samples.category.copy(), curvature=samples.curvature.copy(),
        condition_numeric=None if samples.condition_numeric is None else samples.condition_numeric.copy(),
        condition_valid=None if samples.condition_valid is None else samples.condition_valid.copy(),
        condition_categorical=None if samples.condition_categorical is None else samples.condition_categorical.copy(),
        condition_categorical_valid=None if samples.condition_categorical_valid is None else samples.condition_categorical_valid.copy(),
        aux_targets={k: v.copy() for k, v in samples.aux_targets.items()},
        aux_masks={k: v.copy() for k, v in samples.aux_masks.items()},
    )
    for key, sign in (("domain_min", 1.0), ("domain_max", 1.0)):
        if isinstance(out.metadata.get(key), list) and len(out.metadata[key]) == 3:
            out.metadata[key] = [float(out.metadata[key][i]) + float(t[i]) for i in range(3)]
    info = {"translation": [float(v) for v in t], "targets_scaled": 1.0,
            "note": "rigid translation preserves signed distance values and normals"}
    return out, info


def align_samples_domains(samples: SampleSet, target_domain_min, target_domain_max, *,
                          mode: str = "translate") -> tuple[SampleSet, dict[str, Any]]:
    """Align a region sample set's local frame to a target domain by translation.

    Terrain regions are prepared in 6 km local metric frames with differing
    vertical elevation ranges; translating the domain centres aligns the local
    coordinate frames without changing metric distances (targets remain exact
    SDF values in metres).  Non-rigid anisotropic coordinate scaling is
    deliberately avoided because it would invalidate distance units; a uniform
    scale mode is provided for completeness and scales targets by the same
    factor.
    """
    src_min = np.asarray(samples.metadata.get("domain_min", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
    src_max = np.asarray(samples.metadata.get("domain_max", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
    if np.any(src_max <= src_min):
        # fall back to sample extents if domain metadata is absent
        src_min = np.min(samples.points, axis=0)
        src_max = np.max(samples.points, axis=0)
    dst_min = np.asarray(target_domain_min, dtype=np.float64).reshape(3)
    dst_max = np.asarray(target_domain_max, dtype=np.float64).reshape(3)
    src_c = 0.5 * (src_min + src_max)
    dst_c = 0.5 * (dst_min + dst_max)
    if mode == "none":
        return samples, {"translation": [0.0, 0.0, 0.0], "scale": 1.0, "mode": "none"}
    if mode == "uniform_scale":
        src_size = np.maximum(src_max - src_min, 1e-9)
        dst_size = dst_max - dst_min
        s = float(np.min(dst_size / src_size))
        pts = dst_c[None, :] + s * (samples.points - src_c[None, :])
        out = SampleSet(
            points=pts, targets=samples.targets * s, target_type=samples.target_type.copy(),
            confidence=samples.confidence.copy(), provenance=samples.provenance.copy(),
            region=samples.region.copy(), split=samples.split.copy(),
            eikonal_weight=samples.eikonal_weight.copy(), normal_weight=samples.normal_weight.copy(),
            normals=samples.normals.copy(), metadata=json.loads(json.dumps(samples.metadata)),
            field_class=samples.field_class.copy(), category=samples.category.copy(),
            curvature=samples.curvature.copy(),
            condition_numeric=None if samples.condition_numeric is None else samples.condition_numeric.copy(),
            condition_valid=None if samples.condition_valid is None else samples.condition_valid.copy(),
            condition_categorical=None if samples.condition_categorical is None else samples.condition_categorical.copy(),
            condition_categorical_valid=None if samples.condition_categorical_valid is None else samples.condition_categorical_valid.copy(),
            aux_targets={k: v.copy() for k, v in samples.aux_targets.items()},
            aux_masks={k: v.copy() for k, v in samples.aux_masks.items()})
        out.metadata["domain_min"] = [float(dst_c[i] - 0.5 * s * src_size[i]) for i in range(3)]
        out.metadata["domain_max"] = [float(dst_c[i] + 0.5 * s * src_size[i]) for i in range(3)]
        return out, {"translation": [float(v) for v in dst_c - s * src_c], "scale": s,
                     "mode": "uniform_scale", "targets_scaled": s}
    if mode != "translate":
        raise ValueError(f"unknown alignment mode: {mode}")
    t = dst_c - src_c
    out, info = translate_samples(samples, t)
    # metadata bounds now map source domain to target-centred bounds; if sizes
    # differ, record actual aligned bounds from src size around target centre.
    src_size = src_max - src_min
    out.metadata["domain_min"] = [float(dst_c[i] - 0.5 * src_size[i]) for i in range(3)]
    out.metadata["domain_max"] = [float(dst_c[i] + 0.5 * src_size[i]) for i in range(3)]
    info.update({"mode": "translate", "scale": 1.0,
                 "source_center": src_c.tolist(), "target_center": dst_c.tolist()})
    return out, info


def _fill_str(n: int, value: str, dtype: str) -> np.ndarray:
    return np.full(n, value, dtype=dtype)


def _sample_valid_xz(hf: Heightfield, n: int, rng: np.random.Generator,
                     x0: float = 0.0, z0: float = 0.0, x1: float | None = None,
                     z1: float | None = None, max_rounds: int = 20) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rejection-sample x, z inside the box where the heightfield is valid."""
    x1 = hf.extent_x if x1 is None else x1
    z1 = hf.extent_z if z1 is None else z1
    xs = np.empty(n); zs = np.empty(n); hs = np.empty(n)
    filled = 0
    for _ in range(max_rounds):
        need = n - filled
        if need <= 0:
            break
        cx = rng.uniform(x0, x1, size=need * 2)
        cz = rng.uniform(z0, z1, size=need * 2)
        ch = hf.sample(cx, cz)
        ok = np.isfinite(ch)
        cx, cz, ch = cx[ok], cz[ok], ch[ok]
        take = min(need, cx.size)
        xs[filled:filled + take] = cx[:take]
        zs[filled:filled + take] = cz[:take]
        hs[filled:filled + take] = ch[:take]
        filled += take
    if filled < n:
        xs, zs, hs = xs[:filled], zs[:filled], hs[:filled]
    return xs, zs, hs


def domain_box_for_heightfield(hf: Heightfield, relief_margin_below: float = 0.15,
                               relief_margin_above: float = 0.25, min_span_m: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
    valid = hf.data[np.isfinite(hf.data)]
    hmin, hmax = float(valid.min()), float(valid.max())
    relief = max(hmax - hmin, min_span_m)
    ymin = hmin - relief_margin_below * relief
    ymax = hmax + relief_margin_above * relief
    return (np.array([0.0, ymin, 0.0], dtype=np.float64),
            np.array([hf.extent_x, ymax, hf.extent_z], dtype=np.float64))


def subbox_heights(hf: Heightfield, box_local: tuple[float, float, float, float] | None) -> np.ndarray:
    """Valid heights of the cells whose centres lie in the local box
    (x0, z0, x1, z1); full heightfield when box is None."""
    if box_local is None:
        return hf.data[np.isfinite(hf.data)]
    x0, z0, x1, z1 = box_local
    i0 = max(0, int(math.floor(x0 / hf.pixel_size)))
    i1 = min(hf.width, int(math.ceil(x1 / hf.pixel_size)))
    j0 = max(0, int(math.floor(z0 / hf.pixel_size)))
    j1 = min(hf.height, int(math.ceil(z1 / hf.pixel_size)))
    sub = hf.data[j0:j1, i0:i1]
    return sub[np.isfinite(sub)]


def domain_box_for_heightfield(hf: Heightfield, relief_margin_below: float = 0.15,
                               relief_margin_above: float = 0.25, min_span_m: float = 20.0,
                               box_local: tuple[float, float, float, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    valid = subbox_heights(hf, box_local)
    if valid.size == 0:
        raise ValueError("heightfield box has no valid heights")
    hmin, hmax = float(valid.min()), float(valid.max())
    relief = max(hmax - hmin, min_span_m)
    ymin = hmin - relief_margin_below * relief
    ymax = hmax + relief_margin_above * relief
    x0, z0, x1, z1 = box_local if box_local is not None else (0.0, 0.0, hf.extent_x, hf.extent_z)
    return (np.array([x0, ymin, z0], dtype=np.float64),
            np.array([x1, ymax, z1], dtype=np.float64))


def resolution_aware_bands(pixel_size: float, base_bands_m: Sequence[float] | None = None) -> list[float]:
    """Return resolution-aware physical near-surface distance band edges (m).

    Explicit ``base_bands_m`` are honoured as given (sorted, starting at 0).
    Otherwise the default bands adapt to the source resolution: fine LiDAR
    (sub-metre/2 m) gets metric sub-bands (0.5, 1, 3, 10, ...), while coarse
    30 m DEMs use bands scaled to the pixel (e.g. 0-30-60-120 m).
    """
    if base_bands_m is not None:
        edges = sorted({max(0.0, float(v)) for v in base_bands_m})
        if not edges or edges[0] != 0.0:
            edges = [0.0] + edges
        if len(edges) < 2:
            raise ValueError("base_bands_m needs at least one positive edge")
        return edges
    px = float(pixel_size)
    if px <= 0:
        raise ValueError("pixel_size must be positive")
    if px >= 10.0:
        edges = [0.0, px, 2.0 * px, 4.0 * px, 8.0 * px]
    elif px >= 2.0:
        edges = [0.0, 1.0, 3.0, max(10.0, px), 30.0, 100.0]
    elif px >= 1.0:
        edges = [0.0, 0.5, 1.0, 3.0, 10.0, 30.0]
    else:
        edges = [0.0, 0.5, 1.0, 3.0, 10.0, 30.0, 100.0]
    return edges


def _band_categories(n_bands: int) -> list[str]:
    if n_bands <= 0:
        return []
    if n_bands == 1:
        return ["near_medium"]
    if n_bands == 2:
        return ["near_very", "near_outer"]
    cats = ["near_very"] + ["near_medium"] * max(0, n_bands - 2) + ["near_outer"]
    return cats[:n_bands]


def _sample_cells_weighted(hf: Heightfield, n: int, rng: np.random.Generator,
                           box: tuple[float, float, float, float],
                           weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample (x,z) columns weighted by a 2D array over valid cells in box."""
    x0, z0, x1, z1 = box
    i0 = max(0, int(math.floor(x0 / hf.pixel_size))); i1 = min(hf.width, int(math.ceil(x1 / hf.pixel_size)))
    j0 = max(0, int(math.floor(z0 / hf.pixel_size))); j1 = min(hf.height, int(math.ceil(z1 / hf.pixel_size)))
    if i1 <= i0 or j1 <= j0 or n <= 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    sub_h = hf.data[j0:j1, i0:i1]
    sub_w = np.asarray(weights, dtype=np.float64)[j0:j1, i0:i1]
    ok = np.isfinite(sub_h) & np.isfinite(sub_w) & (sub_w > 0)
    if not ok.any():
        return _sample_valid_xz(hf, n, rng, x0, z0, x1, z1) if np.isfinite(sub_h).any() else (np.zeros(0), np.zeros(0), np.zeros(0))
    flat_w = np.where(ok, sub_w, 0.0).ravel().astype(np.float64)
    total = float(flat_w.sum())
    if total <= 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    probs = flat_w / total
    pick = rng.choice(flat_w.size, size=n, replace=True, p=probs)
    jj, ii = np.divmod(pick, i1 - i0)
    xs = (ii + i0 + rng.random(n)) * hf.pixel_size
    zs = (jj + j0 + rng.random(n)) * hf.pixel_size
    xs = np.clip(xs, x0, x1); zs = np.clip(zs, z0, z1)
    hs = hf.sample(xs, zs)
    good = np.isfinite(hs)
    return xs[good], zs[good], hs[good]


def _sample_feature_mask_xz(hf: Heightfield, n: int, rng: np.random.Generator,
                            box: tuple[float, float, float, float],
                            mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = np.asarray(mask, dtype=np.float64)
    if arr.shape != (hf.height, hf.width):
        raise ValueError(f"feature mask shape {arr.shape} != heightfield shape {(hf.height, hf.width)}")
    return _sample_cells_weighted(hf, n, rng, box, np.where(arr > 0, arr, 0.0))


def heightfield_ground_truth(
    hf: Heightfield, region_id: str, split: str,
    n_surface: int = 4000, n_near: int = 3000, n_interior: int = 1500,
    n_exterior: int = 1500, n_uniform: int = 1000, seed: int = 0,
    near_band_m: float | None = None, y_bounds: tuple[float, float] | None = None,
    max_valid_fraction: float = 0.98,
    sample_box_local: tuple[float, float, float, float] | None = None,
    domain_box_min: np.ndarray | None = None, domain_box_max: np.ndarray | None = None,
    distance_bands_m: Sequence[float] | None = None,
    n_surface_curvature: int = 0,
    feature_masks: dict[str, np.ndarray] | None = None,
    feature_counts: dict[str, int] | None = None,
    n_adaptive_error: int = 0, adaptive_error_map: np.ndarray | None = None,
    n_adaptive_uncertainty: int = 0, adaptive_uncertainty_map: np.ndarray | None = None,
    stratified_uniform: bool = True,
) -> SampleSet:
    """Generate a labelled sample set from a real heightfield.

    All distance targets are the slope-scaled approximate heightfield SDF;
    target_type is ``approx_heightfield``.  Surface and near-surface samples
    carry observable normals; interior/exterior/uniform samples have
    normal_weight 0.  Nothing here is labelled exact SDF or treated as
    evidence about underground cavities.

    ``sample_box_local = (x0, z0, x1, z1)`` restricts sampling to a spatial
    sub-block of the heightfield (used for leakage-free internal validation
    strips).  The domain box defaults to the sub-block's relief; pass
    ``domain_box_min/max`` to share a domain across splits.

    Expanded sample categories (stored per sample in ``SampleSet.category``):
    surface, surface_curvature, near_very / near_medium / near_outer across
    resolution-aware physical distance bands (``distance_bands_m``), ridge,
    valley, cliff, channel, peak (from ``feature_masks`` + ``feature_counts``),
    adaptive_error, adaptive_uncertainty, interior, exterior,
    uniform_stratified.  Every category is deterministic for a given seed.
    """
    rng = np.random.default_rng(seed)
    valid_frac = float(np.isfinite(hf.data).mean())
    if valid_frac < max_valid_fraction * 0.5:
        raise ValueError(f"heightfield has too little valid data ({valid_frac:.2%})")
    bx0, bz0, bx1, bz1 = sample_box_local if sample_box_local is not None else (0.0, 0.0, hf.extent_x, hf.extent_z)
    if domain_box_min is not None and domain_box_max is not None:
        box_min = np.asarray(domain_box_min, dtype=np.float64).copy()
        box_max = np.asarray(domain_box_max, dtype=np.float64).copy()
    else:
        box_min, box_max = domain_box_for_heightfield(hf, box_local=sample_box_local)
    if y_bounds is not None:
        box_min[1], box_max[1] = y_bounds
    # physical near-surface bands (resolution-aware unless explicitly supplied)
    if distance_bands_m is not None:
        bands = resolution_aware_bands(hf.pixel_size, distance_bands_m)
        bands_source = "explicit_distance_bands_m"
    elif near_band_m is not None:
        bands = [0.0, float(near_band_m)]
        bands_source = "explicit_near_band_m"
    else:
        bands = resolution_aware_bands(hf.pixel_size)
        bands_source = "resolution_aware_default"
    band_intervals = [(float(bands[i]), float(bands[i + 1])) for i in range(len(bands) - 1) if bands[i + 1] > bands[i] + 1e-12]
    near_band = float(near_band_m) if near_band_m is not None else float(max(bands[-1], hf.pixel_size))
    margin = max(1.0, 0.02 * (box_max[1] - box_min[1]))
    box_xz = (bx0, bz0, bx1, bz1)

    def sample_xz(n):
        return _sample_valid_xz(hf, n, rng, bx0, bz0, bx1, bz1)

    pts: list[np.ndarray] = []
    tgt: list[np.ndarray] = []
    ttype: list[str] = []
    cat: list[str] = []
    conf: list[np.ndarray] = []
    prov: list[str] = []
    eik_w: list[np.ndarray] = []
    nrm_w: list[np.ndarray] = []
    nrms: list[np.ndarray] = []

    def add(p: np.ndarray, t: np.ndarray, tt: str, c: np.ndarray, pv: str,
            ew: np.ndarray, nw: np.ndarray, nn: np.ndarray, category: str) -> None:
        if p.shape[0] == 0:
            return
        pts.append(p); tgt.append(t); ttype.extend([tt] * p.shape[0])
        cat.extend([category] * p.shape[0]); conf.append(c)
        prov.extend([pv] * p.shape[0]); eik_w.append(ew); nrm_w.append(nw); nrms.append(nn)

    def add_surface_columns(xs: np.ndarray, zs: np.ndarray, category: str,
                            confidence: float = 1.0, provenance: str = "observed") -> None:
        if xs.size == 0:
            return
        _, gx, gz = hf.sample_with_gradient(xs, zs)
        hs = hf.sample(xs, zs)
        ok = np.isfinite(hs)
        xs, zs, hs, gx, gz = xs[ok], zs[ok], hs[ok], gx[ok], gz[ok]
        if xs.size == 0:
            return
        n = xs.size
        p = np.stack([xs, hs, zs], axis=1)
        nrm = np.stack([-gx, np.ones(n), -gz], axis=1)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        add(p, np.zeros(n), "approx_heightfield", np.ones(n) * confidence, provenance,
            np.ones(n), np.ones(n), nrm, category)

    def curvature_at(xs: np.ndarray, zs: np.ndarray) -> np.ndarray:
        """Reference mean-curvature proxy of the heightfield at (x,z) columns."""
        if xs.size == 0:
            return np.zeros(0, dtype=np.float64)
        eps = hf.pixel_size
        h0, gx0, gz0 = hf.sample_with_gradient(xs, zs)
        hxp, gxp, _ = hf.sample_with_gradient(xs + eps, zs)
        hxm, _, _ = hf.sample_with_gradient(xs - eps, zs)
        hzp, _, gzp = hf.sample_with_gradient(xs, zs + eps)
        hzm, _, _ = hf.sample_with_gradient(xs, zs - eps)
        _, _, gzm = hf.sample_with_gradient(xs, zs - eps)
        _, gxm, _ = hf.sample_with_gradient(xs - eps, zs)
        hxx = (gxp - gxm) / (2.0 * eps)
        hzz = (gzp - gzm) / (2.0 * eps)
        gzp_x = hf.sample_with_gradient(xs + eps, zs)[2]
        gzm_x = hf.sample_with_gradient(xs - eps, zs)[2]
        hxz = (gzp_x - gzm_x) / (2.0 * eps)
        p2 = gx0 * gx0 + gz0 * gz0
        num = (1.0 + gz0 * gz0) * hxx - 2.0 * gx0 * gz0 * hxz + (1.0 + gx0 * gx0) * hzz
        curv = -num / (2.0 * (1.0 + p2) ** 1.5)
        return np.where(np.isfinite(curv), curv, 0.0)

    # --- surface samples -------------------------------------------------
    xs, zs, hs = sample_xz(n_surface)
    if xs.size:
        _, gx, gz = hf.sample_with_gradient(xs, zs)
        p = np.stack([xs, hs, zs], axis=1)
        nrm = np.stack([-gx, np.ones(xs.size), -gz], axis=1)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        add(p, np.zeros(xs.size), "approx_heightfield", np.ones(xs.size), "observed",
            np.ones(xs.size), np.ones(xs.size), nrm, "surface")

    # --- curvature-weighted surface samples ------------------------------
    if n_surface_curvature > 0:
        H = np.asarray(hf.data, dtype=np.float64)
        gy_grad, gx_grad = np.gradient(H, hf.pixel_size, edge_order=1)
        gy2_y, gyx = np.gradient(gy_grad, hf.pixel_size, edge_order=1)
        gyx2, gx2_x = np.gradient(gx_grad, hf.pixel_size, edge_order=1)
        curv = np.sqrt(np.nan_to_num(gx2_x, nan=0.0) ** 2 + np.nan_to_num(gy2_y, nan=0.0) ** 2 + 2.0 * np.nan_to_num(gyx, nan=0.0) ** 2)
        curv[~np.isfinite(H)] = np.nan
        xs, zs, _ = _sample_cells_weighted(hf, n_surface_curvature, rng, box_xz,
                                           np.where(np.isfinite(curv), curv * curv + 1e-12, 0.0))
        add_surface_columns(xs, zs, "surface_curvature", 1.0)

    # --- feature-targeted surface samples --------------------------------
    feature_categories = {"mountain_ridges": "ridge", "ridges": "ridge", "mountain_peaks": "peak",
                          "peaks": "peak", "valleys": "valley", "ravines": "ravine",
                          "cliffs": "cliff", "escarpments": "escarpment",
                          "erosion_channels": "channel", "water_channels": "channel",
                          "channels": "channel", "depressions": "depression",
                          "rocky_terrain": "rocky", "flat_plains": "flat_plain"}
    feature_masks = feature_masks or {}
    feature_counts = feature_counts or {}
    feature_samples_meta: dict[str, int] = {}
    for mask_name, mask_arr in feature_masks.items():
        canonical = feature_categories.get(str(mask_name), str(mask_name))
        count = int(feature_counts.get(str(mask_name), feature_counts.get(canonical, 0)))
        if count <= 0:
            continue
        xs_f, zs_f, _ = _sample_feature_mask_xz(hf, count, rng, box_xz, mask_arr)
        if xs_f.size:
            add_surface_columns(xs_f, zs_f, canonical, 1.0)
            feature_samples_meta[str(mask_name)] = int(xs_f.size)

    # --- near-surface samples across resolution-aware bands ---------------
    if n_near > 0 and band_intervals:
        nb = len(band_intervals)
        per = np.full(nb, n_near // nb, dtype=int)
        per[: n_near % nb] += 1
        cats = _band_categories(nb)
        for bi, ((lo, hi), count) in enumerate(zip(band_intervals, per)):
            if count <= 0:
                continue
            xs, zs, hs = sample_xz(int(count))
            n = xs.size
            _, gx, gz = hf.sample_with_gradient(xs, zs)
            nrm = np.stack([-gx, np.ones(n), -gz], axis=1)
            nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
            base = np.stack([xs, hs, zs], axis=1)
            # equal split of positive/negative normal offsets inside the band
            mag = rng.uniform(lo, hi, size=n)
            sign = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
            offs = mag * sign
            p = base + nrm * offs[:, None]
            inside = np.ones(n, dtype=bool)
            for ax in range(3):
                inside &= (p[:, ax] >= box_min[ax]) & (p[:, ax] <= box_max[ax])
            p, nrm, offs = p[inside], nrm[inside], offs[inside]
            t = hf.approx_sdf(p)
            ok = np.isfinite(t)
            p, t, nrm, offs = p[ok], t[ok], nrm[ok], offs[ok]
            n = p.shape[0]
            if n == 0:
                continue
            norm_scale = max(hi, 1e-6)
            w = 0.5 + 0.5 * np.exp(-(np.abs(offs) / norm_scale) ** 2)
            add(p, t, "approx_heightfield", w, "observed",
                0.6 + 0.4 * np.exp(-(np.abs(offs) / norm_scale) ** 2), np.ones(n), nrm, cats[bi])

    # --- adaptive error / uncertainty samples ----------------------------
    for count, weight_map, category, default_mode in (
        (n_adaptive_error, adaptive_error_map, "adaptive_error", "error"),
        (n_adaptive_uncertainty, adaptive_uncertainty_map, "adaptive_uncertainty", "uncertainty"),
    ):
        if count <= 0:
            continue
        weights = None
        if weight_map is not None:
            wm = np.asarray(weight_map, dtype=np.float64)
            if wm.shape != (hf.height, hf.width):
                raise ValueError(f"adaptive map shape {wm.shape} != heightfield shape {(hf.height, hf.width)}")
            weights = np.where(np.isfinite(wm) & (wm > 0), wm, 0.0)
        if weights is None or not (weights > 0).any():
            # fall back to local curvature/gradient variation as a deterministic
            # proxy when no model error/uncertainty map is available
            H = np.asarray(hf.data, dtype=np.float64)
            gy_g, gx_g = np.gradient(H, hf.pixel_size, edge_order=1)
            weights = np.sqrt(np.nan_to_num(gx_g, nan=0.0) ** 2 + np.nan_to_num(gy_g, nan=0.0) ** 2)
            weights = np.where(np.isfinite(H) & (weights > 0), weights ** 2 + 1e-12, 0.0)
        xs, zs, hs = _sample_cells_weighted(hf, count, rng, box_xz, weights)
        n = xs.size
        if n == 0:
            continue
        _, gx, gz = hf.sample_with_gradient(xs, zs)
        nrm = np.stack([-gx, np.ones(n), -gz], axis=1)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        base = np.stack([xs, hs, zs], axis=1)
        band_hi = band_intervals[0][1] if band_intervals else near_band
        offs = rng.uniform(-band_hi, band_hi, size=n)
        p = base + nrm * offs[:, None]
        inside = np.ones(n, dtype=bool)
        for ax in range(3):
            inside &= (p[:, ax] >= box_min[ax]) & (p[:, ax] <= box_max[ax])
        p, nrm, offs = p[inside], nrm[inside], offs[inside]
        t = hf.approx_sdf(p)
        ok = np.isfinite(t)
        p, t, nrm, offs = p[ok], t[ok], nrm[ok], offs[ok]
        if p.shape[0] == 0:
            continue
        add(p, t, "approx_heightfield", np.full(p.shape[0], 0.75, dtype=np.float32), "observed",
            np.full(p.shape[0], 0.8), np.ones(p.shape[0]), nrm, category)

    # --- interior (below surface) samples ---------------------------------
    if n_interior > 0:
        xs, zs, hs = sample_xz(n_interior)
        n = xs.size
        ylo = box_min[1]
        yhi = np.maximum(hs - margin, ylo)
        ys = rng.uniform(ylo, yhi)
        p = np.stack([xs, ys, zs], axis=1)
        p = p[ys < hs - 1e-6]
        t = hf.approx_sdf(p)
        ok = np.isfinite(t) & (t <= 0)
        p, t = p[ok], t[ok]
        n = p.shape[0]
        add(p, t, "approx_heightfield", np.ones(n) * 0.9, "observed",
            np.ones(n) * 0.15, np.zeros(n), np.zeros((n, 3)), "interior")

    # --- exterior (above surface) samples ---------------------------------
    if n_exterior > 0:
        xs, zs, hs = sample_xz(n_exterior)
        n = xs.size
        ylo = hs + margin
        yhi = box_max[1]
        ys = rng.uniform(np.minimum(ylo, yhi), yhi)
        p = np.stack([xs, ys, zs], axis=1)
        p = p[ys > hs + 1e-6]
        t = hf.approx_sdf(p)
        ok = np.isfinite(t) & (t >= 0)
        p, t = p[ok], t[ok]
        n = p.shape[0]
        add(p, t, "approx_heightfield", np.ones(n) * 0.9, "observed",
            np.ones(n) * 0.15, np.zeros(n), np.zeros((n, 3)), "exterior")

    # --- stratified volume samples (general coverage) ---------------------
    if n_uniform > 0:
        if stratified_uniform:
            k = int(math.ceil(math.sqrt(n_uniform)))
            gx_i = np.arange(k) + 0.5
            gz_i = np.arange(k) + 0.5
            grid_x, grid_z = np.meshgrid(gx_i, gz_i)
            xs = bx0 + (grid_x.ravel()[:n_uniform] + rng.uniform(-0.5, 0.5, n_uniform)) * (bx1 - bx0) / k
            zs = bz0 + (grid_z.ravel()[:n_uniform] + rng.uniform(-0.5, 0.5, n_uniform)) * (bz1 - bz0) / k
            ys = rng.uniform(box_min[1], box_max[1], n_uniform)
            cand = np.stack([xs, ys, zs], axis=1)
            cat_u = "uniform_stratified"
        else:
            cand = np.stack([rng.uniform(bx0, bx1, size=n_uniform),
                             rng.uniform(box_min[1], box_max[1], size=n_uniform),
                             rng.uniform(bz0, bz1, size=n_uniform)], axis=1)
            cat_u = "uniform"
        t = hf.approx_sdf(cand)
        ok = np.isfinite(t)
        cand, t = cand[ok], t[ok]
        n = cand.shape[0]
        add(cand, t, "approx_heightfield", np.ones(n) * 0.8, "observed",
            np.ones(n) * 0.1, np.zeros(n), np.zeros((n, 3)), cat_u)

    points = np.concatenate(pts, axis=0)
    targets = np.concatenate(tgt, axis=0)
    n_total = points.shape[0]
    sample_curvature = curvature_at(points[:, 0], points[:, 2]).astype(np.float32)
    cat_arr = np.asarray(cat, dtype="U32")
    category_counts: dict[str, int] = {}
    for c in cat_arr.tolist():
        category_counts[c] = category_counts.get(c, 0) + 1
    s = SampleSet(
        points=points, targets=targets,
        target_type=np.asarray(ttype, dtype="U24"),
        confidence=np.concatenate(conf).astype(np.float32),
        provenance=np.asarray(prov, dtype="U12"),
        region=_fill_str(n_total, region_id, "U40"),
        split=_fill_str(n_total, split, "U16"),
        eikonal_weight=np.concatenate(eik_w).astype(np.float32),
        normal_weight=np.concatenate(nrm_w).astype(np.float32),
        normals=np.concatenate(nrms, axis=0).astype(np.float32),
        metadata={
            "source_type": "heightfield",
            "target_type": "approx_heightfield",
            "target_formula": "(y - h(x,z)) / sqrt(1 + |grad h|^2)",
            "sign_convention": "negative below the terrain surface, zero on it, positive above",
            "region": region_id, "split": split, "seed": seed,
            "domain_min": box_min.tolist(), "domain_max": box_max.tolist(),
            "sample_box_local": [float(bx0), float(bz0), float(bx1), float(bz1)],
            "near_band_m": near_band,
            "distance_bands_m": [float(v) for v in bands],
            "near_band_intervals_m": [[float(a), float(b)] for a, b in band_intervals],
            "bands_source": bands_source,
            "resolution_aware_bands": bool(distance_bands_m is None and near_band_m is None),
            "feature_masks_used": sorted(str(k) for k in feature_masks.keys()),
            "feature_sample_counts": feature_samples_meta,
            "adaptive_error_map_used": bool(adaptive_error_map is not None),
            "adaptive_uncertainty_map_used": bool(adaptive_uncertainty_map is not None),
            "category_counts": category_counts,
            "sampling_config": {
                "seed": int(seed), "counts_requested": {
                    "surface": int(n_surface), "surface_curvature": int(n_surface_curvature),
                    "near": int(n_near), "interior": int(n_interior),
                    "exterior": int(n_exterior), "uniform": int(n_uniform),
                    "adaptive_error": int(n_adaptive_error),
                    "adaptive_uncertainty": int(n_adaptive_uncertainty),
                    "feature_counts": dict(feature_counts),
                },
                "distance_bands_m": [float(v) for v in bands],
                "bands_source": bands_source,
                "stratified_uniform": bool(stratified_uniform),
            },
            "heightfield": hf.stats(),
            "heightfield_bounds_utm": list(hf.bounds_utm),
            "epsg": hf.epsg,
            "provenance": "observed heightfield samples; approx_heightfield target is DERIVED",
            "unknown_note": "Underground geometry beyond the terrain surface is not observed; samples only encode the heightfield solid below the surface.",
            "field_classification": {
                "dominant_field_class": APPROXIMATE_SDF,
                "is_exact_sdf": False,
                "formula": "(y - h(x,z)) / sqrt(1 + |grad h|^2)",
                "note": "Slope-scaled heightfield approximate SDF: exact only for a planar slope; approximate for curved terrain. Not an exact Euclidean distance and not evidence about caves or overhangs.",
                "approximation_error_estimate": None,
            },
        },
        category=cat_arr, curvature=sample_curvature,
    )
    s.metadata["counts"] = {
        "surface": int(n_surface if n_surface else 0), "total": n_total,
        "by_category": category_counts,
    }
    return s


def dataset_quality_report(samples: SampleSet, *, include_arrays: bool = False) -> dict[str, Any]:
    """Comprehensive quality report for a generated training sample set."""
    meta = dict(samples.metadata or {})
    pts = np.asarray(samples.points, dtype=np.float64)
    tgt = np.asarray(samples.targets, dtype=np.float64)
    n = len(samples)
    cat = np.asarray(samples.category, dtype=str)
    cats, cat_counts = np.unique(cat, return_counts=True) if n else (np.array([]), np.array([]))
    tt, tt_counts = np.unique(samples.target_type, return_counts=True) if n else (np.array([]), np.array([]))
    prov, prov_counts = np.unique(samples.provenance, return_counts=True) if n else (np.array([]), np.array([]))
    finite_pts = np.isfinite(pts).all(axis=1)
    finite_tgt = np.isfinite(tgt)
    conf = np.asarray(samples.confidence, dtype=np.float64)
    nrm = np.asarray(samples.normals, dtype=np.float64)
    nw = np.asarray(samples.normal_weight, dtype=np.float64)
    nrm_norm = np.linalg.norm(nrm, axis=1)
    valid_norm = (nw > 0) & finite_pts

    def dist_stats(a):
        a = np.asarray(a, dtype=np.float64)
        a = a[np.isfinite(a)]
        if a.size == 0:
            return {"count": 0}
        return {"count": int(a.size), "min": float(a.min()), "mean": float(a.mean()),
                "median": float(np.median(a)), "p95": float(np.percentile(a, 95)),
                "max": float(a.max())}

    report: dict[str, Any] = {
        "schema_version": 1,
        "region": meta.get("region"), "split": meta.get("split"),
        "source": {
            "region": meta.get("region"), "split": meta.get("split"),
            "source_type": meta.get("source_type"), "provenance": meta.get("provenance"),
            "source_id": meta.get("source_id"), "source_checksums": meta.get("source_checksums", meta.get("heightfield", {}).get("sha256")),
            "epsg": meta.get("epsg"), "vertical_reference": meta.get("vertical_reference"),
            "resolution_m": meta.get("heightfield", {}).get("pixel_size_m", meta.get("pixel_size_m")),
            "bounds_utm": meta.get("heightfield_bounds_utm"),
            "field_classification": meta.get("field_classification"),
            "target_type": meta.get("target_type", sorted(set(samples.target_type.tolist()))),
        },
        "counts": {
            "total": int(n), "finite_points": int(finite_pts.sum()), "finite_targets": int(finite_tgt.sum()),
            "invalid_points": int((~finite_pts).sum()), "missing_targets": int((~finite_tgt).sum()),
            "by_category": {str(k): int(v) for k, v in zip(cats.tolist(), cat_counts.tolist())},
            "by_target_type": {str(k): int(v) for k, v in zip(tt.tolist(), tt_counts.tolist())},
            "by_provenance": {str(k): int(v) for k, v in zip(prov.tolist(), prov_counts.tolist())},
        },
        "distributions": {
            "confidence": dist_stats(conf),
            "target_abs_m": dist_stats(np.abs(tgt)),
            "target_signed_m": dist_stats(tgt),
            "eikonal_weight": dist_stats(samples.eikonal_weight),
            "normal_weight": dist_stats(nw),
            "normal_unit_norm_error": dist_stats(np.abs(nrm_norm[valid_norm] - 1.0)) if valid_norm.any() else {"count": 0},
            "normal_quality": {
                "normal_samples": int(valid_norm.sum()),
                "unit_norm_fraction_within_1e-3": float(np.mean(np.abs(nrm_norm[valid_norm] - 1.0) <= 1e-3)) if valid_norm.any() else 0.0,
                "outward_uphill_fraction": float(np.mean(nrm[valid_norm, 1] > 0)) if valid_norm.any() else 0.0,
            },
            "spatial_bounds": {"min": pts.min(axis=0).tolist() if n else None,
                               "max": pts.max(axis=0).tolist() if n else None},
            "feature_distribution": meta.get("feature_sample_counts", {}),
        },
        "sampling_configuration": meta.get("sampling_config", {
            "seed": meta.get("seed"), "distance_bands_m": meta.get("distance_bands_m"),
            "bands_source": meta.get("bands_source"), "near_band_m": meta.get("near_band_m"),
        }),
        "feature_masks_used": meta.get("feature_masks_used", []),
        "provenance": meta,
    }
    if include_arrays:
        report["arrays"] = {"points": pts, "targets": tgt, "category": cat}
    return report


def save_dataset_quality_report(samples: SampleSet, run_dir: str | Path, *,
                                prefix: str = "dataset_quality") -> dict[str, Any]:
    """Write JSON quality report and optional PNG distribution heatmaps."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    report = dataset_quality_report(samples)
    (run_dir / f"{prefix}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out: dict[str, Any] = {"json": str(run_dir / f"{prefix}.json"), "heatmaps": {}}
    # optional visualizations (matplotlib or PIL)
    try:
        from PIL import Image
        pts = np.asarray(samples.points, dtype=np.float64)
        if len(pts) > 0:
            valid = np.isfinite(pts).all(axis=1)
            x = pts[valid, 0]; z = pts[valid, 2]
            xmin, xmax = float(x.min()), float(x.max()) if x.size else (0.0, 1.0)
            zmin, zmax = float(z.min()), float(z.max()) if z.size else (0.0, 1.0)
            res = 96
            ix = np.clip(((x - xmin) / max(xmax - xmin, 1e-9) * (res - 1)).astype(int), 0, res - 1)
            iz = np.clip(((z - zmin) / max(zmax - zmin, 1e-9) * (res - 1)).astype(int), 0, res - 1)
            grid = np.zeros((res, res), dtype=np.float64)
            np.add.at(grid, (iz, ix), 1.0)
            count_img = grid / max(grid.max(), 1.0)
            rgb = np.stack([np.clip(count_img * 3.0, 0, 1), np.clip(count_img * 1.5, 0, 1) * 0.8,
                            (1 - count_img) * 0.35], axis=-1)
            count_path = run_dir / f"{prefix}_sample_density.png"
            Image.fromarray((rgb * 255).astype(np.uint8), mode="RGB").save(count_path)
            out["heatmaps"]["sample_density"] = str(count_path)
            # target-distance heatmap (mean |target| per cell)
            tgt = np.abs(np.asarray(samples.targets, dtype=np.float64)[valid])
            sum_t = np.zeros((res, res)); cnt = np.zeros((res, res))
            np.add.at(sum_t, (iz, ix), np.where(np.isfinite(tgt), tgt, 0.0))
            np.add.at(cnt, (iz, ix), np.where(np.isfinite(tgt), 1.0, 0.0))
            mean_t = np.where(cnt > 0, sum_t / np.maximum(cnt, 1.0), 0.0)
            norm_t = mean_t / max(float(np.percentile(mean_t[cnt > 0], 95)) if (cnt > 0).any() else 1.0, 1e-9)
            norm_t = np.clip(norm_t, 0, 1)
            rgb2 = np.stack([norm_t, np.clip(1.0 - np.abs(norm_t - 0.5) * 2, 0, 1) * 0.7,
                             (1 - norm_t) * 0.8], axis=-1)
            target_path = run_dir / f"{prefix}_distance_distribution.png"
            Image.fromarray((rgb2 * 255).astype(np.uint8), mode="RGB").save(target_path)
            out["heatmaps"]["distance_distribution"] = str(target_path)
    except Exception as exc:
        out["heatmap_error"] = str(exc)
    return out


def heightfield_conversion_error(hf: Heightfield, n_queries: int = 800, seed: int = 0,
                                 grid_step_cells: int = 1) -> dict[str, Any]:
    """Measure how far the slope-scaled approximate SDF is from the true
    Euclidean distance to the sampled heightfield surface.

    True distance is estimated against a dense surface point cloud built from
    the heightfield grid (every ``grid_step_cells`` cell centre).  Error is
    reported on near-surface queries (within ~4 pixels) where the comparison
    is meaningful, separately for the raw vertical residual.
    """
    rng = np.random.default_rng(seed)
    step = max(1, int(grid_step_cells))
    jj, ii = np.mgrid[0:hf.height:step, 0:hf.width:step]
    gxw = (ii.ravel() + 0.5) * hf.pixel_size
    gzw = (jj.ravel() + 0.5) * hf.pixel_size
    gval = hf.data[jj.ravel(), ii.ravel()]
    ok = np.isfinite(gval)
    surf = np.stack([gxw[ok], gval[ok].astype(np.float64), gzw[ok]], axis=1)
    # subsample surface cloud if huge (keeps brute force bounded)
    if surf.shape[0] > 60000:
        sel = rng.choice(surf.shape[0], size=60000, replace=False)
        surf = surf[sel]
    xs, zs, hs = _sample_valid_xz(hf, n_queries, rng)
    sign = rng.choice([-1.0, 1.0], size=hs.size)
    band = 4.0 * hf.pixel_size
    ys = hs + sign * rng.uniform(0.0, band if True else band, size=hs.size)
    q = np.stack([xs, ys, zs], axis=1)
    approx = hf.approx_sdf(q)
    vertical = ys - hs
    d2 = ((q[:, None, :] - surf[None, :, :]) ** 2).sum(axis=2)
    true_d = np.sqrt(d2.min(axis=1)) * np.where(sign >= 0, 1.0, -1.0)
    good = np.isfinite(approx)
    err = approx[good] - true_d[good]
    verr = vertical[good] - true_d[good]
    a_abs = np.abs(err)
    # gradient norm of approx field via finite differences
    eps = hf.pixel_size * 0.05
    grad_norms = []
    for ax in range(3):
        dq = np.zeros(3); dq[ax] = eps
        g = (hf.approx_sdf(q[good] + dq) - hf.approx_sdf(q[good] - dq)) / (2 * eps)
        grad_norms.append(g)
    gn = np.sqrt(sum(g * g for g in grad_norms))
    return {
        "queries": int(good.sum()),
        "surface_cloud_points": int(surf.shape[0]),
        "band_m": band,
        "approx_sdf_mae_m": float(a_abs.mean()),
        "approx_sdf_rmse_m": float(np.sqrt((err ** 2).mean())),
        "approx_sdf_max_abs_m": float(a_abs.max()),
        "approx_sdf_mean_signed_m": float(err.mean()),
        "approx_sdf_mean_abs_rel_to_true": float((a_abs / np.maximum(np.abs(true_d[good]), 1e-6)).mean()),
        "vertical_residual_mae_m": float(np.abs(verr).mean()),
        "vertical_residual_rmse_m": float(np.sqrt((verr ** 2).mean())),
        "approx_gradient_norm_mean": float(gn.mean()),
        "approx_gradient_norm_p95": float(np.percentile(gn, 95)),
        "approx_gradient_norm_max": float(gn.max()),
        "note": (
            "Approx SDF is the slope-scaled heightfield field; error is measured against the "
            "Euclidean distance to the heightfield cell-centre surface cloud (an estimate that "
            "includes grid discretisation).  The vertical residual is not a distance field."
        ),
    }


def voxel_sdf_field(mesh: TriangleMesh, origin, voxel_size: float, dims: tuple[int, int, int]) -> dict[str, Any]:
    """Occupancy + signed distance field (negative inside) on a voxel grid."""
    occ = voxelize_mesh(mesh, origin, voxel_size, dims)
    sdf = signed_distance_from_occupancy(occ, voxel_size, max_distance_cells=min(dims) * 0.5)
    return {"occupancy": occ, "sdf": sdf, "origin": np.asarray(origin, dtype=np.float64),
            "voxel_size": float(voxel_size), "dims": tuple(int(d) for d in dims)}


def sample_voxel_field(field_data: dict[str, Any], points: np.ndarray) -> np.ndarray:
    """Trilinear sample of the voxel SDF field at local points; NaN outside."""
    sdf = field_data["sdf"].astype(np.float64)
    origin = np.asarray(field_data["origin"], dtype=np.float64)
    h = float(field_data["voxel_size"])
    nx, ny, nz = sdf.shape[0], sdf.shape[1], sdf.shape[2]
    pts = np.asarray(points, dtype=np.float64)
    # voxel centres at origin + (i+0.5)*h
    u = (pts[:, 0] - origin[0]) / h - 0.5
    v = (pts[:, 1] - origin[1]) / h - 0.5
    w = (pts[:, 2] - origin[2]) / h - 0.5
    inside = (u >= 0) & (u <= nx - 1) & (v >= 0) & (v <= ny - 1) & (w >= 0) & (w <= nz - 1)
    out = np.full(pts.shape[0], np.nan)
    if not inside.any():
        return out
    uu, vv, ww = u[inside], v[inside], w[inside]
    i0 = np.floor(uu).astype(int); j0 = np.floor(vv).astype(int); k0 = np.floor(ww).astype(int)
    i1 = np.minimum(i0 + 1, nx - 1); j1 = np.minimum(j0 + 1, ny - 1); k1 = np.minimum(k0 + 1, nz - 1)
    fx = uu - i0; fy = vv - j0; fz = ww - k0
    val = 0.0
    for ii, wx in ((i0, 1 - fx), (i1, fx)):
        for jj, wy in ((j0, 1 - fy), (j1, fy)):
            for kk, wz in ((k0, 1 - fz), (k1, fz)):
                val = val + wx * wy * wz * sdf[ii, jj, kk]
    out[inside] = val
    return out


def mesh_ground_truth(
    mesh: TriangleMesh, region_id: str, split: str, seed: int = 0,
    n_surface: int = 4000, n_near: int = 2500, n_interior: int = 1500,
    n_exterior: int = 1500, n_uniform: int = 1000,
    voxel_resolution: int = 32, provenance: str = "simulated",
    pad_cells: float = 1.5,
) -> tuple[SampleSet, dict[str, Any]]:
    """Volumetric ground truth from a watertight triangle mesh.

    Returns (samples, field_data).  Surface samples carry exact zeros and
    measured normals; volume samples use the voxelised signed distance field
    (target type ``voxel_sdf``).  ``provenance`` defaults to ``simulated`` and
    must be set to ``observed`` only for genuinely measured scans.
    """
    rng = np.random.default_rng(seed)
    bmin, bmax = mesh.bounds()
    ext = bmax - bmin
    h = float(max(ext) / max(voxel_resolution - 2 * pad_cells, 1.0))
    origin = bmin - pad_cells * h
    dims = tuple(int(math.ceil(e / h)) + 2 * int(pad_cells) for e in ext)
    dims = tuple(max(8, min(96, d)) for d in dims)
    field_data = voxel_sdf_field(mesh, origin, h, dims)
    box_min = origin.copy()
    box_max = origin + np.array(dims, dtype=np.float64) * h
    occ = field_data["occupancy"]

    def inside_box(p):
        return np.all((p >= box_min) & (p <= box_max), axis=1)

    pts_all: list[np.ndarray] = []
    tgt_all: list[np.ndarray] = []
    tt_all: list[str] = []
    conf_all: list[np.ndarray] = []
    eik_all: list[np.ndarray] = []
    nw_all: list[np.ndarray] = []
    nrm_all: list[np.ndarray] = []

    # surface
    if n_surface > 0:
        sp, sn = sample_surface(mesh, n_surface, seed + 1)
        keep = inside_box(sp)
        sp, sn = sp[keep], sn[keep]
        pts_all.append(sp); tgt_all.append(np.zeros(sp.shape[0])); tt_all.extend(["exact_sdf"] * sp.shape[0])
        conf_all.append(np.ones(sp.shape[0])); eik_all.append(np.ones(sp.shape[0]))
        nw_all.append(np.ones(sp.shape[0])); nrm_all.append(sn)

    # near-surface, uniform, interior/exterior from the voxel field
    def add_volume(p: np.ndarray, ew: float, tt: str = "voxel_sdf", c: float = 0.9, nw: float = 0.0):
        p = p[inside_box(p)]
        t = sample_voxel_field(field_data, p)
        ok = np.isfinite(t)
        p, t = p[ok], t[ok]
        if p.shape[0] == 0:
            return
        pts_all.append(p); tgt_all.append(t); tt_all.extend([tt] * p.shape[0])
        conf_all.append(np.full(p.shape[0], c)); eik_all.append(np.full(p.shape[0], ew))
        nw_all.append(np.full(p.shape[0], nw)); nrm_all.append(np.zeros((p.shape[0], 3)))

    if n_near > 0:
        sp, _ = sample_surface(mesh, n_near, seed + 2)
        nr = rng.standard_normal((sp.shape[0], 3))
        nr /= np.linalg.norm(nr, axis=1, keepdims=True)
        band = 1.5 * h
        p = sp + nr * rng.uniform(-band, band, size=(sp.shape[0], 1))
        add_volume(p, ew=0.8)
    if n_uniform > 0:
        add_volume(rng.uniform(box_min, box_max, size=(n_uniform, 3)), ew=0.15, c=0.8)
    if n_interior > 0:
        idx = np.argwhere(occ)
        if idx.size:
            pick = idx[rng.integers(0, len(idx), size=n_interior)]
            p = origin + (pick + rng.random(pick.shape)) * h
            add_volume(p, ew=0.15)
    if n_exterior > 0:
        idx = np.argwhere(~occ)
        if idx.size:
            pick = idx[rng.integers(0, len(idx), size=n_exterior)]
            p = origin + (pick + rng.random(pick.shape)) * h
            add_volume(p, ew=0.15, c=0.8)

    points = np.concatenate(pts_all, axis=0)
    n = points.shape[0]
    s = SampleSet(
        points=points, targets=np.concatenate(tgt_all),
        target_type=np.asarray(tt_all, dtype="U24"),
        confidence=np.concatenate(conf_all).astype(np.float32),
        provenance=_fill_str(n, provenance, "U12"),
        region=_fill_str(n, region_id, "U40"),
        split=_fill_str(n, split, "U16"),
        eikonal_weight=np.concatenate(eik_all).astype(np.float32),
        normal_weight=np.concatenate(nw_all).astype(np.float32),
        normals=np.concatenate(nrm_all, axis=0).astype(np.float32),
        metadata={
            "source_type": "mesh_volume",
            "provenance": provenance,
            "region": region_id, "split": split, "seed": seed,
            "domain_min": box_min.tolist(), "domain_max": box_max.tolist(),
            "voxel_size_m": h, "voxel_dims": list(dims),
            "sign_convention": "negative inside the closed mesh, positive outside",
            "note": "Volumetric mesh source. Volume samples use a voxel SDF field (approximate distance, reliable sign).",
            "field_classification": {
                "dominant_field_class": APPROXIMATE_SDF,
                "is_exact_sdf": False,
                "class_counts": {"EXACT_SDF": int(n_surface), "APPROXIMATE_SDF": int(n - n_surface)},
                "note": "Mesh surface samples carry exact zero targets and measured normals; volume samples use an approximate voxel SDF field.",
            },
        },
    )
    return s, field_data


def analytic_plane_validation(seed: int = 0) -> dict[str, Any]:
    """Analytic sanity check: on a planar slope the slope-scaled heightfield
    field equals the exact signed distance to the plane and has unit gradient."""
    px = 30.0
    w = h = 32
    xs = (np.arange(w) + 0.5) * px
    zs = (np.arange(h) + 0.5) * px
    gx, gz = np.meshgrid(xs, zs)
    a, b, c = 0.35, -0.2, 120.0
    hf = Heightfield(w, h, 0.0, h * px, px, 32628, (a * gx + b * gz + c).astype(np.float32))
    rng = np.random.default_rng(seed)
    q = np.stack([rng.uniform(5 * px, 27 * px, 500), rng.uniform(0, 120, 500), rng.uniform(5 * px, 27 * px, 500)], axis=1)
    approx = hf.approx_sdf(q)
    exact = (q[:, 1] - (a * q[:, 0] + b * q[:, 2] + c)) / math.sqrt(1 + a * a + b * b)
    eps = 1e-3
    grads = []
    for ax in range(3):
        dq = np.zeros(3); dq[ax] = eps
        grads.append((hf.approx_sdf(q + dq) - hf.approx_sdf(q - dq)) / (2 * eps))
    gn = np.sqrt(sum(g * g for g in grads))
    return {
        "max_abs_error_m": float(np.abs(approx - exact).max()),
        "gradient_norm_min": float(gn.min()),
        "gradient_norm_max": float(gn.max()),
        "passed": bool(np.abs(approx - exact).max() < 1e-3 and abs(gn.min() - 1.0) < 1e-3 and abs(gn.max() - 1.0) < 1e-3),
    }
