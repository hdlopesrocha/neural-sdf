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
from typing import Any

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

    def __post_init__(self) -> None:
        n = int(np.asarray(self.points).shape[0])
        if self.field_class is None:
            self.field_class = infer_field_classes(self.target_type)
        else:
            fc = np.asarray(self.field_class, dtype=FIELD_CLASS_DTYPE)
            if fc.shape[0] != n:
                raise ValueError(f"field_class length {fc.shape[0]} != sample count {n}")
            self.field_class = fc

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
            dict(self.metadata), self.field_class[mask],
        )

    def save(self, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(self.metadata)
        if metadata:
            meta.update(metadata)
        np.savez_compressed(
            p, points=self.points.astype(np.float32), targets=self.targets.astype(np.float32),
            target_type=self.target_type.astype("U24"), confidence=self.confidence.astype(np.float32),
            provenance=self.provenance.astype("U12"), region=self.region.astype("U40"),
            split=self.split.astype("U16"), eikonal_weight=self.eikonal_weight.astype(np.float32),
            normal_weight=self.normal_weight.astype(np.float32), normals=self.normals.astype(np.float32),
            metadata_json=np.array(json.dumps(meta)),
            field_class=np.asarray(self.field_class, dtype=FIELD_CLASS_DTYPE),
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
        )

    @staticmethod
    def concat(sets: list["SampleSet"]) -> "SampleSet":
        if not sets:
            raise ValueError("no sample sets to concatenate")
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
            field_class=samples.field_class.copy())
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


def heightfield_ground_truth(
    hf: Heightfield, region_id: str, split: str,
    n_surface: int = 4000, n_near: int = 3000, n_interior: int = 1500,
    n_exterior: int = 1500, n_uniform: int = 1000, seed: int = 0,
    near_band_m: float | None = None, y_bounds: tuple[float, float] | None = None,
    max_valid_fraction: float = 0.98,
    sample_box_local: tuple[float, float, float, float] | None = None,
    domain_box_min: np.ndarray | None = None, domain_box_max: np.ndarray | None = None,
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
    near_band = float(near_band_m if near_band_m is not None else max(2.0 * hf.pixel_size, 20.0))
    margin = max(1.0, 0.02 * (box_max[1] - box_min[1]))

    def sample_xz(n):
        return _sample_valid_xz(hf, n, rng, bx0, bz0, bx1, bz1)

    pts: list[np.ndarray] = []
    tgt: list[np.ndarray] = []
    ttype: list[str] = []
    conf: list[np.ndarray] = []
    prov: list[str] = []
    eik_w: list[np.ndarray] = []
    nrm_w: list[np.ndarray] = []
    nrms: list[np.ndarray] = []

    def add(p: np.ndarray, t: np.ndarray, tt: str, c: np.ndarray, pv: str,
            ew: np.ndarray, nw: np.ndarray, nn: np.ndarray) -> None:
        if p.shape[0] == 0:
            return
        pts.append(p); tgt.append(t); ttype.extend([tt] * p.shape[0]); conf.append(c)
        prov.extend([pv] * p.shape[0]); eik_w.append(ew); nrm_w.append(nw); nrms.append(nn)

    # --- surface samples -------------------------------------------------
    xs, zs, hs = sample_xz(n_surface)
    n = xs.size
    _, gx, gz = hf.sample_with_gradient(xs, zs)
    p = np.stack([xs, hs, zs], axis=1)
    nrm = np.stack([-gx, np.ones(n), -gz], axis=1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    add(p, np.zeros(n), "approx_heightfield", np.ones(n), "observed",
        np.ones(n), np.ones(n), nrm)

    # --- near-surface samples along the normal ----------------------------
    if n_near > 0:
        xs, zs, hs = sample_xz(n_near)
        n = xs.size
        _, gx, gz = hf.sample_with_gradient(xs, zs)
        nrm = np.stack([-gx, np.ones(n), -gz], axis=1)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        base = np.stack([xs, hs, zs], axis=1)
        offs = rng.uniform(-near_band, near_band, size=(n, 1))
        sign = np.where(offs[:, 0] >= 0, 1.0, -1.0)[:, None]
        p = base + nrm * offs
        # keep inside the domain box
        inside = np.ones(n, dtype=bool)
        for ax in range(3):
            inside &= (p[:, ax] >= box_min[ax]) & (p[:, ax] <= box_max[ax])
        p, nrm, offs = p[inside], nrm[inside], offs[inside]
        t = hf.approx_sdf(p)
        ok = np.isfinite(t)
        p, t, nrm, offs = p[ok], t[ok], nrm[ok], offs[ok]
        n = p.shape[0]
        # confidence decays gently away from the surface, still observed data
        w = 0.5 + 0.5 * np.exp(-(offs[:, 0] / max(near_band, 1e-6)) ** 2)
        add(p, t, "approx_heightfield", w, "observed",
            0.6 + 0.4 * np.exp(-(offs[:, 0] / max(near_band, 1e-6)) ** 2), np.ones(n), nrm)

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
            np.ones(n) * 0.15, np.zeros(n), np.zeros((n, 3)))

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
            np.ones(n) * 0.15, np.zeros(n), np.zeros((n, 3)))

    # --- uniform volume samples (general coverage) ------------------------
    if n_uniform > 0:
        cand = np.stack([rng.uniform(bx0, bx1, size=n_uniform), rng.uniform(box_min[1], box_max[1], size=n_uniform), rng.uniform(bz0, bz1, size=n_uniform)], axis=1)
        t = hf.approx_sdf(cand)
        ok = np.isfinite(t)
        cand, t = cand[ok], t[ok]
        n = cand.shape[0]
        add(cand, t, "approx_heightfield", np.ones(n) * 0.8, "observed",
            np.ones(n) * 0.1, np.zeros(n), np.zeros((n, 3)))

    points = np.concatenate(pts, axis=0)
    targets = np.concatenate(tgt, axis=0)
    n_total = points.shape[0]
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
    )
    s.metadata["counts"] = {
        "surface": int(n_surface if n_surface else 0), "total": n_total,
    }
    return s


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
