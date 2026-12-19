"""Cached sample-set construction for experiments.

Train/validation samples for in-region model selection use a spatially
held-out block (default 900 m x 900 m, with a 100 m buffer excluded from
training) inside the training region, so neighbouring samples never leak
across the split.  Geographic regions from datasets/splits.py are used for
transfer / cross-region evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..config import ProjectPaths, canonical_json, config_hash, read_json, write_json
from ..datasets.groundtruth import (
    SampleSet, domain_box_for_heightfield, heightfield_ground_truth,
    resolution_aware_bands, save_dataset_quality_report,
)
from ..datasets.prepare import load_region, processed_path
from ..datasets.splits import get_region
from ..config import file_sha256

SAMPLING_ALGORITHM_VERSION = 2
GROUND_TRUTH_ALGORITHM_VERSION = 2
FEATURE_EXTRACTION_VERSION = 1

DEFAULT_COUNTS = {
    "surface": 16000, "near": 8000, "interior": 3000, "exterior": 3000, "uniform": 2500,
}
DEFAULT_VAL_COUNTS = {
    "surface": 1200, "near": 700, "interior": 300, "exterior": 300, "uniform": 250,
}
DEFAULT_VAL_BOX = (2550.0, 2550.0, 3450.0, 3450.0)  # 900 m x 900 m block
DEFAULT_BUFFER_M = 100.0


def sample_cache_path(tag: str) -> Path:
    d = ProjectPaths().cache_dir / "samples"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{tag}.npz"


def region_domain(region_id: str):
    hf = load_region(region_id)
    return domain_box_for_heightfield(hf)


def region_source_checksum(region_id: str) -> str | None:
    """SHA-256 of the processed source heightfield (sidecar or file hash)."""
    p = processed_path(region_id)
    if not p.exists():
        return None
    side = p.with_suffix(p.suffix + ".json")
    if side.exists():
        try:
            meta = json.loads(side.read_text(encoding="utf-8"))
            if meta.get("sha256"):
                return str(meta["sha256"])
        except Exception:
            pass
    return file_sha256(p)


def sampling_fingerprint(region_id: str, split_name: str, counts: dict[str, Any],
                         *, seed: int, val_box, buffer_m: float,
                         sample_box_local, exclude_box_local, exclude_buffer_m: float,
                         feature_config: dict[str, Any] | None = None,
                         distance_bands_m=None, n_surface_curvature: int = 0,
                         gt_algorithm: str = "approx_heightfield") -> dict[str, Any]:
    """Cache key components required for reproducible sample caches."""
    src_sha = region_source_checksum(region_id)
    region = get_region(region_id)
    hf_meta: dict[str, Any] = {}
    try:
        p = processed_path(region_id)
        side = p.with_suffix(p.suffix + ".json")
        if side.exists():
            m = json.loads(side.read_text(encoding="utf-8"))
            stats = m.get("stats", {}) if isinstance(m.get("stats"), dict) else {}
            hf_meta = {
                "resolution_m": m.get("pixel_size_m", stats.get("pixel_size_m")),
                "epsg": m.get("epsg", stats.get("epsg")),
                "vertical_reference": m.get("vertical_reference"),
                "processing_algorithm_version": m.get("processing_algorithm_version"),
                "sdf_ground_truth_algorithm_version": m.get("sdf_ground_truth_algorithm_version"),
                "source_sha256": m.get("sha256"),
            }
    except Exception:
        pass
    key = {
        "sampling_algorithm_version": SAMPLING_ALGORITHM_VERSION,
        "ground_truth_algorithm_version": GROUND_TRUTH_ALGORITHM_VERSION,
        "feature_extraction_version": FEATURE_EXTRACTION_VERSION if feature_config else None,
        "source_region": region_id, "source_product_id": region.get("source_id"),
        "source_sha256": src_sha, "heightfield_meta": hf_meta,
        "split": split_name, "counts": counts, "seed": int(seed),
        "val_box": list(val_box) if val_box is not None else None,
        "buffer_m": float(buffer_m),
        "sample_box_local": list(sample_box_local) if sample_box_local is not None else None,
        "exclude_box_local": list(exclude_box_local) if exclude_box_local is not None else None,
        "exclude_buffer_m": float(exclude_buffer_m),
        "ground_truth_target": gt_algorithm,
        "distance_bands_m": list(distance_bands_m) if distance_bands_m is not None else None,
        "n_surface_curvature": int(n_surface_curvature),
        "feature_config": feature_config,
    }
    return {"fingerprint": config_hash(key), "components": key}


def build_region_samples(
    region_id: str, split_name: str = "train",
    *,
    counts: dict[str, int] | None = None,
    val_box: tuple[float, float, float, float] | None = DEFAULT_VAL_BOX,
    buffer_m: float = DEFAULT_BUFFER_M,
    seed: int = 0,
    sample_box_local: tuple[float, float, float, float] | None = None,
    exclude_box_local: tuple[float, float, float, float] | None = None,
    exclude_buffer_m: float = 0.0,
    cache_tag: str | None = None,
    use_cache: bool = True,
    feature_config: dict[str, Any] | None = None,
    distance_bands_m=None,
    n_surface_curvature: int = 0,
    ground_truth: str = "approx_heightfield",
    quality_artifacts: bool = False,
) -> SampleSet:
    """Build (or load cached) samples for a region split.

    The domain box always comes from the full region so that train and
    validation samples share normalisation bounds.

    Cache invalidation: every cached sample set carries a fingerprint over
    source SHA-256, product identifier, processing/ground-truth/sampling/
    feature-extraction versions, resolution/CRS metadata, counts, seed,
    spatial boxes, distance bands and feature config.  Legacy cache files are
    preserved; on mismatch a new fingerprinted cache file is written instead
    of silently reusing stale samples.
    """
    c = dict(DEFAULT_COUNTS if split_name == "train" else DEFAULT_VAL_COUNTS)
    if counts:
        c.update(counts)
    fp = sampling_fingerprint(
        region_id, split_name, c, seed=seed, val_box=val_box, buffer_m=buffer_m,
        sample_box_local=sample_box_local, exclude_box_local=exclude_box_local,
        exclude_buffer_m=exclude_buffer_m, feature_config=feature_config,
        distance_bands_m=distance_bands_m, n_surface_curvature=n_surface_curvature,
        gt_algorithm=ground_truth + ("" if not feature_config else "+features"))
    fingerprint = fp["fingerprint"]
    cache_path = None
    if cache_tag:
        base_p = sample_cache_path(cache_tag)
        versioned_p = base_p.with_name(f"{cache_tag}__{fingerprint[:12]}.npz")
        cache_path = versioned_p
        if use_cache:
            for cand in (versioned_p, base_p):
                if cand.exists():
                    try:
                        s = SampleSet.load(cand)
                    except Exception:
                        continue
                    meta = s.metadata or {}
                    if meta.get("sampling_fingerprint") == fingerprint:
                        return s
    hf = load_region(region_id)
    region = get_region(region_id)
    dmin, dmax = domain_box_for_heightfield(hf)
    # Validation samples are generated directly inside the held-out block
    # (not drawn region-wide and filtered) so the requested counts are met.
    generation_box = val_box if (split_name == "val" and val_box is not None) else sample_box_local
    feature_masks = None
    feature_counts = None
    feature_meta = None
    if feature_config:
        from ..datasets.geomorphology import extract_geomorphology, geomorphology_summary
        geo = extract_geomorphology(
            hf,
            scales_m=feature_config.get("scales_m"),
            channel_threshold_cells=float(feature_config.get("channel_threshold_cells", 50.0)),
            cliff_slope_deg=float(feature_config.get("cliff_slope_deg", 35.0)),
            primary_scale_m=feature_config.get("primary_scale_m"),
        )
        feature_masks = geo["masks"]
        feature_counts = dict(feature_config.get("feature_counts", {}))
        feature_meta = geomorphology_summary(geo)
    gt_kwargs = {}
    if ground_truth == "triangulated":
        from ..datasets.geometry import triangulated_terrain_ground_truth
        full, _, tri_info = triangulated_terrain_ground_truth(
            hf, region_id, "train" if split_name == "train" else split_name,
            max_depth=int(feature_config.get("triangulation_max_depth", 3)) if feature_config else 3,
            error_tolerance_m=float(feature_config.get("triangulation_tolerance_m", 2.0)) if feature_config else 2.0,
            feature_masks=feature_masks, seed=seed,
            n_surface=int(c["surface"]), n_near=int(c["near"]), n_interior=int(c["interior"]),
            n_exterior=int(c["exterior"]), n_uniform=int(c["uniform"]),
            near_band_m=None,
            box_local=generation_box,
        )
        full.metadata["ground_truth_type"] = "triangulated"
    else:
        full = heightfield_ground_truth(
            hf, region_id, "train" if split_name == "train" else split_name,
            n_surface=int(c["surface"]), n_near=int(c["near"]), n_interior=int(c["interior"]),
            n_exterior=int(c["exterior"]), n_uniform=int(c["uniform"]), seed=seed,
            domain_box_min=dmin, domain_box_max=dmax, sample_box_local=generation_box,
            distance_bands_m=distance_bands_m,
            n_surface_curvature=int(n_surface_curvature),
            feature_masks=feature_masks, feature_counts=feature_counts,
        )
    pts = full.points
    mask = np.ones(len(full), dtype=bool)

    def in_box(box, buf):
        x0, z0, x1, z1 = box
        return ((pts[:, 0] >= x0 - buf) & (pts[:, 0] <= x1 + buf) &
                (pts[:, 2] >= z0 - buf) & (pts[:, 2] <= z1 + buf))

    if split_name == "train" and exclude_box_local is not None:
        mask &= ~in_box(exclude_box_local, exclude_buffer_m)
    if split_name == "val" and val_box is not None:
        mask &= in_box(val_box, 0.0)
    if sample_box_local is not None and split_name not in ("val",):
        mask &= in_box(sample_box_local, 0.0)
    out = full.subset(mask)
    # Round-trip through the on-disk float32 precision so fresh runs and runs
    # loading the cached NPZ are bit-identical (reproducible experiments).
    out.points = out.points.astype(np.float32).astype(np.float64)
    out.targets = out.targets.astype(np.float32).astype(np.float64)
    out.normals = out.normals.astype(np.float32)
    out.confidence = out.confidence.astype(np.float32)
    out.eikonal_weight = out.eikonal_weight.astype(np.float32)
    out.normal_weight = out.normal_weight.astype(np.float32)
    out.metadata["split_name"] = split_name
    out.metadata["domain_min"] = list(map(float, dmin))
    out.metadata["domain_max"] = list(map(float, dmax))
    out.metadata["heightfield_bounds_utm"] = list(hf.bounds_utm)
    out.metadata["epsg"] = int(hf.epsg)
    out.metadata["val_box_local"] = list(val_box) if val_box is not None else None
    out.metadata["buffer_m"] = float(buffer_m)
    out.metadata["source_sha256"] = fp["components"].get("source_sha256")
    out.metadata["sampling_fingerprint"] = fingerprint
    out.metadata["cache_key_components"] = fp["components"]
    out.metadata["sampling_algorithm_version"] = SAMPLING_ALGORITHM_VERSION
    out.metadata["ground_truth_algorithm_version"] = GROUND_TRUTH_ALGORITHM_VERSION
    if feature_meta is not None:
        out.metadata["geomorphology"] = feature_meta
        out.metadata["feature_extraction_version"] = FEATURE_EXTRACTION_VERSION
    if cache_path is not None:
        out.save(cache_path, metadata=out.metadata)
    if quality_artifacts and cache_tag:
        try:
            out_dir = ProjectPaths().results_dir / "dataset_quality"
            save_dataset_quality_report(out, out_dir, prefix=cache_tag)
        except Exception:
            pass
    return out


def get_train_val_samples(
    region_id: str = "madeira_central", *,
    val_box: tuple[float, float, float, float] | None = DEFAULT_VAL_BOX,
    buffer_m: float = DEFAULT_BUFFER_M,
    counts: dict[str, int] | None = None,
    val_counts: dict[str, int] | None = None,
    seed: int = 1,
    cache_tag: str | None = None,
    use_cache: bool = True,
) -> tuple[SampleSet, SampleSet]:
    """Dense train samples + spatially disjoint validation-block samples."""
    vb = tuple(val_box) if val_box is not None else None
    vkey = "nobox" if vb is None else "-".join(str(int(v)) for v in vb)
    tag_base = cache_tag or region_id
    train_tag = f"{tag_base}_train_{vkey}"
    val_tag = f"{tag_base}_val_{vkey}"
    train = build_region_samples(
        region_id, "train", counts=counts, val_box=vb, buffer_m=buffer_m, seed=seed,
        exclude_box_local=vb, exclude_buffer_m=buffer_m, cache_tag=train_tag, use_cache=use_cache,
    )
    val = build_region_samples(
        region_id, "val", counts=val_counts, val_box=vb, seed=seed + 1,
        cache_tag=val_tag, use_cache=use_cache,
    )
    return train, val


def small_evolution_samples(region_id: str = "madeira_central",
                            val_box: tuple[float, float, float, float] = DEFAULT_VAL_BOX,
                            cache_tag: str = "evolution_small") -> tuple[SampleSet, SampleSet]:
    train_c = {"surface": 2600, "near": 1300, "interior": 450, "exterior": 450, "uniform": 400}
    val_c = {"surface": 700, "near": 400, "interior": 200, "exterior": 200, "uniform": 150}
    return get_train_val_samples(region_id, val_box=val_box, counts=train_c, val_counts=val_c,
                                 seed=11, cache_tag=cache_tag)


def full_region_eval_samples(region_id: str, seed: int = 77, counts: dict[str, int] | None = None,
                             tag: str | None = None) -> SampleSet:
    """Evaluation sample set covering a whole region (for cross-region tests)."""
    c = counts or {"surface": 1500, "near": 900, "interior": 350, "exterior": 350, "uniform": 300}
    return build_region_samples(region_id, "test", counts=c, val_box=None, seed=seed,
                                cache_tag=tag or f"{region_id}_eval_whole", use_cache=True)
