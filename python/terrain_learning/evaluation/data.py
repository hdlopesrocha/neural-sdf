"""Cached sample-set construction for experiments.

Train/validation samples for in-region model selection use a spatially
held-out block (default 900 m x 900 m, with a 100 m buffer excluded from
training) inside the training region, so neighbouring samples never leak
across the split.  Geographic regions from datasets/splits.py are used for
transfer / cross-region evaluation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..config import ProjectPaths, read_json, write_json
from ..datasets.groundtruth import (
    SampleSet, domain_box_for_heightfield, heightfield_ground_truth,
)
from ..datasets.prepare import load_region
from ..datasets.splits import get_region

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
) -> SampleSet:
    """Build (or load cached) samples for a region split.

    The domain box always comes from the full region so that train and
    validation samples share normalisation bounds.
    """
    if cache_tag and use_cache:
        p = sample_cache_path(cache_tag)
        if p.exists():
            s = SampleSet.load(p)
            return s
    hf = load_region(region_id)
    region = get_region(region_id)
    dmin, dmax = domain_box_for_heightfield(hf)
    c = dict(DEFAULT_COUNTS if split_name == "train" else DEFAULT_VAL_COUNTS)
    if counts:
        c.update(counts)
    # Validation samples are generated directly inside the held-out block
    # (not drawn region-wide and filtered) so the requested counts are met.
    generation_box = val_box if (split_name == "val" and val_box is not None) else sample_box_local
    full = heightfield_ground_truth(
        hf, region_id, "train" if split_name == "train" else split_name,
        n_surface=int(c["surface"]), n_near=int(c["near"]), n_interior=int(c["interior"]),
        n_exterior=int(c["exterior"]), n_uniform=int(c["uniform"]), seed=seed,
        domain_box_min=dmin, domain_box_max=dmax, sample_box_local=generation_box,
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
    if cache_tag:
        out.save(sample_cache_path(cache_tag), metadata=out.metadata)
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
