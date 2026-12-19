"""Conditioning and masked multi-task target assembly for existing samples.

Bridges MultimodalTerrainDataset / ConditioningProvider and geomorphology to
the existing SampleSet/Sampler/Trainer stack without changing legacy formats
when conditioning is unused.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .groundtruth import SampleSet
from .raster import Heightfield


def _sample_grid(arr: np.ndarray, grid: Heightfield, x: np.ndarray, z: np.ndarray) -> np.ndarray:
    hf = Heightfield(grid.width, grid.height, grid.origin_e, grid.origin_n, grid.pixel_size,
                     grid.epsg, np.asarray(arr, dtype=np.float32), {})
    return np.asarray(hf.sample(x, z), dtype=np.float64)


def geomorphology_task_targets(hf: Heightfield, points: np.ndarray, *, scale_m: float | None = None,
                               channel_threshold_cells: float = 12.0,
                               include_landcover: np.ndarray | None = None,
                               include_geology: np.ndarray | None = None,
                               geology_categories: Sequence[str] | None = None) -> dict[str, Any]:
    """Derive masked auxiliary targets from a heightfield at sample points.

    All derived targets are labelled with source ``derived:geomorphometry`` or
    ``derived:hydrology``; no observed climate/geology data is fabricated.
    ``include_landcover``/``include_geology`` must be explicit user-provided
    categorical grids with their own provenance.
    """
    from .geomorphology import compute_scale_features, extract_hydrology
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    x, z = pts[:, 0], pts[:, 2]
    scale = float(scale_m or max(2.0 * hf.pixel_size, 25.0))
    gf = compute_scale_features(hf, scale, cliff_slope_deg=35.0)
    hyd = extract_hydrology(hf, channel_threshold_cells=channel_threshold_cells)
    targets: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    specs: dict[str, dict[str, Any]] = {}

    def add_reg(name: str, grid_arr: np.ndarray, source: str, dim: int = 1) -> None:
        v = _sample_grid(grid_arr, hf, x, z)
        if dim == 1:
            arr = v.reshape(-1, 1)
        else:
            arr = v
        ok = np.isfinite(arr).all(axis=1) if arr.ndim == 2 else np.isfinite(arr)
        targets[name] = arr.astype(np.float64)
        masks[name] = ok.astype(bool)
        specs[name] = {"type": "regression", "dim": int(dim), "weight": 1.0, "charge": source}

    add_reg("slope_deg", gf["slope_deg"], "derived:geomorphometry")
    rad = np.radians(gf["aspect_deg"])
    aspect = np.stack([np.sin(rad), np.cos(rad)], axis=-1)
    v = _sample_grid(np.moveaxis(aspect, -1, 0)[0], hf, x, z)
    v2 = _sample_grid(np.moveaxis(aspect, -1, 0)[1], hf, x, z)
    targets["aspect_sin_cos"] = np.stack([v, v2], axis=1)
    masks["aspect_sin_cos"] = np.isfinite(targets["aspect_sin_cos"]).all(axis=1)
    specs["aspect_sin_cos"] = {"type": "regression", "dim": 2, "weight": 0.5, "charge": "derived:geomorphometry"}
    add_reg("curvature", gf["mean_curvature"], "derived:geomorphometry")
    add_reg("roughness", gf["roughness"], "derived:geomorphometry")
    add_reg("ridge_likelihood", gf["ridge_likelihood"], "derived:geomorphometry")
    add_reg("valley_likelihood", gf["valley_likelihood"], "derived:geomorphometry")
    add_reg("flow_log_accumulation", np.log1p(hyd["accumulation_cells"]), "derived:hydrology")
    add_reg("water_mask", (hyd["lake_mask"] | hyd["channel_mask"]).astype(np.float64), "derived:hydrology")
    if include_landcover is not None:
        vv = _sample_grid(np.asarray(include_landcover, dtype=np.float64), hf, x, z)
        ok = np.isfinite(vv)
        targets["landcover"] = np.rint(np.where(ok, vv, 0.0)).astype(np.float64).reshape(-1, 1)
        masks["landcover"] = ok
        specs["landcover"] = {"type": "classification", "dim": int(np.nanmax(include_landcover) + 1),
                              "weight": 1.0, "charge": "observed_or_provided:landcover"}
    if include_geology is not None:
        vv = _sample_grid(np.asarray(include_geology, dtype=np.float64), hf, x, z)
        ok = np.isfinite(vv)
        targets["geology"] = np.rint(np.where(ok, vv, 0.0)).astype(np.float64).reshape(-1, 1)
        masks["geology"] = ok
        specs["geology"] = {"type": "classification", "dim": int(np.nanmax(include_geology) + 1),
                            "weight": 1.0, "charge": "provided_geology_labels"}
    return {"aux_targets": targets, "aux_masks": masks, "task_specs": specs,
            "provenance": "derived from the heightfield; auxiliary labels are not additional observations"}


def attach_conditioning(samples: SampleSet, provider, *, aux_targets: dict[str, np.ndarray] | None = None,
                        aux_masks: dict[str, np.ndarray] | None = None,
                        task_specs: dict[str, Any] | None = None,
                        metadata_extra: dict[str, Any] | None = None) -> SampleSet:
    """Return a SampleSet with conditioning columns and masked aux targets."""
    batch = provider.sample(samples.points)
    targets = {k: np.asarray(v, dtype=np.float64) for k, v in (aux_targets or {}).items()}
    masks = {k: np.asarray(v, dtype=bool) for k, v in (aux_masks or {}).items()}
    for k in targets:
        if k not in masks:
            arr = targets[k]
            masks[k] = np.all(np.isfinite(arr), axis=1) if arr.ndim > 1 else np.isfinite(arr)
    meta = dict(samples.metadata or {})
    meta["conditioning"] = provider.descriptor()
    if task_specs is not None:
        meta["multitask_specs"] = task_specs
    if metadata_extra:
        meta.update(metadata_extra)
    return SampleSet(
        points=samples.points.copy(), targets=samples.targets.copy(), target_type=samples.target_type.copy(),
        confidence=samples.confidence.copy(), provenance=samples.provenance.copy(),
        region=samples.region.copy(), split=samples.split.copy(),
        eikonal_weight=samples.eikonal_weight.copy(), normal_weight=samples.normal_weight.copy(),
        normals=samples.normals.copy(), metadata=meta, field_class=samples.field_class.copy(),
        category=samples.category.copy(), curvature=samples.curvature.copy(),
        condition_numeric=batch.numeric, condition_valid=batch.valid,
        condition_categorical=batch.categorical, condition_categorical_valid=batch.categorical_valid,
        aux_targets=targets, aux_masks=masks,
    )


def build_conditioned_samples_from_heightfield(hf: Heightfield, base_samples: SampleSet | None = None, *,
                                               region_id: str = "conditioned_synthetic",
                                               n_surface: int = 60, n_near: int = 40,
                                               n_interior: int = 15, n_exterior: int = 15, n_uniform: int = 15,
                                               seed: int = 0, extra_numeric: dict[str, np.ndarray] | None = None,
                                               extra_categorical: dict[str, tuple[np.ndarray, list[str]]] | None = None,
                                               geomorphology_scale_m: float | None = None,
                                               include_landcover: np.ndarray | None = None,
                                               include_geology: np.ndarray | None = None) -> tuple[SampleSet, dict[str, Any], Any]:
    """Build conditioning provider, sample set and task specs from a heightfield.

    Extra numeric/categorical layers are attached with explicit derived/prior
    provenance; they are intended for caller-supplied aligned layers.
    """
    from .groundtruth import heightfield_ground_truth
    from .multimodal import ConditioningProvider, LayerMetadata, MultimodalTerrainDataset, required_provenance
    if base_samples is None:
        base_samples = heightfield_ground_truth(
            hf, region_id, "train", n_surface=n_surface, n_near=n_near, n_interior=n_interior,
            n_exterior=n_exterior, n_uniform=n_uniform, seed=seed,
            near_band_m=max(2.0 * hf.pixel_size, 2.0), max_valid_fraction=0.9)
    dataset = MultimodalTerrainDataset(hf, name=region_id)
    for name, arr in (extra_numeric or {}).items():
        meta = required_provenance(
            name=name, source="caller_supplied_aligned_layer", version="1", licence="unspecified",
            crs=f"EPSG:{hf.epsg}", vertical_reference=hf.metadata.get("vertical_reference", "unknown"),
            resolution_m=float(hf.pixel_size), acquisition_date=None, temporal_coverage="unspecified",
            uncertainty_m=None, transformation_history=["aligned to reference heightfield grid"],
            provenance_kind="derived", role="conditioning_numeric", units="standardised_or_native",
            notes="caller-supplied numeric conditioning; provenance recorded by caller")
        dataset.add_array_layer(arr, meta, allow_vertical_reference_mismatch=True)
    for name, (arr, vocab) in (extra_categorical or {}).items():
        meta = required_provenance(
            name=name, source="caller_supplied_aligned_layer", version="1", licence="unspecified",
            crs=f"EPSG:{hf.epsg}", vertical_reference="n/a", resolution_m=float(hf.pixel_size),
            acquisition_date=None, temporal_coverage="unspecified", uncertainty_m=None,
            transformation_history=["aligned to reference heightfield grid"], provenance_kind="derived",
            role="conditioning_categorical", units="class_id", extra={"categories": list(vocab)},
            notes="caller-supplied categorical conditioning; labels are not authoritative geological names")
        dataset.add_array_layer(arr, meta, categories=vocab, allow_vertical_reference_mismatch=True)
    provider = ConditioningProvider.from_dataset(dataset, geomorphology_scale_m=geomorphology_scale_m,
                                                 include_geometry=True)
    if include_landcover is None and extra_categorical and "landcover" in extra_categorical:
        include_landcover = extra_categorical["landcover"][0]
    if include_geology is None and extra_categorical and "geology" in extra_categorical:
        include_geology = extra_categorical["geology"][0]
    aux = geomorphology_task_targets(hf, base_samples.points, scale_m=geomorphology_scale_m,
                                     include_landcover=include_landcover, include_geology=include_geology)
    conditioned = attach_conditioning(base_samples, provider, aux_targets=aux["aux_targets"],
                                      aux_masks=aux["aux_masks"], task_specs=aux["task_specs"])
    return conditioned, aux, provider
