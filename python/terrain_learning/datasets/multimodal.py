"""Multimodal Earth-observation dataset foundations.

This module extends the existing heightfield/registry/vertical stack with an
explicit provenance contract, a continuous land--ocean solid representation and
a point-sampling conditioning provider.  It deliberately does **not** turn
catalogue-only products into fake local data: every layer carries its source,
licence, CRS, vertical reference, resolution, uncertainty, acquisition date and
provenance kind (measured / derived / simulated / manual_annotated / synthetic).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from .raster import Heightfield, gdal_available, read_envi, warp_to_heightfield

PROVENANCE_KINDS = ("measured", "derived", "simulated", "manual_annotated", "synthetic")
ELEVATION_ROLES = ("land_elevation", "bathymetry", "dsm", "water_surface")
CONDITIONING_ROLES = ("conditioning_numeric", "conditioning_categorical", "geology", "landcover", "climate")
LAYER_ROLES = ("land_elevation", "bathymetry", "dsm", "water_surface") + CONDITIONING_ROLES
SOURCE_RAW = "measured"
SOURCE_DERIVED = "derived"


class ProvenanceError(ValueError):
    pass


@dataclass
class LayerMetadata:
    """Required provenance/quality record for every multimodal layer."""

    name: str
    source: str
    version: str
    licence: str
    crs: str
    vertical_reference: str
    resolution_m: float
    acquisition_date: str | None
    temporal_coverage: str | None
    uncertainty_m: float | None
    transformation_history: list[str]
    provenance_kind: str
    role: str
    units: str
    dtype: str = "float32"
    derived_from: list[str] = field(default_factory=list)
    checksum_sha256: str | None = None
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> list[str]:
        problems: list[str] = []
        for key in ("name", "source", "version", "licence", "crs", "vertical_reference", "units"):
            if not isinstance(getattr(self, key), str) or not getattr(self, key).strip():
                problems.append(f"missing/empty field '{key}'")
        if self.provenance_kind not in PROVENANCE_KINDS:
            problems.append(f"invalid provenance_kind '{self.provenance_kind}'")
        if self.role not in LAYER_ROLES:
            problems.append(f"invalid role '{self.role}'")
        if not (isinstance(self.resolution_m, (int, float)) and np.isfinite(self.resolution_m) and self.resolution_m > 0):
            problems.append("resolution_m must be positive finite")
        if self.uncertainty_m is not None and not (np.isfinite(self.uncertainty_m) and self.uncertainty_m >= 0):
            problems.append("uncertainty_m must be non-negative or null")
        if not isinstance(self.transformation_history, list):
            problems.append("transformation_history must be a list")
        if self.acquisition_date is None and self.temporal_coverage is None:
            problems.append("acquisition_date or temporal_coverage is required")
        if self.role in ELEVATION_ROLES and self.uncertainty_m is None and self.provenance_kind != "synthetic":
            # allowed but reported explicitly as unknown; do not reject legacy
            pass
        return problems

    def to_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LayerMetadata":
        known = {f for f in cls.__dataclass_fields__}
        extra = dict(d.get("extra") or {})
        kw = {k: v for k, v in d.items() if k in known and k != "extra"}
        kw.setdefault("temporal_coverage", None)
        kw.setdefault("acquisition_date", None)
        kw.setdefault("uncertainty_m", None)
        kw.setdefault("derived_from", [])
        kw.setdefault("checksum_sha256", None)
        kw.setdefault("notes", "")
        kw["transformation_history"] = list(kw.get("transformation_history") or [])
        return cls(extra=extra, **kw)


def required_provenance(**kwargs: Any) -> LayerMetadata:
    """Construct and validate a LayerMetadata record, raising on missing data."""
    meta = LayerMetadata(**kwargs)
    problems = meta.validate()
    if problems:
        raise ProvenanceError("invalid layer provenance: " + "; ".join(problems))
    return meta


def _sha256_array(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(np.asarray(arr))
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def _make_tslh_meta(
    *, name: str, source: str, version: str, licence: str, crs: str,
    vertical_reference: str, resolution_m: float, acquisition_date: str | None,
    provenance_kind: str, role: str, units: str, uncertainty_m: float | None = None,
    temporal_coverage: str | None = None, transformation_history: Sequence[str] = (),
    derived_from: Sequence[str] = (), notes: str = "", extra: dict[str, Any] | None = None,
) -> LayerMetadata:
    return required_provenance(
        name=name, source=source, version=version, licence=licence, crs=crs,
        vertical_reference=vertical_reference, resolution_m=float(resolution_m),
        acquisition_date=acquisition_date, temporal_coverage=temporal_coverage,
        uncertainty_m=None if uncertainty_m is None else float(uncertainty_m),
        transformation_history=list(transformation_history), provenance_kind=provenance_kind,
        role=role, units=units, derived_from=list(derived_from), notes=notes,
        extra=dict(extra or {}),
    )


def load_raster_array(path: str | Path, *, layer_meta: LayerMetadata | dict[str, Any] | None = None,
                      grid: Heightfield | None = None) -> tuple[Heightfield, LayerMetadata | None]:
    """Load a local raster layer in TSLH, NPY or GeoTIFF format.

    GeoTIFF requires GDAL command-line tools and an explicit target ``grid``
    (CRS/bounds/pixel size) so reprojection is deliberate and recorded.  No
    network access or automatic downloading happens here.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    meta = LayerMetadata.from_dict(layer_meta) if isinstance(layer_meta, dict) else layer_meta
    if p.suffix.lower() in (".tslh", ".tsl"):
        hf = Heightfield.load(p)
        side = p.with_suffix(p.suffix + ".json")
        if side.exists():
            side_meta = json.loads(side.read_text(encoding="utf-8"))
            hf.metadata.update(side_meta)
    elif p.suffix.lower() == ".npy":
        if grid is None:
            raise ValueError("loading an NPY array layer requires an explicit reference grid")
        arr = np.load(p, allow_pickle=False).astype(np.float32)
        if arr.shape != (grid.height, grid.width):
            raise ValueError(f"NPY layer shape {arr.shape} does not match grid {(grid.height, grid.width)}")
        hf = Heightfield(grid.width, grid.height, grid.origin_e, grid.origin_n,
                         grid.pixel_size, grid.epsg, arr, {})
        meta = meta or (LayerMetadata.from_dict(json.loads(p.with_suffix(".json").read_text()))
                        if p.with_suffix(".json").exists() else None)
    elif p.suffix.lower() in (".tif", ".tiff"):
        if grid is None:
            raise ValueError("GeoTIFF layer load requires a reference grid (explicit warp/crop)")
        if not gdal_available():
            raise RuntimeError("GeoTIFF layer loading requires GDAL command-line tools (gdalwarp/gdal_translate)")
        hist = list(meta.transformation_history) if meta else []
        hist.append("gdalwarp -t_srs EPSG:%d -te %s -tr %.6f -> TSLH in-memory" % (
            grid.epsg, [grid.bounds_utm[0], grid.bounds_utm[1], grid.bounds_utm[2], grid.bounds_utm[3]], grid.pixel_size))
        extra_meta = {"layer_source_file": str(p)}
        if meta is not None:
            extra_meta["declared_layer_provenance"] = meta.to_dict()
        hf = warp_to_heightfield(
            [str(p)], grid.epsg, grid.bounds_utm, grid.pixel_size, resampling="bilinear",
            source_id=(meta.name if meta else p.stem),
            metadata={"warped_to_reference_grid": True, "layer_source_file": str(p),
                      "transformation_history": hist if meta is not None else []},
        )
        if hf.width != grid.width or hf.height != grid.height:
            raise ValueError("warped layer dimensions do not match reference grid")
        if meta is not None:
            meta = LayerMetadata.from_dict({**meta.to_dict(), "transformation_history": hist})
    else:
        raise ValueError(f"unsupported raster layer format: {p.suffix}")
    if meta is not None:
        probs = meta.validate()
        if probs:
            raise ProvenanceError("invalid layer provenance: " + "; ".join(probs))
    return hf, meta


@dataclass
class MultimodalLayer:
    name: str
    raster: Heightfield | None
    metadata: LayerMetadata
    sampler: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None
    categories: list[str] = field(default_factory=list)

    def sample(self, x, z) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        z = np.asarray(z, dtype=np.float64)
        if self.sampler is not None:
            return np.asarray(self.sampler(x, z), dtype=np.float64)
        if self.raster is None:
            raise ValueError(f"layer {self.name} has no raster/fn")
        return np.asarray(self.raster.sample(x, z), dtype=np.float64)

    def to_record(self) -> dict[str, Any]:
        return {
            "name": self.name, "metadata": self.metadata.to_dict(),
            "categories": list(self.categories),
            "grid": None if self.raster is None else {
                "width": self.raster.width, "height": self.raster.height,
                "origin_e": self.raster.origin_e, "origin_n": self.raster.origin_n,
                "pixel_size": self.raster.pixel_size, "epsg": self.raster.epsg,
            },
            "array_sha256": None if self.raster is None else _sha256_array(self.raster.data),
        }


class MultimodalTerrainDataset:
    """Aligned layer container on a reference heightfield grid."""

    def __init__(self, grid: Heightfield, name: str = "terrain"):
        self.grid = grid
        self.name = name
        self.layers: dict[str, MultimodalLayer] = {}

    @property
    def grid_crs(self) -> int:
        return int(self.grid.epsg)

    @property
    def grid_vertical_reference(self) -> str:
        return str(self.grid.metadata.get("vertical_reference") or "unknown")

    def add_array_layer(self, array: np.ndarray, metadata: LayerMetadata | dict[str, Any], *,
                        name: str | None = None, categories: Sequence[str] | None = None,
                        allow_vertical_reference_mismatch: bool = False,
                        allow_resolution_mismatch: bool = False) -> MultimodalLayer:
        meta = LayerMetadata.from_dict(metadata) if isinstance(metadata, dict) else metadata
        problems = meta.validate()
        if problems:
            raise ProvenanceError("invalid layer provenance: " + "; ".join(problems))
        name = name or meta.name
        if name in self.layers:
            raise ValueError(f"duplicate layer name: {name}")
        arr = np.asarray(array, dtype=np.float32)
        if arr.shape != (self.grid.height, self.grid.width):
            raise ValueError(f"layer shape {arr.shape} != grid {(self.grid.height, self.grid.width)}")
        # CRS / vertical reference / resolution checks are explicit.
        crs = str(meta.crs).upper().replace(" ", "")
        grid_crs = f"EPSG:{self.grid_crs}"
        if crs not in (grid_crs, str(self.grid_crs), "LOCAL", "LOCAL_METRIC"):
            raise ValueError(f"layer CRS {meta.crs!r} does not match grid EPSG:{self.grid_crs}; reproject explicitly")
        if meta.role in ELEVATION_ROLES:
            gv = self.grid_vertical_reference.strip().lower()
            lv = str(meta.vertical_reference).strip().lower()
            if (gv not in ("", "unknown", "none") and lv not in ("", "unknown", "none")
                    and gv != lv and not allow_vertical_reference_mismatch):
                raise ValueError(
                    f"layer vertical reference {meta.vertical_reference!r} differs from grid "
                    f"{self.grid_vertical_reference!r}; convert vertical datum explicitly or set "
                    "allow_vertical_reference_mismatch=True with a documented reason")
        if abs(float(meta.resolution_m) - float(self.grid.pixel_size)) > 1e-6 and not allow_resolution_mismatch:
            raise ValueError(
                f"layer resolution {meta.resolution_m} m differs from grid pixel size "
                f"{self.grid.pixel_size} m; resample explicitly and record the transformation")
        meta.checksum_sha256 = _sha256_array(arr)
        raster = Heightfield(self.grid.width, self.grid.height, self.grid.origin_e, self.grid.origin_n,
                             self.grid.pixel_size, self.grid.epsg, arr,
                             {"layer_name": name, "provenance": meta.to_dict()})
        layer = MultimodalLayer(name=name, raster=raster, metadata=meta,
                                categories=list(categories or meta.extra.get("categories") or []))
        self.layers[name] = layer
        return layer

    def add_heightfield_layer(self, name: str, hf: Heightfield, metadata: LayerMetadata | dict[str, Any], *,
                              resample: bool = True, categories: Sequence[str] | None = None,
                              allow_vertical_reference_mismatch: bool = False,
                              allow_resolution_mismatch: bool = False) -> MultimodalLayer:
        meta = LayerMetadata.from_dict(metadata) if isinstance(metadata, dict) else metadata
        if hf.epsg != self.grid.epsg:
            raise ValueError(f"layer EPSG:{hf.epsg} differs from grid EPSG:{self.grid.epsg}; reproject explicitly")
        same_shape = (hf.width == self.grid.width and hf.height == self.grid.height and
                      abs(hf.pixel_size - self.grid.pixel_size) < 1e-9 and
                      abs(hf.origin_e - self.grid.origin_e) < 1e-6 and abs(hf.origin_n - self.grid.origin_n) < 1e-6)
        if not same_shape:
            if not resample:
                raise ValueError("layer grid differs from reference grid and resample=False")
            xs = (np.arange(self.grid.width) + 0.5) * self.grid.pixel_size
            zs = (np.arange(self.grid.height) + 0.5) * self.grid.pixel_size
            gx, gz = np.meshgrid(xs, zs)
            arr = hf.sample(gx, gz).astype(np.float32)
            hist = list(meta.transformation_history)
            hist.append(f"bilinear resample {hf.width}x{hf.height}@{hf.pixel_size}m -> "
                        f"{self.grid.width}x{self.grid.height}@{self.grid.pixel_size}m")
            meta = LayerMetadata.from_dict({**meta.to_dict(), "transformation_history": hist,
                                            "resolution_m": float(self.grid.pixel_size)})
            hf = Heightfield(self.grid.width, self.grid.height, self.grid.origin_e, self.grid.origin_n,
                             self.grid.pixel_size, self.grid.epsg, arr, hf.metadata)
        else:
            hf = Heightfield(self.grid.width, self.grid.height, self.grid.origin_e, self.grid.origin_n,
                             self.grid.pixel_size, self.grid.epsg, hf.data.copy(), hf.metadata)
        return self.add_array_layer(hf.data, meta, name=name, categories=categories,
                                    allow_vertical_reference_mismatch=allow_vertical_reference_mismatch,
                                    allow_resolution_mismatch=allow_resolution_mismatch)

    def add_synthetic_layer(self, name: str, values: np.ndarray, metadata: LayerMetadata | dict[str, Any], *,
                            role: str = "conditioning_numeric", categories: Sequence[str] | None = None) -> MultimodalLayer:
        meta = LayerMetadata.from_dict(metadata) if isinstance(metadata, dict) else metadata
        if meta.provenance_kind not in ("synthetic", "simulated", "derived", "manual_annotated"):
            raise ProvenanceError("synthetic/simulated data must be labelled synthetic/simulated/derived")
        if meta.role not in LAYER_ROLES:
            raise ProvenanceError(f"invalid role {meta.role}")
        return self.add_array_layer(values, meta, name=name, categories=categories,
                                    allow_vertical_reference_mismatch=True, allow_resolution_mismatch=True)

    def add_function_layer(self, name: str, fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
                           metadata: LayerMetadata | dict[str, Any], *, categories: Sequence[str] | None = None) -> MultimodalLayer:
        meta = LayerMetadata.from_dict(metadata) if isinstance(metadata, dict) else metadata
        problems = meta.validate()
        if problems:
            raise ProvenanceError("; ".join(problems))
        if name in self.layers:
            raise ValueError(f"duplicate layer name: {name}")
        layer = MultimodalLayer(name=name, raster=None, metadata=meta, sampler=fn,
                                categories=list(categories or meta.extra.get("categories") or []))
        self.layers[name] = layer
        return layer

    # ---- quality / conflict checks --------------------------------------
    def quality_report(self) -> dict[str, Any]:
        report: dict[str, Any] = {
            "grid": {"width": self.grid.width, "height": self.grid.height,
                     "epsg": self.grid.epsg, "pixel_size_m": self.grid.pixel_size,
                     "vertical_reference": self.grid_vertical_reference},
            "layers": {}, "issues": [],
        }
        if not self.layers:
            report["issues"].append({"severity": "warning", "code": "no_layers", "detail": "dataset has no attached layers"})
        for name, layer in self.layers.items():
            probs = layer.metadata.validate()
            for p in probs:
                report["issues"].append({"severity": "error", "code": "provenance", "layer": name, "detail": p})
            if layer.raster is not None:
                arr = layer.raster.data.astype(np.float64)
                valid = np.isfinite(arr)
                stats = {
                    "valid_count": int(valid.sum()), "total": int(arr.size),
                    "missing_fraction": float(1.0 - valid.mean()),
                    "min": float(arr[valid].min()) if valid.any() else None,
                    "max": float(arr[valid].max()) if valid.any() else None,
                    "mean": float(arr[valid].mean()) if valid.any() else None,
                    "provenance_kind": layer.metadata.provenance_kind,
                    "role": layer.metadata.role,
                }
                if layer.raster.width != self.grid.width or layer.raster.height != self.grid.height:
                    report["issues"].append({"severity": "error", "code": "resolution_mismatch", "layer": name,
                                             "detail": "layer shape differs from reference grid"})
                if layer.raster.epsg != self.grid.epsg:
                    report["issues"].append({"severity": "error", "code": "crs_mismatch", "layer": name,
                                             "detail": f"EPSG:{layer.raster.epsg} != EPSG:{self.grid.epsg}"})
                if abs(layer.raster.pixel_size - self.grid.pixel_size) > 1e-6:
                    report["issues"].append({"severity": "error", "code": "resolution_mismatch", "layer": name,
                                             "detail": f"{layer.raster.pixel_size} != {self.grid.pixel_size} m"})
                if not valid.any():
                    report["issues"].append({"severity": "error", "code": "all_nodata", "layer": name,
                                             "detail": "layer has no finite values"})
                elif stats["missing_fraction"] > 0.5:
                    report["issues"].append({"severity": "warning", "code": "sparse_nodata", "layer": name,
                                             "detail": f"{stats['missing_fraction']:.2%} missing"})
            else:
                stats = {"fn_sampled": True, "provenance_kind": layer.metadata.provenance_kind,
                         "role": layer.metadata.role}
            # elevation vertical reference vs grid
            if layer.metadata.role in ELEVATION_ROLES:
                gv = self.grid_vertical_reference.strip().lower()
                lv = str(layer.metadata.vertical_reference).strip().lower()
                if gv not in ("", "unknown", "none") and lv not in ("", "unknown", "none") and gv != lv:
                    report["issues"].append({"severity": "error", "code": "vertical_reference_mismatch",
                                             "layer": name,
                                             "detail": f"{layer.metadata.vertical_reference} != {self.grid_vertical_reference}"})
            report["layers"][name] = stats
        # duplicate/conflicting observations across layers
        elev_layers = [n for n, l in self.layers.items() if l.metadata.role in ("land_elevation", "dsm") and l.raster is not None]
        if len(elev_layers) > 1:
            for i in range(len(elev_layers)):
                for j in range(i + 1, len(elev_layers)):
                    a = self.layers[elev_layers[i]].raster.data.astype(np.float64)
                    b = self.layers[elev_layers[j]].raster.data.astype(np.float64)
                    both = np.isfinite(a) & np.isfinite(b)
                    diff = np.abs(a[both] - b[both]) if both.any() else np.zeros(0)
                    report.setdefault("conflicts", {})[f"{elev_layers[i]} vs {elev_layers[j]}"] = {
                        "overlap_cells": int(both.sum()),
                        "max_abs_difference_m": float(diff.max()) if diff.size else None,
                        "mean_abs_difference_m": float(diff.mean()) if diff.size else None,
                        "type": "duplicate/conflicting elevation observation" if both.any() else "no overlap",
                    }
        # invalid size/domain grid
        if not (np.isfinite(self.grid.origin_e) and np.isfinite(self.grid.origin_n) and self.grid.pixel_size > 0):
            report["issues"].append({"severity": "error", "code": "invalid_grid", "detail": "grid origin/pixel invalid"})
        report["ok"] = not any(i["severity"] == "error" for i in report["issues"])
        return report

    def check_spatial_leakage(self, train_box: Sequence[float], val_box: Sequence[float],
                              buffer_m: float = 0.0) -> dict[str, Any]:
        """Check two local x-z boxes for overlap within ``buffer_m``."""
        tx0, tz0, tx1, tz1 = map(float, train_box)
        vx0, vz0, vx1, vz1 = map(float, val_box)
        if min(tx1 - tx0, tz1 - tz0, vx1 - vx0, vz1 - vz0) <= 0:
            raise ValueError("invalid spatial box")
        b = float(buffer_m)
        overlap = not (tx1 + b <= vx0 or vx1 + b <= tx0 or tz1 + b <= vz0 or vz1 + b <= tz0)
        gap_x = max(vx0 - tx1, tx0 - vx1, 0.0)
        gap_z = max(vz0 - tz1, tz0 - vz1, 0.0)
        return {"leakage": bool(overlap), "buffer_m": b,
                "axis_gap_m": [float(gap_x), float(gap_z)],
                "detail": "boxes overlap or are closer than the requested buffer" if overlap else "separated"}

    def manifest(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "grid": {"width": self.grid.width, "height": self.grid.height,
                     "origin_e": self.grid.origin_e, "origin_n": self.grid.origin_n,
                     "pixel_size_m": self.grid.pixel_size, "epsg": self.grid.epsg,
                     "vertical_reference": self.grid_vertical_reference,
                     "grid_metadata": self.grid.metadata},
            "layers": {n: l.to_record() for n, l in self.layers.items()},
            "quality": self.quality_report(),
            "distinctions": {
                "dtm_vs_dsm": "role land_elevation (DTM) is kept distinct from dsm",
                "land_vs_bathymetry": "bathymetry role is solid seabed depth below a declared sea level, not land elevation",
                "measured_vs_synthetic": "provenance_kind preserved per layer and per sample",
            },
        }

    def save_manifest(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.manifest(), indent=2) + "\n", encoding="utf-8")
        return p


# ---------------------------------------------------------------------------
# Continuous land--ocean solid field
# ---------------------------------------------------------------------------

LAND_OCEAN_CLASSES = (
    "land", "beach_intertidal", "nearshore", "continental_shelf",
    "continental_slope", "deep_ocean", "unknown",
)


class LandOceanField:
    """Continuous inland-to-seabed solid elevation with separate water surface.

    ``bathymetry`` is a grid of positive water depths in metres (MSL downward)
    by default; set ``bathymetry_units="elevation_m"`` for negative seabed
    elevations.  The solid elevation is a DTM above sea level and the solid
    seabed below it.  The ocean water surface is a *separate* field; the ocean
    surface is never conflated with the seabed SDF.
    """

    def __init__(self, land: Heightfield, bathymetry: Heightfield | None = None, *,
                 bathymetry_units: str = "depth_m", sea_level_m: float = 0.0,
                 intertidal_half_band_m: float = 2.0,
                 nearshore_max_depth_m: float = 20.0,
                 shelf_max_depth_m: float = 200.0,
                 slope_max_depth_m: float = 2000.0,
                 metadata: dict[str, Any] | None = None):
        if bathymetry_units not in ("depth_m", "elevation_m"):
            raise ValueError("bathymetry_units must be 'depth_m' or 'elevation_m'")
        if bathymetry is not None and bathymetry.epsg != land.epsg:
            raise ValueError(f"bathymetry EPSG:{bathymetry.epsg} != land EPSG:{land.epsg}; reproject explicitly")
        for name, v in (("intertidal_half_band_m", intertidal_half_band_m),
                        ("nearshore_max_depth_m", nearshore_max_depth_m),
                        ("shelf_max_depth_m", shelf_max_depth_m),
                        ("slope_max_depth_m", slope_max_depth_m)):
            if v < 0:
                raise ValueError(f"{name} must be non-negative")
        if nearshore_max_depth_m > shelf_max_depth_m or shelf_max_depth_m > slope_max_depth_m:
            raise ValueError("depth zone thresholds must be non-decreasing")
        self.land = land
        self.bathymetry = bathymetry
        self.bathymetry_units = bathymetry_units
        self.sea_level_m = float(sea_level_m)
        self.intertidal_half_band_m = float(intertidal_half_band_m)
        self.nearshore_max_depth_m = float(nearshore_max_depth_m)
        self.shelf_max_depth_m = float(shelf_max_depth_m)
        self.slope_max_depth_m = float(slope_max_depth_m)
        self.metadata = dict(metadata or {})
        self._validate_vertical_labels()

    def _validate_vertical_labels(self) -> None:
        lv = str(self.land.metadata.get("vertical_reference") or "").strip()
        if self.bathymetry is not None:
            bv = str(self.bathymetry.metadata.get("vertical_reference") or "").strip()
            # Both must be explicitly declared for a continuous combination.
            if not lv or not bv:
                self.metadata.setdefault("vertical_warning",
                                         "land/bathymetry vertical reference missing; caller must verify datum before use")

    @staticmethod
    def _sample_with_coverage(hf: Heightfield, x, z) -> tuple[np.ndarray, np.ndarray]:
        """Bilinear sample + fraction of contributing corners that are finite.

        The coverage fraction prevents bilinear nodata renormalisation from
        smearing one source across a coastline boundary and being mistaken for
        a genuine two-source overlap.
        """
        x = np.asarray(x, dtype=np.float64); z = np.asarray(z, dtype=np.float64)
        u, v = hf._cell_coords(x, z)
        i0 = np.floor(u).astype(np.int64); j0 = np.floor(v).astype(np.int64)
        i1 = np.minimum(i0 + 1, hf.width - 1); j1 = np.minimum(j0 + 1, hf.height - 1)
        fx = u - i0; fz = v - j0
        d = hf.data.astype(np.float64)
        h = np.stack([d[j0, i0], d[j0, i1], d[j1, i0], d[j1, i1]], axis=-1)
        w = np.stack([(1 - fx) * (1 - fz), fx * (1 - fz), (1 - fx) * fz, fx * fz], axis=-1)
        ok = np.isfinite(h)
        wsum = np.where(ok, w, 0.0).sum(axis=-1)
        hsum = np.where(ok, w * h, 0.0).sum(axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            val = np.where(wsum > 1e-8, hsum / np.maximum(wsum, 1e-300), np.nan)
        return val, wsum

    def _bathymetry_sample(self, x, z) -> tuple[np.ndarray, np.ndarray]:
        if self.bathymetry is None:
            shape = np.broadcast(x, z).shape
            return np.full(shape, np.nan), np.zeros(shape, dtype=np.float64)
        b, wb = self._sample_with_coverage(self.bathymetry, x, z)
        elev = self.sea_level_m - b if self.bathymetry_units == "depth_m" else b
        return elev.astype(np.float64), wb

    def _bathymetry_elevation(self, x, z) -> np.ndarray:
        return self._bathymetry_sample(x, z)[0]

    def solid_elevation(self, x, z) -> np.ndarray:
        """Combined solid surface elevation (m): land DTM or solid seabed."""
        x = np.asarray(x, dtype=np.float64)
        z = np.asarray(z, dtype=np.float64)
        h_land, wl = self._sample_with_coverage(self.land, x, z)
        h_bathy, wb = self._bathymetry_sample(x, z)
        shape = np.broadcast(x, z).shape
        out = np.full(shape, np.nan, dtype=np.float64)
        lv = wl > 1e-8; bv = wb > 1e-8
        only_l = lv & ~bv
        only_b = bv & ~lv
        both = lv & bv
        out[only_l] = h_land[only_l]
        out[only_b] = h_bathy[only_b]
        if np.any(both):
            # where source coverage is clearly one-sided (bilinear bleed across
            # a nodata boundary), use the dominant source; genuine overlap
            # blends smoothly across the declared intertidal band.
            dom_l = wl[both] > wb[both] + 0.05
            dom_b = wb[both] > wl[both] + 0.05
            overlap = ~(dom_l | dom_b)
            blended = np.empty(int(both.sum()), dtype=np.float64)
            blended[dom_l] = h_land[both][dom_l]
            blended[dom_b] = h_bathy[both][dom_b]
            if np.any(overlap):
                b = self.intertidal_half_band_m
                hl = h_land[both][overlap]; hb = h_bathy[both][overlap]
                if b > 0:
                    t = np.clip((hl - (self.sea_level_m - b)) / (2.0 * b), 0.0, 1.0)
                    w = t * t * (3.0 - 2.0 * t)
                    blended[overlap] = (1.0 - w) * hb + w * hl
                else:
                    blended[overlap] = np.where(hl >= self.sea_level_m, hl, hb)
            out[both] = blended
        return out

    def gradient(self, x, z, *, eps_m: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=np.float64)
        z = np.asarray(z, dtype=np.float64)
        eps = float(eps_m) if eps_m is not None else max(0.1, 0.25 * float(self.land.pixel_size))
        h = self.solid_elevation(x, z)
        gx = (self.solid_elevation(x + eps, z) - self.solid_elevation(x - eps, z)) / (2.0 * eps)
        gz = (self.solid_elevation(x, z + eps) - self.solid_elevation(x, z - eps)) / (2.0 * eps)
        return h, gx, gz

    def approx_sdf(self, points: np.ndarray, *, eps_m: float | None = None) -> np.ndarray:
        """Slope-scaled approximate solid SDF: positive above solid, negative below."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        h, gx, gz = self.gradient(pts[:, 0], pts[:, 2], eps_m=eps_m)
        return (pts[:, 1] - h) / np.sqrt(1.0 + np.where(np.isfinite(gx), gx * gx, np.nan) +
                                       np.where(np.isfinite(gz), gz * gz, np.nan))

    def water_surface_elevation(self, x, z, *, component: str = "ocean") -> np.ndarray:
        """Separate water-surface field: sea level over wet ocean cells only."""
        if component != "ocean":
            raise ValueError("only the explicit ocean water-surface component is built here; "
                             "lake/river water must be supplied as separate layers")
        x = np.asarray(x, dtype=np.float64)
        z = np.asarray(z, dtype=np.float64)
        solid = self.solid_elevation(x, z)
        if self.bathymetry is None:
            wet = np.zeros(np.broadcast(x, z).shape, dtype=bool)
        else:
            bv = np.isfinite(self._bathymetry_elevation(x, z))
            wet = bv & np.isfinite(solid) & (solid < self.sea_level_m)
        return np.where(wet, self.sea_level_m, np.nan)

    def classify_points(self, x, z) -> np.ndarray:
        """Classify solid-surface points into continuous land-to-ocean zones."""
        solid = self.solid_elevation(x, z)
        out = np.full(solid.shape, "unknown", dtype=object)
        ok = np.isfinite(solid)
        depth = self.sea_level_m - solid
        out[ok & (depth <= self.intertidal_half_band_m)] = "beach_intertidal"
        out[ok & (depth < -self.intertidal_half_band_m)] = "land"
        wet = ok & (depth > self.intertidal_half_band_m)
        out[wet & (depth <= self.nearshore_max_depth_m)] = "nearshore"
        out[wet & (depth > self.nearshore_max_depth_m) & (depth <= self.shelf_max_depth_m)] = "continental_shelf"
        out[wet & (depth > self.shelf_max_depth_m) & (depth <= self.slope_max_depth_m)] = "continental_slope"
        out[wet & (depth > self.slope_max_depth_m)] = "deep_ocean"
        return out.astype(str)

    def zone_summary(self, *, nx: int = 64, nz: int = 64) -> dict[str, Any]:
        xs = (np.arange(nx) + 0.5) * (self.land.extent_x / nx)
        zs = (np.arange(nz) + 0.5) * (self.land.extent_z / nz)
        gx, gz = np.meshgrid(xs, zs)
        z = self.classify_points(gx, gz)
        counts = {c: int((z == c).sum()) for c in LAND_OCEAN_CLASSES}
        return {"classes": counts, "sample_grid": [nz, nx],
                "water_surface_separate": True, "sea_level_m": self.sea_level_m,
                "note": "classification covers the observed land/bathymetry coverage only; unknown = no source coverage"}

    def to_solid_heightfield(self) -> tuple[Heightfield, dict[str, Any]]:
        xs = (np.arange(self.land.width) + 0.5) * self.land.pixel_size
        zs = (np.arange(self.land.height) + 0.5) * self.land.pixel_size
        gx, gz = np.meshgrid(xs, zs)
        solid = self.solid_elevation(gx, gz).astype(np.float32)
        meta = dict(self.land.metadata)
        meta.update({
            "role": "solid_land_ocean_elevation",
            "sea_level_m": self.sea_level_m,
            "bathymetry_units": self.bathymetry_units,
            "water_surface_separate": True,
            "provenance": "derived from land DTM and solid-seabed bathymetry; separate ocean water surface",
            "notes": "solid seabed is not the ocean water surface; depth zones use declared thresholds",
        })
        return Heightfield(self.land.width, self.land.height, self.land.origin_e, self.land.origin_n,
                           self.land.pixel_size, self.land.epsg, solid, meta), meta


# ---------------------------------------------------------------------------
# Conditioning layers
# ---------------------------------------------------------------------------

@dataclass
class ConditioningBatch:
    numeric: np.ndarray                 # (N, C) standardised numeric conditioning
    valid: np.ndarray                   # (N, C) bool validity mask (missing values not fabricated)
    categorical: np.ndarray             # (N, K) integer class ids (-1 when missing)
    categorical_valid: np.ndarray       # (N, K) bool
    names: list[str]
    categorical_names: list[str]


class ConditioningProvider:
    """Sample normalised environmental/geological/geomorphological conditioning.

    Numeric fields are standardised using stored per-layer mean/std computed on
    finite grid cells. Missing samples are set to 0 with ``valid=False`` (the
    model must mask them). Categorical fields use integer ids into a stored
    vocabulary; geometry-conditioning is derived and tagged accordingly.
    """

    def __init__(self, grid: Heightfield, numeric_layers: dict[str, tuple[np.ndarray, str]],
                 categorical_layers: dict[str, tuple[np.ndarray, list[str], str]],
                 normalise: bool = True, missing_fill: float = 0.0):
        self.grid = grid
        self.numeric_names = list(numeric_layers.keys())
        self.categorical_names = list(categorical_layers.keys())
        self.numeric_mean: list[float] = []
        self.numeric_std: list[float] = []
        self.numeric_fields: list[np.ndarray] = []
        self.numeric_sources: list[str] = []
        for name in self.numeric_names:
            arr, source = numeric_layers[name]
            arr = np.asarray(arr, dtype=np.float64)
            if arr.shape != (grid.height, grid.width):
                raise ValueError(f"numeric conditioning layer {name} shape mismatch")
            finite = np.isfinite(arr)
            mean = float(arr[finite].mean()) if finite.any() and normalise else 0.0
            std = float(arr[finite].std()) if finite.any() and normalise else 1.0
            if not np.isfinite(std) or std < 1e-12:
                std = 1.0
            self.numeric_fields.append(arr)
            self.numeric_mean.append(mean)
            self.numeric_std.append(std)
            self.numeric_sources.append(source)
        self.categorical_fields: dict[str, np.ndarray] = {}
        self.categorical_vocab: dict[str, list[str]] = {}
        self.categorical_sources: dict[str, str] = {}
        for name in self.categorical_names:
            arr, vocab, source = categorical_layers[name]
            arr = np.asarray(arr, dtype=np.float64)
            if arr.shape != (grid.height, grid.width):
                raise ValueError(f"categorical conditioning layer {name} shape mismatch")
            self.categorical_fields[name] = arr
            self.categorical_vocab[name] = list(vocab)
            self.categorical_sources[name] = source
        self.numeric_missing_fill = float(missing_fill)
        self.normalise = bool(normalise)

    @classmethod
    def from_dataset(cls, dataset: MultimodalTerrainDataset, *,
                     geomorphology_scale_m: float | None = None,
                     include_geometry: bool = True) -> "ConditioningProvider":
        from .geomorphology import compute_scale_features
        grid = dataset.grid
        numeric: dict[str, tuple[np.ndarray, str]] = {}
        categorical: dict[str, tuple[np.ndarray, list[str], str]] = {}
        if include_geometry:
            scale = float(geomorphology_scale_m or max(2.0 * grid.pixel_size, 25.0))
            gf = compute_scale_features(grid, scale, cliff_slope_deg=35.0)
            for key in ("slope_deg", "roughness", "mean_curvature", "tpi",
                        "ridge_likelihood", "valley_likelihood", "channel_likelihood"):
                numeric[f"geom_{key}"] = (gf[key], "derived:geomorphometry")
            aspect = gf["aspect_deg"]
            rad = np.radians(aspect)
            numeric["geom_aspect_sin"] = (np.sin(rad), "derived:geomorphometry")
            numeric["geom_aspect_cos"] = (np.cos(rad), "derived:geomorphometry")
        for name, layer in dataset.layers.items():
            role = layer.metadata.role
            if layer.raster is None:
                continue
            if role in ("conditioning_numeric", "climate", "geology") or role == "landcover" and False:
                # geology may be categorical when a vocabulary is supplied
                if layer.categories:
                    numeric_codes = layer.raster.data.astype(np.float64)
                    categorical[name] = (numeric_codes, list(layer.categories),
                                         f"{layer.metadata.provenance_kind}:{layer.metadata.source}")
                else:
                    numeric[name] = (layer.raster.data.astype(np.float64),
                                     f"{layer.metadata.provenance_kind}:{layer.metadata.source}")
            elif role in ("conditioning_categorical", "landcover"):
                if not layer.categories:
                    raise ValueError(f"categorical layer {name} requires an explicit categories vocabulary")
                categorical[name] = (layer.raster.data.astype(np.float64), list(layer.categories),
                                     f"{layer.metadata.provenance_kind}:{layer.metadata.source}")
            elif role == "geology":
                if layer.categories:
                    categorical[name] = (layer.raster.data.astype(np.float64), list(layer.categories),
                                         f"{layer.metadata.provenance_kind}:{layer.metadata.source}")
                else:
                    numeric[name] = (layer.raster.data.astype(np.float64),
                                     f"{layer.metadata.provenance_kind}:{layer.metadata.source}")
        return cls(grid, numeric, categorical)

    @property
    def numeric_dim(self) -> int:
        return len(self.numeric_names)

    @property
    def categorical_dim(self) -> int:
        return len(self.categorical_names)

    @property
    def categorical_cardinalities(self) -> list[int]:
        return [len(self.categorical_vocab[n]) for n in self.categorical_names]

    def descriptor(self) -> dict[str, Any]:
        return {
            "numeric_names": list(self.numeric_names),
            "numeric_sources": list(self.numeric_sources),
            "numeric_mean": list(self.numeric_mean),
            "numeric_std": list(self.numeric_std),
            "categorical_names": list(self.categorical_names),
            "categorical_vocab": {k: list(v) for k, v in self.categorical_vocab.items()},
            "categorical_sources": dict(self.categorical_sources),
            "normalise": self.normalise,
            "missing_policy": "missing samples produce valid=False and numeric value 0; no imputation is claimed",
            "provenance_note": "geometry descriptors are derived; observed/simulated layer provenance retained per source",
        }

    def sample(self, points: np.ndarray) -> ConditioningBatch:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        n = pts.shape[0]
        num = np.full((n, self.numeric_dim), self.numeric_missing_fill, dtype=np.float64)
        valid = np.zeros((n, self.numeric_dim), dtype=bool)
        x, z = pts[:, 0], pts[:, 2]
        for j, arr in enumerate(self.numeric_fields):
            hf = Heightfield(self.grid.width, self.grid.height, self.grid.origin_e, self.grid.origin_n,
                             self.grid.pixel_size, self.grid.epsg, arr.astype(np.float32), {})
            v = hf.sample(x, z).astype(np.float64)
            ok = np.isfinite(v)
            num[ok, j] = (v[ok] - self.numeric_mean[j]) / self.numeric_std[j] if self.normalise else v[ok]
            valid[:, j] = ok
        cat = np.full((n, self.categorical_dim), -1, dtype=np.int64)
        cvalid = np.zeros((n, self.categorical_dim), dtype=bool)
        for j, name in enumerate(self.categorical_names):
            arr = self.categorical_fields[name]
            hf = Heightfield(self.grid.width, self.grid.height, self.grid.origin_e, self.grid.origin_n,
                             self.grid.pixel_size, self.grid.epsg, arr.astype(np.float32), {})
            v = hf.sample(x, z)
            ok = np.isfinite(v)
            code = np.rint(v[ok]).astype(np.int64)
            ncat = len(self.categorical_vocab[name])
            inrange = (code >= 0) & (code < ncat)
            idx = np.flatnonzero(ok)
            cat[idx[inrange], j] = code[inrange]
            cvalid[idx[inrange], j] = True
        return ConditioningBatch(numeric=num, valid=valid, categorical=cat,
                                 categorical_valid=cvalid, names=list(self.numeric_names),
                                 categorical_names=list(self.categorical_names))
