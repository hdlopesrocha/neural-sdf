"""Layered subsurface and separate water-field semantics.

A surface DEM describes only the top solid surface.  It does **not** determine
underground geology.  This module therefore represents layered interfaces and
units explicitly, keeps per-layer provenance (observed / synthetic prior /
derived) and uncertainty, and only uses measured subsurface layers when the
caller actually supplies them.  Default layers are labelled synthetic priors.

Water bodies are represented separately from the solid seabed/terrain:
``SeparateWaterField`` stores ocean/lake/river water thickness or surfaces
independently of the solid elevation field.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from ..datasets.raster import Heightfield


def _sample_boundary(boundary: Heightfield | Callable[[np.ndarray, np.ndarray], np.ndarray],
                     x: np.ndarray, z: np.ndarray) -> np.ndarray:
    if isinstance(boundary, Heightfield):
        return np.asarray(boundary.sample(x, z), dtype=np.float64)
    return np.asarray(boundary(x, z), dtype=np.float64)


def _boundary_grad(boundary, x, z, px: float, valid_inside: bool = True):
    eps = max(0.25 * px, 0.1)
    h = _sample_boundary(boundary, x, z)
    gx = (_sample_boundary(boundary, x + eps, z) - _sample_boundary(boundary, x - eps, z)) / (2.0 * eps)
    gz = (_sample_boundary(boundary, x, z + eps) - _sample_boundary(boundary, x, z - eps)) / (2.0 * eps)
    return h, gx, gz


@dataclass
class GeologicalLayer:
    name: str
    material_class: int
    top: Heightfield | Callable[[np.ndarray, np.ndarray], np.ndarray]
    bottom: Heightfield | Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None  # None = extends to model base
    provenance: str = "synthetic_prior"
    uncertainty_m: float = 10.0
    description: str = ""
    note: str = ""

    def validate(self, surface_top: float, base_elevation: float) -> list[str]:
        problems = []
        if not self.name:
            problems.append("layer name empty")
        if self.provenance not in ("measured", "derived", "synthetic_prior", "simulated"):
            problems.append(f"invalid provenance: {self.provenance}")
        if self.uncertainty_m < 0:
            problems.append("uncertainty_m must be non-negative")
        return problems


class LayeredSubsurfaceModel:
    """Explicit stacked geological units with approximate interface fields.

    Layer interfaces are height fields/functions ``elevation(x,z)``.  The
    top layer's top interface is normally the terrain surface; deeper layers
    use explicit thickness/interface priors.  Queries return:

    * ``interface_<layer>``: slope-scaled approximate signed distance to the
      layer top interface (positive above, zero at interface) — an
      approximate/implicit field, not an exact Euclidean distance;
    * ``unit_<layer>``: unit indicator (1 inside the layer at the query point);
    * ``depth_<layer>_top``: depth below terrain surface of the layer top.

    ``field_classification`` is honest: approximate vertical-interface SDFs,
    never certified exact SDFs for synthetic priors.
    """

    kind = "layered_subsurface_implicit"

    def __init__(self, surface: Heightfield, layers: Sequence[GeologicalLayer | dict[str, Any]],
                 *, base_elevation_m: float | None = None,
                 vertical_reference: str | None = None):
        self.surface = surface
        vals = surface.data[np.isfinite(surface.data)]
        if vals.size == 0:
            raise ValueError("surface heightfield has no valid data")
        if base_elevation_m is None:
            base_elevation_m = float(vals.min()) - max(20.0, 0.3 * float(vals.max() - vals.min()))
        self.base_elevation_m = float(base_elevation_m)
        self.vertical_reference = vertical_reference or str(surface.metadata.get("vertical_reference") or "unknown")
        self.layers: list[GeologicalLayer] = []
        for l in layers:
            layer = l if isinstance(l, GeologicalLayer) else GeologicalLayer(**l)
            self.layers.append(layer)
        if not self.layers:
            raise ValueError("at least one geological layer is required")
        names = [l.name for l in self.layers]
        if len(set(names)) != len(names):
            raise ValueError("duplicate layer names")
        # ordered top-to-bottom; layer 0 top is typically surface
        self.surface_top_value = float(np.nanmax(vals))
        self._validate_stack()

    def _validate_stack(self) -> None:
        for l in self.layers:
            probs = l.validate(self.surface_top_value, self.base_elevation_m)
            if probs:
                raise ValueError(f"layer {l.name}: " + "; ".join(probs))
        # verify nominal ordering at a coarse sample grid where interfaces are defined
        xs = (np.arange(self.surface.width) + 0.5) * self.surface.pixel_size
        zs = (np.arange(self.surface.height) + 0.5) * self.surface.pixel_size
        gx, gz = np.meshgrid(xs, zs)
        tops = [_sample_boundary(l.top, gx, gz) for l in self.layers]
        bots = [(_sample_boundary(l.bottom, gx, gz) if l.bottom is not None else np.full(gx.shape, self.base_elevation_m)) for l in self.layers]
        for i, l in enumerate(self.layers):
            ok = np.isfinite(tops[i]) & np.isfinite(bots[i])
            if np.any(ok & (tops[i] <= bots[i])):
                raise ValueError(f"layer {l.name} has top <= bottom somewhere in the grid; layers must be ordered top-to-bottom")
            if i > 0:
                prev_bot = bots[i - 1]
                ok2 = ok & np.isfinite(prev_bot)
                if np.any(ok2 & (tops[i] > prev_bot + 1e-6)):
                    raise ValueError(f"layer {l.name} top lies above overlying layer bottom (overlap)")
        self._nominal_tops = tops
        self._nominal_bots = bots

    @classmethod
    def from_synthetic_priors(cls, surface: Heightfield, *, thicknesses_m: Sequence[float] = (2.0, 8.0, 20.0),
                              material_classes: Sequence[int] = (1, 2, 3),
                              names: Sequence[str] | None = None,
                              uncertainty_m: float | None = None) -> "LayeredSubsurfaceModel":
        """Build clearly-labelled uniform synthetic prior layers below the surface."""
        names = list(names or [f"unit_{i}" for i in range(len(thicknesses_m))])
        if len(names) != len(thicknesses_m) or len(material_classes) != len(thicknesses_m):
            raise ValueError("names/material_classes/thicknesses must have equal length")
        layers = []
        base = surface
        for i, (nm, th, mat) in enumerate(zip(names, thicknesses_m, material_classes)):
            th = float(th)
            if th <= 0:
                raise ValueError("thicknesses must be positive")
            top = base
            # bottom = top - thickness; represent as function referencing sampled top
            top_ref = top
            bottom = (lambda x, z, tr=top_ref, t=th: _sample_boundary(tr, x, z) - t)
            layers.append(GeologicalLayer(
                name=nm, material_class=int(mat), top=top, bottom=bottom,
                provenance="synthetic_prior", uncertainty_m=float(uncertainty_m or max(th, 1.0)),
                description=f"synthetic prior layer thickness {th} m",
                note="uniform-thickness prior; NOT observed subsurface geology; surface DEM cannot determine this"))
            # next layer top is this bottom function
            base = bottom  # type: ignore[assignment]
        return cls(surface, layers)

    def layers_manifest(self) -> dict[str, Any]:
        out = []
        for l in self.layers:
            out.append({"name": l.name, "material_class": int(l.material_class),
                        "provenance": l.provenance, "uncertainty_m": float(l.uncertainty_m),
                        "description": l.description,
                        "top_is_surface": l.top is self.surface,
                        "bottom_extends_to_base": l.bottom is None,
                        "note": l.note})
        return {
            "layers": out, "base_elevation_m": self.base_elevation_m,
            "vertical_reference": self.vertical_reference,
            "semantics": {
                "interface_fields": "approximate slope-scaled vertical-residual signed distance to top interface; positive above",
                "unit_fields": "binary membership indicators between top and bottom interfaces",
                "watering": "water bodies are not part of the solid subsurface stack; see SeparateWaterField",
            },
            "provenance_summary": {
                "measured_layers": sum(1 for l in self.layers if l.provenance == "measured"),
                "synthetic_or_prior_layers": sum(1 for l in self.layers if l.provenance in ("synthetic_prior", "simulated")),
                "warning": "synthetic/prior layers are NOT observed geology; default/synthetic layers are priors, do not interpret them as observed subsurface truth",
            },
        }

    def query(self, points: np.ndarray) -> dict[str, np.ndarray]:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        x = pts[:, 0]; y = pts[:, 1]; z = pts[:, 2]
        surf_h = np.asarray(self.surface.sample(x, z), dtype=np.float64)
        px = float(self.surface.pixel_size)
        out: dict[str, np.ndarray] = {}
        # surface vertical-residual approximate SDF
        sh, sgx, sgz = _boundary_grad(self.surface, x, z, px)
        out["terrain_surface_sdf"] = (y - sh) / np.sqrt(1.0 + sgx * sgx + sgz * sgz)
        out["depth_below_surface"] = sh - y
        for l in self.layers:
            th, gx, gz = _boundary_grad(l.top, x, z, px)
            sdf_top = (y - th) / np.sqrt(1.0 + gx * gx + gz * gz)
            out[f"interface_{l.name}"] = sdf_top
            out[f"depth_{l.name}_top"] = sh - th
            if l.bottom is not None:
                bh, bgx, bgz = _boundary_grad(l.bottom, x, z, px)
                bot = bh
                sdf_bot = (y - bh) / np.sqrt(1.0 + bgx * bgx + bgz * bgz)
            else:
                bot = np.full_like(y, self.base_elevation_m, dtype=np.float64)
                sdf_bot = y - self.base_elevation_m
            inside = np.isfinite(th) & np.isfinite(bot) & (y <= th) & (y > bot)
            out[f"unit_{l.name}"] = inside.astype(np.float64)
            # approximate signed distance positive inside unit: min distance to top/bottom
            # distances vertically slope-scaled; negative outside
            d_top_in = (th - y) / np.sqrt(1.0 + gx * gx + gz * gz)
            d_bot_in = sdf_bot
            out[f"unit_sdf_{l.name}"] = np.minimum(d_top_in, d_bot_in).astype(np.float64)
        # material class at query points (0 outside model base/above surface; else unit class)
        mat = np.zeros_like(y, dtype=np.int64)
        for l in reversed(self.layers):
            m = out[f"unit_{l.name}"] > 0.5
            mat[m] = int(l.material_class)
        out["material_class"] = mat
        out["valid"] = np.isfinite(surf_h)
        return out

    def field_metadata(self) -> dict[str, Any]:
        return {
            "field_class": "APPROXIMATE_IMPLICIT_FIELD",
            "exact_sdf": False,
            "note": "interface SDFs are slope-scaled vertical residuals; unit fields are membership indicators; not certified distances and not volume-exact stratigraphy",
        }


class SeparateWaterField:
    """Water volume semantics kept separate from the solid terrain/seabed.

    ``ocean`` water exists between the solid seabed and ``sea_level`` only on
    explicitly wet cells (supplied mask or cells whose solid elevation is below
    sea level and covered by bathymetry/solid data).  Optional ``lakes`` and
    ``rivers`` provide separate water surfaces/levels (no depth is invented).
    """

    def __init__(self, solid_elevation: Heightfield, *, sea_level_m: float = 0.0,
                 ocean_mask: np.ndarray | None = None,
                 lake_surfaces: dict[str, Heightfield] | None = None,
                 river_levels: dict[str, Heightfield] | None = None):
        self.solid = solid_elevation
        self.sea_level_m = float(sea_level_m)
        H = np.asarray(solid_elevation.data, dtype=np.float64)
        valid = np.isfinite(H)
        if ocean_mask is None:
            self.ocean_mask = valid & (H < self.sea_level_m)
        else:
            m = np.asarray(ocean_mask, dtype=bool)
            if m.shape != H.shape:
                raise ValueError("ocean_mask shape mismatch")
            self.ocean_mask = m & valid
        self.lake_surfaces = dict(lake_surfaces or {})
        self.river_levels = dict(river_levels or {})
        for name, hf in list(self.lake_surfaces.items()) + list(self.river_levels.items()):
            if hf.data.shape != H.shape:
                raise ValueError(f"water body {name} shape mismatch")
            if abs(hf.pixel_size - solid_elevation.pixel_size) > 1e-9 or hf.epsg != solid_elevation.epsg:
                raise ValueError(f"water body {name} grid/CRS mismatch; align explicitly")

    def ocean_water_thickness(self) -> np.ndarray:
        H = np.asarray(self.solid.data, dtype=np.float64)
        return np.where(self.ocean_mask, np.maximum(self.sea_level_m - H, 0.0), 0.0)

    def ocean_surface(self) -> np.ndarray:
        return np.where(self.ocean_mask, self.sea_level_m, np.nan)

    def lake_thickness(self, name: str) -> np.ndarray:
        if name not in self.lake_surfaces:
            raise KeyError(name)
        level = np.asarray(self.lake_surfaces[name].sample(
            *np.meshgrid((np.arange(self.solid.width) + 0.5) * self.solid.pixel_size,
                         (np.arange(self.solid.height) + 0.5) * self.solid.pixel_size)), dtype=np.float64)
        H = np.asarray(self.solid.data, dtype=np.float64)
        wet = np.isfinite(level) & np.isfinite(H) & (H < level)
        return np.where(wet, level - H, 0.0)

    def query(self, points: np.ndarray) -> dict[str, np.ndarray]:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        x = pts[:, 0]; y = pts[:, 1]; z = pts[:, 2]
        px = float(self.solid.pixel_size)
        H, gx, gz = _boundary_grad(self.solid, x, z, px)
        slope_scale = np.sqrt(1.0 + gx * gx + gz * gz)
        out: dict[str, np.ndarray] = {}
        out["solid_sdf"] = (y - H) / slope_scale
        out["solid_elevation"] = H
        # ocean water volume: below sea surface and above solid seabed, on wet ocean coverage
        wet = self.ocean_mask
        # sample wet mask by nearest grid cell (explicit mask is grid-based)
        ii = np.clip(np.floor(x / px).astype(int), 0, self.solid.width - 1)
        jj = np.clip(np.floor(z / px).astype(int), 0, self.solid.height - 1)
        wet_pt = wet[jj, ii]
        water_top = np.where(wet_pt, self.sea_level_m, np.nan)
        top_dist = (water_top - y)  # positive below sea surface
        bot_dist = (y - H) / slope_scale  # positive above solid seabed
        out["ocean_water_thickness_m"] = np.where(wet_pt & (water_top > H), water_top - H, 0.0)
        out["ocean_water_inside"] = (wet_pt & (y <= water_top) & (y > H)).astype(np.float64)
        # approximate signed volume boundary: positive inside water; min of distances to
        # upper water surface and lower seabed boundary (vertical residual scaled on bed)
        out["ocean_water_sdf"] = np.where(wet_pt, np.minimum(top_dist, bot_dist), -np.abs(y - H) / slope_scale)
        out["ocean_surface_elevation_m"] = water_top
        for name, hf in self.lake_surfaces.items():
            lev = np.asarray(hf.sample(x, z), dtype=np.float64)
            thick = np.where(np.isfinite(lev) & (lev > H), lev - H, 0.0)
            out[f"lake_{name}_thickness_m"] = thick
            out[f"lake_{name}_inside"] = (np.isfinite(lev) & (lev > H) & (y <= lev) & (y > H)).astype(np.float64)
            out[f"lake_{name}_surface_elevation_m"] = lev
        for name, hf in self.river_levels.items():
            lev = np.asarray(hf.sample(x, z), dtype=np.float64)
            thick = np.where(np.isfinite(lev) & (lev > H), lev - H, 0.0)
            out[f"river_{name}_thickness_m"] = thick
            out[f"river_{name}_inside"] = (np.isfinite(lev) & (lev > H) & (y <= lev) & (y > H)).astype(np.float64)
            out[f"river_{name}_surface_elevation_m"] = lev
        return out

    def manifest(self) -> dict[str, Any]:
        return {
            "sea_level_m": self.sea_level_m,
            "ocean_coverage_fraction": float(np.mean(self.ocean_mask)),
            "separate_fields": ["solid_sdf", "ocean_surface_elevation_m", "ocean_water_sdf",
                                "ocean_water_thickness_m", "ocean_water_inside"]
                               + [f"lake_{k}" for k in self.lake_surfaces] + [f"river_{k}" for k in self.river_levels],
            "semantics": {
                "ocean_surface": "separate water-surface elevation (sea level) on wet ocean cells",
                "ocean_water_sdf": "approximate water-volume boundary (vertical residual to separate water surface and slope-scaled seabed); not an exact Euclidean SDF",
                "solid_sdf": "approximate slope-scaled solid terrain/seabed field; ocean water is not solid",
                "lakes_rivers": "explicit user-supplied surfaces/levels only; water depths are not invented where levels are absent",
            },
            "note": "water surface, water volume and solid seabed/terrain are distinct fields",
        }
