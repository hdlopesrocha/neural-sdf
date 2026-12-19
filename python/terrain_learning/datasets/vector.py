"""OSM / GeoJSON vector data: WGS84 -> UTM projection (mirroring the engine's
UtmProjection), cropping to local regions, rasterising lakes and river
corridors, and hydrographic statistics.

These vectors are 2D descriptions, not measured 3D geometry.  River
centrelines carry an explicit width uncertainty: a ``width`` tag when present
(clamped to a documented range) or an unknown-width range kept alongside the
rasterised corridor.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

# WGS84 constants
_A = 6378137.0
_F = 1.0 / 298.257223563
_E2 = _F * (2.0 - _F)
_EP2 = _E2 / (1.0 - _E2)
_K0 = 0.9996

WIDTH_TAG_MIN_M = 1.0
WIDTH_TAG_MAX_M = 120.0
DEFAULT_RIVER_WIDTH_RANGE_M = (6.0, 16.0)  # typical OSM channel, UNKNOWN unless tagged


def utm_forward(lat_deg, lon_deg, zone: int):
    """WGS84 -> northern-hemisphere UTM easting/northing (metres)."""
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))
    lon = np.radians(np.asarray(lon_deg, dtype=np.float64))
    lon0 = np.radians(zone * 6.0 - 183.0)
    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    tan_lat = np.tan(lat)
    n = _A / np.sqrt(1.0 - _E2 * sin_lat * sin_lat)
    t = tan_lat * tan_lat
    c = _EP2 * cos_lat * cos_lat
    a = cos_lat * (lon - lon0)
    m = _A * ((1 - _E2 / 4 - 3 * _E2 ** 2 / 64 - 5 * _E2 ** 3 / 256) * lat
              - (3 * _E2 / 8 + 3 * _E2 ** 2 / 32 + 45 * _E2 ** 3 / 1024) * np.sin(2 * lat)
              + (15 * _E2 ** 2 / 256 + 45 * _E2 ** 3 / 1024) * np.sin(4 * lat)
              - (35 * _E2 ** 3 / 3072) * np.sin(6 * lat))
    easting = _K0 * n * (a + (1 - t + c) * a ** 3 / 6
                         + (5 - 18 * t + t * t + 72 * c - 58 * _EP2) * a ** 5 / 120) + 500000.0
    northing = _K0 * (m + n * tan_lat * (a * a / 2 + (5 - t + 9 * c + 4 * c * c) * a ** 4 / 24
                                         + (61 - 58 * t + t * t + 600 * c - 330 * _EP2) * a ** 6 / 720))
    return easting, northing


def utm_zone_for_lon(lon: float) -> int:
    return int(math.floor((lon + 180.0) / 6.0)) + 1


@dataclass
class RegionFrame:
    epsg: int
    zone: int
    origin_e: float  # top-left corner easting
    origin_n: float  # top-left corner northing
    width: int
    height: int
    pixel: float

    @property
    def extent_x(self) -> float:
        return self.width * self.pixel

    @property
    def extent_z(self) -> float:
        return self.height * self.pixel

    @property
    def bounds_utm(self) -> tuple[float, float, float, float]:
        return (self.origin_e, self.origin_n - self.extent_z,
                self.origin_e + self.extent_x, self.origin_n)

    @classmethod
    def from_region(cls, region: dict[str, Any]) -> "RegionFrame":
        e0, n0, e1, n1 = region["bounds_utm"]
        px = float(region.get("pixel_size_m", 30.0))
        w = int(round((e1 - e0) / px))
        h = int(round((n1 - n0) / px))
        epsg = int(region["epsg"])
        zone = epsg - 32600 if 32601 <= epsg <= 32660 else 0
        return cls(epsg, zone, float(e0), float(n1), w, h, px)

    def lonlat_to_local(self, lon, lat):
        e, n = utm_forward(lat, lon, self.zone)
        return e - self.origin_e, self.origin_n - n

    def local_to_pixel(self, x, z):
        return x / self.pixel, z / self.pixel

    def local_to_lonlat(self):  # pragma: no cover - inverse not needed
        raise NotImplementedError


@dataclass
class VectorFeature:
    kind: str  # "polygon" | "line"
    coords: list[np.ndarray]  # polygons: list of rings (N,2) local (x,z); lines: list of polylines
    properties: dict[str, Any]
    osm_id: Any = None
    width_tag_m: float | None = None

    def bounds(self) -> tuple[float, float, float, float] | None:
        if not self.coords:
            return None
        xs = np.concatenate([c[:, 0] for c in self.coords])
        zs = np.concatenate([c[:, 1] for c in self.coords])
        return float(xs.min()), float(zs.min()), float(xs.max()), float(zs.max())


def load_geojson(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def _parse_width_tag(props: dict[str, Any]) -> float | None:
    w = props.get("width")
    if w is None:
        return None
    try:
        if isinstance(w, (int, float)):
            v = float(w)
        else:
            s = str(w).strip().lower().replace("m", "").strip()
            v = float(s.split()[0])
    except (ValueError, IndexError):
        return None
    if not math.isfinite(v) or v <= 0:
        return None
    return float(np.clip(v, WIDTH_TAG_MIN_M, WIDTH_TAG_MAX_M))


def extract_features(geojson: dict[str, Any], frame: RegionFrame,
                     clip: bool = True, kind_filter: str | None = None) -> list[VectorFeature]:
    """Project GeoJSON features into the region's local metric frame.

    Coordinates in the extract are (lon, lat).  Features completely outside the
    region (with a small margin) are dropped.  Rings/lines are not geometrically
    clipped: parts outside the region simply fall outside the raster grid, and
    the returned rasteriser clips them.
    """
    out: list[VectorFeature] = []
    margin = 2000.0
    box = (-margin, -margin, frame.extent_x + margin, frame.extent_z + margin)

    def inside(c: np.ndarray) -> bool:
        return not (c[:, 0].max() < box[0] or c[:, 0].min() > box[2] or
                    c[:, 1].max() < box[1] or c[:, 1].min() > box[3])

    for feat in geojson.get("features", []):
        geom = feat.get("geometry")
        if not geom:
            continue
        gtype = geom.get("type")
        props = feat.get("properties") or {}
        coordinates = geom.get("coordinates") or []
        items: list[VectorFeature] = []
        if gtype == "Polygon":
            items.append(_poly_feature(coordinates, props, feat.get("id"), frame))
        elif gtype == "MultiPolygon":
            for poly in coordinates:
                items.append(_poly_feature(poly, props, feat.get("id"), frame))
        elif gtype == "LineString":
            items.append(_line_feature([coordinates], props, feat.get("id"), frame))
        elif gtype == "MultiLineString":
            items.append(_line_feature(coordinates, props, feat.get("id"), frame))
        for item in items:
            if item is None:
                continue
            if kind_filter and item.kind != kind_filter:
                continue
            if clip and not any(inside(c) for c in item.coords):
                continue
            out.append(item)
    return out


def _ring_to_local(ring: Sequence[Sequence[float]], frame: RegionFrame) -> np.ndarray:
    arr = np.asarray(ring, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 3:
        return np.zeros((0, 2))
    x, z = frame.lonlat_to_local(arr[:, 0], arr[:, 1])
    return np.stack([x, z], axis=1)


def _poly_feature(rings: Sequence[Any], props: dict[str, Any], osm_id: Any,
                  frame: RegionFrame) -> VectorFeature | None:
    local = [_ring_to_local(r, frame) for r in rings]
    local = [r for r in local if r.shape[0] >= 3]
    if not local:
        return None
    return VectorFeature("polygon", local, props, osm_id, _parse_width_tag(props))


def _line_feature(lines: Sequence[Any], props: dict[str, Any], osm_id: Any,
                  frame: RegionFrame) -> VectorFeature | None:
    local = []
    for line in lines:
        arr = np.asarray(line, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 2:
            continue
        x, z = frame.lonlat_to_local(arr[:, 0], arr[:, 1])
        local.append(np.stack([x, z], axis=1))
    if not local:
        return None
    return VectorFeature("line", local, props, osm_id, _parse_width_tag(props))


# ---------------------------------------------------------------------------
# Rasterisation
# ---------------------------------------------------------------------------

def rasterize_polygons(features: Iterable[VectorFeature], frame: RegionFrame,
                       mask: np.ndarray | None = None) -> np.ndarray:
    """Union fill of polygon features (even-odd per ring, holes via even-odd)."""
    if mask is None:
        mask = np.zeros((frame.height, frame.width), dtype=bool)
    else:
        mask = mask.copy()
    rows_z = (np.arange(frame.height) + 0.5) * frame.pixel
    for feat in features:
        if feat.kind != "polygon":
            continue
        for ring in feat.coords:
            x = ring[:, 0]
            z = ring[:, 1]
            if ring[0, 0] != ring[-1, 0] or ring[0, 1] != ring[-1, 1]:
                x = np.append(x, x[0])
                z = np.append(z, z[0])
            za = z[:-1][None, :]
            zb = z[1:][None, :]
            xa = x[:-1][None, :]
            xb = x[1:][None, :]
            zc = rows_z[:, None]
            crosses = (za > zc) != (zb > zc)
            denom = np.where(np.abs(zb - za) < 1e-12, 1e-12, zb - za)
            t = (zc - za) / denom
            xint = xa + t * (xb - xa)
            # parity per row: count of crossings → handled via sorting below
            # (rows are independent, so use a loop over rows with few crossings)
            for j in range(frame.height):
                cm = crosses[j]
                if not cm.any():
                    continue
                xs = np.sort(xint[j][cm])
                if xs.size % 2 != 0:
                    xs = xs[:-1]
                if xs.size == 0:
                    continue
                cols = np.arange(frame.width)
                xc = (cols + 0.5) * frame.pixel
                inside = np.zeros(frame.width, dtype=bool)
                for k in range(0, xs.size, 2):
                    inside |= (xc >= xs[k]) & (xc < xs[k + 1])
                # Union fill (holes are not modelled), matching the engine's
                # WaterMask convention for OSM lake extracts.
                mask[j] |= inside
    return mask


def rasterize_corridors(features: Iterable[VectorFeature], frame: RegionFrame,
                        half_width_fn=None, mask: np.ndarray | None = None) -> np.ndarray:
    """Union of buffered polylines.  ``half_width_fn(feature) -> half_width_m``
    defaults to the feature width tag (half) or the upper default range bound."""
    if mask is None:
        mask = np.zeros((frame.height, frame.width), dtype=bool)
    rows = np.arange(frame.height)
    cols = np.arange(frame.width)

    def default_hw(f: VectorFeature) -> float:
        if f.width_tag_m is not None:
            return 0.5 * f.width_tag_m
        return 0.5 * DEFAULT_RIVER_WIDTH_RANGE_M[1]

    hw_fn = half_width_fn or default_hw
    for feat in features:
        if feat.kind != "line":
            continue
        hw = float(hw_fn(feat))
        for line in feat.coords:
            for k in range(len(line) - 1):
                ax, az = line[k]
                bx, bz = line[k + 1]
                j0 = max(0, int(math.floor((min(az, bz) - hw) / frame.pixel - 0.5)))
                j1 = min(frame.height - 1, int(math.ceil((max(az, bz) + hw) / frame.pixel - 0.5)))
                i0 = max(0, int(math.floor((min(ax, bx) - hw) / frame.pixel - 0.5)))
                i1 = min(frame.width - 1, int(math.ceil((max(ax, bx) + hw) / frame.pixel - 0.5)))
                if j0 > j1 or i0 > i1:
                    continue
                xs = (cols[i0:i1 + 1] + 0.5) * frame.pixel
                zs = (rows[j0:j1 + 1] + 0.5) * frame.pixel
                gx, gz = np.meshgrid(xs, zs)
                dx, dz = bx - ax, bz - az
                denom = dx * dx + dz * dz
                if denom < 1e-12:
                    dist2 = (gx - ax) ** 2 + (gz - az) ** 2
                else:
                    t = np.clip(((gx - ax) * dx + (gz - az) * dz) / denom, 0.0, 1.0)
                    px = ax + t * dx
                    pz = az + t * dz
                    dist2 = (gx - px) ** 2 + (gz - pz) ** 2
                mask[j0:j1 + 1, i0:i1 + 1] |= dist2 <= hw * hw
    return mask


def water_masks(geojson_path: str | Path, frame: RegionFrame,
                river_half_width_m: float | None = None) -> dict[str, Any]:
    """Rasterise lakes and river corridors for a region.

    Returns a dict with boolean masks ``lakes``, ``rivers``, ``water`` and
    metadata including feature counts, length/area and uncertainty note.
    River corridors use the tagged width when available, else
    ``river_half_width_m`` (or the upper default bound 8 m) and are flagged as
    inferred.
    """
    gj = load_geojson(geojson_path)
    feats = extract_features(gj, frame)
    lakes_f = [f for f in feats if f.kind == "polygon"]
    rivers_f = [f for f in feats if f.kind == "line"]
    lake_mask = rasterize_polygons(lakes_f, frame)
    if river_half_width_m is not None:
        def hw_fn(f: VectorFeature) -> float:
            if f.width_tag_m is not None:
                return 0.5 * f.width_tag_m
            return float(river_half_width_m)
    else:
        hw_fn = None
    river_mask = rasterize_corridors(rivers_f, frame, hw_fn)
    tagged = sum(1 for f in rivers_f if f.width_tag_m is not None)
    river_length_m = float(sum(np.sum(np.linalg.norm(np.diff(c, axis=0), axis=1)) for f in rivers_f for c in f.coords))
    return {
        "lakes": lake_mask,
        "rivers": river_mask,
        "water": lake_mask | river_mask,
        "features_total": len(gj.get("features", [])),
        "features_in_region": len(feats),
        "lake_polygons": len(lakes_f),
        "river_lines": len(rivers_f),
        "river_lines_with_width_tag": int(tagged),
        "river_length_m": river_length_m,
        "lake_cells": int(lake_mask.sum()),
        "river_cells": int(river_mask.sum()),
        "width_uncertainty_note": (
            "River corridors are DERIVED context: width is from OSM width tags when present "
            f"else an assumed half-width ({river_half_width_m if river_half_width_m is not None else 0.5 * DEFAULT_RIVER_WIDTH_RANGE_M[1]:.1f} m); "
            f"default unknown width range {DEFAULT_RIVER_WIDTH_RANGE_M} m. Depth and water surface are unobserved."
        ),
        "provenance": "derived",
        "licence": "(c) OpenStreetMap contributors, ODbL 1.0",
    }


def vector_region_summary(geojson_path: str | Path, region: dict[str, Any]) -> dict[str, Any]:
    frame = RegionFrame.from_region(region)
    res = water_masks(geojson_path, frame)
    return {k: v for k, v in res.items() if not isinstance(v, np.ndarray)}
