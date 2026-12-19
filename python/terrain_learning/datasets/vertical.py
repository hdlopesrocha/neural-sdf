"""Explicit geoid/vertical-datum conversion and coordinate helpers.

The project never converts between ellipsoidal and orthometric heights
implicitly.  This module provides a documented conversion path given an
explicit geoid undulation grid N(lat, lon) (metres, e.g. EGM2008) or a
projected-x/n grid:

* ellipsoidal height h_ell -> orthometric height H = h_ell - N
* orthometric height H -> ellipsoidal height h_ell = H + N

Geographic geoid grids are sampled after inverting the projected local
heightfield CRS (WGS84 UTM zones or ETRS89 / PT-TM06 EPSG:3763), or through
pyproj when available for other CRSs.  Every conversion records source/target
vertical references, geoid model metadata, undulation statistics, coverage
and provenance in the output metadata.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .pointcloud import PointCloud
from .raster import Heightfield, RASTER_PROCESSING_ALGORITHM_VERSION

WGS84_A = 6378137.0
WGS84_INV_F = 298.257223563
GRS80_INV_F = 298.257222101
# ETRS89 / PT-TM06 (EPSG:3763) projection parameters
PT_TM06_LAT0 = 39.6682583333333
PT_TM06_LON0 = -8.13310833333333
PT_TM06_K0 = 1.0


def transverse_mercator_inverse(easting, northing, *, lat0_deg: float, lon0_deg: float,
                                k0: float = 0.9996, a: float = WGS84_A,
                                inv_f: float = WGS84_INV_F, false_e: float = 500000.0,
                                false_n: float = 0.0):
    """Inverse Transverse Mercator (Snyder series) returning (lat_deg, lon_deg)."""
    e = np.asarray(easting, dtype=np.float64)
    n = np.asarray(northing, dtype=np.float64)
    f = 1.0 / inv_f
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    x = e - false_e
    y = n - false_n
    e1 = (1.0 - math.sqrt(1.0 - e2)) / (1.0 + math.sqrt(1.0 - e2))
    m_scale = a * (1.0 - e2 / 4.0 - 3.0 * e2 ** 2 / 64.0 - 5.0 * e2 ** 3 / 256.0)
    phi0 = math.radians(lat0_deg)
    M0 = a * ((1.0 - e2 / 4.0 - 3.0 * e2 ** 2 / 64.0 - 5.0 * e2 ** 3 / 256.0) * phi0
              - (3.0 * e2 / 8.0 + 3.0 * e2 ** 2 / 32.0 + 45.0 * e2 ** 3 / 1024.0) * math.sin(2.0 * phi0)
              + (15.0 * e2 ** 2 / 256.0 + 45.0 * e2 ** 3 / 1024.0) * math.sin(4.0 * phi0)
              - (35.0 * e2 ** 3 / 3072.0) * math.sin(6.0 * phi0))
    mu = (M0 + y / k0) / m_scale
    phi1 = (mu + (3.0 * e1 / 2.0 - 27.0 * e1 ** 3 / 32.0) * np.sin(2.0 * mu)
            + (21.0 * e1 ** 2 / 16.0 - 55.0 * e1 ** 4 / 32.0) * np.sin(4.0 * mu)
            + (151.0 * e1 ** 3 / 96.0) * np.sin(6.0 * mu)
            + (1097.0 * e1 ** 4 / 512.0) * np.sin(8.0 * mu))
    sin1 = np.sin(phi1); cos1 = np.cos(phi1); tan1 = np.tan(phi1)
    n1 = a / np.sqrt(1.0 - e2 * sin1 * sin1)
    r1 = a * (1.0 - e2) / np.power(1.0 - e2 * sin1 * sin1, 1.5)
    t1 = tan1 * tan1
    c1 = ep2 * cos1 * cos1
    d = x / (n1 * k0)
    lat = phi1 - (n1 * tan1 / r1) * (
        d ** 2 / 2.0
        - (5.0 + 3.0 * t1 + 10.0 * c1 - 4.0 * c1 * c1 - 9.0 * ep2) * d ** 4 / 24.0
        + (61.0 + 90.0 * t1 + 298.0 * c1 + 45.0 * t1 * t1 - 252.0 * ep2 - 3.0 * c1 * c1) * d ** 6 / 720.0)
    lon = math.radians(lon0_deg) + (
        d - (1.0 + 2.0 * t1 + c1) * d ** 3 / 6.0
        + (5.0 - 2.0 * c1 + 28.0 * t1 - 3.0 * c1 * c1 + 8.0 * ep2 + 24.0 * t1 * t1) * d ** 5 / 120.0) / cos1
    return np.degrees(lat), np.degrees(lon)


def transverse_mercator_forward(lat_deg, lon_deg, *, lat0_deg: float = 0.0, lon0_deg: float = 0.0,
                                k0: float = 0.9996, a: float = WGS84_A,
                                inv_f: float = WGS84_INV_F, false_e: float = 500000.0,
                                false_n: float = 0.0):
    """Forward Transverse Mercator (Snyder series) for general natural origin."""
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))
    lon = np.radians(np.asarray(lon_deg, dtype=np.float64))
    f = 1.0 / inv_f
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    sin_lat = np.sin(lat); cos_lat = np.cos(lat); tan_lat = np.tan(lat)
    n = a / np.sqrt(1.0 - e2 * sin_lat * sin_lat)
    t = tan_lat * tan_lat; c = ep2 * cos_lat * cos_lat
    dlon = lon - math.radians(lon0_deg)
    al = cos_lat * dlon
    m_scale = a * (1.0 - e2 / 4.0 - 3.0 * e2 ** 2 / 64.0 - 5.0 * e2 ** 3 / 256.0)
    def M(phi):
        return a * ((1.0 - e2 / 4.0 - 3.0 * e2 ** 2 / 64.0 - 5.0 * e2 ** 3 / 256.0) * phi
                    - (3.0 * e2 / 8.0 + 3.0 * e2 ** 2 / 32.0 + 45.0 * e2 ** 3 / 1024.0) * np.sin(2.0 * phi)
                    + (15.0 * e2 ** 2 / 256.0 + 45.0 * e2 ** 3 / 1024.0) * np.sin(4.0 * phi)
                    - (35.0 * e2 ** 3 / 3072.0) * np.sin(6.0 * phi))
    east = false_e + k0 * n * (al + (1.0 - t + c) * al ** 3 / 6.0
                              + (5.0 - 18.0 * t + t * t + 72.0 * c - 58.0 * ep2) * al ** 5 / 120.0)
    north = false_n + k0 * ((M(lat) - M(math.radians(lat0_deg)))
                            + n * tan_lat * (al * al / 2.0
                                             + (5.0 - t + 9.0 * c + 4.0 * c * c) * al ** 4 / 24.0
                                             + (61.0 - 58.0 * t + t * t + 600.0 * c - 330.0 * ep2) * al ** 6 / 720.0))
    return east, north


def utm_inverse(easting, northing, zone: int, northern: bool = True):
    return transverse_mercator_inverse(easting, northing, lat0_deg=0.0,
                                       lon0_deg=zone * 6.0 - 183.0, k0=0.9996,
                                       a=WGS84_A, inv_f=WGS84_INV_F, false_e=500000.0,
                                       false_n=0.0 if northern else 10000000.0)


def pt_tm06_inverse(easting, northing):
    return transverse_mercator_inverse(easting, northing, lat0_deg=PT_TM06_LAT0,
                                       lon0_deg=PT_TM06_LON0, k0=PT_TM06_K0,
                                       a=WGS84_A, inv_f=GRS80_INV_F, false_e=0.0, false_n=0.0)


@dataclass
class GeoidGrid:
    """Regular geoid undulation grid N (metres)."""
    kind: str                       # "geographic" (lat, lon) | "projected" (east, north)
    axis1: np.ndarray               # lat_deg or easting
    axis2: np.ndarray               # lon_deg or northing
    undulation: np.ndarray          # shape (len(axis1), len(axis2))
    metadata: dict[str, Any] = field(default_factory=dict)
    name: str = "unspecified-geoid"

    def __post_init__(self) -> None:
        self.axis1 = np.asarray(self.axis1, dtype=np.float64).reshape(-1)
        self.axis2 = np.asarray(self.axis2, dtype=np.float64).reshape(-1)
        self.undulation = np.asarray(self.undulation, dtype=np.float64)
        if self.kind not in ("geographic", "projected"):
            raise ValueError("GeoidGrid kind must be 'geographic' or 'projected'")
        if self.undulation.shape != (self.axis1.size, self.axis2.size):
            raise ValueError(f"undulation shape {self.undulation.shape} != {(self.axis1.size, self.axis2.size)}")
        if self.axis1.size < 2 or self.axis2.size < 2:
            raise ValueError("geoid grid axes need at least 2 samples")
        if np.any(np.diff(self.axis1) <= 0) or np.any(np.diff(self.axis2) <= 0):
            raise ValueError("geoid grid axes must be strictly ascending")

    @classmethod
    def from_latlon(cls, lat_deg, lon_deg, undulation_m, *, name: str = "geoid",
                    metadata: dict[str, Any] | None = None) -> "GeoidGrid":
        return cls("geographic", np.asarray(lat_deg, dtype=float), np.asarray(lon_deg, dtype=float),
                   undulation_m, dict(metadata or {}), name)

    @classmethod
    def from_projected(cls, easting, northing, undulation_m, *, name: str = "geoid_local",
                       metadata: dict[str, Any] | None = None) -> "GeoidGrid":
        return cls("projected", np.asarray(easting, dtype=float), np.asarray(northing, dtype=float),
                   undulation_m, dict(metadata or {}), name)

    @classmethod
    def plane(cls, *, kind: str = "projected", refs: tuple[float, float, float, float] = (0.0, 0.0, 1000.0, 1000.0),
              n0: float = 50.0, grad: tuple[float, float] = (0.0, 0.0), n: int = 11,
              name: str = "synthetic-geoid", metadata: dict[str, Any] | None = None) -> "GeoidGrid":
        """Synthetic planar geoid for tests: N = n0 + grad[0]*(u-u0)+grad[1]*(v-v0)."""
        u0, v0, u1, v1 = refs
        au = np.linspace(u0, u1, n); av = np.linspace(v0, v1, n)
        U, V = np.meshgrid(au, av, indexing="ij")
        N = n0 + grad[0] * (U - u0) + grad[1] * (V - v0)
        return cls(kind, au, av, N, dict(metadata or {}), name)

    def _sample_axes(self, a1, a2):
        a1 = np.asarray(a1, dtype=np.float64)
        a2 = np.asarray(a2, dtype=np.float64)
        a1, a2 = np.broadcast_arrays(a1, a2)
        u = np.interp(a1, self.axis1, np.arange(self.axis1.size)) if False else None
        out = np.full(a1.shape, np.nan, dtype=np.float64)
        inside = ((a1 >= self.axis1[0]) & (a1 <= self.axis1[-1]) &
                  (a2 >= self.axis2[0]) & (a2 <= self.axis2[-1]))
        if not inside.any():
            return out
        x = a1[inside]; y = a2[inside]
        # regular-or-irregular axes: searchsorted bilinear
        i1 = np.clip(np.searchsorted(self.axis1, x, side="right") - 1, 0, self.axis1.size - 2)
        i2 = np.clip(np.searchsorted(self.axis2, y, side="right") - 1, 0, self.axis2.size - 2)
        tx = (x - self.axis1[i1]) / (self.axis1[i1 + 1] - self.axis1[i1])
        ty = (y - self.axis2[i2]) / (self.axis2[i2 + 1] - self.axis2[i2])
        tx = np.clip(tx, 0.0, 1.0); ty = np.clip(ty, 0.0, 1.0)
        v00 = self.undulation[i1, i2]
        v10 = self.undulation[i1 + 1, i2]
        v01 = self.undulation[i1, i2 + 1]
        v11 = self.undulation[i1 + 1, i2 + 1]
        val = ((1 - tx) * (1 - ty) * v00 + tx * (1 - ty) * v10 +
               (1 - tx) * ty * v01 + tx * ty * v11)
        val = np.where(np.isfinite(val), val, np.nan)
        out[inside] = val
        return out

    def sample_latlon(self, lat_deg, lon_deg):
        if self.kind != "geographic":
            raise ValueError("sample_latlon requires a geographic geoid grid")
        return self._sample_axes(lat_deg, lon_deg)

    def sample_projected(self, easting, northing):
        if self.kind != "projected":
            raise ValueError("sample_projected requires a projected geoid grid")
        return self._sample_axes(easting, northing)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, axis1=self.axis1, axis2=self.axis2, undulation=self.undulation,
                            metadata_json=np.array(json.dumps({"kind": self.kind, "name": self.name,
                                                               "metadata": self.metadata})))
        return p

    @classmethod
    def load(cls, path: str | Path) -> "GeoidGrid":
        d = np.load(Path(path), allow_pickle=False)
        meta = json.loads(str(d["metadata_json"]))
        return cls(meta["kind"], d["axis1"], d["axis2"], d["undulation"],
                   meta.get("metadata", {}), meta.get("name", "geoid"))
    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "axis1_range": [float(self.axis1[0]), float(self.axis1[-1])],
                "axis2_range": [float(self.axis2[0]), float(self.axis2[-1])],
                "shape": list(self.undulation.shape),
                "undulation_range_m": [float(np.nanmin(self.undulation)), float(np.nanmax(self.undulation))],
                "metadata": self.metadata}


def _is_ellipsoidal(ref: str | None) -> bool:
    s = (ref or "").lower()
    return any(k in s for k in ("ellipsoid", "wgs84 height", "hae", "ellipsoidal"))


def _is_orthometric(ref: str | None) -> bool:
    s = (ref or "").lower()
    return any(k in s for k in ("orthometric", "egm", "geoid", "msl", "mean sea level", "navd", "height above"))


def _projected_to_lonlat(easting: np.ndarray, northing: np.ndarray, epsg: int) -> tuple[np.ndarray, np.ndarray]:
    if 32601 <= epsg <= 32660:
        return utm_inverse(easting, northing, epsg - 32600, northern=True)
    if 32701 <= epsg <= 32760:
        return utm_inverse(easting, northing, epsg - 32700, northern=False)
    if epsg == 3763:
        return pt_tm06_inverse(easting, northing)
    try:
        from pyproj import Transformer  # type: ignore
        tr = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
        lon, lat = tr.transform(easting, northing)
        return np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
    except Exception as exc:
        raise RuntimeError(f"no inverse projection available for EPSG:{epsg} (install pyproj or use a projected geoid grid)") from exc


def sample_geoid_at_projected(geoid: GeoidGrid, easting, northing, epsg: int):
    if geoid.kind == "projected":
        return geoid.sample_projected(easting, northing)
    lat, lon = _projected_to_lonlat(np.asarray(easting, float), np.asarray(northing, float), int(epsg))
    return geoid.sample_latlon(lat, lon)


def resolve_vertical_direction(source_reference: str | None, target_reference: str | None,
                               direction: str | None = None) -> str:
    if direction is not None:
        d = str(direction).lower()
        if d not in ("ellipsoidal_to_orthometric", "orthometric_to_ellipsoidal", "none"):
            raise ValueError("direction must be ellipsoidal_to_orthometric, orthometric_to_ellipsoidal or none")
        return d
    if source_reference and target_reference and str(source_reference).strip().lower() == str(target_reference).strip().lower():
        return "none"
    if _is_ellipsoidal(source_reference) and _is_orthometric(target_reference):
        return "ellipsoidal_to_orthometric"
    if _is_orthometric(source_reference) and _is_ellipsoidal(target_reference):
        return "orthometric_to_ellipsoidal"
    raise ValueError("cannot infer vertical conversion direction from references; pass direction explicitly "
                     f"(source={source_reference!r}, target={target_reference!r})")


def convert_heightfield_vertical(hf: Heightfield, geoid: GeoidGrid, *, source_reference: str | None = None,
                                 target_reference: str | None = None,
                                 direction: str | None = None, epsg: int | None = None) -> tuple[Heightfield, dict[str, Any]]:
    """Convert a Heightfield between ellipsoidal and orthometric heights with
    an explicit geoid grid.  Returns (new_heightfield, report); nodata cells
    outside the geoid coverage become NaN (recorded)."""
    src_ref = source_reference if source_reference is not None else hf.metadata.get("vertical_reference")
    tgt_ref = target_reference if target_reference is not None else src_ref
    d = resolve_vertical_direction(src_ref, tgt_ref, direction)
    if d == "none":
        out = Heightfield(hf.width, hf.height, hf.origin_e, hf.origin_n, hf.pixel_size, hf.epsg,
                          hf.data.copy(), json.loads(json.dumps(hf.metadata)))
        return out, {"direction": "none", "source_reference": src_ref, "target_reference": tgt_ref,
                     "changed": False, "note": "vertical references identical; no geoid correction applied"}
    target_epsg = int(epsg if epsg is not None else hf.epsg)
    # global cell-centre coordinates
    ii = np.arange(hf.width); jj = np.arange(hf.height)
    xs = (ii + 0.5) * hf.pixel_size
    zs = (jj + 0.5) * hf.pixel_size
    gx, gz = np.meshgrid(xs, zs)
    east = hf.origin_e + gx
    north = hf.origin_n - gz
    N = sample_geoid_at_projected(geoid, east, north, target_epsg)
    valid = np.isfinite(hf.data)
    finite_N = valid & np.isfinite(N)
    if not finite_N.any():
        raise ValueError("geoid grid does not cover any valid heightfield cells")
    out_data = hf.data.astype(np.float64).copy()
    if d == "ellipsoidal_to_orthometric":
        out_data[finite_N] = out_data[finite_N] - N[finite_N]
    else:
        out_data[finite_N] = out_data[finite_N] + N[finite_N]
    # cells valid in source but outside geoid coverage become NaN
    uncovered = valid & ~np.isfinite(N)
    out_data[uncovered] = np.nan
    meta = json.loads(json.dumps(hf.metadata))
    meta.update({
        "vertical_reference": tgt_ref,
        "original_vertical_reference": src_ref,
        "vertical_conversion": {
            "source_reference": src_ref, "target_reference": tgt_ref, "direction": d,
            "formula": ("H_orth = h_ell - N" if d == "ellipsoidal_to_orthometric" else "h_ell = H_orth + N"),
            "geoid": geoid.describe(), "epsg": target_epsg,
            "cells_converted": int(finite_N.sum()), "cells_uncovered_geoid_to_nan": int(uncovered.sum()),
            "undulation_mean_m": float(np.nanmean(N[finite_N])),
            "undulation_min_m": float(np.nanmin(N[finite_N])),
            "undulation_max_m": float(np.nanmax(N[finite_N])),
            "geoid_interpolation_uncertainty_m": None,
            "provenance": "explicit geoid conversion; original source data unchanged; coverage outside geoid set to nodata",
        },
        "processing_algorithm_version": RASTER_PROCESSING_ALGORITHM_VERSION,
    })
    out = Heightfield(hf.width, hf.height, hf.origin_e, hf.origin_n, hf.pixel_size, hf.epsg,
                      out_data.astype(np.float32), meta)
    report = {"changed": True, **meta["vertical_conversion"]}
    return out, report


def convert_pointcloud_vertical(cloud: PointCloud, geoid: GeoidGrid, *, epsg: int | None = None,
                                source_reference: str | None = None,
                                target_reference: str | None = None,
                                direction: str | None = None) -> tuple[PointCloud, dict[str, Any]]:
    """Convert LAS/point-cloud elevations (source xyz = easting, northing,
    elevation) with an explicit geoid grid and update vertical metadata."""
    src_ref = source_reference if source_reference is not None else cloud.vertical_reference
    tgt_ref = target_reference if target_reference is not None else src_ref
    d = resolve_vertical_direction(src_ref, tgt_ref, direction)
    epsg_use = int(epsg if epsg is not None else (cloud.epsg or 3763))
    xyz = cloud.xyz.copy()
    if d == "none":
        meta = dict(cloud.metadata)
        meta["vertical_conversion"] = {"direction": "none", "source_reference": src_ref,
                                       "target_reference": tgt_ref, "changed": False}
        out = cloud._take(np.ones(len(cloud), dtype=bool))
        out.xyz = xyz
        out.vertical_reference = tgt_ref
        out.metadata = meta
        return out, meta["vertical_conversion"]
    N = sample_geoid_at_projected(geoid, xyz[:, 0], xyz[:, 1], epsg_use)
    finite = np.isfinite(N)
    if not finite.any():
        raise ValueError("geoid grid does not cover any point-cloud coordinates")
    if d == "ellipsoidal_to_orthometric":
        xyz[finite, 2] = xyz[finite, 2] - N[finite]
    else:
        xyz[finite, 2] = xyz[finite, 2] + N[finite]
    # points outside geoid coverage are kept but marked uncertain/invalid
    meta = dict(cloud.metadata)
    info = {
        "source_reference": src_ref, "target_reference": tgt_ref, "direction": d,
        "formula": ("H_orth = h_ell - N" if d == "ellipsoidal_to_orthometric" else "h_ell = H_orth + N"),
        "geoid": geoid.describe(), "epsg": epsg_use, "points_converted": int(finite.sum()),
        "points_uncovered": int((~finite).sum()),
        "undulation_mean_m": float(np.nanmean(N[finite])),
        "provenance": "explicit geoid conversion for point elevations (easting, northing, elevation layout)",
    }
    meta["vertical_conversion"] = info
    # update PointCloud fields; use direct construction to preserve all arrays
    import copy as _copy
    out = PointCloud(xyz=xyz, classification=cloud.classification.copy(),
                     intensity=cloud.intensity.copy(), return_number=cloud.return_number.copy(),
                     number_of_returns=cloud.number_of_returns.copy(),
                     gps_time=None if cloud.gps_time is None else cloud.gps_time.copy(),
                     crs=cloud.crs, vertical_reference=tgt_ref, source=cloud.source,
                     rgb=None if cloud.rgb is None else cloud.rgb.copy(),
                     nir=None if cloud.nir is None else cloud.nir.copy(),
                     point_source_id=None if cloud.point_source_id is None else cloud.point_source_id.copy(),
                     scanner_channel=None if cloud.scanner_channel is None else cloud.scanner_channel.copy(),
                     user_data=None if cloud.user_data is None else cloud.user_data.copy(),
                     scan_angle=None if cloud.scan_angle is None else cloud.scan_angle.copy(),
                     classification_flags=None if cloud.classification_flags is None else cloud.classification_flags.copy(),
                     metadata=meta)
    return out, info
