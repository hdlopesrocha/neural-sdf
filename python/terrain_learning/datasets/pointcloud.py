"""LiDAR / point-cloud ingestion.

Uncompressed LAS 1.0-1.4 with point data formats 0-3 is parsed directly from
the binary record layout (scaled integer coordinates, classification,
intensity, return information, optional GPS time).  LAZ (compressed) files are
detected and rejected with an explicit message: the project does not pretend
to decode them.  Ground filtering uses ASPRS class 2; point density yields a
per-cell confidence value.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .raster import Heightfield

_POINT_DTYPE = {
    0: np.dtype([("X", "<i4"), ("Y", "<i4"), ("Z", "<i4"), ("intensity", "<u2"),
                 ("flags", "u1"), ("classification", "u1"), ("scan_angle", "i1"),
                 ("user_data", "u1"), ("point_source_id", "<u2")]),
    1: np.dtype([("X", "<i4"), ("Y", "<i4"), ("Z", "<i4"), ("intensity", "<u2"),
                 ("flags", "u1"), ("classification", "u1"), ("scan_angle", "i1"),
                 ("user_data", "u1"), ("point_source_id", "<u2"), ("gps_time", "<f8")]),
    2: np.dtype([("X", "<i4"), ("Y", "<i4"), ("Z", "<i4"), ("intensity", "<u2"),
                 ("flags", "u1"), ("classification", "u1"), ("scan_angle", "i1"),
                 ("user_data", "u1"), ("point_source_id", "<u2"),
                 ("red", "<u2"), ("green", "<u2"), ("blue", "<u2")]),
    3: np.dtype([("X", "<i4"), ("Y", "<i4"), ("Z", "<i4"), ("intensity", "<u2"),
                 ("flags", "u1"), ("classification", "u1"), ("scan_angle", "i1"),
                 ("user_data", "u1"), ("point_source_id", "<u2"), ("gps_time", "<f8"),
                 ("red", "<u2"), ("green", "<u2"), ("blue", "<u2")]),
}


@dataclass
class PointCloud:
    xyz: np.ndarray            # (N, 3) float64 in source CRS units (metres when projected)
    classification: np.ndarray  # (N,) uint8
    intensity: np.ndarray       # (N,) uint16
    return_number: np.ndarray   # (N,) uint8
    number_of_returns: np.ndarray
    gps_time: np.ndarray | None = None
    crs: str | None = None
    vertical_reference: str | None = None
    source: str | None = None

    def __len__(self) -> int:
        return int(self.xyz.shape[0])

    def filter_class(self, *classes: int) -> "PointCloud":
        mask = np.isin(self.classification & 0x1F, classes)
        return PointCloud(
            self.xyz[mask], self.classification[mask], self.intensity[mask],
            self.return_number[mask], self.number_of_returns[mask],
            None if self.gps_time is None else self.gps_time[mask],
            self.crs, self.vertical_reference, self.source,
        )

    def ground(self) -> "PointCloud":
        """ASPRS class 2 ground points only."""
        return self.filter_class(2)

    def summary(self) -> dict[str, Any]:
        classes, counts = np.unique(self.classification & 0x1F, return_counts=True)
        return {
            "points": len(self),
            "min": self.xyz.min(axis=0).tolist() if len(self) else None,
            "max": self.xyz.max(axis=0).tolist() if len(self) else None,
            "classes": {int(c): int(n) for c, n in zip(classes, counts)},
            "has_gps_time": self.gps_time is not None,
            "crs": self.crs,
            "vertical_reference": self.vertical_reference,
        }


def is_laz(path: str | Path) -> bool:
    raw = Path(path).read_bytes()[:4]
    return raw == b"LASF" and Path(path).suffix.lower() == ".laz"


def las_info(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    with p.open("rb") as f:
        head = f.read(375)
    if len(head) < 227 or head[:4] != b"LASF":
        raise ValueError(f"not a LAS file: {p}")
    major, minor = head[24], head[25]
    header_size = struct.unpack_from("<H", head, 94)[0]
    point_offset = struct.unpack_from("<I", head, 96)[0]
    vlr_count = struct.unpack_from("<I", head, 100)[0]
    fmt = head[104] & 0x3F
    record_len = struct.unpack_from("<H", head, 105)[0]
    legacy_count = struct.unpack_from("<I", head, 107)[0]
    sx, sy, sz = struct.unpack_from("<ddd", head, 131)
    ox, oy, oz = struct.unpack_from("<ddd", head, 155)
    maxx, minx, maxy, miny, maxz, minz = struct.unpack_from("<dddddd", head, 179)
    count = legacy_count
    if (major, minor) >= (1, 4) and len(head) >= 375:
        # LAS 1.4: number of point records at offset 247 (uint64)
        count = struct.unpack_from("<Q", head, 247)[0] or legacy_count
    return {
        "version": f"{major}.{minor}",
        "header_size": header_size,
        "point_data_offset": point_offset,
        "vlr_count": vlr_count,
        "point_format": fmt,
        "point_record_length": record_len,
        "point_count": int(count),
        "scale": [sx, sy, sz],
        "offset": [ox, oy, oz],
        "bounds": {"min": [minx, miny, minz], "max": [maxx, maxy, maxz]},
        "compressed": bool(head[104] & 0x80) or p.suffix.lower() == ".laz",
    }


def read_las(path: str | Path, *, max_points: int | None = None) -> PointCloud:
    """Parse an uncompressed LAS 1.0-1.4 file with point format 0-3."""
    p = Path(path)
    info = las_info(p)
    if info["compressed"]:
        raise NotImplementedError(
            f"{p.name}: LAZ compression is not decoded natively; decompress with laszip/las2las first")
    fmt = info["point_format"]
    if fmt not in _POINT_DTYPE:
        raise NotImplementedError(f"LAS point format {fmt} not supported (supported: 0-3)")
    dtype = _POINT_DTYPE[fmt]
    if dtype.itemsize != info["point_record_length"]:
        # LAS point formats 0-3 have fixed sizes; mismatch means malformed file
        raise ValueError(f"unexpected point record length {info['point_record_length']} for format {fmt}")
    count = info["point_count"]
    if max_points is not None:
        count = min(count, int(max_points))
    with p.open("rb") as f:
        f.seek(info["point_data_offset"])
        raw = np.frombuffer(f.read(count * dtype.itemsize), dtype=dtype, count=count)
    scale = np.asarray(info["scale"], dtype=np.float64)
    offset = np.asarray(info["offset"], dtype=np.float64)
    xyz = np.empty((count, 3), dtype=np.float64)
    xyz[:, 0] = raw["X"] * scale[0] + offset[0]
    xyz[:, 1] = raw["Y"] * scale[1] + offset[1]
    xyz[:, 2] = raw["Z"] * scale[2] + offset[2]
    flags = raw["flags"]
    return_number = flags & 0x07
    number_of_returns = (flags >> 3) & 0x07
    gps = raw["gps_time"].astype(np.float64) if "gps_time" in dtype.names else None
    return PointCloud(
        xyz=xyz,
        classification=raw["classification"].astype(np.uint8),
        intensity=raw["intensity"].astype(np.uint16),
        return_number=return_number.astype(np.uint8),
        number_of_returns=number_of_returns.astype(np.uint8),
        gps_time=gps,
        source=str(p),
    )


def grid_points_to_heightfield(points: np.ndarray, origin_e: float, origin_n: float,
                               width: int, height: int, pixel: float, epsg: int,
                               *, min_points: int = 1, statistic: str = "median",
                               max_slope_m_per_m: float | None = None) -> tuple[Heightfield, np.ndarray]:
    """Grid local points (x east, z south, y up) into a heightfield plus a
    per-cell confidence map (0..1 from point density, saturating at 4 points).

    Cells with fewer than ``min_points`` stay NaN (invalid).  Confidence is
    min(count / 4, 1) so sparse cells are down-weighted, not trusted.
    """
    pts = np.asarray(points, dtype=np.float64)
    data = np.full((height, width), np.nan, dtype=np.float32)
    count = np.zeros((height, width), dtype=np.int32)
    cols = np.floor(pts[:, 0] / pixel).astype(np.int64)
    rows = np.floor(pts[:, 2] / pixel).astype(np.int64)
    ok = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
    cols, rows, y = cols[ok], rows[ok], pts[ok, 2]
    flat_idx = rows * width + cols
    order = np.argsort(flat_idx, kind="stable")
    flat_sorted = flat_idx[order]
    y_sorted = y[order]
    uniq, starts, counts = np.unique(flat_sorted, return_index=True, return_counts=True)
    for u, s, c in zip(uniq, starts, counts):
        if c < min_points:
            continue
        vals = y_sorted[s:s + c]
        if statistic == "median":
            v = float(np.median(vals))
        elif statistic == "mean":
            v = float(np.mean(vals))
        elif statistic == "min":
            v = float(np.min(vals))
        elif statistic == "max":
            v = float(np.max(vals))
        else:
            raise ValueError(f"unknown statistic {statistic}")
        r, ci = divmod(int(u), width)
        data[r, ci] = v
        count[r, ci] = c
    confidence = np.clip(count.astype(np.float32) / 4.0, 0.0, 1.0)
    hf = Heightfield(width, height, origin_e, origin_n, pixel, epsg, data,
                     {"source": "point_cloud_grid", "statistic": statistic, "min_points": min_points})
    return hf, confidence


def write_las(path: str | Path, cloud: PointCloud, scale: float = 0.001) -> Path:
    """Write an uncompressed LAS 1.2 point-format-0 file (ground/context
    export helper; used by tests for the reader round-trip)."""
    p = Path(path)
    n = len(cloud)
    if n >= 2 ** 32:
        raise ValueError("too many points for LAS 1.2")
    xyz = cloud.xyz
    mins = xyz.min(axis=0) if n else np.zeros(3)
    maxs = xyz.max(axis=0) if n else np.zeros(3)
    offset = np.floor(mins)
    ix = np.round((xyz[:, 0] - offset[0]) / scale).astype(np.int64)
    iy = np.round((xyz[:, 1] - offset[1]) / scale).astype(np.int64)
    iz = np.round((xyz[:, 2] - offset[2]) / scale).astype(np.int64)
    header = bytearray(227)
    header[0:4] = b"LASF"
    header[24] = 1
    header[25] = 2
    struct.pack_into("<H", header, 94, 227)
    struct.pack_into("<I", header, 96, 227)
    struct.pack_into("<I", header, 100, 0)
    header[104] = 0
    struct.pack_into("<H", header, 105, 20)
    struct.pack_into("<I", header, 107, n)
    struct.pack_into("<ddd", header, 131, scale, scale, scale)
    struct.pack_into("<ddd", header, 155, offset[0], offset[1], offset[2])
    struct.pack_into("<dddddd", header, 179, maxs[0], mins[0], maxs[1], mins[1], maxs[2], mins[2])
    rec = np.zeros(n, dtype=_POINT_DTYPE[0])
    rec["X"] = ix
    rec["Y"] = iy
    rec["Z"] = iz
    rec["intensity"] = cloud.intensity[:n]
    rec["classification"] = cloud.classification[:n]
    rec["flags"] = ((cloud.number_of_returns[:n] & 7) << 3) | (cloud.return_number[:n] & 7)
    with p.open("wb") as f:
        f.write(header)
        f.write(rec.tobytes())
    return p
