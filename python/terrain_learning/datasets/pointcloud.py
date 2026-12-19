"""LiDAR / point-cloud ingestion for LAS 1.0--1.4 and optional LAZ.

Native binary parsing supports LAS 1.0--1.4 point formats 0--10 (including
the LAS 1.4 extended formats 6--10, priority format 8 with RGB+NIR).  Files
are parsed in streaming chunks.  LAZ decompression is delegated to the
maintained ``laspy`` package with the ``lazrs`` backend; when either is
missing the reader raises an explicit ``NotImplementedError`` instead of
pretending to decode compressed data.

Coordinate contract (matching ``raster.py`` and the C++ runtime):
    x = easting  (metres in the projected source CRS)
    y = up / elevation above the source vertical reference
    z = south    (local frame: origin_n - northing)
LAS source coordinates are (easting, northing, elevation); conversion to the
local frame is explicit in :func:`las_to_local_points` and never silently
swaps axes.

Ground filtering uses ASPRS classes (2 = ground).  Above-ground semantics
(vegetation 3--5, buildings 6, water 9, bridges 17, noise 7/18, ...) are kept
separate and never merged into a ground heightfield silently.
"""

from __future__ import annotations

import hashlib
import math
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from .raster import Heightfield

# ---------------------------------------------------------------------------
# Point record layouts
# ---------------------------------------------------------------------------
# Legacy formats 0--5 share a 20-byte core followed by optional GPS, RGB and
# wave-packet fields.  Formats 6--10 (LAS 1.4) use a different 30-byte core.
_WAVE_DTYPE = np.dtype([
    ("wave_packet_descriptor", "u1"), ("wave_offset", "<u8"), ("wave_size", "<u4"),
    ("return_point_wave_location", "<f4"), ("x_t", "<f4"), ("y_t", "<f4"), ("z_t", "<f4"),
])
_LEGACY_CORE = [
    ("X", "<i4"), ("Y", "<i4"), ("Z", "<i4"), ("intensity", "<u2"),
    ("flags", "u1"), ("classification", "u1"), ("scan_angle", "i1"),
    ("user_data", "u1"), ("point_source_id", "<u2"),
]
_EXT_CORE = [
    ("X", "<i4"), ("Y", "<i4"), ("Z", "<i4"), ("intensity", "<u2"),
    ("return_flags", "u1"), ("flags", "u1"), ("classification", "u1"),
    ("user_data", "u1"), ("scan_angle", "<i2"), ("point_source_id", "<u2"),
    ("gps_time", "<f8"),
]
_POINT_DTYPE: dict[int, np.dtype] = {
    0: np.dtype(_LEGACY_CORE),
    1: np.dtype(_LEGACY_CORE + [("gps_time", "<f8")]),
    2: np.dtype(_LEGACY_CORE + [("red", "<u2"), ("green", "<u2"), ("blue", "<u2")]),
    3: np.dtype(_LEGACY_CORE + [("gps_time", "<f8"), ("red", "<u2"), ("green", "<u2"), ("blue", "<u2")]),
    4: np.dtype(_LEGACY_CORE + [("gps_time", "<f8"), ("wave", _WAVE_DTYPE)]),
    5: np.dtype(_LEGACY_CORE + [("gps_time", "<f8"), ("red", "<u2"), ("green", "<u2"), ("blue", "<u2"),
                                 ("wave", _WAVE_DTYPE)]),
    6: np.dtype(_EXT_CORE),
    7: np.dtype(_EXT_CORE + [("red", "<u2"), ("green", "<u2"), ("blue", "<u2")]),
    8: np.dtype(_EXT_CORE + [("red", "<u2"), ("green", "<u2"), ("blue", "<u2"), ("nir", "<u2")]),
    9: np.dtype(_EXT_CORE + [("wave", _WAVE_DTYPE)]),
    10: np.dtype(_EXT_CORE + [("red", "<u2"), ("green", "<u2"), ("blue", "<u2"), ("nir", "<u2"),
                              ("wave", _WAVE_DTYPE)]),
}

# Criteria against which record sizes are verified in tests.
_FORMAT_SIZES = {f: dt.itemsize for f, dt in _POINT_DTYPE.items()}
_EXPECTED_SIZES = {0: 20, 1: 28, 2: 26, 3: 34, 4: 57, 5: 63, 6: 30, 7: 36, 8: 38, 9: 59, 10: 67}
assert _FORMAT_SIZES == _EXPECTED_SIZES, _FORMAT_SIZES

# ASPRS classification semantics
CLASS_GROUND = 2
CLASS_LOW_VEGETATION = 3
CLASS_MEDIUM_VEGETATION = 4
CLASS_HIGH_VEGETATION = 5
CLASS_BUILDING = 6
CLASS_LOW_POINT_NOISE = 7
CLASS_WATER = 9
CLASS_RAIL = 10
CLASS_ROAD_SURFACE = 11
CLASS_WIRE_GUARD = 13
CLASS_WIRE_CONDUCTOR = 14
CLASS_BRIDGE_DECK = 17
CLASS_HIGH_NOISE = 18


@dataclass
class VLR:
    user_id: str
    record_id: int
    description: str
    data: bytes
    extended: bool = False


@dataclass
class PointCloud:
    xyz: np.ndarray            # (N, 3) float64 (source CRS: easting, northing, elevation)
    classification: np.ndarray  # (N,) uint8
    intensity: np.ndarray       # (N,) uint16
    return_number: np.ndarray   # (N,) uint8
    number_of_returns: np.ndarray
    gps_time: np.ndarray | None = None
    crs: str | None = None
    vertical_reference: str | None = None
    source: str | None = None
    rgb: np.ndarray | None = None
    nir: np.ndarray | None = None
    point_source_id: np.ndarray | None = None
    scanner_channel: np.ndarray | None = None
    user_data: np.ndarray | None = None
    scan_angle: np.ndarray | None = None
    classification_flags: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.xyz = np.asarray(self.xyz, dtype=np.float64).reshape(-1, 3)
        n = self.xyz.shape[0]
        self.classification = np.asarray(self.classification, dtype=np.uint8).reshape(-1)
        self.intensity = np.asarray(self.intensity, dtype=np.uint16).reshape(-1)
        self.return_number = np.asarray(self.return_number, dtype=np.uint8).reshape(-1)
        self.number_of_returns = np.asarray(self.number_of_returns, dtype=np.uint8).reshape(-1)
        for name in ("classification", "intensity", "return_number", "number_of_returns"):
            arr = getattr(self, name)
            if arr.shape[0] != n:
                raise ValueError(f"{name} length {arr.shape[0]} != point count {n}")
        for name in ("gps_time", "rgb", "nir", "point_source_id", "scanner_channel",
                     "user_data", "scan_angle", "classification_flags"):
            arr = getattr(self, name)
            if arr is not None and np.asarray(arr).shape[0] != n:
                raise ValueError(f"{name} length {np.asarray(arr).shape[0]} != point count {n}")

    def __len__(self) -> int:
        return int(self.xyz.shape[0])

    @property
    def epsg(self) -> int | None:
        if self.crs:
            m = re.search(r"EPSG[:\"]+\s*(\d+)", self.crs, flags=re.I)
            if m:
                return int(m.group(1))
        v = self.metadata.get("epsg")
        return int(v) if v not in (None, "") else None

    def _take(self, mask: np.ndarray, **overrides) -> "PointCloud":
        mask = np.asarray(mask, dtype=bool)
        kw = dict(
            xyz=self.xyz[mask], classification=self.classification[mask],
            intensity=self.intensity[mask], return_number=self.return_number[mask],
            number_of_returns=self.number_of_returns[mask],
            gps_time=None if self.gps_time is None else self.gps_time[mask],
            crs=self.crs, vertical_reference=self.vertical_reference, source=self.source,
            rgb=None if self.rgb is None else self.rgb[mask],
            nir=None if self.nir is None else self.nir[mask],
            point_source_id=None if self.point_source_id is None else self.point_source_id[mask],
            scanner_channel=None if self.scanner_channel is None else self.scanner_channel[mask],
            user_data=None if self.user_data is None else self.user_data[mask],
            scan_angle=None if self.scan_angle is None else self.scan_angle[mask],
            classification_flags=None if self.classification_flags is None else self.classification_flags[mask],
            metadata=dict(self.metadata),
        )
        kw.update(overrides)
        return PointCloud(**kw)

    def filter_class(self, *classes: int) -> "PointCloud":
        cls = self.classification.astype(np.uint8)
        # LAS 1.4 stores the full class in 0..255; legacy uses 0..31 with flags
        # in the upper three bits (already stripped by the reader into
        # classification_flags where applicable).
        mask = np.isin(cls, np.asarray(classes, dtype=np.uint8))
        return self._take(mask)

    def ground(self) -> "PointCloud":
        """ASPRS class 2 ground points only (bare-earth terrain)."""
        return self.filter_class(CLASS_GROUND)

    def above_ground(self) -> "PointCloud":
        """Non-ground, non-noise above-ground observations (vegetation, buildings, bridges, ...)."""
        cls = self.classification
        noise = np.isin(cls, [CLASS_LOW_POINT_NOISE, CLASS_HIGH_NOISE])
        return self._take((cls != CLASS_GROUND) & ~noise)

    def surface(self) -> "PointCloud":
        """All non-noise returns (ground + above-ground); DSMs mix classes."""
        return self._take(~np.isin(self.classification, [CLASS_LOW_POINT_NOISE, CLASS_HIGH_NOISE]))

    def buildings(self) -> "PointCloud":
        return self.filter_class(CLASS_BUILDING)

    def vegetation(self) -> "PointCloud":
        return self.filter_class(CLASS_LOW_VEGETATION, CLASS_MEDIUM_VEGETATION, CLASS_HIGH_VEGETATION)

    def water(self) -> "PointCloud":
        return self.filter_class(CLASS_WATER)

    def noise(self) -> "PointCloud":
        return self.filter_class(CLASS_LOW_POINT_NOISE, CLASS_HIGH_NOISE)

    def semantics_summary(self) -> dict[str, Any]:
        cls = self.classification
        classes, counts = np.unique(cls, return_counts=True)
        n = max(len(self), 1)
        return {
            "points": len(self),
            "ground_points": int((cls == CLASS_GROUND).sum()),
            "above_ground_points": int(self.above_ground().__len__()),
            "surface_points_non_noise": int(self.surface().__len__()),
            "vegetation_points": int(self.vegetation().__len__()),
            "building_points": int(self.buildings().__len__()),
            "water_points": int(self.water().__len__()),
            "noise_points": int(self.noise().__len__()),
            "fractions": {
                "ground": float((cls == CLASS_GROUND).sum() / n),
                "above_ground": float((~np.isin(cls, [CLASS_GROUND, CLASS_LOW_POINT_NOISE, CLASS_HIGH_NOISE])).sum() / n),
            },
            "semantics": "ground/DTM uses class 2 only; surface/DSM mixes non-noise returns; above-ground excludes ground and noise",
        }

    def summary(self) -> dict[str, Any]:
        classes, counts = np.unique(self.classification, return_counts=True)
        return {
            "points": len(self),
            "min": self.xyz.min(axis=0).tolist() if len(self) else None,
            "max": self.xyz.max(axis=0).tolist() if len(self) else None,
            "classes": {int(c): int(n) for c, n in zip(classes, counts)},
            "has_gps_time": self.gps_time is not None,
            "has_rgb": self.rgb is not None,
            "has_nir": self.nir is not None,
            "crs": self.crs,
            "epsg": self.epsg,
            "vertical_reference": self.vertical_reference,
            "semantics": self.semantics_summary(),
            "metadata": {k: v for k, v in self.metadata.items() if k in
                         ("point_format", "version", "scale", "offset", "source_vlrs", "crs_wkt")},
        }


# ---------------------------------------------------------------------------
# Optional LAZ backend diagnostics
# ---------------------------------------------------------------------------

def laz_backend_status() -> dict[str, Any]:
    """Report availability of optional LAZ decompression (laspy + lazrs)."""
    import importlib.util
    has_laspy = importlib.util.find_spec("laspy") is not None
    has_lazrs = importlib.util.find_spec("lazrs") is not None
    return {
        "laspy": has_laspy,
        "lazrs": has_lazrs,
        "available": bool(has_laspy and has_lazrs),
        "message": ("LAZ through laspy+lazrs" if (has_laspy and has_lazrs) else
                    "LAZ unavailable: install optional dependencies 'laspy' and 'lazrs'"),
    }


def is_laz(path: str | Path) -> bool:
    p = Path(path)
    try:
        with p.open("rb") as f:
            raw = f.read(4)
    except OSError:
        return False
    if raw != b"LASF":
        return False
    if p.suffix.lower() == ".laz":
        return True
    try:
        info = las_info(p)
        return bool(info.get("compressed"))
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Header / VLR parsing
# ---------------------------------------------------------------------------

def _parse_vlrs(f: Any, offset: int, count: int, *, extended_count: int = 0,
                evlr_offset: int = 0) -> list[VLR]:
    vlrs: list[VLR] = []
    f.seek(offset)
    for _ in range(min(int(count), 100000)):
        head = f.read(54)
        if len(head) < 54:
            break
        _reserved, user_raw, record_id, rec_len, desc_raw = struct.unpack("<H16sHH32s", head)
        data = f.read(rec_len)
        if len(data) < rec_len:
            break
        vlrs.append(VLR(user_raw.split(b"\0", 1)[0].decode("ascii", "replace").strip(),
                        int(record_id), desc_raw.split(b"\0", 1)[0].decode("ascii", "replace").strip(),
                        data))
    if evlr_offset > 0 and extended_count > 0:
        try:
            f.seek(evlr_offset)
            for _ in range(min(int(extended_count), 10000)):
                head = f.read(60)
                if len(head) < 60:
                    break
                _reserved, user_raw, record_id, rec_len, desc_raw, _ = struct.unpack("<H16sHH32sQ", head)
                data = f.read(rec_len)
                if len(data) < rec_len:
                    break
                vlrs.append(VLR(user_raw.split(b"\0", 1)[0].decode("ascii", "replace").strip(),
                                int(record_id), desc_raw.split(b"\0", 1)[0].decode("ascii", "replace").strip(),
                                data, extended=True))
        except (OSError, struct.error):
            pass
    return vlrs


def _parse_crs_from_vlrs(vlrs: list[VLR]) -> dict[str, Any]:
    wkt: str | None = None
    epsg: int | None = None
    vertical: str | None = None
    geokeys: dict[int, int] = {}
    citations: list[str] = []
    for v in vlrs:
        uid = (v.user_id or "").upper()
        if uid == "LASF_PROJECTION":
            if v.record_id == 2112:  # OGC WKT
                try:
                    wkt = v.data.split(b"\0", 1)[0].decode("utf-8", "replace").strip()
                except Exception:
                    pass
            elif v.record_id == 34735:  # GeoTIFF key directory
                if len(v.data) >= 8:
                    _ver, _rev, _minor, nkeys = struct.unpack_from("<4H", v.data, 0)
                    off = 8
                    for _ in range(min(nkeys, 1000)):
                        if off + 8 > len(v.data):
                            break
                        key_id, loc, cnt, val = struct.unpack_from("<4H", v.data, off)
                        off += 8
                        if loc == 0 and cnt == 1:
                            geokeys[key_id] = val
            elif v.record_id in (34737, 34736):
                try:
                    txt = v.data.replace(b"|", b" ").split(b"\0", 1)[0].decode("utf-8", "replace").strip()
                    if txt:
                        citations.append(txt)
                except Exception:
                    pass
    if wkt:
        # Prefer an explicit EPSG authority code; take the last one in the WKT
        # (normally the top-level projected CRS authority).
        all_codes = re.findall(r'ID\s*\[\s*"EPSG"\s*,\s*"?(\d+)"?', wkt)
        if not all_codes:
            all_codes = re.findall(r'AUTHORITY\s*\[\s*"EPSG"\s*,\s*"?(\d+)"?', wkt)
        if all_codes:
            epsg = int(all_codes[-1])
        m = re.search(r'VERT_CS\s*\[\s*"([^"]+)"', wkt)
        if m:
            vertical = m.group(1)
        elif re.search(r'EPSG"\s*,\s*"?5709"', wkt) or "EGM2008" in wkt:
            vertical = "EGM2008 geoid"
    if epsg is None:
        # GeoTIFF keys: 3072 = ProjectedCSType, 2048 = GeographicType
        for key in (3072, 2048):
            val = geokeys.get(key)
            if val and 1024 < val < 32767:
                epsg = int(val)
                break
    if vertical is None:
        vcode = geokeys.get(4096)
        if vcode and vcode != 32767:
            vertical = f"EPSG:{vcode}"
        elif citations:
            joined = " | ".join(citations)
            if "EGM2008" in joined.upper():
                vertical = "EGM2008 geoid"
            else:
                vertical = joined
    crs = f"EPSG:{epsg}" if epsg else wkt
    return {"wkt": wkt, "epsg": epsg, "crs": crs, "vertical_reference": vertical,
            "geokeys": {str(k): int(v) for k, v in sorted(geokeys.items())},
            "citations": citations}


def _read_header(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    with p.open("rb") as f:
        raw = f.read(375)
        if len(raw) < 227 or raw[:4] != b"LASF":
            raise ValueError(f"not a LAS file: {p}")
        major, minor = raw[24], raw[25]
        header_size = struct.unpack_from("<H", raw, 94)[0]
        point_offset = struct.unpack_from("<I", raw, 96)[0]
        vlr_count = struct.unpack_from("<I", raw, 100)[0]
        raw_fmt = raw[104]
        fmt = raw_fmt & 0x3F
        record_len = struct.unpack_from("<H", raw, 105)[0]
        legacy_count = struct.unpack_from("<I", raw, 107)[0]
        sx, sy, sz = struct.unpack_from("<ddd", raw, 131)
        ox, oy, oz = struct.unpack_from("<ddd", raw, 155)
        maxx, minx, maxy, miny, maxz, minz = struct.unpack_from("<dddddd", raw, 179)
        count = legacy_count
        evlr_offset = 0
        evlr_count = 0
        if (major, minor) >= (1, 4) and len(raw) >= 375:
            evlr_offset = struct.unpack_from("<Q", raw, 235)[0]
            evlr_count = struct.unpack_from("<I", raw, 243)[0]
            ext_count = struct.unpack_from("<Q", raw, 247)[0]
            if ext_count:
                count = ext_count
        # global encoding bit 4 = WKT; verify VLR count offset validity
        header = {
            "version": f"{major}.{minor}", "version_major": major, "version_minor": minor,
            "header_size": header_size, "point_data_offset": point_offset,
            "vlr_count": vlr_count, "evlr_offset": evlr_offset, "evlr_count": evlr_count,
            "point_format": fmt, "point_record_length": record_len,
            "point_count": int(count), "legacy_point_count": int(legacy_count),
            "scale": [sx, sy, sz], "offset": [ox, oy, oz],
            "bounds": {"min": [minx, miny, minz], "max": [maxx, maxy, maxz]},
            "compressed": bool(raw_fmt & 0x80) or p.suffix.lower() == ".laz",
            "compression_flag": bool(raw_fmt & 0x80),
            "suffix_laz": p.suffix.lower() == ".laz",
            "global_encoding": struct.unpack_from("<H", raw, 6)[0],
        }
        vlrs = _parse_vlrs(f, header_size, vlr_count, extended_count=evlr_count,
                           evlr_offset=evlr_offset)
    header["has_laszip_vlr"] = any((v.user_id or "").lower() == "laszip encoded" or v.record_id == 22204 for v in vlrs)
    header["vlrs"] = [{"user_id": v.user_id, "record_id": v.record_id,
                       "description": v.description, "bytes": len(v.data),
                       "extended": v.extended} for v in vlrs]
    header["crs_info"] = _parse_crs_from_vlrs(vlrs)
    return header


def las_info(path: str | Path) -> dict[str, Any]:
    """Return parsed LAS header metadata including CRS/VLR information."""
    h = _read_header(path)
    return {k: v for k, v in h.items() if k not in ("version_major", "version_minor")}


# ---------------------------------------------------------------------------
# LAZ via optional laspy+lazrs
# ---------------------------------------------------------------------------

def _las_get(rec: Any, name: str, default=None):
    if hasattr(rec, name):
        return getattr(rec, name)
    try:
        return rec[name]
    except Exception:
        return default


def _las_scaled_xyz(rec: Any, scales: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    try:
        xs, ys, zs = rec.x, rec.y, rec.z
        return np.column_stack([np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64),
                                np.asarray(zs, dtype=np.float64)])
    except Exception:
        raw_x = np.asarray(_las_get(rec, "X", np.zeros(0)), dtype=np.float64)
        raw_y = np.asarray(_las_get(rec, "Y", np.zeros(0)), dtype=np.float64)
        raw_z = np.asarray(_las_get(rec, "Z", np.zeros(0)), dtype=np.float64)
        return np.column_stack([raw_x * scales[0] + offsets[0],
                                raw_y * scales[1] + offsets[1],
                                raw_z * scales[2] + offsets[2]])


def iter_laz_chunks_laspy(path: Path, *, chunk_points: int = 500_000,
                          max_points: int | None = None) -> Iterator[PointCloud]:
    """Stream LAZ (or LAS) chunks through the optional laspy+lazrs backend."""
    status = laz_backend_status()
    if not status["available"]:
        raise NotImplementedError(
            f"{path.name}: LAZ decompression requires optional packages laspy and lazrs "
            f"(laspy={status['laspy']}, lazrs={status['lazrs']}); "
            "install them with `pip install laspy lazrs` or decompress with LASzip/PDAL first")
    try:
        import laspy  # type: ignore
    except Exception as exc:  # pragma: no cover - optional dependency
        raise NotImplementedError(f"{path.name}: laspy import failed: {exc}") from exc
    try:
        opener = laspy.open(str(path))
    except Exception as exc:
        raise ValueError(f"{path.name}: LAZ open failed ({exc}); is lazrs installed?") from exc
    try:
        with opener as reader:
            header = getattr(reader, "header", None)
            scales = np.asarray(getattr(header, "scales", [1.0, 1.0, 1.0]), dtype=np.float64)
            offsets = np.asarray(getattr(header, "offsets", [0.0, 0.0, 0.0]), dtype=np.float64)
            pfmt = int(getattr(getattr(header, "point_format", None), "id", 6))
            ver = getattr(header, "version", None)
            ver_s = f"{ver.major}.{ver.minor}" if ver is not None else "unknown"
            vlrs = []
            for v in list(getattr(header, "vlrs", []) or []):
                vlrs.append({"user_id": str(getattr(v, "user_id", "")),
                             "record_id": int(getattr(v, "record_id", 0)),
                             "description": str(getattr(v, "description", ""))})
            crs_info = {}
            try:
                # recover CRS from raw VLR bytes when available
                f = Path(path)
                with f.open("rb") as fh:
                    head = fh.read(375)
                if len(head) >= 227:
                    hs = struct.unpack_from("<H", head, 94)[0]
                    nv = struct.unpack_from("<I", head, 100)[0]
                    evlr_off = struct.unpack_from("<Q", head, 235)[0] if len(head) >= 375 else 0
                    evlr_n = struct.unpack_from("<I", head, 243)[0] if len(head) >= 375 else 0
                    with f.open("rb") as fh:
                        raw_vlrs = _parse_vlrs(fh, hs, nv, extended_count=evlr_n, evlr_offset=evlr_off)
                    crs_info = _parse_crs_from_vlrs(raw_vlrs)
            except Exception:
                crs_info = {}
            crs = crs_info.get("crs")
            vertical = crs_info.get("vertical_reference")
            meta = {
                "point_format": pfmt, "version": ver_s, "scale": scales.tolist(),
                "offset": offsets.tolist(), "source_vlrs": vlrs,
                "crs_wkt": crs_info.get("wkt"), "decompression_backend": "laspy+lazrs",
            }
            yielded = 0
            chunk_size = max(1, int(chunk_points))
            for rec in reader.chunk_iterator(chunk_size):
                n = len(_las_get(rec, "X", _las_get(rec, "x", [])))
                if n == 0:
                    continue
                take = n if max_points is None else min(n, int(max_points) - yielded)
                if take <= 0:
                    break
                def arr(name, dtype, default=0):
                    v = _las_get(rec, name, None)
                    if v is None:
                        v = np.full(n, default)
                    return np.asarray(v)[:take].astype(dtype)
                xyz = _las_scaled_xyz(rec, scales, offsets)[:take]
                cls = arr("classification", np.uint8, 0)
                return_number = arr("return_number", np.uint8, 1)
                num_returns = arr("number_of_returns", np.uint8, 1)
                gps_v = _las_get(rec, "gps_time", None)
                gps = None if gps_v is None else np.asarray(gps_v, dtype=np.float64)[:take]
                r = _las_get(rec, "red", None); g = _las_get(rec, "green", None); b = _las_get(rec, "blue", None)
                rgb = None if any(v is None for v in (r, g, b)) else np.column_stack([
                    np.asarray(r, dtype=np.uint16)[:take], np.asarray(g, dtype=np.uint16)[:take],
                    np.asarray(b, dtype=np.uint16)[:take]])
                nir_v = _las_get(rec, "nir", None)
                nir = None if nir_v is None else np.asarray(nir_v, dtype=np.uint16)[:take]
                psid = _las_get(rec, "point_source_id", None)
                ud = _las_get(rec, "user_data", None)
                sa = _las_get(rec, "scan_angle", None)
                yielded += take
                yield PointCloud(
                    xyz=xyz, classification=cls, intensity=arr("intensity", np.uint16, 0),
                    return_number=return_number, number_of_returns=num_returns,
                    gps_time=gps, crs=crs, vertical_reference=vertical, source=str(path),
                    rgb=rgb, nir=nir,
                    point_source_id=None if psid is None else np.asarray(psid, dtype=np.uint16)[:take],
                    user_data=None if ud is None else np.asarray(ud, dtype=np.uint8)[:take],
                    scan_angle=None if sa is None else np.asarray(sa, dtype=np.int16)[:take],
                    metadata=dict(meta))
                if max_points is not None and yielded >= max_points:
                    break
    except NotImplementedError:
        raise
    except Exception as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError(f"{path.name}: LAZ decompression failed ({exc}); is lazrs installed?") from exc


def _read_laz_laspy(path: Path, max_points: int | None = None,
                    chunk_points: int = 500_000) -> PointCloud:
    chunks = list(iter_laz_chunks_laspy(path, chunk_points=chunk_points, max_points=max_points))
    if not chunks:
        raise ValueError(f"{path.name}: no points returned by LAZ decompressor")
    return _concat_clouds(chunks)


# ---------------------------------------------------------------------------
# Native LAS streaming reader
# ---------------------------------------------------------------------------

def _decode_point_chunk(raw: np.ndarray, fmt: int, scale: np.ndarray, offset: np.ndarray,
                        crs: str | None, vertical: str | None, source: str | None,
                        meta: dict[str, Any]) -> PointCloud:
    xyz = np.empty((raw.shape[0], 3), dtype=np.float64)
    xyz[:, 0] = raw["X"].astype(np.float64) * scale[0] + offset[0]
    xyz[:, 1] = raw["Y"].astype(np.float64) * scale[1] + offset[1]
    xyz[:, 2] = raw["Z"].astype(np.float64) * scale[2] + offset[2]
    n = raw.shape[0]
    if fmt < 6:
        flags = raw["flags"]
        return_number = (flags & 0x07).astype(np.uint8)
        number_of_returns = ((flags >> 3) & 0x07).astype(np.uint8)
        cls_raw = raw["classification"]
        classification = (cls_raw & 0x1F).astype(np.uint8)
        class_flags = ((cls_raw >> 5) & 0x07).astype(np.uint8)
        scanner = np.zeros(n, dtype=np.uint8)
        scan_angle = raw["scan_angle"].astype(np.int16)
    else:
        return_number = (raw["return_flags"] & 0x0F).astype(np.uint8)
        number_of_returns = ((raw["return_flags"] >> 4) & 0x0F).astype(np.uint8)
        classification = raw["classification"].astype(np.uint8)
        flags2 = raw["flags"]
        class_flags = (flags2 & 0x0F).astype(np.uint8)
        scanner = ((flags2 >> 4) & 0x03).astype(np.uint8)
        scan_angle = raw["scan_angle"].astype(np.int16)
    gps = raw["gps_time"].astype(np.float64).copy() if "gps_time" in raw.dtype.names else None
    if "red" in raw.dtype.names:
        rgb = np.column_stack([raw["red"], raw["green"], raw["blue"]]).astype(np.uint16)
    else:
        rgb = None
    nir = raw["nir"].astype(np.uint16).copy() if "nir" in raw.dtype.names else None
    return PointCloud(
        xyz=xyz, classification=classification, intensity=raw["intensity"].astype(np.uint16),
        return_number=return_number, number_of_returns=number_of_returns,
        gps_time=gps, crs=crs, vertical_reference=vertical, source=source,
        rgb=rgb, nir=nir, point_source_id=raw["point_source_id"].astype(np.uint16),
        scanner_channel=scanner, user_data=raw["user_data"].astype(np.uint8),
        scan_angle=scan_angle, classification_flags=class_flags, metadata=dict(meta))


def iter_las_chunks(path: str | Path, *, chunk_points: int = 500_000) -> Iterator[PointCloud]:
    """Yield PointCloud chunks from a LAS file without loading it all in RAM."""
    p = Path(path)
    info = las_info(p)
    if info["compressed"]:
        if not info.get("compression_flag") and not info.get("has_laszip_vlr"):
            raise NotImplementedError(
                f"{p.name}: file has .laz suffix but no LASzip compression flag/VLR "
                "(mislabeled uncompressed LAS); cannot decode as a LAZ stream")
        # LAZ is delegated to the streaming laspy/lazrs backend.
        yield from iter_laz_chunks_laspy(p, chunk_points=chunk_points)
        return
    fmt = info["point_format"]
    if fmt not in _POINT_DTYPE:
        raise NotImplementedError(f"LAS point format {fmt} not supported (supported: 0-10)")
    dtype = _POINT_DTYPE[fmt]
    if dtype.itemsize != info["point_record_length"]:
        raise ValueError(f"unexpected point record length {info['point_record_length']} for format {fmt}")
    crs_info = info.get("crs_info", {})
    crs = crs_info.get("crs")
    vertical = crs_info.get("vertical_reference")
    scale = np.asarray(info["scale"], dtype=np.float64)
    offset = np.asarray(info["offset"], dtype=np.float64)
    remaining = int(info["point_count"])
    meta = {
        "point_format": fmt, "version": info["version"], "scale": info["scale"],
        "offset": info["offset"], "crs_wkt": crs_info.get("wkt"),
        "source_vlrs": info.get("vlrs", []),
        "header_point_count": int(info["point_count"]),
        "decompression_backend": "native",
    }
    chunk_points = max(1, int(chunk_points))
    with p.open("rb") as f:
        f.seek(info["point_data_offset"])
        while remaining > 0:
            n = min(remaining, chunk_points)
            buf = f.read(n * dtype.itemsize)
            if len(buf) < dtype.itemsize:
                break
            actual = len(buf) // dtype.itemsize
            raw = np.frombuffer(buf[:actual * dtype.itemsize], dtype=dtype, count=actual).copy()
            if raw.shape[0] == 0:
                break
            yield _decode_point_chunk(raw, fmt, scale, offset, crs, vertical, str(p), meta)
            remaining -= actual
            if actual < n:
                break


def _concat_clouds(chunks: list[PointCloud]) -> PointCloud:
    if not chunks:
        raise ValueError("no point records found")
    def cat(name: str, dtype=None):
        vals = [getattr(c, name) for c in chunks]
        if all(v is None for v in vals):
            return None
        first = next(v for v in vals if v is not None)
        if dtype is not None:
            first = np.asarray(first, dtype=dtype)
        arrs = [np.asarray(v if v is not None else np.zeros_like(first), dtype=first.dtype) for v in vals]
        return np.concatenate(arrs, axis=0)
    first = chunks[0]
    return PointCloud(
        xyz=np.concatenate([c.xyz for c in chunks], axis=0),
        classification=np.concatenate([c.classification for c in chunks]),
        intensity=np.concatenate([c.intensity for c in chunks]),
        return_number=np.concatenate([c.return_number for c in chunks]),
        number_of_returns=np.concatenate([c.number_of_returns for c in chunks]),
        gps_time=cat("gps_time"), crs=first.crs, vertical_reference=first.vertical_reference,
        source=first.source, rgb=cat("rgb"), nir=cat("nir"),
        point_source_id=cat("point_source_id"), scanner_channel=cat("scanner_channel"),
        user_data=cat("user_data"), scan_angle=cat("scan_angle"),
        classification_flags=cat("classification_flags"), metadata=dict(first.metadata))


def read_las(path: str | Path, *, max_points: int | None = None,
             chunk_points: int = 500_000) -> PointCloud:
    """Parse a LAS 1.0--1.4 file (formats 0--10) or LAZ via laspy+lazrs.

    Large files are streamed in chunks; ``max_points`` stops after that many
    records without reading the remainder.
    """
    p = Path(path)
    info = las_info(p)
    if info["compressed"]:
        if not info.get("compression_flag") and not info.get("has_laszip_vlr"):
            raise NotImplementedError(
                f"{p.name}: file has .laz suffix but no LASzip compression flag/VLR "
                "(mislabeled uncompressed LAS); cannot decode as a LAZ stream")
        return _read_laz_laspy(p, max_points=max_points, chunk_points=chunk_points)
    fmt = info["point_format"]
    if fmt not in _POINT_DTYPE:
        raise NotImplementedError(f"LAS point format {fmt} not supported (supported: 0-10)")
    if _POINT_DTYPE[fmt].itemsize != info["point_record_length"]:
        raise ValueError(
            f"unexpected point record length {info['point_record_length']} for format {fmt}")
    limit = int(info["point_count"]) if max_points is None else min(int(info["point_count"]), int(max_points))
    if limit <= 0:
        raise ValueError("LAS file contains no points")
    chunks: list[PointCloud] = []
    got = 0
    for chunk in iter_las_chunks(p, chunk_points=min(chunk_points, max(1, limit))):
        if got + len(chunk) > limit:
            chunk = chunk._take(np.arange(limit - got))
        chunks.append(chunk)
        got += len(chunk)
        if got >= limit:
            break
    return _concat_clouds(chunks)


# ---------------------------------------------------------------------------
# Customer-facing coordinate conversion and semantic gridding
# ---------------------------------------------------------------------------

def las_to_local_points(cloud_or_xyz, origin_e: float, origin_n: float) -> np.ndarray:
    """Convert source points (easting, northing, elevation) to local metric
    (x east, y up/elevation, z south).

    No axis is inferred silently: the source array is explicitly interpreted
    as columns [x=easting, y=northing, z=elevation].
    """
    xyz = cloud_or_xyz.xyz if isinstance(cloud_or_xyz, PointCloud) else np.asarray(cloud_or_xyz, dtype=np.float64)
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    out = np.empty_like(xyz)
    out[:, 0] = xyz[:, 0] - float(origin_e)       # easting -> local x
    out[:, 1] = xyz[:, 2]                         # elevation -> up y
    out[:, 2] = float(origin_n) - xyz[:, 1]       # northing -> south z
    return out


def reproject_xyz(points: np.ndarray, source_epsg: int, target_epsg: int) -> np.ndarray:
    """Explicit CRS reprojection with optional pyproj; never silently assumes axes.

    Uses ``pyproj`` when available (horizontal transformation only; vertical
    datum conversion is NOT performed and is reported by the caller).
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if source_epsg == target_epsg:
        return pts.copy()
    try:
        from pyproj import Transformer  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            f"CRS transformation EPSG:{source_epsg} -> EPSG:{target_epsg} requires pyproj "
            "(not installed); transform the data in the source CRS or install pyproj explicitly") from exc
    tr = Transformer.from_crs(f"EPSG:{source_epsg}", f"EPSG:{target_epsg}", always_xy=True)
    x, y = tr.transform(pts[:, 0], pts[:, 1])
    out = pts.copy()
    out[:, 0] = np.asarray(x, dtype=np.float64)
    out[:, 1] = np.asarray(y, dtype=np.float64)
    return out


def detect_point_cloud_outliers(points_local: np.ndarray, cell_size: float,
                                sigma: float = 4.0, min_neighbors: int = 4,
                                min_floor_m: float = 0.05) -> np.ndarray:
    """Return a boolean mask of *non-outlier* points using per-cell robust
    elevation residuals (median/MAD) within local 3x3 neighborhoods.

    The local plane/robust median avoids global smoothing and preserves steep
    terrain and cliffs; sparse cells (< min_neighbors) are retained.
    """
    pts = np.asarray(points_local, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] == 0:
        return np.zeros(0, dtype=bool)
    cell = max(float(cell_size), 1e-9)
    cols = np.floor(pts[:, 0] / cell).astype(np.int64)
    rows = np.floor(pts[:, 2] / cell).astype(np.int64)
    keys = cols * 1000003 + rows
    uniq, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    keep = np.ones(pts.shape[0], dtype=bool)
    order = np.argsort(keys, kind="stable")
    starts = np.r_[0, np.cumsum(counts[:-1])]
    # within-cell robust filter (only cells with enough points)
    for u_i, s, c in zip(uniq, starts, counts):
        if c < min_neighbors:
            continue
        idx = order[s:s + c]
        y = pts[idx, 1]
        med = float(np.median(y))
        mad = float(np.median(np.abs(y - med)))
        scale = max(1.4826 * mad, min_floor_m)
        keep[idx[np.abs(y - med) > sigma * scale]] = False
    # isolated single-point cells far above/below all neighboring cells are
    # also flagged when neighbors exist
    cell_median: dict[tuple[int, int], float] = {}
    for u_i, s, c in zip(uniq, starts, counts):
        idx = order[s:s + c]
        r, col = divmod(int(u_i), 1000003)
        cell_median[(int(col), int(r))] = float(np.median(pts[idx, 1]))
    for u_i, s, c in zip(uniq, starts, counts):
        if c > 2:
            continue
        r, col = divmod(int(u_i), 1000003)
        neigh = []
        for dc in (-1, 0, 1):
            for dr in (-1, 0, 1):
                if dc == 0 and dr == 0:
                    continue
                v = cell_median.get((int(col) + dc, int(r) + dr))
                if v is not None:
                    neigh.append(v)
        if len(neigh) < 3:
            continue
        idx = order[s:s + c]
        med_n = float(np.median(neigh))
        mad_n = float(np.median(np.abs(np.asarray(neigh) - med_n)))
        scale = max(1.4826 * mad_n, cell * 0.25, min_floor_m)
        # distinguish isolated spikes from coherent steep steps: require both
        # that the neighbor cell medians agree with each other and the point
        # disagrees strongly.
        if mad_n < 0.25 * max(abs(float(np.median(pts[idx, 1])) - med_n), min_floor_m):
            keep[idx[np.abs(pts[idx, 1] - med_n) > sigma * scale]] = False
    return keep


def local_point_density(points_local: np.ndarray, cell_size: float,
                        width: int | None = None, height: int | None = None) -> np.ndarray:
    """Points per square metre (and raw counts) on a regular x/z grid."""
    pts = np.asarray(points_local, dtype=np.float64).reshape(-1, 3)
    cell = max(float(cell_size), 1e-9)
    if width is None or height is None:
        if pts.shape[0] == 0:
            return np.zeros((1, 1), dtype=np.float32)
        width = int(math.floor(float(pts[:, 0].max()) / cell)) + 1
        height = int(math.floor(float(pts[:, 2].max()) / cell)) + 1
    counts = np.zeros((int(height), int(width)), dtype=np.int32)
    if pts.shape[0]:
        cols = np.floor(pts[:, 0] / cell).astype(np.int64)
        rows = np.floor(pts[:, 2] / cell).astype(np.int64)
        ok = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
        np.add.at(counts, (rows[ok], cols[ok]), 1)
    return counts.astype(np.float32) / (cell * cell)


def grid_points_to_heightfield(points: np.ndarray, origin_e: float, origin_n: float,
                               width: int, height: int, pixel: float, epsg: int,
                               *, min_points: int = 1, statistic: str = "median",
                               max_slope_m_per_m: float | None = None,
                               origin_z: float = 0.0) -> tuple[Heightfield, np.ndarray]:
    """Grid local points (x east, y up, z south) into a heightfield plus a
    per-cell confidence map (0..1 from point density, saturating at 4 points).

    Regression fix: elevation is taken from column 1 (up), never column 2
    (south).  Cells with fewer than ``min_points`` stay NaN (invalid).
    ``origin_z`` is subtracted from the local south coordinate before
    binning (allows source arrays in absolute local coordinates).  No
    smoothing is applied.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    data = np.full((height, width), np.nan, dtype=np.float32)
    count = np.zeros((height, width), dtype=np.int32)
    if pts.shape[0] == 0:
        confidence = np.zeros((height, width), dtype=np.float32)
        hf = Heightfield(width, height, origin_e, origin_n, pixel, epsg, data,
                         {"source": "point_cloud_grid", "statistic": statistic,
                          "min_points": min_points, "origin_z": float(origin_z),
                          "axes": "x=east, y=up(elevation), z=south"})
        return hf, confidence
    cols = np.floor(pts[:, 0] / pixel).astype(np.int64)
    rows = np.floor((pts[:, 2] - float(origin_z)) / pixel).astype(np.int64)
    ok = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height) & np.isfinite(pts[:, 1])
    cols, rows, y = cols[ok], rows[ok], pts[ok, 1]   # y = elevation (axis 1)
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
                     {"source": "point_cloud_grid", "statistic": statistic,
                      "min_points": min_points, "origin_z": float(origin_z),
                      "axes": "x=east, y=up(elevation), z=south"})
    return hf, confidence


def adaptive_grid_points_to_heightfield(
    points: np.ndarray, origin_e: float, origin_n: float, width: int, height: int,
    pixel: float, epsg: int, *, min_points: int = 1, outlier_sigma: float = 4.0,
    origin_z: float = 0.0, fit_local_planes: bool = True,
) -> tuple[Heightfield, np.ndarray, dict[str, Any]]:
    """Robust resolution-independent gridding for high-resolution LiDAR.

    Preserves original measurements instead of applying Gaussian smoothing:
      * per-cell robust median and MAD outlier rejection within the cell;
      * optional local plane fit *within* each cell when >= 3 points exist,
        evaluated at the cell centre (preserves steep slopes and ridges);
      * cells with too few points stay NaN (no interpolation across gaps);
      * confidence combines point density and local residual uncertainty;
      * no cross-cell filtering, so cliffs do not leak into adjacent cells.

    Returns ``(heightfield, confidence, diagnostics)``; diagnostics records
    every filtering/resampling operation and the uncertainty grid.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    data = np.full((height, width), np.nan, dtype=np.float32)
    uncertainty = np.full((height, width), np.nan, dtype=np.float32)
    confidence = np.zeros((height, width), dtype=np.float32)
    if pts.shape[0] == 0:
        hf = Heightfield(width, height, origin_e, origin_n, pixel, epsg, data,
                         {"source": "adaptive_point_cloud_grid", "operations": ["no input points"]})
        return hf, confidence, {"operations": ["no input points"], "uncertainty": uncertainty}
    # neighbour-spike outlier rejection (robust median/MAD with a steep-step
    # guard so coherent cliffs are retained) before per-cell processing.
    shifted = pts.copy()
    shifted[:, 2] = shifted[:, 2] - float(origin_z)
    finite = np.isfinite(shifted).all(axis=1)
    keep_out = detect_point_cloud_outliers(shifted, pixel, sigma=outlier_sigma,
                                           min_neighbors=4, min_floor_m=max(pixel * 0.05, 0.05))
    isolated_removed = int((finite & ~keep_out).sum())
    pts_clean = pts[finite & keep_out]
    cols = np.floor(pts_clean[:, 0] / pixel).astype(np.int64)
    rows = np.floor((pts_clean[:, 2] - float(origin_z)) / pixel).astype(np.int64)
    ok = ((cols >= 0) & (cols < width) & (rows >= 0) & (rows < height) &
          np.isfinite(pts_clean).all(axis=1))
    cols, rows, xyz = cols[ok], rows[ok], pts_clean[ok]
    flat = rows * width + cols
    order = np.argsort(flat, kind="stable")
    flat_s, xyz_s = flat[order], xyz[order]
    uniq, starts, counts = np.unique(flat_s, return_index=True, return_counts=True)
    removed = isolated_removed
    used = 0
    plane_fits = 0
    for u, s, c in zip(uniq, starts, counts):
        r, ci = divmod(int(u), width)
        cell_pts = xyz_s[s:s + c]
        y = cell_pts[:, 1]
        if c > 2:
            med = float(np.median(y))
            mad = float(np.median(np.abs(y - med)))
            scale = max(1.4826 * mad, 0.02)
            good = np.abs(y - med) <= outlier_sigma * scale
            if good.sum() == 0:
                good[np.argmin(np.abs(y - med))] = True
            removed += int((~good).sum())
            cell_pts = cell_pts[good]
            y = cell_pts[:, 1]
        if len(cell_pts) < min_points:
            continue
        used += 1
        value = float(np.median(y))
        resid = float(np.median(np.abs(y - value))) if len(y) > 1 else 0.0
        if fit_local_planes and len(cell_pts) >= 4:
            # fit elevation = c + a*(x-cx) + b*(z-cz) by least squares with
            # one Huber-style reweighting pass, evaluated at cell centre.
            cx = (ci + 0.5) * pixel
            cz = (r + 0.5) * pixel + float(origin_z)
            dx = cell_pts[:, 0] - cx
            dz = cell_pts[:, 2] - cz
            A = np.column_stack([np.ones(len(dx)), dx, dz])
            w = np.ones(len(dx))
            coef = None
            for _ in range(2):
                Aw = A * w[:, None]
                try:
                    coef, *_ = np.linalg.lstsq(Aw, y * w, rcond=None)
                except np.linalg.LinAlgError:
                    coef = None
                    break
                res = y - A @ coef
                scale = max(1.4826 * float(np.median(np.abs(res))), 0.02)
                w = np.minimum(1.0, (1.5 * scale) / np.maximum(np.abs(res), 1e-9))
            if coef is not None and np.all(np.isfinite(coef)):
                fitted = float(coef[0])
                # reject pathological extrapolations (implausible local slope)
                if abs(coef[1]) < 20.0 and abs(coef[2]) < 20.0:
                    resid = float(np.median(np.abs(y - A @ coef)))
                    value = fitted
                    plane_fits += 1
        data[r, ci] = value
        uncertainty[r, ci] = resid
        density_conf = min(len(cell_pts) / 4.0, 1.0)
        noise_conf = 1.0 / (1.0 + resid / max(pixel * 0.25, 0.05))
        confidence[r, ci] = float(np.clip(density_conf * (0.5 + 0.5 * noise_conf), 0.0, 1.0))
    ops = [
        f"explicit_axis_mapping: x=east, y=up(elevation), z=south (origin_z={origin_z})",
        f"neighbour-spike + per-cell robust outlier rejection: median/MAD threshold sigma={outlier_sigma}",
        "per-cell local plane fit (>=4 points, Huber reweighted, evaluated at cell centre)" if fit_local_planes else "per-cell median only",
        "no cross-cell smoothing or interpolation; nodata preserved",
    ]
    meta = {
        "source": "adaptive_point_cloud_grid", "epsg": int(epsg), "pixel_size_m": float(pixel),
        "operations": ops, "points_in_bounds": int(len(xyz)), "cells_populated": int(used),
        "outliers_removed": int(removed), "plane_fits": int(plane_fits),
        "min_points": int(min_points), "outlier_sigma": float(outlier_sigma),
        "uncertainty_definition": "within-cell robust residual (median absolute residual, metres)",
        "confidence_definition": "density (points/4) times residual quality; no claims of measurement accuracy",
    }
    hf = Heightfield(width, height, origin_e, origin_n, pixel, epsg, data, meta)
    diagnostics = {
        "operations": ops, "outliers_removed": int(removed), "cells_populated": int(used),
        "plane_fits": int(plane_fits), "uncertainty": uncertainty,
        "uncertainty_median_m": float(np.nanmedian(uncertainty)) if np.isfinite(uncertainty).any() else None,
        "confidence_mean": float(confidence[confidence > 0].mean()) if (confidence > 0).any() else 0.0,
    }
    return hf, confidence, diagnostics


def grid_lidar_semantics(
    cloud: PointCloud, origin_e: float, origin_n: float, width: int, height: int,
    pixel: float, epsg: int, *, adaptive: bool = True, min_points: int = 1,
    source_epsg: int | None = None,
) -> dict[str, Any]:
    """Build separate ground (DTM), above-ground and surface (DSM) fields.

    Source coordinates are converted with :func:`las_to_local_points` (explicit
    axis contract).  When ``source_epsg`` differs from ``epsg`` a pyproj-based
    reprojection is required; vertical datum conversion is never implicit.
    """
    src_epsg = source_epsg if source_epsg is not None else cloud.epsg
    if src_epsg is not None and int(src_epsg) != int(epsg):
        raise ValueError(
            f"source CRS EPSG:{src_epsg} differs from target EPSG:{epsg}; reproject explicitly "
            "(pyproj) and reconcile the vertical reference before gridding")
    grid_fn = adaptive_grid_points_to_heightfield if adaptive else grid_points_to_heightfield

    def build(sub: PointCloud):
        pts_local = las_to_local_points(sub, origin_e, origin_n)
        if adaptive:
            hf, conf, diag = grid_fn(pts_local, origin_e, origin_n, width, height, pixel, epsg,
                                     min_points=min_points)
        else:
            hf, conf = grid_fn(pts_local, origin_e, origin_n, width, height, pixel, epsg,
                               min_points=min_points)
            diag = {}
        hf.metadata.update({"semantic_source": sub.metadata.get("semantic_source", "unknown"),
                            "points_used": len(sub), "crs": sub.crs or f"EPSG:{epsg}",
                            "vertical_reference": sub.vertical_reference})
        return {"heightfield": hf, "confidence": conf, "diagnostics": diag, "points": len(sub)}

    ground = cloud.ground()
    above = cloud.above_ground()
    surface = cloud.surface()
    g_ground = build(ground)
    g_ground["heightfield"].metadata["semantic_source"] = "ground class 2 (bare-earth DTM candidate)"
    g_above = build(above)
    g_above["heightfield"].metadata["semantic_source"] = "above-ground classes (vegetation/buildings/bridges; not bare-earth)"
    g_surface = build(surface)
    g_surface["heightfield"].metadata["semantic_source"] = "all non-noise returns (DSM; mixes ground and above-ground)"
    return {
        "ground_dtm": g_ground, "above_ground": g_above, "surface_dsm": g_surface,
        "semantics": cloud.semantics_summary(),
        "coordinate_mapping": "LAS (easting, northing, elevation) -> local (x=easting-origin_e, y=elevation, z=origin_n-northing)",
        "epsg": int(epsg),
        "vertical_reference": cloud.vertical_reference,
        "note": "DTM and DSM are kept separate; no above-ground geometry is merged into bare-earth ground",
    }


# ---------------------------------------------------------------------------
# Tile merging / seam handling
# ---------------------------------------------------------------------------

def merge_heightfield_tiles(tiles: list[tuple[Heightfield, np.ndarray]], bounds: tuple[float, float, float, float],
                            pixel: float, epsg: int, *, feather_m: float = 0.0) -> tuple[Heightfield, np.ndarray, dict[str, Any]]:
    """Merge overlapping local tiles on a common global local grid.

    Each tile is (heightfield, confidence).  In overlap regions values are
    blended weighted by confidence (and optional linear distance-to-border
    feathering) so tiled processing has no hard seams.  Nodata is never
    interpolated across tiles.
    """
    e0, n0, e1, n1 = bounds
    width = int(round((e1 - e0) / pixel))
    height = int(round((n1 - n0) / pixel))
    if width <= 0 or height <= 0:
        raise ValueError("invalid merge bounds/pixel")
    acc = np.zeros((height, width), dtype=np.float64)
    wsum = np.zeros((height, width), dtype=np.float64)
    for hf, conf in tiles:
        # tile local x spans [0, extent_x]; local z [0, extent_z] south from
        # its north edge.  Global south z = origin_n - N; tile north edge N_t
        # -> global z_t = origin_n - N_t.
        tx_off = hf.origin_e - e0
        tz_off = n1 - hf.origin_n
        # sample tile onto global cells; local sampling at global cell centre
        xs = e0 + (np.arange(width) + 0.5) * pixel
        zs = n0 + (np.arange(height) + 0.5) * pixel  # south coordinate? use global south z for interpolation
        # Convert to tile local coordinates using global origin_n
        # local x_t = x_global_local - tx_off; local z_t = z_global_local - tz_off
        gx, gz = np.meshgrid(np.arange(width), np.arange(height))
        lx = (gx + 0.5) * pixel - tx_off
        lz = (gz + 0.5) * pixel - tz_off
        inside = (lx >= 0) & (lx <= hf.extent_x) & (lz >= 0) & (lz <= hf.extent_z)
        if not inside.any():
            continue
        vals = hf.sample(lx[inside], lz[inside])
        # confidence at nearest cells
        ci = np.clip((lx[inside] / pixel).astype(int), 0, hf.width - 1)
        ri = np.clip((lz[inside] / pixel).astype(int), 0, hf.height - 1)
        w = np.asarray(conf, dtype=np.float64)[ri, ci]
        w = np.where(np.isfinite(vals) & (w > 0), w, 0.0)
        if feather_m > 0:
            dx = np.minimum(lx[inside], hf.extent_x - lx[inside])
            dz = np.minimum(lz[inside], hf.extent_z - lz[inside])
            edge = np.minimum(dx, dz)
            w *= np.clip(edge / feather_m, 0.05, 1.0)
        idx = np.flatnonzero(inside.ravel())
        wsum.ravel()[idx] += w
        acc.ravel()[idx] += np.where(w > 0, vals, 0.0) * w
    out = np.full((height, width), np.nan, dtype=np.float32)
    good = wsum > 1e-9
    out[good] = (acc[good] / wsum[good]).astype(np.float32)
    confidence = np.clip(wsum / np.maximum(wsum.max(), 1e-9), 0.0, 1.0).astype(np.float32)
    hf = Heightfield(width, height, e0, n1, pixel, epsg, out, {
        "source": "merged_point_cloud_tiles",
        "operations": ["confidence-weighted tile merge" + (f" with {feather_m} m feathering" if feather_m > 0 else "")],
        "tile_count": len(tiles), "seam_note": "overlap cells blended by confidence; nodata preserved",
    })
    # seam diagnostics: compare adjacent columns in each overlap? report
    # their gradient statistics vs interior to document continuity.
    gx_, gz_ = np.gradient(np.where(good, out, np.nan))
    seam_cols = []
    diag = {"tiles": len(tiles), "overlap_cells": int(((wsum > 0) & (wsum < wsum.max())).sum()) if wsum.size else 0,
            "nodata_cells": int((~good).sum()),
            "mean_abs_gradient_x": float(np.nanmean(np.abs(gx_))) if np.isfinite(gx_).any() else 0.0}
    return hf, confidence, diag


# ---------------------------------------------------------------------------
# LAS writer (formats 0--3 and 6--8, plus wave formats with empty wave fields)
# ---------------------------------------------------------------------------

def write_las(path: str | Path, cloud: PointCloud, scale: float = 0.001,
              *, point_format: int = 0, version: str = "1.2",
              crs_wkt: str | None = None, crs_epsg: int | None = None,
              vertical_reference: str | None = None) -> Path:
    """Write a LAS file.

    Default is the legacy LAS 1.2 point-format-0 file for backwards
    compatibility.  ``point_format=8, version="1.4"`` writes LAS 1.4 extended
    format 8 (GPS time, RGB, NIR) with optional WKT CRS VLR.
    """
    p = Path(path)
    if point_format not in _POINT_DTYPE:
        raise ValueError(f"unsupported point format {point_format}")
    if point_format >= 6:
        version = "1.4"
    n = len(cloud)
    if n >= 2 ** 32 and point_format < 6:
        raise ValueError("too many points for legacy LAS point format")
    xyz = cloud.xyz.astype(np.float64)
    mins = xyz.min(axis=0) if n else np.zeros(3)
    maxs = xyz.max(axis=0) if n else np.zeros(3)
    offset = np.floor(mins)
    ix = np.round((xyz[:, 0] - offset[0]) / scale).astype(np.int64)
    iy = np.round((xyz[:, 1] - offset[1]) / scale).astype(np.int64)
    iz = np.round((xyz[:, 2] - offset[2]) / scale).astype(np.int64)
    fmt = point_format
    dtype = _POINT_DTYPE[fmt]
    rec = np.zeros(n, dtype=dtype)
    rec["X"], rec["Y"], rec["Z"] = ix, iy, iz
    rec["intensity"] = cloud.intensity[:n]
    rec["point_source_id"] = (cloud.point_source_id[:n] if cloud.point_source_id is not None else 0)
    rec["user_data"] = (cloud.user_data[:n] if cloud.user_data is not None else 0)
    crs_text = crs_wkt
    if crs_text is None and crs_epsg is not None:
        crs_text = f'PROJCS["EPSG:{int(crs_epsg)}",AUTHORITY["EPSG","{int(crs_epsg)}"]]'
    vlr_bytes = b""
    vlr_count = 0
    if crs_text is not None:
        payload = crs_text.encode("utf-8") + b"\0"
        # LAS 1.4 WKT VLR must be 54 + payload bytes; WKT record 2112
        desc = b"OGC WKT Coordinate System"
        vlr_bytes = struct.pack("<H16sHH32s", 0, b"LASF_Projection", 2112, len(payload),
                                desc[:32].ljust(32, b"\0")) + payload
        vlr_count = 1
    if fmt < 6:
        flags = ((cloud.number_of_returns[:n].astype(np.uint8) & 7) << 3) | (cloud.return_number[:n].astype(np.uint8) & 7)
        rec["flags"] = flags
        cls = cloud.classification[:n].astype(np.uint8)
        cflags = 0 if cloud.classification_flags is None else (cloud.classification_flags[:n].astype(np.uint8) & 7) << 5
        rec["classification"] = (cls & 0x1F) | cflags
        rec["scan_angle"] = np.clip(
            cloud.scan_angle[:n] if cloud.scan_angle is not None else np.zeros(n, dtype=np.int16),
            -90, 90).astype(np.int8)
    else:
        rec["return_flags"] = ((cloud.number_of_returns[:n].astype(np.uint8) & 0x0F) << 4) | (cloud.return_number[:n].astype(np.uint8) & 0x0F)
        cflags = 0 if cloud.classification_flags is None else (cloud.classification_flags[:n].astype(np.uint8) & 0x0F)
        scanner = 0 if cloud.scanner_channel is None else (cloud.scanner_channel[:n].astype(np.uint8) & 0x03)
        rec["flags"] = cflags | (scanner << 4)
        rec["classification"] = cloud.classification[:n].astype(np.uint8)
        rec["scan_angle"] = (cloud.scan_angle[:n] if cloud.scan_angle is not None
                             else np.zeros(n, dtype=np.int16)).astype(np.int16)
    if "gps_time" in dtype.names:
        rec["gps_time"] = cloud.gps_time[:n] if cloud.gps_time is not None else 0.0
    if "red" in dtype.names:
        rgb = cloud.rgb
        if rgb is None:
            rgb = np.zeros((n, 3), dtype=np.uint16)
        rec["red"], rec["green"], rec["blue"] = rgb[:n, 0], rgb[:n, 1], rgb[:n, 2]
    if "nir" in dtype.names:
        rec["nir"] = cloud.nir[:n] if cloud.nir is not None else 0
    major, minor = (1, 2)
    if "." in version:
        major, minor = (int(version.split(".")[0]), int(version.split(".")[1]))
    header_size = 375 if (major, minor) >= (1, 4) else 227
    header = bytearray(header_size)
    header[0:4] = b"LASF"
    header[24], header[25] = major, minor
    # system identifier / generating software (fixed fields)
    header[26:58] = b"neural-sdf".ljust(32, b"\0")
    header[58:90] = b"neural-sdf writer".ljust(32, b"\0")
    struct.pack_into("<H", header, 94, header_size)
    point_offset = header_size + len(vlr_bytes)
    struct.pack_into("<I", header, 96, point_offset)
    struct.pack_into("<I", header, 100, vlr_count)
    raw_fmt_byte = int(fmt) | (0x80 if p.suffix.lower() == ".laz" else 0)
    header[104] = raw_fmt_byte
    struct.pack_into("<H", header, 105, dtype.itemsize)
    struct.pack_into("<I", header, 107, n if fmt < 6 else 0)
    struct.pack_into("<ddd", header, 131, scale, scale, scale)
    struct.pack_into("<ddd", header, 155, offset[0], offset[1], offset[2])
    struct.pack_into("<dddddd", header, 179, maxs[0], mins[0], maxs[1], mins[1], maxs[2], mins[2])
    if header_size >= 375:
        flags_global = 0x10 if (vlr_count and crs_text) else 0
        struct.pack_into("<H", header, 6, flags_global)
        struct.pack_into("<Q", header, 247, n)
    if p.suffix.lower() == ".laz":
        raise ValueError("write_las writes uncompressed LAS only; use laspy/lazrs for LAZ output")
    with p.open("wb") as f:
        f.write(header)
        f.write(vlr_bytes)
        f.write(rec.tobytes())
    return p
