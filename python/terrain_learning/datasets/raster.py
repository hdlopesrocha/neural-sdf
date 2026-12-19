"""Georeferenced heightfields: TSLH format, GDAL reprojection/cropping,
bilinear sampling, slope-scaled approximate SDF and sea/nodata masks.

Local metric frame (same as src/data/Heightfield.hpp):
    x = E - origin_e   (metres east, 0 at west edge)
    z = origin_n - N   (metres south, 0 at north edge)
    y = elevation      (metres above the source vertical reference)
Cell (i, j) centre is at x = (i + 0.5) * pixel, z = (j + 0.5) * pixel, and
row 0 is the north edge.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

TSLH_MAGIC = b"TSLH"
TSLH_VERSION = 1
RASTER_PROCESSING_ALGORITHM_VERSION = 2
SDF_GROUND_TRUTH_ALGORITHM_VERSION = 2
TSLH_HEADER = struct.Struct("<4sIIIdddifffII")  # 64 bytes


def _sha256_bytes(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


@dataclass
class Heightfield:
    width: int
    height: int
    origin_e: float
    origin_n: float
    pixel_size: float
    epsg: int
    data: np.ndarray  # (height, width) float32, NaN = invalid
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.data = np.asarray(self.data, dtype=np.float32)
        if self.data.shape != (self.height, self.width):
            raise ValueError(f"heightfield data shape {self.data.shape} != {(self.height, self.width)}")
        self.pixel_size = float(self.pixel_size)

    # ---- geometry --------------------------------------------------------
    @property
    def extent_x(self) -> float:
        return self.width * self.pixel_size

    @property
    def extent_z(self) -> float:
        return self.height * self.pixel_size

    @property
    def bounds_utm(self) -> tuple[float, float, float, float]:
        """(E_min, N_min, E_max, N_max)."""
        return (self.origin_e, self.origin_n - self.extent_z,
                self.origin_e + self.extent_x, self.origin_n)

    @property
    def valid_mask(self) -> np.ndarray:
        return np.isfinite(self.data)

    def local_to_utm(self, x, z):
        return np.asarray(x) + self.origin_e, self.origin_n - np.asarray(z)

    def utm_to_local(self, e, n):
        return np.asarray(e) - self.origin_e, self.origin_n - np.asarray(n)

    def stats(self) -> dict[str, Any]:
        valid = self.valid_mask
        vals = self.data[valid]
        if vals.size == 0:
            return {"valid_count": 0, "valid_fraction": 0.0}
        return {
            "width": self.width,
            "height": self.height,
            "pixel_size_m": self.pixel_size,
            "epsg": self.epsg,
            "bounds_utm": list(self.bounds_utm),
            "valid_count": int(vals.size),
            "valid_fraction": float(vals.size / self.data.size),
            "min_m": float(vals.min()),
            "max_m": float(vals.max()),
            "mean_m": float(vals.mean()),
            "std_m": float(vals.std()),
            "p01_m": float(np.percentile(vals, 1)),
            "p50_m": float(np.percentile(vals, 50)),
            "p99_m": float(np.percentile(vals, 99)),
        }

    # ---- sampling --------------------------------------------------------
    def _cell_coords(self, x, z):
        x = np.asarray(x, dtype=np.float64)
        z = np.asarray(z, dtype=np.float64)
        u = x / self.pixel_size - 0.5
        v = z / self.pixel_size - 0.5
        u = np.clip(u, 0.0, self.width - 1.0)
        v = np.clip(v, 0.0, self.height - 1.0)
        return u, v

    def sample(self, x, z):
        """Bilinear height sample; NaN where the contributing cell has no data."""
        u, v = self._cell_coords(x, z)
        i0 = np.floor(u).astype(np.int64)
        j0 = np.floor(v).astype(np.int64)
        i1 = np.minimum(i0 + 1, self.width - 1)
        j1 = np.minimum(j0 + 1, self.height - 1)
        fx = u - i0
        fz = v - j0
        d = self.data.astype(np.float64)
        h00 = d[j0, i0]
        h10 = d[j0, i1]
        h01 = d[j1, i0]
        h11 = d[j1, i1]
        w = np.stack([(1 - fx) * (1 - fz), fx * (1 - fz), (1 - fx) * fz, fx * fz], axis=-1)
        h = np.stack([h00, h10, h01, h11], axis=-1)
        ok = np.isfinite(h)
        wsum = np.where(ok, w, 0.0).sum(axis=-1)
        hsum = np.where(ok, w * h, 0.0).sum(axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.where(wsum > 1e-8, hsum / np.maximum(wsum, 1e-300), np.nan)
        return out

    def sample_with_gradient(self, x, z):
        """Returns (h, dh/dx, dh/dz) with finite differences on the grid."""
        x = np.asarray(x, dtype=np.float64)
        z = np.asarray(z, dtype=np.float64)
        h = self.sample(x, z)
        eps = self.pixel_size * 1e-3
        hx = (self.sample(x + eps, z) - self.sample(x - eps, z)) / (2 * eps)
        hz = (self.sample(x, z + eps) - self.sample(x, z - eps)) / (2 * eps)
        return h, hx, hz

    def approx_sdf(self, points: np.ndarray) -> np.ndarray:
        """Slope-scaled approximate signed distance (y - h) / sqrt(1 + |grad h|^2).

        Negative below the terrain surface, zero on it, positive above.
        NaN where the heightfield is invalid.
        """
        pts = np.asarray(points, dtype=np.float64)
        h, gx, gz = self.sample_with_gradient(pts[:, 0], pts[:, 2])
        return (pts[:, 1] - h) / np.sqrt(1.0 + gx * gx + gz * gz)

    def vertical_residual(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64)
        return pts[:, 1] - self.sample(pts[:, 0], pts[:, 2])

    def sea_mask(self, sea_level: float = 0.0) -> np.ndarray:
        return self.valid_mask & (self.data <= sea_level + 1e-6)

    # ---- cropping / resampling ------------------------------------------
    def crop_local(self, x0: float, z0: float, x1: float, z1: float,
                   out_width: int | None = None, out_height: int | None = None) -> "Heightfield":
        """Extract a local metric box, resampling bilinearly if requested."""
        if x1 <= x0 or z1 <= z0:
            raise ValueError("invalid crop box")
        w = out_width or int(round((x1 - x0) / self.pixel_size))
        h = out_height or int(round((z1 - z0) / self.pixel_size))
        xs = x0 + (np.arange(w) + 0.5) * ((x1 - x0) / w)
        zs = z0 + (np.arange(h) + 0.5) * ((z1 - z0) / h)
        gx, gz = np.meshgrid(xs, zs)
        data = self.sample(gx, gz).astype(np.float32)
        e0, n0 = self.local_to_utm(x0, z0)
        return Heightfield(
            width=w, height=h, origin_e=float(e0), origin_n=float(n0),
            pixel_size=(x1 - x0) / w if abs((x1 - x0) / w - (z1 - z0) / h) < 1e-9 else float((x1 - x0) / w),
            epsg=self.epsg, data=data,
            metadata={"crop_local_box_m": [x0, z0, x1, z1], "source": self.metadata.get("source")},
        )

    # ---- persistence -----------------------------------------------------
    def to_bytes(self) -> bytes:
        valid = self.data[np.isfinite(self.data)]
        header = TSLH_HEADER.pack(
            TSLH_MAGIC, TSLH_VERSION, self.width, self.height,
            float(self.origin_e), float(self.origin_n), float(self.pixel_size), int(self.epsg),
            float("nan"), float(valid.min()) if valid.size else 0.0,
            float(valid.max()) if valid.size else 0.0, int(valid.size), 0,
        )
        payload = self.data.astype("<f4", copy=False).tobytes()
        body = header + payload
        return body + _sha256_bytes(body)

    def save(self, path: str | os.PathLike[str], sidecar: dict[str, Any] | None = None) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.to_bytes())
        meta = dict(self.metadata)
        if sidecar:
            meta.update(sidecar)
        meta.update({
            "format": "TSLH", "version": TSLH_VERSION, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "stats": self.stats(),
            "processing_algorithm_version": meta.get("processing_algorithm_version", RASTER_PROCESSING_ALGORITHM_VERSION),
            "sdf_ground_truth_algorithm_version": meta.get("sdf_ground_truth_algorithm_version", SDF_GROUND_TRUTH_ALGORITHM_VERSION),
        })
        side = p.with_suffix(p.suffix + ".json")
        side.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return p

    @classmethod
    def from_bytes(cls, raw: bytes) -> "Heightfield":
        if len(raw) < TSLH_HEADER.size + 32:
            raise ValueError("TSLH file too small")
        if raw[:4] != TSLH_MAGIC:
            raise ValueError("bad TSLH magic")
        body, digest = raw[:-32], raw[-32:]
        if _sha256_bytes(body) != digest:
            raise ValueError("TSLH checksum mismatch")
        magic, version, w, h, oe, on, px, epsg, nodata, mn, mx, valid, _res = TSLH_HEADER.unpack_from(body, 0)
        if version != TSLH_VERSION:
            raise ValueError(f"unsupported TSLH version {version}")
        n = w * h
        if len(body) != TSLH_HEADER.size + n * 4:
            raise ValueError("TSLH payload size mismatch")
        data = np.frombuffer(body, dtype="<f4", count=n, offset=TSLH_HEADER.size).reshape(h, w).astype(np.float32).copy()
        if nodata == nodata:  # not NaN
            data[data == np.float32(nodata)] = np.nan
        return cls(w, h, oe, on, px, epsg, data)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "Heightfield":
        p = Path(path)
        hf = cls.from_bytes(p.read_bytes())
        side = p.with_suffix(p.suffix + ".json")
        if side.exists():
            hf.metadata = json.loads(side.read_text(encoding="utf-8"))
        return hf


# ---------------------------------------------------------------------------
# GDAL command-line wrapper
# ---------------------------------------------------------------------------

def gdal_available() -> bool:
    return shutil.which("gdalwarp") is not None and shutil.which("gdal_translate") is not None


def _run(cmd: Sequence[str]) -> str:
    proc = subprocess.run(list(cmd), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr[-2000:]}")
    return proc.stdout + proc.stderr


def read_envi(path: Path, width: int, height: int) -> np.ndarray:
    """Read a single-band float32 BSQ ENVI raw file produced by gdal_translate."""
    hdr = path.with_suffix(".hdr")
    if not hdr.exists():
        hdr = Path(str(path) + ".hdr")
    text = hdr.read_text(encoding="utf-8", errors="replace").lower()
    if "data type = 4" not in text:
        # fall back to header parsing via gdalinfo-less path: assume float32
        pass
    if "interleave = bsq" not in text and "interleave = bil" not in text and "interleave = bip" not in text:
        pass
    raw = path.read_bytes()
    if len(raw) < width * height * 4:
        raise ValueError(f"ENVI raw file too small: {len(raw)} < {width * height * 4}")
    return np.frombuffer(raw, dtype="<f4", count=width * height).reshape(height, width).astype(np.float32).copy()


def warp_to_heightfield(
    sources: Sequence[str | os.PathLike[str]],
    epsg: int,
    bounds: tuple[float, float, float, float],
    pixel_size: float,
    *,
    resampling: str = "bilinear",
    src_nodata: float = -9999.0,
    dst_nodata: float = -9999.0,
    source_id: str | None = None,
    metadata: dict[str, Any] | None = None,
    raw_source_paths: Sequence[str] | None = None,
) -> Heightfield:
    """Reproject/crop one or more rasters into a local UTM TSLH heightfield.

    bounds = (E_min, N_min, E_max, N_max) in the target CRS (metres).
    Uses GDAL's command-line tools (gdalbuildvrt/gdalwarp/gdal_translate) so
    the research pipeline needs no GDAL Python bindings.
    """
    if not gdal_available():
        raise RuntimeError("gdalwarp/gdal_translate not found: GDAL command-line tools are required")
    if len(sources) == 0:
        raise ValueError("no sources")
    e0, n0, e1, n1 = bounds
    width = int(round((e1 - e0) / pixel_size))
    height = int(round((n1 - n0) / pixel_size))
    if width <= 0 or height <= 0:
        raise ValueError("invalid bounds/pixel size")
    # Snap bounds so that width*pixel matches exactly.
    e1 = e0 + width * pixel_size
    n0 = n1 - height * pixel_size
    recorded_cmds: list[list[str]] = []
    with tempfile.TemporaryDirectory(prefix="tsl_warp_") as tmp:
        tmpd = Path(tmp)
        src_list: list[str] = []
        for s in sources:
            s = str(s)
            if "vsizip" in s or Path(s).exists():
                src_list.append(s)
            else:
                raise FileNotFoundError(s)
        if len(src_list) == 1:
            input_path = src_list[0]
        else:
            vrt = tmpd / "mosaic.vrt"
            cmd = ["gdalbuildvrt", "-q", "-overwrite", str(vrt), *src_list]
            recorded_cmds.append(cmd)
            _run(cmd)
            input_path = str(vrt)
        gtiff = tmpd / "warp.tif"
        cmd = [
            "gdalwarp", "-q", "-overwrite",
            "-t_srs", f"EPSG:{epsg}",
            "-te", f"{e0:.6f}", f"{n0:.6f}", f"{e1:.6f}", f"{n1:.6f}",
            "-tr", f"{pixel_size:.6f}", f"{pixel_size:.6f}",
            "-r", resampling,
            "-dstnodata", str(dst_nodata),
            "-of", "GTiff", input_path, str(gtiff),
        ]
        if src_nodata == src_nodata:
            cmd[4:4] = []  # keep default source nodata handling; explicit per-file nodata is in the raster
        recorded_cmds.append(cmd)
        _run(cmd)
        envi = tmpd / "warp.bin"
        cmd = ["gdal_translate", "-q", "-of", "ENVI", "-ot", "Float32", str(gtiff), str(envi)]
        recorded_cmds.append(cmd)
        _run(cmd)
        arr = read_envi(envi, width, height)
    arr[arr == np.float32(dst_nodata)] = np.nan
    arr[~np.isfinite(arr)] = np.nan
    meta = {
        "source_id": source_id,
        "source_crs": "EPSG:4326" if source_id and "madeira" in source_id else "source-declared",
        "target_epsg": epsg,
        "target_bounds_utm": [e0, n0, e1, n1],
        "pixel_size_m": pixel_size,
        "resampling": resampling,
        "sources": [str(s) for s in (raw_source_paths or sources)],
        "gdal_commands": [list(c) for c in recorded_cmds],
        "processing": "gdalbuildvrt -> gdalwarp (-t_srs, -te, -tr, -r) -> gdal_translate ENVI -> TSLH",
        "processing_algorithm_version": RASTER_PROCESSING_ALGORITHM_VERSION,
        "sdf_ground_truth_algorithm_version": SDF_GROUND_TRUTH_ALGORITHM_VERSION,
    }
    if metadata:
        meta.update(metadata)
    return Heightfield(width, height, float(e0), float(n1), float(pixel_size), int(epsg), arr, meta)
