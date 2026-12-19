"""Portuguese DGT mainland LiDAR dataset integration.

Verified from the official DGT page
https://www.dgterritorio.gov.pt/descarregamento-de-dados-lidar-de-portugal-continental
(accessed 2026-12-19, page updated 23/06/2026):

* survey covers mainland Portugal only (Madeira and the Azores are separate
  autonomous regions and are NOT assumed included);
* products: classified LAZ point clouds (average density ~10 points/m^2),
  MDT (bare-earth DTM) and MDS (surface DSM) GeoTIFF rasters at 0.5 m and 2 m;
* open data policy without use restrictions (attribution recorded);
* downloads are limited to about 200 km^2 per access; data for ~90% of the
  territory are available while the north-west is still in production;
* download portal: https://cdd.dgterritorio.pt/ (could not be resolved from
  this build environment, so acquisition dates, exact CRS/vertical reference
  per tile and checksums must be read from the downloaded product metadata;
  no real DGT product was downloaded here).

The module implements an explicit, user-driven import workflow: validate the
request (geographic bounds, source products, resolution and maximum download
size), intersect a product tile catalogue, enforce the download cap, download
selected tiles in chunks with checksums when explicitly executed, and register
provenance.  Nothing is downloaded at import/startup time.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import shutil
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..config import ProjectPaths, file_sha256, write_json
from .pointcloud import PointCloud, las_to_local_points, read_las
from .raster import Heightfield, warp_to_heightfield
from .registry import combined_checksum, get_entry, load_registry, save_registry

DGT_SOURCE_URL = "https://www.dgterritorio.gov.pt/descarregamento-de-dados-lidar-de-portugal-continental"
DGT_DOWNLOAD_PORTAL = "https://cdd.dgterritorio.pt/"
DGT_VERIFIED_ON = "2026-12-19"
DGT_PAGE_UPDATED = "2026-06-23"
DGT_PRODUCTS = {
    "LAZ": {"formal_names": ["nuvem de pontos classificada"], "format": "LAZ (LAS 1.4 compressed point cloud)",
            "resolution_m": None, "density_points_per_m2": 10.0,
            "classification": "classified ASPRS LiDAR classes (ground 2, vegetation 3-5, building 6, water 9, ...)"},
    "MDT": {"formal_names": ["Modelo Digital do Terreno"], "format": "GeoTIFF",
            "resolution_m": [0.5, 2.0], "classification": "bare-earth terrain DTM (ground)"},
    "MDS": {"formal_names": ["Modelo Digital de Superficie"], "format": "GeoTIFF",
            "resolution_m": [0.5, 2.0], "classification": "surface DSM (includes vegetation/buildings/infrastructure)"},
}
DGT_MAX_BLOCK_AREA_KM2 = 200.0


@dataclass
class DgtImportRequest:
    bounds_wgs84: tuple[float, float, float, float] | None = None  # (lon_min, lat_min, lon_max, lat_max)
    bounds_utm: tuple[float, float, float, float] | None = None    # (E_min, N_min, E_max, N_max) in request epsg
    products: tuple[str, ...] = ("MDT",)
    resolution_m: float | None = 2.0
    max_download_bytes: int = 250 * 1024 * 1024
    max_area_km2: float = DGT_MAX_BLOCK_AREA_KM2
    epsg: int | None = None          # explicit CRS of bounds_utm; read from products if None
    vertical_reference: str | None = None
    destination: str | None = None
    allow_overwrite: bool = False

    def validate(self) -> dict[str, Any]:
        prods = tuple(str(p).upper() for p in self.products)
        if not prods:
            raise ValueError("at least one DGT product must be requested")
        bad = [p for p in prods if p not in DGT_PRODUCTS]
        if bad:
            raise ValueError(f"unknown DGT product(s): {bad}; valid: {sorted(DGT_PRODUCTS)}")
        if self.bounds_wgs84 is None and self.bounds_utm is None:
            raise ValueError("explicit geographic bounds are required (bounds_wgs84 or bounds_utm)")
        if self.max_download_bytes is None or int(self.max_download_bytes) <= 0:
            raise ValueError("max_download_bytes must be positive and explicit")
        if self.max_area_km2 <= 0:
            raise ValueError("max_area_km2 must be positive")
        if self.max_area_km2 > DGT_MAX_BLOCK_AREA_KM2 + 1e-9:
            raise ValueError(f"max_area_km2 cannot exceed the verified DGT access limit ~{DGT_MAX_BLOCK_AREA_KM2} km^2")
        area_km2 = None
        if self.bounds_wgs84 is not None:
            lon0, lat0, lon1, lat1 = (float(v) for v in self.bounds_wgs84)
            if lon1 <= lon0 or lat1 <= lat0:
                raise ValueError("bounds_wgs84 must be (lon_min, lat_min, lon_max, lat_max) with min < max")
            if not (-90 <= lat0 < lat1 <= 90) or not (-180 <= lon0 < lon1 <= 180):
                raise ValueError("bounds_wgs84 out of range")
            # restrict to mainland Portugal approximate validation window only as a warning-like note? Don't reject foreign
            latm = math.radians(0.5 * (lat0 + lat1))
            area_km2 = (111.320 * math.cos(latm) * (lon1 - lon0)) * (110.574 * (lat1 - lat0))
        elif self.bounds_utm is not None:
            e0, n0, e1, n1 = (float(v) for v in self.bounds_utm)
            if e1 <= e0 or n1 <= n0:
                raise ValueError("bounds_utm must be (E_min, N_min, E_max, N_max) with min < max")
            area_km2 = (e1 - e0) * (n1 - n0) / 1e6
        if area_km2 is not None and area_km2 > self.max_area_km2 + 1e-9:
            raise ValueError(f"requested area {area_km2:.2f} km^2 exceeds max_area_km2={self.max_area_km2:.2f} km^2 "
                             "(DGT portal caps single-access blocks at about 200 km^2); split into tiles")
        needs_res = any(p in ("MDT", "MDS") for p in prods)
        if needs_res:
            if self.resolution_m is None:
                raise ValueError("raster products MDT/MDS require an explicit resolution (0.5 or 2.0 m)")
            if float(self.resolution_m) not in (0.5, 2.0):
                raise ValueError("DGT raster resolutions are 0.5 m or 2.0 m; point cloud LAZ has no raster resolution")
        return {"products": list(prods), "area_km2_estimate": area_km2,
                "resolution_m": None if self.resolution_m is None else float(self.resolution_m),
                "max_download_bytes": int(self.max_download_bytes)}


def dgt_registry_entry() -> dict[str, Any]:
    """Catalogue entry (catalogued, not downloaded) for the DGT mainland LiDAR survey."""
    return {
        "id": "dgt_lidar_mainland",
        "name": "DGT LiDAR Portugal Continental (classified LAZ, MDT, MDS)",
        "source_url": DGT_SOURCE_URL,
        "publisher": "Direcao-Geral do Territorio (DGT), Portugal",
        "licence": "Open data, without any restriction on use (official DGT page); attribution to DGT recorded",
        "attribution": "Direcao-Geral do Territorio (DGT) - LiDAR Portugal Continental",
        "download_date": None,
        "acquisition_date": f"not verified (download portal {DGT_DOWNLOAD_PORTAL} unreachable from build environment; page updated {DGT_PAGE_UPDATED})",
        "bounds_wgs84": {"lat_min": 36.9, "lat_max": 42.2, "lon_min": -9.6, "lon_max": -6.1},
        "crs": "not verified online; extract per tile from LAZ/GeoTIFF metadata on import (DGT mainland is projected ETRS89; explicit EPSG required for processing)",
        "vertical_reference": "not verified online; read from product metadata on import (vertical datum conversion is never implicit)",
        "resolution_m": 0.5,
        "vertical_precision_m": None,
        "format": "LAZ classified point clouds (~10 points/m^2); MDT and MDS GeoTIFF at 50 cm and 2 m",
        "classification": "bare-earth MDT (DTM), surface MDS (DSM) and classified LAZ (ground 2, vegetation, buildings, water, noise, bridges)",
        "data_type": "lidar",
        "limitations": [
            "continental Portugal only; Madeira and the Azores are not assumed included",
            "official page states ~90% of mainland available with the north-west still in production (page updated 23/06/2026)",
            "downloads capped at about 200 km^2 per access; larger areas must be tiled",
            "download portal cdd.dgterritorio.pt could not be resolved from this environment; no real DGT data imported here",
            "acquisition dates, per-tile CRS/vertical reference and checksums must be verified from downloaded metadata",
            "raw DGT MDT/MDS are not bundled with the repository",
        ],
        "checksum_sha256": "",
        "files": [],
        "local_path": "datasets/cache/raw/dgt_lidar_mainland",
        "processing_status": "catalogued",
        "notes": (f"Verified official page content accessed {DGT_VERIFIED_ON}: LAZ ~10 pts/m^2, MDT/MDS 0.5 m and 2 m GeoTIFF, "
                  "open data without use restriction, ~200 km^2 per access, mainland coverage, portal cdd.dgterritorio.pt. "
                  "Use datasets/dgt_lidar.py explicit import workflow; no automatic download."),
    }


# ---------------------------------------------------------------------------
# Tile catalogue and planning
# ---------------------------------------------------------------------------

def load_tile_catalog(source: str | Path | dict | list) -> list[dict[str, Any]]:
    """Load a DGT tile catalogue (JSON file, path, dict or list).

    Each tile:
      {"id": "tile", "bounds_wgs84": [lon_min, lat_min, lon_max, lat_max],
       "products": {"LAZ": {"url": "...", "size_bytes": 123, "sha256": "..."},
                    "MDT": {"0.5": {...}, "2.0": {...}}, ...}}
    """
    if isinstance(source, (str, Path)):
        p = Path(source)
        if p.exists():
            obj = json.loads(p.read_text(encoding="utf-8"))
        else:
            raise FileNotFoundError(f"tile catalogue not found: {p}")
    else:
        obj = source
    if isinstance(obj, dict):
        tiles = obj.get("tiles", obj.get("results", []))
    else:
        tiles = obj
    if not isinstance(tiles, list):
        raise ValueError("tile catalogue must contain a list of tiles")
    out = []
    for i, t in enumerate(tiles):
        if not isinstance(t, dict):
            raise ValueError(f"tile #{i} is not an object")
        b = t.get("bounds_wgs84")
        if not (isinstance(b, (list, tuple)) and len(b) == 4):
            raise ValueError(f"tile #{i} missing bounds_wgs84 [lon_min, lat_min, lon_max, lat_max]")
        out.append({"id": str(t.get("id", f"tile_{i}")), "bounds_wgs84": [float(v) for v in b],
                    "products": dict(t.get("products", {})), "metadata": dict(t.get("metadata", {})),
                    "name": t.get("name")})
    return out


def scan_local_tile_directory(directory: str | Path, *, epsg: int | None = None,
                              bounds_utm: tuple[float, float, float, float] | None = None,
                              catalogue: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Build a local tile catalogue from files matching DGT product naming.

    File names are matched for product codes LAZ/MDT/MDS and optional
    resolution tokens (0.5/2m).  Bounds must be supplied externally (from a
    manifest/catalogue) because raster/LAZ file headers are not opened here.
    """
    d = Path(directory)
    if not d.exists():
        raise FileNotFoundError(f"local DGT directory not found: {d}")
    cat = list(catalogue or [])
    for f in sorted(d.iterdir()):
        if not f.is_file():
            continue
        name = f.name.lower()
        if name.endswith((".part", ".json", ".tmp")):
            continue
        product = None
        if name.endswith(".laz") or name.endswith(".las"):
            product = "LAZ"
        elif name.endswith((".tif", ".tiff")):
            if "mdt" in name or "_dtm" in name:
                product = "MDT"
            elif "mds" in name or "_dsm" in name:
                product = "MDS"
        if product is None:
            continue
        res = None
        for token in ("0.5", "0p5", "50cm", "2m", "2.0", "2"):
            if token in name.replace("_", " ").replace("-", " "):
                if token in ("0.5", "0p5", "50cm"):
                    res = 0.5
                elif token in ("2m", "2.0", "2"):
                    res = 2.0
                if res is not None:
                    break
        entry = {"path": str(f), "name": f.name, "size_bytes": f.stat().st_size,
                 "sha256": file_sha256(f)}
        tile = {"id": f.stem, "bounds_wgs84": [0.0, 0.0, 0.0, 0.0],
                "products": {product: ({str(res): entry} if res is not None else entry)},
                "metadata": {"local_scan": True, "epsg": epsg}}
        cat.append(tile)
    return cat


def _tile_intersects(bounds: list[float], req: tuple[float, float, float, float]) -> bool:
    lon0, lat0, lon1, lat1 = req
    return not (bounds[2] < lon0 or bounds[0] > lon1 or bounds[3] < lat0 or bounds[1] > lat1)


def plan_dgt_import(request: DgtImportRequest, catalog: list[dict[str, Any]]) -> dict[str, Any]:
    """Plan a partial, tiled import without touching the network.

    Returns the selected files with their tile/product/resolution, total
    estimated bytes, attribution/licence and any missing product warnings.
    Raises ValueError if no file matches or the maximum download size would
    be exceeded.
    """
    meta = request.validate()
    tiles = load_tile_catalog(catalog)
    prods = meta["products"]
    req_bounds = tuple(float(v) for v in request.bounds_wgs84) if request.bounds_wgs84 is not None else None
    selected: list[dict[str, Any]] = []
    missing: list[str] = []
    matched_tiles = 0
    for tile in tiles:
        if req_bounds is not None and not _tile_intersects(tile["bounds_wgs84"], req_bounds):
            continue
        matched_tiles += 1
        products = tile.get("products", {})
        for p in prods:
            if p not in products:
                missing.append(f"{tile['id']}:{p}")
                continue
            spec = products[p]
            if p in ("MDT", "MDS"):
                res = float(meta["resolution_m"])
                key = None
                for cand in (str(res), f"{res:.1f}", f"{res:g}", res):
                    if isinstance(spec, dict) and cand in spec:
                        key = cand
                        break
                if key is None:
                    missing.append(f"{tile['id']}:{p}@{res}m")
                    continue
                item = spec[key]
            else:
                item = spec
            if not isinstance(item, dict):
                raise ValueError(f"invalid product descriptor {tile['id']}:{p}")
            entry = dict(item)
            entry.update({"tile_id": tile["id"], "product": p,
                          "resolution_m": meta["resolution_m"] if p in ("MDT", "MDS") else None,
                          "tile_bounds_wgs84": tile["bounds_wgs84"]})
            entry.setdefault("size_bytes", None)
            entry.setdefault("url", None)
            entry.setdefault("source_path", None)
            selected.append(entry)
    if not selected:
        raise ValueError(f"no DGT products matched the request (tiles matched={matched_tiles}, missing={missing[:8]})")
    total = sum(int(e["size_bytes"]) for e in selected if e.get("size_bytes") is not None)
    unknown_sizes = sum(1 for e in selected if e.get("size_bytes") is None)
    if total > int(request.max_download_bytes):
        raise ValueError(f"planned DGT download {total} bytes exceeds max_download_bytes={request.max_download_bytes}; "
                         "narrow bounds, reduce products/resolution or split the request")
    return {
        "request": {
            "bounds_wgs84": None if request.bounds_wgs84 is None else list(request.bounds_wgs84),
            "bounds_utm": None if request.bounds_utm is None else list(request.bounds_utm),
            "products": prods, "resolution_m": meta["resolution_m"],
            "max_download_bytes": int(request.max_download_bytes),
            "max_area_km2": float(request.max_area_km2), "area_km2_estimate": meta["area_km2_estimate"],
            "epsg": request.epsg, "vertical_reference": request.vertical_reference,
            "destination": request.destination,
        },
        "selected_files": selected,
        "tile_count": matched_tiles,
        "file_count": len(selected),
        "estimated_bytes": int(total),
        "files_with_unknown_size": int(unknown_sizes),
        "within_download_cap": bool(total <= int(request.max_download_bytes)),
        "missing_products": missing,
        "attribution": "Direcao-Geral do Territorio (DGT) - LiDAR Portugal Continental",
        "licence": "Open data without restriction on use (DGT); attribution retained",
        "source_url": DGT_SOURCE_URL,
        "portal": DGT_DOWNLOAD_PORTAL,
        "workflow_note": "planning only; call execute_dgt_import explicitly to download/copy selected tiles",
        "coverage_note": "mainland Portugal only; north-west may be in production; portal host may be unavailable",
    }


def _download_url(url: str, dest: Path, *, expected_sha256: str | None = None,
                  expected_size: int | None = None, timeout: float = 60.0,
                  max_bytes: int | None = None) -> dict[str, Any]:
    """Stream one file from URL (http/https/file) to dest with checksum."""
    parsed = urllib.parse.urlparse(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    h = hashlib.sha256()
    written = 0
    if parsed.scheme in ("", "file"):
        src = Path(urllib.request.url2pathname(parsed.path)) if parsed.scheme == "file" else Path(url)
        if not src.exists():
            raise FileNotFoundError(f"source file missing: {src}")
        with src.open("rb") as fi, part.open("wb") as fo:
            while True:
                block = fi.read(1 << 20)
                if not block:
                    break
                written += len(block)
                if max_bytes is not None and written > max_bytes:
                    part.unlink(missing_ok=True)
                    raise ValueError(f"download exceeded max bytes ({max_bytes})")
                h.update(block)
                fo.write(block)
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "neural-sdf-dgt-import/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r, part.open("wb") as fo:
            while True:
                block = r.read(1 << 20)
                if not block:
                    break
                written += len(block)
                if max_bytes is not None and written > max_bytes:
                    part.unlink(missing_ok=True)
                    raise ValueError(f"download exceeded max bytes ({max_bytes})")
                h.update(block)
                fo.write(block)
    digest = h.hexdigest()
    if expected_size is not None and int(expected_size) != written:
        part.unlink(missing_ok=True)
        raise ValueError(f"size mismatch for {url}: expected {expected_size}, got {written}")
    if expected_sha256 and digest != expected_sha256.lower():
        part.unlink(missing_ok=True)
        raise ValueError(f"checksum mismatch for {url}: expected {expected_sha256}, got {digest}")
    part.replace(dest)
    return {"bytes": written, "sha256": digest}


def execute_dgt_import(plan: dict[str, Any], destination: str | Path | None = None, *,
                       dry_run: bool = False, manifest: dict[str, Any] | None = None,
                       registry_path: str | Path | None = None,
                       timeout: float = 60.0) -> dict[str, Any]:
    """Explicitly download/copy the files in a plan and record provenance.

    This is the only function in the module that touches the network.  The
    caller must have created a plan with explicit bounds/products/size cap.
    Checksums and sizes are verified when declared; files are written via
    temporary ``.part`` files; the download cap is enforced again while
    streaming.
    """
    request = plan.get("request", {})
    cap = int(request.get("max_download_bytes", 0))
    if cap <= 0:
        raise ValueError("plan is missing an explicit max_download_bytes")
    root = ProjectPaths().root
    dest_root = Path(destination) if destination is not None else Path(
        request.get("destination") or (root / "datasets/cache/raw/dgt_lidar_mainland"))
    if dry_run:
        return {"dry_run": True, "destination": str(dest_root), "selected_files": plan.get("selected_files", []),
                "estimated_bytes": plan.get("estimated_bytes"),
                "workflow_note": "no network transfer performed (dry_run=True)"}
    dest_root.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    total = 0
    for entry in plan.get("selected_files", []):
        product = str(entry["product"])
        res = entry.get("resolution_m")
        suffix = {"LAZ": ".laz", "MDT": ".tif", "MDS": ".tif"}.get(product, ".bin")
        res_tag = f"_{float(res):g}m" if res is not None else ""
        fname = str(entry.get("filename") or f"{entry['tile_id']}_{product}{res_tag}{suffix}")
        dest = dest_root / fname
        remaining = cap - total
        if entry.get("source_path"):
            url = str(entry["source_path"])
            result = _download_url(url, dest, expected_sha256=entry.get("sha256"),
                                   expected_size=entry.get("size_bytes"), max_bytes=remaining,
                                   timeout=timeout)
            source_ref = url
        elif entry.get("url"):
            url = str(entry["url"])
            result = _download_url(url, dest, expected_sha256=entry.get("sha256"),
                                   expected_size=entry.get("size_bytes"), max_bytes=remaining,
                                   timeout=timeout)
            source_ref = url
        elif entry.get("path"):
            url = str(entry["path"])
            result = _download_url(url, dest, expected_sha256=entry.get("sha256"),
                                   expected_size=entry.get("size_bytes"), max_bytes=remaining,
                                   timeout=timeout)
            source_ref = url
        else:
            raise ValueError(f"selected file {entry.get('tile_id')}:{product} has no url/source_path/path")
        total += int(result["bytes"])
        records.append({
            "name": fname, "product": product, "resolution_m": res,
            "tile_id": entry.get("tile_id"), "tile_bounds_wgs84": entry.get("tile_bounds_wgs84"),
            "bytes": int(result["bytes"]), "sha256": result["sha256"],
            "source_url": source_ref, "cache_path": str(dest),
            "relative_cache_path": os.path.relpath(dest, root),
            "acquired_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        })
    provenance = {
        "dataset_id": "dgt_lidar_mainland",
        "publisher": "Direcao-Geral do Territorio (DGT), Portugal",
        "licence": plan.get("licence"),
        "attribution": plan.get("attribution"),
        "source_url": plan.get("source_url"),
        "request": request,
        "files": records,
        "total_bytes": int(total),
        "acquired_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "portal_reachable": any(str(r.get("source_url", "")).startswith(("http://", "https://")) for r in records),
        "note": "imported via explicit DGT workflow; verify per-tile CRS and vertical reference from file metadata",
    }
    write_json(dest_root / "import_provenance.json", provenance)
    # update registry entry when available/explicit
    try:
        if manifest is None and registry_path is not None and Path(registry_path).exists():
            manifest = json.loads(Path(registry_path).read_text(encoding="utf-8"))
        if manifest is None:
            rp = Path(registry_path) if registry_path is not None else (root / "datasets/registry.json")
            manifest = load_registry(rp) if rp.exists() else None
            registry_to_write = rp
        else:
            registry_to_write = Path(registry_path) if registry_path is not None else (root / "datasets/registry.json")
        if manifest is not None:
            entry = get_entry(manifest, "dgt_lidar_mainland")
            entry["files"] = [{"name": r["name"], "bytes": r["bytes"], "sha256": r["sha256"],
                               "cache_path": r["relative_cache_path"], "product": r["product"],
                               "resolution_m": r["resolution_m"], "tile_id": r["tile_id"],
                               "source_url": r["source_url"]} for r in records]
            entry["checksum_sha256"] = combined_checksum(entry["files"])
            entry["download_date"] = _dt.date.today().isoformat()
            entry["processing_status"] = "imported"
            entry["importer"] = "datasets/dgt_lidar.py explicit workflow"
            entry["import_request"] = request
            entry["imported_products"] = sorted({r["product"] for r in records})
            if manifest is not None:
                save_registry(manifest, registry_to_write)
    except Exception as exc:
        provenance["registry_update_error"] = str(exc)
    return provenance


# ---------------------------------------------------------------------------
# Processing helpers
# ---------------------------------------------------------------------------

def dgt_laz_to_semantic_heightfields(
    las_or_laz: str | Path, origin_e: float, origin_n: float, width: int, height: int,
    pixel: float, epsg: int, *, min_points: int = 1, adaptive: bool = True,
    source_epsg: int | None = None,
) -> dict[str, Any]:
    """Read a DGT LAZ/LAS tile (optional laspy+lazrs for LAZ) and produce
    separate ground DTM and surface DSM fields with provenance."""
    from .pointcloud import grid_lidar_semantics
    cloud = read_las(las_or_laz)
    if cloud.crs is None:
        cloud.metadata.setdefault("epsg", source_epsg)
    result = grid_lidar_semantics(cloud, origin_e, origin_n, width, height, pixel, epsg,
                                  adaptive=adaptive, min_points=min_points, source_epsg=source_epsg)
    result["source_file"] = str(las_or_laz)
    result["cloud_summary"] = cloud.summary()
    return result


def process_dgt_raster(path: str | Path, product: str, epsg: int,
                       bounds_utm: tuple[float, float, float, float], pixel_size: float,
                       *, resampling: str = "bilinear") -> Heightfield:
    """Warp a DGT MDT (bare-earth DTM) or MDS (surface DSM) GeoTIFF tile through
    GDAL into a local heightfield with explicit semantic metadata."""
    product = product.upper()
    if product not in ("MDT", "MDS"):
        raise ValueError("process_dgt_raster expects product MDT or MDS (use dgt_laz_to_semantic_heightfields for LAZ)")
    hf = warp_to_heightfield([str(path)], epsg, bounds_utm, pixel_size, resampling=resampling,
                             source_id="dgt_lidar_mainland",
                             metadata={"data_type": product, "semantic_source": (
                                 "DGT MDT bare-earth DTM" if product == "MDT" else
                                 "DGT MDS surface DSM (includes vegetation/buildings; not bare-earth)"),
                                 "original_resolution_hint_m": "0.5 or 2 m per DGT product",
                                 "resampling": resampling,
                                 "source_file": str(path)})
    hf.metadata["classification"] = ("bare-earth terrain" if product == "MDT" else
                                     "above-ground and ground surface; never treat as bare-earth")
    return hf
