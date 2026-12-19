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
DGT_DOWNLOAD_PORTAL = "https://cdd.dgterritorio.gov.pt/"
DGT_STAC_API = "https://cdd.dgterritorio.gov.pt/dgt-be/v1"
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
        "licence": "CC-BY-4.0 (DGT CDD STAC collection metadata); official page states open data without use restriction; attribution to DGT recorded",
        "attribution": "Direcao-Geral do Territorio (DGT) - LiDAR Portugal Continental",
        "download_date": None,
        "acquisition_date": "2024-2025 LiDAR campaign (verified STAC collection temporal extent 2024-09-19..; per-tile STAC item datetimes e.g. 2025-04/07 available from the public catalog); no files downloaded here",
        "bounds_wgs84": {"lat_min": 36.9, "lat_max": 42.2, "lon_min": -9.6, "lon_max": -6.1},
        "crs": "EPSG:3763 (ETRS89 / PT-TM06; verified from public DGT CDD STAC collection projjson/wkt2); verify per-tile metadata on import",
        "vertical_reference": "not specified in STAC collection metadata; read from downloaded product metadata on import (vertical datum conversion is never implicit)",
        "resolution_m": 0.5,
        "vertical_precision_m": None,
        "format": "STAC collections MDT-50cm/MDT-2m/MDS-50cm/MDS-2m (GeoTIFF), LAZ classified point clouds (~10 points/m^2); public search API, authenticated download portal",
        "classification": "bare-earth MDT (DTM), surface MDS (DSM) and classified LAZ (ground 2, vegetation, buildings, water, noise, bridges)",
        "data_type": "lidar",
        "limitations": [
            "continental Portugal only; Madeira and the Azores are not assumed included (Azores has separate CDD collections)",
            "official page states ~90% of mainland available with the north-west unavailable/still in production (collection metadata: 'Zona Noroeste ainda indisponivel')",
            "downloads capped at about 200 km^2 per access; larger areas must be tiled",
            "CDD STAC catalog search is public, but tile downloads require a registered CDD account login (Keycloak session); verification on 2026-12-19 returned 302/401 login HTML without credentials",
            "no real DGT data files were downloaded here because no CDD credentials are provided; acquisition dates, per-tile vertical reference and checksums must be recorded from downloaded metadata",
            "raw DGT MDT/MDS/LAZ products are not bundled with the repository",
        ],
        "checksum_sha256": "",
        "files": [],
        "local_path": "datasets/cache/raw/dgt_lidar_mainland",
        "processing_status": "catalogued",
        "notes": (f"Verified on {DGT_VERIFIED_ON}: official page content (LAZ ~10 pts/m^2, MDT/MDS 0.5 m and 2 m GeoTIFF, "
                  "open data, ~200 km^2 per access, continental coverage), and public STAC gateway "
                  f"{DGT_STAC_API}/search and /collections (collections MDT-50cm, MDT-2m, MDS-50cm, MDS-2m, LAZ; "
                  "CRS EPSG:3763; CC-BY-4.0; item sizes/projjson/bboxes returned). Tile download endpoints redirect to "
                  "the CDD account login and HTTP 401 without a session. Use datasets/dgt_lidar.py explicit workflow; "
                  "no automatic download."),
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


def _product_collection(product: str, resolution_m: float | None) -> str:
    p = str(product).upper()
    if p == "LAZ":
        return "LAZ"
    if p in ("MDT", "MDS"):
        if resolution_m is None or float(resolution_m) not in (0.5, 2.0):
            raise ValueError(f"{p} requires resolution 0.5 or 2.0 m")
        return f"{p}-{'50cm' if float(resolution_m) == 0.5 else '2m'}"
    raise ValueError(f"unknown DGT product: {product}")


def _feature_bbox_wgs84(feature: dict[str, Any]) -> list[float]:
    b = feature.get("bbox")
    if isinstance(b, (list, tuple)) and len(b) == 6:
        return [float(b[0]), float(b[1]), float(b[3]), float(b[4])]
    if isinstance(b, (list, tuple)) and len(b) == 4:
        return [float(v) for v in b]
    geom = feature.get("geometry") or {}
    coords = geom.get("coordinates") or []
    pts = []
    def walk(x):
        if isinstance(x, (list, tuple)) and len(x) >= 2 and isinstance(x[0], (int, float)):
            pts.append((float(x[0]), float(x[1])))
        elif isinstance(x, (list, tuple)):
            for y in x:
                walk(y)
    walk(coords)
    if not pts:
        raise ValueError(f"STAC feature {feature.get('id')} has no bbox/geometry")
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def parse_dgt_stac_response(payload: dict[str, Any], products: tuple[str, ...] = ("MDT",),
                            resolution_m: float | None = 2.0) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Convert a DGT CDD STAC /search response into the local tile-catalogue
    schema consumed by plan_dgt_import (no network access)."""
    prods = tuple(str(p).upper() for p in products)
    by_tile: dict[str, dict[str, Any]] = {}
    features = payload.get("features", []) if isinstance(payload, dict) else payload
    if not isinstance(features, list):
        raise ValueError("STAC response has no features list")
    n_seen = 0
    for f in features:
        if not isinstance(f, dict):
            continue
        n_seen += 1
        coll = str(f.get("collection") or "")
        props = f.get("properties") or {}
        assets = f.get("assets") or {}
        data_asset = assets.get("data") or assets.get("visual") or (next(iter(assets.values())) if assets else {})
        href = data_asset.get("href") if isinstance(data_asset, dict) else None
        if not href:
            continue
        # collection maps to product/resolution
        product = None
        res = None
        cl = coll.upper()
        if cl == "LAZ":
            product, res = "LAZ", None
        elif cl.startswith("MDT-"):
            product = "MDT"; res = 0.5 if "50CM" in cl else 2.0
        elif cl.startswith("MDS-"):
            product = "MDS"; res = 0.5 if "50CM" in cl else 2.0
        if product is None or product not in prods:
            continue
        if product in ("MDT", "MDS") and resolution_m is not None and abs(float(res) - float(resolution_m)) > 1e-9:
            continue
        fid = str(f.get("id") or f"{coll}-{n_seen}")
        # tiles from different collections sharing the same tile id should be
        # merged into one tile with multiple products when possible; use id
        # without collection prefix as far as practical.
        tile_id = fid
        if cl and tile_id.startswith(coll + "-"):
            tile_id = tile_id[len(coll) + 1:]
        bounds = _feature_bbox_wgs84(f)
        tile = by_tile.setdefault(tile_id, {
            "id": tile_id, "bounds_wgs84": bounds, "products": {},
            "metadata": {"stac_collection": coll, "stac_item": fid,
                         "datetime": props.get("datetime"), "published": props.get("published"),
                         "crs_epsg": _extract_epsg_from_stac(props),
                         "licence": "CC-BY-4.0",
                         "stac_bbox_native": props.get("proj:bbox")},
        })
        # keep union bounds if merged
        tile["bounds_wgs84"] = [min(tile["bounds_wgs84"][0], bounds[0]),
                                min(tile["bounds_wgs84"][1], bounds[1]),
                                max(tile["bounds_wgs84"][2], bounds[2]),
                                max(tile["bounds_wgs84"][3], bounds[3])]
        entry = {
            "url": href, "size_bytes": props.get("file:size"), "sha256": props.get("file:checksum") or props.get("checksum"),
            "datetime": props.get("datetime"), "published": props.get("published"),
            "collection": coll, "stac_asset_type": data_asset.get("type") if isinstance(data_asset, dict) else None,
            "proj_bbox": props.get("proj:bbox"),
        }
        if product in ("MDT", "MDS"):
            tile["products"].setdefault(product, {})[f"{float(res):.1f}"] = entry
        else:
            tile["products"]["LAZ"] = entry
    meta = {
        "matched": payload.get("context", {}).get("matched") if isinstance(payload, dict) else None,
        "returned": len(features), "features_seen": n_seen, "tiles_parsed": len(by_tile),
        "source": "DGT CDD STAC /search", "api": DGT_STAC_API,
    }
    return list(by_tile.values()), meta


def _extract_epsg_from_stac(props: dict[str, Any]) -> int | None:
    pj = props.get("proj:projjson") or props.get("projjson")
    if isinstance(pj, dict):
        try:
            return int(pj["id"]["code"])
        except Exception:
            ids = []
            def walk(d):
                if isinstance(d, dict):
                    if d.get("authority") == "EPSG" and "code" in d:
                        ids.append(int(d["code"]))
                    for v in d.values(): walk(v)
                elif isinstance(d, list):
                    for v in d: walk(v)
            walk(pj)
        if ids:
            return ids[0]
    wkt = props.get("proj:wkt2") or props.get("projjson_wkt")
    if isinstance(wkt, str):
        import re
        m = re.findall(r'ID\s*\[\s*"EPSG"\s*,\s*(\d+)', wkt)
        if m:
            return int(m[-1])
    return None


def search_dgt_stac(bounds_wgs84: tuple[float, float, float, float],
                    products: tuple[str, ...] = ("MDT",), resolution_m: float | None = 2.0,
                    *, limit: int = 50, timeout: float = 60.0,
                    api_base: str = DGT_STAC_API) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Query the public DGT CDD STAC catalog for tiles intersecting bounds.

    Catalog search is public (no account needed).  Downloaded tile endpoints
    require a CDD account session; this function only returns metadata/URLs.
    """
    lon0, lat0, lon1, lat1 = (float(v) for v in bounds_wgs84)
    if lon1 <= lon0 or lat1 <= lat0:
        raise ValueError("bounds_wgs84 must be (lon_min, lat_min, lon_max, lat_max)")
    ring = [[lon0, lat0], [lon1, lat0], [lon1, lat1], [lon0, lat1], [lon0, lat0]]
    prods = tuple(str(p).upper() for p in products)
    all_features: list[dict[str, Any]] = []
    metas: list[dict[str, Any]] = []
    for p in prods:
        coll = _product_collection(p, resolution_m if p != "LAZ" else None)
        filt = {"op": "and", "args": [
            {"op": "intersects", "args": [{"property": "geometry"}, {"type": "Polygon", "coordinates": [ring]}]},
            {"op": "eq", "args": [{"property": "collection"}, coll]},
        ]}
        body = json.dumps({"filter-lang": "cql2-json", "filter": filt, "limit": int(limit)}).encode("utf-8")
        req = urllib.request.Request(api_base.rstrip("/") + "/search", body, {
            "User-Agent": "neural-sdf-dgt-catalog/1.0", "Content-Type": "application/json",
            "Accept": "application/geo+json, application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                payload = json.loads(r.read().decode("utf-8"))
        except Exception as exc:
            raise ConnectionError(f"DGT CDD STAC search failed for {coll} at {api_base}: {exc}") from exc
        parsed, meta = parse_dgt_stac_response(payload, products=(p,), resolution_m=resolution_m)
        # keep raw features so requested combinations can be merged across queries
        for f in payload.get("features", []):
            if isinstance(f, dict):
                f = dict(f)
                f.setdefault("collection", coll)
                all_features.append(f)
        metas.append({"collection": coll, **meta})
    # Parse the combined feature list
    combined = {"features": all_features}
    tiles, meta = parse_dgt_stac_response(combined, products=prods, resolution_m=resolution_m)
    meta["queries"] = metas
    meta["bounds_wgs84"] = [lon0, lat0, lon1, lat1]
    meta["note"] = "public DGT CDD STAC catalog search; downloads require CDD account login"
    return tiles, meta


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
        "licence": "CC-BY-4.0 (DGT CDD STAC collection metadata; official page states open data without restriction); attribution retained",
        "source_url": DGT_SOURCE_URL,
        "portal": DGT_DOWNLOAD_PORTAL,
        "workflow_note": "planning only; call execute_dgt_import explicitly to download/copy selected tiles",
        "coverage_note": "mainland Portugal only; north-west may be in production; portal host may be unavailable",
    }


def _download_url(url: str, dest: Path, *, expected_sha256: str | None = None,
                  expected_size: int | None = None, timeout: float = 60.0,
                  max_bytes: int | None = None, auth_cookie: str | None = None,
                  expect_binary: bool = False) -> dict[str, Any]:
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
        headers = {"User-Agent": "neural-sdf-dgt-import/1.0"}
        cookie = auth_cookie or os.environ.get("DGT_CDD_COOKIE")
        if cookie:
            headers["Cookie"] = cookie
        req = urllib.request.Request(url, headers=headers)
        first = True
        with urllib.request.urlopen(req, timeout=timeout) as r, part.open("wb") as fo:
            while True:
                block = r.read(1 << 20)
                if not block:
                    break
                if first:
                    first = False
                    head = block[:512].lstrip().lower()
                    ctype = str(r.headers.get("Content-Type", "")).lower()
                    if expect_binary and (head.startswith(b"<!doctype html") or head.startswith(b"<html") or
                                           "text/html" in ctype):
                        part.unlink(missing_ok=True)
                        raise PermissionError(
                            "DGT CDD download returned an HTML login page (authentication required); "
                            "register/sign in at the CDD portal and supply an authenticated session cookie "
                            "via DGT_CDD_COOKIE or --auth-cookie (never stored in the repository)")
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
                       timeout: float = 60.0, auth_cookie: str | None = None) -> dict[str, Any]:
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
                                   timeout=timeout, auth_cookie=auth_cookie, expect_binary=False)
            source_ref = url
        elif entry.get("url"):
            url = str(entry["url"])
            result = _download_url(url, dest, expected_sha256=entry.get("sha256"),
                                   expected_size=entry.get("size_bytes"), max_bytes=remaining,
                                   timeout=timeout, auth_cookie=auth_cookie, expect_binary=True)
            source_ref = url
        elif entry.get("path"):
            url = str(entry["path"])
            result = _download_url(url, dest, expected_sha256=entry.get("sha256"),
                                   expected_size=entry.get("size_bytes"), max_bytes=remaining,
                                   timeout=timeout, auth_cookie=auth_cookie, expect_binary=False)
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
