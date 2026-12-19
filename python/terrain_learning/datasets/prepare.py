"""Import local source assets into the project cache and prepare the
geographic regions defined in datasets/splits.json as TSLH heightfields.

Source assets are read once from the original vulkan-engine repository
(read-only) and copied into datasets/cache/raw/; nothing in the source
repository is modified.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from ..config import ProjectPaths, read_json, write_json
from ..logging_util import get_logger
from .raster import Heightfield, warp_to_heightfield
from .registry import (
    get_entry, import_files_into_cache, load_registry, save_registry, verify_checksums,
)
from .splits import REGIONS, REGIONS_BY_ID, get_region, write_split_manifest

log = get_logger("datasets.prepare")

DEFAULT_ENGINE_DIR = Path(os.environ.get("VULKAN_ENGINE_DIR", str(Path.home() / "vulkan-engine")))


def _engine_assets_dir(engine_dir: str | Path | None = None) -> Path:
    base = Path(engine_dir) if engine_dir else DEFAULT_ENGINE_DIR
    osm = base / "assets" / "osm"
    if not osm.is_dir():
        raise FileNotFoundError(
            f"vulkan-engine assets not found under {osm}. Pass --engine-dir or set VULKAN_ENGINE_DIR.")
    return osm


def import_local_assets(engine_dir: str | Path | None = None, force: bool = False) -> dict[str, Any]:
    """Copy the locally present real datasets from the engine assets into the
    project cache and record their checksums in datasets/registry.json."""
    osm = _engine_assets_dir(engine_dir)
    paths = ProjectPaths()
    manifest_path = paths.datasets_dir / "registry.json"
    if manifest_path.exists() and not force:
        manifest = load_registry(manifest_path)
        already = all(e.get("files") for e in manifest["entries"]
                      if e["id"] in ("madeira_copernicus_glo30", "lisbon_eudem_v11"))
        if already and not verify_checksums(manifest):
            return manifest
    else:
        manifest = load_registry(manifest_path if manifest_path.exists() else None)

    madeira = sorted((osm / "heightmaps" / "madeira").glob("*.tif"))
    if len(madeira) != 3:
        raise FileNotFoundError(f"expected 3 Madeira GLO-30 tiles, found {len(madeira)} in {osm}")
    import_files_into_cache(manifest, "madeira_copernicus_glo30",
                            [(p.name, p) for p in madeira], force_copy=True)

    lisbon = sorted((osm / "heightmaps" / "lisbon").glob("N*.zip"))
    if len(lisbon) != 16:
        log.warning("expected 16 Lisbon EU-DEM zips, found %d", len(lisbon))
    if lisbon:
        import_files_into_cache(manifest, "lisbon_eudem_v11",
                                [(p.name, p) for p in lisbon], force_copy=True)

    vec = osm / "water"
    if (vec / "madeira_water.geojson").exists():
        import_files_into_cache(manifest, "osm_water_madeira",
                                [("madeira_water.geojson", vec / "madeira_water.geojson")])
    if (vec / "lisbon_water.geojson").exists():
        import_files_into_cache(manifest, "osm_water_lisbon",
                                [("lisbon_water.geojson", vec / "lisbon_water.geojson")])
    forest = osm / "forest"
    if (forest / "madeira_forest.geojson").exists():
        import_files_into_cache(manifest, "osm_forest_madeira",
                                [("madeira_forest.geojson", forest / "madeira_forest.geojson")])
    if (forest / "lisbon_forest.geojson").exists():
        import_files_into_cache(manifest, "osm_forest_lisbon",
                                [("lisbon_forest.geojson", forest / "lisbon_forest.geojson")])

    manifest["generated"] = _dt.date.today().isoformat()
    save_registry(manifest, manifest_path)
    write_split_manifest()
    problems = verify_checksums(manifest)
    if problems:
        raise RuntimeError("registry checksum problems: " + "; ".join(problems))
    log.info("imported local assets; registry written to %s", manifest_path)
    return manifest


def _source_paths_for_region(entry: dict[str, Any], files: list[Path], region: dict[str, Any]) -> list[str]:
    if entry["id"] == "lisbon_eudem_v11":
        # GDAL /vsizip/ VFS paths for the zipped GeoTIFF tiles.
        out = []
        for z in files:
            inner = z.stem
            # GDAL /vsizip/ VFS path; cannot be probed with pathlib.exists().
            out.append(f"/vsizip/{z}/{inner}/{inner}.tif")
        return out
    return [str(p) for p in files]


def processed_path(region_id: str) -> Path:
    return ProjectPaths().cache_dir / "processed" / f"{region_id}.tslh"


def prepare_region(region_id: str, force: bool = False, manifest: dict[str, Any] | None = None) -> Heightfield:
    """Warp/crop a region's source data into a cached TSLH heightfield."""
    region = get_region(region_id)
    out = processed_path(region_id)
    if out.exists() and not force:
        return Heightfield.load(out)
    manifest = manifest or load_registry()
    entry = get_entry(manifest, region["source_id"])
    if entry.get("processing_status") in ("catalogued", None) or not entry.get("files"):
        raise FileNotFoundError(f"source dataset {region['source_id']} is not imported")
    root = ProjectPaths().root
    files = [root / f["cache_path"] for f in entry["files"]]
    for f in files:
        if not f.exists():
            raise FileNotFoundError(f"cached source missing: {f}")
    sources = _source_paths_for_region(entry, files, region)
    epsg = int(region["epsg"])
    bounds = tuple(float(v) for v in region["bounds_utm"])
    px = float(region["pixel_size_m"])
    resampling = "cubic" if (entry["id"] == "lisbon_eudem_v11") else "bilinear"
    log.info("preparing region %s: %d source(s), EPSG:%d, bounds=%s, px=%.1f m, resampling=%s",
             region_id, len(sources), epsg, bounds, px, resampling)
    hf = warp_to_heightfield(
        sources, epsg, bounds, px, resampling=resampling,
        source_id=region["source_id"],
        metadata={
            "region_id": region_id, "split": region["split"], "name": region["name"],
            "source_id": region["source_id"],
            "source_entry_checksum": entry.get("checksum_sha256"),
            "licence": entry.get("licence"), "attribution": entry.get("attribution"),
            "vertical_reference": entry.get("vertical_reference"),
            "data_type": entry.get("data_type"),
            "classification": entry.get("classification"),
            "resampling_note": (
                "cubic convolution downsample 25 m -> 30 m (anti-aliased)"
                if resampling == "cubic" else "bilinear resample from 1 arc-second WGS84 to 30 m UTM"
            ),
            "prepared_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        },
        raw_source_paths=[s if "vsizip" not in s else Path(s.split("/vsizip/")[1].split("/")[0]).name for s in sources],
    )
    hf.save(out)
    log.info("region %s written: %dx%d, range %.1f..%.1f m", region_id, hf.width, hf.height,
             float(np.nanmin(hf.data)), float(np.nanmax(hf.data)))
    return hf


def prepare_all_regions(force: bool = False) -> dict[str, dict[str, Any]]:
    manifest = import_local_assets(force=False)
    summary: dict[str, dict[str, Any]] = {}
    for region in REGIONS:
        hf = prepare_region(region["id"], force=force, manifest=manifest)
        summary[region["id"]] = hf.stats()
    # mark entries processed
    manifest = load_registry()
    for e in manifest["entries"]:
        if e["id"] in ("madeira_copernicus_glo30", "lisbon_eudem_v11"):
            e["processing_status"] = "processed"
    save_registry(manifest)
    return summary


def load_region(region_id: str) -> Heightfield:
    p = processed_path(region_id)
    if not p.exists():
        return prepare_region(region_id)
    return Heightfield.load(p)
