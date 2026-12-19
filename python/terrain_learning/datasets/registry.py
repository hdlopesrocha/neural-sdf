"""Versioned dataset registry: schema validation, checksums, imports and
processing status.  Large datasets live under datasets/cache/ and never enter
Git; the registry stores metadata and relative cache paths only."""

from __future__ import annotations

import datetime as _dt
import json
import shutil
from pathlib import Path
from typing import Any

from ..config import ProjectPaths, file_sha256, write_json

SCHEMA_VERSION = 1

REQUIRED_FIELDS = [
    "id", "name", "source_url", "publisher", "licence", "attribution",
    "download_date", "acquisition_date", "bounds_wgs84", "crs",
    "vertical_reference", "resolution_m", "vertical_precision_m", "format",
    "classification", "data_type", "limitations", "checksum_sha256",
    "processing_status",
]

VALID_STATUS = {"catalogued", "available_local", "imported", "processed", "failed"}
VALID_DATA_TYPES = {"DEM", "DSM", "DTM", "lidar", "vector", "mesh", "volume", "multiband"}


def catalog_entries() -> list[dict[str, Any]]:
    """Initial catalogue.  Only entries marked available_local are present on
    disk; the rest are catalogued documentation and are never auto-downloaded."""
    return [
        {
            "id": "madeira_copernicus_glo30",
            "name": "Madeira Copernicus DEM GLO-30 DSM tiles",
            "source_url": "https://copernicus-dem-30m.s3.amazonaws.com/",
            "publisher": "ESA / Copernicus (AWS Open Data)",
            "licence": "Copernicus DEM GLO-30: free use with attribution",
            "attribution": "Generated using Copernicus DEM GLO-30 data (c) ESA / Copernicus. Data adapted.",
            "download_date": "unknown (present before project import)",
            "acquisition_date": "unknown",
            "bounds_wgs84": {"lat_min": 32.0, "lat_max": 34.0, "lon_min": -18.0, "lon_max": -16.0},
            "crs": "EPSG:4326 (WGS 84), 1 arc-second",
            "vertical_reference": "EGM2008 geoid (metres)",
            "resolution_m": 30.0,
            "vertical_precision_m": 4.0,
            "format": "GeoTIFF COG, Float32 metres, DEFLATE",
            "classification": "DSM (includes vegetation, buildings and infrastructure; not bare-earth DTM)",
            "data_type": "DSM",
            "limitations": [
                "DSM includes vegetation and man-made structures",
                "30 m posting smooths cliffs and fine ridges",
                "geoid-referenced heights",
                "coastal pixels mix land and sea",
                "no underground information",
            ],
            "checksum_sha256": "",
            "files": [],
            "local_path": "datasets/cache/raw/madeira_glo30",
            "processing_status": "available_local",
            "notes": "Three tiles: N32W018, N32W017, N33W017 (3600x3600 each).",
        },
        {
            "id": "lisbon_eudem_v11",
            "name": "Lisbon EU-DEM v1.1 tiles (16 x 50 km LAEA subsets zipped)",
            "source_url": "https://opendem.info/",
            "publisher": "Copernicus / GMES (EU-DEM v1.1)",
            "licence": "Free use with attribution; state that data was adapted",
            "attribution": "Produced using Copernicus data and information funded by the European Union - EU-DEM layers. Data adapted.",
            "download_date": "unknown (present before project import)",
            "acquisition_date": "unknown",
            "bounds_wgs84": {"lat_min": 37.0, "lat_max": 40.0, "lon_min": -10.0, "lon_max": -7.0},
            "crs": "EPSG:3035 (ETRS89-LAEA), 25 m grid",
            "vertical_reference": "as declared by EU-DEM v1.1 product documentation",
            "resolution_m": 25.0,
            "vertical_precision_m": None,
            "format": "16 zipped GeoTIFF Float32 tiles (2000x2000, 25 m, nodata -3.4e38)",
            "classification": "Hybrid DEM (fused from multiple sources); not a pure LiDAR DTM",
            "data_type": "DEM",
            "limitations": [
                "hybrid DEM with interpolation smoothing",
                "urban structures/vegetation may bias heights",
                "local 16-tile subset does not cover western coast",
                "no underground information",
            ],
            "checksum_sha256": "",
            "files": [],
            "local_path": "datasets/cache/raw/lisbon_eudem",
            "processing_status": "available_local",
            "notes": "Tiles N185E265 .. N205E275 from opendem.info.",
        },
        {
            "id": "osm_water_madeira",
            "name": "OSM inland water extract - Madeira",
            "source_url": "https://www.openstreetmap.org/copyright",
            "publisher": "OpenStreetMap contributors",
            "licence": "ODbL 1.0",
            "attribution": "(c) OpenStreetMap contributors, ODbL 1.0, https://www.openstreetmap.org/copyright",
            "download_date": "2026-12-07",
            "acquisition_date": "2026-12-07T22:24:45Z (Overpass query timestamp)",
            "bounds_wgs84": {"lat_min": 32.30, "lat_max": 33.20, "lon_min": -17.40, "lon_max": -16.20},
            "crs": "WGS 84 / CRS84 degrees (GeoJSON RFC 7946)",
            "vertical_reference": "none (2D vector)",
            "resolution_m": None,
            "vertical_precision_m": None,
            "format": "GeoJSON FeatureCollection (1082 features: 58 lake polygons, 1024 river/stream/canal lines)",
            "classification": "natural=water, landuse=reservoir, waterway=riverbank polygons; waterway=river/stream/canal centrelines",
            "data_type": "vector",
            "limitations": [
                "river centrelines have no measured width, depth or water surface",
                "width tags exist for a minority of features",
                "completeness varies; 2D only",
                "not measured 3D ground truth",
            ],
            "checksum_sha256": "",
            "files": [],
            "local_path": "datasets/cache/raw/vector",
            "processing_status": "available_local",
            "notes": "Adapted: riverbank rings assembled, clipped to scene crop, coords rounded to 6 decimals.",
        },
        {
            "id": "osm_water_lisbon",
            "name": "OSM inland water extract - Lisbon",
            "source_url": "https://www.openstreetmap.org/copyright",
            "publisher": "OpenStreetMap contributors",
            "licence": "ODbL 1.0",
            "attribution": "(c) OpenStreetMap contributors, ODbL 1.0, https://www.openstreetmap.org/copyright",
            "download_date": "2026-12-07",
            "acquisition_date": "2026-12-07T22:20:48Z (Overpass query timestamp)",
            "bounds_wgs84": {"lat_min": 38.47, "lat_max": 38.93, "lon_min": -9.31, "lon_max": -8.84},
            "crs": "WGS 84 / CRS84 degrees (GeoJSON RFC 7946)",
            "vertical_reference": "none (2D vector)",
            "resolution_m": None,
            "vertical_precision_m": None,
            "format": "GeoJSON FeatureCollection (1463 features)",
            "classification": "water bodies and river/stream/canal centrelines",
            "data_type": "vector",
            "limitations": [
                "2D vectors, no measured depth or water surface",
                "estuary/ocean not included",
                "urban water features include fountains/pools",
            ],
            "checksum_sha256": "",
            "files": [],
            "local_path": "datasets/cache/raw/vector",
            "processing_status": "available_local",
            "notes": "Adapted OSM extract clipped to the Lisbon scene crop.",
        },
        {
            "id": "osm_forest_madeira",
            "name": "OSM woodland extract - Madeira",
            "source_url": "https://www.openstreetmap.org/copyright",
            "publisher": "OpenStreetMap contributors",
            "licence": "ODbL 1.0",
            "attribution": "(c) OpenStreetMap contributors, ODbL 1.0, https://www.openstreetmap.org/copyright",
            "download_date": "2026-12-07",
            "acquisition_date": "2026-12-07T12:29:03Z (Overpass query timestamp)",
            "bounds_wgs84": {"lat_min": 32.30, "lat_max": 33.20, "lon_min": -17.40, "lon_max": -16.20},
            "crs": "WGS 84 / CRS84 degrees",
            "vertical_reference": "none (2D vector)",
            "resolution_m": None,
            "vertical_precision_m": None,
            "format": "GeoJSON FeatureCollection (749 polygons)",
            "classification": "landuse=forest / natural=wood",
            "data_type": "vector",
            "limitations": ["land-cover context only, no geometry/height", "approximate boundaries"],
            "checksum_sha256": "",
            "files": [],
            "local_path": "datasets/cache/raw/vector",
            "processing_status": "available_local",
            "notes": "Semantic/forest mask context.",
        },
        {
            "id": "osm_forest_lisbon",
            "name": "OSM woodland extract - Lisbon",
            "source_url": "https://www.openstreetmap.org/copyright",
            "publisher": "OpenStreetMap contributors",
            "licence": "ODbL 1.0",
            "attribution": "(c) OpenStreetMap contributors, ODbL 1.0, https://www.openstreetmap.org/copyright",
            "download_date": "2026-12-07",
            "acquisition_date": "unknown",
            "bounds_wgs84": {"lat_min": 38.47, "lat_max": 38.93, "lon_min": -9.31, "lon_max": -8.84},
            "crs": "WGS 84 / CRS84 degrees",
            "vertical_reference": "none (2D vector)",
            "resolution_m": None,
            "vertical_precision_m": None,
            "format": "GeoJSON FeatureCollection",
            "classification": "landuse=forest / natural=wood",
            "data_type": "vector",
            "limitations": ["land-cover context only"],
            "checksum_sha256": "",
            "files": [],
            "local_path": "datasets/cache/raw/vector",
            "processing_status": "available_local",
            "notes": "",
        },
        __import__("terrain_learning.datasets.dgt_lidar", fromlist=["dgt_registry_entry"]).dgt_registry_entry(),
        {
            "id": "usgs_3dep_dem",
            "name": "USGS 3DEP elevation (seamless 1/3 and 1 arc-second DEMs)",
            "source_url": "https://www.usgs.gov/3d-elevation-program",
            "publisher": "USGS",
            "licence": "Public domain (US Government work)",
            "attribution": "U.S. Geological Survey, 3D Elevation Program",
            "download_date": None,
            "acquisition_date": None,
            "bounds_wgs84": {"lat_min": 24.0, "lat_max": 50.0, "lon_min": -125.0, "lon_max": -66.0},
            "crs": "various UTM / geographic products (GeoTIFF)",
            "vertical_reference": "NAVD88 (product dependent)",
            "resolution_m": 10.0,
            "vertical_precision_m": None,
            "format": "GeoTIFF, IMG, LAZ tiles",
            "classification": "bare-earth DEM (LiDAR-derived) and LiDAR point clouds",
            "data_type": "DEM",
            "limitations": [
                "not downloaded in this environment (large, US-only)",
                "tile access via The National Map; some products need retrieval tooling",
            ],
            "checksum_sha256": "",
            "files": [],
            "local_path": None,
            "processing_status": "catalogued",
            "notes": "Supported by the generic GeoTIFF/GDAL warp pipeline once tiles are supplied.",
        },
        {
            "id": "usgs_3dep_lidar",
            "name": "USGS 3DEP LiDAR point clouds (LAS/LAZ)",
            "source_url": "https://www.usgs.gov/3d-elevation-program",
            "publisher": "USGS",
            "licence": "Public domain (US Government work)",
            "attribution": "U.S. Geological Survey, 3D Elevation Program",
            "download_date": None,
            "acquisition_date": None,
            "bounds_wgs84": {"lat_min": 24.0, "lat_max": 50.0, "lon_min": -125.0, "lon_max": -66.0},
            "crs": "UTM zones, LAS 1.2/1.4",
            "vertical_reference": "NAVD88 / ellipsoidal (product dependent)",
            "resolution_m": None,
            "vertical_precision_m": 0.1,
            "format": "LAS 1.2/1.4, LAZ",
            "classification": "ASPRS classes (2 = ground, 3-5 vegetation, 6 building, ...)",
            "data_type": "lidar",
            "limitations": ["LAZ requires external decompression", "very large volumes", "not downloaded here"],
            "checksum_sha256": "",
            "files": [],
            "local_path": None,
            "processing_status": "catalogued",
            "notes": "LAS formats 0-3 parser implemented in datasets/pointcloud.py.",
        },
        {
            "id": "opentopography_lidar",
            "name": "OpenTopography hosted LiDAR datasets (illustrative)",
            "source_url": "https://opentopography.org/",
            "publisher": "OpenTopography / contributing agencies",
            "licence": "Varies per dataset (often CC-BY); some require an API key/account",
            "attribution": "Per dataset",
            "download_date": None,
            "acquisition_date": None,
            "bounds_wgs84": None,
            "crs": "per dataset",
            "vertical_reference": "per dataset",
            "resolution_m": None,
            "vertical_precision_m": None,
            "format": "LAS/LAZ, DEM GeoTIFF",
            "classification": "classified point clouds",
            "data_type": "lidar",
            "limitations": ["requires user account/API key for most datasets", "not downloaded", "licence review per dataset"],
            "checksum_sha256": "",
            "files": [],
            "local_path": None,
            "processing_status": "catalogued",
            "notes": "No credentials are stored by the project.",
        },
        {
            "id": "cave_scans_generic",
            "name": "Cave / underground scans (generic volumetric source)",
            "source_url": "https://www.nps.gov/subjects/caves/index.htm",
            "publisher": "Various agencies and survey groups",
            "licence": "Varies; many survey datasets are restricted or request-based",
            "attribution": "Per source dataset",
            "download_date": None,
            "acquisition_date": None,
            "bounds_wgs84": None,
            "crs": "local survey coordinates",
            "vertical_reference": "local",
            "resolution_m": None,
            "vertical_precision_m": None,
            "format": "PLY, OBJ, LAS, XYZ, voxel volumes",
            "classification": "cave passages, chambers, tunnels",
            "data_type": "volume",
            "limitations": [
                "no measured cave dataset present locally",
                "volumetric experiments use explicitly simulated cave geometry",
                "surface-only DEMs say nothing about caves",
            ],
            "checksum_sha256": "",
            "files": [],
            "local_path": None,
            "processing_status": "catalogued",
            "notes": "Mesh/point-cloud/voxel ingestion implemented and tested with simulated geometry.",
        },
        {
            "id": "terrain_evolution_series",
            "name": "Terrain evolution / historical DEM series (interface)",
            "source_url": None,
            "publisher": "Various",
            "licence": "Varies",
            "attribution": "Per source dataset",
            "download_date": None,
            "acquisition_date": None,
            "bounds_wgs84": None,
            "crs": "per dataset",
            "vertical_reference": "per dataset",
            "resolution_m": None,
            "vertical_precision_m": None,
            "format": "multi-epoch DEM GeoTIFF",
            "classification": "measured or simulated terrain change",
            "data_type": "volume",
            "limitations": ["no measured series present", "simulation outputs must be labelled simulated"],
            "checksum_sha256": "",
            "files": [],
            "local_path": None,
            "processing_status": "catalogued",
            "notes": "Interface only; does not block the initial geometric pipeline.",
        },
        {
            "id": "gebco_2024_bathymetry",
            "name": "GEBCO 2024 global bathymetry grid (catalogue only)",
            "source_url": "https://www.gebco.net/data-products/gridded-bathymetry-data",
            "publisher": "GEBCO / Nippon Foundation",
            "licence": "GEBCO Grid terms of use (free, attribution required; verify current terms)",
            "attribution": "GEBCO Compilation Group",
            "download_date": None,
            "acquisition_date": "2024",
            "bounds_wgs84": None,
            "crs": "EPSG:4326 geographic/grid",
            "vertical_reference": "mean sea level (MSL; bathymetric depth positive downward in source)",
            "resolution_m": 450.0,
            "vertical_precision_m": None,
            "format": "NetCDF/GeoTIFF bathymetry grid",
            "classification": "bathymetry / solid seabed elevation (negative depth convention when converted)",
            "data_type": "DEM",
            "limitations": [
                "NOT downloaded locally; catalogue metadata only",
                "15 arc-second global grid (~450 m); cannot resolve coastal cliffs or fine shelves",
                "source is bathymetric depth (positive down); explicit conversion to solid seabed elevation is required",
                "seabed is solid geometry, separate from ocean water surface",
                "not an underground geological section",
            ],
            "checksum_sha256": "",
            "files": [],
            "local_path": None,
            "processing_status": "catalogued",
            "notes": "Use datasets/multimodal.LandOceanField(bathymetry_units='depth_m') after explicit local download/vertical conversion; no auto-download.",
        },
        {
            "id": "emodnet_bathymetry",
            "name": "EMODnet Bathymetry (European seas; catalogue only)",
            "source_url": "https://emodnet.ec.europa.eu/en/bathymetry",
            "publisher": "EMODnet / European Marine Observation and Data Network",
            "licence": "EMODnet terms (attribution; verify per product/version)",
            "attribution": "EMODnet Bathymetry contributors",
            "download_date": None,
            "acquisition_date": None,
            "bounds_wgs84": None,
            "crs": "per release (often EPSG:4326/WGS84)",
            "vertical_reference": "mean sea level (verify release datum; depth positive downward)",
            "resolution_m": None,
            "vertical_precision_m": None,
            "format": "GeoTIFF/NetCDF/ESRI grid bathymetry",
            "classification": "bathymetry / solid seabed elevation (European seas)",
            "data_type": "DEM",
            "limitations": [
                "NOT downloaded locally; catalogue metadata only",
                "resolution/datum varies by release and must be recorded per download",
                "ocean water surface and solid seabed must remain separate fields",
                "does not provide underground geology",
            ],
            "checksum_sha256": "",
            "files": [],
            "local_path": None,
            "processing_status": "catalogued",
            "notes": "Regional European bathymetry candidate; requires explicit licence/version review and local acquisition.",
        },
        {
            "id": "portugal_geological_map_catalog",
            "name": "Portuguese geological maps / lithology catalogue (interface only)",
            "source_url": "https://geoportal.lneg.pt/",
            "publisher": "LNEG (Laboratorio Nacional de Energia e Geologia) and related agencies",
            "licence": "Varies / verify with publisher and per map sheet",
            "attribution": "LNEG and original map authors",
            "download_date": None,
            "acquisition_date": None,
            "bounds_wgs84": None,
            "crs": "per map (often PT-TM06/EPSG:3763 or Lisbon datum for legacy maps)",
            "vertical_reference": "not a 3D subsurface elevation model; map/label semantics only",
            "resolution_m": None,
            "vertical_precision_m": None,
            "format": "vector/WMS/GeoJSON/PDF map products (no 3D ground truth)",
            "classification": "lithology/geological formation/fault map labels (2D map interpretation)",
            "data_type": "vector",
            "limitations": [
                "NOT downloaded locally; interface/catalogue only",
                "geological map polygons are 2D interpretative labels, not measured 3D subsurface volumes",
                "faults/formation boundaries have map-scale uncertainty and do not specify accurate depth geometry",
                "legacy map datum may differ and must be transformed explicitly",
            ],
            "checksum_sha256": "",
            "files": [],
            "local_path": None,
            "processing_status": "catalogued",
            "notes": "Can condition categorical geological heads if locally imported; subsurface thickness priors remain labelled synthetic_prior.",
        },
        {
            "id": "worldclim_climate_layers",
            "name": "WorldClim historical climate layers (catalogue only)",
            "source_url": "https://www.worldclim.org/data/index.html",
            "publisher": "WorldClim",
            "licence": "CC BY 4.0 (verify product/version terms)",
            "attribution": "Fick and Hijmans, WorldClim",
            "download_date": None,
            "acquisition_date": None,
            "bounds_wgs84": None,
            "crs": "EPSG:4326 geographic",
            "vertical_reference": "not applicable (climate rasters)",
            "resolution_m": None,
            "vertical_precision_m": None,
            "format": "GeoTIFF climate rasters (precipitation/temperature/etc.)",
            "classification": "climate/environmental conditioning (modelled/interpolated observations)",
            "data_type": "multiband",
            "limitations": [
                "NOT downloaded locally; catalogue metadata only",
                "climate layers are interpolated/modelled products, not direct local measurements",
                "resolution mismatch vs LiDAR/DEM requires explicit resampling and uncertainty recording",
            ],
            "checksum_sha256": "",
            "files": [],
            "local_path": None,
            "processing_status": "catalogued",
            "notes": "Attach as conditioning_numeric layers only after explicit local conversion to the reference grid.",
        },
        {
            "id": "copernicus_era5_land",
            "name": "Copernicus ERA5-Land reanalysis (catalogue only)",
            "source_url": "https://cds.climate.copernicus.eu/",
            "publisher": "Copernicus Climate Change Service (C3S) / ECMWF",
            "licence": "Copernicus licence (attribution; account required)",
            "attribution": "Copernicus Climate Change Service",
            "download_date": None,
            "acquisition_date": None,
            "bounds_wgs84": None,
            "crs": "regular lat/lon grid",
            "vertical_reference": "not applicable (near-surface reanalysis variables)",
            "resolution_m": None,
            "vertical_precision_m": None,
            "format": "NetCDF/GRIB reanalysis",
            "classification": "historical/modelled climate and land-surface variables",
            "data_type": "multiband",
            "limitations": [
                "NOT downloaded locally; requires CDS account/API access",
                "reanalysis product, not direct station observation",
                "coarse relative to high-resolution terrain; temporal coverage must be recorded",
            ],
            "checksum_sha256": "",
            "files": [],
            "local_path": None,
            "processing_status": "catalogued",
            "notes": "Historical climate/environmental conditioning candidate; provenance must say reanalysis/modelled.",
        },
        {
            "id": "sentinel2_l2a",
            "name": "Sentinel-2 Level-2A surface reflectance (catalogue only)",
            "source_url": "https://dataspace.copernicus.eu/",
            "publisher": "ESA / Copernicus",
            "licence": "Copernicus Sentinel Data Terms (attribution; account required for Data Space)",
            "attribution": "Contains modified Copernicus Sentinel data",
            "download_date": None,
            "acquisition_date": None,
            "bounds_wgs84": None,
            "crs": "UTM tiles (per granule)",
            "vertical_reference": "not applicable (optical reflectance)",
            "resolution_m": 10.0,
            "vertical_precision_m": None,
            "format": "Safe/GeoTIFF/COG multiband imagery",
            "classification": "optical remote sensing (land-cover/vegetation conditioning, not 3D truth)",
            "data_type": "multiband",
            "limitations": [
                "NOT downloaded locally; account/download required",
                "optical reflectance is not elevation/3D geometry or measured geology",
                "cloud cover, seasonality and mixed pixels limit interpretation; coarse relative to sub-metre LiDAR",
            ],
            "checksum_sha256": "",
            "files": [],
            "local_path": None,
            "processing_status": "catalogued",
            "notes": "Optional imagery/land-cover context only; never treat as exact geometric or geological ground truth.",
        },
        {
            "id": "landsat_collection2",
            "name": "USGS Landsat Collection 2 (catalogue only)",
            "source_url": "https://www.usgs.gov/landsat-missions/landsat-collection-2",
            "publisher": "USGS / NASA",
            "licence": "Public domain (USGS; check per product acknowledgement)",
            "attribution": "USGS/NASA Landsat",
            "download_date": None,
            "acquisition_date": None,
            "bounds_wgs84": None,
            "crs": "UTM tiles (per scene)",
            "vertical_reference": "not applicable (optical/thermal surface reflectance)",
            "resolution_m": 30.0,
            "vertical_precision_m": None,
            "format": "GeoTIFF/COG scenes",
            "classification": "historical optical remote sensing (land-cover/environmental conditioning, not 3D truth)",
            "data_type": "multiband",
            "limitations": [
                "NOT downloaded locally",
                "historical imagery is not historical elevation unless explicitly stereo/altimetry derived",
                "30 m optical resolution cannot resolve terrain micro-geomorphology",
            ],
            "checksum_sha256": "",
            "files": [],
            "local_path": None,
            "processing_status": "catalogued",
            "notes": "Historical environmental observation candidate; does not constitute measured landscape elevation history.",
        },
    ]


def default_registry() -> dict[str, Any]:
    entries = catalog_entries()
    return {
        "schema_version": SCHEMA_VERSION,
        "name": "neural-sdf dataset registry",
        "generated": _dt.date.today().isoformat(),
        "entries": entries,
    }


def validate_entry(entry: dict[str, Any]) -> list[str]:
    problems = []
    for f in REQUIRED_FIELDS:
        if f not in entry:
            problems.append(f"missing field '{f}'")
    for f in ("bounds_wgs84", "resolution_m", "vertical_precision_m", "download_date", "acquisition_date"):
        # these may be null when not known, but the key must exist (checked above)
        pass
    if entry.get("processing_status") not in VALID_STATUS:
        problems.append(f"invalid processing_status '{entry.get('processing_status')}'")
    if entry.get("data_type") not in VALID_DATA_TYPES:
        problems.append(f"invalid data_type '{entry.get('data_type')}'")
    cs = entry.get("checksum_sha256", "")
    if cs and (len(cs) != 64 or any(c not in "0123456789abcdef" for c in cs)):
        problems.append("checksum_sha256 must be empty or 64 lowercase hex chars")
    return problems


def validate_registry(manifest: dict[str, Any]) -> list[str]:
    problems = []
    if manifest.get("schema_version") != SCHEMA_VERSION:
        problems.append(f"unsupported registry schema_version {manifest.get('schema_version')}")
    entries = manifest.get("entries")
    if not isinstance(entries, list) or not entries:
        problems.append("registry has no entries")
        return problems
    ids = set()
    for e in entries:
        eid = e.get("id", "<no id>")
        for p in validate_entry(e):
            problems.append(f"{eid}: {p}")
        if eid in ids:
            problems.append(f"duplicate dataset id {eid}")
        ids.add(eid)
    return problems


def registry_path(root: Path | None = None) -> Path:
    return (root or ProjectPaths().root) / "datasets" / "registry.json"


def load_registry(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path else registry_path()
    if not p.exists():
        return default_registry()
    return json.loads(p.read_text(encoding="utf-8"))


def save_registry(manifest: dict[str, Any], path: str | Path | None = None) -> Path:
    p = Path(path) if path else registry_path()
    problems = validate_registry(manifest)
    if problems:
        raise ValueError("invalid registry: " + "; ".join(problems[:5]))
    write_json(p, manifest)
    return p


def get_entry(manifest: dict[str, Any], dataset_id: str) -> dict[str, Any]:
    for e in manifest["entries"]:
        if e["id"] == dataset_id:
            return e
    raise KeyError(f"dataset not found in registry: {dataset_id}")


def combined_checksum(files: list[dict[str, Any]]) -> str:
    """Order-independent digest of file checksums."""
    import hashlib

    h = hashlib.sha256()
    for f in sorted(files, key=lambda x: x["name"]):
        h.update(f"{f['name']}:{f['sha256']}\n".encode())
    return h.hexdigest()


def import_files_into_cache(
    manifest: dict[str, Any],
    dataset_id: str,
    source_files: list[tuple[str, str | Path]],
    cache_root: Path | None = None,
    *,
    copy: bool = True,
    force_copy: bool = False,
) -> dict[str, Any]:
    """Copy local source files into datasets/cache/raw/<dataset>/ and record
    their sizes and SHA-256 checksums in the registry entry.  Source files are
    only ever read."""
    root = ProjectPaths().root
    entry = get_entry(manifest, dataset_id)
    if entry.get("processing_status") == "catalogued" and entry.get("local_path") is None:
        raise ValueError(f"dataset {dataset_id} is catalogued only; set an explicit local path/approval first")
    rel_dir = entry.get("local_path") or f"datasets/cache/raw/{dataset_id}"
    dest_dir = (cache_root or root) / rel_dir
    dest_dir.mkdir(parents=True, exist_ok=True)
    recorded: list[dict[str, Any]] = []
    for name, src in source_files:
        src_path = Path(src)
        if not src_path.exists():
            raise FileNotFoundError(f"source file missing: {src_path}")
        dest = dest_dir / name
        if copy:
            if force_copy or not dest.exists() or dest.stat().st_size != src_path.stat().st_size \
                    or file_sha256(dest) != file_sha256(src_path):
                shutil.copy2(src_path, dest)
            target = dest
        else:
            target = src_path
        recorded.append({
            "name": name,
            "bytes": target.stat().st_size,
            "sha256": file_sha256(target),
            "cache_path": rel_dir + "/" + name,
        })
    entry["files"] = recorded
    entry["checksum_sha256"] = combined_checksum(recorded)
    if source_files:
        entry["download_date"] = entry.get("download_date") if entry.get("download_date") not in (None, "", "unknown (present before project import)") else _dt.date.today().isoformat()
    if entry["processing_status"] in ("available_local", "catalogued"):
        entry["processing_status"] = "imported"
    return entry


def verify_checksums(manifest: dict[str, Any], root: Path | None = None, only_available: bool = True) -> list[str]:
    root = root or ProjectPaths().root
    problems: list[str] = []
    for e in manifest["entries"]:
        if e.get("processing_status") == "catalogued":
            continue
        if not e.get("files"):
            if only_available and e.get("processing_status") != "catalogued":
                problems.append(f"{e['id']}: no imported files recorded")
            continue
        for f in e["files"]:
            p = root / f["cache_path"]
            if not p.exists():
                problems.append(f"{e['id']}: missing cached file {f['cache_path']}")
                continue
            actual = file_sha256(p)
            if actual != f["sha256"]:
                problems.append(f"{e['id']}: checksum mismatch for {f['name']}")
    return problems


def entry_summary(manifest: dict[str, Any]) -> str:
    lines = []
    for e in manifest["entries"]:
        files = len(e.get("files", []))
        lines.append(f"{e['id']:28s} {e['data_type']:7s} {e['processing_status']:14s} files={files} res={e.get('resolution_m')} m")
    return "\n".join(lines)


def require_local_dataset(manifest: dict[str, Any], dataset_id: str) -> tuple[dict[str, Any], list[Path]]:
    """Return the entry and local cached file paths, verifying checksums."""
    root = ProjectPaths().root
    entry = get_entry(manifest, dataset_id)
    if entry.get("processing_status") == "catalogued" or not entry.get("files"):
        raise FileNotFoundError(f"dataset '{dataset_id}' is not imported locally (status: {entry.get('processing_status')})")
    paths = []
    for f in entry["files"]:
        p = root / f["cache_path"]
        if not p.exists():
            raise FileNotFoundError(f"cached file missing: {p}")
        if file_sha256(p) != f["sha256"]:
            raise ValueError(f"checksum mismatch for cached file {p}")
        paths.append(p)
    return entry, paths
