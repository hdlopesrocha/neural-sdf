"""Geographic train/validation/test regions and leakage prevention.

Splits are whole geographic regions (6 km x 6 km, 200x200 cells at 30 m) from
different parts of Madeira, a second island (Porto Santo) and a different
source/zone (Lisbon EU-DEM).  No random redistribution of neighbouring samples
is allowed; the checker rejects overlapping boxes or samples assigned to more
than one split.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from ..config import ProjectPaths

SCHEMA_VERSION = 1
DEFAULT_PIXEL_SIZE = 30.0

# Boxes are target-CRS (UTM) metres: (E_min, N_min, E_max, N_max).
REGIONS: list[dict[str, Any]] = [
    {
        "id": "madeira_central", "name": "Madeira central massif",
        "source_id": "madeira_copernicus_glo30", "epsg": 32628,
        "bounds_utm": [315000.0, 3623000.0, 321000.0, 3629000.0],
        "split": "train", "pixel_size_m": DEFAULT_PIXEL_SIZE,
        "note": "High central massif: ridges, cliffs and valleys (396-1847 m).",
    },
    {
        "id": "madeira_west", "name": "Madeira western highlands",
        "source_id": "madeira_copernicus_glo30", "epsg": 32628,
        "bounds_utm": [303000.0, 3623000.0, 309000.0, 3629000.0],
        "split": "validation", "pixel_size_m": DEFAULT_PIXEL_SIZE,
        "note": "Western plateau/highlands, disjoint from central.",
    },
    {
        "id": "madeira_east", "name": "Madeira eastern hills and coast",
        "source_id": "madeira_copernicus_glo30", "epsg": 32628,
        "bounds_utm": [328000.0, 3615000.0, 334000.0, 3621000.0],
        "split": "test", "pixel_size_m": DEFAULT_PIXEL_SIZE,
        "note": "Unseen geographic region inside the training source.",
    },
    {
        "id": "porto_santo", "name": "Porto Santo island",
        "source_id": "madeira_copernicus_glo30", "epsg": 32628,
        "bounds_utm": [370000.0, 3655000.0, 376000.0, 3661000.0],
        "split": "test_unseen", "pixel_size_m": DEFAULT_PIXEL_SIZE,
        "note": "Separate island ~50 km away, unseen geography, lower relief.",
    },
    {
        "id": "lisbon_nw", "name": "Lisbon north-west hills",
        "source_id": "lisbon_eudem_v11", "epsg": 32629,
        "bounds_utm": [474000.0, 4294000.0, 480000.0, 4300000.0],
        "split": "test_source", "pixel_size_m": DEFAULT_PIXEL_SIZE,
        "note": "Different elevation source and UTM zone (EU-DEM 25 m resampled to 30 m).",
    },
]
REGIONS_BY_ID = {r["id"]: r for r in REGIONS}


def split_manifest() -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "regions": REGIONS}


def write_split_manifest(path: str | Path | None = None) -> Path:
    p = Path(path) if path else ProjectPaths().datasets_dir / "splits.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(split_manifest(), indent=2) + "\n", encoding="utf-8")
    return p


def get_region(region_id: str) -> dict[str, Any]:
    if region_id not in REGIONS_BY_ID:
        raise KeyError(f"unknown region: {region_id}")
    return REGIONS_BY_ID[region_id]


def boxes_overlap(a: Sequence[float], b: Sequence[float]) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def check_region_disjointness(regions: Iterable[dict[str, Any]] | None = None) -> list[str]:
    """Return a list of violations (empty == disjoint).  Regions with the same
    EPSG are checked in projected space; mixed CRS regions belong to different
    countries/zones and are checked by id only."""
    regs = list(regions if regions is not None else REGIONS)
    problems: list[str] = []
    for i in range(len(regs)):
        for j in range(i + 1, len(regs)):
            a, b = regs[i], regs[j]
            if a["epsg"] != b["epsg"]:
                continue
            if boxes_overlap(a["bounds_utm"], b["bounds_utm"]):
                problems.append(f"regions overlap: {a['id']} and {b['id']}")
    return problems


def split_of_utm(epsg: int, easting: float, northing: float) -> str | None:
    for r in REGIONS:
        if r["epsg"] != epsg:
            continue
        e0, n0, e1, n1 = r["bounds_utm"]
        if e0 <= easting <= e1 and n0 <= northing <= n1:
            return r["split"]
    return None


def region_of_utm(epsg: int, easting: float, northing: float) -> str | None:
    for r in REGIONS:
        if r["epsg"] != epsg:
            continue
        e0, n0, e1, n1 = r["bounds_utm"]
        if e0 <= easting <= e1 and n0 <= northing <= n1:
            return r["id"]
    return None


def validate_region_samples(regions: np.ndarray, splits: np.ndarray) -> list[str]:
    """Each sample id must map to exactly one region and one split."""
    problems: list[str] = []
    seen: dict[str, str] = {}
    for rid, sp in zip(regions.tolist(), splits.tolist()):
        if rid in seen and seen[rid] != sp:
            problems.append(f"region {rid} appears in multiple splits")
        seen[rid] = sp
    return problems


def check_sample_split_isolation(region: np.ndarray, split: np.ndarray,
                                 expected_region_split: dict[str, str] | None = None) -> None:
    """Raise if any region id is associated with more than one split or if a
    region's split differs from the manifest."""
    mapping = expected_region_split or {r["id"]: r["split"] for r in REGIONS}
    pairs: dict[str, set[str]] = {}
    for r, s in zip(np.asarray(region).tolist(), np.asarray(split).tolist()):
        pairs.setdefault(str(r), set()).add(str(s))
    for r, ss in pairs.items():
        if len(ss) != 1:
            raise AssertionError(f"region {r} spans multiple splits: {sorted(ss)}")
        if r in mapping and next(iter(ss)) != mapping[r]:
            raise AssertionError(f"region {r} has split {next(iter(ss))}, manifest says {mapping[r]}")


if __name__ == "__main__":
    p = write_split_manifest()
    print(f"wrote {p}; violations: {check_region_disjointness()}")
