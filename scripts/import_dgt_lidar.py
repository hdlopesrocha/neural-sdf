#!/usr/bin/env python3
"""Explicit workflow for importing Portuguese DGT mainland LiDAR products.

This never runs at application startup.  The user selects geographic bounds,
source products (LAZ / MDT / MDS), resolution, tile catalogue and maximum
download size; the tool validates the request against the DGT access limit
(~200 km^2 per block), plans intersecting tiles, enforces the download cap and
records provenance/checksums.  No real product is downloaded automatically.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from terrain_learning.datasets.dgt_lidar import (  # noqa: E402
    DGT_PRODUCTS, DGT_SOURCE_URL, DGT_STAC_API, DgtImportRequest, execute_dgt_import,
    plan_dgt_import, search_dgt_stac,
)


def main() -> int:
    p = argparse.ArgumentParser(description="Explicit DGT LiDAR partial/tiled import planner")
    p.add_argument("--bounds-wgs84", nargs=4, type=float, metavar=("LON_MIN", "LAT_MIN", "LON_MAX", "LAT_MAX"))
    p.add_argument("--bounds-utm", nargs=4, type=float, metavar=("E_MIN", "N_MIN", "E_MAX", "N_MAX"))
    p.add_argument("--epsg", type=int, default=None, help="CRS of --bounds-utm / processing target (explicit)")
    p.add_argument("--vertical-reference", default=None)
    p.add_argument("--products", nargs="+", default=["MDT"], choices=sorted(DGT_PRODUCTS))
    p.add_argument("--resolution", type=float, default=2.0, help="0.5 or 2.0 m for MDT/MDS")
    p.add_argument("--max-download-mb", type=float, default=250.0,
                   help="explicit maximum download size in MiB (required)")
    p.add_argument("--max-area-km2", type=float, default=200.0)
    p.add_argument("--catalog", default=None, help="local JSON tile catalogue; or omit with --stac to query the public DGT CDD STAC API")
    p.add_argument("--stac", action="store_true", help="query the public DGT CDD STAC catalog for intersecting tiles (downloads still require CDD login)")
    p.add_argument("--auth-cookie", default=None, help="optional authenticated DGT CDD session cookie for downloads (or env DGT_CDD_COOKIE)")
    p.add_argument("--auth-cookie-file", default=None, help="file containing an authenticated DGT CDD session cookie")
    p.add_argument("--destination", default=None)
    p.add_argument("--execute", action="store_true", help="download/copy selected tiles (otherwise plan only)")
    p.add_argument("--dry-run", action="store_true", help="with --execute: show what would be fetched")
    p.add_argument("--plan-out", default=None)
    args = p.parse_args()
    req = DgtImportRequest(
        bounds_wgs84=tuple(args.bounds_wgs84) if args.bounds_wgs84 else None,
        bounds_utm=tuple(args.bounds_utm) if args.bounds_utm else None,
        products=tuple(p.upper() for p in args.products), resolution_m=args.resolution,
        max_download_bytes=int(args.max_download_mb * 1024 * 1024),
        max_area_km2=args.max_area_km2, epsg=args.epsg,
        vertical_reference=args.vertical_reference, destination=args.destination,
    )
    try:
        req.validate()
        if args.stac or not args.catalog:
            if not args.bounds_wgs84:
                raise ValueError("--stac requires --bounds-wgs84 for catalog search")
            catalog, meta = search_dgt_stac(tuple(args.bounds_wgs84), products=tuple(p.upper() for p in args.products),
                                            resolution_m=args.resolution, limit=200)
            print(f"STAC search: {len(catalog)} tile(s) from {DGT_STAC_API}/search ({meta.get('note')})")
        else:
            catalog = json.loads(Path(args.catalog).read_text(encoding="utf-8"))
        plan = plan_dgt_import(req, catalog)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.plan_out:
        Path(args.plan_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.plan_out).write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(f"DGT source: {DGT_SOURCE_URL}")
    print(f"Plan: {plan['tile_count']} tile(s), {plan['file_count']} file(s), "
          f"{plan['estimated_bytes']} bytes (cap {plan['request']['max_download_bytes']}), area {plan['request']['area_km2_estimate']:.2f} km^2")
    for f in plan["selected_files"]:
        print(f"  {f['tile_id']}: {f['product']} res={f['resolution_m']} size={f.get('size_bytes')} url={f.get('url') or f.get('source_path') or f.get('path')}")
    print(f"Licence: {plan['licence']}. Attribution: {plan['attribution']}")
    if args.execute:
        try:
            cookie = args.auth_cookie
            if cookie is None and args.auth_cookie_file:
                cookie = Path(args.auth_cookie_file).read_text(encoding="utf-8").strip()
            prov = execute_dgt_import(plan, args.destination, dry_run=args.dry_run, auth_cookie=cookie)
        except Exception as exc:
            print(f"import error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(prov, indent=2))
    else:
        print("planning only; rerun with --execute for the explicit import")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
