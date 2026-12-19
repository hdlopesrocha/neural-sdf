#!/usr/bin/env python3
"""Import real geospatial assets from the existing vulkan-engine repository
(read-only) into terrain-sdf-learning's cache and prepare all regions.

Usage:
    PYTHONPATH=python python3 scripts/import_datasets.py [--force] [--engine-dir PATH]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from terrain_learning.datasets.prepare import import_local_assets, prepare_all_regions  # noqa: E402
from terrain_learning.datasets.registry import load_registry, verify_checksums  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine-dir", default=None)
    ap.add_argument("--force", action="store_true", help="re-import and re-warp everything")
    ap.add_argument("--raw-only", action="store_true", help="only copy raw assets; do not warp regions")
    args = ap.parse_args()
    import_local_assets(args.engine_dir, force=args.force)
    manifest = load_registry()
    problems = verify_checksums(manifest)
    if problems:
        print("checksum problems:", *problems, sep="\n  ")
        return 1
    if not args.raw_only:
        summary = prepare_all_regions(force=args.force)
        for rid, st in summary.items():
            print(f"{rid:18s} {st['width']}x{st['height']} px={st['pixel_size_m']} m "
                  f"valid={st['valid_fraction']:.3f} range={st['min_m']:.1f}..{st['max_m']:.1f} m mean={st['mean_m']:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
