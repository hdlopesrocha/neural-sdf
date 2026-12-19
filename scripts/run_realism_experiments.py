#!/usr/bin/env python3
"""Run the controlled terrain-realism experiments A--G and write artifacts."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from terrain_learning.evaluation.realism import run_controlled_comparison  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="Controlled terrain realism experiments A-G")
    p.add_argument("--region", default="madeira_central")
    p.add_argument("--out-dir", default=str(ROOT / "results" / "realism"))
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=384)
    p.add_argument("--distillation-steps", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-distillation", action="store_true")
    args = p.parse_args()
    res = run_controlled_comparison(
        region_id=args.region, out_dir=args.out_dir, steps=args.steps,
        batch_size=args.batch_size, distillation_steps=args.distillation_steps,
        seed=args.seed, include_distillation=not args.no_distillation,
    )
    print(json.dumps({
        "out_dir": str(Path(args.out_dir)),
        "budget": res["budget"],
        "total_seconds": res["total_seconds"],
        "experiments": {k: {
            "val_wmae_m": v["validation_samples"].get("weighted_mae_m"),
            "height_mae_m": v["heightfield_val_block"].get("height_mae_m"),
            "height_rmse_m": v["heightfield_val_block"].get("height_rmse_m"),
        } for k, v in res["results"].items()},
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
