#!/usr/bin/env python3
"""Render a landscape by ray-marching a learned TSLM SDF with bin/tsl-render.

The native renderer sphere-traces the model's signed distance field directly
(no height grid and no dataset access): geometry is the zero level set of the
learned field, normals are SDF gradients, shadows are SDF sphere-traced toward
the sun and ambient occlusion probes the SDF along the surface normal.  This
script wraps the tool, converts the PPM output to PNG and writes a JSON sidecar
recording model hash, camera, sun, ray-marching counters and timings.

Usage:
  PYTHONPATH=python python3 scripts/render_landscape.py \
      --model results/benchmark_full/baseline/model.tslm \
      --preset hero --out renders/landscape_neural_sdf.png
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PRESETS = {
    # broad vista toward the central massif from the south shoulder
    "hero": dict(width=1280, height=720, ss=2, eye_xz="1000,5350", clearance=470,
                 target="3300,1250,2600", fov=46, sun_az=270, sun_el=18, exposure=1.0),
    # low golden-hour light along the eastern ridge
    "ridge": dict(width=1280, height=720, ss=2, eye_xz="4600,1100", clearance=380,
                  target="2900,1400,3000", fov=50, sun_az=265, sun_el=17, exposure=1.08),
    # quick preview
    "preview": dict(width=480, height=270, ss=1, eye_xz="1000,5350", clearance=470,
                    target="3300,1250,2600", fov=46, sun_az=270, sun_el=18, exposure=1.0),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="path to .tslm model")
    ap.add_argument("--out", required=True, help="output PNG path")
    ap.add_argument("--preset", choices=sorted(PRESETS), default=None)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--ss", type=int, default=None, help="supersampling factor per axis")
    ap.add_argument("--fov", type=float, default=None)
    ap.add_argument("--eye", default=None, help="absolute camera x,y,z")
    ap.add_argument("--eye-xz", default=None, help="camera x,z; height from SDF + clearance")
    ap.add_argument("--clearance", type=float, default=None)
    ap.add_argument("--target", default=None, help="look-at x,y,z")
    ap.add_argument("--sun-az", type=float, default=None)
    ap.add_argument("--sun-el", type=float, default=None)
    ap.add_argument("--fog", type=float, default=None)
    ap.add_argument("--exposure", type=float, default=None)
    ap.add_argument("--clouds", type=float, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--step-scale", type=float, default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--keep-ppm", action="store_true")
    args = ap.parse_args()

    cfg = dict(PRESETS[args.preset]) if args.preset else {}
    # explicit arguments override preset values
    for key, val in vars(args).items():
        if key in ("model", "out", "preset", "keep_ppm") or val is None:
            continue
        cfg[key] = val
    cfg.setdefault("width", 1280)
    cfg.setdefault("height", 720)
    cfg.setdefault("ss", 1)

    tool = ROOT / "bin" / "tsl-render"
    if not tool.exists():
        print(f"missing {tool}; run `make -j8 all` first", file=sys.stderr)
        return 2
    model = Path(args.model).resolve()
    out_png = Path(args.out)
    if not out_png.is_absolute():
        out_png = (ROOT / out_png).resolve()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_ppm = out_png.with_suffix(".ppm")

    cmd = [str(tool), str(model), "--out", str(out_ppm),
           "--width", str(cfg["width"]), "--height", str(cfg["height"]), "--ss", str(cfg["ss"])]
    def add(flag: str, key: str) -> None:
        if key in cfg and cfg[key] is not None:
            cmd.extend([flag, str(cfg[key])])
    add("--fov", "fov")
    if cfg.get("eye"):
        cmd.extend(["--eye", str(cfg["eye"])])
    if cfg.get("eye_xz"):
        cmd.extend(["--eye-xz", str(cfg["eye_xz"])])
    add("--clearance", "clearance")
    add("--target", "target")
    add("--sun-az", "sun_az")
    add("--sun-el", "sun_el")
    add("--fog", "fog")
    add("--exposure", "exposure")
    add("--clouds", "clouds")
    add("--max-steps", "max_steps")
    add("--step-scale", "step_scale")
    add("--threads", "threads")

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
        return proc.returncode
    from PIL import Image
    img = Image.open(out_ppm)
    img.save(out_png, optimize=True)
    if not args.keep_ppm:
        out_ppm.unlink(missing_ok=True)

    stderr = proc.stderr
    stats: dict = {}
    m = re.search(r"wrote .* in ([\d.]+)s; rays=(\d+) hits=([\d.]+)% primary evals=(\d+) "
                  r"avg primary steps/ray=([\d.]+) total model evals=(\d+)", stderr)
    if m:
        stats = {"render_seconds": float(m.group(1)), "rays": int(m.group(2)), "hit_fraction_pct": float(m.group(3)),
                 "primary_evals": int(m.group(4)), "avg_primary_steps_per_ray": float(m.group(5)),
                 "total_model_evals": int(m.group(6))}
    em = re.search(r"camera eye \(([-\d.]+), ([-\d.]+), ([-\d.]+)\) target \(([-\d.]+), ([-\d.]+), ([-\d.]+)\) "
                   r"fov ([\d.]+) deg; sun az ([\d.]+) el ([\d.]+)", stderr)
    camera = None
    if em:
        vals = [float(x) for x in em.groups()]
        camera = {"eye": vals[0:3], "target": vals[3:6], "fov_deg": vals[6], "sun_az_deg": vals[7], "sun_el_deg": vals[8]}
    # read model metadata via the native inspector if available
    meta = {"out_png": str(out_png), "width": img.width, "height": img.height, "supersampling": cfg["ss"],
            "model": str(model), "model_sha256": sha256_file(model), "model_bytes": model.stat().st_size,
            "renderer": "tsl-render (direct SDF sphere tracing: SDF-gradient normals, SDF sun shadows, SDF AO)",
            "command": cmd, "config": cfg, "wall_seconds": wall, "stats": stats, "camera": camera,
            "stderr": stderr.strip().splitlines(), "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out_png.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {out_png} ({img.width}x{img.height}, ss={cfg['ss']}) in {wall:.1f}s")
    if stats:
        print(f"  rays={stats['rays']} hits={stats['hit_fraction_pct']}% "
              f"avg primary steps/ray={stats['avg_primary_steps_per_ray']} "
              f"model evals={stats['total_model_evals']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
