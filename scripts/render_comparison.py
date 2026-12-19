#!/usr/bin/env python3
"""Render the same landscape from several learned TSLM models via SDF ray-marching.

Each model is ray-marched directly with bin/tsl-render from an identical camera,
sun and atmosphere, so the panels compare what each learned representation
generates.  Produces individual PNGs plus a labelled contact sheet.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "renders"


def run(model: Path, out_png: Path, width: int, height: int, ss: int, threads: int) -> dict:
    ppm = out_png.with_suffix(".ppm")
    cmd = [
        str(ROOT / "bin" / "tsl-render"), str(model), "--out", str(ppm),
        "--width", str(width), "--height", str(height), "--ss", str(ss), "--threads", str(threads),
        "--eye-xz", "1000,5350", "--clearance", "470", "--target", "3300,1250,2600",
        "--fov", "46", "--sun-az", "270", "--sun-el", "18", "--exposure", "1.0",
        "--max-steps", "2400", "--step-scale", "0.75",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"tsl-render failed for {model}: {proc.stderr[-500:]}")
    img = Image.open(ppm)
    img.save(out_png, optimize=True)
    ppm.unlink(missing_ok=True)
    return {"model": str(model.relative_to(ROOT)), "png": str(out_png.relative_to(ROOT)),
            "seconds": round(time.perf_counter() - t0, 2), "log": proc.stderr.strip().splitlines()}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "comparison"
    tmp.mkdir(exist_ok=True)
    specs = [
        ("neural_baseline", "Neural SDF baseline (Fourier MLP, 10,945 params)", ROOT / "results/benchmark_full/baseline/model.tslm"),
        ("symbolic_graph", "Symbolic grammar SDF graph (75 params)", ROOT / "results/benchmark_full/grammar/symbolic.tslm"),
        ("hybrid", "Hybrid graph + bounded residual (6,460 params)", ROOT / "results/benchmark_full/hybrid/hybrid.tslm"),
        ("evolution_best", "Evolution champion g01-i02 (max accuracy)", ROOT / "results/benchmark_full/evolution/models/g01-i02.tslm"),
    ]
    width, height, ss = 640, 360, 1
    panels: list[tuple[str, Path]] = []
    records = []
    for key, label, model in specs:
        if not model.exists():
            print(f"missing model {model}; skipping", file=sys.stderr)
            continue
        out_png = tmp / f"landscape_{key}.png"
        print(f"ray-marching {key}: {model}", flush=True)
        rec = run(model, out_png, width, height, ss, threads=8)
        rec.update({"key": key, "label": label})
        records.append(rec)
        panels.append((label, out_png))
    if not panels:
        print("no models rendered", file=sys.stderr)
        return 1
    # contact sheet 2x2 with labels
    pad = 10
    label_h = 30
    cols = 2
    rows = (len(panels) + cols - 1) // cols
    W = cols * width + (cols + 1) * pad
    H = rows * (height + label_h) + (rows + 1) * pad
    canvas = Image.new("RGB", (W, H), (14, 18, 26))
    draw = ImageDraw.Draw(canvas)
    for i, (label, png) in enumerate(panels):
        r, c = divmod(i, cols)
        x = pad + c * (width + pad)
        y = pad + r * (height + label_h + pad)
        draw.text((x + 4, y + 8), label, fill=(238, 240, 244))
        canvas.paste(Image.open(png).convert("RGB"), (x, y + label_h))
    sheet = OUT / "landscape_comparison.png"
    canvas.save(sheet, optimize=True)
    meta = {"protocol": {
        "renderer": "bin/tsl-render: direct SDF sphere tracing (no height grid, no dataset reads)",
        "camera": {"eye_xz": [1000, 5350], "clearance_m": 470, "target": [3300, 1250, 2600], "fov_deg": 46},
        "sun": {"az_deg": 270, "el_deg": 18}, "exposure": 1.0, "resolution": [width, height], "ss": ss},
        "panels": records, "contact_sheet": str(sheet.relative_to(ROOT)),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (OUT / "landscape_comparison.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {sheet}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
