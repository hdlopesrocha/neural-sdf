#!/usr/bin/env python3
"""Reproducible ray-marching benchmarks: CPU single/multi thread, Vulkan
inference and full Vulkan GPU rendering at 1280x720 and 1920x1080.

Uses a deterministic neural fixture and fixed camera so CPU, Vulkan inference
and full-GPU renderer measurements are comparable.  Reports actual recorded
timings (mean/median/P95), rays/s, steps/ray, neural evaluations/ray, memory
and the renderer backend; no performance number is estimated.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "tests/python/fixtures/tiny_plane.tslm"
COARSE = ROOT / "tests/python/fixtures/tiny_plane_coarse.tslm"
TOOL = ROOT / "bin/tsl-render"
RUN = ROOT / "bin/tsl-run"
EYE = "20,80,-20"
TARGET = "50,15,50"


def stats(vals):
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0:
        return {"count": 0, "mean": None, "median": None, "p95": None, "min": None, "max": None}
    return {"count": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)),
            "p95": float(np.percentile(a, 95)), "min": float(a.min()), "max": float(a.max())}


def run_cpu(width, height, threads, repeats, max_steps):
    frames = []
    records = []
    with tempfile.TemporaryDirectory() as td:
        for rep in range(repeats):
            out = Path(td) / f"cpu_{width}_{height}_{threads}_{rep}.ppm"
            cmd = [str(TOOL), str(MODEL), "--out", str(out), "--width", str(width), "--height", str(height),
                   "--eye", EYE, "--target", TARGET, "--max-steps", str(max_steps),
                   "--threads", str(threads)]
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
            wall = time.perf_counter() - t0
            if proc.returncode != 0:
                raise RuntimeError("CPU render failed: " + proc.stderr[-500:])
            err = proc.stderr
            m = re.search(r"in ([0-9.]+)s; rays=(\d+) hits=([0-9.]+)%.*?primary evals=(\d+) avg primary steps/ray=([0-9.]+) total model evals=(\d+)", err)
            if not m:
                raise RuntimeError("cannot parse CPU renderer output: " + err[-500:])
            render_s = float(m.group(1)); rays = int(m.group(2)); hits = float(m.group(3))
            primary_evals = int(m.group(4)); avg_steps = float(m.group(5)); total_evals = int(m.group(6))
            frames.append(render_s * 1000.0)
            records.append({
                "render_seconds": render_s, "process_wall_seconds": wall,
                "rays": rays, "hit_fraction": hits / 100.0,
                "primary_evals": primary_evals, "avg_primary_steps_per_ray": avg_steps,
                "total_model_evals": total_evals,
                "avg_neural_evals_per_ray_including_shading": total_evals / max(rays, 1),
            })
    tinternal = stats(frames)
    mean_s = tinternal["mean"] / 1000.0
    return {
        "backend": "cpu_reference", "resolution": [width, height], "threads": threads,
        "repeats": repeats, "frame_times_ms": stats(frames),
        "render_seconds": [r["render_seconds"] for r in records],
        "process_wall_seconds": [r["process_wall_seconds"] for r in records],
        "avg_ms": tinternal["mean"], "median_ms": tinternal["median"], "p95_ms": tinternal["p95"],
        "fps": 1000.0 / tinternal["mean"] if tinternal["mean"] else None,
        "rays_per_second": (width * height) / mean_s if mean_s else None,
        "avg_primary_steps_per_ray": float(np.mean([r["avg_primary_steps_per_ray"] for r in records])),
        "avg_neural_evals_per_ray": float(np.mean([r["avg_neural_evals_per_ray_including_shading"] for r in records])),
        "hit_fraction": float(np.mean([r["hit_fraction"] for r in records])),
        "primary_field_evaluations": int(np.mean([r["primary_evals"] for r in records])),
        "total_model_evaluations": int(np.mean([r["total_model_evals"] for r in records])),
    }


def run_vulkan(width, height, max_steps, frames, coarse_mode, lod_near=0.0, lod_far=0.0,
               lod_octree=None):
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "gpu.ppm"
        bj = Path(td) / "bench.json"
        cmd = [str(TOOL), str(MODEL), "--backend", "vulkan", "--out", str(out),
               "--width", str(width), "--height", str(height), "--eye", EYE, "--target", TARGET,
               "--max-steps", str(max_steps), "--bench-frames", str(frames), "--bench-json", str(bj)]
        if coarse_mode:
            cmd += ["--coarse", str(COARSE)]
            if lod_near > 0:
                cmd += ["--lod-near", str(lod_near), "--lod-far", str(lod_far)]
        if lod_octree is not None:
            cmd += ["--lod-octree", str(lod_octree), "--lod-grid", "8"]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        if proc.returncode != 0:
            raise RuntimeError("Vulkan render failed: " + proc.stderr[-800:])
        data = json.loads(bj.read_text())
        data["resolution"] = [width, height]
        data["max_steps"] = max_steps
        data["_stdout_present"] = bool(proc.stdout)
        return data


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "results/raymarch_benchmark.json"))
    p.add_argument("--md", default=str(ROOT / "results/raymarch_benchmark.md"))
    p.add_argument("--resolutions", nargs="+", default=["1280x720", "1920x1080"])
    p.add_argument("--cpu-repeats", type=int, default=2)
    p.add_argument("--gpu-frames", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--skip-cpu", action="store_true")
    p.add_argument("--skip-gpu", action="store_true")
    p.add_argument("--inference-points", type=int, default=4096)
    p.add_argument("--inference-repeats", type=int, default=5)
    args = p.parse_args()
    resolutions = [tuple(int(v) for v in r.lower().split("x")) for r in args.resolutions]
    result = {
        "model": str(MODEL), "coarse_model": str(COARSE), "camera": {"eye": EYE, "target": TARGET},
        "max_steps": args.max_steps,
        "note": ("CPU renderer is sphere tracing with sign-change bisection and CPU SDF shading; "
                 "Vulkan GPU renderer evaluates the full pipeline in one compute dispatch "
                 "(no per-ray CPU transfers); neural evaluations include shadows/AO/normals where reported."),
        "cpu_memory_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "timing_started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    # Vulkan inference and native CPU benchmark
    if RUN.exists():
        cmd = [str(RUN), "bench", str(MODEL), "--points", str(args.inference_points),
               "--repeats", str(args.inference_repeats), "--vulkan"]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if proc.returncode == 0:
            try:
                result["vulkan_inference"] = json.loads(proc.stdout)
            except Exception:
                result["vulkan_inference"] = {"error": proc.stdout[-500:]}
        else:
            result["vulkan_inference"] = {"error": proc.stderr[-500:]}
    threads_multi = max(1, min(os.cpu_count() or 1, 64))
    cpu_results = {}
    if not args.skip_cpu:
        for w, h in resolutions:
            key = f"{w}x{h}"
            cpu_results[key] = {
                "single_thread": run_cpu(w, h, 1, args.cpu_repeats, args.max_steps),
                "multi_thread": run_cpu(w, h, threads_multi, args.cpu_repeats, args.max_steps),
            }
    result["cpu"] = cpu_results
    gpu_results = {}
    if not args.skip_gpu and TOOL.exists():
        for w, h in resolutions:
            key = f"{w}x{h}"
            gpu_results[key] = {}
            try:
                gpu_results[key]["single_model"] = run_vulkan(w, h, args.max_steps, args.gpu_frames, False)
            except Exception as exc:
                gpu_results[key]["single_model"] = {"error": str(exc)}
        # multiple LoD configurations at 720p (first resolution) and fused at 1080p
        w0, h0 = resolutions[0]
        try:
            gpu_results[f"{w0}x{h0}"]["fused_fine_coarse_lod_narrow"] = run_vulkan(
                w0, h0, args.max_steps, args.gpu_frames, True, 10.0, 150.0)
        except Exception as exc:
            gpu_results[f"{w0}x{h0}"]["fused_fine_coarse_lod_narrow"] = {"error": str(exc)}
        octree_fixture = ROOT / "tests/python/fixtures/tiny_plane_octree.tslo"
        if octree_fixture.exists():
            try:
                gpu_results[f"{w0}x{h0}"]["fused_spatial_octree_lod"] = run_vulkan(
                    w0, h0, args.max_steps, args.gpu_frames, True, lod_octree=octree_fixture)
            except Exception as exc:
                gpu_results[f"{w0}x{h0}"]["fused_spatial_octree_lod"] = {"error": str(exc)}
        if len(resolutions) > 1:
            w1, h1 = resolutions[1]
            try:
                gpu_results[f"{w1}x{h1}"]["fused_fine_coarse_lod_wide"] = run_vulkan(
                    w1, h1, args.max_steps, max(1, args.gpu_frames - 1), True, 30.0, 400.0)
            except Exception as exc:
                gpu_results[f"{w1}x{h1}"]["fused_fine_coarse_lod_wide"] = {"error": str(exc)}
    result["gpu"] = gpu_results
    result["cpu_memory_peak_rss_mib_end"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    # markdown summary
    lines = ["# Ray-marching benchmark", "", f"Model: `{MODEL}`; camera eye {EYE} target {TARGET}; max steps {args.max_steps}", ""]
    lines += ["| backend / config | resolution | frames | mean ms | median ms | p95 ms | FPS | rays/s | steps/ray | neural evals/ray | hit fraction |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for res_key, cfgs in cpu_results.items():
        for name, r in cfgs.items():
            lines.append(f"| CPU {name} ({r['threads']} threads) | {res_key} | {r['frame_times_ms']['count']} | "
                         f"{r['avg_ms']:.1f} | {r['median_ms']:.1f} | {r['p95_ms']:.1f} | {r['fps']:.2f} | "
                         f"{r['rays_per_second']:.0f} | {r['avg_primary_steps_per_ray']:.1f} | {r['avg_neural_evals_per_ray']:.1f} | {r['hit_fraction']:.3f} |")
    for res_key, cfgs in gpu_results.items():
        for name, r in cfgs.items():
            if "error" in r:
                lines.append(f"| Vulkan {name} | {res_key} | - | error: {r['error'][:80]} | | | | | | | |")
                continue
            lines.append(f"| Vulkan {name} | {res_key} | {len(r.get('frames_ms', []))} | "
                         f"{r.get('avg_ms', 0):.1f} | {r.get('median_ms', 0):.1f} | {r.get('p95_ms', 0):.1f} | "
                         f"{r.get('fps', 0):.2f} | {r.get('rays_per_second', 0):.0f} | "
                         f"{r.get('avg_primary_steps_per_ray', 0):.1f} | {r.get('avg_neural_evals_per_ray', 0):.1f} | {r.get('hit_fraction', 0):.3f} |")
    if "vulkan_inference" in result and "vulkan" in result["vulkan_inference"]:
        vi = result["vulkan_inference"]["vulkan"]
        lines += ["", "## Neural inference (native CPU vs Vulkan compute)", "",
                  f"- CPU: {result['vulkan_inference'].get('cpu_us_per_point', float('nan')):.4f} us/point; "
                  f"Vulkan: {vi.get('gpu_us_per_point', float('nan')):.4f} us/point; "
                  f"GPU device: {vi.get('device')}; max |GPU-CPU| {vi.get('max_abs_diff_vs_cpu', float('nan')):.2e}"]
    lines += ["", "Notes: CPU timings exclude process startup only via the renderer's internal timer and include renderer "
              "calibration/first-frame setup; Vulkan timings exclude the warm-up/first frame and report actual timed dispatches "
              "from the GPU pipeline.  GPU memory reported is host-visible renderer buffer allocation on this integrated GPU."]
    Path(args.md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "md": str(args.md), "gpu": gpu_results}, indent=2)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
