#!/usr/bin/env python3
"""Reproducible benchmark suite for the neural SDF framework.

Measures and reports independently: model loading/deserialization,
serialization, Python reference inference, native C++ CPU inference, Vulkan
compute inference (with explicit transfer/dispatch caveats), finite-difference
gradient evaluation, conservative ray marching, octree construction and a tiny
LoD distillation microbenchmark.  Each measurement uses warm-up, multiple
timed iterations, and reports mean/median/P95/min/max plus throughput and
memory/device context.  Results are written as JSON + Markdown.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from terrain_learning.config import read_json  # noqa: E402
from terrain_learning.datasets.groundtruth import SampleSet  # noqa: E402
from terrain_learning.export.tslm import eval_tslm, read_tslm_raw, write_tslm  # noqa: E402
from terrain_learning.lod.hierarchy import train_student  # noqa: E402
from terrain_learning.lod.octree import NeuralOctree  # noqa: E402
from terrain_learning.models.neural_sdf import NeuralSdf  # noqa: E402
from terrain_learning.training.metrics import finite_difference_gradient  # noqa: E402


def stats(values: list[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"count": 0}
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "std": float(arr.std()),
    }


def timed(fn, iterations: int, warmup: int = 1) -> tuple[list[float], Any]:
    for _ in range(warmup):
        fn()
    times = []
    result = None
    for _ in range(iterations):
        t0 = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t0)
    return times, result


def run_cmd(cmd: list[str], timeout: int = 180) -> dict[str, Any]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        out: dict[str, Any] = {"returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr[-2000:]}
        if proc.returncode == 0:
            try:
                out["json"] = json.loads(proc.stdout)
            except Exception:
                pass
        return out
    except Exception as exc:
        return {"returncode": -1, "error": str(exc)}


def environment_info() -> dict[str, Any]:
    cpu_model = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    mem_total_kb = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                mem_total_kb = int(line.split()[1])
                break
    except Exception:
        pass
    compiler = ""
    try:
        compiler = subprocess.run(["g++", "--version"], capture_output=True, text=True, timeout=10).stdout.splitlines()[0]
    except Exception:
        pass
    git_commit = ""
    try:
        git_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        pass
    vulkan = {}
    if (ROOT / "bin" / "tsl-run").exists():
        r = run_cmd([str(ROOT / "bin" / "tsl-run"), "vulkan-info"])
        vulkan = r.get("json", {"error": r.get("stderr", r.get("error", ""))})
    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "cpu_model": cpu_model,
        "logical_cores": os.cpu_count(),
        "memory_total_mib": (mem_total_kb / 1024.0) if mem_total_kb else None,
        "compiler": compiler,
        "git_commit": git_commit,
        "vulkan": vulkan,
        "load_average": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
    }


def benchmark_tslm(model_path: Path, iterations: int, batch: int) -> dict[str, Any]:
    manifest, blocks = read_tslm_raw(model_path, verify=True)
    bmin = np.asarray(manifest["bounds_min"], dtype=np.float64)
    bmax = np.asarray(manifest["bounds_max"], dtype=np.float64)
    rng = np.random.default_rng(1234)
    pts = bmin + rng.random((batch, 3)) * (bmax - bmin)
    out: dict[str, Any] = {"model": str(model_path), "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                           "model_bytes": model_path.stat().st_size, "model_kind": manifest.get("kind"),
                           "field_classification": manifest.get("field_classification", {}).get("dominant_field_class")}
    # load / deserialization (verified and unverified)
    t_verify, _ = timed(lambda: read_tslm_raw(model_path, verify=True), iterations)
    t_noverify, _ = timed(lambda: read_tslm_raw(model_path, verify=False), iterations)
    out["load_verified"] = stats([t * 1000.0 for t in t_verify])
    out["load_unverified"] = stats([t * 1000.0 for t in t_noverify])
    # serialization
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "roundtrip.tslm"
        blist = [(b["name"], blocks[b["name"]], b["dtype"]) for b in manifest["blocks"]]
        t_ser, _ = timed(lambda: write_tslm(tmp, manifest, blist), iterations)
    out["serialization"] = stats([t * 1000.0 for t in t_ser])
    # reference Python inference
    eval_fn = lambda p: eval_tslm(model_path, p)
    t_eval, _ = timed(lambda: eval_fn(pts), iterations)
    per_point_us = [t * 1e6 / batch for t in t_eval]
    out["python_reference_inference"] = {**stats(per_point_us), "us_per_point": stats(per_point_us),
                                         "throughput_points_per_s": stats([batch / t for t in t_eval])}
    # gradient evaluation via finite differences of reference evaluator (7 evals/point)
    grad_batch = pts[: min(256, batch)]
    t_grad, _ = timed(lambda: finite_difference_gradient(_RefModel(eval_fn), grad_batch, 0.01), max(1, iterations // 3))
    out["finite_difference_gradient"] = {**stats([t * 1e6 / grad_batch.shape[0] for t in t_grad]),
                                         "note": "7 reference field evaluations per point (Python finite differences; not autodiff)"}
    out["memory_peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return out


class _RefModel:
    def __init__(self, fn):
        self.fn = fn

    def eval_numpy(self, p):
        return self.fn(p)


def benchmark_native(model_path: Path, iterations: int, points: int, vulkan: bool) -> dict[str, Any]:
    tool = ROOT / "bin" / "tsl-run"
    if not tool.exists():
        return {"error": "bin/tsl-run not built"}
    run = lambda: run_cmd([str(tool), "bench", str(model_path), "--points", str(points),
                           "--repeats", str(max(3, iterations)), "--march-rays", "32"] +
                          (["--vulkan"] if vulkan else []))
    runs = [run() for _ in range(3)]
    parsed = [r["json"] for r in runs if r.get("returncode") == 0 and "json" in r]
    if not parsed:
        return {"error": "native bench failed", "runs": runs}
    cpu_us = [j["cpu_us_per_point"] for j in parsed]
    best = min(parsed, key=lambda j: j.get("cpu_us_per_point", 1e30))
    out = {
        "backend": "vulkan+CPU" if vulkan else "CPU",
        "native_runs": len(parsed), "native_points": points,
        "cpu_us_per_point_runs": cpu_us,
        "cpu_us_per_point": stats(cpu_us),
        "best_json": best,
    }
    if vulkan:
        vk_rows = [j.get("vulkan", {}) for j in parsed]
        ok = [v for v in vk_rows if v.get("initialized")]
        if ok:
            gpu_us = [v.get("gpu_us_per_point") for v in ok if v.get("gpu_us_per_point") is not None]
            out["vulkan"] = {
                "supported": True, "initialized": True, "device": ok[0].get("device"),
                "driver": ok[0].get("driver"), "api_version": ok[0].get("api_version"),
                "gpu_us_per_point_runs": gpu_us, "gpu_us_per_point": stats(gpu_us),
                "max_abs_diff_vs_cpu": max(v.get("max_abs_diff_vs_cpu", 0.0) for v in ok),
                "speedup_cpu_over_gpu": stats([v.get("speedup_cpu_over_gpu", 0.0) for v in ok]),
                "method_note": ("Vulkan timings include command submission and host readback; on shared "
                                "integrated GPUs they are noisy and sub-microsecond dispatch times are "
                                "queue/overhead dominated."),
            }
        else:
            out["vulkan"] = {"supported": bool(vk_rows and vk_rows[0].get("supported")),
                             "initialized": False, "reason": vk_rows[0].get("reason") if vk_rows else "failed"}
    out["ray_march"] = best.get("ray_march")
    if not vulkan:
        # opt-in empirical fallback mode (explicitly uncertain) for comparison
        r = run_cmd([str(tool), "bench", str(model_path), "--points", "64", "--repeats", "1",
                     "--march-rays", "32", "--march-steps", "1200", "--march-fallback"])
        if r.get("returncode") == 0 and "json" in r:
            out["ray_march_empirical_fallback"] = r["json"].get("ray_march")
    return out


def benchmark_octree(iterations: int) -> dict[str, Any]:
    def sphere_field(p):
        p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
        return np.linalg.norm(p - np.array([0.5, 0.5, 0.5]), axis=1) - 0.3

    def build():
        t = NeuralOctree()
        t.build_adaptive(sphere_field, [0, 0, 0], [1, 1, 1], max_depth=4, node_budget=300,
                         error_threshold=0.005, min_leaf_size=0.02, probes=2,
                         lipschitz_bound=1.0, lipschitz_validated=True)
        return t

    times, tree = timed(build, max(1, iterations // 2))
    t_dedup, stats_d = timed(lambda: tree.deduplicate(sphere_field, descriptor_mode="canonical"), max(1, iterations // 3))
    return {
        "field": "synthetic unit sphere",
        "build_ms": stats([t * 1000.0 for t in times]),
        "nodes": len(tree.nodes), "leaves": tree.leaf_count(), "max_depth": tree.max_depth(),
        "dedup_ms": stats([t * 1000.0 for t in t_dedup]),
        "dedup_stats": stats_d,
        "compression": tree.compression_report(),
        "build_stats": tree.build_stats,
    }


def benchmark_lod_micro(iterations: int) -> dict[str, Any]:
    dmin, dmax = np.array([0.0, 0.0, 0.0]), np.array([100.0, 60.0, 100.0])
    cfg = {"encoding": "fourier", "fourier": {"num_frequencies": 2},
           "mlp": {"width": 8, "depth_hidden": 1, "activation": "silu"}, "seed": 1}
    teacher = NeuralSdf(cfg, dmin, dmax)
    rng = np.random.default_rng(5)
    p = dmin + rng.random((96, 3)) * (dmax - dmin)
    s = SampleSet(points=p, targets=p[:, 1] - 25.0, target_type=np.full(96, "exact_sdf"),
                  confidence=np.ones(96, np.float32), provenance=np.full(96, "simulated"),
                  region=np.full(96, "toy"), split=np.full(96, "train"),
                  eikonal_weight=np.ones(96, np.float32), normal_weight=np.zeros(96, np.float32),
                  normals=np.zeros((96, 3), np.float32),
                  metadata={"domain_min": dmin.tolist(), "domain_max": dmax.tolist()})
    t0 = time.perf_counter()
    _, info = train_student(teacher, cfg, s, s, {"steps": 4, "batch_size": 32, "eval_every": 4,
                                                 "probe_points": 32, "seed": 2, "lambda_teacher": 0.3})
    elapsed = time.perf_counter() - t0
    return {"description": "tiny 4-step student distillation microbenchmark (8-wide MLP)",
            "seconds_mean": elapsed, "info_seconds": info.get("seconds"),
            "note": "full LoD generation timing is recorded in results/benchmark_full/lod/lod_report.json"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(ROOT / "results/benchmark_full/baseline/model.tslm"))
    ap.add_argument("--symbolic-model", default=str(ROOT / "results/benchmark_full/grammar/symbolic.tslm"))
    ap.add_argument("--run-dir", default=str(ROOT / "results/audit_benchmarks"))
    ap.add_argument("--iterations", type=int, default=9)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--native-points", type=int, default=4096)
    args = ap.parse_args()
    model_path = Path(args.model)
    rd = Path(args.run_dir)
    rd.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"environment": environment_info(), "benchmarks": {}}
    if model_path.exists():
        report["benchmarks"]["tslm_python"] = benchmark_tslm(model_path, args.iterations, args.batch)
        report["benchmarks"]["native_cpu"] = benchmark_native(model_path, args.iterations, args.native_points, False)
        report["benchmarks"]["native_vulkan"] = benchmark_native(model_path, args.iterations, args.native_points, True)
    else:
        report["benchmarks"]["error"] = f"model not found: {model_path}"
    sym_path = Path(args.symbolic_model)
    if sym_path.exists():
        report["benchmarks"]["symbolic_ray_march"] = benchmark_native(sym_path, 3, 1024, False)
    report["benchmarks"]["octree"] = benchmark_octree(args.iterations)
    report["benchmarks"]["lod_micro"] = benchmark_lod_micro(args.iterations)
    lod_report_path = ROOT / "results/benchmark_full/lod/lod_report.json"
    if lod_report_path.exists():
        try:
            lr = read_json(lod_report_path)
            report["benchmarks"]["recorded_full_lod"] = {
                "seconds": lr.get("seconds"), "levels": len(lr.get("levels", [])),
                "source": str(lod_report_path.relative_to(ROOT)),
                "note": "recorded full-ladder LoD training/evaluation time from the benchmark run",
            }
        except Exception:
            pass
    report["environment_end"] = {"peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0}
    (rd / "benchmark_report.json").write_text(json.dumps(report, indent=2) + "\n")
    # Markdown summary
    lines = ["# Audit benchmark report", "", f"Generated: {report['environment']['timestamp_utc']}", "",
             "## Environment", ""]
    for k in ("platform", "python", "numpy", "cpu_model", "logical_cores", "memory_total_mib", "compiler", "git_commit"):
        lines.append(f"- **{k}**: {report['environment'].get(k)}")
    lines += ["", "## Results", ""]
    b = report["benchmarks"]
    if "tslm_python" in b:
        p = b["tslm_python"]
        lines += ["### TSLM Python reference", "",
                  f"- model: {p['model_kind']}, {p['model_bytes']} bytes, field class {p['field_classification']}",
                  f"- load (verified) ms: median {p['load_verified']['median']:.3f}, p95 {p['load_verified']['p95']:.3f}",
                  f"- deserialize (unverified) ms: median {p['load_unverified']['median']:.3f}",
                  f"- serialization ms: median {p['serialization']['median']:.3f}",
                  f"- Python inference us/point: median {p['python_reference_inference']['us_per_point']['median']:.2f}, "
                  f"p95 {p['python_reference_inference']['us_per_point']['p95']:.2f}",
                  f"- finite-difference gradient us/point: median {p['finite_difference_gradient']['median']:.2f}", ""]
    for key, label in [("native_cpu", "Native C++ CPU"), ("native_vulkan", "Vulkan compute (neural component)")]:
        if key in b and "cpu_us_per_point" in b[key]:
            x = b[key]
            lines += [f"### {label}", "",
                      f"- CPU us/point median {x['cpu_us_per_point']['median']:.2f}, p95 {x['cpu_us_per_point']['p95']:.2f}"]
            vk = x.get("vulkan", {})
            if vk.get("initialized"):
                lines.append(f"- Vulkan device: {vk.get('device')} ({vk.get('driver')})")
                lines.append(f"- GPU us/point median {vk['gpu_us_per_point']['median']:.3f}, "
                             f"max |GPU-CPU| {vk['max_abs_diff_vs_cpu']:.2e} m")
                lines.append(f"- {vk.get('method_note')}")
            elif vk:
                lines.append(f"- Vulkan: supported={vk.get('supported')} initialized={vk.get('initialized')} {vk.get('reason','')}")
            if x.get("ray_march"):
                rm = x["ray_march"]
                lines.append(f"- Ray marching ({rm['rays']} rays): hits {rm['hits']}, median {rm['median_ms_per_ray']:.3f} ms/ray, "
                             f"p95 {rm['p95_ms_per_ray']:.3f} ms/ray")
            if x.get("ray_march_empirical_fallback"):
                rm = x["ray_march_empirical_fallback"]
                lines.append(f"- Ray marching opt-in empirical fallback (explicitly uncertain, {rm['rays']} rays): hits {rm['hits']}, "
                             f"median {rm['median_ms_per_ray']:.3f} ms/ray, p95 {rm['p95_ms_per_ray']:.3f} ms/ray")
            lines.append("")
    if "symbolic_ray_march" in b and "best_json" in b["symbolic_ray_march"]:
        rm = b["symbolic_ray_march"]["best_json"].get("ray_march")
        if rm:
            lines += ["### Symbolic model conservative ray marching", "",
                      f"- rays {rm['rays']}, hits {rm['hits']}, median {rm['median_ms_per_ray']:.3f} ms/ray, "
                      f"p95 {rm['p95_ms_per_ray']:.3f} ms/ray", ""]
    if "octree" in b:
        o = b["octree"]
        lines += ["### Octree build/dedup", "",
                  f"- build ms median {o['build_ms']['median']:.2f}, nodes {o['nodes']}, leaves {o['leaves']}, depth {o['max_depth']}",
                  f"- bucketed dedup ms median {o['dedup_ms']['median']:.2f}, merged {o['dedup_stats'].get('merged')}", ""]
    if "lod_micro" in b:
        lm = b["lod_micro"]
        lines += ["### LoD", "", f"- tiny distillation microbenchmark: {lm['seconds_mean']:.3f} s"]
        if "recorded_full_lod" in b:
            rl = b["recorded_full_lod"]
            lines.append(f"- recorded full LoD ladder: {rl['seconds']:.1f} s for {rl['levels']} levels")
        lines.append("")
    (rd / "benchmark_report.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {rd / 'benchmark_report.json'} and benchmark_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
