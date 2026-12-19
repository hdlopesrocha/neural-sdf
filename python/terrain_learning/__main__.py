"""Command line interface: python -m terrain_learning <command> ..."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .config import ProjectPaths, apply_overrides, load_config, new_run_dir, read_json, write_json
from .datasets.groundtruth import SampleSet, domain_box_for_heightfield
from .datasets.prepare import import_local_assets, load_region, prepare_all_regions, prepare_region
from .datasets.registry import load_registry, verify_checksums
from .datasets.splits import get_region
from .evaluation import experiments as ex
from .evaluation.data import DEFAULT_VAL_BOX, full_region_eval_samples, get_train_val_samples, region_domain
from .export.tslm import eval_tslm, read_manifest
from .grammar.evaluate import eval_graph_numpy
from .grammar.fit import build_terrain_graph, fit_graph
from .grammar.graph import SdfGraph
from .grammar.library import MacroLibrary
from .grammar.discovery import discover_macros
from .hardware import detect_hardware
from .lod.hierarchy import build_feature_reference, build_lod_hierarchy, evaluate_feature_preservation
from .logging_util import get_logger, set_log_level
from .models.hybrid import HybridModel
from .models.neural_sdf import NeuralSdf, merge_neural_config
from .models.symbolic import SymbolicModel
from .topology.metrics import analyze_occupancy, topology_of_field
from .training.metrics import eval_model, evaluate_samples

log = get_logger("cli")


def _load_cfg(path: str, overrides: list[str] | None) -> dict[str, Any]:
    cfg = load_config(path)
    if overrides:
        cfg = apply_overrides(cfg, overrides)
    return cfg


def cmd_hardware(args) -> int:
    print(json.dumps(detect_hardware(), indent=2))
    return 0


def cmd_datasets(args) -> int:
    if args.action == "import":
        import_local_assets(args.engine_dir, force=args.force)
        manifest = load_registry()
        print("\n".join(f"{e['id']:28s} {e['processing_status']:14s} {e['checksum_sha256'][:16]}" for e in manifest["entries"]))
        return 0
    if args.action == "prepare":
        if args.region == "all":
            summary = prepare_all_regions(force=args.force)
            for rid, st in summary.items():
                print(f"{rid:16s} {st['width']}x{st['height']} valid={st['valid_fraction']:.3f} range={st['min_m']:.1f}..{st['max_m']:.1f} m")
        else:
            hf = prepare_region(args.region, force=args.force)
            print(json.dumps(hf.stats(), indent=2))
        return 0
    if args.action == "verify":
        problems = verify_checksums(load_registry())
        print("OK" if not problems else "\n".join(problems))
        return 0 if not problems else 1
    if args.action == "list":
        manifest = load_registry()
        for e in manifest["entries"]:
            print(f"{e['id']:28s} {e['data_type']:7s} {e['processing_status']:14s} {e['licence'][:48]}")
        return 0
    return 0


def cmd_train(args) -> int:
    cfg = _load_cfg(args.config, args.set)
    if args.kind == "baseline":
        res = ex.run_baseline_experiment(cfg, args.run_dir)
    elif args.kind == "grammar":
        res = ex.run_grammar_experiment(cfg, args.run_dir)
    elif args.kind == "hybrid":
        gsum = read_json(args.grammar_metrics) if args.grammar_metrics else None
        res = ex.run_hybrid_experiment(cfg, args.run_dir, grammar_summary=gsum)
    else:
        print(f"unknown train kind: {args.kind}", file=sys.stderr)
        return 1
    print(json.dumps({
        "run_dir": res.get("run_dir"), "val_metrics": res.get("validation_metrics"),
        "model_path": res.get("model_path"), "seconds": res.get("seconds"),
    }, indent=2))
    return 0


def cmd_active(args) -> int:
    cfg = _load_cfg(args.config, args.set)
    res = ex.run_active_learning_experiment(cfg, args.run_dir)
    print(json.dumps({
        "run_dir": res["run_dir"],
        "uniform_final_val_weighted_mae_m": res["uniform"]["final_val_weighted_mae_m"],
        "adaptive_final_val_weighted_mae_m": res["adaptive"]["final_val_weighted_mae_m"],
        "final_improvement_m": res["final_improvement_m"],
        "final_improvement_fraction": res["final_improvement_fraction"],
        "auc_improvement_fraction": res["auc_improvement_fraction"],
    }, indent=2))
    return 0


def cmd_cave(args) -> int:
    cfg = _load_cfg(args.config, args.set)
    res = ex.run_cave_topology_experiment(cfg, args.run_dir)
    print(json.dumps({
        "run_dir": res["run_dir"], "reference_topology": res["reference_topology"],
        "topological_failure_detected": res["topological_failure_detected"],
        "topological_failure": res["topological_failure"],
        "variants": {k: {kk: v[kk] for kk in ("num_parameters", "sample_mae_m", "topology", "thin_passage_open_fraction_model", "thin_passage_open_fraction_reference")}
                     for k, v in res["variants"].items()},
    }, indent=2))
    return 0


def cmd_evolve(args) -> int:
    from .evolution.engine import EvolutionEngine, compare_generations
    cfg = _load_cfg(args.config, args.set)
    if args.pause_file:
        cfg["stop_file"] = args.pause_file
    if args.resume and args.run_dir:
        cfg["resume_dir"] = args.run_dir
    eng = EvolutionEngine(cfg, run_dir=args.run_dir, resume=args.resume)
    if args.compare_only:
        print(json.dumps(compare_generations(eng.run_dir), indent=2))
        return 0
    res = eng.run()
    print(json.dumps({
        "run_dir": res.get("run_dir"), "generations_completed": res.get("generations_completed"),
        "archive_size": res.get("archive_size"), "failures": len(res.get("failures", [])),
        "champions": {k: {"id": v["id"], "val_mae_m": v["val_mae_m"], "serialized_bytes": v["serialized_bytes"],
                          "inference_us_per_point": v["inference_us_per_point"],
                          "topology_violations": v["topology_violations"], "objectives": v["objectives"]}
                      for k, v in res.get("champions", {}).items()},
    }, indent=2))
    return 0


def cmd_lod(args) -> int:
    cfg = _load_cfg(args.config, args.set)
    region = cfg.get("region", "madeira_central")
    val_box = tuple(cfg.get("val_box_local", DEFAULT_VAL_BOX))
    teacher, metrics = ex.load_model_from_run(cfg["teacher_run"])
    train, val = get_train_val_samples(region, val_box=val_box, counts=cfg.get("counts"), val_counts=cfg.get("val_counts"),
                                       seed=int(cfg.get("sample_seed", 1)),
                                       cache_tag=cfg.get("sample_cache_tag", region))
    rd = Path(args.run_dir) if args.run_dir else new_run_dir(ProjectPaths().results_dir / cfg.get("name", "lod"), "lod")
    rd.mkdir(parents=True, exist_ok=True)
    write_json(rd / "config_resolved.json", cfg)
    rep = build_lod_hierarchy(teacher, train, val, region, rd, cfg.get("lod", {}))
    print(json.dumps({
        "run_dir": str(rd),
        "levels": [{k: e[k] for k in ("level", "name", "parameter_count", "serialized_bytes", "surface_error_m",
                                      "height_mae_m", "normal_angle_mean_deg", "topology_violations",
                                      "critical_feature_preservation", "inference_us_per_point")}
                   for e in rep["levels"]],
        "octrees": rep.get("octrees"), "seconds": rep["seconds"],
    }, indent=2))
    return 0


def cmd_export(args) -> int:
    if args.kind == "eval":
        manifest, blocks = None, None
        from .export.tslm import read_tslm_raw
        manifest, blocks = read_tslm_raw(args.model, verify=True)
        pts = np.loadtxt(args.points).reshape(-1, 3)
        vals = eval_tslm(manifest, pts, blocks)
        if args.out:
            np.savetxt(args.out, np.column_stack([pts, vals]), fmt="%.9g")
        print(json.dumps({"model": args.model, "kind": manifest["kind"], "model_id": manifest.get("model_id"),
                          "points": int(len(pts)), "min": float(vals.min()), "max": float(vals.max()),
                          "mean_abs": float(np.abs(vals).mean())}, indent=2))
        return 0
    if args.kind == "inspect":
        manifest = read_manifest(args.model, verify=True)
        print(json.dumps({k: manifest.get(k) for k in ("model_id", "kind", "bounds_min", "bounds_max", "lipschitz",
                                                       "uncertainty", "validation_metrics", "lod_levels", "checksums")}, indent=2))
        return 0
    return 0


def cmd_topology(args) -> int:
    if args.kind == "field":
        manifest, blocks = None, None
        from .export.tslm import read_tslm_raw

        def fn(p):
            return eval_tslm(args.model, p)

        dims = tuple(int(v) for v in args.dims.split(","))
        manifest = read_manifest(args.model, verify=False)
        topo = topology_of_field(fn, manifest["bounds_min"], manifest["bounds_max"], dims)
        print(json.dumps(topo, indent=2))
        return 0
    return 1


def cmd_benchmark(args) -> int:
    cfg = _load_cfg(args.config, args.set)
    return run_full_benchmark(cfg, args.run_dir)


# ---------------------------------------------------------------------------
# Full benchmark pipeline
# ---------------------------------------------------------------------------

def run_full_benchmark(cfg: dict[str, Any], run_dir: str | None = None) -> int:
    root = ProjectPaths().root
    rd = Path(run_dir) if run_dir else new_run_dir(ProjectPaths().results_dir / cfg.get("name", "benchmark"), "bench")
    rd.mkdir(parents=True, exist_ok=True)
    write_json(rd / "config_resolved.json", cfg)
    t0 = time.perf_counter()
    steps_to_run = set(cfg.get("stages", ["baseline", "grammar", "hybrid", "active", "cave", "evolution", "discovery", "lod", "native", "studio"]))
    results: dict[str, Any] = {"run_dir": str(rd), "config": cfg, "stages": {}}

    def _stage(name: str, fn, *a, **kw):
        if name not in steps_to_run:
            return None
        t = time.perf_counter()
        log.info("===== stage: %s =====", name)
        out = fn(*a, **kw)
        results["stages"][name] = {"seconds": time.perf_counter() - t, "ok": True}
        log.info("stage %s done in %.1fs", name, time.perf_counter() - t)
        return out

    baseline = _stage("baseline", ex.run_baseline_experiment, cfg["baseline"], rd / "baseline")
    grammar = _stage("grammar", ex.run_grammar_experiment, cfg["grammar"], rd / "grammar")
    hybrid = _stage("hybrid", ex.run_hybrid_experiment, cfg["hybrid"], rd / "hybrid", grammar_summary=grammar)
    active = _stage("active", ex.run_active_learning_experiment, cfg["active"], rd / "active")
    cave = _stage("cave", ex.run_cave_topology_experiment, cfg["cave"], rd / "cave")

    evo_dir = rd / "evolution"
    evo_summary = None
    if "evolution" in steps_to_run:
        from .evolution.engine import EvolutionEngine
        evo_cfg = dict(cfg["evolution"])
        evo_cfg.setdefault("sample_cache_tag", "evolution_small")
        evo_engine = EvolutionEngine(evo_cfg, run_dir=evo_dir)
        evo_summary = _stage("evolution", evo_engine.run)
        results["evolution_dir"] = str(evo_dir)

    # ---- primitive discovery over fitted grammar + evolution archive graphs ----
    if "discovery" in steps_to_run:
        t = time.perf_counter()
        log.info("===== stage: discovery =====")
        disc = ex.run_discovery_stage(rd, cfg, grammar, evo_summary, grammar_cfg=cfg.get("grammar"))
        results["stages"]["discovery"] = {"seconds": time.perf_counter() - t, "ok": True}
        results["discovery"] = {"accepted": len(disc["accepted"]), "nodes_before": disc["nodes_before"],
                                "nodes_after": disc["nodes_after"], "library": str(rd / "library" / "primitive_library.json"),
                                "graphs_considered": disc.get("graphs_considered")}
        log.info("discovery: accepted %d macros, nodes %d -> %d", len(disc["accepted"]), disc["nodes_before"], disc["nodes_after"])

    # ---- LoD hierarchy from the baseline teacher (or hybrid teacher) ----
    lod_report = None
    if "lod" in steps_to_run:
        t = time.perf_counter()
        log.info("===== stage: lod =====")
        teacher_run = cfg["lod"].get("teacher_run", str(rd / "baseline"))
        teacher, _ = ex.load_model_from_run(teacher_run)
        region = cfg["baseline"].get("region", "madeira_central")
        val_box = tuple(cfg["baseline"].get("val_box_local", DEFAULT_VAL_BOX))
        # reuse the exact cached train/val sets of the baseline
        train, val = get_train_val_samples(region, val_box=val_box,
                                           counts=cfg["baseline"].get("counts"), val_counts=cfg["baseline"].get("val_counts"),
                                           seed=int(cfg["baseline"].get("sample_seed", 1)),
                                           cache_tag=cfg["baseline"].get("sample_cache_tag", region))
        lod_report = build_lod_hierarchy(teacher, train, val, region, rd / "lod", cfg["lod"].get("lod", {}))
        results["stages"]["lod"] = {"seconds": time.perf_counter() - t, "ok": True}

    # ---- native runtime benchmark (C++ CPU + Vulkan), octree/table export, conservative marching ----
    if "native" in steps_to_run:
        t = time.perf_counter()
        log.info("===== stage: native =====")
        native = _run_native_benchmarks(rd, cfg, baseline, grammar, hybrid, lod_report)
        results["native"] = native
        write_json(rd / "benchmark_native.json", native)
        results["stages"]["native"] = {"seconds": time.perf_counter() - t, "ok": True}

    # ---- studio artifacts ----
    if "studio" in steps_to_run:
        t = time.perf_counter()
        log.info("===== stage: studio =====")
        from .studio import cli as studio_cli
        studio_out = rd / "studio"
        studio_out.mkdir(exist_ok=True)
        models = []
        for name, summ in [("neural_baseline", baseline), ("symbolic_graph", grammar), ("hybrid", hybrid)]:
            if summ and Path(summ.get("model_path", "")).exists():
                models.append(f"{name}={summ['model_path']}")
        if lod_report:
            for e in lod_report["levels"]:
                if e["level"] in (1, 3):
                    p = rd / "lod" / e["file"]
                    if p.exists():
                        models.append(f"lod{e['level']}_{e['name']}={p}")
        ns = argparse.Namespace(region=cfg["baseline"].get("region", "madeira_central"), models=models,
                                model_octree=[f"octree_lod{k}={rd / 'lod' / v['file']}" for k, v in (lod_report or {}).get("octrees", {}).items() if "file" in v],
                                camera=None, out_dir=str(studio_out / "compare"), grid=72, width=460, height=320, cols=3)
        studio_cli.cmd_compare(ns)
        if (evo_dir / "summary.json").exists():
            studio_cli.cmd_monitor(argparse.Namespace(run_dir=str(evo_dir), out_dir=str(studio_out / "monitor")))
        if (rd / "library" / "primitive_library.json").exists():
            studio_cli.cmd_discovery(argparse.Namespace(library=str(rd / "library" / "primitive_library.json"),
                                                        graph=grammar["graph_path"] if grammar else None,
                                                        macros=None, out_dir=str(studio_out / "discovery")))
        studio_cli.cmd_dashboard(argparse.Namespace(run_dir=str(rd), out_dir=str(studio_out / "dashboard")))
        results["stages"]["studio"] = {"seconds": time.perf_counter() - t, "ok": True}

    results["seconds"] = time.perf_counter() - t0
    write_json(rd / "benchmark_results.json", results)
    print(json.dumps({"run_dir": str(rd), "stages": {k: round(v["seconds"], 1) for k, v in results["stages"].items()},
                      "seconds": round(results["seconds"], 1)}, indent=2))
    return 0


def _select_best_bench(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Pick the run with the lowest Vulkan time (GPU timings on the shared
    integrated GPU are noisy when other applications use the device); every
    run's timing is retained under 'all_runs' for transparency."""
    scored = []
    for r in runs:
        j = r.get("json") or {}
        vk = j.get("vulkan", {})
        gpu = vk.get("gpu_us_per_point")
        ok = isinstance(gpu, (int, float)) and gpu == gpu
        scored.append((0 if ok else 1, float(gpu) if ok else 1e18, r))
    scored.sort(key=lambda t: (t[0], t[1]))
    best = dict(scored[0][2]) if scored else {"returncode": -1}
    best["all_runs"] = [
        {"returncode": r.get("returncode"),
         "gpu_us_per_point": (r.get("json") or {}).get("vulkan", {}).get("gpu_us_per_point"),
         "cpu_us_per_point": (r.get("json") or {}).get("cpu_us_per_point")}
        for r in runs
    ]
    return best


def _run(cmd: list[str], cwd: str | None = None) -> dict[str, Any]:
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)
    out: dict[str, Any] = {"cmd": cmd, "returncode": proc.returncode}
    try:
        out["json"] = json.loads(proc.stdout)
    except Exception:
        out["stdout"] = proc.stdout[-2000:]
        out["stderr"] = proc.stderr[-2000:]
    return out


def _run_native_benchmarks(rd: Path, cfg: dict[str, Any], baseline, grammar, hybrid, lod_report) -> dict[str, Any]:
    root = ProjectPaths().root
    run_bin = str(root / "bin" / "tsl-run")
    inspect_bin = str(root / "bin" / "tsl-inspect")
    native: dict[str, Any] = {"tools": {"tsl_run": run_bin, "tsl_inspect": inspect_bin}}
    device_name = cfg.get("native", {}).get("device_name", "RADV")
    points = int(cfg.get("native", {}).get("points", 4096))
    models: dict[str, str] = {}
    for name, summ in [("neural_baseline", baseline), ("symbolic_graph", grammar), ("hybrid", hybrid)]:
        if summ and summ.get("model_path"):
            models[name] = summ["model_path"]
    if lod_report:
        for e in lod_report["levels"]:
            p = rd / "lod" / e["file"]
            if p.exists():
                models[f"lod{e['level']}_{e['name']}"] = str(p)
    native["inspect"] = {}
    native["bench"] = {}
    bench_runs = max(1, int(cfg.get("native", {}).get("bench_runs", 3)))
    for name, path in models.items():
        if not Path(path).exists():
            continue
        native["inspect"][name] = _run([inspect_bin, path, "--json"])
        cmd = [run_bin, "bench", path, "--points", str(points), "--repeats", "5", "--vulkan", "--device-name", device_name]
        runs = [_run(cmd) for _ in range(bench_runs)]
        native["bench"][name] = _select_best_bench(runs)
    # Vulkan CPU fallback (llvmpipe) comparison on the neural baseline
    if "neural_baseline" in models:
        runs = [_run([run_bin, "bench", models["neural_baseline"], "--points", str(points),
                      "--repeats", "3", "--vulkan", "--device-name", "llvmpipe"]) for _ in range(max(1, min(bench_runs, 2)))]
        native["bench_baseline_llvmpipe"] = _select_best_bench(runs)
    # Python reference vs C++/Vulkan cross-check on the baseline and hybrid
    for name in ("neural_baseline", "hybrid", "symbolic_graph"):
        if name not in models:
            continue
        path = Path(models[name])
        manifest = read_manifest(path, verify=True)
        rng = np.random.default_rng(5)
        bmin = np.asarray(manifest["bounds_min"]); bmax = np.asarray(manifest["bounds_max"])
        pts = bmin + rng.random((256, 3)) * (bmax - bmin)
        pts_file = rd / f"parity_points_{name}.txt"
        np.savetxt(pts_file, pts, fmt="%.9g")
        cpp_out = rd / f"parity_cpp_{name}.txt"
        r = _run([run_bin, "eval", str(path), "--points", str(pts_file), "--out", str(cpp_out)])
        py_vals = eval_tslm(str(path), pts)
        if cpp_out.exists():
            cpp = np.loadtxt(str(cpp_out))
            diff = np.abs(cpp[:, 3] - py_vals)
            native.setdefault("python_cpp_parity", {})[name] = {
                "points": int(len(pts)), "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
                "range": float(py_vals.max() - py_vals.min()),
            }
        else:
            native.setdefault("python_cpp_parity", {})[name] = {"error": r}
    # octree build + engine table export + conservative vs naive marching
    oct_free: dict[str, Any] = {}
    if "neural_baseline" in models:
        model_path = models["neural_baseline"]
        tslo = rd / "native_baseline_octree.tslo"
        r1 = _run([run_bin, "octree-build", model_path, "--out", str(tslo), "--max-depth", "3",
                   "--budget", str(cfg.get("native", {}).get("octree_budget", 500)), "--threshold", "2.0", "--min-leaf", "75"])
        r2 = _run([run_bin, "export-table", str(tslo), "--out", str(rd / "native_baseline_table.tslt")])
        oct_free["octree_build"] = r1
        oct_free["export_table"] = r2
    # conservative vs naive marching along vertical rays through the surface.
    # Uses the symbolic graph model (or the baseline if no symbolic model):
    # its operator bound is not marked validated, so the raymarcher uses its
    # conservative fallback Lipschitz value + sign-change bisection.  The
    # neural baseline's analytic bound is valid but very loose (see report),
    # which would require tens of thousands of conservative steps.
    march_name = "symbolic_graph" if "symbolic_graph" in models else ("neural_baseline" if "neural_baseline" in models else None)
    if march_name is not None:
        model_path = models[march_name]
        oct_free["march_model"] = march_name
        hf = load_region(cfg["baseline"].get("region", "madeira_central"))
        dmin, dmax = domain_box_from_hf(hf)
        rng = np.random.default_rng(21)
        rays = []
        for _ in range(int(cfg.get("native", {}).get("march_rays", 12))):
            x = float(rng.uniform(0.1 * (dmax[0] - dmin[0]), 0.9 * (dmax[0] - dmin[0])))
            z = float(rng.uniform(0.1 * (dmax[2] - dmin[2]), 0.9 * (dmax[2] - dmin[2])))
            h = float(hf.sample(x, z))
            if not np.isfinite(h):
                continue
            origin = [x, float(dmax[1]), z]
            rays.append({"origin": origin, "dir": [0, -1, 0], "ref_hit_height": h})
        march_results = []
        for ray in rays:
            o = ",".join(f"{v:.6f}" for v in ray["origin"])
            d = ",".join(str(v) for v in ray["dir"])
            r = _run([run_bin, "march", model_path, "--origin", o, "--dir", d, "--epsilon", "0.25", "--naive", "--max-steps", "512"])
            if "json" in r:
                j = r["json"]
                naive = j.get("naive", {})
                cons = j
                rec = {
                    "origin": ray["origin"], "reference_height": ray["ref_hit_height"],
                    "conservative_hit": cons.get("hit"), "conservative_t": cons.get("t"), "conservative_steps": cons.get("steps"),
                    "conservative_position_y": cons.get("position", [None, None, None])[1],
                    "conservative_flags": cons.get("flags"),
                    "naive_hit": naive.get("hit"), "naive_t": naive.get("t"), "naive_steps": naive.get("steps"),
                    "naive_missed": bool(cons.get("hit") and not naive.get("hit")),
                    "conservative_error_m": abs(cons.get("position", [0, 0, 0])[1] - ray["ref_hit_height"]) if cons.get("hit") else None,
                    "naive_error_m": abs((ray["origin"][1] - naive.get("t", 0.0)) - ray["ref_hit_height"]) if naive.get("hit") else None,
                }
                march_results.append(rec)
        oct_free["march_results"] = march_results
        oct_free["march_summary"] = {
            "rays": len(march_results),
            "conservative_hits": sum(1 for m in march_results if m["conservative_hit"]),
            "naive_hits": sum(1 for m in march_results if m["naive_hit"]),
            "naive_missed": sum(1 for m in march_results if m["naive_missed"]),
            "conservative_mean_abs_error_m": float(np.mean([m["conservative_error_m"] for m in march_results if m["conservative_error_m"] is not None])) if any(m["conservative_error_m"] is not None for m in march_results) else None,
            "naive_mean_abs_error_m": float(np.mean([m["naive_error_m"] for m in march_results if m["naive_error_m"] is not None])) if any(m["naive_error_m"] is not None for m in march_results) else None,
            "lipschitz_bound": read_manifest(model_path).get("lipschitz", {}).get("value"),
        }
    native.update(oct_free)
    return native


def domain_box_from_hf(hf):
    return domain_box_for_heightfield(hf)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m terrain_learning", description="Terrain SDF Learning research CLI")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    hw = sub.add_parser("hardware"); hw.set_defaults(func=cmd_hardware)

    ds = sub.add_parser("datasets")
    ds.add_argument("action", choices=["import", "prepare", "verify", "list"])
    ds.add_argument("--region", default="all")
    ds.add_argument("--engine-dir", default=None)
    ds.add_argument("--force", action="store_true")
    ds.set_defaults(func=cmd_datasets)

    tr = sub.add_parser("train")
    tr.add_argument("kind", choices=["baseline", "grammar", "hybrid"])
    tr.add_argument("--config", required=True)
    tr.add_argument("--run-dir", default=None)
    tr.add_argument("--grammar-metrics", default=None)
    tr.add_argument("--set", action="append", default=None, help="dotted key=value override")
    tr.set_defaults(func=cmd_train)

    ac = sub.add_parser("active")
    ac.add_argument("action", choices=["compare"])
    ac.add_argument("--config", required=True)
    ac.add_argument("--run-dir", default=None)
    ac.add_argument("--set", action="append", default=None)
    ac.set_defaults(func=cmd_active)

    cv = sub.add_parser("cave")
    cv.add_argument("action", choices=["topology"])
    cv.add_argument("--config", required=True)
    cv.add_argument("--run-dir", default=None)
    cv.add_argument("--set", action="append", default=None)
    cv.set_defaults(func=cmd_cave)

    ev = sub.add_parser("evolve")
    ev.add_argument("--config", required=True)
    ev.add_argument("--run-dir", default=None)
    ev.add_argument("--resume", action="store_true")
    ev.add_argument("--pause-file", default=None)
    ev.add_argument("--compare-only", action="store_true")
    ev.add_argument("--set", action="append", default=None)
    ev.set_defaults(func=cmd_evolve)

    lo = sub.add_parser("lod")
    lo.add_argument("action", choices=["build"])
    lo.add_argument("--config", required=True)
    lo.add_argument("--run-dir", default=None)
    lo.add_argument("--set", action="append", default=None)
    lo.set_defaults(func=cmd_lod)

    ex_ = sub.add_parser("export")
    ex_.add_argument("kind", choices=["eval", "inspect"])
    ex_.add_argument("--model", required=True)
    ex_.add_argument("--points", default=None)
    ex_.add_argument("--out", default=None)
    ex_.set_defaults(func=cmd_export)

    tp = sub.add_parser("topology")
    tp.add_argument("kind", choices=["field"])
    tp.add_argument("--model", required=True)
    tp.add_argument("--dims", default="12,6,12")
    tp.set_defaults(func=cmd_topology)

    bm = sub.add_parser("benchmark")
    bm.add_argument("action", choices=["run"])
    bm.add_argument("--config", required=True)
    bm.add_argument("--run-dir", default=None)
    bm.add_argument("--set", action="append", default=None)
    bm.set_defaults(func=cmd_benchmark)

    st = sub.add_parser("studio")
    st.add_argument("studio_args", nargs=argparse.REMAINDER)
    st.set_defaults(func=lambda a: _studio_main(a.studio_args))
    return p


def _studio_main(args: list[str]) -> int:
    from .studio.cli import main as studio_main
    return studio_main(args)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "verbose", False):
        set_log_level("DEBUG")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
