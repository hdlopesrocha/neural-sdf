#!/usr/bin/env python3
"""Re-run selected benchmark stages on an existing run directory using the
current code (useful after fixing a stage without repeating the whole
pipeline).

Usage: PYTHONPATH=python python3 scripts/finalize_benchmark.py results/benchmark_full \
           [--stages lod,native,studio] [--lod-config configs/benchmark_full.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from terrain_learning.config import ProjectPaths, load_config, read_json, write_json  # noqa: E402
from terrain_learning.evaluation import experiments as ex  # noqa: E402
from terrain_learning.evaluation.data import DEFAULT_VAL_BOX, get_train_val_samples  # noqa: E402
from terrain_learning.lod.hierarchy import build_lod_hierarchy  # noqa: E402
from terrain_learning.logging_util import get_logger  # noqa: E402
from terrain_learning.__main__ import _run_native_benchmarks  # noqa: E402

log = get_logger("finalize")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--config", default=str(ROOT / "configs" / "benchmark_full.json"))
    ap.add_argument("--stages", default="native,studio")
    args = ap.parse_args()
    rd = Path(args.run_dir)
    cfg = load_config(args.config)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    results_path = rd / "benchmark_results.json"
    results = read_json(results_path) if results_path.exists() else {"run_dir": str(rd), "config": cfg, "stages": {}}
    results.setdefault("stages", {})

    baseline = read_json(rd / "baseline" / "metrics.json")
    grammar = read_json(rd / "grammar" / "metrics.json")
    hybrid = read_json(rd / "hybrid" / "metrics.json")

    if "lod" in stages:
        t = time.perf_counter()
        log.info("===== re-run stage: lod =====")
        region = cfg["baseline"].get("region", "madeira_central")
        val_box = tuple(cfg["baseline"].get("val_box_local", DEFAULT_VAL_BOX))
        teacher, _ = ex.load_model_from_run(rd / "baseline")
        train, val = get_train_val_samples(
            region, val_box=val_box, counts=cfg["baseline"].get("counts"),
            val_counts=cfg["baseline"].get("val_counts"), seed=int(cfg["baseline"].get("sample_seed", 1)),
            cache_tag=cfg["baseline"].get("sample_cache_tag", region))
        lod_report = build_lod_hierarchy(teacher, train, val, region, rd / "lod", cfg["lod"]["lod"])
        results["stages"]["lod"] = {"seconds": time.perf_counter() - t, "ok": True, "rerun": True}
    else:
        lod_path = rd / "lod" / "lod_report.json"
        lod_report = read_json(lod_path) if lod_path.exists() else None

    if "native" in stages:
        t = time.perf_counter()
        log.info("===== re-run stage: native =====")
        native = _run_native_benchmarks(rd, cfg, baseline, grammar, hybrid, lod_report)
        write_json(rd / "benchmark_native.json", native)
        results["stages"]["native"] = {"seconds": time.perf_counter() - t, "ok": True, "rerun": True}

    if "studio" in stages:
        t = time.perf_counter()
        log.info("===== re-run stage: studio =====")
        import argparse as _argparse
        from terrain_learning.studio import cli as studio_cli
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
        ns = _argparse.Namespace(
            region=cfg["baseline"].get("region", "madeira_central"), models=models,
            model_octree=[f"octree_lod{k}={rd / 'lod' / v['file']}"
                          for k, v in (lod_report or {}).get("octrees", {}).items() if "file" in v],
            camera=None, out_dir=str(studio_out / "compare"), grid=72, width=460, height=320, cols=3)
        studio_cli.cmd_compare(ns)
        if (rd / "evolution" / "summary.json").exists():
            studio_cli.cmd_monitor(_argparse.Namespace(run_dir=str(rd / "evolution"), out_dir=str(studio_out / "monitor")))
        if (rd / "library" / "primitive_library.json").exists():
            studio_cli.cmd_discovery(_argparse.Namespace(library=str(rd / "library" / "primitive_library.json"),
                                                         graph=grammar["graph_path"] if grammar else None,
                                                         macros=None, out_dir=str(studio_out / "discovery")))
        studio_cli.cmd_dashboard(_argparse.Namespace(run_dir=str(rd), out_dir=str(studio_out / "dashboard")))
        results["stages"]["studio"] = {"seconds": time.perf_counter() - t, "ok": True, "rerun": True}

    results["finalized_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_json(results_path, results)
    print(json.dumps({"run_dir": str(rd), "stages": {k: round(v.get("seconds", 0), 1) for k, v in results["stages"].items()}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
