# Benchmarks

The benchmark suite is driven by `configs/benchmark_full.json`:

```bash
PYTHONPATH=python python3 -m terrain_learning benchmark run --config configs/benchmark_full.json
```

It runs, in order, the following stages and writes everything to a fresh,
non-overwriting run directory under `results/benchmark_full/<timestamp>-bench/`
(override with `--run-dir`):

| Stage | What it does | Key artifacts |
|---|---|---|
| `baseline` | Trains the Fourier-MLP neural SDF on Madeira central (dense samples excluding a 900 m × 900 m held-out block) and evaluates held-out block, whole region, topology, features and cross-region zero-shot transfer | `baseline/model.tslm`, `baseline/metrics.json`, `baseline/checkpoints/` |
| `grammar` | Builds and fits the symbolic terrain SDF graph | `grammar/symbolic.tslm`, `grammar/graph_fitted.json` |
| `hybrid` | Trains the bounded residual on the fitted graph | `hybrid/hybrid.tslm` |
| `active` | Equal-budget uniform vs adaptive (error/uncertainty + coverage floor) sampling | `active/active_learning_comparison.json` |
| `cave` | Simulated cave reconstruction with full vs compressed models; topology failure detection | `cave/cave_*.tslm`, `cave/metrics.json` |
| `evolution` | Multi-generation structural evolution with NSGA-II, Pareto archive, champions, checkpoints | `evolution/summary.json`, `evolution/generations/`, `evolution/champions/` |
| `discovery` | Macro mining across fitted and evolved graphs with preservation checks | `library/primitive_library.json`, `library/discovery_report.json` |
| `lod` | Distilled LoD ladder (teacher + real data), features, transitions, neural octrees | `lod/lod_*.tslm`, `lod/lod_report.json`, `lod/octree_lod_*.tslo` |
| `native` | C++ CPU/Vulkan benchmarks, Python↔C++ parity, octree build + engine table export, conservative vs naive marching | `benchmark_native.json` |
| `studio` | Synchronized comparison render, monitor plot, discovery snapshot, dashboard | `studio/**` |

Generated artifacts (models, checkpoints, results) are excluded from Git via
`.gitignore`.  The final report
(`docs/terrain_sdf_learning_final_report.tex`) is generated from these
artifacts with:

```bash
PYTHONPATH=python python3 scripts/write_final_report.py results/benchmark_full
make docs
```

## Audit / deferred-work benchmarks

```bash
# full pipeline rerun with the hardened implementation (same config as benchmark_full,
# separate run directory; baseline uses the new field-aware Eikonal defaults)
PYTHONPATH=python python3 -m terrain_learning benchmark run \
  --config configs/benchmark_audit_full.json --run-dir results/benchmark_audit_full

# reproducible per-phase benchmark (load/serialize/inference/gradient/ray-march/octree/LoD)
PYTHONPATH=python python3 scripts/benchmark_suite.py

# controlled short-budget before/after trials, dedup scaling, Stage E checks
PYTHONPATH=python python3 scripts/run_audit_comparison.py 150

# regenerate the audit implementation report + PDFs
PYTHONPATH=python python3 scripts/write_audit_implementation_report.py
make docs
```

Smaller standalone experiments:

```bash
PYTHONPATH=python python3 -m terrain_learning train baseline --config configs/baseline_neural.json
PYTHONPATH=python python3 -m terrain_learning train grammar  --config configs/grammar_fit.json
PYTHONPATH=python python3 -m terrain_learning train hybrid   --config configs/hybrid.json --grammar-metrics <grammar>/metrics.json
PYTHONPATH=python python3 -m terrain_learning active compare --config configs/active_learning.json
PYTHONPATH=python python3 -m terrain_learning cave topology  --config configs/topology_cave.json
PYTHONPATH=python python3 -m terrain_learning evolve --config configs/evolution_small.json
PYTHONPATH=python python3 -m terrain_learning lod build --config configs/lod.json --set teacher_run=<baseline dir>
```

Native runtime micro-benchmarks:

```bash
./bin/tsl-run bench <model.tslm> --points 4096 --vulkan --device-name RADV
./bin/tsl-run bench <model.tslm> --points 4096 --vulkan --device-name llvmpipe
./bin/tsl-run octree-build <model.tslm> --out o.tslo --max-depth 3 --budget 500 --min-leaf 75
./bin/tsl-run export-table o.tslo --out table.tslt
```

Note on the march benchmark: the neural baseline carries a validated analytic
Lipschitz bound that is very loose (thousands), so conservative marching on it
needs tens of thousands of steps; the benchmark therefore demonstrates
conservative vs naive marching on the symbolic graph model (fallback
Lipschitz + bisection) and on an intentionally ill-conditioned neural fixture
in the C++ tests (`tests/cpp/tsl_tests.cpp`).

## Terrain realism pass (2026-12-19)

- `scripts/run_realism_experiments.py` runs controlled comparisons A--G on the
  real 30 m Madeira heightfield (identical held-out block, equal step budgets
  for A--F, separate reported distillation budget for G) and writes models,
  metrics, dataset quality reports and LoD validation under
  `results/realism_controlled/`.
- `scripts/benchmark_raymarch.py` records CPU single/multi-thread, Vulkan
  neural inference and full Vulkan GPU ray-marching frames at 1280x720 and
  1920x1080 (including fused fine+coarse LoD configurations) to
  `results/raymarch_benchmark.json` / `.md`.
- `scripts/make_realism_figures.py` regenerates report figures from those
  recorded artefacts into `docs/figures/`.
- `scripts/import_dgt_lidar.py` is the explicit DGT planning/import CLI; it
  never downloads at startup and requires a local catalogue and explicit size cap.

## Earth System Benchmark (2026-12-19)

`scripts/run_earth_intelligence_benchmark.py` runs the reproducible Earth
Intelligence benchmark using `configs/earth_benchmark.json` and the
`configs/earth_*.json` component configurations.  It writes the tracked
summary to `benchmarks/earth_system_benchmark.json` and the human-readable
Markdown plus full artefacts under `results/earth_benchmark/`.  Sections: reconstruction/runtime
summary of the recorded controlled A--G run, multimodal/provenance and
land--ocean demo (synthetic bathymetry prior, explicitly labelled), NPL
process simulations and budgets, equal-budget synthetic conditioned/multi-task
comparison, simulated temporal 4D snapshots, resolution-aware spectral and
Naturalness components (including real held-out model evaluation), conditional
VAE generation with a spectral-loss ablation, natural feature discovery,
geological causal graph interventions, layered subsurface/separate water
semantics measured few-shot cross-region adaptation cost, the optional D-infinity
hydrology comparison, prototype-token conditioning ablation, hydrology/
uncertainty/conditioning-aware spatial LoD policy, fixed-snapshot
distillation/export/native/Vulkan validation, layered subsurface multi-field
TSLM export parity, GDAL GeoTIFF temporal sequence support and a tiny
multi-objective evolution run with naturalness/memory objectives.
No external data is downloaded; catalogue-only entries and all synthetic/simulated data
are clearly distinguished from the pre-existing local real DEMs.
