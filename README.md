# terrain-sdf-learning

Research system for **learning compact signed-distance representations of
real-world terrain**: dataset management and geospatial normalisation, a
neural implicit SDF baseline, a typed symbolic SDF grammar with automatic
primitive discovery, a hybrid model with bounded residual, a multi-objective
evolutionary engine, active learning, topology evaluation, a neural octree and
LoD hierarchy, a portable `.tslm` model format, and a Python-independent
C++20 + Vulkan 1.3 inference runtime with conservative raymarching and an
engine-compatible octree raymarch-table bridge.

The project is independent of the original `vulkan-engine` repository
(`~/vulkan-engine`), which is only ever read (never modified).  Research
reports are in LaTeX under `docs/`.

## Quick start

```bash
# 1. Build native tools and shaders (C++20; Vulkan + GDAL used when available)
make -j8 all

# 2. Import real elevation/vector assets from the engine tree (read-only) into
#    the git-ignored dataset cache and prepare the five geographic regions
PYTHONPATH=python python3 scripts/import_datasets.py

# 3. Run the test suites (fixtures are generated automatically)
make test

# 4. Run the complete benchmark pipeline (baseline -> grammar -> hybrid ->
#    active learning -> cave topology -> evolution -> discovery -> LoD ->
#    native/Vulkan -> studio).  A full run takes several minutes on CPU.
PYTHONPATH=python python3 -m terrain_learning benchmark run --config configs/benchmark_full.json

# 5. Native runtime checks
./bin/tsl-inspect results/benchmark_full/baseline/model.tslm
./bin/tsl-run bench results/benchmark_full/baseline/model.tslm --points 4096 --vulkan
./bin/tsl-run march results/benchmark_full/baseline/model.tslm --origin 3000,2200,3000 --dir 0,-1,0

# 6. Studio
PYTHONPATH=python python3 -m terrain_learning studio compare --region madeira_central \
  --models baseline=results/benchmark_full/baseline/model.tslm \
           grammar=results/benchmark_full/grammar/symbolic.tslm \
           hybrid=results/benchmark_full/hybrid/hybrid.tslm \
  --out-dir results/studio_compare
PYTHONPATH=python python3 -m terrain_learning studio dashboard results/benchmark_full

# 7. Landscape rendering by ray-marching the learned SDF (no dataset / height grid)
#    bin/tsl-render sphere-traces the TSLM model field directly: SDF-gradient
#    normals, SDF-traced sun shadows, SDF ambient occlusion, procedural sky/clouds.
./bin/tsl-render results/benchmark_full/baseline/model.tslm \
  --eye-xz 1000,5350 --clearance 470 --target 3300,1250,2600 --fov 46 \
  --sun-az 270 --sun-el 18 --exposure 1.0 --max-steps 2400 \
  --width 1280 --height 720 --ss 2 --out renders/landscape.ppm
PYTHONPATH=python python3 scripts/render_landscape.py \
  --model results/benchmark_full/baseline/model.tslm --preset hero \
  --out renders/landscape_neural_sdf.png

# 8. Build the LaTeX reports
make docs
```

Python requirements: Python ≥ 3.10 and NumPy (Pillow and matplotlib for the
studio renderer/dashboard, PyQt6 optional for the desktop shell).  PyTorch is
optional: the package ships its own NumPy reverse-mode autodiff engine
(`python/terrain_learning/autodiff/`) as the guaranteed CPU training backend;
CUDA/ROCm are never required or assumed.  `pip install -e python/` installs
the package and the `terrain-learning` console script.

Native build requirements: `g++` (C++20), `make`; optional `pkg-config`
probes for Vulkan (`libvulkan`, headers vendored in `third_party/vulkan_c/`)
and GDAL; `glslc` or `glslangValidator` for shaders; `pdflatex` for docs.

## Repository layout

```
Makefile                     native build, shaders, tests, docs
configs/                     versioned experiment configurations (JSON)
datasets/registry.json       versioned dataset manifest (metadata + checksums)
datasets/splits.json         geographic train/validation/test regions
datasets/cache/              git-ignored raw/processed data and sample caches
docs/                        LaTeX research/architecture/plan/dataset/final reports
python/terrain_learning/
  autodiff/                  NumPy reverse-mode AD (Tensor, MLP, Fourier/hash encoders, Adam)
  datasets/                  registry, TSLH raster + GDAL CLI warp, OSM vectors,
                             LAS/LAZ, OBJ/PLY meshes, ground truth, simulated cave, splits
  grammar/                   typed SDF graph, primitives/operators, evaluator, fit,
                             macro discovery, versioned primitive library
  models/                    NeuralSdf, HybridModel, SymbolicModel
  training/                  losses, trainer, samplers, active learning, metrics
  evolution/                 genome, NSGA-II/Pareto archive, genetic operators, engine, CLI
  topology/                  voxel metrics, river connectivity, cubical persistent homology
  lod/                       NeuralOctree builder (.tslo), LoD distillation and evaluation
  export/                    TSLM writer + independent reference evaluator
  evaluation/                experiment drivers (baseline/grammar/hybrid/active/cave)
  studio/                    offscreen synchronized renderer, CLI, dashboard, PyQt6 shell
src/
  core/                      Json, SHA-256, Config, Math, Log, Hardware
  data/                      TSLH Heightfield reader/writer (slope-scaled approx SDF)
  geospatial/                GDAL warp (optional)
  geometry/                  voxel topology (components, cavities, Euler, tunnels)
  grammar/                   native SDF graph evaluator (mirrors Python formulas)
  neural/                    native neural SDF inference (Fourier + hash grid + residual)
  runtime/                   TSLM loader/validator, Model facade, conservative march,
                             engine-compatible octree raymarch table bridge
  octree/                    NeuralOctree builder, safe dedup, .tslo serialization
  vulkan/                    headless Vulkan 1.3 compute inference (Fourier MLP)
  tools/                     tsl-data, tsl-inspect, tsl-run, tsl-render (SDF ray-marched landscapes)
shaders/neural_sdf.comp      Vulkan compute shader (Fourier MLP + bounded residual)
tests/python/, tests/cpp/    Python unittest suite + native C++20 test suite
benchmarks/                  benchmark notes; generated results live under results/
```

## What is implemented and tested

- **Datasets.** Registry schema validation and checksums; local assets imported
  from the engine tree: Madeira Copernicus DEM GLO-30 DSM tiles (3 tiles,
  checksums verified), Lisbon EU-DEM v1.1 zipped tiles (16 tiles), OSM water and
  forest extracts (ODbL).  Five regions (6 km × 6 km, 200×200 at 30 m) are
  prepared as `.tslh` heightfields: Madeira central/west/east, Porto Santo and
  Lisbon NW.  CRS reprojection via GDAL, no-data handling, vector masks with
  width uncertainty, LAS parsing/gridding, OBJ/PLY meshes, voxel SDFs and
  geographic split isolation.
- **Ground truth.** Slope-scaled approximate heightfield SDF
  $(y-h(x,z))/\sqrt{1+|\nabla h|^2}$ with explicit target types, confidence,
  provenance (`observed`/`derived`/`simulated`/`missing`), surface normals and
  unknown-region masking; analytic plane validation (error $<10^{-3}$);
  measured conversion error; mesh/volume ground truth; explicitly labelled
  simulated cave volumes.
- **Neural SDF baseline.** Fourier and hash-grid encodings, configurable MLP,
  exact Eikonal/normal gradients via forward-mode duals in the autodiff graph,
  Adam with cosine schedules, checkpoints, validation selection, export to
  `.tslm`.  Trained on dense Madeira samples and evaluated on a spatially
  held-out block, the whole region and cross-region zero-shot transfer.
- **SDF grammar.** Typed DAG with 15 primitives (including terrain-oriented
  ridge/valley/channel/cliff segments and heightfield patch) and 11 operators
  (CSG, smooth CSG, transforms, bounded deformation, repeat), parameter
  specifications and ranges, bounds, Lipschitz propagation, validation,
  canonical structure hashing, gradient-based fitting, macro discovery with
  exact-preservation verification and a versioned primitive library with
  lineage/usage statistics.  Python and C++ evaluators agree on fixtures.
- **Hybrid model.** Symbolic base + bounded residual $A\tanh(f/A)$ trained with
  SDF/Eikonal/normal losses (base gradient included in Eikonal), exported as
  `kind = hybrid`.
- **Evolution.** Immutable genomes with stable ids, structural graph mutations
  (add/remove/replace primitive, change operator, swap connection, perturb
  blend radius, bounded deformation, introduce macro), compatible subtree
  crossover, architectural mutation, NSGA-II non-dominated sorting/crowding,
  novelty scoring among feasible candidates, persistent Pareto archive and five
  champions, catastrophic-regression constraints (topology + regional ledger),
  failed-candidate recovery, generation checkpoints, safe stop/resume and
  lineage.
- **Active learning.** Error/uncertainty/feature/uniform mix with a spatial
  coverage floor; equal-budget uniform vs adaptive experiment.
- **Topology.** Voxel connected components, enclosed cavities, Euler
  characteristic and tunnel count (C++/Python identical), river connectivity,
  optional cubical persistent homology; known-shape tests; simulated cave
  passage pinch-off failure detection.
- **Neural octree and LoD.** Adaptive octree with eight-corner samples and
  representation references, interior-verified deduplication (a test proves
  equal-corner/different-interior leaves are never merged), `.tslo`
  serialisation, LoD distillation from teacher + real data, feature
  preservation (ridges/peaks/valleys/rivers/lakes), topology agreement,
  transition consistency, per-level `.tslm` files and shared `lod_levels`.
- **Native runtime and Vulkan.** Strict `TSLM` validation (magic, version,
  manifest, block alignment/bounds, per-block + file SHA-256), float32 CPU
  inference matching Python to $<10^{-3}$ m, conservative raymarcher using the
  validated analytic Lipschitz bound with sign-change bisection fallback and
  explicit flags, neural octree builder/dedup, 96-byte engine raymarch-record
  bridge (layout mirrors `OctreeRaymarchNode` + 48-byte roots), Vulkan 1.3
  compute inference (Fourier MLP + bounded residual) matching CPU within
  tolerance on RADV and llvmpipe with explicit rejection of unsupported
  architectures.
- **Studio.** CLI for datasets, monitor, synchronized-camera comparison
  rendering (reference, learned models, error heatmaps, octree lattice), LoD
  inspection, primitive discovery viewer and benchmark dashboard; optional
  PyQt6 shell.

## Model format (TSLM v1)

`magic "TSLM" | u32 version=1 | u32 flags | u32 manifest_len | u64 created |
UTF-8 JSON manifest | zero padding to 16 bytes | binary blocks (16-byte
aligned, little-endian float32/int32/uint8) | 32-byte SHA-256 of all preceding
bytes`.  Blocks carry their own offsets, shapes, dtypes and SHA-256 digests.
The manifest stores bounds, units, sign convention, kind
(`neural_mlp`/`symbolic_graph`/`hybrid`), architecture, graph JSON (macros
expanded), optional `lod_levels`, Lipschitz metadata (type, value, whether it
is a validated bound), empirical-uncertainty metadata (never labelled a
guaranteed bound), validation metrics, training configuration and dataset
provenance.

## Data licensing

- Copernicus DEM GLO-30 (Madeira): © ESA / Copernicus, free use with
  attribution; data adapted.
- EU-DEM v1.1 (Lisbon): produced using Copernicus data and information funded
  by the European Union; free use with attribution; data adapted.
- OpenStreetMap extracts: © OpenStreetMap contributors, ODbL 1.0
  (https://www.openstreetmap.org/copyright); adapted extracts.

Cave experiments use **simulated** geometry only (no measured cave dataset is
present locally).  See `docs/terrain_sdf_learning_dataset_strategy.tex` and
`datasets/registry.json`.

## Known limitations (summary)

- Heightfield targets are approximate SDFs, not exact Euclidean distances;
  surface-only DEMs contain no underground information.
- The analytic Lipschitz bound of the neural models is valid but loose, so
  conservative raymarching can need thousands of steps; the bound is reported
  and the runtime applies a bisection sign-change fallback.
- Symbolic/hybrid bounds are not marked validated (approximate terrain
  primitives), so the runtime uses its fallback conservative stepping there.
- Zero-shot transfer of an unconditional coordinate neural field to another
  geographic region is poor by construction; transfer requires region-specific
  training/adaptation, and the benchmark reports this explicitly.
- Vulkan inference supports Fourier MLPs only (hash grids, symbolic graphs and
  hybrid base graphs fall back to CPU with an explicit reason).
- Persistent homology is an optional bounded-resolution utility, not a
  differentiable loss.
- No engine-side loader for the bridge table is included; the original
  `vulkan-engine` is untouched.

## Recorded results and tests

The benchmark artefacts for the recorded run live under
`results/benchmark_full/` (git-ignored) and are summarised in
`docs/terrain_sdf_learning_final_report.tex` / `.pdf` (regenerate with
`PYTHONPATH=python python3 scripts/write_final_report.py results/benchmark_full
&& make docs`).  The automated suites pass with
**386 C++ checks (0 failures, 0 skipped)** and **49 Python tests (0 failures,
0 skipped)**; logs and parsed counts are written by
`python3 scripts/run_tests.py` to `results/test_summary.json`.

Highlights from the recorded run (all numbers are in the final report):
the neural baseline (10,945 parameters) reaches 26.4 m whole-region surface
height MAE / 40.2 m RMSE on real Madeira data and 116.5 m MAE on a spatially
held-out 900 m block, with 0 topology violations; zero-shot transfer to other
regions is poor (221–926 m MAE) and reported as such.  The symbolic grammar
(13 nodes, 75 parameters) reaches 107.7 m held-out height MAE, the hybrid model
108.6 m; macro discovery found and accepted a reusable ridge-composition macro
(node count 82 → 58 at ~1e-12 m preservation difference); the simulated-cave
topology study detects a compressed candidate with slightly lower geometric
error but 23 disconnected components and a closed thin passage; the LoD
ladder and Vulkan/CPU/C++ parity results are tabulated in the report
(Python ↔ C++ parity ≤ 3.8e-4 m; Vulkan ↔ CPU ≤ 1e-3 m).

Full details, measurements and next steps are in
`docs/terrain_sdf_learning_final_report.tex`.
