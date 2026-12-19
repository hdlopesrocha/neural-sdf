# neural-sdf

The repository is `neural-sdf` (all source, datasets metadata, benchmarks, renders and reports live together here). The Python package keeps the import name `terrain_learning` for backward compatibility with previous scripts and tests.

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

# 8. Terrain-realism workflows:
#    Explicit DGT LiDAR import plan (planning only; requires a local tile
#    catalogue; never downloads at startup) and high-resolution configs
#    (catalog can be a local JSON catalogue or queried live from the public DGT
#    CDD STAC API with --stac; tile downloads require a CDD account cookie via
#    --auth-cookie-file/DGT_CDD_COOKIE)
PYTHONPATH=python python3 scripts/import_dgt_lidar.py --stac \
  --bounds-wgs84 -9.2 38.6 -9.0 38.8 --products MDT MDS --resolution 2.0 \
  --max-download-mb 250 --plan-out results/dgt_plan.json
PYTHONPATH=python python3 -m terrain_learning benchmark run --config configs/terrain_feature_aware.json

#    Controlled real-data comparison A-G and ray-march benchmark
PYTHONPATH=python python3 scripts/run_realism_experiments.py --steps 350 --batch-size 512
PYTHONPATH=python python3 scripts/benchmark_raymarch.py

#    Complete Vulkan GPU ray-marcher (explicit CPU fallback for unsupported models)
./bin/tsl-render results/realism_controlled/model_G_lod_distilled.tslm \
  --backend vulkan --coarse results/realism_controlled/model_A_baseline.tslm \
  --width 640 --height 360 --out renders/realism_terrain/gpu.ppm
#    Optional octree-derived spatial LoD weight grid (per-sample blending)
./bin/tsl-render tests/python/fixtures/tiny_plane.tslm --backend vulkan \
  --coarse tests/python/fixtures/tiny_plane_coarse.tslm \
  --lod-octree tests/python/fixtures/tiny_plane_octree.tslo --lod-grid 8 \
  --width 640 --height 360 --out rendered_spatial_lod.ppm
#    Automatic certified interval local Lipschitz bounds in conservative CPU march
./bin/tsl-run march tests/python/fixtures/tiny_plane.tslm \
  --origin 20,80,-20 --dir 0.3,-0.65,0.7 --cell-size 10 --certified-local

#    Extended synchronized Studio comparison (reference/heatmaps/LoD/steps/render)
PYTHONPATH=python python3 -m terrain_learning studio compare --region madeira_central \
  --models final=results/realism_controlled/model_G_lod_distilled.tslm \
  --extended --lod-boundaries --ray-steps --raymarch-backend vulkan --out-dir renders/studio_ext

# 9. Build the single consolidated LaTeX report (docs/neural_sdf_earth_intelligence_report.tex)
make docs
```

## Results and visual screenshots

Everything is consolidated into one technical report:
`docs/neural_sdf_earth_intelligence_report.pdf` (118+ pages, with the visual
results gallery and detailed historical parts).  Raw benchmark outputs are in
`results/` and `benchmarks/earth_system_benchmark.json`.

**Controlled real-data A--G comparison (Madeira, 30 m DEM, short budget):**

| Model | val wMAE (m) | height block MAE (m) | height RMSE (m) | size (bytes) |
|---|---:|---:|---:|---:|
| A baseline | 126.558 | 333.08 | 388.18 | 13584 |
| B exact triangulated GT | 126.530 | 214.86 | 250.26 | 13600 |
| C feature-aware | 128.320 | 291.81 | 328.58 | 13568 |
| D multiscale neural | 126.207 | 149.30 | 170.19 | 15824 |
| E hierarchical progressive | 126.463 | 201.68 | 233.37 | 21536 |
| F hierarchical adaptive | 126.358 | 148.15 | 167.86 | 21552 |
| G LoD-distilled final | 126.176 | 149.17 | 170.10 | 11200 |

![Controlled realism comparison A-G](docs/figures/realism_comparison.png)

**Studio screenshots for different models on the same camera/region**
(reference, A baseline, C feature-aware, E hierarchical, G distilled final;
individual PNGs in `renders/realism_terrain/studio_compare/view_*.png`):

![Synchronized Studio comparison of different models](renders/realism_terrain/studio_compare/comparison.png)

**Direct SDF ray-marched landscape results for different model types**
(neural baseline, symbolic graph, hybrid graph+residual, evolution champion):

![Landscape model comparison](renders/landscape_comparison.png)

**Vulkan GPU ray-marching screenshots:**

![Vulkan GPU baseline landscape](renders/realism_terrain/vulkan_gpu_baseline_landscape.png)

![Vulkan GPU spatial LoD landscape](renders/realism_terrain/vulkan_gpu_spatial_lod_landscape.png)

![Ray-marching benchmark](docs/figures/raymarch_benchmark.png)

**Earth Intelligence generation and feature-discovery screenshots:**

![Conditional VAE generated synthetic landscapes](docs/figures/earth_generation_samples.png)

![Discovered natural feature prototypes](docs/figures/earth_feature_prototypes.png)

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
configs/                     versioned experiment configurations (JSON) incl. earth_*.json
datasets/registry.json       versioned dataset manifest (metadata + checksums)
datasets/splits.json         geographic train/validation/test regions
datasets/cache/              git-ignored raw/processed data and sample caches
docs/                        LaTeX research/architecture/plan/dataset/final reports
python/terrain_learning/
  autodiff/                  NumPy reverse-mode AD (Tensor, MLP, Fourier/hash encoders, Adam)
  datasets/                  registry, TSLH raster + GDAL CLI warp, OSM vectors,
                             LAS 1.0-1.4/LAZ, DGT import workflow, adaptive gridding,
                             geomorphology/hydrology, adaptive triangulation + BVH
                             exact ground truth, OBJ/PLY meshes, ground truth, cave, splits
  grammar/                   typed SDF graph, primitives/operators, evaluator, fit,
                             macro discovery, versioned primitive library
  models/                    NeuralSdf, HierarchicalNeuralSdf, HybridModel, SymbolicModel,
                             conditioned/multi-task, temporal 4D and conditional VAE models
  processes/                 Natural Process Learning reference simulations + budgets
  geology/                   geological causal graph, layered subsurface, separate water
  datasets/multimodal.py     provenance contract, land--ocean field, conditioning provider
  datasets/temporal.py       temporal terrain dataset with measured/derived/simulated provenance
  spectral.py                resolution-aware spectral/anisotropic/wavelet/variogram analysis
  natural_features.py        self-supervised contrastive feature discovery / prototypes
  evaluation/naturalness.py  12-component Naturalness Score + sensitivity
  evaluation/transfer.py     measured few-shot cross-region adaptation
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
  vulkan/                    headless Vulkan 1.3 compute inference, fused two-model
                             LoD blend and complete GPU ray-marching renderer
  tools/                     tsl-data, tsl-inspect, tsl-run, tsl-render (CPU/Vulkan SDF landscapes)
shaders/neural_sdf.comp      Vulkan compute inference (Fourier MLP + bounded residual)
shaders/lod_blend.comp       fused two-model Vulkan LoD blend compute shader
shaders/terrain_render.comp  complete single-dispatch Vulkan GPU terrain renderer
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
- **Terrain realism implementation (see the consolidated report
  `docs/neural_sdf_earth_intelligence_report.tex` / `.pdf`).**
  - *Datasets:* native streaming LAS 1.0-1.4 formats 0-10 (RGB/NIR, GPS,
    scanner metadata, VLR/WKT/GeoTIFF CRS and vertical reference), streaming
    `laspy`+`lazrs` LAZ (real packages/compressed LAZ roundtrip tested plus
    explicit missing-dependency diagnostics and malformed-.laz rejection);
    fixed elevation-axis bug; explicit source-to-local axis contract;
    separate ground DTM / above-ground / surface DSM gridding; adaptive
    per-cell robust plane gridding with outlier rejection, nodata preservation,
    confidence/uncertainty and confidence-weighted tile merge; DGT mainland
    public STAC catalog search (`search_dgt_stac`) verified live (portal
    `cdd.dgterritorio.gov.pt`, EPSG:3763, CC-BY-4.0, collections MDT/MDS/LAZ)
    with explicit bounds/products/resolution/max-download-size planning,
    checksum-verified local/file/HTTP import and auth-cookie support
    (`datasets/dgt_lidar.py`, `scripts/import_dgt_lidar.py --stac`; no automatic
    startup downloads; tile downloads require a CDD account session); explicit
    geoid/vertical-datum conversion (`datasets/vertical.py`) and non-rigid
    Gaussian-RBF coordinate alignment (`datasets/alignment.py`, approximate SDF
    target scaling flagged).
  - *Geomorphology and ground truth:* multiscale physical-metre slope, aspect,
    profile/plan/mean/Gaussian curvature, roughness, TPI, openness,
    ridge/valley/peak/channel likelihoods and normal/elevation variation with
    nodata exclusion and resolution-limit metadata; D8 flow direction/
    accumulation/channels/watersheds/lakes; independently stored feature
    masks with provenance; adaptive crack-free quadtree triangulation, BVH
    closest-point queries, watertight solid closing and exact signed distance
    for validated closed solids vs explicit unsigned distance for open patches;
    approx-vs-triangulated error measurement.
  - *Sampling and caches:* per-sample categories (surface/curvature/ridge/
    valley/cliff/channel/peak, resolution-aware near bands, adaptive
    error/uncertainty, stratified volume), dataset quality JSON/PNG reports,
    and fingerprinted sample-cache invalidation over source checksum, product
    ID, processing/ground-truth/sampling/feature versions, CRS/vertical/
    resolution metadata, counts, seed, boxes and feature/band config.
  - *Training:* `HierarchicalNeuralSdf` (`D_global + R_medium + R_fine`,
    bounded residuals, progressive global->medium->fine->joint stages,
    checkpoints, Python and native C++ hierarchical TSLM evaluation with
    Python/C++ parity; Vulkan rejects hierarchical explicitly and uses CPU
    fallback), trained heteroscedastic log-variance head
    (`HeteroscedasticNeuralSdf`, Gaussian NLL, bounded log-variance, TSLM
    export, Python sigma/calibration, native C++ mean parity), extended
    configurable surface/feature/curvature/multiscale/gradient-consistency/
    topology/heteroscedastic losses with independent logging, sampler
    category/spatial/coverage strategies, and dedicated
    `configs/terrain_*.json` configurations; certified interval-arithmetic
    local Lipschitz bounds (Python + C++).
  - *LoD validation:* independent per-level checks for missing peaks,
    collapsed ridges, disconnected valleys/channels, surface holes, normal
    discontinuities, transition popping and abrupt geometry changes with
    JSON/Markdown reports.
  - *Rendering:* CPU marcher gains optional certified local Lipschitz callback,
    cell-boundary step clamping, adaptive geometric-normal epsilon and
    geometric/material normal separation, plus automatic per-cell certified
    interval bounds (`Model::localIntervalLipschitz`,
    `useCertifiedLocalLipschitz`, `tsl-run march --certified-local --cell-size`);
    complete Vulkan GPU renderer `terrain_render.comp` performs camera rays,
    bounds intersection, neural inference, adaptive marching/bisection, fused
    fine+coarse view-distance LoD or octree-derived 3D spatial LoD weight grid
    (`--lod-octree/--lod-grid`), normals, shadows, AO, geometry-derived
    materials, sky/clouds/fog, ACES tone mapping and output readback in one
    dispatch with buffer reuse; unsupported models fall back explicitly to CPU.
  - *Studio:* extended synchronized views (triangulated reference, normal/
    curvature error heatmaps, feature-preservation classes, sample density/
    uncertainty, LoD boundaries, ray-step diagnostics, CPU/Vulkan raymarched
    view) and recorded visual outputs under `renders/realism_terrain/`.
- **Audit hardening (Stages A--F plus deferred-work pass; detailed in the
  audit parts of `docs/neural_sdf_earth_intelligence_report.tex`).**
  Explicit `EXACT_SDF` / `APPROXIMATE_SDF` / `IMPLICIT_FIELD` /
  `UNKNOWN_DISTANCE_FIELD` classification propagated through `SampleSet`
  (legacy NPZ files still load), generators, loss semantics and manifests
  (`field_classification`, `distance_validity` separate from `lipschitz`);
  simulated cave targets relabelled approximate; field-aware Eikonal modes
  (`auto`/`unit`/`off`), opt-in approximate weight, surface-band and adaptive
  error weighting; validated-Lipschitz empty-space certificates, uncertain
  cell states, multi-criteria/feature-priority octree subdivision in Python
  and C++; multi-resolution topology ladder and feature-specific reports
  (terrain/cave/river/lake/cliff); representation-level evolution fields
  (spatial decomposition, tile LoD allocation, hierarchical/local residuals,
  shared and feature-specific components, encoding/hash-grid mutation),
  extended configurable objectives, progressive screen/medium/full evaluation
  and structure/primitive/spatial-behaviour diversity; bucketed deduplication
  with geometric descriptors, optional cubic-rotation/translation/scale
  equivalence verification, shared instance records and compression reports;
  feature-driven spatial LoD policy, feature-aware distillation probes/losses
  and spatial transition blending with numerical continuity checks; calibrated
  Eikonal mode (`eikonal_mode="calibrated"`, target gamma for approximate
  fields); built-in evolution objectives for GPU cost, cross-region
  generalisation, LoD transition error proxy and calibrated weight-perturbation
  ensemble uncertainty, plus optional multi-region training augmentation; C++
  `SpatialLod` runtime blending and batched per-point LoD selection/evaluation
  (Vulkan compute for supported models, CPU fallback otherwise), enhanced
  `Model::selectLoD` with feature/topology/view-dependent importance, compact
  TSLO v2 shared-representation serialization and trilinear runtime evaluation
  (`evalTrilinear`, `tsl-run eval-octree`), C++ octree feature/gradient/
  curvature priority parity, tightened Fourier Lipschitz bound and opt-in
  empirical ray-marching fallback (explicitly flagged uncertain).

## Model format (TSLM v1)

`magic "TSLM" | u32 version=1 | u32 flags | u32 manifest_len | u64 created |
UTF-8 JSON manifest | zero padding to 16 bytes | binary blocks (16-byte
aligned, little-endian float32/int32/uint8) | 32-byte SHA-256 of all preceding
bytes`.  Blocks carry their own offsets, shapes, dtypes and SHA-256 digests.
The manifest stores bounds, units, sign convention, kind
(`neural_mlp`/`symbolic_graph`/`hybrid`), architecture, graph JSON (macros
expanded), optional `lod_levels`, Lipschitz metadata (type, value, whether it
is a validated bound), explicit field classification and distance-validity
metadata (`is_exact_sdf`, Eikonal/surface/normal estimators, bound-validation
method; separate from the Lipschitz upper bound), empirical-uncertainty
metadata (never labelled a guaranteed bound), validation metrics, training
configuration and dataset provenance.

Checksum metadata (`manifest.checksums = {algorithm: "SHA-256",
block_digests_included: true, file_digest: "trailing_32_bytes"}`) is inserted
before the manifest is serialized; the file digest itself is the trailing
32-byte SHA-256 over all preceding bytes.  Python and C++ validate the same
invariants: header/magic/version, manifest schema/bounds and size limit,
unique non-empty block names, known dtypes, positive shape dimensions with
overflow-safe size limits, shape/nbytes agreement, 16-byte aligned offsets
at or after the padded manifest end, non-overlapping block payloads, per-block
digests and trailing file digest.  Backward compatibility with v1 files that
omit `checksums`/field-classification metadata is preserved.

## Earth Intelligence extension (multimodal, NPL, 4D, spectral, generative)

This extension adds optional Earth-system research components on top of the
existing SDF stack (see `docs/neural_sdf_earth_intelligence_report.tex` and
the tracked benchmark `benchmarks/earth_system_benchmark.json`; Markdown summary under `results/earth_benchmark/`):

- **Multimodal dataset & provenance** (`datasets/multimodal.py`,
  `datasets/conditioning.py`): required layer provenance contract, explicit
  CRS/vertical-reference/resolution checks, duplicate/conflict and
  spatial-leakage checks, TSLH/NPY/GeoTIFF layer loading, conditioning
  provider (masked numeric + categorical embeddings), continuous land--ocean
  solid field (`LandOceanField`) with separate ocean/lake/river water
  semantics.  GEBCO, EMODnet, LNEG geological maps, WorldClim, ERA5-Land,
  Sentinel-2 and Landsat are added to the registry as **catalogued only**;
  no external product is downloaded.  Real local Madeira/Lisbon data remain
  the only measured terrain sources; the land--ocean benchmark demo uses an
  explicitly synthetic bathymetry prior.
- **Natural Process Learning** (`processes/npl.py`): deterministic
  stream-power landscape evolution with D8 drainage, sediment routing and
  deposition, thermal diffusion/talus, uplift/fold/fault fields, coastal
  wave/beach/delta/dune, volcanic cone/lava channels and karst dissolution/
  sinkholes.  Snapshots, parameters, mass/volume budgets and simulated
  `SampleSet`s are saved with synthetic/simulated provenance; SPH/phase-field
  and SWE solvers were evaluated and not selected.  Optional Tarboton-style
  D-infinity triangular-facet split routing/accumulation is implemented in
  `datasets/geomorphology.py` (`extract_hydrology(..., routing="dinf")`;
  default remains D8 for compatibility).
- **Conditioned hierarchical & multi-task models**
  (`models/conditioned.py`, `models/multitask.py`): zero-initialised bounded
  FiLM gates on medium/fine branches, bounded Fourier condition residual,
  masked numeric validity and missing-category embedding, fixed-condition
  analytic Lipschitz bound, separate masked regression/classification heads
  and extended conditioned/multi-task `SampleSet` persistence.  A fixed-
  condition snapshot can be distilled with `distill_conditioned_snapshot` to
  a standard exportable `NeuralSdf` student; fixed-condition/time snapshots
  are exported as `neural_mlp` TSLM and validated on native CPU/Vulkan (warm
  GPU ~0.17-0.18 µs/pt vs CPU ~1.3 µs/pt, measured).  The full conditioned/
  multi-task/temporal graphs remain Python research architectures (no full-
  graph native/Vulkan claim).
- **Temporal 4D model** (`models/temporal.py`, `datasets/temporal.py`):
  `D(x,y,z,t,c)` with Fourier time features or learned keyframe latent
  interpolation, spatial-only Eikonal constraints, temporal smoothness,
  per-epoch measured/derived/simulated provenance, explicit GDAL GeoTIFF
  multi-epoch loading (`from_raster_files`) with common-grid warp, nodata and
  vertical-reference checks, and fixed-time snapshot distillation to a
  standard exportable `NeuralSdf` student.
- **Spectral & Naturalness** (`spectral.py`, `evaluation/naturalness.py`):
  resolution-aware radial/directional power spectra, Haar wavelets,
  structure tensor, variograms, scale roughness, fractal proxy, spectral loss
  and a 12-component Naturalness Score with measured/statistical/simulated
  reference separation, unavailable-label handling, optional diagnostic
  aggregate and weight sensitivity.  Evolution objectives add
  `naturalness_error`, `spectral_consistency_error`,
  `hydrological_consistency_error` and `model_memory_kb`; a tiny
  multi-objective evolution run integrating naturalness/memory is included.
  Feature-aware spatial LoD policy additionally incorporates derived D8
  channel/lake masks, optional uncertainty maps and conditioning/prototype-
  importance maps.
- **Generative & feature discovery** (`models/generative.py`,
  `natural_features.py`): lightweight conditional VAE over synthetic
  process-conditioned presets with differentiable resolved-band DFT spectral
  auxiliary loss, diversity/memorisation/condition-response evaluation;
  self-supervised InfoNCE patch projection, deterministic prototype clustering
  (`cluster_NN` non-authoritative labels), similarity search and provenance-
  linked prototype tokens/sheets; a measured prototype-token conditioning
  ablation is included in the benchmark.  No 3D diffusion model is claimed.
- **Geological causal graph & subsurface semantics**
  (`geology/causal.py`, `geology/subsurface.py`): inspectable hypothesis/
  process-model DAG with paired deterministic NPL `do` interventions;
  approximate layered interfaces/units with explicit synthetic-prior vs
  measured provenance; separate water/solid fields.  Surface DEMs are never
  presented as observed underground geology.
- **Cross-region transfer** (`evaluation/transfer.py`): measured few-shot
  adaptation cost and held-out block/region evaluation using real cached
  regions with geographic splits and explicit local-frame translation.

Reproduce the Earth System Benchmark (all sections in ~15-25 s on the shared CPU depending on cache/GPU clock state):

```bash
python3 scripts/run_earth_intelligence_benchmark.py
python3 scripts/run_earth_intelligence_benchmark.py --sections multimodal,npl,conditioned,temporal
cat results/earth_benchmark/earth_system_benchmark.md
make docs   # builds the single docs/neural_sdf_earth_intelligence_report.pdf
```

Benchmark improvements are reported only when measured: for example, the
Fourier temporal model reduced held-out simulated-snapshot weighted MAE from
1.762 m to 0.961 m versus a static baseline of 1.020 m; in the 300-step
conditioned/multi-task synthetic equal-budget comparison conditioned and
multi-task models improved validation wMAE over the hierarchical baseline
(15.715/15.780 vs 16.635 m) while exposing condition response (~3.0--3.1 m) and
masked task errors; prototype-conditioning tokens improved synthetic validation
reconstruction RMSE (20.938 -> 20.300 m) under an explicit side-information
caveat; the spectral-auxiliary VAE run regressed reconstruction/spectral
metrics versus its ablation.  Fixed-snapshot distillation to `neural_mlp` TSLM
validated native CPU/Vulkan parity (conditioned: 2.40 m mean teacher error,
Vulkan 1.43 vs CPU 2.12 us/pt, max GPU-CPU diff 3.8e-5 m; temporal: 0.380 m
teacher error, Vulkan 0.286 vs CPU 1.53 us/pt, max diff 3.3e-6 m; warm GPU
latency varies with integrated-GPU clock state).  The layered subsurface model can also be exported as a multi-field Python-only
TSLM kind (`layered_subsurface_implicit`, `eval_layered_tslm`; natively rejected)
and temporal data support explicit GDAL-warped GeoTIFF epochs with alignment,
nodata and vertical-reference checks.  A tiny
1-generation Pareto evolution run with naturalness/memory objectives produced
3 archive entries and exposed measured accuracy/naturalness/memory trade-offs
(accuracy champion 104.68 m wMAE / 0.525 naturalness error / 7.02 KB vs
naturalness-favoured hybrid 0.465 error / 158.23 m wMAE / 39.95 KB vs symbolic
0.176 KB / 159.30 m wMAE).  Real-data reconstruction metrics still come from
the short-budget controlled A--G run.  Unsupported full research graphs are
explicitly marked Python-only; CPU/Vulkan support for exported snapshots is
validated; other CPU/Vulkan support below is unchanged.

### CPU / Vulkan compatibility matrix

| Model / feature | CPU C++ `Model` | Vulkan compute | Notes |
|---|---|---|---|
| Fourier MLP (`fourier`) | yes | yes | Bounded tanh residual output supported; CPU/GPU parity tested |
| Plain MLP (`none`) | yes | yes | Supported by shader path |
| Hash grid (`hash`, `fourier_hash`) | yes | no | Rejected explicitly by `VulkanInference::supports`; CPU fallback |
| Symbolic SDF graph | yes | no | Rejected explicitly; CPU only |
| Hybrid (graph + residual) | yes | neural residual only | Host adds symbolic base on CPU; parity tested against CPU residual |
| Shared SDF components | yes (TSLO v2 writer + loader) | n/a (octree runtime CPU) | Compact TSLO v2 stores one normalized corner table + shared-leaf references/overrides; Python/C++ write and load it (`save`/`saveCompact`, `tsl-run octree-build --compact`), and evaluate via `evalTrilinear` / `tsl-run eval-octree` |
| Hierarchical/spatial LoD | C++ `SpatialLod` API | fused `lod_blend.comp` shader + batched grouping | `BlendedLodModel` smoothstep transition uses one fused Vulkan two-model dispatch for supported neural models (sequential Vulkan/CPU fallback otherwise); `BatchedLodRuntime` selects per-point levels with feature/topology importance and groups Vulkan evaluation; not yet wired into an external engine renderer |
| LoD ladder models | yes | per-model | Each level is a separate TSLM; no batched GPU LoD transition |
| Hierarchical model (`hierarchical_neural_mlp`) | yes (Python and C++ CPU runtime, parity tested) | no | Native C++ sums active branches; Vulkan rejects multi-branch explicitly and falls back to CPU; GPU deployments use single-network distilled students (experiment G) |
| Complete GPU ray-marcher (`terrain_render.comp`) | CPU reference `tsl-render` | yes (Fourier/plain MLP) | Single-dispatch GPU pipeline with fused fine+coarse view-distance LoD and optional octree-derived 3D spatial LoD grid (`--lod-octree/--lod-grid`); `--backend cpu|vulkan|auto`; unsupported models fail explicitly and fall back to CPU unless `--require-gpu` |
| Heteroscedastic model (`heteroscedastic_neural_mlp`) | mean field yes (Python/C++ parity) | mean field yes | Trained bounded log-variance head; Python `eval_tslm_sigma` + calibration; native runtime evaluates the SDF mean field |
| Conditioned / multi-task / temporal 4D research graphs | no (full graph Python only) | no | Validate in Python; fixed-condition/time snapshot distillation (`distill_conditioned_snapshot` / `distill_temporal_snapshot`) exports a standard `neural_mlp` TSLM validated on native CPU and Vulkan |

## Data licensing

- Copernicus DEM GLO-30 (Madeira): © ESA / Copernicus, free use with
  attribution; data adapted.
- EU-DEM v1.1 (Lisbon): produced using Copernicus data and information funded
  by the European Union; free use with attribution; data adapted.
- OpenStreetMap extracts: © OpenStreetMap contributors, ODbL 1.0
  (https://www.openstreetmap.org/copyright); adapted extracts.

Cave experiments use **simulated** geometry only (no measured cave dataset is
present locally).  See the dataset-strategy part of
`docs/neural_sdf_earth_intelligence_report.tex` and `datasets/registry.json`.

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
- Vulkan inference and the new full GPU renderer support Fourier/plain MLPs
  only (hash grids and symbolic graphs are rejected explicitly; hybrid models
  evaluate only the neural residual on Vulkan and the symbolic base on CPU).
  `BlendedLodModel` uses a single fused Vulkan two-model LoD shader for
  supported models (sequential Vulkan/CPU fallback otherwise); the complete
  GPU renderer supports fine+coarse view-distance blending and an optional
  octree-derived 3D spatial LoD weight grid (not full octree texture/trilinear
  neural payload evaluation), and is not wired into an external engine
  renderer.  The analytic Lipschitz bound remains valid but loose; automatic
  certified interval local cell bounds are implemented for Fourier/plain MLPs
  in Python and C++ and integrated as opt-in per-cell CPU marching
  (`useCertifiedLocalLipschitz`), while hash grids remain excluded.  Opt-in
  empirical fallback reaches surfaces but is explicitly flagged uncertain.
- Persistent homology is an optional bounded-resolution utility, not a
  differentiable loss.
- No engine-side loader for the bridge table is included; the original
  `vulkan-engine` is untouched.
- Real DGT LiDAR product files still require a registered CDD account session;
  the public STAC catalog/metadata and explicit planning workflow are verified
  live, but no real DGT files are bundled/downloaded without user credentials.
  Real LAZ streaming is verified with laspy+lazrs installed; missing optional
  packages produce explicit diagnostics.
- Hierarchical TSLM evaluates on the native C++ CPU runtime; the Vulkan GPU
  path rejects multi-branch hierarchical models explicitly (CPU fallback).
  Trained heteroscedastic sigma evaluation/calibration is Python-side while
  native C++/Vulkan evaluate the mean field.  Geoid conversion and non-rigid
  RBF alignment require explicit geoid grids/control points; non-rigid SDF
  target scaling is approximate and flagged.  Interval local Lipschitz
  certification covers Fourier/plain MLPs (hash grids excluded).
- The spatial GPU LoD option samples an octree-derived 3D fine/coarse weight
  grid (not full octree texture/trilinear neural payload evaluation); GPU
  materials remain geometry/procedural without LiDAR attribute textures, and
  external engine renderer integration is not performed (original
  `vulkan-engine` untouched).  Controlled A--G training results (350 steps,
  30 m DEMs) are short-budget and not converged; LoD validation at that budget
  still flags collapsed/disconnected features and transition popping.  No real
  high-resolution LiDAR accuracy claim is made.

## Recorded results and tests

The benchmark artefacts for the recorded run live under
`results/benchmark_full/` (git-ignored) and are summarised in the single
consolidated report `docs/neural_sdf_earth_intelligence_report.tex` / `.pdf`
(build with `make docs`).  The automated suites pass with
**462 C++ checks (0 failures, 0 skipped)** and **156 Python tests (0 failures,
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

All previous audit, architecture, dataset, training, terrain-realism,
ray-marching and Earth Intelligence reports are consolidated into the single
canonical document `docs/neural_sdf_earth_intelligence_report.tex` / `.pdf`
(Part I is the current implementation/benchmark summary; later parts preserve
the detailed historical audits and measurements).  Tracked benchmark summary
`benchmarks/earth_system_benchmark.json`; figures
`docs/figures/earth_generation_samples.png` and
`docs/figures/earth_feature_prototypes.png`).  Recorded control/benchmark artefacts
and visual comparisons live under `results/realism_controlled/`,
`results/raymarch_benchmark.*` and `renders/realism_terrain/`.
Reproducible benchmarks live in `scripts/benchmark_suite.py` and
`scripts/run_audit_comparison.py` (artefacts under `results/audit_benchmarks/`
and `results/audit_compare/`).

Full details, measurements and next steps are in the single consolidated
report `docs/neural_sdf_earth_intelligence_report.tex` / `.pdf`.
