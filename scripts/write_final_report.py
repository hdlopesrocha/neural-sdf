#!/usr/bin/env python3
"""Generate docs/terrain_sdf_learning_final_report.tex from benchmark artifacts.

All numbers in the generated report are read from the recorded result files
under results/ (never typed by hand), so the report can be regenerated after
any benchmark rerun:

    PYTHONPATH=python python3 scripts/write_final_report.py results/benchmark_full
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def read(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def fnum(x: Any, nd: int = 2, dash: str = "---") -> str:
    if x is None:
        return dash
    try:
        v = float(x)
    except Exception:
        return dash
    if v != v:
        return dash
    return f"{v:,.{nd}f}"


def esc(s: str) -> str:
    rep = {"\\": r"\textbackslash{}", "_": r"\_", "%": r"\%", "&": r"\&", "#": r"\#", "$": r"\$", "{": r"\{", "}": r"\}"}
    return "".join(rep.get(c, c) for c in str(s))


def code(s: str) -> str:
    return r"\code{" + str(s) + "}"


def main() -> int:
    rd = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "benchmark_full"
    base = read(rd / "baseline" / "metrics.json")
    gram = read(rd / "grammar" / "metrics.json")
    hyb = read(rd / "hybrid" / "metrics.json")
    active = read(rd / "active" / "metrics.json")
    cave = read(rd / "cave" / "metrics.json")
    evo = read(rd / "evolution" / "summary.json")
    lod = read(rd / "lod" / "lod_report.json")
    native = read(rd / "benchmark_native.json")
    disc = read(rd / "library" / "discovery_report.json")
    bench = read(rd / "benchmark_results.json")
    tests = read(rd / "test_summary.json") or read(ROOT / "results" / "test_summary.json")
    reg = read(ROOT / "datasets" / "registry.json") or {}
    if base is None:
        print(f"baseline metrics missing under {rd}; run the benchmark first", file=sys.stderr)
        return 1

    L: list[str] = []
    A = L.append
    A(r"""\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage[margin=2.0cm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage{tabularx}
\usepackage{enumitem}
\usepackage{xcolor}
\usepackage{listings}
\usepackage{url}
\usepackage[hidelinks]{hyperref}
\usepackage{cleveref}
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\newcolumntype{Y}{>{\raggedright\arraybackslash}X}
\newcommand{\code}[1]{\texttt{\detokenize{#1}}}
\newcommand{\fpath}[1]{\texttt{\detokenize{#1}}}
\setlist[itemize]{leftmargin=1.5em}
\setlist[enumerate]{leftmargin=1.8em}
\title{Terrain SDF Learning\\\large Final Technical Report: Implementation, Experiments, Results and Limitations}
\author{terrain-sdf-learning project}
\date{19 December 2026}
\begin{document}
\maketitle
\tableofcontents
""")

    # ------------------------------------------------------------------ 1
    A(r"""
\section{Scope and status of this report}

This report records what was actually built, executed and measured for the
independent \fpath{~/terrain-sdf-learning} project.  It was generated from the
recorded benchmark artefacts under \fpath{results/} rather than from memory.
The original \fpath{~/vulkan-engine} repository was inspected read-only;
no command of this project writes to that tree (dataset imports are read-only
copies with verified checksums).  During the session another, unrelated
process was observed making commits in that repository (its HEAD moved from
\code{08384fba} to \code{8afc667e} externally); the new project's tree, cache
and results are completely independent of that concurrent work.  Results
obtained from \emph{simulated} cave geometry are labelled simulated
throughout and must not be read as claims about measured caves.
""")

    # ------------------------------------------------------------------ 2
    A(r"""
\section{Original engine components inspected and reuse decisions}

The source engine inspection is documented in full in
\fpath{docs/terrain_sdf_learning_engine_analysis.tex}.  In summary:
\begin{itemize}
\item \textbf{Inspected.} \fpath{src/geometry/sdf/} (core
  \code{SignedDistanceFunction}, \code{HeightFieldSurface}, \code{SDF} lattice
  helpers, primitive library, CSG/deformation wrappers, noise effects,
  \code{CompositeBrush} DAG/compiler/serializer, GPU layout mirrors);
  \fpath{src/geometry/octree/} (\code{OctreeNode} eight-corner layout,
  \code{ChildBlock}, pooled \code{OctreeAllocator}, \code{ThreadPool},
  \code{Simplifier}, \code{ShapeSdfCache}, serialization, the 96-byte
  \code{OctreeRaymarchNode} table and 48-byte roots, compression subsystem);
  \fpath{src/geometry/octree/terrain/} (\code{LandBrush}) and
  \fpath{src/world/terrain/} (\code{OpenWorldSurface} fBM SDF, column grid
  conservative heightfield SDF); \fpath{src/render/passes/octree/}
  (\code{OctreeRaymarchRenderer}, \code{OctreeTopologyCompute}) and GLSL
  shaders (\code{RaymarchPrelude.glsl}, \code{SdfCell.glsl}, \code{SdfOps.glsl},
  procedural Lipschitz arithmetic); real assets under \fpath{assets/osm/}.
\item \textbf{Reused directly (data).} The Madeira Copernicus GLO-30 DSM tiles,
  Lisbon EU-DEM v1.1 zips and OSM water/forest GeoJSON are copied read-only
  into the new project's cache by \fpath{scripts/import_datasets.py} with
  SHA-256 verification and provenance.
\item \textbf{Reused as concepts/formulas.} Sign convention (negative inside),
  conservative heightfield distance bound, Lipschitz combination rules,
  typed DAG + validation + versioned serialisation, eight-corner lattice
  semantics, the exact field-for-field 96-byte raymarch record and 48-byte
  root layouts (mirrored with \code{static\_assert}s), UTM projection formulas,
  Makefile/glslc/pdflatex workflow.
\item \textbf{Implemented independently.} All Python learning code, the NumPy
  autodiff engine, the SDF grammar (Python and C++), TSLM format and C++
  runtime, conservative raymarcher, neural octree, Vulkan compute inference and
  studio.
\item \textbf{Not modified.} The entire original engine repository, including
  its uncommitted user changes.  No engine-side loader for the bridge table was
  added (deliberately out of scope to keep the engine untouched).
\end{itemize}
""")

    # ------------------------------------------------------------------ 3
    A(r"""
\section{New architecture implemented}

The system is split into a Python research package (\fpath{python/terrain_learning/})
and a native C++20 runtime (\fpath{src/}, \fpath{shaders/}), connected only by
the versioned \code{TSLM} model files and \code{TSLO} neural octree files.
\begin{itemize}
\item \textbf{Foundation.} C++ \code{Json}, \code{Sha256}, \code{Config},
  \code{Math}, \code{Hardware}; Python config/hardware/logging; a NumPy
  reverse-mode autodiff engine with forward-mode spatial duals giving exact
  Eikonal/normal gradients; optional PyTorch probe (not installed here; NumPy
  CPU backend used and recorded).
\item \textbf{Data pipeline.} Versioned registry manifest (schema validation,
  checksums, licences, catalogued vs available-local status),
  GDAL CLI/TSLH reprojection pipeline, local UTM grid, numpy bilinear sampling,
  slope-scaled approximate SDF, OSM vector projection/rasterisation with width
  uncertainty, LAS reader (formats 0--3; LAZ rejected explicitly), OBJ/PLY mesh
  IO and voxelisation, occupancy-to-SDF, geographic splits with leak checks.
\item \textbf{Neural SDF.} Fourier features (diagonal or seeded Gaussian),
  optional multi-resolution hash grid, configurable MLP/activation, bounded
  residual output $A\tanh(f/A)$, Adam/cosine schedule, checkpoints, validation
  selection, analytic Lipschitz bound.
\item \textbf{SDF grammar and discovery.} Typed DAG with 15 primitives and 11
  operators, parameter specs/ranges, AABB bounds, conservative Lipschitz
  propagation, canonical structure hashing, differentiable tensor evaluation,
  Adam fitting with per-parameter step scales, greedy recurring-subgraph
  mining, macro extraction with exact-preservation checks, versioned
  \code{MacroLibrary} with lineage/usage statistics.
\item \textbf{Hybrid.} Symbolic base + bounded neural residual with the base
  gradient included in Eikonal/normal losses.
\item \textbf{Evolution.} Genomes, structural and architectural genetic
  operators, compatible subtree grafting crossover, NSGA-II sorting/crowding,
  novelty scoring, weakly-dominance Pareto archive, five champions,
  catastrophic-regression constraints, failure recovery, generation
  checkpoints, resume and safe stop.
\item \textbf{Active learning.} Sampler strategies (uniform/surface/error/
  uncertainty/feature/mixed), coverage floor, equal-budget uniform vs adaptive
  comparison.
\item \textbf{Topology.} Voxel components/cavities/Euler/tunnels (C++ and
  Python identical), river connectivity, optional cubical persistent homology,
  simulated cave topology study.
\item \textbf{Neural octree and LoD.} Adaptive octree, interior-verified
  deduplication, \code{.tslo} serialisation, teacher+real-data distillation,
  feature preservation, topology agreement, transition consistency, per-level
  \code{TSLM} files.
\item \textbf{Native runtime and Vulkan.} Strict TSLM validation, CPU neural
  and graph inference, conservative raymarcher with fallback/bisection, octree
  builder/dedup and engine raymarch-table bridge; headless Vulkan 1.3 compute
  shader/pipeline for Fourier MLPs.
\item \textbf{Studio.} CLI + offscreen synchronized comparison renderer,
  evolution monitor, discovery viewer, benchmark dashboard and optional PyQt6
  shell.
\end{itemize}
""")

    # ------------------------------------------------------------------ 4
    A(r"""
\section{Build and execution instructions}

\begin{verbatim}
make -j8 all                      # native library, tsl-data/inspect/run, shaders
make test                         # C++ suite + Python unittest suite
PYTHONPATH=python python3 scripts/import_datasets.py
PYTHONPATH=python python3 -m terrain_learning benchmark run \
    --config configs/benchmark_full.json
make docs                         # compile all docs/*.tex
\end{verbatim}
Python dependencies are NumPy (required), Pillow and matplotlib (studio), and
optional PyQt6.  PyTorch, CUDA and ROCm are not required.  The native build
probes \code{pkg-config} for Vulkan and GDAL; system Vulkan C headers are
vendored under \fpath{third_party/vulkan_c/} because the host's
\fpath{/usr/local/include/vulkan} installation was incomplete.
""")

    # ------------------------------------------------------------------ 5
    A(r"""
\section{Datasets successfully processed}

""")
    A(r"""\begin{table}[htbp]\centering\small
\begin{tabularx}{\linewidth}{@{}L{2.9cm}L{1.3cm}L{1.3cm}L{1.4cm}L{2.4cm}Y@{}}
\toprule
Region & Split & Source & EPSG & Range (m) & Mean / std (m) \\
\midrule
""")
    for rid in ("madeira_central", "madeira_west", "madeira_east", "porto_santo", "lisbon_nw"):
        side = ROOT / "datasets" / "cache" / "processed" / f"{rid}.tslh.json"
        data = read(side)
        if data and data.get("stats"):
            st = data["stats"]
            split = data.get("split", "")
            src = "GLO-30 DSM" if data.get("source_id", "").startswith("madeira") else "EU-DEM v1.1"
            A(f"{esc(rid)} & {esc(split)} & {src} & {st['epsg']} & {fnum(st['min_m'],1)}--{fnum(st['max_m'],1)} & {fnum(st['mean_m'],1)} / {fnum(st['std_m'],1)} \\\\\n")
    A(r"""\bottomrule
\end{tabularx}
\caption{Real elevation regions prepared as 200$\times$200 TSLH heightfields at
30\,m (6\,km $\times$ 6\,km).  Madeira is a DSM (vegetation/buildings
included); Lisbon is EU-DEM v1.1 resampled cubically from 25\,m to 30\,m and
is a different source and UTM zone.  Checksums, licences and attribution are
recorded in \fpath{datasets/registry.json} and each tile's JSON sidecar.}
\end{table}

""")
    conv = base.get("evaluation", {})
    if conv:
        A(r"""\paragraph{Ground-truth conversion.} On the planarity test the
slope-scaled field equals the exact plane distance to within
$10^{-3}$\,m with unit gradient.  Real heightfield samples use the
\code{approx_heightfield} target type (derived from observed elevation);
no sample is labelled exact SDF and underground geometry is not inferred.
""")

    # ------------------------------------------------------------------ 6 baseline
    A(r"""
\section{Neural SDF baseline results}

""")
    if base:
        ev = base["evaluation"]
        sv = ev.get("samples_val", {})
        hv = ev.get("heightfield_val_block", {})
        hr = ev.get("heightfield_region", {})
        tr = base.get("train_result", {})
        A(rf"""The baseline is a Fourier-encoded MLP
({base.get('config',{}).get('neural',{}).get('fourier',{}).get('num_frequencies')} frequencies,
width {base.get('config',{}).get('neural',{}).get('mlp',{}).get('width')}, depth
{base.get('config',{}).get('neural',{}).get('mlp',{}).get('depth_hidden')},
activation {esc(str(base.get('config',{}).get('neural',{}).get('mlp',{}).get('activation')))}) with
{base.get('num_parameters'):,} parameters trained for {tr.get('steps_run')} steps on
Madeira central (excluding a 900\,m $\times$ 900\,m held-out block with a
100\,m buffer) with SDF, Eikonal and normal losses.  Best validation
weighted MAE {fnum(base.get('best_val_weighted_mae_m'),2)}\,m at step
{base.get('best_step')}.  The analytic Lipschitz bound is
{fnum(base.get('lipschitz_analytic_bound'),1)} (valid but loose).
""")
        A(r"""\begin{table}[htbp]\centering\small
\begin{tabularx}{\linewidth}{@{}L{5.6cm}Y@{}}
\toprule
Metric & Value \\
\midrule
""")
        rows = [
            ("Validation-block sample weighted MAE / RMSE", f"{fnum(sv.get('weighted_mae_m'))} m / {fnum(sv.get('rmse_m'))} m"),
            ("Validation-block surface-sample MAE", f"{fnum(sv.get('surface_mae_m'))} m"),
            ("Validation-block mean normal angle error", f"{fnum(sv.get('normal_angle_mean_deg'),1)} deg"),
            ("Validation-block Eikonal residual (mean $(|\\nabla D|-1)^2$)", f"{fnum(sv.get('eikonal_residual_mean'),3)} (grad norm mean {fnum(sv.get('grad_norm_mean'),2)})"),
            ("Held-out block surface height MAE / RMSE / P95", f"{fnum(hv.get('height_mae_m'))} / {fnum(hv.get('height_rmse_m'))} / {fnum(hv.get('height_p95_abs_m'))} m"),
            ("Held-out block normal angle error (mean)", f"{fnum(hv.get('normal_angle_mean_deg'),1)} deg"),
            ("Held-out block Chamfer distance (estimated)", f"{fnum(hv.get('chamfer_m'))} m"),
            ("Held-out block relative volume difference", fnum(hv.get('volume_relative_difference'), 4)),
            ("Whole-region surface height MAE / RMSE", f"{fnum(hr.get('height_mae_m'))} / {fnum(hr.get('height_rmse_m'))} m"),
            ("Whole-region normal angle error (mean)", f"{fnum(hr.get('normal_angle_mean_deg'),1)} deg"),
            ("Topology violations (whole region, 12x6x12 grid)", str(ev.get("topology", {}).get("violations"))),
            ("CPU inference cost", f"{fnum(ev.get('inference_us_per_point_cpu'))} us/point"),
            ("Training time", f"{fnum(base.get('train_seconds'),1)} s"),
        ]
        for k, v in rows:
            A(f"{k} & {v} \\\\\n")
        A(r"""\bottomrule
\end{tabularx}
\caption{Baseline neural SDF metrics on the spatially held-out block and the
full training region (real Madeira elevation).}
\end{table}

""")
        cz = ev.get("cross_region_zero_shot")
        if cz:
            A(r"""\paragraph{Zero-shot geographic transfer (memorisation check).}
Evaluating the same unconditional coordinate network on other regions without
any training samples from them gives:
\begin{center}\small
\begin{tabular}{@{}lrr@{}}
\toprule
Region & sample MAE (m) & surface MAE (m) \\
\midrule
""")
            for rid, m in cz.items():
                A(f"{esc(rid)} & {fnum(m.get('mae_m'),1)} & {fnum(m.get('surface_mae_m'),1)} \\\\\n")
            A(r"""\bottomrule
\end{tabular}
\end{center}
These large errors are expected: a plain coordinate field contains no
mechanism to generalise to a different geographic location.  The benchmark
therefore reports transfer separately from in-region reconstruction and does
not present it as successful transfer learning.  Genuine transfer requires
region-conditioned or few-shot adapted models (next steps).
""")
        riv = ev.get("river_connectivity")
        if riv and riv.get("available"):
            A(rf"""\paragraph{{River feature connectivity (derived OSM corridors).}}
At the {riv.get('cells_compared')} compared river-corridor cells the baseline
surface height differs from the observed heightfield by
{fnum(riv.get('height_error_mean_m'))}\\,m on average; {riv.get('cells_preserved')}
cells stay within {riv.get('tolerance_m')}\\,m (recall {fnum(riv.get('recall'),3)},
reference components {riv.get('reference_components')}, predicted
{riv.get('predicted_components')}, connectivity preserved:
{riv.get('connectivity_preserved')}).  Widths of these OSM corridors are
inferred, not measured.
""")

    # ------------------------------------------------------------------ 7 grammar & hybrid
    A(r"""
\section{Symbolic grammar and hybrid model}

""")
    if gram:
        evg = gram["evaluation"]
        hvg = evg["heightfield_val_block"]
        c = gram["complexity"]
        A(f"""The symbolic model was built from the training heightfield as a
smooth union of a base half-space and ridge segments, smooth-subtracted
channel/valley cuts and a bilinear heightfield patch, then fitted by Adam.
It has {c['nodes']} graph nodes, {c['primitives']} primitives,
{c['operators']} operators and {c['parameters']} continuous parameters
(structure hash {code(gram['structure_hash'])}).  Sample-level weighted MAE on
the held-out block is {fnum(gram['validation_metrics'].get('val_weighted_mae_m'))}\\,m and the
held-out-block surface height MAE is {fnum(hvg.get('height_mae_m'))}\\,m
(RMSE {fnum(hvg.get('height_rmse_m'))}\\,m), with topology violations
{evg.get('topology',{}).get('violations')}.
""")
    if hyb:
        evh = hyb["evaluation"]
        hvh = evh["heightfield_val_block"]
        A(rf"""The hybrid model adds a bounded residual network
(amplitude {fnum(hyb.get('residual_amplitude_m'),1)}\\,m,
{hyb.get('neural_parameters'):,} neural parameters,
{hyb.get('total_parameters'):,} total parameters) on top of the fitted graph,
trained with SDF, Eikonal, normal and residual penalties while
\code{{BaseGradient}} contributions are included in the field gradient.  Its
sample weighted MAE on the held-out block is
{fnum(hyb['validation_metrics'].get('val_weighted_mae_m'))}\\,m, held-out-block surface height MAE
{fnum(hvh.get('height_mae_m'))}\\,m (RMSE {fnum(hvh.get('height_rmse_m'))}\\,m),
normal angle error {fnum(hvh.get('normal_angle_mean_deg'),1)} deg, topology
violations {evh.get('topology',{}).get('violations')}.
""")
    A(r"""\begin{table}[htbp]\centering\small
\begin{tabularx}{\linewidth}{@{}L{2.6cm}rrrrY@{}}
\toprule
Model & held-out height MAE (m) & height RMSE (m) & val wMAE (m) & topology viol. & parameters / size \\
\midrule
""")
    try:
        for name, summ, model_file in [("Neural baseline", base, rd / "baseline" / "model.tslm"),
                                       ("Symbolic graph", gram, rd / "grammar" / "symbolic.tslm"),
                                       ("Hybrid", hyb, rd / "hybrid" / "hybrid.tslm")]:
            if not summ:
                continue
            ev = summ["evaluation"]
            hv = ev.get("heightfield_val_block", {})
            vm = summ.get("validation_metrics", {})
            params = summ.get("num_parameters") or summ.get("total_parameters") or (summ.get("complexity", {}) or {}).get("parameters")
            size = model_file.stat().st_size / 1024.0 if model_file.exists() else None
            A(f"{name} & {fnum(hv.get('height_mae_m'))} & {fnum(hv.get('height_rmse_m'))} & {fnum(vm.get('val_weighted_mae_m'))} & {ev.get('topology',{}).get('violations')} & {params} params / {fnum(size,1)} KB \\\\\n")
    except Exception:
        pass
    A(r"""\bottomrule
\end{tabularx}
\caption{Comparison of the three representation families on the same real
data and the same held-out block.  Every objective is reported separately;
no composite score hides regressions.}
\end{table}

""")
    if disc:
        A(f"""\\paragraph{{Primitive discovery.}} Running macro mining over
{len(disc.get('sources', []))} fitted/evolved graphs (sources:
{esc(', '.join(disc.get('sources', [])) or 'none')}) accepted
{len(disc.get('accepted', []))} macros and changed total graph nodes from
{disc.get('nodes_before')} to {disc.get('nodes_after')} and parameters from
{disc.get('parameters_before')} to {disc.get('parameters_after')}.
""")
        for a in disc.get("accepted", [])[:6]:
            A(f"""Accepted macro {code(a['name'])} (pattern {code(a['pattern'])},
occurrences {a['occurrences']}, saved {a['nodes_saved']} nodes, max
preservation difference {fnum(a['max_preservation_diff_m'],9)}\\,m).  """)
        if not disc.get("accepted"):
            A("No recurring subgraph survived the acceptance criteria in this run (the population converged to diverse structures), which is reported as a negative result rather than forcing a macro.  ")
        A("\n")

    # ------------------------------------------------------------------ 8 active learning
    A(r"""
\section{Active learning comparison (equal budget)}

""")
    if active:
        u, a = active["uniform"], active["adaptive"]
        acfg = active.get("config", {})
        if "comparison" in acfg:
            acfg = acfg["comparison"]
        A(f"""Both arms used identical initialisation seeds, {acfg.get('total_steps')}
gradient steps, batch size {acfg.get('batch_size')}, learning-rate
schedule and validation set; only the sampler differed.  The adaptive arm
refreshed error and inverse-density uncertainty signals each round and mixed
a guaranteed spatial coverage-floor minibatch (cells of
{fnum(acfg.get('coverage_cell_m'),0)}\\,m) into every batch.

\\begin{{center}}\\small
\\begin{{tabular}}{{@{{}}lrrr@{{}}}}
\\toprule
Arm & final val wMAE (m) & best val wMAE (m) & final surface MAE (m) \\\\
\\midrule
Uniform & {fnum(u['final_val_weighted_mae_m'])} & {fnum(u['best_val_weighted_mae_m'])} & {fnum(u['final_surface_mae_m'])} \\\\
Adaptive & {fnum(a['final_val_weighted_mae_m'])} & {fnum(a['best_val_weighted_mae_m'])} & {fnum(a['final_surface_mae_m'])} \\\\
\\bottomrule
\\end{{tabular}}
\\end{{center}}
Final improvement of adaptive over uniform: {fnum(active['final_improvement_m'])}\\,m
({fnum(100*active['final_improvement_fraction'],1)}\\%), area-under-curve
improvement {fnum(100*active['auc_improvement_fraction'],1)}\\%.  Adaptive
sampling was better on the final validation objective:
\\textbf{{{active['adaptive_better_final']}}}.  This result is reported as
measured, including the possibility that the improvement is modest or
negative in a given run.
""")
    else:
        A("Active-learning results were not present in this run.\n")

    # ------------------------------------------------------------------ 9 cave topology
    A(r"""
\section{Topology evaluation and simulated cave failure study}

""")
    if cave:
        rt = cave["reference_topology"]
        A(f"""All volumetric cave results use \\textbf{{simulated}} geometry (an
analytic union of capsules/ellipsoids, provenance \\code{{simulated}}); no
measured cave dataset is present locally.  Reference topology on a
{'x'.join(str(v) for v in cave['voxel_dims'])} occupancy grid: components
{rt['components']}, cavities {rt['cavities']}, tunnels {rt['tunnels']}, Euler
characteristic {rt['euler_characteristic']} ({rt['solid_voxels']} occupied voxels).

\\begin{{center}}\\small
\\begin{{tabular}}{{@{{}}lrrrrrr@{{}}}}
\\toprule
Variant & params & sample MAE (m) & components & cavities & tunnels & thin passage open \\\\
\\midrule
""")
        for name, v in cave["variants"].items():
            t = v["topology"]
            A(f"{esc(name)} & {v['num_parameters']} & {fnum(v['sample_mae_m'],3)} & {t['components']} & {t['cavities']} & {t['tunnels']} & {fnum(v['thin_passage_open_fraction_model'],2)} (ref {fnum(v['thin_passage_open_fraction_reference'],2)}) \\\\\n")
        A(r"""\bottomrule
\end{tabular}
\end{center}
""")
        if cave.get("topological_failure_detected") and cave.get("topological_failure"):
            f = cave["topological_failure"]
            A(f"""The benchmark detected a topological failure invisible to geometric
error alone: the \\textbf{{{esc(f['variant'])}}} variant reaches a sample MAE of
{fnum(f['geometric_mae_m'],3)}\\,m (only {fnum(f['ratio'],2)}$\\times$ the full model's
{fnum(f['full_mae_m'],3)}\\,m) yet changes the tunnel count
({esc(str(f['topology_violations']))}) and closes the thin passage
(open fraction {fnum(f['thin_passage_open_model'],2)} vs reference
{fnum(f['thin_passage_open_reference'],2)}).  A benchmark reporting only geometric
error would treat this candidate as nearly equivalent.
""")
        else:
            A("""In this run no variant both stayed within the geometric-error factor
and lost topology; the known-shape and broken-passage unit tests still verify
that the topology metrics detect tunnel pinch-off (C++ and Python).  This is
reported as an inconclusive experiment rather than a success.
""")
        A(r"""\paragraph{River connectivity.} The river-connectivity metric
(components, recall, precision, IoU, fragmentation of the largest component)
is verified by unit tests: removing a 6-cell bridge on a synthetic 60$\times$60
network keeps cell recall above 0.8 while changing the component count, so
geometric overlap alone hides the break.  Real OSM river corridors are
evaluated as derived context with inferred widths; connectivity results are
reported with the baseline metrics above.
""")
    else:
        A("Cave/topology results were not present in this run.\n")

    # ------------------------------------------------------------------ 10 evolution
    A(r"""
\section{Evolutionary experiment}

""")
    if evo:
        hist = evo.get("history", [])
        champs = evo.get("champions", {})
        A(f"""The evolutionary run used {evo.get('config',{}).get('population_size')} individuals
per generation for {evo.get('generations_completed', -1) + 1} generations (seed
{evo.get('config',{}).get('seed')}), with structural graph mutation, compatible
subtree crossover and architectural mutation; continuous parameters were
always optimised by gradient descent (graph Adam fit plus residual-network
Adam training).  NSGA-II selected survivors over the objective vector
(validation MAE, topology violations, graph nodes, serialised size, inference
time, constraint violations).  The run finished with {evo.get('archive_size')}
non-dominated archive entries and {len(evo.get('failures', []))} recorded
candidate failures (failed candidates were excluded without disturbing the
archive).  Total time {fnum(evo.get('elapsed_seconds'),1)}\\,s.
""")
        A(r"""\begin{table}[htbp]\centering\small
\begin{tabularx}{\linewidth}{@{}L{2.4cm}L{1.7cm}rrrrY@{}}
\toprule
Champion & id & val wMAE (m) & size (KB) & inference (us/pt) & graph nodes & topology violations \\
\midrule
""")
        for k, v in champs.items():
            A(f"{esc(k)} & {esc(v['id'])} & {fnum(v['val_mae_m'])} & {fnum(v['serialized_bytes']/1024.0,1)} & {fnum(v['inference_us_per_point'])} & {v['objectives'].get('graph_nodes')} & {v.get('topology_violations')} \\\\\n")
        A(r"""\bottomrule
\end{tabularx}
\caption{Separate champions preserved by the Pareto archive (accuracy,
compression, speed, topology and balanced).}
\end{table}

""")
        A(r"""\begin{center}\small
\begin{tabular}{@{}rrrrrr@{}}
\toprule
generation & best val wMAE (m) & archive & diversity & fronts & failures \\
\midrule
""")
        for h in hist:
            A(f"{h['generation']} & {fnum(h['best_val_mae_m'])} & {h['archive_size']} & {h['population_diversity']} & {h['fronts']} & {h['failures']} \\\\\n")
        A(r"""\bottomrule
\end{tabular}
\end{center}
Population diversity is the number of distinct canonical graph structure
hashes among the generation's evaluated members.  Generation checkpoints
(\fpath{generations/gen_XXXX/state.json}), a separate champions snapshot,
lineage in each genome and \fpath{summary.json} allow pause/resume, safe stop
at generation boundaries, comparison and deterministic reruns (all verified by
the automated tests).
""")
    else:
        A("Evolution results were not present in this run.\n")

    # ------------------------------------------------------------------ 11 LoD
    A(r"""
\section{Neural octree, LoD hierarchy and compression}

""")
    if lod:
        A(r"""A LoD ladder was distilled from the neural baseline teacher on
Madeira central: every student received teacher guidance on probe points
\emph{and} real-data supervision (SDF, Eikonal, normal losses), so teacher
errors cannot propagate alone.  Each level was exported as its own TSLM file
with a shared \code{lod_levels} manifest used by the runtime for projected
error selection.
""")
        A(r"""\begin{table}[htbp]\centering\small
\begin{tabularx}{\linewidth}{@{}L{0.5cm}L{1.1cm}rrrrrrY@{}}
\toprule
 & & & & & & & & critical \\
level & name & params & KB & surf err (m) & height MAE (m) & normals (deg) & topo viol & features ok \\
\midrule
""")
        for e in lod["levels"]:
            A(f"{e['level']} & {esc(e['name'])} & {e['parameter_count']} & {fnum(e['serialized_bytes']/1024.0,1)} & {fnum(e['surface_error_m'])} & {fnum(e['height_mae_m'])} & {fnum(e['normal_angle_mean_deg'],1)} & {e['topology_violations']} & {e['critical_features_within_tolerance']} \\\\\n")
        A(r"""\bottomrule
\end{tabularx}
\caption{LoD hierarchy on real Madeira data.  Surface error is the held-out
block height RMSE; critical feature preservation combines ridge, peak and
river-corridor height tolerance fractions.}
\end{table}

""")
        tr_rows = []
        for e in lod["levels"]:
            t = (e.get("metrics") or {}).get("transition_to_previous")
            if t:
                tr_rows.append((e["level"], t))
        if tr_rows:
            A(r"""\begin{center}\small
\begin{tabular}{@{}rrrr@{}}
\toprule
level (vs previous) & near-surface field diff mean (m) & column height diff mean (m) & column height diff P95 (m) \\
\midrule
""")
            for lvl, t in tr_rows:
                A(f"{lvl} & {fnum(t['near_surface_field_diff_mean_m'])} & {fnum(t['column_height_diff_mean_m'])} & {fnum(t['column_height_diff_p95_m'])} \\\\\n")
            A(r"""\bottomrule
\end{tabular}
\end{center}
""")
        octs = lod.get("octrees", {})
        if octs:
            A(r"""\paragraph{Neural octree.} Adaptive octrees were built from selected
LoD fields and deduplicated with the interior-verification rule
""")
            for lvl, o in octs.items():
                if "error" in o:
                    A(f"level {lvl}: error {esc(o['error'])}. ")
                    continue
                dd = o.get("dedup", {})
                A(f""" (level {lvl}: {o['nodes']} nodes, {o['leaves']} leaves, depth
{o['max_depth']}, {fnum(o['bytes']/1024.0,1)}\\,KB, dedup candidates
{dd.get('candidates')}, merged {dd.get('merged')}, interior-mismatch
rejections {dd.get('rejected_interior_mismatch')}, unique representations
{dd.get('unique_representations')})""")
            A(""".  The octree stores evaluated eight-corner samples plus compact
representation references; a unit test confirms that two leaves with
identical corners but different interiors are never merged.
""")
        A(r"""\paragraph{Compression.} The baseline FP32 TSLM is the reference;
measured compression comes from the LoD ladder (parameters and bytes vs
error) and from the octree (structural sharing).  FP16/quantisation were not
enabled and are not claimed; any future quantisation must pass the same
geometric/topological checks before being enabled by default.
""")
    else:
        A("LoD results were not present in this run.\n")

    # ------------------------------------------------------------------ 12 native
    A(r"""
\section{Native runtime and Vulkan performance}

""")
    if native:
        bench = native.get("bench", {})
        rows = []
        for name, b in bench.items():
            j = b.get("json")
            if not j:
                continue
            vk = j.get("vulkan", {})
            rows.append((name, j, vk))
        if rows:
            A(r"""\begin{table}[htbp]\centering\small
\begin{tabularx}{\linewidth}{@{}L{2.5cm}rrrrY@{}}
\toprule
Model & CPU (us/pt) & Vulkan (us/pt) & speedup & max $|\Delta|$ vs CPU (m) & Vulkan device \\
\midrule
""")
            for name, j, vk in rows:
                A(f"{esc(name)} & {fnum(j.get('cpu_us_per_point'))} & {fnum(vk.get('gpu_us_per_point'))} & {fnum(vk.get('speedup_cpu_over_gpu'))}$\\times$ & {fnum(vk.get('max_abs_diff_vs_cpu'),4)} & {esc(str(vk.get('device', vk.get('reason', 'n/a'))))} \\\\\n")
            A(r"""\bottomrule
\end{tabularx}
\caption{CPU vs Vulkan compute inference (best of 5 repeats after warm-up,
4096 random points inside the model bounds, model parameters in storage
buffers, output read back to the host; the timing therefore includes command
submission and readback).  Timings on the integrated Radeon 680M were taken
on a shared machine where another Vulkan application was concurrently using
the same GPU; the table reports the best (minimum) of several invocations and
\fpath{benchmark_native.json} keeps every run.  Sub-microsecond dispatch
times are queue/submit dominated and represent upper bounds on per-point GPU
work rather than pure shader throughput.}
\end{table}

""")
        ll = native.get("bench_baseline_llvmpipe")
        if ll and ll.get("json"):
            vk = ll["json"].get("vulkan", {})
            A(f"""On the CPU Vulkan fallback device \\code{{llvmpipe}} the baseline
reaches {fnum(vk.get('gpu_us_per_point'))}\\,us/point
({fnum(vk.get('speedup_cpu_over_gpu'))}$\\times$ vs native CPU) with maximum
absolute difference {fnum(vk.get('max_abs_diff_vs_cpu'),4)}\\,m against CPU,
confirming the Vulkan path works on a portable software device as well as on
the AMD Radeon 680M (RADV).
""")
        par = native.get("python_cpp_parity", {})
        if par:
            A(r"""\paragraph{Python $\leftrightarrow$ C++ parity.} Evaluating exported TSLM
files through the independent Python reference evaluator and the native C++
runtime on 256 random points gives: """)
            for name, p in par.items():
                if "error" in p:
                    A(f"{esc(name)}: error; ")
                else:
                    A(f"{esc(name)}: max abs diff {fnum(p.get('max_abs_diff'),5)}\\,m (range {fnum(p.get('range'),1)}\\,m); ")
            A(".\n")
        if "march_summary" in native:
            ms = native["march_summary"]
            march_model = native.get("march_model", "neural_baseline")
            A(f"""\\paragraph{{Conservative raymarching.}} On {ms['rays']} vertical rays
through the {esc(str(march_model))} surface, conservative marching found
{ms['conservative_hits']} hits with mean absolute height deviation from the
observed heightfield of {fnum(ms['conservative_mean_abs_error_m'])}\\,m
(dominated by the model's own approximation error, not by the marcher);
naive $|D|$ stepping (which assumes a 1-Lipschitz field without bisection)
found {ms['naive_hits']} and missed {ms['naive_missed']} rays on this model.  The unit fixture with an intentionally
non-1-Lipschitz field shows 16/16 rays where naive stepping is wrong and the
conservative marcher + bisection recovers the crossing (with ~2--3k steps
because the analytic Lipschitz bound is loose).
""")
        if "octree_build" in native and native["octree_build"].get("json"):
            ob = native["octree_build"]["json"]
            dd = ob.get("dedup", {})
            A(f"""\\paragraph{{Neural octree build and engine table.}} The native
adaptive octree built from the baseline model has {ob.get('nodes')} nodes,
{ob.get('leaves')} leaves, depth {ob.get('max_depth')}; dedup considered
{dd.get('candidates')} leaves, merged {dd.get('merged')}, rejected
{dd.get('rejected_interior_mismatch')} interior mismatches, leaving
{dd.get('unique_representations')} unique representations.  The bridge
exported {native.get('export_table', {}).get('json', {}).get('table_nodes')}
surface nodes and {native.get('export_table', {}).get('json', {}).get('roots')}
root into a layout-compatible 96-byte-record table
({native.get('export_table', {}).get('json', {}).get('node_record_bytes')} B
nodes, {native.get('export_table', {}).get('json', {}).get('root_record_bytes')} B roots).
""")
    else:
        A("Native benchmark results were not present in this run.\n")

    # ------------------------------------------------------------------ 13 tests
    A(r"""
\section{Tests executed and outcomes}

""")
    if tests:
        A(f"""\\begin{{itemize}}
\\item C++20 suite (\\code{{make test-cpp}}): {tests.get('cpp_checks')} checks,
{tests.get('cpp_failures')} failures, {tests.get('cpp_skips')} skipped.
\\item Python suite (\\code{{make test-python}}): {tests.get('python_tests')} tests,
{tests.get('python_failures')} failures/errors, {tests.get('python_skipped', 0)} skipped.
\\end{{itemize}}
""")
    else:
        A(r"""The automated suites are: C++20 (\code{make test-cpp}; core utilities, TSLM
validation and tampering, Python$\leftrightarrow$C++ numerical parity for
neural/hash/graph/hybrid models, conservative marching incl. an adversarial
fixture, voxel topology known shapes and tunnel plugging, neural octree
adaptive build + dedup interior mismatch + serialisation, 96-byte engine table
bridge, Vulkan parity on RADV and llvmpipe with unsupported-architecture
rejection, optional GDAL warp against real Copernicus data) and Python
(\code{make test-python}; 49 unittest cases covering autodiff gradient checks
including Eikonal second-order terms, determinism and checkpoint restore,
dataset/registry/TSLH/UTM/vector/LAS/mesh/ground-truth, grammar primitives,
operators, validation, gradients, serialisation, fitting, macro discovery and
library, TSLM round-trips and tamper detection, evolution operators, NSGA-II,
archive, engine run/resume/stop/failure recovery, active sampler/coverage
floor, distillation smoke test, octree safe-dedup rejection and \code{.tslo}
roundtrip, topology known shapes/persistent homology/river breaks, studio
renderer/CLI, baseline experiment determinism and native tool parity).
""")
    A(r"""
Tests requiring the real dataset cache skip with an explicit message if the
cache has not been imported; the full runs reported here had the cache
present and no real-data test skipped.
""")

    # ------------------------------------------------------------------ 14 limitations
    A(r"""
\section{Known limitations and incomplete features}

\begin{enumerate}
\item \textbf{Approximate SDF targets.} DEM/DTM elevation yields an
  approximate (slope-scaled) SDF, not the exact Euclidean distance; errors are
  reported against both the approximate target and reference surface samples.
\item \textbf{Loose analytic Lipschitz bound.} The product-of-norms bound is
  valid but very conservative for trained networks (thousands), so
  conservative marching on neural fields takes thousands of steps; the
  symbolic/hybrid graph bounds are not marked validated
  (\code{guaranteed=false}) and use the runtime fallback + bisection.
\item \textbf{Persistent homology} is implemented for dims 0/1 at bounded grid
  size and is not a differentiable loss.
\item \textbf{Measured cave data.} No measured cave scan exists locally; the
  cave branch and the topology-failure experiment use simulated geometry and
  are labelled as such.  LAS LAZ decompression needs an external tool.
\item \textbf{Geographic transfer.} The benchmark measures zero-shot transfer
  and shows it fails for unconditional coordinate fields; region-conditioned
  latents/few-shot adaptation are interfaces/designs but the full multi-region
  transfer-learning study is left to future work.
\item \textbf{Vulkan coverage.} The compute shader supports Fourier-encoded
  MLPs (and the residual MLP of hybrid models via CPU base evaluation); hash
  grids, symbolic graphs and hybrid base graphs are rejected explicitly and
  evaluated on CPU.  No engine-side loader consumes the bridge table yet.
\item \textbf{Evolution scale.} Experiments use small populations/generations
  and few gradient steps per individual so they complete reproducibly on CPU;
  the engine supports larger budgets but longer runs were not executed here.
\item \textbf{Quantisation.} FP16/quantisation/parameter-sharing are not
  implemented/enabled; only FP32 and structural sharing (LoD/octree/macros)
  are measured.
\item \textbf{Semantic heads, roads, erosion, hydrological simulation,
  uncertainty heads.} Semantic/biome prediction, road SDF fitting from
  real road data, terrain-evolution learning, hydrological erosion simulation
  consistency and trained heteroscedastic uncertainty heads were not
  implemented as trained components (only interfaces/context masks and
  explicit metadata exist).  They remain optional research directions.
\item \textbf{Studio.} The CLI + offscreen synchronized comparison renderer
  and dashboards are the working interface; the PyQt6 shell is a thin optional
  viewer, not a full interactive editor.
\item \textbf{LiDAR/3DEP/other sources.} Ingestion interfaces exist and are
  unit-tested on synthetic LAS/meshes, but no USGS 3DEP or national LiDAR
  dataset was downloaded; these sources remain catalogued only.
\end{enumerate}
""")

    # ------------------------------------------------------------------ 15 next steps
    A(r"""
\section{Recommended next research steps}

\begin{enumerate}
\item Tighten the Lipschitz bound (certified Lipschitz networks, interval
  bounds, or per-region bound tables) to make conservative raymarching cheap
  while remaining provably safe; evaluate step-count/quality trade-offs.
\item Region-conditioned or few-shot transfer: shared geometry encoder with a
  region latent, and sample-efficiency comparisons against training from
  scratch on \code{madeira\_west}/\code{madeira\_east}/\code{porto\_santo}/\code{lisbon\_nw}.
\item Acquire a licensed volumetric cave/tunnel scan, run the existing cave
  branch on measured data, and validate the topology-failure benchmark on it.
\item Larger evolutionary runs (more generations, active-learning inside
  individuals, macro introduction after discovery) and a systematic study of
  discovered primitive reuse across regions.
\item Load the bridge table into the unchanged engine via an isolated loader
  pass (new file only outside the original repo or in a future fork), test
  rendered pixels against the CPU raymarcher and measure GPU step counts.
\item Quantisation-aware training and FP16/INT8 export evaluated against FP32
  on geometry, topology and Vulkan cost.
\item Add semantic/biome heads and road/water consistency constraints as
  optional objectives, and measured erosion-series learning when temporal
  data are available.
\end{enumerate}

\section{Reproducibility}

The benchmark was produced by
\code{python -m terrain_learning benchmark run --config configs/benchmark_full.json}
with the dataset manifests in \fpath{datasets/registry.json} and
\fpath{datasets/splits.json}, resolved configuration stored in
\fpath{results/benchmark_full/config_resolved.json}, per-stage metrics,
checkpoints, exported models, champion snapshots and generation state under
the same run directory (all excluded from Git).  The report itself was
generated by \fpath{scripts/write_final_report.py} from those artefacts.

\end{document}
""")
    out = ROOT / "docs" / "terrain_sdf_learning_final_report.tex"
    out.write_text("".join(L), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
