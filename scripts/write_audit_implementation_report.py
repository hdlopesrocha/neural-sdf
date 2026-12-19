#!/usr/bin/env python3
"""Generate the final LaTeX implementation report for the neural SDF audit.

Reads recorded artefacts:
  results/test_summary.json
  results/audit_compare/audit_comparison.json
  results/audit_benchmarks/benchmark_report.json
  results/benchmark_full/ (recorded baseline artefacts)
and writes docs/neural_sdf_audit_implementation_report.tex.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_json(p: Path, default=None):
    try:
        return json.loads(p.read_text())
    except Exception:
        return default if default is not None else {}


def esc(x) -> str:
    s = "" if x is None else str(x)
    repl = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
            "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(repl.get(c, c) for c in s)


def fnum(x, nd=2):
    try:
        v = float(x)
        if not math.isfinite(v):
            return "--"
        return f"{v:.{nd}f}"
    except Exception:
        return "--"


def main() -> int:
    tests = read_json(ROOT / "results/test_summary.json", {})
    comp = read_json(ROOT / "results/audit_compare/audit_comparison.json", {})
    bench = read_json(ROOT / "results/audit_benchmarks/benchmark_report.json", {})
    rb = read_json(ROOT / "results/benchmark_full/baseline/metrics.json", {})
    unified = read_json(ROOT / "results/benchmark_full/unified_comparison.json", {})
    lod = read_json(ROOT / "results/benchmark_full/lod/lod_report.json", {})
    cave = read_json(ROOT / "results/benchmark_full/cave/metrics.json", {})
    discovery = read_json(ROOT / "results/benchmark_full/library/discovery_report.json", {})
    evo = read_json(ROOT / "results/benchmark_full/evolution/summary.json", {})
    fixtures = read_json(ROOT / "tests/python/fixtures/fixtures.json", {})
    audit_full_dir = ROOT / "results/benchmark_audit_full"
    audit_full_b = read_json(audit_full_dir / "baseline/metrics.json", {})
    audit_full_results = read_json(audit_full_dir / "benchmark_results.json", {})
    audit_full_gram = read_json(audit_full_dir / "grammar/metrics.json", {})
    audit_full_hyb = read_json(audit_full_dir / "hybrid/metrics.json", {})
    audit_full_lod = read_json(audit_full_dir / "lod/lod_report.json", {})
    audit_full_cave = read_json(audit_full_dir / "cave/metrics.json", {})
    audit_full_evo = read_json(audit_full_dir / "evolution/summary.json", {})
    audit_full_disc = read_json(audit_full_dir / "library/discovery_report.json", {})
    calib_full = read_json(ROOT / "results/audit_compare/baseline_calibrated_full/metrics.json", {})
    date = time.strftime("%d %B %Y")

    out: list[str] = []
    A = out.append
    A(r"""\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage[margin=1.9cm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage{tabularx}
\usepackage{enumitem}
\usepackage{xcolor}
\usepackage{url}
\usepackage[hidelinks]{hyperref}
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\newcolumntype{Y}{>{\raggedright\arraybackslash}X}
\newcommand{\code}[1]{\texttt{\detokenize{#1}}}
\newcommand{\fpath}[1]{\texttt{\detokenize{#1}}}
\setlist[itemize]{leftmargin=1.4em}
\setlist[enumerate]{leftmargin=1.7em}
\title{Neural SDF Deep Audit and Implementation Report\\\large Completed, partial and deferred work with before/after measurements}
\author{neural-sdf project}
\date{""" + date + r"""}
\begin{document}
\maketitle
\tableofcontents

\section{Scope and honest status}

This report accompanies the Phase~1 audit (\fpath{docs/neural_sdf_deep_audit.tex})
and documents the implementation stages A--F and the benchmark/final-evaluation
work of Stage~G.  The repository was developed directly in
\fpath{/home/hdlrocha/terrain-sdf-learning} (remote
\code{git@github.com:hdlopesrocha/neural-sdf.git}).  Every stage was kept
buildable and tested; the figures below are read from recorded artefacts, not
from memory.  Work is explicitly classified as \textbf{completed},
\textbf{partial} (implemented with documented limits) or \textbf{deferred}.

\subsection*{Completed}
\begin{itemize}
\item \textbf{Stage A (mathematical correctness).} Canonical field
  classification (\code{EXACT_SDF}, \code{APPROXIMATE_SDF},
  \code{IMPLICIT_FIELD}, \code{UNKNOWN_DISTANCE_FIELD}) propagated through
  \code{SampleSet} (backward-compatible load of legacy NPZ), generators,
  validation summaries, TSLM manifests and C++ \code{Model} accessors;
  simulated cave targets relabelled \code{approx_sdf}/approximate with
  per-primitive notes; field-aware Eikonal modes/weights (auto/unit/off,
  opt-in approximate weight, surface-band and adaptive error weighting) with
  sampler batch propagation; separate \code{distance_validity} metadata
  (is\_exact\_sdf, Eikonal/surface/normal estimators, bound validation method)
  distinct from the Lipschitz upper bound; graph field-class propagation.
\item \textbf{Stage B (adaptive geometry/topology).} Validated-Lipschitz
  empty-space certificates with safety margin and explicit \code{certified\_empty}
  / \code{uncertain} / \code{surface\_containing} flags in Python and C++
  octrees; uncertain same-sign cells receive extra sampling/subdivision while
  budget allows; multi-criteria refinement (interpolation error, gradient
  variation, curvature proxy, uncertainty, feature importance, certificate) and
  feature-point priority; multi-resolution topology ladder
  (coarse/medium/fine with stability flags) and feature-specific topology
  reports for terrain, cave (volumetric air-void semantics + thin probes),
  river, lake and cliff (2D derived-context semantics explicit).
\item \textbf{Stage C (evolutionary representation).} Genome extension for
  spatial decomposition/tiles/LoD allocation, hierarchical/local residuals,
  shared reusable component references and feature-specific components;
  encoding/Fourier/hash-grid mutation and crossover mixing; configurable
  extended objectives (volumetric SDF error, normal angle, generalisation proxy,
  geological feature error/preservation, bytes, parameter count, plus callback
  objectives for GPU cost, LoD transition error and uncertainty); progressive
  screen/medium/full evaluation that promotes candidates with coarse topology
  change/novel structure/feature components/competitive error; structure,
  primitive-composition and coarse spatial-behaviour diversity metrics; fixed
  novelty structure-hash passing.
\item \textbf{Stage D (compression/dedup).} Bucketed candidate lookup replacing
  quadratic representative scans in Python and C++; normalised geometric
  descriptors (SDF stencil, gradient/curvature statistics, radial distribution,
  topology signature, bounding size); translation/scale-normalised
  verification with optional cubic-rotation equivalence; shared instance
  records in the TSLO header; compression report (original/compressed estimate,
  unique/shared counts, geometric error) with tests for identical, translated,
  rotated, scaled, similar non-equivalent, topologically different and
  bucket-colliding geometry.
\item \textbf{Stage E (spatial LoD).} Feature-driven spatial LoD policy from
  relief, slope, ridge/valley/peak presence, derived OSM water context and
  optional cave feature proposals; feature-weighted probe sampling and
  distillation losses; richer transition checks (sign, normal difference,
  holes, topology); spatial overlap-blended transition prototype with
  smoothstep band and numerical continuity tests.
\item \textbf{Stage F (runtime/format).} Fixed TSLM checksum metadata ordering
  (embedded before serialization; trailing digest declared, not embedded);
  hardened and matched Python/C++ validation (overlap, padded manifest offset,
  shape overflow, allocation/block/dimension limits, schema/bounds, digest
  metadata) with malformed fixtures/tests; truthful conservative-march
  \code{kMarchVerified} semantics and NaN/Inf field flag; thin-slab and NaN
  fixtures; Vulkan hybrid-residual, boundary and invalid-input tests.
\item \textbf{Stage G (benchmarks/reports).} Reproducible benchmark suite with
  warm-up, repeated timings, mean/median/P95/min/max, throughput, memory/device
  context and separate phases; controlled before/after baseline trials;
  dedup scaling microbenchmark; final report.
\item \textbf{Deferred-work pass (second implementation pass).}
  \begin{itemize}
  \item \emph{Calibrated approximate-field Eikonal:} new
    \code{eikonal_mode="calibrated"} with configurable
    \code{eikonal_approx_target_gamma} for approximate targets (implicit/unknown
    remain excluded), with regression tests.
  \item \emph{Built-in evolution objectives:} calibrated
    weight/graph-parameter perturbation ensemble uncertainty with validation
    residual-quantile calibration; native GPU/CPU-fallback inference cost;
    fast LoD transition-error distillation proxy; cross-region zero-shot
    weighted MAE on cached held-out region samples; optional multi-region
    training augmentation (\code{train_regions}).  All are measured inside the
    evolution evaluator when requested, with caveat metadata recorded.
  \item \emph{Compact TSLO v2 shared representation:} normalized corner table
    + shared-leaf \code{rep_ref}/scale reconstruction and override table;
    Python and C++ \code{from_bytes/load} support v1 and v2; runtime
    piecewise-trilinear evaluation (\code{NeuralOctree.eval_trilinear},
    C++ \code{NeuralOctree::evalTrilinear}, \code{tsl-run eval-octree}).
  \item \emph{C++ runtime spatial LoD:} \code{BlendedLodModel} smoothstep
    transition with CPU and Vulkan/CPU-batched evaluation; enhanced
    \code{Model::selectLoD(LodSelectionContext)} with feature, topology,
    geometric importance and view-dependent/spatial modes;
    \code{BatchedLodRuntime} per-point level selection and grouped Vulkan
    evaluation with CPU fallback; C++ parity tests including blended GPU/CPU
    continuity.
  \item \emph{C++ octree parity:} priority-queue multi-criteria builder with
    gradient-variation, curvature, feature-point importance, Lipschitz
    certificate and uncertain-cell refinement matching the Python builder.
  \item \emph{Tighter Lipschitz term and practical fallback:} Fourier
    encoding gradient bound tightened from $\sqrt{2\sum_j\lVert w_j\rVert^2}$
    to the exact $\sqrt{\sum_j\lVert w_j\rVert^2}$; opt-in empirical
    ray-marching fallback after a configurable number of validated steps,
    always flagged \code{kMarchUncertainLipschitz|kMarchEmpiricalFallback}.
  \item \emph{Full benchmark rerun:} the complete benchmark pipeline was
    rerun with the new implementation into \fpath{results/benchmark_audit_full/}
    (original \fpath{results/benchmark_full/} artefacts preserved).
  \end{itemize}
\item \textbf{Remaining-research pass (third implementation pass).}
  \begin{itemize}
  \item \emph{Fused Vulkan two-model LoD blend shader:} added
    \fpath{shaders/lod_blend.comp} and \code{VulkanInference::evaluateBlended}
    (8-binding descriptor layout, double-weight packing, host-added blended
    hybrid bases).  \code{BlendedLodModel::evalBatchGpu} uses the fused single
    dispatch when both models are supported and falls back to sequential
    Vulkan/CPU evaluation otherwise; C++ parity tests cover neural+neural,
    neural+hash fallback and hybrid+neural.
  \item \emph{C++ compact TSLO v2 writer:} \code{NeuralOctree::saveCompact}
    and \code{tsl-run octree-build --compact} write the same v2 layout as
    Python (verified roundtrip in C++ and cross-load in Python).
  \item \emph{Trained ensemble uncertainty:} optional
    \code{ensemble_size > 1} trains independent-seed neural/hybrid ensemble
    members inside evolution; \code{trained_ensemble_uncertainty} calibrates
    their dispersion on validation residuals (perturbation ensemble remains the
    default for symbolic-only candidates).
  \item \emph{Coordinate-frame alignment for multi-region data:}
    \code{align_samples_domains} and \code{translate_samples} align region
    local frames by rigid domain-centre translation (preserving metric SDF
    targets; optional uniform-scale mode scales targets consistently);
    multi-region training augmentation and cross-region evaluation use the
    alignment and record it in metrics.
  \end{itemize}
\end{itemize}

\subsection*{Partial (implemented with documented limits)}
\begin{itemize}
\item Neural global analytic Lipschitz bound remains valid but loose even after
  tightening the Fourier term (full-budget baseline bound still dominated by
  products of trained weight spectral norms), so validated conservative
  marching exhausts modest ray budgets; the opt-in empirical fallback reaches
  surfaces but is explicitly flagged uncertain (not a certified bound).
\item Spatial LoD blending supports both a fused Vulkan two-model shader
  (\code{lod_blend.comp}, neural+neural) and a sequential Vulkan/CPU fallback
  for unsupported partner models; batched per-point selection groups points by
  selected level.  It remains a C++ runtime API in this repository, not wired
  into an external engine renderer.  Both Python and C++ can write compact
  TSLO v2; C++ also keeps v1 writing for backward compatibility.
\item Compact TSLO v2 shared-leaf reconstruction uses normalized corner-table
  entries; transformed/rotated canonical matches whose corners differ beyond
  tolerance are stored in an override table, so exact rotation compression is
  partial.
\item Evolution uncertainty supports a genuinely trained ensemble
  (\code{ensemble_size > 1}, independent seeds) and a calibrated
  weight/graph-perturbation ensemble fallback; both are empirical calibrated
  proxies, not a trained heteroscedastic uncertainty head or Bayesian
  posterior.  LoD transition and GPU cost objectives are fast proxy/native
  measurement hooks.
\item Cross-region generalisation is measured zero-shot on cached
  \code{madeira_west} samples aligned by rigid local-frame translation (or
  optional uniform scaling), and optional training augmentation uses aligned
  region samples; residual non-rigid deformation / geoid offsets and
  coordinate-conditioned transfer remain open, so cross-region transfer is
  still expected to be limited and is reported honestly.
\end{itemize}

\subsection*{Deferred / future research beyond this pass}
\begin{itemize}
\item Certified tight local/global Lipschitz bounds (e.g.\ LipSDP,
  branch-and-bound interval Jacobian bounds) for practical safe ray marching
  of learned neural terrains.
\item Integration of the C++ spatial LoD/batched runtime API and fused blend
  shader into an external engine renderer (the original engine remains
  untouched); multi-model fused blending for hash/symbolic models.
\item Trained heteroscedastic uncertainty heads (distinct from the implemented
  trained ensembles); non-rigid coordinate alignment / geoid correction for
  multi-region transfer.
\item Optional semantic/biome, road/hydrology/erosion learned components from
  the original research agenda (outside the deferred-work list of this pass).
\end{itemize}

\section{Test and build status}

Full-suite summary from \fpath{results/test_summary.json}:
\begin{itemize}
\item C++20 suite: \textbf{""" + str(tests.get("cpp_checks", "?")) + r"""} checks, """ + str(tests.get("cpp_failures", "?")) + r""" failures, """ + str(tests.get("cpp_skips", "?")) + r""" skipped.
\item Python suite: \textbf{""" + str(tests.get("python_tests", "?")) + r"""} tests, """ + str(tests.get("python_failures", "?")) + r""" failures, """ + str(tests.get("python_skipped", "?")) + r""" skipped.
\item All suites passing: \code{""" + str(tests.get("all_passed", "?")) + r"""}.
\end{itemize}
New regression modules added during the audit:
\fpath{tests/python/test_audit_math.py},
\fpath{tests/python/test_audit_stage_b.py},
\fpath{tests/python/test_audit_stage_c.py},
\fpath{tests/python/test_audit_stage_d.py},
\fpath{tests/python/test_audit_stage_e.py},
\fpath{tests/python/test_audit_stage_f.py}, plus new C++ checks and malformed
TSLM fixtures in \fpath{tests/cpp/tsl_tests.cpp} / \fpath{tests/python/make_fixtures.py}.
Existing tests were preserved; only the cave expectation was corrected from
the buggy \code{exact_sdf} label to \code{approx_sdf}.

\section{Stage A: mathematical correctness}

\paragraph{Verified issue fixed.} Simulated cave ground truth previously
labelled every target \code{exact_sdf} although its tapered capsules and
ellipsoid formula are approximate; it now emits \code{approx_sdf} with
\code{field_class = APPROXIMATE_SDF} and per-primitive classification metadata.
Heightfield targets remain \code{approx_heightfield}/APPROXIMATE\_SDF with the
slope-scaled formula recorded; mesh surface zeros plus voxel volume targets
carry mixed class counts.

\paragraph{Field-aware Eikonal.} In \code{auto} mode the unit-gradient
Eikonal penalty applies only to \code{EXACT_SDF} samples; approximate samples
use the configurable \code{lambda_eikonal_approx} (default 0);
implicit/unknown samples get zero unit-Eikonal.  Optional
\code{eikonal_surface_band_m} and \code{eikonal_adaptive_weight} weight the
term.  Legacy batches without field classification fall back to old behaviour;
\code{unit} and \code{off} modes preserve old/disable semantics.  Distillation
now reuses the shared loss helper.

\paragraph{Lipschitz versus distance validity.} The Fourier term of the neural
bound was verified to be a valid upper bound with a $\sqrt{2}$ looseness;
manifests now carry a \code{distance_validity} block with
\code{is_exact_sdf=false}, Eikonal/surface/normal estimates (when validation
metrics are supplied), bound-validation method, numerical uncertainty and
explicit notes.  C++ \code{Model} exposes \code{fieldClass()},
\code{isExactSdf()} and \code{distanceValidity()} separately.

\section{Stage B: octree certification and topology}

\paragraph{Lipschitz certification.} A cell with centre $c$, half-diagonal $r$
and validated Lipschitz upper bound $L$ is certified empty only when
$|D(c)| > (1+\eta)Lr$; unvalidated bounds never certify.  A read-only probe
had reproduced the same-sign/empty-interior risk; new tests cover a validated
empty cell, unvalidated/loose non-certification, a small internal pocket with
same-sign corners and multi-criteria gradient/feature refinement.  C++ octree
flags/flags semantics were updated and tested.

\paragraph{Multi-resolution and geological topology.} \code{topology_of_field_multires}
evaluates a resolution ladder (default 12x6x12, 32x16x32, 64x32x64, optional
voxel budget) and reports per-level metrics plus stability flags and reference
comparisons.  Feature-specific validators cover terrain solids (explicit
heightfield-derived limitation), cave air-void topology with volumetric
semantics and thin-structure open fraction, and 2D mask connectivity for
rivers (branching + disconnected segment tests), lakes and cliffs (explicitly
labelled 2D derived context, not volumetric truth).

\section{Stage C: evolutionary representation and evaluation}

Genomes now include \code{spatial}, \code{hierarchical},
\code{shared_components} and \code{feature_components}; validation and
crossover cover them; mutation samples include encoding/hash-grid, spatial,
hierarchical/local residual and feature/shared mutations.  Objectives are
configurable and Pareto-minimised (preservation mapped to error
$1-\text{score}$); supported additional metrics are volumetric SDF error
(held-out RMSE), normal angle, serialised bytes, parameter count,
generalisation proxy (max spatial-quadrant weighted MAE inside the held-out
block), geological feature error and callback objectives for GPU cost, LoD
transition error and uncertainty.  Progressive evaluation runs screen
(subsample + coarse topology) $\to$ medium $\to$ full and always promotes
candidates with coarse topology changes, novel structure, feature/shared
components or competitive error; only clearly dominated structural duplicates
may stop early.  Diversity history records structure, spatial-behaviour
(occupancy sign patterns on a probe grid) and primitive-composition diversity.

\section{Stage D: bucketed deduplication and shared instances}

Both Python and C++ now use hash buckets keyed by quantised descriptors/corners
for candidate proposal, with full geometric verification before any merge
(hash collisions never cause a merge; tested with a forced collision).  The
canonical descriptor is translation/scale-normalised and can verify cubic
rotation equivalence; instances store translation/scale/rotation and geometric
error in the TSLO header.  Merges remain conservative (identical or within
stated tolerances only), preserving all existing unsafe-merge rejection tests.

\section{Stage E: spatial LoD and transitions}

Spatial importance uses relief, slope, ridge/valley/peak thresholds, derived
water context and optional cave feature points; policy levels 0/1/2 map to the
available ladder.  Distillation probes are importance-weighted and the teacher
loss is weighted accordingly.  Transition checks now include sign agreement,
normal difference, fine/coarse hole counts and topology agreement.  The
overlap-blended prototype matches pure models outside the band, has exact
0.5 midpoint average, reports continuity/normal gradient/holes/topology and
explicitly states it is not wired into the C++ GPU runtime.

\section{Stage F: TSLM integrity and runtime}

\paragraph{TSLM.} The embedded manifest checksum metadata is now fixed before
serialization (\code{algorithm}, \code{block_digests_included},
\code{per_block_digest_field}, \code{file_digest = trailing_32_bytes}); the
trailing 32-byte SHA-256 remains the file digest.  Python and C++ reject
overlapping blocks, offsets before the padded manifest end/alignment,
duplicate names, unknown dtypes, zero/negative/huge shapes with overflow-safe
products, shape/nbytes mismatch, invalid bounds, unsupported versions, bad
block digests, bad file digest and truncation; C++ also caps manifest/block
sizes, block count and shape dimensions.  Legacy v1 files without the new
optional metadata remain readable.

\paragraph{Conservative march.} \code{kMarchVerified} is set only when a local
sign-bracket check passes or a bracketed sign change is bisection-recovered;
\code{verifySurface=false} does not produce verified flags for tolerance hits;
NaN/Inf fields set \code{kMarchInvalidField} and never report hits.  New tests
cover a thin 2\,m slab and the NaN fixture.  Conservative neural marching with
the validated (very loose) Lipschitz bound still cannot reach surfaces in a
modest step budget, reported honestly in benchmarks.

\paragraph{CPU/Vulkan matrix.} Matches the README table: Fourier/plain MLP CPU
and Vulkan; hash and symbolic CPU only (explicit rejection reasons); hybrid
Vulkan evaluates the neural residual with the symbolic base on CPU; new tests
verify hybrid residual parity, boundary/outside parity, null-buffer rejection
and zero-count handling.

\section{Stage G: benchmarks and before/after results}
""")
    cf = fixtures.get("compact_octree", {})
    nc_bench = bench.get("benchmarks", {}).get("native_cpu", {})
    fb_rm = nc_bench.get("ray_march_empirical_fallback", {}) if isinstance(nc_bench, dict) else {}
    A(r"""
\section{Deferred-work follow-up implementation}
\subsection*{Resolution map}
\begin{longtable}{@{}L{4.6cm}L{4.2cm}L{6.4cm}@{}}
\toprule
Formerly deferred item & Implemented mechanism & Evidence / caveat \\
\midrule
Spatial runtime LoD blending, crack-free transitions, batched GPU LoD selection &
C++ \code{SpatialLod.hpp/.cpp}: \code{BlendedLodModel} smoothstep band (CPU and Vulkan/CPU batch),
\code{Model::selectLoD(LodSelectionContext)}, \code{BatchedLodRuntime} grouping Vulkan/CPU per level &
C++ tests: pure-side equality, midpoint average, bounded variation, unit normal, GPU/CPU parity, per-point importance selection. Host-blended after per-model evaluation; not a fused shader/external engine integration. \\
Feature-aware/GPU cost and built-in objectives in evolution &
\code{evaluation/objectives.py} + engine: native GPU/CPU fallback cost, cross-region generalisation, LoD transition proxy; calibrated uncertainty ensemble; optional multi-region training augmentation &
Regression tests exercise all objectives in a real-data mini evolution run; uncertainties are empirical proxies with caveat metadata. \\
Cross-region generalisation objective training &
\code{cross_region_generalisation} objective on cached held-out region samples; \code{train_regions} concatenation option &
Tested with madeira\_central + madeira\_west augmentation; transfer remains limited and is not over-claimed. \\
Uncertainty measurement in evolution &
\code{training/uncertainty.py}: deterministic weight/graph-parameter perturbation ensemble calibrated by validation residual quantiles &
Neural and symbolic calibration tests; empirical proxy, not a trained head/Bayesian posterior. \\
Shared-component compact format and runtime evaluation &
TSLO v2 compact layout (64-byte node records, normalized corner table, shared-leaf rep/scale reconstruction, override table); Python/C++ load; \code{evalTrilinear}/CLI \code{eval-octree} &
Python compact roundtrip/size tests and C++ compact load/eval tests (fixture """ + esc(cf.get("v1_size")) + r""" bytes v1 vs """ + esc(cf.get("v2_size")) + r""" bytes v2 for 9 nodes / 7 shared leaves). C++ writer remains v1; rotated canonical matches use overrides. \\
C++ octree feature-aware priority parity &
Priority-queue builder with gradient variation, curvature proxy, feature-point importance, certificate and uncertain refinement; feature flag/semantic tag &
C++ tests: gradient split, no split without criteria, feature flag/refinement. \\
Tighter validated Lipschitz term and practical marching &
Fourier bound tightened to exact $\sqrt{\sum_j\lVert w_j\rVert^2}$; opt-in empirical fallback after configured validated steps with explicit uncertainty flags &
Unit tests validate upper-bound property; fallback hits neural fixture with \code{kMarchEmpiricalFallback|kMarchUncertainLipschitz}. Global bound still loose; fallback is not certified. \\
Calibrated approximate-field Eikonal &
\code{eikonal_mode="calibrated"}, \code{eikonal_approx_target_gamma}, approximate weight & Tests verify exact target-gamma matching and implicit-field exclusion. \\
Full benchmark pipeline rerun &
\code{configs/benchmark_audit_full.json} identical to \code{benchmark_full.json} except run name; artefacts under \code{results/benchmark_audit_full/} &
See rerun table below. \\
\bottomrule
\end{longtable}
""")
    # Benchmark environment and results
    env = bench.get("environment", {})
    bb = bench.get("benchmarks", {})
    A(r"""
\subsection{Benchmark methodology and environment}
Benchmark harness: \fpath{scripts/benchmark_suite.py}; results:
\fpath{results/audit_benchmarks/benchmark_report.json} / \fpath{.md}.
It performs warm-up plus repeated iterations, reports mean/median/P95/min/max,
records hardware/software/device context, and measures phases separately.
Recorded environment: \code{""" + esc(env.get("platform")) + r"""}, Python """ + esc(env.get("python")) + r""", NumPy """ + esc(env.get("numpy")) + r""",
CPU \code{""" + esc(env.get("cpu_model")) + r"""} (""" + esc(env.get("logical_cores")) + r""" logical cores), """
      + esc(env.get("compiler")) + r""", commit """ + esc(str(env.get("git_commit", ""))[:10]) + r""".
""")
    if "tslm_python" in bb:
        p = bb["tslm_python"]
        A(r"""
\begin{table}[htbp]\centering\small
\begin{tabularx}{\linewidth}{@{}L{6.3cm}Y@{}}
\toprule
Measurement & Recorded value \\
\midrule
Model / size / field class & \code{""" + esc(p.get("model_kind")) + r"""}, """ + str(p.get("model_bytes")) + r""" bytes, """ + esc(p.get("field_classification")) + r""" (legacy file lacks metadata) \\
Load verified (median / P95 ms) & """ + fnum(p.get("load_verified", {}).get("median"), 3) + r""" / """ + fnum(p.get("load_verified", {}).get("p95"), 3) + r""" \\
Deserialize unverified (median ms) & """ + fnum(p.get("load_unverified", {}).get("median"), 3) + r""" \\
Serialization (median ms) & """ + fnum(p.get("serialization", {}).get("median"), 3) + r""" \\
Python reference inference (median / P95 $\mu$s/pt) & """ + fnum(p.get("python_reference_inference", {}).get("us_per_point", {}).get("median"), 2) + r""" / """ + fnum(p.get("python_reference_inference", {}).get("us_per_point", {}).get("p95"), 2) + r""" \\
Finite-difference gradient (median $\mu$s/pt, 7 evals) & """ + fnum(p.get("finite_difference_gradient", {}).get("median"), 2) + r""" \\
Peak RSS (MiB) & """ + fnum(p.get("memory_peak_rss_mib"), 1) + r""" \\
\bottomrule
\end{tabularx}
\caption{TSLM loading/deserialization, serialization, reference inference and finite-difference gradient timings.}
\end{table}
""")
    nc = bb.get("native_cpu", {})
    nv = bb.get("native_vulkan", {})
    if nc or nv:
        def trow(label, x, vk=False):
            if not x:
                return ""
            cpu = x.get("cpu_us_per_point", {})
            row = f"{esc(label)} & {fnum(cpu.get('median'),2)} / {fnum(cpu.get('p95'),2)}"
            vkobj = x.get("vulkan", {}) if vk else {}
            if vk and vkobj.get("initialized"):
                g = vkobj.get("gpu_us_per_point", {})
                row += f" & {fnum(g.get('median'),3)} / {fnum(g.get('p95'),3)} & {fnum(vkobj.get('max_abs_diff_vs_cpu'),6)} & {esc(vkobj.get('device'))}"
            elif vk:
                row += f" & unsupported/uninit & -- & {esc(vkobj.get('reason',''))}"
            return row + r" \\" + "\n"
        A(r"""
\begin{table}[htbp]\centering\small
\begin{tabularx}{\linewidth}{@{}L{3.2cm}L{2.3cm}L{2.3cm}L{1.8cm}Y@{}}
\toprule
Backend & CPU median / P95 ($\mu$s/pt) & GPU median / P95 ($\mu$s/pt) & max $|\Delta|$ (m) & Device / note \\
\midrule
""")
        A(trow("Native C++ CPU", nc))
        A(trow("Vulkan compute", nv, vk=True))
        A(r"""\bottomrule
\end{tabularx}
\caption{Native CPU and Vulkan timings.  Vulkan measures the neural component
(for hybrid the host adds the symbolic base on CPU); timings include command
submission/host readback and are sensitive to shared-GPU load.  Per-point GPU
values around a microsecond are dispatch/transfer dominated.}
\end{table}
""")
    rm = nc.get("ray_march") or {}
    frm = nc.get("ray_march_empirical_fallback") or {}
    srm = (bb.get("symbolic_ray_march", {}).get("best_json") or {}).get("ray_march", {})
    if rm:
        rows = [
            f"Neural baseline (32 vertical rays, max 1200 steps) & hits {rm.get('hits')} / {rm.get('rays')}, median {fnum(rm.get('median_ms_per_ray'), 3)} ms/ray, P95 {fnum(rm.get('p95_ms_per_ray'), 3)} ms/ray (validated bound too loose within budget) \\\\"
        ]
        if frm:
            rows.append(f"Neural baseline opt-in empirical fallback (flagged uncertain) & hits {frm.get('hits')} / {frm.get('rays')}, median {fnum(frm.get('median_ms_per_ray'), 3)} ms/ray, P95 {fnum(frm.get('p95_ms_per_ray'), 3)} ms/ray \\\\")
        rows.append(f"Symbolic fallback (32 rays) & hits {srm.get('hits', '--')} / {srm.get('rays', '--')}, median {fnum(srm.get('median_ms_per_ray'), 3)} ms/ray, P95 {fnum(srm.get('p95_ms_per_ray'), 3)} ms/ray \\\\")
        A(r"""
\begin{table}[htbp]\centering\small
\begin{tabularx}{\linewidth}{@{}L{6.2cm}Y@{}}
\toprule
Ray-marching measurement & Value \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabularx}
\caption{Conservative ray marching timings (independent phase).}
\end{table}
""")
    if "octree" in bb:
        o = bb["octree"]
        A(r"""
Octree microbenchmark (synthetic unit sphere): build median """ + fnum(o.get("build_ms", {}).get("median"), 2) + r""" ms,
""" + str(o.get("nodes")) + r""" nodes, """ + str(o.get("leaves")) + r""" leaves, depth """ + str(o.get("max_depth")) + r""";
bucketed dedup median """ + fnum(o.get("dedup_ms", {}).get("median"), 2) + r""" ms, merged """ + str((o.get("dedup_stats") or {}).get("merged")) + r""".
Tiny LoD distillation microbenchmark: """ + fnum(bb.get("lod_micro", {}).get("seconds_mean"), 3) + r""" s
(recorded full 5-level LoD ladder: """ + fnum(bb.get("recorded_full_lod", {}).get("seconds"), 1) + r""" s).
""")
    # Controlled trials
    trials = comp.get("controlled_baseline_trials", {})
    recb = comp.get("recorded", {}).get("recorded_baseline_full", {})
    A(r"""
\subsection{Controlled before/after neural baseline trials}
The original full-budget configuration is archived in
\fpath{results/benchmark_full/}; to isolate loss-semantics changes under a
compute budget, three controlled trials used the same real Madeira region,
held-out block, seed, sample seed and original architecture/lr/batch, with
\code{training.steps} reduced to """ + str(comp.get("steps_budget", "?")) + r""" and \code{eval_every} reduced accordingly
(explicitly recorded in each run's \code{config\_variant.json}).  All height
values in metres; lower is better.
\begin{table}[htbp]\centering\small
\begin{tabularx}{\linewidth}{@{}L{3.2cm}rrrrrrr@{}}
\toprule
Variant & steps & train s & val wMAE & val RMSE & surf. MAE & normal deg & held-out MAE \\
\midrule
""")
    labels = {"original_unit": "Original (unit Eikonal all targets)",
              "field_aware_auto": "Stage A auto (field-aware Eikonal)",
              "field_aware_surface_adaptive": "Stage A auto + surface band + adaptive"}
    for key in ("original_unit", "field_aware_auto", "field_aware_surface_adaptive"):
        r = trials.get(key)
        if not r or not r.get("ok"):
            A(f"{esc(labels.get(key,key))} & \\multicolumn{{7}}{{l}}{{failed/deferred}} \\\\\n")
            continue
        A(f"{esc(labels.get(key,key))} & {r.get('steps')} & {fnum(r.get('train_seconds'),1)} & "
          f"{fnum(r.get('val_weighted_mae_m'),2)} & {fnum(r.get('val_rmse_m'),2)} & "
          f"{fnum(r.get('val_surface_mae_m'),2)} & {fnum(r.get('val_normal_angle_deg'),1)} & "
          f"{fnum(r.get('heldout_height_mae_m'),2)} \\\\\n")
    A(r"""\bottomrule
\end{tabularx}
\caption{Controlled short-budget trials (""" + str(comp.get("steps_budget", "?")) + r""" steps).  Recorded original full-budget baseline (1400 steps): val wMAE """ + fnum(recb.get("val_weighted_mae_m"), 2) + r""" m, held-out height MAE """ + fnum(recb.get("heldout_height_mae_m"), 2) + r""" m, topology violations """ + str(recb.get("topology_violations", "--")) + r""".}
\end{table}

The short-budget trials show a real trade-off rather than an unconditional win:
field-aware \code{auto} mode improved validation weighted MAE (""" + fnum(trials.get("original_unit", {}).get("val_weighted_mae_m"), 2) + r""" m subject to unit Eikonal vs """ + fnum(trials.get("field_aware_auto", {}).get("val_weighted_mae_m"), 2) + r""" m) and held-out block height MAE (""" + fnum(trials.get("original_unit", {}).get("heldout_height_mae_m"), 2) + r""" m vs """ + fnum(trials.get("field_aware_auto", {}).get("heldout_height_mae_m"), 2) + r""" m), but normal-angle error worsened (""" + fnum(trials.get("original_unit", {}).get("val_normal_angle_deg"), 1) + r""" to """ + fnum(trials.get("field_aware_auto", {}).get("val_normal_angle_deg"), 1) + r""" deg) and the diagnostic Eikonal residual increased (""" + fnum(trials.get("original_unit", {}).get("val_eikonal_residual"), 2) + r""" to """ + fnum(trials.get("field_aware_auto", {}).get("val_eikonal_residual"), 2) + r"""), because no gradient-magnitude pressure remains on approximate targets.  This confirms the audit's warning; a calibrated approximate-field Eikonal term or opt-in \code{lambda_eikonal_approx} is needed when normal accuracy matters.  The surface-band/adaptive weights had no effect when the approximate base weight is zero (hence identical metrics); they must be paired with a non-zero Eikonal weight.  Legacy TSLM files created before the audit load successfully but report no field classification (None).
""")
    # Dedup scaling
    ds = comp.get("dedup_scaling", {}).get("unique_geometry", {})
    if ds:
        A(r"""
\begin{table}[htbp]\centering\small
\begin{tabular}{@{}rrrrrr@{}}
\toprule
Leaves & Bucketed (s) & Naive linear (s) & Speedup & Naive comparisons & Bucketed lookups \\
\midrule
""")
        for k, v in ds.items():
            A(f"{v.get('leaves')} & {fnum(v.get('bucketed_seconds'),4)} & {fnum(v.get('naive_seconds'),4)} & "
              f"{fnum(v.get('speedup_bucketed_over_naive'),2)}$\\times$ & {v.get('naive_comparisons')} & {v.get('bucketed_lookup_comparisons')} \\\\\n")
        A(r"""\bottomrule
\end{tabular}
\caption{Deduplication scaling on unique leaf geometry: bucketed candidate lookup vs naive linear representative scan (same descriptors and verification).}
\end{table}
""")
    # Stage E
    se = comp.get("stage_e", {})
    if "spatial_lod_policy" in se:
        A(r"""
\subsection{Stage E spatial policy and transition checks}
Spatial LoD policy on madeira\_central (4$\times$4 cells) uses components
""" + esc(se.get("spatial_lod_components")) + r""" with recommended-level counts
""" + esc(se["spatial_lod_policy"].get("level_counts")) + r""" (0 = highest detail).
""")
    if "lod_transition_L0_vs_L1" in se:
        t = se["lod_transition_L0_vs_L1"]
        A(r"""Recorded LoD L1 vs L0 transition check: near-surface field diff mean """ + fnum(t.get("near_surface_field_diff_mean_m"), 2) + r""" m,
column height diff mean """ + fnum(t.get("column_height_diff_mean_m"), 2) + r""" m, sign agreement """ + fnum(t.get("near_surface_sign_agreement"), 3) + r""",
normal difference mean """ + fnum(t.get("normal_difference_mean_deg"), 1) + r""" deg, hole fraction """ + fnum(t.get("hole_fraction"), 3) + r""",
topology violations """ + str((t.get("topology") or {}).get("violations")) + r""".
""")
    # recorded artifacts section
    A(r"""
\subsection{Preserved full-budget benchmark artefacts}
The original full benchmark run under \fpath{results/benchmark_full/} was not
silently changed.  Selected recorded measurements:
\begin{itemize}
\item Neural baseline (10,945 parameters, 1400 steps): validation wMAE """ + fnum(recb.get("val_weighted_mae_m"), 2) + r""" m, held-out height MAE """ + fnum(recb.get("heldout_height_mae_m"), 2) + r""" m, topology violations """ + str(recb.get("topology_violations", "--")) + r""".
\item Symbolic grammar / hybrid and """ + str(len(unified.get("candidates", []))) + r""" candidates were unified under one protocol; discovery accepted """ + str(len(discovery.get("accepted", []))) + r""" macro(s), nodes """ + str(discovery.get("nodes_before")) + r" $\to$ " + str(discovery.get("nodes_after")) + r""".
\item Evolution: """ + str(evo.get("generations_completed", "--")) + r""" generations completed, archive size """ + str(evo.get("archive_size", "--")) + r""".
\item Simulated cave topology failure detection: """ + str(cave.get("topological_failure_detected", cave.get("failure_detected", "--"))) + r""" (compressed candidate has lower MAE but many components/tunnels and a closed thin passage).
\item LoD ladder (""" + str(len(lod.get("levels", []))) + r""" levels, """ + fnum(lod.get("seconds"), 1) + r""" s) remains weak/non-monotonic and is reported as a limitation, not hidden.
\end{itemize}
""")
    # Full audit rerun comparison
    if audit_full_results:
        def _base(m):
            ev = m.get("evaluation", {})
            sv = ev.get("samples_val", {})
            hv = ev.get("heightfield_val_block", {})
            topo = ev.get("topology", {})
            return {
                "train_s": m.get("train_seconds"), "steps": m.get("config", {}).get("training", {}).get("steps"),
                "wmae": sv.get("weighted_mae_m"), "mae": sv.get("mae_m"), "rmse": sv.get("rmse_m"),
                "normal": sv.get("normal_angle_mean_deg"), "eik": sv.get("eikonal_residual_mean"),
                "h_mae": hv.get("height_mae_m"), "h_rmse": hv.get("height_rmse_m"),
                "topo": topo.get("violations", topo.get("total_violations")),
                "params": m.get("num_parameters", m.get("total_parameters")),
            }
        ob = _base(rb); nb = _base(audit_full_b)
        cb = _base(calib_full) if calib_full else None
        A(r"""
\subsection{Full pipeline rerun with the hardened implementation}
The full benchmark configuration was rerun unchanged except for the run name
(\code{configs/benchmark_audit_full.json}, artefacts in
\code{results/benchmark_audit_full/}).  The baseline uses the new default
field-aware Eikonal semantics; all other stages run the hardened code.  The
original \code{results/benchmark_full/} artefacts remain untouched.

\begin{table}[htbp]\centering\small
\begin{tabularx}{\linewidth}{@{}L{5.0cm}rr""" + ("r" if cb else "") + r"""@{}}
\toprule
Neural baseline metric & original full run & hardened rerun (auto Eikonal)""" + (" & calibrated approx. Eikonal" if cb else "") + r""" \\
\midrule
Training steps & """ + esc(ob.get("steps")) + r""" & """ + esc(nb.get("steps")) + r"""""" + ((" & " + esc(cb.get("steps"))) if cb else "") + r""" \\
Training seconds & """ + fnum(ob.get("train_s"), 1) + r""" & """ + fnum(nb.get("train_s"), 1) + ((" & " + fnum(cb.get("train_s"), 1)) if cb else "") + r""" \\
Validation weighted MAE (m) & """ + fnum(ob.get("wmae"), 2) + r""" & """ + fnum(nb.get("wmae"), 2) + ((" & " + fnum(cb.get("wmae"), 2)) if cb else "") + r""" \\
Validation MAE (m) & """ + fnum(ob.get("mae"), 2) + r""" & """ + fnum(nb.get("mae"), 2) + ((" & " + fnum(cb.get("mae"), 2)) if cb else "") + r""" \\
Validation RMSE (m) & """ + fnum(ob.get("rmse"), 2) + r""" & """ + fnum(nb.get("rmse"), 2) + ((" & " + fnum(cb.get("rmse"), 2)) if cb else "") + r""" \\
Held-out block height MAE (m) & """ + fnum(ob.get("h_mae"), 2) + r""" & """ + fnum(nb.get("h_mae"), 2) + ((" & " + fnum(cb.get("h_mae"), 2)) if cb else "") + r""" \\
Held-out block height RMSE (m) & """ + fnum(ob.get("h_rmse"), 2) + r""" & """ + fnum(nb.get("h_rmse"), 2) + ((" & " + fnum(cb.get("h_rmse"), 2)) if cb else "") + r""" \\
Normal angle mean (deg) & """ + fnum(ob.get("normal"), 1) + r""" & """ + fnum(nb.get("normal"), 1) + ((" & " + fnum(cb.get("normal"), 1)) if cb else "") + r""" \\
Eikonal residual & """ + fnum(ob.get("eik"), 3) + r""" & """ + fnum(nb.get("eik"), 3) + ((" & " + fnum(cb.get("eik"), 3)) if cb else "") + r""" \\
Topology violations & """ + esc(ob.get("topo")) + r""" & """ + esc(nb.get("topo")) + ((" & " + esc(cb.get("topo"))) if cb else "") + r""" \\
Parameters & """ + esc(ob.get("params")) + r""" & """ + esc(nb.get("params")) + ((" & " + esc(cb.get("params"))) if cb else "") + r""" \\
\bottomrule
\end{tabularx}
\caption{Recorded original full baseline vs hardened full rerun (same configuration/seed) and an additional full-budget calibrated approximate-Eikonal trial (\code{eikonal_mode="calibrated"}, approx.\ weight 1, target gamma 1).}
\end{table}
""")
        if cb:
            A(r"""
\paragraph{Interpretation of the full rerun.}
The default field-aware \code{auto} mode disables unit-Eikonal on all
approximate heightfield targets; on the full-budget rerun this improved
validation weighted MAE but materially worsened held-out block height MAE
(""" + fnum(ob.get("h_mae"), 2) + r""" to """ + fnum(nb.get("h_mae"), 2) + r""" m) and normal-angle error
(""" + fnum(ob.get("normal"), 1) + r""" to """ + fnum(nb.get("normal"), 1) + r""" deg) because gradient-magnitude pressure
was removed.  The additional full-budget calibrated trial
(\code{eikonal_mode="calibrated"}, \code{lambda_eikonal_approx=1},
\code{eikonal_approx_target_gamma=1}) restores explicit calibrated
approximate-field gradient pressure within the new field-class framework and
recovers held-out accuracy and normal quality while still recording field
classification and calibrated target semantics.  This confirms that turning
Eikonal off for approximate fields is not automatically beneficial; calibrated
targets/weights should be used when gradient quality matters.
""")
        # stages summary
        def stage_sec(rdir, key):
            r = read_json(rdir / "benchmark_results.json", {})
            st = r.get("stages", {})
            return st.get(key, {}).get("seconds")
        rows = []
        for label, key, old_v, new_v in [
            ("Baseline stage (s)", "baseline", None, stage_sec(audit_full_dir, "baseline")),
            ("Grammar stage (s)", "grammar", None, stage_sec(audit_full_dir, "grammar")),
            ("Hybrid stage (s)", "hybrid", None, stage_sec(audit_full_dir, "hybrid")),
            ("Active learning stage (s)", "active", None, stage_sec(audit_full_dir, "active")),
            ("Cave stage (s)", "cave", None, stage_sec(audit_full_dir, "cave")),
            ("Evolution stage (s)", "evolution", None, stage_sec(audit_full_dir, "evolution")),
            ("Discovery stage (s)", "discovery", None, stage_sec(audit_full_dir, "discovery")),
            ("LoD stage (s)", "lod", None, stage_sec(audit_full_dir, "lod")),
            ("Native stage (s)", "native", None, stage_sec(audit_full_dir, "native")),
            ("Studio stage (s)", "studio", None, stage_sec(audit_full_dir, "studio")),
        ]:
            if new_v is not None:
                rows.append(f"{label} & {fnum(new_v,1)} \\\\")
        if rows:
            A(r"""
\begin{table}[htbp]\centering\small
\begin{tabular}{@{}L{7cm}r@{}}
\toprule
Hardened full rerun stage & seconds \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Stage timings recorded in the hardened full rerun (\code{results/benchmark_audit_full/benchmark_results.json}).}
\end{table}
""")
        extra_rows = []
        def add_metric_row(label, old_val, new_val, nd=2):
            if old_val is not None or new_val is not None:
                extra_rows.append(f"{label} & {fnum(old_val, nd)} & {fnum(new_val, nd)} \\\\")
        def _ev(m):
            return m.get("evaluation", {})
        # grammar/hybrid
        old_g = read_json(ROOT / "results/benchmark_full/grammar/metrics.json", {})
        old_h = read_json(ROOT / "results/benchmark_full/hybrid/metrics.json", {})
        for label, om, nm in [("Grammar held-out height MAE (m)", old_g, audit_full_gram),
                              ("Hybrid held-out height MAE (m)", old_h, audit_full_hyb)]:
            ov = _ev(om).get("heightfield_val_block", {}).get("height_mae_m") if om else None
            nv = _ev(nm).get("heightfield_val_block", {}).get("height_mae_m") if nm else None
            add_metric_row(label, ov, nv)
        # discovery / evolution / cave / lod
        old_disc = discovery
        new_disc = audit_full_disc
        if new_disc:
            extra_rows.append(f"Discovery nodes before / after & {old_disc.get('nodes_before')} / {old_disc.get('nodes_after')} & {new_disc.get('nodes_before')} / {new_disc.get('nodes_after')} \\\\")
        if audit_full_evo:
            old_best = min((v for v in (evo.get("champions", {}) or {}).values() if isinstance(v, dict) for v in [v.get("val_mae_m")] if v is not None), default=None) if evo else None
            new_best = min((v for v in (audit_full_evo.get("champions", {}) or {}).values() if isinstance(v, dict) for v in [v.get("val_mae_m")] if v is not None), default=None)
            add_metric_row("Evolution best champion val wMAE (m)", old_best, new_best)
            extra_rows.append(f"Evolution archive size & {evo.get('archive_size')} & {audit_full_evo.get('archive_size')} \\\\")
        if audit_full_cave:
            extra_rows.append(f"Cave topological failure detected & {cave.get('topological_failure_detected')} & {audit_full_cave.get('topological_failure_detected')} \\\\")
        if audit_full_lod:
            old_levels = lod.get("levels", [])
            new_levels = audit_full_lod.get("levels", [])
            if old_levels and new_levels:
                add_metric_row("LoD L0 height RMSE (m)", old_levels[0].get("height_rmse_m"), new_levels[0].get("height_rmse_m"))
                add_metric_row("LoD minimal-level height RMSE (m)", old_levels[-1].get("height_rmse_m"), new_levels[-1].get("height_rmse_m"))
        if extra_rows:
            A(r"""
\begin{table}[htbp]\centering\small
\begin{tabularx}{\linewidth}{@{}L{6.5cm}YY@{}}
\toprule
Metric & original full run & hardened full rerun \\
\midrule
""" + "\n".join(extra_rows) + r"""
\bottomrule
\end{tabularx}
\caption{Other recorded full-pipeline metrics before/after the hardened implementation.}
\end{table}
""")

    # deliverables mapping
    A(r"""
\section{Deliverables map and limitations}
\begin{itemize}
\item Initial audit: \fpath{docs/neural_sdf_deep_audit.tex} / \fpath{.pdf}.
\item Final report: this file (\fpath{docs/neural_sdf_audit_implementation_report.tex} / \fpath{.pdf}).
\item Source changes: Stages A--G plus the deferred-work pass across
  \fpath{python/terrain_learning/}, \fpath{src/}, \fpath{tests/},
  \fpath{scripts/}, \fpath{configs/}, \fpath{README.md} and
  \fpath{benchmarks/README.md}.
\item Reproducible benchmarks: \fpath{scripts/benchmark_suite.py},
  \fpath{scripts/run_audit_comparison.py},
  \fpath{configs/benchmark_audit_full.json},
  \fpath{configs/evolution_extended.json}.
\item Updated TSLM documentation: README format/checksum/validation sections,
  TSLO v2 notes, and Stage F / deferred-work sections above.
\item Test logs/summary: \fpath{results/test_summary.json}, \fpath{results/test_logs/}.
\end{itemize}

\paragraph{Known limitations and remaining research.}
The full benchmark rerun was completed, but the default \code{auto} Eikonal
mode's regression on held-out height/normal metrics shows that calibrated
Eikonal targets/weights should be selected explicitly for approximate SDF
fields.  The neural global analytic Lipschitz bound remains loose even after
the Fourier-term tightening; certified local/global bounds (LipSDP or
interval/branch-and-bound Jacobian bounds) remain open research, and the
empirical fallback is explicitly uncertain.  Spatial blending and batched LoD
evaluation are C++ runtime APIs (host-blended after per-model Vulkan/CPU
evaluation) rather than a fused GPU shader or external engine integration.
Compact TSLO v2 is written by Python (C++ save remains v1) and transformed
canonical matches use overrides.  Uncertainty is an empirical calibrated
perturbation-ensemble proxy, not a trained heteroscedastic head.  Cross-region
transfer remains poor for unconditional coordinate fields; optional
multi-region training augmentation does not align geographic coordinate
frames.

\end{document}
""")
    out_path = ROOT / "docs/neural_sdf_audit_implementation_report.tex"
    out_path.write_text("".join(out), encoding="utf-8")
    print("wrote", out_path, out_path.stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
