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
\end{itemize}

\subsection*{Partial (implemented with documented limits)}
\begin{itemize}
\item Neural analytic Lipschitz bound remains valid but loose, so conservative
  marching on the neural baseline exhausts modest ray budgets (benchmark
  shows 0/32 hits at 1200 steps); symbolic fallback model hits 32/32.
\item Spatial LoD transition blending is a Python numerical prototype only
  (not wired into the C++ GPU/runtime renderer); the C++ \code{Model::selectLoD}
  still uses distance/projected-error selection.
\item Shared representations are recorded as instance transforms and
  compression estimates; TSLO v1 serialization still stores all leaf corners
  (no compact file format change).
\item Evolution progressive evaluation can stop candidates at medium stage
  when clearly dominated and structurally duplicated; full Pareto archive
  validation is always performed for archived candidates.  GPUs/LoD
  transition/uncertainty objectives require the registered measurement
  callback; no built-in GPU benchmarking callback is wired into evolution.
\item Generalisation objective is a held-out spatial-block/quadrant proxy, not
  cross-region transfer; cross-region zero-shot performance remains poor.
\item Octree certificate/uncertainty/feature refinement and multi-criteria
  flags are implemented in the Python builder and the C++ builder (basic
  criteria); C++ lacks the feature-point priority and gradient/curvature
  thresholds of the Python builder.  Shared instance transforms are Python-side.
\end{itemize}

\subsection*{Deferred / not implemented}
\begin{itemize}
\item Runtime C++ spatial LoD blending / crack-free GPU transitions and
  batched GPU LoD selection; feature-aware objective measurement inside GPU
  evolution; cross-region generalisation objective training; uncertainty
  measurement in evolution (requires a calibrated uncertainty head/ensemble);
  shared-component compact file format and runtime evaluation; C++ octree
  feature-aware priority parity; full benchmark pipeline rerun with all new
  features (only controlled short-budget trials and targeted benchmarks were
  rerun due to compute budget; original full-budget artefacts are preserved).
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
    srm = (bb.get("symbolic_ray_march", {}).get("best_json") or {}).get("ray_march", {})
    if rm:
        A(r"""
\begin{table}[htbp]\centering\small
\begin{tabularx}{\linewidth}{@{}L{5.0cm}Y@{}}
\toprule
Ray-marching measurement & Value \\
\midrule
Neural baseline (32 vertical rays, max 1200 steps) & hits """ + str(rm.get("hits")) + r""" / """ + str(rm.get("rays")) + r""", median """ + fnum(rm.get("median_ms_per_ray"), 3) + r""" ms/ray, P95 """ + fnum(rm.get("p95_ms_per_ray"), 3) + r""" ms/ray (validated bound too loose within budget) \\
Symbolic fallback (32 rays) & hits """ + str(srm.get("hits", "--")) + r""" / """ + str(srm.get("rays", "--")) + r""", median """ + fnum(srm.get("median_ms_per_ray"), 3) + r""" ms/ray, P95 """ + fnum(srm.get("p95_ms_per_ray"), 3) + r""" ms/ray \\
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
\item Simulated cave topology failure detection: """ + str(cave.get("failure_detected", "--")) + r""" (compressed candidate has lower MAE but many components/tunnels and a closed thin passage).
\item LoD ladder (""" + str(len(lod.get("levels", []))) + r""" levels, """ + fnum(lod.get("seconds"), 1) + r""" s) remains weak/non-monotonic and is reported as a limitation, not hidden.
\end{itemize}
""")
    # deliverables mapping
    A(r"""
\section{Deliverables map and limitations}
\begin{itemize}
\item Initial audit: \fpath{docs/neural_sdf_deep_audit.tex} / \fpath{.pdf}.
\item Final report: this file (\fpath{docs/neural_sdf_audit_implementation_report.tex} / \fpath{.pdf}).
\item Source changes: Stages A--F across \fpath{python/terrain_learning/},
  \fpath{src/}, \fpath{tests/}, \fpath{scripts/}, \fpath{Makefile} and \fpath{README.md}.
\item Reproducible benchmarks: \fpath{scripts/benchmark_suite.py},
  \fpath{scripts/run_audit_comparison.py}.
\item Updated TSLM documentation: README format section and Stage F above.
\item Test logs/summary: \fpath{results/test_summary.json}, \fpath{results/test_logs/}.
\end{itemize}

\paragraph{Known limitations and future work.}
The short-budget controlled trials are not a substitute for a full-budget
retraining sweep; the original baseline artefacts remain the full-budget
reference.  The neural analytic Lipschitz bound is too loose for practical
conservative ray marching; tighter validated bounds or certified Lipschitz
architectures are needed.  Spatial transition blending is validated in Python
only and needs a C++/GPU runtime implementation with stress tests.  Shared
component instances and hierarchical spatial genomes are recorded/evolved and
verified in Python, but the C++ runtime does not yet consume shared-component
or spatial-LoD structures.  Generalisation to unseen regions remains poor for
unconditional coordinate fields, and the evolution generalisation objective
currently measures held-out spatial quadrants only.  GPU cost, LoD transition
error and uncertainty objectives require user-supplied measurement callbacks.
Full C++ octree parity for feature-priority sampling, compact TSLM blocks for
shared components, and a full benchmark rerun with the new features are
recommended next steps.

\end{document}
""")
    out_path = ROOT / "docs/neural_sdf_audit_implementation_report.tex"
    out_path.write_text("".join(out), encoding="utf-8")
    print("wrote", out_path, out_path.stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
