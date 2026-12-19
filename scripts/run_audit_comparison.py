#!/usr/bin/env python3
"""Controlled before/after evaluation for the audit implementation stages.

Runs:
  * Recorded original benchmark baseline summary (full 1400-step run).
  * Controlled short-budget neural baseline trials on the same real Madeira
    region/held-out block (steps/eval_every explicitly reduced for compute
    budget and recorded in config):
      - old semantics (unit Eikonal on all targets)
      - Stage A field-aware Eikonal (auto; unit on exact only)
      - Stage A enhanced (auto + surface band + adaptive weighting)
  * Stage D deduplication scaling microbenchmark (bucketed vs naive linear
    representative scan) and compression report.
  * Stage E transition continuity / spatial policy metrics on recorded models.
  * Selected before/after artifact summaries from results/benchmark_full.
Writes results/audit_compare/audit_comparison.json and .md.
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from terrain_learning.config import read_json, write_json  # noqa: E402
from terrain_learning.evaluation.experiments import run_baseline_experiment  # noqa: E402
from terrain_learning.lod.hierarchy import (  # noqa: E402
    compute_spatial_importance, spatial_lod_policy_summary, transition_continuity_checks,
)
from terrain_learning.lod.octree import NeuralOctree, OctreeNode  # noqa: E402
from terrain_learning.datasets.groundtruth import SampleSet  # noqa: E402
from terrain_learning.export.tslm import read_tslm_raw  # noqa: E402


def summarize_metrics(m: dict[str, Any]) -> dict[str, Any]:
    ev = m.get("evaluation", {})
    hv = ev.get("heightfield_val_block", {})
    hr = ev.get("heightfield_region", {})
    sv = ev.get("samples_val", {})
    topo = ev.get("topology", {})
    feats = ev.get("features", {})
    return {
        "steps": m.get("config", {}).get("training", {}).get("steps"),
        "train_seconds": m.get("train_seconds"),
        "val_weighted_mae_m": sv.get("weighted_mae_m"),
        "val_rmse_m": sv.get("rmse_m"),
        "val_surface_mae_m": sv.get("surface_mae_m"),
        "val_normal_angle_deg": sv.get("normal_angle_mean_deg"),
        "val_eikonal_residual": sv.get("eikonal_residual_mean"),
        "heldout_height_mae_m": hv.get("height_mae_m"),
        "heldout_height_rmse_m": hv.get("height_rmse_m"),
        "region_height_mae_m": hr.get("height_mae_m"),
        "topology_violations": topo.get("violations", topo.get("total_violations")),
        "critical_feature_preservation": feats.get("critical_feature_preservation"),
        "loss_eikonal_mode": m.get("config", {}).get("loss", {}).get("eikonal_mode"),
        "loss_config": m.get("config", {}).get("loss"),
        "history_tail": m.get("history", [])[-3:] if isinstance(m.get("history"), list) else [],
    }


def controlled_baseline_trials(out_dir: Path, steps: int = 150) -> dict[str, Any]:
    base_cfg = read_json(ROOT / "configs" / "baseline_neural.json")
    variants = {
        "original_unit": {"eikonal_mode": "unit", "lambda_eikonal": 0.1},
        "field_aware_auto": {"eikonal_mode": "auto", "lambda_eikonal": 0.1, "lambda_eikonal_approx": 0.0},
        "field_aware_surface_adaptive": {"eikonal_mode": "auto", "lambda_eikonal": 0.1,
                                          "lambda_eikonal_approx": 0.0,
                                          "eikonal_surface_band_m": 50.0,
                                          "eikonal_adaptive_weight": 1.0},
        "calibrated_approx_gamma1": {"eikonal_mode": "calibrated", "lambda_eikonal": 0.1,
                                      "lambda_eikonal_approx": 1.0,
                                      "eikonal_approx_target_gamma": 1.0},
    }
    results: dict[str, Any] = {}
    for name, overrides in variants.items():
        cfg = copy.deepcopy(base_cfg)
        cfg["name"] = f"audit_compare_{name}"
        cfg["loss"] = {**cfg.get("loss", {}), **overrides}
        cfg["training"]["steps"] = int(steps)
        cfg["training"]["eval_every"] = max(25, int(steps) // 2)
        cfg["include_chamfer"] = False
        cfg["cross_region"] = False
        cfg["feature_columns"] = 400
        cfg["eval_columns"] = 600
        rd = out_dir / name
        rd.mkdir(parents=True, exist_ok=True)
        write_json(rd / "config_variant.json", cfg)
        print(f"[compare] running controlled trial {name} (steps={steps})", flush=True)
        t0 = time.perf_counter()
        try:
            m = run_baseline_experiment(cfg, run_dir=rd)
            results[name] = {"ok": True, "seconds": time.perf_counter() - t0, **summarize_metrics(m)}
            # keep key history points compactly
            results[name]["history"] = m.get("history", [])
        except Exception as exc:
            results[name] = {"ok": False, "error": repr(exc), "seconds": time.perf_counter() - t0}
    return results


def dedup_scaling_benchmark() -> dict[str, Any]:
    """Bucketed dedup vs naive linear representative scan on unique leaves."""
    def build_unique(n: int) -> NeuralOctree:
        rng = np.random.default_rng(0)
        t = NeuralOctree()
        root = OctreeNode(mn=np.zeros(3), size=10.0, corners=np.zeros(8), children=[-1] * 8)
        t.nodes = [root]
        for i in range(n):
            c = np.array([rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8)])
            r = rng.uniform(0.05, 0.2)
            def field(p, c=c, r=r):
                p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
                return np.linalg.norm(p - c, axis=1) - r
            mn = np.array([float(i * 11 % 97), float(i // 97), 0.0])
            pts = np.array([[mn[0] + ((k >> 2) & 1), mn[1] + ((k >> 1) & 1), mn[2] + (k & 1)] for k in range(8)], dtype=np.float64)
            leaf = OctreeNode(mn=mn, size=1.0, corners=field(pts), parent=0)
            t.nodes.append(leaf)
            if i < 8:
                root.children[i] = i + 1
        # each leaf needs its own local field; store callable on tree-like dict
        return t

    def run_case(n: int) -> dict[str, Any]:
        rng = np.random.default_rng(0)
        leaves = []
        centers = []
        for i in range(n):
            c = rng.uniform(0.2, 0.8, 3); r = rng.uniform(0.05, 0.2)
            centers.append((c, r))
        def field_at(idx, p):
            c, r = centers[idx]
            p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
            return np.linalg.norm(p - c, axis=1) - r
        # Build a global piecewise field selecting by leaf index encoded in x
        def field(p):
            p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
            out = np.zeros(p.shape[0])
            idx = np.clip(np.floor(p[:, 0]).astype(int), 0, n - 1)
            for i in range(n):
                m = idx == i
                if m.any():
                    out[m] = field_at(i, p[m])
            return out
        t = NeuralOctree()
        root = OctreeNode(mn=np.zeros(3), size=10.0, corners=np.zeros(8), children=[-1] * 8)
        t.nodes = [root]
        for i in range(n):
            mn = np.array([float(i), float(i), 0.0])
            pts = mn[None, :] + np.array([[((k >> 2) & 1), ((k >> 1) & 1), (k & 1)] for k in range(8)], dtype=np.float64)
            leaf = OctreeNode(mn=mn, size=1.0, corners=field_at(i, pts), parent=0)
            t.nodes.append(leaf)
            if i < 8:
                root.children[i] = i + 1
        t0 = time.perf_counter()
        st_b = t.deduplicate(field, descriptor_mode="corner")
        t_bucketed = time.perf_counter() - t0
        # naive linear scan using the same canonical descriptors/verification
        t2 = NeuralOctree()
        t2.nodes = [OctreeNode(mn=nd.mn.copy(), size=nd.size, corners=nd.corners.copy(), parent=nd.parent)
                    for nd in t.nodes]
        t3 = time.perf_counter()
        candidates = merged = lookups = 0
        reps = []
        for i, nd in enumerate(t2.nodes):
            if not nd.is_leaf():
                continue
            candidates += 1
            desc = t2._canonical_descriptor(nd, field)
            found = -1
            for r in reps:
                lookups += 1
                if np.allclose(r["corners"], nd.corners, atol=1e-4, rtol=0.0):
                    if np.max(np.abs(desc["vals"] - r["sig"])) <= 1e-3 and desc["topo"] == r["topo"]:
                        found = r["ref"]; merged += 1; break
            if found < 0:
                reps.append({"ref": len(reps), "corners": nd.corners.copy(), "sig": desc["vals"], "topo": desc["topo"]})
        t_naive = time.perf_counter() - t3
        return {
            "leaves": n,
            "bucketed_seconds": t_bucketed,
            "naive_seconds": t_naive,
            "speedup_bucketed_over_naive": t_naive / max(t_bucketed, 1e-12),
            "bucketed_stats": st_b,
            "naive_comparisons": lookups,
            "merged": merged,
            "bucketed_lookup_comparisons": st_b.get("bucket_lookups", 0),
        }

    return {"unique_geometry": {"n=80": run_case(80), "n=160": run_case(160)},
            "note": "Unique random leaf spheres force representative count to grow to N; naive linear scan compares every leaf against all previous representatives (O(N^2)) while bucket lookup only probes matching corner buckets."}


def recorded_before_summary() -> dict[str, Any]:
    rd = ROOT / "results/benchmark_full"
    out: dict[str, Any] = {}
    b = read_json(rd / "baseline/metrics.json")
    out["recorded_baseline_full"] = summarize_metrics(b)
    out["recorded_baseline_full"]["lipschitz_analytic_bound"] = b.get("lipschitz_analytic_bound")
    out["recorded_baseline_full"]["num_parameters"] = b.get("num_parameters")
    for name, path in [("recorded_grammar", rd / "grammar/metrics.json"),
                       ("recorded_hybrid", rd / "hybrid/metrics.json")]:
        if path.exists():
            m = read_json(path)
            out[name] = m
    if (rd / "cave/metrics.json").exists():
        c = read_json(rd / "cave/metrics.json")
        out["recorded_cave"] = {"reference_topology": c.get("reference_topology"),
                                "variants": {k: {"sample_mae_m": v.get("sample_mae_m"),
                                                 "topology": v.get("topology"),
                                                 "thin_passage_open_fraction_model": v.get("thin_passage_open_fraction_model")}
                                             for k, v in c.get("variants", {}).items()},
                                "failure_detected": c.get("failure_detected")}
    if (rd / "lod/lod_report.json").exists():
        l = read_json(rd / "lod/lod_report.json")
        out["recorded_lod"] = {"seconds": l.get("seconds"),
                               "levels": [{"level": e["level"], "name": e["name"], "params": e["parameter_count"],
                                           "bytes": e["serialized_bytes"], "height_rmse_m": e["height_rmse_m"],
                                           "topology_violations": e["topology_violations"],
                                           "critical_feature_preservation": e.get("critical_feature_preservation")}
                                          for e in l.get("levels", [])]}
    if (rd / "library/discovery_report.json").exists():
        d = read_json(rd / "library/discovery_report.json")
        out["recorded_discovery"] = {"accepted": len(d.get("accepted", [])), "nodes_before": d.get("nodes_before"),
                                     "nodes_after": d.get("nodes_after"), "parameters_before": d.get("parameters_before"),
                                     "parameters_after": d.get("parameters_after")}
    if (rd / "evolution/summary.json").exists():
        e = read_json(rd / "evolution/summary.json")
        out["recorded_evolution"] = {"archive_size": e.get("archive_size"),
                                     "champions": {k: v.get("val_mae_m") for k, v in e.get("champions", {}).items()},
                                     "generations_completed": e.get("generations_completed")}
    if (rd / "unified_comparison.json").exists():
        u = read_json(rd / "unified_comparison.json")
        out["recorded_unified"] = {"candidate_count": len(u.get("candidates", []))}
    return out


def stage_e_metrics() -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        pol = compute_spatial_importance("madeira_central", grid_size=4)
        out["spatial_lod_policy"] = spatial_lod_policy_summary(pol, [0, 1, 2, 3, 4])
        out["spatial_lod_components"] = pol.get("components_used")
    except Exception as exc:
        out["spatial_lod_error"] = repr(exc)
    # transition checks between recorded LoD levels if available
    lod_dir = ROOT / "results/benchmark_full/lod"
    p0, p1 = lod_dir / "lod_0_full.tslm", lod_dir / "lod_1_high.tslm"
    if p0.exists() and p1.exists():
        try:
            from terrain_learning.export.tslm import read_tslm_raw
            from terrain_learning.config import ProjectPaths

            class TslmModel:
                def __init__(self, path):
                    self.manifest, self.blocks = read_tslm_raw(path, verify=True)
                    self.bounds_min = np.asarray(self.manifest["bounds_min"], dtype=np.float64)
                    self.bounds_max = np.asarray(self.manifest["bounds_max"], dtype=np.float64)

                def eval_numpy(self, p):
                    from terrain_learning.export.tslm import eval_tslm
                    return eval_tslm(self.manifest, p, self.blocks)

            val_path = ProjectPaths().cache_dir / "samples" / "madeira_central_val_2550-2550-3450-3450.npz"
            val = SampleSet.load(val_path)
            val.metadata.setdefault("domain_min", (-300.0, 100.0, -300.0))
            val.metadata.setdefault("domain_max", (6300.0, 2300.0, 6300.0))
            m0, m1 = TslmModel(p0), TslmModel(p1)
            out["lod_transition_L0_vs_L1"] = transition_continuity_checks(
                m1, m0, val, n_points=300, seed=4, topology_dims=(12, 6, 12))
        except Exception as exc:
            out["lod_transition_error"] = repr(exc)
    return out


def main() -> int:
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    out_dir = ROOT / "results/audit_compare"
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"steps_budget": steps, "recorded": recorded_before_summary()}
    report["controlled_baseline_trials"] = controlled_baseline_trials(out_dir, steps)
    print("[compare] dedup scaling benchmark", flush=True)
    report["dedup_scaling"] = dedup_scaling_benchmark()
    print("[compare] stage E transition / spatial policy metrics", flush=True)
    report["stage_e"] = stage_e_metrics()
    if (ROOT / "results/test_summary.json").exists():
        report["tests"] = read_json(ROOT / "results/test_summary.json")
    write_json(out_dir / "audit_comparison.json", report)
    # markdown
    lines = ["# Audit comparison (before/after)", "", f"Controlled baseline trial steps budget: {steps}", ""]
    lines += ["## Controlled neural baseline trials (same region/seed/held-out block)", "",
              "| variant | steps | train s | val wMAE (m) | val RMSE (m) | surface MAE (m) | normal deg | Eikonal res | held-out height MAE (m) | topo viol |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in report["controlled_baseline_trials"].items():
        if not r.get("ok"):
            lines.append(f"| {name} | - | - | failed: {r.get('error','')[:60]} | | | | | | |")
            continue
        lines.append(f"| {name} | {r.get('steps')} | {r.get('train_seconds',0):.1f} | {r.get('val_weighted_mae_m',0):.2f} | "
                     f"{r.get('val_rmse_m',0):.2f} | {r.get('val_surface_mae_m', float('nan')):.2f} | "
                     f"{r.get('val_normal_angle_deg', float('nan')):.1f} | {r.get('val_eikonal_residual', float('nan')):.4f} | "
                     f"{r.get('heldout_height_mae_m', float('nan')):.2f} | {r.get('topology_violations')} |")
    rb = report["recorded"].get("recorded_baseline_full", {})
    lines += ["", f"Recorded original full-budget baseline ({rb.get('steps')} steps, {rb.get('train_seconds',0):.1f} s): "
                  f"val wMAE {rb.get('val_weighted_mae_m',0):.2f} m, held-out height MAE {rb.get('heldout_height_mae_m',0):.2f} m, "
                  f"normal {rb.get('val_normal_angle_deg', float('nan')):.1f} deg, topology violations {rb.get('topology_violations')}.", ""]
    lines += ["## Deduplication scaling", "", "| leaves | bucketed s | naive linear s | speedup | naive comparisons | bucketed lookups |",
              "|---:|---:|---:|---:|---:|---:|"]
    for k, v in report["dedup_scaling"]["unique_geometry"].items():
        lines.append(f"| {v['leaves']} | {v['bucketed_seconds']:.4f} | {v['naive_seconds']:.4f} | "
                     f"{v['speedup_bucketed_over_naive']:.2f}x | {v['naive_comparisons']} | {v['bucketed_lookup_comparisons']} |")
    lines += ["", report["dedup_scaling"]["note"], ""]
    se = report.get("stage_e", {})
    if "spatial_lod_policy" in se:
        lines += ["## Stage E spatial LoD policy (madeira_central 4x4)", "",
                  f"components: {se.get('spatial_lod_components')}, level counts: {se['spatial_lod_policy'].get('level_counts')}", ""]
    if "lod_transition_L0_vs_L1" in se:
        t = se["lod_transition_L0_vs_L1"]
        lines += ["## Stage E transition checks (recorded LoD L1 vs L0)", "",
                  f"- field diff mean {t.get('near_surface_field_diff_mean_m', float('nan')):.2f} m, "
                  f"column height diff mean {t.get('column_height_diff_mean_m', float('nan')):.2f} m",
                  f"- sign agreement {t.get('near_surface_sign_agreement', float('nan')):.3f}, "
                  f"normal diff mean {t.get('normal_difference_mean_deg', float('nan')):.1f} deg, "
                  f"holes frac {t.get('hole_fraction', float('nan')):.3f}, topology {t.get('topology',{}).get('violations')} violations", ""]
    if "tests" in report:
        t = report["tests"]
        lines += ["## Tests", "", f"C++ checks {t.get('cpp_checks')} (failures {t.get('cpp_failures')}, skips {t.get('cpp_skips')}), "
                                   f"Python tests {t.get('python_tests')} (failures {t.get('python_failures')})", ""]
    (out_dir / "audit_comparison.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out_dir / 'audit_comparison.json'} and audit_comparison.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
