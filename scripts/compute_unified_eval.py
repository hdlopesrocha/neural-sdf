#!/usr/bin/env python3
"""Unified evaluation of every recorded terrain candidate on one common protocol.

Re-evaluates every exported model family (neural baseline, symbolic grammar,
hybrid, evolution archive, LoD ladder, active-learning arms and the neural
octree lattice) on:
  * the same held-out 900 m x 900 m block columns (surface extraction),
  * the same cached held-out validation samples (weighted sample MAE, normals,
    Eikonal residual),
  * the whole madeira_central region columns (in-region surface error),
  * the same 12x6x12 voxel topology grid vs the reference heightfield solid,
  * the same native CPU inference benchmark (bin/tsl-run bench, 2048 points).

Output: results/benchmark_full/unified_comparison.json
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from terrain_learning.config import ProjectPaths, read_json, write_json  # noqa: E402
from terrain_learning.datasets.groundtruth import SampleSet, domain_box_for_heightfield  # noqa: E402
from terrain_learning.datasets.prepare import load_region  # noqa: E402
from terrain_learning.datasets.splits import get_region  # noqa: E402
from terrain_learning.evaluation.data import DEFAULT_VAL_BOX  # noqa: E402
from terrain_learning.export.tslm import eval_tslm, read_tslm_raw  # noqa: E402
from terrain_learning.grammar.graph import SdfGraph  # noqa: E402
from terrain_learning.lod.octree import NeuralOctree  # noqa: E402
from terrain_learning.logging_util import get_logger  # noqa: E402
from terrain_learning.topology.metrics import topology_of_field  # noqa: E402
from terrain_learning.training.metrics import evaluate_heightfield_field, evaluate_samples  # noqa: E402

log = get_logger("unified_eval")

REGION = "madeira_central"
VAL_BOX = tuple(DEFAULT_VAL_BOX)
TOPO_DIMS = (12, 6, 12)
N_COLUMNS = 450


class TslmEvalModel:
    """Wrap a validated TSLM file as an eval_numpy model for the metrics code."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.manifest, self.blocks = read_tslm_raw(self.path, verify=True)
        self.kind = self.manifest.get("kind")
        self.size_bytes = self.path.stat().st_size

    def eval_numpy(self, p: np.ndarray) -> np.ndarray:
        return eval_tslm(self.manifest, p, self.blocks)


class OctreeEvalModel:
    """Piecewise-trilinear field of a .tslo neural octree (leaf corners)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        tree = NeuralOctree.load(self.path)
        self.corners = np.stack([n.corners for n in tree.nodes if n.is_leaf()])
        leaves = [n for n in tree.nodes if n.is_leaf()]
        self.mn = np.stack([n.mn for n in leaves])
        self.size = np.array([n.size for n in leaves], dtype=np.float64)
        self.size_bytes = self.path.stat().st_size

    def eval_numpy(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
        out = np.empty(p.shape[0], dtype=np.float64)
        eps = 1e-7
        for s in range(0, p.shape[0], 2048):
            q = p[s:s + 2048]
            rel = (q[:, None, :] - self.mn[None, :, :]) / self.size[None, :, None]
            inside_all = np.all((rel >= -1e-9) & (rel <= 1.0 + 1e-9), axis=2)
            any_inside = inside_all.any(axis=1)
            idx = np.argmax(inside_all, axis=1)
            rows = np.arange(q.shape[0])
            loc = np.clip(rel[rows, idx], 0.0, 1.0)
            c = self.corners[idx]  # (n, 8), index = x*4 + y*2 + z
            lx, ly, lz = loc[:, 0], loc[:, 1], loc[:, 2]
            c000 = c[:, 0]; c001 = c[:, 1]; c010 = c[:, 2]; c011 = c[:, 3]
            c100 = c[:, 4]; c101 = c[:, 5]; c110 = c[:, 6]; c111 = c[:, 7]
            x00 = c000 * (1 - lx) + c100 * lx
            x10 = c010 * (1 - lx) + c110 * lx
            x01 = c001 * (1 - lx) + c101 * lx
            x11 = c011 * (1 - lx) + c111 * lx
            y0 = x00 * (1 - ly) + x10 * ly
            y1 = x01 * (1 - ly) + x11 * ly
            val = y0 * (1 - lz) + y1 * lz
            out[s:s + 2048] = np.where(any_inside, val, np.nan)
        return out


def param_counts(manifest: dict) -> dict:
    neural = 0
    if manifest.get("kind") in ("neural_mlp", "hybrid") and manifest.get("neural"):
        n = manifest["neural"]
        for layer in n["mlp"]["layers"]:
            neural += int(layer["in"]) * int(layer["out"]) + int(layer["out"])
        if "hash" in n:
            neural += int(n["hash"]["table_size"]) * int(n["hash"]["features_per_level"])
    graph = 0
    if manifest.get("kind") in ("symbolic_graph", "hybrid") and manifest.get("graph"):
        graph = int(SdfGraph.from_dict(manifest["graph"]).complexity()["parameters"])
    return {"neural_parameters": neural, "graph_parameters": graph, "parameter_count": neural + graph}


def native_bench_cpu_us(path: Path, points: int = 2048, repeats: int = 3) -> float | None:
    tool = ROOT / "bin" / "tsl-run"
    if not tool.exists():
        return None
    try:
        r = subprocess.run([str(tool), "bench", str(path), "--points", str(points), "--repeats", str(repeats)],
                           capture_output=True, text=True, timeout=120, check=True)
        j = json.loads(r.stdout)
        return float(j["cpu_us_per_point"])
    except Exception as exc:  # pragma: no cover
        log.warning("native bench failed for %s: %s", path, exc)
        return None


def build_candidates(rd: Path) -> list[dict]:
    cands: list[dict] = []
    base = read_json(rd / "baseline" / "metrics.json")
    cands.append({"id": "neural_baseline", "family": "Neural baseline", "variant": "Fourier MLP (64x3, L=6)",
                  "model_path": rd / "baseline" / "model.tslm", "kind": "tslm",
                  "training_note": f"{base['config']['training']['steps']} steps, 31k samples, batch 2048",
                  "recorded": {"seconds": base.get("train_seconds")}})
    gram = read_json(rd / "grammar" / "metrics.json")
    cands.append({"id": "symbolic_graph", "family": "Symbolic grammar", "variant": "13-node fitted SDF graph",
                  "model_path": rd / "grammar" / "symbolic.tslm", "kind": "tslm",
                  "training_note": f"{gram['fit']['steps']} Adam fit steps", "recorded": {"seconds": gram["fit"]["seconds"]}})
    hyb = read_json(rd / "hybrid" / "metrics.json")
    cands.append({"id": "hybrid", "family": "Hybrid", "variant": f"graph + bounded residual (A={hyb.get('residual_amplitude_m')} m)",
                  "model_path": rd / "hybrid" / "hybrid.tslm", "kind": "tslm",
                  "training_note": f"{hyb['train_result']['steps_run']} residual steps, batch 1024",
                  "recorded": {"seconds": hyb.get("train_seconds")}})
    evo_path = rd / "evolution" / "summary.json"
    if evo_path.exists():
        evo = read_json(evo_path)
        champs = {}
        for cname, c in evo.get("champions", {}).items():
            champs.setdefault(c["id"], []).append(cname)
        for e in evo.get("archive", {}).get("entries", []):
            m = e["metrics"]
            kind = (e.get("genome") or {}).get("kind", "")
            cands.append({
                "id": f"evo_{e['id']}", "family": "Evolution (Pareto archive)", "variant": f"{e['id']} ({kind}; gen {e['generation']})",
                "model_path": Path(m["model_path"]), "kind": "tslm",
                "training_note": f"{m.get('gradient_steps')} gradient steps, graph fit {m.get('graph_fit_steps', '')}".strip(),
                "recorded": {"seconds": m.get("training_seconds"), "val_mae_m": m.get("val_mae_m"),
                             "champions": champs.get(e["id"], [])},
            })
    lod_path = rd / "lod" / "lod_report.json"
    if lod_path.exists():
        lod = read_json(lod_path)
        for e in lod["levels"]:
            cands.append({"id": f"lod{e['level']}_{e['name']}", "family": "LoD ladder",
                          "variant": f"L{e['level']} {e['name']}" + (" (teacher)" if e["level"] == 0 else " student"),
                          "model_path": rd / "lod" / e["file"], "kind": "tslm",
                          "training_note": "teacher (same weights as baseline)" if e["level"] == 0 else "distilled student (teacher + real data)",
                          "recorded": {"seconds": None}})
    act_dir = rd / "active"
    if (act_dir / "active_uniform_model.tslm").exists():
        for name, label in [("active_uniform_model.tslm", "uniform sampler"), ("active_adaptive_model.tslm", "adaptive sampler (error+uncertainty+coverage floor)")]:
            cands.append({"id": name.replace("_model.tslm", ""), "family": "Active learning", "variant": label,
                          "model_path": act_dir / name, "kind": "tslm",
                          "training_note": "480 steps, batch 1024, 8.7k samples", "recorded": {"seconds": None}})
    oct_path = rd / "lod" / "octree_lod_0.tslo"
    if oct_path.exists():
        cands.append({"id": "neural_octree_l0", "family": "NeuralOctree (lattice)", "variant": "adaptive 8-corner lattice, 497 nodes, depth 3",
                      "model_path": oct_path, "kind": "octree", "training_note": "built from LoD0 field (piecewise-trilinear leaves)",
                      "recorded": {"seconds": None}})
    return cands


def main() -> int:
    rd = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "benchmark_full"
    out_path = rd / "unified_comparison.json"
    hf = load_region(REGION)
    dmin, dmax = domain_box_for_heightfield(hf)
    region = get_region(REGION)
    val_samples_path = ProjectPaths().cache_dir / "samples" / "madeira_central_val_2550-2550-3450-3450.npz"
    if not val_samples_path.exists():
        raise FileNotFoundError(f"validation sample cache missing: {val_samples_path}")
    val = SampleSet.load(val_samples_path)
    val.metadata.setdefault("domain_min", list(map(float, dmin)))
    val.metadata.setdefault("domain_max", list(map(float, dmax)))
    # reference topology of the heightfield solid on the shared grid
    ref_topo = topology_of_field(lambda p: p[:, 1] - hf.sample(p[:, 0], p[:, 2]), dmin, dmax, TOPO_DIMS)
    ref_topo = {k: ref_topo[k] for k in ("components", "cavities", "euler_characteristic", "tunnels", "solid_voxels")}
    log.info("reference topology: %s", ref_topo)

    rows: list[dict] = []
    cands = build_candidates(rd)
    for cand in cands:
        t0 = time.perf_counter()
        path = Path(cand["model_path"])
        if not path.exists():
            log.warning("missing model %s; skipping", path)
            continue
        if cand["kind"] == "octree":
            model = OctreeEvalModel(path)
            manifest = None
            pc = {"neural_parameters": 0, "graph_parameters": 0, "parameter_count": 0}
            params_note = "497 octree nodes x 8 corners"
            kind = "neural_octree"
        else:
            model = TslmEvalModel(path)
            manifest = model.manifest
            pc = param_counts(manifest)
            params_note = ""
            kind = manifest.get("kind", "")
        # held-out block height metrics
        hm_val = evaluate_heightfield_field(model, hf, dmin, dmax, n_columns=N_COLUMNS, seed=3,
                                            max_surface_cloud=4000, box_local=VAL_BOX, include_chamfer=True)
        # whole-region height metrics (no chamfer for speed)
        hm_reg = evaluate_heightfield_field(model, hf, dmin, dmax, n_columns=N_COLUMNS, seed=4,
                                            max_surface_cloud=4000, box_local=None, include_chamfer=False)
        # held-out sample metrics (common cached validation samples)
        sm = evaluate_samples(model, val, max_points=1500, seed=9, eps_m=0.01)
        # topology
        topo = topology_of_field(lambda p: model.eval_numpy(p), dmin, dmax, TOPO_DIMS)
        topo_viol = (abs(topo["components"] - ref_topo["components"]) + abs(topo["cavities"] - ref_topo["cavities"]) +
                     abs(topo["tunnels"] - ref_topo["tunnels"]) + abs(topo["euler_characteristic"] - ref_topo["euler_characteristic"]))
        # inference cost
        if cand["kind"] == "octree":
            probe = dmin + np.random.default_rng(77).random((512, 3)) * (dmax - dmin)
            model.eval_numpy(probe)
            tt = time.perf_counter()
            for _ in range(2):
                model.eval_numpy(probe)
            inf_us = (time.perf_counter() - tt) / 2.0 * 1e6 / probe.shape[0]
            inf_note = "python piecewise-trilinear (no native bench)"
        else:
            inf_us = native_bench_cpu_us(path)
            inf_note = "native C++ CPU (tsl-run bench, 2048 pts)"
        row = {
            "id": cand["id"], "family": cand["family"], "variant": cand["variant"], "kind": kind,
            "model_path": str(path), "model_file": path.name,
            "parameter_count": pc["parameter_count"], "neural_parameters": pc["neural_parameters"],
            "graph_parameters": pc["graph_parameters"], "params_note": params_note,
            "serialized_bytes": int(model.size_bytes), "serialized_kb": round(model.size_bytes / 1024.0, 2),
            "heldout_height_mae_m": hm_val.get("height_mae_m"), "heldout_height_rmse_m": hm_val.get("height_rmse_m"),
            "heldout_height_p95_m": hm_val.get("height_p95_abs_m"), "heldout_height_max_m": hm_val.get("height_max_abs_m"),
            "heldout_normal_angle_deg": hm_val.get("normal_angle_mean_deg"),
            "heldout_chamfer_m": hm_val.get("chamfer_m"),
            "heldout_volume_rel_diff": hm_val.get("volume_relative_difference"),
            "heldout_missing_columns": hm_val.get("columns_missing_crossing"),
            "region_height_mae_m": hm_reg.get("height_mae_m"), "region_height_rmse_m": hm_reg.get("height_rmse_m"),
            "region_normal_angle_deg": hm_reg.get("normal_angle_mean_deg"),
            "sample_weighted_mae_m": sm.get("weighted_mae_m"), "sample_mae_m": sm.get("mae_m"),
            "sample_surface_mae_m": sm.get("surface_mae_m"), "sample_normal_angle_deg": sm.get("normal_angle_mean_deg"),
            "sample_eikonal_residual": sm.get("eikonal_residual_mean"), "sample_grad_norm_mean": sm.get("grad_norm_mean"),
            "topology_violations": int(topo_viol), "topology": {k: topo[k] for k in ("components", "cavities", "euler_characteristic", "tunnels")},
            "topology_preserved": bool(topo_viol == 0),
            "inference_us_per_point": inf_us, "inference_note": inf_note,
            "training_note": cand.get("training_note", ""), "recorded": cand.get("recorded", {}),
            "evaluation_seconds": time.perf_counter() - t0,
        }
        if manifest is not None:
            row["lipschitz"] = {"type": (manifest.get("lipschitz") or {}).get("type"),
                                "value": (manifest.get("lipschitz") or {}).get("value"),
                                "guaranteed": (manifest.get("lipschitz") or {}).get("guaranteed")}
        rows.append(row)
        log.info("%-22s %-24s heldout MAE %.1f RMSE %.1f | region MAE %.1f | sample wMAE %.1f | KB %.1f | params %d | topo %d | inf %.2f us",
                 row["id"], row["family"][:24], row["heldout_height_mae_m"] or float("nan"),
                 row["heldout_height_rmse_m"] or float("nan"), row["region_height_mae_m"] or float("nan"),
                 row["sample_weighted_mae_m"] or float("nan"), row["serialized_kb"], row["parameter_count"],
                 row["topology_violations"], row["inference_us_per_point"] or float("nan"))
        # save incrementally
        write_json(out_path, {
            "protocol": {
                "region": REGION, "val_box_local": list(VAL_BOX), "topology_dims": list(TOPO_DIMS),
                "heldout_columns": N_COLUMNS, "heldout_samples": len(val),
                "description": (
                    "Every candidate TSLM/TSLO file is re-evaluated with the independent TSLM reference evaluator on the same "
                    "held-out-block columns (surface height extraction), the same cached held-out validation samples, the same "
                    "whole-region columns and the same 12x6x12 topology grid; CPU inference cost is measured with the native "
                    "tsl-run bench on 2048 points (octree: python evaluator). All heights in metres."),
                "reference_topology": ref_topo,
                "selection_reference_height_m": float(hf.data.max()),
            },
            "candidates": rows,
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
    log.info("unified comparison written: %s (%d candidates)", out_path, len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
