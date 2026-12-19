"""Active learning: adaptive sampling driven by reconstruction error,
uncertainty and a guaranteed spatial coverage floor, compared against uniform
sampling at an identical gradient-step budget."""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..autodiff.nn import Adam
from ..config import write_json
from ..datasets.groundtruth import SampleSet
from ..logging_util import get_logger
from ..models.neural_sdf import NeuralSdf, merge_neural_config
from .losses import LossConfig, compute_losses
from .metrics import eval_model, evaluate_samples
from .sampler import Sampler, coverage_floor_indices

log = get_logger("active")


def cell_uncertainty(points: np.ndarray, sampled_counts: dict[tuple[int, int], int],
                     cell_size: float = 300.0) -> np.ndarray:
    """Uncertainty proxy: inverse sample density of the spatial cell containing
    each candidate point (1 / (1 + count)), i.e. high in poorly explored areas."""
    cells = np.floor(points[:, [0, 2]] / cell_size).astype(np.int64)
    out = np.empty(points.shape[0], dtype=np.float64)
    for i in range(points.shape[0]):
        out[i] = 1.0 / (1.0 + sampled_counts.get((int(cells[i, 0]), int(cells[i, 1])), 0))
    return out


def run_active_arm(
    name: str, train: SampleSet, val: SampleSet, neural_cfg: dict[str, Any],
    bounds_min, bounds_max, *,
    total_steps: int = 600, rounds: int = 6, batch_size: int = 1024,
    lr: float = 0.008, loss_cfg: dict[str, Any] | None = None,
    adaptive: bool = True, coverage_cell_m: float = 300.0, coverage_min_per_cell: int = 1,
    seed: int = 0, eval_every_round: bool = True,
) -> dict[str, Any]:
    """Train one arm.  Both arms share the same initialisation seed, step
    budget, batch size and learning-rate schedule; only the sampling changes.

    Adaptive rounds:
      1. evaluate the current model on the candidate pool (training samples),
         compute error = |D(p) - target| and uncertainty = 1/(1+cell_count);
      2. update the sampler signals so batches mix error-driven and
         uncertainty-driven samples with a uniform/mixed floor;
      3. add a coverage-floor minibatch (at least coverage_min_per_cell
         candidates per occupied spatial cell) so large simple areas are never
         ignored.
    """
    rng = np.random.default_rng(seed)
    model = NeuralSdf(neural_cfg, bounds_min, bounds_max)
    lc = LossConfig.from_dict(loss_cfg or {"lambda_sdf": 1.0, "lambda_eikonal": 0.08, "lambda_normal": 0.08, "distance_scale": 100.0})
    opt = Adam(model.parameters(), lr=lr, weight_decay=1e-4, clip_norm=20.0)
    sampler = Sampler(train, strategy="mixed" if adaptive else "uniform", seed=seed + 1,
                      mixture={"uniform": 0.35, "surface": 0.20, "error": 0.25, "uncertainty": 0.15, "feature": 0.05})
    steps_per_round = total_steps // rounds
    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    step = 0
    sampled_counts: dict[tuple[int, int], int] = {}
    candidate_idx = np.arange(len(train))
    if candidate_idx.size > 5000:
        candidate_idx = np.sort(rng.choice(candidate_idx, size=5000, replace=False))
    cand_pts = train.points[candidate_idx]
    # track the cells sampled in the current round's batches
    for rnd in range(rounds):
        if adaptive:
            # signals from the current model
            pred_c = eval_model(model, cand_pts)
            err_c = np.abs(pred_c - train.targets[candidate_idx])
            unc_c = cell_uncertainty(cand_pts, sampled_counts, coverage_cell_m)
            error_full = np.zeros(len(train), dtype=np.float64)
            unc_full = np.zeros(len(train), dtype=np.float64)
            error_full[candidate_idx] = err_c
            unc_full[candidate_idx] = unc_c
            sampler.update_signals(error=error_full, uncertainty=unc_full)
            sampler.strategy = "mixed"
            sampler.mixture = {"uniform": 0.25, "surface": 0.15, "error": 0.35, "uncertainty": 0.20, "feature": 0.05}
        for local in range(steps_per_round):
            frac = step / max(total_steps - 1, 1)
            lr_now = lr * (0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * frac)))
            batch = sampler.draw(batch_size)
            if adaptive:
                # coverage floor: mix a small guaranteed-coverage minibatch each step
                floor_idx = coverage_floor_indices(train.points, coverage_cell_m, coverage_min_per_cell,
                                                   sampler.rng, max_cells=64)
                if floor_idx.size > 0:
                    take = min(64, floor_idx.size)
                    sel = floor_idx[sampler.rng.choice(floor_idx.size, size=take, replace=False)] if floor_idx.size > take else floor_idx
                    batch = _merge_batches(batch, sampler._batch(sel))
                for idx in batch.indices:
                    key = (int(train.points[idx, 0] // coverage_cell_m), int(train.points[idx, 2] // coverage_cell_m))
                    sampled_counts[key] = sampled_counts.get(key, 0) + 1
            bd = compute_losses(model, batch, lc, need_grad=True)
            bd.total.backward()
            opt.lr = float(lr_now)
            opt.step(lr_now)
            opt.zero_grad()
            step += 1
        if eval_every_round:
            vm = evaluate_samples(model, val, max_points=2500, seed=5)
            rec = {"round": rnd + 1, "step": step, "val_weighted_mae_m": float(vm.get("weighted_mae_m", vm["mae_m"])),
                   "val_surface_mae_m": float(vm.get("surface_mae_m", float("nan"))),
                   "val_mae_m": float(vm["mae_m"]), "val_rmse_m": float(vm["rmse_m"]),
                   "val_normal_angle_deg": float(vm.get("normal_angle_mean_deg", float("nan"))),
                   "seconds": time.perf_counter() - t0}
            history.append(rec)
            log.info("[%s] round %d step %d val_wmae=%.2f m surface=%.2f m", name, rnd + 1, step,
                     rec["val_weighted_mae_m"], rec["val_surface_mae_m"])
    return {"name": name, "adaptive": bool(adaptive), "history": history,
            "seconds": time.perf_counter() - t0, "steps": step, "model": model}


def _merge_batches(a, b):
    from .sampler import Batch
    fc_a = getattr(a, "field_class", None)
    fc_b = getattr(b, "field_class", None)
    fc = None
    if fc_a is not None and fc_b is not None:
        fc = np.concatenate([np.asarray(fc_a, dtype=str), np.asarray(fc_b, dtype=str)], axis=0)
    return Batch(
        np.concatenate([a.points, b.points], axis=0), np.concatenate([a.targets, b.targets]),
        np.concatenate([a.weights, b.weights]), np.concatenate([a.eikonal_weight, b.eikonal_weight]),
        np.concatenate([a.normal_weight, b.normal_weight]), np.concatenate([a.normals, b.normals], axis=0),
        np.concatenate([a.indices, b.indices]), field_class=fc,
    )


def compare_uniform_vs_adaptive(train: SampleSet, val: SampleSet, config: dict[str, Any] | None = None,
                                run_dir: str | Path | None = None) -> dict[str, Any]:
    cfg = {
        "total_steps": 600, "rounds": 6, "batch_size": 1024, "lr": 0.008, "seed": 0,
        "coverage_cell_m": 300.0, "coverage_min_per_cell": 1,
        "neural": {"encoding": "fourier",
                   "fourier": {"num_frequencies": 5, "include_input": True, "sigma": 1.0, "axis_aligned": False, "seed": 0},
                   "mlp": {"width": 48, "depth_hidden": 3, "activation": "silu", "final_scale": 1.0}, "seed": 4},
    }
    cfg.update(config or {})
    dmin = np.asarray(train.metadata["domain_min"], dtype=np.float64)
    dmax = np.asarray(train.metadata["domain_max"], dtype=np.float64)
    t0 = time.perf_counter()
    uniform = run_active_arm("uniform", train, val, cfg["neural"], dmin, dmax,
                             total_steps=cfg["total_steps"], rounds=cfg["rounds"], batch_size=cfg["batch_size"],
                             lr=cfg["lr"], adaptive=False, seed=cfg["seed"])
    adaptive = run_active_arm("adaptive", train, val, cfg["neural"], dmin, dmax,
                              total_steps=cfg["total_steps"], rounds=cfg["rounds"], batch_size=cfg["batch_size"],
                              lr=cfg["lr"], adaptive=True, coverage_cell_m=cfg["coverage_cell_m"],
                              coverage_min_per_cell=cfg["coverage_min_per_cell"], seed=cfg["seed"])
    uh = uniform["history"]; ah = adaptive["history"]
    result = {
        "config": cfg,
        "uniform": {"history": uh, "final_val_weighted_mae_m": uh[-1]["val_weighted_mae_m"],
                    "best_val_weighted_mae_m": min(r["val_weighted_mae_m"] for r in uh),
                    "final_surface_mae_m": uh[-1]["val_surface_mae_m"], "seconds": uniform["seconds"]},
        "adaptive": {"history": ah, "final_val_weighted_mae_m": ah[-1]["val_weighted_mae_m"],
                     "best_val_weighted_mae_m": min(r["val_weighted_mae_m"] for r in ah),
                     "final_surface_mae_m": ah[-1]["val_surface_mae_m"], "seconds": adaptive["seconds"]},
        "auc_uniform": float(np.trapezoid([r["val_weighted_mae_m"] for r in uh], [r["step"] for r in uh])),
        "auc_adaptive": float(np.trapezoid([r["val_weighted_mae_m"] for r in ah], [r["step"] for r in ah])),
        "seconds": time.perf_counter() - t0,
    }
    result["final_improvement_m"] = result["uniform"]["final_val_weighted_mae_m"] - result["adaptive"]["final_val_weighted_mae_m"]
    result["final_improvement_fraction"] = result["final_improvement_m"] / max(result["uniform"]["final_val_weighted_mae_m"], 1e-9)
    result["auc_improvement_fraction"] = (result["auc_uniform"] - result["auc_adaptive"]) / max(result["auc_uniform"], 1e-9)
    result["adaptive_better_final"] = bool(result["final_improvement_m"] > 0)
    # persist arm models for inspection
    if run_dir is not None:
        rd = Path(run_dir)
        rd.mkdir(parents=True, exist_ok=True)
        from ..export.tslm import export_model
        export_model(uniform["model"], rd / "active_uniform_model.tslm", "active_uniform",
                     {"training": {"arm": "uniform"}, "validation_metrics": {"final_val_weighted_mae_m": result["uniform"]["final_val_weighted_mae_m"]}})
        export_model(adaptive["model"], rd / "active_adaptive_model.tslm", "active_adaptive",
                     {"training": {"arm": "adaptive"}, "validation_metrics": {"final_val_weighted_mae_m": result["adaptive"]["final_val_weighted_mae_m"]}})
        write_json(rd / "active_learning_comparison.json", result)
    return result
