"""Hierarchical multi-resolution neural SDF.

Formulation:
    D(p) = D_global(p) + R_medium(p) + R_fine(p)

* ``global`` (low frequency Fourier + MLP) captures large mountain formations,
  valleys and regional relief;
* ``medium`` (Fourier spatial encoding + MLP with bounded residual output)
  captures ridges, cliffs, slopes and local transitions;
* ``fine`` (multi-resolution hash-grid / combined encoding + MLP with small
  bounded residual amplitude) captures narrow ridges, small ravines and fine
  detail.

Each residual branch has an explicit amplitude bound ``R = A tanh(raw / A)``
and a configurable frequency/spatial scale; higher-frequency branches cannot
produce large global changes.  The combined field is evaluated independently
for distance validity/Eikonal/Lipschitz; residuals are not forced to satisfy an
exact unit-gradient constraint individually.  Progressive stages train global,
then medium residual, then fine residual, then jointly fine-tune the hierarchy.
"""

from __future__ import annotations

import copy
import time
from typing import Any, Iterable

import numpy as np

from ..autodiff import tensor as T
from ..autodiff.nn import Adam
from .neural_sdf import NeuralSdf, merge_neural_config, default_neural_config


def default_hierarchical_config() -> dict[str, Any]:
    return {
        "global": {
            "encoding": "fourier",
            "fourier": {"num_frequencies": 3, "include_input": True, "sigma": 1.0,
                        "axis_aligned": False, "seed": 0},
            "mlp": {"width": 48, "depth_hidden": 2, "activation": "silu", "final_scale": 0.5},
            "residual": {"enabled": False, "amplitude": 0.0},
            "seed": 0,
        },
        "medium": {
            "encoding": "fourier",
            "fourier": {"num_frequencies": 4, "include_input": True, "sigma": 1.0,
                        "axis_aligned": False, "seed": 11},
            "mlp": {"width": 32, "depth_hidden": 2, "activation": "silu", "final_scale": 0.2},
            "residual": {"enabled": True, "amplitude": 12.0},
            "seed": 11,
        },
        "fine": {
            "encoding": "fourier_hash",
            "fourier": {"num_frequencies": 3, "include_input": True, "sigma": 1.0,
                        "axis_aligned": True, "seed": 23},
            "hash": {"num_levels": 4, "base_resolution": 4, "max_resolution": 32,
                     "features_per_level": 2, "table_size": 512},
            "mlp": {"width": 24, "depth_hidden": 1, "activation": "silu", "final_scale": 0.1},
            "residual": {"enabled": True, "amplitude": 3.0},
            "seed": 23,
        },
        "stages": ["global", "medium", "fine", "joint"],
        "global_max_frequencies": 3,
        "note": "residual amplitudes bound each branch; combined field evaluated independently for Eikonal/Lipschitz validity",
    }


def merge_hierarchical_config(user: dict[str, Any] | None) -> dict[str, Any]:
    cfg = copy.deepcopy(default_hierarchical_config())
    for k, v in (user or {}).items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k].update(v)
        else:
            cfg[k] = copy.deepcopy(v)
    return cfg


class HierarchicalNeuralSdf:
    kind = "hierarchical_neural_mlp"
    # maps stage -> (active output branches, trainable branch names)
    STAGES = {
        "global": (["global"], ["global"]),
        "medium": (["global", "medium"], ["medium"]),
        "fine": (["global", "medium", "fine"], ["fine"]),
        "joint": (["global", "medium", "fine"], ["global", "medium", "fine"]),
        "all": (["global", "medium", "fine"], ["global", "medium", "fine"]),
    }

    def __init__(self, config: dict[str, Any] | None, bounds_min, bounds_max):
        self.config = merge_hierarchical_config(config)
        self.bounds_min = np.asarray(bounds_min, dtype=np.float64).reshape(3)
        self.bounds_max = np.asarray(bounds_max, dtype=np.float64).reshape(3)
        if np.any(self.bounds_max <= self.bounds_min):
            raise ValueError("model bounds must have positive extent on every axis")
        self.center = 0.5 * (self.bounds_min + self.bounds_max)
        self.half_extent = 0.5 * (self.bounds_max - self.bounds_min)
        self.branches: dict[str, NeuralSdf] = {}
        for name in ("global", "medium", "fine"):
            bcfg = self.config.get(name)
            if not isinstance(bcfg, dict):
                raise ValueError(f"missing hierarchical branch config: {name}")
            bcfg = copy.deepcopy(bcfg)
            # enforce explicit residual semantics for medium/fine unless disabled
            if name in ("medium", "fine") and "residual" not in bcfg:
                bcfg["residual"] = {"enabled": True,
                                    "amplitude": 12.0 if name == "medium" else 3.0}
            self.branches[name] = NeuralSdf(bcfg, self.bounds_min, self.bounds_max)
        # validate global branch low-frequency constraint if requested
        gmax = self.config.get("global_max_frequencies")
        if gmax is not None and self.branches["global"].fourier is not None:
            if self.branches["global"].fourier.num_frequencies > int(gmax):
                raise ValueError(f"global branch num_frequencies exceeds global_max_frequencies={gmax}")
        self.active_branches: list[str] = ["global", "medium", "fine"]
        self.stage: str = "joint"
        self.branch_amplitudes = {
            "empty": None,
            "medium": float(self.branches["medium"].amplitude or 0.0),
            "fine": float(self.branches["fine"].amplitude or 0.0),
        }
        self._trainable: set[str] = {"global", "medium", "fine"}

    # ---- stage control ---------------------------------------------------
    def set_stage(self, stage: str) -> dict[str, list[str]]:
        if stage not in self.STAGES:
            raise ValueError(f"unknown hierarchical stage: {stage}; valid: {sorted(self.STAGES)}")
        active, trainable = self.STAGES[stage]
        self.active_branches = list(active)
        self.stage = stage
        self._trainable = set(trainable)
        for name, branch in self.branches.items():
            want = name in trainable
            for p in branch.parameters():
                p.requires_grad = want
                if not want:
                    p.grad = None
        return {"active": list(active), "trainable": list(trainable)}

    def parameters(self) -> list[T.Tensor]:
        """All branch parameters (trainability is controlled by requires_grad)."""
        out: list[T.Tensor] = []
        for name in ("global", "medium", "fine"):
            out.extend(self.branches[name].parameters())
        return out

    def trainable_parameters(self) -> list[T.Tensor]:
        out: list[T.Tensor] = []
        for name in ("global", "medium", "fine"):
            if name in self._trainable:
                out.extend(self.branches[name].parameters())
        return out

    def num_parameters(self) -> int:
        return sum(b.num_parameters() for b in self.branches.values())

    def zero_grad(self) -> None:
        for b in self.branches.values():
            b.zero_grad()

    def param_state(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for name, branch in self.branches.items():
            for k, v in branch.param_state().items():
                out[f"{name}.{k}"] = v.copy()
        return out

    def load_param_state(self, state: dict[str, np.ndarray]) -> None:
        # accept either prefixed keys from this class or flat legacy keys for
        # global branch only
        branches: dict[str, dict[str, np.ndarray]] = {n: {} for n in self.branches}
        for k, v in state.items():
            if "." in k and k.split(".", 1)[0] in self.branches:
                bn, rest = k.split(".", 1)
                branches[bn][rest] = v
            else:
                branches["global"][k] = v
        for name, st in branches.items():
            if st:
                self.branches[name].load_param_state(st)

    # ---- evaluation ------------------------------------------------------
    def hierarchical_terms(self, points: np.ndarray, need_grad: bool = False) -> dict[str, Any]:
        """Return branch outputs as Tensors: global/medium/fine (active only
        for medium/fine; global always included when active)."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        terms: dict[str, Any] = {}
        for name in ("global", "medium", "fine"):
            if name not in self.active_branches:
                terms[name] = None
                continue
            d, g = self.branches[name].forward(pts, need_grad=need_grad)
            terms[name] = d
            if need_grad:
                terms[name + "_grad"] = g
        return terms

    def forward(self, points: np.ndarray, need_grad: bool = False):
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        d_total = None
        g_total = None
        for name in self.active_branches:
            d, g = self.branches[name].forward(pts, need_grad=need_grad)
            d_total = d if d_total is None else d_total + d
            if need_grad:
                g_total = g if g_total is None else g_total + g
        if d_total is None:
            raise RuntimeError("no active hierarchical branches")
        return d_total, (g_total if need_grad else None)

    def branch_values(self, points: np.ndarray) -> dict[str, np.ndarray]:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        return {name: b.eval_numpy(pts) for name, b in self.branches.items()}

    def eval_numpy(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        out = np.zeros(pts.shape[0], dtype=np.float64)
        for name in self.active_branches:
            out = out + self.branches[name].eval_numpy(pts)
        return out

    def analytic_lipschitz_bound(self) -> float:
        """Conservative upper bound on ||grad D||: sum of branch bounds."""
        total = 0.0
        for name in self.active_branches:
            total += float(self.branches[name].analytic_lipschitz_bound())
        return float(total)

    def copy(self) -> "HierarchicalNeuralSdf":
        h = HierarchicalNeuralSdf(copy.deepcopy(self.config), self.bounds_min, self.bounds_max)
        h.load_param_state(self.param_state())
        h.set_stage(self.stage)
        return h

    def describe(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "formula": "D(p) = D_global(p) + R_medium(p) + R_fine(p)",
            "stage": self.stage,
            "active_branches": list(self.active_branches),
            "branch_amplitudes_m": {"medium": self.branch_amplitudes.get("medium"),
                                    "fine": self.branch_amplitudes.get("fine")},
            "branches": {
                name: {
                    "encoding": b.config.encoding,
                    "num_parameters": int(b.num_parameters()),
                    "residual_amplitude": b.amplitude,
                    "lipschitz_bound": float(b.analytic_lipschitz_bound()),
                    "config": copy.deepcopy(b.config.data),
                }
                for name, b in self.branches.items()
            },
            "num_parameters": int(self.num_parameters()),
            "lipschitz_bound_sum": float(self.analytic_lipschitz_bound()),
            "field_validity": "combined field evaluated independently; branch residuals are amplitude-bounded but not individually unit-Eikonal",
        }


def train_hierarchical_progressive(
    model: HierarchicalNeuralSdf, sampler, loss_cfg, *,
    stages: Iterable[str] = ("global", "medium", "fine", "joint"),
    stage_steps: dict[str, int] | int = 100, batch_size: int = 512,
    optim_cfg: dict[str, Any] | None = None, seed: int = 0,
    val_fn=None, eval_every: int = 50, log_every: int = 50,
    checkpoint_dir: str | None = None, resume_from: str | None = None,
) -> dict[str, Any]:
    """Progressive training: global -> medium residual -> fine residual -> joint.

    Creates a fresh Adam optimiser per stage over the trainable branch(es)
    (freezing earlier levels, then unfreezing all for joint fine-tuning).
    Supports checkpoint save/restore of the complete hierarchy and optimiser.
    """
    from pathlib import Path
    from ..training.losses import compute_losses
    from ..training.metrics import evaluate_samples
    from ..training.trainer import Trainer

    optim = {
        "lr": 0.01, "lr_final_factor": 0.1, "schedule": "cosine",
        "weight_decay": 1e-4, "grad_clip": 20.0, "decay_start_fraction": 0.1,
    }
    optim.update(optim_cfg or {})
    history: dict[str, Any] = {"stages": {}, "order": []}
    trainer = Trainer(model, loss_cfg, optim, seed=seed)
    if resume_from is not None:
        trainer.load_checkpoint(resume_from)
    for stage in stages:
        if stage not in HierarchicalNeuralSdf.STAGES:
            raise ValueError(f"unknown hierarchical stage: {stage}")
        model.set_stage(stage)
        # rebuild optimiser over the currently trainable branches
        trainer.model = model
        trainer.optim_cfg.update(optim)
        trainer.optimizer = Adam(model.trainable_parameters(), lr=float(optim["lr"]),
                                 betas=(float(optim.get("beta1", 0.9)), float(optim.get("beta2", 0.999))),
                                 eps=float(optim.get("eps", 1e-8)),
                                 weight_decay=float(optim.get("weight_decay", 0.0)),
                                 clip_norm=float(optim["grad_clip"]) if float(optim["grad_clip"]) > 0 else None)
        n_steps = int(stage_steps[stage]) if isinstance(stage_steps, dict) else int(stage_steps)
        t0 = time.perf_counter()
        best_prev = trainer.best_metric
        res = trainer.train_steps(
            sampler, n_steps=n_steps, total_steps=n_steps,
            val_fn=val_fn, eval_every=eval_every, log_every=log_every,
            batch_size=batch_size,
        )
        history["stages"][stage] = {
            "steps": n_steps, "result": res, "seconds": time.perf_counter() - t0,
            "trainable_branches": list(HierarchicalNeuralSdf.STAGES[stage][1]),
            "active_branches": list(HierarchicalNeuralSdf.STAGES[stage][0]),
            "best_metric": trainer.best_metric,
        }
        history["order"].append(stage)
        if checkpoint_dir is not None:
            Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
            trainer.save_checkpoint(Path(checkpoint_dir) / f"stage_{stage}.npz",
                                    extra={"stage": stage, "history": history["order"]})
    # finish with all branches active and trainable for evaluation
    model.set_stage("joint")
    if checkpoint_dir is not None:
        trainer.save_checkpoint(Path(checkpoint_dir) / "final.npz", extra={"history": history["order"]})
    history["best_metric"] = trainer.best_metric
    history["best_step"] = trainer.best_step
    return history
