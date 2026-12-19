"""Training loop: Adam, cosine schedule, gradient clipping, validation-based
model selection, early stopping and full checkpoint save/restore."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..autodiff.nn import Adam
from ..config import write_json
from ..logging_util import get_logger
from .losses import LossConfig, compute_losses
from .metrics import evaluate_samples
from .sampler import Sampler

log = get_logger("training")


class Trainer:
    def __init__(self, model, loss_cfg: LossConfig, optim_cfg: dict[str, Any] | None = None, seed: int = 0):
        self.model = model
        self.loss_cfg = loss_cfg
        optim_cfg = optim_cfg or {}
        self.optim_cfg = {
            "name": "adam",
            "lr": float(optim_cfg.get("lr", 1e-3)),
            "lr_final_factor": float(optim_cfg.get("lr_final_factor", 0.1)),
            "schedule": str(optim_cfg.get("schedule", "cosine")),
            "weight_decay": float(optim_cfg.get("weight_decay", 0.0)),
            "grad_clip": float(optim_cfg.get("grad_clip", 5.0)),
            "beta1": float(optim_cfg.get("beta1", 0.9)),
            "beta2": float(optim_cfg.get("beta2", 0.999)),
            "eps": float(optim_cfg.get("eps", 1e-8)),
            "decay_start_fraction": float(optim_cfg.get("decay_start_fraction", 0.0)),
        }
        self.optimizer = Adam(
            model.parameters(), lr=self.optim_cfg["lr"],
            betas=(self.optim_cfg["beta1"], self.optim_cfg["beta2"]),
            eps=self.optim_cfg["eps"], weight_decay=self.optim_cfg["weight_decay"],
            clip_norm=self.optim_cfg["grad_clip"] if self.optim_cfg["grad_clip"] > 0 else None,
        )
        self.step_index = 0
        self.best_metric = float("inf")
        self.best_step = -1
        self.best_params: dict[str, np.ndarray] | None = None
        self.history: list[dict[str, Any]] = []

    # ---- learning-rate schedule -----------------------------------------
    def lr_at(self, step: int, total_steps: int) -> float:
        base = self.optim_cfg["lr"]
        final = base * self.optim_cfg["lr_final_factor"]
        sched = self.optim_cfg["schedule"]
        if sched == "constant" or total_steps <= 1:
            return base
        frac = float(step) / float(max(total_steps - 1, 1))
        start = self.optim_cfg["decay_start_fraction"]
        if frac <= start:
            return base
        if start > 0.0:
            frac = (frac - start) / max(1.0 - start, 1e-9)
        frac = min(max(frac, 0.0), 1.0)
        if sched == "cosine":
            return final + (base - final) * 0.5 * (1.0 + math.cos(math.pi * frac))
        if sched == "linear":
            return base + (final - base) * frac
        raise ValueError(f"unknown lr schedule: {sched}")

    # ---- training --------------------------------------------------------
    def train_steps(
        self,
        sampler: Sampler,
        n_steps: int,
        total_steps: int | None = None,
        val_fn: Callable[[], float] | None = None,
        eval_every: int = 200,
        early_stopping_patience: int | None = None,
        log_every: int = 100,
        step_offset: int = 0,
        batch_size: int = 2048,
        logger=None,
    ) -> dict[str, Any]:
        """Train for ``n_steps`` minibatch steps.

        ``step_offset`` is the global step offset used for the LR schedule so
        multi-round (active learning) runs keep a single schedule.
        """
        log = logger or get_logger("training")
        total = int(total_steps if total_steps is not None else step_offset + n_steps)
        stagnation = 0
        t0 = time.perf_counter()
        last_eval_step = None
        for local in range(n_steps):
            global_step = step_offset + local
            lr = self.lr_at(global_step, total)
            batch = sampler.draw(batch_size)
            breakdown = compute_losses(self.model, batch, self.loss_cfg, need_grad=True)
            breakdown.total.backward()
            self.optimizer.lr = lr
            grad_norm = self.optimizer.step(lr)
            self.optimizer.zero_grad()
            self.step_index = global_step + 1
            rec = {"step": global_step, "lr": lr, "grad_norm": float(grad_norm), **breakdown.values}
            if log_every and (global_step % log_every == 0 or local == n_steps - 1):
                self.history.append(rec)
                extra = " ".join(
                    f"{k}={rec[k]:.4g}" for k in ("surface", "curvature", "feature", "multiscale",
                                                 "gradient_consistency", "topology")
                    if k in rec and float(rec[k]) != 0.0)
                log.info("step %d/%d lr=%.3e total=%.5g sdf=%.5g eik=%.4g gn=%.3f%s",
                         global_step, total, lr, rec["total"], rec.get("sdf", float("nan")),
                         rec.get("eikonal", float("nan")), rec.get("grad_norm_mean", float("nan")),
                         (" " + extra) if extra else "")
            if val_fn is not None and eval_every > 0 and ((global_step + 1) % eval_every == 0 or local == n_steps - 1):
                metric, details = val_fn()
                improved = metric < self.best_metric - 1e-12
                if improved:
                    self.best_metric = float(metric)
                    self.best_step = global_step
                    self.best_params = {k: v.copy() for k, v in self.model.param_state().items()}
                    stagnation = 0
                else:
                    stagnation += 1
                self.history.append({"step": global_step, "val": details, "val_metric": float(metric),
                                     "best": bool(improved)})
                last_eval_step = global_step
                log.info("  val step %d: metric=%.5g (best %.5g @ %d)%s", global_step, metric,
                         self.best_metric, self.best_step, " *" if improved else "")
                if early_stopping_patience is not None and stagnation >= early_stopping_patience:
                    log.info("  early stopping at step %d (patience %d)", global_step, early_stopping_patience)
                    break
        elapsed = time.perf_counter() - t0
        return {
            "steps_run": local + 1 if n_steps > 0 else 0,
            "step_index": self.step_index,
            "best_metric": self.best_metric,
            "best_step": self.best_step,
            "seconds": elapsed,
            "last_eval_step": last_eval_step,
        }

    def restore_best(self) -> bool:
        if self.best_params is None:
            return False
        self.model.load_param_state(self.best_params)
        return True

    # ---- checkpoints -----------------------------------------------------
    def save_checkpoint(self, path: str | Path, extra: dict[str, Any] | None = None) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {}
        state = self.model.param_state()
        for k, v in state.items():
            arrays["p:" + k] = np.asarray(v)
        arrays["opt_m"] = np.concatenate([m.reshape(-1) for m in self.optimizer.m]) if self.optimizer.m else np.zeros(0)
        arrays["opt_v"] = np.concatenate([v.reshape(-1) for v in self.optimizer.v]) if self.optimizer.v else np.zeros(0)
        shapes = [list(m.shape) for m in self.optimizer.m]
        meta = {
            "step_index": self.step_index,
            "best_metric": self.best_metric,
            "best_step": self.best_step,
            "optimizer_t": self.optimizer.t,
            "opt_shapes": shapes,
            "optim_cfg": self.optim_cfg,
            "history_len": len(self.history),
            "extra": extra or {},
        }
        arrays["meta_json"] = np.array(json.dumps(meta))
        if self.best_params is not None:
            for k, v in self.best_params.items():
                arrays["best:" + k] = np.asarray(v)
        np.savez(p, **arrays)
        return p

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        d = np.load(Path(path), allow_pickle=False)
        meta = json.loads(str(d["meta_json"]))
        params = {k[2:]: d[k] for k in d.files if k.startswith("p:")}
        self.model.load_param_state(params)
        shapes = meta.get("opt_shapes", [])
        m_flat = d["opt_m"]; v_flat = d["opt_v"]
        offset = 0
        m_list, v_list = [], []
        for sh in shapes:
            n = int(np.prod(sh))
            m_list.append(m_flat[offset:offset + n].reshape(sh).copy())
            v_list.append(v_flat[offset:offset + n].reshape(sh).copy())
            offset += n
        if len(m_list) == len(self.optimizer.m):
            self.optimizer.m = m_list
            self.optimizer.v = v_list
        self.optimizer.t = int(meta.get("optimizer_t", 0))
        self.step_index = int(meta.get("step_index", 0))
        self.best_metric = float(meta.get("best_metric", float("inf")))
        self.best_step = int(meta.get("best_step", -1))
        self.best_params = None
        if any(k.startswith("best:") for k in d.files):
            self.best_params = {k[5:]: d[k].copy() for k in d.files if k.startswith("best:")}
        return meta


def sample_val_metric(model, val_samples, max_points: int = 4000, seed: int = 0):
    """Returns a callable producing (metric, details) for validation selection."""
    def fn():
        m = evaluate_samples(model, val_samples, max_points=max_points, seed=seed)
        return float(m.get("weighted_mae_m", m["mae_m"])), m
    return fn
