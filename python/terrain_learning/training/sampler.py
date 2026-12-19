"""Sampling strategies: uniform, surface-aware, error-driven, uncertainty-driven,
feature-aware, mixed, and a spatial coverage floor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..datasets.groundtruth import SampleSet


@dataclass
class Batch:
    points: np.ndarray
    targets: np.ndarray
    weights: np.ndarray
    eikonal_weight: np.ndarray
    normal_weight: np.ndarray
    normals: np.ndarray
    indices: np.ndarray
    field_class: np.ndarray | None = None
    category: np.ndarray | None = None
    feature_weight: np.ndarray | None = None
    curvature_target: np.ndarray | None = None
    condition_numeric: np.ndarray | None = None
    condition_valid: np.ndarray | None = None
    condition_categorical: np.ndarray | None = None
    condition_categorical_valid: np.ndarray | None = None
    aux_targets: dict[str, np.ndarray] | None = None
    aux_masks: dict[str, np.ndarray] | None = None


def _normalize(w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, dtype=np.float64)
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    s = w.sum()
    return w / s if s > 0 else np.full(w.shape, 1.0 / max(w.size, 1))


def coverage_floor_indices(points: np.ndarray, cell_size: float, min_per_cell: int,
                           rng: np.random.Generator, pool: np.ndarray | None = None,
                           max_cells: int = 4096) -> np.ndarray:
    """Pick one or more samples per occupied (x, z) cell so large simple areas
    keep a guaranteed minimum representation in every batch/round."""
    idx_pool = np.arange(points.shape[0]) if pool is None else np.asarray(pool)
    if idx_pool.size == 0:
        return idx_pool
    sel_pts = points[idx_pool]
    cells = np.floor(sel_pts[:, [0, 2]] / max(cell_size, 1e-9)).astype(np.int64)
    keys = cells[:, 0] * 1000003 + cells[:, 1]
    order = np.argsort(keys, kind="stable")
    keys_sorted = keys[order]
    uniq, starts, counts = np.unique(keys_sorted, return_index=True, return_counts=True)
    chosen: list[int] = []
    for s, c in zip(starts, counts):
        members = idx_pool[order[s:s + c]]
        if c <= min_per_cell:
            chosen.extend(members.tolist())
        else:
            pick = rng.choice(members, size=min_per_cell, replace=False)
            chosen.extend(pick.tolist())
        if len(chosen) >= max_cells * max(1, min_per_cell):
            break
    return np.asarray(chosen, dtype=np.int64)


class Sampler:
    """Draws training minibatches from a fixed SampleSet.

    ``error`` and ``uncertainty`` arrays may be updated between rounds by the
    active-learning loop.  Strategies:
      uniform      weights proportional to confidence * target weight
      surface      only samples with normal_weight > 0 or |target| < band
      error        weights proportional to (|residual| + eps)^power
      uncertainty  weights proportional to (uncertainty + eps)^power
      feature      weights proportional to feature importance
      mixed        mixture of uniform / surface / error / uncertainty / feature
    """

    def __init__(self, samples: SampleSet, strategy: str = "mixed", seed: int = 0,
                 mixture: dict[str, float] | None = None, error_power: float = 2.0,
                 surface_band_m: float = 30.0, coverage_cell_m: float | None = None,
                 coverage_min_per_cell: int = 1):
        self.samples = samples
        self.strategy = strategy
        self.rng = np.random.default_rng(seed)
        self.error_power = float(error_power)
        self.surface_band_m = float(surface_band_m)
        self.coverage_cell_m = coverage_cell_m
        self.coverage_min_per_cell = int(coverage_min_per_cell)
        w = samples.weights().astype(np.float64)
        self.base_weights = _normalize(w)
        self.error = np.zeros(len(samples), dtype=np.float64)
        self.uncertainty = np.zeros(len(samples), dtype=np.float64)
        # feature importance: category-aware default (ridge/peak/cliff/channel/
        # valley/curvature above ordinary terrain) or explicit metadata array.
        self.feature_importance = np.ones(len(samples), dtype=np.float64)
        meta_fi = (samples.metadata or {}).get("feature_importance")
        if meta_fi is not None and np.asarray(meta_fi).shape[0] == len(samples):
            fi = np.asarray(meta_fi, dtype=np.float64).reshape(-1)
            self.feature_importance = np.where(np.isfinite(fi) & (fi > 0), fi, 1.0)
        else:
            cats = np.asarray(getattr(samples, "category", samples.target_type), dtype=str)
            boosts = {"ridge": 2.2, "peak": 2.4, "cliff": 2.3, "escarpment": 2.1,
                      "valley": 2.0, "ravine": 2.1, "channel": 2.2,
                      "surface_curvature": 1.8, "adaptive_error": 1.6,
                      "adaptive_uncertainty": 1.6}
            for key, boost in boosts.items():
                mask = np.char.find(cats.astype("U64"), key) >= 0
                self.feature_importance[mask] = np.maximum(self.feature_importance[mask], boost)
        self.feature_importance[samples.eikonal_weight > 0.7] = np.maximum(self.feature_importance[samples.eikonal_weight > 0.7], 2.0)
        self.mixture = mixture or {
            "uniform": 0.40, "surface": 0.25, "error": 0.20, "uncertainty": 0.10, "feature": 0.05,
        }
        self.surface_mask = (samples.normal_weight > 0) | (np.abs(samples.targets) < self.surface_band_m)
        self._surface_w = _normalize(self.base_weights * self.surface_mask)
        # category-specific and spatial-coverage probability vectors
        self._category_w: dict[str, np.ndarray] = {}
        cats = np.asarray(getattr(samples, "category", samples.target_type), dtype="U64")
        for name, key in (("ridge", "ridge"), ("valley", "valley"), ("cliff", "cliff"),
                          ("curvature", "curvature"), ("hydrology", "channel"),
                          ("hydrology", "ravine")):
            mask = np.char.find(cats, key) >= 0
            if mask.any():
                self._category_w[name] = _normalize(self.base_weights * np.where(mask, self.feature_importance, 0.0))
        # spatial inverse-density weights (covered cells get a floor)
        pts = np.asarray(samples.points, dtype=np.float64)
        if pts.shape[0] > 0:
            cell = max(self.coverage_cell_m or 300.0, 1e-9)
            cells = np.floor(pts[:, [0, 2]] / cell).astype(np.int64)
            keys = cells[:, 0] * 1000003 + cells[:, 1]
            uniq, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
            sp = 1.0 / np.maximum(counts[inv].astype(np.float64), 1.0)
            self._spatial_w = _normalize(self.base_weights * sp)
        else:
            self._spatial_w = self.base_weights

    def update_signals(self, error: np.ndarray | None = None, uncertainty: np.ndarray | None = None) -> None:
        if error is not None:
            self.error = np.abs(np.asarray(error, dtype=np.float64))
        if uncertainty is not None:
            self.uncertainty = np.abs(np.asarray(uncertainty, dtype=np.float64))

    def _strategy_probs(self, name: str) -> np.ndarray:
        if name == "uniform":
            return self.base_weights
        if name == "surface":
            return self._surface_w
        if name == "error":
            return _normalize(self.base_weights * (self.error + 1e-6) ** self.error_power)
        if name == "uncertainty":
            return _normalize(self.base_weights * (self.uncertainty + 1e-6) ** self.error_power)
        if name == "feature":
            return _normalize(self.base_weights * self.feature_importance)
        if name in ("ridge", "valley", "cliff", "curvature", "hydrology"):
            if name in self._category_w:
                return self._category_w[name]
            return _normalize(self.base_weights * self.feature_importance)
        if name == "spatial":
            return self._spatial_w
        raise ValueError(f"unknown sampling strategy: {name}")

    def draw(self, batch_size: int) -> Batch:
        rng = self.rng
        if self.strategy == "mixed":
            counts: dict[str, int] = {}
            names = list(self.mixture.keys())
            raw = np.array([self.mixture[k] for k in names], dtype=np.float64)
            raw = raw / raw.sum()
            alloc = rng.multinomial(batch_size, raw)
            idx_parts = []
            for name, cnt in zip(names, alloc):
                if cnt <= 0:
                    continue
                probs = self._strategy_probs(name)
                if probs.sum() <= 0:
                    probs = self.base_weights
                idx_parts.append(rng.choice(len(self.samples), size=int(cnt), replace=True, p=probs))
            idx = np.concatenate(idx_parts) if idx_parts else rng.integers(0, len(self.samples), size=batch_size)
        else:
            probs = self._strategy_probs(self.strategy)
            if probs.sum() <= 0:
                probs = self.base_weights
            idx = rng.choice(len(self.samples), size=batch_size, replace=True, p=probs)
        # optional guaranteed spatial coverage floor (reserved slice of batch)
        if self.coverage_cell_m is not None and idx.size > 0:
            floor_idx = coverage_floor_indices(self.samples.points, float(self.coverage_cell_m),
                                               self.coverage_min_per_cell, rng, max_cells=64)
            if floor_idx.size > 0:
                take = min(floor_idx.size, max(1, idx.size // 8))
                sel = floor_idx if floor_idx.size <= take else rng.choice(floor_idx, size=take, replace=False)
                idx = idx.copy()
                idx[:sel.size] = sel
        return self._batch(idx)

    def _batch(self, idx: np.ndarray) -> Batch:
        s = self.samples
        w = self.base_weights[idx].astype(np.float64)
        w = w / max(w.mean(), 1e-12)
        # realise feature importance into the per-sample regression weights so
        # that sampling importance and loss weighting stay consistent.
        fw = self.feature_importance[idx].astype(np.float64)
        w = w * fw
        w = w / max(w.mean(), 1e-6)
        return Batch(
            points=s.points[idx].astype(np.float64),
            targets=s.targets[idx].astype(np.float64),
            weights=w,
            eikonal_weight=s.eikonal_weight[idx].astype(np.float64),
            normal_weight=s.normal_weight[idx].astype(np.float64),
            normals=s.normals[idx].astype(np.float64),
            indices=idx,
            field_class=np.asarray(s.field_class[idx], dtype=str),
            category=np.asarray(getattr(s, "category", s.target_type)[idx], dtype=str),
            feature_weight=fw,
            curvature_target=np.asarray(getattr(s, "curvature", np.zeros(len(s))))[idx].astype(np.float64) if getattr(s, "curvature", None) is not None else None,
            condition_numeric=None if getattr(s, "condition_numeric", None) is None else np.asarray(s.condition_numeric)[idx].astype(np.float64),
            condition_valid=None if getattr(s, "condition_valid", None) is None else np.asarray(s.condition_valid)[idx].astype(bool),
            condition_categorical=None if getattr(s, "condition_categorical", None) is None else np.asarray(s.condition_categorical)[idx].astype(np.int64),
            condition_categorical_valid=None if getattr(s, "condition_categorical_valid", None) is None else np.asarray(s.condition_categorical_valid)[idx].astype(bool),
            aux_targets={k: np.asarray(v)[idx].astype(np.float64) for k, v in dict(getattr(s, "aux_targets", {}) or {}).items()},
            aux_masks={k: np.asarray(v)[idx].astype(bool) for k, v in dict(getattr(s, "aux_masks", {}) or {}).items()},
        )
