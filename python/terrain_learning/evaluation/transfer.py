"""Cross-region / few-shot transfer evaluation.

Geographic regions are evaluated with spatially disjoint support and held-out
blocks (never random point splits); zero-shot cross-region evaluation uses a
separate geographic region.  Adaptation reports its measured step/time cost and
whether improvement occurred instead of assuming transfer.
"""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np

from ..datasets.groundtruth import SampleSet, align_samples_domains
from ..models.neural_sdf import NeuralSdf, merge_neural_config
from ..training.losses import LossConfig
from ..training.metrics import evaluate_samples
from ..training.sampler import Sampler
from ..training.trainer import Trainer, sample_val_metric


def clone_neural_model(model) -> NeuralSdf:
    if getattr(model, "kind", "neural_mlp") not in ("neural_mlp", "hierarchical_neural_mlp"):
        raise ValueError("few-shot clone supports NeuralSdf (neural_mlp); symbolic/hybrid require explicit conversion")
    cfg = copy.deepcopy(model.config.data) if hasattr(model, "config") and hasattr(model.config, "data") else copy.deepcopy(model.config)
    cloned = NeuralSdf(merge_neural_config(cfg), model.bounds_min, model.bounds_max)
    cloned.load_param_state(model.param_state())
    return cloned


def few_shot_adapt(base_model, support: SampleSet, val: SampleSet, *,
                   target: SampleSet | None = None, steps: int = 25, batch_size: int = 64,
                   lr: float = 0.002, distance_scale: float = 50.0, seed: int = 0,
                   eikonal_mode: str = "auto") -> dict[str, Any]:
    """Fine-tune a cloned neural SDF on a few support samples and measure cost.

    ``support`` and ``val`` should be spatially separated splits; ``target`` is
    an optional held-out geographic region evaluated before/after adaptation.
    """
    from ..training.metrics import eval_model
    model = clone_neural_model(base_model)
    before_val = evaluate_samples(model, val, max_points=1200, seed=11)
    before_target = evaluate_samples(model, target, max_points=1200, seed=11) if target is not None else None
    t0 = time.perf_counter()
    loss_cfg = LossConfig(lambda_sdf=1.0, lambda_eikonal=0.04, lambda_normal=0.04,
                          distance_scale=float(distance_scale), eikonal_mode=str(eikonal_mode))
    trainer = Trainer(model, loss_cfg, {
        "lr": float(lr), "lr_final_factor": 0.15, "schedule": "cosine",
        "weight_decay": 1e-4, "grad_clip": 20.0, "decay_start_fraction": 0.1,
    }, seed=int(seed))
    sampler = Sampler(support, strategy="mixed", seed=int(seed) + 3)
    res = trainer.train_steps(
        sampler, n_steps=int(steps), total_steps=int(steps),
        val_fn=sample_val_metric(model, val, max_points=600, seed=5),
        eval_every=max(1, int(steps)), batch_size=int(batch_size), log_every=0)
    trainer.restore_best()
    seconds = time.perf_counter() - t0
    after_val = evaluate_samples(model, val, max_points=1200, seed=11)
    after_target = evaluate_samples(model, target, max_points=1200, seed=11) if target is not None else None

    def _wmae(m):
        return float(m.get("weighted_mae_m", m.get("mae_m", float("nan"))))

    out = {
        "support_samples": len(support), "val_samples": len(val),
        "steps": int(steps), "batch_size": int(batch_size), "lr": float(lr),
        "train_seconds": float(seconds), "seconds_per_step": float(seconds / max(1, int(steps))),
        "before_val_weighted_mae_m": _wmae(before_val),
        "after_val_weighted_mae_m": _wmae(after_val),
        "val_delta_weighted_mae_m": _wmae(after_val) - _wmae(before_val),
        "best_val_metric": float(trainer.best_metric),
        "gradient_steps": int(res["steps_run"]),
        "target_region": None,
        "note": "same-model few-shot adaptation under a small explicit gradient-step budget; val and support must be geographically disjoint; negative val delta means improvement",
    }
    if target is not None and before_target is not None and after_target is not None:
        out["target_region"] = {
            "samples": len(target),
            "before_weighted_mae_m": _wmae(before_target),
            "after_weighted_mae_m": _wmae(after_target),
            "delta_weighted_mae_m": _wmae(after_target) - _wmae(before_target),
            "note": "zero-shot region-held-out evaluation before/after few-shot adaptation on a different region",
        }
    return {"model": model, "metrics": out, "before_val": before_val, "after_val": after_val}


def adapt_to_region(base_model, target_region: str, *, support_counts: dict[str, int] | None = None,
                    val_box: tuple[float, float, float, float] | None = None,
                    source_region: str | None = None, **kwargs: Any) -> dict[str, Any]:
    """Region-held-out few-shot adaptation from locally prepared regions."""
    from ..datasets.prepare import load_region
    from .data import build_region_samples, DEFAULT_VAL_BOX
    vb = tuple(val_box or DEFAULT_VAL_BOX)
    pbmin = np.asarray(base_model.bounds_min, dtype=np.float64)
    pbmax = np.asarray(base_model.bounds_max, dtype=np.float64)
    counts = {"surface": 60, "near": 35, "interior": 12, "exterior": 12, "uniform": 12}
    counts.update(support_counts or {})
    support = build_region_samples(target_region, "train", counts=counts, val_box=vb, buffer_m=80.0,
                                   seed=int(kwargs.get("seed", 0)) + 1,
                                   exclude_box_local=vb, exclude_buffer_m=80.0,
                                   cache_tag=f"transfer_{target_region}", use_cache=True)
    val = build_region_samples(target_region, "val", counts={k: max(8, v // 3) for k, v in counts.items()},
                               val_box=vb, buffer_m=80.0, seed=int(kwargs.get("seed", 0)) + 2,
                               cache_tag=f"transfer_{target_region}", use_cache=True)
    support, sup_align = align_samples_domains(support, pbmin, pbmax, mode="translate")
    val, val_align = align_samples_domains(val, pbmin, pbmax, mode="translate")
    target = None; target_align = None
    if source_region and str(source_region) != str(target_region):
        try:
            tr = build_region_samples(str(source_region), "val",
                                      counts={k: max(8, v // 4) for k, v in counts.items()},
                                      val_box=vb, buffer_m=80.0, seed=int(kwargs.get("seed", 0)) + 3,
                                      cache_tag=f"transfer_{source_region}", use_cache=True)
            target, target_align = align_samples_domains(tr, pbmin, pbmax, mode="translate")
        except Exception as exc:
            target_align = {"error": str(exc)}
    res = few_shot_adapt(base_model, support, val, target=target, **kwargs)
    res["metrics"].update({
        "adapted_target_region": target_region,
        "held_out_block_local": list(vb),
        "support_alignment": sup_align, "val_alignment": val_align,
        "target_alignment": target_align,
        "geographic_split": "support excludes held-out block + buffer; val lies inside held-out block; target is a different region if supplied",
    })
    return res
