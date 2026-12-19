"""Evolutionary training engine: population management, gradient training of
individuals, objective computation (accuracy, topology, complexity, size,
inference cost, catastrophic-regression constraints), NSGA-II selection with
novelty, Pareto archive, champions, generation checkpoints, safe stop/resume,
lineage and deterministic reruns."""

from __future__ import annotations

import copy
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..config import ProjectPaths, canonical_json, config_hash, new_run_dir, read_json, write_json
from ..datasets.groundtruth import SampleSet, domain_box_for_heightfield
from ..datasets.prepare import load_region
from ..evaluation.data import get_train_val_samples, small_evolution_samples
from ..export.tslm import export_model
from ..grammar.fit import build_terrain_graph, fit_graph
from ..grammar.graph import SdfGraph
from ..grammar.library import MacroLibrary
from ..logging_util import get_logger, timed
from ..models.hybrid import HybridModel
from ..models.neural_sdf import NeuralSdf, merge_neural_config
from ..models.symbolic import SymbolicModel
from ..topology.metrics import topology_of_field
from ..export.tslm import eval_tslm
from ..training.losses import LossConfig
from ..training.metrics import eval_model, evaluate_samples
from ..training.sampler import Sampler
from ..training.trainer import Trainer, sample_val_metric
from .genome import Genome, validate_genome
from .operators import crossover_genomes, mutate_genome
from .pareto import ArchiveEntry, ParetoArchive, fast_non_dominated_sort, nsga2_select

log = get_logger("evolution")

OBJECTIVE_NAMES = [
    "val_mae_m", "topology_violations", "graph_nodes", "serialized_kb",
    "inference_us_per_point", "constraint_violations",
]

# Additional objectives supported by the evaluator.  All are minimised (for
# preservation scores the complement ``geological_feature_error = 1 - score``
# is used so Pareto dominance and champion selection remain consistent).
EXTENDED_OBJECTIVE_NAMES = [
    "volumetric_sdf_error", "normal_angle_deg", "serialized_bytes", "parameter_count",
    "generalisation_error", "cross_region_generalisation",
    "geological_feature_error", "geological_feature_preservation",
    "gpu_inference_cost", "lod_transition_error", "uncertainty",
    "naturalness_error", "spectral_consistency_error", "hydrological_consistency_error",
    "model_memory_kb",
]
SUPPORTED_OBJECTIVES = list(dict.fromkeys(OBJECTIVE_NAMES + EXTENDED_OBJECTIVE_NAMES))
CALLBACK_OBJECTIVES = ("gpu_inference_cost", "lod_transition_error", "uncertainty")

DEFAULT_LIMITS = {"max_graph_nodes": 48, "max_graph_parameters": 350}


def _reference_topology(region_id: str, dims: tuple[int, int, int]):
    hf = load_region(region_id)
    dmin, dmax = domain_box_for_heightfield(hf)

    def solid_field(pts: np.ndarray) -> np.ndarray:
        return pts[:, 1] - hf.sample(pts[:, 0], pts[:, 2])

    topo = topology_of_field(solid_field, dmin, dmax, dims)
    return topo, dmin, dmax


class EvolutionEngine:
    def __init__(self, config: dict[str, Any], run_dir: str | Path | None = None,
                 resume: bool = False):
        self.config = copy.deepcopy(config)
        self.cfg = config
        self.limits = dict(DEFAULT_LIMITS)
        self.limits.update(config.get("limits", {}))
        self.population_size = int(config.get("population_size", 6))
        self.generations = int(config.get("generations", 3))
        self.elitism = int(config.get("elitism", 1))
        self.seed = int(config.get("seed", 0))
        self.objectives = list(config.get("objectives", OBJECTIVE_NAMES))
        unknown = [o for o in self.objectives if o not in SUPPORTED_OBJECTIVES]
        if unknown:
            raise ValueError(f"unsupported objective(s): {unknown}; supported: {SUPPORTED_OBJECTIVES}")
        self.progressive = dict(config.get("progressive", {"enabled": False}))
        self.progressive_stats = {"screen": 0, "medium": 0, "full": 0}
        self.extra_objective_measure = None  # optional callable(model, genome, metrics) -> dict
        self._ref_topology_by_dims: dict[tuple[int, int, int], dict[str, Any]] = {}
        self._feature_ref = None
        self._feature_weights_train = None
        self.cross_region_id = str(config.get("generalisation_region", "madeira_west"))
        self._need_feature_objective = any(
            o in ("geological_feature_error", "geological_feature_preservation") for o in self.objectives)
        self.mutation_rate = float(config.get("mutation_rate", 0.7))
        self.crossover_rate = float(config.get("crossover_rate", 0.3))
        self.topology_dims = tuple(int(v) for v in config.get("topology_dims", [12, 6, 12]))
        self.region_id = config.get("region", "madeira_central")
        self.stop_file = config.get("stop_file")

        if run_dir is not None:
            self.run_dir = Path(run_dir)
        elif resume and config.get("resume_dir"):
            self.run_dir = Path(config["resume_dir"])
        elif resume:
            latest = self._latest_run_dir(config.get("name", "evolution"))
            if latest is None:
                raise FileNotFoundError("no previous evolution run directory found to resume")
            self.run_dir = latest
        else:
            base = ProjectPaths().results_dir / config.get("name", "evolution")
            self.run_dir = new_run_dir(base)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "generations").mkdir(exist_ok=True)
        (self.run_dir / "models").mkdir(exist_ok=True)

        self.archive = ParetoArchive(self.objectives)
        self.population: list[Genome] = []
        self.population_metrics: dict[str, dict[str, Any]] = {}
        self.region_ledger: dict[str, float] = {}
        self.history: list[dict[str, Any]] = []
        self.generation = 0
        self.rng = np.random.default_rng(self.seed)
        self.library = MacroLibrary()
        self.resumed = False
        self._ref_topology = None
        self._domain = None
        self._train: SampleSet | None = None
        self._val: SampleSet | None = None
        self._probe_points: np.ndarray | None = None
        self._elapsed = 0.0
        if resume:
            self.load_state()

    # ---- directories -----------------------------------------------------
    def _latest_run_dir(self, name: str):
        base = ProjectPaths().results_dir / name
        if not base.exists():
            return None
        runs = sorted([p for p in base.iterdir() if p.is_dir() and (p / "generations").exists()])
        return runs[-1] if runs else None

    def _write_state(self, generation: int) -> Path:
        gdir = self.run_dir / "generations" / f"gen_{generation:04d}"
        gdir.mkdir(parents=True, exist_ok=True)
        state = {
            "generation": generation,
            "config": self.config,
            "config_hash": config_hash(self.config),
            "population": [g.to_dict() for g in self.population],
            "population_metrics": self.population_metrics,
            "archive": self.archive.to_dict(),
            "region_ledger": self.region_ledger,
            "history": self.history,
            "rng_state": self.rng.bit_generator.state,
            "elapsed_seconds": self._elapsed,
            "progressive_stats": self.progressive_stats,
            "saved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        write_json(gdir / "state.json", state)
        # champions snapshot
        champs = self.archive.champions()
        write_json(gdir / "champions.json", {
            "generation": generation,
            "champions": {k: {"id": v.id, "objectives": v.objectives, "metrics": v.metrics,
                              "model_path": v.model_path, "genome": v.genome}
                          for k, v in champs.items()},
        })
        return gdir

    def load_state(self, generation: int | None = None) -> None:
        dirs = sorted((self.run_dir / "generations").glob("gen_*"))
        if not dirs:
            raise FileNotFoundError("no generation checkpoints to resume from")
        if generation is None:
            gdir = dirs[-1]
        else:
            gdir = self.run_dir / "generations" / f"gen_{int(generation):04d}"
        state = read_json(gdir / "state.json")
        self.generation = int(state["generation"])
        self.population = [Genome.from_dict(g) for g in state["population"]]
        self.population_metrics = state.get("population_metrics", {})
        self.archive = ParetoArchive.from_dict(state["archive"])
        self.region_ledger = {str(k): float(v) for k, v in state.get("region_ledger", {}).items()}
        self.history = state.get("history", [])
        self.rng = np.random.default_rng()
        self.rng.bit_generator.state = state["rng_state"]
        self._elapsed = float(state.get("elapsed_seconds", 0.0))
        if isinstance(state.get("progressive_stats"), dict):
            self.progressive_stats.update(state["progressive_stats"])
        self.resumed = True
        log.info("resumed from %s (generation %d, archive %d entries)", gdir, self.generation,
                 len(self.archive.entries))

    def set_extra_objective_measure(self, fn) -> None:
        """Register a callable(model, genome, metrics) -> dict for optional
        objective measurements not available from the default evaluator
        (gpu_inference_cost, lod_transition_error, uncertainty)."""
        self.extra_objective_measure = fn

    def _reference_topology_for(self, dims: tuple[int, int, int]) -> dict[str, Any]:
        dims = tuple(int(v) for v in dims)
        if dims not in self._ref_topology_by_dims:
            topo, _, _ = _reference_topology(self.region_id, dims)
            self._ref_topology_by_dims[dims] = topo
        return self._ref_topology_by_dims[dims]

    def _feature_reference(self):
        if self._feature_ref is None:
            from ..lod.hierarchy import build_feature_reference
            vb = tuple(self.cfg.get("val_box_local", [2550.0, 2550.0, 3450.0, 3450.0]))
            self._feature_ref = build_feature_reference(
                self.region_id, n_columns=int(self.cfg.get("feature_objective_columns", 120)),
                seed=int(self.cfg.get("seed", 0)), exclude_box_local=vb, exclude_buffer_m=100.0)
        return self._feature_ref

    def _feature_score(self, model) -> dict[str, Any] | None:
        try:
            from ..lod.hierarchy import evaluate_feature_preservation
            ref = self._feature_reference()
            dmin, dmax = self._domain
            return evaluate_feature_preservation(model, ref, float(dmin[1]), float(dmax[1]))
        except Exception as exc:  # pragma: no cover - missing region features
            log.warning("feature preservation evaluation unavailable: %s", exc)
            return None

    def _resolve_objective_value(self, name: str, m: dict[str, Any], genome: Genome) -> float:
        if name == "val_mae_m":
            value = m.get("val_mae_m")
        elif name == "topology_violations":
            value = m.get("topology_violations")
        elif name == "graph_nodes":
            value = m.get("graph_nodes")
        elif name == "serialized_kb":
            value = m.get("serialized_kb", m.get("serialized_bytes", 0.0) / 1024.0)
        elif name == "serialized_bytes":
            value = m.get("serialized_bytes")
        elif name == "inference_us_per_point":
            value = m.get("inference_us_per_point")
        elif name == "constraint_violations":
            value = len(m.get("constraint_violations", []))
        elif name == "volumetric_sdf_error":
            value = m.get("volumetric_sdf_error", m.get("val_rmse_m"))
        elif name == "normal_angle_deg":
            value = m.get("val_normal_angle_deg", m.get("normal_angle_deg"))
        elif name == "parameter_count":
            value = m.get("parameter_count")
        elif name == "generalisation_error":
            value = m.get("generalisation_error")
        elif name == "cross_region_generalisation":
            value = m.get("cross_region_generalisation")
        elif name == "geological_feature_error":
            value = m.get("geological_feature_error", 1.0)
        elif name == "geological_feature_preservation":
            # minimised complement of the preservation score
            value = m.get("geological_feature_error", 1.0)
        elif name == "gpu_inference_cost":
            value = m.get("gpu_inference_cost", m.get("gpu_inference_cost_us"))
        elif name == "lod_transition_error":
            value = m.get("lod_transition_error", m.get("lod_transition_error_m"))
        elif name == "uncertainty":
            value = m.get("uncertainty", m.get("uncertainty_m"))
        elif name == "naturalness_error":
            value = m.get("naturalness_error")
        elif name == "spectral_consistency_error":
            value = m.get("spectral_consistency_error")
        elif name == "hydrological_consistency_error":
            value = m.get("hydrological_consistency_error")
        elif name == "model_memory_kb":
            value = m.get("model_memory_kb", float(m.get("parameter_count", 0)) * 4.0 / 1024.0)
        else:
            raise ValueError(f"unsupported objective: {name}")
        if value is None:
            if name in CALLBACK_OBJECTIVES and self.extra_objective_measure is None:
                raise RuntimeError(
                    f"objective '{name}' requires a measurement callback; call engine.set_extra_objective_measure(...)")
            raise ValueError(f"objective '{name}' has no measured value")
        v = float(value)
        if not math.isfinite(v):
            # NaN normal angle etc: use a large finite penalty and record the raw NaN
            return 1.0e6
        return v

    def _assemble_objectives(self, m: dict[str, Any], genome: Genome) -> None:
        old = {
            "val_mae_m": m["val_mae_m"],
            "topology_violations": m["topology_violations"],
            "graph_nodes": m["graph_nodes"],
            "serialized_kb": m["serialized_bytes"] / 1024.0,
            "inference_us_per_point": m["inference_us_per_point"],
            "constraint_violations": len(m["constraint_violations"]),
        }
        all_metrics = dict(old)
        all_metrics.update({
            "volumetric_sdf_error": float(m.get("volumetric_sdf_error", m.get("val_rmse_m", float("nan")))),
            "normal_angle_deg": float(m.get("val_normal_angle_deg", float("nan"))),
            "serialized_bytes": int(m.get("serialized_bytes", 0)),
            "parameter_count": int(m.get("parameter_count", 0)),
            "generalisation_error": float(m.get("generalisation_error", float("nan"))),
            "cross_region_generalisation": m.get("cross_region_generalisation"),
            "geological_feature_error": float(m.get("geological_feature_error", 1.0)),
            "geological_feature_preservation": float(1.0 - m.get("geological_feature_error", 1.0)),
            "gpu_inference_cost": m.get("gpu_inference_cost", m.get("gpu_inference_cost_us")),
            "lod_transition_error": m.get("lod_transition_error", m.get("lod_transition_error_m")),
            "uncertainty": m.get("uncertainty", m.get("uncertainty_m")),
            "naturalness_error": m.get("naturalness_error"),
            "spectral_consistency_error": m.get("spectral_consistency_error"),
            "hydrological_consistency_error": m.get("hydrological_consistency_error"),
            "model_memory_kb": float(m.get("parameter_count", 0)) * 4.0 / 1024.0,
        })
        m["model_memory_kb"] = all_metrics["model_memory_kb"]
        m["objectives"] = all_metrics
        m["objective_vector"] = [self._resolve_objective_value(name, m, genome) for name in self.objectives]
        m["objective_names"] = list(self.objectives)
        m["objective_notes"] = {
            "volumetric_sdf_error": "held-out validation sample RMSE (volumetric SDF target error proxy)",
            "generalisation_error": "max spatial-quadrant weighted MAE on the held-out block inside the training region (spatial proxy)",
            "cross_region_generalisation": "zero-shot weighted MAE on samples from a different geographic region (not trained on it)",
            "geological_feature_error": "1 - critical feature preservation score (ridge/peak/derived water height tolerance)",
            "gpu_inference_cost/lod_transition_error/uncertainty": "only available when engine.set_extra_objective_measure provides them",
            "naturalness_error/spectral_consistency_error/hydrological_consistency_error": "coarse held-out-block Naturalness Score components; naturalness_error = 1 - mean available core component scores; inspect components independently",
            "model_memory_kb": "float32 parameter memory estimate = parameter_count * 4 bytes / 1024 (weights only, excludes runtime/octree buffers)",
        }

    # ---- data ------------------------------------------------------------
    def _prepare(self) -> None:
        if self._train is not None:
            return
        t0 = time.perf_counter()
        vb = tuple(self.cfg.get("val_box_local", [2550.0, 2550.0, 3450.0, 3450.0]))
        train, val = small_evolution_samples(self.region_id, val_box=vb,
                                             cache_tag=self.cfg.get("sample_cache_tag", "evolution_small"))
        # Optional cross-region training augmentation: concat samples from
        # additional regions in their shared local coordinate frame; the
        # held-out validation split remains the primary region's block.
        train_regions = list(self.cfg.get("train_regions", [self.region_id]))
        self._vertical_reference_info = {"primary_region": self.region_id}
        if len(train_regions) > 1:
            dmin_align = np.asarray(train.metadata["domain_min"], dtype=np.float64)
            dmax_align = np.asarray(train.metadata["domain_max"], dtype=np.float64)
            parts = [train]
            try:
                primary_v = load_region(self.region_id).metadata.get("vertical_reference")
            except Exception:
                primary_v = None
            extra_verticals = {}
            for extra_region in train_regions[1:]:
                if str(extra_region) == str(self.region_id):
                    continue
                tr_extra, _ = small_evolution_samples(
                    str(extra_region), val_box=vb,
                    cache_tag=self.cfg.get("generalisation_sample_cache_tag", "evolution_small"))
                try:
                    ev = load_region(str(extra_region)).metadata.get("vertical_reference")
                except Exception:
                    ev = None
                extra_verticals[str(extra_region)] = ev
                if (primary_v and ev and str(primary_v).strip().lower() != str(ev).strip().lower()
                        and not bool(self.cfg.get("allow_vertical_reference_mismatch", False))):
                    raise ValueError(
                        f"multi-region training would combine incompatible vertical references: "
                        f"{self.region_id}={primary_v!r}, {extra_region}={ev!r}; convert explicitly "
                        "or set allow_vertical_reference_mismatch=true to record/handle the uncertainty")
                align_mode = str(self.cfg.get("cross_region_alignment", "translate"))
                if align_mode != "none":
                    from ..datasets.groundtruth import align_samples_domains
                    tr_extra, _align_info = align_samples_domains(tr_extra, dmin_align, dmax_align, mode=align_mode)
                parts.append(tr_extra)
            self._vertical_reference_info.update({
                "primary_vertical_reference": primary_v,
                "region_vertical_references": extra_verticals,
                "allow_vertical_reference_mismatch": bool(self.cfg.get("allow_vertical_reference_mismatch", False)),
                "note": "no implicit vertical datum conversion is performed; mismatches require explicit handling",
            })
            if len(parts) > 1:
                train = SampleSet.concat(parts)
        self._train_regions = train_regions
        self._train = train
        self._val = val
        self._ref_topology, dmin, dmax = _reference_topology(self.region_id, self.topology_dims)
        self._domain = (dmin, dmax)
        # fixed probe points for inference timing
        rng = np.random.default_rng(12345)
        self._probe_points = dmin + rng.random((256, 3)) * (dmax - dmin)
        self._y_scale = float(dmax[1] - dmin[1])
        self._data_seconds = time.perf_counter() - t0
        log.info("evolution data ready: train=%d val=%d ref_topology components=%d cavities=%d tunnels=%d (%.1fs)",
                 len(train), len(val), self._ref_topology["components"], self._ref_topology["cavities"],
                 self._ref_topology["tunnels"], self._data_seconds)

    # ---- initial population ---------------------------------------------
    def _initial_genome(self, index: int) -> Genome:
        rng = np.random.default_rng(self.seed * 1000003 + index * 7919 + 17)
        hf = load_region(self.region_id)
        dmin, dmax = self._domain
        builder = {
            "n_ridges": int(rng.integers(1, 4)),
            "n_valleys": int(rng.integers(0, 3)),
            "patch_grid": [int(rng.integers(3, 6)), int(rng.integers(3, 6))],
            "use_channels": bool(rng.random() < 0.6),
            "smooth_k_ridge": float(rng.uniform(20.0, 80.0)),
            "smooth_k_valley": float(rng.uniform(10.0, 50.0)),
            "smooth_k_patch": float(rng.uniform(20.0, 100.0)),
            "seed": int(rng.integers(0, 1 << 20)),
        }
        graph = build_terrain_graph(hf, dmin, dmax, builder).to_dict()
        width = int(rng.choice([24, 32, 48, 64]))
        depth = int(rng.choice([2, 3]))
        nfreq = int(rng.integers(3, 6))
        neural = merge_neural_config({
            "encoding": "fourier",
            "fourier": {"num_frequencies": nfreq, "include_input": True, "sigma": 1.0, "axis_aligned": False, "seed": 0},
            "mlp": {"width": width, "depth_hidden": depth, "activation": str(rng.choice(["silu", "tanh"])), "final_scale": 1.0},
            "seed": int(rng.integers(0, 1 << 30)),
        })
        kind = "hybrid" if index < self.population_size - 1 else "symbolic"
        genome = Genome(
            id=f"g{0:02d}-i{index:02d}", generation=0, kind=kind, graph=graph, neural=neural,
            residual={"enabled": kind == "hybrid", "amplitude": float(rng.uniform(8.0, 45.0))},
            training={"steps": int(rng.choice([80, 110, 140])), "batch_size": 512, "lr": float(rng.uniform(0.004, 0.012)),
                      "lr_final_factor": 0.1, "weight_decay": 1e-4, "eval_every": 10000, "early_stopping_patience": 4},
            seed=int(rng.integers(0, 1 << 30)),
            loss={"lambda_sdf": 1.0, "lambda_eikonal": float(rng.uniform(0.03, 0.15)),
                  "lambda_normal": float(rng.uniform(0.03, 0.15)), "lambda_residual_amp": 0.0, "distance_scale": 100.0},
            sampling={"strategy": "mixed",
                      "mixture": {"uniform": 0.35, "surface": 0.25, "error": 0.20, "uncertainty": 0.10, "feature": 0.10},
                      "error_power": 2.0},
        )
        return genome

    # ---- individual training / evaluation --------------------------------
    def train_genome(self, genome: Genome) -> tuple[Any, dict[str, Any]]:
        """Build and train the candidate model with gradient descent."""
        train, val = self._train, self._val
        dmin, dmax = self._domain
        t0 = time.perf_counter()
        info: dict[str, Any] = {"gradient_steps": 0, "graph_fit_seconds": 0.0, "nn_train_seconds": 0.0}
        graph = None
        base = None
        if genome.kind in ("symbolic", "hybrid"):
            if not genome.graph:
                raise ValueError("genome has no graph")
            g = SdfGraph.from_dict(genome.graph)
            problems = g.validate()
            if problems:
                raise ValueError("invalid graph: " + "; ".join(problems[:3]))
            gfit_cfg = {
                "steps": int(self.cfg.get("graph_fit_steps", 40)),
                "max_points": int(self.cfg.get("graph_fit_points", 450)),
                "lr": float(self.cfg.get("graph_fit_lr", 0.06)),
                "eval_every": int(self.cfg.get("graph_fit_steps", 40)),
                "seed": int(genome.seed) % 100000,
            }
            tg = time.perf_counter()
            res = fit_graph(g, train, None, gfit_cfg)
            info["graph_fit_seconds"] = time.perf_counter() - tg
            graph = res["graph"]
            info["gradient_steps"] += int(gfit_cfg["steps"])
            base = SymbolicModel(graph, dmin, dmax)
        model: Any = base
        if genome.kind == "hybrid" and genome.residual.get("enabled", True) and float(genome.residual.get("amplitude", 0.0)) > 0:
            ncfg = merge_neural_config(genome.neural)
            ncfg["residual"] = {"enabled": True, "amplitude": float(genome.residual["amplitude"])}
            residual = NeuralSdf(ncfg, dmin, dmax)
            model = HybridModel(base, residual)
            loss_cfg = LossConfig.from_dict(genome.loss)
            tr_cfg = dict(genome.training)
            trainer = Trainer(model, loss_cfg, {
                "lr": tr_cfg.get("lr", 0.008), "lr_final_factor": tr_cfg.get("lr_final_factor", 0.1),
                "schedule": "cosine", "weight_decay": tr_cfg.get("weight_decay", 1e-4), "grad_clip": 20.0,
                "decay_start_fraction": 0.15,
            }, seed=int(genome.seed) % 100000)
            sampler = Sampler(train, strategy=genome.sampling.get("strategy", "mixed"),
                              seed=int(genome.seed) % 99991 + 5,
                              mixture=genome.sampling.get("mixture"),
                              error_power=float(genome.sampling.get("error_power", 2.0)))
            tn = time.perf_counter()
            trainer.train_steps(
                sampler, n_steps=int(tr_cfg.get("steps", 100)), total_steps=int(tr_cfg.get("steps", 100)),
                val_fn=sample_val_metric(model, val, max_points=700, seed=3),
                eval_every=int(tr_cfg.get("eval_every", 10000)),
                batch_size=int(tr_cfg.get("batch_size", 512)), log_every=0,
            )
            trainer.restore_best()
            info["nn_train_seconds"] = time.perf_counter() - tn
            info["gradient_steps"] += int(tr_cfg.get("steps", 100))
        elif genome.kind == "neural":
            ncfg = merge_neural_config(genome.neural)
            ncfg["residual"] = {"enabled": False, "amplitude": 0.0}
            model = NeuralSdf(ncfg, dmin, dmax)
            loss_cfg = LossConfig.from_dict(genome.loss)
            tr_cfg = dict(genome.training)
            trainer = Trainer(model, loss_cfg, {
                "lr": tr_cfg.get("lr", 0.008), "lr_final_factor": tr_cfg.get("lr_final_factor", 0.1),
                "schedule": "cosine", "weight_decay": tr_cfg.get("weight_decay", 1e-4), "grad_clip": 20.0,
                "decay_start_fraction": 0.15,
            }, seed=int(genome.seed) % 100000)
            sampler = Sampler(train, strategy=genome.sampling.get("strategy", "mixed"),
                              seed=int(genome.seed) % 99991 + 5,
                              mixture=genome.sampling.get("mixture"),
                              error_power=float(genome.sampling.get("error_power", 2.0)))
            trainer.train_steps(
                sampler, n_steps=int(tr_cfg.get("steps", 100)), total_steps=int(tr_cfg.get("steps", 100)),
                val_fn=sample_val_metric(model, val, max_points=700, seed=3),
                eval_every=int(tr_cfg.get("eval_every", 10000)),
                batch_size=int(tr_cfg.get("batch_size", 512)), log_every=0,
            )
            trainer.restore_best()
            info["gradient_steps"] += int(tr_cfg.get("steps", 100))
        if model is None:
            raise ValueError("genome produced no model")
        # Optional trained-ensemble members for uncertainty estimation.
        ensemble_size = int(self.cfg.get("ensemble_size", 1))
        if ensemble_size > 1 and getattr(model, "kind", "") in ("neural_mlp", "hybrid"):
            members: list[Any] = []
            for k in range(1, ensemble_size):
                try:
                    members.append(self._train_extra_member(genome, graph, dmin, dmax, k))
                except Exception as exc:
                    log.warning("ensemble member %d training failed for %s: %s", k, genome.id, exc)
            if members:
                info["ensemble_models"] = members
        info["train_seconds"] = time.perf_counter() - t0
        return model, info

    def _train_extra_member(self, genome: Genome, graph, dmin, dmax, k: int):
        """Train one additional ensemble member with an independent seed."""
        train, val = self._train, self._val
        ncfg = merge_neural_config(genome.neural)
        ncfg["seed"] = int(genome.seed) + 7919 * int(k)
        if isinstance(ncfg.get("fourier"), dict):
            ncfg["fourier"]["seed"] = int(ncfg["fourier"].get("seed", 0)) + 131 * int(k)
        tr_cfg = dict(genome.training)
        loss_cfg = LossConfig.from_dict(genome.loss)
        base = None
        if genome.kind == "hybrid":
            if graph is None:
                raise ValueError("hybrid ensemble member requires a fitted graph")
            amp = float(genome.residual.get("amplitude", 0.0))
            if amp <= 0:
                raise ValueError("hybrid ensemble member requires positive residual amplitude")
            ncfg["residual"] = {"enabled": True, "amplitude": amp}
            base = SymbolicModel(SdfGraph.from_dict(graph.to_dict()), dmin, dmax)
            member: Any = HybridModel(base, NeuralSdf(ncfg, dmin, dmax))
        else:
            ncfg["residual"] = {"enabled": False, "amplitude": 0.0}
            member = NeuralSdf(ncfg, dmin, dmax)
        trainer = Trainer(member, loss_cfg, {
            "lr": tr_cfg.get("lr", 0.008), "lr_final_factor": tr_cfg.get("lr_final_factor", 0.1),
            "schedule": "cosine", "weight_decay": tr_cfg.get("weight_decay", 1e-4), "grad_clip": 20.0,
            "decay_start_fraction": 0.15,
        }, seed=(int(genome.seed) + 7919 * int(k)) % 100000)
        sampler = Sampler(train, strategy=genome.sampling.get("strategy", "mixed"),
                          seed=(int(genome.seed) + 101 * int(k)) % 99991 + 5,
                          mixture=genome.sampling.get("mixture"),
                          error_power=float(genome.sampling.get("error_power", 2.0)))
        steps = int(tr_cfg.get("steps", 100))
        trainer.train_steps(
            sampler, n_steps=steps, total_steps=steps,
            val_fn=sample_val_metric(member, val, max_points=700, seed=3),
            eval_every=int(tr_cfg.get("eval_every", 10000)),
            batch_size=int(tr_cfg.get("batch_size", 512)), log_every=0,
        )
        trainer.restore_best()
        return member

    def _training_feature_weights(self):
        if self._feature_weights_train is None and self._train is not None:
            try:
                from ..datasets.prepare import load_region
                from ..lod.hierarchy import spatial_feature_sample_weights
                hf = load_region(self.region_id)
                self._feature_weights_train = spatial_feature_sample_weights(hf, self._train)
            except Exception as exc:
                log.warning("could not compute training feature weights: %s", exc)
                self._feature_weights_train = None
        return self._feature_weights_train

    def _measure_builtin_objectives(self, model: Any, genome: Genome, model_path: Path | None,
                                    val_points: np.ndarray, val_residuals: np.ndarray,
                                    m: dict[str, Any], ensemble_models: list[Any] | None = None) -> None:
        need = set(self.objectives)
        if "cross_region_generalisation" in need:
            try:
                from ..evaluation.objectives import measure_cross_region_generalisation
                res = measure_cross_region_generalisation(
                    model, self.cross_region_id,
                    max_points=int(self.cfg.get("cross_region_samples", 300)),
                    align=str(self.cfg.get("cross_region_alignment", "translate")))
                m.update(res)
            except Exception as exc:
                log.warning("cross-region generalisation measurement failed: %s", exc)
                m["cross_region_generalisation_error"] = str(exc)
        if "lod_transition_error" in need:
            try:
                from ..evaluation.objectives import measure_lod_transition_error
                res = measure_lod_transition_error(
                    model, self._train, self._val,
                    config=self.cfg.get("lod_objective_config"),
                    feature_weights=self._training_feature_weights())
                m.update(res)
            except Exception as exc:
                log.warning("LoD transition objective measurement failed: %s", exc)
                m["lod_transition_error_error"] = str(exc)
        if any(o in need for o in ("naturalness_error", "spectral_consistency_error", "hydrological_consistency_error")):
            try:
                from ..evaluation.objectives import measure_model_naturalness
                res = measure_model_naturalness(
                    model, self.region_id,
                    nx=int(self.cfg.get("naturalness_grid", 12)),
                    nz=int(self.cfg.get("naturalness_grid", 12)),
                    include_topology=bool(self.cfg.get("naturalness_topology", False)),
                    levels=int(self.cfg.get("naturalness_levels", 72)),
                    iters=int(self.cfg.get("naturalness_iters", 16)))
                m.update({k: v for k, v in res.items() if k != "error"})
                if "error" in res:
                    m["naturalness_measurement_note"] = res["error"]
            except Exception as exc:
                log.warning("Naturalness objective measurement failed: %s", exc)
                m["naturalness_measurement_error"] = str(exc)
        if "uncertainty" in need:
            try:
                if ensemble_models:
                    from ..training.uncertainty import trained_ensemble_uncertainty
                    max_pts = 384
                    p = np.asarray(val_points, dtype=np.float64)
                    resids = np.asarray(val_residuals, dtype=np.float64)
                    if p.shape[0] > max_pts:
                        sel = np.linspace(0, p.shape[0] - 1, max_pts).astype(int)
                        p, resids = p[sel], resids[sel]
                    preds = [eval_model(model, p)] + [eval_model(mem, p) for mem in ensemble_models]
                    res = trained_ensemble_uncertainty(
                        np.stack(preds, axis=0), resids,
                        target_coverage=float(self.cfg.get("uncertainty_target_coverage", 0.9)))
                elif model_path is not None:
                    from ..training.uncertainty import calibrated_ensemble_uncertainty
                    res = calibrated_ensemble_uncertainty(
                        str(model_path), val_points, val_residuals,
                        k=int(self.cfg.get("uncertainty_ensemble_members", 3)),
                        target_coverage=float(self.cfg.get("uncertainty_target_coverage", 0.9)),
                        perturbation=float(self.cfg.get("uncertainty_perturbation", 0.01)),
                        seed=int(genome.seed) + 5)
                else:
                    res = None
                if res is not None:
                    m["uncertainty_m"] = res["uncertainty_m"]
                    m["uncertainty_calibration"] = res
            except Exception as exc:
                log.warning("uncertainty objective measurement failed: %s", exc)
                m["uncertainty_error"] = str(exc)
        if "gpu_inference_cost" in need and model_path is not None:
            try:
                from ..evaluation.objectives import measure_gpu_inference_cost
                res = measure_gpu_inference_cost(
                    model_path, points=int(self.cfg.get("gpu_objective_points", 1024)),
                    repeats=int(self.cfg.get("gpu_objective_repeats", 3)))
                m["gpu_inference_cost"] = res["gpu_inference_cost"]
                m["gpu_inference_cost_measurement"] = res
            except Exception as exc:
                log.warning("GPU cost objective measurement failed: %s", exc)
                m["gpu_inference_cost_error"] = str(exc)

    def _evaluate_model_core(self, genome: Genome, model: Any, info: dict[str, Any], *,
                             sample_limit: int, topo_dims: tuple[int, int, int],
                             stage: str = "full", export_model_flag: bool = True) -> dict[str, Any]:
        """Evaluate a trained candidate at a requested progressive stage."""
        t0 = time.perf_counter()
        val = self._val
        sm = evaluate_samples(model, val, max_points=sample_limit, seed=7)
        dmin, dmax = self._domain
        topo = topology_of_field(lambda p: eval_model(model, p), dmin, dmax, topo_dims)
        ref = (self._ref_topology if tuple(topo_dims) == tuple(self.topology_dims)
               else self._reference_topology_for(tuple(topo_dims)))
        topo_viol = (abs(topo["components"] - ref["components"]) + abs(topo["cavities"] - ref["cavities"]) +
                     abs(topo["tunnels"] - ref["tunnels"]))
        # regional errors (4 quadrants in x,z) vs. ledger
        pts = val.points
        w = val.weights().astype(np.float64)
        pred = eval_model(model, pts)
        err = np.abs(pred - val.targets)
        cx = 0.5 * (dmin[0] + dmax[0]); cz = 0.5 * (dmin[2] + dmax[2])
        region_errors: dict[str, float] = {}
        for qname, mask in [
            ("q0", (pts[:, 0] < cx) & (pts[:, 2] < cz)), ("q1", (pts[:, 0] >= cx) & (pts[:, 2] < cz)),
            ("q2", (pts[:, 0] < cx) & (pts[:, 2] >= cz)), ("q3", (pts[:, 0] >= cx) & (pts[:, 2] >= cz)),
        ]:
            m = mask & (w > 0)
            region_errors[qname] = float(np.sum(w[m] * err[m]) / max(w[m].sum(), 1e-12)) if m.any() else float("nan")
        finite_regions = [e for e in region_errors.values() if np.isfinite(e)]
        generalisation_error = float(max(finite_regions)) if finite_regions else float("nan")
        new_region = []
        for q, e in region_errors.items():
            if not np.isfinite(e):
                continue
            if q in self.region_ledger and e > 1.25 * self.region_ledger[q] and self.region_ledger[q] > 0:
                new_region.append(q)
        constraints: list[str] = []
        if topo_viol > 0:
            constraints.append(f"topology_violation:{topo_viol}")
        for q in new_region:
            constraints.append(f"regional_regression:{q}")
        # inference timing (configurable repeats)
        probe = self._probe_points
        repeats = max(1, int(self.cfg.get("inference_timing_repeats", 2)))
        t1 = time.perf_counter()
        for _ in range(repeats):
            eval_model(model, probe)
        inf_ms = (time.perf_counter() - t1) / repeats * 1000.0
        inference_us = inf_ms * 1000.0 / probe.shape[0]
        complexity = {"graph_nodes": 0, "graph_parameters": 0, "neural_parameters": 0}
        if getattr(model, "kind", None) in ("symbolic_graph", "hybrid"):
            graph = model.base.graph if hasattr(model, "base") else model.graph
            c = graph.complexity()
            complexity["graph_nodes"] = int(c["nodes"])
            complexity["graph_parameters"] = int(c["parameters"])
        if hasattr(model, "residual"):
            complexity["neural_parameters"] = int(model.residual.num_parameters())
        elif hasattr(model, "num_parameters") and getattr(model, "kind", "") == "neural_mlp":
            complexity["neural_parameters"] = int(model.num_parameters())
        total_params = complexity["graph_parameters"] + complexity["neural_parameters"]
        # optional geological feature preservation objective
        feature_metrics: dict[str, Any] | None = None
        if self._need_feature_objective or bool(self.cfg.get("compute_feature_metrics", False)):
            feature_metrics = self._feature_score(model)
        extra = {
            "training": {"genome": genome.to_dict(), "gradient_steps": info["gradient_steps"]},
            "validation_metrics": {"val_weighted_mae_m": sm.get("weighted_mae_m"), "val_mae_m": sm.get("mae_m"),
                                   "surface_mae_m": sm.get("surface_mae_m"), "topology_violations": int(topo_viol)},
            "dataset_provenance": {"region": self.region_id, "split": "internal held-out block",
                                   "val_box_local": val.metadata.get("val_box_local")},
        }
        model_path = self.run_dir / "models" / f"{genome.id}.tslm"
        model_bytes: int | None = None
        if export_model_flag:
            export_model(model, model_path, genome.id, extra)
            model_bytes = model_path.stat().st_size
        m: dict[str, Any] = {
            "id": genome.id,
            "stage": stage,
            "screening_stage": stage,
            "val_mae_m": float(sm.get("weighted_mae_m", sm["mae_m"])),
            "val_mae_unweighted_m": float(sm["mae_m"]),
            "val_surface_mae_m": float(sm.get("surface_mae_m", float("nan"))),
            "val_rmse_m": float(sm["rmse_m"]),
            "val_normal_angle_deg": float(sm.get("normal_angle_mean_deg", float("nan"))),
            "val_eikonal_residual": float(sm.get("eikonal_residual_mean", float("nan"))),
            "val_grad_norm_mean": float(sm.get("grad_norm_mean", float("nan"))),
            "volumetric_sdf_error": float(sm["rmse_m"]),
            "topology_violations": int(topo_viol),
            "topology_dims": [int(v) for v in topo_dims],
            "topology": {"components": topo["components"], "cavities": topo["cavities"],
                         "euler": topo["euler_characteristic"], "tunnels": topo["tunnels"]},
            "reference_topology": {"components": ref["components"], "cavities": ref["cavities"],
                                   "euler": ref["euler_characteristic"], "tunnels": ref["tunnels"]},
            "topology_preserved": bool(topo_viol == 0),
            "region_errors": region_errors,
            "generalisation_error": generalisation_error,
            "generalisation_note": "max spatial-quadrant weighted MAE on the held-out block inside the region; not cross-region transfer",
            "constraint_violations": constraints,
            "graph_nodes": complexity["graph_nodes"],
            "graph_parameters": complexity["graph_parameters"],
            "neural_parameters": complexity["neural_parameters"],
            "parameter_count": int(total_params),
            "serialized_bytes": int(model_bytes) if model_bytes is not None else 0,
            "inference_us_per_point": float(inference_us),
            "inference_repeats": repeats,
            "training_seconds": float(info["train_seconds"]),
            "gradient_steps": int(info["gradient_steps"]),
            "model_path": str(model_path) if model_bytes is not None else None,
            "structure_hash": (model.base.graph if hasattr(model, "base") else getattr(model, "graph", None)).structure_hash()
            if (hasattr(model, "base") or hasattr(model, "graph")) else genome_id_structure(genome),
            "train_seconds_breakdown": {
                "graph_fit": info["graph_fit_seconds"], "nn_train": info["nn_train_seconds"],
                "evaluate": time.perf_counter() - t0,
            },
            "model_kind": getattr(model, "kind", genome.kind),
            "representation": {
                "spatial": copy.deepcopy(genome.spatial),
                "hierarchical": copy.deepcopy(genome.hierarchical),
                "shared_components": len(genome.shared_components),
                "feature_components": len(genome.feature_components),
            },
        }
        if feature_metrics is not None:
            score = feature_metrics.get("critical_feature_preservation")
            if score is None:
                score = 0.0
            m["feature_metrics"] = feature_metrics
            m["geological_feature_preservation"] = float(score)
            m["geological_feature_error"] = float(1.0 - float(score))
        else:
            m["geological_feature_preservation"] = 0.0
            m["geological_feature_error"] = 1.0
        if any(o in ("cross_region_generalisation", "lod_transition_error", "uncertainty",
                     "gpu_inference_cost", "naturalness_error", "spectral_consistency_error",
                     "hydrological_consistency_error") for o in self.objectives):
            # residual array uses the same validation predictions computed above
            self._measure_builtin_objectives(model, genome, model_path if model_bytes is not None else None,
                                             pts.astype(np.float64), np.abs(pred - val.targets), m,
                                             ensemble_models=info.get("ensemble_models"))
        if self.extra_objective_measure is not None:
            try:
                extra_vals = self.extra_objective_measure(model, genome, m) or {}
                if isinstance(extra_vals, dict):
                    m.update(extra_vals)
            except Exception as exc:
                log.warning("extra objective measurement failed for %s: %s", genome.id, exc)
        self._assemble_objectives(m, genome)
        return m

    def evaluate_genome(self, genome: Genome) -> dict[str, Any]:
        """Train and fully score one candidate (default non-progressive path)."""
        model, info = self.train_genome(genome)
        return self._evaluate_model_core(genome, model, info, sample_limit=1500,
                                         topo_dims=self.topology_dims, stage="full",
                                         export_model_flag=True)

    def _screen_model(self, genome: Genome, model: Any, info: dict[str, Any]) -> dict[str, Any]:
        val = self._val
        screen_points = int(self.progressive.get("screen_samples", 300))
        sm = evaluate_samples(model, val, max_points=screen_points, seed=7)
        dims = tuple(int(v) for v in self.progressive.get("screen_topology_dims", [8, 4, 8]))
        ref = self._reference_topology_for(dims)
        topo = topology_of_field(lambda p: eval_model(model, p), self._domain[0], self._domain[1], dims)
        viol = (abs(topo["components"] - ref["components"]) + abs(topo["cavities"] - ref["cavities"]) +
                abs(topo["tunnels"] - ref["tunnels"]))
        return {"stage": "screen", "val_mae_m": float(sm.get("weighted_mae_m", sm["mae_m"])),
                "val_rmse_m": float(sm["rmse_m"]), "topology_violations": int(viol),
                "topology_dims": list(dims), "topology": {"components": topo["components"],
                "cavities": topo["cavities"], "euler": topo["euler_characteristic"], "tunnels": topo["tunnels"]},
                "seconds": float(info.get("train_seconds", 0.0))}

    def _promote_after_screen(self, genome: Genome, screen: dict[str, Any]) -> tuple[bool, list[str]]:
        """Decide whether a cheap screen warrants medium/full evaluation.

        Candidates with coarse topology changes, geological/shared/hierarchical
        representation features, novel structure hashes, or errors competitive
        with the archive are always promoted; low-cost screening therefore does
        not permanently discard candidates carrying fine-scale structure risk.
        """
        reasons: list[str] = []
        risk = False
        if int(screen.get("topology_violations", 0)) > 0:
            risk = True; reasons.append("coarse_topology_change")
        if genome.feature_components or genome.shared_components:
            risk = True; reasons.append("feature_or_shared_components")
        if bool((genome.hierarchical or {}).get("enabled", False)) or str((genome.spatial or {}).get("decomposition", "global")) == "tiled":
            risk = True; reasons.append("spatial_or_hierarchical_representation")
        struct = genome_id_structure(genome)
        arch_structs = {e.structure_hash for e in self.archive.entries.values() if e.structure_hash}
        if struct not in arch_structs:
            risk = True; reasons.append("novel_structure")
        if not self.archive.entries:
            risk = True; reasons.append("empty_archive")
        best_arch = min((float(e.metrics.get("val_mae_m", float("inf"))) for e in self.archive.entries.values()),
                        default=float("inf"))
        factor = float(self.progressive.get("screen_reject_factor", 3.0))
        if best_arch == float("inf") or float(screen.get("val_mae_m", float("inf"))) <= best_arch * factor:
            risk = True; reasons.append("competitive_with_archive")
        if bool(self.progressive.get("always_promote", False)):
            return True, reasons + ["always_promote"]
        if not risk:
            reasons.append("screened_strictly_dominated_duplicate")
        return bool(risk), reasons

    def _promote_after_medium(self, m: dict[str, Any], genome: Genome) -> tuple[bool, list[str]]:
        reasons: list[str] = []
        if int(m.get("topology_violations", 0)) > 0:
            return True, ["medium_topology_change"]
        if not self.archive.entries:
            return True, ["empty_archive"]
        arch_structs = {e.structure_hash for e in self.archive.entries.values() if e.structure_hash}
        if m.get("structure_hash") not in arch_structs:
            return True, ["novel_structure"]
        if genome.feature_components or genome.shared_components:
            return True, ["feature_or_shared_components"]
        best_arch = min((float(e.metrics.get("val_mae_m", float("inf"))) for e in self.archive.entries.values()),
                        default=float("inf"))
        factor = float(self.progressive.get("medium_reject_factor", 2.0))
        if float(m.get("val_mae_m", float("inf"))) <= best_arch * factor:
            return True, ["competitive_with_archive"]
        return False, ["medium_strictly_dominated_duplicate"]

    # ---- generation loop -------------------------------------------------
    def _archive_candidate(self, genome: Genome, m: dict[str, Any]) -> ArchiveEntry | None:
        self.population_metrics[genome.id] = m
        entry = ArchiveEntry(
            id=genome.id, genome=genome.to_dict(), objectives=list(m["objective_vector"]),
            objective_names=list(self.objectives), metrics=m, generation=genome.generation,
            model_path=m.get("model_path"), structure_hash=m.get("structure_hash"),
        )
        status = self.archive.update(entry)
        log.info("  %s: val_mae=%.2f m topo_viol=%d nodes=%d params=%d size=%.1f KB inf=%.2f us/pt constraints=%d -> archive %s",
                 genome.id, m["val_mae_m"], m["topology_violations"], m["graph_nodes"], m["parameter_count"],
                 m["serialized_bytes"] / 1024.0, m["inference_us_per_point"], len(m["constraint_violations"]), status)
        # update regional ledger only from non-violating candidates
        if not m["constraint_violations"]:
            for q, e in m["region_errors"].items():
                if np.isfinite(e):
                    self.region_ledger[q] = min(self.region_ledger.get(q, float("inf")), e)
        return entry if status in ("added", "replaced") else None

    def _eval_and_record(self, genome: Genome) -> ArchiveEntry | None:
        log.info("evaluating %s (gen %d, kind=%s)", genome.id, genome.generation, genome.kind)
        try:
            if bool(self.progressive.get("enabled", False)):
                model, info = self.train_genome(genome)
                screen = self._screen_model(genome, model, info)
                self.progressive_stats["screen"] += 1
                promote, reasons = self._promote_after_screen(genome, screen)
                if not promote:
                    m = {"id": genome.id, "stage": "screen", "screening_stage": "screen",
                         "screened_only": True, "failed": False, "early_stop_reasons": reasons,
                         "screen": screen, "val_mae_m": screen["val_mae_m"],
                         "topology_violations": screen["topology_violations"],
                         "training_seconds": float(info.get("train_seconds", 0.0))}
                    self.population_metrics[genome.id] = m
                    log.info("  %s screened only (stage=screen, val_mae=%.2f m, reasons=%s)",
                             genome.id, screen["val_mae_m"], ",".join(reasons))
                    return None
                medium_samples = int(self.progressive.get("medium_samples", 700))
                medium_dims = tuple(int(v) for v in self.progressive.get("medium_topology_dims", [16, 8, 16]))
                medium = self._evaluate_model_core(genome, model, info, sample_limit=medium_samples,
                                                   topo_dims=medium_dims, stage="medium",
                                                   export_model_flag=True)
                self.progressive_stats["medium"] += 1
                promote2, reasons2 = self._promote_after_medium(medium, genome)
                if not promote2:
                    medium["screened_only"] = True
                    medium["failed"] = False
                    medium["early_stop_reasons"] = reasons2
                    self.population_metrics[genome.id] = medium
                    log.info("  %s stopped at medium (val_mae=%.2f m, reasons=%s)",
                             genome.id, medium["val_mae_m"], ",".join(reasons2))
                    return None
                full_samples = int(self.cfg.get("eval_samples", 1500))
                m = self._evaluate_model_core(genome, model, info, sample_limit=full_samples,
                                              topo_dims=self.topology_dims, stage="full",
                                              export_model_flag=True)
                self.progressive_stats["full"] += 1
                m["promotion_reasons"] = {"screen": reasons, "medium": reasons2}
            else:
                m = self.evaluate_genome(genome)
        except Exception as exc:  # failed candidate must not kill the run
            log.error("candidate %s failed: %s", genome.id, exc)
            self.archive.record_failure(genome.id, genome.generation, repr(exc))
            self.population_metrics[genome.id] = {"id": genome.id, "failed": True, "error": str(exc)}
            return None
        return self._archive_candidate(genome, m)

    def _select_parents(self) -> list[int]:
        # rank population by objective vector (failed/screened-only candidates skipped)
        valid_idx = [i for i, g in enumerate(self.population)
                     if g.id in self.population_metrics
                     and not self.population_metrics[g.id].get("failed")
                     and not self.population_metrics[g.id].get("screened_only")
                     and "objective_vector" in self.population_metrics[g.id]]
        if not valid_idx:
            return list(range(len(self.population)))
        objs = [self.population_metrics[self.population[i].id]["objective_vector"] for i in valid_idx]
        structs = [self.population_metrics[self.population[i].id].get("structure_hash") for i in valid_idx]
        nov = self.archive.novelty_scores(objs, structure_hashes=structs)
        keep = nsga2_select(objs, max(1, len(valid_idx) // 2), novelty=nov, novelty_weight=0.1)
        return [valid_idx[k] for k in keep]

    def _new_generation(self, gen: int) -> list[Genome]:
        # elites: archive champions + top NSGA-II ranked population members (by stable id)
        elites: list[Genome] = []
        seen: set[str] = set()
        champs = self.archive.champions()
        for key in ("best_balanced", "max_accuracy", "max_compression", "fastest_inference", "best_topology"):
            e = champs.get(key)
            if e is not None and e.id not in seen:
                seen.add(e.id)
                elites.append(Genome.from_dict(e.genome).copy_with(new_id=e.id, generation=gen))
                if len(elites) >= max(self.elitism, 2):
                    break
        # keep stable ids for elites (so lineage and archive remain consistent)
        children: list[Genome] = list(elites[: max(self.elitism, 1)])
        parent_idx = self._select_parents()
        rng = self.rng
        counter = 0
        attempts = 0
        while len(children) < self.population_size and attempts < self.population_size * 20:
            attempts += 1
            if len(parent_idx) >= 2 and rng.random() < self.crossover_rate:
                ia, ib = rng.choice(parent_idx, size=2, replace=False)
                pa, pb = self.population[int(ia)], self.population[int(ib)]
                cid = f"g{gen:02d}-i{counter:02d}"
                child = crossover_genomes(pa, pb, rng, self.limits, cid)
                if child is not None:
                    child.generation = gen
                    child.id = cid
                    counter += 1
                    children.append(child)
                    continue
            ia = int(rng.choice(parent_idx))
            parent = self.population[ia]
            child = mutate_genome(parent, rng, *self._domain, self.limits, self.library)
            if child is None:
                continue
            child.generation = gen
            child.id = f"g{gen:02d}-i{counter:02d}"
            child.parent_ids = [parent.id]
            counter += 1
            children.append(child)
        # fill remaining slots with mutations of the best archive individual if needed
        guard = 0
        while len(children) < self.population_size and guard < 50:
            guard += 1
            base = Genome.from_dict(next(iter(self.archive.entries.values())).genome) if self.archive.entries else self._initial_genome(0)
            child = mutate_genome(base, rng, *self._domain, self.limits, self.library)
            if child is None:
                continue
            child.generation = gen
            child.id = f"g{gen:02d}-i{counter:02d}"
            child.parent_ids = [base.id]
            counter += 1
            children.append(child)
        return children[: self.population_size]

    def run(self) -> dict[str, Any]:
        if self.resumed:
            self._prepare()
            start_gen = self.generation + 1
            log.info("resuming evolution at generation %d (%d generations completed, %d archive entries)",
                     start_gen, self.generation, len(self.archive.entries))
        else:
            write_json(self.run_dir / "config_resolved.json", self.config)
            log.info("evolution run directory: %s", self.run_dir)
            self._prepare()
            self.population = [self._initial_genome(i) for i in range(self.population_size)]
            for g in self.population:
                self._eval_and_record(g)
            self._elapsed = self._data_seconds + sum(
                self.population_metrics.get(g.id, {}).get("training_seconds", 0.0) for g in self.population)
            self.generation = 0
            self._record_generation(0)
            self._write_state(0)
            start_gen = 1

        for gen in range(start_gen, self.generations):
            if self.stop_file and os.path.exists(self.stop_file):
                log.info("stop file present (%s): stopping safely before generation %d", self.stop_file, gen)
                break
            t0 = time.perf_counter()
            log.info("=== generation %d / %d ===", gen, self.generations - 1)
            self.population = self._new_generation(gen)
            for g in self.population:
                if g.id in self.population_metrics and not self.population_metrics[g.id].get("failed"):
                    # elite carried over: reuse metrics, still record in this generation's lineage
                    m = self.population_metrics[g.id]
                    log.info("elite %s carried over: val_mae=%.2f m", g.id, m["val_mae_m"])
                    continue
                self._eval_and_record(g)
            self._elapsed += time.perf_counter() - t0
            self.generation = gen
            self._record_generation(gen)
            self._write_state(gen)
            if self.stop_file and os.path.exists(self.stop_file):
                log.info("stop file present: generation %d checkpointed, stopping safely", gen)
                break
        self._write_summary()
        return self.summary()

    def _record_generation(self, gen: int) -> None:
        entries = list(self.archive.entries.values())
        gen_metrics = [self.population_metrics[g.id] for g in self.population
                       if g.id in self.population_metrics and not self.population_metrics[g.id].get("failed")
                       and not self.population_metrics[g.id].get("screened_only")]
        ids = [g.id for g in self.population]
        objs = [self.population_metrics[i]["objective_vector"] for i in ids
                if i in self.population_metrics and not self.population_metrics[i].get("failed")
                and not self.population_metrics[i].get("screened_only")
                and "objective_vector" in self.population_metrics[i]]
        # Representation-level diversity: structure hashes, primitive composition
        # and coarse spatial behaviour (occupancy sign patterns on a probe grid).
        structure_hashes = {m.get("structure_hash") for m in gen_metrics if m.get("structure_hash")}
        behaviour_hashes: set[str] = set()
        behaviour_models = 0
        primitive_counts: dict[str, int] = {}
        for g in self.population:
            m = self.population_metrics.get(g.id, {})
            if m.get("failed") or m.get("screened_only"):
                continue
            path = m.get("model_path")
            if path and Path(path).exists() and self._domain is not None:
                try:
                    dmin, dmax = self._domain
                    lin = np.linspace(0.2, 0.8, 3)
                    gx, gy, gz = np.meshgrid(lin, lin, lin, indexing="ij")
                    probe = dmin + np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1) * (dmax - dmin)
                    vals = eval_tslm(path, probe)
                    pattern = "".join("1" if v < 0.0 else "0" for v in vals.tolist())
                    behaviour_hashes.add(pattern)
                    behaviour_models += 1
                except Exception:
                    pass
            if g.graph:
                try:
                    gr = SdfGraph.from_dict(g.graph)
                    for n in gr.nodes:
                        if n.kind == "primitive":
                            primitive_counts[n.op] = primitive_counts.get(n.op, 0) + 1
                except Exception:
                    pass
        n_valid = max(1, len(gen_metrics))
        structure_d = len(structure_hashes) / n_valid
        behaviour_d = len(behaviour_hashes) / max(1, behaviour_models) if behaviour_models else structure_d
        if primitive_counts:
            total_prims = sum(primitive_counts.values())
            ent = -sum((c / total_prims) * math.log(c / total_prims) for c in primitive_counts.values() if c > 0)
            denom = math.log(len(primitive_counts)) if len(primitive_counts) > 1 else 1.0
            primitive_d = ent / denom if denom > 0 else 1.0
        else:
            primitive_d = 1.0
        diversity_score = float(np.mean([structure_d, behaviour_d, primitive_d]))
        screened_only = sum(1 for g in self.population if self.population_metrics.get(g.id, {}).get("screened_only"))
        rec = {
            "generation": gen,
            "population": [g.to_dict() for g in self.population],
            "population_ids": ids,
            "best_val_mae_m": min((m["val_mae_m"] for m in gen_metrics), default=float("nan")),
            "archive_size": len(self.archive.entries),
            "archive_ids": [e.id for e in entries],
            "population_diversity": len(structure_hashes),
            "structure_diversity": float(structure_d),
            "behaviour_diversity": float(behaviour_d),
            "primitive_composition_diversity": float(primitive_d),
            "diversity_score": diversity_score,
            "screened_only_count": int(screened_only),
            "progressive_stats": dict(self.progressive_stats),
            "fronts": len(fast_non_dominated_sort(objs)) if objs else 0,
            "champions": {k: v.id for k, v in self.archive.champions().items()},
            "failures": len(self.archive.failures),
            "elapsed_seconds": getattr(self, "_elapsed", 0.0),
        }
        self.history.append(rec)
        write_json(self.run_dir / "history.json", self.history)
        champs = self.archive.champions()
        for k, e in champs.items():
            # copy champion model to a stable champion path (never overwritten by failed candidates)
            if e.model_path and Path(e.model_path).exists():
                cdir = self.run_dir / "champions"
                cdir.mkdir(exist_ok=True)
                dst = cdir / f"{k}.tslm"
                if not dst.exists() or e.id != getattr(self, "_champ_ids", {}).get(k):
                    import shutil
                    shutil.copy2(e.model_path, dst)
                self.__dict__.setdefault("_champ_ids", {})[k] = e.id
        write_json(self.run_dir / "champions.json", {
            "generation": gen,
            "champions": {k: {"id": v.id, "objectives": dict(zip(v.objective_names, v.objectives)),
                              "metrics": v.metrics, "model_path": v.model_path, "genome": v.genome}
                          for k, v in champs.items()},
        })

    def _write_summary(self) -> None:
        champs = self.archive.champions()
        summary = {
            "run_dir": str(self.run_dir),
            "config": self.config,
            "config_hash": config_hash(self.config),
            "generations_completed": self.generation,
            "archive_size": len(self.archive.entries),
            "archive": self.archive.to_dict(),
            "champions": {k: {"id": v.id, "objectives": dict(zip(v.objective_names, v.objectives)),
                              "val_mae_m": v.metrics.get("val_mae_m"),
                              "serialized_bytes": v.metrics.get("serialized_bytes"),
                              "inference_us_per_point": v.metrics.get("inference_us_per_point"),
                              "topology_violations": v.metrics.get("topology_violations"),
                              "model_path": v.model_path}
                          for k, v in champs.items()},
            "history": self.history,
            "failures": self.archive.failures,
            "elapsed_seconds": getattr(self, "_elapsed", 0.0),
        }
        write_json(self.run_dir / "summary.json", summary)

    def summary(self) -> dict[str, Any]:
        return read_json(self.run_dir / "summary.json") if (self.run_dir / "summary.json").exists() else {}


def genome_id_structure(genome: Genome) -> str:
    if genome.graph:
        return SdfGraph.from_dict(genome.graph).structure_hash()
    return config_hash(genome.neural)[:16]


def compare_generations(run_dir: str | Path) -> dict[str, Any]:
    """Compare generation checkpoints (front sizes, best accuracy, archive growth)."""
    rdir = Path(run_dir)
    gens = []
    for gdir in sorted((rdir / "generations").glob("gen_*")):
        st = read_json(gdir / "state.json")
        arch = st.get("archive", {})
        entries = arch.get("entries", [])
        objs = [e["objectives"] for e in entries if e.get("objectives")]
        gens.append({
            "generation": int(st["generation"]),
            "population_size": len(st.get("population", [])),
            "archive_size": len(entries),
            "best_val_mae_m": min((o[0] for o in objs), default=None),
            "min_serialized_kb": min((o[3] for o in objs), default=None) if objs and len(objs[0]) > 3 else None,
            "min_inference_us": min((o[4] for o in objs), default=None) if objs and len(objs[0]) > 4 else None,
            "failures": len(arch.get("failures", [])),
        })
    return {"generations": gens}
