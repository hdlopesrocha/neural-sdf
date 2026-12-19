"""Evolutionary training engine: population management, gradient training of
individuals, objective computation (accuracy, topology, complexity, size,
inference cost, catastrophic-regression constraints), NSGA-II selection with
novelty, Pareto archive, champions, generation checkpoints, safe stop/resume,
lineage and deterministic reruns."""

from __future__ import annotations

import copy
import json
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
        self.resumed = True
        log.info("resumed from %s (generation %d, archive %d entries)", gdir, self.generation,
                 len(self.archive.entries))

    # ---- data ------------------------------------------------------------
    def _prepare(self) -> None:
        if self._train is not None:
            return
        t0 = time.perf_counter()
        vb = tuple(self.cfg.get("val_box_local", [2550.0, 2550.0, 3450.0, 3450.0]))
        train, val = small_evolution_samples(self.region_id, val_box=vb,
                                             cache_tag=self.cfg.get("sample_cache_tag", "evolution_small"))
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
        info["train_seconds"] = time.perf_counter() - t0
        return model, info

    def evaluate_genome(self, genome: Genome) -> dict[str, Any]:
        """Train and score one candidate.  Exceptions are caught by the caller."""
        model, info = self.train_genome(genome)
        t0 = time.perf_counter()
        val = self._val
        sm = evaluate_samples(model, val, max_points=1500, seed=7)
        dmin, dmax = self._domain
        topo = topology_of_field(lambda p: eval_model(model, p), dmin, dmax, self.topology_dims)
        ref = self._ref_topology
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
        # inference timing
        probe = self._probe_points
        t1 = time.perf_counter()
        for _ in range(2):
            eval_model(model, probe)
        inf_ms = (time.perf_counter() - t1) / 2.0 * 1000.0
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
        # export model (also yields serialized size)
        extra = {
            "training": {"genome": genome.to_dict(), "gradient_steps": info["gradient_steps"]},
            "validation_metrics": {"val_weighted_mae_m": sm.get("weighted_mae_m"), "val_mae_m": sm.get("mae_m"),
                                   "surface_mae_m": sm.get("surface_mae_m"), "topology_violations": int(topo_viol)},
            "dataset_provenance": {"region": self.region_id, "split": "internal held-out block",
                                   "val_box_local": val.metadata.get("val_box_local")},
        }
        model_path = self.run_dir / "models" / f"{genome.id}.tslm"
        export_model(model, model_path, genome.id, extra)
        model_bytes = model_path.stat().st_size
        m: dict[str, Any] = {
            "id": genome.id,
            "val_mae_m": float(sm.get("weighted_mae_m", sm["mae_m"])),
            "val_mae_unweighted_m": float(sm["mae_m"]),
            "val_surface_mae_m": float(sm.get("surface_mae_m", float("nan"))),
            "val_rmse_m": float(sm["rmse_m"]),
            "val_normal_angle_deg": float(sm.get("normal_angle_mean_deg", float("nan"))),
            "val_eikonal_residual": float(sm.get("eikonal_residual_mean", float("nan"))),
            "val_grad_norm_mean": float(sm.get("grad_norm_mean", float("nan"))),
            "topology_violations": int(topo_viol),
            "topology": {"components": topo["components"], "cavities": topo["cavities"],
                         "euler": topo["euler_characteristic"], "tunnels": topo["tunnels"]},
            "reference_topology": {"components": ref["components"], "cavities": ref["cavities"],
                                   "euler": ref["euler_characteristic"], "tunnels": ref["tunnels"]},
            "topology_preserved": bool(topo_viol == 0),
            "region_errors": region_errors,
            "constraint_violations": constraints,
            "graph_nodes": complexity["graph_nodes"],
            "graph_parameters": complexity["graph_parameters"],
            "neural_parameters": complexity["neural_parameters"],
            "parameter_count": int(total_params),
            "serialized_bytes": int(model_bytes),
            "inference_us_per_point": float(inference_us),
            "training_seconds": float(info["train_seconds"]),
            "gradient_steps": int(info["gradient_steps"]),
            "model_path": str(model_path),
            "structure_hash": (model.base.graph if hasattr(model, "base") else getattr(model, "graph", None)).structure_hash()
            if (hasattr(model, "base") or hasattr(model, "graph")) else genome_id_structure(genome),
            "train_seconds_breakdown": {
                "graph_fit": info["graph_fit_seconds"], "nn_train": info["nn_train_seconds"],
                "evaluate": time.perf_counter() - t0,
            },
            "model_kind": getattr(model, "kind", genome.kind),
        }
        m["objectives"] = {
            "val_mae_m": m["val_mae_m"],
            "topology_violations": m["topology_violations"],
            "graph_nodes": m["graph_nodes"],
            "serialized_kb": m["serialized_bytes"] / 1024.0,
            "inference_us_per_point": m["inference_us_per_point"],
            "constraint_violations": len(constraints),
        }
        m["objective_vector"] = [m["objectives"][name] for name in self.objectives]
        return m

    # ---- generation loop -------------------------------------------------
    def _eval_and_record(self, genome: Genome) -> ArchiveEntry | None:
        log.info("evaluating %s (gen %d, kind=%s)", genome.id, genome.generation, genome.kind)
        try:
            m = self.evaluate_genome(genome)
        except Exception as exc:  # failed candidate must not kill the run
            log.error("candidate %s failed: %s", genome.id, exc)
            self.archive.record_failure(genome.id, genome.generation, repr(exc))
            self.population_metrics[genome.id] = {"id": genome.id, "failed": True, "error": str(exc)}
            return None
        self.population_metrics[genome.id] = m
        entry = ArchiveEntry(
            id=genome.id, genome=genome.to_dict(), objectives=list(m["objective_vector"]),
            objective_names=list(self.objectives), metrics=m, generation=genome.generation,
            model_path=m["model_path"], structure_hash=m.get("structure_hash"),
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

    def _select_parents(self) -> list[int]:
        # rank population by objective vector (failed candidates rank last)
        valid_idx = [i for i, g in enumerate(self.population) if g.id in self.population_metrics
                     and not self.population_metrics[g.id].get("failed")]
        if not valid_idx:
            return list(range(len(self.population)))
        objs = [self.population_metrics[self.population[i].id]["objective_vector"] for i in valid_idx]
        nov = self.archive.novelty_scores(objs)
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
                       if g.id in self.population_metrics and not self.population_metrics[g.id].get("failed")]
        ids = [g.id for g in self.population]
        objs = [self.population_metrics[i]["objective_vector"] for i in ids
                if i in self.population_metrics and not self.population_metrics[i].get("failed")]
        diversity = len({m.get("structure_hash") for m in gen_metrics})
        rec = {
            "generation": gen,
            "population": [g.to_dict() for g in self.population],
            "population_ids": ids,
            "best_val_mae_m": min((m["val_mae_m"] for m in gen_metrics), default=float("nan")),
            "archive_size": len(self.archive.entries),
            "archive_ids": [e.id for e in entries],
            "population_diversity": diversity,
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
