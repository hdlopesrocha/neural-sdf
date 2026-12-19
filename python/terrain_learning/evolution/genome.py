"""Genome definition: an immutable configuration describing a complete
candidate model (neural architecture, SDF grammar, residual, sampling, loss
and LoD settings) with a stable identifier and a content hash used for caching
and lineage tracking."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..config import canonical_json

DEFAULT_TRAINING = {
    "steps": 160, "batch_size": 512, "lr": 0.008, "lr_final_factor": 0.1,
    "weight_decay": 1e-4, "eval_every": 80, "early_stopping_patience": 4,
}
DEFAULT_LOSS = {
    "lambda_sdf": 1.0, "lambda_eikonal": 0.08, "lambda_normal": 0.08,
    "lambda_residual_amp": 0.0, "distance_scale": 100.0,
}
DEFAULT_SAMPLING = {
    "strategy": "mixed",
    "mixture": {"uniform": 0.35, "surface": 0.25, "error": 0.20, "uncertainty": 0.10, "feature": 0.10},
    "error_power": 2.0,
}
DEFAULT_SPATIAL = {
    "decomposition": "global",   # "global" | "tiled"
    "tiles": [],                 # optional spatial cells {bounds_min, bounds_max, lod}
    "lod_allocation": "uniform",  # "uniform" | "feature_weighted" | "spatial"
}
DEFAULT_HIERARCHICAL = {
    "enabled": False,
    "octree_levels": 0,          # 0..8 local hierarchical levels
    "local_residuals": [],       # list of {tile, amplitude, enabled}
}
DEFAULT_FEATURE_COMPONENTS: list[dict[str, Any]] = []
DEFAULT_SHARED_COMPONENTS: list[dict[str, Any]] = []


def _canonical(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _canonical(v) for k, v in obj.items() if str(k) not in ("id", "generation", "parent_ids", "created_index")}
    if isinstance(obj, (list, tuple)):
        return [_canonical(x) for x in obj]
    if hasattr(obj, "item"):
        return obj.item()
    return obj


@dataclass
class Genome:
    id: str
    generation: int = 0
    parent_ids: list[str] = field(default_factory=list)
    kind: str = "hybrid"  # "neural" | "symbolic" | "hybrid"
    graph: dict[str, Any] | None = None   # SdfGraph JSON (expanded at export)
    neural: dict[str, Any] = field(default_factory=dict)
    residual: dict[str, Any] = field(default_factory=lambda: {"enabled": True, "amplitude": 20.0})
    sampling: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(DEFAULT_SAMPLING))
    loss: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(DEFAULT_LOSS))
    training: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(DEFAULT_TRAINING))
    lod: dict[str, Any] = field(default_factory=lambda: {"levels": 3})
    semantic_head: bool = False
    seed: int = 0
    macro_refs: list[str] = field(default_factory=list)
    mutation_log: list[str] = field(default_factory=list)
    # Representation-level genome extensions (spatial/hierarchical/shared/feature
    # components).  Defaults preserve the original global-model behaviour.
    spatial: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(DEFAULT_SPATIAL))
    hierarchical: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(DEFAULT_HIERARCHICAL))
    shared_components: list[dict[str, Any]] = field(default_factory=lambda: copy.deepcopy(DEFAULT_SHARED_COMPONENTS))
    feature_components: list[dict[str, Any]] = field(default_factory=lambda: copy.deepcopy(DEFAULT_FEATURE_COMPONENTS))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "generation": int(self.generation), "parent_ids": list(self.parent_ids),
            "kind": self.kind, "graph": copy.deepcopy(self.graph), "neural": copy.deepcopy(self.neural),
            "residual": copy.deepcopy(self.residual), "sampling": copy.deepcopy(self.sampling),
            "loss": copy.deepcopy(self.loss), "training": copy.deepcopy(self.training),
            "lod": copy.deepcopy(self.lod), "semantic_head": bool(self.semantic_head),
            "seed": int(self.seed), "macro_refs": list(self.macro_refs),
            "mutation_log": list(self.mutation_log),
            "spatial": copy.deepcopy(self.spatial),
            "hierarchical": copy.deepcopy(self.hierarchical),
            "shared_components": copy.deepcopy(self.shared_components),
            "feature_components": copy.deepcopy(self.feature_components),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Genome":
        return cls(
            id=str(d["id"]), generation=int(d.get("generation", 0)),
            parent_ids=list(d.get("parent_ids", [])), kind=str(d.get("kind", "hybrid")),
            graph=copy.deepcopy(d.get("graph")), neural=copy.deepcopy(d.get("neural", {})),
            residual=copy.deepcopy(d.get("residual", {"enabled": True, "amplitude": 20.0})),
            sampling=copy.deepcopy(d.get("sampling", DEFAULT_SAMPLING)),
            loss=copy.deepcopy(d.get("loss", DEFAULT_LOSS)),
            training=copy.deepcopy(d.get("training", DEFAULT_TRAINING)),
            lod=copy.deepcopy(d.get("lod", {"levels": 3})),
            semantic_head=bool(d.get("semantic_head", False)), seed=int(d.get("seed", 0)),
            macro_refs=list(d.get("macro_refs", [])), mutation_log=list(d.get("mutation_log", [])),
            spatial=copy.deepcopy(d.get("spatial", DEFAULT_SPATIAL)),
            hierarchical=copy.deepcopy(d.get("hierarchical", DEFAULT_HIERARCHICAL)),
            shared_components=copy.deepcopy(d.get("shared_components", DEFAULT_SHARED_COMPONENTS)),
            feature_components=copy.deepcopy(d.get("feature_components", DEFAULT_FEATURE_COMPONENTS)),
        )

    def config_dict(self) -> dict[str, Any]:
        """Configuration excluding identity/generation fields (used for hashing)."""
        return _canonical(self.to_dict())

    def config_hash(self) -> str:
        return hashlib.sha256(canonical_json(self.config_dict()).encode("utf-8")).hexdigest()[:16]

    def copy_with(self, *, new_id: str | None = None, generation: int | None = None,
                  parent_ids: list[str] | None = None, **changes) -> "Genome":
        d = self.to_dict()
        if new_id is not None:
            d["id"] = new_id
        if generation is not None:
            d["generation"] = generation
        if parent_ids is not None:
            d["parent_ids"] = list(parent_ids)
        for k, v in changes.items():
            d[k] = copy.deepcopy(v)
        return Genome.from_dict(d)


def validate_genome(genome: Genome, limits: dict[str, Any] | None = None) -> list[str]:
    """Structural validation of a genome configuration."""
    limits = limits or {}
    problems: list[str] = []
    if not genome.id:
        problems.append("missing id")
    if genome.kind not in ("neural", "symbolic", "hybrid"):
        problems.append(f"invalid kind {genome.kind}")
    if genome.kind in ("symbolic", "hybrid") and not genome.graph:
        problems.append(f"kind {genome.kind} requires an SDF graph")
    if genome.graph:
        from ..grammar.graph import SdfGraph
        try:
            g = SdfGraph.from_dict(genome.graph)
            vp = g.validate()
            problems.extend(f"graph: {p}" for p in vp)
            c = g.complexity()
            max_nodes = int(limits.get("max_graph_nodes", 64))
            if c["nodes"] > max_nodes:
                problems.append(f"graph has {c['nodes']} nodes > limit {max_nodes}")
            max_params = int(limits.get("max_graph_parameters", 400))
            if c["parameters"] > max_params:
                problems.append(f"graph has {c['parameters']} parameters > limit {max_params}")
        except Exception as exc:
            problems.append(f"graph parse error: {exc}")
    n = genome.neural or {}
    m = n.get("mlp", {})
    width = int(m.get("width", 48))
    depth = int(m.get("depth_hidden", 2))
    if not (8 <= width <= 192):
        problems.append(f"neural width {width} outside [8, 192]")
    if not (1 <= depth <= 6):
        problems.append(f"neural depth_hidden {depth} outside [1, 6]")
    if str(m.get("activation", "silu")) not in ("silu", "tanh", "relu", "sine", "sigmoid", "softplus"):
        problems.append("invalid activation")
    fc = n.get("fourier", {})
    nf = int(fc.get("num_frequencies", 4))
    if not (0 <= nf <= 10):
        problems.append(f"num_frequencies {nf} outside [0, 10]")
    enc = str(n.get("encoding", "fourier"))
    if enc not in ("fourier", "hash", "fourier_hash", "none"):
        problems.append(f"invalid encoding {enc}")
    amp = float((genome.residual or {}).get("amplitude", 0.0))
    if amp < 0 or amp > 500:
        problems.append(f"residual amplitude {amp} outside [0, 500]")
    if genome.sampling.get("strategy") not in ("mixed", "uniform", "surface", "error", "uncertainty", "feature"):
        problems.append("invalid sampling strategy")
    for k in ("lambda_sdf", "lambda_eikonal", "lambda_normal"):
        v = float(genome.loss.get(k, 0.0))
        if v < 0 or not (v == v):
            problems.append(f"invalid loss weight {k}")
    steps = int(genome.training.get("steps", 0))
    if steps <= 0 or steps > 100000:
        problems.append(f"invalid training steps {steps}")
    # Representation-level fields (backward compatible with old genomes).
    sp = genome.spatial or {}
    if not isinstance(sp, dict):
        problems.append("spatial must be an object")
    else:
        if str(sp.get("decomposition", "global")) not in ("global", "tiled"):
            problems.append(f"invalid spatial decomposition {sp.get('decomposition')}")
        if str(sp.get("lod_allocation", "uniform")) not in ("uniform", "feature_weighted", "spatial"):
            problems.append(f"invalid lod_allocation {sp.get('lod_allocation')}")
        tiles = sp.get("tiles", [])
        if not isinstance(tiles, list) or len(tiles) > 64:
            problems.append("spatial.tiles must be a list of at most 64 tiles")
        else:
            for tile in tiles:
                if not isinstance(tile, dict):
                    problems.append("spatial tile must be an object")
                    continue
                lod_val = tile.get("lod", 0)
                try:
                    lod_i = int(lod_val)
                except Exception:
                    problems.append("spatial tile lod must be an integer")
                    continue
                if not (0 <= lod_i <= 8):
                    problems.append(f"spatial tile lod {lod_i} outside [0, 8]")
                for key in ("bounds_min", "bounds_max"):
                    if key in tile:
                        arr = np.asarray(tile[key], dtype=np.float64).reshape(-1)
                        if arr.size != 3 or not np.all(np.isfinite(arr)):
                            problems.append(f"spatial tile {key} must be a finite 3-vector")
    hier = genome.hierarchical or {}
    if not isinstance(hier, dict):
        problems.append("hierarchical must be an object")
    else:
        if not isinstance(hier.get("enabled", False), bool):
            problems.append("hierarchical.enabled must be bool")
        try:
            ol = int(hier.get("octree_levels", 0))
        except Exception:
            problems.append("hierarchical.octree_levels must be an integer")
            ol = 0
        if not (0 <= ol <= 8):
            problems.append(f"hierarchical.octree_levels {ol} outside [0, 8]")
        lr = hier.get("local_residuals", [])
        if not isinstance(lr, list) or len(lr) > 32:
            problems.append("hierarchical.local_residuals must be a list of at most 32 entries")
        else:
            for item in lr:
                if not isinstance(item, dict):
                    problems.append("local residual entry must be an object")
                    continue
                amp = float(item.get("amplitude", 0.0))
                if amp < 0 or amp > 500:
                    problems.append(f"local residual amplitude {amp} outside [0, 500]")
    if not isinstance(genome.shared_components, list) or len(genome.shared_components) > 64:
        problems.append("shared_components must be a list of at most 64 entries")
    allowed_features = {"ridge", "valley", "cliff", "river", "lake", "cave", "tunnel",
                        "chamber", "thin_structure", "layer"}
    if not isinstance(genome.feature_components, list) or len(genome.feature_components) > 32:
        problems.append("feature_components must be a list of at most 32 entries")
    else:
        for item in genome.feature_components:
            if not isinstance(item, dict) or str(item.get("feature", "")) not in allowed_features:
                problems.append("feature_components entry requires a known geological feature")
    return problems
