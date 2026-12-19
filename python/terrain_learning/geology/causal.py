"""Geological Causal Graph and controlled process interventions.

The graph is an explicit, inspectable set of hypotheses/process mechanisms
linking environmental conditions, geological properties, processes and terrain
responses.  Edges are NOT inferred to be proven geological causality from
dataset correlations: they are tagged ``process_model`` (encoded in the
controlled NPL simulator) or ``hypothesis`` (plausible relationship not
validated here).  ``run_causal_intervention`` runs paired, deterministic NPL
simulations with one condition changed and all else fixed; differences are
simulated process responses, not empirical causal estimates.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from ..datasets.raster import Heightfield
from ..processes.npl import _interp_config, simulate_landscape_evolution

EVIDENCE_CLASSES = ("process_model", "hypothesis", "external_evidence")


@dataclass
class CausalNode:
    name: str
    kind: str
    description: str = ""
    units: str = ""
    observed_available: bool = False
    note: str = ""

    def validate(self) -> list[str]:
        p = []
        if not self.name:
            p.append("node name empty")
        if self.kind not in ("condition", "process", "property", "response", "state"):
            p.append(f"invalid node kind: {self.kind}")
        return p


@dataclass
class CausalEdge:
    cause: str
    effect: str
    sign: int            # +1 positive association, -1 negative, 0 non-monotonic/context
    mechanism: str
    evidence_class: str = "hypothesis"
    confidence: str = "hypothesis"  # qualitative: process_model | supported_by_simulation | hypothesis
    note: str = ""

    def validate(self) -> list[str]:
        p = []
        if self.sign not in (-1, 0, 1):
            p.append(f"invalid sign {self.sign} for {self.cause}->{self.effect}")
        if self.evidence_class not in EVIDENCE_CLASSES:
            p.append(f"invalid evidence_class {self.evidence_class}")
        return p


class CausalGraph:
    def __init__(self, name: str = "geological_causal_graph"):
        self.name = name
        self.nodes: dict[str, CausalNode] = {}
        self.edges: list[CausalEdge] = []
        self.disclaimer = ("Edges represent explicit process hypotheses / approximate process-model mechanisms; "
                           "they are not proven geological causality inferred from data correlations.")

    def add_node(self, name: str, kind: str, description: str = "", units: str = "",
                 observed_available: bool = False, note: str = "") -> CausalNode:
        node = CausalNode(name, kind, description, units, observed_available, note)
        probs = node.validate()
        if probs:
            raise ValueError("; ".join(probs))
        self.nodes[name] = node
        return node

    def add_edge(self, cause: str, effect: str, sign: int, mechanism: str,
                 evidence_class: str = "hypothesis", confidence: str = "hypothesis", note: str = "") -> CausalEdge:
        if cause not in self.nodes or effect not in self.nodes:
            raise KeyError(f"edge references unknown node: {cause} -> {effect}")
        edge = CausalEdge(cause, effect, sign, mechanism, evidence_class, confidence, note)
        probs = edge.validate()
        if probs:
            raise ValueError("; ".join(probs))
        if any(e.cause == cause and e.effect == effect for e in self.edges):
            raise ValueError(f"duplicate edge {cause}->{effect}")
        self.edges.append(edge)
        return edge

    def validate(self) -> list[str]:
        problems = []
        for n in self.nodes.values():
            problems += n.validate()
        for e in self.edges:
            problems += e.validate()
            if e.cause not in self.nodes or e.effect not in self.nodes:
                problems.append(f"edge references unknown node: {e.cause}->{e.effect}")
        if self.has_cycle():
            problems.append("graph contains a directed cycle")
        return problems

    def adjacency(self) -> dict[str, list[str]]:
        adj = {n: [] for n in self.nodes}
        for e in self.edges:
            adj[e.cause].append(e.effect)
        return adj

    def has_cycle(self) -> bool:
        adj = self.adjacency()
        state = {n: 0 for n in self.nodes}  # 0 unvisited, 1 visiting, 2 done
        def dfs(u):
            state[u] = 1
            for v in adj[u]:
                if state[v] == 1:
                    return True
                if state[v] == 0 and dfs(v):
                    return True
            state[u] = 2
            return False
        return any(state[n] == 0 and dfs(n) for n in self.nodes)

    def descendants(self, node: str) -> list[str]:
        adj = self.adjacency(); seen: set[str] = set(); stack = list(adj.get(node, []))
        while stack:
            u = stack.pop()
            if u not in seen:
                seen.add(u); stack.extend(adj.get(u, []))
        return sorted(seen)

    def ancestors(self, node: str) -> list[str]:
        rev: dict[str, list[str]] = {n: [] for n in self.nodes}
        for e in self.edges:
            rev[e.effect].append(e.cause)
        seen: set[str] = set(); stack = list(rev.get(node, []))
        while stack:
            u = stack.pop()
            if u not in seen:
                seen.add(u); stack.extend(rev.get(u, []))
        return sorted(seen)

    def edges_between(self, cause: str, effect: str) -> CausalEdge | None:
        for e in self.edges:
            if e.cause == cause and e.effect == effect:
                return e
        return None

    def inspect(self) -> dict[str, Any]:
        return {
            "name": self.name, "disclaimer": self.disclaimer,
            "nodes": {k: copy.deepcopy(v.__dict__) for k, v in self.nodes.items()},
            "edges": [copy.deepcopy(e.__dict__) for e in self.edges],
            "evidence_counts": {cls: sum(1 for e in self.edges if e.evidence_class == cls) for cls in EVIDENCE_CLASSES},
            "edge_confidence_counts": {c: sum(1 for e in self.edges if e.confidence == c) for c in sorted({e.confidence for e in self.edges})},
            "validation_problems": self.validate(),
            "note": "graph is modular and evaluated independently from the SDF model",
        }

    def to_dict(self) -> dict[str, Any]:
        return {"format": "GeologicalCausalGraph", "version": 1, "name": self.name,
                "disclaimer": self.disclaimer,
                "nodes": [copy.deepcopy(v.__dict__) for v in self.nodes.values()],
                "edges": [copy.deepcopy(e.__dict__) for e in self.edges]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CausalGraph":
        if d.get("format") != "GeologicalCausalGraph":
            raise ValueError("not a GeologicalCausalGraph")
        g = cls(d.get("name", "geological_causal_graph"))
        for nd in d["nodes"]:
            g.add_node(**nd)
        for ed in d["edges"]:
            g.add_edge(**ed)
        probs = g.validate()
        if probs:
            raise ValueError("invalid causal graph: " + "; ".join(probs))
        return g


def default_geological_causal_graph() -> CausalGraph:
    """Hand-specified geological process graph; clearly hypothesis/process-model."""
    g = CausalGraph("default_geological_causal_graph")
    nodes = [
        ("tectonic_uplift", "condition", "vertical rock uplift rate", "m/step", False, "not locally measured; controlled simulation input"),
        ("rock_resistance", "property", "erosion resistance / lithology proxy", "relative", False, "no local lithology raster; simulation parameter"),
        ("precipitation", "condition", "rainfall / water input", "m/step", False, "climate layer not locally available; simulation input"),
        ("humidity", "condition", "environmental moisture", "relative", False, "hypothesis-level climate condition"),
        ("temperature", "condition", "temperature regime", "relative", False, "hypothesis-level climate condition"),
        ("slope", "property", "local surface gradient", "deg", True, "derived from DEM"),
        ("elevation", "response", "surface elevation", "m", True, "measured/derived DEM"),
        ("runoff", "process", "surface runoff flux", "m^3/step", False, "rainfall/runoff proxy in NPL"),
        ("drainage_density", "state", "channel network density", "1/m", True, "derived D8 channels"),
        ("erosion_rate", "process", "stream-power / thermal erosion", "m/step", False, "simulated process"),
        ("sediment_supply", "process", "eroded sediment flux", "m^3/step", False, "simulated sediment budget"),
        ("deposition", "process", "alluvial/delta/coastal deposition", "m^3/step", False, "simulated process"),
        ("weathering", "process", "chemical/physical weathering", "relative", False, "hypothesis/karst approximation"),
        ("sea_level", "condition", "relative sea level", "m", False, "controlled boundary condition"),
        ("coastal_geometry", "response", "cliff/beach/shoreface geometry", "m", True, "derived from DEM/bathymetry where available"),
        ("vegetation", "state", "land-cover/vegetation class", "class", False, "not locally available as time series"),
    ]
    for n in nodes:
        g.add_node(*n)
    edges = [
        ("tectonic_uplift", "elevation", 1, "vertical displacement raises topography", "process_model", "supported_by_simulation"),
        ("tectonic_uplift", "slope", 1, "differential uplift increases relief/slope over time", "process_model", "supported_by_simulation"),
        ("rock_resistance", "erosion_rate", -1, "more resistant rock erodes more slowly", "hypothesis", "hypothesis"),
        ("precipitation", "runoff", 1, "more rainfall produces more runoff", "process_model", "supported_by_simulation"),
        ("runoff", "erosion_rate", 1, "runoff drives fluvial incision", "process_model", "supported_by_simulation"),
        ("slope", "erosion_rate", 1, "stream power/thermal transport increase with slope", "process_model", "supported_by_simulation"),
        ("erosion_rate", "elevation", -1, "erosion lowers terrain", "process_model", "supported_by_simulation"),
        ("erosion_rate", "sediment_supply", 1, "eroded mass feeds sediment flux", "process_model", "supported_by_simulation"),
        ("sediment_supply", "deposition", 1, "sediment deposits in low-energy sinks/deltas", "process_model", "supported_by_simulation"),
        ("deposition", "elevation", 1, "deposition aggrades low areas", "process_model", "supported_by_simulation"),
        ("erosion_rate", "drainage_density", 1, "incision develops channel networks", "hypothesis", "hypothesis"),
        ("drainage_density", "sediment_supply", 1, "integrated drainage increases sediment routing", "process_model", "supported_by_simulation"),
        ("humidity", "weathering", 1, "moist conditions enhance weathering", "hypothesis", "hypothesis"),
        ("temperature", "weathering", 1, "temperature influences weathering regime", "hypothesis", "hypothesis"),
        ("weathering", "rock_resistance", -1, "weathering weakens rock over time", "hypothesis", "hypothesis"),
        ("sea_level", "coastal_geometry", 1, "sea level shifts shoreline/cliff base", "process_model", "supported_by_simulation"),
        ("sea_level", "deposition", 1, "base-level change alters coastal/delta accommodation", "hypothesis", "hypothesis"),
        ("vegetation", "erosion_rate", -1, "vegetation cover generally reduces erosion", "hypothesis", "hypothesis"),
        ("precipitation", "vegetation", 1, "water availability supports vegetation", "hypothesis", "hypothesis"),
        ("coastal_geometry", "erosion_rate", 0, "wave attack and cliff geometry interact non-monotonically", "hypothesis", "hypothesis"),
    ]
    for e in edges:
        g.add_edge(*e)
    return g


def run_causal_intervention(base_hf: Heightfield, intervention: str, value: float = ..., *,
                            graph: CausalGraph | None = None, config: dict[str, Any] | None = None,
                            region_id: str = "causal_intervention") -> dict[str, Any]:
    """Run paired controlled NPL simulations with a single `do(intervention=value)`.

    Supported interventions: ``precipitation`` (factor), ``rock_resistance``
    (factor; higher = less erodible), ``uplift`` (factor), ``sea_level``
    (metres offset), ``erosion_intensity`` (factor).  The control and
    intervention use identical initial terrain, steps, seed and all other
    parameters; responses are simulated, not empirical causal proof.
    """
    graph = graph or default_geological_causal_graph()
    cfg = _interp_config(config or {}, {})
    steps = int(cfg.get("steps", 8))
    base = {
        "steps": steps, "dt": float(cfg.get("dt", 1.0)),
        "uplift_rate_m_per_step": float(cfg.get("uplift_rate_m_per_step", 0.05)),
        "erosion_k": float(cfg.get("erosion_k", 5e-3)),
        "rainfall_m_per_step": float(cfg.get("rainfall_m_per_step", 0.002)),
        "sea_level_m": float(cfg.get("sea_level_m", 0.0)),
        "snapshot_interval": steps, "thermal_diffusivity": float(cfg.get("thermal_diffusivity", 0.0)),
        "talus_rate": float(cfg.get("talus_rate", 0.0)),
    }
    node_map = {
        "precipitation": "precipitation", "rock_resistance": "rock_resistance",
        "uplift": "tectonic_uplift", "sea_level": "sea_level", "erosion_intensity": "erosion_rate",
    }
    if intervention not in node_map:
        raise ValueError(f"unsupported intervention: {intervention}; supported: {sorted(node_map)}")
    if value is ...:
        raise ValueError("explicit intervention value is required")
    iv = float(value)
    if not np.isfinite(iv):
        raise ValueError("intervention value must be finite")
    modified = copy.deepcopy(base)
    changed: dict[str, Any] = {}
    if intervention == "precipitation":
        if iv < 0:
            raise ValueError("precipitation factor must be non-negative")
        modified["rainfall_m_per_step"] = base["rainfall_m_per_step"] * iv
        # precipitation drives runoff -> fluvial erosion via stream power
        modified["erosion_k"] = base["erosion_k"] * (0.5 + 0.5 * iv)
        changed = {"rainfall_m_per_step": (base["rainfall_m_per_step"], modified["rainfall_m_per_step"]),
                   "erosion_k": (base["erosion_k"], modified["erosion_k"])}
    elif intervention == "rock_resistance":
        if iv <= 0:
            raise ValueError("rock_resistance factor must be positive")
        modified["erosion_k"] = base["erosion_k"] / iv
        changed = {"erosion_k": (base["erosion_k"], modified["erosion_k"])}
    elif intervention == "uplift":
        modified["uplift_rate_m_per_step"] = base["uplift_rate_m_per_step"] * iv
        changed = {"uplift_rate_m_per_step": (base["uplift_rate_m_per_step"], modified["uplift_rate_m_per_step"])}
    elif intervention == "erosion_intensity":
        if iv < 0:
            raise ValueError("erosion_intensity factor must be non-negative")
        modified["erosion_k"] = base["erosion_k"] * iv
        changed = {"erosion_k": (base["erosion_k"], modified["erosion_k"])}
    elif intervention == "sea_level":
        modified["sea_level_m"] = base["sea_level_m"] + iv
        changed = {"sea_level_m": (base["sea_level_m"], modified["sea_level_m"])}

    def _run(c: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        seq = simulate_landscape_evolution(base_hf, c, region_id=region_id)
        h0 = np.asarray(base_hf.data, dtype=np.float64)
        h1 = np.asarray(seq.snapshots[-1], dtype=np.float64)
        valid = np.isfinite(h0) & np.isfinite(h1)
        # derive slope / channel metrics for process response
        px = float(base_hf.pixel_size)
        gz, gx = np.gradient(np.where(valid, h1, np.nan), px)
        slope = np.degrees(np.arctan(np.hypot(gx, gz)))
        from ..datasets.geomorphology import extract_hydrology
        hf1 = Heightfield(base_hf.width, base_hf.height, base_hf.origin_e, base_hf.origin_n,
                          px, base_hf.epsg, h1.astype(np.float32), base_hf.metadata)
        hyd = extract_hydrology(hf1, channel_threshold_cells=max(4.0, 0.08 * valid.sum()))
        metrics = {
            "mean_elevation_m": float(np.nanmean(h1[valid])),
            "mean_elevation_change_m": float(np.nanmean((h1 - h0)[valid])),
            "relief_m": float(np.nanmax(h1[valid]) - np.nanmin(h1[valid])),
            "mean_slope_deg": float(np.nanmean(slope[valid])),
            "elevation_std_m": float(np.nanstd(h1[valid])),
            "channel_fraction": float(np.mean(hyd["channel_mask"])),
            "flooded_fraction": float(np.mean(h1[valid] <= float(c["sea_level_m"]))),
        }
        return seq, metrics

    seq_c, m_c = _run(base)
    seq_i, m_i = _run(modified)
    delta = {k: float(m_i[k] - m_c[k]) for k in m_c}
    # response expectations from graph (edges from intervention node to terrain responses)
    node = node_map[intervention]
    graph_edges = [{"cause": e.cause, "effect": e.effect, "sign": e.sign,
                    "mechanism": e.mechanism, "evidence_class": e.evidence_class}
                   for e in graph.edges if e.cause == node]
    return {
        "intervention": intervention, "do_node": node, "value": iv,
        "changed_parameters": changed, "fixed_parameters": {k: v for k, v in base.items() if k not in {kk for pair in changed.values() for kk in []}},
        "steps": steps, "seed": int(cfg.get("seed", 0)), "initial_terrain_identical": True,
        "control_metrics": m_c, "intervention_metrics": m_i, "response_delta": delta,
        "control_budgets": seq_c.budgets, "intervention_budgets": seq_i.budgets,
        "graph_edges_from_intervention": graph_edges,
        "evidence": "paired controlled approximate NPL simulation with one condition changed; simulated response only, not an empirical causal estimate from observational data",
        "synthetic": True,
    }


def evaluate_causal_interventions(base_hf: Heightfield, interventions: dict[str, float] | None = None, *,
                                  graph: CausalGraph | None = None, config: dict[str, Any] | None = None) -> dict[str, Any]:
    g = graph or default_geological_causal_graph()
    defaults = {"precipitation": 2.0, "rock_resistance": 0.5, "uplift": 3.0,
                "sea_level": 2.0, "erosion_intensity": 2.5}
    ivs = dict(interventions or defaults)
    results = {k: run_causal_intervention(base_hf, k, float(v), graph=g, config=config) for k, v in ivs.items()}
    return {"graph": g.inspect(), "interventions": results,
            "note": "all responses are deterministic approximate simulations under controlled single-variable interventions; no observational causal claim"}
