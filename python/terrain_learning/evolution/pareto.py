"""Multi-objective utilities: dominance, NSGA-II non-dominated sorting,
crowding distance, Pareto archive, champions and novelty distance."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def dominates(a: list[float], b: list[float], tol: float = 1e-9) -> bool:
    """True when objective vector a Pareto-dominates b (all minimized).
    Differences within ``tol`` (relative to the larger magnitude) are treated
    as ties so that numerical jitter does not create spurious fronts."""
    if len(a) != len(b):
        raise ValueError("objective vectors must have equal length")
    eps = [tol * max(1.0, abs(y)) for y in b]
    le = all(x <= y + e for x, y, e in zip(a, b, eps))
    lt = any(x < y - e for x, y, e in zip(a, b, eps))
    return le and lt


def weakly_dominates(a: list[float], b: list[float], tol: float = 1e-9) -> bool:
    if len(a) != len(b):
        raise ValueError("objective vectors must have equal length")
    return all(x <= y + tol * max(1.0, abs(y)) for x, y in zip(a, b))


def fast_non_dominated_sort(objectives: list[list[float]]) -> list[list[int]]:
    n = len(objectives)
    S: list[list[int]] = [[] for _ in range(n)]
    n_dom = [0] * n
    fronts: list[list[int]] = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(objectives[p], objectives[q]):
                S[p].append(q)
            elif dominates(objectives[q], objectives[p]):
                n_dom[p] += 1
        if n_dom[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt: list[int] = []
        for p in fronts[i]:
            for q in S[p]:
                n_dom[q] -= 1
                if n_dom[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return [f for f in fronts if f]


def crowding_distance(front: list[int], objectives: list[list[float]]) -> dict[int, float]:
    m = len(objectives[0]) if objectives else 0
    dist = {i: 0.0 for i in front}
    if not front:
        return dist
    if len(front) <= 2:
        for i in front:
            dist[i] = float("inf")
        return dist
    for obj in range(m):
        order = sorted(front, key=lambda i: objectives[i][obj])
        lo = objectives[order[0]][obj]
        hi = objectives[order[-1]][obj]
        dist[order[0]] = float("inf")
        dist[order[-1]] = float("inf")
        if hi - lo <= 1e-15:
            continue
        for k in range(1, len(order) - 1):
            i = order[k]
            if math.isinf(dist[i]):
                continue
            dist[i] += (objectives[order[k + 1]][obj] - objectives[order[k - 1]][obj]) / (hi - lo)
    return dist


def nsga2_rank_and_crowding(objectives: list[list[float]]):
    fronts = fast_non_dominated_sort(objectives)
    rank = [0] * len(objectives)
    crowding = [0.0] * len(objectives)
    for r, front in enumerate(fronts):
        cd = crowding_distance(front, objectives)
        for i in front:
            rank[i] = r
            crowding[i] = cd[i]
    return rank, crowding, fronts


def nsga2_select(objectives: list[list[float]], n_select: int,
                 novelty: list[float] | None = None, novelty_weight: float = 0.0) -> list[int]:
    """Select ``n_select`` indices using NSGA-II rank and crowding distance.
    An optional novelty bonus (higher = more novel) only breaks ties among
    equal crowding within the same front."""
    if n_select >= len(objectives):
        return list(range(len(objectives)))
    rank, crowding, fronts = nsga2_rank_and_crowding(objectives)
    chosen: list[int] = []
    for front in fronts:
        if len(chosen) + len(front) <= n_select:
            chosen.extend(front)
        else:
            remaining = n_select - len(chosen)
            key = lambda i: (crowding[i] + (novelty_weight * novelty[i] if novelty is not None else 0.0),
                             -rank[i])
            # higher crowding distance is preferred (diversity)
            chosen.extend(sorted(front, key=key, reverse=True)[:remaining])
            break
    return chosen


def normalized_distance(obj_a: list[float], obj_b: list[float], ranges: list[float]) -> float:
    s = 0.0
    for a, b, r in zip(obj_a, obj_b, ranges):
        rr = r if r > 1e-12 else 1.0
        s += ((a - b) / rr) ** 2
    return math.sqrt(s)


@dataclass
class ArchiveEntry:
    id: str
    genome: dict[str, Any]
    objectives: list[float]
    objective_names: list[str]
    metrics: dict[str, Any]
    generation: int
    model_path: str | None = None
    structure_hash: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "genome": self.genome, "objectives": list(self.objectives),
            "objective_names": list(self.objective_names), "metrics": self.metrics,
            "generation": int(self.generation), "model_path": self.model_path,
            "structure_hash": self.structure_hash,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ArchiveEntry":
        return cls(id=str(d["id"]), genome=d["genome"], objectives=[float(x) for x in d["objectives"]],
                   objective_names=list(d.get("objective_names", [])), metrics=d.get("metrics", {}),
                   generation=int(d.get("generation", 0)), model_path=d.get("model_path"),
                   structure_hash=d.get("structure_hash"))


class ParetoArchive:
    """Persistent non-dominated archive plus named champions and failed-
    candidate records.  A failed candidate never replaces an archive entry."""

    def __init__(self, objective_names: list[str] | None = None):
        self.objectives = list(objective_names or [])
        self.entries: dict[str, ArchiveEntry] = {}
        self.failures: list[dict[str, Any]] = []

    def update(self, entry: ArchiveEntry) -> str:
        """Add entry; returns 'added', 'replaced', 'dominated' or 'duplicate'."""
        if not self.objectives:
            self.objectives = list(entry.objective_names)
        for existing in self.entries.values():
            if existing.id == entry.id:
                continue
            if len(existing.objectives) == len(entry.objectives) and weakly_dominates(existing.objectives, entry.objectives):
                return "dominated"
        removed = []
        for eid, e in self.entries.items():
            if eid == entry.id or len(e.objectives) != len(entry.objectives):
                continue
            if weakly_dominates(entry.objectives, e.objectives) and not weakly_dominates(e.objectives, entry.objectives):
                removed.append(eid)
        for eid in removed:
            del self.entries[eid]
        self.entries[entry.id] = entry
        return "replaced" if removed else "added"

    def record_failure(self, genome_id: str, generation: int, error: str) -> None:
        self.failures.append({"id": genome_id, "generation": int(generation), "error": str(error)[:500]})

    def ranges(self) -> list[float]:
        if not self.entries:
            return [1.0] * len(self.objectives)
        arr = np.array([e.objectives for e in self.entries.values()], dtype=np.float64)
        return [float(max(arr[:, i].max() - arr[:, i].min(), 1e-9)) for i in range(arr.shape[1])]

    def novelty_scores(self, objectives: list[list[float]], structure_hashes: list[str] | None = None) -> list[float]:
        """Mean normalized distance to the k nearest archive members (plus a
        structure bonus for unseen canonical graph hashes)."""
        if not self.entries:
            return [1.0] * len(objectives)
        ranges = self.ranges()
        arch = [e.objectives for e in self.entries.values()]
        hashes = {e.structure_hash for e in self.entries.values() if e.structure_hash}
        out = []
        for i, obj in enumerate(objectives):
            dists = sorted(normalized_distance(obj, a, ranges) for a in arch)
            k = min(3, len(dists))
            score = float(np.mean(dists[:k])) if k else 1.0
            if structure_hashes and structure_hashes[i] not in hashes:
                score += 0.25
            out.append(score)
        return out

    def champions(self) -> dict[str, ArchiveEntry]:
        """Named champions: accuracy (obj 0), compression (serialized size
        objective 'serialized_bytes'), speed (inference_us), topology
        (topology_violations), balanced (normalized weighted sum)."""
        if not self.entries:
            return {}
        names = self.objectives
        entries = list(self.entries.values())
        champs: dict[str, ArchiveEntry] = {}

        def best_by(idx: int):
            valid = [e for e in entries if len(e.objectives) > idx]
            return min(valid, key=lambda e: (e.objectives[idx], len(e.metrics.get("constraint_violations", [])) if isinstance(e.metrics.get("constraint_violations"), list) else 0)) if valid else None

        if names:
            e = best_by(0)
            if e: champs["max_accuracy"] = e
        for name, keys in [("max_compression", ("serialized_bytes", "serialized_kb")),
                           ("fastest_inference", ("inference_us_per_point",)),
                           ("best_topology", ("topology_violations",))]:
            for key in keys:
                if key in names:
                    idx = names.index(key)
                    e = best_by(idx)
                    if e: champs[name] = e
                    break
        # balanced: normalized sum of key objectives with feasibility preference
        arr = np.array([e.objectives for e in entries], dtype=np.float64)
        lo = arr.min(axis=0); hi = arr.max(axis=0)
        span = np.where(hi - lo > 1e-12, hi - lo, 1.0)
        norm = (arr - lo) / span
        scores = norm.mean(axis=1)
        # penalise candidates with constraint violations
        for i, e in enumerate(entries):
            cv = e.metrics.get("constraint_violations", [])
            n_cv = len(cv) if isinstance(cv, list) else int(bool(cv))
            scores[i] += 0.5 * n_cv
        champs["best_balanced"] = entries[int(np.argmin(scores))]
        return champs

    def to_dict(self) -> dict[str, Any]:
        return {
            "objectives": list(self.objectives),
            "entries": [e.to_dict() for e in self.entries.values()],
            "failures": list(self.failures),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ParetoArchive":
        a = cls(d.get("objectives", []))
        a.entries = {e["id"]: ArchiveEntry.from_dict(e) for e in d.get("entries", [])}
        a.failures = list(d.get("failures", []))
        return a
