"""Explicitly SIMULATED volumetric cave geometry for the cave SDF branch and
volumetric tests.  No measured cave dataset is present locally; every sample
and field produced here carries provenance = "simulated" and must never be
reported as real-world observation.

The cave is an analytic union of tunnels (tapered capsules) and chambers
(ellipsoids) inside a rock block.  The field is negative inside the cave air
(void), zero on the cave wall, positive in the surrounding rock.  A thin
side passage is included so topology evaluation can detect passage pinch-off.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .field_types import APPROXIMATE_SDF, TARGET_TYPE_WEIGHT
from .groundtruth import SampleSet

# Cave targets are generated from an analytic union of approximate ellipsoid and
# tapered-capsule fields; they are NOT exact Euclidean signed distances.
CAVE_TARGET_TYPE = "approx_sdf"


@dataclass
class CavePrimitive:
    kind: str  # "capsule" | "ellipsoid"
    params: dict[str, Any]


def _capsule_sdf(p: np.ndarray, a: np.ndarray, b: np.ndarray, ra: float, rb: float) -> np.ndarray:
    ab = b - a
    denom = float(ab @ ab)
    t = np.clip(((p - a) @ ab) / max(denom, 1e-12), 0.0, 1.0)
    closest = a + t[:, None] * ab[None, :]
    r = ra + (rb - ra) * t
    return np.linalg.norm(p - closest, axis=1) - r


def _ellipsoid_sdf(p: np.ndarray, center: np.ndarray, radii: np.ndarray) -> np.ndarray:
    q = p - center
    k0 = np.linalg.norm(q / radii, axis=1)
    k1 = np.linalg.norm(q / (radii * radii), axis=1)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)


def default_cave_primitives() -> list[CavePrimitive]:
    """A cave system in a 24 x 12 x 24 m block:
    - main passage along x with a bend
    - large chamber in the middle
    - upper chamber connected by a vertical shaft
    - side branch ending in a small chamber
    - a THIN passage (radius 0.6 m) linking the main passage to an annex;
      low-capacity models tend to pinch it off.
    """
    return [
        CavePrimitive("ellipsoid", {"center": [6.0, 5.0, 8.0], "radii": [3.2, 2.6, 3.0]}),   # main chamber
        CavePrimitive("capsule", {"a": [0.5, 4.5, 4.0], "b": [5.0, 5.0, 7.5], "ra": 1.6, "rb": 2.0}),
        CavePrimitive("capsule", {"a": [8.0, 5.0, 9.5], "b": [14.5, 4.0, 12.0], "ra": 2.0, "rb": 1.5}),
        CavePrimitive("capsule", {"a": [14.5, 4.0, 12.0], "b": [21.5, 3.5, 15.5], "ra": 1.5, "rb": 1.2}),
        CavePrimitive("capsule", {"a": [6.0, 6.5, 8.0], "b": [7.5, 9.5, 10.0], "ra": 1.3, "rb": 1.1}),  # shaft
        CavePrimitive("ellipsoid", {"center": [7.7, 10.1, 10.2], "radii": [2.8, 1.8, 2.6]}),  # upper chamber
        CavePrimitive("capsule", {"a": [13.5, 4.2, 11.4], "b": [13.0, 4.5, 4.0], "ra": 1.4, "rb": 1.2}),
        CavePrimitive("ellipsoid", {"center": [13.0, 4.5, 2.8], "radii": [2.2, 1.8, 2.2]}),  # side chamber
        # thin passage to an annex chamber on the far side (-z)
        CavePrimitive("capsule", {"a": [6.0, 5.0, 5.6], "b": [6.0, 5.0, 1.2], "ra": 0.6, "rb": 0.6}),
        CavePrimitive("ellipsoid", {"center": [6.0, 5.0, 0.4], "radii": [0.9, 0.9, 0.9]}),
    ]


def default_cave_domain() -> dict[str, Any]:
    return {"origin": [0.0, 0.0, 0.0], "extent": [24.0, 12.0, 20.0]}


def cave_sdf(points: np.ndarray, primitives: list[CavePrimitive] | None = None) -> np.ndarray:
    """Analytic union SDF of the simulated cave air volume (negative inside)."""
    prims = primitives or default_cave_primitives()
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    d = np.full(p.shape[0], np.inf)
    for pr in prims:
        prm = pr.params
        if pr.kind == "capsule":
            v = _capsule_sdf(p, np.asarray(prm["a"], dtype=np.float64),
                             np.asarray(prm["b"], dtype=np.float64), float(prm["ra"]), float(prm["rb"]))
        elif pr.kind == "ellipsoid":
            v = _ellipsoid_sdf(p, np.asarray(prm["center"], dtype=np.float64),
                               np.asarray(prm["radii"], dtype=np.float64))
        else:
            raise ValueError(pr.kind)
        d = np.minimum(d, v)
    return d


def simulated_cave_ground_truth(
    seed: int = 0, region_id: str = "sim_cave", split: str = "train",
    n_surface: int = 5000, n_near: int = 3000, n_uniform: int = 1500,
    n_interior: int = 1000, n_exterior: int = 1000,
    primitives: list[CavePrimitive] | None = None,
    domain: dict[str, Any] | None = None,
) -> tuple[SampleSet, dict[str, Any]]:
    """Sample the simulated cave.  Everything is marked provenance=simulated."""
    prims = primitives or default_cave_primitives()
    dom = domain or default_cave_domain()
    origin = np.asarray(dom["origin"], dtype=np.float64)
    extent = np.asarray(dom["extent"], dtype=np.float64)
    box_min = origin
    box_max = origin + extent
    rng = np.random.default_rng(seed)
    band = 1.5

    pts, tgts, ttypes, conf, prov, eik, nw, nrms = [], [], [], [], [], [], [], []

    def numeric_gradient(p: np.ndarray) -> np.ndarray:
        eps = 1e-3
        g = np.zeros_like(p)
        for ax in range(3):
            dq = np.zeros(3); dq[ax] = eps
            g[:, ax] = (cave_sdf(p + dq, prims) - cave_sdf(p - dq, prims)) / (2 * eps)
        n = np.linalg.norm(g, axis=1, keepdims=True)
        return g / np.maximum(n, 1e-12)

    # surface samples by rejection near the zero set
    got = 0
    rounds = 0
    while got < n_surface and rounds < 200:
        rounds += 1
        cand = rng.uniform(box_min, box_max, size=(n_surface * 4, 3))
        d = cave_sdf(cand, prims)
        sel = cand[np.abs(d) < 0.12]
        if sel.shape[0] == 0:
            continue
        take = min(n_surface - got, sel.shape[0])
        sel = sel[:take]
        pts.append(sel)
        tgts.append(np.zeros(take))
        ttypes.extend([CAVE_TARGET_TYPE] * take)
        conf.append(np.ones(take))
        prov.extend(["simulated"] * take)
        eik.append(np.ones(take))
        nw.append(np.ones(take))
        nrms.append(numeric_gradient(sel))
        got += take
    # near-surface
    n = n_near
    cand = rng.uniform(box_min, box_max, size=(n * 20, 3))
    d = cave_sdf(cand, prims)
    sel = cand[(np.abs(d) < band) & (np.abs(d) > 0.1)][:n]
    dsel = cave_sdf(sel, prims)
    k = sel.shape[0]
    pts.append(sel); tgts.append(dsel); ttypes.extend([CAVE_TARGET_TYPE] * k)
    conf.append(np.full(k, 0.95)); prov.extend(["simulated"] * k)
    eik.append(np.full(k, 0.8)); nw.append(np.full(k, 0.7)); nrms.append(numeric_gradient(sel))
    # uniform
    cand = rng.uniform(box_min, box_max, size=(n_uniform, 3))
    d = cave_sdf(cand, prims)
    pts.append(cand); tgts.append(d); ttypes.extend([CAVE_TARGET_TYPE] * n_uniform)
    conf.append(np.full(n_uniform, 0.85)); prov.extend(["simulated"] * n_uniform)
    eik.append(np.full(n_uniform, 0.1)); nw.append(np.zeros(n_uniform)); nrms.append(np.zeros((n_uniform, 3)))
    # interior (inside cave air) and exterior (rock)
    cand = rng.uniform(box_min, box_max, size=(n_interior * 30, 3))
    d = cave_sdf(cand, prims)
    ins = cand[d < -0.05][:n_interior]
    di = cave_sdf(ins, prims)
    pts.append(ins); tgts.append(di); ttypes.extend([CAVE_TARGET_TYPE] * len(ins))
    conf.append(np.full(len(ins), 0.9)); prov.extend(["simulated"] * len(ins))
    eik.append(np.full(len(ins), 0.1)); nw.append(np.zeros(len(ins))); nrms.append(np.zeros((len(ins), 3)))
    out = cand[d > 0.05][:n_exterior]
    do = cave_sdf(out, prims)
    pts.append(out); tgts.append(do); ttypes.extend([CAVE_TARGET_TYPE] * len(out))
    conf.append(np.full(len(out), 0.9)); prov.extend(["simulated"] * len(out))
    eik.append(np.full(len(out), 0.1)); nw.append(np.zeros(len(out))); nrms.append(np.zeros((len(out), 3)))

    points = np.concatenate(pts, axis=0)
    ntot = points.shape[0]
    samples = SampleSet(
        points=points, targets=np.concatenate(tgts),
        target_type=np.asarray(ttypes, dtype="U24"),
        confidence=np.concatenate(conf).astype(np.float32),
        provenance=np.full(ntot, "simulated", dtype="U12"),
        region=np.full(ntot, region_id, dtype="U40"),
        split=np.full(ntot, split, dtype="U16"),
        eikonal_weight=np.concatenate(eik).astype(np.float32),
        normal_weight=np.concatenate(nw).astype(np.float32),
        normals=np.concatenate(nrms, axis=0).astype(np.float32),
        metadata={
            "source_type": "simulated_cave",
            "provenance": "simulated",
            "region": region_id, "split": split, "seed": seed,
            "domain_min": box_min.tolist(), "domain_max": box_max.tolist(),
            "sign_convention": "negative inside cave air void, positive in rock",
            "note": "SIMULATED cave geometry (analytic union of capsules/ellipsoids); not measured data.",
            "primitives": [{"kind": p.kind, "params": p.params} for p in prims],
            "field_classification": {
                "dominant_field_class": APPROXIMATE_SDF,
                "is_exact_sdf": False,
                "target_type": CAVE_TARGET_TYPE,
                "per_primitive": {
                    "capsule_tapered": APPROXIMATE_SDF,
                    "ellipsoid": APPROXIMATE_SDF,
                    "union_min": APPROXIMATE_SDF,
                },
                "note": "Intersection of variable-radius capsules (tapered approximation) and approximate ellipsoid distance formula; analytic min-union of approximate fields is not an exact Euclidean SDF.",
            },
        },
    )
    field = cave_field_data(prims, origin, extent, voxel_size=0.5)
    field["domain_min"] = box_min.tolist()
    field["domain_max"] = box_max.tolist()
    field["primitives"] = [{"kind": p.kind, "params": p.params} for p in prims]
    return samples, field


def cave_field_data(primitives: list[CavePrimitive] | None, origin, extent,
                    voxel_size: float = 0.5) -> dict[str, Any]:
    """Occupancy (air void = True) and voxel SDF for topology evaluation."""
    prims = primitives or default_cave_primitives()
    origin = np.asarray(origin, dtype=np.float64)
    extent = np.asarray(extent, dtype=np.float64)
    dims = np.maximum(8, np.round(extent / voxel_size).astype(int))
    xs = origin[0] + (np.arange(dims[0]) + 0.5) * voxel_size
    ys = origin[1] + (np.arange(dims[1]) + 0.5) * voxel_size
    zs = origin[2] + (np.arange(dims[2]) + 0.5) * voxel_size
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    d = cave_sdf(pts, prims).reshape(dims)
    occ = d < 0.0
    return {
        "occupancy": occ,  # True = inside cave void
        "sdf": d.astype(np.float32),
        "origin": origin, "voxel_size": float(voxel_size), "dims": tuple(int(x) for x in dims),
        "semantics": "occupancy True = cave air void (inside solid)",
    }


def cave_point_cloud(samples: SampleSet, n: int = 20000, noise_std: float = 0.04,
                     seed: int = 0) -> np.ndarray:
    """Noisy point cloud sampled around the cave walls (simulated LiDAR-like)."""
    rng = np.random.default_rng(seed)
    surf = samples.points[samples.normal_weight > 0]
    idx = rng.integers(0, surf.shape[0], size=n)
    pts = surf[idx] + rng.normal(0.0, noise_std, size=(n, 3))
    return pts


# compatibility registry lives in datasets.field_types.TARGET_TYPE_WEIGHT
TARGET_TYPE_WEIGHT.setdefault(CAVE_TARGET_TYPE, 1.0)
