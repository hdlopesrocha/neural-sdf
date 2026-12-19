"""Genetic operators: structural SDF-graph mutation, compatible subtree
crossover, architectural hyperparameter mutation and genome crossover.
Every produced graph is validated; invalid offspring are rejected cleanly by
returning None (and a reason via the optional audit list)."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from ..grammar.graph import GraphNode, SdfGraph
from ..grammar.operators import default_params
from .genome import Genome, validate_genome

PRIMITIVE_TERRAIN = ["ridge_segment", "valley_segment", "channel_segment", "cliff_segment", "plane"]


def _domain_view(domain_min, domain_max):
    dmin = np.asarray(domain_min, dtype=np.float64)
    dmax = np.asarray(domain_max, dtype=np.float64)
    size = dmax - dmin
    return dmin, dmax, size


def random_primitive_params(op: str, rng: np.random.Generator, domain_min, domain_max) -> dict[str, Any]:
    dmin, dmax, size = _domain_view(domain_min, domain_max)
    x0, y0, z0 = dmin
    x1, y1, z1 = dmax
    lx, ly, lz = size
    relief = max(ly, 1.0)

    def rnd_xz():
        return [float(rng.uniform(x0, x1)), float(rng.uniform(z0, z1))]

    p = default_params(op)
    if op == "ridge_segment":
        p["a"] = rnd_xz(); p["b"] = rnd_xz()
        p["crest_y"] = float(rng.uniform(y0 + 0.55 * relief, y0 + 0.95 * relief))
        p["half_width"] = float(rng.uniform(0.05, 0.25) * min(lx, lz))
        p["height"] = float(rng.uniform(0.05, 0.35) * relief)
    elif op == "valley_segment":
        p["a"] = rnd_xz(); p["b"] = rnd_xz()
        p["rim_y"] = float(rng.uniform(y0 + 0.45 * relief, y0 + 0.8 * relief))
        p["half_width"] = float(rng.uniform(0.05, 0.25) * min(lx, lz))
        p["depth"] = float(rng.uniform(0.02, 0.18) * relief)
    elif op == "channel_segment":
        p["a"] = rnd_xz(); p["b"] = rnd_xz()
        p["rim_y"] = float(rng.uniform(y0 + 0.45 * relief, y0 + 0.8 * relief))
        p["half_width"] = float(rng.uniform(0.04, 0.2) * min(lx, lz))
        p["depth"] = float(rng.uniform(0.02, 0.15) * relief)
        p["flat_half_width"] = 0.2 * p["half_width"]
    elif op == "cliff_segment":
        a = rnd_xz()
        ang = rng.uniform(0, 2 * np.pi)
        length = rng.uniform(0.05, 0.2) * min(lx, lz)
        b = [float(np.clip(a[0] + np.cos(ang) * length, x0, x1)), float(np.clip(a[1] + np.sin(ang) * length, z0, z1))]
        p["a"] = a; p["b"] = b
        p["base_y"] = float(rng.uniform(y0 + 0.3 * relief, y0 + 0.6 * relief))
        p["top_y"] = float(p["base_y"] + rng.uniform(0.05, 0.25) * relief)
        lo = max(0.5, 0.002 * min(lx, lz))
        hi = max(lo * 2.0, 0.02 * min(lx, lz))
        p["half_thickness"] = float(rng.uniform(lo, hi))
    elif op == "plane":
        p["n"] = [0.0, 1.0, 0.0]
        p["offset"] = float(rng.uniform(y0 + 0.2 * relief, y0 + 0.7 * relief))
    elif op == "sphere":
        p["center"] = [float(rng.uniform(x0, x1)), float(rng.uniform(y0, y1)), float(rng.uniform(z0, z1))]
        p["radius"] = float(rng.uniform(0.03, 0.15) * min(lx, ly, lz))
    return p


def _graph_from_dict(d: dict[str, Any]) -> SdfGraph:
    return SdfGraph.from_dict(copy.deepcopy(d))


def _finalize(g: SdfGraph, limits: dict[str, Any], op_name: str) -> SdfGraph | None:
    g = g.prune_unreachable()
    if g.validate():
        return None
    c = g.complexity()
    if c["nodes"] > int(limits.get("max_graph_nodes", 64)):
        return None
    if c["parameters"] > int(limits.get("max_graph_parameters", 400)):
        return None
    return g


def mutate_add_primitive(graph: dict[str, Any], rng: np.random.Generator, domain_min, domain_max,
                         limits: dict[str, Any], op: str | None = None) -> dict[str, Any] | None:
    g = _graph_from_dict(graph)
    old_root = g.root
    op = op or str(rng.choice(PRIMITIVE_TERRAIN))
    params = random_primitive_params(op, rng, domain_min, domain_max)
    pid = g.add(op, params=params, feature=op.replace("_segment", ""))
    combine = "smooth_subtraction" if op in ("valley_segment", "channel_segment") else "smooth_union"
    k = float(rng.uniform(15.0, 80.0))
    g.add(combine, [old_root, pid], params={"k": k})
    out = _finalize(g, limits, "add_primitive")
    return out.to_dict() if out else None


def _subtree_ids(g: SdfGraph, node_id: int) -> set[int]:
    seen: set[int] = set()
    stack = [node_id]
    while stack:
        n = stack.pop()
        if n in seen or n < 0 or n >= len(g.nodes):
            continue
        seen.add(n)
        stack.extend(g.nodes[n].inputs)
    return seen


def mutate_remove_primitive(graph: dict[str, Any], rng: np.random.Generator, limits: dict[str, Any]) -> dict[str, Any] | None:
    g = _graph_from_dict(graph)
    prims = [n for n in g.nodes if n.kind == "primitive"]
    if len(prims) <= 1 or len(g.nodes) <= 1:
        return None
    leaf = prims[int(rng.integers(0, len(prims)))]
    if leaf.id == g.root:
        return None
    # find parent operator that uses leaf
    parent = None
    for n in g.nodes:
        if n.kind == "operator" and leaf.id in n.inputs:
            parent = n
            break
    if parent is None:
        return None
    if parent.kind == "operator" and len(parent.inputs) == 2:
        sibling = parent.inputs[0] if parent.inputs[1] == leaf.id else parent.inputs[1]
        if parent.id == g.root:
            g.root = sibling
        else:
            for n in g.nodes:
                n.inputs = [sibling if i == parent.id else i for i in n.inputs]
    elif leaf.id in parent.inputs and parent is g.root:
        return None
    else:
        return None
    out = _finalize(g, limits, "remove_primitive")
    return out.to_dict() if out else None


def mutate_replace_primitive(graph: dict[str, Any], rng: np.random.Generator, domain_min, domain_max,
                             limits: dict[str, Any]) -> dict[str, Any] | None:
    g = _graph_from_dict(graph)
    prims = [n for n in g.nodes if n.kind == "primitive"]
    if not prims:
        return None
    node = prims[int(rng.integers(0, len(prims)))]
    choices = [p for p in PRIMITIVE_TERRAIN if p != node.op]
    new_op = str(rng.choice(choices))
    node.op = new_op
    node.params = random_primitive_params(new_op, rng, domain_min, domain_max)
    node.feature = new_op.replace("_segment", "")
    out = _finalize(g, limits, "replace_primitive")
    return out.to_dict() if out else None


def mutate_change_operator(graph: dict[str, Any], rng: np.random.Generator, limits: dict[str, Any]) -> dict[str, Any] | None:
    g = _graph_from_dict(graph)
    ops = [n for n in g.nodes if n.kind == "operator" and n.op in
           ("union", "intersection", "subtraction", "smooth_union", "smooth_intersection", "smooth_subtraction")]
    if not ops:
        return None
    node = ops[int(rng.integers(0, len(ops)))]
    variants = {
        "union": "smooth_union", "smooth_union": "union",
        "intersection": "smooth_intersection", "smooth_intersection": "intersection",
        "subtraction": "smooth_subtraction", "smooth_subtraction": "subtraction",
    }
    node.op = variants[node.op]
    if node.op.startswith("smooth"):
        if "k" not in node.params:
            node.params["k"] = float(rng.uniform(10.0, 60.0))
    else:
        node.params.pop("k", None)
    out = _finalize(g, limits, "change_operator")
    return out.to_dict() if out else None


def mutate_change_connection(graph: dict[str, Any], rng: np.random.Generator, limits: dict[str, Any]) -> dict[str, Any] | None:
    g = _graph_from_dict(graph)
    cands = [n for n in g.nodes if n.kind == "operator" and n.op in ("subtraction", "smooth_subtraction") and len(n.inputs) == 2]
    if not cands:
        return None
    node = cands[int(rng.integers(0, len(cands)))]
    node.inputs = [node.inputs[1], node.inputs[0]]
    out = _finalize(g, limits, "change_connection")
    return out.to_dict() if out else None


def mutate_perturb_k(graph: dict[str, Any], rng: np.random.Generator, limits: dict[str, Any]) -> dict[str, Any] | None:
    g = _graph_from_dict(graph)
    cands = [n for n in g.nodes if n.kind == "operator" and "k" in n.params]
    if not cands:
        return None
    node = cands[int(rng.integers(0, len(cands)))]
    node.params["k"] = float(np.clip(float(node.params["k"]) * float(rng.uniform(0.5, 1.8)), 1e-3, 1e5))
    out = _finalize(g, limits, "perturb_k")
    return out.to_dict() if out else None


def mutate_wrap_deformation(graph: dict[str, Any], rng: np.random.Generator, domain_min, domain_max,
                            limits: dict[str, Any]) -> dict[str, Any] | None:
    g = _graph_from_dict(graph)
    dmin, dmax, size = _domain_view(domain_min, domain_max)
    relief = max(float(size[1]), 1.0)
    if any(n.op == "bounded_deformation" for n in g.nodes):
        # perturb the existing deformation amplitude (bounded) instead of stacking
        node = next(n for n in g.nodes if n.op == "bounded_deformation")
        node.params["amplitude"] = float(np.clip(float(node.params["amplitude"]) * float(rng.uniform(0.6, 1.5)), 0.0, 0.1 * relief))
    else:
        fn = max(1.0, float(size[0]))
        amp = float(rng.uniform(0.005, 0.03) * relief)
        direction = [float(x) for x in rng.normal(size=3)]
        nrm = float(np.linalg.norm(direction)) or 1.0
        direction = [x / nrm for x in direction]
        freq = [float(rng.uniform(-1.5, 1.5) / fn), float(rng.uniform(-1.5, 1.5) / max(float(size[1]), 1.0)),
                float(rng.uniform(-1.5, 1.5) / max(float(size[2]), 1.0))]
        old_root = g.root
        g.add("bounded_deformation", [old_root], params={
            "amplitude": amp, "direction": direction, "frequency": freq, "phase": float(rng.uniform(0, 2 * np.pi)),
        }, feature="deformation")
    out = _finalize(g, limits, "bounded_deformation")
    return out.to_dict() if out else None


def mutate_introduce_macro(graph: dict[str, Any], rng: np.random.Generator, library, limits: dict[str, Any]) -> dict[str, Any] | None:
    if library is None or not library.items:
        return None
    g = _graph_from_dict(graph)
    keys = g.subtree_keys()
    candidates = []
    for name, macro in library.items.items():
        for node in g.nodes:
            if node.kind in ("primitive", "macro"):
                continue
            if keys[node.id] == macro.pattern_key:
                candidates.append((node.id, macro))
    if not candidates:
        return None
    node_id, macro = candidates[int(rng.integers(0, len(candidates)))]
    from ..grammar.discovery import _extract_args_for_occurrence
    args = _extract_args_for_occurrence(g, node_id, macro)
    # replace node with macro node via prune (children become unreachable)
    g.nodes[node_id].kind = "macro"
    g.nodes[node_id].op = f"macro:{macro.name}"
    g.nodes[node_id].params = {"name": macro.name, "version": macro.version, "args": args}
    g.nodes[node_id].inputs = []
    out = _finalize(g, limits, "introduce_macro")
    if out is None:
        return None
    # Validate with the library that the macro exists.
    if out.validate(library):
        return None
    return out.to_dict()


def graft_subtree(ga: SdfGraph, node_a: int, gb: SdfGraph, node_b: int) -> SdfGraph | None:
    """Return a new graph: ga with the subtree rooted at node_a replaced by
    gb's subtree rooted at node_b.  Returns None if the result is invalid."""
    if node_a == ga.root:
        # replacing the whole root: just take gb's subgraph as the new graph
        ids_b = _subtree_ids(gb, node_b)
        nodes = []
        remap = {}
        for n in gb.nodes:
            if n.id in ids_b:
                nn = GraphNode(id=len(nodes), kind=n.kind, op=n.op, inputs=[remap[i] for i in n.inputs],
                               params=copy.deepcopy(n.params), feature=n.feature, meta=copy.deepcopy(n.meta))
                nodes.append(nn)
                remap[n.id] = nn.id
        return SdfGraph(nodes, root=remap[node_b])
    ids_a = _subtree_ids(ga, node_a)
    ids_b = _subtree_ids(gb, node_b)
    nodes: list[GraphNode] = []
    # 1. cloned B subtree first (ids < everything else)
    remap_b: dict[int, int] = {}
    for n in gb.nodes:
        if n.id in ids_b:
            nn = GraphNode(id=len(nodes), kind=n.kind, op=n.op, inputs=[remap_b[i] for i in n.inputs],
                           params=copy.deepcopy(n.params), feature=n.feature, meta=copy.deepcopy(n.meta))
            nodes.append(nn)
            remap_b[n.id] = nn.id
    b_root = remap_b[node_b]
    # 2. kept A nodes, substituting references to node_a with b_root
    remap_a: dict[int, int] = {}
    for n in ga.nodes:
        if n.id in ids_a:
            continue
        new_inputs = []
        for i in n.inputs:
            if i == node_a:
                new_inputs.append(b_root)
            elif i in remap_a:
                new_inputs.append(remap_a[i])
            else:
                return None  # input outside kept set (should not happen for a subtree)
        nn = GraphNode(id=len(nodes), kind=n.kind, op=n.op, inputs=new_inputs,
                       params=copy.deepcopy(n.params), feature=n.feature, meta=copy.deepcopy(n.meta))
        nodes.append(nn)
        remap_a[n.id] = nn.id
    new_root = remap_a[ga.root]
    g = SdfGraph(nodes, root=new_root)
    return g if not g.validate() else None


def crossover_graphs(ga_dict: dict[str, Any], gb_dict: dict[str, Any], rng: np.random.Generator,
                     limits: dict[str, Any], attempts: int = 12) -> dict[str, Any] | None:
    ga = _graph_from_dict(ga_dict)
    gb = _graph_from_dict(gb_dict)
    if len(ga.nodes) <= 1 or len(gb.nodes) <= 1:
        return None
    for _ in range(attempts):
        na = ga.nodes[int(rng.integers(0, len(ga.nodes)))]
        cands = [n for n in gb.nodes if n.op == na.op and n.id != gb.root]
        if not cands:
            continue
        nb = cands[int(rng.integers(0, len(cands)))]
        child = graft_subtree(ga, na.id, gb, nb.id)
        if child is None:
            continue
        child = child.prune_unreachable()
        c = child.complexity()
        if c["nodes"] <= int(limits.get("max_graph_nodes", 64)) and c["parameters"] <= int(limits.get("max_graph_parameters", 400)):
            return child.to_dict()
    return None


FEATURE_NAMES = ("ridge", "valley", "cliff", "river", "lake", "cave", "tunnel", "chamber", "thin_structure", "layer")


def mutate_encoding_config(genome: Genome, rng: np.random.Generator) -> Genome:
    """Mutate neural encoding / Fourier features / hash-grid configuration."""
    out = genome.copy_with()
    neural = copy.deepcopy(out.neural or {})
    enc = str(neural.get("encoding", "fourier"))
    choices = [e for e in ("fourier", "fourier_hash", "hash", "none") if e != enc] or ["fourier"]
    new_enc = str(rng.choice(choices))
    neural["encoding"] = new_enc
    fourier = neural.setdefault("fourier", {"num_frequencies": 4, "include_input": True,
                                             "sigma": 1.0, "axis_aligned": False, "seed": 0})
    hc = neural.setdefault("hash", {"num_levels": 3, "base_resolution": 4, "max_resolution": 16,
                                     "features_per_level": 2, "table_size": 512})
    if new_enc in ("fourier", "fourier_hash"):
        fourier["num_frequencies"] = int(rng.integers(2, 7))
        fourier["sigma"] = float(rng.choice([0.5, 1.0, 1.5]))
    if new_enc in ("hash", "fourier_hash"):
        levels = int(rng.integers(2, 5))
        base = int(rng.choice([4, 6, 8]))
        hc["num_levels"] = levels
        hc["base_resolution"] = base
        hc["max_resolution"] = min(64, base * (2 ** (levels - 1)))
        hc["features_per_level"] = int(rng.choice([1, 2, 3, 4]))
        hc["table_size"] = int(rng.choice([256, 512, 1024]))
    if bool(rng.random() < 0.35):
        mlp = neural.setdefault("mlp", {"width": 48, "depth_hidden": 2, "activation": "silu", "final_scale": 1.0})
        mlp["width"] = int(rng.choice([16, 24, 32, 48, 64]))
    neural["seed"] = int(neural.get("seed", 0)) + int(rng.integers(1, 1000))
    out.neural = neural
    out.mutation_log.append(f"encoding:{new_enc}")
    return out


def mutate_spatial_representation(genome: Genome, rng: np.random.Generator) -> Genome:
    """Mutate spatial decomposition / tile list / LoD allocation policy."""
    out = genome.copy_with()
    sp = copy.deepcopy(out.spatial or {})
    sp.setdefault("decomposition", "global")
    sp.setdefault("tiles", [])
    sp.setdefault("lod_allocation", "uniform")
    mode = int(rng.integers(0, 4))
    if mode == 0:
        sp["decomposition"] = "tiled" if sp.get("decomposition") == "global" else "global"
        if sp["decomposition"] == "tiled" and not sp["tiles"]:
            n = int(rng.integers(2, 6))
            for k in range(n):
                sp["tiles"].append({"tile": k, "lod": int(rng.integers(0, 3))})
    elif mode == 1:
        sp["lod_allocation"] = str(rng.choice(["uniform", "feature_weighted", "spatial"]))
    elif mode == 2 and len(sp["tiles"]) < 64:
        sp["decomposition"] = "tiled"
        sp["tiles"].append({"tile": len(sp["tiles"]), "lod": int(rng.integers(0, 3))})
    elif sp["tiles"]:
        sp["tiles"].pop(int(rng.integers(0, len(sp["tiles"]))))
        if not sp["tiles"]:
            sp["decomposition"] = "global"
    out.spatial = sp
    out.mutation_log.append(f"spatial:{mode}")
    return out


def mutate_hierarchical_representation(genome: Genome, rng: np.random.Generator) -> Genome:
    """Mutate hierarchical representation / local residual allocations."""
    out = genome.copy_with()
    hier = copy.deepcopy(out.hierarchical or {})
    hier.setdefault("enabled", False)
    hier.setdefault("octree_levels", 0)
    hier.setdefault("local_residuals", [])
    mode = int(rng.integers(0, 4))
    if mode == 0:
        hier["enabled"] = not bool(hier.get("enabled", False))
        if hier["enabled"] and int(hier.get("octree_levels", 0)) == 0:
            hier["octree_levels"] = int(rng.integers(1, 5))
    elif mode == 1:
        hier["octree_levels"] = int(np.clip(int(hier.get("octree_levels", 0)) + int(rng.choice([-1, 1])), 0, 8))
        if hier["octree_levels"] > 0:
            hier["enabled"] = True
    elif mode == 2 and len(hier["local_residuals"]) < 32:
        hier["enabled"] = True
        hier["local_residuals"].append({
            "tile": int(rng.integers(0, 8)),
            "amplitude": float(rng.uniform(0.5, 40.0)),
            "enabled": True,
        })
    elif hier["local_residuals"]:
        hier["local_residuals"].pop(int(rng.integers(0, len(hier["local_residuals"]))))
    out.hierarchical = hier
    out.mutation_log.append(f"hierarchical:{mode}")
    return out


def mutate_feature_and_shared_components(genome: Genome, rng: np.random.Generator) -> Genome:
    """Add/remove geological feature-specific or shared reusable components."""
    out = genome.copy_with()
    fc = copy.deepcopy(out.feature_components or [])
    sc = copy.deepcopy(out.shared_components or [])
    mode = int(rng.integers(0, 4))
    if mode == 0 and len(fc) < 32:
        feature = str(rng.choice(FEATURE_NAMES))
        fc.append({
            "feature": feature,
            "importance": float(rng.uniform(0.5, 5.0)),
            "component": {"kind": str(rng.choice(["graph_node", "residual", "octree_ref"])),
                          "op": str(rng.choice(PRIMITIVE_TERRAIN))},
        })
    elif mode == 1 and fc:
        fc.pop(int(rng.integers(0, len(fc))))
    elif mode == 2 and len(sc) < 64:
        sc.append({
            "kind": str(rng.choice(["graph_subgraph", "primitive_reference", "local_residual_template"])),
            "op": str(rng.choice(PRIMITIVE_TERRAIN)),
            "instances": int(rng.integers(1, 9)),
            "shared": True,
        })
    elif sc:
        sc.pop(int(rng.integers(0, len(sc))))
    out.feature_components = fc
    out.shared_components = sc
    out.mutation_log.append(f"components:{mode}")
    return out


def mutate_architecture(genome: Genome, rng: np.random.Generator) -> Genome:
    """Mutate neural architecture, encoding/hash grid, residual amplitude,
    sampling, losses and representation-level spatial/hierarchical/feature
    decomposition fields."""
    out = genome.copy_with()
    neural = copy.deepcopy(out.neural or {})
    mlp = neural.setdefault("mlp", {"width": 48, "depth_hidden": 2, "activation": "silu", "final_scale": 1.0})
    fourier = neural.setdefault("fourier", {"num_frequencies": 4, "include_input": True, "sigma": 1.0, "axis_aligned": False, "seed": 0})
    neural.setdefault("encoding", "fourier")
    neural.setdefault("seed", int(rng.integers(0, 1 << 30)))
    neural["seed"] = int(neural.get("seed", 0)) + int(rng.integers(1, 1000))
    choice = int(rng.integers(0, 10))
    if choice == 0:
        mlp["width"] = int(rng.choice([24, 32, 48, 64, 96]))
    elif choice == 1:
        mlp["depth_hidden"] = int(rng.choice([2, 3, 4]))
    elif choice == 2:
        mlp["activation"] = str(rng.choice(["silu", "tanh", "relu"]))
    elif choice == 3:
        fourier["num_frequencies"] = int(rng.integers(3, 7))
    elif choice == 4:
        amp = float((out.residual or {}).get("amplitude", 20.0))
        amp = float(np.clip(amp * float(rng.uniform(0.5, 2.0)), 1.0, 120.0))
        out.residual = {"enabled": True, "amplitude": amp}
        if bool(rng.random() < 0.25):
            out.residual["enabled"] = False
    elif choice == 5:
        mix = copy.deepcopy(out.sampling.get("mixture", {}))
        for k in list(mix.keys()):
            mix[k] = float(max(0.02, mix[k] * float(rng.uniform(0.6, 1.5))))
        s = sum(mix.values())
        out.sampling = {"strategy": "mixed", "mixture": {k: v / s for k, v in mix.items()},
                        "error_power": float(np.clip(out.sampling.get("error_power", 2.0) * float(rng.uniform(0.8, 1.25)), 0.5, 4.0))}
    elif choice == 6:
        out = mutate_encoding_config(out, rng)
        neural = copy.deepcopy(out.neural or neural)
    elif choice == 7:
        out = mutate_spatial_representation(out, rng)
    elif choice == 8:
        out = mutate_hierarchical_representation(out, rng)
    else:
        out = mutate_feature_and_shared_components(out, rng)
    if bool(rng.random() < 0.35):
        out.loss["lambda_eikonal"] = float(np.clip(out.loss.get("lambda_eikonal", 0.08) * float(rng.uniform(0.6, 1.6)), 0.0, 0.5))
    if bool(rng.random() < 0.35):
        out.loss["lambda_normal"] = float(np.clip(out.loss.get("lambda_normal", 0.08) * float(rng.uniform(0.6, 1.6)), 0.0, 0.5))
    if bool(rng.random() < 0.2):
        out.loss["eikonal_mode"] = str(rng.choice(["auto", "unit", "off"]))
        out.loss["eikonal_surface_band_m"] = float(rng.choice([20.0, 50.0, 100.0]))
    out.neural = neural
    out.mutation_log.append(f"architecture:{choice}")
    return out


def mutate_genome(genome: Genome, rng: np.random.Generator, domain_min, domain_max,
                  limits: dict[str, Any], library=None) -> Genome | None:
    """Apply one random mutation (structural graph mutation for symbolic/hybrid
    genomes, architecture mutation for all).  Returns a validated genome or
    None if the offspring is invalid."""
    child = genome.copy_with(new_id=f"{genome.id}-m{int(rng.integers(0, 1 << 24)):06x}")
    child.mutation_log = list(genome.mutation_log)
    if child.kind in ("symbolic", "hybrid") and child.graph and ((child.kind == "symbolic") or rng.random() < 0.75):
        ops = [
            lambda g: mutate_add_primitive(g, rng, domain_min, domain_max, limits),
            lambda g: mutate_remove_primitive(g, rng, limits),
            lambda g: mutate_replace_primitive(g, rng, domain_min, domain_max, limits),
            lambda g: mutate_change_operator(g, rng, limits),
            lambda g: mutate_change_connection(g, rng, limits),
            lambda g: mutate_perturb_k(g, rng, limits),
            lambda g: mutate_wrap_deformation(g, rng, domain_min, domain_max, limits),
            lambda g: mutate_introduce_macro(g, rng, library, limits),
        ]
        weights = np.array([0.22, 0.14, 0.14, 0.14, 0.08, 0.12, 0.12, 0.04])
        weights = weights / weights.sum()
        order = rng.choice(len(ops), size=len(ops), replace=False, p=weights)
        for idx in order:
            new_graph = ops[int(idx)](child.graph)
            if new_graph is not None:
                child.graph = new_graph
                child.mutation_log.append(f"graph_op:{int(idx)}")
                break
        else:
            child = mutate_architecture(child, rng)
    else:
        child = mutate_architecture(child, rng)
    problems = validate_genome(child, limits)
    if problems:
        return None
    return child


def crossover_genomes(parent_a: Genome, parent_b: Genome, rng: np.random.Generator,
                      limits: dict[str, Any], child_id: str) -> Genome | None:
    """Compatible crossover: exchange graph subtrees when both parents carry
    explicit graphs, and combine neural architecture blocks."""
    child = parent_a.copy_with(new_id=child_id, parent_ids=[parent_a.id, parent_b.id])
    child.mutation_log = []
    if child.kind in ("symbolic", "hybrid") and parent_a.graph and parent_b.graph and rng.random() < 0.7:
        new_graph = crossover_graphs(parent_a.graph, parent_b.graph, rng, limits)
        if new_graph is not None:
            child.graph = new_graph
            child.mutation_log.append("graph_crossover")
    # architecture crossover: mix blocks from both parents
    na = copy.deepcopy(parent_a.neural or {})
    nb = copy.deepcopy(parent_b.neural or {})
    mixed = copy.deepcopy(na)
    for key in ("encoding", "fourier", "hash", "mlp"):
        if key in nb and rng.random() < 0.5:
            mixed[key] = copy.deepcopy(nb[key])
    mixed.setdefault("seed", int(rng.integers(0, 1 << 30)))
    child.neural = mixed
    if rng.random() < 0.5:
        child.residual = copy.deepcopy(parent_b.residual)
    if rng.random() < 0.5:
        child.sampling = copy.deepcopy(parent_b.sampling)
    if rng.random() < 0.5:
        child.loss = copy.deepcopy(parent_b.loss)
    # representation-level fields
    if rng.random() < 0.5:
        child.spatial = copy.deepcopy(parent_b.spatial)
    if rng.random() < 0.5:
        child.hierarchical = copy.deepcopy(parent_b.hierarchical)
    if rng.random() < 0.5:
        child.shared_components = copy.deepcopy(parent_b.shared_components)
    if rng.random() < 0.5:
        child.feature_components = copy.deepcopy(parent_b.feature_components)
    if validate_genome(child, limits):
        return None
    return child
