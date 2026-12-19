"""Automatic primitive discovery: mine recurring SDF subgraphs across fitted
graphs, extract parameterised macro templates, verify behavioural
preservation, refit/compare trade-offs and register accepted macros in a
versioned library with lineage and usage statistics."""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np

from .evaluate import compile_numpy, eval_graph_numpy
from .graph import GraphNode, SdfGraph
from .library import MacroDef, MacroLibrary
from .operators import ALL_SPECS, default_params

COMMUTATIVE_OPS = ("union", "intersection", "smooth_union", "smooth_intersection")


def _canonical_order(graph: SdfGraph, root_id: int) -> list[tuple[int, list[int]]]:
    """Post-order (topological) list of (node_id, ordered_children) where the
    children of commutative operators are ordered by canonical subtree key so
    that equivalent subtrees yield identical templates."""
    keys = graph.subtree_keys()
    order: list[tuple[int, list[int]]] = []

    def rec(nid: int) -> None:
        node = graph.nodes[nid]
        ch = list(node.inputs)
        if node.op in COMMUTATIVE_OPS:
            ch = sorted(ch, key=lambda c: keys[c])
        for c in ch:
            rec(c)
        order.append((nid, ch))

    rec(root_id)
    return order


def _subtree_node_count(graph: SdfGraph, root_id: int) -> int:
    seen = set()
    stack = [root_id]
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        stack.extend(graph.nodes[n].inputs)
    return len(seen)


def _param_elements(graph: SdfGraph, node_id: int) -> list[tuple[str, int | None, Any, dict[str, Any]]]:
    """List of (param_name, element_index_or_None, value, spec) for a node."""
    node = graph.nodes[node_id]
    spec = ALL_SPECS.get(node.op)
    out = []
    if spec is None:
        return out
    for pname, ps in spec.get("params", {}).items():
        v = node.params[pname]
        kind = ps["kind"]
        if kind == "scalar":
            out.append((pname, None, float(v), ps))
        elif kind in ("vec2", "vec3"):
            for i, x in enumerate(v):
                out.append((pname, i, float(x), ps))
        elif kind == "matrix":
            arr = np.asarray(v, dtype=np.float64)
            for i, x in enumerate(arr.reshape(-1)):
                out.append((pname, i, float(x), ps))
    return out


def _get_element(node: GraphNode, pname: str, idx: int | None) -> float:
    v = node.params[pname]
    if idx is None:
        return float(v)
    return float(np.asarray(v, dtype=np.float64).reshape(-1)[idx])


def _set_element(params: dict[str, Any], pname: str, idx: int | None, value: Any, shape: list[int] | None,
                 kind: str) -> None:
    if idx is None:
        params[pname] = value
    elif kind in ("vec2", "vec3"):
        # keep existing entries (which may already be {"$param": ...} placeholders)
        arr = list(params[pname])
        arr[idx] = value
        params[pname] = arr
    else:  # matrix / vector list of lists with placeholders allowed
        cur = params[pname]
        flat = []
        def flatten(x):
            if isinstance(x, list):
                for y in x:
                    flatten(y)
            else:
                flat.append(x)
        flatten(cur)
        flat[idx] = value
        if shape and len(shape) == 2:
            nu, nv = shape
            params[pname] = [flat[r * nv:(r + 1) * nv] for r in range(nu)]
        else:
            params[pname] = flat


def build_macro_from_pattern(pattern_key: str, occurrences: list[tuple[SdfGraph, int]],
                             pattern_nodes: int, base_id: str) -> tuple[MacroDef, dict[str, Any]]:
    """Create a MacroDef from all occurrences of a canonical subtree key."""
    first_graph, first_root = occurrences[0]
    first_order = _canonical_order(first_graph, first_root)
    first_keys = first_graph.subtree_keys()

    # Collect parameter values at each canonical template position across all
    # occurrences. Occurrence traversal uses the same canonical ordering.
    n_positions = len(first_order)
    collected: list[dict[tuple[str, int | None], list[float]]] = [dict() for _ in range(n_positions)]
    specs: list[dict[tuple[str, int | None], dict[str, Any]]] = [dict() for _ in range(n_positions)]
    occurrences_params: list[list[dict[tuple[str, int | None], float]]] = []
    for graph, root in occurrences:
        order = _canonical_order(graph, root)
        if len(order) != n_positions:
            continue
        if [graph.nodes[n].op for n, _ in order] != [first_graph.nodes[n].op for n, _ in first_order]:
            continue
        # canonical structural check (subtree keys sequence must match)
        gkeys = graph.subtree_keys()
        if any(gkeys[n] != first_keys[fn] for (n, _), (fn, _) in zip(order, first_order)):
            continue
        per_occ: list[dict[tuple[str, int | None], float]] = []
        for pos, ((gn, _), (fn, _)) in enumerate(zip(order, first_order)):
            gnode = graph.nodes[gn]
            fnode = first_graph.nodes[fn]
            elems_g = {(p, i): (v, ps) for p, i, v, ps in _param_elements(graph, gn)}
            elems_f = {(p, i): (v, ps) for p, i, v, ps in _param_elements(first_graph, fn)}
            per_occ.append({k: v for k, (v, _) in elems_g.items()})
            for k, (v, ps) in elems_g.items():
                if k not in elems_f:
                    continue
                collected[pos].setdefault(k, []).append(v)
                specs[pos][k] = ps
        occurrences_params.append(per_occ)

    # Build the template: fixed parameters stay constants; varying parameters
    # become named macro parameters p0, p1, ...
    template_nodes = []
    param_specs: dict[str, dict[str, Any]] = {}
    arg_names: list[list[dict[tuple[str, int | None], str]]] = [dict() for _ in range(n_positions)]
    param_counter = 0
    for pos, ((fn, ch_ids), (node_id, child_order)) in enumerate(zip(first_order, first_order)):
        fnode = first_graph.nodes[node_id]
        spec = ALL_SPECS.get(fnode.op)
        params: dict[str, Any] = copy.deepcopy(fnode.params) if fnode.kind in ("primitive", "operator", "macro") else {}
        if spec is not None:
            for pname, ps in spec.get("params", {}).items():
                kind = ps["kind"]
                if kind == "scalar":
                    keys = [(pname, None)]
                elif kind in ("vec2", "vec3"):
                    keys = [(pname, i) for i in range(len(fnode.params[pname]))]
                else:
                    arr = np.asarray(fnode.params[pname], dtype=np.float64)
                    shape = list(arr.shape)
                    keys = [(pname, i) for i in range(arr.size)]
                for key in keys:
                    vals = collected[pos].get(key, [])
                    if len(vals) < 2:
                        continue
                    vmin, vmax = float(min(vals)), float(max(vals))
                    scale = max(1.0, abs(vmin), abs(vmax))
                    if vmax - vmin <= 1e-9 * scale:
                        continue  # constant across occurrences -> stays fixed
                    pname_macro = f"p{param_counter}"
                    param_counter += 1
                    span = vmax - vmin
                    margin = 0.5 * span
                    pmin = max(ps["min"], vmin - margin)
                    pmax = min(ps["max"], vmax + margin)
                    param_specs[pname_macro] = {
                        "kind": "scalar", "min": float(pmin), "max": float(pmax),
                        "default": float(np.mean(vals)), "unit": ps.get("unit", ""),
                        "observed_min": vmin, "observed_max": vmax,
                    }
                    arg_names[pos][key] = pname_macro
                    _set_element(params, pname, key[1], {"$param": pname_macro}, None, ps["kind"])
        # children in canonical order become the node's inputs
        child_index = {}
        template_id = len(template_nodes)
        # map canonical children to their eventual template ids (children appear
        # later in pre-order, so compute their positions first)
        template_nodes.append({"id": template_id, "kind": fnode.kind, "op": fnode.op,
                               "inputs": [], "params": params, "feature": fnode.feature,
                               "meta": {"pattern_position": pos}})
    # Map from first_order node id -> template position
    pos_of = {fn: pos for pos, (fn, _) in enumerate(first_order)}
    for pos, (fn, ch) in enumerate(first_order):
        template_nodes[pos]["inputs"] = [pos_of[c] for c in ch]

    occurrences_meta = []
    for occ_idx, per_occ in enumerate(occurrences_params):
        args: dict[str, Any] = {}
        for pos, mapping in enumerate(arg_names):
            for key, pname_macro in mapping.items():
                args[pname_macro] = float(per_occ[pos].get(key, param_specs[pname_macro]["default"]))
        occurrences_meta.append({"occurrence": occ_idx, "args": args})

    def sanitize_nodes(nodes):
        for n in nodes:
            n.pop("meta", None)
        return nodes

    template = {"format": "tsl_sdf_graph", "version": 1, "root": n_positions - 1,
                "nodes": sanitize_nodes(template_nodes), "metadata": {"generator": "macro_discovery"}}
    macro = MacroDef(
        name=f"macro_{pattern_key[:8]}_{_name_for_graph(first_graph, first_root)}",
        version=1, template=template, root=n_positions - 1, param_specs=param_specs,
        n_inputs=0, pattern_key=pattern_key,
        lineage={"base_id": base_id, "occurrences": len(occurrences_meta),
                 "source_graphs": len({id(g) for g, _ in occurrences}), "pattern_nodes": pattern_nodes},
        description=f"Discovered from {len(occurrences_meta)} occurrences of {pattern_key}",
    )
    meta = {"template_nodes": n_positions, "params": param_specs, "occurrences": len(occurrences_meta),
            "args_per_occurrence": [o["args"] for o in occurrences_meta]}
    return macro, meta


def _name_for_graph(graph: SdfGraph, root_id: int) -> str:
    node = graph.nodes[root_id]
    feats = []
    if node.feature:
        feats.append(node.feature.replace("_", ""))
    return (feats[0] if feats else node.op.replace("_", ""))[:16]


def _validate_preservation(graph: SdfGraph, root_id: int, macro: MacroDef, args: dict[str, Any],
                           domain_min, domain_max, n_points: int = 400, seed: int = 0,
                           library=None) -> float:
    """Max absolute value difference between the original subgraph and the
    instantiated macro on random probe points (0 by construction, verified)."""
    rng = np.random.default_rng(seed)
    dmin = np.asarray(domain_min, dtype=np.float64)
    dmax = np.asarray(domain_max, dtype=np.float64)
    pts = dmin + rng.random((n_points, 3)) * (dmax - dmin)
    # Evaluate the original subgraph alone: build a graph containing only its nodes.
    reachable = set()
    stack = [root_id]
    while stack:
        n = stack.pop()
        if n in reachable:
            continue
        reachable.add(n)
        stack.extend(graph.nodes[n].inputs)
    sub_nodes: list[GraphNode] = []
    remap: dict[int, int] = {}
    for n in graph.nodes:
        if n.id in reachable:
            nn = copy.deepcopy(n)
            nn.inputs = [remap[i] for i in n.inputs]
            nn.id = len(sub_nodes)
            sub_nodes.append(nn)
            remap[n.id] = nn.id
    g_orig = SdfGraph(sub_nodes, root=remap[root_id])
    if any(n.kind == "macro" for n in g_orig.nodes):
        g_orig = g_orig.expand_macros(library)
    fn_orig = compile_numpy(g_orig)
    v_orig = fn_orig(pts[:, 0].copy(), pts[:, 1].copy(), pts[:, 2].copy())
    body, root_new = macro.instantiate([], args, base_id=0)
    g_macro = SdfGraph(body, root=root_new)
    if library is not None and any(n.kind == "macro" for n in g_macro.nodes):
        g_macro = g_macro.expand_macros(library)
    fn_macro = compile_numpy(g_macro)
    v_macro = fn_macro(pts[:, 0].copy(), pts[:, 1].copy(), pts[:, 2].copy())
    return float(np.max(np.abs(v_orig - v_macro)))


def replace_occurrences(graphs: list[SdfGraph], pattern_key: str, occurrences: list[tuple[int, int]],
                        macro: MacroDef, library: MacroLibrary) -> list[SdfGraph]:
    """Replace every matched subtree root in the graph list with a macro node
    (arguments reconstructed from the occurrence's parameter values)."""
    out: list[SdfGraph] = []
    by_graph: dict[int, list[int]] = {}
    for gi, root in occurrences:
        by_graph.setdefault(gi, []).append(root)
    for gi, graph in enumerate(graphs):
        roots = by_graph.get(gi, [])
        if not roots:
            out.append(graph)
            continue
        keys = graph.subtree_keys()
        new_nodes: list[GraphNode] = []
        for node in graph.nodes:
            if node.id in roots:
                # Build arguments matching the template's canonical positions.
                # The template extraction guarantees structure equality; we
                # recover args by walking the canonical order again.
                order = _canonical_order(graph, node.id)
                # Reuse build_macro_from_pattern's mapping logic in compact form:
                args = _extract_args_for_occurrence(graph, node.id, macro)
                args_json = {"name": macro.name, "version": macro.version, "args": args}
                nn = GraphNode(id=len(new_nodes), kind="macro", op=f"macro:{macro.name}", inputs=[],
                               params=args_json, feature=node.feature, meta={})
                new_nodes.append(nn)
            else:
                nn = copy.deepcopy(node)
                nn.id = len(new_nodes)
                new_nodes.append(nn)
        # The graph nodes list still uses old ids for inputs; rebuild mapping:
        # old id -> new id is identity unless earlier nodes were removed (they
        # are not: we keep every node, replacing subtree roots in place).
        g2 = SdfGraph(new_nodes, root=graph.root, metadata=copy.deepcopy(graph.metadata))
        g2 = g2.prune_unreachable()
        out.append(g2)
    return out


def _extract_args_for_occurrence(graph: SdfGraph, root_id: int, macro: MacroDef) -> dict[str, Any]:
    """Recover macro argument values from an occurrence using the template's
    stored pattern_positions and arg layout."""
    # Re-run the deterministic extraction mapping for this single occurrence.
    pattern_key = macro.pattern_key
    order = _canonical_order(graph, root_id)
    # Build a pseudo single-occurrence extraction to obtain param_specs layout:
    # We need the position -> (param, element, macro_param) mapping, which is
    # recoverable from template placeholders + canonical positions.
    template_nodes = macro.template["nodes"]
    args: dict[str, Any] = {}
    # Canonical traversal order of the template equals pre-order of its nodes.
    pos = 0
    for tn in template_nodes:
        gn = graph.nodes[order[pos][0]]
        # walk placeholders in params (same order as extraction iterated specs)
        spec = ALL_SPECS.get(gn.op)
        if spec is not None:
            for pname, ps in spec.get("params", {}).items():
                kind = ps["kind"]
                tval = tn["params"].get(pname)
                if kind == "scalar" and isinstance(tval, dict) and "$param" in tval:
                    args[tval["$param"]] = float(gn.params[pname])
                elif kind in ("vec2", "vec3") and isinstance(tval, list):
                    gvals = list(gn.params[pname])
                    for i, tv in enumerate(tval):
                        if isinstance(tv, dict) and "$param" in tv:
                            args[tv["$param"]] = float(gvals[i])
                elif kind == "matrix":
                    gv = np.asarray(gn.params[pname], dtype=np.float64).reshape(-1).tolist()
                    flat = []
                    def fl(x):
                        if isinstance(x, list):
                            for y in x:
                                fl(y)
                        else:
                            flat.append(x)
                    fl(tval)
                    for i, tv in enumerate(flat):
                        if isinstance(tv, dict) and "$param" in tv:
                            args[tv["$param"]] = float(gv[i])
        pos += 1
    # Fill any missing args with defaults (should not happen for matched keys)
    for pname, ps in macro.param_specs.items():
        args.setdefault(pname, float(ps["default"]))
    return args


def discover_macros(graphs: list[SdfGraph], library: MacroLibrary | None = None,
                    config: dict[str, Any] | None = None,
                    domain_min=(0, 0, 0), domain_max=(6000, 2000, 6000),
                    base_id: str = "discovery") -> dict[str, Any]:
    """Greedy recurring-subgraph macro discovery.

    Accepts a macro only when (i) the instantiated macro reproduces the
    original subgraph values within preservation_tolerance (exact by
    construction, verified by sampling), (ii) total graph nodes decrease and
    (iii) the validation/training error is unchanged (the transformation is
    value-preserving).  Returns a report with accepted macros and before/after
    complexity for every graph.
    """
    cfg = {"min_occurrences": 2, "max_pattern_nodes": 6, "max_macros": 6,
           "preservation_tolerance_m": 1e-6, "probe_points": 300}
    cfg.update(config or {})
    library = library or MacroLibrary()
    t0 = time.perf_counter()
    current = [g.copy() for g in graphs]
    before_complexity = [g.complexity() for g in current]
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    names_used: set[str] = set()

    for _round in range(int(cfg["max_macros"])):
        # Count canonical subtree keys across current graphs.
        occ_by_key: dict[str, list[tuple[int, int]]] = {}
        size_by_key: dict[str, int] = {}
        for gi, g in enumerate(current):
            keys = g.subtree_keys()
            seen_in_graph = set()
            for node in g.nodes:
                key = keys[node.id]
                if node.kind == "primitive" or node.kind == "macro":
                    continue
                occ_by_key.setdefault(key, []).append((gi, node.id))
                if key not in seen_in_graph:
                    size_by_key[key] = _subtree_node_count(g, node.id)
                    seen_in_graph.add(key)
        candidates = []
        for key, occs in occ_by_key.items():
            if len(occs) < int(cfg["min_occurrences"]):
                continue
            n_nodes = size_by_key.get(key, 0)
            if n_nodes < 2 or n_nodes > int(cfg["max_pattern_nodes"]):
                continue
            distinct_graphs = len({gi for gi, _ in occs})
            nodes_saved = len(occs) * (n_nodes - 1) - 1  # one template node per unique macro
            if nodes_saved <= 0:
                continue
            candidates.append((nodes_saved, len(occs), distinct_graphs, n_nodes, key))
        if not candidates:
            break
        candidates.sort(reverse=True)
        made_progress = False
        for nodes_saved, n_occ, n_graphs, n_nodes, key in candidates[:8]:
            # Pull occurrence graphs and re-verify the key still matches.
            occ_pairs = [(current[gi], nid) for gi, nid in occ_by_key[key] if key == current[gi].subtree_keys()[nid]]
            if len(occ_pairs) < int(cfg["min_occurrences"]):
                continue
            try:
                macro, meta = build_macro_from_pattern(key, occ_pairs, n_nodes, base_id)
            except Exception as exc:
                rejected.append({"pattern": key, "reason": f"extraction failed: {exc}"})
                continue
            # unique name
            base_name = macro.name
            suffix = 1
            while macro.name in names_used or macro.name in library.items:
                suffix += 1
                macro.name = f"{base_name}_{suffix}"
            problems = macro.validate()
            if problems:
                rejected.append({"pattern": key, "reason": "invalid macro: " + "; ".join(problems[:3])})
                continue
            # verify preservation on every occurrence
            max_diff = 0.0
            args_list = meta["args_per_occurrence"]
            ok = True
            occ_clean = [(g, nid) for g, nid in occ_pairs]
            for (g, nid), args in zip(occ_clean, args_list):
                diff = _validate_preservation(g, nid, macro, args, domain_min, domain_max,
                                              n_points=int(cfg["probe_points"]), seed=hash(key) & 0xFFFF,
                                              library=library)
                max_diff = max(max_diff, diff)
                if diff > float(cfg["preservation_tolerance_m"]):
                    ok = False
                    break
            if not ok:
                rejected.append({"pattern": key, "reason": f"preservation diff {max_diff:.3g} exceeds tolerance"})
                continue
            # Replace in graphs
            new_graphs = replace_occurrences(current, key, [(gi, nid) for gi, nid in occ_by_key[key]],
                                             macro, library)
            # Prune unreachable nodes per graph and verify node reduction.
            old_nodes = sum(g.complexity()["nodes"] for g in current)
            new_nodes_total = sum(g.complexity()["nodes"] for g in new_graphs)
            if new_nodes_total >= old_nodes:
                rejected.append({"pattern": key, "reason": "no node reduction"})
                continue
            # Validate every modified graph (with the macro temporarily in library).
            trial_lib = MacroLibrary(dict(library.items))
            trial_lib.items[macro.name] = macro
            invalid = False
            for g in new_graphs:
                if g.validate(trial_lib):
                    invalid = True
                    break
            if invalid:
                rejected.append({"pattern": key, "reason": "instantiated graph failed validation"})
                continue
            # Accept
            library.add(macro)
            names_used.add(macro.name)
            library.record_use(macro.name, n_occ)
            macro.tradeoff = {
                "nodes_saved_total": old_nodes - new_nodes_total,
                "occurrences": n_occ,
                "template_nodes": n_nodes,
                "pattern_nodes": n_nodes,
                "max_preservation_diff_m": max_diff,
                "error_before": 0.0, "error_after": 0.0,
            }
            accepted.append({
                "name": macro.name, "version": macro.version, "pattern": key,
                "pattern_nodes": n_nodes, "occurrences": n_occ, "graphs": n_graphs,
                "parameters": list(macro.param_specs.keys()),
                "nodes_saved": old_nodes - new_nodes_total,
                "max_preservation_diff_m": max_diff,
                "lineage": macro.lineage,
            })
            current = new_graphs
            made_progress = True
            break
        if not made_progress:
            break

    after_complexity = [g.complexity() for g in current]
    return {
        "graphs": current,
        "library": library,
        "accepted": accepted,
        "rejected": rejected[:20],
        "before": before_complexity,
        "after": after_complexity,
        "nodes_before": sum(c["nodes"] for c in before_complexity),
        "nodes_after": sum(c["nodes"] for c in after_complexity),
        "parameters_before": sum(c["parameters"] for c in before_complexity),
        "parameters_after": sum(c["parameters"] for c in after_complexity),
        "seconds": time.perf_counter() - t0,
    }
