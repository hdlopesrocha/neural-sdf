"""Versioned discovered-primitive (macro) library with lineage and usage
statistics.  A macro is a parameterised SDF template extracted from recurring
subgraphs; instantiating it substitutes arguments and (optional) input nodes.
"""

from __future__ import annotations

import copy
import datetime as _dt
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .graph import GraphNode, SdfGraph, _kind_for_op
from .operators import ALL_SPECS

LIBRARY_SCHEMA_VERSION = 1


def _substitute(value: Any, args: dict[str, Any]) -> Any:
    if isinstance(value, dict) and "$param" in value and len(value) == 1:
        pname = value["$param"]
        if pname not in args:
            raise KeyError(f"macro argument missing: {pname}")
        return copy.deepcopy(args[pname])
    if isinstance(value, dict):
        return {k: _substitute(v, args) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute(v, args) for v in value]
    return value


@dataclass
class MacroDef:
    name: str
    version: int = 1
    template: dict[str, Any] = field(default_factory=dict)  # graph dict
    root: int = 0
    param_specs: dict[str, dict[str, Any]] = field(default_factory=dict)
    n_inputs: int = 0
    pattern_key: str = ""
    lineage: dict[str, Any] = field(default_factory=dict)
    usage_count: int = 0
    preservation_tolerance_m: float = 1.0e-6
    tradeoff: dict[str, Any] = field(default_factory=dict)
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "version": self.version, "template": self.template, "root": self.root,
            "param_specs": self.param_specs, "n_inputs": self.n_inputs, "pattern_key": self.pattern_key,
            "lineage": self.lineage, "usage_count": self.usage_count,
            "preservation_tolerance_m": self.preservation_tolerance_m, "tradeoff": self.tradeoff,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MacroDef":
        return cls(
            name=d["name"], version=int(d.get("version", 1)), template=d["template"],
            root=int(d.get("root", len(d["template"]["nodes"]) - 1)),
            param_specs=d.get("param_specs", {}), n_inputs=int(d.get("n_inputs", 0)),
            pattern_key=d.get("pattern_key", ""), lineage=d.get("lineage", {}),
            usage_count=int(d.get("usage_count", 0)),
            preservation_tolerance_m=float(d.get("preservation_tolerance_m", 1e-6)),
            tradeoff=d.get("tradeoff", {}), description=d.get("description", ""),
        )

    def template_graph(self) -> SdfGraph:
        return SdfGraph.from_dict(self.template)

    def instantiate(self, input_ids: list[int], args: dict[str, Any] | None = None,
                    base_id: int = 0) -> tuple[list[GraphNode], int]:
        """Instantiate the template as fresh nodes with ids starting at base_id.
        Returns (nodes, root_id).  Input placeholder nodes map to input_ids."""
        args = args or {}
        tgraph = self.template
        mapping: dict[int, int] = {}
        out: list[GraphNode] = []
        for tn in tgraph["nodes"]:
            tid = int(tn["id"])
            kind = tn.get("kind") or _kind_for_op(tn["op"])
            if kind == "input":
                idx = int(tn.get("meta", {}).get("index", 0))
                if idx >= len(input_ids):
                    raise ValueError(f"macro {self.name}: missing input {idx}")
                mapping[tid] = int(input_ids[idx])
                continue
            params = _substitute(copy.deepcopy(tn.get("params", {})), args)
            node = GraphNode(
                id=base_id + len(out), kind=kind, op=str(tn["op"]),
                inputs=[mapping[int(i)] for i in tn.get("inputs", [])],
                params=params, feature=str(tn.get("feature", "")),
                meta=copy.deepcopy(tn.get("meta", {})),
            )
            out.append(node)
            mapping[tid] = node.id
        return out, mapping[int(tgraph.get("root", self.root))]

    def validate(self, max_nodes: int = 64) -> list[str]:
        problems: list[str] = []
        if not self.name or not self.name.replace("_", "").isalnum():
            problems.append("macro name must be alphanumeric/underscore")
        try:
            tg = self.template_graph()
        except Exception as exc:  # pragma: no cover
            return [f"invalid template: {exc}"]
        if len(tg.nodes) > max_nodes:
            problems.append(f"template has {len(tg.nodes)} nodes > {max_nodes}")
        if self.n_inputs < 0 or self.n_inputs > 4:
            problems.append("n_inputs out of range")
        if not any(tg.nodes) or tg.root < 0 or tg.root >= len(tg.nodes):
            problems.append("template root invalid")
        for pname, ps in self.param_specs.items():
            if ps.get("min", 0) > ps.get("max", 0):
                problems.append(f"param spec {pname} has min > max")
        # Try instantiating with defaults.
        args = {k: v.get("default") for k, v in self.param_specs.items()}
        try:
            nodes, root = self.instantiate([0] * self.n_inputs, args, base_id=1)
            g = SdfGraph(nodes, root=root)
            for p in g.validate():
                if "unknown" in p or "expects" in p or "outside" in p or "missing" in p:
                    problems.append("template validation: " + p)
        except Exception as exc:
            problems.append(f"cannot instantiate with defaults: {exc}")
        return problems


class MacroLibrary:
    def __init__(self, items: dict[str, MacroDef] | None = None, schema_version: int = LIBRARY_SCHEMA_VERSION):
        self.items: dict[str, MacroDef] = dict(items or {})
        self.schema_version = schema_version

    def add(self, macro: MacroDef) -> MacroDef:
        problems = macro.validate()
        if problems:
            raise ValueError("invalid macro: " + "; ".join(problems))
        existing = self.items.get(macro.name)
        if existing is not None:
            macro.version = existing.version + 1
            macro.lineage.setdefault("supersedes", []).append({"name": existing.name, "version": existing.version})
        self.items[macro.name] = macro
        return macro

    def record_use(self, name: str, count: int = 1) -> None:
        if name in self.items:
            self.items[name].usage_count += int(count)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "format": "tsl_primitive_library",
            "updated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "macros": {k: v.to_dict() for k, v in sorted(self.items.items())},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MacroLibrary":
        items = {k: MacroDef.from_dict(v) for k, v in d.get("macros", {}).items()}
        return cls(items, schema_version=int(d.get("schema_version", LIBRARY_SCHEMA_VERSION)))

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "MacroLibrary":
        p = Path(path)
        if not p.exists():
            return cls()
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))

    def summary_text(self) -> str:
        if not self.items:
            return "(empty primitive library)"
        lines = []
        for name, m in sorted(self.items.items()):
            lines.append(f"{name} v{m.version}: {len(m.template['nodes'])} template nodes, "
                         f"params={list(m.param_specs.keys())}, uses={m.usage_count}, "
                         f"pattern={m.pattern_key[:60]}")
        return "\n".join(lines)
