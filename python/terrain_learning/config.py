"""Project paths, configuration loading/validation and experiment directories."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def project_root() -> Path:
    """Resolve the repository root from this file location or TSL_ROOT."""
    env = os.environ.get("TSL_ROOT")
    if env:
        return Path(env).resolve()
    # python/terrain_learning/config.py -> repo root is two levels up from python/
    return Path(__file__).resolve().parents[2]


@dataclass
class ProjectPaths:
    root: Path = field(default_factory=project_root)

    @property
    def python_dir(self) -> Path:
        return self.root / "python"

    @property
    def datasets_dir(self) -> Path:
        return self.root / "datasets"

    @property
    def cache_dir(self) -> Path:
        return self.datasets_dir / "cache"

    @property
    def configs_dir(self) -> Path:
        return self.root / "configs"

    @property
    def results_dir(self) -> Path:
        return self.root / "results"

    @property
    def benchmarks_dir(self) -> Path:
        return self.root / "benchmarks"

    @property
    def bin_dir(self) -> Path:
        return self.root / "bin"

    def ensure(self, *parts: str) -> Path:
        p = self.cache_dir.joinpath(*parts)
        p.mkdir(parents=True, exist_ok=True)
        return p


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def config_hash(config: Any) -> str:
    return hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()


def load_config(path: str | os.PathLike[str]) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"config not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"config root must be a JSON object: {p}")
    return cfg


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def apply_overrides(cfg: dict, overrides: list[str] | None) -> dict:
    """Apply dotted key=value overrides (values parsed as JSON when possible)."""
    out = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must be key=value: {item}")
        key, raw = item.split("=", 1)
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        parts = key.split(".")
        cur = out
        for part in parts[:-1]:
            cur = cur.setdefault(part, {})
        cur[parts[-1]] = value
    return out


def resolve_config_path(cfg: dict, value: str) -> Path:
    p = Path(value)
    if p.is_absolute():
        return p
    return project_root() / p


def new_run_dir(base: str | os.PathLike[str], name: str | None = None) -> Path:
    """Create a fresh, non-overwriting run directory under results/."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    base_path = Path(base)
    base_path.mkdir(parents=True, exist_ok=True)
    label = name or "run"
    candidate = base_path / f"{stamp}-{label}"
    suffix = 1
    while candidate.exists():
        candidate = base_path / f"{stamp}-{label}-{suffix}"
        suffix += 1
    candidate.mkdir(parents=True)
    return candidate


def write_json(path: str | os.PathLike[str], obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=False)
        f.write("\n")
    os.replace(tmp, p)


def read_json(path: str | os.PathLike[str]) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def file_sha256(path: str | os.PathLike[str], chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()
