"""TSLM portable model format: manifest JSON + aligned binary blocks + SHA-256.

File layout (little-endian):
  0   4   magic "TSLM"
  4   4   uint32 format version (1)
  8   4   uint32 flags (0)
  12  4   uint32 manifest_json_length
  16  8   uint64 created_unix_seconds
  24  N   manifest JSON (UTF-8)
  ...     zero padding to the next 16-byte boundary
  ...     binary blocks, each starting at the offset listed in the manifest
          (all offsets 16-byte aligned, all payloads little-endian)
  end-32  32-byte SHA-256 of every preceding byte
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..datasets.field_types import APPROXIMATE_SDF, model_distance_validity_metadata

MAGIC = b"TSLM"
FORMAT_VERSION = 1
FILE_HEADER = struct.Struct("<4sIIIQ")  # 24 bytes
BLOCK_DTYPES = {"float32": ("<f4", 4), "int32": ("<i4", 4), "uint8": ("u1", 1)}
MAX_MANIFEST_BYTES = 64 * 1024 * 1024
MAX_BLOCKS = 4096
MAX_BLOCK_BYTES = 1024 * 1024 * 1024
MAX_SHAPE_DIMS = 8


def _align16(n: int) -> int:
    return (n + 15) & ~15


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class BlockWriter:
    def __init__(self) -> None:
        self._blocks: list[dict[str, Any]] = []

    def add(self, name: str, array: np.ndarray, dtype: str = "float32") -> dict[str, Any]:
        arr = np.asarray(array)
        if dtype == "float32":
            payload = arr.astype("<f4", copy=False).tobytes()
        elif dtype == "int32":
            payload = arr.astype("<i4", copy=False).tobytes()
        elif dtype == "uint8":
            payload = arr.astype("u1", copy=False).tobytes()
        else:
            raise ValueError(dtype)
        entry = {"name": name, "dtype": dtype, "shape": list(arr.shape), "nbytes": len(payload), "payload": payload}
        self._blocks.append(entry)
        return entry

    def entries(self) -> list[dict[str, Any]]:
        return self._blocks


def write_tslm(path: str | Path, manifest: dict[str, Any], blocks: list[tuple[str, np.ndarray, str]]) -> Path:
    """Write a TSLM file and return its path.  The manifest is augmented with
    block offsets, per-block SHA-256 and the final file checksum."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    writer = BlockWriter()
    for name, arr, dtype in blocks:
        writer.add(name, arr, dtype)
    entries = writer.entries()
    manifest = json.loads(json.dumps(manifest))
    manifest["format"] = "TSLM"
    manifest["format_version"] = FORMAT_VERSION
    created = int(manifest.get("created_unix", time.time()))
    manifest["created_unix"] = created
    manifest["blocks"] = []
    # Checksum metadata is fixed before serialisation (the trailing 32-byte
    # digest cannot be embedded in the bytes it hashes; it is declared here).
    manifest["checksums"] = {
        "algorithm": "SHA-256",
        "block_digests_included": True,
        "per_block_digest_field": "blocks[].sha256",
        "file_digest": "trailing_32_bytes",
    }
    data_start = 0
    # Iterate layout to a fixed point: block offsets depend on the manifest
    # length (which contains the offsets).
    for _ in range(10):
        manifest_bytes = json.dumps(manifest, indent=1).encode("utf-8")
        if len(manifest_bytes) > MAX_MANIFEST_BYTES:
            raise ValueError("TSLM manifest exceeds maximum size")
        new_start = _align16(FILE_HEADER.size + len(manifest_bytes))
        off = new_start
        descr = []
        for e in entries:
            if e["nbytes"] > MAX_BLOCK_BYTES:
                raise ValueError(f"TSLM block exceeds maximum size: {e['name']}")
            descr.append({
                "name": e["name"], "dtype": e["dtype"], "shape": e["shape"],
                "offset": off, "nbytes": e["nbytes"], "sha256": _sha256(e["payload"]),
            })
            off = _align16(off + e["nbytes"])
        manifest["blocks"] = descr
        if new_start == data_start:
            break
        data_start = new_start
    manifest_bytes = json.dumps(manifest, indent=1).encode("utf-8")
    # Final verification of the fixed point (raise instead of writing a bad file).
    check_start = _align16(FILE_HEADER.size + len(manifest_bytes))
    if check_start != data_start or (manifest["blocks"] and manifest["blocks"][0]["offset"] != check_start):
        raise RuntimeError("TSLM layout did not converge")
    out = bytearray()
    out += FILE_HEADER.pack(MAGIC, FORMAT_VERSION, int(manifest.get("flags", 0)), len(manifest_bytes), created)
    out += manifest_bytes
    out += b"\x00" * (data_start - len(out))
    for d, e in zip(manifest["blocks"], entries):
        assert len(out) == d["offset"], (len(out), d["offset"])
        out += e["payload"]
        out += b"\x00" * (_align16(len(out)) - len(out))
    digest = hashlib.sha256(bytes(out)).digest()
    out += digest
    p.write_bytes(bytes(out))
    return p


def read_tslm_raw(path: str | Path, verify: bool = True) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    raw = Path(path).read_bytes()
    if len(raw) < FILE_HEADER.size + 32:
        raise ValueError("TSLM file too small")
    magic, version, flags, header_len, created = FILE_HEADER.unpack_from(raw, 0)
    if magic != MAGIC:
        raise ValueError("bad TSLM magic")
    if version != FORMAT_VERSION:
        raise ValueError(f"unsupported TSLM version {version}")
    end = len(raw) - 32
    if header_len <= 0 or header_len > MAX_MANIFEST_BYTES or FILE_HEADER.size + header_len > end:
        raise ValueError("invalid TSLM manifest length")
    if verify:
        if hashlib.sha256(raw[:-32]).digest() != raw[-32:]:
            raise ValueError("TSLM file checksum mismatch")
    try:
        manifest = json.loads(raw[FILE_HEADER.size:FILE_HEADER.size + header_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid TSLM manifest JSON: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("TSLM manifest must be a JSON object")
    if manifest.get("format") != "TSLM":
        raise ValueError("manifest.format must be TSLM")
    if int(manifest.get("format_version", -1)) != FORMAT_VERSION:
        raise ValueError("manifest.format_version mismatch")
    cks = manifest.get("checksums")
    if cks is not None:
        if not isinstance(cks, dict):
            raise ValueError("manifest.checksums must be an object")
        if cks.get("algorithm") not in (None, "SHA-256"):
            raise ValueError("unsupported manifest checksum algorithm")
    bounds_min = manifest.get("bounds_min")
    bounds_max = manifest.get("bounds_max")
    if bounds_min is not None or bounds_max is not None:
        if not (isinstance(bounds_min, list) and isinstance(bounds_max, list) and len(bounds_min) == 3 and len(bounds_max) == 3):
            raise ValueError("manifest bounds_min/bounds_max must be 3-vectors")
        try:
            bmin = [float(v) for v in bounds_min]
            bmax = [float(v) for v in bounds_max]
        except (TypeError, ValueError) as exc:
            raise ValueError("manifest bounds must be numeric") from exc
        if not all(np.isfinite(v) for v in bmin + bmax) or not all(b > a for a, b in zip(bmin, bmax)):
            raise ValueError("manifest bounds are invalid")
    blocks_json = manifest.get("blocks", [])
    if not isinstance(blocks_json, list):
        raise ValueError("manifest.blocks must be an array")
    if len(blocks_json) > MAX_BLOCKS:
        raise ValueError("manifest.blocks exceeds maximum count")
    data_start = _align16(FILE_HEADER.size + header_len)
    blocks: dict[str, np.ndarray] = {}
    names: set[str] = set()
    intervals: list[tuple[int, int, str]] = []
    for b in blocks_json:
        if not isinstance(b, dict):
            raise ValueError("block descriptor must be an object")
        name = b.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("block with empty or invalid name")
        if name in names:
            raise ValueError(f"duplicate block name: {name}")
        names.add(name)
        dtype = b.get("dtype")
        if dtype not in BLOCK_DTYPES:
            raise ValueError(f"unsupported block dtype: {dtype}")
        np_dtype, elem_size = BLOCK_DTYPES[dtype]
        try:
            off = int(b["offset"])
            n = int(b["nbytes"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"block offset/nbytes invalid: {name}") from exc
        if off < data_start or off % 16 != 0 or n < 0:
            raise ValueError(f"invalid block layout for {name}")
        if n > MAX_BLOCK_BYTES:
            raise ValueError(f"block exceeds maximum size: {name}")
        if off + n > end:
            raise ValueError(f"block out of bounds: {name}")
        shape = b.get("shape")
        if not isinstance(shape, list) or len(shape) > MAX_SHAPE_DIMS:
            raise ValueError(f"block shape must be an array: {name}")
        count = 1
        for d in shape:
            if isinstance(d, bool) or not isinstance(d, int) or d <= 0:
                raise ValueError(f"block shape must contain positive integers: {name}")
            count *= d
            if count * elem_size > MAX_BLOCK_BYTES:
                raise ValueError(f"block shape product too large: {name}")
        if count * elem_size != n:
            raise ValueError(f"block shape/size mismatch: {name}")
        payload = raw[off:off + n]
        digest = b.get("sha256")
        if not isinstance(digest, str):
            raise ValueError(f"block missing sha256: {name}")
        if verify and _sha256(payload) != digest:
            raise ValueError(f"block checksum mismatch: {name}")
        intervals.append((off, off + n, name))
        blocks[name] = np.frombuffer(payload, dtype=np_dtype).reshape(shape).copy()
    # strictly non-overlapping block payloads
    intervals.sort()
    for i in range(1, len(intervals)):
        prev_off, prev_end, prev_name = intervals[i - 1]
        cur_off, cur_end, cur_name = intervals[i]
        if cur_off < prev_end:
            raise ValueError(f"overlapping blocks: {prev_name} and {cur_name}")
    return manifest, blocks


def read_manifest(path: str | Path, verify: bool = False) -> dict[str, Any]:
    manifest, _ = read_tslm_raw(path, verify=verify)
    return manifest


# ---------------------------------------------------------------------------
# Independent reference evaluator (operates only on the TSLM file contents)
# ---------------------------------------------------------------------------

def _activation_np(x: np.ndarray, name: str) -> np.ndarray:
    if name == "silu":
        return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))
    if name == "tanh":
        return np.tanh(x)
    if name == "relu":
        return np.maximum(x, 0.0)
    if name == "sine":
        return np.sin(x)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))
    if name == "softplus":
        return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)
    raise ValueError(name)


def _encode_features_from_manifest(manifest: dict[str, Any], blocks: dict[str, np.ndarray],
                                   points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the neural encoding (Fourier/hash/plain) from TSLM manifest/blocks."""
    neural = manifest.get("neural")
    if neural is None:
        raise ValueError("model has no neural component")
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    bmin = np.asarray(manifest["bounds_min"], dtype=np.float64)
    bmax = np.asarray(manifest["bounds_max"], dtype=np.float64)
    center = 0.5 * (bmin + bmax)
    half = 0.5 * (bmax - bmin)
    q = (pts - center) / half
    enc = neural["encoding"]
    parts = []
    if enc in ("fourier", "fourier_hash"):
        f = neural["fourier"]
        W = blocks["encoding.fourier.weight"].astype(np.float64)
        if f.get("include_input", True):
            parts.append(q)
        if W.shape[0] > 0:
            proj = q @ W.T
            parts.append(np.sin(proj))
            parts.append(np.cos(proj))
    if enc in ("hash", "fourier_hash"):
        h = neural["hash"]
        table = blocks["hash.table"].astype(np.float64)
        table_size = int(h["table_size"])
        corners = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
                            [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]], dtype=np.int64)
        p1, p2, p3 = np.uint64(1), np.uint64(2654435761), np.uint64(805459861)
        for res in h["resolutions"]:
            s = q * float(res)
            i0 = np.floor(s).astype(np.int64)
            f = s - i0
            fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
            out = np.zeros((q.shape[0], table.shape[1]), dtype=np.float64)
            for c in range(8):
                ix = i0[:, 0] + corners[c, 0]
                iy = i0[:, 1] + corners[c, 1]
                iz = i0[:, 2] + corners[c, 2]
                wx = fx if corners[c, 0] else (1.0 - fx)
                wy = fy if corners[c, 1] else (1.0 - fy)
                wz = fz if corners[c, 2] else (1.0 - fz)
                w = wx * wy * wz
                idx = (((ix.astype(np.uint64) * p1) ^ (iy.astype(np.uint64) * p2) ^
                        (iz.astype(np.uint64) * p3)) % np.uint64(table_size)).astype(np.int64)
                out += table[idx] * w[:, None]
            parts.append(out)
    if enc == "none":
        parts.append(q)
    hvec = np.concatenate(parts, axis=-1) if len(parts) > 1 else parts[0]
    return q, hvec


def _eval_mlp_layers_from_blocks(blocks: dict[str, np.ndarray], layers: list[dict[str, Any]],
                                 activation: str, hvec: np.ndarray) -> np.ndarray:
    h = hvec
    n_layers = len(layers)
    for i, layer in enumerate(layers):
        W = blocks[layer["weight_block"]].astype(np.float64)
        b = blocks[layer["bias_block"]].astype(np.float64)
        h = h @ W + b
        if i < n_layers - 1:
            h = _activation_np(h, activation)
    return h.reshape(-1)


def eval_neural_from_manifest(manifest: dict[str, Any], blocks: dict[str, np.ndarray],
                              points: np.ndarray) -> np.ndarray:
    """Evaluate the neural part of a TSLM model using float32-stored weights
    (the same weights the C++ runtime reads)."""
    neural = manifest.get("neural")
    if neural is None:
        raise ValueError("model has no neural component")
    _, hvec = _encode_features_from_manifest(manifest, blocks, points)
    d = _eval_mlp_layers_from_blocks(blocks, neural["mlp"]["layers"],
                                     neural["mlp"]["activation"], hvec)
    residual = neural.get("residual") or {}
    if residual.get("enabled", False):
        amp = float(residual.get("amplitude", 0.0))
        if amp > 0:
            d = amp * np.tanh(d / amp)
    return d


def eval_uncertainty_from_manifest(manifest: dict[str, Any], blocks: dict[str, np.ndarray],
                                   points: np.ndarray) -> dict[str, np.ndarray]:
    """Evaluate a trained heteroscedastic log-variance head from TSLM."""
    head = manifest.get("uncertainty_head")
    if not isinstance(head, dict) or head.get("type") != "gaussian_log_variance":
        raise ValueError("manifest has no trained heteroscedastic uncertainty_head")
    _, hvec = _encode_features_from_manifest(manifest, blocks, points)
    raw = _eval_mlp_layers_from_blocks(blocks, head["layers"], head["activation"], hvec)
    lim = float(head.get("log_variance_limit", 4.0))
    log_var = lim * np.tanh(raw / lim)
    sigma = np.exp(0.5 * log_var)
    return {"log_variance": log_var, "sigma": sigma, "uncertainty_m": sigma}


def eval_tslm_uncertainty(path_or_manifest, points: np.ndarray,
                          blocks: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    if isinstance(path_or_manifest, (str, Path)):
        manifest, blocks = read_tslm_raw(path_or_manifest, verify=True)
    else:
        manifest = path_or_manifest
    if blocks is None:
        raise ValueError("blocks required with a manifest dict")
    return eval_uncertainty_from_manifest(manifest, blocks, points)


def eval_tslm_sigma(path_or_manifest, points: np.ndarray,
                    blocks: dict[str, np.ndarray] | None = None) -> np.ndarray:
    return eval_tslm_uncertainty(path_or_manifest, points, blocks)["sigma"]


def eval_tslm(path_or_manifest, points: np.ndarray, blocks: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """Evaluate any TSLM model file (neural_mlp, symbolic_graph, hybrid) on
    local metric points.  For hybrid, graph base + neural residual."""
    if isinstance(path_or_manifest, (str, Path)):
        manifest, blocks = read_tslm_raw(path_or_manifest, verify=True)
    else:
        manifest = path_or_manifest
        if blocks is None:
            raise ValueError("blocks required with a manifest dict")
    kind = manifest["kind"]
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if kind in ("neural_mlp", "heteroscedastic_neural_mlp"):
        return eval_neural_from_manifest(manifest, blocks, pts)
    if kind == "symbolic_graph":
        from ..grammar.evaluate import eval_graph_dict
        return eval_graph_dict(manifest["graph"], pts)
    if kind == "hybrid":
        from ..grammar.evaluate import eval_graph_dict
        base = eval_graph_dict(manifest["graph"], pts)
        res = eval_neural_from_manifest(manifest, blocks, pts)
        return base + res
    if kind == "hierarchical_neural_mlp":
        return eval_hierarchical_from_manifest(manifest, blocks, pts)
    if kind == "layered_subsurface_implicit":
        raise ValueError("layered_subsurface_implicit is a multi-field model; use eval_layered_tslm() to obtain unit/interface/water fields")
    raise ValueError(f"unsupported TSLM model kind: {kind}")


def eval_hierarchical_from_manifest(manifest: dict[str, Any], blocks: dict[str, np.ndarray],
                                    points: np.ndarray) -> np.ndarray:
    """Evaluate a hierarchical TSLM model in Python (sum of active branches)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    active = manifest.get("active_branches") or ["global", "medium", "fine"]
    branches = manifest.get("branches", {})
    out = np.zeros(pts.shape[0], dtype=np.float64)
    sub_manifest_base = {"bounds_min": manifest["bounds_min"], "bounds_max": manifest["bounds_max"]}
    for name in ("global", "medium", "fine"):
        if name not in active or name not in branches:
            continue
        spec = branches[name]["neural"]
        prefix = name + "."
        sub_blocks = {k[len(prefix):]: v for k, v in blocks.items() if k.startswith(prefix)}
        m = dict(sub_manifest_base)
        m["neural"] = spec
        out = out + eval_neural_from_manifest(m, sub_blocks, pts)
    return out


def _neural_manifest_and_blocks(model, model_id: str | None = None, prefix: str = ""):
    """Serialise the neural part of a single NeuralSdf.

    ``prefix`` namespaces block names (used by hierarchical branches); block
    names recorded inside the returned ``neural`` descriptor remain local so a
    branch can be evaluated by stripping the prefix.
    """
    cfg = model.config
    blocks: list[tuple[str, np.ndarray, str]] = []
    neural: dict[str, Any] = {"encoding": cfg.encoding, "input_dim": 3, "encoding_dim": cfg.encoding_dim()}
    if model.fourier is not None:
        blocks.append((prefix + "encoding.fourier.weight", model.fourier.weight.astype(np.float32), "float32"))
        neural["fourier"] = {
            "num_frequencies": model.fourier.num_frequencies,
            "include_input": model.fourier.include_input,
            "weight_block": "encoding.fourier.weight",
            "weight_shape": [int(model.fourier.weight.shape[0]), 3],
        }
    if model.hash is not None:
        h = model.hash
        blocks.append((prefix + "hash.table", h.table.data.astype(np.float32), "float32"))
        neural["hash"] = {
            "num_levels": h.num_levels, "base_resolution": h.base_resolution,
            "max_resolution": h.max_resolution, "features_per_level": h.features_per_level,
            "table_size": h.table_size, "resolutions": [float(r) for r in h.resolutions],
            "table_block": "hash.table",
        }
    layers = []
    state = model.param_state()
    for i in range(len(model.mlp.layers)):
        wk = f"mlp.layer{i}.W"; bk = f"mlp.layer{i}.b"
        W = state[wk]; b = state[bk]
        blocks.append((prefix + wk, W.astype(np.float32), "float32"))
        blocks.append((prefix + bk, b.astype(np.float32), "float32"))
        layers.append({"in": int(W.shape[0]), "out": int(W.shape[1]), "weight_block": wk, "bias_block": bk})
    neural["mlp"] = {"activation": cfg.activation, "layers": layers}
    neural["residual"] = {"enabled": bool(model.amplitude is not None),
                          "amplitude": float(model.amplitude) if model.amplitude is not None else None}
    return neural, blocks


def build_neural_manifest(model, model_id: str, extra: dict[str, Any] | None = None) -> tuple[dict[str, Any], list[tuple[str, np.ndarray, str]]]:
    """Build (manifest, blocks) for a NeuralSdf (kind neural_mlp)."""
    neural, blocks = _neural_manifest_and_blocks(model, model_id)
    manifest: dict[str, Any] = {
        "format": "TSLM", "format_version": FORMAT_VERSION,
        "model_id": model_id,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "units": "metres",
        "sign_convention": "negative inside solid, zero on surface, positive outside",
        "coordinate_frame": "local metric frame: x east, y up, z south (metres); q = (p - center) / half_extent",
        "bounds_min": model.bounds_min.tolist(), "bounds_max": model.bounds_max.tolist(),
        "center": model.center.tolist(), "half_extent": model.half_extent.tolist(),
        "kind": "neural_mlp",
        "neural": neural,
        "graph": None,
        "lipschitz": {
            "type": "validated_analytic_bound",
            "value": float(model.analytic_lipschitz_bound()),
            "method": "product of weight spectral norms, activation derivative bound and exact Fourier feature gradient bound sqrt(sum |w|^2), converted to physical metres; conservative upper bound on ||grad D||",
            "guaranteed": True,
            "note": "valid upper bound for exact arithmetic; float32 rounding is covered by the runtime's 1.001 safety factor",
        },
        "uncertainty": {
            "type": "empirical", "value": None, "guaranteed_error_bound": False,
            "note": "No empirical uncertainty estimate is stored unless provided; empirical uncertainty is never a guaranteed error bound.",
        },
        "error_metadata": {"validated_error_bound_m": None,
                           "note": "no proven global error bound is claimed for learned fields"},
        "field_classification": {
            "dominant_field_class": APPROXIMATE_SDF,
            "is_exact_sdf": False,
            "output_field": "learned signed-distance approximation",
            "note": "Learned neural fields approximate signed distance; they are not exact Euclidean SDFs.",
        },
        "distance_validity": model_distance_validity_metadata(
            "neural_mlp", (extra or {}).get("validation_metrics")),
        "lod_levels": [],
        "checksums": {},
    }
    if extra:
        for k, v in extra.items():
            manifest[k] = v
    return manifest, blocks


def export_neural_sdf(model, path: str | Path, model_id: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    manifest, blocks = build_neural_manifest(model, model_id, extra)
    write_tslm(path, manifest, blocks)
    return read_manifest(path)


# ---------------------------------------------------------------------------
# Symbolic and hybrid exports
# ---------------------------------------------------------------------------

def _expanded_graph_dict(graph, library=None):
    g = graph.expand_macros(library) if (library is not None and graph.macro_names()) else graph
    return g.to_dict(), g


def export_symbolic_model(model, path: str | Path, model_id: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    graph_dict, g = _expanded_graph_dict(model.graph)
    lip, _ = g.infer_lipschitz()
    manifest: dict[str, Any] = {
        "format": "TSLM", "format_version": FORMAT_VERSION,
        "model_id": model_id,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "units": "metres",
        "sign_convention": "negative inside solid, zero on surface, positive outside",
        "coordinate_frame": "local metric frame: x east, y up, z south (metres)",
        "bounds_min": model.bounds_min.tolist(), "bounds_max": model.bounds_max.tolist(),
        "center": model.center.tolist(), "half_extent": model.half_extent.tolist(),
        "kind": "symbolic_graph",
        "neural": None,
        "graph": graph_dict,
        "lipschitz": {
            "type": "conservative_operator_bound", "value": float(lip), "guaranteed": False,
            "method": "operator-rule propagation over the SDF graph",
            "note": "graph bound is conservative for exact primitives; terrain primitives (patch/ridge/valley/channel) are approximate SDFs, so the runtime treats this bound as unvalidated",
        },
        "uncertainty": {"type": "empirical", "value": None, "guaranteed_error_bound": False,
                        "note": "no empirical uncertainty stored"},
        "error_metadata": {"validated_error_bound_m": None},
        "field_classification": g.field_classification(),
        "distance_validity": model_distance_validity_metadata(
            "symbolic_graph", (extra or {}).get("validation_metrics"),
            bound_validation_method="graph_operator_bound_unvalidated"),
        "lod_levels": [],
        "macro_refs": list(getattr(model, "macro_refs", [])),
        "checksums": {},
    }
    if extra:
        manifest.update(extra)
    write_tslm(path, manifest, [])
    return read_manifest(path)


def export_hybrid_model(model, path: str | Path, model_id: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    base = model.base
    residual = model.residual
    graph_dict, g = _expanded_graph_dict(base.graph)
    neural, blocks = _neural_manifest_and_blocks(residual, model_id)
    base_lip, _ = g.infer_lipschitz()
    res_lip = float(residual.analytic_lipschitz_bound())
    manifest: dict[str, Any] = {
        "format": "TSLM", "format_version": FORMAT_VERSION,
        "model_id": model_id,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "units": "metres",
        "sign_convention": "negative inside solid, zero on surface, positive outside",
        "coordinate_frame": "local metric frame: x east, y up, z south (metres); q = (p - center)/half_extent",
        "bounds_min": model.bounds_min.tolist(), "bounds_max": model.bounds_max.tolist(),
        "center": model.center.tolist(), "half_extent": model.half_extent.tolist(),
        "kind": "hybrid",
        "neural": neural,
        "graph": graph_dict,
        "residual": {
            "formula": "D_final(p) = D_base(p) + R_theta(p), |R_theta(p)| <= amplitude",
            "amplitude_m": float(residual.amplitude or 0.0),
            "base": "symbolic_graph",
        },
        "lipschitz": {
            "type": "mixed_bound", "value": float(base_lip + res_lip), "guaranteed": False,
            "components": {"base_graph_operator_bound": float(base_lip), "residual_analytic_bound": res_lip},
            "method": "sum of residual analytic Lipschitz bound and graph operator bound",
            "note": "the residual component is a validated analytic bound; the graph component uses conservative operator rules with approximate terrain primitives, so the combined bound is not claimed as fully validated",
        },
        "uncertainty": {"type": "empirical", "value": None, "guaranteed_error_bound": False,
                        "note": "empirical uncertainty is not a guaranteed error bound"},
        "error_metadata": {"validated_error_bound_m": None},
        "field_classification": g.field_classification(),
        "distance_validity": model_distance_validity_metadata(
            "hybrid", (extra or {}).get("validation_metrics"),
            bound_validation_method="mixed_bound_unvalidated"),
        "lod_levels": [],
        "macro_refs": list(getattr(base, "macro_refs", [])),
        "checksums": {},
    }
    if extra:
        manifest.update(extra)
    write_tslm(path, manifest, blocks)
    return read_manifest(path)


def export_hierarchical_model(model, path: str | Path, model_id: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    branches: dict[str, Any] = {}
    blocks: list[tuple[str, np.ndarray, str]] = []
    for name in ("global", "medium", "fine"):
        b = model.branches[name]
        neural, bblocks = _neural_manifest_and_blocks(b, model_id, prefix=f"{name}.")
        blocks.extend(bblocks)
        branches[name] = {
            "neural": neural,
            "residual_amplitude_m": float(b.amplitude) if b.amplitude is not None else None,
            "analytic_lipschitz_bound": float(b.analytic_lipschitz_bound()),
        }
    manifest: dict[str, Any] = {
        "format": "TSLM", "format_version": FORMAT_VERSION,
        "model_id": model_id,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "units": "metres",
        "sign_convention": "negative inside solid, zero on surface, positive outside",
        "coordinate_frame": "local metric frame: x east, y up, z south (metres); q = (p - center) / half_extent",
        "bounds_min": model.bounds_min.tolist(), "bounds_max": model.bounds_max.tolist(),
        "center": model.center.tolist(), "half_extent": model.half_extent.tolist(),
        "kind": "hierarchical_neural_mlp",
        "formula": "D(p) = D_global(p) + R_medium(p) + R_fine(p)",
        "active_branches": list(model.active_branches),
        "stage": model.stage,
        "branches": branches,
        "lipschitz": {
            "type": "sum_of_branch_analytic_bounds",
            "value": float(model.analytic_lipschitz_bound()),
            "active_branches": list(model.active_branches),
            "guaranteed": True,
            "method": "triangle-inequality sum of each branch's validated analytic Lipschitz bound",
            "note": "valid upper bound on the combined field gradient magnitude; does not make the field an exact Euclidean SDF",
        },
        "uncertainty": {"type": "empirical", "value": None, "guaranteed_error_bound": False,
                        "note": "empirical uncertainty is not a guaranteed error bound"},
        "error_metadata": {"validated_error_bound_m": None},
        "field_classification": {
            "dominant_field_class": APPROXIMATE_SDF,
            "is_exact_sdf": False,
            "output_field": "hierarchical learned signed-distance approximation",
            "note": "Combined hierarchical field; branches are not individually constrained to unit Eikonal; validity evaluated on the combined field.",
        },
        "distance_validity": model_distance_validity_metadata(
            "neural_mlp", (extra or {}).get("validation_metrics"),
            bound_validation_method="hierarchical_sum_of_analytic_lipschitz_bounds"),
        "lod_levels": [],
        "checksums": {},
    }
    if extra:
        for k, v in extra.items():
            manifest[k] = v
    write_tslm(path, manifest, blocks)
    return read_manifest(path)


def export_heteroscedastic_model(model, path: str | Path, model_id: str,
                                 extra: dict[str, Any] | None = None) -> dict[str, Any]:
    base = model.base
    neural, blocks = _neural_manifest_and_blocks(base, model_id)
    vm = model.variance_mlp
    head_layers = []
    for i in range(len(vm.layers)):
        wk = f"uncertainty.mlp.layer{i}.W"; bk = f"uncertainty.mlp.layer{i}.b"
        W = vm.layers[i]["W"].data; b = vm.layers[i]["b"].data
        blocks.append((wk, W.astype(np.float32), "float32"))
        blocks.append((bk, b.astype(np.float32), "float32"))
        head_layers.append({"in": int(W.shape[0]), "out": int(W.shape[1]),
                            "weight_block": wk, "bias_block": bk})
    manifest: dict[str, Any] = {
        "format": "TSLM", "format_version": FORMAT_VERSION,
        "model_id": model_id,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "units": "metres",
        "sign_convention": "negative inside solid, zero on surface, positive outside",
        "coordinate_frame": "local metric frame: x east, y up, z south (metres); q = (p - center) / half_extent",
        "bounds_min": model.bounds_min.tolist(), "bounds_max": model.bounds_max.tolist(),
        "center": model.center.tolist(), "half_extent": model.half_extent.tolist(),
        "kind": "heteroscedastic_neural_mlp",
        "neural": neural,
        "graph": None,
        "uncertainty_head": {
            "type": "gaussian_log_variance",
            "shares_encoding": True,
            "activation": vm.activation,
            "log_variance_limit": float(model.log_variance_limit),
            "layers": head_layers,
            "sigma_definition": "sigma(p) = exp(0.5 * log_variance(p)) metres (bounded log-variance); empirical calibration still recommended",
        },
        "lipschitz": {
            "type": "validated_analytic_bound",
            "value": float(base.analytic_lipschitz_bound()),
            "method": "mean-field spectral-norm/activation/encoding analytic bound converted to physical metres; uncertainty head does not change the SDF zero-field",
            "guaranteed": True,
            "note": "valid upper bound for the mean SDF field; float32 rounding covered by runtime 1.001 safety factor",
        },
        "uncertainty": {
            "type": "trained_heteroscedastic_head",
            "value": None, "guaranteed_error_bound": False,
            "mean_sigma_definition": "evaluated per point by eval_tslm_sigma / uncertainty_head; not a guaranteed error bound",
        },
        "error_metadata": {"validated_error_bound_m": None},
        "field_classification": {
            "dominant_field_class": APPROXIMATE_SDF,
            "is_exact_sdf": False,
            "output_field": "learned signed-distance approximation with trained per-point log-variance head",
            "note": "Mean field is a learned approximate SDF; uncertainty head predicts a learned dispersion, calibrated empirically on validation residuals.",
        },
        "distance_validity": model_distance_validity_metadata(
            "neural_mlp", (extra or {}).get("validation_metrics")),
        "lod_levels": [],
        "checksums": {},
    }
    if extra:
        for k, v in extra.items():
            manifest[k] = v
    write_tslm(path, manifest, blocks)
    return read_manifest(path)


def export_model(model, path: str | Path, model_id: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Dispatch export by model kind: neural_mlp, symbolic_graph, hybrid or
    hierarchical_neural_mlp."""
    kind = getattr(model, "kind", None)
    if kind == "neural_mlp" or (kind is None and hasattr(model, "mlp")):
        return export_neural_sdf(model, path, model_id, extra)
    if kind == "symbolic_graph":
        return export_symbolic_model(model, path, model_id, extra)
    if kind == "hybrid":
        return export_hybrid_model(model, path, model_id, extra)
    if kind == "hierarchical_neural_mlp":
        return export_hierarchical_model(model, path, model_id, extra)
    if kind == "heteroscedastic_neural_mlp":
        return export_heteroscedastic_model(model, path, model_id, extra)
    if kind == "layered_subsurface_implicit":
        return export_layered_subsurface_model(model, path, model_id, extra)
    raise ValueError(f"cannot export model of kind {kind!r}")



# ---------------------------------------------------------------------------
# Layered subsurface implicit multi-field TSLM export / evaluation
# ---------------------------------------------------------------------------

def _grid_sample_array(arr: np.ndarray, x: np.ndarray, z: np.ndarray,
                       width: int, height: int, px: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64); z = np.asarray(z, dtype=np.float64)
    u = np.clip(x / px - 0.5, 0.0, width - 1.0)
    v = np.clip(z / px - 0.5, 0.0, height - 1.0)
    i0 = np.floor(u).astype(np.int64); j0 = np.floor(v).astype(np.int64)
    i1 = np.minimum(i0 + 1, width - 1); j1 = np.minimum(j0 + 1, height - 1)
    fx = u - i0; fz = v - j0
    d = np.asarray(arr, dtype=np.float64)
    h00 = d[j0, i0]; h10 = d[j0, i1]; h01 = d[j1, i0]; h11 = d[j1, i1]
    w = np.stack([(1 - fx) * (1 - fz), fx * (1 - fz), (1 - fx) * fz, fx * fz], axis=-1)
    h = np.stack([h00, h10, h01, h11], axis=-1)
    ok = np.isfinite(h)
    wsum = np.where(ok, w, 0.0).sum(axis=-1)
    hsum = np.where(ok, w * h, 0.0).sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(wsum > 1e-8, hsum / np.maximum(wsum, 1e-300), np.nan)


def export_layered_subsurface_model(model, path: str | Path, model_id: str,
                                    extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Export a LayeredSubsurfaceModel as a multi-field Python TSLM file.

    Layer interfaces are serialised as float32 grids on the surface grid (so
    arbitrary callables are sampled explicitly and this sampling is recorded);
    binary sensor rasters/arrays of interfaces are preserved with checksums.
    The native C++/Vulkan runtime does not implement this multi-field kind and
    rejects it explicitly; Python evaluation is provided by
    :func:`eval_layered_tslm`.  Layer provenance and synthetic-prior warnings
    from the model manifest are retained.
    """
    from ..geology.subsurface import LayeredSubsurfaceModel
    from ..datasets.raster import Heightfield
    if not isinstance(model, LayeredSubsurfaceModel):
        raise TypeError("export_layered_subsurface_model requires a LayeredSubsurfaceModel")
    surf = model.surface
    w, h = surf.width, surf.height; px = float(surf.pixel_size)
    xs = (np.arange(w) + 0.5) * px; zs = (np.arange(h) + 0.5) * px
    gx, gz = np.meshgrid(xs, zs)
    blocks: list[tuple[str, np.ndarray, str]] = [
        ("surface.elevation", np.asarray(surf.data, dtype=np.float32), "float32")
    ]
    def _sample_boundary(b):
        if isinstance(b, Heightfield):
            if b.width == w and b.height == h and abs(b.origin_e - surf.origin_e) < 1e-6 and abs(b.origin_n - surf.origin_n) < 1e-6 and abs(b.pixel_size - px) < 1e-9:
                return np.asarray(b.data, dtype=np.float32)
            return np.asarray(b.sample(gx, gz), dtype=np.float32)
        return np.asarray(b(gx, gz), dtype=np.float32)
    layer_meta = []
    for i, layer in enumerate(model.layers):
        top = _sample_boundary(layer.top)
        if top.shape != (h, w):
            raise ValueError(f"layer {layer.name} top grid shape mismatch")
        top_block = f"layer.{i}.top"
        blocks.append((top_block, top, "float32"))
        bottom_block = None
        if layer.bottom is not None:
            bot = _sample_boundary(layer.bottom)
            if bot.shape != (h, w):
                raise ValueError(f"layer {layer.name} bottom grid shape mismatch")
            bottom_block = f"layer.{i}.bottom"
            blocks.append((bottom_block, bot, "float32"))
        layer_meta.append({
            "index": int(i), "name": layer.name, "material_class": int(layer.material_class),
            "provenance": layer.provenance, "uncertainty_m": float(layer.uncertainty_m),
            "description": layer.description, "note": layer.note,
            "top_block": top_block, "bottom_block": bottom_block,
            "bottom_is_base": layer.bottom is None,
            "top_is_surface": layer.top is surf,
        })
    manifest: dict[str, Any] = {
        "format": "TSLM", "format_version": FORMAT_VERSION,
        "model_id": model_id,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "units": "metres",
        "coordinate_frame": "local metric frame: x east, z south (metres, origin at surface grid west/north edges); rows north->south",
        "bounds_min": [0.0, float(model.base_elevation_m), 0.0],
        "bounds_max": [float(w * px), float(np.nanmax(surf.data)) if np.isfinite(surf.data).any() else float(model.base_elevation_m), float(h * px)],
        "kind": "layered_subsurface_implicit",
        "surface_heightfield_metadata": {
            k: v for k, v in surf.metadata.items() if isinstance(v, (str, int, float, bool, type(None)))
        },
        "grid": {"width": int(w), "height": int(h), "origin_e": float(surf.origin_e),
                 "origin_n": float(surf.origin_n), "pixel_size_m": px, "epsg": int(surf.epsg)},
        "base_elevation_m": float(model.base_elevation_m),
        "vertical_reference": model.vertical_reference,
        "layers": layer_meta,
        "layers_manifest": model.layers_manifest(),
        "field_metadata": model.field_metadata(),
        "lipschitz": {"type": "not_certified", "value": None, "guaranteed": False,
                      "note": "layer interfaces are approximate slope-scaled vertical residuals; no certified Euclidean distance bound"},
        "uncertainty": {"type": "explicit_layer_priors", "guaranteed_error_bound": False,
                        "note": "per-layer uncertainty_m recorded; synthetic/prior provenance is not observed subsurface truth"},
        "field_classification": {
            "dominant_field_class": "APPROXIMATE_IMPLICIT_FIELD",
            "is_exact_sdf": False,
            "output_fields": ["terrain_surface_sdf", "interface_<layer>", "depth_<layer>_top",
                              "unit_<layer>", "unit_sdf_<layer>", "material_class", "valid"],
            "note": "multi-field approximate interfaces/units; use eval_layered_tslm(); water fields are separate and not part of this solid stack",
        },
        "runtime_support": {"python_eval": True, "native_cpp": False, "vulkan": False,
                            "note": "multi-field layered model is Python-only; C++/Vulkan runtime explicitly rejects this kind"},
        "lod_levels": [], "checksums": {},
    }
    if extra:
        manifest.update(extra)
    write_tslm(path, manifest, blocks)
    return read_manifest(path)


def eval_layered_tslm(path_or_manifest, points: np.ndarray,
                      blocks: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """Evaluate a layered_subsurface_implicit TSLM model in Python.

    Returns a dictionary of fields matching LayeredSubsurfaceModel.query:
    ``terrain_surface_sdf``, ``depth_below_surface``, per-layer
    ``interface_<name>``/``depth_<name>_top``/``unit_<name>``/
    ``unit_sdf_<name>``, ``material_class`` and ``valid``.  Values are
    approximate slope-scaled vertical-residual fields over bilinearly sampled
    float32 interface grids, not exact Euclidean SDFs.
    """
    if isinstance(path_or_manifest, (str, Path)):
        manifest, blocks = read_tslm_raw(path_or_manifest, verify=True)
    else:
        manifest = path_or_manifest
        if blocks is None:
            raise ValueError("blocks required with a manifest dict")
    if manifest.get("kind") != "layered_subsurface_implicit":
        raise ValueError(f"not a layered_subsurface_implicit TSLM: {manifest.get('kind')}")
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    x = pts[:, 0]; y = pts[:, 1]; z = pts[:, 2]
    g = manifest["grid"]; w = int(g["width"]); h = int(g["height"]); px = float(g["pixel_size_m"])
    base = float(manifest.get("base_elevation_m", -100.0))
    def _val(block_name):
        return _grid_sample_array(blocks[block_name], x, z, w, h, px)
    def _grad(block_name, eps_scale=0.25):
        eps = max(eps_scale * px, 0.05)
        b = blocks[block_name]
        v0 = _grid_sample_array(b, x, z, w, h, px)
        gx = (_grid_sample_array(b, x + eps, z, w, h, px) - _grid_sample_array(b, x - eps, z, w, h, px)) / (2.0 * eps)
        gz = (_grid_sample_array(b, x, z + eps, w, h, px) - _grid_sample_array(b, x, z - eps, w, h, px)) / (2.0 * eps)
        return v0, gx, gz
    out: dict[str, np.ndarray] = {}
    sh, sgx, sgz = _grad("surface.elevation")
    out["terrain_surface_sdf"] = (y - sh) / np.sqrt(1.0 + sgx * sgx + sgz * sgz)
    out["depth_below_surface"] = sh - y
    layers = manifest.get("layers", [])
    units = []
    for li, l in enumerate(layers):
        name = l["name"]
        th, tgx, tgz = _grad(l["top_block"])
        out[f"interface_{name}"] = (y - th) / np.sqrt(1.0 + tgx * tgx + tgz * tgz)
        out[f"depth_{name}_top"] = sh - th
        if l.get("bottom_is_base") or not l.get("bottom_block"):
            bot = np.full_like(y, base, dtype=np.float64)
            sdf_bot = y - base
        else:
            bh, bgx, bgz = _grad(l["bottom_block"])
            bot = bh
            sdf_bot = (y - bh) / np.sqrt(1.0 + bgx * bgx + bgz * bgz)
        inside = np.isfinite(th) & np.isfinite(bot) & (y <= th) & (y > bot)
        out[f"unit_{name}"] = inside.astype(np.float64)
        d_top_in = (th - y) / np.sqrt(1.0 + tgx * tgx + tgz * tgz)
        out[f"unit_sdf_{name}"] = np.minimum(d_top_in, sdf_bot).astype(np.float64)
        units.append(inside)
    mat = np.zeros_like(y, dtype=np.int64)
    for li in range(len(layers) - 1, -1, -1):
        mat[units[li]] = int(layers[li]["material_class"])
    out["material_class"] = mat
    out["valid"] = np.isfinite(sh)
    return out
