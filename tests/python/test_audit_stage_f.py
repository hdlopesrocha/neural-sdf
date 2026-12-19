"""Regression tests for Stage F: TSLM serialization integrity, checksum
metadata ordering and hardened malformed-file validation."""

from __future__ import annotations

import hashlib
import json
import struct
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from terrain_learning.export.tslm import (
    FILE_HEADER, FORMAT_VERSION, MAGIC, _align16, _sha256, read_manifest, read_tslm_raw, write_tslm,
)
from terrain_learning.grammar.graph import SdfGraph
from terrain_learning.models.hybrid import HybridModel
from terrain_learning.models.neural_sdf import NeuralSdf
from terrain_learning.models.symbolic import SymbolicModel
from terrain_learning.export.tslm import export_model


def _sha(p: bytes) -> str:
    return hashlib.sha256(p).hexdigest()


def _base_manifest(version=1):
    return {
        "format": "TSLM", "format_version": version, "kind": "test",
        "bounds_min": [0.0, 0.0, 0.0], "bounds_max": [1.0, 1.0, 1.0],
        "checksums": {"algorithm": "SHA-256", "block_digests_included": True,
                      "file_digest": "trailing_32_bytes"},
        "blocks": [],
    }


def _finalize(manifest: dict, payloads: list[bytes] | None = None, *, header_version: int = 1,
              flip_digest: bool = False, raw_blocks: list[bytes] | None = None) -> bytes:
    mb = json.dumps(manifest, indent=1).encode("utf-8")
    start = _align16(FILE_HEADER.size + len(mb))
    out = bytearray(FILE_HEADER.pack(MAGIC, header_version, 0, len(mb), int(time.time())))
    out += mb
    out += b"\x00" * (start - len(out))
    if raw_blocks is not None:
        for rb in raw_blocks:
            out += rb
    else:
        for p in payloads or []:
            out += p
            out += b"\x00" * ((16 - len(out) % 16) % 16)
    digest = hashlib.sha256(bytes(out)).digest()
    if flip_digest:
        digest = bytes([digest[0] ^ 0xFF]) + digest[1:]
    return bytes(out) + digest


def _craft(descriptors_fn, payload_blocks: list[bytes], **kw) -> bytes:
    m = _base_manifest()
    last = None
    for _ in range(20):
        mb = json.dumps(m, indent=1).encode("utf-8")
        ds = _align16(FILE_HEADER.size + len(mb))
        m["blocks"] = descriptors_fn(ds)
        if ds == last:
            break
        last = ds
    return _finalize(m, payload_blocks, **kw)


class TestTslmIntegrity(unittest.TestCase):
    def test_checksum_metadata_embedded_before_serialization(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "t.tslm"
            payload = np.arange(4, dtype=np.float32)
            write_tslm(p, {"kind": "test", "bounds_min": [0, 0, 0], "bounds_max": [1, 1, 1]},
                       [("a", payload, "float32")])
            man, blocks = read_tslm_raw(p, verify=True)
            cks = man.get("checksums")
            self.assertIsInstance(cks, dict)
            self.assertEqual(cks["algorithm"], "SHA-256")
            self.assertTrue(cks["block_digests_included"])
            self.assertEqual(cks["file_digest"], "trailing_32_bytes")
            self.assertNotIn("file_sha256", cks)
            np.testing.assert_array_equal(blocks["a"], payload)
            # returned read_manifest carries the same checksum metadata
            self.assertEqual(read_manifest(p, verify=True)["checksums"]["algorithm"], "SHA-256")

    def test_exported_models_carry_checksum_and_field_metadata(self):
        dmin, dmax = np.array([0.0, 0.0, 0.0]), np.array([100.0, 50.0, 100.0])
        rng = np.random.default_rng(0)
        pts = dmin + rng.random((32, 3)) * (dmax - dmin)
        with tempfile.TemporaryDirectory() as td:
            m = NeuralSdf({"encoding": "fourier", "fourier": {"num_frequencies": 2},
                           "mlp": {"width": 8, "depth_hidden": 1, "activation": "silu"}, "seed": 1}, dmin, dmax)
            p = Path(td) / "n.tslm"
            exp = export_model(m, p, "stage_f")
            self.assertEqual(exp["checksums"]["algorithm"], "SHA-256")
            self.assertEqual(exp["field_classification"]["dominant_field_class"], "APPROXIMATE_SDF")
            self.assertIn("distance_validity", exp)
            self.assertFalse(exp["distance_validity"]["is_exact_sdf"])
            # symbolic + hybrid also embed checksum metadata
            g = SdfGraph()
            a = g.add("plane", params={"n": [0, 1, 0], "offset": 25.0})
            b = g.add("sphere", params={"center": [50, 35, 50], "radius": 10.0})
            g.add("smooth_union", [a, b], params={"k": 2.0})
            sm = SymbolicModel(g, dmin, dmax)
            p2 = Path(td) / "g.tslm"
            exp2 = export_model(sm, p2, "stage_f_sym")
            self.assertEqual(exp2["checksums"]["algorithm"], "SHA-256")
            self.assertIn("field_classification", exp2)
            self.assertFalse(exp2["lipschitz"]["guaranteed"])
            res = NeuralSdf({"encoding": "fourier", "fourier": {"num_frequencies": 2},
                             "mlp": {"width": 8, "depth_hidden": 1, "activation": "silu"}, "seed": 2,
                             "residual": {"enabled": True, "amplitude": 5.0}}, dmin, dmax)
            hm = HybridModel(sm, res)
            p3 = Path(td) / "h.tslm"
            exp3 = export_model(hm, p3, "stage_f_hyb")
            self.assertEqual(exp3["checksums"]["algorithm"], "SHA-256")
            self.assertIn("distance_validity", exp3)

    def test_malformed_files_rejected(self):
        payload = np.arange(4, dtype="<f4").tobytes()
        payload_b = np.array([9, 8, 7, 6], dtype="<f4").tobytes()
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            # valid control
            good = _craft(lambda ds: [
                {"name": "a", "dtype": "float32", "shape": [4], "offset": ds, "nbytes": 16, "sha256": _sha(payload)},
            ], [payload])
            p = td / "valid.tslm"
            p.write_bytes(good)
            man, blocks = read_tslm_raw(p, verify=True)
            np.testing.assert_array_equal(blocks["a"], np.arange(4, dtype=np.float32))

            bad_files = {}
            # overlapping blocks
            bad_files["overlap"] = _craft(lambda ds: [
                {"name": "a", "dtype": "float32", "shape": [4], "offset": ds, "nbytes": 16, "sha256": _sha(payload)},
                {"name": "b", "dtype": "float32", "shape": [4], "offset": ds, "nbytes": 16, "sha256": _sha(payload)},
            ], [payload])
            # duplicate names
            bad_files["duplicate"] = _craft(lambda ds: [
                {"name": "a", "dtype": "float32", "shape": [4], "offset": ds, "nbytes": 16, "sha256": _sha(payload)},
                {"name": "a", "dtype": "float32", "shape": [4], "offset": ds + 16, "nbytes": 16, "sha256": _sha(payload_b)},
            ], [payload, payload_b])
            # offset inside manifest
            bad_files["offset"] = _craft(lambda ds: [
                {"name": "a", "dtype": "float32", "shape": [4], "offset": 32, "nbytes": 16, "sha256": _sha(payload)},
            ], [payload])
            # zero shape
            bad_files["zero_shape"] = _craft(lambda ds: [
                {"name": "a", "dtype": "float32", "shape": [0, 4], "offset": ds, "nbytes": 0, "sha256": _sha(b"")},
            ], [b""])
            # huge shape product / overflow
            bad_files["huge_shape"] = _craft(lambda ds: [
                {"name": "a", "dtype": "float32", "shape": [100000, 100000, 100000], "offset": ds,
                 "nbytes": 16, "sha256": _sha(payload)},
            ], [payload])
            # shape mismatch
            bad_files["shape_mismatch"] = _craft(lambda ds: [
                {"name": "a", "dtype": "float32", "shape": [2], "offset": ds, "nbytes": 16, "sha256": _sha(payload)},
            ], [payload])
            # unknown dtype
            bad_files["dtype"] = _craft(lambda ds: [
                {"name": "a", "dtype": "float64", "shape": [2], "offset": ds, "nbytes": 16, "sha256": _sha(payload)},
            ], [payload])
            # bad block digest
            bad_files["block_digest"] = _craft(lambda ds: [
                {"name": "a", "dtype": "float32", "shape": [4], "offset": ds, "nbytes": 16, "sha256": "0" * 64},
            ], [payload])
            # flipped trailing file digest
            bad_files["file_digest"] = _craft(lambda ds: [
                {"name": "a", "dtype": "float32", "shape": [4], "offset": ds, "nbytes": 16, "sha256": _sha(payload)},
            ], [payload], flip_digest=True)
            # bad header version
            bad_files["header_version"] = _craft(lambda ds: [
                {"name": "a", "dtype": "float32", "shape": [4], "offset": ds, "nbytes": 16, "sha256": _sha(payload)},
            ], [payload], header_version=9)
            # bad manifest version
            m_bad = _base_manifest(version=2)
            last = None
            for _ in range(20):
                mb = json.dumps(m_bad, indent=1).encode()
                ds = _align16(FILE_HEADER.size + len(mb))
                m_bad["blocks"] = [{"name": "a", "dtype": "float32", "shape": [4], "offset": ds,
                                    "nbytes": 16, "sha256": _sha(payload)}]
                if ds == last:
                    break
                last = ds
            bad_files["manifest_version"] = _finalize(m_bad, [payload])
            # truncated
            bad_files["truncated"] = good[:len(good) // 2]
            # invalid bounds (min > max)
            m_bounds = _base_manifest()
            m_bounds["bounds_min"] = [0.0, 2.0, 0.0]
            m_bounds["bounds_max"] = [1.0, 1.0, 1.0]
            last = None
            for _ in range(20):
                mb = json.dumps(m_bounds, indent=1).encode()
                ds = _align16(FILE_HEADER.size + len(mb))
                m_bounds["blocks"] = [{"name": "a", "dtype": "float32", "shape": [4], "offset": ds,
                                       "nbytes": 16, "sha256": _sha(payload)}]
                if ds == last:
                    break
                last = ds
            bad_files["bounds"] = _finalize(m_bounds, [payload])
            for name, raw in bad_files.items():
                with self.subTest(kind=name):
                    bp = td / f"bad_{name}.tslm"
                    bp.write_bytes(raw)
                    with self.assertRaises(ValueError, msg=name):
                        read_tslm_raw(bp, verify=True)


if __name__ == "__main__":
    unittest.main()
