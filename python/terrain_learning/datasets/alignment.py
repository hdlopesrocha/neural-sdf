"""Non-rigid coordinate alignment (Gaussian RBF displacement fields).

Translation/uniform scale alignment in ``groundtruth.align_samples_domains`` is
rigid/similarity and preserves metric SDF targets exactly.  This module adds an
explicit non-rigid warp for approximate cross-region coordinate matching when
control points (corresponding local coordinates) are available:

    T(p) = p + A [1, p] + sum_i w_i exp(-||p - c_i||^2 / (2 l^2))

A Gaussian RBF + affine trend is fitted to source->target control displacements
with Tikhonov regularisation.  Applying the warp to a ``SampleSet`` transforms
points and normals and scales SDF targets by the local Jacobian approximate
metric factor; because a general non-rigid warp does not preserve Euclidean
distance exactly, the result records ``targets_approximate=True`` and a Jacobian
deviation diagnostic and must be calibrated/evaluated rather than treated as an
exact metric SDF.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .groundtruth import SampleSet


@dataclass
class NonRigidWarp:
    control_source: np.ndarray
    control_target: np.ndarray
    weights: np.ndarray            # (N, 3)
    affine: np.ndarray             # (4, 3): [1, x, y, z] coefficients
    length_scale: float
    smoothing: float
    fit_residual_max_m: float = 0.0
    fit_residual_rms_m: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def fit(cls, source_xyz, target_xyz, *, length_scale: float | None = None,
            smoothing: float = 1e-6, max_control: int = 256) -> "NonRigidWarp":
        src = np.asarray(source_xyz, dtype=np.float64).reshape(-1, 3)
        tgt = np.asarray(target_xyz, dtype=np.float64).reshape(-1, 3)
        if src.shape != tgt.shape or src.shape[0] < 4:
            raise ValueError("non-rigid warp requires >=4 matching source/target control points")
        if src.shape[0] > max_control:
            sel = np.linspace(0, src.shape[0] - 1, int(max_control)).astype(int)
            src, tgt = src[sel], tgt[sel]
        n = src.shape[0]
        extent = np.linalg.norm(src.max(axis=0) - src.min(axis=0))
        if length_scale is None:
            # median pairwise distance heuristic (stable, bounded below)
            d2 = ((src[:, None, :] - src[None, :, :]) ** 2).sum(axis=2)
            vals = np.sqrt(d2[d2 > 0])
            length_scale = float(np.median(vals)) if vals.size else max(extent, 1.0) * 0.5
            length_scale = max(length_scale, 1e-3 * max(extent, 1.0), 1e-6)
        l = float(length_scale)
        d2 = ((src[:, None, :] - src[None, :, :]) ** 2).sum(axis=2)
        Phi = np.exp(-d2 / (2.0 * l * l))
        A = np.column_stack([np.ones(n), src])
        disp = tgt - src
        K = np.zeros((n + 4, n + 4), dtype=np.float64)
        K[:n, :n] = Phi + float(smoothing) * np.eye(n)
        K[:n, n:] = A
        K[n:, :n] = A.T
        rhs = np.vstack([disp, np.zeros((4, 3))])
        try:
            sol = np.linalg.solve(K, rhs)
        except np.linalg.LinAlgError:
            sol, *_ = np.linalg.lstsq(K, rhs, rcond=None)
        w = sol[:n]
        aff = sol[n:]
        warp = cls(src.copy(), tgt.copy(), w, aff, l, float(smoothing))
        pred = warp.transform(src)
        res = np.linalg.norm(pred - tgt, axis=1)
        warp.fit_residual_max_m = float(np.max(res))
        warp.fit_residual_rms_m = float(np.sqrt(np.mean(res ** 2)))
        warp.metadata = {
            "method": "Gaussian RBF + affine displacement field (non-rigid)",
            "length_scale_m": l, "smoothing": float(smoothing), "control_points": int(n),
            "fit_residual_max_m": warp.fit_residual_max_m,
            "fit_residual_rms_m": warp.fit_residual_rms_m,
            "note": "general non-rigid warps do not preserve Euclidean signed-distance metric exactly; target scaling is approximate",
        }
        return warp

    @classmethod
    def translation(cls, offset) -> "NonRigidWarp":
        t = np.asarray(offset, dtype=np.float64).reshape(3)
        src = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
        tgt = src + t[None, :]
        w = cls.fit(src, tgt, length_scale=1.0, smoothing=0.0)
        w.metadata["method"] = "rigid translation represented as RBF warp (exact)"
        return w

    def _basis(self, pts: np.ndarray):
        d2 = ((pts[:, None, :] - self.control_source[None, :, :]) ** 2).sum(axis=2)
        Phi = np.exp(-d2 / (2.0 * self.length_scale * self.length_scale))
        A = np.column_stack([np.ones(pts.shape[0]), pts])
        return Phi, A

    def displacement(self, points) -> np.ndarray:
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        Phi, A = self._basis(p)
        return Phi @ self.weights + A @ self.affine

    def transform(self, points) -> np.ndarray:
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        return p + self.displacement(p)

    def jacobian(self, points, eps: float | None = None) -> np.ndarray:
        """Finite-difference Jacobian of T at points; shape (N, 3, 3)."""
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        h = float(eps if eps is not None else max(self.length_scale * 1e-4, 1e-4))
        J = np.zeros((p.shape[0], 3, 3), dtype=np.float64)
        for j in range(3):
            dq = np.zeros(3); dq[j] = h
            J[:, :, j] = (self.transform(p + dq) - self.transform(p - dq)) / (2.0 * h)
        return J

    def local_metric_scale(self, points) -> np.ndarray:
        """Approximate isotropic SDF scale factor: cube root of |det J|."""
        J = self.jacobian(points)
        det = np.linalg.det(J)
        return np.cbrt(np.abs(det))

    def transform_normals(self, points, normals) -> np.ndarray:
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        n = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
        J = self.jacobian(p)
        # normal transforms by inverse-transpose of forward Jacobian
        out = np.zeros_like(n)
        for i in range(p.shape[0]):
            try:
                JinvT = np.linalg.inv(J[i]).T
                v = JinvT @ n[i]
            except np.linalg.LinAlgError:
                v = n[i]
            nv = np.linalg.norm(v)
            out[i] = v / nv if nv > 1e-12 else n[i]
        return out

    def apply_to_samples(self, samples: SampleSet, *, scale_targets: bool = True,
                         max_points_saved: int = 100000) -> tuple[SampleSet, dict[str, Any]]:
        pts = np.asarray(samples.points, dtype=np.float64).reshape(-1, 3)
        new_pts = self.transform(pts)
        scales = self.local_metric_scale(pts)
        jac = self.jacobian(pts)
        det = np.linalg.det(jac)
        aniso = np.linalg.norm(jac, axis=(1, 2))  # crude Frobenius diagnostic
        new_tgt = samples.targets.astype(np.float64) * scales if scale_targets else samples.targets.copy()
        nrm = samples.normals.astype(np.float64).copy()
        has_n = samples.normal_weight > 0
        if has_n.any():
            nrm[has_n] = self.transform_normals(pts[has_n], nrm[has_n])
        meta = json.loads(json.dumps(samples.metadata or {}))
        info = {
            "mode": "non_rigid_rbf",
            "control_points": int(self.control_source.shape[0]),
            "length_scale_m": float(self.length_scale),
            "smoothing": float(self.smoothing),
            "fit_residual_max_m": float(self.fit_residual_max_m),
            "fit_residual_rms_m": float(self.fit_residual_rms_m),
            "targets_scaled": bool(scale_targets),
            "local_scale_mean": float(np.mean(scales)),
            "local_scale_min": float(np.min(scales)),
            "local_scale_max": float(np.max(scales)),
            "jacobian_det_min": float(np.min(det)),
            "jacobian_det_max": float(np.max(det)),
            "jacobian_det_nonpositive_fraction": float(np.mean(det <= 1e-12)),
            "targets_approximate": True,
            "note": "non-rigid warp is approximate for metric SDF targets; local isotropic Jacobian scale applied and anisotropy/det diagnostics recorded; calibrate/evaluate after warping",
        }
        meta["non_rigid_alignment"] = info
        out = SampleSet(
            points=new_pts.astype(np.float32).astype(np.float64),
            targets=new_tgt.astype(np.float32).astype(np.float64),
            target_type=samples.target_type.copy(), confidence=samples.confidence.copy(),
            provenance=samples.provenance.copy(), region=samples.region.copy(),
            split=samples.split.copy(), eikonal_weight=samples.eikonal_weight.copy(),
            normal_weight=samples.normal_weight.copy(), normals=nrm.astype(np.float32),
            metadata=meta, field_class=samples.field_class.copy(),
            category=samples.category.copy(), curvature=samples.curvature.copy(),
        )
        # transform metadata domain bounds by corners if present
        if isinstance(meta.get("domain_min"), list) and isinstance(meta.get("domain_max"), list):
            mn = np.asarray(meta["domain_min"], dtype=np.float64)
            mx = np.asarray(meta["domain_max"], dtype=np.float64)
            corners = np.array([[x, y, z] for x in (mn[0], mx[0]) for y in (mn[1], mx[1]) for z in (mn[2], mx[2])])
            tc = self.transform(corners)
            out.metadata["domain_min"] = tc.min(axis=0).tolist()
            out.metadata["domain_max"] = tc.max(axis=0).tolist()
        return out, info

    def save(self, path) -> None:
        from pathlib import Path
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, control_source=self.control_source, control_target=self.control_target,
                            weights=self.weights, affine=self.affine,
                            scalars=np.array([self.length_scale, self.smoothing]),
                            meta=np.array(json.dumps(self.metadata)))
