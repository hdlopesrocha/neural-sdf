"""Evaluation metrics for learned SDF models on sample sets and heightfields."""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from ..datasets.groundtruth import SampleSet
from ..datasets.raster import Heightfield


def eval_model(model, points: np.ndarray, **condition) -> np.ndarray:
    """Evaluate any model exposing ``eval_numpy`` (NeuralSdf, Hybrid, graph,
    conditioned models with optional condition arrays)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    out = np.empty(pts.shape[0], dtype=np.float64)
    chunk = 65536
    if condition and not getattr(model, "uses_conditioning", False):
        condition = {}
    for s in range(0, pts.shape[0], chunk):
        sl = slice(s, min(s + chunk, pts.shape[0]))
        kw = {}
        for k, v in condition.items():
            if v is not None:
                kw[k] = np.asarray(v)[sl]
        if kw:
            out[sl] = np.asarray(model.eval_numpy(pts[sl], **kw), dtype=np.float64).reshape(-1)
        else:
            out[sl] = np.asarray(model.eval_numpy(pts[sl]), dtype=np.float64).reshape(-1)
    return out


def finite_difference_gradient(model, points: np.ndarray, eps: float, **condition) -> np.ndarray:
    """Central-difference spatial gradient of the model field (metres/metre)."""
    pts = np.asarray(points, dtype=np.float64)
    g = np.zeros_like(pts)
    for ax in range(3):
        dq = np.zeros(3)
        dq[ax] = eps
        g[:, ax] = (eval_model(model, pts + dq, **condition) - eval_model(model, pts - dq, **condition)) / (2.0 * eps)
    return g


def condition_kwargs_from_samples(samples: SampleSet, idx=None) -> dict[str, np.ndarray]:
    """Extract optional conditioning columns from a SampleSet (for validation)."""
    out: dict[str, np.ndarray] = {}
    for attr, key in (("condition_numeric", "numeric"), ("condition_valid", "valid"),
                      ("condition_categorical", "categorical"),
                      ("condition_categorical_valid", "categorical_valid")):
        arr = getattr(samples, attr, None)
        if arr is not None:
            out[key] = arr if idx is None else arr[idx]
    return out


def evaluate_samples(model, samples: SampleSet, max_points: int | None = 20000,
                     seed: int = 0, eps_m: float = 0.01) -> dict[str, Any]:
    """Sample-level metrics: SDF error, Eikonal residual, normal error, sign
    agreement, grouped by target/provenance where relevant."""
    rng = np.random.default_rng(seed)
    n = len(samples)
    idx = np.arange(n)
    if max_points is not None and n > max_points:
        idx = np.sort(rng.choice(n, size=max_points, replace=False))
    sub = samples.subset(idx) if idx.size != n else samples
    pts = sub.points
    tgt = sub.targets
    w = sub.weights().astype(np.float64)
    valid = w > 0
    if not valid.any():
        raise ValueError("no valid samples for evaluation")
    cond_all = condition_kwargs_from_samples(sub) if getattr(model, "uses_conditioning", False) else {}
    pred = eval_model(model, pts, **cond_all)
    err = (pred - tgt)[valid]
    wv = w[valid]
    out: dict[str, Any] = {
        "samples": int(valid.sum()),
        "mae_m": float(np.mean(np.abs(err)) * 1.0),
        "weighted_mae_m": float(np.sum(wv * np.abs(err)) / wv.sum()),
        "rmse_m": float(math.sqrt(np.mean(err ** 2))),
        "mse_m2": float(np.mean(err ** 2)),
        "p95_abs_m": float(np.percentile(np.abs(err), 95)),
        "max_abs_m": float(np.max(np.abs(err))),
        "bias_m": float(np.mean(err)),
    }
    surf = valid & (sub.normal_weight > 0)
    if surf.any():
        se = (pred - tgt)[surf]
        out["surface_mae_m"] = float(np.mean(np.abs(se)))
        out["surface_rmse_m"] = float(math.sqrt(np.mean(se ** 2)))
        out["surface_samples"] = int(surf.sum())
    out["sign_agreement"] = float(np.mean(np.sign(pred[valid]) == np.sign(tgt[valid])))
    strong = valid & (np.abs(tgt) > 0.5)
    if strong.any():
        out["sign_agreement_gt_0p5m"] = float(np.mean(np.sign(pred[strong]) == np.sign(tgt[strong])))

    # Eikonal and normal metrics on a bounded subset (finite differences are
    # 7 model evaluations per point)
    sub_n = min(pts.shape[0], 4000)
    gidx = rng.choice(pts.shape[0], size=sub_n, replace=False)
    gpts = pts[gidx]
    cond_g = condition_kwargs_from_samples(sub, gidx) if cond_all else {}
    grad = finite_difference_gradient(model, gpts, eps_m, **cond_g)
    gn = np.linalg.norm(grad, axis=1)
    out["grad_norm_mean"] = float(gn.mean())
    out["grad_norm_median"] = float(np.median(gn))
    out["grad_norm_p95"] = float(np.percentile(gn, 95))
    out["eikonal_residual_mean"] = float(np.mean((gn - 1.0) ** 2))
    out["eikonal_within_0p1_fraction"] = float(np.mean(np.abs(gn - 1.0) <= 0.1))
    nrm_mask = sub.normal_weight[gidx] > 0
    if nrm_mask.any():
        nr = sub.normals[gidx][nrm_mask].astype(np.float64)
        g = grad[nrm_mask]
        cos = np.sum(g * nr, axis=1) / np.maximum(np.linalg.norm(g, axis=1), 1e-12)
        ang = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
        out["normal_angle_mean_deg"] = float(ang.mean())
        out["normal_angle_median_deg"] = float(np.median(ang))
        out["normal_angle_p95_deg"] = float(np.percentile(ang, 95))
    # per provenance
    prov_out: dict[str, Any] = {}
    for pv in np.unique(sub.provenance[valid]):
        m = valid & (sub.provenance == pv)
        e = (pred - tgt)[m]
        prov_out[str(pv)] = {"samples": int(m.sum()), "mae_m": float(np.mean(np.abs(e))),
                             "rmse_m": float(math.sqrt(np.mean(e ** 2)))}
    out["by_provenance"] = prov_out
    out["field_classification"] = sub.field_classification()
    return out


def extract_surface_height(eval_fn: Callable[[np.ndarray], np.ndarray], xs: np.ndarray, zs: np.ndarray,
                           y_min: float, y_max: float, levels: int = 128, iters: int = 28,
                           chunk: int = 16384) -> np.ndarray:
    """Find the topmost negative-to-positive crossing along +y for each (x,z)
    column of a field.  Returns NaN where no crossing exists."""
    xs = np.asarray(xs, dtype=np.float64).ravel()
    zs = np.asarray(zs, dtype=np.float64).ravel()
    n = xs.size
    ys = np.linspace(y_min, y_max, levels)
    out = np.full(n, np.nan)
    for start in range(0, n, chunk):
        sl = slice(start, min(n, start + chunk))
        x = xs[sl]; z = zs[sl]
        m = x.size
        vals = np.empty((levels, m), dtype=np.float64)
        for li, y in enumerate(ys):
            pts = np.stack([x, np.full(m, y), z], axis=1)
            vals[li] = eval_fn(pts)
        neg = vals < 0.0
        # highest index j with neg[j] and not neg[j+1]
        cross = neg[:-1] & ~neg[1:]
        has = cross.any(axis=0)
        j = (levels - 2) - np.argmax(cross[::-1], axis=0)
        lo = ys[j].copy(); hi = ys[j + 1].copy()
        # refine by bisection keeping D(lo) < 0 <= D(hi)
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            pts = np.stack([x, mid, z], axis=1)
            v = eval_fn(pts)
            neg_mid = v < 0.0
            lo = np.where(neg_mid, mid, lo)
            hi = np.where(neg_mid, hi, mid)
        h = 0.5 * (lo + hi)
        out[sl] = np.where(has, h, np.nan)
    return out


def _chamfer(p_a: np.ndarray, p_b: np.ndarray, chunk: int = 1024) -> tuple[float, float]:
    def directed(a, b):
        total = 0.0
        for s in range(0, a.shape[0], chunk):
            c = a[s:s + chunk]
            d2 = ((c[:, None, :] - b[None, :, :]) ** 2).sum(axis=2)
            total += float(np.sqrt(d2.min(axis=1)).sum())
        return total / max(a.shape[0], 1)

    return directed(p_a, p_b), directed(p_b, p_a)


def evaluate_heightfield_field(model, hf: Heightfield, bounds_min, bounds_max,
                               n_columns: int = 2500, seed: int = 0,
                               max_surface_cloud: int = 12000,
                               include_chamfer: bool = True,
                               include_volume: bool = True,
                               extra_points: np.ndarray | None = None,
                               box_local: tuple[float, float, float, float] | None = None) -> dict[str, Any]:
    """Terrain-level metrics of a learned field against the reference heightfield.

    - surface height error: topmost zero crossing of the model at sampled
      (x,z) columns vs. reference height;
    - normal angular error at the predicted surface;
    - volume difference from the mean height difference (signed);
    - Chamfer distance between predicted and reference surface point clouds
      (estimated on subsampled clouds);
    - optional SDF error on extra evaluation points.
    """
    rng = np.random.default_rng(seed)
    xs, zs, href, _gx, _gz = _valid_columns(hf, n_columns, rng, box_local=box_local)
    bmin = np.asarray(bounds_min, dtype=np.float64)
    bmax = np.asarray(bounds_max, dtype=np.float64)
    y_min, y_max = float(bmin[1]), float(bmax[1])
    # snap columns onto the model domain box
    x_in = np.clip(xs, bmin[0] + 1e-3, bmax[0] - 1e-3)
    z_in = np.clip(zs, bmin[2] + 1e-3, bmax[2] - 1e-3)
    eval_fn = lambda p: eval_model(model, p)
    hpred = extract_surface_height(eval_fn, x_in, z_in, y_min, y_max)
    ok = np.isfinite(hpred) & np.isfinite(href)
    out: dict[str, Any] = {
        "columns": int(ok.sum()),
        "columns_missing_crossing": int((~np.isfinite(hpred)).sum()),
        "height_mae_m": float(np.mean(np.abs(hpred[ok] - href[ok]))) if ok.any() else float("nan"),
        "height_rmse_m": float(math.sqrt(np.mean((hpred[ok] - href[ok]) ** 2))) if ok.any() else float("nan"),
        "height_p95_abs_m": float(np.percentile(np.abs(hpred[ok] - href[ok]), 95)) if ok.any() else float("nan"),
        "height_max_abs_m": float(np.max(np.abs(hpred[ok] - href[ok]))) if ok.any() else float("nan"),
        "height_bias_m": float(np.mean(hpred[ok] - href[ok])) if ok.any() else float("nan"),
        "height_rmse_normalised": float(math.sqrt(np.mean((hpred[ok] - href[ok]) ** 2)) / max(float(hf.data.max() - hf.data.min()), 1.0)) if ok.any() else float("nan"),
    }
    # normal error at predicted surface
    if ok.any():
        pts = np.stack([x_in[ok], hpred[ok], z_in[ok]], axis=1)
        eps = hf.pixel_size * 0.25
        grad = finite_difference_gradient(model, pts[::max(1, pts.shape[0] // 1500)], eps)
        _, rgx, rgz = hf.sample_with_gradient(x_in[ok][::max(1, int(ok.sum()) // 1500)], z_in[ok][::max(1, int(ok.sum()) // 1500)])
        nref = np.stack([-rgx, np.ones_like(rgx), -rgz], axis=1)
        nref /= np.linalg.norm(nref, axis=1, keepdims=True)
        cos = np.sum(grad * nref, axis=1) / np.maximum(np.linalg.norm(grad, axis=1), 1e-12)
        ang = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
        out["normal_angle_mean_deg"] = float(ang.mean())
        out["normal_angle_median_deg"] = float(np.median(ang))
        out["normal_angle_p95_deg"] = float(np.percentile(ang, 95))
    if include_volume and ok.any():
        # compare volume of solid below the surface clamped to the domain:
        # integrate (min(h, y_max) - y_min) differences over the sampled columns
        if box_local is not None:
            area = (box_local[2] - box_local[0]) * (box_local[3] - box_local[1])
        else:
            area = hf.extent_x * hf.extent_z
        mean_diff = float(np.mean(np.clip(hpred[ok], y_min, y_max) - np.clip(href[ok], y_min, y_max)))
        ref_volume = float(np.mean(np.clip(href[ok], y_min, y_max) - y_min)) * area
        out["volume_difference_m3"] = mean_diff * area
        out["volume_relative_difference"] = abs(mean_diff) * area / max(ref_volume, 1.0)
    if include_chamfer and ok.any():
        # predicted surface cloud
        n_cloud = min(max_surface_cloud // 2, int(ok.sum()))
        sel = rng.choice(np.flatnonzero(ok), size=n_cloud, replace=False)
        pred_cloud = np.stack([x_in[sel], hpred[sel], z_in[sel]], axis=1)
        # reference cloud from the heightfield grid (restricted to the box)
        if box_local is not None:
            i0 = max(0, int(math.floor(box_local[0] / hf.pixel_size)))
            i1 = min(hf.width, int(math.ceil(box_local[2] / hf.pixel_size)))
            j0 = max(0, int(math.floor(box_local[1] / hf.pixel_size)))
            j1 = min(hf.height, int(math.ceil(box_local[3] / hf.pixel_size)))
        else:
            i0, i1, j0, j1 = 0, hf.width, 0, hf.height
        sub_w, sub_h = i1 - i0, j1 - j0
        step = max(1, int(math.sqrt(sub_w * sub_h / max(max_surface_cloud // 2, 1))))
        jj, ii = np.mgrid[j0:j1:step, i0:i1:step]
        rxs = (ii.ravel() + 0.5) * hf.pixel_size
        rzs = (jj.ravel() + 0.5) * hf.pixel_size
        rval = hf.data[jj.ravel(), ii.ravel()]
        m = np.isfinite(rval)
        ref_cloud = np.stack([rxs[m], rval[m].astype(np.float64), rzs[m]], axis=1)
        if ref_cloud.shape[0] > max_surface_cloud // 2:
            ref_cloud = ref_cloud[rng.choice(ref_cloud.shape[0], size=max_surface_cloud // 2, replace=False)]
        ab, ba = _chamfer(pred_cloud, ref_cloud)
        out["chamfer_pred_to_ref_m"] = ab
        out["chamfer_ref_to_pred_m"] = ba
        out["chamfer_m"] = 0.5 * (ab + ba)
        out["chamfer_note"] = "estimated on subsampled surface point clouds"
    if extra_points is not None and len(extra_points) > 0:
        ep = np.asarray(extra_points, dtype=np.float64)
        pred = eval_model(model, ep)
        tgt = hf.approx_sdf(ep)
        m = np.isfinite(tgt)
        if m.any():
            e = pred[m] - tgt[m]
            out["sdf_mae_m"] = float(np.mean(np.abs(e)))
            out["sdf_rmse_m"] = float(math.sqrt(np.mean(e ** 2)))
    return out


def _valid_columns(hf: Heightfield, n: int, rng: np.random.Generator,
                   box_local: tuple[float, float, float, float] | None = None):
    x0, z0, x1, z1 = box_local if box_local is not None else (0.0, 0.0, hf.extent_x, hf.extent_z)
    xs, zs, hs = [], [], []
    tries = 0
    while sum(x.size for x in xs) < n and tries < 20:
        tries += 1
        cx = rng.uniform(x0, x1, size=n * 2)
        cz = rng.uniform(z0, z1, size=n * 2)
        ch = hf.sample(cx, cz)
        ok = np.isfinite(ch)
        cx, cz, ch = cx[ok][:n], cz[ok][:n], ch[ok][:n]
        xs.append(cx); zs.append(cz); hs.append(ch)
        if cx.size == 0:
            break
    xs = np.concatenate(xs)[:n]; zs = np.concatenate(zs)[:n]; hs = np.concatenate(hs)[:n]
    _, gx, gz = hf.sample_with_gradient(xs, zs)
    return xs, zs, hs, gx, gz
