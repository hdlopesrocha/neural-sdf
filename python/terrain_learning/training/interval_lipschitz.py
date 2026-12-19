"""Certified local Lipschitz bounds for neural SDFs via interval arithmetic.

The global analytic bound in :meth:`NeuralSdf.analytic_lipschitz_bound` is a
valid but loose product of spectral norms, feature Lipschitz constants and
activation derivative bounds.  For conservative local/cell stepping we can
certify a tighter upper bound over an axis-aligned physical box by propagating
interval bounds through the Fourier/plain encoding, MLP value intervals and
reverse-mode Jacobian (interval adjoint) propagation:

1. encode the input box q=(p-center)/half_extent as intervals;
2. bound Fourier sin/cos values and MLP pre-activation/activation intervals;
3. propagate interval adjoints from the scalar output back to the encoded
   features using interval derivative bounds for SiLU/tanh/ReLU/sine/sigmoid/
   softplus;
4. combine with interval bounds on the encoding derivatives to bound each
   component of dD/dp over the whole box.

The result is a *certified upper bound* for exact arithmetic (with a small
rounding safety factor), not a sample estimate.  Hash-grid encodings are not
supported by this interval path and return an explicit unsupported status.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

_WRAP = 2.0 * math.pi


def _sin_interval(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    width = hi - lo
    full = width >= _WRAP
    # endpoints
    slo, shi = np.sin(lo), np.sin(hi)
    mn = np.minimum(slo, shi)
    mx = np.maximum(slo, shi)
    # maxima at pi/2 + 2k pi, minima at -pi/2 + 2k pi
    k_max = np.ceil((lo - math.pi / 2.0) / _WRAP)
    xmax = math.pi / 2.0 + _WRAP * k_max
    has_max = (xmax <= hi) & ~full
    k_min = np.ceil((lo + math.pi / 2.0) / _WRAP)
    xmin = -math.pi / 2.0 + _WRAP * k_min
    has_min = (xmin <= hi) & ~full
    mx = np.where(has_max, 1.0, mx)
    mn = np.where(has_min, -1.0, mn)
    mn = np.where(full, -1.0, mn)
    mx = np.where(full, 1.0, mx)
    return np.clip(mn, -1.0, 1.0), np.clip(mx, -1.0, 1.0)


def _cos_interval(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # cos(x) = sin(x + pi/2)
    return _sin_interval(np.asarray(lo) + math.pi / 2.0, np.asarray(hi) + math.pi / 2.0)


def _mul_interval(alo, ahi, blo, bhi):
    p1 = alo * blo; p2 = alo * bhi; p3 = ahi * blo; p4 = ahi * bhi
    return np.minimum(np.minimum(p1, p2), np.minimum(p3, p4)), np.maximum(np.maximum(p1, p2), np.maximum(p3, p4))


def _add_interval(alo, ahi, blo, bhi):
    return alo + blo, ahi + bhi


def _sub_interval(alo, ahi, blo, bhi):
    return alo - bhi, ahi - blo


def _scalar_mul_interval(s: np.ndarray, lo: np.ndarray, hi: np.ndarray):
    pos = np.maximum(s, 0.0); neg = np.minimum(s, 0.0)
    return pos * lo + neg * hi, pos * hi + neg * lo


def _linear_interval(hlo, hhi, W, b):
    W = np.asarray(W, dtype=np.float64)
    Wpos = np.maximum(W, 0.0); Wneg = np.minimum(W, 0.0)
    lo = hlo @ Wpos + hhi @ Wneg
    hi = hhi @ Wpos + hlo @ Wneg
    if b is not None:
        b = np.asarray(b, dtype=np.float64)
        lo = lo + b; hi = hi + b
    return lo, hi


def _sigmoid_np(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))


def _activation_interval(plo, phi, act: str):
    if act == "relu":
        return np.maximum(plo, 0.0), np.maximum(phi, 0.0)
    if act == "tanh":
        return np.tanh(plo), np.tanh(phi)
    if act == "sigmoid":
        return _sigmoid_np(plo), _sigmoid_np(phi)
    if act == "softplus":
        f = lambda x: np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)
        return f(plo), f(phi)
    if act == "sine":
        return _sin_interval(plo, phi)
    if act == "silu":
        # f(x)=x*sigmoid(x) decreases on (-inf, x_min) and increases after
        # x_min ~ -1.2784645, with global minimum ~ -0.27846455.
        slo, shi = _sigmoid_np(plo), _sigmoid_np(phi)
        flo, fhi = plo * slo, phi * shi
        xmin = -1.278464542761074
        lo = np.minimum(flo, fhi)
        hi = np.maximum(flo, fhi)
        contains = (plo <= xmin) & (phi >= xmin)
        lo = np.where(contains, np.minimum(lo, -0.2784645428), lo)
        return lo, hi
    raise ValueError(f"unsupported activation for interval bound: {act}")


def _activation_derivative_interval(plo, phi, act: str):
    """Interval bounds on f'(x) over x in [plo, phi] (conservative)."""
    if act == "relu":
        dlo = np.where(phi < 0.0, 0.0, np.where(plo > 0.0, 1.0, 0.0))
        dhi = np.where(phi < 0.0, 0.0, 1.0)
        return dlo, dhi
    if act == "tanh":
        # tanh'(x)=1-tanh(x)^2 decreases with |x|; tight range from |x| bounds.
        abs_lo = np.where((plo <= 0.0) & (phi >= 0.0), 0.0,
                          np.minimum(np.abs(plo), np.abs(phi)))
        abs_hi = np.maximum(np.abs(plo), np.abs(phi))
        tlo = np.tanh(abs_lo); thi = np.tanh(abs_hi)
        dlo = np.maximum(1.0 - thi * thi, 0.0)
        dhi = np.maximum(1.0 - tlo * tlo, 0.0)
        return dlo, dhi
    if act == "sigmoid":
        ylo, yhi = _sigmoid_np(plo), _sigmoid_np(phi)
        vlo = ylo * (1.0 - ylo); vhi = yhi * (1.0 - yhi)
        dlo = np.minimum(vlo, vhi)
        dhi = np.where((ylo <= 0.5) & (yhi >= 0.5), 0.25, np.maximum(vlo, vhi))
        return np.maximum(dlo, 0.0), np.maximum(dhi, 0.0)
    if act == "softplus":
        return _sigmoid_np(plo), _sigmoid_np(phi)
    if act == "sine":
        return _cos_interval(plo, phi)
    if act == "silu":
        # SiLU' has a global minimum -0.0998393 at x=-2.3993573 and global
        # maximum 1.0998393 at x=+2.3993573; its extrema over an interval are
        # among endpoints and contained critical points.
        def fp(x):
            sx = _sigmoid_np(x)
            return sx * (1.0 + x * (1.0 - sx))
        vlo = fp(plo); vhi = fp(phi)
        lo = np.minimum(vlo, vhi); hi = np.maximum(vlo, vhi)
        r1 = -2.399357280515468; r2 = 2.399357280515467
        lo = np.where((plo <= r1) & (phi >= r1), np.minimum(lo, -0.0998394), lo)
        hi = np.where((plo <= r2) & (phi >= r2), np.maximum(hi, 1.0998394), hi)
        return lo, hi
    raise ValueError(f"unsupported activation for interval bound: {act}")


def interval_local_lipschitz_bound(model, box_min, box_max) -> dict[str, Any]:
    """Certified upper bound on ||grad_p D(p)|| over physical box [box_min,box_max].

    Supports NeuralSdf models with Fourier/plain encodings (no hash grid).
    Returns a dictionary with ``supported``, ``bound``, component bounds and
    comparison to the global analytic bound.  Raises ValueError only for an
    invalid box; unsupported encodings return ``supported=False``.
    """
    bmin = np.asarray(box_min, dtype=np.float64).reshape(3)
    bmax = np.asarray(box_max, dtype=np.float64).reshape(3)
    if np.any(~np.isfinite(bmin)) or np.any(~np.isfinite(bmax)) or np.any(bmax < bmin):
        raise ValueError("invalid interval box")
    cfg = getattr(model, "config", None)
    encoding = getattr(cfg, "encoding", None)
    hash_obj = getattr(model, "hash", None)
    if hash_obj is not None or encoding in ("hash", "fourier_hash"):
        return {"supported": False, "reason": "interval certification supports Fourier/plain MLP encodings only (hash grid excluded)",
                "box_min": bmin.tolist(), "box_max": bmax.tolist()}
    center = np.asarray(model.center, dtype=np.float64).reshape(3)
    half = np.asarray(model.half_extent, dtype=np.float64).reshape(3)
    # q = (p - center)/half; half > 0
    qlo = (bmin - center) / half
    qhi = (bmax - center) / half
    zlo_parts = []
    zhi_parts = []
    feat_grad_info: list[dict[str, Any]] = []
    # Feature layout/order matches NeuralSdf._encode_dual and export eval:
    # [raw q if include_input/enabled, sin(Wq) (3L), cos(Wq) (3L)]
    include_raw = bool(getattr(model.config, "include_input", True) or encoding == "none") if cfg is not None else True
    if encoding == "none":
        include_raw = True
    if include_raw:
        zlo_parts.append(qlo.copy())
        zhi_parts.append(qhi.copy())
        # derivative of raw q component j wrt q_j is 1
        for j in range(3):
            feat_grad_info.append({"kind": "raw", "index": j})
    if model.fourier is not None:
        W = np.asarray(model.fourier.weight, dtype=np.float64)  # (3L, 3)
        Wpos = np.maximum(W, 0.0); Wneg = np.minimum(W, 0.0)
        proj_lo = Wpos @ qlo + Wneg @ qhi
        proj_hi = Wpos @ qhi + Wneg @ qlo
        sin_lo, sin_hi = _sin_interval(proj_lo, proj_hi)
        cos_lo, cos_hi = _cos_interval(proj_lo, proj_hi)
        zlo_parts.extend([sin_lo, cos_lo])
        zhi_parts.extend([sin_hi, cos_hi])
        # record derivative intervals per feature and per input axis
        n_rows = W.shape[0]
        for k in range(n_rows):
            # sin feature, derivative = w_k * cos(proj_k)
            dlo_j, dhi_j = [], []
            for j in range(3):
                # w scalar * cos interval
                cl = float(cos_lo[k]); ch = float(cos_hi[k]); w = float(W[k, j])
                lo = min(w * cl, w * ch); hi = max(w * cl, w * ch)
                dlo_j.append(lo); dhi_j.append(hi)
            feat_grad_info.append({"kind": "sin", "row": k, "dlo": dlo_j, "dhi": dhi_j})
        for k in range(n_rows):
            # cos feature, derivative = -w_k * sin(proj_k)
            dlo_j, dhi_j = [], []
            for j in range(3):
                sl = float(sin_lo[k]); sh = float(sin_hi[k]); w = -float(W[k, j])
                lo = min(w * sl, w * sh); hi = max(w * sl, w * sh)
                dlo_j.append(lo); dhi_j.append(hi)
            feat_grad_info.append({"kind": "cos", "row": k, "dlo": dlo_j, "dhi": dhi_j})
    elif encoding == "none":
        pass
    else:
        raise ValueError(f"unsupported encoding for interval bound: {encoding}")
    zlo = np.concatenate(zlo_parts, axis=0)
    zhi = np.concatenate(zhi_parts, axis=0)
    layers = model.mlp.layers
    if not layers:
        raise ValueError("model has no MLP layers")
    # forward interval values + store activation derivative intervals
    hlo, hhi = zlo.copy(), zhi.copy()
    pre_acts = []
    act_derivs = []
    for li, layer in enumerate(layers):
        W = np.asarray(layer["W"].data, dtype=np.float64)
        b = np.asarray(layer["b"].data, dtype=np.float64)
        plo, phi = _linear_interval(hlo, hhi, W, b)
        pre_acts.append((plo, phi))
        if li < len(layers) - 1:
            dlo, dhi = _activation_derivative_interval(plo, phi, model.config.activation)
            act_derivs.append((dlo, dhi))
            hlo, hhi = _activation_interval(plo, phi, model.config.activation)
    # reverse interval adjoints
    Wlast = np.asarray(layers[-1]["W"].data, dtype=np.float64)  # (last_in, 1)
    # adjoint wrt last hidden output = Wlast[:,0] constants
    alo = Wlast[:, 0].copy()
    ahi = Wlast[:, 0].copy()
    for li in range(len(layers) - 2, -1, -1):
        dlo, dhi = act_derivs[li]
        # adjoint wrt pre_l = a * f'(pre_l) interval product
        aa_lo, aa_hi = _mul_interval(alo, ahi, dlo, dhi)
        W = np.asarray(layers[li]["W"].data, dtype=np.float64)  # (in, out)
        Wpos = np.maximum(W, 0.0); Wneg = np.minimum(W, 0.0)
        # adjoint wrt input h_{l-1}: sum_j W[i,j] * aa[j]
        alo = Wpos @ aa_lo + Wneg @ aa_hi
        ahi = Wpos @ aa_hi + Wneg @ aa_lo
    adj_z_lo, adj_z_hi = alo, ahi
    if adj_z_lo.shape[0] != zlo.shape[0]:
        raise RuntimeError(f"interval adjoint dimension mismatch {adj_z_lo.shape} vs {zlo.shape}")
    # gradient components wrt q
    g_lo = np.zeros(3, dtype=np.float64)
    g_hi = np.zeros(3, dtype=np.float64)
    idx = 0
    for info in feat_grad_info:
        if info["kind"] == "raw":
            j = info["index"]
            jz = idx if include_raw else 0
            # raw feature order is q0,q1,q2 at the beginning
            a_l = adj_z_lo[idx]; a_h = adj_z_hi[idx]
            g_lo[j] += a_l; g_hi[j] += a_h
        else:
            a_l = adj_z_lo[idx]; a_h = adj_z_hi[idx]
            for j in range(3):
                dl = info["dlo"][j]; dh = info["dhi"][j]
                pl, ph = _mul_interval(np.array([a_l]), np.array([a_h]), np.array([dl]), np.array([dh]))
                g_lo[j] += pl[0]; g_hi[j] += ph[0]
        idx += 1
    # convert q-space gradient to physical p-space (component-wise / half_extent)
    g_lo_p = g_lo / half
    g_hi_p = g_hi / half
    abs_max = np.maximum(np.abs(g_lo_p), np.abs(g_hi_p))
    # Include optional bounded residual tanh: derivative multiplier in [0,1]
    # never increases the bound, so the raw bound remains certified.
    interval_bound = float(np.sqrt(np.sum(abs_max ** 2)) * (1.0 + 1e-9))
    global_bound = float(model.analytic_lipschitz_bound()) if hasattr(model, "analytic_lipschitz_bound") else None
    # Both the interval derivation and the analytic spectral bound are
    # certified upper bounds; the minimum remains a valid certified bound.
    bound = min(interval_bound, global_bound) if global_bound and global_bound > 0 else interval_bound
    width = float(np.max(bmax - bmin))
    return {
        "supported": True,
        "bound": bound,
        "interval_bound": interval_bound,
        "global_analytic_bound": global_bound,
        "tightening_ratio": (float(bound / global_bound) if global_bound and global_bound > 0 else None),
        "grad_component_abs_max": abs_max.tolist(),
        "grad_component_interval_q": [[float(g_lo[j]), float(g_hi[j])] for j in range(3)],
        "box_min": bmin.tolist(), "box_max": bmax.tolist(), "box_max_width": width,
        "method": "interval arithmetic on Fourier encoding + interval MLP value/adjoint propagation; certified upper bound for exact arithmetic (small rounding factor)",
        "note": "valid upper bound on ||grad_p D|| over the box; hash encodings unsupported; does not certify field distance validity",
    }


def certified_march_step(model, point, box_min, box_max, distance_value: float,
                         *, safety_factor: float = 1.0, max_step: float | None = None) -> dict[str, Any]:
    """Convenience conservative step using a certified local interval bound:
    step = safety_factor * |D(point)| / L_local, optionally capped."""
    res = interval_local_lipschitz_bound(model, box_min, box_max)
    if not res.get("supported"):
        return {"supported": False, "reason": res.get("reason"), "step": None}
    L = float(res["bound"])
    if not (L > 0.0) or not math.isfinite(L):
        return {"supported": False, "reason": "non-positive local Lipschitz bound", "step": None}
    step = float(safety_factor) * abs(float(distance_value)) / L
    if max_step is not None:
        step = min(step, float(max_step))
    return {"supported": True, "step": step, "local_lipschitz": L, "bound_info": res,
            "note": "certified local conservative step for exact arithmetic; step cannot cross outside box if clamped"}
