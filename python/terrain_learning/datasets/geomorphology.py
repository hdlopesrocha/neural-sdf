"""Multiscale geomorphological and hydrological feature extraction.

All features operate on a local metric heightfield (x east, y up, z south)
and are derived quantities; they are stored independently from the observed
elevation data and must never be used to fabricate geometry.  Distances and
neighbourhood sizes are expressed in metres and converted to grid radii using
the source pixel size; if a requested scale is below the source resolution the
actual (resolution-limited) scale is recorded explicitly.  Derivatives and
neighbourhood statistics exclude nodata boundaries instead of interpolating
across them.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from .raster import Heightfield

DEFAULT_SCALES_M = (1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0)


def _shift(a: np.ndarray, di: int, dj: int, fill: float = np.nan) -> np.ndarray:
    """Neighbour lookup: out[j,i] = a[j+dj, i+di] (fill outside the grid)."""
    out = np.full_like(a, fill, dtype=np.float64)
    h, w = a.shape
    j0 = max(0, -dj); j1 = min(h, h - dj)
    i0 = max(0, -di); i1 = min(w, w - di)
    if j1 <= j0 or i1 <= i0:
        return out
    out[j0:j1, i0:i1] = a[j0 + dj:j1 + dj, i0 + di:i1 + di]
    return out


def _window_sum(a: np.ndarray, weights: np.ndarray, r: int) -> np.ndarray:
    """Sum over (2r+1)x(2r+1) window using cumulative sums (zero outside)."""
    h, w = a.shape
    p = np.zeros((h + 1, w + 1), dtype=np.float64)
    # integrate values * weights with padded border
    aw = np.where(np.isfinite(a), a * weights, 0.0)
    p[1:, 1:] = np.cumsum(np.cumsum(aw, axis=0), axis=1)
    y0 = np.clip(np.arange(h) - r, 0, h)
    y1 = np.clip(np.arange(h) + r + 1, 0, h)
    x0 = np.clip(np.arange(w) - r, 0, w)
    x1 = np.clip(np.arange(w) + r + 1, 0, w)
    out = (p[y1[:, None], x1[None, :]] - p[y0[:, None], x1[None, :]] -
           p[y1[:, None], x0[None, :]] + p[y0[:, None], x0[None, :]])
    return out


def _window_count(valid: np.ndarray, r: int) -> np.ndarray:
    return _window_sum(valid.astype(np.float64), np.ones_like(valid, dtype=np.float64), r)


def _window_full_slices(shape: tuple[int, int], r: int):
    h, w = shape
    return slice(r, h - r), slice(r, w - r)


def _window_edge_stats(a: np.ndarray, valid: np.ndarray, r: int, fn) -> np.ndarray:
    """Apply a reduction over (2r+1) windows; edges are NaN. Nodata ignored."""
    from numpy.lib.stride_tricks import sliding_window_view
    h, w = a.shape
    out = np.full((h, w), np.nan, dtype=np.float64)
    if h <= 2 * r or w <= 2 * r:
        return out
    vals = np.where(valid, a, np.nan)
    win = sliding_window_view(vals, (2 * r + 1, 2 * r + 1))
    with np.errstate(all="ignore"):
        res = fn(win, axis=(-2, -1))
    out[r:h - r, r:w - r] = res
    return out


def _all_valid_in_radius(valid: np.ndarray, r: int) -> np.ndarray:
    return _window_count(valid, r) >= (2 * r + 1) ** 2


def _finite_or_nan(x: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(x), x, np.nan)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _smoothstep01(x: np.ndarray) -> np.ndarray:
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def compute_scale_features(hf: Heightfield, scale_m: float, *, radius_cells: int | None = None,
                           cliff_slope_deg: float = 35.0) -> dict[str, np.ndarray]:
    """Compute all geomorphometric fields at one physical scale.

    Derivatives use central differences over ±r cells and only produce values
    when all cells in the derivative stencil are valid.  Curvature sign uses
    the standard convention of positive curvature on convex ridges (profile
    curvature positive where slope decreases along the slope) as documented
    in the returned arrays.
    """
    H = np.asarray(hf.data, dtype=np.float64)
    valid = np.isfinite(H)
    px = float(hf.pixel_size)
    r = int(radius_cells if radius_cells is not None else max(1, int(round(float(scale_m) / px))))
    r = max(1, min(r, max(1, min(H.shape) // 4)))
    h_span = 2 * r
    # stencil validity over the central difference segments
    stencil = np.ones_like(valid)
    for k in range(-r, r + 1):
        stencil &= _shift(valid.astype(np.float64), k, 0, fill=0.0) > 0.5
        stencil &= _shift(valid.astype(np.float64), 0, k, fill=0.0) > 0.5
    stencil &= valid
    dx = r * px
    Hxp = _shift(H, r, 0); Hxm = _shift(H, -r, 0)
    Hzp = _shift(H, 0, r); Hzm = _shift(H, 0, -r)
    with np.errstate(invalid="ignore", divide="ignore"):
        gx = (Hxp - Hxm) / (2.0 * dx)
        gz = (Hzp - Hzm) / (2.0 * dx)
        hxx = (Hxp - 2.0 * H + Hxm) / (dx * dx)
        hzz = (Hzp - 2.0 * H + Hzm) / (dx * dx)
        # mixed derivative using diagonal neighbours averaged over ±r
        hxzp = _shift(H, r, r); hxzm = _shift(H, -r, r)
        hzxp = _shift(H, r, -r); hzxm = _shift(H, -r, -r)
        hxz = (hxzp - hxzm - hzxp + hzxm) / (4.0 * dx * dx)
    for arr in (gx, gz, hxx, hzz, hxz):
        arr[~stencil] = np.nan
    p = np.sqrt(gx * gx + gz * gz)
    slope_rad = np.arctan(p)
    slope_deg = np.degrees(slope_rad)
    # aspect: compass bearing (clockwise from north) of downslope direction.
    # North is -z, east is +x: downslope east = -gx, north = +gz.
    aspect_deg = (np.degrees(np.arctan2(-gx, gz)) + 360.0) % 360.0
    aspect_deg[~stencil] = np.nan
    p2 = p * p
    with np.errstate(invalid="ignore", divide="ignore"):
        denom = np.maximum(p, 1e-12)
        profile = -(hxx * gx * gx + 2.0 * hxz * gx * gz + hzz * gz * gz) / (denom * (1.0 + p2) ** 1.5 + 1e-15)
        plan = -(hxx * gz * gz - 2.0 * hxz * gx * gz + hzz * gx * gx) / (denom * (1.0 + p2) ** 0.5 + 1e-15)
        mean_curv = -((1.0 + gz * gz) * hxx - 2.0 * gx * gz * hxz + (1.0 + gx * gx) * hzz) / (
            2.0 * (1.0 + p2) ** 1.5 + 1e-15)
        gaussian = (hxx * hzz - hxz * hxz) / ((1.0 + p2) ** 2 + 1e-15)
    # set non-stencil to nan; clamp tiny noise on flat planar fields to 0
    for arr in (profile, plan, mean_curv, gaussian):
        arr[~stencil] = np.nan
        flat = stencil & (p < 1e-9) & (np.abs(arr) < 1e-9)
        arr[flat] = 0.0
    # ---- window statistics (valid fraction required) ---------------------
    win_area = (2 * r + 1) ** 2
    cnt = _window_count(valid, r)
    Hf = np.where(valid, H, 0.0)
    ones = np.ones_like(H, dtype=np.float64)
    s1 = _window_sum(Hf, ones, r)
    s2 = _window_sum(Hf * Hf, ones, r)
    enough = valid & (cnt >= max(1, int(0.5 * win_area)))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_w = s1 / np.maximum(cnt, 1.0)
        var_w = np.maximum(s2 / np.maximum(cnt, 1.0) - mean_w * mean_w, 0.0)
    std_w = np.sqrt(var_w)
    tpi = _finite_or_nan(H - mean_w)
    tpi[~enough] = np.nan
    # detrended local roughness: subtract local plane trend from window variance
    offset_var = ((2 * r + 1) ** 2 - 1) / 12.0 * px * px
    residual_var = np.maximum(var_w - (gx * gx + gz * gz) * offset_var, 0.0)
    roughness = np.sqrt(residual_var)
    roughness[~enough] = np.nan
    # elevation variation = window range; surface normal variation = slope ptp
    elev_max = _window_edge_stats(Hf, valid, r, lambda w, axis: np.nanmax(np.where(w > 0, w, np.nan), axis=axis))
    # max over zero-invalid values is wrong because invalid are 0; use nan version
    vals_for_range = np.where(valid, H, np.nan)
    from numpy.lib.stride_tricks import sliding_window_view
    h_, w_ = H.shape
    if h_ > 2 * r and w_ > 2 * r:
        win = sliding_window_view(vals_for_range, (2 * r + 1, 2 * r + 1))
        with np.errstate(all="ignore"):
            rng_w = np.nanmax(win, axis=(-2, -1)) - np.nanmin(win, axis=(-2, -1))
            # gradient variation via window on slope
            slp_win = sliding_window_view(np.where(valid, slope_deg, np.nan), (2 * r + 1, 2 * r + 1))
            nvar = np.nanmax(slp_win, axis=(-2, -1)) - np.nanmin(slp_win, axis=(-2, -1))
            nstd = np.nanstd(slp_win, axis=(-2, -1))
        elev_var = np.full((h_, w_), np.nan); normal_var = np.full((h_, w_), np.nan)
        nvar_full = np.full((h_, w_), np.nan); nstd_full = np.full((h_, w_), np.nan)
        elev_var[r:h_ - r, r:w_ - r] = rng_w
        nvar_full[r:h_ - r, r:w_ - r] = nvar
        nstd_full[r:h_ - r, r:w_ - r] = nstd
        normal_variation = np.stack([nvar_full, nstd_full], axis=0)
    else:
        elev_var = np.full_like(H, np.nan, dtype=np.float64)
        normal_variation = np.full((2, h_, w_), np.nan)
    elev_var[~enough] = np.nan
    # ---- topographic openness (8 directions) -----------------------------
    directions = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
    pos_sum = np.zeros_like(H, dtype=np.float64)
    neg_sum = np.zeros_like(H, dtype=np.float64)
    counted = np.zeros_like(H, dtype=np.float64)
    for di, dj in directions:
        max_pos = np.full_like(H, -np.inf, dtype=np.float64)
        max_neg = np.full_like(H, -np.inf, dtype=np.float64)
        ok_dir = np.ones_like(valid)
        dist = math.hypot(di, dj)
        for k in range(1, r + 1):
            nb = _shift(H, di * k, dj * k)
            nb_valid = np.isfinite(nb)
            ok_dir &= nb_valid
            ang_pos = np.arctan2(nb - H, k * dist * px)
            ang_neg = np.arctan2(H - nb, k * dist * px)
            max_pos = np.where(nb_valid, np.maximum(max_pos, ang_pos), max_pos)
            max_neg = np.where(nb_valid, np.maximum(max_neg, ang_neg), max_neg)
        use = valid & ok_dir
        pos_sum += np.where(use, np.pi / 2.0 - max_pos, 0.0)
        neg_sum += np.where(use, np.pi / 2.0 - max_neg, 0.0)
        counted += use.astype(np.float64)
    pos_open = np.full_like(H, np.nan, dtype=np.float64)
    neg_open = np.full_like(H, np.nan, dtype=np.float64)
    m = counted > 0
    pos_open[m] = np.degrees(pos_sum[m] / counted[m])
    neg_open[m] = np.degrees(neg_sum[m] / counted[m])
    # ---- likelihoods from TPI / curvature --------------------------------
    rough_scale = np.maximum(std_w, max(px * 0.5, 1e-6))
    z_tpi = tpi / rough_scale
    z_tpi[~enough] = np.nan
    curv_scale = np.maximum(np.nanpercentile(np.abs(mean_curv), 80) if np.isfinite(mean_curv).any() and np.nanpercentile(np.abs(mean_curv), 80) > 0 else 1.0, 1e-9)
    z_curv = mean_curv / curv_scale
    ridge_likelihood = _sigmoid(2.2 * (z_tpi - 0.35) + 0.6 * z_curv)
    valley_likelihood = _sigmoid(2.2 * (-z_tpi - 0.35) - 0.6 * z_curv)
    ridge_likelihood[~enough] = np.nan
    valley_likelihood[~enough] = np.nan
    # peak likelihood: positive TPI and local maximum
    peak_likelihood = _sigmoid(2.4 * (z_tpi - 1.0))
    peak_likelihood[~enough] = np.nan
    # channel likelihood at this scale: valley-like + low curvature + depression
    channel_likelihood = _sigmoid(1.8 * (-z_tpi - 0.1) + 0.5 * (-z_curv))
    channel_likelihood[~enough] = np.nan
    out = {
        "slope_rad": slope_rad, "slope_deg": slope_deg, "aspect_deg": aspect_deg,
        "profile_curvature": profile, "plan_curvature": plan,
        "mean_curvature": mean_curv, "gaussian_curvature": gaussian,
        "roughness": roughness, "tpi": tpi,
        "positive_openness_deg": pos_open, "negative_openness_deg": neg_open,
        "ridge_likelihood": ridge_likelihood, "valley_likelihood": valley_likelihood,
        "peak_likelihood": peak_likelihood, "channel_likelihood": channel_likelihood,
        "local_elevation_variation": elev_var,
        "normal_variation_range_deg": normal_variation[0],
        "normal_variation_std_deg": normal_variation[1],
        "gradient_x": gx, "gradient_z": gz,
        "valid": enough,
        "effective_scale_m": float(r * px), "radius_cells": int(r),
        "resolution_limited": bool(r * px > float(scale_m) + 1e-9),
        "cliff_slope_threshold_deg": float(cliff_slope_deg),
    }
    return out


# ---------------------------------------------------------------------------
# D8 hydrology
# ---------------------------------------------------------------------------

_D8_CODES = [
    (1, 1, 0, "E"), (2, 1, 1, "SE"), (4, 0, 1, "S"), (8, -1, 1, "SW"),
    (16, -1, 0, "W"), (32, -1, -1, "NW"), (64, 0, -1, "N"), (128, 1, -1, "NE"),
]


def d8_flow_direction(hf: Heightfield, *, valid_mask: np.ndarray | None = None) -> np.ndarray:
    """D8 steepest-descent flow direction codes (0 = sink/edge)."""
    H = np.asarray(hf.data, dtype=np.float64)
    valid = np.isfinite(H) if valid_mask is None else (np.isfinite(H) & np.asarray(valid_mask, dtype=bool))
    h, w = H.shape
    best_drop = np.zeros((h, w), dtype=np.float64)
    direction = np.zeros((h, w), dtype=np.uint8)
    px = float(hf.pixel_size)
    for code, di, dj, _ in _D8_CODES:
        nb = _shift(H, di, dj)
        nb_valid = np.isfinite(nb)
        dist = math.hypot(di, dj) * px
        drop = (H - nb) / dist
        better = valid & nb_valid & (drop > best_drop) & (drop > 0.0)
        direction[better] = code
        best_drop[better] = drop[better]
    return direction


def _direction_offset(code: int) -> tuple[int, int]:
    for c, di, dj, _ in _D8_CODES:
        if c == int(code):
            return di, dj
    return 0, 0


def d8_flow_accumulation(direction: np.ndarray, valid_mask: np.ndarray,
                         *, pixel_size_m: float = 1.0) -> dict[str, np.ndarray]:
    """Flow accumulation (upslope contributing cells and area) for D8."""
    h, w = direction.shape
    idx = np.arange(h * w).reshape(h, w)
    receiver = np.full(h * w, -1, dtype=np.int64)
    senders: list[list[int]] = [[] for _ in range(h * w)]
    valid_flat = valid_mask.ravel().copy()
    for code, di, dj, _ in _D8_CODES:
        mask = (direction == code) & valid_mask
        jj, ii = np.nonzero(mask)
        rj = jj + dj; ri = ii + di
        ok = (rj >= 0) & (rj < h) & (ri >= 0) & (ri < w)
        # never route into nodata or outside grid
        ok_idx = np.flatnonzero(ok)
        src = jj[ok_idx] * w + ii[ok_idx]
        dst = rj[ok_idx] * w + ri[ok_idx]
        good = valid_flat[dst]
        src = src[good]; dst = dst[good]
        receiver[src] = dst
        for s, d in zip(src.tolist(), dst.tolist()):
            senders[d].append(s)
    n = h * w
    indeg = np.asarray([len(s) for s in senders], dtype=np.int64)
    acc_cells = np.where(valid_flat, 1.0, 0.0)
    # Kahn topological order from headwaters (no upstream senders)
    queue = [int(i) for i in np.flatnonzero(valid_flat & (indeg == 0))]
    order: list[int] = []
    qi = 0
    while qi < len(queue):
        u = queue[qi]; qi += 1
        order.append(u)
        v = int(receiver[u])
        if v >= 0:
            acc_cells[v] += acc_cells[u]
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    # cycles/flats excluded by strict descent; any remaining cells get self-acc
    if len(order) < int(valid_flat.sum()):
        remaining = np.flatnonzero(valid_flat & ~np.isin(np.arange(n), order))
        for u in remaining.tolist():
            acc_cells[u] += 0.0
            order.append(u)
    acc = acc_cells.reshape(h, w)
    area = acc * float(pixel_size_m) ** 2
    return {"accumulation_cells": acc, "accumulation_area_m2": area, "receiver": receiver.reshape(h, w),
            "topological_order": np.asarray(order, dtype=np.int64)}


def _watershed_labels(receiver: np.ndarray, valid_mask: np.ndarray, n_cells: int) -> tuple[np.ndarray, list[int]]:
    h, w = receiver.shape
    labels = np.zeros(h * w, dtype=np.int32)
    sinks: list[int] = []
    valid_flat = valid_mask.ravel()
    next_sink = 1
    recv = receiver.ravel()
    for i in range(h * w):
        if not valid_flat[i]:
            continue
        if recv[i] < 0 or recv[i] == i:
            labels[i] = next_sink
            sinks.append(i)
            next_sink += 1
    for i in range(h * w):
        if not valid_flat[i] or labels[i] > 0:
            continue
        path = []
        cur = i
        guard = 0
        while cur >= 0 and labels[cur] == 0 and guard < h * w + 5:
            path.append(int(cur))
            nxt = recv[cur]
            if nxt < 0 or nxt == cur:
                break
            cur = int(nxt)
            guard += 1
        lab = labels[cur] if cur >= 0 and labels[cur] > 0 else 0
        if lab == 0:
            lab = next_sink
            next_sink += 1
            if cur >= 0:
                labels[cur] = lab
        for p in reversed(path):
            labels[p] = lab
    return labels.reshape(h, w), sinks


def extract_hydrology(hf: Heightfield, *, channel_threshold_cells: float = 50.0,
                      sink_min_area_cells: float = 4.0,
                      water_mask: np.ndarray | None = None,
                      valley_likelihood: np.ndarray | None = None) -> dict[str, Any]:
    """D8 flow direction/accumulation, channel network, watersheds, sinks."""
    H = np.asarray(hf.data, dtype=np.float64)
    valid = np.isfinite(H)
    direction = d8_flow_direction(hf, valid_mask=valid)
    flow = d8_flow_accumulation(direction, valid, pixel_size_m=hf.pixel_size)
    acc = flow["accumulation_cells"]
    area = flow["accumulation_area_m2"]
    channel = valid & (acc >= float(channel_threshold_cells))
    if valley_likelihood is not None:
        vl = np.asarray(valley_likelihood, dtype=np.float64)
        # channels require high accumulation; valley evidence raises confidence
        channel_conf = np.clip(acc / max(float(channel_threshold_cells) * 4.0, 1e-9), 0.0, 1.0)
        with np.errstate(invalid="ignore"):
            channel_conf = np.where(np.isfinite(vl), channel_conf * (0.5 + 0.5 * vl), channel_conf)
    else:
        channel_conf = np.clip(acc / max(float(channel_threshold_cells) * 4.0, 1e-9), 0.0, 1.0)
    labels, sinks = _watershed_labels(flow["receiver"], valid, H.size)
    sink_rows = [divmod(s, hf.width) for s in sinks]
    # depressions / lakes candidates: sinks with contributing area above min
    lake_candidate = np.zeros_like(valid)
    for s in sinks:
        j, i = divmod(s, hf.width)
        if acc[j, i] >= float(sink_min_area_cells):
            lake_candidate[j, i] = True
    # lake surfaces: cells in watersheds of significant sinks below a local
    # spill proxy (sink elevation + small tolerance); contextual only.
    lake_mask = np.zeros_like(valid)
    if lake_candidate.any():
        water_levels: dict[int, float] = {}
        for s in sinks:
            j, i = divmod(s, hf.width)
            if lake_candidate[j, i]:
                water_levels[int(labels[j, i])] = float(H[j, i] + hf.pixel_size * 0.5)
        for lab, level in water_levels.items():
            lake_mask |= valid & (labels == lab) & (H <= level)
    if water_mask is not None:
        osm = np.asarray(water_mask, dtype=bool)
        lake_mask |= valid & osm if osm.shape == H.shape else lake_mask
    stream_order = np.zeros_like(H, dtype=np.float32)
    stream_order[channel] = np.log1p(acc[channel])
    return {
        "flow_direction": direction,
        "flow_direction_codes": {"E": 1, "SE": 2, "S": 4, "SW": 8, "W": 16, "NW": 32, "N": 64, "NE": 128},
        "accumulation_cells": acc, "accumulation_area_m2": area,
        "channel_mask": channel, "channel_confidence": channel_conf,
        "channel_threshold_cells": float(channel_threshold_cells),
        "channel_threshold_area_m2": float(channel_threshold_cells) * hf.pixel_size ** 2,
        "watershed_labels": labels,
        "sinks": [[int(j), int(i)] for j, i in sink_rows],
        "sink_count": int(len(sinks)),
        "lake_candidate_mask": lake_candidate, "lake_mask": lake_mask,
        "stream_strength": stream_order,
        "note": "D8 terrain drainage derived from the heightfield; OSM water is contextual, not measured 3D water geometry",
    }


# ---------------------------------------------------------------------------
# Feature mask extraction (multiscale + hydrological + geological masks)
# ---------------------------------------------------------------------------

def extract_geomorphology(hf: Heightfield, *, scales_m: Sequence[float] | None = None,
                          channel_threshold_cells: float = 50.0,
                          cliff_slope_deg: float = 35.0,
                          sea_level_m: float | None = None,
                          coastal_band_m: float = 50.0,
                          primary_scale_m: float | None = None,
                          osm_water_mask: np.ndarray | None = None,
                          extra_masks: dict[str, np.ndarray] | None = None) -> dict[str, Any]:
    """Extract multiscale geomorphometry, hydrology and feature masks.

    Returns arrays plus a JSON-serialisable summary and explicit provenance.
    Feature masks are boolean derived evidence and guide sampling/evaluation;
    they are not observed geometry and must not be used to fabricate terrain.
    """
    scales = tuple(float(s) for s in (scales_m if scales_m is not None else DEFAULT_SCALES_M))
    px = float(hf.pixel_size)
    H = np.asarray(hf.data, dtype=np.float64)
    valid = np.isfinite(H)
    # deduplicate computations by radius in cells
    scale_arrays: dict[float, dict[str, np.ndarray]] = {}
    scale_meta: dict[str, dict[str, Any]] = {}
    cache: dict[int, dict[str, np.ndarray]] = {}
    for s in scales:
        r = max(1, int(round(s / px)))
        if r not in cache:
            cache[r] = compute_scale_features(hf, s, radius_cells=r, cliff_slope_deg=cliff_slope_deg)
        arr = cache[r]
        scale_arrays[s] = arr
        scale_meta[str(s)] = {
            "requested_scale_m": float(s), "effective_scale_m": float(arr["effective_scale_m"]),
            "radius_cells": int(arr["radius_cells"]),
            "resolution_limited": bool(arr["resolution_limited"]),
        }
    if primary_scale_m is None:
        # choose the smallest available scale >= max(2*pixel, 25 m) when possible
        target = max(2.0 * px, 25.0)
        candidates = sorted(scales, key=lambda s: abs(max(s, px) - target))
        primary_scale_m = candidates[0] if candidates else scales[0]
    if float(primary_scale_m) not in scale_arrays:
        r = max(1, int(round(float(primary_scale_m) / px)))
        cache[r] = compute_scale_features(hf, float(primary_scale_m), radius_cells=r, cliff_slope_deg=cliff_slope_deg)
        scale_arrays[float(primary_scale_m)] = cache[r]
    prim = scale_arrays[float(primary_scale_m)]
    hydro = extract_hydrology(hf, channel_threshold_cells=channel_threshold_cells,
                              water_mask=osm_water_mask, valley_likelihood=prim["valley_likelihood"])
    # channel likelihood incorporates actual flow accumulation
    acc = hydro["accumulation_cells"]
    acc_norm = np.log1p(acc) / max(math.log1p(float(np.nanmax(acc)) if np.isfinite(acc).any() else 1.0), 1e-9)
    chan_like = np.clip(0.5 * np.nan_to_num(prim["channel_likelihood"], nan=0.0) + 0.5 * acc_norm, 0.0, 1.0)
    chan_like[~valid] = np.nan

    # ---- masks from the primary scale ------------------------------------
    slope = prim["slope_deg"]
    tpi = prim["tpi"]
    rough = prim["roughness"]
    mean_curv = prim["mean_curvature"]
    profile = prim["profile_curvature"]
    ridge_like = prim["ridge_likelihood"]
    valley_like = np.clip(0.5 * np.nan_to_num(prim["valley_likelihood"], nan=0.0) +
                          0.5 * np.nan_to_num(1.0 / (1.0 + np.exp(-2.0 * (acc_norm - 0.5)))), 0.0, 1.0)
    valley_like[~valid] = np.nan
    peak_like = prim["peak_likelihood"]
    # local maximum for peak detection
    from numpy.lib.stride_tricks import sliding_window_view
    r_prim = prim["radius_cells"]
    if H.shape[0] > 2 * r_prim and H.shape[1] > 2 * r_prim:
        win = sliding_window_view(np.where(valid, H, np.nan), (2 * r_prim + 1, 2 * r_prim + 1))
        with np.errstate(all="ignore"):
            local_max = np.full_like(H, np.nan)
            local_max[r_prim:H.shape[0] - r_prim, r_prim:H.shape[1] - r_prim] = np.nanmax(win, axis=(-2, -1))
            local_min = np.full_like(H, np.nan)
            local_min[r_prim:H.shape[0] - r_prim, r_prim:H.shape[1] - r_prim] = np.nanmin(win, axis=(-2, -1))
    else:
        local_max = H.copy(); local_min = H.copy()
    is_peak = valid & np.isfinite(local_max) & (H >= local_max - 1e-9) & (np.nan_to_num(peak_like, nan=0.0) > 0.5)
    # prominence: elevation above local window minimum
    prom = H - np.where(np.isfinite(local_min), local_min, H)
    peak_like = np.where(is_peak, np.clip(peak_like + np.clip(prom / max(px * 4.0, 1.0), 0.0, 0.4), 0.0, 1.0), peak_like)

    ridge_mask = valid & np.isfinite(ridge_like) & (ridge_like >= 0.62) & (np.nan_to_num(tpi, nan=0.0) > 0.0)
    valley_mask = valid & np.isfinite(valley_like) & (valley_like >= 0.62)
    peak_mask = is_peak
    cliff_mask = valid & np.isfinite(slope) & (slope >= float(cliff_slope_deg))
    relief_window = prim["local_elevation_variation"]
    escarpment_mask = cliff_mask & np.isfinite(relief_window) & (relief_window > max(2.0 * px, 5.0)) & (np.nan_to_num(mean_curv, nan=0.0) > 0.0)
    valley_blocks = valid & (
        (valley_mask & np.isfinite(slope) & (slope >= 10.0)) |
        (valley_mask & _high_curvature_mask(mean_curv, valid))
    )
    ravine_mask = valley_mask & np.isfinite(slope) & (slope >= 20.0) & np.isfinite(profile) & (np.abs(profile) > 0.02)
    channel_mask = hydro["channel_mask"] & valid & (np.nan_to_num(valley_like, nan=0.0) >= 0.35)
    erosion_channel_mask = channel_mask & np.isfinite(slope) & (slope >= 8.0)
    flat_plains = valid & np.isfinite(slope) & (slope <= 3.0) & (np.nan_to_num(relief_window, nan=0.0) <= max(2.0 * px, 3.0))
    depressions = valid & (
        (np.nan_to_num(tpi, nan=0.0) < 0.0) &
        ((np.nan_to_num(mean_curv, nan=0.0) < 0.0) | (hydro["accumulation_cells"] >= float(channel_threshold_cells)))
    ) & hydro["lake_mask"] | (valid & hydro["lake_candidate_mask"])
    rolling_hills = valid & np.isfinite(slope) & (slope > 3.0) & (slope < 20.0) & np.isfinite(relief_window) & (relief_window <= max(8.0 * px, 80.0))
    rough_norm = np.nan_to_num(rough, nan=0.0)
    rough_thresh = float(np.nanpercentile(rough_norm[valid], 75)) if valid.any() else 0.0
    rocky_terrain = valid & (rough_norm > max(rough_thresh, px * 0.02)) & np.isfinite(slope) & (slope >= 15.0)
    if sea_level_m is None:
        sea_level_m = float(np.nanpercentile(H[valid], 1)) if valid.any() else 0.0
    coastal_cliffs = cliff_mask & (H <= float(sea_level_m) + float(coastal_band_m))
    lakes = hydro["lake_mask"] | (osm_water_mask.astype(bool) if osm_water_mask is not None and np.asarray(osm_water_mask).shape == H.shape else np.zeros_like(valid))

    masks = {
        "mountain_peaks": peak_mask,
        "mountain_ridges": ridge_mask,
        "cliffs": cliff_mask,
        "escarpments": escarpment_mask,
        "valleys": valley_mask,
        "ravines": ravine_mask,
        "erosion_channels": erosion_channel_mask,
        "rolling_hills": rolling_hills,
        "flat_plains": flat_plains,
        "depressions": depressions,
        "rocky_terrain": rocky_terrain,
        "coastal_cliffs": coastal_cliffs,
        "water_channels": channel_mask,
        "lakes": lakes,
        "surface_water": water_context_mask(osm_water_mask, H.shape),
    }
    if extra_masks:
        for k, v in extra_masks.items():
            arr = np.asarray(v, dtype=bool)
            if arr.shape == H.shape:
                masks[str(k)] = arr
    masks = {k: (valid & v) for k, v in masks.items()}
    likelihoods = {
        "ridge_likelihood": ridge_like, "valley_likelihood": valley_like,
        "peak_likelihood": peak_like, "channel_likelihood": chan_like,
        "cliff_likelihood": np.clip(np.nan_to_num((slope - (cliff_slope_deg - 15.0)) / 15.0, nan=0.0), 0.0, 1.0),
    }
    for k in likelihoods:
        likelihoods[k][~valid] = np.nan
    # count summary
    def frac(mask):
        return float(mask.sum() / max(int(valid.sum()), 1))
    mask_counts = {k: {"cells": int(v.sum()), "valid_fraction": frac(v)} for k, v in masks.items()}
    scales_out = {k: dict(v) for k, v in scale_meta.items()}
    for k, s in scales_out.items():
        s["available_fields"] = [name for name in scale_arrays[float(k)] if name not in ("valid",)]
    return {
        "heightfield_bounds_utm": list(hf.bounds_utm), "epsg": hf.epsg,
        "pixel_size_m": px, "valid_fraction": float(valid.mean()),
        "scales_m": [float(s) for s in scales], "scale_metadata": scales_out,
        "scale_features": scale_arrays,
        "primary_scale_m": float(primary_scale_m),
        "primary_effective_scale_m": float(prim["effective_scale_m"]),
        "primary_features": prim,
        "hydrology": hydro,
        "masks": masks, "likelihoods": likelihoods,
        "mask_counts": mask_counts,
        "sea_level_m": float(sea_level_m), "coastal_band_m": float(coastal_band_m),
        "provenance": {
            "source": "derived from heightfield DEM; masks are not observed geometry",
            "mask_policy": "feature masks guide training sampling and evaluation only; never fabricate terrain geometry",
            "nodata": "derivatives/windows exclude nodata; cells adjacent to nodata become NaN unless sufficient valid support remains",
            "water_context": "OSM water vectors are contextual 2D supervision/validation only; no depths/levels invented",
            "stores_elevation": False,
        },
    }


def _high_curvature_mask(mean_curv: np.ndarray, valid: np.ndarray) -> np.ndarray:
    finite = valid & np.isfinite(mean_curv)
    if not finite.any():
        return np.zeros_like(valid)
    thr = float(np.nanpercentile(np.abs(mean_curv[finite]), 75))
    return finite & (np.abs(mean_curv) >= max(thr, 1e-12))


def water_context_mask(osm_water_mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    if osm_water_mask is None:
        return np.zeros(shape, dtype=bool)
    arr = np.asarray(osm_water_mask, dtype=bool)
    return arr if arr.shape == shape else np.zeros(shape, dtype=bool)


def geomorphology_summary(geo: dict[str, Any]) -> dict[str, Any]:
    """JSON-serialisable summary of extracted geomorphology."""
    return {
        "epsg": geo.get("epsg"), "pixel_size_m": geo.get("pixel_size_m"),
        "valid_fraction": geo.get("valid_fraction"),
        "scales_m": geo.get("scales_m"), "scale_metadata": geo.get("scale_metadata"),
        "primary_scale_m": geo.get("primary_scale_m"),
        "primary_effective_scale_m": geo.get("primary_effective_scale_m"),
        "mask_counts": geo.get("mask_counts"),
        "hydrology": {
            "channel_threshold_cells": geo["hydrology"]["channel_threshold_cells"],
            "channel_threshold_area_m2": geo["hydrology"]["channel_threshold_area_m2"],
            "channel_cells": int(geo["hydrology"]["channel_mask"].sum()),
            "watershed_count": int(len(np.unique(geo["hydrology"]["watershed_labels"])) - int((geo["hydrology"]["watershed_labels"] == 0).any())),
            "sink_count": geo["hydrology"]["sink_count"],
            "lake_cells": int(geo["hydrology"]["lake_mask"].sum()),
            "note": geo["hydrology"]["note"],
        },
        "provenance": geo.get("provenance"),
        "likelihood_statistics": {
            k: ({"finite_count": int(np.isfinite(v).sum()),
                 "mean": float(np.nanmean(v)) if np.isfinite(v).any() else None,
                 "p95": float(np.nanpercentile(v, 95)) if np.isfinite(v).any() else None})
            for k, v in geo["likelihoods"].items()
        },
    }


def feature_mask_summary(geo: dict[str, Any]) -> dict[str, Any]:
    return {"mask_counts": geo.get("mask_counts"), "provenance": geo.get("provenance")}
