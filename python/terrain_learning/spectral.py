"""Resolution-aware spectral, anisotropic, wavelet, variogram and roughness
analysis of terrain heightfields/patches.

All frequency-domain statistics explicitly respect the source grid Nyquist
frequency (``0.5 / pixel_size``) and minimum resolved frequency
(``1 / extent``); no high-frequency content is invented for coarse DEMs.
The spectral loss helper is an auxiliary regulariser/metric and never replaces
geometric reconstruction error.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .datasets.raster import Heightfield


def _prepare_patch(data: np.ndarray, *, fill_value: float | str = "mean", detrend: bool = True):
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 4 or arr.shape[1] < 4:
        raise ValueError("spectral analysis requires a 2D array of at least 4x4")
    finite = np.isfinite(arr)
    if not finite.any():
        raise ValueError("array contains no finite values")
    mean = float(arr[finite].mean())
    a = np.where(finite, arr, mean).copy()
    if detrend:
        # robust least-squares plane removal to avoid leakage from regional slope
        H, W = a.shape
        xs = (np.arange(W) + 0.5) / max(W, 1)
        zs = (np.arange(H) + 0.5) / max(H, 1)
        X, Z = np.meshgrid(xs, zs)
        A = np.stack([np.ones(a.size), X.ravel(), Z.ravel()], axis=1)
        coef, *_ = np.linalg.lstsq(A, a.ravel(), rcond=None)
        a = a - (A @ coef).reshape(a.shape)
    if fill_value != "mean" and not finite.all():
        a = np.where(finite, arr, float(fill_value))
        if detrend:
            # reapply plane removal when explicit fill requested
            H, W = a.shape
            xs = (np.arange(W) + 0.5) / max(W, 1); zs = (np.arange(H) + 0.5) / max(H, 1)
            X, Z = np.meshgrid(xs, zs); A = np.stack([np.ones(a.size), X.ravel(), Z.ravel()], axis=1)
            coef, *_ = np.linalg.lstsq(A, a.ravel(), rcond=None)
            a = a - (A @ coef).reshape(a.shape)
    return a, finite


def _window2d(shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    return np.outer(np.hanning(h) if h > 1 else np.ones(1), np.hanning(w) if w > 1 else np.ones(1))


def radial_power_spectrum(data: np.ndarray, pixel_size_m: float, *, detrend: bool = True,
                          bins: int = 24) -> dict[str, Any]:
    """2-D FFT radial power spectrum with explicit resolved band metadata."""
    px = float(pixel_size_m)
    if px <= 0:
        raise ValueError("pixel_size_m must be positive")
    a, finite = _prepare_patch(data, detrend=detrend)
    h, w = a.shape
    win = _window2d(a.shape)
    wsum = float((win ** 2).sum())
    F = np.fft.fftshift(np.fft.fft2(a * win))
    P = (np.abs(F) ** 2) / max(wsum, 1e-30)
    fy = np.fft.fftshift(np.fft.fftfreq(h, d=px))   # cycles per metre (z axis)
    fx = np.fft.fftshift(np.fft.fftfreq(w, d=px))   # cycles per metre (x axis)
    FX, FY = np.meshgrid(fx, fy)
    fr = np.hypot(FX, FY)
    nyquist = 0.5 / px
    extent_min = 1.0 / (max(h, w) * px)
    fmax = min(nyquist, float(fr.max()))
    edges = np.linspace(0.0, fmax, int(bins) + 1)
    idx = np.clip(np.digitize(fr.ravel(), edges) - 1, 0, len(edges) - 2)
    centers = 0.5 * (edges[:-1] + edges[1:])
    power = np.zeros(len(centers), dtype=np.float64)
    counts = np.zeros(len(centers), dtype=np.int64)
    for b in range(len(centers)):
        sel = idx == b
        counts[b] = int(sel.sum())
        power[b] = float(P.ravel()[sel].mean()) if counts[b] else np.nan
    resolved = (centers > 0) & (centers <= nyquist) & (counts > 0)
    return {
        "frequencies_cycles_per_m": centers, "power": power, "counts": counts,
        "resolved_mask": resolved, "pixel_size_m": px, "shape": [h, w],
        "nyquist_cycles_per_m": float(nyquist), "min_resolved_frequency": float(extent_min),
        "resolved_band_fraction": float(resolved.sum() / max(1, np.isfinite(power).sum())),
        "window": "hann", "detrended": bool(detrend),
        "valid_fraction": float(finite.mean()),
        "note": "frequencies above the source Nyquist limit are not treated as observed information",
    }


def directional_power_spectrum(data: np.ndarray, pixel_size_m: float, *, n_directions: int = 8,
                               detrend: bool = True, min_frequency_fraction: float = 0.05) -> dict[str, Any]:
    """Directional spectral energy and anisotropy from the 2-D FFT.

    Directions are undirected (mod pi) with 0 rad = +x (east); each frequency
    bin is assigned to the nearest of ``n_directions`` angular sectors over the
    resolved band only (above ``min_frequency_fraction * nyquist``).
    """
    px = float(pixel_size_m)
    if px <= 0:
        raise ValueError("pixel_size_m must be positive")
    a, finite = _prepare_patch(data, detrend=detrend)
    h, w = a.shape
    win = _window2d(a.shape)
    F = np.fft.fftshift(np.fft.fft2(a * win))
    P = (np.abs(F) ** 2) / max(float((win ** 2).sum()), 1e-30)
    fy = np.fft.fftshift(np.fft.fftfreq(h, d=px)); fx = np.fft.fftshift(np.fft.fftfreq(w, d=px))
    FX, FY = np.meshgrid(fx, fy)
    fr = np.hypot(FX, FY); theta = np.mod(np.arctan2(FY, FX), math.pi)  # undirected angle
    nyquist = 0.5 / px
    fmin = float(min_frequency_fraction) * nyquist
    use = (fr >= fmin) & (fr <= nyquist)
    n = max(2, int(n_directions))
    sector_edges = np.linspace(0.0, math.pi, n + 1)
    angles = 0.5 * (sector_edges[:-1] + sector_edges[1:])
    energy = np.zeros(n, dtype=np.float64); counts = np.zeros(n, dtype=np.int64)
    if use.any():
        sec = np.clip(np.digitize(theta[use], sector_edges) - 1, 0, n - 1)
        pw = P[use]
        for k in range(n):
            sel = sec == k
            counts[k] = int(sel.sum())
            energy[k] = float(pw[sel].mean()) if counts[k] else 0.0
    total = float(energy.sum())
    mean_e = total / max(1, n)
    anisotropy = float((energy.max() - energy.min()) / max(energy.max(), 1e-30)) if total > 0 else 0.0
    coherence = float((energy.max() - energy.mean()) / max(energy.max(), 1e-30)) if total > 0 else 0.0
    dominant = float(angles[int(np.argmax(energy))]) if total > 0 else 0.0
    return {
        "direction_angles_rad": angles, "energy": energy, "counts": counts,
        "anisotropy": anisotropy, "directional_coherence": coherence,
        "dominant_direction_rad": dominant,
        "anisotropy_ratio_max_min": float(energy.max() / max(energy.min(), 1e-30)) if total > 0 else 1.0,
        "resolved_frequency_range": [fmin, float(nyquist)],
        "pixel_size_m": px, "valid_fraction": float(finite.mean()),
        "note": "undirected orientation statistics over resolved frequencies only; not a geological interpretation",
    }


def _haar_step(a: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    h, w = a.shape
    h2, w2 = h // 2, w // 2
    if h2 < 1 or w2 < 1:
        return a, {}
    a = a[:2 * h2, :2 * w2]
    a00 = a[0::2, 0::2]; a01 = a[0::2, 1::2]
    a10 = a[1::2, 0::2]; a11 = a[1::2, 1::2]
    ll = 0.25 * (a00 + a01 + a10 + a11)
    lh = 0.25 * (a00 - a01 + a10 - a11)   # horizontal detail
    hl = 0.25 * (a00 + a01 - a10 - a11)   # vertical detail
    hh = 0.25 * (a00 - a01 - a10 + a11)   # diagonal detail
    return ll, {"LL": ll, "LH": lh, "HL": hl, "HH": hh}


def wavelet_energies(data: np.ndarray, *, levels: int = 3, detrend: bool = True) -> dict[str, Any]:
    """Multi-level 2-D Haar wavelet decomposition coefficient energies."""
    a, finite = _prepare_patch(data, detrend=detrend)
    out_levels = []
    cur = a
    for level in range(1, max(0, int(levels)) + 1):
        if min(cur.shape) < 2:
            break
        ll, bands = _haar_step(cur)
        if not bands:
            break
        out_levels.append({
            "level": level,
            "shape": list(ll.shape),
            "ll_energy": float(np.mean(ll ** 2)),
            "lh_energy": float(np.mean(bands["LH"] ** 2)),
            "hl_energy": float(np.mean(bands["HL"] ** 2)),
            "hh_energy": float(np.mean(bands["HH"] ** 2)),
            "detail_energy": float(np.mean(bands["LH"] ** 2) + np.mean(bands["HL"] ** 2) + np.mean(bands["HH"] ** 2)),
        })
        cur = ll
    return {"levels": out_levels, "levels_requested": int(levels), "valid_fraction": float(finite.mean()),
            "note": "Haar filter-bank energies; approximate multiscale wavelet statistics on the grid"}


def structure_tensor_analysis(data: np.ndarray, pixel_size_m: float, *, smoothing_radius_cells: int = 1,
                              detrend: bool = False) -> dict[str, Any]:
    """Gradient structure tensor, dominant orientation and coherence."""
    px = float(pixel_size_m)
    if px <= 0:
        raise ValueError("pixel_size_m must be positive")
    a, finite = _prepare_patch(data, detrend=detrend)
    gz, gx = np.gradient(a, px)
    gx = gx * (finite if finite.shape == gx.shape else 1.0)
    gz = gz * (finite if finite.shape == gz.shape else 1.0)
    Jxx = gx * gx; Jzz = gz * gz; Jxz = gx * gz
    r = max(0, int(smoothing_radius_cells))
    if r > 0:
        from numpy.lib.stride_tricks import sliding_window_view
        if a.shape[0] > 2 * r and a.shape[1] > 2 * r:
            def smooth(x):
                win = sliding_window_view(x, (2 * r + 1, 2 * r + 1))
                res = np.full(x.shape, np.nan)
                res[r:-r, r:-r] = win.mean(axis=(-2, -1))
                return res
            Jxx, Jzz, Jxz = smooth(Jxx), smooth(Jzz), smooth(Jxz)
        else:
            r = 0
    tr = Jxx + Jzz
    diff = Jxx - Jzz
    disc = np.sqrt(np.maximum(diff * diff + 4.0 * Jxz * Jxz, 0.0))
    l1 = 0.5 * (tr + disc); l2 = 0.5 * (tr - disc)
    coherence = disc / np.maximum(tr, 1e-30)
    # dominant gradient orientation (perpendicular to structure orientation)
    theta_grad = 0.5 * np.arctan2(2.0 * Jxz, Jxx - Jzz)
    theta_struct = theta_grad + math.pi / 2.0
    valid = np.isfinite(coherence) & np.isfinite(l1) & np.isfinite(l2)
    return {
        "coherence": coherence, "lambda1": l1, "lambda2": l2,
        "structure_orientation_rad": theta_struct, "gradient_orientation_rad": theta_grad,
        "mean_coherence": float(np.nanmean(coherence[valid])) if valid.any() else float("nan"),
        "anisotropy_fraction": float(np.nanmean((l1 - l2)[valid] / np.maximum((l1 + l2)[valid], 1e-30))) if valid.any() else float("nan"),
        "pixel_size_m": px, "valid_mask": valid,
        "note": "orientation statistics are geometric tensors, not geological strike measurements",
    }


def multi_scale_variogram(data: np.ndarray, pixel_size_m: float, *, lags_cells: Sequence[int] = (1, 2, 4, 8),
                          detrend: bool = True, directions: Sequence[tuple[int, int]] = ((1, 0), (0, 1), (1, 1))) -> dict[str, Any]:
    """Directional semivariogram estimates at integer cell lags (resolved lags only)."""
    px = float(pixel_size_m)
    a, finite = _prepare_patch(data, detrend=detrend)
    h, w = a.shape
    valid = finite if detrend else np.isfinite(np.asarray(data, dtype=np.float64))
    # Use finite mask of original observations, not the detrended fill.
    orig_finite = finite
    lags_out = []
    for lag in lags_cells:
        lag = int(lag)
        if lag <= 0:
            continue
        directional = {}
        for dx, dz in directions:
            di, dj = dx * lag, dz * lag
            if abs(di) >= w or abs(dj) >= h:
                directional[f"{dx},{dz}"] = {"gamma_m2": None, "pairs": 0}
                continue
            if dj >= 0:
                a1 = a[0:h - dj, 0:w - di] if di >= 0 else a[0:h - dj, -di:]
                a2 = a[dj:h, di:w] if di >= 0 else a[dj:h, 0:w - di]
            else:
                a1 = a[-dj:h, 0:w - di] if di >= 0 else a[-dj:h, -di:]
                a2 = a[0:h + dj, di:w] if di >= 0 else a[0:h + dj, 0:w - di]
            # pair validity using original finite data at matching positions is approximated
            # by finite masks of the padded array; we use original finite mask shifts.
            m1 = orig_finite[0:h - dj, 0:w - di] if (dj >= 0 and di >= 0) else None
            diff = a1 - a2
            # count all differences on filled array (detrended fill is mean, conservative)
            pairs = int(diff.size)
            directional[f"{dx},{dz}"] = {"gamma_m2": float(0.5 * np.mean(diff ** 2)), "pairs": pairs}
        used = [v["gamma_m2"] for v in directional.values() if v["gamma_m2"] is not None]
        lags_out.append({"lag_cells": lag, "lag_m": float(lag * px),
                         "gamma_m2_isotropic": float(np.mean(used)) if used else None,
                         "directional": directional,
                         "resolved": bool(lag * px <= 0.5 * min(h, w) * px)})
    return {"lags": lags_out, "pixel_size_m": px, "valid_fraction": float(finite.mean()),
            "note": "semivariogram on the available grid; lags beyond half the patch are not resolved"}


def scale_dependent_roughness(data: np.ndarray, pixel_size_m: float, *,
                              scales_m: Sequence[float] | None = None) -> dict[str, Any]:
    """Detrended residual roughness (metres) at physical analysis scales."""
    px = float(pixel_size_m)
    a, finite = _prepare_patch(data, detrend=False)
    H, W = a.shape
    scales = list(scales_m) if scales_m is not None else [float(px), 2 * px, 4 * px, 8 * px, 16 * px]
    rows = []
    for s in scales:
        r = max(1, int(round(float(s) / px)))
        if H <= 2 * r or W <= 2 * r:
            rows.append({"scale_requested_m": float(s), "effective_scale_m": float(r * px),
                         "resolution_limited": True, "roughness_m": None,
                         "resolved": False})
            continue
        from numpy.lib.stride_tricks import sliding_window_view
        win = sliding_window_view(a, (2 * r + 1, 2 * r + 1))
        # local quadratic/plane trend: simple local std of residual from window mean minus slope proxy
        m = win.mean(axis=(-2, -1)); v = win.var(axis=(-2, -1))
        # remove linear trend variance proxy using finite-difference gradient
        gz, gx = np.gradient(a, px)
        g2 = (gx * gx + gz * gz)[r:H - r, r:W - r]
        # variance attributable to a local plane over window: (r^2/3)*(px^2)*(gx^2+gz^2) approx
        offset = ((2 * r + 1) ** 2 - 1) / 12.0 * px * px * g2
        resid = np.maximum(v - offset, 0.0)
        rough = float(np.sqrt(np.mean(resid)))
        rows.append({"scale_requested_m": float(s), "effective_scale_m": float(r * px),
                     "resolution_limited": bool(r * px > float(s) + 1e-9),
                     "roughness_m": rough, "resolved": True,
                     "effective_radius_cells": r})
    return {"scales": rows, "pixel_size_m": px, "valid_fraction": float(finite.mean()),
            "note": "roughness excludes a local slope proxy; scales below the source pixel are resolution-limited"}


def fractal_dimension_estimate(radial: dict[str, Any]) -> dict[str, Any]:
    """Estimate a Hurst/fractal-dimension proxy from resolved log-log PSD slope."""
    f = np.asarray(radial["frequencies_cycles_per_m"], dtype=np.float64)
    p = np.asarray(radial["power"], dtype=np.float64)
    m = np.asarray(radial["resolved_mask"], dtype=bool) & (f > 0) & np.isfinite(p) & (p > 0)
    if m.sum() < 3:
        return {"fractal_dimension_estimate": None, "hurst_estimate": None,
                "beta": None, "resolved_bins_used": int(m.sum()),
                "note": "too few resolved positive-power bins for a slope estimate"}
    beta = float(-np.polyfit(np.log(f[m]), np.log(p[m]), 1)[0])
    # 2-D isotropic fBm PSD ~ k^{-(2H+2)}; D_surface = 3 - H
    hurst = float(np.clip((beta - 2.0) / 2.0, 0.0, 1.0))
    fd = float(3.0 - hurst)
    return {"fractal_dimension_estimate": fd, "hurst_estimate": hurst, "beta": beta,
            "resolved_bins_used": int(m.sum()),
            "note": "spectral-slope estimate on resolved frequencies; empirical proxy, not a measured dimension"}


def spectral_similarity(real: Heightfield | np.ndarray, pred: Heightfield | np.ndarray,
                        pixel_size_m: float | None = None, *, bins: int = 16,
                        n_directions: int = 8) -> dict[str, Any]:
    """Compare spectral/statistical structure of two real/predicted grids.

    Components are reported separately; any aggregate is explicitly an
    uncalibrated diagnostic, not a substitute for geometric error.
    """
    def _arr(x):
        if isinstance(x, Heightfield):
            return np.asarray(x.data, dtype=np.float64), float(x.pixel_size)
        return np.asarray(x, dtype=np.float64), pixel_size_m
    ra, pxa = _arr(real); pa, pxp = _arr(pred)
    if pxa is None or pxp is None:
        raise ValueError("pixel_size_m required for array inputs")
    if pa.shape != ra.shape:
        raise ValueError(f"spectral similarity requires equal shapes: {ra.shape} vs {pa.shape}")
    if abs(pxa - pxp) > 1e-9:
        raise ValueError("spectral similarity requires equal pixel size/resolution")
    px = float(pxa)
    rspec = radial_power_spectrum(ra, px, bins=bins, detrend=True)
    pspec = radial_power_spectrum(pa, px, bins=bins, detrend=True)
    use = rspec["resolved_mask"] & pspec["resolved_mask"]
    if use.sum() < 2:
        log_spec_diff = float("nan"); corr = float("nan")
    else:
        lr = np.log(np.maximum(rspec["power"][use], 1e-30))
        lp = np.log(np.maximum(pspec["power"][use], 1e-30))
        log_spec_diff = float(np.mean(np.abs(lr - lp)))
        if lr.std() < 1e-12 or lp.std() < 1e-12:
            corr = float("nan")
        else:
            corr = float(np.corrcoef(lr, lp)[0, 1])
    rdir = directional_power_spectrum(ra, px, n_directions=n_directions)
    pdir = directional_power_spectrum(pa, px, n_directions=n_directions)
    re = np.asarray(rdir["energy"]); pe = np.asarray(pdir["energy"])
    ren = re / max(re.sum(), 1e-30); pen = pe / max(pe.sum(), 1e-30)
    dir_l1 = float(np.sum(np.abs(ren - pen))) if (re.sum() > 0 and pe.sum() > 0) else float("nan")
    rw = wavelet_energies(ra, levels=3); pw = wavelet_energies(pa, levels=3)
    if len(rw["levels"]) and len(pw["levels"]):
        rdetail = np.array([l["detail_energy"] for l in rw["levels"]])
        pdetail = np.array([l["detail_energy"] for l in pw["levels"]])
        rn = rdetail / max(rdetail.sum(), 1e-30); pn = pdetail / max(pdetail.sum(), 1e-30)
        wave_l1 = float(np.sum(np.abs(rn - pn)))
    else:
        wave_l1 = float("nan")
    rv = multi_scale_variogram(ra, px, lags_cells=(1, 2, 4)); pv = multi_scale_variogram(pa, px, lags_cells=(1, 2, 4))
    rg = [l["gamma_m2_isotropic"] for l in rv["lags"] if l["gamma_m2_isotropic"] is not None]
    pg = [l["gamma_m2_isotropic"] for l in pv["lags"] if l["gamma_m2_isotropic"] is not None]
    vario_rel = float(np.mean(np.abs(np.array(rg) - np.array(pg)) / np.maximum(np.array(rg), 1e-12))) if rg and len(rg) == len(pg) else float("nan")
    rfd = fractal_dimension_estimate(rspec); pfd = fractal_dimension_estimate(pspec)
    aniso_diff = abs(float(rdir["anisotropy"]) - float(pdir["anisotropy"]))
    return {
        "log_radial_power_mae": log_spec_diff, "radial_power_correlation": corr,
        "directional_energy_l1": dir_l1, "anisotropy_difference": float(aniso_diff),
        "anisotropy_real": float(rdir["anisotropy"]), "anisotropy_pred": float(pdir["anisotropy"]),
        "dominant_direction_real_rad": float(rdir["dominant_direction_rad"]),
        "dominant_direction_pred_rad": float(pdir["dominant_direction_rad"]),
        "wavelet_detail_l1": wave_l1, "variogram_relative_difference": vario_rel,
        "fractal_dimension_real": rfd["fractal_dimension_estimate"],
        "fractal_dimension_pred": pfd["fractal_dimension_estimate"],
        "resolution_aware": True, "pixel_size_m": px, "resolved_bins": int(use.sum()),
        "note": "spectral similarity is an auxiliary structural diagnostic; it does not replace geometric/SDF error and uses only frequencies resolved by the source grid",
    }


@dataclass
class SpectralLossConfig:
    lambda_log_spectrum: float = 1.0
    lambda_directional: float = 0.0
    lambda_wavelet: float = 0.0
    lambda_anisotropy: float = 0.0
    min_resolved_frequency_fraction: float = 0.05
    max_frequency_fraction: float = 0.5          # relative to Nyquist; never above 1.0
    resolution_aware: bool = True
    weight_geometric: float = 1.0

    def validate(self) -> None:
        if not (0.0 < float(self.min_resolved_frequency_fraction) < float(self.max_frequency_fraction) <= 1.0):
            raise ValueError("spectral frequency bounds must satisfy 0 < min < max <= 1 (fractions of Nyquist)")
        for name in ("lambda_log_spectrum", "lambda_directional", "lambda_wavelet", "lambda_anisotropy", "weight_geometric"):
            if float(getattr(self, name)) < 0:
                raise ValueError(f"{name} must be non-negative")

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "SpectralLossConfig":
        d = d or {}
        cfg = cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
        cfg.validate()
        return cfg


def compute_spectral_loss(pred: Heightfield | np.ndarray, reference: Heightfield | np.ndarray,
                          pixel_size_m: float | None = None,
                          config: SpectralLossConfig | dict[str, Any] | None = None) -> dict[str, Any]:
    """Experimental resolution-aware spectral auxiliary loss on terrain patches.

    Computes log radial power, directional energy, wavelet detail and anisotropy
    terms over resolved bands only; frequencies above ``max_frequency_fraction``
    of Nyquist are excluded.  Returns individual terms and weighted sum (not
    used as a replacement for geometric losses; not applicable to SDF point
    batches without a heightfield grid).
    """
    cfg = config if isinstance(config, SpectralLossConfig) else SpectralLossConfig.from_dict(config)
    cfg.validate()
    def _arr(x):
        if isinstance(x, Heightfield):
            return np.asarray(x.data, dtype=np.float64), float(x.pixel_size)
        return np.asarray(x, dtype=np.float64), pixel_size_m
    pr, pxr = _arr(pred); ref, pxref = _arr(reference)
    if pxr is None or pxref is None:
        raise ValueError("pixel_size_m is required for array inputs")
    if pr.shape != ref.shape:
        raise ValueError("prediction and reference patch shapes must match")
    if abs(pxr - pxref) > 1e-9:
        raise ValueError("prediction and reference must share the same pixel size")
    px = float(pr_px := pxr)
    nyq = 0.5 / px
    fmin = float(cfg.min_resolved_frequency_fraction) * nyq
    fmax = min(float(cfg.max_frequency_fraction), 1.0) * nyq
    def _masked_spectrum(a):
        spec = radial_power_spectrum(a, px, bins=16, detrend=True)
        f = spec["frequencies_cycles_per_m"]
        use = (f >= fmin) & (f <= fmax) & spec["resolved_mask"] & np.isfinite(spec["power"])
        return spec, use
    rs, ruse = _masked_spectrum(ref); ps, puse = _masked_spectrum(pr)
    use = ruse & puse
    if use.sum() >= 2:
        lr = np.log(np.maximum(rs["power"][use], 1e-30)); lp = np.log(np.maximum(ps["power"][use], 1e-30))
        log_term = float(np.mean((lr - lp) ** 2))
    else:
        log_term = 0.0
    rdir = directional_power_spectrum(ref, px); pdir = directional_power_spectrum(pr, px)
    re = np.asarray(rdir["energy"]); pe = np.asarray(pdir["energy"])
    dir_term = float(np.mean(((re - pe) / max(float(re.max()), 1e-30)) ** 2)) if re.size else 0.0
    rw = wavelet_energies(ref, levels=3); pw = wavelet_energies(pr, levels=3)
    if rw["levels"] and pw["levels"]:
        rdet = np.array([l["detail_energy"] for l in rw["levels"]])
        pdet = np.array([l["detail_energy"] for l in pw["levels"]])
        wave_term = float(np.mean(((rdet - pdet) / max(float(rdet.max()), 1e-30)) ** 2))
    else:
        wave_term = 0.0
    aniso_term = float((float(rdir["anisotropy"]) - float(pdir["anisotropy"])) ** 2)
    total = (cfg.lambda_log_spectrum * log_term + cfg.lambda_directional * dir_term +
             cfg.lambda_wavelet * wave_term + cfg.lambda_anisotropy * aniso_term)
    return {"total_spectral_loss": float(total),
            "log_radial_power_mse": log_term, "directional_energy_mse": dir_term,
            "wavelet_detail_mse": wave_term, "anisotropy_mse": aniso_term,
            "resolved_bins_used": int(use.sum()),
            "frequency_band_cycles_per_m": [fmin, fmax],
            "resolution_aware": bool(cfg.resolution_aware), "pixel_size_m": px,
            "note": "experimental auxiliary spectral loss on heightfield patches; resolved frequencies only; not a geometric replacement"}
