"""Offscreen software renderer for synchronized geometric comparison.

All views share one camera definition and one ray-casting routine over a
height grid sampled on a common (x, z) domain grid, so the reference and any
learned model are compared from exactly the same viewpoint.  Rendering is
provided by NumPy + Pillow (no GPU or window required); the optional PyQt6
shell displays the generated images.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from ..training.metrics import eval_model, extract_surface_height


@dataclass
class Camera:
    eye: list[float]
    target: list[float]
    fov_deg: float = 50.0
    width: int = 560
    height: int = 380
    up: list[float] = field(default_factory=lambda: [0.0, 1.0, 0.0])

    def to_dict(self) -> dict[str, Any]:
        return {"eye": list(self.eye), "target": list(self.target), "fov_deg": self.fov_deg,
                "width": self.width, "height": self.height, "up": list(self.up)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Camera":
        return cls(eye=list(d["eye"]), target=list(d["target"]), fov_deg=float(d.get("fov_deg", 50.0)),
                   width=int(d.get("width", 560)), height=int(d.get("height", 380)),
                   up=list(d.get("up", [0.0, 1.0, 0.0])))

    @classmethod
    def default_for_domain(cls, dmin, dmax, **kw) -> "Camera":
        center = 0.5 * (np.asarray(dmin, dtype=np.float64) + np.asarray(dmax, dtype=np.float64))
        size = np.asarray(dmax, dtype=np.float64) - np.asarray(dmin, dtype=np.float64)
        L = float(max(size[0], size[2]))
        h = float(size[1])
        eye = [float(center[0] - 0.62 * L), float(center[1] + 0.55 * L + 0.25 * h), float(center[2] - 0.78 * L)]
        target = [float(center[0]), float(center[1] - 0.08 * h), float(center[2])]
        cam = cls(eye=eye, target=target, fov_deg=float(kw.get("fov_deg", 42.0)),
                  width=int(kw.get("width", 560)), height=int(kw.get("height", 380)))
        return cam


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else np.array([0.0, 1.0, 0.0])


def camera_rays(cam: Camera) -> tuple[np.ndarray, np.ndarray]:
    """Returns (origins (P,3), directions (P,3)) for all pixels (row-major)."""
    eye = np.asarray(cam.eye, dtype=np.float64)
    target = np.asarray(cam.target, dtype=np.float64)
    up = np.asarray(cam.up, dtype=np.float64)
    forward = _normalize(target - eye)
    right = _normalize(np.cross(forward, up))
    true_up = np.cross(right, forward)
    aspect = cam.width / cam.height
    tan_half = math.tan(math.radians(cam.fov_deg) * 0.5)
    xs = (np.arange(cam.width) + 0.5) / cam.width * 2.0 - 1.0
    ys = 1.0 - (np.arange(cam.height) + 0.5) / cam.height * 2.0
    gx, gy = np.meshgrid(xs, ys)
    dirs = (forward[None, None, :] + gx[..., None] * (aspect * tan_half) * right[None, None, :]
            + gy[..., None] * tan_half * true_up[None, None, :])
    dirs = dirs.reshape(-1, 3)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    origins = np.broadcast_to(eye, dirs.shape).copy()
    return origins, dirs


def render_height_grid(heights: np.ndarray, xs: np.ndarray, zs: np.ndarray, cam: Camera,
                       *, sun_dir=(0.45, 0.8, 0.35), base_color=(156, 132, 104),
                       colormap: str | None = None, value_range: tuple[float, float] | None = None,
                       cell_colors: np.ndarray | None = None,
                       background=(24, 30, 44)) -> np.ndarray:
    """Ray-cast a height grid h(row=z, col=x) from ``cam``.

    Heights with NaN are treated as missing (shows background).  Returns an
    RGB uint8 image of shape (cam.height, cam.width, 3).
    """
    H = np.asarray(heights, dtype=np.float64)
    xs = np.asarray(xs, dtype=np.float64)
    zs = np.asarray(zs, dtype=np.float64)
    ny, nx = H.shape
    x0, x1 = float(xs[0]), float(xs[-1])
    z0, z1 = float(zs[0]), float(zs[-1])
    dx = (x1 - x0) / max(nx - 1, 1)
    dz = (z1 - z0) / max(ny - 1, 1)
    finite = np.isfinite(H)
    hmin = float(np.nanmin(H)) if finite.any() else 0.0
    hmax = float(np.nanmax(H)) if finite.any() else 1.0

    def sample_h(x: np.ndarray, z: np.ndarray) -> np.ndarray:
        u = (x - x0) / dx
        v = (z - z0) / dz
        inside = (u >= 0) & (u <= nx - 1) & (v >= 0) & (v <= ny - 1)
        u = np.clip(u, 0, nx - 1.001)
        v = np.clip(v, 0, ny - 1.001)
        i0 = np.floor(u).astype(np.int64)
        j0 = np.floor(v).astype(np.int64)
        i1 = np.minimum(i0 + 1, nx - 1)
        j1 = np.minimum(j0 + 1, ny - 1)
        fx = u - i0
        fz = v - j0
        h00 = H[j0, i0]; h10 = H[j0, i1]; h01 = H[j1, i0]; h11 = H[j1, i1]
        h = (1 - fx) * (1 - fz) * h00 + fx * (1 - fz) * h10 + (1 - fx) * fz * h01 + fx * fz * h11
        return np.where(inside & np.isfinite(h), h, np.nan)

    origins, dirs = camera_rays(cam)
    P = origins.shape[0]
    img = np.zeros((P, 3), dtype=np.float64)
    bg = np.asarray(background, dtype=np.float64) / 255.0
    img[:] = bg
    # ray vs domain box [x0,x1]x[hmin-0.1R, hmax+0.1R]x[z0,z1]
    relief = max(hmax - hmin, 1.0)
    bmin = np.array([x0, hmin - 0.05 * relief, z0])
    bmax = np.array([x1, hmax + 0.15 * relief, z1])
    t0 = np.zeros(P); t1 = np.full(P, 1e9)
    for a in range(3):
        o = origins[:, a]; d = dirs[:, a]
        da = np.where(np.abs(d) < 1e-12, 1e-12, d)
        ta = (bmin[a] - o) / da; tb = (bmax[a] - o) / da
        lo = np.minimum(ta, tb); hi = np.maximum(ta, tb)
        t0 = np.maximum(t0, lo); t1 = np.minimum(t1, hi)
    valid = t1 > t0
    steps = 220
    step_len = (t1 - t0) / steps
    # march: f(t) = y - h(x,z); start above the surface (enter box through top/side)
    hit_t = np.full(P, np.nan)
    prev_t = t0.copy()
    prev_f = np.full(P, np.nan)
    active = valid.copy()
    for s in range(steps + 1):
        tt = t0 + step_len * s
        p = origins + dirs * tt[:, None]
        h = sample_h(p[:, 0], p[:, 2])
        f = p[:, 1] - h
        if s == 0:
            prev_f = f
            prev_t = tt
            continue
        crossed = active & np.isfinite(f) & np.isfinite(prev_f) & (prev_f > 0) & (f <= 0)
        if crossed.any():
            lo = prev_t[crossed].copy(); hi = tt[crossed].copy()
            idx_c = np.flatnonzero(crossed)
            for _ in range(14):
                mid = 0.5 * (lo + hi)
                pm = origins[idx_c] + dirs[idx_c] * mid[:, None]
                hm = sample_h(pm[:, 0], pm[:, 2])
                fm = pm[:, 1] - hm
                neg = fm <= 0
                hi = np.where(neg, mid, hi)
                lo = np.where(neg, lo, mid)
            hit_t[idx_c] = 0.5 * (lo + hi)
            active[idx_c] = False
        prev_f = f
        prev_t = tt
        if not active.any():
            break
    hit = np.isfinite(hit_t)
    if hit.any():
        p = origins[hit] + dirs[hit] * hit_t[hit, None]
        eps = max(dx, dz) * 0.5
        hx = (sample_h(p[:, 0] + eps, p[:, 2]) - sample_h(p[:, 0] - eps, p[:, 2])) / (2 * eps)
        hz = (sample_h(p[:, 0], p[:, 2] + eps) - sample_h(p[:, 0], p[:, 2] - eps)) / (2 * eps)
        nrm = np.stack([-hx, np.ones_like(hx), -hz], axis=1)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        sun = _normalize(np.asarray(sun_dir, dtype=np.float64))
        lambert = np.clip(nrm @ sun, 0.0, 1.0)
        shade = 0.30 + 0.70 * lambert
        if colormap is not None:
            lo, hi = value_range if value_range is not None else (hmin, hmax)
            val = sample_h(p[:, 0], p[:, 2])
            base = _colormap(colormap, (val - lo) / max(hi - lo, 1e-9))
        elif cell_colors is not None:
            cc = np.asarray(cell_colors, dtype=np.float64)
            u = np.clip(np.round((p[:, 0] - x0) / max(dx, 1e-9)).astype(int), 0, nx - 1)
            v = np.clip(np.round((p[:, 2] - z0) / max(dz, 1e-9)).astype(int), 0, ny - 1)
            base = cc[v, u] / 255.0
        else:
            base = np.tile(np.asarray(base_color, dtype=np.float64) / 255.0, (p.shape[0], 1))
        img[hit] = np.clip(base * shade[:, None], 0.0, 1.0)
    img = np.nan_to_num(img, nan=0.0, posinf=1.0, neginf=0.0)
    return (np.clip(img.reshape(cam.height, cam.width, 3), 0.0, 1.0) * 255.0).astype(np.uint8)


def _colormap(name: str, t: np.ndarray) -> np.ndarray:
    t = np.clip(np.asarray(t, dtype=np.float64), 0.0, 1.0)
    if name == "viridis":
        stops = np.array([[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]], dtype=np.float64)
    elif name == "inferno":
        stops = np.array([[0, 0, 4], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]], dtype=np.float64)
    elif name == "terrain":
        stops = np.array([[40, 90, 50], [110, 140, 70], [190, 170, 110], [150, 120, 95], [240, 240, 245]], dtype=np.float64)
    else:  # blue-red error map
        stops = np.array([[20, 30, 90], [40, 140, 200], [250, 240, 160], [240, 120, 40], [170, 20, 20]], dtype=np.float64)
    pos = t * (len(stops) - 1)
    i = np.floor(pos).astype(np.int64)
    i = np.clip(i, 0, len(stops) - 2)
    f = (pos - i)[..., None]
    return (stops[i] * (1 - f) + stops[i + 1] * f) / 255.0


def sample_height_grid(eval_fn: Callable[[np.ndarray], np.ndarray], dmin, dmax, nx: int = 110, nz: int = 110,
                       y_min: float | None = None, y_max: float | None = None, iters: int = 22) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample the topmost surface height of a field on an (nz, nx) grid."""
    dmin = np.asarray(dmin, dtype=np.float64)
    dmax = np.asarray(dmax, dtype=np.float64)
    xs = np.linspace(dmin[0], dmax[0], nx)
    zs = np.linspace(dmin[2], dmax[2], nz)
    gx, gz = np.meshgrid(xs, zs)
    h = extract_surface_height(eval_fn, gx.ravel(), gz.ravel(),
                               float(dmin[1] if y_min is None else y_min),
                               float(dmax[1] if y_max is None else y_max),
                               levels=96, iters=iters).reshape(nz, nx)
    return h, xs, zs


def heightfield_grid(hf, dmin, dmax, nx: int = 110, nz: int = 110) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dmin = np.asarray(dmin, dtype=np.float64)
    dmax = np.asarray(dmax, dtype=np.float64)
    xs = np.linspace(dmin[0], dmax[0], nx)
    zs = np.linspace(dmin[2], dmax[2], nz)
    gx, gz = np.meshgrid(xs, zs)
    return hf.sample(gx, gz), xs, zs


def save_png(path, rgb: np.ndarray) -> None:
    from PIL import Image
    Image.fromarray(rgb.astype(np.uint8), mode="RGB").save(path)


def grid_to_image(grid: np.ndarray, colormap: str = "viridis", value_range=None) -> np.ndarray:
    lo, hi = value_range if value_range is not None else (float(np.nanmin(grid)), float(np.nanmax(grid)))
    t = (np.asarray(grid, dtype=np.float64) - lo) / max(hi - lo, 1e-9)
    rgb = _colormap(colormap, np.nan_to_num(t, nan=0.0)) * 255.0
    return rgb.astype(np.uint8)


def composite(images: list[np.ndarray], labels: list[str], cols: int = 3, pad: int = 8) -> np.ndarray:
    """Tile RGB images with text labels using Pillow."""
    from PIL import Image, ImageDraw
    h, w = images[0].shape[:2]
    rows = int(math.ceil(len(images) / cols))
    label_h = 22
    W = cols * w + (cols + 1) * pad
    H = rows * (h + label_h) + (rows + 1) * pad
    canvas = Image.new("RGB", (W, H), (16, 20, 28))
    draw = ImageDraw.Draw(canvas)
    for i, (img, label) in enumerate(zip(images, labels)):
        r, c = divmod(i, cols)
        x = pad + c * (w + pad)
        y = pad + r * (h + label_h + pad)
        draw.text((x + 4, y + 4), label, fill=(235, 235, 235))
        canvas.paste(Image.fromarray(img.astype(np.uint8), mode="RGB"), (x, y + label_h))
    return np.asarray(canvas)


# ---------------------------------------------------------------------------
# Extended Studio visualization helpers
# ---------------------------------------------------------------------------

def render_triangle_mesh(mesh, cam: Camera, *, base_color=(150, 140, 120), sun_dir=(0.45, 0.8, 0.35),
                         background=(24, 30, 44), near: float = 1e-3) -> np.ndarray:
    """Rasterize a triangulated reference mesh with a z-buffer (same camera)."""
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    eye = np.asarray(cam.eye, dtype=np.float64)
    target = np.asarray(cam.target, dtype=np.float64)
    upv = np.asarray(cam.up, dtype=np.float64)
    fwd = _normalize(target - eye)
    right = _normalize(np.cross(fwd, upv))
    up = np.cross(right, fwd)
    aspect = cam.width / cam.height
    tan_half = math.tan(math.radians(cam.fov_deg) * 0.5)
    rel = V - eye[None, :]
    z = rel @ fwd
    x = rel @ right
    y = rel @ up
    with np.errstate(divide="ignore", invalid="ignore"):
        px = (x / (z * aspect * tan_half) * 0.5 + 0.5) * cam.width
        py = (0.5 - y / (z * tan_half) * 0.5) * cam.height
    v0 = V[F[:, 0]]; v1 = V[F[:, 1]]; v2 = V[F[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-15)
    sun = _normalize(np.asarray(sun_dir, dtype=np.float64))
    shade = 0.30 + 0.70 * np.clip(fn @ sun, 0.0, 1.0)
    img = np.zeros((cam.height, cam.width, 3), dtype=np.float64)
    img[:] = np.asarray(background, dtype=np.float64) / 255.0
    zbuf = np.full((cam.height, cam.width), np.inf)
    base = np.asarray(base_color, dtype=np.float64) / 255.0
    for ti in range(F.shape[0]):
        i0, i1, i2 = F[ti]
        if z[i0] <= near or z[i1] <= near or z[i2] <= near:
            continue
        ax, ay = px[i0], py[i0]; bx, by = px[i1], py[i1]; cx, cy = px[i2], py[i2]
        minx = max(0, int(math.floor(min(ax, bx, cx)))); maxx = min(cam.width - 1, int(math.ceil(max(ax, bx, cx))))
        miny = max(0, int(math.floor(min(ay, by, cy)))); maxy = min(cam.height - 1, int(math.ceil(max(ay, by, cy))))
        if maxx < minx or maxy < miny:
            continue
        denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denom) < 1e-12:
            continue
        xs = np.arange(minx, maxx + 1)
        ys = np.arange(miny, maxy + 1)
        gx, gy = np.meshgrid(xs + 0.5, ys + 0.5)
        w0 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / denom
        w1 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not inside.any():
            continue
        # perspective-correct depth via reciprocal interpolation
        iz = w0 / z[i0] + w1 / z[i1] + w2 / z[i2]
        zz = np.where(iz > 1e-12, 1.0 / np.maximum(iz, 1e-12), np.inf)
        sub_z = zbuf[miny:maxy + 1, minx:maxx + 1]
        hit = inside & (zz < sub_z)
        if not hit.any():
            continue
        sub_z[hit] = zz[hit]
        img[miny:maxy + 1, minx:maxx + 1][hit] = np.clip(base * shade[ti], 0.0, 1.0)
    return (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)


def normal_error_grid(model, hf, bounds_min, bounds_max, nx: int = 64, nz: int = 64,
                      y_min: float | None = None, y_max: float | None = None):
    """Predicted surface height and normal-angle error (degrees) grids."""
    from ..training.metrics import eval_model, extract_surface_height, finite_difference_gradient
    dmin = np.asarray(bounds_min, dtype=np.float64)
    dmax = np.asarray(bounds_max, dtype=np.float64)
    xs = np.linspace(dmin[0], dmax[0], nx)
    zs = np.linspace(dmin[2], dmax[2], nz)
    gx, gz = np.meshgrid(xs, zs)
    hpred = extract_surface_height(lambda p: eval_model(model, p), gx.ravel(), gz.ravel(),
                                   float(dmin[1] if y_min is None else y_min),
                                   float(dmax[1] if y_max is None else y_max), levels=96, iters=22).reshape(nz, nx)
    hfref = hf.sample(gx, gz)
    err = np.full((nz, nx), np.nan)
    ok = np.isfinite(hpred) & np.isfinite(hfref)
    if ok.any():
        pts = np.stack([gx[ok], hpred[ok], gz[ok]], axis=1)
        eps = max(float(hf.pixel_size) * 0.25, 1e-3)
        grad = finite_difference_gradient(model, pts, eps)
        _, rgx, rgz = hf.sample_with_gradient(gx[ok], gz[ok])
        nref = np.stack([-rgx, np.ones_like(rgx), -rgz], axis=1)
        nref /= np.linalg.norm(nref, axis=1, keepdims=True)
        gn = np.maximum(np.linalg.norm(grad, axis=1), 1e-12)
        cos = np.sum(grad * nref, axis=1) / gn
        ang = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
        err[ok] = ang
    return hpred, err


def curvature_error_grid(hpred: np.ndarray, hfref: np.ndarray, xs: np.ndarray, zs: np.ndarray,
                         hf) -> np.ndarray:
    """Absolute error of discrete height-curvature proxy (1/m) between model and reference."""
    dx = float(xs[1] - xs[0]) if len(xs) > 1 else 1.0
    dz = float(zs[1] - zs[0]) if len(zs) > 1 else 1.0
    def kappa(h):
        h = np.asarray(h, dtype=np.float64)
        gy, gx = np.gradient(h, dz, dx)
        gy2, gyx = np.gradient(gy, dz, dx)
        gyx2, gx2 = np.gradient(gx, dz, dx)
        c = (gx2 + gy2)
        return c
    kp = kappa(hpred)
    kr = kappa(hfref)
    out = np.abs(kp - kr)
    out[~np.isfinite(out)] = np.nan
    return out


def feature_preservation_colors(hpred: np.ndarray, hfref: np.ndarray, masks: dict, xs: np.ndarray, zs: np.ndarray,
                                hf) -> np.ndarray:
    """RGB class map for feature preservation visualization (256-ready uint8)."""
    nz, nx = hpred.shape
    rgb = np.zeros((nz, nx, 3), dtype=np.float64)
    rgb[:] = np.array([70, 80, 70])
    ok = np.isfinite(hpred) & np.isfinite(hfref)
    err = np.abs(hpred - hfref)
    palette = {"mountain_peaks": (240, 220, 60), "mountain_ridges": (220, 120, 50),
               "valleys": (60, 140, 230), "water_channels": (40, 90, 220),
               "cliffs": (230, 70, 70), "erosion_channels": (80, 180, 220)}
    gx, gz = np.meshgrid(xs, zs)
    ii = np.clip(np.floor(gx / hf.pixel_size).astype(int), 0, hf.width - 1)
    jj = np.clip(np.floor(gz / hf.pixel_size).astype(int), 0, hf.height - 1)
    for name, col in palette.items():
        arr = masks.get(name)
        if arr is None or np.asarray(arr).shape != (hf.height, hf.width):
            continue
        m = np.asarray(arr, dtype=bool)[jj, ii]
        if not m.any():
            continue
        preserved = m & ok & (err <= 60.0)
        broken = m & ok & (err > 60.0)
        rgb[preserved] = np.array(col)
        rgb[broken] = np.array([30, 30, 30])
    return np.clip(rgb, 0, 255).astype(np.uint8)


def visualize_lod_policy(policy: dict, out_path) -> dict:
    """Render a top-down map of spatial LoD importance / recommended levels."""
    from pathlib import Path
    from PIL import Image, ImageDraw
    from ..config import write_json
    n = int(policy.get("grid_size", 1))
    arr = np.zeros((n, n, 3), dtype=np.uint8)
    colors = {0: (220, 70, 60), 1: (230, 180, 60), 2: (70, 140, 200)}
    for c in policy.get("cells", []):
        lv = int(c.get("recommended_level", 2))
        arr[int(c["iz"]), int(c["ix"])] = colors.get(lv, (120, 120, 120))
    img = Image.fromarray(arr, mode="RGB").resize((n * 24, n * 24), Image.NEAREST)
    draw = ImageDraw.Draw(img)
    for i in range(1, n):
        draw.line([(i * 24, 0), (i * 24, n * 24)], fill=(0, 0, 0), width=1)
        draw.line([(0, i * 24), (n * 24, i * 24)], fill=(0, 0, 0), width=1)
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    img.save(p)
    return {"image": str(p), "grid_size": n, "legend": {"0": "highest detail", "1": "medium", "2": "low"}}


def sample_distribution_map(samples, dmin, dmax, nx: int = 96, nz: int = 96) -> np.ndarray:
    """Top-down spatially binned sample count map (float grid)."""
    pts = np.asarray(samples.points, dtype=np.float64)
    dmin = np.asarray(dmin, dtype=np.float64); dmax = np.asarray(dmax, dtype=np.float64)
    grid = np.zeros((nz, nx), dtype=np.float64)
    if len(pts) == 0:
        return grid
    ok = np.isfinite(pts).all(axis=1)
    p = pts[ok]
    ix = np.clip(((p[:, 0] - dmin[0]) / max(dmax[0] - dmin[0], 1e-9) * (nx - 1)).astype(int), 0, nx - 1)
    iz = np.clip(((p[:, 2] - dmin[2]) / max(dmax[2] - dmin[2], 1e-9) * (nz - 1)).astype(int), 0, nz - 1)
    np.add.at(grid, (iz, ix), 1.0)
    return grid


def render_ray_step_visualization(model, bounds_min, bounds_max, cam: Camera, *,
                                  max_steps: int = 160, step_scale: float = 0.8, eps: float = 0.15) -> dict:
    """Per-pixel CPU sphere-trace diagnostics image (step counts, hits, misses)."""
    from ..training.metrics import eval_model
    bmin = np.asarray(bounds_min, dtype=np.float64)
    bmax = np.asarray(bounds_max, dtype=np.float64)
    origins, dirs = camera_rays(cam)
    n = directions = origins.shape[0]
    steps_out = np.zeros(n, dtype=np.float32)
    hit_out = np.zeros(n, dtype=bool)
    for pi in range(n):
        o = origins[pi]; d = dirs[pi]
        t0, t1 = 0.0, 1e9
        for a in range(3):
            if abs(d[a]) < 1e-12:
                if o[a] < bmin[a] or o[a] > bmax[a]:
                    t0 = 1.0; t1 = 0.0; break
            else:
                ta = (bmin[a] - o[a]) / d[a]; tb = (bmax[a] - o[a]) / d[a]
                if ta > tb: ta, tb = tb, ta
                t0 = max(t0, ta); t1 = min(t1, tb)
        if t1 <= t0:
            continue
        t = t0; steps = 0; prevd = 0.0
        for s in range(max_steps):
            steps += 1
            p = o + d * t
            if np.any(p < bmin) or np.any(p > bmax):
                break
            val = float(eval_model(model, p[None, :])[0])
            if not np.isfinite(val):
                break
            if val <= eps:
                hit_out[pi] = True
                break
            t += max(min(max(val * step_scale, 1e-4), 250.0), 1e-4)
            prevd = val
            if t > t1:
                break
        steps_out[pi] = steps
    img = np.zeros((n, 3), dtype=np.float64)
    bg = np.array([24, 30, 44], dtype=np.float64) / 255.0
    img[:] = bg
    vmax = max(float(max_steps), 1.0)
    col = _colormap("inferno", steps_out / vmax)
    img[hit_out] = col[hit_out]
    miss = ~hit_out & (steps_out > 0)
    img[miss] = col[miss] * 0.55
    return {
        "image": (img.reshape(cam.height, cam.width, 3) * 255.0).astype(np.uint8),
        "steps": steps_out.reshape(cam.height, cam.width),
        "hit": hit_out.reshape(cam.height, cam.width),
        "mean_steps_per_ray": float(steps_out.mean()),
        "hit_fraction": float(hit_out.mean()),
        "max_steps": int(max_steps),
        "note": "CPU sphere-trace diagnostics; step counts are per primary ray",
    }


def uncertainty_grid_from_samples(samples, dmin, dmax, nx: int = 96, nz: int = 96) -> np.ndarray:
    """Spatially binned mean confidence/uncertainty proxy (1 - confidence or metadata uncertainty)."""
    pts = np.asarray(samples.points, dtype=np.float64)
    dmin = np.asarray(dmin, dtype=np.float64); dmax = np.asarray(dmax, dtype=np.float64)
    grid = np.full((nz, nx), np.nan)
    if len(pts) == 0:
        return grid
    unc = samples.metadata.get("uncertainty") if isinstance(samples.metadata, dict) else None
    if unc is not None and np.asarray(unc).shape[0] == len(pts):
        vals = np.asarray(unc, dtype=np.float64)
    else:
        vals = 1.0 - np.asarray(samples.confidence, dtype=np.float64)
    ok = np.isfinite(pts).all(axis=1) & np.isfinite(vals)
    if not ok.any():
        return grid
    p = pts[ok]; v = vals[ok]
    ix = np.clip(((p[:, 0] - dmin[0]) / max(dmax[0] - dmin[0], 1e-9) * (nx - 1)).astype(int), 0, nx - 1)
    iz = np.clip(((p[:, 2] - dmin[2]) / max(dmax[2] - dmin[2], 1e-9) * (nz - 1)).astype(int), 0, nz - 1)
    sumv = np.zeros((nz, nx)); cnt = np.zeros((nz, nx))
    np.add.at(sumv, (iz, ix), v)
    np.add.at(cnt, (iz, ix), 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        grid = np.where(cnt > 0, sumv / np.maximum(cnt, 1.0), np.nan)
    return grid
