"""Terrain Learning Studio CLI: dataset manager views, training config
validation, evolution monitor, synchronized geometric comparison viewport,
primitive discovery viewer, benchmark dashboard and optional PyQt6 shell."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from ..config import ProjectPaths, load_config, read_json, write_json
from ..datasets.groundtruth import SampleSet, domain_box_for_heightfield
from ..datasets.prepare import load_region, prepare_region
from ..datasets.registry import load_registry, verify_checksums
from ..datasets.splits import get_region
from ..export.tslm import eval_tslm, read_manifest, read_tslm_raw
from ..grammar.graph import SdfGraph
from ..grammar.library import MacroLibrary
from ..logging_util import get_logger
from ..training.metrics import extract_surface_height
from .render import (
    Camera, composite, curvature_error_grid, feature_preservation_colors, grid_to_image,
    heightfield_grid, normal_error_grid, render_height_grid, render_ray_step_visualization,
    render_triangle_mesh, sample_distribution_map, sample_height_grid, save_png,
    uncertainty_grid_from_samples, visualize_lod_policy,
)

log = get_logger("studio")


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

def cmd_datasets(args) -> int:
    manifest = load_registry()
    if args.action == "list":
        for e in manifest["entries"]:
            files = len(e.get("files", []))
            print(f"{e['id']:28s} {e['data_type']:7s} {e['processing_status']:14s} files={files:<3d} "
                  f"res={e.get('resolution_m')} licence={e['licence'][:40]}")
        return 0
    if args.action == "verify":
        problems = verify_checksums(manifest)
        print("checksums OK" if not problems else "\n".join(problems))
        return 0 if not problems else 1
    if args.action == "prepare":
        hf = prepare_region(args.region, force=args.force)
        st = hf.stats()
        print(f"{args.region}: {st['width']}x{st['height']} EPSG:{st['epsg']} range {st['min_m']:.1f}..{st['max_m']:.1f} m")
        return 0
    if args.action == "inspect":
        region = get_region(args.region)
        hf = load_region(args.region)
        print(json.dumps({"region": region, "stats": hf.stats(), "metadata": {
            k: v for k, v in hf.metadata.items() if k in ("source_id", "licence", "attribution", "split",
                                                          "vertical_reference", "data_type", "classification",
                                                          "resampling_note", "prepared_utc")
        }}, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Monitor
# ---------------------------------------------------------------------------

def cmd_monitor(args) -> int:
    rd = Path(args.run_dir)
    summary_path = rd / "summary.json"
    if not summary_path.exists():
        print(f"no summary.json in {rd}")
        return 1
    s = read_json(summary_path)
    print(f"Evolution run: {rd}")
    print(f"generations completed: {s.get('generations_completed')}  archive: {s.get('archive_size')}  failures: {len(s.get('failures', []))}")
    print("\nChampions:")
    for k, v in s.get("champions", {}).items():
        o = v["objectives"]
        print(f"  {k:18s} {v['id']:14s} val_mae={v['val_mae_m']:.2f} m  size={v['serialized_bytes']/1024:.1f} KB  "
              f"inf={v['inference_us_per_point']:.2f} us/pt  topo_viol={v['topology_violations']}  nodes={o.get('graph_nodes')}")
    print("\nArchive (non-dominated):")
    for e in s.get("archive", {}).get("entries", []):
        m = e["metrics"]
        print(f"  {e['id']:14s} gen={e['generation']} mae={m['val_mae_m']:.2f} topo_viol={m['topology_violations']} "
              f"nodes={m['graph_nodes']} params={m['parameter_count']} size={m['serialized_bytes']/1024:.1f}KB "
              f"inf={m['inference_us_per_point']:.2f}us  constraints={len(m.get('constraint_violations', []))}")
    print("\nGenerations:")
    for h in s.get("history", []):
        print(f"  gen {h['generation']}: best_val_mae={h['best_val_mae_m']:.2f} m archive={h['archive_size']} "
              f"diversity={h['population_diversity']} fronts={h['fronts']} failures={h['failures']}")
    out_dir = Path(args.out_dir) if args.out_dir else rd / "studio"
    out_dir.mkdir(parents=True, exist_ok=True)
    _plot_evolution_monitor(s, out_dir / "monitor.png")
    write_json(out_dir / "monitor.json", {
        "generations": s.get("history", []), "champions": s.get("champions", {}),
        "archive_size": s.get("archive_size"), "archive": s.get("archive", {}).get("entries", []),
    })
    print(f"\nmonitor plot: {out_dir / 'monitor.png'}")
    return 0


def _plot_evolution_monitor(summary: dict[str, Any], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    hist = summary.get("history", [])
    if hist:
        g = [h["generation"] for h in hist]
        axes[0].plot(g, [h["best_val_mae_m"] for h in hist], marker="o", label="best val MAE (m)")
        axes[0].set_xlabel("generation"); axes[0].set_ylabel("weighted MAE (m)"); axes[0].set_title("Accuracy"); axes[0].grid(alpha=0.3)
        axes[0].legend()
        axes[1].plot(g, [h["archive_size"] for h in hist], marker="s", label="Pareto archive size")
        axes[1].plot(g, [h["population_diversity"] for h in hist], marker="^", label="structure diversity")
        axes[1].set_xlabel("generation"); axes[1].set_title("Archive & diversity"); axes[1].grid(alpha=0.3); axes[1].legend()
    entries = summary.get("archive", {}).get("entries", [])
    if entries:
        x = [e["metrics"]["serialized_bytes"] / 1024.0 for e in entries]
        y = [e["metrics"]["val_mae_m"] for e in entries]
        c = [e["metrics"]["inference_us_per_point"] for e in entries]
        sc = axes[2].scatter(x, y, c=c, cmap="viridis")
        axes[2].set_xlabel("serialized size (KB)"); axes[2].set_ylabel("val MAE (m)")
        axes[2].set_title("Pareto archive: accuracy vs size (color = inference us/pt)")
        axes[2].grid(alpha=0.3)
        plt.colorbar(sc, ax=axes[2])
        for e, xi, yi in zip(entries, x, y):
            axes[2].annotate(e["id"], (xi, yi), fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Synchronized geometric comparison viewport
# ---------------------------------------------------------------------------

def _project_points(points: np.ndarray, cam: Camera) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eye = np.asarray(cam.eye, dtype=np.float64)
    target = np.asarray(cam.target, dtype=np.float64)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.asarray(cam.up, dtype=np.float64))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    rel = points - eye
    z = rel @ forward
    x = rel @ right
    y = rel @ up
    aspect = cam.width / cam.height
    tan_half = math.tan(math.radians(cam.fov_deg) * 0.5)
    with np.errstate(divide="ignore", invalid="ignore"):
        px = (x / (z * aspect * tan_half) * 0.5 + 0.5) * cam.width
        py = (0.5 - y / (z * tan_half) * 0.5) * cam.height
    return px, py, z


def render_octree_points(octree_path: Path, cam: Camera, background=(24, 30, 44)) -> np.ndarray:
    """Visualise a .tslo neural octree as its leaf corner lattice (splat)."""
    from ..lod.octree import NeuralOctree
    tree = NeuralOctree.load(octree_path)
    pts = []
    vals = []
    for node in tree.nodes:
        if not node.is_leaf():
            continue
        for c in range(8):
            p = node.mn + np.array([(c >> 2) & 1, (c >> 1) & 1, c & 1], dtype=np.float64) * node.size
            pts.append(p)
            vals.append(node.corners[c])
    if not pts:
        return np.zeros((cam.height, cam.width, 3), dtype=np.uint8)
    pts_a = np.asarray(pts)
    vals_a = np.asarray(vals)
    px, py, z = _project_points(pts_a, cam)
    img = np.zeros((cam.height, cam.width, 3), dtype=np.float64)
    img[:] = np.asarray(background, dtype=np.float64) / 255.0
    zbuf = np.full((cam.height, cam.width), np.inf)
    order = np.argsort(-z)  # far first
    for i in order:
        if z[i] <= 0:
            continue
        xi, yi = int(round(px[i])), int(round(py[i]))
        if 0 <= xi < cam.width and 0 <= yi < cam.height and z[i] < zbuf[yi, xi]:
            t = 1.0 / (1.0 + math.exp(np.clip(vals_a[i] / 20.0, -30, 30)))
            color = np.array([220, 70, 60]) * (1 - t) + np.array([70, 150, 230]) * t
            y0, y1 = max(0, yi - 1), min(cam.height, yi + 2)
            x0, x1 = max(0, xi - 1), min(cam.width, xi + 2)
            img[y0:y1, x0:x1] = color / 255.0
            zbuf[y0:y1, x0:x1] = np.minimum(zbuf[y0:y1, x0:x1], z[i])
    return (img * 255).astype(np.uint8)


def cmd_compare(args) -> int:
    region_id = args.region
    region = get_region(region_id)
    hf = load_region(region_id)
    dmin, dmax = domain_box_for_heightfield(hf)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nx = int(args.grid)
    nz = int(args.grid)
    if args.camera:
        cam = Camera.from_dict(json.loads(Path(args.camera).read_text())) if Path(args.camera).exists() else Camera.from_dict(json.loads(args.camera))
    else:
        cam = Camera.default_for_domain(dmin, dmax, width=int(args.width), height=int(args.height))
    # Reference grid
    ref_grid, xs, zs = heightfield_grid(hf, dmin, dmax, nx, nz)
    valid_ref = ref_grid[np.isfinite(ref_grid)]
    h_lo, h_hi = float(valid_ref.min()), float(valid_ref.max())
    images: list[np.ndarray] = []
    labels: list[str] = []
    views: dict[str, Any] = {}
    ref_img = render_height_grid(ref_grid, xs, zs, cam, colormap="terrain", value_range=(h_lo, h_hi))
    images.append(ref_img); labels.append(f"Reference: {region_id} (observed heightfield)")
    save_png(out_dir / "view_reference.png", ref_img)
    views["reference"] = {"kind": "observed_heightfield", "region": region_id}
    error_by_model: dict[str, float] = {}
    extended = bool(getattr(args, "extended", False))
    geo_masks = None
    if extended:
        try:
            from ..datasets.geometry import adaptive_terrain_mesh
            from ..datasets.geomorphology import extract_geomorphology
            mesh_ref, mesh_info = adaptive_terrain_mesh(hf, max_depth=3, error_tolerance_m=2.0)
            tri_img = render_triangle_mesh(mesh_ref, cam)
            images.append(tri_img); labels.append(
                f"Reference: triangulated terrain ({mesh_info['triangles']} triangles)")
            save_png(out_dir / "view_reference_triangulated.png", tri_img)
            views["reference_triangulated"] = {"kind": "adaptive_triangulated_surface",
                                               "mesh": mesh_info, "file": str(out_dir / "view_reference_triangulated.png")}
            scales = [max(2.0 * float(hf.pixel_size), 25.0), max(4.0 * float(hf.pixel_size), 50.0)]
            geo = extract_geomorphology(hf, scales_m=scales, primary_scale_m=scales[0])
            geo_masks = geo["masks"]
            views["reference_geomorphology"] = {"mask_counts": geo["mask_counts"],
                                                "provenance": geo["provenance"]}
        except Exception as exc:
            views["extended_reference_error"] = str(exc)
    if getattr(args, "lod_boundaries", False) or extended:
        try:
            from ..lod.hierarchy import compute_spatial_importance
            policy = compute_spatial_importance(region_id, grid_size=6)
            lod_info = visualize_lod_policy(policy, out_dir / "lod_boundaries.png")
            views["lod_boundaries"] = lod_info
            from PIL import Image
            lod_img = np.asarray(Image.open(lod_info["image"]).convert("RGB"))
            lod_img = np.asarray(Image.fromarray(lod_img).resize((cam.width, cam.height)))
            images.append(lod_img); labels.append("Spatial LoD importance boundaries (derived features)")
        except Exception as exc:
            views["lod_boundaries_error"] = str(exc)
    if getattr(args, "samples", None):
        try:
            sample_path = Path(args.samples)
            ss = SampleSet.load(sample_path)
            dens = sample_distribution_map(ss, dmin, dmax, nx=int(args.grid), nz=int(args.grid))
            dens_img = grid_to_image(dens, colormap="viridis", value_range=(0.0, max(float(np.nanmax(dens)), 1.0)))
            save_png(out_dir / "sample_density.png", dens_img)
            unc = uncertainty_grid_from_samples(ss, dmin, dmax, nx=int(args.grid), nz=int(args.grid))
            unc_img = grid_to_image(np.nan_to_num(unc, nan=0.0), colormap="error", value_range=(0.0, 1.0))
            save_png(out_dir / "sample_uncertainty.png", unc_img)
            views["samples"] = {"file": str(sample_path), "total": len(ss),
                                "categories": ss.metadata.get("category_counts"),
                                "density_image": str(out_dir / "sample_density.png"),
                                "uncertainty_image": str(out_dir / "sample_uncertainty.png"),
                                "source_sha256": ss.metadata.get("source_sha256")}
        except Exception as exc:
            views["samples_error"] = str(exc)
    for spec in args.models or []:
        if "=" not in spec:
            print(f"invalid model spec (expected name=path.tslm): {spec}", file=sys.stderr)
            return 1
        name, path_s = spec.split("=", 1)
        path = Path(path_s)
        if path.suffix == ".tslo":
            img = render_octree_points(path, cam)
            images.append(img); labels.append(f"{name}: neural octree leaf corners (.tslo)")
            save_png(out_dir / f"view_{name}.png", img)
            views[name] = {"kind": "neural_octree_points", "file": str(path)}
            continue
        if not path.exists():
            print(f"model file not found: {path}", file=sys.stderr)
            return 1
        manifest = read_manifest(path, verify=True)
        grid, xs2, zs2 = sample_height_grid(lambda p: eval_tslm(path, p), dmin, dmax, nx, nz)
        img = render_height_grid(grid, xs2, zs2, cam, colormap="terrain", value_range=(h_lo, h_hi))
        images.append(img); labels.append(f"{name}: {manifest.get('kind')} reconstruction")
        save_png(out_dir / f"view_{name}.png", img)
        err = np.abs(grid - ref_grid)
        m = np.isfinite(err)
        mae = float(err[m].mean()) if m.any() else float("nan")
        rmse = float(np.sqrt(np.mean(err[m] ** 2))) if m.any() else float("nan")
        mx = float(err[m].max()) if m.any() else float("nan")
        error_by_model[name] = mae
        err_vr = (0.0, float(max(np.percentile(err[m], 98) if m.any() else 1.0, 1e-6)))
        err_img = render_height_grid(grid, xs2, zs2, cam, colormap="error", value_range=err_vr)
        images.append(err_img); labels.append(f"{name}: |height error| vs reference (MAE {mae:.1f} m, max {mx:.1f} m)")
        save_png(out_dir / f"view_{name}_error.png", err_img)
        views[name] = {"kind": manifest.get("kind"), "file": str(path), "model_id": manifest.get("model_id"),
                       "lod_levels": len(manifest.get("lod_levels", [])),
                       "height_mae_m": mae, "height_rmse_m": rmse, "height_max_abs_m": mx,
                       "camera": cam.to_dict()}
        if extended:
            try:
                from ..training.metrics import eval_model as _eval_m
                class _LoadModel:
                    kind = manifest.get("kind")
                    def __init__(self, p):
                        self.p = p
                        self.manifest, self.blocks = read_tslm_raw(p, verify=True)
                    def eval_numpy(self, pts):
                        return eval_tslm(self.manifest, np.asarray(pts, dtype=np.float64), self.blocks)
                lm = _LoadModel(path)
                bmin = np.asarray(dmin, dtype=np.float64); bmax = np.asarray(dmax, dtype=np.float64)
                hpred, nerr = normal_error_grid(lm, hf, bmin, bmax, nx=int(args.grid), nz=int(args.grid))
                nmask = np.isfinite(nerr)
                n_mae = float(np.mean(nerr[nmask])) if nmask.any() else float("nan")
                n_p95 = float(np.percentile(nerr[nmask], 95)) if nmask.any() else float("nan")
                nerr_vr = (0.0, max(float(np.percentile(nerr[nmask], 95)) if nmask.any() else 1.0, 1e-6))
                nimg = render_height_grid(hpred, xs2, zs2, cam, colormap="error", value_range=nerr_vr)
                save_png(out_dir / f"view_{name}_normal_error.png", nimg)
                images.append(nimg); labels.append(f"{name}: normal angle error (mean {n_mae:.1f} deg)")
                # reference sampled on same grid (meshgrid returns (x,z))
                gx2, gz2 = np.meshgrid(xs2, zs2)
                hfref = hf.sample(gx2, gz2)
                cerr = curvature_error_grid(hpred, hfref, xs2, zs2, hf)
                cmask = np.isfinite(cerr)
                c_mae = float(np.mean(cerr[cmask])) if cmask.any() else float("nan")
                cimg = render_height_grid(hpred, xs2, zs2, cam, colormap="error",
                                          value_range=(0.0, max(float(np.percentile(cerr[cmask], 95)) if cmask.any() else 1.0, 1e-6)))
                save_png(out_dir / f"view_{name}_curvature_error.png", cimg)
                images.append(cimg); labels.append(f"{name}: curvature proxy error (mean {c_mae:.3f} 1/m)")
                views[name]["normal_error"] = {"mean_deg": n_mae, "p95_deg": n_p95,
                                               "image": str(out_dir / f"view_{name}_normal_error.png")}
                views[name]["curvature_error"] = {"mean_abs_1_per_m": c_mae,
                                                  "image": str(out_dir / f"view_{name}_curvature_error.png")}
                if geo_masks:
                    colors = feature_preservation_colors(hpred, hfref, geo_masks, xs2, zs2, hf)
                    fimg = render_height_grid(hpred, xs2, zs2, cam, cell_colors=colors)
                    save_png(out_dir / f"view_{name}_features.png", fimg)
                    images.append(fimg); labels.append(f"{name}: derived feature preservation (colored classes)")
                    views[name]["feature_preservation_image"] = str(out_dir / f"view_{name}_features.png")
                if getattr(args, "ray_steps", False) and name == (args.models[0].split("=")[0]):
                    small_cam = Camera(eye=cam.eye, target=cam.target, fov_deg=cam.fov_deg,
                                       width=min(cam.width, 140), height=min(cam.height, 96), up=cam.up)
                    rs = render_ray_step_visualization(lm, bmin, bmax, small_cam,
                                                       max_steps=int(getattr(args, "ray_steps_max", 160)))
                    save_png(out_dir / f"view_{name}_ray_steps.png", rs["image"])
                    views[name]["ray_steps"] = {
                        k: v for k, v in rs.items()
                        if k not in ("image", "steps", "hit") and np.isscalar(v)}
                    views[name]["ray_steps"]["image"] = str(out_dir / f"view_{name}_ray_steps.png")
                    images.append(rs["image"]); labels.append(
                        f"{name}: primary ray steps (hit {100*rs['hit_fraction']:.0f}%, mean {rs['mean_steps_per_ray']:.0f})")
                if getattr(args, "raymarch_backend", None):
                    import subprocess
                    tool = ProjectPaths().root / "bin" / "tsl-render"
                    if tool.exists():
                        rdir = out_dir / f"raymarch_{name}"
                        rdir.mkdir(parents=True, exist_ok=True)
                        ppm = rdir / "image.ppm"
                        rw = int(getattr(args, "raymarch_width", 320)); rh = int(getattr(args, "raymarch_height", 180))
                        cmd = [str(tool), str(path), "--out", str(ppm), "--width", str(rw), "--height", str(rh),
                               "--fov", str(cam.fov_deg),
                               "--eye", ",".join(f"{float(v):.6g}" for v in cam.eye),
                               "--target", ",".join(f"{float(v):.6g}" for v in cam.target),
                               "--backend", str(args.raymarch_backend)]
                        if getattr(args, "raymarch_coarse", None):
                            cmd += ["--coarse", str(args.raymarch_coarse)]
                        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                        if proc.returncode == 0 and ppm.exists():
                            from PIL import Image
                            arr = np.asarray(Image.open(ppm).convert("RGB"))
                            save_png(out_dir / f"view_{name}_raymarch.png", arr)
                            views[name]["raymarch"] = {"backend_requested": args.raymarch_backend,
                                                       "image": str(out_dir / f"view_{name}_raymarch.png"),
                                                       "log": proc.stderr[-1200:]}
                            images.append(arr); labels.append(f"{name}: ray-marched output ({args.raymarch_backend})")
                        else:
                            views[name]["raymarch"] = {"error": proc.stderr[-800:], "returncode": proc.returncode}
            except Exception as exc:
                views[name]["extended_error"] = str(exc)
    if args.model_octree:
        for spec in args.model_octree:
            name, path_s = spec.split("=", 1)
            img = render_octree_points(Path(path_s), cam)
            images.append(img); labels.append(f"{name}: NeuralOctree leaf corners")
            save_png(out_dir / f"view_{name}.png", img)
            views[name] = {"kind": "neural_octree_points", "file": path_s}
    comp = composite(images, labels, cols=int(args.cols))
    save_png(out_dir / "comparison.png", comp)
    result = {
        "region": region_id, "camera": cam.to_dict(), "grid": [nz, nx],
        "bounds_min": dmin.tolist(), "bounds_max": dmax.tolist(),
        "views": views, "synchronized_camera": True,
        "views_dir": str(out_dir), "comparison_image": str(out_dir / "comparison.png"),
    }
    write_json(out_dir / "comparison.json", result)
    for name, mae in error_by_model.items():
        print(f"{name:20s} height MAE vs reference: {mae:.2f} m")
    print(f"comparison saved: {out_dir / 'comparison.png'}")
    return 0


# ---------------------------------------------------------------------------
# Primitive discovery viewer
# ---------------------------------------------------------------------------

def cmd_discovery(args) -> int:
    lib_path = Path(args.library) if args.library else (ProjectPaths().results_dir / "library" / "primitive_library.json")
    lib = MacroLibrary.load(lib_path)
    print("Primitive library:", lib_path)
    print(lib.summary_text())
    out: dict[str, Any] = {"library": lib.to_dict()}
    if args.graph:
        g = SdfGraph.load(args.graph)
        print("\nGraph:")
        print(g.summary_text())
        print("\nComplexity:", g.complexity())
        out["graph"] = g.to_dict()
        out["complexity"] = g.complexity()
    if args.macros:
        for name in args.macros:
            if name not in lib.items:
                print(f"macro not found: {name}")
                continue
            m = lib.items[name]
            print(f"\nMacro {name} v{m.version}: {m.description}")
            print("  parameters:")
            for pname, ps in m.param_specs.items():
                print(f"    {pname}: default={ps.get('default')} range=[{ps.get('min')}, {ps.get('max')}] observed=[{ps.get('observed_min')}, {ps.get('observed_max')}]")
            print(f"  lineage: {m.lineage}")
            print(f"  tradeoff: {m.tradeoff}")
            print(f"  usage_count: {m.usage_count}")
    if args.out_dir:
        od = Path(args.out_dir); od.mkdir(parents=True, exist_ok=True)
        write_json(od / "discovery.json", out)
        # text viewer snapshot
        lines = [lib.summary_text(), ""]
        if args.graph:
            g = SdfGraph.load(args.graph)
            lines.append(g.summary_text())
        (od / "discovery.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


# ---------------------------------------------------------------------------
# Benchmark dashboard
# ---------------------------------------------------------------------------

def _collect_benchmark_artifacts(run_dir: Path) -> dict[str, Any]:
    art: dict[str, Any] = {}
    for name, fname in [("evolution", "summary.json"), ("lod", "lod_report.json"),
                        ("active_learning", "metrics.json"), ("cave", "metrics.json"),
                        ("baseline", "metrics.json"), ("grammar", "metrics.json"),
                        ("hybrid", "metrics.json"), ("native", "benchmark_native.json"),
                        ("benchmark", "benchmark_results.json")]:
        matches = sorted(run_dir.rglob(fname))
        for m in matches:
            try:
                data = read_json(m)
            except Exception:
                continue
            if name == "active_learning" and data.get("experiment") != "active_learning_comparison":
                continue
            if name == "cave" and data.get("experiment") != "topology_cave_simulated":
                continue
            if name == "baseline" and data.get("experiment") != "baseline_neural_sdf":
                continue
            if name == "grammar" and data.get("experiment") != "symbolic_grammar_fit":
                continue
            if name == "hybrid" and data.get("experiment") != "hybrid_symbolic_plus_bounded_residual":
                continue
            art[name] = {"path": str(m), "data": data}
    return art


def cmd_dashboard(args) -> int:
    rd = Path(args.run_dir)
    art = _collect_benchmark_artifacts(rd)
    if not art:
        print(f"no benchmark artifacts found under {rd}")
        return 1
    out_dir = Path(args.out_dir) if args.out_dir else rd / "studio"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Benchmark dashboard for {rd}")
    rows: list[dict[str, Any]] = []
    if "baseline" in art:
        b = art["baseline"]["data"]; vm = b.get("validation_metrics", {})
        rows.append({"candidate": "neural_baseline", "val_mae_m": vm.get("val_weighted_mae_m"),
                     "height_mae_val_block_m": vm.get("height_mae_val_block_m"), "topology_violations": vm.get("topology_violations"),
                     "parameters": b.get("num_parameters"), "serialized_bytes": Path(b["model_path"]).stat().st_size if Path(b["model_path"]).exists() else None,
                     "inference_us_per_point": b.get("evaluation", {}).get("inference_us_per_point_cpu")})
    if "grammar" in art:
        g = art["grammar"]["data"]; vm = g.get("validation_metrics", {}); c = g.get("complexity", {})
        rows.append({"candidate": "symbolic_graph", "val_mae_m": vm.get("val_weighted_mae_m"),
                     "height_mae_val_block_m": vm.get("height_mae_val_block_m"), "topology_violations": vm.get("topology_violations"),
                     "parameters": c.get("parameters"), "graph_nodes": c.get("nodes"),
                     "serialized_bytes": Path(g["model_path"]).stat().st_size if Path(g["model_path"]).exists() else None,
                     "inference_us_per_point": g.get("evaluation", {}).get("inference_us_per_point_cpu")})
    if "hybrid" in art:
        h = art["hybrid"]["data"]; vm = h.get("validation_metrics", {})
        rows.append({"candidate": "hybrid", "val_mae_m": vm.get("val_weighted_mae_m"),
                     "height_mae_val_block_m": vm.get("height_mae_val_block_m"), "topology_violations": vm.get("topology_violations"),
                     "parameters": h.get("total_parameters"), "serialized_bytes": Path(h["model_path"]).stat().st_size if Path(h["model_path"]).exists() else None,
                     "inference_us_per_point": h.get("evaluation", {}).get("inference_us_per_point_cpu")})
    if "evolution" in art:
        s = art["evolution"]["data"]
        for e in s.get("archive", {}).get("entries", []):
            m = e["metrics"]
            rows.append({"candidate": f"evo:{e['id']}", "val_mae_m": m.get("val_mae_m"),
                         "height_mae_val_block_m": None, "topology_violations": m.get("topology_violations"),
                         "parameters": m.get("parameter_count"), "graph_nodes": m.get("graph_nodes"),
                         "serialized_bytes": m.get("serialized_bytes"), "inference_us_per_point": m.get("inference_us_per_point"),
                         "constraint_violations": len(m.get("constraint_violations", []))})
    print("\nCandidate comparison (objectives shown separately):")
    for r in rows:
        print("  " + "  ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items() if v is not None))
    if "lod" in art:
        print("\nLoD ladder:")
        for e in art["lod"]["data"].get("levels", []):
            print(f"  level {e['level']} ({e['name']}): params={e['parameter_count']} bytes={e['serialized_bytes']} "
                  f"surface_err={e['surface_error_m']:.2f} m nodes={art['lod']['data'].get('octrees', {}).get(str(e['level']), {}).get('nodes')}")
    if "active_learning" in art:
        a = art["active_learning"]["data"]
        print(f"\nActive learning: uniform final={a['uniform']['final_val_weighted_mae_m']:.2f} m, "
              f"adaptive final={a['adaptive']['final_val_weighted_mae_m']:.2f} m, improvement={100*a['final_improvement_fraction']:.1f}%")
    if "cave" in art:
        c = art["cave"]["data"]
        print(f"\nCave topology (SIMULATED): failure detected={c['topological_failure_detected']}")
        for name, v in c.get("variants", {}).items():
            print(f"  {name}: mae={v['sample_mae_m']:.3f} m topo={v['topology']} thin_open={v['thin_passage_open_fraction_model']:.2f} (ref {v['thin_passage_open_fraction_reference']:.2f})")
    if "native" in art:
        n = art["native"]["data"]
        print(f"\nNative benchmark: {json.dumps(n)[:400]}")
    _plot_dashboard(art, out_dir / "dashboard.png", rows)
    write_json(out_dir / "dashboard.json", {"run_dir": str(rd), "rows": rows, "artifacts": {k: v["path"] for k, v in art.items()}})
    print(f"\ndashboard saved: {out_dir / 'dashboard.png'} and dashboard.json")
    return 0


def _plot_dashboard(art: dict[str, Any], path: Path, rows: list[dict[str, Any]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = []
    if "evolution" in art:
        panels.append("evolution")
    if "lod" in art:
        panels.append("lod")
    if "active_learning" in art:
        panels.append("active")
    if not panels:
        panels.append("table")
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.2))
    if n == 1:
        axes = [axes]
    for ax, kind in zip(axes, panels):
        if kind == "evolution":
            s = art["evolution"]["data"]
            entries = s.get("archive", {}).get("entries", [])
            for e in entries:
                m = e["metrics"]
                ax.scatter(m["serialized_bytes"] / 1024.0, m["val_mae_m"], s=45, label=e["id"])
            ax.set_yscale("log")
            ax.set_xlabel("serialized size (KB)"); ax.set_ylabel("val weighted MAE (m)"); ax.set_title("Evolution Pareto archive")
            ax.grid(alpha=0.3); ax.legend(fontsize=7)
            for e in entries:
                m = e["metrics"]
                ax.annotate(e["id"], (m["serialized_bytes"] / 1024.0, m["val_mae_m"]), fontsize=7)
        elif kind == "lod":
            lv = art["lod"]["data"].get("levels", [])
            x = [e["serialized_bytes"] / 1024.0 for e in lv]
            ax.plot(x, [e["height_rmse_m"] for e in lv], marker="o", label="height RMSE (m)")
            ax.plot(x, [e["val_weighted_mae_m"] for e in lv], marker="s", label="val weighted MAE (m)")
            ax.set_xscale("log"); ax.set_xlabel("model size (KB)"); ax.set_ylabel("error (m)")
            ax.set_title("LoD accuracy vs size"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
            for e, xi in zip(lv, x):
                ax.annotate(f"L{e['level']}", (xi, e["height_rmse_m"]), fontsize=8)
        elif kind == "active":
            a = art["active_learning"]["data"]
            for arm in ("uniform", "adaptive"):
                h = a[arm]["history"]
                ax.plot([r["step"] for r in h], [r["val_weighted_mae_m"] for r in h], marker="o", label=arm)
            ax.set_xlabel("gradient step"); ax.set_ylabel("val weighted MAE (m)")
            ax.set_title("Active learning (equal budget)"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        else:
            ax.axis("off")
            ax.text(0.01, 0.99, "\n".join(f"{r.get('candidate')}: MAE={r.get('val_mae_m')}" for r in rows),
                    va="top", fontsize=8, family="monospace")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Optional PyQt6 shell
# ---------------------------------------------------------------------------

def cmd_gui(args) -> int:
    try:
        from .gui import run_gui
    except Exception as exc:
        print(f"PyQt6 shell unavailable ({exc}); use the CLI commands and generated PNG dashboards instead.", file=sys.stderr)
        return 1
    return run_gui(Path(args.dir))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="terrain_learning studio", description="Terrain Learning Studio (CLI + offscreen viewport)")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("datasets")
    d.add_argument("action", choices=["list", "verify", "prepare", "inspect"])
    d.add_argument("--region", default="madeira_central")
    d.add_argument("--force", action="store_true")
    d.set_defaults(func=cmd_datasets)
    m = sub.add_parser("monitor")
    m.add_argument("run_dir")
    m.add_argument("--out-dir", default=None)
    m.set_defaults(func=cmd_monitor)
    c = sub.add_parser("compare")
    c.add_argument("--region", default="madeira_central")
    c.add_argument("--models", action="append", help="name=model.tslm (repeatable; .tslo accepted)")
    c.add_argument("--model-octree", action="append", help="name=octree.tslo (repeatable)")
    c.add_argument("--camera", default=None, help="camera JSON string or file (shared by all views)")
    c.add_argument("--out-dir", required=True)
    c.add_argument("--grid", type=int, default=96)
    c.add_argument("--width", type=int, default=520)
    c.add_argument("--height", type=int, default=360)
    c.add_argument("--cols", type=int, default=3)
    c.add_argument("--extended", action="store_true",
                   help="add triangulated reference, normal/curvature error and feature preservation views")
    c.add_argument("--samples", default=None, help="NPZ sample set for sample density/uncertainty visualizations")
    c.add_argument("--lod-boundaries", action="store_true", help="visualize spatial LoD importance boundaries")
    c.add_argument("--ray-steps", action="store_true", help="render primary ray-step diagnostic for the first model")
    c.add_argument("--ray-steps-max", type=int, default=160)
    c.add_argument("--raymarch-backend", choices=["cpu", "vulkan", "auto"], default=None,
                   help="render a ray-marched view of each model with tsl-render (CPU reference or Vulkan GPU)")
    c.add_argument("--raymarch-coarse", default=None, help="coarse LoD TSLM for Vulkan view-distance blend")
    c.add_argument("--raymarch-width", type=int, default=320)
    c.add_argument("--raymarch-height", type=int, default=180)
    c.set_defaults(func=cmd_compare)
    v = sub.add_parser("discovery")
    v.add_argument("--library", default=None)
    v.add_argument("--graph", default=None)
    v.add_argument("--macros", nargs="*", default=None)
    v.add_argument("--out-dir", default=None)
    v.set_defaults(func=cmd_discovery)
    b = sub.add_parser("dashboard")
    b.add_argument("run_dir")
    b.add_argument("--out-dir", default=None)
    b.set_defaults(func=cmd_dashboard)
    g = sub.add_parser("gui")
    g.add_argument("--dir", required=True, help="studio output directory containing comparison.png / dashboard.png")
    g.set_defaults(func=cmd_gui)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
