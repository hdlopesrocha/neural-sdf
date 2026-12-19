#!/usr/bin/env python3
"""Generate report figures from the recorded benchmark artifacts.

Writes PNG figures to docs/figures/ and copies the studio comparison/dashboard
images.  Every plotted number comes from results/benchmark_full/ artifacts or
from the prepared TSLH heightfields.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from terrain_learning.config import ProjectPaths, read_json  # noqa: E402
from terrain_learning.datasets.groundtruth import domain_box_for_heightfield  # noqa: E402
from terrain_learning.datasets.prepare import load_region  # noqa: E402
from terrain_learning.export.tslm import eval_tslm, read_tslm_raw  # noqa: E402
from terrain_learning.grammar.graph import SdfGraph  # noqa: E402
from terrain_learning.models.hybrid import HybridModel  # noqa: E402
from terrain_learning.models.neural_sdf import NeuralSdf  # noqa: E402
from terrain_learning.models.symbolic import SymbolicModel  # noqa: E402
from terrain_learning.training.metrics import extract_surface_height  # noqa: E402

RD = ROOT / "results" / "benchmark_full"
FIG = ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "figure.dpi": 150, "savefig.dpi": 150,
    "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False,
})

FAMILY_COLORS = {
    "Neural baseline": "#1f5fa8",
    "Symbolic grammar": "#d9822b",
    "Hybrid": "#2f9e6e",
    "Evolution (Pareto archive)": "#8e5bc4",
    "LoD ladder": "#c94c4c",
    "Active learning": "#8a8a2e",
    "NeuralOctree (lattice)": "#4b5563",
}


def save(fig, name: str) -> Path:
    p = FIG / name
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("figure:", p.relative_to(ROOT))
    return p


def load_unified() -> dict:
    return read_json(RD / "unified_comparison.json")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_regions() -> None:
    regions = [("madeira_central", "train (Madeira central)"), ("madeira_west", "validation (Madeira west)"),
               ("madeira_east", "test (Madeira east)"), ("porto_santo", "test unseen (Porto Santo)"),
               ("lisbon_nw", "test cross-source (Lisbon NW, EU-DEM)")]
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.3), constrained_layout=True)
    for ax, (rid, label) in zip(axes, regions):
        hf = load_region(rid)
        im = ax.imshow(hf.data, cmap="terrain", extent=[0, hf.extent_x / 1000.0, hf.extent_z / 1000.0, 0])
        ax.set_title(f"{rid}\n{label}", fontsize=8)
        ax.set_xlabel("x (km)", fontsize=7)
        ax.grid(False)
        cb = fig.colorbar(im, ax=ax, shrink=0.72, pad=0.02)
        cb.set_label("elevation (m)", fontsize=6.5)
        cb.ax.tick_params(labelsize=6)
    axes[0].set_ylabel("z (km, south)")
    fig.suptitle("Real elevation regions prepared as 200×200 TSLH heightfields (6 km × 6 km at 30 m); Madeira = Copernicus GLO-30 DSM, Lisbon = EU-DEM v1.1", fontsize=9)
    save(fig, "fig_terrain_regions.png")


def fig_baseline_error_maps() -> None:
    cache = RD / "baseline_error_grid.npz"
    hf = load_region("madeira_central")
    dmin, dmax = domain_box_for_heightfield(hf)
    if cache.exists():
        d = np.load(cache)
        xs, zs, href, hpred = d["xs"], d["zs"], d["href"], d["hpred"]
    else:
        manifest, blocks = read_tslm_raw(RD / "baseline" / "model.tslm", verify=True)
        fn = lambda p: eval_tslm(manifest, p, blocks)
        xs = np.linspace(0, dmax[0], 72)
        zs = np.linspace(0, dmax[2], 72)
        gx, gz = np.meshgrid(xs, zs)
        hpred = extract_surface_height(fn, gx.ravel(), gz.ravel(), float(dmin[1]), float(dmax[1]), levels=110, iters=24).reshape(len(zs), len(xs))
        href = hf.sample(gx, gz)
        np.savez(cache, xs=xs, zs=zs, href=href, hpred=hpred)
    err = np.abs(hpred - href)
    ext = [0, dmax[0] / 1000.0, dmax[2] / 1000.0, 0]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.0), constrained_layout=True)
    im0 = axes[0].imshow(href, cmap="terrain", extent=ext)
    axes[0].set_title("Observed Madeira central heightfield")
    fig.colorbar(im0, ax=axes[0], shrink=0.78, label="elevation (m)")
    im1 = axes[1].imshow(hpred, cmap="terrain", extent=ext, vmin=np.nanmin(href), vmax=np.nanmax(href))
    axes[1].set_title("Neural SDF baseline: surface height (topmost zero crossing)")
    fig.colorbar(im1, ax=axes[1], shrink=0.78, label="predicted height (m)")
    im2 = axes[2].imshow(err, cmap="inferno", extent=ext)
    axes[2].set_title(f"|height error| — region MAE {np.nanmean(err):.1f} m, P95 {np.nanpercentile(err, 95):.1f} m")
    fig.colorbar(im2, ax=axes[2], shrink=0.78, label="|error| (m)")
    for ax in axes:
        ax.add_patch(Rectangle((2.55, 2.55), 0.9, 0.9, fill=False, edgecolor="#00e5ff", lw=1.6))
        ax.set_xlabel("x (km)")
        ax.grid(False)
    axes[0].set_ylabel("z (km, south)")
    axes[0].text(2.6, 2.3, "held-out 900 m block\n(excluded from training)", color="#003b46", fontsize=7, ha="left", va="bottom",
                 bbox=dict(facecolor="#b8f4ff", alpha=0.85, edgecolor="none", pad=1.5))
    fig.suptitle("Real-data reconstruction: observed heightfield vs neural SDF baseline (cyan box = spatially held-out block)", fontsize=9.5)
    save(fig, "fig_baseline_error_maps.png")


def fig_accuracy_size_all() -> None:
    u = load_unified()["candidates"]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), constrained_layout=True)
    for ax, ykey, ylabel in [(axes[0], "heldout_height_mae_m", "held-out block height MAE (m)"),
                             (axes[1], "region_height_mae_m", "whole-region height MAE (m)")]:
        for fam, color in FAMILY_COLORS.items():
            pts = [c for c in u if c["family"] == fam]
            if not pts:
                continue
            xs = [c["serialized_kb"] for c in pts]
            ys = [c[ykey] for c in pts]
            ax.scatter(xs, ys, s=46, color=color, label=fam, edgecolor="white", linewidth=0.5, zorder=3)
        # Pareto-optimal points (min size, min y)
        pts_sorted = sorted(u, key=lambda c: c["serialized_kb"])
        best = float("inf")
        pareto = []
        for c in pts_sorted:
            if c[ykey] < best:
                best = c[ykey]
                pareto.append(c)
        ax.plot([c["serialized_kb"] for c in pareto], [c[ykey] for c in pareto], "--", color="#444", lw=1.0, zorder=1)
        # annotate selected points: all non-evolution + evolution champions
        for c in u:
            if c["family"] == "Evolution (Pareto archive)" and not (c.get("recorded", {}).get("champions")):
                continue
            short = c["id"].replace("neural_baseline", "baseline").replace("symbolic_graph", "symbolic").replace("active_", "active:").replace("lod", "L")
            if c["family"] == "Evolution (Pareto archive)":
                short = "evo " + c["id"].replace("evo_", "")
            ax.annotate(short, (c["serialized_kb"], c[ykey]), textcoords="offset points", xytext=(4, 3), fontsize=6.2, color="#222")
        ax.set_xscale("log")
        ax.set_xlabel("serialized model size (KB, log scale)")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel + " vs model size (lower-left is better)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("All learned candidates on one evaluation protocol: accuracy vs serialised size (dashed = Pareto frontier per panel)", fontsize=9.5)
    save(fig, "fig_accuracy_size_all.png")


def fig_metrics_bars_all() -> None:
    u = load_unified()["candidates"]
    order = sorted(u, key=lambda c: float("nan") if c["heldout_height_mae_m"] is None else c["heldout_height_mae_m"])
    labels = []
    for c in order:
        nm = c["id"].replace("neural_baseline", "neural baseline").replace("symbolic_graph", "symbolic graph").replace("active_", "active ").replace("evo_", "evo ")
        labels.append(nm)
    colors = [FAMILY_COLORS[c["family"]] for c in order]
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 6.2), constrained_layout=True, sharey=True)
    y = np.arange(len(order))
    vals = [c["heldout_height_mae_m"] for c in order]
    axes[0].barh(y, vals, color=colors, height=0.72)
    axes[0].set_title("held-out height MAE (m) ↓")
    for i, v in enumerate(vals):
        axes[0].text(v + 4, i, f"{v:.0f}", va="center", fontsize=6.3)
    axes[1].barh(y, [c["heldout_height_rmse_m"] for c in order], color=colors, height=0.72)
    axes[1].set_title("held-out height RMSE (m) ↓")
    axes[2].barh(y, [c["serialized_kb"] for c in order], color=colors, height=0.72)
    axes[2].set_xscale("log")
    axes[2].set_title("serialized size (KB, log) ↓")
    for i, c in enumerate(order):
        axes[2].text(c["serialized_kb"] * 1.06, i, f"{c['serialized_kb']:.1f}", va="center", fontsize=6.0)
    inf = [c["inference_us_per_point"] if c["inference_us_per_point"] is not None else 0.01 for c in order]
    axes[3].barh(y, inf, color=colors, height=0.72)
    axes[3].set_xscale("log")
    axes[3].set_title("CPU inference (µs/point, log) ↓")
    for i, c in enumerate(order):
        if c["inference_us_per_point"] is not None:
            axes[3].text(c["inference_us_per_point"] * 1.08, i, f"{c['inference_us_per_point']:.2f}", va="center", fontsize=6.0)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=6.8)
    axes[0].invert_yaxis()
    for ax in axes:
        ax.grid(axis="x", alpha=0.25)
        ax.grid(axis="y", visible=False)
    handles = [Line2D([0], [0], marker="s", color="w", markerfacecolor=col, markersize=8, label=fam) for fam, col in FAMILY_COLORS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.035))
    fig.suptitle("Unified comparison of all 20 recorded candidates (same held-out block, same samples, same topology grid, same CPU benchmark)", fontsize=9.5)
    save(fig, "fig_metrics_bars_all.png")


def fig_training_baseline() -> None:
    h = read_json(RD / "baseline" / "history.json")
    val = [(r["step"], r["val_metric"]) for r in h if "val_metric" in r]
    tr = [(r["step"], r["total"], r.get("sdf"), r.get("eikonal")) for r in h if "total" in r]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.5), constrained_layout=True)
    axes[0].plot([s for s, _ in tr], [t for _, t, _, _ in tr], color="#1f5fa8", marker="o", ms=2.5, label="total loss")
    axes[0].plot([s for s, _, sdf, _ in tr], [sdf for _, _, sdf, _ in tr], color="#2f9e6e", marker="s", ms=2.2, label="SDF loss (normalised)")
    axes[0].plot([s for s, _, _, e in tr], [e for _, _, _, e in tr], color="#d9822b", marker="^", ms=2.2, label="Eikonal loss")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("gradient step")
    axes[0].set_ylabel("loss (log)")
    axes[0].set_title("Neural baseline training losses")
    axes[0].legend()
    axes[1].plot([s for s, _ in val], [v for _, v in val], color="#c94c4c", marker="o", ms=3.5, label="validation weighted MAE (held-out block)")
    best_s, best_v = min(val, key=lambda t: t[1])
    axes[1].scatter([best_s], [best_v], color="black", zorder=4, s=28)
    axes[1].annotate(f"best {best_v:.2f} m @ step {best_s}", (best_s, best_v), textcoords="offset points", xytext=(6, 6), fontsize=7)
    axes[1].set_xlabel("gradient step")
    axes[1].set_ylabel("validation weighted MAE (m)")
    axes[1].set_title("Validation curve and checkpoint selection")
    axes[1].legend(loc="upper right")
    save(fig, "fig_training_baseline.png")


def fig_transfer() -> None:
    b = read_json(RD / "baseline" / "metrics.json")
    cz = b["evaluation"].get("cross_region_zero_shot", {})
    ev = b["evaluation"]
    labels = ["in-region\nheld-out block"] + list(cz.keys())
    vals = [ev["samples_val"]["weighted_mae_m"]] + [cz[k]["mae_m"] for k in cz]
    colors = ["#1f5fa8"] + ["#c94c4c"] * len(cz)
    fig, ax = plt.subplots(figsize=(7.2, 3.3), constrained_layout=True)
    bars = ax.bar(labels, vals, color=colors)
    for b_, v in zip(bars, vals):
        ax.text(b_.get_x() + b_.get_width() / 2, v * 1.08, f"{v:.1f} m", ha="center", fontsize=7.5)
    ax.set_yscale("log")
    ax.set_ylabel("sample MAE (m, log scale)")
    ax.set_title("Baseline trained on madeira_central: in-region accuracy vs zero-shot transfer to other regions")
    ax.grid(axis="x", visible=False)
    save(fig, "fig_transfer.png")


def fig_evolution() -> None:
    evo = read_json(RD / "evolution" / "summary.json")
    u = load_unified()["candidates"]
    evo_rows = [c for c in u if c["family"] == "Evolution (Pareto archive)"]
    hist = evo["history"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.0), constrained_layout=True)
    ax = axes[0]
    g = [h["generation"] for h in hist]
    ax.plot(g, [h["best_val_mae_m"] for h in hist], marker="o", color="#1f5fa8", label="best val weighted MAE (m)")
    ax.set_xlabel("generation")
    ax.set_ylabel("best validation weighted MAE (m)", color="#1f5fa8")
    ax.tick_params(axis="y", labelcolor="#1f5fa8")
    ax2 = ax.twinx()
    ax2.plot(g, [h["archive_size"] for h in hist], marker="s", color="#c94c4c", label="Pareto archive size")
    ax2.plot(g, [h["population_diversity"] for h in hist], marker="^", color="#8e5bc4", label="structure diversity")
    ax2.set_ylabel("count")
    ax2.grid(False)
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=7)
    ax.set_title("Evolution progress (3 generations × 6 individuals, seed 7)")
    ax = axes[1]
    champs = evo.get("champions", {})
    champ_ids = {v["id"] for v in champs.values()}
    xs = [c["serialized_kb"] for c in evo_rows]
    ys = [c["heldout_height_mae_m"] for c in evo_rows]
    cs = [c["inference_us_per_point"] for c in evo_rows]
    sc = ax.scatter(xs, ys, c=cs, cmap="viridis", s=52, edgecolor="white", linewidth=0.5)
    fig.colorbar(sc, ax=ax, label="CPU inference (µs/point)")
    for c in evo_rows:
        tag = c["id"].replace("evo_", "")
        if c["id"].replace("evo_", "") in champ_ids:
            tag += " ★"
        ax.annotate(tag, (c["serialized_kb"], c["heldout_height_mae_m"]), textcoords="offset points", xytext=(4, 3), fontsize=6.5)
    ax.set_xlabel("serialized size (KB)")
    ax.set_ylabel("held-out block height MAE (m) — unified evaluation")
    ax.set_title("Pareto archive members (★ = named champion)")
    save(fig, "fig_evolution_monitor.png")


def fig_discovery() -> None:
    d = read_json(RD / "library" / "discovery_report.json")
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.3), constrained_layout=True)
    names = ["graph nodes", "graph parameters"]
    before = [d["nodes_before"], d["parameters_before"]]
    after = [d["nodes_after"], d["parameters_after"]]
    x = np.arange(len(names))
    w = 0.36
    axes[0].bar(x - w / 2, before, w, label="before discovery", color="#9aa3ad")
    axes[0].bar(x + w / 2, after, w, label="after discovery", color="#2f9e6e")
    for i in range(len(names)):
        axes[0].text(x[i] - w / 2, before[i] + 6, str(before[i]), ha="center", fontsize=7.5)
        axes[0].text(x[i] + w / 2, after[i] + 6, str(after[i]), ha="center", fontsize=7.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names)
    axes[0].set_ylabel("total across the 8 mined graphs")
    axes[0].set_title("Macro extraction: representation size before/after")
    axes[0].legend(fontsize=7)
    axes[0].grid(axis="x", visible=False)
    ax = axes[1]
    ax.axis("off")
    lines = [f"graphs mined: {d.get('graphs_considered')} (2 fitted grammar + 6 evolved)"]
    for a in d.get("accepted", []):
        lines += [
            f"accepted macro: {a['name']}",
            f"pattern: {a['pattern']}",
            f"occurrences: {a['occurrences']}   nodes saved: {a['nodes_saved']}",
            f"free macro parameters: {len(a['parameters'])}",
            f"max preservation difference: {a['max_preservation_diff_m']:.2e} m",
        ]
    if d.get("rejected"):
        lines.append(f"rejected candidates: {len(d['rejected'])} (e.g. {d['rejected'][0].get('reason', '')[:48]})")
    ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=7.4, family="monospace",
            bbox=dict(facecolor="#f3f6f9", edgecolor="#c5ced8", pad=6))
    ax.set_title("Primitive discovery summary")
    save(fig, "fig_discovery.png")


def fig_active_learning() -> None:
    a = read_json(RD / "active" / "metrics.json")
    fig, ax = plt.subplots(figsize=(7.2, 3.5), constrained_layout=True)
    for arm, color, marker in [("uniform", "#1f5fa8", "o"), ("adaptive", "#c94c4c", "s")]:
        h = a[arm]["history"]
        ax.plot([r["step"] for r in h], [r["val_weighted_mae_m"] for r in h], marker=marker, color=color, label=arm)
        ax.annotate(f"{h[-1]['val_weighted_mae_m']:.1f} m", (h[-1]["step"], h[-1]["val_weighted_mae_m"]),
                    textcoords="offset points", xytext=(-30, -12 if arm == "uniform" else 8), fontsize=7.5, color=color)
    ax.set_xlabel("cumulative gradient step (equal budget for both arms: 480 steps)")
    ax.set_ylabel("validation weighted MAE (m, held-out block)")
    ax.set_title(f"Active vs uniform sampling at equal budget — adaptive − uniform = {a['final_improvement_m']:+.2f} m ({100*a['final_improvement_fraction']:+.1f}%)")
    ax.legend()
    save(fig, "fig_active_learning.png")


def fig_lod() -> None:
    lod = read_json(RD / "lod" / "lod_report.json")
    u = {c["id"]: c for c in load_unified()["candidates"]}
    levels = lod["levels"]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 3.8), constrained_layout=True)
    ax = axes[0]
    rows = []
    for e in levels:
        key = f"lod{e['level']}_{e['name']}"
        c = u.get(key) or u.get(f"lod{e['level']}_{e['name']}")
        if c is None:
            # unified ids: lod0_full, lod1_high, ...
            c = u.get(f"lod{e['level']}_{e['name']}")
        rows.append((e, c))
    xs = [e["serialized_bytes"] / 1024.0 for e, _ in rows]
    ax.plot(xs, [c["heldout_height_rmse_m"] for _, c in rows if c], marker="o", color="#c94c4c", label="held-out height RMSE (m)")
    ax.plot(xs, [c["sample_weighted_mae_m"] for _, c in rows if c], marker="s", color="#1f5fa8", label="held-out sample weighted MAE (m)")
    ax.set_xscale("log")
    ax.set_xlabel("serialized TSLM size (KB, log; includes shared lod_levels manifest)")
    ax.set_ylabel("error (m)")
    ax.set_title("LoD ladder: accuracy vs model size")
    for (e, c), x in zip(rows, xs):
        if c:
            ax.annotate(f"L{e['level']}", (x, c["heldout_height_rmse_m"]), textcoords="offset points", xytext=(4, 4), fontsize=7.5)
    ax.legend(fontsize=7)
    ax = axes[1]
    x = np.arange(len(levels))
    crit = [e["critical_feature_preservation"] for e in levels]
    ax.bar(x - 0.2, crit, 0.38, color="#2f9e6e", label="critical feature preservation score")
    ax.bar(x + 0.2, [e["topology_preserved"] for e in levels], 0.38, color="#8e5bc4", label="topology preserved (1=yes)")
    for i, v in enumerate(crit):
        ax.text(i - 0.2, v + 0.02, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([f"L{e['level']}\n{e['name']}" for e in levels], fontsize=7)
    ax.set_ylim(0, 1.15)
    ax.set_title("LoD feature / topology preservation")
    ax.legend(loc="upper right", fontsize=7)
    ax.grid(axis="x", visible=False)
    save(fig, "fig_lod_ladder.png")


def fig_cave() -> None:
    c = read_json(RD / "cave" / "metrics.json")
    ref = c["reference_topology"]
    names = list(c["variants"].keys())
    colors = {"full": "#1f5fa8", "compressed": "#c94c4c"}
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.3), constrained_layout=True)
    panels = [
        ("sample MAE (m)", [c["variants"][n]["sample_mae_m"] for n in names], None, "geometric error (lower is better?)"),
        ("solid components", [c["variants"][n]["topology"]["components"] for n in names], ref["components"], "reference components"),
        ("tunnels / handles", [c["variants"][n]["topology"]["tunnels"] for n in names], ref["tunnels"], "reference tunnels"),
        ("thin passage open fraction", [c["variants"][n]["thin_passage_open_fraction_model"] for n in names], c["variants"][names[0]]["thin_passage_open_fraction_reference"], "reference open fraction"),
    ]
    for ax, (title, vals, refv, reflabel) in zip(axes, panels):
        bars = ax.bar(names, vals, color=[colors.get(n, "#777") for n in names])
        for b_, v in zip(bars, vals):
            ax.text(b_.get_x() + b_.get_width() / 2, v + (max(vals) * 0.02 if max(vals) > 0 else 0.05), f"{v:.2f}" if isinstance(v, float) else str(v), ha="center", fontsize=7.5)
        if refv is not None:
            ax.axhline(refv, color="black", ls="--", lw=1.1)
            ax.text(0.02, 0.97, f"{reflabel} = {refv}", transform=ax.transAxes, fontsize=6.8, va="top")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, max(max(vals), refv or 0) * 1.2 + 1e-9)
    fig.suptitle("SIMULATED cave volume (analytic union of capsules/ellipsoids; not measured data): geometric error vs topology", fontsize=9.3)
    save(fig, "fig_cave_topology.png")


def fig_vulkan() -> None:
    n = read_json(RD / "benchmark_native.json")
    bench = n.get("bench", {})
    rows = []
    for name in ["neural_baseline", "hybrid", "lod0_full", "lod1_high", "lod2_medium", "lod3_low", "lod4_minimal"]:
        b = bench.get(name, {})
        j = b.get("json") or {}
        vk = j.get("vulkan", {})
        if not vk.get("initialized"):
            continue
        cpu = j.get("cpu_neural_us_per_point") if j.get("kind") == "hybrid" else j.get("cpu_us_per_point")
        rows.append((name, cpu, vk.get("gpu_us_per_point"), vk.get("speedup_cpu_over_gpu"), vk.get("max_abs_diff_vs_cpu"), vk.get("device")))
    ll = (n.get("bench_baseline_llvmpipe", {}).get("json") or {}).get("vulkan", {})
    if ll.get("initialized"):
        rows.append(("baseline (llvmpipe)", ll.get("cpu_us_per_point") if "cpu_us_per_point" in ll else None,
                     ll.get("gpu_us_per_point"), ll.get("speedup_cpu_over_gpu"), ll.get("max_abs_diff_vs_cpu"), ll.get("device")))
        # cpu value for llvmpipe row lives in the bench json, look it up
        lj = (n.get("bench_baseline_llvmpipe", {}).get("json") or {})
        rows[-1] = ("baseline (llvmpipe)", lj.get("cpu_us_per_point"), ll.get("gpu_us_per_point"), ll.get("speedup_cpu_over_gpu"), ll.get("max_abs_diff_vs_cpu"), ll.get("device"))
    labels = [r[0].replace("neural_baseline", "baseline").replace("lod", "L").replace("_", " ") for r in rows]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 3.9), constrained_layout=True)
    ax = axes[0]
    ax.bar(x - 0.2, [r[1] for r in rows], 0.38, color="#1f5fa8", label="native CPU (C++/Python)")
    ax.bar(x + 0.2, [r[2] for r in rows], 0.38, color="#2f9e6e", label="Vulkan compute (RADV)")
    for i, r in enumerate(rows):
        ax.text(i + 0.2, r[2] * 1.18, f"{r[3]:.1f}×", ha="center", fontsize=6.8)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=6.8)
    ax.set_ylabel("µs per point (log)")
    ax.set_title("CPU vs Vulkan inference time")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    diffs = [r[4] for r in rows]
    ax.bar(x, diffs, color="#8e5bc4")
    ax.axhline(1e-2, color="#c94c4c", ls="--", lw=1.1)
    ax.text(0.01, 0.96, "documented tolerance 1e-2 m", transform=ax.transAxes, fontsize=6.8, color="#c94c4c", va="top")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=6.8)
    ax.set_ylabel("max |GPU − CPU| (m, log)")
    ax.set_title("Vulkan numerical parity vs CPU reference")
    ax.grid(axis="x", visible=False)
    ax = axes[2]
    par = n.get("python_cpp_parity", {})
    pnames = list(par.keys())
    pvals = [par[k].get("max_abs_diff", 0.0) for k in pnames]
    ax.bar(pnames, pvals, color="#d9822b")
    for i, v in enumerate(pvals):
        ax.text(i, v * 1.15, f"{v:.1e} m", ha="center", fontsize=7)
    ax.axhline(1e-2, color="#c94c4c", ls="--", lw=1.1)
    ax.set_yscale("log")
    ax.set_ylabel("max |C++ − Python| (m, log)")
    ax.set_title("Native C++ runtime vs Python reference evaluator")
    ax.grid(axis="x", visible=False)
    save(fig, "fig_vulkan_perf.png")


def copy_studio_images() -> None:
    for src, dst in [(RD / "studio" / "compare" / "comparison.png", "fig_studio_comparison.png"),
                     (RD / "studio" / "dashboard" / "dashboard.png", "fig_studio_dashboard.png"),
                     (RD / "studio" / "compare" / "view_octree_lod0.png", "fig_octree_lattice.png")]:
        if src.exists():
            shutil.copy2(src, FIG / dst)
            print("copied:", src.name, "->", dst)


def main() -> int:
    t0 = time.perf_counter()
    fig_regions()
    fig_baseline_error_maps()
    fig_accuracy_size_all()
    fig_metrics_bars_all()
    fig_training_baseline()
    fig_transfer()
    fig_evolution()
    fig_discovery()
    fig_active_learning()
    fig_lod()
    fig_cave()
    fig_vulkan()
    copy_studio_images()
    print(f"all figures written in {time.perf_counter()-t0:.1f}s -> {FIG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
