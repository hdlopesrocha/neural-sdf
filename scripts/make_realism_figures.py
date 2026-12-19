#!/usr/bin/env python3
"""Generate report figures from recorded realism/benchmark artefacts."""
from __future__ import annotations
import json
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> int:
    rp = ROOT / "results/realism_controlled/controlled_comparison.json"
    if rp.exists():
        d = json.loads(rp.read_text())
        names = list(d["results"].keys())
        labels = [n.split("_")[0] + "\n" + "_".join(n.split("_")[1:])[:16] for n in names]
        val = [d["results"][n]["validation_samples"]["weighted_mae_m"] for n in names]
        hm = [d["results"][n]["heightfield_val_block"]["height_mae_m"] for n in names]
        rmse = [d["results"][n]["heightfield_val_block"]["height_rmse_m"] for n in names]
        feat = [d["results"][n]["feature_preservation"]["mean_critical_feature_preservation"] or 0.0 for n in names]
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
        x = np.arange(len(names))
        axes[0].bar(x - 0.2, hm, width=0.4, label="held-out height MAE (m)")
        axes[0].bar(x + 0.2, rmse, width=0.4, label="height RMSE (m)")
        axes[0].set_xticks(x); axes[0].set_xticklabels(labels, fontsize=7)
        axes[0].set_title("Real 30 m DEM controlled comparison (350 steps)"); axes[0].legend(fontsize=7); axes[0].grid(alpha=0.25, axis="y")
        axes[1].bar(x, val)
        axes[1].set_xticks(x); axes[1].set_xticklabels(labels, fontsize=7)
        axes[1].set_title("Held-out validation sample weighted MAE (m)"); axes[1].grid(alpha=0.25, axis="y")
        axes[2].bar(x, feat, color="tab:green")
        axes[2].set_xticks(x); axes[2].set_xticklabels(labels, fontsize=7)
        axes[2].set_title("Mean critical-feature preservation fraction"); axes[2].grid(alpha=0.25, axis="y")
        fig.tight_layout(); fig.savefig(OUT / "realism_comparison.png", dpi=130); plt.close(fig)
        # sizes/inference
        sizes = [d["results"][n].get("serialized_bytes", 0) / 1024.0 for n in names]
        fig, ax = plt.subplots(figsize=(8, 3.8))
        ax.bar(x, sizes)
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7); ax.set_ylabel("TSLM size (KiB)")
        ax.set_title("Serialized model size"); ax.grid(alpha=0.25, axis="y")
        fig.tight_layout(); fig.savefig(OUT / "realism_model_sizes.png", dpi=130); plt.close(fig)
    lp = ROOT / "results/realism_controlled/lod_validation_report.json"
    if lp.exists():
        ld = json.loads(lp.read_text())
        tr = ld.get("transitions", {}).get("0->1", {})
        levels = sorted(ld.get("levels", {}).keys(), key=int)
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        if levels:
            vals = [ld["levels"][k]["height_mae_m"] for k in levels]
            ax.bar(["teacher (level 0)", "distilled student (level 1)"], vals, color=["#4c78a8", "#f58518"])
            ax.set_ylabel("height MAE vs reference (m)")
            ax.set_title("LoD validation: per-level height error (controlled run)")
        fig.tight_layout(); fig.savefig(OUT / "lod_validation_levels.png", dpi=130); plt.close(fig)
    bp = ROOT / "results/raymarch_benchmark.json"
    if bp.exists():
        b = json.loads(bp.read_text())
        rows = []
        for res, cfgs in b.get("cpu", {}).items():
            for name, r in cfgs.items():
                rows.append((f"CPU {name}\n{res}", r.get("avg_ms", 0)))
        for res, cfgs in b.get("gpu", {}).items():
            for name, r in cfgs.items():
                if "error" in r: continue
                rows.append((f"Vulkan {name}\n{res}", r.get("avg_ms", 0)))
        fig, ax = plt.subplots(figsize=(10, 4.4))
        ax.bar(np.arange(len(rows)), [max(r[1], 1e-3) for r in rows], color=["#f58518" if "Vulkan" in r[0] else "#4c78a8" for r in rows])
        ax.set_yscale("log")
        ax.set_xticks(np.arange(len(rows))); ax.set_xticklabels([r[0] for r in rows], fontsize=6)
        ax.set_ylabel("mean frame time (ms, log scale)")
        ax.set_title("Ray-marching benchmark (planar neural fixture, 400 max steps)")
        ax.grid(alpha=0.25, axis="y")
        fig.tight_layout(); fig.savefig(OUT / "raymarch_benchmark.png", dpi=130); plt.close(fig)
    # copy selected visual artifacts into docs/figures for reports
    for src, dst in [
        (ROOT / "results/realism_controlled/dataset_quality/feature_aware_train_sample_density.png", "dataset_feature_sample_density.png"),
        (ROOT / "renders/realism_terrain/studio_compare/sample_density.png", "studio_sample_density.png"),
        (ROOT / "renders/realism_terrain/studio_compare/sample_uncertainty.png", "studio_sample_uncertainty.png"),
        (ROOT / "renders/realism_terrain/studio_compare/lod_boundaries.png", "studio_lod_boundaries.png"),
    ]:
        if src.exists():
            shutil.copy2(src, OUT / dst)
    print("figures written to", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
