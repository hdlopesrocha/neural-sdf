"""Temporal terrain dataset with explicit provenance (measured / derived /
simulated).  Historical observations are used only when actually supplied;
simulated process sequences are always labelled simulated and never presented
as measured history.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .groundtruth import SampleSet, domain_box_for_heightfield, heightfield_ground_truth
from .raster import Heightfield

VALID_TEMPORAL_PROVENANCE = ("measured", "derived", "simulated")


class TemporalTerrainDataset:
    def __init__(self, snapshots: Sequence[Heightfield], times: Sequence[float],
                 provenances: Sequence[str], *, region_id: str = "temporal_region",
                 metadata: dict[str, Any] | None = None, description: str = ""):
        if len(snapshots) < 2:
            raise ValueError("temporal dataset requires at least two snapshots")
        if len(times) != len(snapshots) or len(provenances) != len(snapshots):
            raise ValueError("snapshots, times and provenances must have equal length")
        ts = np.asarray(times, dtype=np.float64)
        if np.any(~np.isfinite(ts)) or np.any(np.diff(ts) <= 0):
            raise ValueError("times must be finite and strictly increasing")
        ref = snapshots[0]
        for i, hf in enumerate(snapshots):
            if hf.data.shape != ref.data.shape or hf.epsg != ref.epsg or abs(hf.pixel_size - ref.pixel_size) > 1e-9:
                raise ValueError(f"snapshot {i} grid/CRS/pixel size mismatch")
            if abs(hf.origin_e - ref.origin_e) > 1e-6 or abs(hf.origin_n - ref.origin_n) > 1e-6:
                raise ValueError(f"snapshot {i} origin mismatch; co-register explicitly")
        provs = [str(p) for p in provenances]
        for p in provs:
            if p not in VALID_TEMPORAL_PROVENANCE:
                raise ValueError(f"invalid temporal provenance {p!r}; expected one of {VALID_TEMPORAL_PROVENANCE}")
        self.snapshots = list(snapshots)
        self.times = ts.tolist()
        self.provenances = provs
        self.region_id = region_id
        self.metadata = dict(metadata or {})
        self.description = description
        vrefs = {str(hf.metadata.get("vertical_reference", "unknown")) for hf in snapshots}
        if len(vrefs) > 1:
            raise ValueError(f"snapshots use different vertical references: {sorted(vrefs)}; convert explicitly")
        self.vertical_reference = sorted(vrefs)[0]
        self.provenance_mixed = len(set(provs)) > 1
        self.measured_historical = all(p == "measured" for p in provs)
        # shared domain bounds across all snapshots (used by distillation/export)
        from .groundtruth import domain_box_for_heightfield as _dbox
        dmin0, dmax0 = _dbox(ref)
        for hf in snapshots[1:]:
            a, b = _dbox(hf)
            dmin0 = np.minimum(dmin0, a); dmax0 = np.maximum(dmax0, b)
        self._domain_bounds = (dmin0, dmax0)

    @classmethod
    def from_checkpoint_files(cls, paths: Sequence[str | Path], times: Sequence[float],
                              provenances: Sequence[str], **kwargs: Any) -> "TemporalTerrainDataset":
        snaps = [Heightfield.load(p) for p in paths]
        return cls(snaps, times, provenances, **kwargs)

    @classmethod
    def from_raster_files(cls, paths: Sequence[str | Path], times: Sequence[float],
                          provenances: Sequence[str], *, epsg: int,
                          bounds: tuple[float, float, float, float], pixel_size: float,
                          resampling: str = "bilinear",
                          vertical_references: Sequence[str] | None = None,
                          max_nodata_fraction: float = 0.8,
                          region_id: str = "temporal_region",
                          metadata: dict[str, Any] | None = None) -> "TemporalTerrainDataset":
        """Load a co-registered multi-epoch raster sequence via explicit GDAL warp.

        Each path (e.g. GeoTIFF/VRT readable by GDAL) is warped to the same
        target ``epsg``/``bounds``/``pixel_size`` grid with the same resampling
        rule; source paths and transformation are recorded.  Per-snapshot
        provenance labels are mandatory, vertical references must match (or
        be explicitly converted before loading), and excessive nodata coverage
        is rejected rather than silently filled.
        """
        from .raster import warp_to_heightfield
        if len(paths) != len(times) or len(paths) != len(provenances):
            raise ValueError("paths, times and provenances must have equal length")
        if len(paths) < 2:
            raise ValueError("temporal dataset requires at least two raster epochs")
        if vertical_references is not None and len(vertical_references) != len(paths):
            raise ValueError("vertical_references must match paths length or be None")
        snaps = []
        recorded = []
        for i, (p, prov) in enumerate(zip(paths, provenances)):
            p = Path(p)
            if not p.exists():
                raise FileNotFoundError(p)
            vref = (str(vertical_references[i]) if vertical_references is not None
                    else "unknown (verify source raster vertical datum)")
            hist = [f"GDAL warp {p.name} -> EPSG:{int(epsg)} bounds {list(bounds)} pixel {float(pixel_size)} resampling {resampling}"]
            hf = warp_to_heightfield(
                [str(p)], int(epsg), tuple(float(v) for v in bounds), float(pixel_size),
                resampling=str(resampling), source_id=f"temporal_epoch:{i}:{p.stem}",
                metadata={"temporal_epoch_index": i, "temporal_time": float(times[i]),
                          "temporal_provenance_declared": str(prov),
                          "vertical_reference": vref,
                          "transformation_history": hist,
                          "source_raster_path": str(p)})
            arr = np.asarray(hf.data, dtype=np.float64)
            finite_frac = float(np.isfinite(arr).mean()) if arr.size else 0.0
            if finite_frac < 1.0 - float(max_nodata_fraction):
                raise ValueError(f"epoch {i} ({p.name}) has nodata fraction {1.0 - finite_frac:.3f} exceeding limit {max_nodata_fraction}")
            hf.metadata = {**hf.metadata, "provenance": str(prov), "source_file": str(p)}
            snaps.append(hf)
            recorded.append({"epoch": i, "path": str(p), "time": float(times[i]),
                             "provenance": str(prov), "finite_fraction": finite_frac,
                             "transformation_history": hist, "vertical_reference": vref})
        meta = dict(metadata or {})
        meta["raster_loading"] = {"method": "GDAL warp_to_heightfield",
                                  "epsg": int(epsg), "bounds": [float(v) for v in bounds],
                                  "pixel_size_m": float(pixel_size), "resampling": str(resampling),
                                  "epochs": recorded}
        return cls(snaps, times, provenances, region_id=region_id, metadata=meta)

    @classmethod
    def from_process_sequence(cls, sequence, **kwargs: Any) -> "TemporalTerrainDataset":
        snaps = [sequence.to_heightfield(i) for i in range(len(sequence.snapshots))]
        provs = ["simulated"] * len(snaps)
        meta = dict(kwargs.pop("metadata", {}) or {})
        meta.update({"process": sequence.process_name, "process_config": sequence.config,
                     "process_budgets": sequence.budgets,
                     "source_note": "simulated evolution sequence; not a measured historical reconstruction"})
        return cls(snaps, sequence.times, provs, region_id=sequence.region_id, metadata=meta, **kwargs)

    def subset(self, indices: Sequence[int]) -> "TemporalTerrainDataset":
        idx = list(indices)
        return TemporalTerrainDataset([self.snapshots[i] for i in idx], [self.times[i] for i in idx],
                                      [self.provenances[i] for i in idx], region_id=self.region_id,
                                      metadata=dict(self.metadata), description=self.description)

    def change_metrics(self, index_a: int = 0, index_b: int = -1) -> dict[str, Any]:
        a = np.asarray(self.snapshots[index_a].data, dtype=np.float64)
        b = np.asarray(self.snapshots[index_b].data, dtype=np.float64)
        valid = np.isfinite(a) & np.isfinite(b)
        if not valid.any():
            return {"valid_cells": 0}
        d = b - a
        dt = float(self.times[index_b] - self.times[index_a])
        return {
            "provenance_a": self.provenances[index_a], "provenance_b": self.provenances[index_b],
            "dt": dt, "valid_cells": int(valid.sum()),
            "mean_change_m": float(np.mean(d[valid])), "mean_abs_change_m": float(np.mean(np.abs(d[valid]))),
            "rms_change_m": float(np.sqrt(np.mean(d[valid] ** 2))),
            "volume_change_m3": float(np.sum(d[valid]) * self.snapshots[0].pixel_size ** 2),
            "net_erosion_fraction": float(np.mean(d[valid] < 0)),
            "note": "measured change accuracy requires measured epochs; simulated epochs report simulated change only",
        }

    def to_sample_sets(self, counts: dict[str, int] | None = None, *, seed: int = 0) -> list[SampleSet]:
        c = {"surface": 60, "near": 35, "interior": 12, "exterior": 12, "uniform": 12}
        c.update(counts or {})
        out = []
        for i, (hf, t, prov) in enumerate(zip(self.snapshots, self.times, self.provenances)):
            s = heightfield_ground_truth(hf, self.region_id, "train",
                                         n_surface=int(c["surface"]), n_near=int(c["near"]),
                                         n_interior=int(c["interior"]), n_exterior=int(c["exterior"]),
                                         n_uniform=int(c["uniform"]), seed=int(seed) + i,
                                         near_band_m=max(2.0 * hf.pixel_size, 2.0), max_valid_fraction=0.9)
            s.provenance = np.full(len(s), prov, dtype=s.provenance.dtype)
            dmin, dmax = domain_box_for_heightfield(hf) if self._domain_bounds is None else self._domain_bounds
            s.metadata.update({"time": float(t), "temporal_provenance": prov,
                               "domain_min": list(map(float, dmin)),
                               "domain_max": list(map(float, dmax)),
                               "temporal_dataset_region": self.region_id,
                               "provenance_mixed": self.provenance_mixed,
                               "measured_historical": self.measured_historical,
                               "note": "simulated snapshots must not be interpreted as measured historical terrain"})
            out.append(s)
        return out

    def to_temporal_batches(self, counts: dict[str, int] | None = None, *, seed: int = 0) -> list[dict[str, Any]]:
        sets = self.to_sample_sets(counts, seed=seed)
        batches = []
        for s, t, prov in zip(sets, self.times, self.provenances):
            batches.append({"points": s.points, "targets": s.targets, "time": float(t),
                            "weights": s.weights().astype(np.float64),
                            "field_class": np.asarray(s.field_class, dtype=str),
                            "eikonal_weight": s.eikonal_weight.astype(np.float64),
                            "provenance": prov, "provenance_kind": "simulated" if prov == "simulated" else prov,
                            "sample_set": s})
        return batches

    def manifest(self) -> dict[str, Any]:
        return {
            "region_id": self.region_id, "times": self.times, "provenances": self.provenances,
            "measured_historical": self.measured_historical, "provenance_mixed": self.provenance_mixed,
            "vertical_reference": self.vertical_reference,
            "snapshots": [{"index": i, "time": self.times[i], "provenance": self.provenances[i],
                           "metadata": self.snapshots[i].metadata} for i in range(len(self.snapshots))],
            "metadata": self.metadata,
            "note": "temporal provenance labels preserved; simulated history is clearly separated from measured observations",
        }
