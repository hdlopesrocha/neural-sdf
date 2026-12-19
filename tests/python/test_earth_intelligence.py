"""Tests for the Earth Intelligence extension:

multimodal provenance / land--ocean / conditioning, Natural Process Learning
simulations and budgets, conditioned hierarchical model + FiLM gates + masked
multi-task heads, 4-D temporal model/dataset, spectral analysis/metrics/loss,
Naturalness Score, generative conditional VAE, natural feature discovery,
geological causal graph and layered subsurface / separate water semantics.
"""

from __future__ import annotations

import copy
import json
import math
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from terrain_learning.autodiff import tensor as T
from terrain_learning.config import ProjectPaths
from terrain_learning.datasets.conditioning import (
    attach_conditioning, build_conditioned_samples_from_heightfield, geomorphology_task_targets,
)
from terrain_learning.datasets.geomorphology import dinf_flow_routing, extract_hydrology
from terrain_learning.datasets.groundtruth import SampleSet, domain_box_for_heightfield, heightfield_ground_truth
from terrain_learning.datasets.multimodal import (
    ConditioningProvider, LAND_OCEAN_CLASSES, LandOceanField, LayerMetadata, MultimodalTerrainDataset,
    ProvenanceError, load_raster_array, required_provenance,
)
from terrain_learning.datasets.raster import Heightfield, gdal_available
from terrain_learning.datasets.registry import default_registry, load_registry, validate_registry
from terrain_learning.datasets.temporal import TemporalTerrainDataset
from terrain_learning.evaluation.naturalness import (
    COMPONENT_NAMES, NaturalnessConfig, evaluate_naturalness, naturalness_from_model_surface,
    temporal_consistency_metrics,
)
from terrain_learning.evaluation.objectives import measure_model_naturalness
from terrain_learning.evaluation.transfer import few_shot_adapt
from terrain_learning.lod.hierarchy import (
    spatial_feature_sample_weights, spatial_importance_from_heightfield, spatial_lod_policy_summary,
)
from terrain_learning.evolution.engine import SUPPORTED_OBJECTIVES, EvolutionEngine
from terrain_learning.evolution.genome import Genome
from terrain_learning.geology.causal import (
    CausalGraph, default_geological_causal_graph, evaluate_causal_interventions,
    run_causal_intervention,
)
from terrain_learning.geology.subsurface import GeologicalLayer, LayeredSubsurfaceModel, SeparateWaterField
from terrain_learning.models.conditioned import (
    ConditionedHierarchicalNeuralSdf, conditioned_snapshot_teacher, distill_conditioned_snapshot,
)
from terrain_learning.models.generative import (
    CONDITION_NAMES, ConditionalVAE, ConditionalVAEConfig, LANDSCAPE_PRESETS, PRESET_NAMES,
    build_conditional_patch_dataset, condition_vector, dft_spectral_loss_tensor,
    evaluate_conditional_generation, generate_synthetic_landscape, generated_sample_set,
    load_conditional_vae, save_conditional_vae, synthetic_patch_heightfield,
    train_conditional_vae, _dft_basis,
)
from terrain_learning.models.multitask import MultiTaskConditionedSDF, default_task_specs
from terrain_learning.models.neural_sdf import NeuralSdf, merge_neural_config
from terrain_learning.models.temporal import (
    TemporalNeuralSdf, distill_temporal_snapshot, evaluate_temporal_snapshots,
    snapshot_teacher, train_temporal_sdf,
)
from terrain_learning.natural_features import (
    ContrastiveProjection, FeatureDiscoveryIndex, augment_patch, build_embedding_matrix,
    extract_heightfield_patches, info_nce_loss, patch_descriptor,
)
from terrain_learning.processes.npl import (
    ProcessSequence, generate_process_dataset, simulate_coastal_evolution,
    simulate_karst_dissolution, simulate_landscape_evolution, simulate_volcanic_cone,
    tectonic_uplift_field,
)
from terrain_learning.spectral import (
    SpectralLossConfig, compute_spectral_loss, directional_power_spectrum,
    fractal_dimension_estimate, multi_scale_variogram, radial_power_spectrum,
    scale_dependent_roughness, spectral_similarity, structure_tensor_analysis,
    wavelet_energies,
)
from terrain_learning.training.losses import LossConfig, compute_losses
from terrain_learning.training.sampler import Sampler
from terrain_learning.training.trainer import Trainer, sample_val_metric

REAL_DATA = (ProjectPaths().cache_dir / "processed" / "madeira_central.tslh").exists()


def _synthetic_hf(w=24, h=24, px=5.0, seed=0, vertical="MSL", provenance="synthetic"):
    xs = (np.arange(w) + 0.5) * px
    zs = (np.arange(h) + 0.5) * px
    X, Z = np.meshgrid(xs, zs)
    rng = np.random.default_rng(seed)
    H = 30.0 + 0.15 * X + 5.0 * np.sin(X / max(4 * px, 1.0)) * np.cos(Z / max(5 * px, 1.0)) + \
        8.0 * np.exp(-((X - 0.55 * w * px) ** 2 + (Z - 0.5 * h * px) ** 2) / (2 * (0.18 * w * px) ** 2))
    H = H + rng.normal(0, 0.05, (h, w))
    meta = {"source_id": f"synthetic_test_seed{seed}", "provenance": provenance,
            "synthetic": provenance == "synthetic", "vertical_reference": vertical,
            "licence": "project-generated synthetic", "data_type": "simulated_DEM"}
    return Heightfield(w, h, 0.0, h * px, px, 3763, H.astype(np.float32), meta)


def _prov(name="layer", **kw):
    d = dict(
        name=name, source="test source", version="1.0", licence="CC-BY-4.0", crs="EPSG:3763",
        vertical_reference="MSL", resolution_m=5.0, acquisition_date="2026-01-01",
        temporal_coverage=None, uncertainty_m=1.0, transformation_history=["unit test"],
        provenance_kind="measured", role="conditioning_numeric", units="m",
    )
    d.update(kw)
    return required_provenance(**d)


class TestMultimodalProvenanceAndLandOcean(unittest.TestCase):
    def test_provenance_contract_and_layer_quality_checks(self):
        with self.assertRaises(ProvenanceError):
            _prov(licence="")
        with self.assertRaises(ProvenanceError):
            _prov(provenance_kind="made_up")
        with self.assertRaises(ProvenanceError):
            _prov(role="not_a_role")
        with self.assertRaises(ProvenanceError):
            _prov(resolution_m=0.0)
        with self.assertRaises(ProvenanceError):
            _prov(uncertainty_m=-1.0)
        hf = _synthetic_hf()
        ds = MultimodalTerrainDataset(hf, "test")
        arr = np.full((hf.height, hf.width), 0.5, dtype=np.float32)
        # shape mismatch rejected
        with self.assertRaises(ValueError):
            ds.add_array_layer(np.zeros((hf.height + 1, hf.width)), _prov("bad_shape"))
        # CRS mismatch rejected
        with self.assertRaises(ValueError):
            ds.add_array_layer(arr, _prov("bad_crs", crs="EPSG:4326"))
        # vertical reference mismatch rejected unless explicitly allowed
        with self.assertRaises(ValueError):
            ds.add_array_layer(arr, _prov("bad_v", role="land_elevation", vertical_reference="EGM2008"))
        layer = ds.add_array_layer(arr, _prov("bad_v", role="land_elevation", vertical_reference="EGM2008"),
                                   allow_vertical_reference_mismatch=True)
        self.assertEqual(len(ds.layers), 1)
        # resolution mismatch rejected unless allowed
        with self.assertRaises(ValueError):
            ds.add_array_layer(arr, _prov("bad_res", resolution_m=10.0))
        ds.add_array_layer(arr, _prov("bad_res", resolution_m=10.0), allow_resolution_mismatch=True)
        # duplicate name rejected
        with self.assertRaises(ValueError):
            ds.add_array_layer(arr, _prov("bad_v"))
        # conflicting duplicate elevation layer appears in quality report
        ds.add_array_layer(arr * 2.0, _prov("land_alt", role="land_elevation"), name="land_alt")
        rep = ds.quality_report()
        self.assertTrue(any(i["code"] == "vertical_reference_mismatch" for i in rep["issues"]))
        self.assertIn("conflicts", rep)
        self.assertGreater(rep["conflicts"]["bad_v vs land_alt"]["overlap_cells"], 0)
        # naive constructed layer with wrong shape could be caught by quality? construct direct
        self.assertTrue(ds.check_spatial_leakage([0, 0, 50, 50], [60, 0, 110, 50], buffer_m=30)["leakage"])
        self.assertFalse(ds.check_spatial_leakage([0, 0, 50, 50], [60, 0, 110, 50], buffer_m=5)["leakage"])
        self.assertTrue(ds.check_spatial_leakage([0, 0, 50, 50], [80, 0, 110, 50], buffer_m=40)["leakage"])
        # synthetic provenance provenance enforcement for synthetic helper
        with self.assertRaises(ProvenanceError):
            ds.add_synthetic_layer("syn", arr, _prov("syn", provenance_kind="measured"))
        with tempfile.TemporaryDirectory() as td:
            p = ds.save_manifest(Path(td) / "manifest.json")
            m = json.loads(p.read_text())
            self.assertEqual(m["name"], "test")
            self.assertIn("layers", m)
            self.assertIn("quality", m)
            self.assertIn("measured_vs_synthetic", m["distinctions"])

    def test_conditioning_provider_and_layer_loaders(self):
        hf = _synthetic_hf(w=30, h=30, px=5.0)
        ds = MultimodalTerrainDataset(hf, "conditioned")
        rng = np.random.default_rng(0)
        precip = rng.uniform(0.0, 1.0, (hf.height, hf.width)).astype(np.float32)
        precip[:3, :] = np.nan  # missing data must not be fabricated
        ds.add_array_layer(precip, required_provenance(
            name="precip", source="synthetic climate prior", version="1", licence="project-generated",
            crs="EPSG:3763", vertical_reference="n/a", resolution_m=5.0, acquisition_date="2026-01-01",
            temporal_coverage=None, uncertainty_m=0.2, transformation_history=["synthetic test"],
            provenance_kind="synthetic", role="conditioning_numeric", units="normalised"))
        lc = np.zeros((hf.height, hf.width), dtype=np.float32)
        lc[:, : hf.width // 2] = 0.0; lc[:, hf.width // 2:] = 1.0; lc[2, 2] = np.nan
        ds.add_array_layer(lc, required_provenance(
            name="landcover", source="synthetic class prior", version="1", licence="project-generated",
            crs="EPSG:3763", vertical_reference="n/a", resolution_m=5.0, acquisition_date="2026-01-01",
            temporal_coverage=None, uncertainty_m=None, transformation_history=["synthetic test"],
            provenance_kind="synthetic", role="conditioning_categorical", units="class_id",
            extra={"categories": ["forest", "shrub"]}), categories=["forest", "shrub"])
        provider = ConditioningProvider.from_dataset(ds)
        self.assertGreaterEqual(provider.numeric_dim, 10)  # derived geometry + precip
        self.assertEqual(provider.categorical_cardinalities, [2])
        pts = np.array([[10.0, 20.0, 10.0], [100.0, 20.0, 10.0], [70.0, 20.0, 70.0], [5.0, 20.0, 5.0]])
        batch = provider.sample(pts)
        self.assertEqual(batch.numeric.shape, (4, provider.numeric_dim))
        self.assertEqual(batch.categorical.shape, (4, 1))
        j = provider.numeric_names.index("precip")
        self.assertFalse(batch.valid[3, j])  # near missing northern rows
        self.assertEqual(batch.numeric[3, j], 0.0)
        jcat = provider.categorical_names.index("landcover")
        self.assertEqual(batch.categorical[batch.categorical_valid[:, jcat], jcat].max(), 1)
        # missing categorical cell maps to -1 and invalid
        # npz / TSLH loaders
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "arr.npy"
            np.save(p, precip)
            hf2, _ = load_raster_array(p, grid=hf)
            np.testing.assert_allclose(hf2.data, precip, equal_nan=True)
            with self.assertRaises(ValueError):
                load_raster_array(p)
            p2 = Path(td) / "bad.xyz"; p2.write_text("x")
            with self.assertRaises(ValueError):
                load_raster_array(p2, grid=hf)
            tslh = Path(td) / "layer.tslh"; hf.save(tslh)
            loaded, _ = load_raster_array(tslh)
            np.testing.assert_allclose(loaded.data, hf.data)

    def test_land_ocean_continuous_field_and_separate_water(self):
        w = h = 24; px = 10.0
        xs = (np.arange(w) + 0.5) * px; zs = (np.arange(h) + 0.5) * px
        X, Z = np.meshgrid(xs, zs)
        # land valid and positive west of x~140m, descending toward coast
        land_elev = np.maximum(0.0, (140.0 - X) / 10.0) + 0.15  # at x=5: 13.65 m; at x=135: 0.65 m
        land_data = np.where(X < 140.0, land_elev, np.nan).astype(np.float32)
        land = Heightfield(w, h, 0.0, h * px, px, 3763, land_data,
                           {"vertical_reference": "MSL", "source_id": "synthetic_land"})
        # bathy depths positive downward east of x~140m, shallow to deep
        depth = 10.0 + np.maximum(0.0, X - 140.0) * 35.0  # 140->10m, 145->185m, 150->360m, 205->2285m
        bathy_data = np.where(X >= 140.0, depth, np.nan).astype(np.float32)
        bathy = Heightfield(w, h, 0.0, h * px, px, 3763, bathy_data,
                            {"vertical_reference": "MSL", "source_id": "synthetic_bathymetry_prior"})
        lof = LandOceanField(land, bathy, bathymetry_units="depth_m", sea_level_m=0.0,
                             intertidal_half_band_m=2.0, nearshore_max_depth_m=200.0,
                             shelf_max_depth_m=400.0, slope_max_depth_m=2000.0)
        solid_land = lof.solid_elevation(np.array([10.0]), np.array([10.0]))[0]
        self.assertGreater(solid_land, 10.0)
        solid_deep = lof.solid_elevation(np.array([205.0]), np.array([10.0]))[0]
        self.assertAlmostEqual(solid_deep, -2285.0, delta=60.0)
        # classification across land -> beach -> nearshore -> shelf -> slope -> deep ocean
        xs_test = np.array([10.0, 135.0, 145.0, 150.0, 165.0, 205.0])
        cls = lof.classify_points(xs_test, np.full_like(xs_test, 10.0))
        self.assertEqual(list(cls), ["land", "beach_intertidal", "nearshore", "continental_shelf",
                                     "continental_slope", "deep_ocean"])
        self.assertTrue(set(cls).issubset(set(LAND_OCEAN_CLASSES)))
        # approximate SDF sign above/below solid
        h_at = lof.solid_elevation(np.array([80.0]), np.array([80.0]))[0]
        pts = np.array([[80.0, h_at + 10.0, 80.0], [80.0, h_at - 10.0, 80.0]])
        sdf = lof.approx_sdf(pts)
        self.assertGreater(sdf[0], 0.0); self.assertLess(sdf[1], 0.0)
        # separate water surface vs seabed
        ws_deep = lof.water_surface_elevation(np.array([205.0]), np.array([10.0]))[0]
        ws_land = lof.water_surface_elevation(np.array([10.0]), np.array([10.0]))[0]
        self.assertAlmostEqual(ws_deep, 0.0); self.assertTrue(np.isnan(ws_land))
        self.assertLess(solid_deep, ws_deep)
        zs_sum = lof.zone_summary(nx=32, nz=32)
        self.assertTrue(zs_sum["water_surface_separate"])
        self.assertGreater(zs_sum["classes"]["deep_ocean"], 0)
        self.assertGreater(zs_sum["classes"]["land"], 0)
        solid_hf, meta = lof.to_solid_heightfield()
        self.assertEqual(meta["role"], "solid_land_ocean_elevation")
        self.assertTrue(meta["water_surface_separate"])
        with self.assertRaises(ValueError):
            LandOceanField(land, bathy, bathymetry_units="bad")
        with self.assertRaises(ValueError):
            LandOceanField(land, bathy, nearshore_max_depth_m=500.0, shelf_max_depth_m=200.0)

    def test_registry_catalogue_entries_are_honest(self):
        m = load_registry()
        self.assertEqual(validate_registry(m), [])
        default_ids = {e["id"] for e in default_registry()["entries"]}
        for pid in ("gebco_2024_bathymetry", "emodnet_bathymetry", "portugal_geological_map_catalog",
                    "worldclim_climate_layers", "copernicus_era5_land", "sentinel2_l2a", "landsat_collection2"):
            self.assertIn(pid, default_ids)
            e = next(x for x in m["entries"] if x["id"] == pid)
            self.assertEqual(e["processing_status"], "catalogued")
            self.assertEqual(e["files"], [])
        gebco = next(e for e in m["entries"] if e["id"] == "gebco_2024_bathymetry")
        self.assertTrue(any("NOT downloaded" in x for x in gebco["limitations"]))
        self.assertIn("depth", gebco["vertical_reference"].lower())


class TestNaturalProcessLearning(unittest.TestCase):
    def test_landscape_evolution_determinism_budgets_and_synthetic_provenance(self):
        hf = _synthetic_hf(w=20, h=20, px=10.0)
        cfg = {"steps": 8, "snapshot_interval": 4, "erosion_k": 0.01,
               "uplift_rate_m_per_step": 0.02, "thermal_diffusivity": 0.0, "talus_rate": 0.0}
        seq1 = simulate_landscape_evolution(hf, cfg)
        seq2 = simulate_landscape_evolution(hf, cfg)
        for a, b in zip(seq1.snapshots, seq2.snapshots):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(seq1.steps, [0, 4, 8])
        self.assertEqual(len(seq1.snapshots), 3)
        self.assertEqual(seq1.provenance, "simulated")
        self.assertTrue(seq1.synthetic)
        b = seq1.budgets
        self.assertIn("mass_balance_residual_m3", b)
        self.assertLessEqual(abs(b["mass_balance_residual_m3"]), b["mass_balance_tolerance_m3"])
        self.assertGreater(b["eroded_volume_m3"], 0.0)
        self.assertGreater(b["exported_sediment_volume_m3"] + b["deposited_volume_m3"], 0.0)
        self.assertIn("water_input_proxy_m3", b)
        self.assertTrue(np.isfinite(seq1.snapshots[-1]).all())
        # More uplift should raise mean elevation vs no uplift (fixed other params)
        c0 = {**cfg, "uplift_rate_m_per_step": 0.0}
        c1 = {**cfg, "uplift_rate_m_per_step": 0.2}
        s0 = simulate_landscape_evolution(hf, c0); s1 = simulate_landscape_evolution(hf, c1)
        self.assertGreater(float(np.nanmean(s1.snapshots[-1])), float(np.nanmean(s0.snapshots[-1])))
        # Sequence save/load and conversion to existing SampleSet pipeline
        with tempfile.TemporaryDirectory() as td:
            d = seq1.save(td)
            seq_b = ProcessSequence.load(d)
            np.testing.assert_allclose(seq_b.snapshots[-1], seq1.snapshots[-1])
            self.assertEqual(seq_b.config["erosion_k"], 0.01)
            ss = seq1.to_sample_set(-1, n_surface=40, n_near=20, n_interior=8, n_exterior=8, n_uniform=8, seed=2)
            self.assertTrue(np.all(ss.provenance == "simulated"))
            self.assertTrue(ss.metadata["synthetic"])
            self.assertIn("process_budgets", ss.metadata)
            self.assertGreater(len(ss), 20)
            # generated simulated samples train an existing NeuralSdf for a step
            dmin, dmax = domain_box_for_heightfield(seq1.to_heightfield(-1))
            ss.metadata["domain_min"] = dmin.tolist(); ss.metadata["domain_max"] = dmax.tolist()
            model = NeuralSdf(merge_neural_config({"encoding": "fourier", "fourier": {"num_frequencies": 2},
                                                   "mlp": {"width": 8, "depth_hidden": 1}, "seed": 0}), dmin, dmax)
            trainer = Trainer(model, LossConfig(lambda_sdf=1.0, lambda_eikonal=0.0, lambda_normal=0.0,
                                                distance_scale=20.0), {"lr": 0.01}, seed=0)
            res = trainer.train_steps(Sampler(ss, strategy="mixed", seed=0), n_steps=2, total_steps=2, batch_size=16, log_every=0)
            self.assertEqual(res["steps_run"], 2)

    def test_talus_thermal_stability_and_tectonic_fields(self):
        px = 10.0; n = 16
        xs = (np.arange(n) + 0.5) * px; X, Z = np.meshgrid(xs, xs)
        # steep step profile
        H = np.where(X < 80.0, 60.0, 20.0)
        hf = Heightfield(n, n, 0.0, n * px, px, 3763, H.astype(np.float32), {"vertical_reference": "MSL"})
        seq0 = simulate_landscape_evolution(hf, {"steps": 6, "erosion_k": 0.0, "uplift_rate_m_per_step": 0.0,
                                                 "thermal_diffusivity": 0.0, "talus_rate": 0.0, "snapshot_interval": 6})
        seq1 = simulate_landscape_evolution(hf, {"steps": 6, "erosion_k": 0.0, "uplift_rate_m_per_step": 0.0,
                                                 "thermal_diffusivity": 0.0, "talus_rate": 0.5, "talus_iterations": 1, "snapshot_interval": 6})
        # talus transport reduces the steepest step and conserves volume
        max_diff0 = float(np.max(np.abs(np.diff(seq0.snapshots[-1], axis=1))))
        max_diff1 = float(np.max(np.abs(np.diff(seq1.snapshots[-1], axis=1))))
        self.assertLess(max_diff1, max_diff0)
        v0 = float(np.sum(seq0.snapshots[-1]) * px * px); v1 = float(np.sum(seq1.snapshots[-1]) * px * px)
        self.assertAlmostEqual(v0, v1, delta=1e-3 * max(v0, 1.0))
        # thermal diffusion runs without wrap-around (edge values stay constant for uniform slope-free plateau)
        seq2 = simulate_landscape_evolution(hf, {"steps": 2, "erosion_k": 0.0, "uplift_rate_m_per_step": 0.0,
                                                 "thermal_diffusivity": 0.05, "talus_rate": 0.0, "snapshot_interval": 2})
        self.assertTrue(np.isfinite(seq2.snapshots[-1]).all())
        self.assertLessEqual(float(np.max(seq2.snapshots[-1])), 60.0 + 1e-6)
        # tectonic uplift / fold / fault field
        tf = tectonic_uplift_field(hf, uplift_rate_m_per_step=0.01, tilt_m_per_km=(0.0, 0.0),
                                   fold={"axis": "x", "wavelength_m": 160.0, "amplitude_m": 2.0, "rate_m_per_step": 0.0},
                                   faults=[{"line": [80.0, 0.0, 80.0, 160.0], "throw_m_per_step": 0.5, "damage_width_m": 0.0}])
        u = tf["displacement_m"]
        self.assertEqual(u.shape, hf.data.shape)
        self.assertGreater(float(np.max(u) - np.min(u)), 0.5)
        self.assertEqual(len(tf["metadata"]["faults"]), 1)
        # fault discontinuity across x=80 (columns left/right differ sharply at the line)
        self.assertGreater(abs(float(u[8, 7]) - float(u[8, 8])), 0.4)
        with self.assertRaises(ValueError):
            tectonic_uplift_field(hf, faults=[{"line": [1.0, 1.0, 1.0, 1.0], "throw_m_per_step": 1.0}])

    def test_dinfinity_routing_and_optional_hydrology_routing(self):
        n = 9; px = 10.0
        xs = (np.arange(n) + 0.5) * px; X, Z = np.meshgrid(xs, xs)
        # planar slope descending east: interior flows to single east receiver
        hf = Heightfield(n, n, 0.0, n * px, px, 3763, (-0.2 * X).astype(np.float32), {})
        r = dinf_flow_routing(hf)
        np.testing.assert_allclose(r["receiver_weights"][4, 3:6, 0], 1.0, atol=1e-9)
        np.testing.assert_allclose(r["receiver_weights"][4, 3:6, 1], 0.0, atol=1e-9)
        np.testing.assert_allclose(r["accumulation_cells"][4, :], np.arange(1, n + 1), atol=1e-9)
        self.assertEqual(r["sink_count"], n)  # east boundary cells have no lower neighbour
        # oblique plane: flow splits between two adjacent facet receivers
        hf2 = Heightfield(n, n, 0.0, n * px, px, 3763, (-0.2 * X - 0.07 * Z).astype(np.float32), {})
        r2 = dinf_flow_routing(hf2)
        w = r2["receiver_weights"][4, 4]
        self.assertGreater(w[0], 0.0); self.assertGreater(w[1], 0.0)
        self.assertAlmostEqual(float(w.sum()), 1.0, places=9)
        self.assertGreater(float(r2["flow_direction_rad"][4, 4]), 0.0)
        # bowl: flow converges to interior sinks; all non-sink weights sum to 1 and route downhill
        hf3 = Heightfield(n, n, 0.0, n * px, px, 3763, ((X - 0.5 * n * px) ** 2 + (Z - 0.5 * n * px) ** 2).astype(np.float32), {})
        r3 = dinf_flow_routing(hf3)
        self.assertGreater(r3["sink_count"], 0)
        self.assertTrue(r3["sink_mask"].any())
        valid = np.isfinite(hf3.data)
        non_sink = valid & ~r3["sink_mask"]
        np.testing.assert_allclose(r3["receiver_weights"][non_sink].sum(axis=1), 1.0, atol=1e-9)
        self.assertGreater(float(r3["accumulation_cells"].max()), 1.0)
        # every receiver is strictly lower than its source cell
        hflat = hf3.data.astype(np.float64).ravel()
        rec = r3["receiver_indices"].reshape(-1, 2)
        for idx in np.flatnonzero(valid.ravel()):
            for k in range(2):
                if rec[idx, k] >= 0:
                    self.assertLess(hflat[rec[idx, k]], hflat[idx])
        # extract_hydrology supports D8 by default and optional D-infinity accumulation
        hd8 = extract_hydrology(hf2, channel_threshold_cells=4.0)
        hdi = extract_hydrology(hf2, channel_threshold_cells=4.0, routing="dinf")
        self.assertEqual(hd8["routing"], "d8"); self.assertEqual(hdi["routing"], "dinf")
        self.assertIsNotNone(hdi["dinf_direction_rad"])
        wsum = hdi["dinf_receiver_weights"].sum(axis=2)
        self.assertTrue(np.all((wsum >= -1e-12) & (wsum <= 1.0 + 1e-12)))
        self.assertTrue(np.all(np.isfinite(hdi["accumulation_cells"])))
        with self.assertRaises(ValueError):
            extract_hydrology(hf, routing="not_a_routing")

    def test_coastal_volcanic_karst_and_process_dataset(self):
        hf = _synthetic_hf(w=20, h=20, px=10.0)
        hf_low = Heightfield(hf.width, hf.height, hf.origin_e, hf.origin_n, hf.pixel_size, hf.epsg,
                             (hf.data * 0.1 + 2.0).astype(np.float32), hf.metadata)
        co = simulate_coastal_evolution(hf_low, {"steps": 8, "snapshot_interval": 4, "sea_level_m": 2.5,
                                                 "sea_level_rise_m_per_step": 0.02, "wave_energy": 1.0,
                                                 "delta_sediment_rate_m3_per_step": 100.0,
                                                 "delta_channel_threshold": 8.0, "dune_deposition_rate": 0.05})
        self.assertEqual(len(co.snapshots), 3)
        self.assertGreaterEqual(co.budgets["sea_level_rise_m"], 0.15)
        self.assertIn("wave_eroded_volume_m3", co.budgets)
        self.assertIn("delta_deposition_m3", co.budgets)
        self.assertTrue(np.isfinite(co.budgets["volume_accounting_residual_m3"]))
        co2 = simulate_coastal_evolution(hf_low, {"steps": 8, "snapshot_interval": 4, "sea_level_m": 2.5,
                                                  "sea_level_rise_m_per_step": 0.02, "wave_energy": 1.0,
                                                  "delta_sediment_rate_m3_per_step": 100.0,
                                                  "delta_channel_threshold": 8.0, "dune_deposition_rate": 0.05})
        np.testing.assert_allclose(co.snapshots[-1], co2.snapshots[-1])
        vol = simulate_volcanic_cone(hf, {"steps": 6, "snapshot_interval": 3, "cone_height_m": 40.0,
                                          "cone_radius_m": 60.0, "vent_xz_fraction": [0.5, 0.5]})
        self.assertGreater(vol.budgets["cone_volume_m3"], 0.0)
        self.assertGreater(float(np.max(vol.snapshots[-1])), float(np.max(hf.data)) + 10.0)
        self.assertEqual(vol.process_name, "volcanic")
        kar = simulate_karst_dissolution(hf, {"steps": 8, "snapshot_interval": 4,
                                              "sinkholes": [{"x_fraction": 0.5, "z_fraction": 0.5, "radius_m": 35.0, "depth_m": 6.0}],
                                              "fracture_density": 2, "dissolution_rate_m_per_step": 0.02})
        self.assertGreater(kar.budgets["dissolved_volume_m3"], 0.0)
        self.assertLess(float(np.min(kar.snapshots[-1])), float(np.min(hf.data)))
        with tempfile.TemporaryDirectory() as td:
            summary = generate_process_dataset(td, "landscape_evolution", size=16,
                                               initial_config={"steps": 4, "snapshot_interval": 2, "erosion_k": 0.01},
                                               samples_per_snapshot={"n_surface": 16, "n_near": 10,
                                                                     "n_interior": 4, "n_exterior": 4, "n_uniform": 4})
            self.assertEqual(summary["snapshots"], 3)
            self.assertTrue(summary["synthetic"])
            self.assertEqual(summary["provenance"], "simulated")
            self.assertEqual(len(summary["sample_files"]), 3)
            self.assertTrue(all(Path(p).exists() for p in summary["sample_files"]))
            loaded = SampleSet.load(summary["sample_files"][-1])
            self.assertTrue(np.all(loaded.provenance == "simulated"))
            self.assertTrue(loaded.metadata["synthetic"])


class TestConditioningAndMultiTask(unittest.TestCase):
    def _conditioned_cfg(self, **over):
        cfg = {
            "global": {"mlp": {"width": 10, "depth_hidden": 1}, "fourier": {"num_frequencies": 2}},
            "medium": {"mlp": {"width": 10, "depth_hidden": 1}, "fourier": {"num_frequencies": 2}},
            "fine": {"encoding": "fourier", "mlp": {"width": 10, "depth_hidden": 1}, "fourier": {"num_frequencies": 2}},
            "conditioning": {"numeric_dim": 3, "categorical_cardinalities": [4, 3], "embedding_dim": 3,
                             "hidden_dim": 8, "gate_scale": 0.2, "residual_amplitude": 2.0,
                             "residual_width": 8, "residual_depth": 1, "seed": 5},
            "tasks": {"slope": {"type": "regression", "dim": 1, "weight": 1.0},
                      "landcover": {"type": "classification", "classes": 3, "weight": 0.5},
                      "aspect": {"type": "regression", "dim": 2, "weight": 0.5}},
            "multitask": {"hidden_dim": 8, "depth_hidden": 1, "frequencies": 1, "seed": 7},
        }
        for k, v in over.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
        return cfg

    def _sample_set(self, n=36, seed=0):
        rng = np.random.default_rng(seed)
        pts = rng.uniform([0, 0, 0], [60, 40, 60], (n, 3))
        tgt = pts[:, 1] - (20.0 + 0.1 * pts[:, 0])
        return SampleSet(
            pts, tgt, np.full(n, "approx_heightfield"), np.ones(n, np.float32),
            np.full(n, "simulated"), np.full(n, "toy"), np.full(n, "train"),
            np.ones(n, np.float32), np.zeros(n, np.float32), np.zeros((n, 3)),
            condition_numeric=rng.normal(size=(n, 3)), condition_valid=np.ones((n, 3), dtype=bool),
            condition_categorical=np.column_stack([rng.integers(0, 4, n), rng.integers(0, 3, n)]).astype(np.int64),
            condition_categorical_valid=np.ones((n, 2), dtype=bool),
            aux_targets={"slope": rng.uniform(0, 30, n), "landcover": rng.integers(0, 3, n),
                         "aspect": rng.normal(size=(n, 2))},
            aux_masks={"slope": np.arange(n) % 4 != 0, "landcover": np.ones(n, dtype=bool),
                       "aspect": np.arange(n) % 3 != 0})

    def test_conditioned_model_architecture_parity_gates_and_gradients(self):
        bmin = np.array([0.0, 0.0, 0.0]); bmax = np.array([60.0, 40.0, 60.0])
        m = ConditionedHierarchicalNeuralSdf(self._conditioned_cfg(), bmin, bmax)
        rng = np.random.default_rng(0)
        pts = rng.uniform(bmin, bmax, (8, 3))
        num = rng.normal(size=(8, 3)); val = np.ones((8, 3), dtype=bool); val[1, 2] = False
        cat = np.array([[0, 1], [2, -1], [3, 2], [1, 0], [0, 2], [3, 1], [2, 2], [1, 1]], dtype=np.int64)
        cval = np.ones((8, 2), dtype=bool); cval[1, 1] = False
        # zero-init equivalence with underlying hierarchical base at initialisation
        base = m.base.eval_numpy(pts)
        out = m.eval_numpy(pts, numeric=num, valid=val, categorical=cat, categorical_valid=cval)
        np.testing.assert_allclose(out, base, atol=1e-12)
        # Tensor vs NumPy parity
        d, g = m.forward(pts, need_grad=True, numeric=num, valid=val, categorical=cat, categorical_valid=cval)
        np.testing.assert_allclose(d.data, out, atol=1e-10)
        # finite-difference spatial gradient vs analytic forward-mode gradient
        eps = 1e-4
        fd = np.stack([(m.eval_numpy(pts + np.eye(3)[ax] * eps, numeric=num, valid=val, categorical=cat,
                                     categorical_valid=cval) -
                        m.eval_numpy(pts - np.eye(3)[ax] * eps, numeric=num, valid=val, categorical=cat,
                                     categorical_valid=cval)) / (2 * eps) for ax in range(3)], axis=1)
        np.testing.assert_allclose(g.data, fd, atol=1e-5, rtol=1e-4)
        # valid mask semantics: masked numeric value does not affect output
        num2 = num.copy(); num2[1, 2] = 999.0
        np.testing.assert_allclose(m.eval_numpy(pts, numeric=num2, valid=val, categorical=cat, categorical_valid=cval), out, atol=1e-12)
        # train a few steps through autodiff to activate gates and conditional residual
        opt_params_before = {k: v.copy() for k, v in m.param_state().items()}
        bd = compute_losses(m, Sampler(self._sample_set(), strategy="uniform", seed=0).draw(12),
                            LossConfig(lambda_sdf=1.0, lambda_eikonal=0.01, lambda_normal=0.0,
                                       distance_scale=20.0), need_grad=True)
        bd.total.backward()
        # gate/residual heads have zero final weights at init, so their own
        # gradients are nonzero while the upstream condition encoder gets
        # gradient after the first update.
        self.assertGreater(float(np.abs(m.gateW_m.grad).max()), 0.0)
        self.assertGreater(float(np.abs(m.cond_mlp.layers[-1]["W"].grad).max()), 0.0)
        # manual optimizer steps using Trainer on conditioned SampleSet
        s = self._sample_set()
        trainer = Trainer(m, LossConfig(lambda_sdf=1.0, lambda_eikonal=0.01, lambda_normal=0.0,
                                        distance_scale=20.0, lambda_multitask=0.0),
                          {"lr": 0.02, "grad_clip": 20.0}, seed=0)
        trainer.train_steps(Sampler(s, strategy="uniform", seed=1), n_steps=6, total_steps=6, batch_size=16,
                            val_fn=sample_val_metric(m, s, max_points=20, seed=2), eval_every=6, log_every=0)
        bd_after = compute_losses(m, Sampler(s, strategy="uniform", seed=2).draw(12),
                                  LossConfig(lambda_sdf=1.0, lambda_eikonal=0.01, lambda_normal=0.0,
                                             distance_scale=20.0), need_grad=True)
        bd_after.total.backward()
        self.assertGreater(float(np.abs(m.cond_W.grad).max()), 0.0)
        m.zero_grad()
        # conditions now change outputs, gates remain bounded, residual bounded by amplitude
        out_a = m.eval_numpy(pts, numeric=np.ones((8, 3)) * 2.0, valid=val, categorical=cat, categorical_valid=cval)
        out_b = m.eval_numpy(pts, numeric=-np.ones((8, 3)) * 2.0, valid=val, categorical=cat, categorical_valid=cval)
        self.assertGreater(float(np.max(np.abs(out_a - out_b))), 0.0)
        gates = m.eval_gates_numpy(pts, numeric=num, valid=val, categorical=cat, categorical_valid=cval)
        for gname in ("medium", "fine"):
            self.assertTrue(np.all(gates[gname] >= 1.0 - m.gate_scale - 1e-9))
            self.assertTrue(np.all(gates[gname] <= 1.0 + m.gate_scale + 1e-9))
        # manual reconstruction check: residual magnitude <= amplitude
        ci = m.condition_inputs(8, num, val, cat, cval)
        h = m._condition_hidden_numpy(ci)
        gm = gates["medium"]; gf = gates["fine"]
        gated = np.zeros(8)
        for name in m.base.active_branches:
            v = m.base.branches[name].eval_numpy(pts)
            if name == "medium":
                v = v * gm
            elif name == "fine":
                v = v * gf
            gated += v
        res = m.eval_numpy(pts, numeric=num, valid=val, categorical=cat, categorical_valid=cval) - gated
        self.assertLessEqual(float(np.max(np.abs(res))), m.residual_amplitude + 1e-9)
        # analytic fixed-condition Lipschitz bound respected by sampled finite differences
        bound = m.analytic_lipschitz_bound()
        self.assertGreater(bound, 0.0)
        probe = rng.uniform(bmin, bmax, (12, 3))
        g_an = m.forward(probe, need_grad=True, numeric=num[:3].repeat(4, axis=0), valid=np.ones((12, 3), dtype=bool),
                         categorical=np.tile(cat[:3], (4, 1)), categorical_valid=np.ones((12, 2), dtype=bool))[1].data
        self.assertLessEqual(float(np.linalg.norm(g_an, axis=1).max()), bound * 1.0001)
        desc = m.describe()
        self.assertFalse(desc["runtime_support"]["native_cpp"]); self.assertFalse(desc["runtime_support"]["vulkan"])
        self.assertIn("lipschitz", " ".join(desc.keys()))

    def test_conditioned_snapshot_distillation_and_condition_functions(self):
        bmin = np.array([0.0, 0.0, 0.0]); bmax = np.array([60.0, 40.0, 60.0])
        m = ConditionedHierarchicalNeuralSdf(self._conditioned_cfg(), bmin, bmax)
        rng = np.random.default_rng(4)
        pts = rng.uniform(bmin, bmax, (7, 3))
        num = np.array([0.5, -0.2, 1.1]); cat = np.array([1, 2]); valid = np.array([True, False, True])
        teacher = conditioned_snapshot_teacher(m, numeric=num, valid=valid, categorical=cat)
        direct = m.eval_numpy(pts, numeric=np.tile(num, (7, 1)), valid=np.tile(valid, (7, 1)),
                              categorical=np.tile(cat, (7, 1)))
        np.testing.assert_allclose(teacher.eval_numpy(pts), direct, atol=1e-12)
        # multi-row fixed condition rejected; point-dependent condition_fn accepted
        with self.assertRaises(ValueError):
            conditioned_snapshot_teacher(m, numeric=np.tile(num, (7, 1)))
        def cond_fn(p):
            k = np.asarray(p).shape[0]
            return {"numeric": np.tile(num, (k, 1)), "valid": np.tile(valid, (k, 1)),
                    "categorical": np.tile(cat, (k, 1))}
        teacher_fn = conditioned_snapshot_teacher(m, condition_fn=cond_fn)
        np.testing.assert_allclose(teacher_fn.eval_numpy(pts), direct, atol=1e-12)
        # distill at fixed condition into exportable standard NeuralSdf student
        s = self._sample_set(32, seed=5)
        s.metadata["domain_min"] = bmin.tolist(); s.metadata["domain_max"] = bmax.tolist()
        student, info = distill_conditioned_snapshot(m, s, s, numeric=num, valid=valid, categorical=cat,
                                                     config={"steps": 4, "batch_size": 16, "probe_points": 16,
                                                             "eval_every": 4})
        self.assertIsInstance(student, NeuralSdf)
        self.assertEqual(info["teacher_kind"], m.kind)
        self.assertTrue(info["fixed_condition_distillation"])
        self.assertIn("conditioning graph itself is not evaluated natively", info["note"])
        from terrain_learning.export.tslm import eval_tslm, export_model, read_tslm_raw
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "distilled_conditioned.tslm"
            export_model(student, path, "distilled_conditioned_snapshot")
            manifest, blocks = read_tslm_raw(path, verify=True)
            self.assertEqual(manifest["kind"], "neural_mlp")
            tvals = eval_tslm(manifest, pts, blocks)
            svals = student.eval_numpy(pts)
            np.testing.assert_allclose(tvals, svals, atol=2e-3)

    def test_multitask_heads_masked_losses_and_training(self):
        bmin = np.array([0.0, 0.0, 0.0]); bmax = np.array([60.0, 40.0, 60.0])
        m = MultiTaskConditionedSDF(self._conditioned_cfg(), bmin, bmax)
        s = self._sample_set(32, seed=3)
        sampler = Sampler(s, strategy="uniform", seed=0)
        batch = sampler.draw(16)
        aux = m.forward_aux(batch.points, numeric=batch.condition_numeric, valid=batch.condition_valid,
                            categorical=batch.condition_categorical,
                            categorical_valid=batch.condition_categorical_valid)
        self.assertEqual(aux["slope"].shape, (16, 1))
        self.assertEqual(aux["landcover"].shape, (16, 3))
        self.assertEqual(aux["aspect"].shape, (16, 2))
        aux_np = m.eval_aux_numpy(batch.points, numeric=batch.condition_numeric, valid=batch.condition_valid,
                                  categorical=batch.condition_categorical,
                                  categorical_valid=batch.condition_categorical_valid)
        for k in aux:
            np.testing.assert_allclose(aux[k].data, aux_np[k], atol=1e-10)
        # masked loss ignores masked slope rows and NaNs
        cfg = LossConfig(lambda_sdf=0.0, lambda_eikonal=0.0, lambda_normal=0.0, lambda_multitask=1.0,
                         multitask_weights={"slope": 2.0, "landcover": 1.0, "aspect": 0.5})
        bd = compute_losses(m, batch, cfg)
        self.assertIn("aux_slope", bd.values); self.assertIn("aux_landcover", bd.values)
        self.assertGreater(bd.values["aux_landcover"], 0.0)
        self.assertGreater(bd.values["multitask"], 0.0)
        bd.total.backward()
        self.assertGreater(float(np.abs(m.heads["slope"].layers[-1]["W"].grad).max()), 0.0)
        self.assertGreater(float(np.abs(m.heads["landcover"].layers[-1]["W"].grad).max()), 0.0)
        self.assertGreater(float(np.abs(m.base_sdf.cond_W.grad).max()), 0.0)
        # masking all slope rows makes slope term zero and removes its gradient contribution
        b2 = sampler.draw(8)
        b2.aux_masks["slope"] = np.zeros(8, dtype=bool)
        bd2 = compute_losses(m, b2, LossConfig(lambda_sdf=0.0, lambda_eikonal=0.0, lambda_normal=0.0,
                                              lambda_multitask=1.0, multitask_weights={"slope": 10.0}))
        self.assertEqual(bd2.values["aux_slope"], 0.0)
        # tiny training loop with masked multi-task supervision
        tr = Trainer(m, LossConfig(lambda_sdf=1.0, lambda_eikonal=0.01, lambda_normal=0.0,
                                   distance_scale=20.0, lambda_multitask=0.05),
                     {"lr": 0.01, "grad_clip": 20.0}, seed=0)
        res = tr.train_steps(sampler, n_steps=5, total_steps=5, batch_size=16,
                             val_fn=sample_val_metric(m, s, max_points=24, seed=1), eval_every=5, log_every=1)
        self.assertEqual(res["steps_run"], 5)
        self.assertTrue(any("aux_slope" in h for h in tr.history))
        self.assertFalse(m.describe()["runtime_support"]["vulkan"])

    def test_sample_set_conditioning_roundtrip_and_attachment(self):
        hf = _synthetic_hf(w=26, h=26, px=5.0)
        rng = np.random.default_rng(0)
        extra_num = {"precip": rng.uniform(0, 1, (26, 26)).astype(np.float32),
                     "temp": rng.uniform(0, 1, (26, 26)).astype(np.float32)}
        extra_cat = {"landcover": (rng.integers(0, 3, (26, 26)).astype(np.float32), ["forest", "shrub", "bare"])}
        s, aux, provider = build_conditioned_samples_from_heightfield(
            hf, n_surface=30, n_near=18, n_interior=6, n_exterior=6, n_uniform=6, seed=2,
            extra_numeric=extra_num, extra_categorical=extra_cat)
        self.assertEqual(s.condition_numeric.shape, (len(s), provider.numeric_dim))
        self.assertEqual(s.condition_categorical.shape, (len(s), 1))
        self.assertIn("slope_deg", s.aux_targets); self.assertIn("landcover", s.aux_targets)
        self.assertEqual(s.metadata["multitask_specs"]["landcover"]["type"], "classification")
        self.assertFalse(s.aux_masks["landcover"].all() is None)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cond.npz"; s.save(p)
            back = SampleSet.load(p)
            np.testing.assert_allclose(back.condition_numeric, s.condition_numeric)
            np.testing.assert_array_equal(back.condition_categorical, s.condition_categorical)
            np.testing.assert_array_equal(back.aux_masks["slope_deg"], s.aux_masks["slope_deg"])
            np.testing.assert_allclose(back.aux_targets["aspect_sin_cos"], s.aux_targets["aspect_sin_cos"], equal_nan=True)
        # concat pads missing conditioning with invalid masks
        plain = heightfield_ground_truth(hf, "toy", "val", n_surface=8, n_near=4, n_interior=2,
                                         n_exterior=2, n_uniform=2, seed=3)
        cat_set = SampleSet.concat([s, plain])
        self.assertEqual(len(cat_set), len(s) + len(plain))
        self.assertTrue(np.all(~cat_set.condition_valid[len(s):]))
        self.assertTrue(np.all(cat_set.condition_categorical[len(s):] == -1))
        # geomorphology task specs carry derived provenance and optional labels provenance
        extra = geomorphology_task_targets(hf, s.points, include_landcover=extra_cat["landcover"][0])
        self.assertEqual(extra["task_specs"]["slope_deg"]["charge"], "derived:geomorphometry")
        self.assertEqual(extra["task_specs"]["flow_log_accumulation"]["charge"], "derived:hydrology")
        self.assertEqual(extra["task_specs"]["landcover"]["type"], "classification")


class TestTemporalAndSpectral(unittest.TestCase):
    def _batches(self, n=140):
        rng = np.random.default_rng(0)
        pts = rng.uniform([0, 0, 0], [60, 40, 60], (n, 3))
        b = []
        for t in (0.0, 0.5, 1.0):
            # exact moving plane (exact SDF if y gradient 1)
            h = 20.0 + 1.5 * t + 0.1 * pts[:, 0]
            b.append({"points": pts, "targets": pts[:, 1] - h, "time": t, "weights": np.ones(n),
                      "field_class": np.full(n, "EXACT_SDF"), "eikonal_weight": np.ones(n), "provenance": "simulated"})
        return b

    def _cfg(self, time_representation="fourier"):
        cfg = {"spatial": {"encoding": "fourier", "fourier": {"num_frequencies": 3},
                           "mlp": {"width": 16, "depth_hidden": 1}, "seed": 0},
               "temporal": {"time_representation": time_representation, "n_time_harmonics": 2,
                            "t_min": 0.0, "t_max": 1.0, "residual_amplitude": 6.0,
                            "residual_width": 16, "residual_depth": 1, "residual_frequencies": 2,
                            "keyframe_times": [0.0, 0.5, 1.0], "latent_dim": 4, "seed": 3}}
        return cfg

    def test_temporal_forward_parity_spatial_grad_and_eikonal_scope(self):
        bmin = np.array([0.0, 0.0, 0.0]); bmax = np.array([60.0, 40.0, 60.0])
        m = TemporalNeuralSdf(self._cfg(), bmin, bmax)
        rng = np.random.default_rng(1)
        pts = rng.uniform(bmin, bmax, (10, 3))
        tvals = np.linspace(0.0, 1.0, 10)
        d, g = m.forward(pts, tvals, need_grad=True)
        np.testing.assert_allclose(d.data, m.eval_numpy(pts, tvals), atol=1e-10)
        eps = 1e-4
        fd = np.stack([(m.eval_numpy(pts + np.eye(3)[ax] * eps, tvals) -
                        m.eval_numpy(pts - np.eye(3)[ax] * eps, tvals)) / (2 * eps) for ax in range(3)], axis=1)
        np.testing.assert_allclose(g.data, fd, atol=1e-5, rtol=1e-4)
        self.assertLessEqual(float(np.linalg.norm(g.data, axis=1).max()), m.analytic_lipschitz_bound() * 1.0001)
        # time-conditioning changes outputs after residual training; time bounds enforced
        with self.assertRaises(ValueError):
            m.eval_numpy(pts, 2.0)
        # approximate-field batch: temporal training must not apply unit Eikonal
        b_approx = [dict(b, field_class=np.full(len(b["points"]), "APPROXIMATE_SDF"), eikonal_weight=np.ones(len(b["points"])))
                    for b in self._batches(40)]
        info0 = train_temporal_sdf(m, b_approx, config={"steps": 2, "batch_size": 16, "lr": 0.01,
                                                       "lambda_eikonal": 0.5, "lambda_temporal_smoothness": 0.0,
                                                       "log_every": 1}, seed=0)
        self.assertEqual(info0["history"][-1]["eikonal"], 0.0)
        # exact-field batch: spatial Eikonal term active
        info1 = train_temporal_sdf(m, self._batches(40), config={"steps": 2, "batch_size": 16, "lr": 0.01,
                                                                "lambda_eikonal": 0.5, "lambda_temporal_smoothness": 0.0,
                                                                "log_every": 1}, seed=0)
        self.assertGreater(info1["history"][-1]["eikonal"], 0.0)
        self.assertGreater(info1["history"][-1]["eikonal_exact_fraction"], 0.0)

    def test_temporal_training_fourier_and_latent_keyframe_paths(self):
        batches = self._batches(100)
        ev_before = evaluate_temporal_snapshots
        bmin = np.array([0.0, 0.0, 0.0]); bmax = np.array([60.0, 40.0, 60.0])
        m = TemporalNeuralSdf(self._cfg("fourier"), bmin, bmax)
        t0 = evaluate_temporal_snapshots(m, batches)
        info = train_temporal_sdf(m, batches, val_batches=batches,
                                  config={"steps": 100, "batch_size": 64, "lr": 0.02,
                                          "lambda_eikonal": 0.05, "lambda_temporal_smoothness": 0.02,
                                          "log_every": 50, "eval_every": 100}, seed=0)
        self.assertLess(info["final_loss"], info["history"][0]["loss"] + 1e-9)
        self.assertGreaterEqual(len(info["history"]), 2)
        t1 = evaluate_temporal_snapshots(m, batches)
        self.assertLess(t1["weighted_mae_m"], t0["weighted_mae_m"])
        self.assertIn("temporal_smoothness", info["history"][-1])
        self.assertEqual(len(t1["snapshots"]), 3)
        # latent keyframe interpolation representation (learned time latents)
        m2 = TemporalNeuralSdf(self._cfg("latent_keyframes"), bmin, bmax)
        self.assertIsNotNone(m2.latent_table)
        t_before = m2.latent_table.data.copy()
        info2 = train_temporal_sdf(m2, batches, config={"steps": 20, "batch_size": 48, "lr": 0.02,
                                                       "lambda_eikonal": 0.02, "lambda_temporal_smoothness": 0.01,
                                                       "lambda_latent_smoothness": 0.01, "log_every": 20}, seed=1)
        self.assertFalse(np.allclose(t_before, m2.latent_table.data))
        self.assertIn("latent_smoothness", info2["history"][-1])
        # snapshot teacher wrapper identical to model at fixed time
        teacher = snapshot_teacher(m, 0.5)
        np.testing.assert_allclose(teacher.eval_numpy(np.array([[10.0, 20.0, 10.0]])),
                                   m.eval_numpy(np.array([[10.0, 20.0, 10.0]]), 0.5), atol=1e-12)
        self.assertEqual(m.describe()["runtime_support"]["native_cpp"], False)

    def test_temporal_dataset_provenance_and_sampling(self):
        hf = _synthetic_hf(w=18, h=18, px=10.0)
        seq = simulate_landscape_evolution(hf, {"steps": 4, "snapshot_interval": 2, "erosion_k": 0.01})
        ds = TemporalTerrainDataset.from_process_sequence(seq)
        self.assertFalse(ds.measured_historical)
        self.assertFalse(ds.provenance_mixed)
        self.assertTrue(all(p == "simulated" for p in ds.provenances))
        man = ds.manifest()
        self.assertFalse(man["measured_historical"])
        batches = ds.to_temporal_batches({"surface": 24, "near": 12, "interior": 5, "exterior": 5, "uniform": 5}, seed=0)
        self.assertEqual(len(batches), len(seq.snapshots))
        self.assertTrue(all(b["provenance_kind"] == "simulated" for b in batches))
        self.assertTrue(all(np.all(b["sample_set"].provenance == "simulated") for b in batches))
        # mixing measured/simulated is explicit, never silent
        provs = ["measured"] + ["simulated"] * (len(seq.snapshots) - 1)
        mixed = TemporalTerrainDataset(ds.snapshots, ds.times, provs)
        self.assertTrue(mixed.provenance_mixed); self.assertFalse(mixed.measured_historical)
        with self.assertRaises(ValueError):
            TemporalTerrainDataset(ds.snapshots, ds.times, ["measured"] + ["made_up"] * (len(seq.snapshots) - 1))
        with self.assertRaises(ValueError):
            TemporalTerrainDataset(ds.snapshots, [0.0, ds.times[0], ds.times[1]][:len(ds.snapshots)], provs)
        with self.assertRaises(ValueError):
            TemporalTerrainDataset([hf, _synthetic_hf(w=10, h=10)], [0.0, 1.0], ["measured", "simulated"])
        cm = ds.change_metrics(0, -1)
        self.assertIn("mean_change_m", cm)
        # small distillation of a snapshot to a supported student
        sset = heightfield_ground_truth(hf, "toy", "train", n_surface=20, n_near=10, n_interior=4,
                                        n_exterior=4, n_uniform=4, seed=0)
        bmin, bmax = domain_box_for_heightfield(hf)
        sset.metadata["domain_min"] = bmin.tolist(); sset.metadata["domain_max"] = bmax.tolist()
        m = TemporalNeuralSdf(self._cfg(), bmin, bmax)
        student, info = distill_temporal_snapshot(m, 0.5, sset, sset, config={"steps": 4, "batch_size": 16, "probe_points": 16, "eval_every": 4})
        self.assertIsInstance(student, NeuralSdf)
        self.assertEqual(info["distilled_time"], 0.5)
        from terrain_learning.export.tslm import eval_tslm, export_model, read_tslm_raw
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "distilled_temporal.tslm"
            export_model(student, path, "distilled_temporal_snapshot")
            manifest, blocks = read_tslm_raw(path, verify=True)
            self.assertEqual(manifest["kind"], "neural_mlp")
            probe = pts[:5] if 'pts' in locals() else sset.points[:5]
            np.testing.assert_allclose(eval_tslm(manifest, probe, blocks), student.eval_numpy(probe), atol=2e-3)

    @unittest.skipUnless(gdal_available(), "GDAL command-line tools not available")
    def test_temporal_geotiff_loader_alignment_and_quality_checks(self):
        if shutil.which("gdal_translate") is None:
            self.skipTest("gdal_translate not available")
        with tempfile.TemporaryDirectory() as td:
            paths = []
            for k in range(2):
                asc = Path(td) / f"epoch{k}.asc"
                H = 20.0 + 2.0 * k + np.arange(64, dtype=np.float64).reshape(8, 8) * 0.1
                rows = ["ncols 8", "nrows 8", "xllcorner 500000", "yllcorner 3690000",
                        "cellsize 10", "NODATA_value -9999"] + [
                    " ".join(f"{v:.3f}" for v in row) for row in H]
                asc.write_text("\n".join(rows) + "\n")
                tif = Path(td) / f"epoch{k}.tif"
                subprocess.run(["gdal_translate", "-q", "-of", "GTiff", "-a_srs", "EPSG:3763",
                                "-ot", "Float32", str(asc), str(tif)], check=True)
                paths.append(tif)
            bounds = (500000.0, 3690000.0, 500080.0, 3690080.0)
            ds = TemporalTerrainDataset.from_raster_files(
                paths, [2020.0, 2021.0], ["measured", "derived"], epsg=3763,
                bounds=bounds, pixel_size=10.0, vertical_references=["MSL", "MSL"],
                region_id="toy_temporal_geotiff")
            self.assertEqual(len(ds.snapshots), 2)
            self.assertEqual(ds.provenances, ["measured", "derived"])
            self.assertEqual(ds.metadata["raster_loading"]["method"], "GDAL warp_to_heightfield")
            self.assertEqual(len(ds.metadata["raster_loading"]["epochs"]), 2)
            self.assertTrue(all("GDAL warp" in h for h in ds.metadata["raster_loading"]["epochs"][0]["transformation_history"]))
            cm = ds.change_metrics(0, 1)
            self.assertAlmostEqual(cm["mean_change_m"], 2.0, places=3)
            # mismatched vertical references rejected explicitly
            with self.assertRaises(ValueError):
                TemporalTerrainDataset.from_raster_files(
                    paths, [2020.0, 2021.0], ["measured", "derived"], epsg=3763,
                    bounds=bounds, pixel_size=10.0, vertical_references=["MSL", "EGM2008"])
            # excessive nodata rejected rather than silently filled
            asc_sparse = Path(td) / "sparse.asc"
            vals = np.full((8, 8), -9999.0); vals[0, 0] = 30.0
            rows = ["ncols 8", "nrows 8", "xllcorner 500000", "yllcorner 3690000",
                    "cellsize 10", "NODATA_value -9999"] + [
                " ".join(f"{v:.1f}" for v in row) for row in vals]
            asc_sparse.write_text("\n".join(rows) + "\n")
            tif_sparse = Path(td) / "sparse.tif"
            subprocess.run(["gdal_translate", "-q", "-of", "GTiff", "-a_srs", "EPSG:3763",
                            "-ot", "Float32", str(asc_sparse), str(tif_sparse)], check=True)
            with self.assertRaises(ValueError):
                TemporalTerrainDataset.from_raster_files(
                    [paths[0], tif_sparse], [2020.0, 2022.0], ["measured", "measured"], epsg=3763,
                    bounds=bounds, pixel_size=10.0, vertical_references=["MSL", "MSL"])
            # invalid provenance and non-monotonic times remain rejected
            with self.assertRaises(ValueError):
                TemporalTerrainDataset.from_raster_files(
                    paths, [2020.0, 2021.0], ["measured", "made_up"], epsg=3763,
                    bounds=bounds, pixel_size=10.0, vertical_references=["MSL", "MSL"])

    def test_spectral_analysis_resolution_awareness_and_loss(self):
        rng = np.random.default_rng(0)
        n = 48; px = 10.0
        xs = (np.arange(n) + 0.5) * px; X, Z = np.meshgrid(xs, xs)
        # anisotropic field: dominant variation along x (direction 0) plus small isotropic part
        field = 10.0 * np.sin(2 * math.pi * X / (8 * px)) + 1.5 * np.sin(2 * math.pi * (X + 2 * Z) / (4 * px)) + rng.normal(0, 0.1, (n, n))
        rs = radial_power_spectrum(field, px, bins=12)
        self.assertEqual(len(rs["frequencies_cycles_per_m"]), 12)
        self.assertAlmostEqual(rs["nyquist_cycles_per_m"], 0.05)
        self.assertTrue(rs["resolved_mask"][0]) if rs["frequencies_cycles_per_m"][0] > 0 else None
        self.assertTrue(np.all(rs["frequencies_cycles_per_m"] <= rs["nyquist_cycles_per_m"] + 1e-12))
        self.assertGreater(rs["resolved_band_fraction"], 0.0)
        d = directional_power_spectrum(field, px, n_directions=8)
        self.assertGreater(d["anisotropy"], 0.5)
        self.assertLess(min(abs(d["dominant_direction_rad"]), abs(d["dominant_direction_rad"] - math.pi)), 0.5)
        self.assertEqual(len(wavelet_energies(field, levels=3)["levels"]), 3)
        st = structure_tensor_analysis(field, px)
        self.assertTrue(np.isfinite(st["mean_coherence"]))
        vg = multi_scale_variogram(field, px, lags_cells=(1, 2, 4))
        self.assertEqual(len(vg["lags"]), 3)
        self.assertTrue(all(l["gamma_m2_isotropic"] >= 0 for l in vg["lags"]))
        rg = scale_dependent_roughness(field, px, scales_m=(10.0, 40.0, 160.0))
        self.assertEqual(len(rg["scales"]), 3)
        self.assertTrue(rg["scales"][0]["resolution_limited"] is False)
        fdim = fractal_dimension_estimate(rs)
        self.assertIsNotNone(fdim["fractal_dimension_estimate"])
        self.assertTrue(2.0 <= fdim["fractal_dimension_estimate"] <= 3.0)
        # spectral similarity: identical field perfect, noisy field worse; direction/anisotropy reported
        sim_same = spectral_similarity(field, field.copy(), px)
        self.assertAlmostEqual(sim_same["log_radial_power_mae"], 0.0, places=9)
        self.assertAlmostEqual(sim_same["anisotropy_difference"], 0.0, places=9)
        noisy = field + rng.normal(0, 4.0, field.shape)
        sim_diff = spectral_similarity(field, noisy, px)
        self.assertGreater(sim_diff["log_radial_power_mae"], sim_same["log_radial_power_mae"])
        # spectral loss config validation and resolved-band masking
        cfg = SpectralLossConfig(lambda_log_spectrum=1.0, lambda_directional=0.2, lambda_wavelet=0.1,
                                 lambda_anisotropy=0.1, min_resolved_frequency_fraction=0.1,
                                 max_frequency_fraction=0.5)
        cfg.validate()
        loss_same = compute_spectral_loss(field, field, px, cfg)
        self.assertAlmostEqual(loss_same["total_spectral_loss"], 0.0, places=9)
        loss_diff = compute_spectral_loss(noisy, field, px, cfg)
        self.assertGreater(loss_diff["total_spectral_loss"], 0.0)
        self.assertLessEqual(loss_diff["frequency_band_cycles_per_m"][1], 0.5 * 0.05 + 1e-12)
        with self.assertRaises(ValueError):
            SpectralLossConfig(min_resolved_frequency_fraction=0.8, max_frequency_fraction=0.2).validate()
        # differentiable DFT loss basis respects max frequency fraction
        B_re, B_im, meta = _dft_basis(8, 20.0, min_freq_fraction=0.05, max_freq_fraction=0.25)
        self.assertEqual(meta["n_frequencies"], B_re.shape[0])
        self.assertLessEqual(meta["band_cycles_per_m"][1], 0.25 * 0.025 + 1e-15)
        pred = T.tensor(rng.normal(size=(4, 64)), requires_grad=True)
        tgt = rng.normal(size=(4, 64))
        loss, m = dft_spectral_loss_tensor(pred, tgt, 8, 20.0, max_freq_fraction=0.25)
        loss.backward()
        self.assertGreaterEqual(float(loss.data), 0.0)
        self.assertIsNotNone(pred.grad)
        self.assertGreater(float(np.abs(pred.grad).max()), 0.0)


if __name__ == "__main__":
    unittest.main()


class TestNaturalnessScore(unittest.TestCase):
    def _field(self, n=28, px=10.0):
        xs = (np.arange(n) + 0.5) * px; X, Z = np.meshgrid(xs, xs)
        H = 50.0 + 0.2 * X + 8.0 * np.sin(X / 35.0) * np.cos(Z / 45.0) + \
            15.0 * np.exp(-((X - 140.0) ** 2 + (Z - 130.0) ** 2) / 2500.0)
        return H, px

    def test_components_separation_aggregate_sensitivity_and_missing_labels(self):
        H, px = self._field()
        ref = Heightfield(H.shape[1], H.shape[0], 0.0, H.shape[0] * px, px, 3763, H.astype(np.float32),
                          {"vertical_reference": "MSL", "source_id": "test_measured"})
        perfect = evaluate_naturalness(H, ref, pixel_size_m=px, reference_source="measured_DEM",
                                       reference_is_measured=True, config=NaturalnessConfig(include_aggregate=False))
        self.assertEqual(perfect["available_components"],
                         ["geometric_accuracy", "normal_accuracy", "curvature_consistency",
                          "spectral_similarity", "anisotropic_consistency",
                          "hydrological_consistency", "topological_consistency"])
        for name in perfect["available_components"]:
            c = perfect["components"][name]
            self.assertTrue(c["available"], name)
            self.assertAlmostEqual(c["score"], 1.0, places=3, msg=name)
            if name in ("spectral_similarity", "anisotropic_consistency"):
                self.assertFalse(c["measured_ground_truth"])
                self.assertEqual(c["reference_type"], "statistical_reference_spectrum")
            else:
                self.assertTrue(c["measured_ground_truth"])
        # missing optional labels are honestly unavailable, never invented
        for name in ("geological_consistency", "environmental_consistency", "process_consistency",
                     "temporal_consistency", "uncertainty_calibration"):
            self.assertIn(name, perfect["unavailable_components"])
            self.assertFalse(perfect["components"][name]["available"])
            self.assertIsNone(perfect["components"][name]["score"])
        self.assertIsNone(perfect["aggregate"])
        # degraded prediction lowers geometric/normal/curvature scores; no aggregate hides it
        rng = np.random.default_rng(1)
        bad = H + 4.0 * np.sin(X * 0.1) if False else H + 3.0 * rng.normal(size=H.shape) + 4.0 * np.sin(np.arange(H.size).reshape(H.shape) / 5.0)
        deg = evaluate_naturalness(bad, ref, pixel_size_m=px, reference_source="measured_DEM",
                                   reference_is_measured=True,
                                   config=NaturalnessConfig(include_aggregate=True))
        for name in ("geometric_accuracy", "normal_accuracy", "curvature_consistency"):
            self.assertLess(deg["components"][name]["score"], perfect["components"][name]["score"])
        self.assertNotEqual(deg["available_components"], [])
        self.assertIsNotNone(deg["aggregate"])
        self.assertTrue(deg["aggregate_diagnostic_only"])
        self.assertIn("sensitivity", deg)
        self.assertLessEqual(deg["sensitivity"]["aggregate_range"][0], deg["aggregate"] + 1e-12)
        self.assertGreaterEqual(deg["sensitivity"]["aggregate_range"][1], deg["aggregate"] - 1e-12)
        self.assertIn("geometric_accuracy", deg["sensitivity"]["leave_one_out"])
        # aggregate can change with weights while component scores remain unchanged
        w2 = {k: 1.0 for k in COMPONENT_NAMES}; w2["hydrological_consistency"] = 10.0
        deg2 = evaluate_naturalness(bad, ref, pixel_size_m=px, reference_source="measured_DEM",
                                    reference_is_measured=True,
                                    config=NaturalnessConfig(include_aggregate=True, weights=w2))
        self.assertEqual(deg["components"]["hydrological_consistency"]["score"],
                         deg2["components"]["hydrological_consistency"]["score"])
        self.assertNotAlmostEqual(deg["aggregate"], deg2["aggregate"], places=9)
        with self.assertRaises(ValueError):
            NaturalnessConfig(weights={"not_a_component": 1.0})
        with self.assertRaises(ValueError):
            evaluate_naturalness(H, ref, pixel_size_m=px + 1.0)

    def test_optional_geology_environment_process_temporal_uncertainty_components(self):
        n = 26; px = 10.0
        xs = (np.arange(n) + 0.5) * px; X, Z = np.meshgrid(xs, xs)
        H = 40 + 0.1 * X + 4 * np.sin(X / 40.0) * np.cos(Z / 50.0)
        P = H + 0.1 * np.sin(X / 30.0)
        geology_ref = np.where(X < 130, 0, 1).astype(float)
        geology_pred = geology_ref.copy(); geology_pred[0, 0] = 1.0
        env_ref = {"soil_moisture": 0.5 * np.ones_like(H)}
        env_pred = {"soil_moisture": 0.55 * np.ones_like(H)}
        seq = [H, H + 1.0, H + 2.0]
        budgets = {"mass_balance_residual_m3": 0.0, "mass_balance_tolerance_m3": 1.0,
                   "water_input_proxy_m3": 123.0}
        res = np.abs(np.random.default_rng(0).normal(0.5, 0.2, 40))
        sigma = np.full(40, float(np.quantile(res, 0.9)) / 1.6416)
        rep = evaluate_naturalness(P, H, pixel_size_m=px, geology_pred=geology_pred, geology_reference=geology_ref,
                                   geology_source="synthetic_prior", environment_pred=env_pred,
                                   environment_reference=env_ref, environment_source="simulated",
                                   process_budgets=budgets, process_source="simulated_process",
                                   temporal_sequence=seq, temporal_source="simulated_sequence",
                                   uncertainty={"residuals": res, "sigma": sigma, "target_coverage": 0.9},
                                   compute_topology=False)
        for name in ("geological_consistency", "environmental_consistency", "process_consistency",
                     "temporal_consistency", "uncertainty_calibration"):
            self.assertTrue(rep["components"][name]["available"], name)
            self.assertGreaterEqual(rep["components"][name]["score"], 0.0)
            self.assertLessEqual(rep["components"][name]["score"], 1.0)
        self.assertFalse(rep["components"]["geological_consistency"]["measured_ground_truth"])
        self.assertIn("not exact 3D subsurface truth", rep["components"]["geological_consistency"]["details"]["warning"])
        self.assertFalse(rep["components"]["process_consistency"]["measured_ground_truth"])
        self.assertAlmostEqual(rep["components"]["process_consistency"]["score"], 1.0, places=6)
        self.assertTrue(rep["components"]["temporal_consistency"]["details"]["plausibility_only"])
        tm = temporal_consistency_metrics(seq, [0.0, 1.0, 2.0])
        self.assertLess(tm["second_difference_roughness"], 1e-6)
        with self.assertRaises(ValueError):
            temporal_consistency_metrics(seq, [0.0, 0.0, 1.0])
        # measured geology source flag follows explicit label, not a default
        rep_meas = evaluate_naturalness(P, H, pixel_size_m=px, geology_pred=geology_pred,
                                        geology_reference=geology_ref, geology_source="measured",
                                        compute_topology=False)
        self.assertTrue(rep_meas["components"]["geological_consistency"]["measured_ground_truth"])

    def test_naturalness_from_model_surface_and_measure_objective(self):
        H, px = self._field(24, 10.0)
        ref = Heightfield(H.shape[1], H.shape[0], 0.0, H.shape[0] * px, px, 3763, H.astype(np.float32),
                          {"vertical_reference": "MSL"})
        lo, hi = float(H.min()), float(H.max())
        def eval_fn(p):
            p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
            u = np.clip(p[:, 0] / px - 0.5, 0, H.shape[1] - 1); v = np.clip(p[:, 2] / px - 0.5, 0, H.shape[0] - 1)
            i0 = np.floor(u).astype(int); j0 = np.floor(v).astype(int)
            i1 = np.minimum(i0 + 1, H.shape[1] - 1); j1 = np.minimum(j0 + 1, H.shape[0] - 1)
            fx = u - i0; fz = v - j0
            h = (1 - fx) * (1 - fz) * H[j0, i0] + fx * (1 - fz) * H[j0, i1] + (1 - fx) * fz * H[j1, i0] + fx * fz * H[j1, i1]
            return p[:, 1] - h
        rep = naturalness_from_model_surface(eval_fn, ref, nx=14, nz=14, y_bounds=(lo - 20, hi + 25),
                                             reference_source="test_measured", reference_is_measured=True,
                                             config=NaturalnessConfig(include_aggregate=False),
                                             compute_topology=False)
        self.assertIn("geometric_accuracy", rep["available_components"])
        self.assertLess(rep["components"]["geometric_accuracy"]["error"], 1e-4)

    @unittest.skipUnless(REAL_DATA, "local prepared real DEM cache not available")
    def test_naturalness_objective_on_real_region_model(self):
        hf = Heightfield.load(ProjectPaths().cache_dir / "processed" / "madeira_central.tslh")
        bmin, bmax = domain_box_for_heightfield(hf)
        # trivial heightfield evaluator wrapped as model with eval_numpy; coarse surface extraction
        def surface_sdf(points):
            pts = np.asarray(points)
            # crude approximate planar field only to test plumbing, not accuracy
            return pts[:, 1] - (float(bmin[1]) + 0.25 * (float(bmax[1]) - float(bmin[1])))
        class _M:
            def eval_numpy(self, p):
                return surface_sdf(p)
        res = measure_model_naturalness(_M(), "madeira_central", nx=10, nz=10, include_topology=False)
        self.assertIn("naturalness_error", res)
        self.assertIn("naturalness_components", res)
        self.assertGreaterEqual(res["naturalness_error"], 0.0)
        self.assertLessEqual(res["naturalness_error"], 1.0)
        self.assertFalse(res["naturalness_components"]["geological_consistency"]["available"])


class TestGenerativeAndFeatureDiscovery(unittest.TestCase):
    def test_synthetic_landscape_presets_provenance_and_variation(self):
        self.assertEqual(len(PRESET_NAMES), len(LANDSCAPE_PRESETS))
        self.assertEqual(len(CONDITION_NAMES), 8)
        for preset in ("alpine_mountain_range", "volcanic_island", "coastal_cliff", "deep_ocean_trench"):
            hf1, c1 = generate_synthetic_landscape(preset, size=16, pixel_size_m=20.0, seed=0)
            hf2, _ = generate_synthetic_landscape(preset, size=16, pixel_size_m=20.0, seed=0)
            hf3, _ = generate_synthetic_landscape(preset, size=16, pixel_size_m=20.0, seed=1)
            np.testing.assert_array_equal(hf1.data, hf2.data)
            self.assertFalse(np.array_equal(hf1.data, hf3.data))
            self.assertTrue(hf1.metadata["synthetic"]); self.assertEqual(hf1.metadata["provenance"], "synthetic")
            self.assertIn("not measured terrain", hf1.metadata["note"])
            self.assertEqual(c1["condition_names"], CONDITION_NAMES)
            self.assertEqual(c1["categorical"][0], PRESET_NAMES.index(preset))
            self.assertTrue(np.allclose(hf1.data, hf1.data))
        with self.assertRaises(ValueError):
            generate_synthetic_landscape("not_a_preset")
        with self.assertRaises(ValueError):
            condition_vector("alpine_mountain_range", {"bad_condition": 1.0})

    def test_prototype_tokens_condition_compact_generative_baseline(self):
        ds = build_conditional_patch_dataset(["alpine_mountain_range", "volcanic_island"],
                                             n_per_preset=4, patch_size=8, pixel_size_m=20.0, seed=0)
        idx = FeatureDiscoveryIndex(20.0)
        items = [{"patch": ds["patches"][i], "provenance": "synthetic",
                  "source_id": f"synthetic_generator:{ds['preset_names'][i]}",
                  "region": ds["preset_names"][i]} for i in range(len(ds["patches"]))]
        idx.fit(items, n_clusters=2, contrastive_steps=2, contrastive_batch=8, augmentations=2,
                embed_dim=4, hidden_dim=8, seed=0, use_contrastive=False)
        tokens = idx.prototype_tokens(ds["patches"])
        self.assertEqual(tokens.shape, (len(ds["patches"]), 2))
        np.testing.assert_allclose(tokens.sum(axis=1), 1.0, atol=1e-9)
        numeric = np.concatenate([ds["numeric"], tokens], axis=1)
        cfg = {"latent_dim": 3, "hidden_dim": 12, "condition_hidden_dim": 8,
               "numeric_dim": int(numeric.shape[1]), "seed": 0}
        model, info = train_conditional_vae(ds["patches"][:6], {"numeric": numeric[:6], "categorical": ds["categorical"][:6]},
                                            config=cfg, steps=2, batch_size=4, lr=0.01,
                                            lambda_spectral=0.0, seed=0, pixel_size_m=20.0)
        self.assertEqual(model.numeric_dim, numeric.shape[1])
        samples = model.sample({"numeric": numeric[0], "categorical": ds["categorical"][0]}, n_samples=2, seed=0)
        self.assertEqual(samples.shape, (2, 8, 8))

    def test_conditional_vae_training_spectral_loss_evaluation_and_samples(self):
        presets = ["alpine_mountain_range", "volcanic_island", "coastal_cliff", "deep_ocean_trench"]
        ds = build_conditional_patch_dataset(presets, n_per_preset=5, patch_size=8, pixel_size_m=20.0, seed=0)
        self.assertEqual(ds["patches"].shape, (20, 8, 8))
        self.assertTrue(all(p == "synthetic" for p in ds["provenance"]))
        self.assertEqual(ds["numeric"].shape, (20, len(CONDITION_NAMES)))
        cfg = {"latent_dim": 4, "hidden_dim": 16, "condition_hidden_dim": 8, "seed": 3}
        model, info = train_conditional_vae(
            ds["patches"], {"numeric": ds["numeric"], "categorical": ds["categorical"]},
            config=cfg, steps=16, batch_size=12, lr=0.02, beta_kl=0.005,
            lambda_spectral=0.1, seed=1, pixel_size_m=20.0)
        self.assertGreater(info["final"]["loss"], 0.0)
        self.assertIn("spectral", info["final"])
        self.assertGreaterEqual(info["final"]["spectral"], 0.0)
        self.assertLess(info["history"][-1]["loss"], info["history"][0]["loss"] + 1.0)
        self.assertGreater(model.num_parameters(), 0)
        cond = condition_vector("alpine_mountain_range")
        samples = model.sample(cond, n_samples=3, seed=7)
        self.assertEqual(samples.shape, (3, 8, 8))
        self.assertTrue(np.isfinite(samples).all())
        # encode/decode and Tensor forward parity
        p0 = ds["patches"][:4]
        mean = info["data_mean"]; std = info["data_std"]
        enc = model.encode_numpy(p0, numeric=ds["numeric"][:4], categorical=ds["categorical"][:4])
        dec = model.decode_numpy(enc["mu"], numeric=ds["numeric"][:4], categorical=ds["categorical"][:4])
        out = model.forward((p0 - mean) / std, numeric=ds["numeric"][:4], categorical=ds["categorical"][:4],
                            eps=np.zeros((4, model.latent_dim)))
        np.testing.assert_allclose(out["mu"].data, enc["mu"], atol=1e-8)
        np.testing.assert_allclose(out["recon"].data.reshape(4, 8, 8) * std + mean, dec, atol=1e-8)
        # generation evaluation: diversity, conditioning response, memorization, spectral stats
        ev = evaluate_conditional_generation(model, ds, presets=presets, n_samples=4, seed=11)
        self.assertEqual(ev["generated_provenance"], "synthetic")
        self.assertGreater(ev["diversity"]["mean_within_preset_pairwise_rmse_m"], 0.0)
        self.assertGreater(ev["diversity"]["mean_inter_preset_centroid_rmse_m"], 0.0)
        self.assertEqual(ev["memorisation"]["near_duplicate_fraction"], 0.0)
        self.assertTrue(ev["held_out_evaluation"]["training_used_for_memorisation_check"])
        self.assertIn("anisotropy_mean", ev["spectral_summary"][presets[0]])
        # checkpoint roundtrip and patch -> Heightfield/SampleSet with simulated labels
        with tempfile.TemporaryDirectory() as td:
            p = save_conditional_vae(model, Path(td) / "vae.npz")
            m2, meta = load_conditional_vae(p)
            s1 = model.sample(cond, 2, seed=4); s2 = m2.sample(cond, 2, seed=4)
            np.testing.assert_allclose(s1, s2, atol=1e-12)
            hf = synthetic_patch_heightfield(s1[0], 20.0, cond)
            self.assertTrue(hf.metadata["synthetic"])
            ss = generated_sample_set(s1[0], 20.0, condition=cond, seed=0, n_surface=18, n_near=10,
                                      n_interior=4, n_exterior=4, n_uniform=4)
            self.assertTrue(np.all(ss.provenance == "simulated"))
            self.assertTrue(ss.metadata["synthetic"])
        with self.assertRaises(ValueError):
            ConditionalVAE(ConditionalVAEConfig(patch_size=3))
        # include_real_patches keeps measured patches separate with no invented conditions
        if REAL_DATA:
            ds_real = build_conditional_patch_dataset(["alpine_mountain_range"], n_per_preset=1, patch_size=8,
                                                      pixel_size_m=30.0, seed=0, include_real_patches=True)
            self.assertIn("measured_unlabeled_eval_patches", ds_real["provenance_counts"])
            if ds_real["real_eval_patches"]:
                self.assertEqual(len(ds_real["patches"]), 1)

    def test_feature_discovery_contrastive_clustering_search_and_provenance(self):
        patches = []
        for preset in ("alpine_mountain_range", "volcanic_island", "coastal_cliff", "deep_ocean_trench"):
            for k in range(2):
                hf, _ = generate_synthetic_landscape(preset, size=16, pixel_size_m=20.0, seed=k)
                patches += extract_heightfield_patches(hf, patch_size=8, stride=4, region=preset)
        self.assertGreater(len(patches), 20)
        self.assertTrue(all(p["provenance"] == "synthetic" for p in patches))
        d = patch_descriptor(patches[0]["patch"], 20.0)
        self.assertEqual(d.ndim, 1); self.assertTrue(np.isfinite(d).all())
        self.assertEqual(len(build_embedding_matrix([p["patch"] for p in patches[:3]], 20.0)), 3)
        self.assertEqual(augment_patch(patches[0]["patch"], 0).shape, (8, 8))
        # InfoNCE objective differentiates and optimizes
        rng = np.random.default_rng(0)
        X = rng.normal(size=(6, 12))
        proj = ContrastiveProjection(12, embed_dim=6, hidden_dim=10, seed=0)
        loss = info_nce_loss(proj.forward(X), proj.forward(X + 0.1 * rng.normal(size=X.shape)), temperature=0.2)
        loss.backward()
        self.assertIsNotNone(proj.W1.grad)
        self.assertGreater(float(np.abs(proj.W1.grad).max()), 0.0)
        # discovery index: contrastive + clustering + provenance links + query/save/load/tokens/sheet
        idx = FeatureDiscoveryIndex(20.0)
        fit = idx.fit(patches, n_clusters=4, contrastive_steps=12, contrastive_batch=12,
                      augmentations=3, embed_dim=8, hidden_dim=16, seed=0)
        self.assertEqual(fit["patches"], len(patches))
        self.assertEqual(fit["n_clusters"], 4)
        self.assertGreater(fit["contrastive"]["steps"], 0)
        self.assertIsNotNone(fit["contrastive"]["final_loss"])
        self.assertTrue(all(k.startswith("cluster_") for k in fit["cluster_metadata"]))
        for label, meta in fit["cluster_metadata"].items():
            self.assertIn("NOT an authoritative geological classification", meta["label_status"])
            self.assertGreater(meta["size"], 0)
            self.assertIn("provenance_counts", meta)
            self.assertIn("representative_source_id", meta)
        self.assertEqual(set(idx.assignments.tolist()), set(range(4)))
        qres = idx.query(patches[0]["patch"], top_k=3)
        self.assertEqual(qres["query_matches"][0]["index"], 0)
        self.assertAlmostEqual(qres["query_matches"][0]["cosine_similarity"], 1.0, places=6)
        self.assertIn("region", qres["query_matches"][0])
        self.assertTrue(qres["nearest_prototype"].startswith("cluster_"))
        toks = idx.prototype_tokens([p["patch"] for p in patches[:5]])
        self.assertEqual(toks.shape, (5, 4))
        np.testing.assert_allclose(toks.sum(axis=1), 1.0, atol=1e-9)
        with tempfile.TemporaryDirectory() as td:
            p = idx.save(Path(td) / "index.json")
            idx2 = FeatureDiscoveryIndex.load(p)
            self.assertEqual(len(idx2.records), len(patches))
            q2 = idx2.query(patches[0]["patch"], top_k=3)
            self.assertEqual(q2["query_matches"][0]["index"], 0)
            np.testing.assert_allclose(idx2.prototype_tokens([p["patch"] for p in patches[:5]]), toks, atol=1e-9)
            sheet = idx2.save_prototype_sheet(Path(td) / "prototypes.png", [p["patch"] for p in patches])
            if sheet is not None:
                self.assertTrue(sheet.exists())
        # non-contrastive deterministic embedding path
        idx_nc = FeatureDiscoveryIndex(20.0)
        fit_nc = idx_nc.fit(patches[:16], n_clusters=3, use_contrastive=False, embed_dim=6, seed=0)
        self.assertFalse(fit_nc["contrastive"]["enabled"])
        self.assertEqual(fit_nc["n_clusters"], 3)
        self.assertFalse(fit_nc["contrastive"]["enabled"])


class TestFeatureAwareLod(unittest.TestCase):
    def test_hydrology_uncertainty_conditioning_spatial_policy_and_sample_weights(self):
        n = 32; px = 10.0
        xs = (np.arange(n) + 0.5) * px; X, Z = np.meshgrid(xs, xs)
        # valley descending toward the centre line, then east; creates D8 channels
        H = 120.0 - 0.25 * X + 0.004 * (Z - 0.5 * n * px) ** 2 + 0.02 * X * (1.0 + 0.1 * np.sin(Z / 30.0))
        hf = Heightfield(n, n, 0.0, n * px, px, 3763, H.astype(np.float32), {})
        unc = np.zeros((n, n), dtype=np.float32); unc[: n // 2, : n // 2] = 0.95
        cond = np.zeros((n, n), dtype=np.float32); cond[n // 2:, n // 2:] = 0.8
        pol = spatial_importance_from_heightfield(hf, region_id="synthetic_lod", grid_size=4,
                                                  uncertainty_map=unc, conditioning_importance_map=cond,
                                                  derived_hydrology=True)
        self.assertEqual(len(pol["cells"]), 16)
        self.assertIn("hydrology", pol["components_used"])
        self.assertIn("uncertainty", pol["components_used"])
        self.assertIn("conditioning", pol["components_used"])
        self.assertTrue(pol["hydrology_context"]["available"])
        self.assertGreater(pol["hydrology_context"]["channel_cells"], 0)
        self.assertGreater(pol["feature_weights"]["hydrology"], 0.0)
        # high uncertainty / conditioning cells get non-zero components matching supplied maps
        tl = [c for c in pol["cells"] if c["ix"] == 0 and c["iz"] == 0][0]
        br = [c for c in pol["cells"] if c["ix"] == 3 and c["iz"] == 3][0]
        self.assertGreater(tl["components"]["uncertainty"], 0.5)
        self.assertGreater(br["components"]["conditioning"], 0.5)
        self.assertEqual(tl["components"]["conditioning"], 0.0)
        self.assertIn("uncertainty maps and conditioning-importance maps retain", pol["note"])
        for k in ("uncertainty_context", "conditioning_context", "provenance"):
            self.assertIn(k, pol)
        summary = spatial_lod_policy_summary(pol, [0, 1, 2, 3])
        self.assertEqual(sum(summary["level_counts"].values()), 16)
        self.assertEqual(len(summary["allocated_ladder_levels"]), 16)
        with self.assertRaises(ValueError):
            spatial_importance_from_heightfield(hf, grid_size=4, uncertainty_map=np.zeros((3, 3)))
        # sample weights emphasize high uncertainty/channel/callable conditioning maps
        rng = np.random.default_rng(0)
        pts = rng.uniform([0, 0, 0], [n * px, 0, n * px], (200, 3))
        from terrain_learning.datasets.groundtruth import SampleSet
        s = SampleSet(pts, np.zeros(200), np.full(200, "approx_heightfield"), np.ones(200, np.float32),
                      np.full(200, "derived"), np.full(200, "synthetic_lod"), np.full(200, "train"),
                      np.ones(200, np.float32), np.zeros(200, np.float32), np.zeros((200, 3)))
        w0 = spatial_feature_sample_weights(hf, s, derived_hydrology=False)
        w1 = spatial_feature_sample_weights(hf, s, derived_hydrology=True, uncertainty_map=unc,
                                             conditioning_importance_map=cond)
        self.assertEqual(w1.shape, w0.shape)
        self.assertTrue(np.all(np.isfinite(w1)) and np.all(w1 >= 1.0))
        self.assertGreater(float(np.mean(w1 - w0)), 0.0)
        with self.assertRaises(ValueError):
            spatial_feature_sample_weights(hf, s, uncertainty_map=np.zeros((2, 2)))


class TestCausalSubsurfaceAndTransfer(unittest.TestCase):
    def test_causal_graph_validation_interventions_and_honesty(self):
        g = default_geological_causal_graph()
        self.assertEqual(g.validate(), [])
        inspect = g.inspect()
        self.assertGreater(inspect["evidence_counts"]["process_model"], 0)
        self.assertGreater(inspect["evidence_counts"]["hypothesis"], 0)
        self.assertIn("not proven", inspect["disclaimer"].lower())
        self.assertIn("erosion_rate", g.descendants("precipitation"))
        self.assertIn("precipitation", g.ancestors("erosion_rate"))
        self.assertIsNotNone(g.edges_between("tectonic_uplift", "elevation"))
        with self.assertRaises(KeyError):
            g.add_edge("missing", "elevation", 1, "x")
        with self.assertRaises(ValueError):
            g.add_edge("tectonic_uplift", "elevation", 1, "duplicate")
        bad = CausalGraph("cycle")
        bad.add_node("a", "condition"); bad.add_node("b", "process")
        bad.add_edge("a", "b", 1, "m"); bad.add_edge("b", "a", 1, "m")
        self.assertTrue(any("cycle" in p for p in bad.validate()))
        g2 = CausalGraph.from_dict(g.to_dict())
        self.assertEqual(g2.validate(), [])
        self.assertEqual(len(g2.edges), len(g.edges))
        # controlled paired simulation interventions (synthetic response, deterministic)
        hf = _synthetic_hf(w=18, h=18, px=10.0)
        cfg = {"steps": 6, "erosion_k": 0.02, "uplift_rate_m_per_step": 0.05, "dt": 1.0}
        r_precip = run_causal_intervention(hf, "precipitation", 2.0, graph=g, config=cfg)
        self.assertTrue(r_precip["synthetic"])
        self.assertTrue(r_precip["initial_terrain_identical"])
        self.assertIn("simulated response only", r_precip["evidence"])
        self.assertEqual(r_precip["do_node"], "precipitation")
        self.assertEqual(set(r_precip["response_delta"]), set(r_precip["control_metrics"]))
        self.assertTrue(all(np.isfinite(list(r_precip["response_delta"].values()))))
        # deterministic rerun
        r_precip2 = run_causal_intervention(hf, "precipitation", 2.0, graph=g, config=cfg)
        self.assertEqual(r_precip["response_delta"], r_precip2["response_delta"])
        # uplift should raise elevation relative to control; more rock resistance reduces erosion
        r_uplift = run_causal_intervention(hf, "uplift", 3.0, graph=g, config=cfg)
        self.assertGreater(r_uplift["response_delta"]["mean_elevation_m"], 0.0)
        r_rock = run_causal_intervention(hf, "rock_resistance", 5.0, graph=g, config=cfg)
        self.assertGreater(r_rock["response_delta"]["mean_elevation_m"], 0.0)
        r_sea = run_causal_intervention(hf, "sea_level", 2.0, graph=g, config=cfg)
        self.assertGreaterEqual(r_sea["response_delta"]["flooded_fraction"], 0.0)
        with self.assertRaises(ValueError):
            run_causal_intervention(hf, "unknown", 1.0)
        with self.assertRaises(ValueError):
            run_causal_intervention(hf, "precipitation")
        many = evaluate_causal_interventions(hf, {"uplift": 2.0, "precipitation": 2.0}, graph=g, config=cfg)
        self.assertEqual(set(many["interventions"]), {"uplift", "precipitation"})
        self.assertIn("interventions", many)

    def test_layered_subsurface_and_separate_water_semantics(self):
        hf = _synthetic_hf(w=20, h=20, px=10.0)
        sub = LayeredSubsurfaceModel.from_synthetic_priors(
            hf, thicknesses_m=[3.0, 7.0, 15.0], material_classes=[1, 2, 3],
            names=["soil", "sediment", "bedrock"], uncertainty_m=2.0)
        man = sub.layers_manifest()
        self.assertEqual(man["provenance_summary"]["measured_layers"], 0)
        self.assertEqual(man["provenance_summary"]["synthetic_or_prior_layers"], 3)
        self.assertIn("NOT observed", man["provenance_summary"]["warning"])
        fm = sub.field_metadata()
        self.assertFalse(fm["exact_sdf"])
        x = z = 100.0
        h = float(hf.sample(np.array([x]), np.array([z]))[0])
        pts = np.array([[x, h + 1.0, z], [x, h - 1.0, z], [x, h - 5.0, z], [x, h - 12.0, z], [x, h - 30.0, z]])
        q = sub.query(pts)
        self.assertEqual(list(q["material_class"]), [0, 1, 2, 3, 0])
        self.assertEqual(list(q["unit_soil"]), [0.0, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual(list(q["unit_sediment"]), [0.0, 0.0, 1.0, 0.0, 0.0])
        self.assertEqual(list(q["unit_bedrock"]), [0.0, 0.0, 0.0, 1.0, 0.0])
        self.assertGreater(q["terrain_surface_sdf"][0], 0.0)
        self.assertLess(q["terrain_surface_sdf"][1], 0.0)
        self.assertLess(q["unit_sdf_soil"][1], 0.0 + 3.0)
        self.assertGreater(q["unit_sdf_soil"][1], 0.0)
        self.assertAlmostEqual(q["depth_bedrock_top"][0], 10.0, places=4)
        with self.assertRaises(ValueError):
            LayeredSubsurfaceModel.from_synthetic_priors(hf, thicknesses_m=[3.0, -1.0], material_classes=[1, 2])
        bad_layers = [
            GeologicalLayer("a", 1, hf, lambda x, z: hf.sample(x, z) - 5.0),
            GeologicalLayer("b", 2, hf, lambda x, z: hf.sample(x, z) - 2.0),
        ]
        with self.assertRaises(ValueError):
            LayeredSubsurfaceModel(hf, bad_layers)
        with self.assertRaises(ValueError):
            LayeredSubsurfaceModel(hf, [])
        # separate water fields: ocean water, lake and river surfaces kept apart from solid terrain
        w = h = 16; px = 10.0
        xs = (np.arange(w) + 0.5) * px; X, Z = np.meshgrid(xs, xs)
        solid = np.where(X < 80.0, 12.0 + 0.2 * (80.0 - X), -4.0 - 0.6 * (X - 80.0))
        hf_solid = Heightfield(w, h, 0.0, h * px, px, 3763, solid.astype(np.float32),
                               {"vertical_reference": "MSL"})
        ocean_mask = X >= 80.0
        lake_level = np.where((X < 40) & (Z < 80), 26.0, np.nan).astype(np.float32)
        lake_hf = Heightfield(w, h, 0.0, h * px, px, 3763, lake_level, {"vertical_reference": "MSL"})
        river_level = np.full((h, w), 30.0, dtype=np.float32)
        river_hf = Heightfield(w, h, 0.0, h * px, px, 3763, river_level, {})
        wf = SeparateWaterField(hf_solid, sea_level_m=0.0, ocean_mask=ocean_mask,
                                lake_surfaces={"lake": lake_hf}, river_levels={"river": river_hf})
        pts_o = np.array([[120.0, -2.0, 50.0], [120.0, 2.0, 50.0], [120.0, -35.0, 50.0], [20.0, 10.0, 20.0]])
        qo = wf.query(pts_o)
        deep_seabed = float(hf_solid.sample(np.array([120.0]), np.array([50.0]))[0])
        self.assertGreater(qo["solid_sdf"][0], 0.0)          # point in water column is outside solid seabed
        self.assertEqual(qo["ocean_water_inside"][0], 1.0)   # between seabed (~-28) and sea surface 0
        self.assertEqual(qo["ocean_water_inside"][1], 0.0)   # above sea surface -> not water
        self.assertEqual(qo["ocean_water_inside"][2], 0.0)   # below seabed -> solid, not water
        self.assertEqual(qo["ocean_water_inside"][3], 0.0)   # land
        self.assertAlmostEqual(qo["ocean_surface_elevation_m"][0], 0.0)
        self.assertTrue(np.isnan(qo["ocean_surface_elevation_m"][3]))
        self.assertLess(deep_seabed, qo["ocean_surface_elevation_m"][0])
        self.assertGreater(qo["ocean_water_thickness_m"][0], 0.0)
        self.assertTrue(np.isfinite(qo["ocean_water_sdf"][0]))
        self.assertIn("ocean_water_sdf", wf.manifest()["separate_fields"])
        self.assertIn("water surface", wf.manifest()["note"])
        # Python multi-field TSLM export preserves provenance and query parity
        from terrain_learning.export.tslm import (
            eval_layered_tslm, eval_tslm, export_layered_subsurface_model, read_tslm_raw,
        )
        probe = np.array([[x, h + 1.0, z], [x, h - 1.0, z], [x, h - 5.0, z],
                          [x, h - 12.0, z], [x, h - 30.0, z]])
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "subsurface.tslm"
            manifest = export_layered_subsurface_model(sub, path, "subsurface_test")
            self.assertEqual(manifest["kind"], "layered_subsurface_implicit")
            self.assertEqual(manifest["layers_manifest"]["provenance_summary"]["synthetic_or_prior_layers"], 3)
            self.assertFalse(manifest["field_classification"]["is_exact_sdf"])
            self.assertFalse(manifest["runtime_support"]["native_cpp"])
            self.assertFalse(manifest["runtime_support"]["vulkan"])
            loaded, blocks = read_tslm_raw(path, verify=True)
            self.assertEqual(loaded["kind"], "layered_subsurface_implicit")
            self.assertEqual(len(loaded["layers"]), 3)
            q_tslm = eval_layered_tslm(loaded, probe, blocks)
            q_model = sub.query(probe)
            self.assertEqual(set(q_tslm), set(q_model))
            for key in q_model:
                np.testing.assert_allclose(q_tslm[key], q_model[key], atol=1e-4, equal_nan=True)
            with self.assertRaises(ValueError):
                eval_tslm(loaded, probe, blocks)
        self.assertGreater(float(qo["lake_lake_thickness_m"][3]), 0.0)
        self.assertGreater(float(qo["river_river_thickness_m"][3]), 0.0)
        with self.assertRaises(ValueError):
            SeparateWaterField(hf_solid, lake_surfaces={"bad": _synthetic_hf(w=5, h=5)})
        with self.assertRaises(ValueError):
            SeparateWaterField(hf_solid, ocean_mask=np.zeros((2, 2), dtype=bool))

    @unittest.skipUnless(REAL_DATA, "local prepared real DEM cache not available")
    def test_evolution_engine_measures_naturalness_objective(self):
        from terrain_learning.evolution.engine import EvolutionEngine
        cfg = {
            "name": "earth_evolution_unit", "region": "madeira_central", "seed": 3,
            "population_size": 2, "generations": 1, "elitism": 1,
            "mutation_rate": 0.7, "crossover_rate": 0.3,
            "val_box_local": [2550.0, 2550.0, 3450.0, 3450.0],
            "sample_cache_tag": "evolution_small", "graph_fit_steps": 6,
            "graph_fit_points": 80, "graph_fit_lr": 0.06,
            "topology_dims": [6, 3, 6],
            "limits": {"max_graph_nodes": 48, "max_graph_parameters": 350},
            "objectives": ["val_mae_m", "topology_violations", "serialized_kb",
                           "inference_us_per_point", "naturalness_error", "model_memory_kb"],
            "naturalness_grid": 5, "naturalness_levels": 24, "naturalness_iters": 6,
            "naturalness_topology": False, "inference_timing_repeats": 1,
        }
        with tempfile.TemporaryDirectory() as td:
            eng = EvolutionEngine(cfg, run_dir=Path(td) / "run")
            res = eng.run()
            self.assertEqual(len(res.get("failures", [])), 0)
            self.assertGreaterEqual(res.get("archive_size", 0), 1)
            self.assertEqual(len(res.get("history", [])), 1)
            for entry in eng.archive.entries.values():
                m = entry.metrics
                self.assertIn("naturalness_error", m)
                self.assertIsNotNone(m["naturalness_error"])
                self.assertTrue(0.0 <= float(m["naturalness_error"]) <= 1.0)
                self.assertGreater(len(m.get("naturalness_available_components", [])), 0)
                self.assertAlmostEqual(m["model_memory_kb"], m["parameter_count"] * 4.0 / 1024.0, places=6)
                self.assertIn("naturalness_error", entry.objective_names)

    def test_few_shot_transfer_and_evolution_objectives(self):
        rng = np.random.default_rng(0)
        def samples(n, seed, val=False):
            r = np.random.default_rng(seed); p = r.uniform([0, 0, 0], [60, 40, 60], (n, 3))
            t = p[:, 1] - (18.0 + 0.1 * p[:, 0])
            return SampleSet(p, t, np.full(n, "approx_heightfield"), np.ones(n, np.float32),
                             np.full(n, "measured"), np.full(n, "region"), np.full(n, "val" if val else "train"),
                             np.ones(n, np.float32), np.zeros(n, np.float32), np.zeros((n, 3)),
                             metadata={"domain_min": [0, 0, 0], "domain_max": [60, 40, 60]})
        base = NeuralSdf(merge_neural_config({"encoding": "fourier", "fourier": {"num_frequencies": 2},
                                              "mlp": {"width": 8, "depth_hidden": 1}, "seed": 0}),
                         [0, 0, 0], [60, 40, 60])
        before = {k: v.copy() for k, v in base.param_state().items()}
        res = few_shot_adapt(base, samples(48, 1), samples(32, 2, val=True), target=samples(28, 3),
                             steps=6, batch_size=16, lr=0.01, distance_scale=20.0, seed=0)
        for k in ("support_samples", "val_samples", "steps", "train_seconds", "seconds_per_step",
                  "before_val_weighted_mae_m", "after_val_weighted_mae_m", "val_delta_weighted_mae_m",
                  "gradient_steps", "target_region"):
            self.assertIn(k, res["metrics"])
        self.assertEqual(res["metrics"]["support_samples"], 48)
        self.assertEqual(res["metrics"]["gradient_steps"], 6)
        self.assertGreaterEqual(res["metrics"]["train_seconds"], 0.0)
        self.assertTrue(np.isfinite(res["metrics"]["val_delta_weighted_mae_m"]))
        self.assertIn("before_weighted_mae_m", res["metrics"]["target_region"])
        # base model is not mutated (adaptation works on a clone)
        for k, v in before.items():
            np.testing.assert_array_equal(base.param_state()[k], v)
        self.assertNotIn("naturalness_error", SUPPORTED_OBJECTIVES[:0])  # sanity
        for obj in ("naturalness_error", "spectral_consistency_error", "hydrological_consistency_error", "model_memory_kb"):
            self.assertIn(obj, SUPPORTED_OBJECTIVES)
        with tempfile.TemporaryDirectory() as td:
            eng = EvolutionEngine({"name": "earth_test_engine", "seed": 0, "population_size": 1, "generations": 1,
                                   "objectives": ["val_mae_m", "naturalness_error", "model_memory_kb"],
                                   "run_dir": td}, run_dir=Path(td) / "run")
            genome = Genome(id="g0", generation=0, kind="neural", neural=base.config.data)
            m = {"val_mae_m": 2.0, "topology_violations": 0, "graph_nodes": 0,
                 "serialized_bytes": 4000, "parameter_count": 1000, "val_rmse_m": 2.5,
                 "inference_us_per_point": 1.0, "constraint_violations": [],
                 "naturalness_error": 0.25, "spectral_consistency_error": 0.3,
                 "hydrological_consistency_error": 0.2}
            eng._assemble_objectives(m, genome)
            self.assertAlmostEqual(m["model_memory_kb"], 1000 * 4.0 / 1024.0, places=6)
            self.assertEqual(m["objective_vector"], [2.0, 0.25, m["model_memory_kb"]])
            self.assertIn("naturalness_error/spectral_consistency_error", json.dumps(m["objective_notes"]))
        # new configs are present and JSON-valid
        for name in ("earth_multimodal.json", "earth_npl.json", "earth_conditioned.json",
                     "earth_temporal.json", "earth_generative.json", "earth_benchmark.json"):
            p = ProjectPaths().configs_dir / name
            self.assertTrue(p.exists(), name)
            self.assertIsInstance(json.loads(p.read_text()), dict)


if __name__ == "__main__":
    unittest.main()
