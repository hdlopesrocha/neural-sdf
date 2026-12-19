"""Explicit mathematical field classification for SDF targets and models.

A signed scalar field is not automatically an exact signed distance function.
This module defines the four canonical classes required across datasets,
training, validation and exported metadata:

    EXACT_SDF               exact signed Euclidean distance to the zero set
    APPROXIMATE_SDF         signed field whose zero set matches the intended
                            surface and whose magnitude approximates distance
                            (may be conservative / non-unit-gradient)
    IMPLICIT_FIELD          reliable sign/zero set but no distance semantics
    UNKNOWN_DISTANCE_FIELD  provenance/sign/magnitude not established

Legacy target types stored in older SampleSet files are mapped to these
classes on load; consumers must not silently upgrade an approximate field to
EXACT_SDF.
"""

from __future__ import annotations

from typing import Any

import numpy as np

EXACT_SDF = "EXACT_SDF"
APPROXIMATE_SDF = "APPROXIMATE_SDF"
IMPLICIT_FIELD = "IMPLICIT_FIELD"
UNKNOWN_DISTANCE_FIELD = "UNKNOWN_DISTANCE_FIELD"

FIELD_CLASSES = (EXACT_SDF, APPROXIMATE_SDF, IMPLICIT_FIELD, UNKNOWN_DISTANCE_FIELD)
FIELD_CLASS_DTYPE = "U24"

# Legacy / per-sample target types -> field class.
# ``exact_sdf`` is used only for exact analytic/zero-surface constraints;
# ``approx_heightfield``, ``voxel_sdf`` and ``approx_sdf`` (simulated cave and
# other analytic approximations) are approximate surface fields.
TARGET_TYPE_TO_FIELD_CLASS: dict[str, str] = {
    "exact_sdf": EXACT_SDF,
    "approx_sdf": APPROXIMATE_SDF,
    "approx_heightfield": APPROXIMATE_SDF,
    "voxel_sdf": APPROXIMATE_SDF,
    "vertical_residual": IMPLICIT_FIELD,
    "unsigned_distance": IMPLICIT_FIELD,
    "occupancy": IMPLICIT_FIELD,
    "implicit_field": IMPLICIT_FIELD,
    "missing": UNKNOWN_DISTANCE_FIELD,
}

TARGET_TYPE_WEIGHT: dict[str, float] = {
    "exact_sdf": 1.0,
    "approx_sdf": 1.0,
    "approx_heightfield": 1.0,
    "voxel_sdf": 0.8,
    "vertical_residual": 0.0,
    "unsigned_distance": 0.0,
    "occupancy": 0.0,
    "implicit_field": 0.0,
    "missing": 0.0,
}

# Whether a unit-gradient (Eikonal) objective is mathematically appropriate for
# a field class when the loss is in field-aware ("auto") mode.
EIKONAL_UNIT_APPLICABLE: dict[str, bool] = {
    EXACT_SDF: True,
    APPROXIMATE_SDF: False,   # gated by explicit lambda_eikonal_approx
    IMPLICIT_FIELD: False,
    UNKNOWN_DISTANCE_FIELD: False,
}

PRIMITIVE_FIELD_CLASS: dict[str, str] = {
    "plane": EXACT_SDF,          # when n is unit; non-unit n scales the field
    "sphere": EXACT_SDF,
    "box": EXACT_SDF,
    "rounded_box": EXACT_SDF,
    "capsule": EXACT_SDF,        # constant-radius capsule
    "cylinder": EXACT_SDF,
    "torus": EXACT_SDF,
    "ellipsoid": APPROXIMATE_SDF,
    "cone": APPROXIMATE_SDF,     # tapered capsule / varying radii
    "heightfield_patch": APPROXIMATE_SDF,
    "ridge_segment": APPROXIMATE_SDF,
    "valley_segment": APPROXIMATE_SDF,
    "channel_segment": APPROXIMATE_SDF,
    "cliff_segment": APPROXIMATE_SDF,
}


def is_valid_field_class(value: Any) -> bool:
    return str(value) in FIELD_CLASSES


def normalize_field_class(value: Any, default: str = UNKNOWN_DISTANCE_FIELD) -> str:
    s = str(value).strip().upper() if value is not None else ""
    if s in FIELD_CLASSES:
        return s
    # accept legacy lowercase names as a convenience
    t = str(value).strip().lower() if value is not None else ""
    if t in TARGET_TYPE_TO_FIELD_CLASS:
        return TARGET_TYPE_TO_FIELD_CLASS[t]
    return default


def classify_target_type(target_type: str | Any) -> str:
    """Map one legacy target type string to a canonical field class."""
    return TARGET_TYPE_TO_FIELD_CLASS.get(str(target_type), UNKNOWN_DISTANCE_FIELD)


def infer_field_classes(target_types: np.ndarray | list[str]) -> np.ndarray:
    """Vectorised mapping of target_type strings to canonical field classes."""
    arr = np.asarray(target_types, dtype=str)
    out = np.empty(arr.shape[0], dtype=FIELD_CLASS_DTYPE)
    for i, t in enumerate(arr.tolist()):
        out[i] = classify_target_type(t)
    return out


def field_classification_summary(field_classes: np.ndarray | list[str],
                                 target_types: np.ndarray | list[str] | None = None) -> dict[str, Any]:
    """Serialisable summary of the field classes present in a sample set.

    The dominant class is the strictest applicable one (EXACT only if every
    sample is exact; otherwise APPROXIMATE if any approximate etc.) while the
    per-class counts always list every class actually present.
    """
    fc = np.asarray(field_classes, dtype=str)
    values, counts = np.unique(fc, return_counts=True) if fc.size else (np.array([]), np.array([]))
    class_counts = {str(v): int(c) for v, c in zip(values.tolist(), counts.tolist())}
    if class_counts.get(APPROXIMATE_SDF, 0) > 0:
        overall = APPROXIMATE_SDF
    elif class_counts.get(UNKNOWN_DISTANCE_FIELD, 0) > 0:
        overall = UNKNOWN_DISTANCE_FIELD
    elif class_counts.get(IMPLICIT_FIELD, 0) > 0:
        overall = IMPLICIT_FIELD
    elif class_counts.get(EXACT_SDF, 0) > 0:
        overall = EXACT_SDF
    else:
        overall = UNKNOWN_DISTANCE_FIELD
    summary: dict[str, Any] = {
        "dominant_field_class": overall,
        "class_counts": class_counts,
        "is_exact_sdf": bool(overall == EXACT_SDF and class_counts and
                             set(class_counts.keys()) == {EXACT_SDF}),
        "legacy_target_types": sorted({str(t) for t in np.asarray(target_types, dtype=str).tolist()})
        if target_types is not None else [],
    }
    return summary


def model_distance_validity_metadata(kind: str,
                                     validation_metrics: dict[str, Any] | None = None,
                                     *,
                                     bound_validation_method: str | None = None) -> dict[str, Any]:
    """Build the distance-field validity metadata block for TSLM manifests.

    This is deliberately separate from the Lipschitz upper bound: a Lipschitz
    bound does not prove that a learned field is an exact SDF.
    """
    vm = validation_metrics or {}

    def pick(*keys):
        for k in keys:
            v = vm.get(k)
            if isinstance(v, (int, float)) and v == v:
                return float(v)
        return None

    methods = {
        "neural_mlp": "analytic_lipschitz_bound_only; surface/eikonal/normal validity estimated on recorded validation samples when available",
        "symbolic_graph": "graph_operator_bound_unvalidated; terrain primitives approximate; validation metrics when available",
        "hybrid": "mixed_bound_unvalidated; residual analytic bound + graph operator bound; validation metrics when available",
    }
    return {
        "is_exact_sdf": False,
        "field_class": APPROXIMATE_SDF,
        "eikonal_error": pick("eikonal_residual_mean", "val_eikonal_residual"),
        "surface_error_m": pick("val_weighted_mae_m", "val_surface_mae_m", "height_mae_m", "surface_error_m"),
        "normal_angle_deg": pick("normal_angle_mean_deg", "val_normal_angle_deg"),
        "gradient_accuracy": None,
        "numerical_uncertainty": "float32 storage and runtime arithmetic; no certified global numerical error bound",
        "empirical_uncertainty": None,
        "validated_error_bound_m": None,
        "bound_validation_method": bound_validation_method or methods.get(kind, "not_validated"),
        "note": ("A valid Lipschitz upper bound supports conservative stepping but does not imply "
                 "that the field is an exact Euclidean signed distance function."),
    }
