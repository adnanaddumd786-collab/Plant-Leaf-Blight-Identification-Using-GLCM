"""Feature fusion combining Color and GLCM texture vectors with consistent ordering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from app.config import settings
from app.services.color_features import COLOR_FEATURE_NAMES, extract_color_features
from app.services.glcm_features import GLCM_FEATURE_NAMES, extract_glcm_features
from app.services.preprocessing import PreprocessedLeaf


COMBINED_FEATURE_NAMES: List[str] = COLOR_FEATURE_NAMES + GLCM_FEATURE_NAMES


@dataclass
class ExtractedFeatures:
    color_vector: np.ndarray
    glcm_vector: np.ndarray
    combined_vector: np.ndarray
    color_stats: Dict[str, float]
    glcm_stats: Dict[str, float]
    glcm_matrix_preview: List[List[float]]


def get_feature_config(
    glcm_levels: int | None = None,
    apply_denoise: bool | None = None,
) -> Dict[str, object]:
    """Return canonical feature extraction configuration stored alongside trained models."""
    return {
        "target_size": settings.target_size,
        "apply_denoise": settings.apply_gaussian_denoise if apply_denoise is None else apply_denoise,
        "glcm_levels": glcm_levels or settings.glcm_levels,
        "glcm_distances": list(settings.glcm_distances),
        "glcm_angles_deg": list(settings.glcm_angles_deg),
        "color_feature_names": list(COLOR_FEATURE_NAMES),
        "glcm_feature_names": list(GLCM_FEATURE_NAMES),
        "combined_feature_names": list(COMBINED_FEATURE_NAMES),
    }


def extract_fused_features(
    leaf: PreprocessedLeaf,
    glcm_levels: int | None = None,
) -> ExtractedFeatures:
    """Extract color and GLCM vectors and validate finite concatenated output."""
    color_vec, color_stats = extract_color_features(leaf)
    glcm_vec, glcm_stats, glcm_preview = extract_glcm_features(leaf, levels=glcm_levels)

    combined = np.concatenate([color_vec, glcm_vec]).astype(np.float64)
    if not np.all(np.isfinite(combined)):
        combined = np.nan_to_num(combined, nan=0.0, posinf=0.0, neginf=0.0)

    return ExtractedFeatures(
        color_vector=color_vec,
        glcm_vector=glcm_vec,
        combined_vector=combined,
        color_stats=color_stats,
        glcm_stats=glcm_stats,
        glcm_matrix_preview=glcm_preview,
    )
