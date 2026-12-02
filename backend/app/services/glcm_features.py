"""GLCM (Gray Level Co-occurrence Matrix) texture feature extraction using scikit-image."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from skimage.feature import graycomatrix, graycoprops

from app.config import settings
from app.services.preprocessing import PreprocessedLeaf


GLCM_PROPERTIES: Tuple[str, ...] = (
    "contrast",
    "dissimilarity",
    "homogeneity",
    "energy",
    "correlation",
    "ASM",
)

GLCM_FEATURE_NAMES: List[str] = [
    f"glcm_{prop.lower()}_{agg}"
    for prop in GLCM_PROPERTIES
    for agg in ("mean", "std")
]


def _quantize_grayscale(gray: np.ndarray, levels: int) -> np.ndarray:
    """Uniformly quantize an 8-bit grayscale image into [0, levels - 1]."""
    quantized = np.floor((gray.astype(np.float64) / 256.0) * levels).astype(np.uint8)
    return np.clip(quantized, 0, levels - 1)


def extract_glcm_features(
    leaf: PreprocessedLeaf,
    levels: int | None = None,
    distances: Sequence[int] | None = None,
    angles_deg: Sequence[int] | None = None,
) -> Tuple[np.ndarray, Dict[str, float], List[List[float]]]:
    """Compute symmetric, normalized GLCM across configured distances & angles.

    Extracts Contrast, Dissimilarity, Homogeneity, Energy, Correlation, and ASM,
    aggregating across all (distance, angle) pairs via mean and standard deviation.
    Also returns a downsampled 16x16 co-occurrence matrix preview for explainability.
    """
    num_levels = levels or settings.glcm_levels
    dists = list(distances or settings.glcm_distances)
    angles_rad = [np.deg2rad(a) for a in (angles_deg or settings.glcm_angles_deg)]

    # Crop tightly to leaf bounding box when leaf occupies < 90% of image to focus texture
    ys, xs = np.where(leaf.leaf_mask)
    if ys.size > 0 and xs.size > 0:
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        roi_gray = leaf.gray[y0:y1, x0:x1]
    else:
        roi_gray = leaf.gray

    if roi_gray.shape[0] < 4 or roi_gray.shape[1] < 4:
        roi_gray = leaf.gray

    quantized = _quantize_grayscale(roi_gray, num_levels)

    glcm = graycomatrix(
        quantized,
        distances=dists,
        angles=angles_rad,
        levels=num_levels,
        symmetric=True,
        normed=True,
    )

    values: List[float] = []
    for prop in GLCM_PROPERTIES:
        prop_matrix = graycoprops(glcm, prop)  # shape: (len(dists), len(angles_rad))
        values.append(float(np.mean(prop_matrix)))
        values.append(float(np.std(prop_matrix)))

    vector = np.nan_to_num(np.array(values, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    stats_dict = {name: round(float(val), 6) for name, val in zip(GLCM_FEATURE_NAMES, vector)}

    # Mean normalized co-occurrence matrix across distances & angles, pooled to 16x16 for UI
    mean_glcm = np.mean(glcm, axis=(2, 3))
    pool = max(1, num_levels // 16)
    pooled_size = num_levels // pool
    pooled = (
        mean_glcm[: pooled_size * pool, : pooled_size * pool]
        .reshape(pooled_size, pool, pooled_size, pool)
        .sum(axis=(1, 3))
    )
    matrix_preview = [[round(float(cell), 6) for cell in row] for row in pooled]

    return vector, stats_dict, matrix_preview
