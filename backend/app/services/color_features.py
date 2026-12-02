"""Color feature extraction across RGB, HSV, and CIELAB spaces on segmented leaf pixels."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from app.services.preprocessing import PreprocessedLeaf


COLOR_FEATURE_NAMES: List[str] = [
    "rgb_r_mean",
    "rgb_g_mean",
    "rgb_b_mean",
    "rgb_r_std",
    "rgb_g_std",
    "rgb_b_std",
    "hsv_h_mean",
    "hsv_s_mean",
    "hsv_v_mean",
    "hsv_h_std",
    "hsv_s_std",
    "hsv_v_std",
    "lab_l_mean",
    "lab_a_mean",
    "lab_b_mean",
    "lab_l_std",
    "lab_a_std",
    "lab_b_std",
    "excess_green_mean",
    "green_red_ratio",
    "chlorotic_necrotic_ratio",
]


def extract_color_features(leaf: PreprocessedLeaf) -> Tuple[np.ndarray, Dict[str, float]]:
    """Extract 21 deterministic color features strictly from the segmented leaf mask."""
    mask = leaf.leaf_mask
    if not np.any(mask):
        mask = np.ones(leaf.gray.shape, dtype=bool)

    rgb_pixels = leaf.rgb[mask].astype(np.float64)
    hsv_pixels = leaf.hsv[mask].astype(np.float64)
    lab_pixels = leaf.lab[mask].astype(np.float64)

    rgb_means = np.mean(rgb_pixels, axis=0)
    rgb_stds = np.std(rgb_pixels, axis=0)

    hsv_means = np.mean(hsv_pixels, axis=0)
    hsv_stds = np.std(hsv_pixels, axis=0)

    lab_means = np.mean(lab_pixels, axis=0)
    lab_stds = np.std(lab_pixels, axis=0)

    r_mean, g_mean, b_mean = float(rgb_means[0]), float(rgb_means[1]), float(rgb_means[2])
    exg_mean = float(np.mean(2.0 * rgb_pixels[:, 1] - rgb_pixels[:, 0] - rgb_pixels[:, 2]))
    green_red_ratio = float(g_mean / max(r_mean, 1.0))

    # Ratio of pixels flagged by chromatic lesion/chlorosis heuristic within the leaf mask
    lesion_ratio = float(np.sum(leaf.lesion_mask) / max(int(np.sum(mask)), 1))

    vector = np.array(
        [
            r_mean,
            g_mean,
            b_mean,
            float(rgb_stds[0]),
            float(rgb_stds[1]),
            float(rgb_stds[2]),
            float(hsv_means[0]),
            float(hsv_means[1]),
            float(hsv_means[2]),
            float(hsv_stds[0]),
            float(hsv_stds[1]),
            float(hsv_stds[2]),
            float(lab_means[0]),
            float(lab_means[1]),
            float(lab_means[2]),
            float(lab_stds[0]),
            float(lab_stds[1]),
            float(lab_stds[2]),
            exg_mean,
            green_red_ratio,
            lesion_ratio,
        ],
        dtype=np.float64,
    )

    vector = np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0)
    stats_dict = {name: round(float(val), 6) for name, val in zip(COLOR_FEATURE_NAMES, vector)}
    return vector, stats_dict
