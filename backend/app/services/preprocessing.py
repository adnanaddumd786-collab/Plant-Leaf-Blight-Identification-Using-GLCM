"""Image processing, validation, segmentation, and color-space conversion."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from app.config import settings


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails format, size, or decoding checks."""


@dataclass
class PreprocessedLeaf:
    rgb: np.ndarray              # (H, W, 3) uint8
    hsv: np.ndarray              # (H, W, 3) uint8 (OpenCV H:[0,179], S:[0,255], V:[0,255])
    lab: np.ndarray              # (H, W, 3) uint8 (OpenCV L, a, b in [0,255])
    gray: np.ndarray             # (H, W) uint8
    leaf_mask: np.ndarray        # (H, W) bool foreground leaf mask
    lesion_mask: np.ndarray      # (H, W) bool dark/brown lesion heuristic mask within leaf
    original_width: int
    original_height: int
    channels: int
    blur_score: float
    leaf_coverage_ratio: float
    estimated_leaf_components: int
    warnings: List[str]


def validate_and_decode_image(file_bytes: bytes, filename: str) -> Tuple[np.ndarray, int, int, int]:
    """Validate file extension, payload size, safe decoding, and minimum dimensions."""
    ext = Path(filename or "").suffix.lower()
    if ext not in settings.allowed_extensions:
        raise ImageValidationError(
            f"Unsupported file format '{ext or 'unknown'}'. Upload a JPG, JPEG, or PNG image."
        )

    if not file_bytes:
        raise ImageValidationError("Uploaded file is empty.")

    if len(file_bytes) > settings.max_file_size_bytes:
        max_mb = settings.max_file_size_bytes // (1024 * 1024)
        raise ImageValidationError(f"File exceeds the {max_mb} MB maximum size limit.")

    np_buffer = np.frombuffer(file_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise ImageValidationError(
            "Unable to decode image. The file may be corrupted or not a valid image."
        )

    height, width = bgr.shape[:2]
    channels = bgr.shape[2] if bgr.ndim == 3 else 1
    if width < settings.min_image_width or height < settings.min_image_height:
        raise ImageValidationError(
            f"Image dimensions ({width}x{height}) are too small. Minimum required size is "
            f"{settings.min_image_width}x{settings.min_image_height} pixels."
        )

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb, width, height, channels


def segment_leaf_region(rgb: np.ndarray, hsv: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    """Segment foreground plant leaf pixels from background using vegetation + chroma cues.

    Combines Excess Green index (ExG = 2G - R - B), HSV saturation/hue ranges for green,
    yellow-chlorotic, and brown necrotic tissue, and morphological cleanup so diseased
    brown/yellow regions inside the leaf are retained rather than dropped.
    """
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)

    exg = 2.0 * g - r - b
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    # Green vegetation, chlorotic yellow, and brownish necrotic tissue cues
    green_cue = (exg > 12.0) | ((h >= 22) & (h <= 95) & (s >= 25) & (v >= 25))
    necrotic_or_chlorotic = (h >= 5) & (h <= 35) & (s >= 35) & (v >= 20) & (v <= 230)
    non_bright_bg = ~((s < 28) & (v > 205))
    non_dark_void = v > 15

    raw_mask = (green_cue | necrotic_or_chlorotic) & non_bright_bg & non_dark_void
    mask_u8 = raw_mask.astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel, iterations=2)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    min_area = int(0.015 * rgb.shape[0] * rgb.shape[1])
    significant_components = 0
    filtered = np.zeros_like(opened)
    for label_idx in range(1, num_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area >= min_area:
            significant_components += 1
            filtered[labels == label_idx] = 255

    # Fallback if segmentation yields empty mask (e.g., very close-up leaf filling frame)
    if np.count_nonzero(filtered) < int(0.03 * rgb.shape[0] * rgb.shape[1]):
        leaf_mask = np.ones((rgb.shape[0], rgb.shape[1]), dtype=bool)
        significant_components = max(1, significant_components)
    else:
        leaf_mask = filtered > 0

    # Heuristic lesion highlight mask within leaf region (for explainability overlay only)
    lesion_mask = leaf_mask & (
        ((h <= 28) & (s >= 35) & (v <= 215)) | ((r > g + 6.0) & (v < 185))
    )

    return leaf_mask, lesion_mask, significant_components


def preprocess_image(
    file_bytes: bytes,
    filename: str,
    target_size: int | None = None,
    apply_denoise: bool | None = None,
) -> PreprocessedLeaf:
    """Execute full preprocessing pipeline on uploaded bytes."""
    target_dim = target_size or settings.target_size
    use_denoise = settings.apply_gaussian_denoise if apply_denoise is None else apply_denoise

    rgb_raw, orig_w, orig_h, channels = validate_and_decode_image(file_bytes, filename)
    resized_rgb = cv2.resize(rgb_raw, (target_dim, target_dim), interpolation=cv2.INTER_AREA)

    if use_denoise:
        k = settings.gaussian_kernel_size
        processed_rgb = cv2.GaussianBlur(resized_rgb, (k, k), sigmaX=0.8)
    else:
        processed_rgb = resized_rgb

    hsv = cv2.cvtColor(processed_rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(processed_rgb, cv2.COLOR_RGB2LAB)
    gray = cv2.cvtColor(processed_rgb, cv2.COLOR_RGB2GRAY)

    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    leaf_mask, lesion_mask, components = segment_leaf_region(processed_rgb, hsv)
    leaf_coverage = float(np.mean(leaf_mask))

    warnings: List[str] = []
    if blur_score < settings.blur_laplacian_threshold:
        warnings.append(
            f"Image appears blurry (sharpness variance {blur_score:.1f} < "
            f"{settings.blur_laplacian_threshold:.1f}), which can degrade GLCM texture precision."
        )
    if leaf_coverage < settings.min_leaf_coverage_ratio:
        warnings.append(
            "No prominent leaf foreground detected. Ensure a single plant leaf is clearly visible."
        )
    if components > 2:
        warnings.append(
            f"Multiple foreground regions detected ({components} components). "
            "Single-leaf framing yields more reliable feature statistics."
        )

    return PreprocessedLeaf(
        rgb=processed_rgb,
        hsv=hsv,
        lab=lab,
        gray=gray,
        leaf_mask=leaf_mask,
        lesion_mask=lesion_mask,
        original_width=orig_w,
        original_height=orig_h,
        channels=channels,
        blur_score=blur_score,
        leaf_coverage_ratio=leaf_coverage,
        estimated_leaf_components=components,
        warnings=warnings,
    )


def encode_rgb_to_base64_png(image: np.ndarray, is_gray: bool = False) -> str:
    """Encode an RGB or grayscale numpy image into a base64 PNG data URI."""
    if is_gray:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ok, buffer = cv2.imencode(".png", bgr)
    if not ok:
        raise ValueError("Failed to encode preview image.")
    b64 = base64.b64encode(buffer.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_explainability_previews(leaf: PreprocessedLeaf) -> Tuple[str, str, str, str]:
    """Generate original, segmented, grayscale, and lesion-highlighted base64 previews."""
    original_b64 = encode_rgb_to_base64_png(leaf.rgb, is_gray=False)

    segmented = np.full_like(leaf.rgb, fill_value=244)
    segmented[leaf.leaf_mask] = leaf.rgb[leaf.leaf_mask]
    segmented_b64 = encode_rgb_to_base64_png(segmented, is_gray=False)

    grayscale_b64 = encode_rgb_to_base64_png(leaf.gray, is_gray=True)

    overlay = leaf.rgb.copy()
    highlight_color = np.array([220, 38, 38], dtype=np.uint8)
    overlay[leaf.lesion_mask] = (
        0.55 * overlay[leaf.lesion_mask].astype(np.float32)
        + 0.45 * highlight_color.astype(np.float32)
    ).astype(np.uint8)
    lesion_b64 = encode_rgb_to_base64_png(overlay, is_gray=False)

    return original_b64, segmented_b64, grayscale_b64, lesion_b64
