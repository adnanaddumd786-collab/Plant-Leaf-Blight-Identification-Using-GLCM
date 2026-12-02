"""Prediction service loading the persisted Joblib bundle and executing inference."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Dict, Optional

import joblib
import numpy as np

from app.config import settings
from app.services.feature_fusion import extract_fused_features
from app.services.preprocessing import build_explainability_previews, preprocess_image


class ModelNotTrainedError(RuntimeError):
    """Raised when inference is requested before a trained model bundle exists."""


def load_model_bundle() -> Optional[Dict[str, object]]:
    """Load persisted model bundle from disk if available."""
    if not settings.model_bundle_path.exists():
        return None
    return joblib.load(settings.model_bundle_path)


def load_evaluation_metrics() -> Optional[Dict[str, object]]:
    """Load persisted evaluation metrics JSON if available."""
    if not settings.metrics_path.exists():
        return None
    return json.loads(settings.metrics_path.read_text(encoding="utf-8"))


def _format_result_message(predicted_class: str) -> str:
    lowered = predicted_class.lower().replace("_", " ")
    if "healthy" in lowered:
        return "Healthy Leaf"
    if "blight" in lowered:
        return "Leaf Blight Detected"
    return f"{predicted_class.replace('_', ' ')} Detected"


def predict_leaf_image(file_bytes: bytes, filename: str) -> Dict[str, object]:
    """Run identical preprocessing, feature extraction, scaling, and classification on an upload."""
    bundle = load_model_bundle()
    if bundle is None:
        raise ModelNotTrainedError(
            "No trained classification model is available yet. Configure a labeled dataset and run "
            "training via POST /train before analyzing leaf images."
        )

    feature_config = bundle["feature_config"]
    glcm_levels = int(feature_config.get("glcm_levels", settings.glcm_levels))
    apply_denoise = bool(feature_config.get("apply_denoise", settings.apply_gaussian_denoise))
    target_size = int(feature_config.get("target_size", settings.target_size))

    leaf = preprocess_image(
        file_bytes,
        filename,
        target_size=target_size,
        apply_denoise=apply_denoise,
    )
    extracted = extract_fused_features(leaf, glcm_levels=glcm_levels)

    expected_dim = len(bundle["feature_names"])
    if extracted.combined_vector.shape[0] != expected_dim:
        raise RuntimeError(
            f"Feature dimension mismatch: extracted {extracted.combined_vector.shape[0]}, "
            f"expected {expected_dim}."
        )

    x_input = extracted.combined_vector.reshape(1, -1)
    pipeline = bundle["pipeline"]
    classes = list(bundle["classes"])

    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(x_input)[0]
    else:
        pred_idx = int(pipeline.predict(x_input)[0])
        probs = np.zeros(len(classes), dtype=np.float64)
        probs[pred_idx] = 1.0

    best_idx = int(np.argmax(probs))
    predicted_class = classes[best_idx]
    confidence = float(probs[best_idx])

    warnings = list(leaf.warnings)
    if confidence < settings.low_confidence_threshold:
        warnings.append(
            f"Low prediction confidence ({confidence * 100:.1f}%). Visual symptoms may be subtle, "
            "ambiguous, or outside the trained dataset distribution."
        )

    classification_status = "Low Confidence Screening" if warnings else "High Confidence Screening"

    orig_b64, seg_b64, gray_b64, lesion_b64 = build_explainability_previews(leaf)

    return {
        "prediction_id": str(uuid.uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "predicted_class": predicted_class,
        "result_message": _format_result_message(predicted_class),
        "confidence": round(confidence, 4),
        "class_probabilities": {
            cls_name: round(float(prob), 4) for cls_name, prob in zip(classes, probs)
        },
        "classification_status": classification_status,
        "model_name": str(bundle["model_name"]),
        "model_version": str(bundle["model_version"]),
        "warnings": warnings,
        "disclaimer": (
            "Automated screening prediction based on GLCM texture and color statistics. "
            "This result is not a definitive agricultural or plant pathology diagnosis."
        ),
        "image_metadata": {
            "filename": filename,
            "width": leaf.original_width,
            "height": leaf.original_height,
            "channels": leaf.channels,
            "file_size_bytes": len(file_bytes),
            "blur_score": round(leaf.blur_score, 2),
            "leaf_coverage_ratio": round(leaf.leaf_coverage_ratio, 4),
            "estimated_leaf_components": leaf.estimated_leaf_components,
        },
        "features": {
            "color_feature_count": int(extracted.color_vector.shape[0]),
            "glcm_feature_count": int(extracted.glcm_vector.shape[0]),
            "total_features": int(extracted.combined_vector.shape[0]),
            "feature_names": list(bundle["feature_names"]),
            "feature_values": [round(float(v), 6) for v in extracted.combined_vector],
            "color_stats": extracted.color_stats,
            "glcm_stats": extracted.glcm_stats,
        },
        "visuals": {
            "original_preview_b64": orig_b64,
            "segmented_leaf_b64": seg_b64,
            "grayscale_preview_b64": gray_b64,
            "lesion_highlight_b64": lesion_b64,
            "glcm_matrix_preview": extracted.glcm_matrix_preview,
            "explanation_notes": [
                "Color features quantify leaf discoloration (chlorosis and brown necrotic shifts across RGB, HSV, and CIELAB channels).",
                "GLCM texture features quantify spatial gray-level roughness, contrast, and structural homogeneity across 0°, 45°, 90°, and 135°.",
                "The trained classifier combines standardized color and texture vectors to predict the most probable class.",
            ],
            "localization_disclaimer": (
                "The highlighted region overlay uses a color-threshold heuristic on the segmented leaf for visual inspection. "
                "GLCM produces global/ROI texture statistics rather than spatial lesion bounding boxes."
            ),
        },
    }
