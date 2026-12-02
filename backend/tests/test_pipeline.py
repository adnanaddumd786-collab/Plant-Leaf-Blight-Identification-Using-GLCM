"""Automated tests for image validation, preprocessing, Color/GLCM extraction, fusion, training, and API."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import settings
from app.main import app
from app.services.color_features import COLOR_FEATURE_NAMES, extract_color_features
from app.services.feature_fusion import COMBINED_FEATURE_NAMES, extract_fused_features
from app.services.glcm_features import GLCM_FEATURE_NAMES, extract_glcm_features
from app.services.model_training import train_and_evaluate
from app.services.prediction import load_model_bundle, predict_leaf_image
from app.services.preprocessing import ImageValidationError, preprocess_image


def _make_synthetic_leaf_png(color: tuple[int, int, int], texture_noise: int, seed: int) -> bytes:
    """Create a synthetic RGB PNG leaf patch purely for deterministic pipeline unit testing."""
    rng = np.random.default_rng(seed)
    canvas = np.full((192, 192, 3), fill_value=245, dtype=np.uint8)
    yy, xx = np.ogrid[:192, :192]
    mask = ((yy - 96) / 64.0) ** 2 + ((xx - 96) / 48.0) ** 2 <= 1.0
    noise = rng.integers(-texture_noise, texture_noise + 1, size=(192, 192, 3))
    for ch in range(3):
        channel_vals = np.clip(color[ch] + noise[:, :, ch], 0, 255).astype(np.uint8)
        canvas[:, :, ch][mask] = channel_vals[mask]
    buf = io.BytesIO()
    Image.fromarray(canvas, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def test_image_validation_rejects_unsupported_and_corrupted():
    with pytest.raises(ImageValidationError):
        preprocess_image(b"not-an-image", "document.pdf")

    with pytest.raises(ImageValidationError):
        preprocess_image(b"corrupted-bytes", "leaf.jpg")

    tiny_buf = io.BytesIO()
    Image.new("RGB", (24, 24), (40, 140, 40)).save(tiny_buf, format="PNG")
    with pytest.raises(ImageValidationError):
        preprocess_image(tiny_buf.getvalue(), "tiny.png")


def test_preprocessing_and_feature_extraction_consistency():
    png_bytes = _make_synthetic_leaf_png((45, 138, 42), texture_noise=14, seed=7)
    leaf = preprocess_image(png_bytes, "healthy_sample.png")
    assert leaf.rgb.shape == (settings.target_size, settings.target_size, 3)
    assert leaf.gray.shape == (settings.target_size, settings.target_size)

    color_vec, _ = extract_color_features(leaf)
    glcm_vec, _, matrix_preview = extract_glcm_features(leaf, levels=32)
    fused = extract_fused_features(leaf, glcm_levels=32)

    assert color_vec.shape == (len(COLOR_FEATURE_NAMES),)
    assert glcm_vec.shape == (len(GLCM_FEATURE_NAMES),)
    assert fused.combined_vector.shape == (len(COMBINED_FEATURE_NAMES),)
    assert np.all(np.isfinite(fused.combined_vector))
    assert len(matrix_preview) == 16 and len(matrix_preview[0]) == 16


def test_training_loading_and_prediction_api(tmp_path: Path, monkeypatch):
    # Isolate model bundle, metrics, and SQLite DB inside pytest temp directory
    monkeypatch.setattr(settings, "model_bundle_path", tmp_path / "model.joblib")
    monkeypatch.setattr(settings, "metrics_path", tmp_path / "metrics.json")
    monkeypatch.setattr(settings, "db_path", tmp_path / "history.db")

    dataset_dir = tmp_path / "dataset"
    for split, count in (("train", 8), ("validation", 3), ("test", 3)):
        (dataset_dir / split / "Healthy").mkdir(parents=True, exist_ok=True)
        (dataset_dir / split / "Leaf_Blight").mkdir(parents=True, exist_ok=True)
        for i in range(count):
            h_bytes = _make_synthetic_leaf_png((42, 145, 48), texture_noise=8, seed=100 + i)
            b_bytes = _make_synthetic_leaf_png((118, 92, 46), texture_noise=32, seed=500 + i)
            (dataset_dir / split / "Healthy" / f"h_{split}_{i}.png").write_bytes(h_bytes)
            (dataset_dir / split / "Leaf_Blight" / f"b_{split}_{i}.png").write_bytes(b_bytes)

    metrics = train_and_evaluate(dataset_path=str(dataset_dir), glcm_levels=32, apply_denoise=True)
    assert metrics["is_available"] is True
    assert len(metrics["model_comparison"]) == 4
    assert len(metrics["experiments"]) == 4

    bundle = load_model_bundle()
    assert bundle is not None
    assert len(bundle["feature_names"]) == len(COMBINED_FEATURE_NAMES)

    probe_bytes = _make_synthetic_leaf_png((115, 88, 44), texture_noise=30, seed=999)
    pred = predict_leaf_image(probe_bytes, "probe.png")
    assert pred["predicted_class"] in ("Healthy", "Leaf_Blight")
    assert 0.0 <= pred["confidence"] <= 1.0
    assert pred["features"]["total_features"] == len(COMBINED_FEATURE_NAMES)

    client = TestClient(app)
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["model_loaded"] is True

    bad_resp = client.post("/predict", files={"file": ("bad.txt", b"hello", "text/plain")})
    assert bad_resp.status_code == 400

    ok_resp = client.post("/predict", files={"file": ("probe.png", probe_bytes, "image/png")})
    assert ok_resp.status_code == 200
    body = ok_resp.json()
    assert "predicted_class" in body
    assert "class_probabilities" in body
    assert "visuals" in body
