"""Central configuration for the Plant Leaf Blight Identification FastAPI backend."""

from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings


BASE_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    app_name: str = "Plant Leaf Blight Identification API"
    app_version: str = "1.0.0"
    model_version: str = "glcm-color-v1"

    # Paths
    dataset_dir: Path = BASE_DIR / "dataset"
    model_dir: Path = BACKEND_DIR / "app" / "models"
    model_bundle_path: Path = BACKEND_DIR / "app" / "models" / "leaf_blight_model.joblib"
    metrics_path: Path = BACKEND_DIR / "app" / "models" / "evaluation_metrics.json"
    db_path: Path = BACKEND_DIR / "app" / "database" / "predictions.db"

    # Upload validation & security
    max_file_size_bytes: int = 10 * 1024 * 1024  # 10 MB
    allowed_extensions: List[str] = [".jpg", ".jpeg", ".png"]
    min_image_width: int = 64
    min_image_height: int = 64

    # Image preprocessing & feature extraction config (must match between train & inference)
    target_size: int = 256
    apply_gaussian_denoise: bool = True
    gaussian_kernel_size: int = 3
    glcm_levels: int = 32
    glcm_distances: List[int] = [1, 2]
    glcm_angles_deg: List[int] = [0, 45, 90, 135]
    blur_laplacian_threshold: float = 35.0
    min_leaf_coverage_ratio: float = 0.08
    low_confidence_threshold: float = 0.65

    # Training & evaluation
    random_seed: int = 42
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    # Privacy & retention
    enable_history: bool = True
    store_history_images: bool = False

    # CORS
    allowed_origins: List[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

    model_config = {
        "env_prefix": "LEAF_",
        "case_sensitive": False,
    }


settings = Settings()
settings.model_dir.mkdir(parents=True, exist_ok=True)
settings.db_path.parent.mkdir(parents=True, exist_ok=True)
