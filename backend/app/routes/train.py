"""FastAPI route for dataset validation and ML model training."""

from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Body, HTTPException, status

from app.config import BASE_DIR, settings
from app.schemas.models import MetricsResponse, TrainRequest
from app.services.model_training import train_and_evaluate


router = APIRouter(tags=["Training"])


def _resolve_safe_dataset_path(requested_path: Optional[str]) -> Path:
    """Confine dataset paths within the project workspace directory."""
    if not requested_path:
        return settings.dataset_dir
    base = BASE_DIR.resolve()
    candidate = (base / requested_path).resolve() if not Path(requested_path).is_absolute() else Path(requested_path).resolve()
    if candidate != base and base not in candidate.parents:
        raise ValueError("Dataset path must reside within the project workspace.")
    return candidate


@router.post("/train", response_model=MetricsResponse)
def train_model(payload: Optional[TrainRequest] = Body(default=None)) -> MetricsResponse:
    """Train SVM, Random Forest, KNN, and Logistic Regression on the configured dataset."""
    req = payload or TrainRequest()
    try:
        safe_path = _resolve_safe_dataset_path(req.dataset_path)
        metrics = train_and_evaluate(
            dataset_path=str(safe_path),
            glcm_levels=req.glcm_levels,
            apply_denoise=req.apply_denoise,
        )
        return MetricsResponse(**metrics)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Model training failed. Verify dataset integrity and class distribution.",
        ) from exc
