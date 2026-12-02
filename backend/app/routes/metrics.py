"""FastAPI routes for model metadata and evaluation metrics."""

from fastapi import APIRouter

from app.schemas.models import MetricsResponse, ModelInfoResponse
from app.services.prediction import load_evaluation_metrics, load_model_bundle


router = APIRouter(tags=["Model & Metrics"])


@router.get("/model-info", response_model=ModelInfoResponse)
def get_model_info() -> ModelInfoResponse:
    """Return metadata for the active persisted model or an explicit un-trained state."""
    bundle = load_model_bundle()
    if bundle is None:
        return ModelInfoResponse(
            is_trained=False,
            message="No trained model found. Place a labeled dataset in dataset/ and call POST /train.",
        )
    return ModelInfoResponse(
        is_trained=True,
        model_name=str(bundle["model_name"]),
        model_version=str(bundle["model_version"]),
        trained_at=str(bundle["trained_at"]),
        classes=list(bundle["classes"]),
        feature_count=len(bundle["feature_names"]),
        feature_config=dict(bundle["feature_config"]),
        dataset_summary=dict(bundle.get("dataset_stats", {})),
    )


@router.get("/metrics", response_model=MetricsResponse)
def get_metrics() -> MetricsResponse:
    """Return computed evaluation metrics and experiment benchmarks if available."""
    metrics = load_evaluation_metrics()
    if metrics is None:
        return MetricsResponse(
            is_available=False,
            message="No evaluation metrics available yet. Train the model to compute real test metrics.",
        )
    return MetricsResponse(**metrics)
