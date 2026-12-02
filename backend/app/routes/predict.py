"""FastAPI route for leaf image prediction."""

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from app.config import settings
from app.database.history_db import record_prediction
from app.schemas.models import PredictionResponse
from app.services.prediction import ModelNotTrainedError, predict_leaf_image
from app.services.preprocessing import ImageValidationError


router = APIRouter(tags=["Prediction"])


@router.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)) -> PredictionResponse:
    """Validate uploaded leaf image, extract Color+GLCM features, and return prediction."""
    try:
        file_bytes = await file.read()
        result = predict_leaf_image(file_bytes, file.filename or "uploaded_leaf.png")
    except ImageValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except ModelNotTrainedError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while processing the uploaded image.",
        ) from exc
    finally:
        await file.close()

    if settings.enable_history:
        record_prediction(
            prediction_id=result["prediction_id"],
            timestamp=result["timestamp"],
            filename=result["image_metadata"]["filename"],
            predicted_class=result["predicted_class"],
            confidence=result["confidence"],
            classification_status=result["classification_status"],
            model_name=result["model_name"],
            model_version=result["model_version"],
            warnings=result["warnings"],
        )

    return PredictionResponse(**result)
