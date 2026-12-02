"""FastAPI entry point for Plant Leaf Blight Identification Using GLCM Texture and Color Features."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.database.history_db import init_db
from app.routes import history, metrics, predict, train
from app.schemas.models import HealthResponse
from app.services.prediction import load_model_bundle


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Automated plant leaf blight screening API using GLCM texture features, "
        "RGB/HSV/Lab color statistics, and scikit-learn classifiers."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(predict.router)
app.include_router(train.router)
app.include_router(metrics.router)
app.include_router(history.router)


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check() -> HealthResponse:
    """Return service health and active model readiness."""
    bundle = load_model_bundle()
    return HealthResponse(
        status="ok",
        engine="python-fastapi",
        model_loaded=bundle is not None,
        model_version=str(bundle["model_version"]) if bundle else None,
        history_enabled=settings.enable_history,
    )
