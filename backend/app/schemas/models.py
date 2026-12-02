"""Pydantic schemas for request/response validation."""

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    engine: str
    model_loaded: bool
    model_version: Optional[str] = None
    history_enabled: bool


class ImageMetadata(BaseModel):
    filename: str
    width: int
    height: int
    channels: int
    file_size_bytes: int
    blur_score: float
    leaf_coverage_ratio: float
    estimated_leaf_components: int


class FeatureSummary(BaseModel):
    color_feature_count: int
    glcm_feature_count: int
    total_features: int
    feature_names: List[str]
    feature_values: List[float]
    color_stats: Dict[str, float]
    glcm_stats: Dict[str, float]


class VisualExplainability(BaseModel):
    original_preview_b64: str
    segmented_leaf_b64: str
    grayscale_preview_b64: str
    lesion_highlight_b64: str
    glcm_matrix_preview: List[List[float]]
    explanation_notes: List[str]
    localization_disclaimer: str


class PredictionResponse(BaseModel):
    prediction_id: Optional[str] = None
    timestamp: str
    predicted_class: str
    result_message: str
    confidence: float = Field(ge=0.0, le=1.0)
    class_probabilities: Dict[str, float]
    classification_status: str
    model_name: str
    model_version: str
    warnings: List[str]
    disclaimer: str
    image_metadata: ImageMetadata
    features: FeatureSummary
    visuals: VisualExplainability


class ModelInfoResponse(BaseModel):
    is_trained: bool
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    trained_at: Optional[str] = None
    classes: List[str] = []
    feature_count: int = 0
    feature_config: Dict[str, object] = {}
    dataset_summary: Optional[Dict[str, object]] = None
    message: Optional[str] = None


class TrainRequest(BaseModel):
    dataset_path: Optional[str] = None
    glcm_levels: Optional[int] = Field(default=32, ge=8, le=64)
    apply_denoise: Optional[bool] = True


class ExperimentResult(BaseModel):
    experiment_id: str
    name: str
    feature_set: str
    best_model: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    blight_recall: Optional[float] = None


class ModelComparisonEntry(BaseModel):
    model_name: str
    val_accuracy: float
    val_precision: float
    val_recall: float
    val_f1: float
    val_blight_recall: Optional[float] = None
    test_accuracy: float
    test_precision: float
    test_recall: float
    test_f1: float
    sensitivity: Optional[float] = None
    specificity: Optional[float] = None
    confusion_matrix: List[List[int]]
    training_time_sec: float


class MetricsResponse(BaseModel):
    is_available: bool
    selected_model: Optional[str] = None
    model_version: Optional[str] = None
    trained_at: Optional[str] = None
    classes: List[str] = []
    accuracy: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1_score: Optional[float] = None
    sensitivity: Optional[float] = None
    specificity: Optional[float] = None
    confusion_matrix: List[List[int]] = []
    class_wise_report: Dict[str, Dict[str, float]] = {}
    model_comparison: List[ModelComparisonEntry] = []
    experiments: List[ExperimentResult] = []
    dataset_stats: Optional[Dict[str, object]] = None
    message: Optional[str] = None


class HistoryItem(BaseModel):
    prediction_id: str
    timestamp: str
    filename: str
    predicted_class: str
    confidence: float
    classification_status: str
    model_name: str
    model_version: str
    warnings: List[str]
    image_reference: Optional[str] = None


class HistoryResponse(BaseModel):
    enabled: bool
    total: int
    items: List[HistoryItem]
