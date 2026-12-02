export interface HealthResponse {
  status: string;
  engine: string;
  fastapi_configured?: boolean;
  model_loaded: boolean;
  model_version: string | null;
  history_enabled: boolean;
}

export interface DatasetStats {
  total_images: number;
  num_classes: number;
  classes: string[];
  images_per_class: Record<string, number>;
  split_counts: Record<string, number>;
  split_per_class: Record<string, Record<string, number>>;
  split_mode: string;
  skipped_invalid_images?: number;
}

export interface ModelInfoResponse {
  is_trained: boolean;
  model_name?: string;
  model_version?: string;
  trained_at?: string;
  classes: string[];
  feature_count: number;
  feature_config: Record<string, unknown>;
  dataset_summary?: DatasetStats;
  message?: string;
}

export interface ModelComparisonEntry {
  model_name: string;
  val_accuracy: number;
  val_precision: number;
  val_recall: number;
  val_f1: number;
  val_blight_recall: number | null;
  test_accuracy: number;
  test_precision: number;
  test_recall: number;
  test_f1: number;
  sensitivity: number | null;
  specificity: number | null;
  confusion_matrix: number[][];
  training_time_sec: number;
}

export interface ExperimentResult {
  experiment_id: string;
  name: string;
  feature_set: string;
  best_model: string;
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  blight_recall: number | null;
}

export interface MetricsResponse {
  is_available: boolean;
  selected_model?: string;
  model_version?: string;
  trained_at?: string;
  classes: string[];
  accuracy?: number;
  precision?: number;
  recall?: number;
  f1_score?: number;
  sensitivity?: number | null;
  specificity?: number | null;
  confusion_matrix: number[][];
  class_wise_report: Record<
    string,
    { precision: number; recall: number; f1_score: number; support: number }
  >;
  model_comparison: ModelComparisonEntry[];
  experiments: ExperimentResult[];
  dataset_stats?: DatasetStats;
  message?: string;
}

export interface ImageMetadata {
  filename: string;
  width: number;
  height: number;
  channels: number;
  file_size_bytes: number;
  blur_score: number;
  leaf_coverage_ratio: number;
  estimated_leaf_components: number;
}

export interface FeatureExtractionResponse {
  image_metadata: ImageMetadata;
  warnings: string[];
  features: {
    color_feature_count: number;
    glcm_feature_count: number;
    total_features: number;
    color_stats: Record<string, number>;
    glcm_stats: Record<string, number>;
  };
  visuals: {
    original_preview_b64: string;
    segmented_leaf_b64: string;
    grayscale_preview_b64: string;
    lesion_highlight_b64: string;
    glcm_matrix_preview: number[][];
  };
}

export interface PredictionResponse {
  prediction_id: string | null;
  timestamp: string;
  predicted_class: string;
  result_message: string;
  confidence: number;
  class_probabilities: Record<string, number>;
  classification_status: string;
  model_name: string;
  model_version: string;
  warnings: string[];
  disclaimer: string;
  image_metadata: ImageMetadata;
  features: {
    color_feature_count: number;
    glcm_feature_count: number;
    total_features: number;
    feature_names: string[];
    feature_values: number[];
    color_stats: Record<string, number>;
    glcm_stats: Record<string, number>;
  };
  visuals: {
    original_preview_b64: string;
    segmented_leaf_b64: string;
    grayscale_preview_b64: string;
    lesion_highlight_b64: string;
    glcm_matrix_preview: number[][];
    explanation_notes: string[];
    localization_disclaimer: string;
  };
}

export interface HistoryItem {
  prediction_id: string;
  timestamp: string;
  filename: string;
  predicted_class: string;
  confidence: number;
  classification_status: string;
  model_name: string;
  model_version: string;
  warnings: string[];
  image_reference: string | null;
}

export interface HistoryResponse {
  enabled: boolean;
  total: number;
  items: HistoryItem[];
}

export type AppPage = 'dashboard' | 'analysis' | 'performance' | 'history' | 'about';
