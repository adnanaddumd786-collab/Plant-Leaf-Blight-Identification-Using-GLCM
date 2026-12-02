export interface PreprocessedLeafResult {
  width: number;
  height: number;
  channels: number;
  targetSize: number;
  rgb: Uint8Array;
  hsv: Float32Array;
  lab: Float32Array;
  gray: Uint8Array;
  leafMask: Uint8Array;
  lesionMask: Uint8Array;
  blurScore: number;
  leafCoverageRatio: number;
  estimatedLeafComponents: number;
  warnings: string[];
}

export interface ExtractedFeatureBundle {
  colorVector: number[];
  glcmVector: number[];
  combinedVector: number[];
  colorStats: Record<string, number>;
  glcmStats: Record<string, number>;
  glcmMatrixPreview: number[][];
}

export interface ModelComparisonRow {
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

export interface ExperimentRow {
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

export interface EvaluationMetricsPayload {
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
  class_wise_report: Record<string, { precision: number; recall: number; f1_score: number; support: number }>;
  model_comparison: ModelComparisonRow[];
  experiments: ExperimentRow[];
  dataset_stats?: DatasetStats;
  message?: string;
}
