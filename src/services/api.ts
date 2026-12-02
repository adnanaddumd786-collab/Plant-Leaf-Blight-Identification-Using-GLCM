import type {
  DatasetStats,
  FeatureExtractionResponse,
  HealthResponse,
  HistoryResponse,
  MetricsResponse,
  ModelInfoResponse,
  PredictionResponse,
} from '../types/api';

async function handleJsonResponse<T>(resp: Response): Promise<T> {
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    const message =
      (data as { detail?: string; message?: string }).detail ||
      (data as { message?: string }).message ||
      `Request failed with status ${resp.status}`;
    throw new Error(message);
  }
  return data as T;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const resp = await fetch('/api/health');
  return handleJsonResponse<HealthResponse>(resp);
}

export async function fetchModelInfo(): Promise<ModelInfoResponse> {
  const resp = await fetch('/api/model-info');
  return handleJsonResponse<ModelInfoResponse>(resp);
}

export async function fetchMetrics(): Promise<MetricsResponse> {
  const resp = await fetch('/api/metrics');
  return handleJsonResponse<MetricsResponse>(resp);
}

export async function fetchDatasetStats(): Promise<DatasetStats> {
  const resp = await fetch('/api/dataset');
  return handleJsonResponse<DatasetStats>(resp);
}

export async function uploadDatasetFiles(
  className: string,
  files: File[]
): Promise<{ saved: number; rejected: Array<{ filename: string; reason: string }>; dataset: DatasetStats }> {
  const form = new FormData();
  form.append('class_name', className);
  for (const file of files) {
    form.append('files', file);
  }
  const resp = await fetch('/api/dataset/upload', {
    method: 'POST',
    body: form,
  });
  return handleJsonResponse(resp);
}

export async function clearUploadedDataset(): Promise<{ message: string; dataset: DatasetStats }> {
  const resp = await fetch('/api/dataset/uploaded', { method: 'DELETE' });
  return handleJsonResponse(resp);
}

export async function triggerTraining(options: {
  glcm_levels: number;
  apply_denoise: boolean;
}): Promise<MetricsResponse> {
  const resp = await fetch('/api/train', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(options),
  });
  return handleJsonResponse<MetricsResponse>(resp);
}

export async function predictLeafImage(file: File): Promise<PredictionResponse> {
  const form = new FormData();
  form.append('file', file);
  const resp = await fetch('/api/predict', {
    method: 'POST',
    body: form,
  });
  return handleJsonResponse<PredictionResponse>(resp);
}

export async function extractLeafFeaturesOnly(file: File): Promise<FeatureExtractionResponse> {
  const form = new FormData();
  form.append('file', file);
  const resp = await fetch('/api/extract-features', {
    method: 'POST',
    body: form,
  });
  return handleJsonResponse<FeatureExtractionResponse>(resp);
}

export async function fetchHistory(predictedClass?: string, search?: string): Promise<HistoryResponse> {
  const params = new URLSearchParams();
  if (predictedClass && predictedClass !== 'all') params.set('predicted_class', predictedClass);
  if (search && search.trim()) params.set('search', search.trim());
  const qs = params.toString();
  const resp = await fetch(`/api/history${qs ? `?${qs}` : ''}`);
  return handleJsonResponse<HistoryResponse>(resp);
}

export async function deleteHistory(): Promise<{ deleted: number; message: string }> {
  const resp = await fetch('/api/history', { method: 'DELETE' });
  return handleJsonResponse<{ deleted: number; message: string }>(resp);
}
