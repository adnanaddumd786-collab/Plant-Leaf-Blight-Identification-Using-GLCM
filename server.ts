import 'dotenv/config';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import express, { type NextFunction, type Request, type Response } from 'express';
import multer from 'multer';
import { createServer as createViteServer } from 'vite';
import { PredictionHistoryStore } from './server/db/history.ts';
import { applyScaler, predictProbaClassifier } from './server/ml/classifiers.ts';
import {
  ALLOWED_EXTENSIONS,
  ImageValidationError,
  MAX_FILE_SIZE_BYTES,
  buildPreviewDataUris,
  extractFusedFeaturesFromLeaf,
  preprocessImageBuffer,
} from './server/ml/imagePipeline.ts';
import {
  inspectDataset,
  runTrainingPipeline,
  type PersistedModelBundle,
} from './server/ml/trainer.ts';
import type { EvaluationMetricsPayload } from './server/ml/types.ts';

const PORT = 3000;
const ROOT_DIR = process.cwd();
const DATASET_DIR = path.resolve(ROOT_DIR, 'dataset');
const STORAGE_DIR = path.resolve(ROOT_DIR, 'server', 'storage');
const MODEL_FILE_PATH = path.join(STORAGE_DIR, 'leaf_blight_model.json');
const METRICS_FILE_PATH = path.join(STORAGE_DIR, 'evaluation_metrics.json');
const DB_FILE_PATH = path.join(STORAGE_DIR, 'predictions.sqlite');

const ENABLE_HISTORY = process.env.ENABLE_HISTORY !== 'false';
const STORE_HISTORY_IMAGES = process.env.STORE_HISTORY_IMAGES === 'true';
const FASTAPI_URL = (process.env.FASTAPI_URL || '').trim().replace(/\/+$/, '');
const LOW_CONFIDENCE_THRESHOLD = 0.65;

fs.mkdirSync(DATASET_DIR, { recursive: true });
fs.mkdirSync(STORAGE_DIR, { recursive: true });

const historyStore = new PredictionHistoryStore(DB_FILE_PATH);

const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: MAX_FILE_SIZE_BYTES,
    files: 60,
  },
});

function loadModelBundle(): PersistedModelBundle | null {
  if (!fs.existsSync(MODEL_FILE_PATH)) return null;
  try {
    return JSON.parse(fs.readFileSync(MODEL_FILE_PATH, 'utf-8')) as PersistedModelBundle;
  } catch {
    return null;
  }
}

function loadMetricsPayload(): EvaluationMetricsPayload | null {
  if (!fs.existsSync(METRICS_FILE_PATH)) return null;
  try {
    return JSON.parse(fs.readFileSync(METRICS_FILE_PATH, 'utf-8')) as EvaluationMetricsPayload;
  } catch {
    return null;
  }
}

function formatResultMessage(predictedClass: string): string {
  const lowered = predictedClass.toLowerCase().replace(/_/g, ' ');
  if (lowered.includes('healthy')) return 'Healthy Leaf';
  if (lowered.includes('blight')) return 'Leaf Blight Detected';
  return `${predictedClass.replace(/_/g, ' ')} Detected`;
}

function sanitizeClassName(raw: string): string {
  const cleaned = raw.trim().replace(/\s+/g, '_');
  if (!/^[A-Za-z0-9_-]{1,40}$/.test(cleaned)) {
    throw new ImageValidationError(
      'Class name must be 1–40 characters using only letters, numbers, underscores, or hyphens.'
    );
  }
  return cleaned;
}

function sanitizeFilename(raw: string): string {
  const base = path.basename(raw || 'leaf.png').replace(/[^A-Za-z0-9._-]/g, '_');
  return base || 'leaf.png';
}

async function tryProxyToFastApi(
  req: Request,
  res: Response,
  targetPath: string
): Promise<boolean> {
  if (!FASTAPI_URL) return false;
  try {
    const queryIdx = req.originalUrl.indexOf('?');
    const queryStr = queryIdx >= 0 ? req.originalUrl.slice(queryIdx) : '';
    const url = `${FASTAPI_URL}${targetPath}${queryStr}`;
    const headers: Record<string, string> = {};
    let body: BodyInit | undefined;

    if (req.method !== 'GET' && req.method !== 'HEAD') {
      if (req.is('application/json')) {
        headers['content-type'] = 'application/json';
        body = JSON.stringify(req.body ?? {});
      }
    }

    const upstream = await fetch(url, { method: req.method, headers, body });
    const text = await upstream.text();
    res.status(upstream.status);
    res.setHeader('content-type', upstream.headers.get('content-type') || 'application/json');
    res.send(text);
    return true;
  } catch {
    return false;
  }
}

async function startServer() {
  const app = express();
  app.disable('x-powered-by');
  app.use(express.json({ limit: '2mb' }));

  app.get('/api/health', async (req: Request, res: Response) => {
    if (await tryProxyToFastApi(req, res, '/health')) return;
    const bundle = loadModelBundle();
    res.json({
      status: 'ok',
      engine: 'node-ts-glcm-ml',
      fastapi_configured: Boolean(FASTAPI_URL),
      model_loaded: bundle !== null,
      model_version: bundle?.model_version ?? null,
      history_enabled: ENABLE_HISTORY,
    });
  });

  app.get('/api/model-info', async (req: Request, res: Response) => {
    if (await tryProxyToFastApi(req, res, '/model-info')) return;
    const bundle = loadModelBundle();
    if (!bundle) {
      res.json({
        is_trained: false,
        classes: [],
        feature_count: 0,
        feature_config: {},
        message: 'No trained model found yet. Upload labeled images under Dataset & Training and click Train Models.',
      });
      return;
    }
    res.json({
      is_trained: true,
      model_name: bundle.model_name,
      model_version: bundle.model_version,
      trained_at: bundle.trained_at,
      classes: bundle.classes,
      feature_count: bundle.feature_names.length,
      feature_config: bundle.feature_config,
      dataset_summary: bundle.dataset_stats,
    });
  });

  app.get('/api/metrics', async (req: Request, res: Response) => {
    if (await tryProxyToFastApi(req, res, '/metrics')) return;
    const metrics = loadMetricsPayload();
    if (!metrics) {
      res.json({
        is_available: false,
        classes: [],
        confusion_matrix: [],
        class_wise_report: {},
        model_comparison: [],
        experiments: [],
        message: 'No model evaluation metrics exist yet. Train the classifier on a labeled dataset to view computed metrics.',
      });
      return;
    }
    res.json(metrics);
  });

  app.get('/api/dataset', (_req: Request, res: Response) => {
    const { stats } = inspectDataset(DATASET_DIR);
    res.json(stats);
  });

  app.post('/api/dataset/upload', upload.array('files', 60), async (req: Request, res: Response) => {
    try {
      const rawClassName = String(req.body?.class_name || '');
      const className = sanitizeClassName(rawClassName);
      const files = (req.files as Express.Multer.File[]) || [];
      if (files.length === 0) {
        res.status(400).json({ detail: 'Select at least one JPG or PNG leaf image to upload.' });
        return;
      }

      const uploadedRoot = path.resolve(DATASET_DIR, 'uploaded');
      const targetDir = path.resolve(uploadedRoot, className);
      if (!targetDir.startsWith(uploadedRoot + path.sep)) {
        res.status(400).json({ detail: 'Invalid dataset class path.' });
        return;
      }
      fs.mkdirSync(targetDir, { recursive: true });

      let saved = 0;
      const rejected: Array<{ filename: string; reason: string }> = [];

      for (const file of files) {
        const cleanName = sanitizeFilename(file.originalname);
        const ext = path.extname(cleanName).toLowerCase();
        if (!ALLOWED_EXTENSIONS.has(ext)) {
          rejected.push({ filename: file.originalname, reason: 'Unsupported format (JPG/PNG only).' });
          continue;
        }
        try {
          await preprocessImageBuffer(file.buffer, cleanName, false);
          const uniqueName = `${Date.now()}_${crypto.randomBytes(3).toString('hex')}_${cleanName}`;
          const destPath = path.resolve(targetDir, uniqueName);
          if (!destPath.startsWith(targetDir + path.sep)) {
            rejected.push({ filename: file.originalname, reason: 'Invalid filename path.' });
            continue;
          }
          fs.writeFileSync(destPath, file.buffer);
          saved++;
        } catch (err) {
          rejected.push({
            filename: file.originalname,
            reason: err instanceof Error ? err.message : 'Invalid image file.',
          });
        }
      }

      const { stats } = inspectDataset(DATASET_DIR);
      res.json({
        saved,
        rejected,
        dataset: stats,
      });
    } catch (err) {
      if (err instanceof ImageValidationError) {
        res.status(400).json({ detail: err.message });
        return;
      }
      res.status(500).json({ detail: 'Failed to store uploaded dataset images.' });
    }
  });

  app.delete('/api/dataset/uploaded', (_req: Request, res: Response) => {
    const uploadedRoot = path.resolve(DATASET_DIR, 'uploaded');
    if (fs.existsSync(uploadedRoot)) {
      fs.rmSync(uploadedRoot, { recursive: true, force: true });
    }
    const { stats } = inspectDataset(DATASET_DIR);
    res.json({ message: 'Uploaded dataset cleared.', dataset: stats });
  });

  app.post('/api/train', async (req: Request, res: Response) => {
    if (await tryProxyToFastApi(req, res, '/train')) return;
    try {
      const glcmLevels = Number(req.body?.glcm_levels ?? 32);
      const applyDenoise = req.body?.apply_denoise !== false;
      if (![16, 32, 64].includes(glcmLevels)) {
        res.status(400).json({ detail: 'glcm_levels must be 16, 32, or 64.' });
        return;
      }

      const metrics = await runTrainingPipeline({
        datasetDir: DATASET_DIR,
        modelFilePath: MODEL_FILE_PATH,
        metricsFilePath: METRICS_FILE_PATH,
        glcmLevels,
        applyDenoise,
      });
      res.json(metrics);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Training failed.';
      res.status(400).json({ detail: message });
    }
  });

  // Inspect preprocessing + GLCM + Color feature extraction even before a model is trained
  app.post('/api/extract-features', upload.single('file'), async (req: Request, res: Response) => {
    try {
      const file = req.file;
      if (!file) {
        res.status(400).json({ detail: 'No image file provided.' });
        return;
      }
      const leaf = await preprocessImageBuffer(file.buffer, file.originalname, true);
      const extracted = extractFusedFeaturesFromLeaf(leaf, 32);
      const visuals = await buildPreviewDataUris(leaf);

      res.json({
        image_metadata: {
          filename: sanitizeFilename(file.originalname),
          width: leaf.width,
          height: leaf.height,
          channels: leaf.channels,
          file_size_bytes: file.size,
          blur_score: Number(leaf.blurScore.toFixed(2)),
          leaf_coverage_ratio: Number(leaf.leafCoverageRatio.toFixed(4)),
          estimated_leaf_components: leaf.estimatedLeafComponents,
        },
        warnings: leaf.warnings,
        features: {
          color_feature_count: extracted.colorVector.length,
          glcm_feature_count: extracted.glcmVector.length,
          total_features: extracted.combinedVector.length,
          color_stats: extracted.colorStats,
          glcm_stats: extracted.glcmStats,
        },
        visuals: {
          original_preview_b64: visuals.originalPreviewB64,
          segmented_leaf_b64: visuals.segmentedLeafB64,
          grayscale_preview_b64: visuals.grayscalePreviewB64,
          lesion_highlight_b64: visuals.lesionHighlightB64,
          glcm_matrix_preview: extracted.glcmMatrixPreview,
        },
      });
    } catch (err) {
      if (err instanceof ImageValidationError) {
        res.status(400).json({ detail: err.message });
        return;
      }
      res.status(500).json({ detail: 'Failed to inspect leaf image features.' });
    }
  });

  app.post('/api/predict', upload.single('file'), async (req: Request, res: Response) => {
    try {
      const file = req.file;
      if (!file) {
        res.status(400).json({ detail: 'No image file provided.' });
        return;
      }

      if (FASTAPI_URL) {
        try {
          const form = new FormData();
          const blob = new Blob([new Uint8Array(file.buffer)], { type: file.mimetype || 'image/png' });
          form.append('file', blob, sanitizeFilename(file.originalname));
          const upstream = await fetch(`${FASTAPI_URL}/predict`, { method: 'POST', body: form });
          const text = await upstream.text();
          res.status(upstream.status);
          res.setHeader('content-type', upstream.headers.get('content-type') || 'application/json');
          res.send(text);
          return;
        } catch {
          // Fall through to local TS engine if FastAPI proxy unreachable
        }
      }

      const bundle = loadModelBundle();
      if (!bundle) {
        res.status(503).json({
          detail:
            'No trained classification model is available yet. Open Model Performance → Dataset & Training to upload labeled leaf images and train the classifiers.',
        });
        return;
      }

      const cleanName = sanitizeFilename(file.originalname);
      const leaf = await preprocessImageBuffer(
        file.buffer,
        cleanName,
        bundle.feature_config.apply_denoise,
        bundle.feature_config.target_size
      );
      const extracted = extractFusedFeaturesFromLeaf(leaf, bundle.feature_config.glcm_levels);

      if (extracted.combinedVector.length !== bundle.feature_names.length) {
        res.status(500).json({ detail: 'Feature dimensionality mismatch against trained model.' });
        return;
      }

      const [scaled] = applyScaler([extracted.combinedVector], bundle.scaler);
      const probs = predictProbaClassifier(bundle.classifier, scaled);

      let bestIdx = 0;
      for (let i = 1; i < probs.length; i++) {
        if (probs[i] > probs[bestIdx]) bestIdx = i;
      }

      const predictedClass = bundle.classes[bestIdx];
      const confidence = Number(probs[bestIdx].toFixed(4));
      const warnings = [...leaf.warnings];

      if (confidence < LOW_CONFIDENCE_THRESHOLD) {
        warnings.push(
          `Low prediction confidence (${(confidence * 100).toFixed(1)}%). Symptoms may be subtle or outside the trained dataset distribution.`
        );
      }

      const classificationStatus =
        warnings.length > 0 ? 'Low Confidence Screening' : 'High Confidence Screening';
      const visuals = await buildPreviewDataUris(leaf);
      const predictionId = crypto.randomUUID();
      const timestamp = new Date().toISOString();

      if (ENABLE_HISTORY) {
        historyStore.insert({
          prediction_id: predictionId,
          timestamp,
          filename: cleanName,
          predicted_class: predictedClass,
          confidence,
          classification_status: classificationStatus,
          model_name: bundle.model_name,
          model_version: bundle.model_version,
          warnings,
          image_reference: STORE_HISTORY_IMAGES ? visuals.originalPreviewB64 : null,
        });
      }

      const classProbabilities: Record<string, number> = {};
      bundle.classes.forEach((clsName, idx) => {
        classProbabilities[clsName] = Number(probs[idx].toFixed(4));
      });

      res.json({
        prediction_id: predictionId,
        timestamp,
        predicted_class: predictedClass,
        result_message: formatResultMessage(predictedClass),
        confidence,
        class_probabilities: classProbabilities,
        classification_status: classificationStatus,
        model_name: bundle.model_name,
        model_version: bundle.model_version,
        warnings,
        disclaimer:
          'Automated screening prediction based on GLCM texture and color statistics. This result is not a definitive agricultural or plant pathology diagnosis.',
        image_metadata: {
          filename: cleanName,
          width: leaf.width,
          height: leaf.height,
          channels: leaf.channels,
          file_size_bytes: file.size,
          blur_score: Number(leaf.blurScore.toFixed(2)),
          leaf_coverage_ratio: Number(leaf.leafCoverageRatio.toFixed(4)),
          estimated_leaf_components: leaf.estimatedLeafComponents,
        },
        features: {
          color_feature_count: extracted.colorVector.length,
          glcm_feature_count: extracted.glcmVector.length,
          total_features: extracted.combinedVector.length,
          feature_names: bundle.feature_names,
          feature_values: extracted.combinedVector.map((v) => Number(v.toFixed(6))),
          color_stats: extracted.colorStats,
          glcm_stats: extracted.glcmStats,
        },
        visuals: {
          original_preview_b64: visuals.originalPreviewB64,
          segmented_leaf_b64: visuals.segmentedLeafB64,
          grayscale_preview_b64: visuals.grayscalePreviewB64,
          lesion_highlight_b64: visuals.lesionHighlightB64,
          glcm_matrix_preview: extracted.glcmMatrixPreview,
          explanation_notes: [
            'Color features quantify leaf discoloration (chlorosis and brown necrotic shifts across RGB, HSV, and CIELAB channels).',
            'GLCM texture features quantify spatial gray-level roughness, contrast, and structural homogeneity across 0°, 45°, 90°, and 135°.',
            'The trained classifier combines standardized color and texture vectors to predict the most probable class.',
          ],
          localization_disclaimer:
            'The highlighted region overlay uses a color-threshold heuristic on the segmented leaf for visual inspection. GLCM produces global/ROI texture statistics rather than spatial lesion bounding boxes.',
        },
      });
    } catch (err) {
      if (err instanceof ImageValidationError) {
        res.status(400).json({ detail: err.message });
        return;
      }
      res.status(500).json({ detail: 'An error occurred while analyzing the uploaded image.' });
    }
  });

  app.get('/api/history', async (req: Request, res: Response) => {
    if (await tryProxyToFastApi(req, res, '/history')) return;
    if (!ENABLE_HISTORY) {
      res.json({ enabled: false, total: 0, items: [] });
      return;
    }
    const predictedClass = typeof req.query.predicted_class === 'string' ? req.query.predicted_class : undefined;
    const search = typeof req.query.search === 'string' ? req.query.search : undefined;
    const items = historyStore.query(predictedClass, search);
    res.json({ enabled: true, total: items.length, items });
  });

  app.delete('/api/history', async (req: Request, res: Response) => {
    if (await tryProxyToFastApi(req, res, '/history')) return;
    const deleted = historyStore.clear();
    res.json({ deleted, message: 'Prediction history cleared.' });
  });

  // Multer error handler
  app.use((err: unknown, _req: Request, res: Response, next: NextFunction) => {
    if (err instanceof multer.MulterError) {
      if (err.code === 'LIMIT_FILE_SIZE') {
        res.status(400).json({ detail: 'Uploaded file exceeds the 10 MB maximum size limit.' });
        return;
      }
      res.status(400).json({ detail: `Upload error: ${err.message}` });
      return;
    }
    next(err);
  });

  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(ROOT_DIR, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`FoliaScan server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
