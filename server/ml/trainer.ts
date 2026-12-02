import fs from 'node:fs';
import path from 'node:path';
import {
  applyScaler,
  fitScaler,
  predictProbaClassifier,
  trainKnn,
  trainLogisticRegression,
  trainRandomForest,
  trainRbfSvm,
  type ScalerParams,
  type SerializedClassifier,
} from './classifiers.ts';
import {
  ALLOWED_EXTENSIONS,
  COLOR_FEATURE_NAMES,
  COMBINED_FEATURE_NAMES,
  GLCM_FEATURE_NAMES,
  TARGET_SIZE,
  extractFusedFeaturesFromLeaf,
  preprocessImageBuffer,
} from './imagePipeline.ts';
import type {
  DatasetStats,
  EvaluationMetricsPayload,
  ExperimentRow,
  ModelComparisonRow,
} from './types.ts';

export const MODEL_VERSION = 'glcm-color-v1';

export interface PersistedModelBundle {
  model_name: string;
  model_version: string;
  trained_at: string;
  classes: string[];
  feature_names: string[];
  feature_config: {
    target_size: number;
    apply_denoise: boolean;
    glcm_levels: number;
    glcm_distances: number[];
    glcm_angles_deg: number[];
    color_feature_names: string[];
    glcm_feature_names: string[];
    combined_feature_names: string[];
  };
  scaler: ScalerParams;
  classifier: SerializedClassifier;
  dataset_stats: DatasetStats;
}

interface DatasetItem {
  filePath: string;
  label: string;
  split: 'train' | 'validation' | 'test';
  groupId: string;
}

function createSeededRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (1664525 * s + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function extractGroupId(filePath: string, className: string): string {
  const stem = path.basename(filePath, path.extname(filePath)).toLowerCase();
  const cleaned = stem.replace(/(_(aug|flip|rot|crop|zoom|copy|var)[-_]?\d*)$/i, '');
  return `${className.toLowerCase()}::${cleaned}`;
}

function walkImagesInClassFolders(rootDir: string, fixedSplit?: 'train' | 'validation' | 'test'): DatasetItem[] {
  if (!fs.existsSync(rootDir)) return [];
  const entries = fs.readdirSync(rootDir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name));
  const items: DatasetItem[] = [];

  for (const entry of entries) {
    if (!entry.isDirectory()) continue;
    const className = entry.name;
    const classDir = path.join(rootDir, className);
    const stack = [classDir];
    while (stack.length > 0) {
      const current = stack.pop()!;
      const children = fs.readdirSync(current, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name));
      for (const child of children) {
        const full = path.join(current, child.name);
        if (child.isDirectory()) {
          stack.push(full);
        } else if (child.isFile() && ALLOWED_EXTENSIONS.has(path.extname(child.name).toLowerCase())) {
          items.push({
            filePath: full,
            label: className,
            split: fixedSplit ?? 'train',
            groupId: extractGroupId(full, className),
          });
        }
      }
    }
  }
  return items;
}

function stratifiedGroupSplit(rawItems: DatasetItem[], seed = 42): DatasetItem[] {
  const rng = createSeededRng(seed);
  const byClass = new Map<string, Map<string, DatasetItem[]>>();

  for (const item of rawItems) {
    if (!byClass.has(item.label)) byClass.set(item.label, new Map());
    const groupMap = byClass.get(item.label)!;
    if (!groupMap.has(item.groupId)) groupMap.set(item.groupId, []);
    groupMap.get(item.groupId)!.push(item);
  }

  const assigned: DatasetItem[] = [];
  for (const [, groupMap] of byClass.entries()) {
    const groups = Array.from(groupMap.values());
    for (let i = groups.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [groups[i], groups[j]] = [groups[j], groups[i]];
    }

    const totalInClass = groups.reduce((acc, g) => acc + g.length, 0);
    const valTarget = Math.max(1, Math.round(totalInClass * 0.15));
    const testTarget = Math.max(1, Math.round(totalInClass * 0.15));

    let valCount = 0;
    let testCount = 0;

    groups.forEach((grp, idx) => {
      let split: 'train' | 'validation' | 'test' = 'train';
      if (groups.length >= 3) {
        if (valCount < valTarget && idx < groups.length - 2) {
          split = 'validation';
          valCount += grp.length;
        } else if (testCount < testTarget && idx < groups.length - 1) {
          split = 'test';
          testCount += grp.length;
        }
      }
      for (const item of grp) {
        assigned.push({ ...item, split });
      }
    });
  }

  return assigned;
}

export function inspectDataset(datasetDir: string): { items: DatasetItem[]; stats: DatasetStats } {
  if (!fs.existsSync(datasetDir)) {
    return {
      items: [],
      stats: {
        total_images: 0,
        num_classes: 0,
        classes: [],
        images_per_class: {},
        split_counts: { train: 0, validation: 0, test: 0 },
        split_per_class: { train: {}, validation: {}, test: {} },
        split_mode: 'none',
      },
    };
  }

  const trainDir = path.join(datasetDir, 'train');
  const valDir = path.join(datasetDir, 'validation');
  const testDir = path.join(datasetDir, 'test');

  let items: DatasetItem[] = [];
  let splitMode = 'stratified_70_15_15';

  if (fs.existsSync(trainDir) && fs.existsSync(valDir) && fs.existsSync(testDir)) {
    items = [
      ...walkImagesInClassFolders(trainDir, 'train'),
      ...walkImagesInClassFolders(valDir, 'validation'),
      ...walkImagesInClassFolders(testDir, 'test'),
    ];
    splitMode = 'pre_split';
  } else {
    // Support dataset/uploaded/<ClassName> or dataset/<ClassName>
    const uploadedDir = path.join(datasetDir, 'uploaded');
    const sourceRoot = fs.existsSync(uploadedDir) ? uploadedDir : datasetDir;
    const raw = walkImagesInClassFolders(sourceRoot);
    items = raw.length > 0 ? stratifiedGroupSplit(raw) : [];
  }

  const classes = Array.from(new Set(items.map((i) => i.label))).sort();
  const imagesPerClass: Record<string, number> = {};
  const splitCounts: Record<string, number> = { train: 0, validation: 0, test: 0 };
  const splitPerClass: Record<string, Record<string, number>> = {
    train: {},
    validation: {},
    test: {},
  };

  for (const c of classes) {
    imagesPerClass[c] = 0;
    splitPerClass.train[c] = 0;
    splitPerClass.validation[c] = 0;
    splitPerClass.test[c] = 0;
  }

  for (const item of items) {
    imagesPerClass[item.label]++;
    splitCounts[item.split]++;
    splitPerClass[item.split][item.label]++;
  }

  return {
    items,
    stats: {
      total_images: items.length,
      num_classes: classes.length,
      classes,
      images_per_class: imagesPerClass,
      split_counts: splitCounts,
      split_per_class: splitPerClass,
      split_mode: splitMode,
    },
  };
}

function findBlightIndex(classes: string[]): number | null {
  const idx = classes.findIndex((c) => c.toLowerCase().includes('blight'));
  if (idx >= 0) return idx;
  if (classes.length === 2) {
    const nonHealthy = classes.findIndex((c) => !c.toLowerCase().includes('healthy'));
    return nonHealthy >= 0 ? nonHealthy : 1;
  }
  return null;
}

function evaluatePredictions(yTrue: number[], yPred: number[], classes: string[]) {
  const k = classes.length;
  const cm = Array.from({ length: k }, () => new Array<number>(k).fill(0));
  for (let i = 0; i < yTrue.length; i++) {
    cm[yTrue[i]][yPred[i]]++;
  }

  let correct = 0;
  let precSum = 0;
  let recSum = 0;
  let f1Sum = 0;
  const classReport: Record<string, { precision: number; recall: number; f1_score: number; support: number }> = {};

  for (let c = 0; c < k; c++) {
    const tp = cm[c][c];
    correct += tp;
    const colSum = cm.reduce((acc, row) => acc + row[c], 0);
    const rowSum = cm[c].reduce((acc, v) => acc + v, 0);
    const p = colSum > 0 ? tp / colSum : 0;
    const r = rowSum > 0 ? tp / rowSum : 0;
    const f1 = p + r > 0 ? (2 * p * r) / (p + r) : 0;
    precSum += p;
    recSum += r;
    f1Sum += f1;
    classReport[classes[c]] = {
      precision: Number(p.toFixed(4)),
      recall: Number(r.toFixed(4)),
      f1_score: Number(f1.toFixed(4)),
      support: rowSum,
    };
  }

  const acc = yTrue.length > 0 ? correct / yTrue.length : 0;
  const blightIdx = findBlightIndex(classes);
  let sensitivity: number | null = null;
  let specificity: number | null = null;

  if (blightIdx !== null) {
    const tp = cm[blightIdx][blightIdx];
    const fn = cm[blightIdx].reduce((a, b) => a + b, 0) - tp;
    const fp = cm.reduce((a, row) => a + row[blightIdx], 0) - tp;
    const total = yTrue.length;
    const tn = total - tp - fn - fp;
    sensitivity = Number((tp + fn > 0 ? tp / (tp + fn) : 0).toFixed(4));
    specificity = Number((tn + fp > 0 ? tn / (tn + fp) : 0).toFixed(4));
  }

  return {
    accuracy: Number(acc.toFixed(4)),
    precision: Number((precSum / k).toFixed(4)),
    recall: Number((recSum / k).toFixed(4)),
    f1_score: Number((f1Sum / k).toFixed(4)),
    sensitivity,
    specificity,
    blight_recall: sensitivity,
    confusion_matrix: cm,
    class_wise_report: classReport,
  };
}

function predictAll(model: SerializedClassifier, X: number[][]): number[] {
  return X.map((row) => {
    const probs = predictProbaClassifier(model, row);
    let bestIdx = 0;
    for (let i = 1; i < probs.length; i++) {
      if (probs[i] > probs[bestIdx]) bestIdx = i;
    }
    return bestIdx;
  });
}

function trainModelSuiteOnFeatureSet(
  xTrainRaw: number[][],
  yTrain: number[],
  xValRaw: number[][],
  yVal: number[],
  xTestRaw: number[][],
  yTest: number[],
  classes: string[]
) {
  const scaler = fitScaler(xTrainRaw);
  const xTrain = applyScaler(xTrainRaw, scaler);
  const xVal = applyScaler(xValRaw, scaler);
  const xTest = applyScaler(xTestRaw, scaler);

  const candidates: Array<{
    name: string;
    trainFn: () => SerializedClassifier;
  }> = [
    {
      name: 'SVM (RBF Kernel)',
      trainFn: () => {
        // Quick validation grid over C & gamma
        let bestSvm = trainRbfSvm(xTrain, yTrain, classes, 2.0);
        let bestScore = -1;
        for (const cVal of [1.0, 4.0]) {
          for (const gScale of [0.5, 1.0, 2.0]) {
            const gamma = gScale / Math.max(xTrain[0].length, 1);
            const cand = trainRbfSvm(xTrain, yTrain, classes, cVal, gamma);
            const valMetrics = evaluatePredictions(yVal, predictAll(cand, xVal), classes);
            const score = valMetrics.blight_recall ?? valMetrics.f1_score;
            if (score > bestScore || (score === bestScore && valMetrics.f1_score > bestScore)) {
              bestScore = score;
              bestSvm = cand;
            }
          }
        }
        return bestSvm;
      },
    },
    {
      name: 'Random Forest',
      trainFn: () => trainRandomForest(xTrain, yTrain, classes, 40, 8, 42),
    },
    {
      name: 'K-Nearest Neighbors',
      trainFn: () => {
        const kCandidates = [3, 5, 7].filter((k) => k <= xTrain.length);
        let bestKnn = trainKnn(xTrain, yTrain, classes, kCandidates[0] ?? 1);
        let bestScore = -1;
        for (const kVal of kCandidates.length ? kCandidates : [1]) {
          const cand = trainKnn(xTrain, yTrain, classes, kVal);
          const valMetrics = evaluatePredictions(yVal, predictAll(cand, xVal), classes);
          const score = valMetrics.f1_score;
          if (score > bestScore) {
            bestScore = score;
            bestKnn = cand;
          }
        }
        return bestKnn;
      },
    },
    {
      name: 'Logistic Regression',
      trainFn: () => trainLogisticRegression(xTrain, yTrain, classes, 1.5),
    },
  ];

  const rows: Array<{
    row: ModelComparisonRow;
    classWiseReport: Record<string, { precision: number; recall: number; f1_score: number; support: number }>;
    classifier: SerializedClassifier;
    scaler: ScalerParams;
  }> = [];

  for (const cand of candidates) {
    const t0 = performance.now();
    const clf = cand.trainFn();
    const elapsed = Number(((performance.now() - t0) / 1000).toFixed(4));

    const valMetrics = evaluatePredictions(yVal, predictAll(clf, xVal), classes);
    const testMetrics = evaluatePredictions(yTest, predictAll(clf, xTest), classes);

    rows.push({
      row: {
        model_name: cand.name,
        val_accuracy: valMetrics.accuracy,
        val_precision: valMetrics.precision,
        val_recall: valMetrics.recall,
        val_f1: valMetrics.f1_score,
        val_blight_recall: valMetrics.blight_recall,
        test_accuracy: testMetrics.accuracy,
        test_precision: testMetrics.precision,
        test_recall: testMetrics.recall,
        test_f1: testMetrics.f1_score,
        sensitivity: testMetrics.sensitivity,
        specificity: testMetrics.specificity,
        confusion_matrix: testMetrics.confusion_matrix,
        training_time_sec: elapsed,
      },
      classWiseReport: testMetrics.class_wise_report,
      classifier: clf,
      scaler,
    });
  }

  // Select best model on validation blight recall, then macro F1, then accuracy
  rows.sort((a, b) => {
    const aBlight = a.row.val_blight_recall ?? a.row.val_recall;
    const bBlight = b.row.val_blight_recall ?? b.row.val_recall;
    if (bBlight !== aBlight) return bBlight - aBlight;
    if (b.row.val_f1 !== a.row.val_f1) return b.row.val_f1 - a.row.val_f1;
    return b.row.val_accuracy - a.row.val_accuracy;
  });

  return rows;
}

export async function runTrainingPipeline(options: {
  datasetDir: string;
  modelFilePath: string;
  metricsFilePath: string;
  glcmLevels?: number;
  applyDenoise?: boolean;
}): Promise<EvaluationMetricsPayload> {
  const glcmLevels = options.glcmLevels ?? 32;
  const applyDenoise = options.applyDenoise ?? true;

  const { items, stats } = inspectDataset(options.datasetDir);
  if (items.length === 0) {
    throw new Error(
      'No labeled leaf images found. Upload at least 6 images per class across Healthy and Leaf_Blight (or place images in dataset/).'
    );
  }
  if (stats.num_classes < 2) {
    throw new Error(
      `At least 2 classes are required for classification (found only: ${stats.classes.join(', ') || 'none'}).`
    );
  }

  const classToIdx = new Map(stats.classes.map((c, idx) => [c, idx]));
  const splits = {
    train: { color: [] as number[][], glcm: [] as number[][], comb: [] as number[][], y: [] as number[] },
    validation: { color: [] as number[][], glcm: [] as number[][], comb: [] as number[][], y: [] as number[] },
    test: { color: [] as number[][], glcm: [] as number[][], comb: [] as number[][], y: [] as number[] },
  };
  let skipped = 0;

  for (const item of items) {
    try {
      const buffer = fs.readFileSync(item.filePath);
      const leaf = await preprocessImageBuffer(buffer, path.basename(item.filePath), applyDenoise, TARGET_SIZE);
      const feats = extractFusedFeaturesFromLeaf(leaf, glcmLevels);
      const target = splits[item.split];
      target.color.push(feats.colorVector);
      target.glcm.push(feats.glcmVector);
      target.comb.push(feats.combinedVector);
      target.y.push(classToIdx.get(item.label)!);
    } catch {
      skipped++;
    }
  }

  if (splits.train.y.length < 4 || splits.validation.y.length < 2 || splits.test.y.length < 2) {
    throw new Error(
      `Insufficient valid images across splits (train=${splits.train.y.length}, val=${splits.validation.y.length}, test=${splits.test.y.length}). Upload at least 6 images per class.`
    );
  }

  const combinedSuite = trainModelSuiteOnFeatureSet(
    splits.train.comb, splits.train.y,
    splits.validation.comb, splits.validation.y,
    splits.test.comb, splits.test.y,
    stats.classes
  );
  const colorSuite = trainModelSuiteOnFeatureSet(
    splits.train.color, splits.train.y,
    splits.validation.color, splits.validation.y,
    splits.test.color, splits.test.y,
    stats.classes
  );
  const glcmSuite = trainModelSuiteOnFeatureSet(
    splits.train.glcm, splits.train.y,
    splits.validation.glcm, splits.validation.y,
    splits.test.glcm, splits.test.y,
    stats.classes
  );

  const bestCombined = combinedSuite[0];
  const bestColor = colorSuite[0];
  const bestGlcm = glcmSuite[0];

  const experiments: ExperimentRow[] = [
    {
      experiment_id: 'exp_1_color',
      name: 'Experiment 1: Color Features Only',
      feature_set: 'Color (RGB/HSV/Lab)',
      best_model: bestColor.row.model_name,
      accuracy: bestColor.row.test_accuracy,
      precision: bestColor.row.test_precision,
      recall: bestColor.row.test_recall,
      f1_score: bestColor.row.test_f1,
      blight_recall: bestColor.row.sensitivity,
    },
    {
      experiment_id: 'exp_2_glcm',
      name: 'Experiment 2: GLCM Texture Features Only',
      feature_set: 'GLCM Texture',
      best_model: bestGlcm.row.model_name,
      accuracy: bestGlcm.row.test_accuracy,
      precision: bestGlcm.row.test_precision,
      recall: bestGlcm.row.test_recall,
      f1_score: bestGlcm.row.test_f1,
      blight_recall: bestGlcm.row.sensitivity,
    },
    {
      experiment_id: 'exp_3_combined',
      name: 'Experiment 3: Combined Color + GLCM Features',
      feature_set: 'Color + GLCM',
      best_model: bestCombined.row.model_name,
      accuracy: bestCombined.row.test_accuracy,
      precision: bestCombined.row.test_precision,
      recall: bestCombined.row.test_recall,
      f1_score: bestCombined.row.test_f1,
      blight_recall: bestCombined.row.sensitivity,
    },
    {
      experiment_id: 'exp_4_comparison',
      name: 'Experiment 4: 4-Model Comparative Benchmark',
      feature_set: 'Color + GLCM',
      best_model: bestCombined.row.model_name,
      accuracy: bestCombined.row.test_accuracy,
      precision: bestCombined.row.test_precision,
      recall: bestCombined.row.test_recall,
      f1_score: bestCombined.row.test_f1,
      blight_recall: bestCombined.row.sensitivity,
    },
  ];

  const trainedAt = new Date().toISOString();
  const bundle: PersistedModelBundle = {
    model_name: bestCombined.row.model_name,
    model_version: MODEL_VERSION,
    trained_at: trainedAt,
    classes: stats.classes,
    feature_names: COMBINED_FEATURE_NAMES,
    feature_config: {
      target_size: TARGET_SIZE,
      apply_denoise: applyDenoise,
      glcm_levels: glcmLevels,
      glcm_distances: [1, 2],
      glcm_angles_deg: [0, 45, 90, 135],
      color_feature_names: COLOR_FEATURE_NAMES,
      glcm_feature_names: GLCM_FEATURE_NAMES,
      combined_feature_names: COMBINED_FEATURE_NAMES,
    },
    scaler: bestCombined.scaler,
    classifier: bestCombined.classifier,
    dataset_stats: { ...stats, skipped_invalid_images: skipped },
  };

  fs.mkdirSync(path.dirname(options.modelFilePath), { recursive: true });
  fs.writeFileSync(options.modelFilePath, JSON.stringify(bundle), 'utf-8');

  const metricsPayload: EvaluationMetricsPayload = {
    is_available: true,
    selected_model: bestCombined.row.model_name,
    model_version: MODEL_VERSION,
    trained_at: trainedAt,
    classes: stats.classes,
    accuracy: bestCombined.row.test_accuracy,
    precision: bestCombined.row.test_precision,
    recall: bestCombined.row.test_recall,
    f1_score: bestCombined.row.test_f1,
    sensitivity: bestCombined.row.sensitivity,
    specificity: bestCombined.row.specificity,
    confusion_matrix: bestCombined.row.confusion_matrix,
    class_wise_report: bestCombined.classWiseReport,
    model_comparison: combinedSuite.map((entry) => entry.row),
    experiments,
    dataset_stats: { ...stats, skipped_invalid_images: skipped },
  };

  fs.writeFileSync(options.metricsFilePath, JSON.stringify(metricsPayload, null, 2), 'utf-8');
  return metricsPayload;
}
