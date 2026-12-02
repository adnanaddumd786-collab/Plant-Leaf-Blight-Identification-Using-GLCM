import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import sharp from 'sharp';
import { applyScaler, predictProbaClassifier } from './classifiers.ts';
import {
  COMBINED_FEATURE_NAMES,
  COLOR_FEATURE_NAMES,
  GLCM_FEATURE_NAMES,
  ImageValidationError,
  TARGET_SIZE,
  extractFusedFeaturesFromLeaf,
  preprocessImageBuffer,
} from './imagePipeline.ts';
import { runTrainingPipeline, type PersistedModelBundle } from './trainer.ts';

async function createTestLeafPng(
  rgb: [number, number, number],
  noiseAmp: number,
  seed: number
): Promise<Buffer> {
  const size = 160;
  const raw = Buffer.alloc(size * size * 3);
  let state = seed >>> 0;
  const nextRand = () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 4294967296;
  };

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const idx = (y * size + x) * 3;
      const inLeaf = ((y - 80) / 56) ** 2 + ((x - 80) / 42) ** 2 <= 1;
      if (inLeaf) {
        const delta = Math.round((nextRand() * 2 - 1) * noiseAmp);
        raw[idx] = Math.max(0, Math.min(255, rgb[0] + delta));
        raw[idx + 1] = Math.max(0, Math.min(255, rgb[1] + delta));
        raw[idx + 2] = Math.max(0, Math.min(255, rgb[2] + delta));
      } else {
        raw[idx] = 245;
        raw[idx + 1] = 245;
        raw[idx + 2] = 245;
      }
    }
  }
  return sharp(raw, { raw: { width: size, height: size, channels: 3 } }).png().toBuffer();
}

async function main() {
  // 1. Invalid format & tiny image validation
  await assert.rejects(
    () => preprocessImageBuffer(Buffer.from('bad'), 'file.txt'),
    ImageValidationError
  );
  const tinyPng = await sharp({
    create: { width: 24, height: 24, channels: 3, background: { r: 40, g: 120, b: 40 } },
  })
    .png()
    .toBuffer();
  await assert.rejects(
    () => preprocessImageBuffer(tinyPng, 'tiny.png'),
    ImageValidationError
  );

  // 2. Feature extraction finite & exact dimensionality check
  const healthyBuf = await createTestLeafPng([42, 145, 45], 8, 11);
  const leaf = await preprocessImageBuffer(healthyBuf, 'healthy.png', true, TARGET_SIZE);
  const feats = extractFusedFeaturesFromLeaf(leaf, 32);
  assert.equal(feats.colorVector.length, COLOR_FEATURE_NAMES.length);
  assert.equal(feats.glcmVector.length, GLCM_FEATURE_NAMES.length);
  assert.equal(feats.combinedVector.length, COMBINED_FEATURE_NAMES.length);
  assert.ok(feats.combinedVector.every((v) => Number.isFinite(v)));

  // 3. End-to-end training & prediction consistency in isolated temp dir
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'foliascan-test-'));
  try {
    for (const [split, count] of [
      ['train', 6],
      ['validation', 2],
      ['test', 2],
    ] as const) {
      const hDir = path.join(tmpDir, 'dataset', split, 'Healthy');
      const bDir = path.join(tmpDir, 'dataset', split, 'Leaf_Blight');
      fs.mkdirSync(hDir, { recursive: true });
      fs.mkdirSync(bDir, { recursive: true });

      for (let i = 0; i < count; i++) {
        fs.writeFileSync(
          path.join(hDir, `h_${split}_${i}.png`),
          await createTestLeafPng([40, 148, 45], 7, 100 + i)
        );
        fs.writeFileSync(
          path.join(bDir, `b_${split}_${i}.png`),
          await createTestLeafPng([122, 86, 42], 32, 500 + i)
        );
      }
    }

    const modelPath = path.join(tmpDir, 'model.json');
    const metricsPath = path.join(tmpDir, 'metrics.json');
    const metrics = await runTrainingPipeline({
      datasetDir: path.join(tmpDir, 'dataset'),
      modelFilePath: modelPath,
      metricsFilePath: metricsPath,
      glcmLevels: 32,
      applyDenoise: true,
    });

    assert.equal(metrics.is_available, true);
    assert.equal(metrics.model_comparison.length, 4);
    assert.equal(metrics.experiments.length, 4);

    const bundle = JSON.parse(fs.readFileSync(modelPath, 'utf-8')) as PersistedModelBundle;
    assert.equal(bundle.feature_names.length, COMBINED_FEATURE_NAMES.length);

    const probeBuf = await createTestLeafPng([120, 84, 40], 30, 999);
    const probeLeaf = await preprocessImageBuffer(probeBuf, 'probe.png', true, TARGET_SIZE);
    const probeFeats = extractFusedFeaturesFromLeaf(probeLeaf, bundle.feature_config.glcm_levels);
    assert.equal(probeFeats.combinedVector.length, bundle.feature_names.length);

    const [scaled] = applyScaler([probeFeats.combinedVector], bundle.scaler);
    const probs = predictProbaClassifier(bundle.classifier, scaled);
    assert.equal(probs.length, bundle.classes.length);
    const probSum = probs.reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(probSum - 1) < 1e-4);

    console.log('ALL ML PIPELINE TESTS PASSED:', {
      selectedModel: metrics.selected_model,
      testAccuracy: metrics.accuracy,
      featureDims: bundle.feature_names.length,
    });
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
