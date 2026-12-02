import path from 'node:path';
import sharp from 'sharp';
import type { ExtractedFeatureBundle, PreprocessedLeafResult } from './types.ts';

export const TARGET_SIZE = 256;
export const MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024;
export const MIN_IMAGE_DIM = 64;
export const ALLOWED_EXTENSIONS = new Set(['.jpg', '.jpeg', '.png']);
export const BLUR_THRESHOLD = 35.0;
export const MIN_LEAF_COVERAGE = 0.08;

export const COLOR_FEATURE_NAMES = [
  'rgb_r_mean',
  'rgb_g_mean',
  'rgb_b_mean',
  'rgb_r_std',
  'rgb_g_std',
  'rgb_b_std',
  'hsv_h_mean',
  'hsv_s_mean',
  'hsv_v_mean',
  'hsv_h_std',
  'hsv_s_std',
  'hsv_v_std',
  'lab_l_mean',
  'lab_a_mean',
  'lab_b_mean',
  'lab_l_std',
  'lab_a_std',
  'lab_b_std',
  'excess_green_mean',
  'green_red_ratio',
  'chlorotic_necrotic_ratio',
];

export const GLCM_PROPERTIES = [
  'contrast',
  'dissimilarity',
  'homogeneity',
  'energy',
  'correlation',
  'ASM',
] as const;

export const GLCM_FEATURE_NAMES = GLCM_PROPERTIES.flatMap((prop) => [
  `glcm_${prop.toLowerCase()}_mean`,
  `glcm_${prop.toLowerCase()}_std`,
]);

export const COMBINED_FEATURE_NAMES = [...COLOR_FEATURE_NAMES, ...GLCM_FEATURE_NAMES];

export class ImageValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ImageValidationError';
  }
}

function rgbToHsvOpenCv(r: number, g: number, b: number): [number, number, number] {
  const rf = r / 255;
  const gf = g / 255;
  const bf = b / 255;
  const max = Math.max(rf, gf, bf);
  const min = Math.min(rf, gf, bf);
  const d = max - min;

  let hDeg = 0;
  if (d > 1e-7) {
    if (max === rf) {
      hDeg = 60 * (((gf - bf) / d) % 6);
    } else if (max === gf) {
      hDeg = 60 * ((bf - rf) / d + 2);
    } else {
      hDeg = 60 * ((rf - gf) / d + 4);
    }
  }
  if (hDeg < 0) hDeg += 360;
  const h = hDeg / 2; // OpenCV scale [0, 179]
  const s = max === 0 ? 0 : (d / max) * 255;
  const v = max * 255;
  return [h, s, v];
}

function srgbLinear(c: number): number {
  const x = c / 255;
  return x <= 0.04045 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4);
}

function labF(t: number): number {
  return t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116;
}

function rgbToLabOpenCv(r: number, g: number, b: number): [number, number, number] {
  const rl = srgbLinear(r);
  const gl = srgbLinear(g);
  const bl = srgbLinear(b);

  const x = (rl * 0.4124564 + gl * 0.3575761 + bl * 0.1804375) / 0.95047;
  const y = (rl * 0.2126729 + gl * 0.7151522 + bl * 0.0721750) / 1.0;
  const z = (rl * 0.0193339 + gl * 0.1191920 + bl * 0.9503041) / 1.08883;

  const fx = labF(x);
  const fy = labF(y);
  const fz = labF(z);

  const lStar = 116 * fy - 16;
  const aStar = 500 * (fx - fy);
  const bStar = 200 * (fy - fz);

  return [
    Math.max(0, Math.min(255, (lStar * 255) / 100)),
    Math.max(0, Math.min(255, aStar + 128)),
    Math.max(0, Math.min(255, bStar + 128)),
  ];
}

function morphDilateOrErode(mask: Uint8Array, size: number, radius: number, dilate: boolean): Uint8Array {
  const out = new Uint8Array(size * size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let val = dilate ? 0 : 1;
      for (let dy = -radius; dy <= radius; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= size) {
          if (!dilate) val = 0;
          continue;
        }
        for (let dx = -radius; dx <= radius; dx++) {
          const nx = x + dx;
          if (nx < 0 || nx >= size) {
            if (!dilate) val = 0;
            continue;
          }
          const m = mask[ny * size + nx];
          if (dilate && m === 1) {
            val = 1;
            break;
          }
          if (!dilate && m === 0) {
            val = 0;
            break;
          }
        }
        if ((dilate && val === 1) || (!dilate && val === 0)) break;
      }
      out[y * size + x] = val;
    }
  }
  return out;
}

function connectedComponentsFilter(mask: Uint8Array, size: number, minArea: number): { filtered: Uint8Array; components: number } {
  const labels = new Int32Array(size * size);
  const queue = new Int32Array(size * size);
  const areas: number[] = [0];
  let currentLabel = 0;

  for (let i = 0; i < size * size; i++) {
    if (mask[i] === 1 && labels[i] === 0) {
      currentLabel++;
      let head = 0;
      let tail = 0;
      queue[tail++] = i;
      labels[i] = currentLabel;
      let area = 0;

      while (head < tail) {
        const idx = queue[head++];
        area++;
        const y = Math.floor(idx / size);
        const x = idx % size;
        const neighbors = [
          y > 0 ? (y - 1) * size + x : -1,
          y + 1 < size ? (y + 1) * size + x : -1,
          x > 0 ? y * size + (x - 1) : -1,
          x + 1 < size ? y * size + (x + 1) : -1,
        ];
        for (const n of neighbors) {
          if (n >= 0 && mask[n] === 1 && labels[n] === 0) {
            labels[n] = currentLabel;
            queue[tail++] = n;
          }
        }
      }
      areas.push(area);
    }
  }

  const filtered = new Uint8Array(size * size);
  let significantComponents = 0;
  const keep = new Uint8Array(currentLabel + 1);
  for (let l = 1; l <= currentLabel; l++) {
    if (areas[l] >= minArea) {
      keep[l] = 1;
      significantComponents++;
    }
  }
  for (let i = 0; i < size * size; i++) {
    if (labels[i] > 0 && keep[labels[i]] === 1) {
      filtered[i] = 1;
    }
  }

  return { filtered, components: significantComponents };
}

function computeLaplacianVariance(gray: Uint8Array, size: number): number {
  let sum = 0;
  let sumSq = 0;
  let count = 0;
  for (let y = 1; y < size - 1; y++) {
    for (let x = 1; x < size - 1; x++) {
      const idx = y * size + x;
      const lap =
        gray[(y - 1) * size + x] +
        gray[(y + 1) * size + x] +
        gray[y * size + (x - 1)] +
        gray[y * size + (x + 1)] -
        4 * gray[idx];
      sum += lap;
      sumSq += lap * lap;
      count++;
    }
  }
  if (count === 0) return 0;
  const mean = sum / count;
  return sumSq / count - mean * mean;
}

export async function preprocessImageBuffer(
  fileBuffer: Buffer,
  filename: string,
  applyDenoise = true,
  targetSize = TARGET_SIZE
): Promise<PreprocessedLeafResult> {
  const ext = path.extname(filename || '').toLowerCase();
  if (!ALLOWED_EXTENSIONS.has(ext)) {
    throw new ImageValidationError(
      `Unsupported file format '${ext || 'unknown'}'. Upload a JPG, JPEG, or PNG image.`
    );
  }
  if (!fileBuffer || fileBuffer.length === 0) {
    throw new ImageValidationError('Uploaded file is empty.');
  }
  if (fileBuffer.length > MAX_FILE_SIZE_BYTES) {
    throw new ImageValidationError('File exceeds the 10 MB maximum size limit.');
  }

  let metadata: { width?: number; height?: number; channels?: number };
  try {
    metadata = await sharp(fileBuffer).metadata();
  } catch {
    throw new ImageValidationError('Unable to decode image. The file may be corrupted or invalid.');
  }

  const origWidth = metadata.width ?? 0;
  const origHeight = metadata.height ?? 0;
  const origChannels = metadata.channels ?? 3;

  if (origWidth < MIN_IMAGE_DIM || origHeight < MIN_IMAGE_DIM) {
    throw new ImageValidationError(
      `Image dimensions (${origWidth}x${origHeight}) are too small. Minimum required size is ${MIN_IMAGE_DIM}x${MIN_IMAGE_DIM} pixels.`
    );
  }

  let pipeline = sharp(fileBuffer)
    .rotate()
    .resize(targetSize, targetSize, { fit: 'fill' })
    .removeAlpha()
    .toColorspace('srgb');

  if (applyDenoise) {
    pipeline = pipeline.blur(0.8);
  }

  const { data } = await pipeline.raw().toBuffer({ resolveWithObject: true });
  const rgb = new Uint8Array(data.buffer, data.byteOffset, targetSize * targetSize * 3);
  const pixelCount = targetSize * targetSize;
  const hsv = new Float32Array(pixelCount * 3);
  const lab = new Float32Array(pixelCount * 3);
  const gray = new Uint8Array(pixelCount);
  const rawMask = new Uint8Array(pixelCount);

  for (let i = 0; i < pixelCount; i++) {
    const r = rgb[i * 3];
    const g = rgb[i * 3 + 1];
    const b = rgb[i * 3 + 2];

    gray[i] = Math.round(0.299 * r + 0.587 * g + 0.114 * b);

    const [h, s, v] = rgbToHsvOpenCv(r, g, b);
    hsv[i * 3] = h;
    hsv[i * 3 + 1] = s;
    hsv[i * 3 + 2] = v;

    const [lVal, aVal, bVal] = rgbToLabOpenCv(r, g, b);
    lab[i * 3] = lVal;
    lab[i * 3 + 1] = aVal;
    lab[i * 3 + 2] = bVal;

    const exg = 2 * g - r - b;
    const greenCue = exg > 12 || (h >= 22 && h <= 95 && s >= 25 && v >= 25);
    const necroticCue = h >= 5 && h <= 35 && s >= 35 && v >= 20 && v <= 230;
    const nonBrightBg = !(s < 28 && v > 205);
    const nonDarkVoid = v > 15;
    rawMask[i] = (greenCue || necroticCue) && nonBrightBg && nonDarkVoid ? 1 : 0;
  }

  // Morphological closing (dilate -> erode) and opening
  const closed = morphDilateOrErode(morphDilateOrErode(rawMask, targetSize, 2, true), targetSize, 2, false);
  const opened = morphDilateOrErode(morphDilateOrErode(closed, targetSize, 1, false), targetSize, 1, true);
  const minArea = Math.floor(0.015 * pixelCount);
  const { filtered, components } = connectedComponentsFilter(opened, targetSize, minArea);

  let maskCount = 0;
  for (let i = 0; i < pixelCount; i++) maskCount += filtered[i];

  let leafMask = filtered;
  let significantComponents = components;
  if (maskCount < Math.floor(0.03 * pixelCount)) {
    leafMask = new Uint8Array(pixelCount).fill(1);
    maskCount = pixelCount;
    significantComponents = Math.max(1, significantComponents);
  }

  const lesionMask = new Uint8Array(pixelCount);
  for (let i = 0; i < pixelCount; i++) {
    if (leafMask[i] === 1) {
      const r = rgb[i * 3];
      const g = rgb[i * 3 + 1];
      const h = hsv[i * 3];
      const s = hsv[i * 3 + 1];
      const v = hsv[i * 3 + 2];
      if ((h <= 28 && s >= 35 && v <= 215) || (r > g + 6 && v < 185)) {
        lesionMask[i] = 1;
      }
    }
  }

  const blurScore = computeLaplacianVariance(gray, targetSize);
  const leafCoverageRatio = maskCount / pixelCount;
  const warnings: string[] = [];

  if (blurScore < BLUR_THRESHOLD) {
    warnings.push(
      `Image appears blurry (sharpness variance ${blurScore.toFixed(1)} < ${BLUR_THRESHOLD.toFixed(1)}), which can degrade GLCM texture precision.`
    );
  }
  if (leafCoverageRatio < MIN_LEAF_COVERAGE) {
    warnings.push('No prominent leaf foreground detected. Ensure a single plant leaf is clearly visible.');
  }
  if (significantComponents > 2) {
    warnings.push(
      `Multiple foreground regions detected (${significantComponents} components). Single-leaf framing yields more reliable statistics.`
    );
  }

  return {
    width: origWidth,
    height: origHeight,
    channels: origChannels,
    targetSize,
    rgb,
    hsv,
    lab,
    gray,
    leafMask,
    lesionMask,
    blurScore,
    leafCoverageRatio,
    estimatedLeafComponents: significantComponents,
    warnings,
  };
}

export function extractColorFeaturesFromLeaf(leaf: PreprocessedLeafResult): {
  vector: number[];
  stats: Record<string, number>;
} {
  const pixelCount = leaf.targetSize * leaf.targetSize;
  let count = 0;

  let rSum = 0, gSum = 0, bSum = 0;
  let hSum = 0, sSum = 0, vSum = 0;
  let lSum = 0, aSum = 0, lbSum = 0;
  let exgSum = 0;
  let lesionCount = 0;

  for (let i = 0; i < pixelCount; i++) {
    if (leaf.leafMask[i] === 0) continue;
    count++;
    const r = leaf.rgb[i * 3];
    const g = leaf.rgb[i * 3 + 1];
    const b = leaf.rgb[i * 3 + 2];
    rSum += r;
    gSum += g;
    bSum += b;
    exgSum += 2 * g - r - b;

    hSum += leaf.hsv[i * 3];
    sSum += leaf.hsv[i * 3 + 1];
    vSum += leaf.hsv[i * 3 + 2];

    lSum += leaf.lab[i * 3];
    aSum += leaf.lab[i * 3 + 1];
    lbSum += leaf.lab[i * 3 + 2];

    if (leaf.lesionMask[i] === 1) lesionCount++;
  }

  const n = Math.max(count, 1);
  const rMean = rSum / n, gMean = gSum / n, bMean = bSum / n;
  const hMean = hSum / n, sMean = sSum / n, vMean = vSum / n;
  const lMean = lSum / n, aMean = aSum / n, lbMean = lbSum / n;

  let rVar = 0, gVar = 0, bVar = 0;
  let hVar = 0, sVar = 0, vVar = 0;
  let lVar = 0, aVar = 0, lbVar = 0;

  for (let i = 0; i < pixelCount; i++) {
    if (leaf.leafMask[i] === 0) continue;
    rVar += (leaf.rgb[i * 3] - rMean) ** 2;
    gVar += (leaf.rgb[i * 3 + 1] - gMean) ** 2;
    bVar += (leaf.rgb[i * 3 + 2] - bMean) ** 2;

    hVar += (leaf.hsv[i * 3] - hMean) ** 2;
    sVar += (leaf.hsv[i * 3 + 1] - sMean) ** 2;
    vVar += (leaf.hsv[i * 3 + 2] - vMean) ** 2;

    lVar += (leaf.lab[i * 3] - lMean) ** 2;
    aVar += (leaf.lab[i * 3 + 1] - aMean) ** 2;
    lbVar += (leaf.lab[i * 3 + 2] - lbMean) ** 2;
  }

  const vector = [
    rMean, gMean, bMean,
    Math.sqrt(rVar / n), Math.sqrt(gVar / n), Math.sqrt(bVar / n),
    hMean, sMean, vMean,
    Math.sqrt(hVar / n), Math.sqrt(sVar / n), Math.sqrt(vVar / n),
    lMean, aMean, lbMean,
    Math.sqrt(lVar / n), Math.sqrt(aVar / n), Math.sqrt(lbVar / n),
    exgSum / n,
    gMean / Math.max(rMean, 1),
    lesionCount / n,
  ].map((v) => (Number.isFinite(v) ? v : 0));

  const stats: Record<string, number> = {};
  COLOR_FEATURE_NAMES.forEach((name, idx) => {
    stats[name] = Number(vector[idx].toFixed(6));
  });

  return { vector, stats };
}

export function extractGlcmFeaturesFromLeaf(
  leaf: PreprocessedLeafResult,
  levels = 32,
  distances = [1, 2]
): {
  vector: number[];
  stats: Record<string, number>;
  matrixPreview: number[][];
} {
  const size = leaf.targetSize;
  let yMin = size, yMax = -1, xMin = size, xMax = -1;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      if (leaf.leafMask[y * size + x] === 1) {
        if (y < yMin) yMin = y;
        if (y > yMax) yMax = y;
        if (x < xMin) xMin = x;
        if (x > xMax) xMax = x;
      }
    }
  }

  if (yMax - yMin < 4 || xMax - xMin < 4) {
    yMin = 0;
    yMax = size - 1;
    xMin = 0;
    xMax = size - 1;
  }

  const roiH = yMax - yMin + 1;
  const roiW = xMax - xMin + 1;
  const quantized = new Uint8Array(roiH * roiW);
  for (let y = 0; y < roiH; y++) {
    for (let x = 0; x < roiW; x++) {
      const gVal = leaf.gray[(yMin + y) * size + (xMin + x)];
      const q = Math.min(levels - 1, Math.max(0, Math.floor((gVal / 256) * levels)));
      quantized[y * roiW + x] = q;
    }
  }

  // Angles: 0°, 45°, 90°, 135° as (dy, dx) offsets
  const angles: Array<[number, number]> = [
    [0, 1],
    [-1, 1],
    [-1, 0],
    [-1, -1],
  ];

  const propSeries: Record<(typeof GLCM_PROPERTIES)[number], number[]> = {
    contrast: [],
    dissimilarity: [],
    homogeneity: [],
    energy: [],
    correlation: [],
    ASM: [],
  };

  const meanMatrix = new Float64Array(levels * levels);
  let matrixCount = 0;

  for (const dist of distances) {
    for (const [dyUnit, dxUnit] of angles) {
      const dy = dyUnit * dist;
      const dx = dxUnit * dist;
      const glcm = new Float64Array(levels * levels);
      let totalPairs = 0;

      for (let y = 0; y < roiH; y++) {
        const ny = y + dy;
        if (ny < 0 || ny >= roiH) continue;
        for (let x = 0; x < roiW; x++) {
          const nx = x + dx;
          if (nx < 0 || nx >= roiW) continue;
          const i = quantized[y * roiW + x];
          const j = quantized[ny * roiW + nx];
          glcm[i * levels + j] += 1;
          glcm[j * levels + i] += 1; // Symmetric GLCM
          totalPairs += 2;
        }
      }

      if (totalPairs === 0) continue;
      matrixCount++;

      // Normalize & compute marginal means/stds for correlation
      const rowMean = new Float64Array(levels);
      for (let i = 0; i < levels; i++) {
        for (let j = 0; j < levels; j++) {
          const p = glcm[i * levels + j] / totalPairs;
          glcm[i * levels + j] = p;
          meanMatrix[i * levels + j] += p;
          rowMean[i] += p;
        }
      }

      let muI = 0;
      for (let i = 0; i < levels; i++) muI += i * rowMean[i];
      let varI = 0;
      for (let i = 0; i < levels; i++) varI += (i - muI) ** 2 * rowMean[i];
      const stdI = Math.sqrt(varI);

      let contrast = 0;
      let dissimilarity = 0;
      let homogeneity = 0;
      let asm = 0;
      let corrNum = 0;

      for (let i = 0; i < levels; i++) {
        for (let j = 0; j < levels; j++) {
          const p = glcm[i * levels + j];
          if (p === 0) continue;
          const diff = i - j;
          const absDiff = Math.abs(diff);
          contrast += diff * diff * p;
          dissimilarity += absDiff * p;
          homogeneity += p / (1 + diff * diff);
          asm += p * p;
          corrNum += (i - muI) * (j - muI) * p;
        }
      }

      const energy = Math.sqrt(asm);
      const correlation = stdI > 1e-12 ? corrNum / (stdI * stdI) : 1.0;

      propSeries.contrast.push(contrast);
      propSeries.dissimilarity.push(dissimilarity);
      propSeries.homogeneity.push(homogeneity);
      propSeries.energy.push(energy);
      propSeries.correlation.push(correlation);
      propSeries.ASM.push(asm);
    }
  }

  const vector: number[] = [];
  for (const prop of GLCM_PROPERTIES) {
    const arr = propSeries[prop];
    const n = Math.max(arr.length, 1);
    const mean = arr.reduce((a, b) => a + b, 0) / n;
    const variance = arr.reduce((a, b) => a + (b - mean) ** 2, 0) / n;
    vector.push(Number.isFinite(mean) ? mean : 0);
    vector.push(Number.isFinite(variance) ? Math.sqrt(variance) : 0);
  }

  const stats: Record<string, number> = {};
  GLCM_FEATURE_NAMES.forEach((name, idx) => {
    stats[name] = Number(vector[idx].toFixed(6));
  });

  // Pool mean GLCM to 16x16 preview
  const pool = Math.max(1, Math.floor(levels / 16));
  const pooledSize = Math.floor(levels / pool);
  const matrixPreview: number[][] = [];
  const denom = Math.max(matrixCount, 1);
  for (let pi = 0; pi < pooledSize; pi++) {
    const row: number[] = [];
    for (let pj = 0; pj < pooledSize; pj++) {
      let cellSum = 0;
      for (let di = 0; di < pool; di++) {
        for (let dj = 0; dj < pool; dj++) {
          cellSum += meanMatrix[(pi * pool + di) * levels + (pj * pool + dj)] / denom;
        }
      }
      row.push(Number(cellSum.toFixed(6)));
    }
    matrixPreview.push(row);
  }

  return { vector, stats, matrixPreview };
}

export function extractFusedFeaturesFromLeaf(
  leaf: PreprocessedLeafResult,
  glcmLevels = 32
): ExtractedFeatureBundle {
  const color = extractColorFeaturesFromLeaf(leaf);
  const glcm = extractGlcmFeaturesFromLeaf(leaf, glcmLevels);
  const combinedVector = [...color.vector, ...glcm.vector].map((v) =>
    Number.isFinite(v) ? v : 0
  );

  return {
    colorVector: color.vector,
    glcmVector: glcm.vector,
    combinedVector,
    colorStats: color.stats,
    glcmStats: glcm.stats,
    glcmMatrixPreview: glcm.matrixPreview,
  };
}

export async function buildPreviewDataUris(leaf: PreprocessedLeafResult): Promise<{
  originalPreviewB64: string;
  segmentedLeafB64: string;
  grayscalePreviewB64: string;
  lesionHighlightB64: string;
}> {
  const size = leaf.targetSize;
  const pixelCount = size * size;

  const segBuf = Buffer.alloc(pixelCount * 3);
  const lesionBuf = Buffer.alloc(pixelCount * 3);
  const grayRgbBuf = Buffer.alloc(pixelCount * 3);

  for (let i = 0; i < pixelCount; i++) {
    const r = leaf.rgb[i * 3];
    const g = leaf.rgb[i * 3 + 1];
    const b = leaf.rgb[i * 3 + 2];

    if (leaf.leafMask[i] === 1) {
      segBuf[i * 3] = r;
      segBuf[i * 3 + 1] = g;
      segBuf[i * 3 + 2] = b;
    } else {
      segBuf[i * 3] = 244;
      segBuf[i * 3 + 1] = 247;
      segBuf[i * 3 + 2] = 244;
    }

    if (leaf.lesionMask[i] === 1) {
      lesionBuf[i * 3] = Math.round(0.55 * r + 0.45 * 220);
      lesionBuf[i * 3 + 1] = Math.round(0.55 * g + 0.45 * 38);
      lesionBuf[i * 3 + 2] = Math.round(0.55 * b + 0.45 * 38);
    } else {
      lesionBuf[i * 3] = r;
      lesionBuf[i * 3 + 1] = g;
      lesionBuf[i * 3 + 2] = b;
    }

    const gv = leaf.gray[i];
    grayRgbBuf[i * 3] = gv;
    grayRgbBuf[i * 3 + 1] = gv;
    grayRgbBuf[i * 3 + 2] = gv;
  }

  const [origPng, segPng, grayPng, lesionPng] = await Promise.all([
    sharp(Buffer.from(leaf.rgb), { raw: { width: size, height: size, channels: 3 } }).png().toBuffer(),
    sharp(segBuf, { raw: { width: size, height: size, channels: 3 } }).png().toBuffer(),
    sharp(grayRgbBuf, { raw: { width: size, height: size, channels: 3 } }).png().toBuffer(),
    sharp(lesionBuf, { raw: { width: size, height: size, channels: 3 } }).png().toBuffer(),
  ]);

  return {
    originalPreviewB64: `data:image/png;base64,${origPng.toString('base64')}`,
    segmentedLeafB64: `data:image/png;base64,${segPng.toString('base64')}`,
    grayscalePreviewB64: `data:image/png;base64,${grayPng.toString('base64')}`,
    lesionHighlightB64: `data:image/png;base64,${lesionPng.toString('base64')}`,
  };
}
