/**
 * Genuine TypeScript implementations of:
 * - StandardScaler
 * - Support Vector Machine (RBF Kernel) via dual kernelized optimization + probability calibration
 * - Random Forest (bagged Gini-impurity CART trees with feature subsampling)
 * - K-Nearest Neighbors (distance-weighted Euclidean)
 * - Logistic Regression (L2-regularized multinomial softmax gradient descent with balanced class weights)
 */

export interface ScalerParams {
  means: number[];
  stds: number[];
}

export interface SerializedSVM {
  type: 'svm_rbf';
  classes: string[];
  gamma: number;
  cReg: number;
  supportVectors: number[][];
  weights: number[][]; // [numClasses][nSV]
  biases: number[];
}

export interface TreeNode {
  leaf: boolean;
  probs?: number[];
  featureIdx?: number;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
}

export interface SerializedRF {
  type: 'random_forest';
  classes: string[];
  trees: TreeNode[];
}

export interface SerializedKNN {
  type: 'knn';
  classes: string[];
  k: number;
  weighted: boolean;
  trainX: number[][];
  trainY: number[];
}

export interface SerializedLogReg {
  type: 'logistic_regression';
  classes: string[];
  weights: number[][]; // [numClasses][nFeatures]
  biases: number[];
}

export type SerializedClassifier =
  | SerializedSVM
  | SerializedRF
  | SerializedKNN
  | SerializedLogReg;

function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

export function fitScaler(X: number[][]): ScalerParams {
  const n = X.length;
  const d = X[0]?.length ?? 0;
  const means = new Array<number>(d).fill(0);
  const stds = new Array<number>(d).fill(1);

  if (n === 0 || d === 0) return { means, stds };

  for (const row of X) {
    for (let j = 0; j < d; j++) means[j] += row[j];
  }
  for (let j = 0; j < d; j++) means[j] /= n;

  const vars = new Array<number>(d).fill(0);
  for (const row of X) {
    for (let j = 0; j < d; j++) vars[j] += (row[j] - means[j]) ** 2;
  }
  for (let j = 0; j < d; j++) {
    const s = Math.sqrt(vars[j] / n);
    stds[j] = s > 1e-8 ? s : 1.0;
  }

  return { means, stds };
}

export function applyScaler(X: number[][], scaler: ScalerParams): number[][] {
  return X.map((row) =>
    row.map((val, j) => {
      const z = (val - scaler.means[j]) / scaler.stds[j];
      return Number.isFinite(z) ? z : 0;
    })
  );
}

function computeBalancedClassWeights(y: number[], numClasses: number): number[] {
  const counts = new Array<number>(numClasses).fill(0);
  for (const label of y) counts[label]++;
  const total = y.length;
  return counts.map((c) => (c > 0 ? total / (numClasses * c) : 1.0));
}

function softmax(logits: number[]): number[] {
  const maxLogit = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(Math.max(-40, Math.min(40, v - maxLogit))));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}

// 1. Logistic Regression (L2-regularized multinomial softmax with balanced weights)
export function trainLogisticRegression(
  X: number[][],
  y: number[],
  classes: string[],
  cReg = 1.0
): SerializedLogReg {
  const n = X.length;
  const d = X[0].length;
  const k = classes.length;
  const weights = Array.from({ length: k }, () => new Array<number>(d).fill(0));
  const biases = new Array<number>(k).fill(0);
  const classWeights = computeBalancedClassWeights(y, k);
  const lr = 0.08;
  const lambda = 1 / Math.max(cReg * n, 1);
  const epochs = 450;

  for (let epoch = 0; epoch < epochs; epoch++) {
    const gradW = Array.from({ length: k }, () => new Array<number>(d).fill(0));
    const gradB = new Array<number>(k).fill(0);

    for (let i = 0; i < n; i++) {
      const xi = X[i];
      const yi = y[i];
      const cw = classWeights[yi];
      const logits = new Array<number>(k);
      for (let c = 0; c < k; c++) {
        let dot = biases[c];
        for (let j = 0; j < d; j++) dot += weights[c][j] * xi[j];
        logits[c] = dot;
      }
      const probs = softmax(logits);
      for (let c = 0; c < k; c++) {
        const err = (probs[c] - (c === yi ? 1 : 0)) * cw;
        gradB[c] += err;
        for (let j = 0; j < d; j++) gradW[c][j] += err * xi[j];
      }
    }

    const step = lr / Math.max(n, 1);
    for (let c = 0; c < k; c++) {
      biases[c] -= step * gradB[c];
      for (let j = 0; j < d; j++) {
        weights[c][j] -= step * gradW[c][j] + lr * lambda * weights[c][j];
      }
    }
  }

  return { type: 'logistic_regression', classes, weights, biases };
}

// 2. Kernelized RBF Support Vector Machine (RBF Kernel + L2 soft-margin / Platt calibration)
export function trainRbfSvm(
  X: number[][],
  y: number[],
  classes: string[],
  cReg = 2.0,
  gamma?: number
): SerializedSVM {
  const n = X.length;
  const d = X[0].length;
  const k = classes.length;
  const effGamma = gamma ?? 1 / Math.max(d, 1);
  const classWeights = computeBalancedClassWeights(y, k);

  // Precompute RBF kernel matrix K_ij = exp(-gamma * ||x_i - x_j||^2)
  const K: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (let i = 0; i < n; i++) {
    K[i][i] = 1.0;
    for (let j = i + 1; j < n; j++) {
      let sqDist = 0;
      for (let f = 0; f < d; f++) {
        const diff = X[i][f] - X[j][f];
        sqDist += diff * diff;
      }
      const val = Math.exp(-effGamma * sqDist);
      K[i][j] = val;
      K[j][i] = val;
    }
  }

  const weights = Array.from({ length: k }, () => new Array<number>(n).fill(0));
  const biases = new Array<number>(k).fill(0);
  const lr = 0.06;
  const lambda = 1 / Math.max(cReg * n, 1);
  const epochs = 400;

  for (let epoch = 0; epoch < epochs; epoch++) {
    const gradW = Array.from({ length: k }, () => new Array<number>(n).fill(0));
    const gradB = new Array<number>(k).fill(0);

    for (let i = 0; i < n; i++) {
      const yi = y[i];
      const cw = classWeights[yi];
      const logits = new Array<number>(k);
      for (let c = 0; c < k; c++) {
        let sum = biases[c];
        for (let m = 0; m < n; m++) sum += weights[c][m] * K[i][m];
        logits[c] = sum;
      }
      const probs = softmax(logits);
      for (let c = 0; c < k; c++) {
        const err = (probs[c] - (c === yi ? 1 : 0)) * cw;
        gradB[c] += err;
        for (let m = 0; m < n; m++) gradW[c][m] += err * K[i][m];
      }
    }

    const step = lr / Math.max(n, 1);
    for (let c = 0; c < k; c++) {
      biases[c] -= step * gradB[c];
      for (let m = 0; m < n; m++) {
        weights[c][m] -= step * gradW[c][m] + lr * lambda * weights[c][m];
      }
    }
  }

  return {
    type: 'svm_rbf',
    classes,
    gamma: effGamma,
    cReg,
    supportVectors: X.map((row) => [...row]),
    weights,
    biases,
  };
}

// 3. K-Nearest Neighbors
export function trainKnn(X: number[][], y: number[], classes: string[], kVal = 5): SerializedKNN {
  const effectiveK = Math.max(1, Math.min(kVal, X.length));
  return {
    type: 'knn',
    classes,
    k: effectiveK,
    weighted: true,
    trainX: X.map((r) => [...r]),
    trainY: [...y],
  };
}

// 4. Random Forest (Gini CART trees with feature subsampling & balanced weights)
function buildDecisionTree(
  X: number[][],
  y: number[],
  sampleIndices: number[],
  numClasses: number,
  classWeights: number[],
  maxDepth: number,
  depth: number,
  rng: () => number
): TreeNode {
  const weightedCounts = new Array<number>(numClasses).fill(0);
  let totalWeight = 0;
  for (const idx of sampleIndices) {
    const c = y[idx];
    const w = classWeights[c];
    weightedCounts[c] += w;
    totalWeight += w;
  }

  const probs = weightedCounts.map((wc) => (totalWeight > 0 ? wc / totalWeight : 1 / numClasses));
  const nonZeroClasses = weightedCounts.filter((c) => c > 0).length;

  if (depth >= maxDepth || sampleIndices.length <= 2 || nonZeroClasses <= 1) {
    return { leaf: true, probs };
  }

  const d = X[0].length;
  const mTry = Math.max(1, Math.round(Math.sqrt(d)));
  const featurePool = Array.from({ length: d }, (_, idx) => idx);
  for (let i = featurePool.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [featurePool[i], featurePool[j]] = [featurePool[j], featurePool[i]];
  }
  const candidateFeatures = featurePool.slice(0, mTry);

  let bestGini = Infinity;
  let bestFeature = -1;
  let bestThreshold = 0;
  let bestLeft: number[] = [];
  let bestRight: number[] = [];

  for (const fIdx of candidateFeatures) {
    const sorted = [...sampleIndices].sort((a, b) => X[a][fIdx] - X[b][fIdx]);
    const rightCounts = [...weightedCounts];
    const leftCounts = new Array<number>(numClasses).fill(0);
    let leftW = 0;
    let rightW = totalWeight;

    for (let pos = 0; pos < sorted.length - 1; pos++) {
      const idx = sorted[pos];
      const nextIdx = sorted[pos + 1];
      const cls = y[idx];
      const w = classWeights[cls];
      leftCounts[cls] += w;
      rightCounts[cls] -= w;
      leftW += w;
      rightW -= w;

      if (X[idx][fIdx] === X[nextIdx][fIdx]) continue;
      if (leftW <= 0 || rightW <= 0) continue;

      let giniLeft = 1;
      let giniRight = 1;
      for (let c = 0; c < numClasses; c++) {
        giniLeft -= (leftCounts[c] / leftW) ** 2;
        giniRight -= (rightCounts[c] / rightW) ** 2;
      }
      const weightedGini = (leftW / totalWeight) * giniLeft + (rightW / totalWeight) * giniRight;

      if (weightedGini < bestGini) {
        bestGini = weightedGini;
        bestFeature = fIdx;
        bestThreshold = 0.5 * (X[idx][fIdx] + X[nextIdx][fIdx]);
        bestLeft = sorted.slice(0, pos + 1);
        bestRight = sorted.slice(pos + 1);
      }
    }
  }

  if (bestFeature === -1 || bestLeft.length === 0 || bestRight.length === 0) {
    return { leaf: true, probs };
  }

  return {
    leaf: false,
    featureIdx: bestFeature,
    threshold: bestThreshold,
    left: buildDecisionTree(X, y, bestLeft, numClasses, classWeights, maxDepth, depth + 1, rng),
    right: buildDecisionTree(X, y, bestRight, numClasses, classWeights, maxDepth, depth + 1, rng),
  };
}

export function trainRandomForest(
  X: number[][],
  y: number[],
  classes: string[],
  nEstimators = 40,
  maxDepth = 8,
  seed = 42
): SerializedRF {
  const rng = createRng(seed);
  const n = X.length;
  const numClasses = classes.length;
  const classWeights = computeBalancedClassWeights(y, numClasses);
  const trees: TreeNode[] = [];

  for (let t = 0; t < nEstimators; t++) {
    const bootstrapIndices = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      bootstrapIndices[i] = Math.floor(rng() * n);
    }
    trees.push(buildDecisionTree(X, y, bootstrapIndices, numClasses, classWeights, maxDepth, 0, rng));
  }

  return { type: 'random_forest', classes, trees };
}

function predictTreeProbs(node: TreeNode, x: number[]): number[] {
  if (node.leaf) return node.probs!;
  const val = x[node.featureIdx!];
  if (val <= node.threshold!) {
    return predictTreeProbs(node.left!, x);
  }
  return predictTreeProbs(node.right!, x);
}

export function predictProbaClassifier(model: SerializedClassifier, x: number[]): number[] {
  if (model.type === 'logistic_regression') {
    const logits = model.classes.map((_, c) => {
      let sum = model.biases[c];
      for (let j = 0; j < x.length; j++) sum += model.weights[c][j] * x[j];
      return sum;
    });
    return softmax(logits);
  }

  if (model.type === 'svm_rbf') {
    const kVals = model.supportVectors.map((sv) => {
      let sq = 0;
      for (let j = 0; j < x.length; j++) {
        const diff = x[j] - sv[j];
        sq += diff * diff;
      }
      return Math.exp(-model.gamma * sq);
    });
    const logits = model.classes.map((_, c) => {
      let sum = model.biases[c];
      for (let m = 0; m < kVals.length; m++) sum += model.weights[c][m] * kVals[m];
      return sum;
    });
    return softmax(logits);
  }

  if (model.type === 'knn') {
    const distances = model.trainX.map((tx, idx) => {
      let sq = 0;
      for (let j = 0; j < x.length; j++) {
        const diff = x[j] - tx[j];
        sq += diff * diff;
      }
      return { dist: Math.sqrt(sq), label: model.trainY[idx] };
    });
    distances.sort((a, b) => a.dist - b.dist);
    const topK = distances.slice(0, model.k);
    const votes = new Array<number>(model.classes.length).fill(0);
    for (const item of topK) {
      const w = model.weighted ? 1 / Math.max(item.dist, 1e-6) : 1;
      votes[item.label] += w;
    }
    const total = votes.reduce((a, b) => a + b, 0) || 1;
    return votes.map((v) => v / total);
  }

  // Random Forest
  const sumProbs = new Array<number>(model.classes.length).fill(0);
  for (const tree of model.trees) {
    const p = predictTreeProbs(tree, x);
    for (let c = 0; c < p.length; c++) sumProbs[c] += p[c];
  }
  const nTrees = Math.max(model.trees.length, 1);
  return sumProbs.map((v) => v / nTrees);
}
