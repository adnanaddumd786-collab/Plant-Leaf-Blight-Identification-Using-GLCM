import { useRef, useState, type ChangeEvent } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { AlertCircle, CheckCircle2, Database, Play, Trash2, Upload } from 'lucide-react';
import { ConfusionMatrixView } from '../components/MatrixHeatmap';
import {
  clearUploadedDataset,
  triggerTraining,
  uploadDatasetFiles,
} from '../services/api';
import type { DatasetStats, MetricsResponse } from '../types/api';

interface PerformancePageProps {
  metrics: MetricsResponse | null;
  datasetStats: DatasetStats | null;
  onTrainingComplete: () => Promise<void>;
}

export function PerformancePage({
  metrics,
  datasetStats,
  onTrainingComplete,
}: PerformancePageProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [targetClass, setTargetClass] = useState<'Healthy' | 'Leaf_Blight' | 'custom'>('Healthy');
  const [customClassName, setCustomClassName] = useState('');
  const [glcmLevels, setGlcmLevels] = useState<number>(32);
  const [applyDenoise, setApplyDenoise] = useState<boolean>(true);
  const [isUploading, setIsUploading] = useState(false);
  const [isTraining, setIsTraining] = useState(false);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const effectiveClassName =
    targetClass === 'custom' ? customClassName.trim() : targetClass;

  const handleDatasetUpload = async (e: ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(e.target.files || []);
    if (!files.length) return;
    if (!effectiveClassName) {
      setErrorMessage('Enter a valid class label before uploading images.');
      return;
    }

    setIsUploading(true);
    setErrorMessage(null);
    setStatusMessage(null);
    try {
      const res = await uploadDatasetFiles(effectiveClassName, files);
      await onTrainingComplete();
      const rejectedMsg =
        res.rejected.length > 0
          ? ` (${res.rejected.length} file(s) rejected: ${res.rejected[0].reason})`
          : '';
      setStatusMessage(
        `Added ${res.saved} validated image(s) to class "${effectiveClassName}".${rejectedMsg}`
      );
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Dataset upload failed.');
    } finally {
      setIsUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const handleClearDataset = async () => {
    setErrorMessage(null);
    setStatusMessage(null);
    try {
      await clearUploadedDataset();
      await onTrainingComplete();
      setStatusMessage('Cleared uploaded dataset directory.');
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Failed to clear dataset.');
    }
  };

  const handleTrain = async () => {
    setIsTraining(true);
    setErrorMessage(null);
    setStatusMessage(null);
    try {
      const result = await triggerTraining({
        glcm_levels: glcmLevels,
        apply_denoise: applyDenoise,
      });
      await onTrainingComplete();
      setStatusMessage(
        `Training completed. Best validated model: ${result.selected_model} (Test Accuracy: ${((result.accuracy ?? 0) * 100).toFixed(1)}%).`
      );
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Training failed.');
    } finally {
      setIsTraining(false);
    }
  };

  const modelChartData = (metrics?.model_comparison ?? []).map((m) => ({
    name: m.model_name.replace(' (RBF Kernel)', ' RBF').replace('K-Nearest Neighbors', 'KNN'),
    Accuracy: Number((m.test_accuracy * 100).toFixed(2)),
    Precision: Number((m.test_precision * 100).toFixed(2)),
    Recall: Number((m.test_recall * 100).toFixed(2)),
    'F1-Score': Number((m.test_f1 * 100).toFixed(2)),
  }));

  const experimentChartData = (metrics?.experiments ?? []).map((exp) => ({
    name: exp.feature_set,
    Accuracy: Number((exp.accuracy * 100).toFixed(2)),
    'F1-Score': Number((exp.f1_score * 100).toFixed(2)),
    'Blight Recall': Number((((exp.blight_recall ?? exp.recall) || 0) * 100).toFixed(2)),
  }));

  const activeStats = metrics?.dataset_stats ?? datasetStats;
  const distributionChartData = activeStats
    ? activeStats.classes.map((clsName) => ({
        className: clsName.replace(/_/g, ' '),
        Train: activeStats.split_per_class?.train?.[clsName] ?? 0,
        Validation: activeStats.split_per_class?.validation?.[clsName] ?? 0,
        Test: activeStats.split_per_class?.test?.[clsName] ?? 0,
      }))
    : [];

  return (
    <div className="space-y-8">
      <div>
        <h1 className="font-display text-2xl sm:text-3xl font-bold tracking-tight text-slate-900">
          Model Performance &amp; Dataset Training
        </h1>
        <p className="text-sm text-slate-600 mt-1">
          Configure labeled leaf datasets, execute 70/15/15 stratified training across SVM, Random
          Forest, KNN, and Logistic Regression, and inspect real evaluation metrics.
        </p>
      </div>

      <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-6">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 border-b border-slate-100 pb-4">
          <div className="flex items-start gap-3">
            <div className="w-10 h-10 rounded-lg bg-emerald-50 border border-emerald-200 flex items-center justify-center text-emerald-800 shrink-0">
              <Database className="w-5 h-5" />
            </div>
            <div>
              <h2 className="font-display text-lg font-semibold text-slate-900">
                Dataset Management &amp; Training Console
              </h2>
              <p className="text-xs text-slate-600 mt-0.5">
                Upload labeled JPG/PNG leaf images per class (recommended ≥ 10 images per class) or
                place folders in <code className="font-mono text-slate-800">dataset/</code> before
                training.
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            {datasetStats && datasetStats.total_images > 0 && (
              <button
                type="button"
                onClick={handleClearDataset}
                disabled={isTraining || isUploading}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-lg transition-colors whitespace-nowrap shrink-0"
              >
                <Trash2 className="w-3.5 h-3.5" />
                Clear Uploaded Data
              </button>
            )}
            <button
              type="button"
              onClick={handleTrain}
              disabled={isTraining || isUploading || !datasetStats || datasetStats.num_classes < 2}
              className="inline-flex items-center gap-2 px-5 py-2 text-sm font-medium text-white bg-emerald-800 hover:bg-emerald-900 rounded-lg transition-colors disabled:opacity-50 disabled:cursor-not-allowed whitespace-nowrap shrink-0"
            >
              <Play className="w-4 h-4" />
              {isTraining ? 'Training Classifiers...' : 'Train & Evaluate Models'}
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <div className="lg:col-span-6 space-y-4">
            <div className="text-xs font-semibold text-slate-800">
              1. Upload Labeled Leaf Images by Class
            </div>
            <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-lg w-fit">
              {(['Healthy', 'Leaf_Blight', 'custom'] as const).map((option) => (
                <button
                  key={option}
                  type="button"
                  onClick={() => setTargetClass(option)}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                    targetClass === option
                      ? 'bg-white text-slate-900 shadow-sm'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {option === 'custom' ? 'Custom Class' : option.replace(/_/g, ' ')}
                </button>
              ))}
            </div>

            {targetClass === 'custom' && (
              <input
                type="text"
                value={customClassName}
                onChange={(e) => setCustomClassName(e.target.value)}
                placeholder="e.g. Early_Blight or Late_Blight"
                className="w-full max-w-xs px-3 py-2 text-sm bg-white border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-emerald-700"
              />
            )}

            <input
              ref={fileInputRef}
              type="file"
              accept=".jpg,.jpeg,.png,image/jpeg,image/png"
              multiple
              onChange={handleDatasetUpload}
              className="hidden"
            />

            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                disabled={isUploading || isTraining}
                className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-emerald-900 bg-emerald-50 border border-emerald-200 hover:bg-emerald-100 rounded-lg transition-colors whitespace-nowrap shrink-0"
              >
                <Upload className="w-4 h-4" />
                {isUploading
                  ? 'Uploading...'
                  : `Select Images for ${effectiveClassName || 'Class'}`}
              </button>
              <span className="text-xs text-slate-500">
                Supports multi-file selection (JPG/PNG)
              </span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-2 border-t border-slate-100">
              <div>
                <label className="block text-xs font-medium text-slate-700 mb-1.5" htmlFor="glcm-levels">
                  GLCM Quantization Levels
                </label>
                <select
                  id="glcm-levels"
                  value={glcmLevels}
                  onChange={(e) => setGlcmLevels(Number(e.target.value))}
                  className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-emerald-700"
                >
                  <option value={32}>32 Gray Levels (Recommended)</option>
                  <option value={64}>64 Gray Levels</option>
                </select>
              </div>
              <div className="flex items-end pb-2">
                <label className="inline-flex items-center gap-2 text-sm text-slate-700 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={applyDenoise}
                    onChange={(e) => setApplyDenoise(e.target.checked)}
                    className="w-4 h-4 rounded border-slate-300 text-emerald-700 focus:ring-emerald-700"
                  />
                  Apply 3×3 Gaussian Denoising
                </label>
              </div>
            </div>
          </div>

          <div className="lg:col-span-6 space-y-3">
            <div className="text-xs font-semibold text-slate-800">
              2. Active Dataset Inventory
            </div>
            {!datasetStats || datasetStats.total_images === 0 ? (
              <div className="p-5 rounded-lg border border-dashed border-slate-300 bg-[#F8FAF8] text-xs text-slate-600 leading-relaxed">
                No labeled dataset images found yet. Upload images for at least two classes (such as{' '}
                <strong className="text-slate-800">Healthy</strong> and{' '}
                <strong className="text-slate-800">Leaf Blight</strong>) or populate{' '}
                <code className="font-mono">dataset/train|validation|test/</code> on disk.
              </div>
            ) : (
              <div className="border border-slate-200 rounded-lg p-4 bg-[#F8FAF8] space-y-3">
                <div className="grid grid-cols-3 gap-3 text-xs">
                  <div>
                    <div className="text-slate-500">Total Images</div>
                    <div className="font-mono tabular-nums text-lg font-bold text-slate-900">
                      {datasetStats.total_images}
                    </div>
                  </div>
                  <div>
                    <div className="text-slate-500">Classes</div>
                    <div className="font-mono tabular-nums text-lg font-bold text-slate-900">
                      {datasetStats.num_classes}
                    </div>
                  </div>
                  <div>
                    <div className="text-slate-500">Split Mode</div>
                    <div className="font-mono text-xs font-medium text-slate-800 mt-1">
                      {datasetStats.split_mode}
                    </div>
                  </div>
                </div>
                <div className="border-t border-slate-200 pt-2.5 space-y-1.5 text-xs">
                  {Object.entries(datasetStats.images_per_class).map(([clsName, count]) => (
                    <div key={clsName} className="flex items-center justify-between">
                      <span className="font-medium text-slate-800">
                        {clsName.replace(/_/g, ' ')}
                      </span>
                      <span className="font-mono tabular-nums text-slate-700">
                        {count} images (Train {datasetStats.split_per_class?.train?.[clsName] ?? 0} ·
                        Val {datasetStats.split_per_class?.validation?.[clsName] ?? 0} · Test{' '}
                        {datasetStats.split_per_class?.test?.[clsName] ?? 0})
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>

        {statusMessage && (
          <div className="flex items-start gap-2.5 p-3.5 rounded-lg bg-emerald-50 border border-emerald-200 text-sm text-emerald-900">
            <CheckCircle2 className="w-4 h-4 mt-0.5 shrink-0 text-emerald-700" />
            <span>{statusMessage}</span>
          </div>
        )}
        {errorMessage && (
          <div
            role="alert"
            className="flex items-start gap-2.5 p-3.5 rounded-lg bg-rose-50 border border-rose-200 text-sm text-rose-900"
          >
            <AlertCircle className="w-4 h-4 mt-0.5 shrink-0 text-rose-700" />
            <span>{errorMessage}</span>
          </div>
        )}
      </section>

      {!metrics?.is_available ? (
        <section className="bg-white border border-slate-200 rounded-xl p-10 text-center space-y-2">
          <h2 className="font-display text-lg font-semibold text-slate-900">
            No Model Evaluation Results Available
          </h2>
          <p className="text-sm text-slate-600 max-w-xl mx-auto">
            Evaluation metrics, confusion matrices, and Experiments 1–4 comparisons are computed
            strictly from actual model training runs—no synthetic or placeholder metrics are shown.
            Upload a labeled dataset above and run training to populate this dashboard.
          </p>
        </section>
      ) : (
        <div className="space-y-8">
          <section className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4">
            <div className="bg-white border border-slate-200 rounded-xl p-4">
              <div className="text-xs text-slate-500">Test Accuracy</div>
              <div className="mt-1 font-mono tabular-nums text-2xl font-bold text-slate-900">
                {((metrics.accuracy ?? 0) * 100).toFixed(1)}%
              </div>
            </div>
            <div className="bg-white border border-slate-200 rounded-xl p-4">
              <div className="text-xs text-slate-500">Macro Precision</div>
              <div className="mt-1 font-mono tabular-nums text-2xl font-bold text-slate-900">
                {((metrics.precision ?? 0) * 100).toFixed(1)}%
              </div>
            </div>
            <div className="bg-white border border-slate-200 rounded-xl p-4">
              <div className="text-xs text-slate-500">Macro Recall</div>
              <div className="mt-1 font-mono tabular-nums text-2xl font-bold text-slate-900">
                {((metrics.recall ?? 0) * 100).toFixed(1)}%
              </div>
            </div>
            <div className="bg-white border border-slate-200 rounded-xl p-4">
              <div className="text-xs text-slate-500">Macro F1-Score</div>
              <div className="mt-1 font-mono tabular-nums text-2xl font-bold text-emerald-800">
                {((metrics.f1_score ?? 0) * 100).toFixed(1)}%
              </div>
            </div>
            <div className="bg-white border border-slate-200 rounded-xl p-4">
              <div className="text-xs text-slate-500">Blight Sensitivity</div>
              <div className="mt-1 font-mono tabular-nums text-2xl font-bold text-slate-900">
                {metrics.sensitivity !== null && metrics.sensitivity !== undefined
                  ? `${(metrics.sensitivity * 100).toFixed(1)}%`
                  : 'N/A'}
              </div>
            </div>
            <div className="bg-white border border-slate-200 rounded-xl p-4">
              <div className="text-xs text-slate-500">Specificity</div>
              <div className="mt-1 font-mono tabular-nums text-2xl font-bold text-slate-900">
                {metrics.specificity !== null && metrics.specificity !== undefined
                  ? `${(metrics.specificity * 100).toFixed(1)}%`
                  : 'N/A'}
              </div>
            </div>
          </section>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            <section className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-6 space-y-4">
              <div>
                <h2 className="font-display text-lg font-semibold text-slate-900">
                  Classifier Benchmark Comparison (%)
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Hold-out test performance across all 4 trained classifiers on fused Color + GLCM
                  features (Selected: {metrics.selected_model})
                </p>
              </div>
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={modelChartData} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="name" tick={{ fontSize: 12, fill: '#475569' }} />
                    <YAxis domain={[0, 100]} tick={{ fontSize: 12, fill: '#475569' }} unit="%" />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    <Bar dataKey="Accuracy" fill="#166534" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Precision" fill="#0F766E" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Recall" fill="#D97706" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="F1-Score" fill="#334155" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </section>

            <section className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-6 space-y-4">
              <div>
                <h2 className="font-display text-lg font-semibold text-slate-900">
                  Test Confusion Matrix
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Evaluated on independent test split for {metrics.selected_model}
                </p>
              </div>
              <ConfusionMatrixView matrix={metrics.confusion_matrix} classes={metrics.classes} />
            </section>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            <section className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-6 space-y-4">
              <div>
                <h2 className="font-display text-lg font-semibold text-slate-900">
                  Feature Ablation Experiments 1–4 (%)
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Empirical comparison: Color-only vs GLCM-only vs Combined Color + GLCM
                </p>
              </div>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={experimentChartData} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#475569' }} />
                    <YAxis domain={[0, 100]} tick={{ fontSize: 12, fill: '#475569' }} unit="%" />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    <Bar dataKey="Accuracy" fill="#15803D" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="F1-Score" fill="#0D9488" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Blight Recall" fill="#B45309" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>

              <div className="overflow-x-auto pt-2 border-t border-slate-100">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-left text-slate-500">
                      <th className="py-2 pr-3 font-medium">Experiment</th>
                      <th className="py-2 px-2 font-medium">Top Model</th>
                      <th className="py-2 px-2 font-medium text-right">Accuracy</th>
                      <th className="py-2 px-2 font-medium text-right">F1-Score</th>
                      <th className="py-2 pl-2 font-medium text-right">Blight Recall</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {metrics.experiments.map((exp) => (
                      <tr key={exp.experiment_id}>
                        <td className="py-2.5 pr-3 font-medium text-slate-900">{exp.name}</td>
                        <td className="py-2.5 px-2 text-slate-600">{exp.best_model}</td>
                        <td className="py-2.5 px-2 text-right font-mono tabular-nums">
                          {(exp.accuracy * 100).toFixed(1)}%
                        </td>
                        <td className="py-2.5 px-2 text-right font-mono tabular-nums">
                          {(exp.f1_score * 100).toFixed(1)}%
                        </td>
                        <td className="py-2.5 pl-2 text-right font-mono tabular-nums">
                          {exp.blight_recall !== null && exp.blight_recall !== undefined
                            ? `${(exp.blight_recall * 100).toFixed(1)}%`
                            : 'N/A'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>

            <section className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-6 space-y-5">
              <div>
                <h2 className="font-display text-lg font-semibold text-slate-900">
                  Dataset Split Distribution
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  70% Training · 15% Validation · 15% Hold-Out Test
                </p>
              </div>
              <div className="h-52 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={distributionChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="className" tick={{ fontSize: 12, fill: '#475569' }} />
                    <YAxis allowDecimals={false} tick={{ fontSize: 12, fill: '#475569' }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    <Bar dataKey="Train" stackId="a" fill="#166534" />
                    <Bar dataKey="Validation" stackId="a" fill="#0D9488" />
                    <Bar dataKey="Test" stackId="a" fill="#D97706" />
                  </BarChart>
                </ResponsiveContainer>
              </div>

              <div className="pt-2 border-t border-slate-100">
                <h3 className="text-xs font-semibold text-slate-800 mb-2">
                  Class-Wise Test Performance
                </h3>
                <table className="w-full text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-left text-slate-500">
                      <th className="py-2 pr-2 font-medium">Class</th>
                      <th className="py-2 px-2 font-medium text-right">Precision</th>
                      <th className="py-2 px-2 font-medium text-right">Recall</th>
                      <th className="py-2 px-2 font-medium text-right">F1</th>
                      <th className="py-2 pl-2 font-medium text-right">Support</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {Object.entries(metrics.class_wise_report).map(([clsName, rep]) => (
                      <tr key={clsName}>
                        <td className="py-2 pr-2 font-medium text-slate-900">
                          {clsName.replace(/_/g, ' ')}
                        </td>
                        <td className="py-2 px-2 text-right font-mono tabular-nums">
                          {(rep.precision * 100).toFixed(1)}%
                        </td>
                        <td className="py-2 px-2 text-right font-mono tabular-nums">
                          {(rep.recall * 100).toFixed(1)}%
                        </td>
                        <td className="py-2 px-2 text-right font-mono tabular-nums">
                          {(rep.f1_score * 100).toFixed(1)}%
                        </td>
                        <td className="py-2 pl-2 text-right font-mono tabular-nums">
                          {rep.support}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          </div>

          <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-3">
            <h2 className="font-display text-lg font-semibold text-slate-900">
              Training vs. Validation &amp; Test Metrics Table
            </h2>
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-slate-200 text-left text-xs text-slate-500">
                    <th className="py-2.5 pr-4 font-medium">Model</th>
                    <th className="py-2.5 px-3 font-medium text-right">Val Acc</th>
                    <th className="py-2.5 px-3 font-medium text-right">Val F1</th>
                    <th className="py-2.5 px-3 font-medium text-right">Val Blight Recall</th>
                    <th className="py-2.5 px-3 font-medium text-right">Test Acc</th>
                    <th className="py-2.5 px-3 font-medium text-right">Test F1</th>
                    <th className="py-2.5 px-3 font-medium text-right">Sensitivity</th>
                    <th className="py-2.5 px-3 font-medium text-right">Specificity</th>
                    <th className="py-2.5 pl-3 font-medium text-right">Train Time</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {metrics.model_comparison.map((row) => {
                    const isSelected = row.model_name === metrics.selected_model;
                    return (
                      <tr key={row.model_name} className={isSelected ? 'bg-emerald-50/50' : ''}>
                        <td className="py-2.5 pr-4 font-medium text-slate-900">
                          {row.model_name}
                          {isSelected && (
                            <span className="ml-2 text-xs font-medium text-emerald-800">
                              (Selected)
                            </span>
                          )}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                          {(row.val_accuracy * 100).toFixed(1)}%
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                          {(row.val_f1 * 100).toFixed(1)}%
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                          {row.val_blight_recall !== null
                            ? `${(row.val_blight_recall * 100).toFixed(1)}%`
                            : 'N/A'}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums font-semibold text-slate-900">
                          {(row.test_accuracy * 100).toFixed(1)}%
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                          {(row.test_f1 * 100).toFixed(1)}%
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                          {row.sensitivity !== null ? `${(row.sensitivity * 100).toFixed(1)}%` : 'N/A'}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                          {row.specificity !== null ? `${(row.specificity * 100).toFixed(1)}%` : 'N/A'}
                        </td>
                        <td className="py-2.5 pl-3 text-right font-mono tabular-nums text-xs text-slate-600">
                          {row.training_time_sec.toFixed(3)}s
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      )}
    </div>
  );
}
