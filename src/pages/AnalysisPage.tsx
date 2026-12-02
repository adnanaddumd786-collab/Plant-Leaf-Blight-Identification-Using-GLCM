import { useEffect, useState } from 'react';
import { AlertTriangle, CheckCircle2, ShieldAlert } from 'lucide-react';
import { ExplainabilityPanel } from '../components/ExplainabilityPanel';
import { ImageDropzone, type ValidatedUpload } from '../components/ImageDropzone';
import { extractLeafFeaturesOnly, predictLeafImage } from '../services/api';
import type {
  AppPage,
  FeatureExtractionResponse,
  ModelInfoResponse,
  PredictionResponse,
} from '../types/api';

interface AnalysisPageProps {
  modelInfo: ModelInfoResponse | null;
  onPredictionSuccess: () => void;
  onNavigate: (page: AppPage) => void;
}

export function AnalysisPage({
  modelInfo,
  onPredictionSuccess,
  onNavigate,
}: AnalysisPageProps) {
  const [selected, setSelected] = useState<ValidatedUpload | null>(null);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [isBusy, setIsBusy] = useState(false);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [featureInspection, setFeatureInspection] = useState<FeatureExtractionResponse | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);

  useEffect(() => {
    return () => {
      if (selected?.previewUrl) URL.revokeObjectURL(selected.previewUrl);
    };
  }, [selected]);

  const handleReset = () => {
    if (selected?.previewUrl) URL.revokeObjectURL(selected.previewUrl);
    setSelected(null);
    setValidationError(null);
    setPrediction(null);
    setFeatureInspection(null);
    setApiError(null);
  };

  const handleFileValidated = (upload: ValidatedUpload) => {
    if (selected?.previewUrl) URL.revokeObjectURL(selected.previewUrl);
    setSelected(upload);
    setValidationError(null);
    setPrediction(null);
    setFeatureInspection(null);
    setApiError(null);
  };

  const handleAnalyze = async () => {
    if (!selected) return;
    setIsBusy(true);
    setApiError(null);
    setFeatureInspection(null);
    try {
      const result = await predictLeafImage(selected.file);
      setPrediction(result);
      onPredictionSuccess();
    } catch (err) {
      setApiError(err instanceof Error ? err.message : 'Prediction failed.');
    } finally {
      setIsBusy(false);
    }
  };

  const handleInspectFeaturesOnly = async () => {
    if (!selected) return;
    setIsBusy(true);
    setApiError(null);
    setPrediction(null);
    try {
      const res = await extractLeafFeaturesOnly(selected.file);
      setFeatureInspection(res);
    } catch (err) {
      setApiError(err instanceof Error ? err.message : 'Feature extraction failed.');
    } finally {
      setIsBusy(false);
    }
  };

  const hasTrainedModel = Boolean(modelInfo?.is_trained);

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold tracking-tight text-slate-900">
            Leaf Image Analysis &amp; Prediction
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            Runs 256×256 normalization, leaf foreground segmentation, RGB/HSV/Lab color extraction,
            and 32-level GLCM texture analysis.
          </p>
        </div>
        <div className="text-xs text-slate-600 font-mono">
          {hasTrainedModel
            ? `Active classifier: ${modelInfo?.model_name} (${modelInfo?.model_version})`
            : 'Classifier status: Not trained'}
        </div>
      </div>

      {!hasTrainedModel && (
        <div className="bg-amber-50 border border-amber-200 rounded-xl p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="flex items-start gap-3">
            <AlertTriangle className="w-5 h-5 text-amber-700 shrink-0 mt-0.5" />
            <div className="text-sm text-amber-950">
              <span className="font-semibold">No trained classification model is loaded.</span>{' '}
              To generate real disease predictions, upload labeled Healthy and Leaf Blight images
              and train the models. You can still inspect GLCM and color feature extraction on any
              uploaded leaf below.
            </div>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('performance')}
            className="px-4 py-2 text-xs font-medium text-amber-950 bg-white border border-amber-300 hover:bg-amber-100 rounded-lg transition-colors whitespace-nowrap shrink-0"
          >
            Go to Dataset &amp; Training
          </button>
        </div>
      )}

      <ImageDropzone
        selected={selected}
        validationError={validationError}
        isBusy={isBusy}
        hasTrainedModel={hasTrainedModel}
        onFileValidated={handleFileValidated}
        onValidationError={(msg) => {
          setValidationError(msg);
          setSelected(null);
          setPrediction(null);
        }}
        onReset={handleReset}
        onAnalyze={handleAnalyze}
        onInspectFeaturesOnly={handleInspectFeaturesOnly}
      />

      {apiError && (
        <div
          role="alert"
          className="bg-rose-50 border border-rose-200 rounded-xl p-4 flex items-start gap-3 text-sm text-rose-900"
        >
          <ShieldAlert className="w-5 h-5 text-rose-700 shrink-0 mt-0.5" />
          <div>{apiError}</div>
        </div>
      )}

      {prediction && (
        <div className="space-y-6">
          <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-6">
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
              <div className="lg:col-span-4 bg-slate-50 border border-slate-200 rounded-lg overflow-hidden aspect-[4/3]">
                <img
                  src={prediction.visuals.original_preview_b64}
                  alt={`Analyzed specimen: ${prediction.image_metadata.filename}`}
                  className="w-full h-full object-contain"
                  referrerPolicy="no-referrer"
                />
              </div>

              <div className="lg:col-span-8 space-y-5">
                <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-100 pb-4">
                  <div>
                    <div className="text-xs font-medium text-slate-500">
                      Classification Result · {prediction.model_name} · {prediction.model_version}
                    </div>
                    <h2
                      className={`mt-1 font-display text-2xl sm:text-3xl font-bold tracking-tight flex items-center gap-2.5 ${
                        prediction.predicted_class.toLowerCase().includes('blight')
                          ? 'text-amber-800'
                          : 'text-emerald-800'
                      }`}
                    >
                      {prediction.predicted_class.toLowerCase().includes('blight') ? (
                        <AlertTriangle className="w-7 h-7 shrink-0" />
                      ) : (
                        <CheckCircle2 className="w-7 h-7 shrink-0" />
                      )}
                      {prediction.result_message}
                    </h2>
                    <div className="mt-1.5 text-xs text-slate-600 flex flex-wrap items-center gap-2">
                      <span>Predicted Class: {prediction.predicted_class.replace(/_/g, ' ')}</span>
                      <span aria-hidden="true">·</span>
                      <span>Status: {prediction.classification_status}</span>
                    </div>
                  </div>

                  <div className="text-left sm:text-right">
                    <div className="text-xs text-slate-500">Confidence Score</div>
                    <div className="font-mono tabular-nums text-3xl font-bold text-slate-900">
                      {(prediction.confidence * 100).toFixed(1)}%
                    </div>
                  </div>
                </div>

                <div className="space-y-2.5">
                  <div className="text-xs font-semibold text-slate-700">
                    Class Probability Distribution
                  </div>
                  <div className="space-y-2">
                    {Object.entries(prediction.class_probabilities).map(([clsName, prob]) => {
                      const pct = prob * 100;
                      const isWinner = clsName === prediction.predicted_class;
                      return (
                        <div key={clsName} className="space-y-1">
                          <div className="flex items-center justify-between text-xs">
                            <span className={isWinner ? 'font-semibold text-slate-900' : 'text-slate-600'}>
                              {clsName.replace(/_/g, ' ')}
                            </span>
                            <span className="font-mono tabular-nums text-slate-800">
                              {pct.toFixed(1)}%
                            </span>
                          </div>
                          <div className="h-2 w-full bg-slate-100 rounded-full overflow-hidden">
                            <div
                              className={`h-full rounded-full transition-all ${
                                isWinner
                                  ? clsName.toLowerCase().includes('blight')
                                    ? 'bg-amber-600'
                                    : 'bg-emerald-700'
                                  : 'bg-slate-300'
                              }`}
                              style={{ width: `${Math.max(1, pct)}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-2 border-t border-slate-100 text-xs">
                  <div>
                    <div className="text-slate-500">Original Size</div>
                    <div className="font-mono tabular-nums font-medium text-slate-900 mt-0.5">
                      {prediction.image_metadata.width}×{prediction.image_metadata.height}
                    </div>
                  </div>
                  <div>
                    <div className="text-slate-500">Blur Variance</div>
                    <div className="font-mono tabular-nums font-medium text-slate-900 mt-0.5">
                      {prediction.image_metadata.blur_score.toFixed(1)}
                    </div>
                  </div>
                  <div>
                    <div className="text-slate-500">Leaf Coverage</div>
                    <div className="font-mono tabular-nums font-medium text-slate-900 mt-0.5">
                      {(prediction.image_metadata.leaf_coverage_ratio * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div>
                    <div className="text-slate-500">Feature Vector</div>
                    <div className="font-mono tabular-nums font-medium text-slate-900 mt-0.5">
                      {prediction.features.total_features} dims
                    </div>
                  </div>
                </div>

                {prediction.warnings.length > 0 && (
                  <div className="p-3.5 rounded-lg bg-amber-50 border border-amber-200 space-y-1.5">
                    <div className="text-xs font-semibold text-amber-900 flex items-center gap-1.5">
                      <AlertTriangle className="w-4 h-4 shrink-0" />
                      Image Quality &amp; Reliability Warnings
                    </div>
                    <ul className="list-disc pl-5 text-xs text-amber-900 space-y-1">
                      {prediction.warnings.map((w, idx) => (
                        <li key={idx}>{w}</li>
                      ))}
                    </ul>
                  </div>
                )}

                <p className="text-xs text-slate-500 leading-relaxed">
                  Disclaimer: {prediction.disclaimer}
                </p>
              </div>
            </div>
          </section>

          <ExplainabilityPanel
            visuals={prediction.visuals}
            colorStats={prediction.features.color_stats}
            glcmStats={prediction.features.glcm_stats}
          />
        </div>
      )}

      {featureInspection && !prediction && (
        <div className="space-y-4">
          {featureInspection.warnings.length > 0 && (
            <div className="p-4 rounded-xl bg-amber-50 border border-amber-200 space-y-1 text-xs text-amber-900">
              <div className="font-semibold">Image Quality Notices</div>
              <ul className="list-disc pl-5 space-y-0.5">
                {featureInspection.warnings.map((w, i) => (
                  <li key={i}>{w}</li>
                ))}
              </ul>
            </div>
          )}
          <ExplainabilityPanel
            visuals={featureInspection.visuals}
            colorStats={featureInspection.features.color_stats}
            glcmStats={featureInspection.features.glcm_stats}
          />
        </div>
      )}
    </div>
  );
}
