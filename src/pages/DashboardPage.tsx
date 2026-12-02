import { useState } from 'react';
import { ArrowRight, Leaf, Microscope } from 'lucide-react';
import type { AppPage, HistoryItem, MetricsResponse, ModelInfoResponse } from '../types/api';

interface DashboardPageProps {
  modelInfo: ModelInfoResponse | null;
  metrics: MetricsResponse | null;
  history: HistoryItem[];
  onNavigate: (page: AppPage) => void;
}

export function DashboardPage({
  modelInfo,
  metrics,
  history,
  onNavigate,
}: DashboardPageProps) {
  const [heroImgFailed, setHeroImgFailed] = useState(false);
  const [healthyImgFailed, setHealthyImgFailed] = useState(false);
  const [blightImgFailed, setBlightImgFailed] = useState(false);

  const totalAnalyzed = history.length;
  const healthyCount = history.filter((item) =>
    item.predicted_class.toLowerCase().includes('healthy')
  ).length;
  const blightCount = history.filter((item) =>
    item.predicted_class.toLowerCase().includes('blight')
  ).length;
  const recentHistory = history.slice(0, 6);

  return (
    <div className="space-y-8">
      <section className="bg-white border border-slate-200 rounded-xl overflow-hidden">
        <div className="grid grid-cols-1 lg:grid-cols-12 items-stretch">
          <div className="lg:col-span-7 p-8 sm:p-10 flex flex-col justify-center space-y-5">
            <div className="text-xs font-medium text-emerald-800 tracking-wide">
              Agricultural Computer Vision · GLCM Texture &amp; Color Analysis
            </div>
            <h1 className="font-display text-3xl sm:text-4xl font-bold tracking-tight text-slate-900 leading-tight [text-wrap:balance]">
              Plant Leaf Blight Identification Using GLCM Texture and Color Features
            </h1>
            <p className="text-base text-slate-600 leading-relaxed max-w-2xl">
              An automated plant pathology screening platform combining Gray Level Co-occurrence
              Matrix (GLCM) spatial texture descriptors with segmented RGB, HSV, and CIELAB color
              statistics to differentiate healthy foliage from blight-affected leaves.
            </p>

            <div className="pt-2 flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={() => onNavigate('analysis')}
                className="inline-flex items-center gap-2 px-5 py-2.5 text-sm font-medium text-white bg-emerald-800 hover:bg-emerald-900 rounded-lg transition-colors whitespace-nowrap shrink-0"
              >
                Analyze Leaf Image
                <ArrowRight className="w-4 h-4" />
              </button>
              <button
                type="button"
                onClick={() => onNavigate('performance')}
                className="inline-flex items-center gap-2 px-5 py-2.5 text-sm font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-lg transition-colors whitespace-nowrap shrink-0"
              >
                {modelInfo?.is_trained ? 'View Model Performance' : 'Dataset & Model Training'}
              </button>
            </div>
          </div>

          <div className="lg:col-span-5 bg-emerald-50 min-h-[260px] lg:min-h-full relative">
            {!heroImgFailed ? (
              <img
                src="/src/assets/images/hero_leaf_specimen_1796230596399.jpg"
                alt="Fresh green plant leaf specimen on a laboratory light table"
                className="w-full h-full object-cover lg:h-full"
                referrerPolicy="no-referrer"
                onError={() => setHeroImgFailed(true)}
              />
            ) : (
              <div className="w-full h-full flex flex-col items-center justify-center p-8 text-emerald-900 bg-gradient-to-br from-emerald-50 to-emerald-100">
                <Leaf className="w-12 h-12 mb-3 text-emerald-700" />
                <span className="text-sm font-medium">Botanical Leaf Screening Bench</span>
              </div>
            )}
          </div>
        </div>
      </section>

      <section aria-label="Screening Statistics" className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <div className="text-xs font-medium text-slate-500">Total Images Analyzed</div>
          <div className="mt-2 font-mono tabular-nums text-3xl font-bold text-slate-900">
            {totalAnalyzed}
          </div>
          <div className="mt-1 text-xs text-slate-500">Recorded screening sessions</div>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <div className="text-xs font-medium text-slate-500">Healthy Leaves Identified</div>
          <div className="mt-2 font-mono tabular-nums text-3xl font-bold text-emerald-800">
            {healthyCount}
          </div>
          <div className="mt-1 text-xs text-slate-500">Predicted Healthy class</div>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <div className="text-xs font-medium text-slate-500">Blight-Affected Identified</div>
          <div className="mt-2 font-mono tabular-nums text-3xl font-bold text-amber-700">
            {blightCount}
          </div>
          <div className="mt-1 text-xs text-slate-500">Predicted Leaf Blight class</div>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <div className="text-xs font-medium text-slate-500">Model Test Accuracy</div>
          {metrics?.is_available && metrics.accuracy !== undefined ? (
            <>
              <div className="mt-2 font-mono tabular-nums text-3xl font-bold text-slate-900">
                {(metrics.accuracy * 100).toFixed(1)}%
              </div>
              <div className="mt-1 text-xs text-slate-500 truncate">
                {metrics.selected_model} · Hold-out test split
              </div>
            </>
          ) : (
            <>
              <div className="mt-2 font-display text-xl font-semibold text-slate-400">
                Not Trained
              </div>
              <div className="mt-1 text-xs text-slate-500">
                Train on labeled dataset to evaluate
              </div>
            </>
          )}
        </div>
      </section>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <section className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-6 space-y-4">
          <div className="flex items-center justify-between gap-4">
            <div>
              <h2 className="font-display text-lg font-semibold text-slate-900">
                Recent Screening History
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Latest predictions stored in SQLite screening log
              </p>
            </div>
            <button
              type="button"
              onClick={() => onNavigate('history')}
              className="text-sm font-medium text-emerald-800 hover:text-emerald-950 whitespace-nowrap shrink-0"
            >
              View All
            </button>
          </div>

          {recentHistory.length === 0 ? (
            <div className="py-10 text-center border border-dashed border-slate-200 rounded-lg bg-[#F8FAF8]">
              <Microscope className="w-8 h-8 text-slate-400 mx-auto mb-2.5" />
              <p className="text-sm font-medium text-slate-700">No leaf images analyzed yet</p>
              <p className="text-xs text-slate-500 mt-1 max-w-sm mx-auto">
                {modelInfo?.is_trained
                  ? 'Upload a plant leaf image on the Leaf Analysis page to run GLCM + Color classification.'
                  : 'First configure a labeled dataset under Performance → Dataset & Training, then analyze a leaf image.'}
              </p>
              <button
                type="button"
                onClick={() => onNavigate(modelInfo?.is_trained ? 'analysis' : 'performance')}
                className="mt-4 inline-flex items-center px-4 py-2 text-xs font-medium text-white bg-emerald-800 hover:bg-emerald-900 rounded-lg transition-colors"
              >
                {modelInfo?.is_trained ? 'Go to Leaf Analysis' : 'Go to Dataset & Training'}
              </button>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-slate-200 text-left text-xs text-slate-500">
                    <th className="py-2.5 pr-4 font-medium">Specimen File</th>
                    <th className="py-2.5 px-3 font-medium">Prediction</th>
                    <th className="py-2.5 px-3 font-medium text-right">Confidence</th>
                    <th className="py-2.5 pl-3 font-medium text-right">Timestamp</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {recentHistory.map((row) => {
                    const isBlight = row.predicted_class.toLowerCase().includes('blight');
                    return (
                      <tr key={row.prediction_id} className="hover:bg-slate-50/70">
                        <td className="py-2.5 pr-4 font-medium text-slate-900 truncate max-w-[180px]">
                          {row.filename}
                        </td>
                        <td
                          className={`py-2.5 px-3 font-medium ${
                            isBlight ? 'text-amber-800' : 'text-emerald-800'
                          }`}
                        >
                          {row.predicted_class.replace(/_/g, ' ')}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-800">
                          {(row.confidence * 100).toFixed(1)}%
                        </td>
                        <td className="py-2.5 pl-3 text-right font-mono tabular-nums text-xs text-slate-500">
                          {new Date(row.timestamp).toLocaleDateString()}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </section>

        <section className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-6 space-y-4">
          <div>
            <h2 className="font-display text-lg font-semibold text-slate-900">
              Visual Screening Reference
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Illustrative botanical examples showing texture &amp; color contrast
            </p>
          </div>

          <div className="grid grid-cols-2 gap-4">
            <div className="space-y-2">
              <div className="aspect-[4/3] rounded-lg overflow-hidden border border-slate-200 bg-slate-50">
                {!healthyImgFailed ? (
                  <img
                    src="/src/assets/images/specimen_healthy_leaf_1796230597005.jpg"
                    alt="Reference healthy green leaf specimen"
                    className="w-full h-full object-cover"
                    referrerPolicy="no-referrer"
                    onError={() => setHealthyImgFailed(true)}
                  />
                ) : (
                  <div className="w-full h-full flex items-center justify-center text-xs text-slate-500">
                    Healthy Reference
                  </div>
                )}
              </div>
              <div className="text-xs font-semibold text-emerald-900">Healthy Foliage</div>
              <p className="text-xs text-slate-600 leading-relaxed">
                Uniform green ExG intensity and higher GLCM homogeneity across leaf lamina.
              </p>
            </div>

            <div className="space-y-2">
              <div className="aspect-[4/3] rounded-lg overflow-hidden border border-slate-200 bg-slate-50">
                {!blightImgFailed ? (
                  <img
                    src="/src/assets/images/specimen_blight_leaf_1796230597433.jpg"
                    alt="Reference leaf blight specimen with concentric necrotic lesions"
                    className="w-full h-full object-cover"
                    referrerPolicy="no-referrer"
                    onError={() => setBlightImgFailed(true)}
                  />
                ) : (
                  <div className="w-full h-full flex items-center justify-center text-xs text-slate-500">
                    Leaf Blight Reference
                  </div>
                )}
              </div>
              <div className="text-xs font-semibold text-amber-900">Leaf Blight Symptoms</div>
              <p className="text-xs text-slate-600 leading-relaxed">
                Necrotic brown rings and chlorotic halos elevate GLCM contrast and chromatic shift.
              </p>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
