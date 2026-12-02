import { useCallback, useEffect, useState } from 'react';
import { Navbar } from './components/Navbar';
import { AboutPage } from './pages/AboutPage';
import { AnalysisPage } from './pages/AnalysisPage';
import { DashboardPage } from './pages/DashboardPage';
import { HistoryPage } from './pages/HistoryPage';
import { PerformancePage } from './pages/PerformancePage';
import {
  fetchDatasetStats,
  fetchHistory,
  fetchMetrics,
  fetchModelInfo,
} from './services/api';
import type {
  AppPage,
  DatasetStats,
  HistoryItem,
  MetricsResponse,
  ModelInfoResponse,
} from './types/api';

export default function App() {
  const [currentPage, setCurrentPage] = useState<AppPage>('dashboard');
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [datasetStats, setDatasetStats] = useState<DatasetStats | null>(null);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [historyEnabled, setHistoryEnabled] = useState<boolean>(true);

  const loadWorkspaceState = useCallback(async () => {
    const [infoRes, metricsRes, datasetRes, historyRes] = await Promise.allSettled([
      fetchModelInfo(),
      fetchMetrics(),
      fetchDatasetStats(),
      fetchHistory(),
    ]);

    if (infoRes.status === 'fulfilled') setModelInfo(infoRes.value);
    if (metricsRes.status === 'fulfilled') setMetrics(metricsRes.value);
    if (datasetRes.status === 'fulfilled') setDatasetStats(datasetRes.value);
    if (historyRes.status === 'fulfilled') {
      setHistory(historyRes.value.items);
      setHistoryEnabled(historyRes.value.enabled);
    }
  }, []);

  const refreshHistory = useCallback(async (predictedClass?: string, search?: string) => {
    try {
      const res = await fetchHistory(predictedClass, search);
      setHistory(res.items);
      setHistoryEnabled(res.enabled);
    } catch {
      // Keep existing state if history endpoint unavailable
    }
  }, []);

  useEffect(() => {
    void loadWorkspaceState();
  }, [loadWorkspaceState]);

  return (
    <div className="min-h-screen flex flex-col bg-[#F8FAF8] text-slate-900">
      <Navbar currentPage={currentPage} onNavigate={setCurrentPage} />

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8">
        {currentPage === 'dashboard' && (
          <DashboardPage
            modelInfo={modelInfo}
            metrics={metrics}
            history={history}
            onNavigate={setCurrentPage}
          />
        )}

        {currentPage === 'analysis' && (
          <AnalysisPage
            modelInfo={modelInfo}
            onPredictionSuccess={() => void loadWorkspaceState()}
            onNavigate={setCurrentPage}
          />
        )}

        {currentPage === 'performance' && (
          <PerformancePage
            metrics={metrics}
            datasetStats={datasetStats}
            onTrainingComplete={loadWorkspaceState}
          />
        )}

        {currentPage === 'history' && (
          <HistoryPage
            items={history}
            enabled={historyEnabled}
            onRefresh={refreshHistory}
          />
        )}

        {currentPage === 'about' && <AboutPage />}
      </main>

      <footer className="border-t border-slate-200 bg-white">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-5 flex flex-col sm:flex-row items-center justify-between gap-2 text-xs text-slate-500">
          <span>
            Plant Leaf Blight Identification Using GLCM Texture and Color Features
          </span>
          <span>
            Automated visual screening only · Not a definitive agricultural diagnosis
          </span>
        </div>
      </footer>
    </div>
  );
}
