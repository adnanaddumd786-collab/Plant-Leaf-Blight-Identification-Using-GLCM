import { useState } from 'react';
import { History as HistoryIcon, Search, Trash2 } from 'lucide-react';
import { deleteHistory } from '../services/api';
import type { HistoryItem } from '../types/api';

interface HistoryPageProps {
  items: HistoryItem[];
  enabled: boolean;
  onRefresh: (predictedClass?: string, search?: string) => Promise<void>;
}

export function HistoryPage({ items, enabled, onRefresh }: HistoryPageProps) {
  const [classFilter, setClassFilter] = useState<string>('all');
  const [searchTerm, setSearchTerm] = useState<string>('');
  const [confirmClear, setConfirmClear] = useState(false);
  const [isClearing, setIsClearing] = useState(false);

  const uniqueClasses = Array.from(new Set(items.map((i) => i.predicted_class))).sort();

  const filteredItems = items.filter((item) => {
    const matchesClass = classFilter === 'all' || item.predicted_class === classFilter;
    const term = searchTerm.trim().toLowerCase();
    const matchesSearch =
      !term ||
      item.filename.toLowerCase().includes(term) ||
      item.predicted_class.toLowerCase().includes(term);
    return matchesClass && matchesSearch;
  });

  const handleClear = async () => {
    setIsClearing(true);
    try {
      await deleteHistory();
      setConfirmClear(false);
      await onRefresh();
    } finally {
      setIsClearing(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold tracking-tight text-slate-900">
            Prediction History
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            Audit log of automated leaf screenings. Uploaded images are not permanently stored unless
            explicitly enabled.
          </p>
        </div>

        {items.length > 0 && (
          <div className="flex items-center gap-2">
            {!confirmClear ? (
              <button
                type="button"
                onClick={() => setConfirmClear(true)}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-rose-700 bg-white border border-rose-200 hover:bg-rose-50 rounded-lg transition-colors whitespace-nowrap shrink-0"
              >
                <Trash2 className="w-3.5 h-3.5" />
                Delete History
              </button>
            ) : (
              <div className="flex items-center gap-2 bg-rose-50 border border-rose-200 rounded-lg px-3 py-1.5">
                <span className="text-xs text-rose-900 font-medium">Clear all records?</span>
                <button
                  type="button"
                  onClick={handleClear}
                  disabled={isClearing}
                  className="px-2.5 py-1 text-xs font-medium text-white bg-rose-700 hover:bg-rose-800 rounded transition-colors disabled:opacity-50"
                >
                  Confirm
                </button>
                <button
                  type="button"
                  onClick={() => setConfirmClear(false)}
                  className="px-2.5 py-1 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded hover:bg-slate-50"
                >
                  Cancel
                </button>
              </div>
            )}
          </div>
        )}
      </div>

      {!enabled ? (
        <div className="bg-white border border-slate-200 rounded-xl p-8 text-center text-sm text-slate-600">
          Prediction history logging is currently disabled in server configuration.
        </div>
      ) : (
        <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-5">
          <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
            <div className="relative flex-1 max-w-md">
              <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                type="search"
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                placeholder="Search by filename or predicted class..."
                className="w-full pl-9 pr-3 py-2 text-sm bg-white border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-emerald-700"
              />
            </div>

            <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-lg">
              <button
                type="button"
                onClick={() => setClassFilter('all')}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                  classFilter === 'all'
                    ? 'bg-white text-slate-900 shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                All Classes
              </button>
              {uniqueClasses.map((clsName) => (
                <button
                  key={clsName}
                  type="button"
                  onClick={() => setClassFilter(clsName)}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                    classFilter === clsName
                      ? 'bg-white text-slate-900 shadow-sm'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {clsName.replace(/_/g, ' ')}
                </button>
              ))}
            </div>
          </div>

          {filteredItems.length === 0 ? (
            <div className="py-12 text-center border border-dashed border-slate-200 rounded-lg bg-[#F8FAF8]">
              <HistoryIcon className="w-8 h-8 text-slate-400 mx-auto mb-2.5" />
              <p className="text-sm font-medium text-slate-700">No matching prediction records</p>
              <p className="text-xs text-slate-500 mt-1">
                {items.length === 0
                  ? 'Analyze a leaf specimen to populate your screening history.'
                  : 'Try clearing the search query or class filter.'}
              </p>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-slate-200 text-left text-xs text-slate-500">
                    <th className="py-2.5 pr-4 font-medium">Specimen File</th>
                    <th className="py-2.5 px-3 font-medium">Predicted Class</th>
                    <th className="py-2.5 px-3 font-medium text-right">Confidence</th>
                    <th className="py-2.5 px-3 font-medium">Status</th>
                    <th className="py-2.5 px-3 font-medium">Model</th>
                    <th className="py-2.5 pl-3 font-medium text-right">Date &amp; Time</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {filteredItems.map((row) => {
                    const isBlight = row.predicted_class.toLowerCase().includes('blight');
                    return (
                      <tr key={row.prediction_id} className="hover:bg-slate-50/70">
                        <td className="py-3 pr-4 font-medium text-slate-900 max-w-[220px] truncate">
                          {row.filename}
                        </td>
                        <td
                          className={`py-3 px-3 font-semibold ${
                            isBlight ? 'text-amber-800' : 'text-emerald-800'
                          }`}
                        >
                          {row.predicted_class.replace(/_/g, ' ')}
                        </td>
                        <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-900">
                          {(row.confidence * 100).toFixed(1)}%
                        </td>
                        <td className="py-3 px-3 text-xs text-slate-600">
                          {row.classification_status}
                          {row.warnings.length > 0 && ` (${row.warnings.length} warning)`}
                        </td>
                        <td className="py-3 px-3 text-xs text-slate-600 font-mono">
                          {row.model_name} · {row.model_version}
                        </td>
                        <td className="py-3 pl-3 text-right font-mono tabular-nums text-xs text-slate-500 whitespace-nowrap">
                          {new Date(row.timestamp).toLocaleString()}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}
    </div>
  );
}
