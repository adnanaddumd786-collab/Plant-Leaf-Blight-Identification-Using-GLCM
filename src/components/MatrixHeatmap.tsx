interface ConfusionMatrixProps {
  matrix: number[][];
  classes: string[];
}

export function ConfusionMatrixView({ matrix, classes }: ConfusionMatrixProps) {
  if (!matrix.length || !classes.length) return null;

  const maxVal = Math.max(1, ...matrix.flat());

  return (
    <div className="overflow-x-auto">
      <div className="inline-block min-w-full align-middle">
        <div className="text-xs text-slate-500 mb-3 flex items-center justify-between gap-4">
          <span>Rows: Actual Ground-Truth Class · Columns: Predicted Class</span>
          <span className="font-mono tabular-nums">Max count: {maxVal}</span>
        </div>
        <table className="w-full border-collapse text-sm">
          <thead>
            <tr>
              <th className="p-2.5 text-left text-xs font-medium text-slate-500 border-b border-slate-200">
                Actual \ Predicted
              </th>
              {classes.map((cls) => (
                <th
                  key={cls}
                  className="p-2.5 text-center text-xs font-semibold text-slate-700 border-b border-slate-200"
                >
                  {cls.replace(/_/g, ' ')}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, rIdx) => {
              const rowTotal = row.reduce((a, b) => a + b, 0) || 1;
              return (
                <tr key={classes[rIdx] || rIdx} className="border-b border-slate-100 last:border-b-0">
                  <th className="p-2.5 text-left text-xs font-semibold text-slate-700 bg-slate-50/70">
                    {(classes[rIdx] || `Class ${rIdx}`).replace(/_/g, ' ')}
                  </th>
                  {row.map((val, cIdx) => {
                    const isDiag = rIdx === cIdx;
                    const intensity = val / maxVal;
                    const bgStyle = isDiag
                      ? `rgba(21, 128, 61, ${0.1 + intensity * 0.72})`
                      : val > 0
                        ? `rgba(217, 119, 6, ${0.08 + intensity * 0.45})`
                        : 'rgba(248, 250, 252, 0.9)';
                    const darkText = isDiag && intensity > 0.55;
                    return (
                      <td
                        key={`${rIdx}-${cIdx}`}
                        style={{ backgroundColor: bgStyle }}
                        className={`p-3 text-center border border-white transition-colors ${
                          darkText ? 'text-white' : 'text-slate-900'
                        }`}
                      >
                        <div className="font-mono tabular-nums text-base font-semibold">
                          {val}
                        </div>
                        <div
                          className={`font-mono tabular-nums text-[11px] ${
                            darkText ? 'text-emerald-100' : 'text-slate-500'
                          }`}
                        >
                          {((val / rowTotal) * 100).toFixed(1)}%
                        </div>
                      </td>
                    );
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

interface GlcmMatrixHeatmapProps {
  matrix: number[][];
}

export function GlcmMatrixHeatmap({ matrix }: GlcmMatrixHeatmapProps) {
  if (!matrix.length) return null;
  const maxVal = Math.max(1e-6, ...matrix.flat());

  return (
    <div>
      <div className="flex items-center justify-between text-xs text-slate-500 mb-2">
        <span>Co-occurrence Joint Probability (Pooled 16×16)</span>
        <span className="font-mono tabular-nums">Peak p(i,j): {maxVal.toFixed(4)}</span>
      </div>
      <div
        className="grid gap-[1px] bg-slate-200 border border-slate-200 rounded-lg overflow-hidden aspect-square max-w-[260px]"
        style={{ gridTemplateColumns: `repeat(${matrix.length}, minmax(0, 1fr))` }}
        role="img"
        aria-label="Normalized GLCM co-occurrence matrix heatmap"
      >
        {matrix.map((row, i) =>
          row.map((val, j) => {
            const norm = Math.sqrt(val / maxVal);
            const alpha = Math.min(1, Math.max(0.03, norm));
            return (
              <div
                key={`${i}-${j}`}
                title={`Bin (${i}, ${j}): ${val.toFixed(5)}`}
                style={{ backgroundColor: `rgba(21, 128, 61, ${alpha})` }}
                className="w-full h-full"
              />
            );
          })
        )}
      </div>
      <div className="flex items-center justify-between text-[11px] font-mono text-slate-500 mt-1.5 max-w-[260px]">
        <span>0 (Low)</span>
        <span>Gray Level j →</span>
        <span>Max</span>
      </div>
    </div>
  );
}
