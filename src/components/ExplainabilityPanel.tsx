import { Info } from 'lucide-react';
import { GlcmMatrixHeatmap } from './MatrixHeatmap';

interface ExplainabilityPanelProps {
  visuals: {
    original_preview_b64: string;
    segmented_leaf_b64: string;
    grayscale_preview_b64: string;
    lesion_highlight_b64: string;
    glcm_matrix_preview: number[][];
    explanation_notes?: string[];
    localization_disclaimer?: string;
  };
  colorStats: Record<string, number>;
  glcmStats: Record<string, number>;
}

const KEY_GLCM_LABELS: Array<{ key: string; label: string }> = [
  { key: 'glcm_contrast_mean', label: 'Contrast (Mean)' },
  { key: 'glcm_dissimilarity_mean', label: 'Dissimilarity (Mean)' },
  { key: 'glcm_homogeneity_mean', label: 'Homogeneity (Mean)' },
  { key: 'glcm_energy_mean', label: 'Energy (Mean)' },
  { key: 'glcm_correlation_mean', label: 'Correlation (Mean)' },
  { key: 'glcm_asm_mean', label: 'ASM (Mean)' },
];

const KEY_COLOR_LABELS: Array<{ key: string; label: string }> = [
  { key: 'rgb_r_mean', label: 'RGB Red Mean' },
  { key: 'rgb_g_mean', label: 'RGB Green Mean' },
  { key: 'rgb_b_mean', label: 'RGB Blue Mean' },
  { key: 'hsv_h_mean', label: 'HSV Hue Mean' },
  { key: 'hsv_s_mean', label: 'HSV Saturation Mean' },
  { key: 'lab_a_mean', label: 'CIELAB a* (Green–Red)' },
  { key: 'lab_b_mean', label: 'CIELAB b* (Blue–Yellow)' },
  { key: 'excess_green_mean', label: 'Excess Green Index' },
  { key: 'chlorotic_necrotic_ratio', label: 'Chromatic Lesion Ratio' },
];

export function ExplainabilityPanel({
  visuals,
  colorStats,
  glcmStats,
}: ExplainabilityPanelProps) {
  const stageImages = [
    {
      title: '1. Resized Input (256×256)',
      src: visuals.original_preview_b64,
      caption: 'Standardized RGB input after optional 3×3 Gaussian denoising',
    },
    {
      title: '2. Segmented Leaf Foreground',
      src: visuals.segmented_leaf_b64,
      caption: 'ExG + HSV foreground mask isolating leaf tissue from background',
    },
    {
      title: '3. Grayscale Luminance',
      src: visuals.grayscale_preview_b64,
      caption: '8-bit luminance quantized to 32 levels inside leaf ROI for GLCM',
    },
    {
      title: '4. Chromatic Lesion Overlay',
      src: visuals.lesion_highlight_b64,
      caption: 'Illustrative color-cue mask highlighting yellow/brown pixels',
    },
  ];

  return (
    <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-6">
      <div>
        <h3 className="font-display text-lg font-semibold text-slate-900">
          Pipeline Explainability &amp; Extracted Features
        </h3>
        <p className="text-sm text-slate-600 mt-1">
          Visual intermediate stages and numerical texture/color descriptors used by the classifier.
        </p>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {stageImages.map((item) => (
          <figure key={item.title} className="space-y-2">
            <div className="aspect-square bg-slate-50 border border-slate-200 rounded-lg overflow-hidden">
              <img
                src={item.src}
                alt={item.title}
                className="w-full h-full object-cover"
                referrerPolicy="no-referrer"
              />
            </div>
            <figcaption className="space-y-0.5">
              <div className="text-xs font-semibold text-slate-900">{item.title}</div>
              <div className="text-xs text-slate-500 leading-relaxed">{item.caption}</div>
            </figcaption>
          </figure>
        ))}
      </div>

      <div className="flex items-start gap-2.5 p-3.5 rounded-lg bg-[#F8FAF8] border border-slate-200 text-xs text-slate-700 leading-relaxed">
        <Info className="w-4 h-4 mt-0.5 shrink-0 text-emerald-800" />
        <div className="space-y-1">
          <p>
            {visuals.localization_disclaimer ||
              'The highlighted overlay uses a chromatic threshold heuristic for visual inspection. GLCM computes statistical texture descriptors over the segmented leaf region rather than localized lesion bounding boxes.'}
          </p>
          {visuals.explanation_notes && visuals.explanation_notes.length > 0 && (
            <ul className="list-disc pl-4 space-y-0.5 text-slate-600">
              {visuals.explanation_notes.map((note, idx) => (
                <li key={idx}>{note}</li>
              ))}
            </ul>
          )}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 pt-2 border-t border-slate-100">
        <div className="lg:col-span-4">
          <h4 className="font-display text-sm font-semibold text-slate-900 mb-3">
            GLCM Co-occurrence Matrix
          </h4>
          <GlcmMatrixHeatmap matrix={visuals.glcm_matrix_preview} />
        </div>

        <div className="lg:col-span-4">
          <h4 className="font-display text-sm font-semibold text-slate-900 mb-3">
            GLCM Texture Descriptors (12 Features)
          </h4>
          <dl className="divide-y divide-slate-100 text-sm">
            {KEY_GLCM_LABELS.map((item) => (
              <div key={item.key} className="py-2 flex items-center justify-between gap-4">
                <dt className="text-slate-600">{item.label}</dt>
                <dd className="font-mono tabular-nums font-medium text-slate-900">
                  {(glcmStats[item.key] ?? 0).toFixed(4)}
                </dd>
              </div>
            ))}
          </dl>
        </div>

        <div className="lg:col-span-4">
          <h4 className="font-display text-sm font-semibold text-slate-900 mb-3">
            Leaf-Region Color Statistics (21 Features)
          </h4>
          <dl className="divide-y divide-slate-100 text-sm">
            {KEY_COLOR_LABELS.map((item) => (
              <div key={item.key} className="py-2 flex items-center justify-between gap-4">
                <dt className="text-slate-600">{item.label}</dt>
                <dd className="font-mono tabular-nums font-medium text-slate-900">
                  {item.key === 'chlorotic_necrotic_ratio'
                    ? `${((colorStats[item.key] ?? 0) * 100).toFixed(2)}%`
                    : (colorStats[item.key] ?? 0).toFixed(2)}
                </dd>
              </div>
            ))}
          </dl>
        </div>
      </div>
    </section>
  );
}
