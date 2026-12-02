export function AboutPage() {
  const pipelineSteps = [
    'Validate uploaded file extension (JPG/JPEG/PNG), size limit (10 MB), and minimum dimensions (64×64 px).',
    'Resize image to 256×256 pixels and apply optional 3×3 Gaussian denoising.',
    'Convert RGB into HSV, CIELAB (L*a*b*), and 8-bit grayscale representations.',
    'Segment leaf foreground from background using Excess Green (2G - R - B) and HSV chroma cues.',
    'Extract 21 color statistics (RGB, HSV, Lab mean/std, ExG, G/R ratio, chromatic lesion ratio) within the leaf mask.',
    'Quantize leaf ROI grayscale to 32 levels and compute symmetric normalized GLCMs at distances [1, 2] and angles [0°, 45°, 90°, 135°].',
    'Extract 12 GLCM texture features (mean & std of Contrast, Dissimilarity, Homogeneity, Energy, Correlation, ASM).',
    'Concatenate all 33 features in fixed canonical order and standardize using training-fitted StandardScaler.',
    'Classify using the best validated model among SVM (RBF), Random Forest, KNN, and Logistic Regression.',
  ];

  return (
    <div className="space-y-8 max-w-5xl">
      <div>
        <h1 className="font-display text-2xl sm:text-3xl font-bold tracking-tight text-slate-900">
          About the Research &amp; Methodology
        </h1>
        <p className="text-sm text-slate-600 mt-1.5 leading-relaxed">
          Scientific architecture, computer vision feature engineering, and operational scope of the
          Plant Leaf Blight Identification system.
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-3">
          <h2 className="font-display text-lg font-semibold text-slate-900">
            01. Project Objectives
          </h2>
          <p className="text-sm text-slate-600 leading-relaxed">
            This platform provides a reproducible, interpretable alternative to black-box deep neural
            networks for foliar blight screening. By combining classical spatial texture analysis
            (GLCM) with multi-space colorimetry (RGB, HSV, CIELAB), the system captures both
            structural tissue degradation and pigment discoloration while remaining lightweight and
            auditable.
          </p>
        </section>

        <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-3">
          <h2 className="font-display text-lg font-semibold text-slate-900">
            02. Plant Leaf Blight Pathology
          </h2>
          <p className="text-sm text-slate-600 leading-relaxed">
            Leaf blight (including early blight caused by <em>Alternaria solani</em> and late blight
            caused by <em>Phytophthora infestans</em>) disrupts chlorophyll integrity and cellular
            lamina uniformity. Visibly, lesions progress from water-soaked or chlorotic yellow halos
            into irregular dark-brown necrotic rings, altering both chromatic distributions and local
            gray-level roughness.
          </p>
        </section>

        <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-3">
          <h2 className="font-display text-lg font-semibold text-slate-900">
            03. GLCM Texture Extraction
          </h2>
          <p className="text-sm text-slate-600 leading-relaxed">
            A Gray Level Co-occurrence Matrix estimates the second-order joint probability{' '}
            <code className="font-mono text-xs bg-slate-100 px-1 py-0.5 rounded">p(i, j | d, θ)</code>{' '}
            of quantized intensity pairs separated by pixel distance{' '}
            <code className="font-mono text-xs bg-slate-100 px-1 py-0.5 rounded">d ∈ {'{1, 2}'}</code>{' '}
            and orientation{' '}
            <code className="font-mono text-xs bg-slate-100 px-1 py-0.5 rounded">θ ∈ {'{0°, 45°, 90°, 135°}'}</code>.
            Six Haralick properties—Contrast, Dissimilarity, Homogeneity, Energy, Correlation, and
            Angular Second Moment (ASM)—are aggregated via mean and standard deviation.
          </p>
        </section>

        <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-3">
          <h2 className="font-display text-lg font-semibold text-slate-900">
            04. Multi-Space Color Features
          </h2>
          <p className="text-sm text-slate-600 leading-relaxed">
            Color descriptors are extracted strictly inside the segmented leaf foreground mask rather
            than the background. Mean and standard deviation are computed across RGB, HSV (decoupling
            hue from illumination), and perceptually uniform CIELAB (L*, a* green-red axis, b*
            blue-yellow axis), alongside Excess Green index and Green/Red ratios.
          </p>
        </section>
      </div>

      <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
        <h2 className="font-display text-lg font-semibold text-slate-900">
          05. End-to-End Prediction Pipeline
        </h2>
        <ol className="grid grid-cols-1 md:grid-cols-3 gap-4 text-sm">
          {pipelineSteps.map((step, idx) => (
            <li key={idx} className="p-4 rounded-lg bg-[#F8FAF8] border border-slate-200 space-y-1">
              <div className="font-mono text-xs font-semibold text-emerald-800">
                Step {String(idx + 1).padStart(2, '0')}
              </div>
              <p className="text-slate-700 leading-relaxed">{step}</p>
            </li>
          ))}
        </ol>
      </section>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-3">
          <h2 className="font-display text-lg font-semibold text-slate-900">
            06. Supported Crops &amp; Classes
          </h2>
          <p className="text-sm text-slate-600 leading-relaxed">
            The system defaults to binary screening (<strong>Healthy</strong> vs.{' '}
            <strong>Leaf Blight</strong>) on solanaceous and cereal crop leaves such as potato,
            tomato, pepper, and maize, and automatically expands to multiclass classification when
            additional labeled class directories (e.g., <em>Early_Blight</em>, <em>Late_Blight</em>)
            are supplied in the training dataset.
          </p>
        </section>

        <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-3">
          <h2 className="font-display text-lg font-semibold text-slate-900">
            07. Limitations &amp; Local Python Backend
          </h2>
          <p className="text-sm text-slate-600 leading-relaxed">
            Automated predictions depend on training dataset diversity, lighting uniformity, and
            single-leaf framing. GLCM captures global/ROI texture statistics rather than spatial
            lesion localization. For full local Python execution with FastAPI, OpenCV, and
            scikit-image, run <code className="font-mono text-xs bg-slate-100 px-1 py-0.5 rounded">uvicorn app.main:app --port 8000</code> inside{' '}
            <code className="font-mono text-xs bg-slate-100 px-1 py-0.5 rounded">backend/</code> and set{' '}
            <code className="font-mono text-xs bg-slate-100 px-1 py-0.5 rounded">FASTAPI_URL=http://127.0.0.1:8000</code>.
          </p>
        </section>
      </div>
    </div>
  );
}
