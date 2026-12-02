# Plant Leaf Blight Identification Using GLCM Texture and Color Features

An end-to-end computer vision and machine learning web application for automated screening of plant leaf blight using **Gray Level Co-occurrence Matrix (GLCM)** texture features and **RGB, HSV, and CIELAB** color features.

---

## 1. Overview & Architecture

The repository includes:
- **React + TypeScript + Tailwind CSS + Recharts Frontend** (`src/`): Agricultural screening dashboard, drag-and-drop leaf upload with validation, explainability visual overlays (original, segmented leaf, grayscale, chromatic lesion highlight, 16×16 GLCM heatmap), model evaluation & ablation experiment charts, dataset manager, and searchable prediction history.
- **Python FastAPI ML Backend** (`backend/`): Full OpenCV + `scikit-image` + `scikit-learn` + Pandas + Joblib + SQLite implementation (`graycomatrix`, `graycoprops`, `SVC`, `RandomForestClassifier`, `KNeighborsClassifier`, `LogisticRegression`, `GridSearchCV`).
- **Integrated Node.js/Express Server** (`server.ts` & `server/ml/`): Serves the React frontend and proxies `/api/*` requests to FastAPI when `FASTAPI_URL` is running, or executes an equivalent deterministic TypeScript/Sharp GLCM + Color + ML training/inference engine with SQLite persistence when running standalone in Node.js environments.

---

## 2. Features

- **Image Validation & Preprocessing**: Validates `.jpg/.jpeg/.png` formats, 10 MB file size cap, image dimensions (`>= 64×64`), resizes to `256×256`, applies optional `3×3` Gaussian denoising, computes Laplacian blur variance, and segments leaf foreground via Excess Green (`2G - R - B`) + HSV chroma masking.
- **GLCM Texture Extraction (`scikit-image`)**: Quantizes ROI grayscale into 32 (or 64) gray levels, builds symmetric normalized GLCMs across distances `[1, 2]` and angles `[0°, 45°, 90°, 135°]`, and extracts mean and standard deviation for **Contrast, Dissimilarity, Homogeneity, Energy, Correlation, and Angular Second Moment (ASM)** (12 texture features).
- **Color Feature Extraction**: Computes mean and standard deviation across **RGB**, **HSV**, and **CIELAB** channels exclusively within the segmented leaf mask, plus Excess Green mean, Green/Red ratio, and chromatic chlorotic/necrotic ratio (21 color features).
- **Feature Fusion & Scaling**: Concatenates all 33 features in deterministic order, enforces finite numeric validation, and fits `StandardScaler` strictly on the training split.
- **Leakage-Free Dataset Management**: Supports pre-split `dataset/train|validation|test/` or single-folder datasets with reproducible group-aware `70% / 15% / 15%` stratified splitting.
- **4-Classifier Comparison & 4 Ablation Experiments**:
  - Experiment 1: Color features only
  - Experiment 2: GLCM texture features only
  - Experiment 3: Combined Color + GLCM features
  - Experiment 4: SVM (RBF Kernel), Random Forest, K-Nearest Neighbors, Logistic Regression
- **Prediction History**: SQLite-backed history with class filtering, search, and full deletion.

---

## 3. Prerequisites

- **Node.js** `>= 20.x` and `npm`
- **Python** `>= 3.10` (for running the FastAPI + scikit-learn/scikit-image backend locally)

---

## 4. Setup & Installation

### A. Python FastAPI Backend Setup

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

Start the FastAPI server on port `8000`:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Interactive OpenAPI documentation will be available at `http://127.0.0.1:8000/docs`.

### B. Frontend & Node Server Setup

From the repository root:

```bash
npm install
```

To proxy `/api/*` directly to your running Python FastAPI server:

```bash
FASTAPI_URL=http://127.0.0.1:8000 npm run dev
```

Or run standalone (uses the built-in Node.js/Sharp GLCM + Color ML engine):

```bash
npm run dev
```

Open `http://localhost:3000`.

---

## 5. Dataset Preparation & Model Training

1. Organize labeled leaf images (e.g., from PlantVillage Potato/Tomato Healthy & Early/Late Blight) under `dataset/`:
   ```text
   dataset/
   ├── train/
   │   ├── Healthy/
   │   └── Leaf_Blight/
   ├── validation/
   │   ├── Healthy/
   │   └── Leaf_Blight/
   └── test/
       ├── Healthy/
       └── Leaf_Blight/
   ```
   *(Or place `Healthy/` and `Leaf_Blight/` directly inside `dataset/` for automatic 70/15/15 group-aware stratified splitting, or upload labeled images directly from the **Model Performance → Dataset & Training** UI.)*

2. Trigger training via CLI or API:
   ```bash
   curl -X POST http://127.0.0.1:8000/train -H "Content-Type: application/json" -d '{"glcm_levels": 32, "apply_denoise": true}'
   ```

3. Models are persisted to `backend/app/models/leaf_blight_model.joblib` and computed evaluation metrics to `backend/app/models/evaluation_metrics.json`.

---

## 6. API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health, active engine, and model readiness |
| `POST` | `/predict` | Multipart image upload returning predicted class, confidence, features, and explainability visuals |
| `POST` | `/train` | Runs feature extraction, Experiments 1–4, model selection, and test evaluation |
| `GET` | `/model-info` | Active model metadata, classes, and feature configuration |
| `GET` | `/metrics` | Actual test metrics, confusion matrix, class-wise report, and experiment benchmarks |
| `GET` | `/history` | Query prediction history (`?predicted_class=&search=`) |
| `DELETE` | `/history` | Clear stored SQLite prediction history |

---

## 7. Running Tests

Run the Python backend test suite (covers image validation, preprocessing, Color/GLCM extraction, fusion dimensionality, model training/loading, and FastAPI routes):

```bash
cd backend
PYTHONPATH=. pytest -v tests/
```

Run TypeScript static type checks and production build from the project root:

```bash
npm run lint
npm run build
```

---

## 8. Limitations & Disclaimer

- Predictions are automated screening outputs based on global/ROI color and GLCM texture statistics—they are **not** a definitive agronomic or laboratory diagnosis.
- The chromatic lesion overlay highlights pixels matching chlorotic/necrotic color cues for visual interpretability; GLCM itself computes statistical texture descriptors rather than spatial object detection bounding boxes.
- Performance depends on image lighting, leaf framing, and representativeness of the training dataset.
