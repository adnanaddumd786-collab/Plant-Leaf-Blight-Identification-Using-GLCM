"""Complete ML training pipeline comparing SVM (RBF), Random Forest, KNN, and Logistic Regression.

Also runs Experiments 1-4 (Color-only, GLCM-only, Combined Color+GLCM, and 4-Model comparison)
and persists the best validated model bundle via Joblib.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from app.config import settings
from app.services.dataset import LoadedDataset, load_dataset
from app.services.evaluation import compute_classification_metrics
from app.services.feature_fusion import (
    COMBINED_FEATURE_NAMES,
    extract_fused_features,
    get_feature_config,
)
from app.services.preprocessing import preprocess_image


def _build_candidate_pipelines(seed: int, n_train: int) -> Dict[str, Tuple[Pipeline, Dict[str, list]]]:
    """Define the 4 scikit-learn candidate pipelines and hyperparameter grids."""
    max_k = max(1, min(7, n_train - 1))
    k_candidates = sorted({k for k in (3, 5, 7) if k <= max_k}) or [1]

    return {
        "SVM (RBF Kernel)": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=seed)),
            ]),
            {"clf__C": [0.5, 1.0, 5.0, 10.0], "clf__gamma": ["scale", "auto"]},
        ),
        "Random Forest": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", RandomForestClassifier(class_weight="balanced", random_state=seed, n_jobs=-1)),
            ]),
            {"clf__n_estimators": [100, 200], "clf__max_depth": [None, 10, 20]},
        ),
        "K-Nearest Neighbors": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier()),
            ]),
            {"clf__n_neighbors": k_candidates, "clf__weights": ["uniform", "distance"]},
        ),
        "Logistic Regression": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed)),
            ]),
            {"clf__C": [0.1, 1.0, 10.0]},
        ),
    }


def _extract_split_matrices(
    dataset: LoadedDataset,
    glcm_levels: int,
    apply_denoise: bool,
) -> Tuple[
    Dict[str, np.ndarray],
    Dict[str, np.ndarray],
    Dict[str, np.ndarray],
    Dict[str, np.ndarray],
    int,
]:
    """Extract Color, GLCM, and Combined feature matrices per split using identical preprocessing."""
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(dataset.classes)}
    splits = ("train", "validation", "test")

    x_color: Dict[str, list] = {s: [] for s in splits}
    x_glcm: Dict[str, list] = {s: [] for s in splits}
    x_comb: Dict[str, list] = {s: [] for s in splits}
    y_split: Dict[str, list] = {s: [] for s in splits}
    skipped = 0

    for sample in dataset.samples:
        try:
            raw_bytes = sample.path.read_bytes()
            leaf = preprocess_image(
                raw_bytes,
                sample.path.name,
                target_size=settings.target_size,
                apply_denoise=apply_denoise,
            )
            feats = extract_fused_features(leaf, glcm_levels=glcm_levels)
            x_color[sample.split].append(feats.color_vector)
            x_glcm[sample.split].append(feats.glcm_vector)
            x_comb[sample.split].append(feats.combined_vector)
            y_split[sample.split].append(class_to_idx[sample.label])
        except Exception:
            skipped += 1

    return (
        {s: np.vstack(v) if v else np.empty((0, 0)) for s, v in x_color.items()},
        {s: np.vstack(v) if v else np.empty((0, 0)) for s, v in x_glcm.items()},
        {s: np.vstack(v) if v else np.empty((0, 0)) for s, v in x_comb.items()},
        {s: np.array(v, dtype=np.int64) for s, v in y_split.items()},
        skipped,
    )


def _fit_and_tune(
    pipeline: Pipeline,
    param_grid: Dict[str, list],
    x_train: np.ndarray,
    y_train: np.ndarray,
) -> Pipeline:
    """Tune hyperparameters with StratifiedKFold when sample counts permit, else direct fit."""
    _, counts = np.unique(y_train, return_counts=True)
    min_class_count = int(np.min(counts)) if counts.size > 0 else 0
    if min_class_count >= 3 and len(y_train) >= 12:
        n_splits = min(5, min_class_count)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=settings.random_seed)
        search = GridSearchCV(
            pipeline,
            param_grid=param_grid,
            cv=cv,
            scoring="f1_macro",
            n_jobs=-1,
        )
        search.fit(x_train, y_train)
        return search.best_estimator_

    pipeline.fit(x_train, y_train)
    return pipeline


def train_and_evaluate(
    dataset_path: str | None = None,
    glcm_levels: int | None = None,
    apply_denoise: bool | None = None,
) -> Dict[str, object]:
    """Run full training, model comparison, ablation experiments 1-4, and persist artifacts."""
    levels = glcm_levels or settings.glcm_levels
    denoise = settings.apply_gaussian_denoise if apply_denoise is None else apply_denoise

    dataset = load_dataset(Path(dataset_path) if dataset_path else settings.dataset_dir)
    x_color, x_glcm, x_comb, y_split, skipped = _extract_split_matrices(
        dataset, glcm_levels=levels, apply_denoise=denoise
    )

    if len(y_split["train"]) < 4 or len(y_split["validation"]) < 2 or len(y_split["test"]) < 2:
        raise ValueError(
            "Insufficient valid images across train/validation/test splits after preprocessing."
        )

    candidates = _build_candidate_pipelines(settings.random_seed, len(y_split["train"]))
    model_entries = []
    trained_pipelines: Dict[str, Pipeline] = {}

    for model_name, (pipe, grid) in candidates.items():
        t0 = time.perf_counter()
        best_pipe = _fit_and_tune(pipe, grid, x_comb["train"], y_split["train"])
        elapsed = round(time.perf_counter() - t0, 4)

        val_pred = best_pipe.predict(x_comb["validation"])
        test_pred = best_pipe.predict(x_comb["test"])

        val_metrics = compute_classification_metrics(y_split["validation"], val_pred, dataset.classes)
        test_metrics = compute_classification_metrics(y_split["test"], test_pred, dataset.classes)

        trained_pipelines[model_name] = best_pipe
        model_entries.append(
            {
                "model_name": model_name,
                "val_accuracy": val_metrics["accuracy"],
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "val_f1": val_metrics["f1_score"],
                "val_blight_recall": val_metrics["blight_recall"],
                "test_accuracy": test_metrics["accuracy"],
                "test_precision": test_metrics["precision"],
                "test_recall": test_metrics["recall"],
                "test_f1": test_metrics["f1_score"],
                "sensitivity": test_metrics["sensitivity"],
                "specificity": test_metrics["specificity"],
                "confusion_matrix": test_metrics["confusion_matrix"],
                "class_wise_report": test_metrics["class_wise_report"],
                "training_time_sec": elapsed,
            }
        )

    # Select best model strictly from validation performance (prioritizing blight recall + macro F1)
    best_entry = max(
        model_entries,
        key=lambda e: (
            float(e["val_blight_recall"] if e["val_blight_recall"] is not None else e["val_recall"]),
            float(e["val_f1"]),
            float(e["val_accuracy"]),
        ),
    )
    selected_name = str(best_entry["model_name"])
    selected_pipeline = trained_pipelines[selected_name]

    # Run Feature Ablation Experiments (1: Color only, 2: GLCM only, 3: Combined, 4: All 4 Models)
    experiments = []
    feature_sets = [
        ("exp_1_color", "Experiment 1: Color Features Only", "Color (RGB/HSV/Lab)", x_color),
        ("exp_2_glcm", "Experiment 2: GLCM Texture Features Only", "GLCM Texture", x_glcm),
        ("exp_3_combined", "Experiment 3: Combined Color + GLCM Features", "Color + GLCM", x_comb),
    ]

    for exp_id, exp_name, feat_label, x_dict in feature_sets:
        exp_results = []
        for m_name, (m_pipe, m_grid) in _build_candidate_pipelines(
            settings.random_seed, len(y_split["train"])
        ).items():
            fitted = _fit_and_tune(m_pipe, m_grid, x_dict["train"], y_split["train"])
            val_p = fitted.predict(x_dict["validation"])
            val_m = compute_classification_metrics(y_split["validation"], val_p, dataset.classes)
            test_p = fitted.predict(x_dict["test"])
            test_m = compute_classification_metrics(y_split["test"], test_p, dataset.classes)
            exp_results.append((m_name, val_m, test_m))

        top_m_name, _, top_test_m = max(
            exp_results,
            key=lambda item: (
                float(item[1]["blight_recall"] if item[1]["blight_recall"] is not None else item[1]["recall"]),
                float(item[1]["f1_score"]),
            ),
        )
        experiments.append(
            {
                "experiment_id": exp_id,
                "name": exp_name,
                "feature_set": feat_label,
                "best_model": top_m_name,
                "accuracy": top_test_m["accuracy"],
                "precision": top_test_m["precision"],
                "recall": top_test_m["recall"],
                "f1_score": top_test_m["f1_score"],
                "blight_recall": top_test_m["blight_recall"],
            }
        )

    experiments.append(
        {
            "experiment_id": "exp_4_comparison",
            "name": "Experiment 4: 4-Model Comparative Benchmark",
            "feature_set": "Color + GLCM",
            "best_model": selected_name,
            "accuracy": best_entry["test_accuracy"],
            "precision": best_entry["test_precision"],
            "recall": best_entry["test_recall"],
            "f1_score": best_entry["test_f1"],
            "blight_recall": best_entry["sensitivity"],
        }
    )

    trained_at = datetime.now(timezone.utc).isoformat()
    feature_config = get_feature_config(glcm_levels=levels, apply_denoise=denoise)

    bundle = {
        "pipeline": selected_pipeline,
        "model_name": selected_name,
        "model_version": settings.model_version,
        "trained_at": trained_at,
        "classes": dataset.classes,
        "feature_names": COMBINED_FEATURE_NAMES,
        "feature_config": feature_config,
        "dataset_stats": {**dataset.stats, "skipped_invalid_images": skipped},
    }
    joblib.dump(bundle, settings.model_bundle_path)

    metrics_payload = {
        "is_available": True,
        "selected_model": selected_name,
        "model_version": settings.model_version,
        "trained_at": trained_at,
        "classes": dataset.classes,
        "accuracy": best_entry["test_accuracy"],
        "precision": best_entry["test_precision"],
        "recall": best_entry["test_recall"],
        "f1_score": best_entry["test_f1"],
        "sensitivity": best_entry["sensitivity"],
        "specificity": best_entry["specificity"],
        "confusion_matrix": best_entry["confusion_matrix"],
        "class_wise_report": best_entry["class_wise_report"],
        "model_comparison": [
            {k: v for k, v in entry.items() if k != "class_wise_report"}
            for entry in model_entries
        ],
        "experiments": experiments,
        "dataset_stats": {**dataset.stats, "skipped_invalid_images": skipped},
    }

    settings.metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return metrics_payload
