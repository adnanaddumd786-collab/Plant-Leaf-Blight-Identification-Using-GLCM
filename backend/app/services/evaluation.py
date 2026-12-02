"""Model evaluation metrics: accuracy, precision, recall, F1, sensitivity, specificity, and confusion matrix."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def find_blight_class_index(classes: List[str]) -> Optional[int]:
    """Locate the blight/disease class index when present (prefers 'blight' substring)."""
    for idx, cls_name in enumerate(classes):
        if "blight" in cls_name.lower():
            return idx
    if len(classes) == 2:
        for idx, cls_name in enumerate(classes):
            if "healthy" not in cls_name.lower():
                return idx
        return 1
    return None


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: List[str],
) -> Dict[str, object]:
    """Compute macro/weighted metrics, confusion matrix, sensitivity, specificity, and class report."""
    labels = list(range(len(classes)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    raw_report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    class_wise_report: Dict[str, Dict[str, float]] = {}
    for cls_name in classes:
        entry = raw_report.get(cls_name, {})
        class_wise_report[cls_name] = {
            "precision": round(float(entry.get("precision", 0.0)), 4),
            "recall": round(float(entry.get("recall", 0.0)), 4),
            "f1_score": round(float(entry.get("f1-score", 0.0)), 4),
            "support": float(entry.get("support", 0.0)),
        }

    sensitivity: Optional[float] = None
    specificity: Optional[float] = None
    blight_recall: Optional[float] = None
    blight_idx = find_blight_class_index(classes)

    if blight_idx is not None:
        tp = int(cm[blight_idx, blight_idx])
        fn = int(np.sum(cm[blight_idx, :]) - tp)
        fp = int(np.sum(cm[:, blight_idx]) - tp)
        tn = int(np.sum(cm) - tp - fn - fp)
        sensitivity = round(float(tp / max(tp + fn, 1)), 4)
        specificity = round(float(tn / max(tn + fp, 1)), 4)
        blight_recall = sensitivity

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "blight_recall": blight_recall,
        "confusion_matrix": cm.astype(int).tolist(),
        "class_wise_report": class_wise_report,
    }
