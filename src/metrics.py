from __future__ import annotations

from typing import Any

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def evaluate_classifier(y_true: Any, predictions: Any, probabilities: Any) -> dict[str, Any]:
    false_positive, true_positive, _ = roc_curve(y_true, probabilities)
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "confusion_matrix": confusion_matrix(y_true, predictions, labels=[0, 1]).tolist(),
        "roc_curve": {
            "false_positive_rate": false_positive.astype(float).tolist(),
            "true_positive_rate": true_positive.astype(float).tolist(),
        },
    }