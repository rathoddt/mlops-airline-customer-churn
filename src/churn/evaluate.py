"""Evaluate saved model on the labeled test file."""

from __future__ import annotations

import json

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from .config import FEATURES, ROOT, TARGET, load_params


def compute_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def main() -> dict:
    params = load_params()
    model = joblib.load(ROOT / "models" / "model.joblib")
    test = pd.read_csv(ROOT / params["data"]["interim_dir"] / "test.csv")
    metrics = compute_metrics(test[TARGET], model.predict(test[FEATURES]))
    (ROOT / "metrics").mkdir(exist_ok=True)
    (ROOT / "metrics" / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    main()
