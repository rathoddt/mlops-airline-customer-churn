"""Batch scoring: raw CSV in -> submissions.csv (id, cust_churn) out.

    python -m churn.predict [input.csv] [output.csv] [--registry]

By default loads models/model.joblib; --registry loads the MLflow champion alias instead.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd

from .config import FEATURES, ID_COL, ROOT, TARGET, load_params


def load_model(use_registry: bool = False):
    if not use_registry:
        return joblib.load(ROOT / "models" / "model.joblib")
    import mlflow

    cfg = load_params()["mlflow"]
    mlflow.set_tracking_uri(cfg["tracking_uri"])
    return mlflow.sklearn.load_model(f"models:/{cfg['registered_model']}@{cfg['alias']}")


def predict_frame(model, raw: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {ID_COL: raw[ID_COL].to_numpy(), TARGET: model.predict(raw[FEATURES]).astype(int)}
    )


def main() -> pd.DataFrame:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    params = load_params()
    src = Path(args[0]) if args else ROOT / params["data"]["raw_test"]
    dst = Path(args[1]) if len(args) > 1 else ROOT / "submissions.csv"
    needed = {ID_COL, *FEATURES}
    raw = pd.read_csv(src, usecols=lambda c: c in needed)
    sub = predict_frame(load_model("--registry" in sys.argv), raw)
    sub.to_csv(dst, index=False)
    print(f"wrote {dst} ({len(sub):,} rows, churn share {sub[TARGET].mean():.1%})")
    return sub


if __name__ == "__main__":
    main()
