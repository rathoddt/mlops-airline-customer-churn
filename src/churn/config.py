"""Constants and params.yaml loader."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]

ID_COL = "id"
RAW_TARGET = "satisfaction"
TARGET = "cust_churn"
# 'satisfied' stays (0), 'neutral or dissatisfied' churns (1) - as in the notebook.
TARGET_MAPPING = {"satisfied": 0, "neutral or dissatisfied": 1}

CAT_COLS = ["Gender", "Class"]
NUM_COLS = [
    "Age",
    "Flight Distance",
    "Inflight wifi service",
    "Food and drink",
    "Inflight entertainment",
    "Departure Delay in Minutes",
]
RATING_COLS = ["Inflight wifi service", "Food and drink", "Inflight entertainment"]
FEATURES = CAT_COLS + NUM_COLS
RAW_COLUMNS = [ID_COL, *FEATURES, RAW_TARGET]


def load_params(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "params.yaml"
    with open(path) as f:
        return yaml.safe_load(f)
