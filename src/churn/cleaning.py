"""Cleaning logic ported 1:1 from the notebook."""

from __future__ import annotations

import pandas as pd

from .config import RATING_COLS, RAW_TARGET, TARGET, TARGET_MAPPING


def rename_encode_target(
    df: pd.DataFrame,
    target_col: str = RAW_TARGET,
    new_col: str = TARGET,
    mapping: dict | None = None,
) -> pd.DataFrame:
    """Rename the raw label column and map it to 0/1. Unknown labels raise."""
    mapping = mapping or TARGET_MAPPING
    out = df.copy().rename(columns={target_col: new_col})
    encoded = out[new_col].map(mapping)
    if encoded.isna().any():
        bad = out.loc[encoded.isna(), new_col].unique().tolist()
        raise ValueError(f"Unmapped target labels: {bad}")
    out[new_col] = encoded.astype(int)
    return out


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Standardise categories, ratings and Flight Distance. Pure function (copies)."""
    df = df.copy()
    df["Gender"] = (
        df["Gender"]
        .astype("string")
        .str.strip()
        .str.lower()
        .map({"f": "Female", "female": "Female", "m": "Male", "male": "Male"})
    )
    df["Class"] = (
        df["Class"].astype("string").str.strip().str.lower().replace({"eco": "economy"}).str.title()
    )
    for c in RATING_COLS:
        df[c] = pd.to_numeric(
            df[c].astype(str).str.strip().str.lower().replace({"very poor": "0"}),
            errors="coerce",
        )
    fd = df["Flight Distance"]
    # values > 20000 km are metres mis-entered as km -> divide by 1000
    df["Flight Distance"] = fd.where(fd <= 20000, fd / 1000).round().astype(int)
    # object dtype keeps downstream sklearn encoders happy across pandas versions
    df["Gender"] = df["Gender"].astype(object)
    df["Class"] = df["Class"].astype(object)
    return df
