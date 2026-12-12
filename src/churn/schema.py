"""Pandera schemas: lenient RAW contract and strict CLEAN contract."""

from __future__ import annotations

import pandas as pd

try:  # pandera >= 0.24 prefers pandera.pandas
    import pandera.pandas as pa
except ImportError:  # pragma: no cover
    import pandera as pa

from .config import FEATURES, ID_COL, RATING_COLS, TARGET

_nullable = {"nullable": True, "required": True}

RAW_SCHEMA = pa.DataFrameSchema(
    {
        ID_COL: pa.Column(unique=True, required=True),
        **{c: pa.Column(required=True, nullable=True) for c in ["Gender", "Class"]},
        "Age": pa.Column(checks=pa.Check.in_range(0, 120), **_nullable),
        "Departure Delay in Minutes": pa.Column(checks=pa.Check.ge(0), **_nullable),
        **{c: pa.Column(required=True, nullable=True) for c in ["Flight Distance", *RATING_COLS]},
    },
    strict=False,
    name="raw",
)

CLEAN_SCHEMA = pa.DataFrameSchema(
    {
        "Gender": pa.Column(checks=pa.Check.isin(["Male", "Female"]), **_nullable),
        "Class": pa.Column(checks=pa.Check.isin(["Economy", "Eco Plus", "Business"]), **_nullable),
        "Age": pa.Column(checks=pa.Check.in_range(0, 120), **_nullable),
        "Flight Distance": pa.Column(checks=pa.Check.in_range(0, 20000), **_nullable),
        "Departure Delay in Minutes": pa.Column(checks=pa.Check.ge(0), **_nullable),
        **{c: pa.Column(checks=pa.Check.in_range(0, 5), **_nullable) for c in RATING_COLS},
        TARGET: pa.Column(checks=pa.Check.isin([0, 1]), required=False, nullable=False),
    },
    strict=False,
    name="clean",
)


def validate_raw(df: pd.DataFrame) -> pd.DataFrame:
    return RAW_SCHEMA.validate(df, lazy=True)


def validate_clean(df: pd.DataFrame) -> pd.DataFrame:
    missing = set(FEATURES) - set(df.columns)
    if missing:
        raise ValueError(f"Missing feature columns: {sorted(missing)}")
    return CLEAN_SCHEMA.validate(df, lazy=True)
