"""Data stages: validate raw -> prepare (encode target) -> clean (for monitoring/EDA).

python -m churn.data validate|prepare|clean
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from .cleaning import clean, rename_encode_target
from .config import RAW_COLUMNS, ROOT, load_params


def read_raw(path: str | Path) -> pd.DataFrame:
    cols = set(RAW_COLUMNS)
    return pd.read_csv(path, usecols=lambda c: c in cols)


def validate() -> None:
    from .schema import validate_raw

    p = load_params()["data"]
    for key in ("raw_train", "raw_test"):
        df = read_raw(ROOT / p[key])
        validate_raw(df)
        print(f"{key}: {len(df):,} rows OK")


def prepare() -> None:
    p = load_params()["data"]
    out = ROOT / p["interim_dir"]
    out.mkdir(parents=True, exist_ok=True)
    for key, name in (("raw_train", "train"), ("raw_test", "test")):
        df = rename_encode_target(read_raw(ROOT / p[key]))
        df.to_csv(out / f"{name}.csv", index=False)


def clean_stage() -> None:
    from .schema import validate_clean

    p = load_params()["data"]
    src, out = ROOT / p["interim_dir"], ROOT / p["processed_dir"]
    out.mkdir(parents=True, exist_ok=True)
    for name in ("train", "test"):
        df = validate_clean(clean(pd.read_csv(src / f"{name}.csv")))
        df.to_csv(out / f"{name}.csv", index=False)


if __name__ == "__main__":
    {"validate": validate, "prepare": prepare, "clean": clean_stage}[sys.argv[1]]()
