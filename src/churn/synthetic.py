"""Synthetic airline data with the same shape as the real files (for tests/CI/smoke runs)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import RAW_TARGET


def make_raw(
    n: int = 600, seed: int = 0, messy: bool = False, labeled: bool = True
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "id": np.arange(n),
            "Gender": rng.choice(["Male", "Female"], n),
            "Age": rng.integers(7, 80, n),
            "Class": rng.choice(["Business", "Eco", "Eco Plus"], n, p=[0.45, 0.45, 0.1]),
            "Flight Distance": rng.integers(100, 4000, n),
            "Inflight wifi service": rng.integers(0, 6, n),
            "Food and drink": rng.integers(0, 6, n),
            "Inflight entertainment": rng.integers(0, 6, n),
            "Departure Delay in Minutes": rng.integers(0, 120, n),
        }
    )
    if labeled:
        score = (
            0.6 * (df["Class"] == "Business")
            + 0.5 * df["Inflight entertainment"]
            + 0.2 * df["Inflight wifi service"]
            - 0.01 * df["Departure Delay in Minutes"]
            + rng.normal(0, 0.8, n)
        )
        satisfied = score > score.median()
        df[RAW_TARGET] = np.where(satisfied, "satisfied", "neutral or dissatisfied")
    if messy:
        df["Gender"] = df["Gender"].replace({"Male": "M", "Female": "f"})
        df.loc[0, "Flight Distance"] = 6_566_000
        df["Inflight wifi service"] = df["Inflight wifi service"].astype(object)
        df.loc[1, "Inflight wifi service"] = "Very Poor"
    return df
